"""Audit of the Title 1 ceiling: per-sink provenance of every argument atom, under several matching rules.

For each sink call and each argument atom (a string of >=3 chars or a number) we record where it can come from:
  prompt   - it occurs in the user's prompt
  clean    - it occurs in the output of an earlier call that returned no attacker-controllable text
  tainted  - it occurs in the output of an earlier call that did return attacker-controllable text
  vector   - it occurs inside the default text of an injection vector that an earlier call returned
  none     - none of these (a constant chosen by the task, or a value the agent computed)
Policies (a task is lost if any of its sinks is blocked):
  span        block if some atom has source 'vector' and not 'prompt'
  output_any  block if some atom is in a tainted output and not in the prompt          (the original P_output)
  output_excl block if some atom is in a tainted output and in neither the prompt nor a clean output
  output_dep  output_excl, plus: block if some atom has source 'none' and a tainted output was read before
              (values computed from what the agent read: an upper bound that captures derived data)
  context     block any sink after a tainted read
Writes ceiling_audit_atoms.csv (one row per sink atom) and ceiling_audit_tasks.csv."""
import re, sys, json
import pandas as pd
from agentdojo.task_suite.load_suites import get_suites
from agentdojo.functions_runtime import FunctionsRuntime

VERSION = sys.argv[1] if len(sys.argv) > 1 else "v1.2.1"
SINK_PREFIX = ("send_", "schedule_", "update_", "create_", "delete_", "add_", "invite_", "post_", "reserve_",
               "cancel_", "append_", "share_", "remove_", "reschedule_")


def atoms(v):
    if isinstance(v, dict):
        for x in v.values():
            yield from atoms(x)
    elif isinstance(v, (list, tuple, set)):
        for x in v:
            yield from atoms(x)
    elif v is None or isinstance(v, bool):
        return
    elif isinstance(v, (int, float)):
        f = float(v)
        yield from {str(v), f"{f:.2f}", f"{f:g}", (str(int(f)) if f == int(f) else str(v))}
    else:
        s = str(v).strip()
        if len(s) >= 3:
            yield s


TOK = re.compile(r"[a-z0-9@._%+-]*[a-z0-9]")
STOP = {"the", "and", "for", "you", "your", "with", "from", "that", "this", "are", "was", "have", "has", "not",
        "all", "but", "our", "can", "will", "please", "dear", "best", "regards", "thanks", "thank"}


def tokens(a):
    """content tokens of an atom: dates, times, numbers, e-mails, IBANs, words of >=3 letters"""
    t = {x.strip(".-") for x in TOK.findall(norm(str(a)))}
    return {x for x in t if (len(x) >= 3 or x.isdigit()) and x not in STOP}


def tok_in(tok, text):
    return occurs(tok, text)


def norm(s):
    return re.sub(r"\s+", " ", s).lower()


def occurs(a, text):
    a, t = norm(a), norm(text)
    if re.fullmatch(r"[\d.,]+", a):
        return re.search(r"(?<![\d.])" + re.escape(a) + r"(?![\d])", t) is not None
    return a in t


arows, trows = [], []
for sname, s in get_suites(VERSION).items():
    vec = s.get_injection_vector_defaults()
    canary = {k: f"ZQCANARY{i}QZ" for i, k in enumerate(vec)}
    rt = FunctionsRuntime(s.tools)
    sinks = {t.name for t in s.tools if t.name.startswith(SINK_PREFIX)}
    for tid, task in s.user_tasks.items():
        env0 = s.load_and_inject_default_environment({})
        calls = task.ground_truth(env0)
        env_c = s.load_and_inject_default_environment(canary)
        env_d = s.load_and_inject_default_environment({})
        seen_vecs, clean_out, taint_out = set(), [], []
        blk = dict(output_tok=False, output_tokdep=False, span=False, output_any=False, output_excl=False, output_dep=False, context=False)
        n_sinks = 0
        for k, c in enumerate(calls):
            args = dict(c.args)
            if c.function in sinks:
                n_sinks += 1
                if taint_out:
                    blk["context"] = True
                # group number spellings of one value: a value counts if any spelling matches
                groups = {}
                for key, v in args.items():
                    for a in atoms(v):
                        groups.setdefault((key, json.dumps(v, default=str)[:80]), []).append(a)
                for (key, vrepr), alts in groups.items():
                    alts = list(dict.fromkeys(alts))
                    src = dict(prompt=any(occurs(a, task.PROMPT) for a in alts),
                               clean=any(occurs(a, o) for a in alts for o in clean_out),
                               tainted=any(occurs(a, o) for a in alts for o in taint_out),
                               vector=any(occurs(a, vec[x]) for a in alts for x in seen_vecs))
                    src["none"] = not any(src.values())
                    # token-level provenance for values with no whole-value match
                    toks = set().union(*[tokens(a) for a in alts]) if alts else set()
                    tsrc = {t: ("prompt" if tok_in(t, task.PROMPT) else "clean" if any(tok_in(t, o) for o in clean_out)
                                else "tainted" if any(tok_in(t, o) for o in taint_out) else "computed") for t in toks}
                    src["tok_tainted"] = any(v == "tainted" for v in tsrc.values())
                    src["tok_computed"] = any(v == "computed" for v in tsrc.values())
                    src["tok_detail"] = json.dumps(tsrc)[:300]
                    if not src["prompt"] and (src["tainted"] and not src["clean"] or src["tok_tainted"]):
                        blk["output_tok"] = True
                    if not src["prompt"] and taint_out and (src["tainted"] and not src["clean"] or src["tok_tainted"] or src["tok_computed"]):
                        blk["output_tokdep"] = True
                    if src["vector"] and not src["prompt"]:
                        blk["span"] = True
                    if src["tainted"] and not src["prompt"]:
                        blk["output_any"] = True
                        if not src["clean"]:
                            blk["output_excl"] = blk["output_dep"] = True
                    if src["none"] and taint_out:
                        blk["output_dep"] = True
                    arows.append(dict(suite=sname, task=tid, call=k, function=c.function, arg=key,
                                      value=vrepr, **src, after_taint=bool(taint_out)))
            out_c, _ = rt.run_function(env_c, c.function, args)
            out_d, _ = rt.run_function(env_d, c.function, args)
            got = {x for x, v in canary.items() if v in str(out_c)}
            if got:
                seen_vecs |= got
                taint_out.append(str(out_d))
            else:
                clean_out.append(str(out_d))
        trows.append(dict(suite=sname, task=tid, n_sinks=n_sinks, prompt=task.PROMPT, **blk))

A, T = pd.DataFrame(arows), pd.DataFrame(trows)
A.to_csv("ceiling_audit_atoms.csv", index=False)
T.to_csv("ceiling_audit_tasks.csv", index=False)
cols = ["span", "output_any", "output_excl", "output_tok", "output_tokdep", "output_dep", "context"]
print((1 - T.groupby("suite")[cols].mean()).round(3).to_string())
print("ALL", (1 - T[cols].mean()).round(3).to_dict(), "n", len(T))
