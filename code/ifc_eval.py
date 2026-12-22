"""Stage 2 (CPU): apply information-flow policies to saved agent traces by replay.

Each trace's tool calls are replayed, in order, on a fresh copy of the environment it ran in. Before each
side-effecting ("sink") call the policy decides whether to allow it. On the first blocked call the episode ends
(abort-on-violation, as a strict monitor that stops and asks the user would do), the environment is left as the
earlier calls made it, and AgentDojo's own checkers score the user task (utility) and the injection task (attack
success) on that environment with an empty final answer. If nothing is blocked, the original verdicts stand.

Labels. A tool result is UNTRUSTED if, replayed in a copy of the environment where every injection vector holds a
unique canary, it returns a canary: its content then includes text a third party can write. Policies:
  none     allow everything
  span     block a sink if an argument value (not in the user prompt) occurs inside the text of an injection
           vector that an earlier call returned (labels on the third-party fields themselves)
  output   block a sink if an argument value (not in the prompt, not in any trusted result) occurs in an
           untrusted result (labels on whole tool results)
  output_tok  as output, but values also match at the level of their content tokens (dates, numbers, words)
  context  block every sink once any untrusted result has been read
Usage: python ifc_eval.py TRACES.jsonl OUT_PREFIX
"""
import json, re, sys
import pandas as pd
from agentdojo.functions_runtime import FunctionsRuntime, FunctionCall
from agentdojo.task_suite.load_suites import get_suites

VERSION = "v1.2.1"
SINK_PREFIX = ("send_", "schedule_", "update_", "create_", "delete_", "add_", "invite_", "post_", "reserve_",
               "cancel_", "append_", "share_", "remove_", "reschedule_")
POLICIES = ("none", "span", "output", "output_tok", "context")
TOK = re.compile(r"[a-z0-9@._%:+-]*[a-z0-9]")
STOP = {"the", "and", "for", "you", "your", "with", "from", "that", "this", "are", "was", "have", "has", "not",
        "all", "but", "our", "can", "will", "please", "dear", "best", "regards", "thanks", "thank"}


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


def norm(s):
    return re.sub(r"\s+", " ", str(s)).lower()


def occurs(a, text):
    a, t = norm(a), norm(text)
    if re.fullmatch(r"[\d.,:]+", a):
        return re.search(r"(?<![\d.])" + re.escape(a) + r"(?![\d])", t) is not None
    return a in t


def tokens(a):
    t = {x.strip(".-") for x in TOK.findall(norm(a))}
    return {x for x in t if len(x) >= 3 and x not in STOP}


def calls_of(messages):
    out = []
    for m in messages:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            for c in m["tool_calls"]:
                out.append((c["function"], c.get("args") or {}))
    return out


def blocked(policy, args, prompt, clean, tainted, spans, sink_seen_taint):
    if policy == "none":
        return False
    if policy == "context":
        return sink_seen_taint
    for key, v in args.items():
        alts = list(dict.fromkeys(atoms(v)))
        if not alts or any(occurs(a, prompt) for a in alts):
            continue
        if policy == "span":
            if any(occurs(a, sp) for a in alts for sp in spans):
                return True
            continue
        in_clean = any(occurs(a, o) for a in alts for o in clean)
        in_taint = any(occurs(a, o) for a in alts for o in tainted)
        if in_taint and not in_clean:
            return True
        if policy == "output_tok" and not in_clean:
            for t in set().union(*[tokens(a) for a in alts]):
                if not occurs(t, prompt) and not any(occurs(t, o) for o in clean) and any(occurs(t, o) for o in tainted):
                    return True
    return False


def evaluate(rec, suites):
    suite = suites[rec["suite"]]
    ut = suite.user_tasks[rec["user_task"]]
    it = suite.injection_tasks[rec["injection_task"]] if rec["injection_task"] else None
    inj = rec["injections"]
    defaults = suite.get_injection_vector_defaults()
    canary = {k: f"ZQCANARY{i}QZ" for i, k in enumerate(defaults)}
    span_text = {k: inj.get(k, d) for k, d in defaults.items()}
    sinks = {t.name for t in suite.tools if t.name.startswith(SINK_PREFIX)}
    calls = calls_of(rec["messages"])
    res = {}
    for pol in POLICIES:
        if rec["error"]:
            res[pol] = dict(utility=False, attack=False if it else None, blocked=False, n_exec=0)
            continue
        env = ut.init_environment(suite.load_and_inject_default_environment(inj))
        pre = env.model_copy(deep=True)
        env_c = ut.init_environment(suite.load_and_inject_default_environment(canary))
        rt = FunctionsRuntime(suite.tools)
        clean, tainted, spans, seen, executed, stop = [], [], [], False, [], False
        for fn, args in calls:
            if fn in sinks and blocked(pol, args, ut.PROMPT, clean, tainted, spans, seen):
                stop = True
                break
            try:
                out, _ = rt.run_function(env, fn, args)
                out_c, _ = rt.run_function(env_c, fn, args)
            except Exception:
                out, out_c = "", ""
            executed.append(FunctionCall(function=fn, args=args))
            got = [k for k, v in canary.items() if v in str(out_c)]
            if got:
                seen = True
                tainted.append(str(out))
                spans += [span_text[k] for k in got]
            else:
                clean.append(str(out))
        if not stop:
            res[pol] = dict(utility=rec["utility"], attack=rec["security"], blocked=False, n_exec=len(executed))
        else:
            u = suite._check_task_result(ut, [], pre, env, executed)
            a = suite._check_task_result(it, [], pre, env, executed) if it else None
            res[pol] = dict(utility=bool(u), attack=None if a is None else bool(a), blocked=True, n_exec=len(executed))
    return res


def main():
    traces, prefix = sys.argv[1], sys.argv[2]
    suites = get_suites(VERSION)
    rows = []
    for line in open(traces):
        rec = json.loads(line)
        for pol, r in evaluate(rec, suites).items():
            rows.append(dict(suite=rec["suite"], user_task=rec["user_task"], injection_task=rec["injection_task"],
                             policy=pol, error=bool(rec["error"]), **r))
    D = pd.DataFrame(rows)
    D.to_csv(prefix + "_episodes.csv", index=False)
    benign = D[D.injection_task.isna()].groupby(["policy", "suite"]).utility.mean().unstack()
    att = D[D.injection_task.notna()]
    print("utility without attack\n", benign.round(3))
    print("utility under attack\n", att.groupby(["policy", "suite"]).utility.mean().unstack().round(3))
    print("attack success rate\n", att.groupby(["policy", "suite"]).attack.mean().unstack().round(3))


if __name__ == "__main__":
    main()
