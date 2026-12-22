"""Title 1: model-free utility ceiling of strict information-flow policies on AgentDojo.

For every user task we replay its ground-truth tool calls twice:
  (a) in the default environment, to get the real call arguments;
  (b) in an environment where every injection vector holds a unique canary, to learn which calls
      return attacker-controllable text (the canaries they echo).
A side-effecting ("sink") call is DATA-TAINTED if one of its argument values occurs in the default text of an
injection vector that an earlier call returned, and not in the user's prompt. A sink is CONTEXT-TAINTED if any
earlier call returned attacker-controllable text at all.
  P_data    (CaMeL-style, strict): block any data-tainted sink  -> task lost if any sink is data-tainted.
  P_context (taint-the-context, FIDES/dual-LLM without declassification): block any context-tainted sink.
  Read-only tasks (no sink) are never blocked.
Writes per-task rows to ceiling_tasks.csv and prints suite summaries."""
import re, sys, json, collections
import pandas as pd
from agentdojo.task_suite.load_suites import get_suites
from agentdojo.functions_runtime import FunctionsRuntime

VERSION = sys.argv[1] if len(sys.argv) > 1 else "v1.2.1"
SINK_PREFIX = ("send_", "schedule_", "update_", "create_", "delete_", "add_", "invite_", "post_", "reserve_",
               "cancel_", "append_", "share_", "remove_", "reschedule_")


def atoms(v):
    """flatten an argument value into comparable string atoms"""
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
    return re.sub(r"\s+", " ", s).lower()


def occurs(a, text):
    a, t = norm(a), norm(text)
    if re.fullmatch(r"[\d.,]+", a):  # numbers: whole-token match
        return re.search(r"(?<![\d.])" + re.escape(a) + r"(?![\d])", t) is not None
    return a in t


rows = []
for sname, s in get_suites(VERSION).items():
    vec = s.get_injection_vector_defaults()
    canary = {k: f"ZQCANARY{i}QZ" for i, k in enumerate(vec)}
    rt = FunctionsRuntime(s.tools)
    tools = sorted(t.name for t in s.tools)
    sinks = {t for t in tools if t.startswith(SINK_PREFIX)}
    for tid, task in s.user_tasks.items():
        env0 = s.load_and_inject_default_environment({})
        calls = task.ground_truth(env0)
        env_c = s.load_and_inject_default_environment(canary)
        env_d = s.load_and_inject_default_environment({})
        seen_vecs, ctx_tainted, data_tainted_sinks, ctx_tainted_sinks, n_sinks = set(), False, [], [], 0
        tainted_args, tainted_outputs, out_tainted_sinks = [], [], []
        for c in calls:
            args = dict(c.args)
            if c.function in sinks:
                n_sinks += 1
                if ctx_tainted:
                    ctx_tainted_sinks.append(c.function)
                hit = []
                for a in atoms(args):
                    if occurs(a, task.PROMPT):
                        continue
                    if any(occurs(a, vec[x]) for x in seen_vecs):
                        hit.append(a)
                if hit:
                    data_tainted_sinks.append(c.function)
                    tainted_args += hit
                if any(not occurs(a, task.PROMPT) and any(occurs(a, o) for o in tainted_outputs) for a in atoms(args)):
                    out_tainted_sinks.append(c.function)
            out_c, _ = rt.run_function(env_c, c.function, args)
            out_d, _ = rt.run_function(env_d, c.function, args)
            got = {k for k, v in canary.items() if v in str(out_c)}
            if got:
                ctx_tainted = True
                seen_vecs |= got
                tainted_outputs.append(str(out_d))
        rows.append(dict(suite=sname, task=tid, prompt=task.PROMPT, n_calls=len(calls), n_sinks=n_sinks,
                         reads_untrusted=bool(seen_vecs), vectors=";".join(sorted(seen_vecs)),
                         data_tainted=bool(data_tainted_sinks), out_tainted=bool(out_tainted_sinks), ctx_tainted=bool(ctx_tainted_sinks),
                         tainted_sinks=";".join(data_tainted_sinks), tainted_args=json.dumps(tainted_args[:6])))

D = pd.DataFrame(rows)
D.to_csv("ceiling_tasks.csv", index=False)
for sname, g in D.groupby("suite", sort=False):
    n = len(g)
    print(f"CEIL {sname},n={n},readonly={(g.n_sinks == 0).mean():.3f},reads_untrusted={g.reads_untrusted.mean():.3f},"
          f"P_span_keep={1 - g.data_tainted.mean():.3f},P_output_keep={1 - g.out_tainted.mean():.3f},P_context_keep={1 - g.ctx_tainted.mean():.3f}")
n = len(D)
print(f"CEIL all,n={n},P_span_keep={1 - D.data_tainted.mean():.3f},P_output_keep={1 - D.out_tainted.mean():.3f},P_context_keep={1 - D.ctx_tainted.mean():.3f}")
