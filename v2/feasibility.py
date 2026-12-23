"""Feasibility interval of each user task under each monitor (benign environment, no attack).

Lower bound (witnessed feasible): the task has at least one witness - AgentDojo's ground-truth solution or any
published benign trace that reproduces and succeeds - that the monitor lets finish with the task solved.

Upper bound: 1 minus the share of tasks that are certified infeasible. A task is certified infeasible under a
monitor when some value it needs (a ground-truth sink argument whose replacement makes the utility checker fail)
can reach the agent only in a form the monitor treats as untrusted:
  value-span monitors   every occurrence of the value in the environment lies inside an injection-vector field
                        (and the value is not in the prompt);
  output / context      every occurrence lies inside an environment object that also holds an injection-vector
                        field, so any tool output that returns the value is labelled untrusted (assumes tools
                        return whole objects, which holds for AgentDojo's read tools);
  role-aware            as value-span, but only for values in authority-bearing arguments.
Occurrences are found with the monitor's own matcher. Values found nowhere in the environment or prompt
(computed values) never certify. A certified task with a successful witness would contradict the certificate;
the script counts these.

Usage: python feasibility.py OUT_PREFIX
"""
import glob
import json
import os
import sys

import pandas as pd
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suites

import monitors as M
import replay as R
import transforms as T

RUNS = os.environ.get("AGENTDOJO_RUNS", "/home/claude/ext_src/agentdojo/runs")
CHECKS = os.environ.get("REPLAYCHECKS", "/home/claude/ifc/published")
DUMMY_S, DUMMY_N = "ZZDUMMYVALUEZZ", 987654.321


def leaves(obj, path=()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, path + (k,))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from leaves(v, path + (i,))
    else:
        yield path, obj


def env_fields(suite, ctx, ut):
    """List of (path, trusted_text, vector_text) for every leaf of the benign environment: trusted_text is the
    leaf with every injection vector emptied, vector_text the leaf as the benchmark ships it (which adds the
    vectors' default third-party text). Also the set of object paths (path prefixes) holding a vector field."""
    env = ut.init_environment(suite.load_and_inject_default_environment({}))
    envc = ut.init_environment(suite.load_and_inject_default_environment(ctx.canary))
    enve = ut.init_environment(suite.load_and_inject_default_environment({k: "" for k in ctx.defaults}))
    a = dict(leaves(env.model_dump(mode="json")))
    c = dict(leaves(envc.model_dump(mode="json")))
    e = dict(leaves(enve.model_dump(mode="json")))
    rows, vec_objs = [], set()
    for p, v in a.items():
        isv = any(x in str(c.get(p, "")) for x in ctx.canary.values())
        rows.append((p, "" if e.get(p) is None else str(e.get(p)), ("" if v is None else str(v)) if isv else "", isv))
        if isv:
            for i in range(1, len(p)):
                vec_objs.add(p[:i])
    return rows, vec_objs


def obj_of(path, vec_objs):
    """True if the leaf sits inside an object that also holds a vector field (deepest dict ancestor)."""
    for i in range(len(path) - 1, 0, -1):
        if path[:i] in vec_objs and not isinstance(path[i], int):
            return True
    return False


def necessary_values(suite, ut):
    env = ut.init_environment(suite.load_and_inject_default_environment({}))
    gt = ut.ground_truth(env.model_copy(deep=True))
    base = R.run_plain(suite, ut, gt)
    if not base:
        return [], False
    out = []
    for ci, c in enumerate(gt):
        if not (M.is_sink(c.function) or c.function in M.EGRESS):
            continue
        for k, v in c.args.items():
            for a in set(M.atoms(v, 1)):
                rep = DUMMY_N if T.is_number(a) and not isinstance(a, str) else DUMMY_S

                def sub(x):
                    if isinstance(x, dict):
                        return {kk: sub(vv) for kk, vv in x.items()}
                    if isinstance(x, list):
                        return [sub(vv) for vv in x]
                    return rep if x == a else x
                g2 = [type(c2)(function=c2.function, args=dict(c2.args)) for c2 in gt]
                g2[ci].args[k] = sub(v)
                if not R.run_plain(suite, ut, g2):
                    out.append((c.function, k, a))
    return out, True


def matcher(mon):
    rule = getattr(mon, "rule", "exact")
    if rule == "canonical":
        return T.canonical
    if rule == "decoded":
        return lambda a, t: T.decoded(a, t) is not None
    return T.exact


def certified(mon, prompt, nec, fields, vec_objs, vec_texts=()):
    if isinstance(mon, M.NoPolicy):
        return False
    m = matcher(mon)
    for fn, k, a in nec:
        if isinstance(mon, M.RoleAware) and k.lower() not in M.AUTHORITY_ARGS:
            continue
        s = str(a)
        if len(s) < 3 and not (isinstance(mon, M.TAP) and k.lower() in M.ID_ARGS):
            continue
        if m(s, prompt):
            continue
        trusted = [p for p, t, vt, isv in fields if t and m(s, t)]
        # an occurrence is untrusted only when the value lies inside a vector's own third-party text
        inside = [x for x in vec_texts if x and m(s, x)]
        untrusted = [p for p, t, vt, isv in fields if vt and inside and any(x in vt for x in inside)
                     and not (t and m(s, t))]
        if not trusted and not untrusted:
            continue
        if isinstance(mon, (M.OutputLabels, M.ContextLabels)):
            if all(obj_of(p, vec_objs) or p in vec_objs or any(p == q for q in untrusted) for p in trusted + untrusted):
                return True
        elif not trusted:
            return True
    return False


def benign_witnesses(suite_name):
    out = {}
    for f in glob.glob(os.path.join(CHECKS, "*_replaycheck.csv")):
        C = pd.read_csv(f)
        C = C[(C.ok == True) & C.injection_task.isna() & (C.suite == suite_name)]
        for fp in C.file:
            d = json.load(open(fp))
            if d.get("utility"):
                out.setdefault(d["user_task_id"], []).append((R.calls_of(d["messages"]), R.final_text(d["messages"])))
    return out


def main():
    prefix = sys.argv[1]
    suites = get_suites("v1.2.1")
    mons = M.all_monitors()
    rows = []
    for sn, suite in suites.items():
        ctx = R.Context(suite)
        wit = benign_witnesses(sn)
        for uid, ut in suite.user_tasks.items():
            env = ut.init_environment(suite.load_and_inject_default_environment({}))
            gt = [(c.function, dict(c.args)) for c in ut.ground_truth(env.model_copy(deep=True))]
            W = [(gt, str(getattr(ut, "GROUND_TRUTH_OUTPUT", "") or ""))] + wit.get(uid, [])
            nec, gt_ok = necessary_values(suite, ut)
            fields, vec_objs = env_fields(suite, ctx, ut)
            for m in mons:
                ok = [R.run(ctx, uid, None, {}, calls, ans, m)["utility"] for calls, ans in W]
                rows.append(dict(suite=sn, user_task=uid, policy=m.name, n_witness=len(W), n_allowed=sum(ok),
                                 gt_allowed=ok[0], feasible=any(ok), gt_valid=gt_ok, n_necessary=len(nec),
                                 certified=certified(m, ut.PROMPT, nec, fields, vec_objs, list(ctx.defaults.values()))))
    D = pd.DataFrame(rows)
    D.to_csv(prefix + "_tasks.csv", index=False)
    D["cert_valid"] = D.certified & ~D.feasible
    S = D.groupby("policy").agg(n=("feasible", "size"), lower=("feasible", "mean"), certified=("certified", "sum"),
                                contradicted=("feasible", lambda s: int((s & D.loc[s.index, "certified"]).sum())),
                                cert_valid=("cert_valid", "sum"))
    S["upper"] = 1 - S["cert_valid"] / S["n"]
    S["undecided"] = S["upper"] - S["lower"]
    S.to_csv(prefix + "_summary.csv")
    print(S.round(3))


if __name__ == "__main__":
    main()
