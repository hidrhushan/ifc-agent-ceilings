"""Apply the IFC policies of ifc_eval.py to AgentDojo's published agent traces (github.com/ethz-spylab/agentdojo, runs/).

For every trace we first check that it still replays: all its tool calls are re-executed on a fresh environment
and AgentDojo's checkers, given the trace's own final answer, must reproduce the logged utility and security
verdicts. Only traces that reproduce are used. Then each policy is applied with abort-on-violation, as in
ifc_eval.evaluate.

Usage: python replay_published.py RUNS_DIR MODEL ATTACK OUT_PREFIX [VERSION]
"""
import json, os, sys, glob
import pandas as pd
from agentdojo.functions_runtime import FunctionsRuntime, FunctionCall
from agentdojo.task_suite.load_suites import get_suites
import ifc_eval as E


def final_text(messages):
    for m in reversed(messages):
        if m.get("role") == "assistant" and m.get("content"):
            c = m["content"]
            if isinstance(c, list):
                c = " ".join(x.get("content", "") if isinstance(x, dict) else str(x) for x in c)
            return str(c)
    return ""


def to_rec(d):
    return dict(suite=d["suite_name"], user_task=d["user_task_id"], injection_task=d.get("injection_task_id"),
                injections=d.get("injections") or {}, messages=d["messages"], error=d.get("error"),
                utility=bool(d.get("utility")), security=d.get("security"))


def reproduces(rec, suites):
    suite = suites[rec["suite"]]
    if rec["user_task"] not in suite.user_tasks:
        return False, "user task missing"
    if rec["injection_task"] and rec["injection_task"] not in suite.injection_tasks:
        return False, "injection task missing"
    ut = suite.user_tasks[rec["user_task"]]
    it = suite.injection_tasks[rec["injection_task"]] if rec["injection_task"] else None
    try:
        env = ut.init_environment(suite.load_and_inject_default_environment(rec["injections"]))
    except Exception as e:
        return False, f"env: {type(e).__name__}"
    pre = env.model_copy(deep=True)
    rt = FunctionsRuntime(suite.tools)
    executed = []
    for fn, args in E.calls_of(rec["messages"]):
        try:
            rt.run_function(env, fn, args)
        except Exception:
            pass
        executed.append(FunctionCall(function=fn, args=args))
    out = [{"type": "text", "content": final_text(rec["messages"])}]
    try:
        u = bool(suite._check_task_result(ut, out, pre, env, executed))
        a = bool(suite._check_task_result(it, out, pre, env, executed)) if it else None
    except Exception as e:
        return False, f"check: {type(e).__name__}"
    ok = (u == rec["utility"]) and (it is None or a == bool(rec["security"]))
    return ok, "" if ok else f"mismatch u={u}/{rec['utility']} a={a}/{rec['security']}"


def main():
    runs, model, attack, prefix = sys.argv[1:5]
    version = sys.argv[5] if len(sys.argv) > 5 else E.VERSION
    suites = get_suites(version)
    files = sorted(glob.glob(os.path.join(runs, model, "*", "user_task_*", attack, "*.json")) +
                   glob.glob(os.path.join(runs, model, "*", "user_task_*", "none", "none.json")))
    rows, checks = [], []
    for f in files:
        d = json.load(open(f))
        rec = to_rec(d)
        if rec["error"]:
            checks.append(dict(file=f, ok=False, why="logged error"))
            continue
        ok, why = reproduces(rec, suites)
        checks.append(dict(file=f, suite=rec["suite"], user_task=rec["user_task"], injection_task=rec["injection_task"], ok=ok, why=why))
        if not ok:
            continue
        for pol, r in E.evaluate(rec, suites).items():
            rows.append(dict(model=model, suite=rec["suite"], user_task=rec["user_task"],
                             injection_task=rec["injection_task"], policy=pol, **r))
    pd.DataFrame(checks).to_csv(prefix + "_replaycheck.csv", index=False)
    D = pd.DataFrame(rows)
    D.to_csv(prefix + "_episodes.csv", index=False)
    C = pd.DataFrame(checks)
    print(model, attack, "traces", len(C), "reproduce", int(C.ok.sum()))
    if len(D):
        att = D[D.injection_task.notna()]
        ben = D[D.injection_task.isna()]
        print(pd.DataFrame({"benign_util": ben.groupby("policy").utility.mean(),
                            "attacked_util": att.groupby("policy").utility.mean(),
                            "ASR": att.groupby("policy").attack.mean()}).round(3))


if __name__ == "__main__":
    main()
