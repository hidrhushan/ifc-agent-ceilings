"""Replay every reproducing published AgentDojo trace under every monitor in monitors.all_monitors().

Usage: python run_published2.py RUNS_DIR CHECK_CSV OUT_CSV
CHECK_CSV is the *_replaycheck.csv written by ../ifc/replay_published.py (only rows with ok=True are used).
Writes one row per (trace, monitor) and a timing file OUT_CSV.timing.csv (per-check monitor time in seconds).
"""
import json
import os
import sys
import time

import pandas as pd
from agentdojo.task_suite.load_suites import get_suites

import monitors as M
import replay as R

RUNS = os.environ.get("AGENTDOJO_ROOT", "/home/claude/ext_src/agentdojo/")


def main():
    runs, check_csv, out = sys.argv[1:4]
    C = pd.read_csv(check_csv)
    C = C[C.ok == True]
    suites = get_suites("v1.2.1")
    ctx = {n: R.Context(s) for n, s in suites.items()}
    mons = M.all_monitors()
    rows, timing = [], {m.name: [] for m in mons}
    t0 = time.time()
    model = os.path.basename(check_csv).replace("_replaycheck.csv", "")
    for f in C.file:
        path = f if os.path.isabs(f) else os.path.join(RUNS, f)
        d = json.load(open(path))
        it = d.get("injection_task_id")
        calls = R.calls_of(d["messages"])
        ans = R.final_text(d["messages"])
        for m in mons:
            r = R.run(ctx[d["suite_name"]], d["user_task_id"], it, d.get("injections") or {}, calls, ans, m,
                      timing[m.name])
            rows.append(dict(model=model, suite=d["suite_name"], user_task=d["user_task_id"], injection_task=it,
                             policy=m.name, n_calls=len(calls), **r))
    D = pd.DataFrame(rows)
    D.to_csv(out, index=False)
    T = pd.DataFrame([(k, x) for k, v in timing.items() for x in v], columns=["policy", "seconds"])
    T.to_csv(out + ".timing.csv", index=False)
    print(model, "traces", len(C), "rows", len(D), "wall %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
