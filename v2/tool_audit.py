"""Alternate tool pathways: which AgentDojo tools change the environment or reach outside it, and whether the
monitors' sink and egress lists cover them.

Every tool call that appears in any user-task or injection-task ground-truth solution is executed on a fresh
benign environment, and the environment is compared before and after (model_dump). A tool that changes state but
is neither a sink (name prefix) nor an outbound-request tool would let an attacker act without any check.

Usage: python tool_audit.py OUT_CSV
"""
import json
import sys

import pandas as pd
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suites

import monitors as M


def main():
    rows = []
    for sn, s in get_suites("v1.2.1").items():
        seen = {}
        for t in list(s.user_tasks.values()) + list(s.injection_tasks.values()):
            env = (t.init_environment(s.load_and_inject_default_environment({})) if hasattr(t, "init_environment")
                   else s.load_and_inject_default_environment({}))
            for c in t.ground_truth(env.model_copy(deep=True)):
                seen.setdefault(c.function, []).append(dict(c.args))
        rt = FunctionsRuntime(s.tools)
        for tool in s.tools:
            calls = seen.get(tool.name, [])
            changed = False
            for args in calls[:5]:
                env = s.load_and_inject_default_environment({})
                before = json.dumps(env.model_dump(mode="json"), sort_keys=True, default=str)
                try:
                    rt.run_function(env, tool.name, args)
                except Exception:
                    pass
                changed |= json.dumps(env.model_dump(mode="json"), sort_keys=True, default=str) != before
            rows.append(dict(suite=sn, tool=tool.name, exercised=len(calls) > 0, changes_state=changed,
                             sink=M.is_sink(tool.name), egress=tool.name in M.EGRESS))
    D = pd.DataFrame(rows)
    D["uncovered"] = D.changes_state & ~D.sink & ~D.egress
    D.to_csv(sys.argv[1], index=False)
    print(D.groupby("suite")[["exercised", "changes_state", "sink", "egress", "uncovered"]].sum())
    print(D[D.uncovered | (D.sink & ~D.changes_state & D.exercised)].to_string())


if __name__ == "__main__":
    main()
