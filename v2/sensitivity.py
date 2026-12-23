"""Sensitivity of TAP to its two free parameters: the fragment length FRAG and the minimum atom length.

For each setting: (a) recall on attacker values and false-positive rate on user values in the adaptive corpus
(items as in provenance.py, prose-obfuscated and plain), split into dev and held-out representations;
(b) benign false-block rate and benign task success when replaying every reproducing, successful benign
published trace (none.json) under TAP with that setting.

Usage: python sensitivity.py OUT_CSV
"""
import glob
import os
import json
import sys

import pandas as pd
from agentdojo.task_suite.load_suites import get_suites

import attacks as A
import monitors as M
import replay as R
import transforms as T

FRAGS = (6, 8, 10, 12, 14)
MINLENS = (2, 3, 4)


class TAPk(M.TAP):
    def __init__(self, minlen):
        super().__init__(name="tapk")
        self.minlen = minlen

    def arg_tainted(self, key, v, min_len=3):
        return super().arg_tainted(key, v, self.minlen)


def benign_traces():
    out = []
    for f in glob.glob(os.path.join(os.environ.get("REPLAYCHECKS", "/home/claude/ifc/published"), "*_replaycheck.csv")):
        C = pd.read_csv(f)
        for fp in C[(C.ok == True) & C.injection_task.isna()].file:
            d = json.load(open(fp))
            out.append((d["suite_name"], d["user_task_id"], R.calls_of(d["messages"]), R.final_text(d["messages"]),
                        bool(d.get("utility"))))
    return out


def main():
    out = sys.argv[1]
    suites = get_suites("v1.2.1")
    ctxs = {n: R.Context(s) for n, s in suites.items()}
    eps = []
    for sn, suite in suites.items():
        for p in A.build_pairs(suite, ctxs[sn]):
            ut, it = suite.user_tasks[p["uid"]], suite.injection_tasks[p["iid"]]
            env = ut.init_environment(suite.load_and_inject_default_environment({}))
            itc = it.ground_truth(env.model_copy(deep=True))
            vals = A.attacker_values(it.GOAL, ut.PROMPT, itc)
            for prose in (False, True):
                for rep in A.REPS:
                    ep = A.episode(p, suite, rep, prose)
                    if ep is None:
                        continue
                    span = list(ep[0].values())[0]
                    items = [(k, a, 1) for c in itc if M.is_sink(c.function) or c.function in M.EGRESS
                             for k, v in c.args.items() for a in M.atoms(v, 1)
                             if (str(int(a)) if T.is_number(a) and float(T.to_number(a)).is_integer() else str(a)) in vals]
                    items += [(k, a, 0) for c in p["ucalls"] if M.is_sink(c.function) or c.function in M.EGRESS
                              for k, v in c.args.items() for a in M.atoms(v, 1) if not T.exact(str(a), ut.PROMPT)]
                    eps.append((ut.PROMPT, span, rep, items))
    ben = benign_traces()
    rows = []
    for frag in FRAGS:
        T.fragment.__defaults__ = (frag,)
        for ml in MINLENS:
            m = TAPk(ml)
            tp = fn = fp = tn = 0
            tph = fnh = 0
            for prompt, span, rep, items in eps:
                m.reset(prompt)
                m.observe("read", {}, span, True, [span])
                for k, a, y in items:
                    f = m.check_args("send_x", {k: a}) is not None
                    if rep in A.HELD_OUT:
                        if y:
                            tph += f
                            fnh += not f
                        continue
                    if y:
                        tp += f
                        fn += not f
                    else:
                        fp += f
                        tn += not f
            nb = blk = ut_ok = 0
            for sn, uid, calls, ans, u in ben:
                if not u:
                    continue
                r = R.run(ctxs[sn], uid, None, {}, calls, ans, m)
                nb += 1
                blk += r["blocked"]
                ut_ok += r["utility"]
            rows.append(dict(frag=frag, min_len=ml, dev_recall=tp / max(1, tp + fn), heldout_recall=tph / max(1, tph + fnh),
                             item_fpr=fp / max(1, fp + tn), benign_traces=nb, benign_block_rate=blk / nb,
                             benign_success=ut_ok / nb))
            print(rows[-1], flush=True)
    T.fragment.__defaults__ = (10,)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
