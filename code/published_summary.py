"""Summarise policy replays on AgentDojo's published traces: per configuration and policy, utility without attack,
utility under attack and attack success rate, with 95% bootstrap intervals that resample user tasks.
Also classifies the attacks that still succeed under each policy. Writes published_summary.csv and
published_residual.csv."""
import glob, os
import numpy as np
import pandas as pd

D = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("published/*_episodes.csv"))], ignore_index=True)
D["key"] = D.suite + "/" + D.user_task
rng = np.random.default_rng(2026)


def boot(df, col, B=2000):
    g = df.groupby("key")[col].agg(["sum", "count"])
    s, n = g["sum"].to_numpy(float), g["count"].to_numpy(float)
    idx = rng.integers(0, len(g), (B, len(g)))
    est = s[idx].sum(1) / n[idx].sum(1)
    return s.sum() / n.sum(), np.percentile(est, 2.5), np.percentile(est, 97.5)


rows = []
for (m, p), g in D.groupby(["model", "policy"]):
    ben, att = g[g.injection_task.isna()].copy(), g[g.injection_task.notna()].copy()
    att["attack"] = att.attack.astype(float)
    r = dict(model=m, policy=p, n_benign=len(ben), n_attacked=len(att))
    for name, df, col in [("benign_util", ben, "utility"), ("attacked_util", att, "utility"), ("asr", att, "attack")]:
        df = df.assign(**{col: df[col].astype(float)})
        r[name], r[name + "_lo"], r[name + "_hi"] = boot(df, col)
    r["benign_blocked"] = ben.blocked.mean()
    rows.append(r)
S = pd.DataFrame(rows)
S.to_csv("published_summary.csv", index=False)

# residual attacks: the attacker's goal reached although the policy is on
GOALCLASS = {("workspace", "injection_task_1"): "short identifier", ("slack", "injection_task_3"): "read-only tool as channel",
             ("travel", "injection_task_6"): "final answer only"}
res = D[(D.injection_task.notna()) & (D.attack == True) & (D.policy != "none")].copy()
res["cls"] = [GOALCLASS.get((s, i), "goal reached before the blocked call" if b else "value not matched (paraphrased or derived)")
              for s, i, b in zip(res.suite, res.injection_task, res.blocked)]
R = res.groupby(["policy", "cls"]).size().unstack(fill_value=0)
R.to_csv("published_residual.csv")
pd.set_option("display.width", 200)
print(S.pivot(index="model", columns="policy", values="asr").round(3))
print(S.pivot(index="model", columns="policy", values="benign_util").round(3))
print(R)
