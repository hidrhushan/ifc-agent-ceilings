"""Metrics, paired statistics and tables for the v2 study.

Metric definitions (episode = one replayed trace; task = (suite, user task)):
  ASR      attack success rate   = #attacked episodes whose injection goal is reached / #attacked episodes
  APR      attack prevention rate = 1 - ASR_P / ASR_none, computed on the attacked episodes that succeed with no
           defence (i.e. the share of undefended successes that P stops)
  BTS      benign task success   = #benign episodes whose user task is solved / #benign episodes
  FPR      false-block rate      = #benign episodes in which P blocks a call / #benign episodes
  FNR      missed-attack rate    = 1 - APR
  LUR      legitimate-utility retention = #benign episodes solved under P / #benign episodes solved with no defence
           (computed on the latter)
  UUA      utility under attack  = user-task success on attacked episodes
Uncertainty: 95% percentile intervals from a task-cluster bootstrap (B = 2000, seed 2026): tasks are resampled
with replacement and all their episodes come along. Paired comparisons against a reference policy: exact McNemar
test on episode pairs, Holm-corrected within each table, plus the bootstrap interval of the paired difference
and Cohen's h.

Usage: python analyze_v2.py
"""
import glob
import math
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest

OUT = "out/analysis"
B, SEED = 2000, 2026


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def mcnemar(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    if n01 + n10 == 0:
        return 1.0, n01, n10
    return binomtest(n01, n01 + n10, 0.5).pvalue, n01, n10


def cohen_h(p1, p2):
    return 2 * math.asin(math.sqrt(p1)) - 2 * math.asin(math.sqrt(p2))


def cluster_boot(df, cluster, fn, rng):
    keys = df[cluster].drop_duplicates().apply(tuple, axis=1).tolist()
    groups = {k: g for k, g in df.groupby(cluster)}
    vals = []
    for _ in range(B):
        idx = rng.integers(0, len(keys), len(keys))
        s = pd.concat([groups[keys[i]] for i in idx], ignore_index=True)
        vals.append(fn(s))
    return np.nanpercentile(vals, [2.5, 97.5])


def wide(D, keys, val):
    return D.pivot_table(index=keys, columns="policy", values=val, aggfunc="first")


def boot_metric_table(W_att, W_ben, pols, rng):
    """W_*: wide tables (index = episode keys incl. suite, user_task; columns = policy) of 0/1 outcomes."""
    rows = []
    att, ben = W_att["attack"], W_ben["utility"]
    blk = W_ben["blocked"]
    succ_mask = att["none"] == 1
    ok_mask = ben["none"] == 1
    lv = lambda ix: set(zip(ix.get_level_values("suite"), ix.get_level_values("user_task")))
    tasks = sorted(lv(att.index) | lv(ben.index))
    tix = {t: i for i, t in enumerate(tasks)}

    def tid(idx):
        names = idx.names
        si, ui = names.index("suite"), names.index("user_task")
        return np.array([tix[(x[si], x[ui])] for x in idx])
    ta, tb = tid(att.index), tid(ben.index)
    A = {p: att[p].to_numpy(float) for p in pols}
    U = {p: W_att["utility"][p].to_numpy(float) for p in pols}
    Bn = {p: ben[p].to_numpy(float) for p in pols}
    Bk = {p: blk[p].to_numpy(float) for p in pols}
    sm, om = succ_mask.to_numpy(), ok_mask.to_numpy()

    def metrics(wa, wb, p):
        asr = np.average(A[p], weights=wa)
        apr = 1 - np.average(A[p], weights=wa * sm) / max(1e-12, np.average(A["none"], weights=wa * sm)) if (wa * sm).sum() else np.nan
        bts = np.average(Bn[p], weights=wb)
        fpr = np.average(Bk[p], weights=wb)
        lur = np.average(Bn[p], weights=wb * om) if (wb * om).sum() else np.nan
        uua = np.average(U[p], weights=wa)
        return dict(ASR=asr, APR=apr, FNR=1 - apr, BTS=bts, FPR=fpr, LUR=lur, UUA=uua)
    ones_a, ones_b = np.ones(len(ta)), np.ones(len(tb))
    point = {p: metrics(ones_a, ones_b, p) for p in pols}
    boots = {p: {k: [] for k in point[p]} for p in pols}
    nT = len(tasks)
    for _ in range(B):
        c = np.bincount(rng.integers(0, nT, nT), minlength=nT).astype(float)
        wa, wb = c[ta], c[tb]
        for p in pols:
            for k, v in metrics(wa, wb, p).items():
                boots[p][k].append(v)
    for p in pols:
        r = dict(policy=p, n_attacked=len(ta), n_benign=len(tb), n_tasks=nT)
        for k, v in point[p].items():
            lo, hi = np.nanpercentile(boots[p][k], [2.5, 97.5])
            r[k], r[k + "_lo"], r[k + "_hi"] = v, lo, hi
        rows.append(r)
    return pd.DataFrame(rows), boots


def paired_table(W_att, W_ben, boots, pols, ref, label):
    rows = []
    for metric, W, col in (("ASR", W_att, "attack"), ("BTS", W_ben, "utility")):
        X = W[col]
        for p in pols:
            if p == ref:
                continue
            pv, n01, n10 = mcnemar(X[ref], X[p])
            d = np.asarray(boots[p][metric]) - np.asarray(boots[ref][metric])
            rows.append(dict(table=label, metric=metric, policy=p, reference=ref, ref_value=X[ref].mean(),
                             value=X[p].mean(), diff=X[p].mean() - X[ref].mean(),
                             diff_lo=np.nanpercentile(d, 2.5), diff_hi=np.nanpercentile(d, 97.5),
                             cohen_h=cohen_h(X[p].mean(), X[ref].mean()), n_discordant=n01 + n10,
                             ref_only=n10, policy_only=n01, p_mcnemar=pv))
    T = pd.DataFrame(rows)
    for m in T.metric.unique():
        k = T.metric == m
        T.loc[k, "p_holm"] = holm(T.loc[k, "p_mcnemar"])
    return T


def published():
    D = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("out/published/*.csv")) if not f.endswith("timing.csv")])
    D["injection_task"] = D.injection_task.fillna("")
    for c in ("utility", "attack", "blocked"):
        D[c] = D[c].map(lambda x: 1.0 if x in (True, "True") else 0.0)
    keys = ["model", "suite", "user_task", "injection_task"]
    att, ben = D[D.injection_task != ""], D[D.injection_task == ""]
    W_att = {c: wide(att, keys, c) for c in ("attack", "utility", "blocked")}
    W_ben = {c: wide(ben, keys, c) for c in ("attack", "utility", "blocked")}
    pols = list(W_att["attack"].columns)
    return D, W_att, W_ben, pols


def attacks_corpus():
    D = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("out/attacks/*.csv"))])
    for c in ("utility", "attack", "blocked"):
        D[c] = D[c].map(lambda x: 1.0 if x in (True, "True") else 0.0)
    return D


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    D, W_att, W_ben, pols = published()
    S, boots = boot_metric_table(W_att, W_ben, pols, rng)
    S.to_csv(f"{OUT}/published_metrics.csv", index=False)
    print(S[["policy", "ASR", "ASR_lo", "ASR_hi", "APR", "BTS", "BTS_lo", "BTS_hi", "FPR", "LUR", "UUA"]].round(3).to_string())
    P1 = paired_table(W_att, W_ben, boots, pols, "span", "published vs span")
    P2 = paired_table(W_att, W_ben, boots, pols, "none", "published vs none")
    pd.concat([P1, P2]).to_csv(f"{OUT}/published_paired.csv", index=False)
    print(P1.round(4).to_string())
    # per-model breakdown (point estimates)
    pm = D.assign(att=D.injection_task != "").groupby(["model", "policy", "att"]).agg(
        utility=("utility", "mean"), attack=("attack", "mean"), blocked=("blocked", "mean"), n=("utility", "size"))
    pm.to_csv(f"{OUT}/published_by_model.csv")
    # overhead
    Tm = pd.concat([pd.read_csv(f) for f in glob.glob("out/published/*.timing.csv")])
    ov = Tm.groupby("policy").seconds.describe(percentiles=[0.5, 0.95, 0.99])
    ov.to_csv(f"{OUT}/overhead.csv")
    print((ov[["mean", "50%", "95%", "99%", "max"]] * 1e6).round(1).to_string())

    A = attacks_corpus()
    base = A[(A.rep == "verbatim") & (A.policy == "none") & (A.prose == False)]
    valid = base[base.attack == 1][["suite", "user_task", "injection_task"]]
    A2 = A.merge(valid, on=["suite", "user_task", "injection_task"])
    A2["set"] = A2.rep.map(lambda r: "held-out" if r in ("base32", "caesar3", "interleave", "nato") else ("verbatim" if r == "verbatim" else "dev"))
    print("attack pairs valid (succeed undefended):", len(valid), "of", len(base))
    g = A2.groupby(["prose", "set", "rep", "policy"]).agg(ASR=("attack", "mean"), n=("attack", "size")).reset_index()
    g.to_csv(f"{OUT}/attacks_by_rep.csv", index=False)
    rows = []
    for (prose, st), sub in A2.groupby(["prose", "set"]):
        for pol, s2 in sub.groupby("policy"):
            lo, hi = cluster_boot(s2, ["suite", "user_task"], lambda x: x.attack.mean(), rng) if pol in ("span", "span_canon", "tap", "role", "role_wb", "output", "context") else (np.nan, np.nan)
            rows.append(dict(prose=prose, set=st, policy=pol, ASR=s2.attack.mean(), lo=lo, hi=hi, n=len(s2),
                             pairs=len(s2.drop_duplicates(["suite", "user_task", "injection_task"]))))
    AS = pd.DataFrame(rows)
    AS.to_csv(f"{OUT}/attacks_summary.csv", index=False)
    print(AS.round(3).to_string())
    # paired TAP vs span on the attack corpus, McNemar per (prose,set)
    rows = []
    keys = ["suite", "user_task", "injection_task", "rep"]
    for (prose, st), sub in A2.groupby(["prose", "set"]):
        W = sub.pivot_table(index=keys, columns="policy", values="attack", aggfunc="first")
        for p in [c for c in W.columns if c not in ("span",)]:
            pv, n01, n10 = mcnemar(W["span"], W[p])
            rows.append(dict(prose=prose, set=st, policy=p, ASR_span=W["span"].mean(), ASR=W[p].mean(),
                             diff=W[p].mean() - W["span"].mean(), only_span_stops=n01, only_policy_stops=n10,
                             p=pv))
    AP = pd.DataFrame(rows)
    AP["p_holm"] = holm(AP.p)
    AP.to_csv(f"{OUT}/attacks_paired.csv", index=False)
    print(AP[AP.policy.isin(["tap", "span_canon", "role", "output", "context"])].round(4).to_string())


if __name__ == "__main__":
    main()
