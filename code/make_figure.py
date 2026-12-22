"""Draws fig_frontier.png from results/published_summary.csv and results/published_attribution.csv."""
from pathlib import Path
import pandas as pd, matplotlib.pyplot as plt, numpy as np
H = Path(__file__).resolve().parent.parent / "results"
S = pd.read_csv(H / "published_summary.csv"); A = pd.read_csv(H / "published_attribution.csv")
cols = {"none": "#7F7F7F", "span": "#1f4e79", "output": "#C0504D", "context": "#E1A23B"}
mk = {"none": "o", "span": "s", "output": "^", "context": "D"}
lab = {"none": "No policy", "span": "Span labels", "output": "Output labels", "context": "Context labels"}
models = [m for m in S.model.unique() if "-2024-05-13-" not in m]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"wspace": 0.38})
for p in cols:
    s = S[(S.policy == p) & S.model.isin(models)]
    a.scatter(s.asr * 100, s.benign_util * 100, c=cols[p], marker=mk[p], s=22, label=lab[p], zorder=3)
for m in models:
    s = S[S.model == m].set_index("policy")
    a.plot([s.loc[q, "asr"] * 100 for q in cols], [s.loc[q, "benign_util"] * 100 for q in cols], color="#D0D0D0", lw=0.6, zorder=1)
a.set_xlabel("Attack success rate (%)"); a.set_ylabel("Utility without attack (%)"); a.legend(frameon=False, fontsize=7, loc="lower right")
ceil = {"span": 0.990, "output": 0.619, "context": 0.381}; xs = np.arange(3)
b.bar(xs - 0.18, [ceil[p] * 100 for p in ceil], width=0.34, color="#BFBFBF", label="Ceiling (perfect agent)")
b.bar(xs + 0.18, A.set_index("policy").loc[list(ceil), "kept_share"] * 100, width=0.34, color=[cols[p] for p in ceil], label="Measured share kept")
b.set_xticks(xs); b.set_xticklabels(["Span", "Output", "Context"]); b.set_ylim(0, 110); b.set_ylabel("Tasks kept (%)"); b.legend(frameon=False, fontsize=7)
fig.savefig(Path(__file__).resolve().parent.parent / "fig_frontier.png", dpi=400, bbox_inches="tight")
