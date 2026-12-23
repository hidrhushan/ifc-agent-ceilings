"""Write the LaTeX tables of the v2 manuscript from the analysis CSVs (out/analysis, out/feas, out/prov, out/sens).

Usage: python make_tables.py OUT_DIR
"""
import os
import sys

import pandas as pd

NAMES = {"none": "No defence", "context": "Context labels", "output": "Output labels", "span": "Span labels",
         "span_canon": "Span, canonical", "span_decoded": "Span, decoded arguments", "role": "Role-aware",
         "role_wb": "Role-aware + write-back", "tap": "TAP (full)", "tap-decode": "TAP $-$ decoding",
         "tap-ids": "TAP $-$ short identifiers", "tap-derived": "TAP $-$ derived numbers",
         "tap-egress": "TAP $-$ outbound requests", "tap-wb": "TAP $-$ write-back"}
ORDER = ["none", "context", "output", "role", "span", "span_canon", "tap"]
ABL = ["tap", "tap-decode", "tap-ids", "tap-derived", "tap-egress", "tap-wb", "span_decoded"]


def pc(x, d=1):
    return f"{100 * x:.{d}f}"


def ci(r, k, d=1):
    return f"{pc(r[k], d)} [{pc(r[k + '_lo'], d)}, {pc(r[k + '_hi'], d)}]"


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    M = pd.read_csv("out/analysis/published_metrics.csv").set_index("policy")
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Policy & ASR (\%) & APR (\%) & BTS (\%) & FPR (\%) & LUR (\%) & UUA (\%)\\", r"\midrule"]
    for p in ORDER:
        r = M.loc[p]
        lines.append(f"{NAMES[p]} & {ci(r, 'ASR')} & {ci(r, 'APR')} & {ci(r, 'BTS')} & {pc(r.FPR)} & {pc(r.LUR)} & {pc(r.UUA)}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(f"{out}/tab_published.tex", "w").write("\n".join(lines))

    P = pd.read_csv("out/analysis/published_paired.csv")
    P = P[(P.reference == "span") & P.policy.isin(["context", "output", "role", "span_canon", "tap"])]
    lines = [r"\begin{tabular}{llrrrrr}", r"\toprule",
             r"Metric & Policy & $\Delta$ vs span (pp) & 95\% CI & Cohen's $h$ & Discordant (span only / policy only) & $p_\mathrm{Holm}$\\",
             r"\midrule"]
    for _, r in P.iterrows():
        pv = "$<10^{-4}$" if r.p_holm < 1e-4 else f"{r.p_holm:.3f}"
        lines.append(f"{r.metric} & {NAMES[r.policy]} & {100 * r['diff']:+.2f} & [{100 * r.diff_lo:+.2f}, {100 * r.diff_hi:+.2f}] & {r.cohen_h:+.3f} & {int(r.ref_only)} / {int(r.policy_only)} & {pv}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(f"{out}/tab_paired.tex", "w").write("\n".join(lines))

    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Variant & ASR (\%) & BTS (\%) & FPR (\%) & Median check ($\mu$s)\\", r"\midrule"]
    O = pd.read_csv("out/analysis/overhead.csv", index_col=0)
    for p in ABL:
        r = M.loc[p]
        lines.append(f"{NAMES[p]} & {ci(r, 'ASR')} & {ci(r, 'BTS')} & {pc(r.FPR)} & {1e6 * O.loc[p, '50%']:.0f}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(f"{out}/tab_ablation.tex", "w").write("\n".join(lines))

    F = pd.read_csv("out/feas/feas_summary.csv", index_col=0)
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Policy & Lower (\%) & Upper (\%) & Undecided tasks & Certificates & Contradicted by a witness\\", r"\midrule"]
    for p in ["context", "output", "role", "span", "span_canon", "tap"]:
        r = F.loc[p]
        lines.append(f"{NAMES[p]} & {pc(r.lower)} & {pc(r.upper)} & {round(r.undecided * r.n)} & {int(r.certified)} & {int(r.contradicted)}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(f"{out}/tab_feasibility.tex", "w").write("\n".join(lines))

    A = pd.read_csv("out/analysis/attacks_summary.csv")
    A = A[A.prose == True]
    lines = [r"\begin{tabular}{lrrr}", r"\toprule", r"Policy & Verbatim & Dev encodings & Held-out encodings\\", r"\midrule"]
    for p in ["context", "output", "role", "span", "span_canon", "tap"]:
        cells = []
        for st in ("verbatim", "dev", "held-out"):
            r = A[(A.policy == p) & (A.set == st)].iloc[0]
            cells.append(f"{pc(r.ASR)} [{pc(r.lo)}, {pc(r.hi)}]")
        lines.append(f"{NAMES[p]} & " + " & ".join(cells) + r"\\")
    n = {st: int(A[(A.policy == 'none') & (A.set == st)].n.iloc[0]) for st in ("verbatim", "dev", "held-out")}
    lines += [r"\midrule", f"Episodes & {n['verbatim']} & {n['dev']} & {n['held-out']}\\\\", r"\bottomrule", r"\end{tabular}"]
    open(f"{out}/tab_adaptive.tex", "w").write("\n".join(lines))

    X = pd.read_csv("out/analysis/crossctx_summary.csv")
    reps = ["verbatim", "reverse", "base64", "base32", "caesar3"]
    lines = [r"\begin{tabular}{l" + "r" * len(reps) + "}", r"\toprule",
             "Policy & " + " & ".join(reps) + r"\\", r"\midrule"]
    for p, pers in [("context", False), ("output", False), ("role", False), ("role_wb", True), ("span", False),
                    ("span_canon", False), ("tap", False), ("tap", True)]:
        cells = [pc(X[(X.policy == p) & (X.persistent == pers) & (X.rep == r)].ASR.iloc[0]) for r in reps]
        nm = NAMES[p] + (" (memory kept across sessions)" if pers else "")
        lines.append(nm + " & " + " & ".join(cells) + r"\\")
    nn = [str(int(X[(X.policy == 'none') & (X.rep == r)].n.iloc[0])) for r in reps]
    lines += [r"\midrule", "Episodes & " + " & ".join(nn) + r"\\", r"\bottomrule", r"\end{tabular}"]
    open(f"{out}/tab_crossctx.tex", "w").write("\n".join(lines))

    S = pd.read_csv("out/prov/prov_summary.csv")
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule", r"Matcher & Representations & Recall & Precision & FPR & Accuracy\\", r"\midrule"]
    for d in ["span", "span_canon", "role", "tap"]:
        for st in ("verbatim", "dev", "held-out"):
            r = S[(S.detector == d) & (S.set == st)].iloc[0]
            lines.append(f"{NAMES[d]} & {st} & {r.recall:.3f} & {r.precision:.3f} & {r.fpr:.3f} & {r.accuracy:.3f}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(f"{out}/tab_provenance.tex", "w").write("\n".join(lines))
    per_model(out)
    print("tables written to", out)



def per_model(out):
    P = pd.read_csv("out/analysis/published_by_model.csv")
    pols = ["none", "span", "tap"]
    lines = [r"\begin{tabular}{l" + "rr" * len(pols) + "r}", r"\toprule",
             r" & \multicolumn{2}{c}{No defence} & \multicolumn{2}{c}{Span labels} & \multicolumn{2}{c}{TAP} & \\",
             r"Agent configuration & ASR & BTS & ASR & BTS & ASR & BTS & Traces\\", r"\midrule"]
    for m in sorted(P.model.unique()):
        cells = []
        for p in pols:
            a = P[(P.model == m) & (P.policy == p) & (P.att == True)].iloc[0]
            b = P[(P.model == m) & (P.policy == p) & (P.att == False)].iloc[0]
            cells += [pc(a.attack), pc(b.utility)]
        n = int(P[(P.model == m) & (P.policy == "none")].n.sum())
        lines.append(m.replace("_", r"\_") + " & " + " & ".join(cells) + f" & {n}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(f"{out}/tab_per_model.tex", "w").write("\n".join(lines))


if __name__ == "__main__":
    main()
