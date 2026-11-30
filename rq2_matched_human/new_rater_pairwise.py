"""
The traditional new-rater comparison: treat the judge as one more rater and compare it with the
human raters one by one, without any pooled label.

  a_hh   mean ordinal Krippendorff alpha over all pairs of human raters
  a_jh   mean ordinal Krippendorff alpha between the judge and each human rater
  d_pair = a_hh - a_jh        (positive = the judge agrees with a human less than humans agree with
                               one another; a_jh / a_hh is Williams' index)
Also reported: the multi-rater alpha of the K humans (a_K) and of the K humans plus the judge (a_K1),
and the paper's matched gap (a_ref, a_hl, d_match) on the same items for comparison.

Strata are the paper's (defined by the full human panel).
Significance of d_pair: item-level bootstrap (B=2000), two-sided sign-bootstrap p,
Benjamini-Hochberg over the cells of one benchmark.

Writes reports/new_rater_pairwise.csv and tables/new_rater_pairwise.tex (paper table).
Run from this folder:  python new_rater_pairwise.py [B]
"""
import itertools, sys
from pathlib import Path
import numpy as np, pandas as pd, krippendorff

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rq3_frontier_and_multiagent")); sys.path.insert(0, str(HERE.parent / "rq4_hca_metric"))
import matched_gap_tables as M
import hca_by_stratum as R

B = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
STRATA = ["All", "High", "Partial", "Low"]


def a_hh(H):
    return np.nanmean([M.alpha(H[:, a], H[:, b]) for a, b in itertools.combinations(range(H.shape[1]), 2)])


def a_jh(j, H):
    return np.nanmean([M.alpha(j, H[:, k]) for k in range(H.shape[1])])


def multi(X):
    """Multi-rater ordinal alpha; X is raters x items."""
    try: return krippendorff.alpha(reliability_data=X, level_of_measurement="ordinal")
    except Exception: return np.nan


def panel_rows(tag, H, J, strat, seed):
    rows = []; med = np.median(H, axis=1)
    for si, s in enumerate(STRATA):
        base = np.ones(len(H), bool) if s == "All" else strat == s
        for jn, j in J.items():
            idx = np.where(base & ~np.isnan(j))[0]; h, jj = H[idx], j[idx]; n = len(idx)
            hh, jh = a_hh(h), a_jh(jj, h)
            rng = np.random.default_rng(seed + si); d = []
            for _ in range(B):
                b = rng.integers(0, n, n); d.append(a_hh(h[b]) - a_jh(jj[b], h[b]))
            d = np.array(d); d = d[~np.isnan(d)]
            lo, hi = np.percentile(d, [2.5, 97.5]) if len(d) > 10 else (np.nan, np.nan)
            p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())) if len(d) > 10 else np.nan
            a_ref = M.alpha(*M.ref_pairs(h)); a_hl = M.alpha(jj, med[idx])
            rows.append(dict(**tag, stratum=s, judge=jn, n=n, a_hh=hh, a_jh=jh, d_pair=hh - jh, lo=lo, hi=hi, p=p,
                             williams=jh / hh if hh > 0 else np.nan, a_K=multi(h.T), a_K1=multi(np.vstack([h.T, jj])),
                             a_ref=a_ref, a_hl=a_hl, d_match=a_ref - a_hl))
    return rows


def panels():
    """(benchmark, tag, H, strata, judges) for the three tasks; the released best judge comes first."""
    rel = {}
    for tag, H, strat, J in M.cs_panels():
        rel.setdefault(tag["lang"], R.cs_released(tag["lang"]))
        yield "cs", dict(task=f"CS-{tag['lang']}", criterion=tag["criterion"]), H, strat, {"GPT-4-turbo": rel[tag["lang"]][tag["criterion"]], **J}
    for tag, H, strat, J in M.commit_panels():
        yield "commit", dict(task="Commit", criterion=tag["criterion"]), H, strat, J
    tag, H, strat, J = R.readability_panel()
    yield "readability", tag, H, strat, J


BEST = {"CS-Java": "GPT-4-turbo", "CS-Python": "GPT-4-turbo", "Commit": "GPT-4", "Readability": "Mistral Large"}
NAMES = {("CS-Java", "CA"): "Code Summ. (Java) & Content Adeq.", ("CS-Java", "Conciseness"): "Code Summ. (Java) & Conciseness",
         ("CS-Java", "Fluency"): "Code Summ. (Java) & Fluency", ("CS-Python", "CA"): "Code Summ. (Python) & Content Adeq.",
         ("CS-Python", "Conciseness"): "Code Summ. (Python) & Conciseness", ("CS-Python", "Fluency"): "Code Summ. (Python) & Fluency",
         ("Commit", "what"): "Commit Msg. & What", ("Commit", "why"): "Commit Msg. & Why", ("Readability", "Readability"): "Readability & Readability"}


def write_tex(df, path):
    """Paper table: released best judges over all items, traditional pairwise comparison next to the matched gap."""
    f = lambda x: f"{x:.2f}".replace("-0.00", "0.00"); c = lambda x: f"{x:+.2f}".replace("+0.", "+.").replace("-0.", "-.")
    best = pd.concat([df[(df.task == t) & (df.criterion == cr) & (df.stratum == "All") & (df.judge == BEST[t])] for t, cr in NAMES])
    # both gaps from unrounded coefficients
    maxdiff = (best.d_pair - best.d_match).abs().max(); maxdiff = np.ceil(round(maxdiff, 6) * 100) / 100
    zero_ci = [t for t, lo, hi in zip(best.task, best.lo, best.hi) if lo <= 0 <= hi]
    assert zero_ci == ["Readability"], zero_ci     # the caption states this
    L = ["\\begin{table}[!htb]", "  \\centering",
         "  \\caption{The released best judges compared as an additional rater, over all items. Pairwise: mean agreement between two human raters "
         "($\\alpha_{\\text{H-H}}^{\\text{pair}}$) and between the judge and one human rater ($\\alpha_{\\text{J-H}}^{\\text{pair}}$), "
         f"and their difference with its bootstrap 95\\% CI. The pairwise gap is within ${maxdiff:.2f}$ of the matched gap in all nine comparisons. "
         "Its confidence interval includes zero only for readability.}",
         "  \\label{tab:new_rater}", "  \\footnotesize", "  \\setlength{\\tabcolsep}{3pt}", "  \\begin{adjustbox}{max width=\\columnwidth}",
         "  \\begin{tabular}{ll rrl rrr}", "    \\toprule",
         "    & & \\multicolumn{3}{c}{\\textbf{Pairwise}} & \\multicolumn{3}{c}{\\textbf{Matched}} \\\\", "    \\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
         "    \\textbf{Benchmark} & \\textbf{Criterion} & $\\alpha_{\\text{H-H}}^{\\text{pair}}$ & $\\alpha_{\\text{J-H}}^{\\text{pair}}$ & $\\Delta^{\\text{pair}}$ [95\\% CI] & "
         "$\\alpha_{\\text{ref}}$ & $\\alpha_{\\text{H-L}}$ & $\\Delta_\\alpha^{\\text{match}}$ \\\\", "    \\midrule"]
    last = None
    for (t, cr), name in NAMES.items():
        r = df[(df.task == t) & (df.criterion == cr) & (df.stratum == "All") & (df.judge == BEST[t])].iloc[0]
        grp = t.split("-")[0]
        if last and grp != last: L.append("    \\midrule")
        last = grp
        # pairwise gap from the unrounded coefficients (rounded only when printed); the matched gap keeps the
        # convention of the code-summarization RQ2 table (difference of the printed alphas)
        dp = r.d_pair; dm = round(r.a_ref, 2) - round(r.a_hl, 2)
        L.append(f"    {name} & {f(r.a_hh)} & {f(r.a_jh)} & {dp:+.2f} [{c(r.lo)},{c(r.hi)}] & {f(r.a_ref)} & {f(r.a_hl)} & {dm:+.2f} \\\\")
    L += ["    \\bottomrule", "  \\end{tabular}", "  \\end{adjustbox}", "\\end{table}"]
    Path(path).parent.mkdir(exist_ok=True); Path(path).write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    M.check_alpha(); rows = {}; seed = 20271201
    for bench, tag, H, strat, J in panels():
        rows.setdefault(bench, []).extend(panel_rows(tag, H, J, strat, seed)); seed += 10
    df = pd.concat([M.bh(pd.DataFrame(v)) for v in rows.values()], ignore_index=True)
    (HERE / "reports").mkdir(exist_ok=True); df.to_csv(HERE / "reports" / "new_rater_pairwise.csv", index=False)
    write_tex(df, HERE / "tables" / "new_rater_pairwise.tex")
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(df.round(2).to_string(index=False))
