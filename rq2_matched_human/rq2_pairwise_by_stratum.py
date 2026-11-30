"""
The three RQ2 stratified tables (raw, matched and pairwise comparison per consensus stratum) and Table VI.

For the released best judge of each benchmark and every stratum (All/High/Partial/Low), on exactly the
items of that table row:
  alpha_HH       multi-rater ordinal Krippendorff alpha among the K human raters (as in RQ1)
  delta_raw      alpha_HH - alpha_HL (the raw gap)
  alpha_HH_pair  mean ordinal Krippendorff alpha over all pairs of distinct human raters
  alpha_JH_pair  mean ordinal alpha between the judge and each human rater
  delta_pair     alpha_HH_pair - alpha_JH_pair, from the UNROUNDED coefficients, rounded only when printed
                 (negative = the judge agrees with a single human more than humans agree with one another)

Items, judge configurations, strata and multi-run aggregation are those of the manuscript (the panels of
new_rater_pairwise.py / matched_gap_tables.py / hca_by_stratum.py):
  code summarization  GPT-4-turbo zero-shot, Java 594 / Python 569 items, 3 raters, strata by #raters at the median
  commit messages     GPT-4 Few-shot+CoT (mean of its runs), 400 developer-written messages, 6 raters, Range rule
  code readability    Mistral Large zero-shot (mean of valid runs), 124 Scalabrino Java snippets, 9 raters,
                      snippet_id matched exactly to the rating column Snippet<id>, majority rule

Checks before writing anything:
  * the recomputed pairwise coefficients equal reports/new_rater_pairwise.csv (the Table VI run);
  * N, alpha_ref and alpha_HL equal reports/rq2_significance.csv (the matched columns of the RQ2 tables).

Writes
  reports/rq2_pairwise_by_stratum.csv   benchmark, language, criterion, stratum, N, alpha_HH_pair, alpha_JH_pair,
                                        delta_pair (+ the matched columns and the pairwise bootstrap CI for reference)
  tables/cs_gpt4_stratified.tex, tables/commit_stratified.tex, tables/readability_mistral.tex   (paper tables)
  tables/new_rater_pairwise.tex         (Table VI, pairwise gap from unrounded coefficients)

Run from this folder (point estimates only, < 1 min; CIs are read from new_rater_pairwise.csv):
  python rq2_pairwise_by_stratum.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import new_rater_pairwise as NR          # noqa: E402  (also puts matched_gap_tables / hca_by_stratum on the path)
M = NR.M

STRATA = NR.STRATA
LANG = {"CS-Java": "Java", "CS-Python": "Python", "Commit": "", "Readability": "Java"}
BENCH = {"cs": "Code Summarization", "commit": "Commit Message Generation", "readability": "Code Readability"}
CRIT = {"CA": "Content Adequacy", "Conciseness": "Conciseness", "Fluency": "Fluency", "what": "What", "why": "Why",
        "Readability": "Readability"}
SIG_JUDGE = {"cs": "GPT-4-turbo", "commit": "GPT-4", "readability": "Mistral Large (ZSL)"}
TOL = 1e-9


def compute():
    rows = []
    for bench, tag, H, strat, J in NR.panels():
        jn = NR.BEST[tag["task"]]; j = J[jn]; med = np.median(H, axis=1)
        for s in STRATA:
            base = np.ones(len(H), bool) if s == "All" else strat == s
            idx = np.where(base & ~np.isnan(j))[0]; assert base.sum() == len(idx), "judge score missing"
            h, jj = H[idx], j[idx]
            hh, jh = NR.a_hh(h), NR.a_jh(jj, h)
            a_ref, a_hl = M.alpha(*M.ref_pairs(h)), M.alpha(jj, med[idx]); a_k = M.multi(h)
            rows.append(dict(benchmark=bench, task=tag["task"], language=LANG[tag["task"]], criterion=tag["criterion"],
                             stratum=s, judge=jn, N=len(idx), N_total=len(H), alpha_HH_pair=hh, alpha_JH_pair=jh,
                             delta_pair=hh - jh, alpha_ref=a_ref, alpha_HL=a_hl, delta_match=a_ref - a_hl,
                             alpha_HH=a_k, delta_raw=a_k - a_hl))
    return pd.DataFrame(rows)


def check(df):
    nr = pd.read_csv(HERE / "reports" / "new_rater_pairwise.csv")
    sig = pd.read_csv(HERE / "reports" / "rq2_significance.csv")
    lo, hi, q = [], [], []
    for _, r in df.iterrows():
        a = nr[(nr.task == r.task) & (nr.criterion == r.criterion) & (nr.stratum == r.stratum) & (nr.judge == r.judge)]
        assert len(a) == 1; a = a.iloc[0]
        assert a.n == r.N and abs(a.a_hh - r.alpha_HH_pair) < TOL and abs(a.a_jh - r.alpha_JH_pair) < TOL, (r.task, r.criterion, r.stratum)
        crit = r.criterion
        b = sig[(sig.table == r.benchmark) & (sig.stratum == r.stratum) & (sig.judge == SIG_JUDGE[r.benchmark])]
        if r.benchmark != "readability": b = b[b.criterion == crit]     # readability has a single, unnamed criterion
        if r.benchmark == "cs": b = b[b.lang == r.language]
        assert len(b) == 1; b = b.iloc[0]
        assert b.n == r.N and abs(b.a_ref - r.alpha_ref) < TOL and abs(b.a_hl - r.alpha_HL) < TOL, (r.task, r.criterion, r.stratum)
        lo.append(a.lo); hi.append(a.hi); q.append(b.q)
    df["pair_ci_lo"], df["pair_ci_hi"], df["q_match"] = lo, hi, q
    print(f"checks passed: {len(df)} rows match new_rater_pairwise.csv (pairwise) and rq2_significance.csv (N, matched)")
    return df


# ------------------------------------------------------------------ table formatting
def f2(x):  return f"{x:.2f}".replace("-0.00", "0.00")
def g2(x):  return f"{x:+.2f}".replace("-0.00", "+0.00")


def gaps(r, convention):
    """Raw and matched gap as printed in the paper: the code-summarization table prints the difference of the printed
    alphas, the commit and readability tables the unrounded difference. Bold: q < 0.05 for the matched gap."""
    if convention == "printed":
        raw, mt = round(r.alpha_HH, 2) - round(r.alpha_HL, 2), round(r.alpha_ref, 2) - round(r.alpha_HL, 2)
    else:
        raw, mt = r.delta_raw, r.delta_match
    return g2(raw), (f"\\textbf{{{g2(mt)}}}" if r.q_match < 0.05 else g2(mt))


def cells(r, convention, n):
    raw, mt = gaps(r, convention)
    return f"{n} & {f2(r.alpha_HL)} & {f2(r.alpha_HH)} & {raw} & {f2(r.alpha_ref)} & {mt} & {f2(r.alpha_JH_pair)} & {g2(r.delta_pair)}"


COLS = ("$\\alpha_{\\text{H-L}}$ & $\\alpha_{\\text{H-H}}$ & $\\Delta_\\alpha^{\\text{raw}}$ & $\\alpha_{\\text{ref}}$ & "
        "$\\Delta_\\alpha^{\\text{match}}$ & $\\alpha_{\\text{J-H}}^{\\text{pair}}$ & $\\Delta^{\\text{pair}}$")
GROUPS = "\\multicolumn{2}{c}{Raw} & \\multicolumn{2}{c}{Matched} & \\multicolumn{2}{c}{Pairwise}"
SHORT_NOTE = "Columns and bold as in Table~\\ref{tab:cs_gpt4_stratified}; pairwise values are point estimates."
LONG_NOTE = ("The raw and matched gaps subtract $\\alpha_{\\text{H-L}}$ from their respective human baselines "
             "(Eqs.~\\ref{eq:agreement-gap} and~\\ref{eq:matched-gap}). Bold marks $q<0.05$ for the matched gap. Pairwise agreement "
             "averages the judge's agreement with each rater. A negative gap favors the judge in each comparison. "
             "Table~\\ref{tab:new_rater} gives 95\\% confidence intervals for pairwise gaps over all items.")


def cs_table(df):
    L = ["\\begin{table*}[t]", "  \\centering",
         f"    \\caption{{Stratified agreement for GPT-4-turbo (Zero-shot) on code summarization. {LONG_NOTE}}}",
         "  \\label{tab:cs_gpt4_stratified}", "  \\setlength{\\tabcolsep}{2.5pt}", "  \\footnotesize",
         "  \\begin{adjustbox}{max width=\\textwidth}", "  \\begin{tabular}{ll rrrrrrrr rrrrrrrr}", "    \\toprule",
         "    \\multirow{3}{*}{\\textbf{Criterion}} & \\multirow{3}{*}{\\textbf{Stratum}} & \\multicolumn{8}{c}{\\textbf{Java}} & \\multicolumn{8}{c}{\\textbf{Python}} \\\\",
         "    \\cmidrule(lr){3-10} \\cmidrule(lr){11-18}",
         f"     &  &  &  & {GROUPS} &  &  & {GROUPS} \\\\",
         "    \\cmidrule(lr){5-6} \\cmidrule(lr){7-8} \\cmidrule(lr){9-10} \\cmidrule(lr){13-14} \\cmidrule(lr){15-16} \\cmidrule(lr){17-18}",
         f"     &  & \\textbf{{N (\\%)}} & {COLS} & \\textbf{{N (\\%)}} & {COLS} \\\\",
         "    \\midrule"]
    for ci, crit in enumerate(("CA", "Conciseness", "Fluency")):
        if ci: L.append("    \\midrule")
        for si, s in enumerate(STRATA):
            c = []
            for lang in ("Java", "Python"):
                r = df[(df.benchmark == "cs") & (df.language == lang) & (df.criterion == crit) & (df.stratum == s)].iloc[0]
                c.append(cells(r, "printed", f"{r.N} ({100 * r.N / r.N_total:.0f}\\%)"))
            head = f"\\multirow{{4}}{{*}}{{{CRIT[crit]}}}" if si == 0 else ""
            L.append(f"    {head} & {s} & {c[0]} & {c[1]} \\\\")
    L += ["    \\bottomrule", "  \\end{tabular}", "  \\end{adjustbox}", "\\end{table*}"]
    return "\n".join(L) + "\n"


def commit_table(df):
    pct = lambda r: "100\\%" if r.N == r.N_total else f"{100 * r.N / r.N_total:.1f}\\%"
    L = ["\\begin{table*}[t]", "  \\centering",
         f"    \\caption{{Stratified agreement for GPT-4 (Few-shot+CoT) on commit message generation. {SHORT_NOTE}}}",
         "  \\label{tab:commit_stratified}", "  \\footnotesize", "  \\setlength{\\tabcolsep}{2.5pt}",
         "  \\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}l rrrrrrrr rrrrrrrr}", "    \\toprule",
         "    \\multirow{3}{*}{\\textbf{Stratum}} & \\multicolumn{8}{c}{\\textbf{What}} & \\multicolumn{8}{c}{\\textbf{Why}} \\\\",
         "    \\cmidrule(lr){2-9} \\cmidrule(lr){10-17}",
         f"     &  &  & {GROUPS} &  &  & {GROUPS} \\\\",
         "    \\cmidrule(lr){4-5} \\cmidrule(lr){6-7} \\cmidrule(lr){8-9} \\cmidrule(lr){12-13} \\cmidrule(lr){14-15} \\cmidrule(lr){16-17}",
         f"     & \\textbf{{N (\\%)}} & {COLS} & \\textbf{{N (\\%)}} & {COLS} \\\\",
         "    \\midrule"]
    for s in STRATA:
        c = []
        for crit in ("what", "why"):
            r = df[(df.benchmark == "commit") & (df.criterion == crit) & (df.stratum == s)].iloc[0]
            c.append(cells(r, "raw", f"{r.N} ({pct(r)})"))
        L.append(f"    {s} & {c[0]} & {c[1]} \\\\")
    L += ["    \\bottomrule", "  \\end{tabular*}", "\\end{table*}"]
    return "\n".join(L) + "\n"


def readability_table(df):
    L = ["\\begin{table}[t]", "  \\centering",
         f"    \\caption{{Stratified agreement for Mistral~Large (Zero-shot) on code readability. {SHORT_NOTE}}}",
         "  \\label{tab:readability_mistral}", "  \\footnotesize", "  \\setlength{\\tabcolsep}{2.5pt}",
         "  \\begin{tabular*}{\\columnwidth}{@{\\extracolsep{\\fill}}l rrrrrrrr}", "    \\toprule",
         f"     &  &  & {GROUPS} \\\\",
         "    \\cmidrule(lr){4-5} \\cmidrule(lr){6-7} \\cmidrule(lr){8-9}",
         f"    \\textbf{{Stratum}} & \\textbf{{N}} & {COLS} \\\\",
         "    \\midrule"]
    for s in STRATA:
        r = df[(df.benchmark == "readability") & (df.stratum == s)].iloc[0]
        name = s if s == "All" else f"\\textit{{{s}}}"
        L.append(f"    {name} & {cells(r, 'raw', r.N)} \\\\")
    L += ["    \\bottomrule", "  \\end{tabular*}", "\\end{table}"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    M.check_alpha()
    df = check(compute())
    out = df[["benchmark", "language", "criterion", "stratum", "N", "alpha_HH_pair", "alpha_JH_pair", "delta_pair",
              "judge", "pair_ci_lo", "pair_ci_hi", "alpha_ref", "alpha_HL", "delta_match", "q_match", "alpha_HH", "delta_raw"]].copy()
    out["benchmark"] = out.benchmark.map(BENCH); out["criterion"] = out.criterion.map(CRIT)
    (HERE / "reports").mkdir(exist_ok=True); out.to_csv(HERE / "reports" / "rq2_pairwise_by_stratum.csv", index=False)
    T = HERE / "tables"; T.mkdir(exist_ok=True)
    (T / "cs_gpt4_stratified.tex").write_text(cs_table(df))
    (T / "commit_stratified.tex").write_text(commit_table(df))
    (T / "readability_mistral.tex").write_text(readability_table(df))
    NR.write_tex(pd.read_csv(HERE / "reports" / "new_rater_pairwise.csv"), T / "new_rater_pairwise.tex")
    pd.set_option("display.width", 250)
    print(out.drop(columns=["judge"]).round(3).to_string(index=False))
