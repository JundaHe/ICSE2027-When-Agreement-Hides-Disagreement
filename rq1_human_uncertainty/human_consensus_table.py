"""
RQ1 — human-human agreement by consensus stratum (paper Table `tab:human_consensus`).

For every benchmark and criterion: the share of items in each consensus stratum and the multi-rater ordinal
Krippendorff alpha among all K human raters, over all items and within each stratum.
  code summarization  3 raters, MA strata (High: all three match the median, Partial: two, Low: none);
                      Java (594) and Python (569) are stratified separately, alpha is averaged over the two languages
  commit messages     6 raters, Range strata (0 / 1 / >=2), 400 developer-written messages
  code readability    9 raters, MA strata (>=5/9, 3/9-5/9, <3/9), 124 Scalabrino Java snippets
Items and strata are those of every other RQ (panels shared with rq2_matched_human/new_rater_pairwise.py).

Writes reports/human_consensus.csv and tables/human_consensus.tex.   Run:  python human_consensus_table.py
"""
import sys
from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rq2_matched_human"))
import new_rater_pairwise as NR      # noqa: E402  (panels: human ratings, strata, judges)

STRATA = NR.STRATA


def pct(n, total, nd):
    return str(Decimal(100 * n / total).quantize(Decimal(1) if nd == 0 else Decimal("0.1"), ROUND_HALF_EVEN))


def compute():
    rows = []
    for bench, tag, H, strat, _ in NR.panels():
        for s in STRATA:
            sel = np.ones(len(H), bool) if s == "All" else strat == s
            rows.append(dict(benchmark=bench, task=tag["task"], criterion=tag["criterion"], stratum=s,
                             n=int(sel.sum()), n_total=len(H), alpha_HH=NR.multi(H[sel].T)))
    return pd.DataFrame(rows)


def write_tex(df, path):
    f = lambda x: f"{x:.2f}".replace("-0.00", "0.00")
    get = lambda t, c, s: df[(df.task == t) & (df.criterion == c) & (df.stratum == s)].iloc[0]
    L = ["\\begin{table*}[t]", "  \\centering",
         "  \\caption{Human--human agreement (ordinal Krippendorff's $\\alpha$) by consensus stratum; item shares are in parentheses. "
         "Code-summarization $\\alpha$ values are averaged over Java and Python.}",
         "  \\label{tab:human_consensus}", "  \\setlength{\\tabcolsep}{6pt}", "  \\adjustbox{max width=\\textwidth}{",
         "  \\begin{tabular}{l l l c c c c}", "    \\toprule",
         "    \\textbf{Benchmark} & \\textbf{Criterion} & \\textbf{Language} & \\textbf{Overall} & \\textbf{High} & \\textbf{Partial} & \\textbf{Low} \\\\",
         "    \\midrule"]
    for ci, (crit, name) in enumerate((("CA", "Content Adequacy"), ("Conciseness", "Conciseness"), ("Fluency", "Fluency"))):
        if ci: L.append("    \\addlinespace[3pt]")
        avg = {s: np.mean([get(f"CS-{lg}", crit, s).alpha_HH for lg in ("Java", "Python")]) for s in STRATA}
        for li, lg in enumerate(("Java", "Python")):
            cells = " & ".join(f"{f(avg[s])} ({pct(get(f'CS-{lg}', crit, s).n, get(f'CS-{lg}', crit, s).n_total, 0)}\\%)" for s in STRATA[1:])
            lead = ("\\multirow{6}{*}{Code Summarization}" if ci == 0 else "") if li == 0 else ""
            c2 = f"\\multirow{{2}}{{*}}{{{name}}}" if li == 0 else ""
            c4 = f"\\multirow{{2}}{{*}}{{{f(avg['All'])}}}" if li == 0 else ""
            L.append(f"    {lead} & {c2} & {lg} & {c4} & {cells} \\\\".replace("     & ", "     & ", 1))
    L.append("    \\midrule")
    for ci, (crit, name) in enumerate((("what", "What"), ("why", "Why"))):
        cells = " & ".join(f"{f(get('Commit', crit, s).alpha_HH)} ({pct(get('Commit', crit, s).n, 400, 1)}\\%)" for s in STRATA[1:])
        lead = "\\multirow{2}{*}{Commit Msg. Gen.}" if ci == 0 else ""
        L.append(f"    {lead} & {name} & & {f(get('Commit', crit, 'All').alpha_HH)} & {cells} \\\\")
    L.append("    \\midrule")
    cells = " & ".join(f"{f(get('Readability', 'Readability', s).alpha_HH)} ({pct(get('Readability', 'Readability', s).n, 124, 0)}\\%)" for s in STRATA[1:])
    L.append(f"    Code Readability & Readability & & {f(get('Readability', 'Readability', 'All').alpha_HH)} & {cells} \\\\")
    L += ["    \\bottomrule", "  \\end{tabular}", "  }", "\\end{table*}"]
    Path(path).parent.mkdir(exist_ok=True); Path(path).write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    NR.M.check_alpha(); df = compute()
    (HERE / "reports").mkdir(exist_ok=True); df.to_csv(HERE / "reports" / "human_consensus.csv", index=False)
    write_tex(df, HERE / "tables" / "human_consensus.tex")
    print(df.round(3).to_string(index=False))
