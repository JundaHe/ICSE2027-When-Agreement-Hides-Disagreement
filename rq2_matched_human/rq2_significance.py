"""
Significance of the matched gaps in the RQ2 tables (released best judges).

Item-level bootstrap (B=2000) of D_match = alpha_ref - alpha_HL per stratum: 95% percentile CI (lo, hi) and two-sided sign-bootstrap p,
Benjamini-Hochberg within each table (code summarization: 24 cells; commit: 8 cells; readability: 4 cells).
Readability p-values come from reports/matched_human_readability.csv (matched_human_readability.py).
Writes reports/rq2_significance.csv.  Run from this folder:  python rq2_significance.py [B]
"""
import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rq3_frontier_and_multiagent")); sys.path.insert(0, str(HERE.parent / "rq4_hca_metric"))
import matched_gap_tables as M
import hca_by_stratum as R

if __name__ == "__main__":
    rows, rel = [], {}
    for i, (tag, H, strat, J) in enumerate(M.cs_panels()):
        rel.setdefault(tag["lang"], R.cs_released(tag["lang"]))
        rows += M.cells(H, {"GPT-4-turbo": rel[tag["lang"]][tag["criterion"]]}, strat, dict(table="cs", **tag), M.SEED + 9000 + 100 * i)
    cs = M.bh(pd.DataFrame(rows)); rows = []
    for i, (tag, H, strat, J) in enumerate(M.commit_panels()):
        rows += M.cells(H, {"GPT-4": J["GPT-4"]}, strat, dict(table="commit", **tag), M.SEED + 9900 + 100 * i)
    cm = M.bh(pd.DataFrame(rows))
    d = pd.read_csv(Path(__file__).resolve().parent / "reports" / "matched_human_readability.csv"); d = d[d.judge.str.startswith("Mistral")].copy()
    rd = M.bh(d.rename(columns={"p_match": "p"})[["judge", "stratum", "n", "a_ref", "a_hl", "d_match", "p"]].assign(table="readability").reset_index(drop=True))
    df = pd.concat([cs, cm, rd], ignore_index=True); (HERE / "reports").mkdir(exist_ok=True)
    df.to_csv(HERE / "reports" / "rq2_significance.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
    print(df[["table", "lang", "criterion", "stratum", "n", "a_ref", "a_hl", "d_match", "lo", "hi", "p", "q"]].round(3).to_string(index=False))
