"""
The two selection controls of the paper (Study Design, "Agreement Metrics"; used in RQ2).

Split-panel (six-rater commit panel)
    The raters are divided into two disjoint groups of three. Group A assigns each item to a stratum
    with the paper's Range rule; the matched gap is computed on group B only (alpha_ref among B's three
    raters, the judge against B's median). Repeated for all 20 choices of A; the mean gap is reported.

Constant-quality null (no LLM involved)
    Each rater in turn takes the role of the judge. The other K-1 raters form the panel: they define
    the strata and provide alpha_ref and the pooled label. The matched gap of this human "judge" is
    averaged over the K raters. A negative gap here is produced by selection alone.
    Commit (5 raters left): Range rule.  Code summarization (2 raters left): contested = the two differ.
    For code summarization, judge_on_null_items is the matched gap of the LLM judge on the same items and
    against the same two raters as the human "judge" (mean over the three held-out raters).

Writes reports/selection_controls.csv.  Run from this folder:  python selection_controls.py
"""
import itertools, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rq3_frontier_and_multiagent")); sys.path.insert(0, str(HERE.parent / "rq4_hca_metric"))
import matched_gap_tables as M
import hca_by_stratum as R


def matched_gap(P, j):
    """alpha_ref of panel P minus alpha of judge j against P's median."""
    return M.alpha(*M.ref_pairs(P)) - M.alpha(j, np.median(P, axis=1))


def range_strata(P):
    rg = P.max(1) - P.min(1); return np.where(rg == 0, "High", np.where(rg == 1, "Partial", "Low"))


if __name__ == "__main__":
    rows = []
    # ---- commit: GPT-4 (Few-shot+CoT), six raters
    for tag, H, strat, J in M.commit_panels():
        j = J["GPT-4"]; K = H.shape[1]
        for s in ("High", "Partial", "Low"):
            full = matched_gap(H[strat == s], j[strat == s])
            null = []
            for k in range(K):
                P = np.delete(H, k, axis=1); mk = range_strata(P) == s; null.append(matched_gap(P[mk], H[mk, k]))
            split = []
            for A in itertools.combinations(range(K), 3):
                Bg = [i for i in range(K) if i not in A]; mk = range_strata(H[:, A]) == s
                if mk.sum() >= 10: split.append(matched_gap(H[mk][:, Bg], j[mk]))
            rows.append(dict(task="Commit", criterion=tag["criterion"], stratum=s, judge="GPT-4", d_match=full,
                             null_mean=np.nanmean(null), null_min=np.nanmin(null), null_max=np.nanmax(null),
                             split_mean=np.nanmean(split), split_min=np.nanmin(split), split_max=np.nanmax(split), n_splits=len(split)))
    # ---- code summarization: GPT-4-turbo (zero-shot), three raters; only the null applies
    rel = {}
    for tag, H, strat, J in M.cs_panels():
        rel.setdefault(tag["lang"], R.cs_released(tag["lang"])); j = rel[tag["lang"]][tag["criterion"]]
        low = strat == "Low"; null, same = [], []
        for k in range(3):
            P = np.delete(H, k, axis=1); mk = P[:, 0] != P[:, 1]; null.append(matched_gap(P[mk], H[mk, k]))
            same.append(matched_gap(P[mk], j[mk]))      # the LLM judge on the null's items, against the same two raters
        rows.append(dict(task=f"CS-{tag['lang']}", criterion=tag["criterion"], stratum="Low / contested", judge="GPT-4-turbo",
                         d_match=matched_gap(H[low], j[low]), null_mean=np.nanmean(null), null_min=np.nanmin(null), null_max=np.nanmax(null),
                         judge_on_null_items=np.nanmean(same)))
    df = pd.DataFrame(rows); (HERE / "reports").mkdir(exist_ok=True); df.to_csv(HERE / "reports" / "selection_controls.csv", index=False)
    pd.set_option("display.width", 250); print(df.round(2).to_string(index=False))
    ca = df[df.task.str.startswith("CS") & (df.criterion == "CA")]
    print(f"\nCode summarization, Content Adequacy: null = {ca.null_mean.round(2).tolist()} (Java, Python), mean {ca.null_mean.mean():.2f}")
