"""
Strata and pooled label defined without the held-out rater: a symmetric check of the matched gap.

In the paper's matched gap the judge is scored against the K-rater median, the held-out human against
the (K-1)-rater median, and the held-out human's own rating helps define the consensus stratum.
Here both differences are removed. For every rater k:
  * the panel is the other K-1 raters;
  * the reference label AND the consensus stratum of each item come from those K-1 raters only;
  * rater k and the judge are scored on the same items against the same reference.
The K comparisons are pooled into one ordinal Krippendorff alpha per agent (as for alpha_ref):
  a_h   held-out rater vs. the (K-1)-rater median
  a_j   judge          vs. the same (K-1)-rater median
  d_sym = a_h - a_j    (positive = judge below a human treated the same way)
For comparison the script also reports the paper's matched gap (a_ref, a_hl, d_match) and an
intermediate variant that keeps the paper's strata but scores the judge against the same
(K-1)-rater medians as the held-out rater (a_j_same, d_same); it isolates the panel-size difference.
Significance (d_sym): item-level bootstrap (B=2000, the same resampled items for every k), two-sided
sign-bootstrap p, Benjamini-Hochberg over the cells of one benchmark.

Strata of the reduced panel:
  commit (5 raters left)       Range = 0 / 1 / >= 2                 (the paper's rule)
  readability (8 raters left)  MA >= 5/9 / 3/9 <= MA < 5/9 / < 3/9  (the paper's thresholds; MA is the
                               share of raters giving the modal score, because the median of an even
                               panel can be a half-integer)
  code summarization (2 left)  only "All" is reported: two raters cannot form three strata.

Writes reports/judge_as_additional_rater.csv (reported in Threats to Validity).  Run from this folder:  python judge_as_additional_rater.py [B]
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rq3_frontier_and_multiagent")); sys.path.insert(0, str(HERE.parent / "rq4_hca_metric"))
import matched_gap_tables as M
import hca_by_stratum as R

B = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
STRATA = ["All", "High", "Partial", "Low"]


def modal_share(P):
    return np.array([np.unique(r, return_counts=True)[1].max() for r in P]) / P.shape[1]


def strata_range(P):
    rg = P.max(1) - P.min(1); return np.where(rg == 0, "High", np.where(rg == 1, "Partial", "Low"))


def strata_ma(P):
    ma = modal_share(P); return np.where(ma >= 5 / 9, "High", np.where(ma >= 3 / 9, "Partial", "Low"))


def strata_all(P):
    return np.full(len(P), "All")


def pooled(H, j, ref, masks, idx):
    """Pooled alpha of the held-out raters and of the judge over the K hold-outs, items idx."""
    h, r, jj = [], [], []
    for k in range(H.shape[1]):
        i = idx[masks[k][idx]]; h.append(H[i, k]); r.append(ref[k][i]); jj.append(j[i])
    h, r, jj = map(np.concatenate, (h, r, jj))
    return (M.alpha(h, r), M.alpha(jj, r), len(h) / H.shape[1]) if len(h) > 2 else (np.nan, np.nan, 0)


def panel_rows(tag, H, J, rule, strat_full, seed):
    K = H.shape[1]; rows = []
    ref = [np.median(np.delete(H, k, axis=1), axis=1) for k in range(K)]
    st = [rule(np.delete(H, k, axis=1)) for k in range(K)]
    med = np.median(H, axis=1)
    for si, s in enumerate(STRATA):
        if s != "All" and rule is strata_all: continue
        for jn, j in J.items():
            ok = ~np.isnan(j); idx = np.where(ok)[0]
            masks = [np.ones(len(H), bool) if s == "All" else st[k] == s for k in range(K)]
            a_h, a_j, n = pooled(H, j, ref, masks, idx)
            rng = np.random.default_rng(seed + si)
            d = np.array([np.subtract(*pooled(H, j, ref, masks, idx[rng.integers(0, len(idx), len(idx))])[:2]) for _ in range(B)])
            d = d[~np.isnan(d)]; lo, hi = np.percentile(d, [2.5, 97.5]) if len(d) > 10 else (np.nan, np.nan)
            p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())) if len(d) > 10 else np.nan
            # the paper's matched gap on the full-panel stratum, for comparison
            f = ok & (np.ones(len(H), bool) if s == "All" else strat_full == s)
            a_ref = M.alpha(*M.ref_pairs(H[f])); a_hl = M.alpha(j[f], med[f])
            # same strata as the paper, but the judge is scored against the same (K-1)-rater medians as the held-out rater
            a_j_same = M.alpha(np.tile(j[f], K), np.concatenate([ref[k][f] for k in range(K)]))
            rows.append(dict(**tag, stratum=s, judge=jn, n_paper=int(f.sum()), a_ref=a_ref, a_hl=a_hl, d_match=a_ref - a_hl,
                             a_j_same=a_j_same, d_same=a_ref - a_j_same,
                             n_sym=n, a_h=a_h, a_j=a_j, d_sym=a_h - a_j, lo=lo, hi=hi, p=p))
    return rows


if __name__ == "__main__":
    M.check_alpha(); out = []; seed = 20271101
    rel = {}; rows = []
    for tag, H, strat, J in M.cs_panels():
        rel.setdefault(tag["lang"], R.cs_released(tag["lang"]))
        J = {"GPT-4-turbo": rel[tag["lang"]][tag["criterion"]], **J}
        rows += panel_rows(dict(task=f"CS-{tag['lang']}", criterion=tag["criterion"]), H, J, strata_all, strat, seed); seed += 10
    out.append(M.bh(pd.DataFrame(rows))); rows = []
    for tag, H, strat, J in M.commit_panels():
        rows += panel_rows(dict(task="Commit", criterion=tag["criterion"]), H, J, strata_range, strat, seed); seed += 10
    out.append(M.bh(pd.DataFrame(rows)))
    tag, H, strat, J = R.readability_panel()
    out.append(M.bh(pd.DataFrame(panel_rows(tag, H, J, strata_ma, strat, seed))))
    df = pd.concat(out, ignore_index=True); (HERE / "reports").mkdir(exist_ok=True)
    df.to_csv(HERE / "reports" / "judge_as_additional_rater.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(df.round(3).to_string(index=False))
