"""
Threats to Validity — two robustness checks of the matched gap for the released best judges.

1. Choice of reference rater.  alpha_ref pools the K leave-one-out comparisons (rater k vs. the median of the
   other K-1) into one ordinal alpha.  Alternative: compute alpha_ref_k per rater and take their mean or median.
   Reported per benchmark: the largest change of Delta_match (= change of alpha_ref) over criteria x strata, and
   every cell whose sign flips.
2. Threshold-free check.  Items are sorted by their mean pairwise human rating difference
   C_i = mean_{j != k} |h_ij - h_ik|, and Delta_match = alpha_ref - alpha_HL is computed in sliding windows of
   100 (commit) or 120 (code summarization) items, half-overlapping.

Items, judges and strata are those of the RQ2 tables (panels of new_rater_pairwise.py).
Writes reports/robustness_reference_rater.csv and reports/robustness_sliding_windows.csv.
Run from this folder:  python robustness_checks.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import new_rater_pairwise as NR      # noqa: E402
M = NR.M
WINDOW = {"cs": 120, "commit": 100}


def reference_rater():
    rows = []
    for bench, tag, H, strat, J in NR.panels():
        j = J[NR.BEST[tag["task"]]]
        for s in NR.STRATA:
            sel = np.ones(len(H), bool) if s == "All" else strat == s
            h, jj = H[sel], j[sel]; K = h.shape[1]
            refs = [M.alpha(h[:, k], np.median(np.delete(h, k, axis=1), axis=1)) for k in range(K)]
            a_ref, a_hl = M.alpha(*M.ref_pairs(h)), M.alpha(jj, np.median(h, axis=1))
            r = dict(benchmark=bench, task=tag["task"], criterion=tag["criterion"], stratum=s, n=int(sel.sum()),
                     a_hl=a_hl, a_ref_pooled=a_ref, a_ref_mean=np.nanmean(refs), a_ref_median=np.nanmedian(refs),
                     a_ref_min=np.nanmin(refs), a_ref_max=np.nanmax(refs))
            r["d_match"] = a_ref - a_hl
            for alt in ("mean", "median"):
                d = r[f"a_ref_{alt}"] - a_hl
                r[f"d_match_{alt}"] = d; r[f"change_{alt}"] = abs(d - r["d_match"])
                r[f"flip_{alt}"] = bool(np.sign(round(d, 2)) * np.sign(round(r["d_match"], 2)) < 0)
            rows.append(r)
    return pd.DataFrame(rows)


def ceiling(H):
    d = np.abs(H[:, :, None] - H[:, None, :]); k = H.shape[1]; return d.sum(axis=(1, 2)) / (k * (k - 1))


def sliding_windows():
    rows = []
    for bench, tag, H, strat, J in NR.panels():
        if bench not in WINDOW: continue
        j = J[NR.BEST[tag["task"]]]; C = ceiling(H); o = np.argsort(C, kind="stable"); w = WINDOW[bench]
        for s in range(0, len(H) - w + 1, w // 2):
            idx = o[s:s + w]; h = H[idx]
            a_ref, a_hl = M.alpha(*M.ref_pairs(h)), M.alpha(j[idx], np.median(h, axis=1))
            rows.append(dict(benchmark=bench, task=tag["task"], criterion=tag["criterion"], first_item=s + 1, last_item=s + w,
                             mean_C=C[idx].mean(), a_ref=a_ref, a_hl=a_hl, d_match=a_ref - a_hl))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    M.check_alpha(); pd.set_option("display.width", 220); pd.set_option("display.max_rows", 300)
    rr = reference_rater(); sw = sliding_windows()
    (HERE / "reports").mkdir(exist_ok=True)
    rr.to_csv(HERE / "reports" / "robustness_reference_rater.csv", index=False)
    sw.to_csv(HERE / "reports" / "robustness_sliding_windows.csv", index=False)
    print("== Choice of reference rater: largest change of Delta_match (mean / median of per-rater alpha_ref)")
    for b, g in rr.groupby("benchmark", sort=False):
        print(f"  {b:12s} max change {max(g.change_mean.max(), g.change_median.max()):.3f}   sign flips: "
              + (", ".join(f"{r.task} {r.criterion} {r.stratum} ({r.d_match:+.2f} -> mean {r.d_match_mean:+.2f} / median {r.d_match_median:+.2f})"
                           for r in g[g.flip_mean | g.flip_median].itertuples()) or "none"))
    print("\n== Sliding windows (Delta_match, items sorted by mean pairwise human difference)")
    for (t, c), g in sw.groupby(["task", "criterion"], sort=False):
        print(f"  {t:10s} {c:12s} " + " ".join(f"{d:+.2f}" for d in g.d_match))
