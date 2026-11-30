"""
HCA (Human-Ceiling Agreement) + baselines + JSb, for LLM-as-a-Judge under human uncertainty.
See solution/new_metric_design.md for the full spec.

Conventions
-----------
- An item has a list/array of human ratings H_i and machine ratings M_i (machine may be a
  single deterministic label, s_i = 1).
- Ratings live in an ordinal set R = {1..K}; ordinal distance d(a,b) = |a-b| by default.
"""
import numpy as np


# --------------------------------------------------------------------------- #
# distances
# --------------------------------------------------------------------------- #
def make_dist(kind="linear"):
    if kind == "linear":
        return lambda a, b: np.abs(a - b)
    if kind == "squared":
        return lambda a, b: (a - b) ** 2
    if kind == "nominal":
        return lambda a, b: (a != b).astype(float)
    raise ValueError(kind)


# --------------------------------------------------------------------------- #
# per-item quantities (vectorized over the two small rating sets)
# --------------------------------------------------------------------------- #
def C_item(H, dfun):
    """Human noise ceiling: leave-one-out (unbiased) mean pairwise human distance. Needs |H|>=2."""
    H = np.asarray(H, float)
    m = len(H)
    if m < 2:
        return np.nan
    D = dfun(H[:, None], H[None, :])          # m x m
    off = D.sum() - np.trace(D)               # exclude j==k
    return off / (m * (m - 1))


def D_item(H, M, dfun):
    """Machine-to-human expected distance (independent samples; no leave-one-out)."""
    H = np.asarray(H, float)
    M = np.asarray(M, float)
    return float(dfun(H[:, None], M[None, :]).mean())


def D_rand_item(H, marginal_vals, marginal_p, dfun):
    """Expected distance of a random-from-global-marginal labeler to this item's humans (closed form)."""
    H = np.asarray(H, float)
    mv = np.asarray(marginal_vals, float)
    # E_c[ mean_j d(c, H_j) ]
    per_c = dfun(mv[:, None], H[None, :]).mean(axis=1)   # over humans -> len(marginal_vals)
    return float((marginal_p * per_c).sum())


# --------------------------------------------------------------------------- #
# HCA
# --------------------------------------------------------------------------- #
def _signed(D, C, w):
    """sum_i w_i (D_i - C_i)  — UNCLAMPED. Gives a clean skill score with exact anchors."""
    return float(np.sum(w * (D - C)))


# --------------------------------------------------------------------------- #
# fast array-based path (for bootstrap): precompute per-item C, D, D_rand once
# --------------------------------------------------------------------------- #
def per_item_arrays(H_list, M_list, dfun):
    """Return (C, D, Drand) per-item arrays over items with >=2 human labels."""
    all_h = np.concatenate([np.asarray(h, float) for h in H_list])
    vals, counts = np.unique(all_h, return_counts=True)
    p = counts / counts.sum()
    C, D, Drand = [], [], []
    for h, m in zip(H_list, M_list):
        c = C_item(h, dfun)
        if np.isnan(c):
            continue
        C.append(c); D.append(D_item(h, m, dfun)); Drand.append(D_rand_item(h, vals, p, dfun))
    return np.array(C), np.array(D), np.array(Drand)


def hca_from_arrays(C, D, Drand, idx=None, weighting="precision"):
    if idx is not None:
        C, D, Drand = C[idx], D[idx], Drand[idx]
    w = np.maximum(0.0, Drand - C) if weighting == "precision" else np.ones(len(C))
    den = np.sum(w * (Drand - C))
    return 1.0 - np.sum(w * (D - C)) / den if den > 1e-9 else np.nan


def bootstrap_ci(C, D, Drand, B=2000, seed=0, weighting="precision", alpha=0.05):
    """Item-level bootstrap CI for HCA. Returns (point, lo, hi)."""
    point = hca_from_arrays(C, D, Drand, weighting=weighting)
    n = len(C)
    rng = np.random.default_rng(seed)
    boot = np.array([hca_from_arrays(C, D, Drand, rng.integers(0, n, n), weighting) for _ in range(B)])
    boot = boot[~np.isnan(boot)]
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, lo, hi


def hca_random(H_list, M_list, dfun, weighting="precision"):
    """
    HCA against the random-from-marginal baseline (unclamped skill-score form):
        HCA = 1 - sum_i w_i (D_i - C_i) / sum_i w_i (D_rand_i - C_i).
    Exact anchors: exchangeable/held-out human -> 1, random-from-marginal -> 0.

    weighting:
      'precision' (default): w_i = max(0, D_rand_i - C_i). Down-weights items where a random
          labeler already sits inside the human envelope (high uncertainty, no discriminative
          signal). Stabilises HCA under extreme uncertainty and subsumes manual stratification.
      'uniform': w_i = 1.
    `power` (= the denominator) reports the dataset's discriminability; small power => low-signal
    regime where HCA (and any metric) is high-variance.
    """
    n = len(H_list)
    all_h = np.concatenate([np.asarray(h, float) for h in H_list])
    vals, counts = np.unique(all_h, return_counts=True)
    p = counts / counts.sum()

    C = np.array([C_item(h, dfun) for h in H_list])
    valid = ~np.isnan(C)
    C = C[valid]
    H_v = [H_list[i] for i in range(n) if valid[i]]
    M_v = [M_list[i] for i in range(n) if valid[i]]

    D = np.array([D_item(h, m, dfun) for h, m in zip(H_v, M_v)])
    Drand = np.array([D_rand_item(h, vals, p, dfun) for h in H_v])

    w_ = np.maximum(0.0, Drand - C) if weighting == "precision" else np.ones(len(C))

    num = _signed(D, C, w_)
    den = _signed(Drand, C, w_)              # "power" / discriminability of the dataset
    hca = 1.0 - num / den if den > 1e-9 else np.nan

    ww = w_ if w_.sum() > 0 else np.ones(len(C))
    aleatoric = float(np.sum(w_ * np.minimum(D, C)))         # forgivable (task-intrinsic) part
    systematic = float(np.sum(w_ * np.maximum(0.0, D - C)))  # machine-fault part (diagnostic)
    bias = float(np.average([np.mean(m) - np.mean(h) for h, m in zip(H_v, M_v)], weights=ww))
    return dict(hca=hca, num=num, power=den, coverage=valid.mean(),
                aleatoric=aleatoric, systematic=systematic, bias=bias,
                mean_C=float(np.average(C, weights=ww)), mean_D=float(np.average(D, weights=ww)))


def hca_shuffle(H_list, M_list, dfun, bins, w=None, n_perm=300, seed=0):
    """
    HCA against the within-bin SHUFFLE baseline (the signal JSb cannot see).
    `bins`: array of bin id per item (e.g. human median). Machine labels are permuted
    among items sharing a bin -> preserves per-bin marginal (= JSb's information), destroys
    item-level correspondence.
    """
    n = len(H_list)
    w = np.ones(n) if w is None else np.asarray(w, float)
    rng = np.random.default_rng(seed)

    C = np.array([C_item(h, dfun) for h in H_list])
    valid = ~np.isnan(C)
    idx_valid = np.where(valid)[0]
    C_v = C[valid]
    w_v = w[valid]
    H_v = [H_list[i] for i in idx_valid]
    M_v = [M_list[i] for i in idx_valid]
    bins_v = np.asarray(bins)[valid]

    D = np.array([D_item(h, m, dfun) for h, m in zip(H_v, M_v)])
    num = _signed(D, C_v, w_v)

    # permutation null: shuffle M within each bin
    uniq_bins = np.unique(bins_v)
    perm_excess = np.empty(n_perm)
    for t in range(n_perm):
        M_perm = list(M_v)
        for b in uniq_bins:
            pos = np.where(bins_v == b)[0]
            if len(pos) > 1:
                shuffled = rng.permutation(pos)
                for src, dst in zip(pos, shuffled):
                    M_perm[dst] = M_v[src]
        Dp = np.array([D_item(h, m, dfun) for h, m in zip(H_v, M_perm)])
        perm_excess[t] = _signed(Dp, C_v, w_v)

    den = perm_excess.mean()
    hca = 1.0 - num / den if abs(den) > 1e-9 else np.nan
    # empirical p-value: how often is shuffled excess <= real excess (real should be much lower)
    pval = (np.sum(perm_excess <= num) + 1) / (n_perm + 1)
    return dict(hca=hca, excess=num, shuf_excess=den, shuf_excess_std=float(perm_excess.std()), pval=float(pval))


# --------------------------------------------------------------------------- #
# JSb (binned Jensen-Shannon divergence) — the reference metric
# --------------------------------------------------------------------------- #
def _js(p, q):
    """Jensen-Shannon divergence, log base 2 (in [0,1])."""
    p = np.asarray(p, float); q = np.asarray(q, float)
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return np.sum(a[mask] * np.log2(a[mask] / b[mask]))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def jsb(H_list, M_list, R, bin_fn=np.median):
    """
    Binned JSD. Bin items by bin_fn(H_i) (median for ordinal). Within each bin pool all human
    labels into PMF P^h and all machine labels into PMF P^m over R; JS per bin, weighted by bin size.
    Lower = better.
    """
    R = list(R)
    ridx = {r: k for k, r in enumerate(R)}
    n = len(H_list)
    bin_of = np.array([bin_fn(np.asarray(h, float)) for h in H_list])
    # snap bin label to nearest rating in R (median may be .5)
    Rarr = np.array(R, float)
    bin_lab = np.array([R[np.argmin(np.abs(Rarr - b))] for b in bin_of])

    total = 0.0
    for r in np.unique(bin_lab):
        members = np.where(bin_lab == r)[0]
        ph = np.zeros(len(R)); pm = np.zeros(len(R))
        for i in members:
            for l in np.asarray(H_list[i], float):
                ph[ridx[_snap(l, R, Rarr)]] += 1
            for l in np.asarray(M_list[i], float):
                pm[ridx[_snap(l, R, Rarr)]] += 1
        if ph.sum() == 0 or pm.sum() == 0:
            continue
        ph /= ph.sum(); pm /= pm.sum()
        total += (len(members) / n) * _js(ph, pm)
    return total


def _snap(v, R, Rarr):
    return R[int(np.argmin(np.abs(Rarr - v)))]


# --------------------------------------------------------------------------- #
# simple correlation references
# --------------------------------------------------------------------------- #
def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ra = _rank(a); rb = _rank(b)
    ra -= ra.mean(); rb -= rb.mean()
    denom = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else np.nan


def _rank(x):
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), float)
    r[order] = np.arange(len(x))
    # average ties
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts)); cnts = np.zeros(len(counts))
    np.add.at(sums, inv, r); np.add.at(cnts, inv, 1)
    return (sums / cnts)[inv]
