#!/usr/bin/env python3
"""
Numerical verification of the HCA (Human-Ceiling Agreement) properties that are
proved analytically in PROOF_HCA.md / proof_hca.tex (Propositions 1 and 2).

This is the machine-checkable companion to the proof: it re-derives, from the
paper's *actual* multi-annotator panels plus a synthetic stress test, that

  P1(i)  a leave-one-out held-out human       -> HCA = 1   (exactly)
  P1(ii) a random-from-marginal labeler       -> HCA = 0   (in expectation)
  P1     both anchors hold WITHIN EACH consensus stratum, not only pooled
  P2     if  D_i - C_i = (1-q)(Drand_i - C_i)  for every w_i>0 item, then HCA = q
         exactly, for any q and independent of the easy/contested item MIX.

No API calls, no network. Deterministic (fixed seeds). Reuses the paper's own
reference implementation in hca_metrics.py.

Run:
    python3 verify_hca_properties.py
Exit code 0 iff every property passes to tolerance.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MET_DIR = HERE
CS_DIR = os.path.join(HERE, "..", "task1_code_summarization", "benchmarks")
CM_FILE = os.path.join(HERE, "..", "task2_commit_message", "data", "CM-benchmark.csv")
sys.path.insert(0, MET_DIR)
import hca_metrics as MET  # noqa: E402  (the paper's reference HCA implementation)

DFUN = MET.make_dist("linear")
TOL_EXACT = 1e-9      # P1(i) / P2 are algebraic identities -> machine-exact
TOL_MC = 0.05         # P1(ii) is an expectation -> Monte-Carlo tolerance
RESULTS = []          # (name, passed, detail)


# --------------------------------------------------------------------------- #
# per-item quantities and the precision-weighted HCA scalar (as in the paper)
# --------------------------------------------------------------------------- #
def per_item_C_Drand(H_list):
    """Human ceiling C_i and random-from-marginal floor Drand_i for each item."""
    all_h = np.concatenate([np.asarray(h, float) for h in H_list])
    vals, counts = np.unique(all_h, return_counts=True)
    p = counts / counts.sum()
    C = np.array([MET.C_item(h, DFUN) for h in H_list])
    Drand = np.array([MET.D_rand_item(h, vals, p, DFUN) for h in H_list])
    return C, Drand, vals, p


def hca_scalar(D, C, Drand, mask=None):
    """HCA with precision weights w_i = max(0, Drand_i - C_i), optional item subset."""
    if mask is not None:
        D, C, Drand = D[mask], C[mask], Drand[mask]
    w = np.maximum(0.0, Drand - C)
    den = np.sum(w * (Drand - C))
    return 1.0 - np.sum(w * (D - C)) / den if den > 1e-12 else np.nan


def D_heldout(H_list):
    """
    Per-item distance of a leave-one-out held-out human: average, over each
    held-out annotator k, of its mean distance to the OTHER m-1 raters. This is
    exactly C_i (Prop 1(i)), so it must drive HCA to 1.
    """
    out = []
    for h in H_list:
        h = np.asarray(h, float)
        m = len(h)
        acc = sum(np.mean(DFUN(h[k], np.delete(h, k))) for k in range(m))
        out.append(acc / m)
    return np.array(out)


def D_random_draw(H_list, vals, p, seed):
    """Per-item distance of one i.i.d. random-from-marginal label."""
    rng = np.random.default_rng(seed)
    D = []
    for h in H_list:
        c = rng.choice(vals, p=p)
        D.append(float(np.mean(DFUN(np.asarray(h, float), c))))
    return np.array(D)


# --------------------------------------------------------------------------- #
# stratifiers (match Study Design: MA for odd panels, Range for even panels)
# --------------------------------------------------------------------------- #
def strata_MA(H_list):
    """3-rater MA scheme: High=all agree, Partial=majority, Low=all differ."""
    lab = []
    for h in H_list:
        _, c = np.unique(np.asarray(h), return_counts=True)
        ma = c.max() / len(h)
        lab.append("High" if ma == 1.0 else ("Partial" if ma >= 2 / 3 else "Low"))
    return np.array(lab)


def strata_Range(H_list):
    """6-rater Range scheme: High=Range 0, Partial=Range 1, Low=Range>=2."""
    lab = []
    for h in H_list:
        h = np.asarray(h, float)
        rng = h.max() - h.min()
        lab.append("High" if rng == 0 else ("Partial" if rng == 1 else "Low"))
    return np.array(lab)


# --------------------------------------------------------------------------- #
# data loaders for the three released panels
# --------------------------------------------------------------------------- #
def load_cs(lang, crit):
    df = pd.read_csv(os.path.join(CS_DIR, f"CS-benchmark-{lang.capitalize()}.csv"))
    H = df[[f"{crit}_1", f"{crit}_2", f"{crit}_3"]].to_numpy(float)
    return [H[i] for i in range(len(H))]


def load_cm(crit):
    df = pd.read_csv(CM_FILE); df = df[df.msg_type == "developer"]; assert len(df) == 400
    H = df[[f"{crit}_{i}" for i in range(1, 7)]].to_numpy(float)
    return [H[i] for i in range(len(H))]


PANELS = [
    ("CS-Java  CA",          lambda: load_cs("java", "CA"),          strata_MA),
    ("CS-Java  Conciseness", lambda: load_cs("java", "Conciseness"), strata_MA),
    ("CS-Java  Fluency",     lambda: load_cs("java", "Fluency"),     strata_MA),
    ("CS-Py    CA",          lambda: load_cs("python", "CA"),        strata_MA),
    ("Commit   what",        lambda: load_cm("what"),                strata_Range),
    ("Commit   why",         lambda: load_cm("why"),                 strata_Range),
]


def record(name, passed, detail):
    RESULTS.append((name, passed, detail))
    flag = "PASS" if passed else "FAIL"
    print(f"    [{flag}] {name}: {detail}")


# --------------------------------------------------------------------------- #
# Proposition 1 — anchors, pooled and within every stratum
# --------------------------------------------------------------------------- #
def check_prop1():
    print("\n" + "=" * 78)
    print("PROPOSITION 1 — anchors (held-out human -> 1, random -> 0), on real panels")
    print("=" * 78)
    for name, loader, strat in PANELS:
        H = loader()
        C, Drand, vals, p = per_item_C_Drand(H)
        lab = strat(H)

        # P1(i): held-out human, pooled and per stratum -> exactly 1
        Dho = D_heldout(H)
        subsets = [("pooled", np.ones(len(H), bool))] + \
                  [(s, lab == s) for s in ("High", "Partial", "Low") if (lab == s).any()]
        ok_i, worst = True, 0.0
        for sname, mask in subsets:
            if hca_scalar(Drand, C, Drand, mask) is np.nan:
                continue
            hca = hca_scalar(Dho, C, Drand, mask)
            if not np.isnan(hca):
                worst = max(worst, abs(hca - 1.0))
                ok_i &= abs(hca - 1.0) < TOL_EXACT
        record(f"{name}  P1(i) held-out human == 1 (pooled+strata)",
               ok_i, f"max |HCA-1| = {worst:.2e} over {len(subsets)} subsets")

        # P1(ii): random-from-marginal -> 0 in expectation (Monte-Carlo, pooled)
        draws = [hca_scalar(D_random_draw(H, vals, p, s), C, Drand) for s in range(200)]
        draws = np.array([d for d in draws if not np.isnan(d)])
        mean, sd = draws.mean(), draws.std()
        record(f"{name}  P1(ii) random labeler == 0 (200 draws)",
               abs(mean) < TOL_MC, f"mean HCA = {mean:+.4f} ± {sd:.4f}")


# --------------------------------------------------------------------------- #
# Proposition 2 — linearity (HCA = q) and mix-invariance
# --------------------------------------------------------------------------- #
def check_prop2():
    print("\n" + "=" * 78)
    print("PROPOSITION 2 — HCA = q exactly, and invariant to the easy/contested MIX")
    print("=" * 78)
    # Use a real ceiling/floor geometry (commit 'why': the most contested panel).
    H = load_cm("why")
    C, Drand, vals, p = per_item_C_Drand(H)
    lab = strata_Range(H)

    # (a) linearity: construct a judge with D_i - C_i = (1-q)(Drand_i - C_i); HCA must equal q.
    ok_lin, worst = True, 0.0
    for q in np.linspace(0.0, 1.0, 11):
        D = C + (1.0 - q) * (Drand - C)
        hca = hca_scalar(D, C, Drand)
        worst = max(worst, abs(hca - q))
        ok_lin &= abs(hca - q) < TOL_EXACT
    record("Linearity  HCA(q-construction) == q for q in {0,.1,..,1}",
           ok_lin, f"max |HCA-q| = {worst:.2e}")

    # (b) mix-invariance: fix q=0.5, evaluate HCA on wildly different stratum mixes.
    q = 0.5
    D = C + (1.0 - q) * (Drand - C)
    mixes = {"pooled": np.ones(len(H), bool)}
    for s in ("High", "Partial", "Low"):
        if (lab == s).any():
            mixes[f"only-{s}"] = (lab == s)
    # a High-heavy and a Low-heavy resample of item indices (changes the mixture)
    rng = np.random.default_rng(0)
    idx_high = np.where(lab != "Low")[0]
    idx_low = np.where(lab != "High")[0]
    vals_hca = {}
    for mname, mask in mixes.items():
        vals_hca[mname] = hca_scalar(D, C, Drand, mask)
    # index-resampled mixes (boolean masks can't over-represent; use fancy indexing)
    for mname, idx in [("High-heavy", idx_high), ("Low-heavy", idx_low)]:
        w = np.maximum(0.0, Drand[idx] - C[idx])
        den = np.sum(w * (Drand[idx] - C[idx]))
        vals_hca[mname] = 1.0 - np.sum(w * (D[idx] - C[idx])) / den if den > 1e-12 else np.nan
    finite = {k: v for k, v in vals_hca.items() if not np.isnan(v)}
    spread = max(finite.values()) - min(finite.values())
    detail = ", ".join(f"{k}={v:.4f}" for k, v in finite.items())
    record("Mix-invariance  HCA==0.5 across every stratum mixture",
           spread < TOL_EXACT, f"spread={spread:.2e} | {detail}")


def main():
    print("HCA property verification  (reference impl: hca_metrics.py)")
    check_prop1()
    check_prop2()

    print("\n" + "=" * 78)
    n_pass = sum(1 for _, ok, _ in RESULTS if ok)
    n_tot = len(RESULTS)
    print(f"SUMMARY: {n_pass}/{n_tot} checks passed.")
    print("=" * 78)
    if n_pass != n_tot:
        print("FAILURES:")
        for name, ok, detail in RESULTS:
            if not ok:
                print(f"  - {name}: {detail}")
        sys.exit(1)
    print("All HCA properties (Propositions 1 and 2) verified numerically. See PROOF_HCA.md.")


if __name__ == "__main__":
    main()
