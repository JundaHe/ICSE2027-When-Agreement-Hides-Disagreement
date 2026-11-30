# Proof of the HCA (Human-Ceiling Agreement) Properties

This note gives the self-contained proofs of the two anchoring/invariance
properties of the **Human-Ceiling Agreement (HCA)** metric introduced in RQ4 of
the paper (*When Agreement Hides Disagreement: Are We Evaluating LLM Judges
Fairly?*). It is the human-readable companion to:

- `proof_hca.tex` — a standalone, compilable LaTeX version of the same proofs
  (supplementary material; the paper states the properties in RQ4); and
- `verify_hca_properties.py` — a numerical check that both propositions hold on
  the paper's actual annotator panels and on a synthetic stress test.

Everything below is elementary (linearity of expectation and one cancellation);
no distributional assumptions on the raters are used.

---

## 1. Setup and notation

Fix an item collection indexed by `i`. Item `x_i` carries

- **human ratings** `H_i = {h_{i1}, …, h_{i,m_i}}`, one per annotator (`m_i ≥ 2`);
- **judge ratings** `M_i = {m_{i1}, …, m_{i,s_i}}` (a deterministic judge has
  `s_i = 1`).

Ratings live in an ordinal set and are compared with the absolute (linear)
distance

```
δ(a, b) = |a − b|.
```

The three per-item quantities that HCA is built from are:

**Human ceiling** (leave-one-out mean pairwise human distance — the item's
*intrinsic* disagreement):
```
Ĉ_i = ( 1 / (m_i (m_i − 1)) ) · Σ_{j ≠ k} δ(h_{ij}, h_{ik}).
```

**Judge–human distance** (how far the judge sits from the human panel):
```
D̂_i = ( 1 / (m_i s_i) ) · Σ_{j,k} δ(h_{ij}, m_{ik}).
```

**Random floor** (expected distance to the panel of a label drawn from the
global rating marginal `p̄`):
```
D̂^rnd_i = Σ_c p̄(c) · ( 1 / m_i ) · Σ_j δ(c, h_{ij}).
```

The **discriminability weight** down-weights items so contested that even a
random label already looks human-like:
```
w_i = max(0, D̂^rnd_i − Ĉ_i)  ≥ 0.
```

Finally, **HCA** is the share of the *random → ceiling* gap that the judge closes:
```
              Σ_i w_i (D̂_i − Ĉ_i)
HCA = 1 − ─────────────────────────────      … (★)
              Σ_i w_i (D̂^rnd_i − Ĉ_i)
```

Write `g_i = D̂^rnd_i − Ĉ_i` for the per-item gap. Note the key algebraic fact

```
w_i = max(0, g_i),   so   w_i > 0 ⇔ g_i > 0,   and there   w_i = g_i.     … (†)
```

Items with `w_i = 0` (i.e. `g_i ≤ 0`) contribute nothing to either the numerator
or the denominator of (★).

The **denominator** `Den = Σ_i w_i g_i = Σ_i w_i^2 ≥ 0` depends **only on the
human ratings and the marginal `p̄`** — it does not involve the judge at all.
(It shares its sign and its support `{i : g_i > 0}` with the paper's scale-free
*discriminative power* `S = mean(g_i)_+ / mean(Ĉ_i)`, which measures the same
"can this panel separate a judge from a held-out human?" quantity; `Den` and `S`
are related summaries — quadratically- vs. linearly-weighted and
ceiling-normalized — not the same functional.) We assume `Den > 0`, i.e. the
panel has some discriminative signal; when `Den = 0` HCA is deliberately left
undefined (the paper's low-power rule), so there is nothing to prove.

---

## 2. Proposition 1 — the two anchors

> **Proposition 1.**
> **(i)** A leave-one-out *held-out human* attains `HCA = 1` in expectation over
> the choice of held-out annotator.
> **(ii)** A labeler drawing each score i.i.d. from the marginal `p̄` attains
> `HCA = 0` in expectation.
> Both statements hold on **any** subset of items — in particular within every
> consensus stratum, not just pooled.

### (i) Held-out human → 1

Let the "judge" be annotator `k`, held out of the panel and scored against the
remaining `m_i − 1` annotators. Its per-item distance is
```
D̂_i^{(k)} = ( 1 / (m_i − 1) ) · Σ_{j ≠ k} δ(h_{ik}, h_{ij}).
```
Average over a uniformly chosen held-out annotator `k ∈ {1, …, m_i}`:
```
E_k[ D̂_i^{(k)} ]
   = ( 1 / m_i ) · Σ_k  ( 1 / (m_i − 1) ) · Σ_{j ≠ k} δ(h_{ik}, h_{ij})
   = ( 1 / (m_i (m_i − 1)) ) · Σ_{k} Σ_{j ≠ k} δ(h_{ik}, h_{ij})
   = Ĉ_i.
```
The double sum is exactly the one defining `Ĉ_i` (`δ` is symmetric, so the
ordering of `j, k` is irrelevant). Hence for **every** item
```
E_k[ D̂_i^{(k)} − Ĉ_i ] = 0.
```
Because each weight `w_i` is a function of the human ratings and `p̄` only — it
does **not** depend on `k` — linearity of expectation gives a zero numerator:
```
E_k[ Σ_i w_i (D̂_i^{(k)} − Ĉ_i) ] = Σ_i w_i · E_k[ D̂_i^{(k)} − Ĉ_i ] = 0.
```
The denominator `Den` is a nonzero constant (judge-independent), so
```
E_k[ HCA ] = 1 − 0 / Den = 1.                                            ∎(i)
```

*(In the verification script the exact expectation `D̂_i = Ĉ_i` is plugged in
directly, giving `HCA = 1` to machine precision — `max |HCA − 1| = 0` across all
panels and strata.)*

### (ii) Random-from-marginal → 0

Let each judge label be `c ~ p̄`, drawn i.i.d. and independently of the item.
For a single draw (`s_i = 1`),
```
E_c[ D̂_i ] = Σ_c p̄(c) · ( 1 / m_i ) · Σ_j δ(c, h_{ij}) = D̂^rnd_i,
```
which is precisely the random floor. (For `s_i > 1` i.i.d. draws the same
identity follows term-by-term by linearity of expectation.) Therefore every
numerator term matches its denominator term in expectation:
```
E_c[ w_i (D̂_i − Ĉ_i) ] = w_i (D̂^rnd_i − Ĉ_i),
```
so the expected numerator equals the denominator and
```
E_c[ HCA ] = 1 − Den / Den = 0.                                          ∎(ii)
```

### Anchors hold within any subset / stratum

Neither computation above references the index set: both are per-item identities
(`E_k[D̂_i^{(k)}] = Ĉ_i`, `E_c[D̂_i] = D̂^rnd_i`) summed against fixed weights.
Restricting the sums in (★) to any sub-collection of items — e.g. the *High*,
*Partial*, or *Low* consensus stratum — leaves both arguments untouched (provided
that subset carries some discriminative signal, `Den_S = Σ_{i∈S} w_i^2 > 0`;
a stratum in which every item has `w_i = 0` leaves HCA undefined there, which is
exactly the paper's low-power / unresolved-cluster rule). Hence the
held-out-human anchor `1` and the random anchor `0` hold **within every
(discriminating) stratum**, which is exactly what makes HCA comparable across
benchmarks with different amounts of human disagreement. `∎`

---

## 3. Proposition 2 — linearity and mix-invariance

> **Proposition 2.**
> If a judge satisfies
> ```
> D̂_i − Ĉ_i = (1 − q) · (D̂^rnd_i − Ĉ_i)   for all items with w_i > 0,
> ```
> for some constant `q`, then `HCA = q` — **for any item collection and any
> mixing of strata** (i.e. independent of the weights `{w_i}`).

**Proof.** Using `g_i = D̂^rnd_i − Ĉ_i` and (†) — on the support `w_i > 0` we have
`w_i g_i = w_i · w_i = w_i^2 ≥ 0`, and items with `w_i = 0` drop out of both sums —
```
              Σ_i w_i (1 − q) g_i          Σ_i w_i g_i
HCA = 1 − ───────────────────────── = 1 − (1 − q) · ─────────────
                 Σ_i w_i g_i                    Σ_i w_i g_i
      = 1 − (1 − q) = q.
```
The ratio of the two identical sums is `1` (it is `Den/Den`), so the result is
`q` **regardless of the values of `w_i`** — hence regardless of how many items
fall in each consensus stratum. `∎`

### Corollaries

- **The anchors are special cases.** Setting `q = 1` gives `D̂_i = Ĉ_i` (a
  held-out human) and recovers Proposition 1(i); setting `q = 0` gives
  `D̂_i = D̂^rnd_i` (a random labeler) and recovers Proposition 1(ii).

- **Mix-invariance.** A raw agreement score drifts as a benchmark's
  easy/contested item mixture changes: a held-out human's raw %-agreement moves
  by up to ≈0.38 when the commit-message mixture is varied. Proposition 2 says HCA cannot do this: any judge whose
  per-item skill is a fixed fraction `q` of the closable gap scores exactly `q`
  no matter how the strata are mixed. Subtracting the per-item ceiling `Ĉ_i`
  from both numerator and denominator of (★) is what removes the dependence on
  the uncertainty mix, unlike aggregate Krippendorff `α`, whose chance term is a
  single dataset-level constant.

*(The verification script confirms both: `HCA(q) = q` to `2×10⁻¹⁶` for a swept
`q`, and a fixed `q = 0.5` judge scores `0.5000` identically on the pooled set,
each single stratum, and High-heavy / Low-heavy resamples — spread `2×10⁻¹⁶`.)*

---

## 4. Remark — the discriminability denominator

The denominator `Den = Σ_i w_i^2` is judge-independent and governs how
*readable* an HCA number is; the paper summarizes the same signal in scale-free
form as `S = mean(g_i)_+ / mean(Ĉ_i)`. When a panel is so internally dispersed
that random labels already sit inside the human envelope on most items, `g_i ≤ 0`
there, `w_i = 0`, and `Den → 0`: HCA is then a small-over-small ratio and the
paper reports it as an **unresolved cluster** rather than a confident ranking
(the readability panel, `S = 0.14`, is the worked example). This is a
*reporting* rule layered on top of the proofs above; it does not affect
Propositions 1–2, which concern the numerator's anchors and linearity.

---

## 5. Reproducing the numerical check

```bash
cd rq4_hca_metric
python3 verify_hca_properties.py     # 14/14 checks, exit 0
```

The script imports the paper's reference implementation
(`hca_metrics.py`) and verifies, on CS-Java (CA /
Conciseness / Fluency), CS-Python (CA), and Commit (What / Why):

| Property | Statement | Observed |
|---|---|---|
| P1(i)  | held-out human `= 1`, pooled **and** in every stratum | `max\|HCA−1\| = 0` |
| P1(ii) | random labeler `= 0` (200 i.i.d. draws) | `mean HCA ∈ [−0.001, +0.004]` |
| P2     | `HCA(q\text{-construction}) = q` for `q ∈ {0, .1, …, 1}` | `max\|HCA−q\| = 2×10⁻¹⁶` |
| P2     | `q = 0.5` invariant across stratum mixtures | spread `= 2×10⁻¹⁶` |
