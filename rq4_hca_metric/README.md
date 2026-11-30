# RQ4 — Human-Ceiling Agreement (HCA)

    HCA = Σ_i w_i (D^rnd_i − D_i) / Σ_i w_i (D^rnd_i − C_i),   w_i = max(0, D^rnd_i − C_i)

C_i: mean distance between distinct human raters; D_i: mean judge–human distance; D^rnd_i: expected distance of a
random scorer that draws from the benchmark's rating distribution.

| File | Produces |
|---|---|
| `hca_tables.py` | every row of Tables X–XII: HCA with item-level bootstrap 95% CI (B = 2000) and discriminative power S |
| `hca_by_stratum.py` | Table XIII (share of items and of HCA weight per stratum), HCA within strata, Spearman ρ between w_i and C_i, share of items with w_i = 0; also defines the readability panel shared by all scripts |
| `PROOF_HCA.md`, `proof_hca.tex` | proofs that a held-out human scores 1 and a random scorer 0 in expectation, and that HCA is linear in the fraction of the gap a judge closes |
| `verify_hca_properties.py`, `hca_metrics.py` | numerical check of those properties on the code-summarization and commit-message panels and on synthetic data (14/14 checks) |

Run: `bash run.sh` (≈ 3 minutes).
