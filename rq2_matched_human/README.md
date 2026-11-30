# RQ2 — How does human disagreement affect the evaluation of each study's best reported judge?

Released best judges: GPT-4-turbo zero-shot (code summarization), GPT-4 Few-shot+CoT, mean of its runs (commit
messages), Mistral Large zero-shot, mean of its valid runs (readability).

| Script | Produces |
|---|---|
| `matched_human_readability.py` | readability α_ref / α_H-L / bootstrap p for every judge (input to RQ2 and RQ3) |
| `rq2_significance.py` | bootstrap p and BH q of every matched gap in Tables III–V (bold cells) |
| `selection_controls.py` | split-panel control and constant-quality null (RQ2 text); for code summarization also the LLM judge on the null's summaries (`judge_on_null_items`) |
| `new_rater_pairwise.py` | judge as an additional rater: mean pairwise α among humans vs. judge–human, all judges and strata, bootstrap CI (Table VI) |
| `rq2_pairwise_by_stratum.py` | Tables III–V: raw columns (α_H-H, raw gap), matched columns, and judge–human agreement with the pairwise gap per stratum; also writes Table VI |
| `judge_as_additional_rater.py` | Threats: the other K−1 raters define both the strata and the pooled label |
| `robustness_checks.py` | Threats: choice of reference rater (mean/median of per-rater α_ref) and threshold-free sliding windows |

Definitions: raw gap Δ_raw = α_H-H − α_H-L; matched gap Δ_match = α_ref − α_H-L (α_ref: each rater against the
median of the others, the K comparisons pooled); pairwise gap Δ_pair = α_H-H^pair − α_J-H^pair.
`rq2_pairwise_by_stratum.py` checks its numbers against `new_rater_pairwise.csv` and `rq2_significance.csv`
before writing the tables.

Run: `bash run.sh` (about 12 minutes; `new_rater_pairwise.py` takes most of it).
