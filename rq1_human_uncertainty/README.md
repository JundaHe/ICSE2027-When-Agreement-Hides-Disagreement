# RQ1 — How much human uncertainty do SE judge benchmarks hide?

`human_consensus_table.py` assigns every item to a consensus stratum (High / Partial / Low) and computes the
multi-rater ordinal Krippendorff α among all human raters, over all items and within each stratum.

| Benchmark | Raters | Strata |
|---|---|---|
| Code summarization (Java 594, Python 569) | 3 | MA: all three / two / none match the median |
| Commit messages (400 developer-written) | 6 | Range: 0 / 1 / ≥ 2 |
| Code readability (124 Scalabrino snippets) | 9 | MA ≥ 5/9, 3/9–5/9, < 3/9 |

Code-summarization α is averaged over Java and Python (as in the paper's caption); shares are per language.

Outputs: `tables/human_consensus.tex` (Table II) and `reports/human_consensus.csv`. Run: `bash run.sh` (< 1 min).
