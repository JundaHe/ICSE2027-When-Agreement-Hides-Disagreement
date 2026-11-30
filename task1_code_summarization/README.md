# Data — code summarization (Crupi et al.)

| Path | Content |
|---|---|
| `benchmarks/CS-benchmark-{Java,Python}.csv` | 594 Java and 569 Python summaries; three human ratings per criterion (`CA_1..3`, `Conciseness_1..3`, `Fluency_1..3`, 1–5) |
| `released_judges/csdata4visualization_{java,python}.csv` | per-item scores of the three released judges that appear in the paper (GPT-4-turbo, GPT-3.5-turbo, CodeLlama-34B; zero-shot), joined to the benchmark on `target_id, generated_by` |
| `judge_scores_frontier/<model>/{Java,Python}/scores.jsonl` | our runs of Claude Opus 4.8, Gemini 3.1 Pro, GPT-5.5 and GPT-5.4-mini with the original zero-shot prompt; aligned to the benchmark rows by `_row` |
| `structured_methods/{codevisionary_fsas,se_jury}/` | CodeVisionary and SE-Jury on GPT-5.4-mini: per-item `scores.csv` and the `source/` that produced them |

Judge ratings are rounded to the 1–5 scale. Strata: MA (all three / two / no raters match the median).
