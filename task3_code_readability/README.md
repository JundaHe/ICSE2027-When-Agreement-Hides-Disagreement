# Data — code readability (CoReEval, Scalabrino panel)

| Path | Content |
|---|---|
| `data/scalabrino/scores.csv` | nine human ratings (1–5) for each of the 124 snippets, one column `Snippet<id>` per snippet |
| `data/coreeval_snippets/Scalabrino_java_Code.csv` | the 124 Java snippets evaluated by CoReEval (`snippet_id`, `mean_score`) |
| `judge_results/readability_results.csv` | CoReEval judge outputs (Zenodo `10.5281/zenodo.17194685`), filtered to these 124 snippets and the zero-shot prompt (`ZSL`) |
| `judge_scores_frontier/<model>/scores.jsonl` | our runs of Claude Opus 4.8, Gemini 3.1 Pro and GPT-5.5 with the CoReEval prompt (junior and senior persona, several iterations) |
| `structured_methods/{codevisionary_fsas,se_jury,direct_gpt5.4mini}/` | CodeVisionary, SE-Jury and a single GPT-5.4-mini call: per-snippet `scores.csv` (five iterations per snippet) and `source/` |

Human ratings are matched to snippets by the exact key `snippet_id → Snippet<id>` (the scripts assert that the
row means equal `mean_score`). A judge's score is the mean `normalized_score` over its valid runs.
Strata: MA ≥ 5/9, 3/9–5/9, < 3/9.
