# Data — commit messages (Zeng et al.)

| Path | Content |
|---|---|
| `data/CM-benchmark.csv` | the 400 developer-written commit messages used in the paper, with six human ratings for What and Why (`what_1..6`, `why_1..6`, 0–4) |
| `judge_scores/RQ1_unified/<LLM>:<prompt>+unified.csv` | released judge outputs for these messages under the Few-shot+CoT prompt: four LLMs, three runs each (`What_v*`, `Why_v*`); `gpt-4-0613` is the judge of RQ2, all four appear in RQ4 |
| `judge_scores_frontier/<model>/scores.jsonl` | our runs of Claude Opus 4.8, Gemini 3.1 Pro, GPT-5.5 and GPT-5.4-mini with the Few-shot+CoT unified prompt (three runs averaged), by `hash` |
| `structured_methods/{codevisionary_fsas,se_jury}/` | CodeVisionary and SE-Jury on GPT-5.4-mini: per-item `scores.csv` and `source/` |

Judges with several runs are represented by the mean of their runs. Strata: Range (0 / 1 / ≥ 2).
