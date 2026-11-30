# RQ3 — Frontier LLMs and multi-agent judges against the matched human

`matched_gap_tables.py` computes, per stratum, α_H-L of each judge next to human–human agreement α_H-H and the matched
reference α_ref (both depend only on the human panel and carry over from RQ1 and RQ2), with an item-level bootstrap of the matched gap and
Benjamini–Hochberg over all cells of a table (↓/↑ in Tables VII–IX).

Judges: Claude Opus 4.8, Gemini 3.1 Pro and GPT-5.5 with the original studies' prompts
(`../task*/judge_scores_frontier/`), and CodeVisionary and SE-Jury on GPT-5.4-mini (`../task*/structured_methods/`).
Readability cells are read from `../rq2_matched_human/reports/matched_human_readability.csv`.

This module also defines the shared panels used by every other script: `cs_panels()`, `commit_panels()`,
`alpha()`, `multi()`, `ref_pairs()`, `bh()`.

Outputs: `tables/rq3_{cs,commit,readability}_frontier.tex`, `reports/rq3_matched_*.csv`. Run: `bash run.sh` (≈ 1 min,
after RQ2's `matched_human_readability.py`).
