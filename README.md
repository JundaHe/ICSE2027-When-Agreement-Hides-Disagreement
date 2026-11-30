# Replication package — *When Agreement Hides Disagreement: Are We Evaluating LLM Judges Fairly?*

This package regenerates every table and every number in the paper from already-collected data.
**No network access and no API keys are needed**: the human ratings and all LLM-judge scores (the judges released
by the three source studies, our runs of three frontier LLMs and GPT-5.4-mini, and the two multi-agent methods)
are included.

## Quick start

```bash
pip install -r requirements.txt     # numpy, pandas, scipy, krippendorff
bash reproduce.sh                   # about 20 minutes on one CPU core; writes rq*/reports and rq*/tables
python check_against_paper.py PATH/TO/PAPER   # optional: compare the generated tables with the paper's LaTeX
```

Tested with Python 3.13. Every bootstrap uses a fixed seed, so the outputs are identical on every run.

## Layout

```
reproduce.sh                  runs rq1 → rq4 in order
check_against_paper.py        compares tables/*.tex with the paper sources (cell by cell)
rq1_human_uncertainty/        RQ1  human consensus by stratum
rq2_matched_human/            RQ2  released best judges: matched gap, pairwise comparison, controls, robustness
rq3_frontier_and_multiagent/  RQ3  frontier LLMs and multi-agent judges against the matched human
rq4_hca_metric/               RQ4  Human-Ceiling Agreement (HCA), its weights, and proofs of its properties
task1_code_summarization/     data: Crupi et al. benchmark (3 raters, Java 594 + Python 569 summaries)
task2_commit_message/         data: Zeng et al. benchmark (6 raters, 400 developer-written messages)
task3_code_readability/       data: CoReEval / Scalabrino panel (9 raters, 124 Java snippets)
```

Each `rq*/` folder has a `run.sh`, a `README.md`, the scripts, and their outputs in `reports/` (CSV) and
`tables/` (the paper's LaTeX tables). The `task*/` folders contain data only.

All scripts share one definition of the items, the human panels, the consensus strata and the judge scores
(`rq3_frontier_and_multiagent/matched_gap_tables.py` for code summarization and commit messages,
`rq4_hca_metric/hca_by_stratum.py` for readability), so every table is computed on exactly the same items.

## Paper → script

| Paper element | Script | Output |
|---|---|---|
| Table I (benchmarks) | descriptive; counts are checked by every script | — |
| Table II (human consensus, RQ1) | `rq1_human_uncertainty/human_consensus_table.py` | `tables/human_consensus.tex` |
| Tables III–V (stratified raw, matched and pairwise agreement, RQ2) | `rq2_matched_human/rq2_pairwise_by_stratum.py` | `tables/{cs_gpt4_stratified,commit_stratified,readability_mistral}.tex` |
| Bold cells of Tables III–V (BH-adjusted bootstrap) | `rq2_matched_human/rq2_significance.py` | `reports/rq2_significance.csv` |
| Table VI (judge as an additional rater) | `rq2_matched_human/new_rater_pairwise.py` | `tables/new_rater_pairwise.tex` |
| RQ2 text: split-panel control, constant-quality null (and GPT-4-turbo on the null's summaries) | `rq2_matched_human/selection_controls.py` | `reports/selection_controls.csv` |
| Tables VII–IX (frontier and multi-agent judges, RQ3) | `rq3_frontier_and_multiagent/matched_gap_tables.py` | `tables/rq3_*_frontier.tex` |
| Tables X–XII (HCA with CIs and discriminative power S, RQ4) | `rq4_hca_metric/hca_tables.py` | `tables/hca_{cs,commit,read}.tex` |
| Table XIII (HCA weight by stratum); RQ4 text: weight–disagreement Spearman ρ, share of zero-weight items, HCA and CI within strata | `rq4_hca_metric/hca_by_stratum.py` | `tables/hca_weights.tex`, `reports/hca_by_stratum.csv` |
| HCA anchors and linearity (proofs + numerical check) | `rq4_hca_metric/PROOF_HCA.md`, `verify_hca_properties.py` | console (14/14 checks) |
| Threats: choice of reference rater; threshold-free sliding windows | `rq2_matched_human/robustness_checks.py` | `reports/robustness_*.csv` |
| Threats: held-out rater defines neither strata nor pooled label | `rq2_matched_human/judge_as_additional_rater.py` | `reports/judge_as_additional_rater.csv` |

Run order matters only inside RQ2: `matched_human_readability.py` and `rq2_significance.py` must run before
`rq2_pairwise_by_stratum.py`, and `new_rater_pairwise.py` before it as well; `run.sh` does this.

## Conventions

* Agreement is ordinal Krippendorff's α throughout. The two-rater α is implemented in
  `matched_gap_tables.alpha` and checked against the `krippendorff` package at start-up.
* Pooled human label: the item-wise median of all raters. Matched reference α_ref: every rater held out in turn
  against the median of the others, the K comparisons pooled into one α.
* Significance: item-level bootstrap (B = 2000), two-sided sign-bootstrap p, Benjamini–Hochberg within each table.
* Gaps are computed from unrounded coefficients, except the raw and matched gaps of Table III and the matched gap
  of Table VI, which are printed as the difference of the two printed α values.
* Judges with several runs per item are represented by the mean of their runs.

## Data provenance

* **Code summarization** (Crupi et al.): `task1_code_summarization/benchmarks/` holds the human ratings;
  `released_judges/` the per-item scores of the released judges (GPT-4-turbo, GPT-3.5-turbo, CodeLlama-34B,
  zero-shot).
* **Commit messages** (Zeng et al.): `task2_commit_message/data/CM-benchmark.csv` holds the human ratings;
  `judge_scores/RQ1_unified/` the released judge outputs (four LLMs, Few-shot+CoT prompt).
* **Code readability** (CoReEval, Zenodo `10.5281/zenodo.17194685`): `task3_code_readability/data/` holds the
  nine-rater Scalabrino panel and the snippet list; `judge_results/readability_results.csv` the CoReEval judge
  outputs, filtered to the 124 snippets and the zero-shot prompt. Ratings are matched to snippets by the exact
  key `snippet_id → Snippet<id>`.
* **Our runs** (2026): `task*/judge_scores_frontier/<model>/` (Claude Opus 4.8, Gemini 3.1 Pro, GPT-5.5,
  GPT-5.4-mini; original-study prompts, run configuration in `run_config.json` where available) and
  `task*/structured_methods/{codevisionary_fsas,se_jury}/` (CodeVisionary and SE-Jury on GPT-5.4-mini; per-item
  scores plus the `source/` that produced them). Re-running these judges needs API access; the analysis does not.
