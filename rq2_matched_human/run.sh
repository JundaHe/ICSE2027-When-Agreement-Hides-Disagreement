#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
for s in matched_human_readability rq2_significance selection_controls new_rater_pairwise \
         rq2_pairwise_by_stratum judge_as_additional_rater robustness_checks; do
  echo "RQ2: $s"; $PY "$s.py" > /dev/null
done
