#!/usr/bin/env bash
# Regenerate every table and reported number of the paper (about 20 minutes, no network, no API keys).
set -euo pipefail
cd "$(dirname "$0")"
bash rq1_human_uncertainty/run.sh
bash rq2_matched_human/run.sh
bash rq3_frontier_and_multiagent/run.sh
bash rq4_hca_metric/run.sh
echo "Done. Tables: rq*/tables/*.tex   Numbers: rq*/reports/*.csv"
