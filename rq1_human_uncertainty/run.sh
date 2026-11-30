#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
$PY human_consensus_table.py > /dev/null
echo "RQ1: tables/human_consensus.tex"
