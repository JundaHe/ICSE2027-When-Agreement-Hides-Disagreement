#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
$PY verify_hca_properties.py | tail -1
for s in hca_tables hca_by_stratum; do echo "RQ4: $s"; $PY "$s.py" > /dev/null; done
