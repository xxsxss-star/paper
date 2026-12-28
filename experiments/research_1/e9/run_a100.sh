#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
source .venv/bin/activate
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
python -m unittest experiments.research_1.e9.test_e9 -v
python -u -m experiments.research_1.e9 "$@"
