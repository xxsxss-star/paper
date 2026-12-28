#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
source .venv/bin/activate
python -m unittest experiments.research_1.e9.test_bot -v
python -u -m experiments.research_1.e9.bot "$@"
