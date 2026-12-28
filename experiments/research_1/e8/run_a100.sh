#!/usr/bin/env bash
# Run from the paper checkout. Keep generated E0 metadata separate from past experiments.
# SEED selects the known-set split (42, 17, 2026); the model training seed stays 42.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
source .venv/bin/activate
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
seed="${SEED:-42}"
python -m unittest experiments.research_1.e8.test_e8 -v
args=(--seed "$seed"
      --dos-e7 "${DOS_E7:-outputs/research_1/e7_68d/dos/seed_42}"
      --dos-budgets "${DOS_BUDGETS:-outputs/research_1/e7_4_68d/dos/seed_42}"
      --output "${E8_OUT:-outputs/research_1/e8_68d/portscan/seed_$seed}")
if [[ -n "${PORT_DATA:-}" ]]; then
    data="$PORT_DATA"
elif [[ -f "data/research_1/e0_85_68d/portscan/seed_$seed/complete.json" ]]; then
    data="data/research_1/e0_85_68d/portscan/seed_$seed"
else
    root=data/research_1/e0_85_68d_e8
    data="$root/portscan/seed_$seed"
    if [[ ! -f "$data/complete.json" ]]; then
        python -u -m experiments.research_1.e8 "${args[@]}" --regression-only
        python -u -m experiments.research_1.e0 --family portscan --seed "$seed" \
            --csv-dir "${CSV_DIR:-data/cicids2017_85/csv}" --output "$root"
    fi
fi
echo "E8 input: $data"
python -u -m experiments.research_1.e8 "${args[@]}" --data "$data"
