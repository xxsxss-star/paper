#!/usr/bin/env bash
# Joint FTP/SSH holdout. All paths are relative to the repository root.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
source .venv/bin/activate
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
seed="${SEED:-42}"
case "$seed" in 42|17|2026) ;; *) echo "Invalid SEED: $seed" >&2; exit 2 ;; esac
suffix="brute_force/seed_$seed"
e8="${E8_OUT:-outputs/research_1/e8_68d/$suffix}"
diag="${E8A_OUT:-outputs/research_1/e8_a_68d/$suffix}"
args=(--family brute_force --seed "$seed" --output "$e8"
      --port-e8 "${PORT_E8:-outputs/research_1/e8_68d/portscan/seed_42}"
      --port-cross "${PORT_CROSS:-outputs/research_1/e8_a_68d/portscan_cross}")
python -m unittest experiments.research_1.e8.test_brute_force -v
data="${BRUTE_DATA:-data/research_1/e0_85_68d/$suffix}"
if [[ -z "${BRUTE_DATA:-}" && ! -f "$data/complete.json" ]]; then
    root=data/research_1/e0_85_68d_e8
    data="$root/$suffix"
    if [[ ! -f "$data/complete.json" ]]; then
        python -u -m experiments.research_1.e8 "${args[@]}" --regression-only
        python -u -m experiments.research_1.e0 --family brute_force --seed "$seed" \
            --csv-dir "${CSV_DIR:-data/cicids2017_85/csv}" --output "$root"
    fi
fi
echo "E8 input: $data"
python -u -m experiments.research_1.e8 "${args[@]}" --data "$data"
python -u -m experiments.research_1.e8_a.brute_force --seed "$seed" --e8 "$e8" --output "$diag"
