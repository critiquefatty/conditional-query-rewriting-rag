#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
python_bin="${PYTHON_BIN:-python}"
exec 8>orchestration.lock
flock -n 8
for name in v2_arm0_base v2_arm1_prob_only v2_arm2_repr_only v2_arm3_dual_joint v2_arm4_dual_fast; do
    raw="dev/$name.jsonl"
    until [[ -f "$raw" ]] && [[ "$(wc -l < "$raw")" -eq 444 ]]; do
        sleep 10
    done
done
"$python_bin" -u grade_v2.py dev
if ! "$python_bin" -c 'import json; import sys; sys.exit(not json.load(open("stage2_decision.json"))["triggered"])'; then
    exit 0
fi

lane() {
    local gpu="$1"
    shift
    local arm used failed
    for arm in "$@"; do
        while true; do
            used="$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)"
            if [[ "$used" =~ ^[0-9]+$ ]] && (( used < 1000 )); then
                failed=0
                bash launch_v2.sh "$gpu" arm E "$arm" > "E_arm$arm.log" 2>&1 || failed=$?
                if (( failed == 0 )); then
                    break
                fi
                if [[ "$(wc -l < "E_arm$arm.log")" -gt 1 ]]; then
                    return "$failed"
                fi
            fi
            printf '%s waiting for GPU %s before E arm %s (used MiB %s)\n' "$(date -Is)" "$gpu" "$arm" "$used"
            sleep 15
        done
    done
}
lane 1 0 1 &
lane1="$!"
lane 2 3 4 &
lane2="$!"
wait "$lane1"
wait "$lane2"
"$python_bin" -u grade_v2.py final
