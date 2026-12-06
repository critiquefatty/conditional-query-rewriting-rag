#!/usr/bin/env bash
# Recover the remaining dev arms without changing any inference configuration.
set -euo pipefail
cd "$(dirname "$0")"
complete() {
    local name=$1
    [[ -f dev/$name.jsonl ]] && [[ "$(wc -l < "dev/$name.jsonl")" -eq 444 ]]
}
try_arm() (
    local gpu=$1 arm=$2 name=$3
    exec 7>"dev_arm$arm.run.lock"
    flock -n 7 || exit 75
    complete "$name" && exit 0
    local used log
    used="$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)"
    [[ "$used" =~ ^[0-9]+$ ]] && (( used < 1000 )) || exit 75
    log="dev_arm${arm}_gpu${gpu}_$(date +%Y%m%dT%H%M%S).log"
    if bash launch_v2.sh "$gpu" arm dev "$arm" > "$log" 2>&1; then
        cp "$log" "dev_arm$arm.log"
    elif grep -q 'torch.OutOfMemoryError' "$log"; then
        printf '%s GPU %s OOM on arm %s (checkpoint preserved)\n' "$(date -Is)" "$gpu" "$arm"
        exit 76
    elif [[ "$(wc -l < "$log")" -le 1 ]]; then
        exit 75
    else
        tail -n 20 "$log"
        exit 1
    fi
)
dev2() {
    local stable=0 used rc
    until complete v2_arm2_repr_only; do
        used="$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits)"
        if [[ "$used" =~ ^[0-9]+$ ]] && (( used < 1000 )); then
            stable=$((stable+1))
        else
            stable=0
        fi
        if (( stable >= 5 )); then
            rc=0
            try_arm 1 2 v2_arm2_repr_only || rc=$?
            case "$rc" in
                0|76) return 0 ;;
                75) stable=0 ;;
                *) return "$rc" ;;
            esac
        fi
        sleep 5
    done
}
dev2 &
lane1="$!"
until complete v2_arm4_dual_fast; do sleep 5; done
for arm in 1 2; do
    if (( arm == 1 )); then
        name=v2_arm1_prob_only
    else
        name=v2_arm2_repr_only
    fi
    until complete "$name"; do
        rc=0
        try_arm 2 "$arm" "$name" || rc=$?
        case "$rc" in
            0|75|76) sleep 5 ;;
            *) exit "$rc" ;;
        esac
    done
done
wait "$lane1"
