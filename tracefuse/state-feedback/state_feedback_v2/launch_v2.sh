#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
gpu="$1"
job="$2"
shift 2
[[ "$gpu" =~ ^[0-9]+$ ]]
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache" TORCH_HOME="$PWD/cache/torch"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
exec 9>"gpu$gpu.lock"
flock -n 9
used="$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)"
printf '%s gpu=%s used_mib=%s job=%s %s\n' "$(date -Is)" "$gpu" "$used" "$job" "$*"
[[ "$used" =~ ^[0-9]+$ ]] && (( used < 1000 ))
case "$job" in
    test) script=check_decode_hook.py ;;
    arm) script=run_v2.py ;;
    *) exit 2 ;;
esac
exec "${PYTHON_BIN:-python}" -u "$script" "$@"
