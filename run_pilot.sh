#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
mkdir -p tmp results
export TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/runtime/cache" PYTHONDONTWRITEBYTECODE=1
unset RAG_API_KEY
mode=${1:?Expected candidate or original}
python=${RAG_PYTHON:-python3}
build=runtime/build-b9938/bin
launcher=${RAG_LLAMA_SERVER:-$build/llama-server}
port=${RAG_PORT:-18771}
base_url="http://127.0.0.1:$port/v1"
gpu_index=${RAG_GPU_INDEX:-${RAG_PILOT_GPU:-0}}
gpu_uuid="$(nvidia-smi -i "$gpu_index" --query-gpu=uuid --format=csv,noheader)"
free_vram="$(nvidia-smi -i "$gpu_index" --query-gpu=memory.free --format=csv,noheader,nounits)"
if (( free_vram < 10500 )); then
    echo "GPU $gpu_index has ${free_vram} MiB free; this run needs at least 10500 MiB before loading." >&2
    exit 1
fi
echo "Using GPU $gpu_index with ${free_vram} MiB free."
export CUDA_VISIBLE_DEVICES="$gpu_uuid"
replay=()
case "$mode" in
    candidate)
        alias=Qwen3-4B-Instruct-2507-Q4_K_M
        model=runtime/qwen3-4b-instruct-2507-q4_k_m.gguf
        if [ ! -s "$model" ]; then
            CUDA_VISIBLE_DEVICES="" "$build/llama-quantize"                 runtime/qwen3-4b-instruct-2507-bf16.gguf "$model.part" Q4_K_M 6 > results/gguf-quantization.log 2>&1
            mv "$model.part" "$model"
        fi
        ;;
    original)
        alias=Qwen2.5-1.5B-Instruct-Q4_K_M
        model=runtime/qwen2.5-1.5b-instruct-q4_k_m.gguf
        replay=(--replay-baseline)
        ;;
    *) exit 2 ;;
esac
test -s "$model"
if ss -ltnH "sport = :$port" | grep -q .; then
    echo "Port $port is already in use." >&2
    exit 1
fi
"$launcher" --model "$model" --alias "$alias" --host 127.0.0.1 --port "$port"     -np 8 -c 32768 -cb --cache-ram 256 -ngl all --fit off -lv 3     > "results/llama_$mode.log" 2>&1 &
server_pid=$!
close_server() {
    if kill -0 "$server_pid" 2>/dev/null; then kill "$server_pid"; fi
    wait "$server_pid" || true
}
trap close_server EXIT
for i in $(seq 1 45); do
    if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" > /dev/null 2>&1; then break; fi
    if ! kill -0 "$server_pid" 2>/dev/null; then
        tail -20 "results/llama_$mode.log" >&2
        exit 1
    fi
    sleep 1
done
curl -fsS --max-time 5 "$base_url/models" | "$python" -c 'import json,sys; data=json.load(sys.stdin)["data"]; assert data[0]["id"]==sys.argv[1],data' "$alias"
"$python" -u compare_pilot.py --base-url "$base_url" --workers 24 "${replay[@]}" > "results/retrieval_$mode.log" 2>&1
"$python" -u pilot_answers.py generate --arm "$mode" --base-url "$base_url"
