#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
mkdir -p tmp results
export TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/runtime/cache" PYTHONDONTWRITEBYTECODE=1
unset RAG_API_KEY
python=${RAG_PYTHON:-python3}
port=${RAG_PORT:-18771}
gpu_index=${RAG_GPU_INDEX:-${RAG_PILOT_GPU:-0}}
model=runtime/qwen3-4b-instruct-2507-q4_k_m.gguf
launcher=${RAG_LLAMA_SERVER:-runtime/build-b9938/bin/llama-server}
mkdir -p data/benchmark/experiment2
output=data/benchmark/experiment2
free="$(nvidia-smi -i "$gpu_index" --query-gpu=memory.free --format=csv,noheader,nounits)"
if (( free < 10500 )); then
    echo "GPU $gpu_index has ${free} MiB free, below the launch threshold for the pilot configuration." >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$gpu_index" --query-gpu=uuid --format=csv,noheader)"
grep -F "  $model" results/weights.sha256 | sha256sum -c -
server_pid=
runner_pid=
close_server() {
    if [[ -n "$server_pid" ]]; then
        if kill -0 "$server_pid" 2>/dev/null; then kill "$server_pid"; fi
        wait "$server_pid" || true
        server_pid=
    fi
}
cleanup() {
    if [[ -n "$runner_pid" ]] && kill -0 "$runner_pid" 2>/dev/null; then kill "$runner_pid"; fi
    close_server
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
launch() {
    local stage=$1
    shift
    if [[ -n "$(ss -ltnH "sport = :$port")" ]]; then
        echo "Port $port is already in use." >&2
        exit 1
    fi
    "$launcher" --model "$model" --alias Qwen3-4B-Instruct-2507-Q4_K_M --host 127.0.0.1 --port "$port" \
        -np 8 -c 32768 -cb -ngl all --fit off -lv 2 "$@" > "$output/llama_$stage.log" 2>&1 &
    server_pid=$!
    for attempt in $(seq 1 45); do
        if curl -fsS --max-time 2 "http://127.0.0.1:$port/health" > /dev/null 2>&1; then break; fi
        if ! kill -0 "$server_pid" 2>/dev/null; then tail -20 "$output/llama_$stage.log" >&2; exit 1; fi
        sleep 1
    done
    curl -fsS --max-time 5 "http://127.0.0.1:$port/v1/models" | "$python" -c \
        'import json,sys; assert json.load(sys.stdin)["data"][0]["id"]=="Qwen3-4B-Instruct-2507-Q4_K_M"'
}
run_stage() {
    "$python" -u experiment2.py "$1" --port "$port" &
    runner_pid=$!
    wait "$runner_pid"
    runner_pid=
}
run_stage route
launch ablation --cache-ram 256
run_stage ablation
close_server
launch latency --cache-ram 0 --no-cache-prompt
run_stage latency
