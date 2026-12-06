#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
gpu=$1
[[ "$gpu" == 1 || "$gpu" == 2 ]]
if [[ "$gpu" == 1 ]]; then
    flock -s gpu1.lock true
    [[ "$(wc -l < arm0_baseline.jsonl)" == 444 ]]
    bash launch_arm.sh 1 1 > arm1.log 2>&1
    bash launch_arm.sh 1 2 > arm2.log 2>&1
else
    [[ "$(grep -c 'attention exact verification' arm4_smoke.log)" == 2 ]]
    bash launch_arm.sh 2 4 > arm4.log 2>&1
    bash launch_arm.sh 2 3 > arm3.log 2>&1
fi
