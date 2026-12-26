#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
SFT="$ROOT/outputs_duo/sft"
RL="$ROOT/outputs_duo/rl"
mkdir -p "$ROOT/outputs_duo"
exec 9>"$ROOT/outputs_duo/launch.lock"
flock -n 9 || { echo "Already running"; exit 1; }
source /data1/beichen/miniforge3/etc/profile.d/conda.sh
conda activate salt_env
export CUDA_HOME=/data1/beichen/shiyan/.cuda-12.4.1
export PATH="$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$ROOT/code/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
mode=${1:-train}
case "$mode" in
    train|resume|--check|--sft-only) ;;
    *) echo "Usage: bash start_duo.sh [--check|--sft-only|resume]"; exit 2 ;;
esac
launch() {
    python -u code/run_v3.py --duo "$@" 2>&1 | tee -a outputs_duo/debug.log | python -u code/progress_console.py | tee -a outputs_duo/run.log || {
        status=$?
        echo "[error] See $ROOT/outputs_duo/debug.log" >&2
        exit "$status"
    }
}
if [[ "$mode" != --sft-only ]]; then
    python code/frozen_v2.py
    python code/run_v3.py --competition --retention --duo --check
fi
if [[ "$mode" == --check ]]; then
    python code/run_v3.py --selector-sft --duo --check
    exit 0
fi
if [[ "$mode" == resume ]]; then
    launch --competition --resume-retention "$RL" --epochs 12
else
    if [[ ! -f "$SFT/best.json" || ! -s "$SFT/selector.safetensors" ]]; then
        [[ ! -e "$SFT" ]] || { echo "Incomplete SFT. Use a fresh experiment folder."; exit 1; }
        launch --selector-sft --epochs 15 --output-dir "$SFT"
    fi
    [[ "$mode" != --sft-only ]] || exit 0
    [[ ! -e "$RL" ]] || { echo "RL directory exists. Use resume."; exit 1; }
    launch --competition --retention --epochs 12 --selector-init "$SFT" --output-dir "$RL"
fi
echo "[done] $RL/comparison.csv"
