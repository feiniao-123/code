#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
OUT="$ROOT/outputs_v10"
case "${1:-run}" in
    --check|--trial|--pack|run) ;;
    *) echo "Usage: bash start_v10.sh [--check|--trial|--pack]"; exit 2 ;;
esac
mkdir -p "$OUT"
exec 9>"$OUT/launch.lock"
flock -n 9 || { echo "[error] V10 is running"; exit 1; }
pack_logs() {
tar -czf "$OUT/v10_logs.tar.gz.part" --exclude='*.safetensors' -C "$ROOT" start_v10.sh v10_sft/manifest.json \
    code/configs/v10.json outputs_v10/study outputs_v10/debug.log outputs_v10/run.log
mv "$OUT/v10_logs.tar.gz.part" "$OUT/v10_logs.tar.gz"
echo "[done] $OUT/v10_logs.tar.gz"
}
if [[ "$1" == --pack ]]; then pack_logs; exit 0; fi
source /data1/beichen/miniforge3/etc/profile.d/conda.sh
conda activate salt_env
export CUDA_HOME=/data1/beichen/shiyan/.cuda-12.4.1
export PATH="$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$ROOT/code/src:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
if [[ "${1:-run}" == run && -e "$OUT/study" ]]; then
    echo "[error] Existing study protected. Use a fresh experiment directory."
    exit 1
fi
run_experiment() {
    python -u v10_sft/build.py --check || return $?
    python -u code/v10_train.py --check || return $?
    if [[ "$1" == --check ]]; then return 0; fi
    local flags=()
    if [[ "$1" == --trial ]]; then flags+=(--trial); fi
    python -u -m accelerate.commands.launch --config_file code/configs/accelerate_ddp.yaml code/v10_train.py "${flags[@]}"
}
run_experiment "${1:-run}" 2>&1 | tee -a "$OUT/debug.log" | python -u code/progress_console.py | tee -a "$OUT/run.log" || {
    status=$?
    echo "[error] See $OUT/debug.log" >&2
    tail -n 18 "$OUT/debug.log" >&2
    if [[ -d "$OUT/study" ]]; then pack_logs; fi
    exit "$status"
}
if [[ "${1:-run}" != run ]]; then exit 0; fi
for f in source_after.json comparison.csv per_question.csv activity.jsonl sft/test.json sft/best/adapter_model.safetensors rl/best/adapter_model.safetensors rl/history.json; do
    test -s "$OUT/study/$f" || { echo "[error] Missing $f"; exit 1; }
done
pack_logs
