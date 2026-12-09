# LoCoMo memory-RL code

The shared Qwen2.5-1.5B base is frozen. The fact extractor, fact-to-memory matcher, and memory manager each have a separate LoRA.

## Dataset

The prepared data is in `D:/github_download/locomo-main/lomoco_v1`. The fixed split keeps whole conversations together.

The LoCoMo split follows Memory-R2. Train on `conv-43` and `conv-47`. Validate on `conv-44`. Use the other seven conversations for testing. Synthetic role examples also have a separate split by scenario.

## Training stages

Each role can warm up with its own SFT data. The extractor learns fact extraction and source IDs. The matcher learns candidate selection, including empty selections for distinct events. The manager learns when to add a separate memory and when to update, delete or skip. Pass the saved matcher adapter with `--matcher-sft` when starting GRPO with all three SFT adapters.

For GRPO, each of the eight GPUs loads its own FP16 Qwen base and three LoRAs at startup. The model stays on the GPU while each rank generates one sequential trajectory per conversation and carries its own memory bank forward. The extractor also sees up to four turns from the previous session as context. Once the full conversation has been processed, the trainer compares valid action rewards across GPUs within each session and role, then synchronizes LoRA gradients through DDP. It scores each training question when its evidence is complete. Questions at the same memory state are answered in batches of two by default. Set the `terminal_question` reward above zero to add a second answer from the final training memory.

The extractor data pairs LoCoMo observation claims with their cited dialogue IDs. spaCy dependency parsing initializes the six structured fields. These fields are weak labels, not human-corrected gold labels. Manager SFT uses controlled ADD, UPDATE, DELETE, and NOOP examples generated from evidence-backed facts. Those examples initialize the output format. GRPO learns which choices work in LoCoMo. The dataset manifest records these label sources and limits.

Generate the role datasets when the source files are available on the build machine. The build machine needs spaCy 3.8 and the English model `en_core_web_sm`.

If six-field labels are manually reviewed, pass a JSONL file with `sample_id`, `dia_id`, `fact_text`, and the six-field `fact` object using `--field-overrides`. The generated manifest records the override file hash.

```powershell
python prepare_sft.py `
  --input "D:\github_download\locomo-main\locomo-main\data\locomo10.json" `
  --data-dir "D:\github_download\locomo-main\lomoco_v1" `
  --output "D:\github_download\locomo-main\lomoco_v1\sft_data"
```

## RTX 2080 setup

Use the installed `salt_env`, local Qwen model, CUDA 12.4 toolkit, and eight RTX 2080 Ti cards. The SFT commands use the existing ZeRO-3 config. GRPO uses the FP16 DDP config. Install Pillow for the training PNG if it is missing from the environment. Put the new CSVs and `dataset_manifest.json` under `memoryr2_v1/locomo_2train1val7test`. Put the four SFT JSONL files and `sft_manifest.json` under `memoryr2_v1/sft_data_2train1val7test`. The encoder uses the local `all-MiniLM-L6-v2` files in `memoryr2_v1/models/all-MiniLM-L6-v2` and runs on CPU.

Start these commands from the `code` directory. This example uses the basic extractor and manager datasets. The matcher and manager warm-up experiment has its own upload and SFT commands. [Memory role SFT instructions](D:/github_download/locomo-main/lomoco_memory_role_sft/README.md)

```bash
conda activate salt_env
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple "Pillow>=10.1,<14"

export CUDA_HOME=/data1/beichen/shiyan/.cuda-12.4.1
export PATH="$CUDA_HOME/bin:$PATH"
export MODEL_DIR=/data1/beichen/shiyan/models/Qwen2.5-1.5B
export DATA_DIR=/data1/beichen/shiyan/memoryr2_v1/locomo_2train1val7test
export SFT_DATA=/data1/beichen/shiyan/memoryr2_v1/sft_data_2train1val7test
export SFT_OUT=/data1/beichen/shiyan/memoryr2_v1/sft_models_2train1val7test_$(date +%Y%m%d_%H%M%S)
export ENCODER=/data1/beichen/shiyan/memoryr2_v1/models/all-MiniLM-L6-v2

HF_HUB_OFFLINE=1 accelerate launch --config_file configs/accelerate_zero3.yaml train_sft.py \
  --config configs/train.json --role extractor --model-path "$MODEL_DIR" \
  --sft-dir "$SFT_DATA" --split-manifest "$DATA_DIR/dataset_manifest.json" \
  --output-dir "$SFT_OUT/extractor" --epochs 30

HF_HUB_OFFLINE=1 accelerate launch --config_file configs/accelerate_zero3.yaml train_sft.py \
  --config configs/train.json --role manager --model-path "$MODEL_DIR" \
  --sft-dir "$SFT_DATA" --split-manifest "$DATA_DIR/dataset_manifest.json" \
  --output-dir "$SFT_OUT/manager" --epochs 1

HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
accelerate launch --config_file configs/accelerate_ddp.yaml train.py \
  --config configs/train.json --data-dir "$DATA_DIR" --model-path "$MODEL_DIR" \
  --extractor-sft "$SFT_OUT/extractor" --manager-sft "$SFT_OUT/manager" \
  --encoder-path "$ENCODER" --epochs 1 \
  --output-dir "/data1/beichen/shiyan/memoryr2_v1/outputs/grpo_2train1val7test_$(date +%Y%m%d_%H%M%S)"
```

SFT trains the specified role adapter. The SFT output directory keeps the adapter with the lowest validation loss for GRPO. With `--early-stop-patience 3`, training stops after three rounds without a lower validation loss.

At the end of each epoch, `checkpoint-NNNN` stores the trained adapters. After validation, `checkpoint-NNNN-validated` stores a separate copy and `validation_metrics.json`. Validation runs without parameter updates, so both copies have the same weights. The GRPO training checkpoint also contains the Accelerate state for resuming.

The progress display shows the epoch, dialogue, sessions processed, current stage, item count, and elapsed time. The rollout ETA uses the main rank's completed sessions. The LoRA update and validation stages show their own progress.

The launcher prints the full path to `training.png` under `/data1/beichen/shiyan/log/<run-name>-<suffix>/`. The image shows the current epoch. Each completed session adds rank 0's timings, facts, questions and F1 scores. When a full dialogue finishes its LoRA updates, the image adds each chunk's reward and signed GRPO loss across all GPUs, both overall and by role. This includes QA rewards credited to earlier chunks. Reward is averaged over valid actions. Loss is averaged over actions with a nonzero advantage and a finite policy loss. The plot leaves gaps for chunks without a measured loss.

The log directory keeps `epoch-0001.png`, `epoch-0002.png`, and so on, with each image updated again when that epoch's validation finishes. The `chunk_update` rows in `metrics.jsonl` carry the epoch, conversation, session, chunk number, action counts and exact per-role averages. Extractor generation logs are in the same directory. Use `--log-dir` to choose another parent directory.

Use `--qa-batch-size 1` if a question batch exceeds available VRAM. GRPO resumes from DDP checkpoints with `--resume-state`. Start a fresh DDP run from the existing SFT adapters when switching over from ZeRO-3. Run directly in the SSH terminal. Avoid piping through `tee` if you want the progress line to refresh in place.

## Validation

GRPO validates on `conv-44` after each epoch. You can also run validation separately. The final result for each question is scored again from the complete memory. Use `--split test` to evaluate the seven test conversations.

```bash
python evaluate.py --config configs/train.json --data-dir "$DATA_DIR" \
  --model-path "$MODEL_DIR" --encoder-path "$ENCODER" --mode joint \
  --adapter-dir /path/to/grpo/checkpoint-0001 --split val \
  --output outputs/val_joint.jsonl
```

Compare append-only and prompt-managed memory with the same supervised extractor and answer model. Use `--mode append` or `--mode prompt` and `--extractor-sft "$SFT_OUT/extractor"`. The evaluator reports final answer F1, citation F1, cross-session citation recall, extractor evidence recall, field-schema validity, category-5 abstention rate, memory tokens, and time.

## Limits

LoCoMo provides evidence turn IDs and silver observation claims, not human-verified labels for the six structured fields or gold memory-merge decisions. The local SFT builder uses parser-generated field splits and controlled manager operations to initialize the adapters. GRPO applies outcome rewards to the full dialogue trajectory. The generated field labels and manager examples need review before their SFT metrics can be interpreted as gold accuracy.

