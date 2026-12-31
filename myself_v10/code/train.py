from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import timedelta
from math import isfinite, sqrt
from pathlib import Path
from time import monotonic
from typing import Any

import torch
from accelerate import Accelerator
from accelerate.utils import (
    DistributedDataParallelKwargs, DistributedType, InitProcessGroupKwargs, set_seed,
)

from evaluate import Evaluator, save_evaluation, write_extractor_log
from prepare_locomo import SPLIT_IDS

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from memoryr2_v1.data import get_split_samples, load_locomo
from memoryr2_v1.policy import ROLE_NAMES
from memoryr2_v1.future_value import training_idf
from memoryr2_v1.shared_lora import ROLES
from memoryr2_v1.trainer import MemoryRLTrainer, REWARD_COMPONENT_NAMES
from memoryr2_v1.encoder import TextEncoder
from memoryr2_v1.progress import Progress
from memoryr2_v1.training_log import TrainingImageLog


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def merge_config(base, overrides):
    result = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            value = merge_config(result[key], value)
        result[key] = value
    return result


def mean_or_zero(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def gather_mean(accelerator: Accelerator, value: float) -> float:
    tensor = torch.tensor([value], dtype=torch.float32, device=accelerator.device)
    gathered = accelerator.gather(tensor)
    return float(gathered.mean().item())


def summarize_chunks(
    accelerator: Accelerator, chunks, records: list[Any], advantage_clip: float, roles=ROLE_NAMES,
) -> list[dict[str, Any]]:
    chunk_indices = {chunk["chunk_sign"]: index for index, chunk in enumerate(chunks)}
    role_indices = {role: index for index, role in enumerate(roles)}
    # Reduce sums and counts once per conversation so ranks with few actions do not
    # carry the same weight as ranks with many actions.
    component_offset = 14
    totals = [
        [[0.0] * (component_offset + len(REWARD_COMPONENT_NAMES)) for _ in roles]
        for _ in chunks
    ]
    for record in records:
        if not record.valid:
            continue
        index = chunk_indices[record.metadata["chunk_sign"]]
        stats = totals[index][role_indices[record.role]]
        stats[0] += record.reward
        stats[1] += 1
        branch_adjustment = float(record.metadata.get("branch_reward_adjustment", 0.0))
        if record.metadata.get("branch_comparison_ranks", 0) or (
            record.metadata.get("branch_comparison_samples", 0) >= 2
            and record.metadata.get("branch_outcome_count", 0) >= 2
        ):
            stats[5] += 1
        if branch_adjustment > 1e-8:
            stats[6] += 1
        elif branch_adjustment < -1e-8:
            stats[7] += 1
        stats[8] += branch_adjustment
        stats[9] += record.reward ** 2
        stats[10] += int(record.reward > 1e-8)
        stats[11] += int(record.reward < -1e-8)
        if "group_advantage" in record.metadata:
            stats[12] += 1
            stats[13] += int(abs(record.metadata["group_advantage"]) >= advantage_clip)
        components = record.metadata.get("reward_components", {})
        for component_index, component_name in enumerate(REWARD_COMPONENT_NAMES):
            stats[component_offset + component_index] += float(components.get(component_name, 0.0))
        loss = record.metadata.get("policy_loss")
        if loss is not None:
            if isfinite(loss):
                stats[2] += loss
                stats[3] += 1
            else:
                stats[4] += 1
    tensor = torch.tensor(totals, dtype=torch.float64, device=accelerator.device)
    totals = accelerator.reduce(tensor, reduction="sum").cpu().tolist()

    def metrics(values):
        reward, actions, loss, loss_actions, nonfinite_losses = values[:5]
        mean_reward = reward / actions if actions else None
        return {
            "mean_reward": mean_reward,
            "reward_std": sqrt(max(0.0, values[9] / actions - mean_reward ** 2)) if actions else None,
            "positive_reward_actions": int(values[10]),
            "negative_reward_actions": int(values[11]),
            "zero_reward_actions": int(actions - values[10] - values[11]),
            "advantage_at_clip_rate": values[13] / values[12] if values[12] else None,
            "mean_loss": loss / loss_actions if loss_actions else None,
            "actions": int(actions),
            "loss_actions": int(loss_actions),
            "nonfinite_losses": int(nonfinite_losses),
            "branch_compared_actions": int(values[5]),
            "branch_comparison_rate": values[5] / actions if actions else None,
            "branch_positive_actions": int(values[6]),
            "branch_negative_actions": int(values[7]),
            "mean_branch_adjustment": values[8] / actions if actions else None,
            "mean_branch_adjustment_when_compared": values[8] / values[5] if values[5] else None,
            "reward_components": {
                name: values[component_offset + index] / actions if actions else None
                for index, name in enumerate(REWARD_COMPONENT_NAMES)
            },
        }

    return [
        {
            "session": index,
            "session_id": chunk["session_id"],
            "chunk_sign": chunk["chunk_sign"],
            **metrics([sum(values) for values in zip(*role_totals, strict=True)]),
            "roles": {role: metrics(values) for role, values in zip(roles, role_totals, strict=True)},
        }
        for index, (chunk, role_totals) in enumerate(zip(chunks, totals, strict=True), 1)
    ]


def save_rollout_trace(
    output_dir: Path, process_index: int, sample_id: str, records: list[Any], metrics: dict[str, Any], *, epoch: int,
) -> None:
    trace_dir = output_dir / "rollouts" / f"rank-{process_index:02d}"
    trace_dir.mkdir(parents=True, exist_ok=True)
    trace_path = trace_dir / "actions.jsonl"
    with trace_path.open("a", encoding="utf-8") as stream:
        for record in records:
            operation_event = record.metadata.get("operation_event") or {}
            loss = record.metadata.get("policy_loss")
            row = {
                "epoch": epoch,
                "sample_id": sample_id,
                "chunk_sign": record.metadata["chunk_sign"],
                "action_id": record.action_id,
                "group_key": record.group_key,
                "role": record.role,
                "valid": record.valid,
                "reward": record.reward,
                "reward_components": record.metadata.get("reward_components", {}),
                "reward_component_counts": record.metadata.get("reward_component_counts", {}),
                "policy_loss": loss if loss is not None and isfinite(loss) else None,
                "sft_anchor_loss": record.metadata.get("sft_anchor_loss"),
                "group_advantage": record.metadata.get("group_advantage", 0.0),
                "branch_context_signature": record.metadata.get("branch_context_signature"),
                "branch_context_summary": record.metadata.get("branch_context_summary"),
                "branch_outcome_signature": record.metadata.get("branch_outcome_signature"),
                "branch_outcome_summary": record.metadata.get("branch_outcome_summary"),
                "branch_comparison_ranks": record.metadata.get("branch_comparison_ranks", 0),
                "branch_comparison_mode": record.metadata.get("branch_comparison_mode"),
                "branch_comparison_samples": record.metadata.get("branch_comparison_samples", 0),
                "branch_outcome_samples": record.metadata.get("branch_outcome_samples", 0),
                "branch_replay": record.metadata.get("branch_replay", False),
                "requested_target": record.metadata.get("requested_target"),
                "request_matched": record.metadata.get("request_matched"),
                "candidate_advantage": record.metadata.get("candidate_advantage", 0.0),
                "requested_operation": record.metadata.get("requested_operation"),
                "branch_local_outcome": record.metadata.get("branch_local_outcome"),
                "branch_local_reward": record.metadata.get("branch_local_reward"),
                "branch_local_question_count": record.metadata.get("branch_local_question_count", 0),
                "branch_lookahead_facts": record.metadata.get("branch_lookahead_facts", 0),
                "branch_delayed_retrieval": record.metadata.get("branch_delayed_retrieval"),
                "fidelity": record.metadata.get("fidelity"),
                "future_probe": record.metadata.get("future_probe"),
                "writer_qa_advantage": record.metadata.get("writer_qa_advantage", 0.0),
                "invalid_action": record.metadata.get("invalid_action", False),
                "branch_outcome_ranks": record.metadata.get("branch_outcome_ranks", 0),
                "branch_outcome_count": record.metadata.get("branch_outcome_count", 0),
                "branch_rarity": record.metadata.get("branch_rarity", 0.0),
                "branch_mean_reward": record.metadata.get("branch_mean_reward", 0.0),
                "branch_dominant_mean_reward": record.metadata.get("branch_dominant_mean_reward", 0.0),
                "branch_quality_delta": record.metadata.get("branch_quality_delta", 0.0),
                "branch_reward_adjustment": record.metadata.get("branch_reward_adjustment", 0.0),
                "prompt_token_count": record.metadata.get("prompt_token_count", 0),
                "exploration_temperature": record.metadata.get("exploration_temperature", 1.0),
                "completion": record.metadata.get("completion_text", ""),
                "fact_id": record.fact_id,
                "source_dia_ids": sorted(record.source_dia_ids),
                "candidate_pool_ids": record.metadata.get("candidate_pool_ids", []),
                "selected_memory_ids": sorted(record.selected_memory_ids),
                "affected_memory_ids": sorted(record.affected_memory_ids),
                "operation": operation_event.get("operation"),
                "operation_error": operation_event.get("error", ""),
                "evicted_memory_id": operation_event.get("evicted_memory_id"),
                "operation_event": operation_event,
                "source_similarity": record.metadata.get("source_similarity"),
                "evidence_gained": record.metadata.get("evidence_gained", []),
                "evidence_lost": record.metadata.get("evidence_lost", []),
                "memory_token_delta": record.metadata.get("memory_token_delta"),
            }
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (trace_dir / "questions.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"epoch": epoch, **metrics}, ensure_ascii=False) + "\n")


def validate_checkpoint(checkpoint, validation_samples, trainer, config, accelerator, progress, image_log):
    if accelerator.is_main_process:
        validated = checkpoint.with_name(f"{checkpoint.name}-validated")
        progress.begin(checkpoint.name)
        evaluator = Evaluator(
            config, None, trainer.encoder, "joint", None, policy=trainer.policy,
            extractor_log=image_log.directory / f"qwen_extractor_{checkpoint.name}_val.jsonl",
        )
        results = []
        for conversation in validation_samples:
            results.extend(evaluator._run_conversation(conversation, progress=progress, snapshot_dir=validated))
        progress("Save validated adapters", 0, 1)
        for role in (("joint",) if trainer.policy.joint else ROLE_NAMES):
            shutil.copytree(checkpoint / role, validated / role, dirs_exist_ok=True)
        summary = save_evaluation(results, "val", "joint", validated / "validation_results.jsonl")
        marker = validated / "validation_metrics.json"
        temporary = marker.with_suffix(".tmp")
        temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(marker)
        progress("Save validated adapters", 1, 1)
        progress.finish()
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    else:
        summary = None
    accelerator.wait_for_everyone()
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Train memory-agent LoRA roles with GRPO.")
    parser.add_argument("--joint-config", type=Path, help="Four-role configuration overlay")
    parser.add_argument("--qa-reranker-sft", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/train.json"))
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--model-path")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--log-dir", type=Path, help="Parent directory for the training PNG and JSONL.")
    parser.add_argument("--qa-batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--max-sessions", type=int, help="Limit each conversation for a smoke run.")
    parser.add_argument("--resume-state", type=Path)
    parser.add_argument("--joint-warmup", type=Path,
                        help="A joint SFT warmup adapter directory containing joint.json.")
    parser.add_argument("--extractor-sft", type=Path)
    parser.add_argument("--matcher-sft", type=Path)
    parser.add_argument("--manager-sft", type=Path)
    parser.add_argument("--encoder-path", type=Path, required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.joint_config:
        config = merge_config(config, load_config(args.joint_config))
    joint = config.get("joint_memory")
    if not joint and (args.qa_reranker_sft or args.joint_config):
        parser.error("Four-role training requires a joint_memory configuration.")
    if joint:
        future = joint["future"]
        if (joint["read_samples"] < 2 or joint["read_groups_per_conversation"] < 1
                or not 0 <= future["weight"] <= 1 or min(future["interval"], future["horizon"]) < 1
                or not 1 <= future["target_tokens"] <= config["max_response_tokens"]
                or not 1 <= future["prompt_tokens"] <= config["max_prompt_tokens"]
                or not 1 <= config["qa_retrieval_top_k"] <= 30
                or not 0 <= joint.get("writer_qa_weight", 0.5) <= 1
                or not 0 < joint.get("shared_lr_scale", 1.0) <= 1
                or not 0 < joint.get("shared_update_floor", 1.0) <= 1
                or not 0 <= config.get("local_branch_replay", {}).get("candidate_weight", 0) <= 1
                or not 0 <= config.get("local_branch_replay", {}).get("rarity_weight", 0) <= 1
                or joint.get("sft_anchor_weight", 0.0) < 0
                or not 0.05 <= config.get("exploration", {}).get("temperature_start", 1.0) <= 2.0
                or not 0.05 <= config.get("exploration", {}).get("temperature_end", 1.0) <= 2.0
                or config["gradient_accumulation_steps"] != 1
                or config.get("local_branch_replay", {}).get("anchors_per_conversation", 0) < 1
                or config["local_branch_replay"].get("advantage_weight", 0.5) <= 0):
            parser.error("Invalid joint settings. Enable local write comparisons and check budgets.")
        if not args.output_dir and not args.resume_state:
            parser.error("Specify a fresh --output-dir for joint training.")
    elif args.extractor_sft is None and not config.get("extractor_sft"):
        parser.error("Non-joint training requires --extractor-sft.")
    elif args.manager_sft is None and not config.get("manager_sft"):
        parser.error("Non-joint training requires --manager-sft.")
    if args.data_dir:
        config["data_dir"] = str(args.data_dir)
    if args.model_path:
        config["model_name_or_path"] = args.model_path
    if args.joint_warmup:
        config["joint_warmup"] = str(args.joint_warmup)
    if args.output_dir:
        config["output_dir"] = str(args.output_dir)
    if args.epochs is not None:
        if args.epochs < 0:
            parser.error("epochs must be nonnegative")
        if args.epochs == 0 and (not joint or not joint.get("validate_initial") or args.resume_state):
            parser.error("Zero epochs requires initial joint validation without resume")
        config["epochs"] = args.epochs
    if args.qa_batch_size is not None:
        config["qa_batch_size"] = args.qa_batch_size
    if int(config.get("qa_batch_size", 2)) < 1:
        parser.error("--qa-batch-size must be positive.")
    if args.resume_state and any(args.resume_state.rglob("*_model_states.pt")):
        parser.error("This GRPO launcher uses DDP. Use the saved SFT adapters for a new run from ZeRO-3.")
    log_root = args.log_dir or Path(config.get("log_dir", "/data1/beichen/shiyan/log"))
    sft_provenance = {}
    if joint and config.get("joint_warmup"):
        warmup = Path(config["joint_warmup"])
        if not (warmup / "joint.json").is_file() or not (warmup / "adapter_model.safetensors").is_file():
            parser.error(f"Joint warmup adapter is incomplete: {warmup}")
        sft_provenance["joint_warmup"] = str(warmup)
    for role in (ROLES if joint else ROLE_NAMES):
        path = getattr(args, f"{role}_sft")
        if path is None:
            saved_path = config.get(f"{role}_sft")
            if not saved_path:
                if joint and not config.get("joint_warmup"):
                    parser.error(f"Missing source adapter for {role}")
                continue
            path = Path(saved_path)
        if not (path / "adapter_config.json").is_file() or not (path / "adapter_model.safetensors").is_file():
            parser.error(f"{role} SFT adapter is incomplete: {path}")
        config[f"{role}_sft"] = str(path)
        provenance = path / "sft_data_provenance.json"
        sft_provenance[role] = json.loads(provenance.read_text(encoding="utf-8")) if provenance.is_file() else None
    config["sft_data_provenance"] = sft_provenance
    encoder = TextEncoder(args.encoder_path)

    accelerator = Accelerator(
        mixed_precision=config.get("mixed_precision", "fp16"),
        gradient_accumulation_steps=int(config.get("gradient_accumulation_steps", 1)),
        kwargs_handlers=[
            DistributedDataParallelKwargs(find_unused_parameters=True, broadcast_buffers=False),
            InitProcessGroupKwargs(timeout=timedelta(hours=12)),
        ],
    )
    if accelerator.distributed_type != DistributedType.MULTI_GPU:
        parser.error("GRPO requires replicated FP16 DDP. Launch with configs/accelerate_ddp.yaml.")
    if accelerator.mixed_precision != "fp16":
        raise ValueError("This training configuration targets RTX 2080 and requires FP16.")
    expected_group_size = int(config.get("group_size", 8))
    if accelerator.num_processes != expected_group_size:
        raise ValueError(
            f"GRPO group_size is {expected_group_size}, but Accelerate started "
            f"{accelerator.num_processes} processes. Set group_size to the GPU count."
        )
    if accelerator.num_processes < 2:
        raise ValueError("Group-relative training needs at least two GPU processes.")

    set_seed(int(config["seed"]) + accelerator.process_index)
    conversations = load_locomo(config["data_dir"])
    samples = {split: get_split_samples(conversations, split) for split in SPLIT_IDS}
    if any({item["sample_id"] for item in samples[split]} != set(ids)
           for split, ids in SPLIT_IDS.items()):
        raise ValueError(f"Expected the Memory-R2 split under {config['data_dir']}.")
    training_samples = sorted(samples["train"], key=lambda item: item["sample_id"])
    validation_samples = samples["val"]
    if args.max_sessions is not None:
        if args.max_sessions < 1:
            parser.error("--max-sessions must be positive.")
        for conversation in training_samples + validation_samples:
            conversation["chunks"] = conversation["chunks"][:args.max_sessions]
            last_chunk = conversation["chunks"][-1]["chunk_sign"]
            conversation["questions"] = [
                question for question in conversation["questions"]
                if question["last_evidence_chunk"] is not None
                and question["last_evidence_chunk"] <= last_chunk
            ]

    output_dir = Path(config["output_dir"])
    if joint and not args.resume_state and (output_dir / "train_config.json").exists():
        parser.error("Use a fresh joint output directory or --resume-state.")
    accelerator.wait_for_everyone()
    image_log = None
    if accelerator.is_main_process:
        image_log = TrainingImageLog(log_root, output_dir.name)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "train_config.json").write_text(
            json.dumps({
                **config, "encoder_path": str(args.encoder_path),
                "log_dir": str(log_root), "image_log_dir": str(image_log.directory),
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Training image: {image_log.directory / 'training.png'}", flush=True)
    accelerator.wait_for_everyone()

    progress = Progress(accelerator.is_main_process)
    total_sessions = sum(len(item["chunks"]) for item in training_samples)
    progress.begin("Initialize GRPO")
    progress("Load base model and SFT adapters", 0, 1)
    trainer = MemoryRLTrainer(config, accelerator, encoder)
    if joint and joint["future"]["weight"]:
        trainer.future_idf = training_idf(training_samples)
    progress("Load base model and SFT adapters", 1, 1)
    progress.finish()
    if joint and accelerator.is_main_process:
        (output_dir / "parameter_budget.json").write_text(
            json.dumps(trainer.policy.budget, indent=2) + "\n", encoding="utf-8",
        )
        print("Joint LoRA budget", trainer.policy.budget, flush=True)
    if joint and joint.get("validate_initial") and not args.resume_state:
        initial = output_dir / "checkpoint-0000"
        trainer.policy.save_adapters(initial)
        validate_checkpoint(initial, validation_samples, trainer, config, accelerator, progress, image_log)
    if args.resume_state:
        accelerator.load_state(str(args.resume_state))

    first_epoch = 1
    if args.resume_state:
        checkpoint = args.resume_state.parent
        state = json.loads((checkpoint / "progress.json").read_text(encoding="utf-8"))
        first_epoch = int(state["epoch"]) + 1
        validation_marker = checkpoint.with_name(f"{checkpoint.name}-validated") / "validation_metrics.json"
        if state.get("validation_required") and not validation_marker.is_file():
            summary = validate_checkpoint(checkpoint, validation_samples, trainer, config, accelerator, progress, image_log)
            if image_log:
                image_log.validation(int(state["epoch"]), summary)
    total_epochs = int(config["epochs"])
    for epoch in range(first_epoch, total_epochs + 1):
        torch.cuda.reset_peak_memory_stats(accelerator.device)
        progress.start_epoch(total_sessions)
        contributions = dict.fromkeys(trainer.policy.roles, 0)
        epoch_losses: list[float] = []
        epoch_rewards: list[float] = []
        epoch_answer_scores: list[float] = []
        epoch_citation_scores: list[float] = []
        for index, conversation in enumerate(training_samples, 1):
            progress.begin(
                f"E {epoch}/{total_epochs} D {index}/{len(training_samples)} {conversation['sample_id']}"
            )
            def report(stage, done, total):
                if stage == "Rollout sessions" and done > 0:
                    progress.complete_session()
                progress(stage, done, total)

            progress_callback = report if accelerator.is_main_process else None
            def log_session(session, stats):
                image_log.session(epoch, conversation["sample_id"], session, stats)

            progress.start_rollout()
            try:
                result = trainer.run_conversation(
                    conversation, epoch, progress=progress_callback,
                    session_log=log_session if image_log else None,
                )
                if image_log:
                    chunks_by_sign = {chunk["chunk_sign"]: chunk for chunk in conversation["chunks"]}
                    for record in result["records"]:
                        if record.role != "extractor":
                            continue
                        chunk = chunks_by_sign[record.metadata["chunk_sign"]]
                        write_extractor_log(
                            image_log.directory / "qwen_extractor_rollout.jsonl", trainer.policy.tokenizer,
                            conversation["sample_id"], chunk, record.prompt_ids, record.completion_ids,
                            record.metadata["completion_text"], phase="rollout", epoch=epoch, rank=0,
                            grounded_dia_ids=sorted(record.source_dia_ids),
                        )
                update_started = monotonic()
                local_loss = trainer.update_group(result["records"], progress=progress_callback)
                update_seconds = monotonic() - update_started
                result["metrics"]["shared_updates_global"] = dict(trainer.shared_stats)
                chunk_metrics = summarize_chunks(
                    accelerator,
                    conversation["chunks"],
                    result["records"],
                    float(trainer.weights.get("advantage_clip", 2.0)), trainer.policy.roles,
                )
                for chunk in chunk_metrics:
                    for role, stats in chunk["roles"].items():
                        contributions[role] += stats["loss_actions"]
                if image_log:
                    image_log.update(
                        epoch, conversation["sample_id"], len(local_loss), update_seconds, chunk_metrics,
                    )
            finally:
                progress.finish()
            if config.get("save_rollout_traces", True):
                save_rollout_trace(
                    output_dir,
                    accelerator.process_index,
                    conversation["sample_id"],
                    result["records"],
                    result["metrics"],
                    epoch=epoch,
                )
            epoch_losses.extend(local_loss)
            epoch_rewards.extend(
                record.reward for record in result["records"]
                if record.valid and not record.metadata.get("branch_replay")
            )
            epoch_answer_scores.extend(
                float(question["answer_f1"])
                for question in result["metrics"]["session_questions"]
                if question.get("answerable")
            )
            epoch_citation_scores.extend(
                float(question["citation_f1"])
                for question in result["metrics"]["session_questions"]
            )
            if accelerator.is_main_process:
                print(
                    f"epoch={epoch} sample={conversation['sample_id']} "
                    f"actions={len(result['records'])} "
                    f"questions={len(result['metrics']['session_questions'])}",
                    flush=True,
                )

        peaks = accelerator.gather(torch.tensor([
            torch.cuda.max_memory_allocated(accelerator.device),
            torch.cuda.max_memory_reserved(accelerator.device),
        ], device=accelerator.device)).reshape(-1, 2)
        epoch_summary = {
            "loss_actions_by_role": contributions,
            "shared_gradients": trainer.policy.gradient_summary(),
            "peak_allocated_mib_per_rank": (peaks[:, 0] // 1048576).tolist(),
            "peak_reserved_mib_per_rank": (peaks[:, 1] // 1048576).tolist(),
            "epoch": epoch,
            "loss": gather_mean(accelerator, mean_or_zero(epoch_losses)),
            "reward": gather_mean(accelerator, mean_or_zero(epoch_rewards)),
            "answer_f1": gather_mean(accelerator, mean_or_zero(epoch_answer_scores)),
            "citation_f1": gather_mean(accelerator, mean_or_zero(epoch_citation_scores)),
        }
        accelerator.wait_for_everyone()
        checkpoint_dir = output_dir / f"checkpoint-{epoch:04d}"
        progress.total_sessions = 0
        progress.begin(f"Epoch {epoch}/{total_epochs}")
        progress("Save checkpoint", 0, 2)
        trainer.policy.save_adapters(checkpoint_dir)
        progress("Save checkpoint", 1, 2)
        accelerator.save_state(str(checkpoint_dir / "accelerate_state"))
        accelerator.wait_for_everyone()
        progress("Save checkpoint", 2, 2)
        progress.finish()
        if accelerator.is_main_process:
            (checkpoint_dir / "progress.json").write_text(
                json.dumps({"epoch": epoch, "validation_required": True}) + "\n", encoding="utf-8"
            )
            with (output_dir / "training_metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(epoch_summary, ensure_ascii=False) + "\n")
            print(json.dumps(epoch_summary, ensure_ascii=False), flush=True)
            image_log.epoch(epoch_summary)
        accelerator.wait_for_everyone()
        summary = validate_checkpoint(checkpoint_dir, validation_samples, trainer, config, accelerator, progress, image_log)
        if image_log:
            image_log.validation(epoch, summary)

    if accelerator.is_main_process:
        print(f"Training complete. Adapter checkpoints are in {output_dir}.")
    progress.close()
    accelerator.wait_for_everyone()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
