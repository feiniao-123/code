from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
from random import Random
from statistics import mean
import sys
from time import monotonic

import torch
import torch.nn.functional as F
from accelerate import Accelerator, DistributedType
from accelerate.utils import gather_object, set_seed
from peft import PeftModel
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from prepare_locomo import SPLIT_IDS
from train_sft import save_adapter, validate_reranker_data

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from memoryr2_v1.data import get_split_samples, load_locomo
from memoryr2_v1.json_utils import DEFAULT_QA_ANSWER_FORMAT, QA_ANSWER_FORMATS
from memoryr2_v1.policy import generate_answers
from memoryr2_v1.progress import Progress
from memoryr2_v1.qa_reranker import QA_CANDIDATE_METHODS, RESPONSE_TOKENS, evidence_ids, pack_reranker_prompt
from memoryr2_v1.qa_reranker_rl import (
    answer_order_deltas, answer_replacement_deltas, compare_answer_contexts, covered_details,
    has_retrieval_signal, is_hard_state, ranking_outcome, relative_advantages, replacement_actions,
    score_ranking, visible_records,
)


def load_states(directory, split, tokenizer, limit, top_k, answer_format=DEFAULT_QA_ANSWER_FORMAT):
    items = []
    path = directory / f"qa_reranker_{split}.jsonl"
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["split"] != split or row["sample_id"] not in SPLIT_IDS[split]:
                raise ValueError(f"Unexpected {split} sample {row['sample_id']} in {path}.")
            expected = set(row["expected_evidence_ids"])
            if not expected or not row["answerable"]:
                continue
            ranked = row["candidates"] + row.get("fallback_candidates", [])
            ids, candidates = pack_reranker_prompt(tokenizer, row["question"], ranked, limit, top_k)
            if split == "train" and not (expected & evidence_ids(candidates)):
                continue
            visible = visible_records(tokenizer, row["question"], ranked, limit, top_k, answer_format)
            baseline_sources = expected & evidence_ids(visible)
            cross_session = len({source.split(":", 1)[0] for source in expected}) > 1
            items.append({
                "sample_id": row["sample_id"],
                "qa_sign": row["qa_sign"],
                "trajectory": row.get("trajectory"),
                "question": row["question"],
                "qa_answer_format": answer_format,
                "prompt_ids": ids,
                "ranked": ranked,
                "candidates": candidates,
                "expected": expected,
                "hybrid_visible": visible,
                "candidate_details": covered_details(ranked),
                "baseline_recall": len(baseline_sources) / len(expected),
                "cross_session": cross_session,
                "baseline_full": cross_session and baseline_sources == expected,
            })
    if not items:
        raise ValueError(f"No eligible {split} states in {path}.")
    return items


def attach_training_answers(states, data_dir):
    questions = {
        (conversation["sample_id"], qa["qa_sign"]): qa
        for conversation in get_split_samples(load_locomo(data_dir), "train")
        for qa in conversation["questions"]
        if qa["split"] == "train" and qa["category"] != 5
    }
    for item in states:
        key = (item["sample_id"], int(item["qa_sign"]))
        qa = questions.get(key)
        if qa is None or qa["question"] != item["question"]:
            raise ValueError(f"No matching training question for {key} in {data_dir}.")
        item["reference_answer"] = qa["answer"]


@torch.no_grad()
def generate_group(model, accelerator, tokenizer, prompt, count, max_tokens, stochastic):
    ids = torch.tensor([prompt], device=accelerator.device, dtype=torch.long)
    sampling_config = GenerationConfig(
        max_new_tokens=max_tokens, do_sample=stochastic, top_k=0 if stochastic else None,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
        num_return_sequences=count, use_cache=True,
    )
    with accelerator.autocast():
        output = accelerator.unwrap_model(model).generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=sampling_config,
            synced_gpus=False, use_model_defaults=False,
        )
    completions = []
    for tokens in output[:, len(prompt):].tolist():
        if tokenizer.eos_token_id in tokens:
            tokens = tokens[:tokens.index(tokenizer.eos_token_id) + 1]
        completions.append(tokens)
    return completions


def response_log_probs(model, accelerator, prompt, completion):
    ids = torch.tensor([prompt + completion], dtype=torch.long, device=accelerator.device)
    with accelerator.autocast():
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=len(completion) + 1).logits[0, :-1]
    targets = ids[0, -len(completion):]
    return -F.cross_entropy(logits.float(), targets, reduction="none")


def update_group(model, optimizer, accelerator, prompt, completions, advantages):
    # Every rank uses the same number of backwards. Only the last one synchronizes DDP gradients.
    active = torch.tensor(float(any(advantages)), device=accelerator.device)
    if not accelerator.reduce(active, reduction="sum").item():
        return 0.0, False
    losses = []
    optimizer.zero_grad(set_to_none=True)
    for index, (completion, advantage) in enumerate(zip(completions, advantages, strict=True)):
        # One on-policy step per group. At the sampling weights, the GRPO ratio
        # is one and its gradient equals the gradient of the token log probability.
        context = accelerator.no_sync(model) if index + 1 < len(completions) else torch.enable_grad()
        with context:
            log_probs = response_log_probs(model, accelerator, prompt, completion)
            loss = -log_probs.mean() * advantage / len(completions)
            accelerator.backward(loss)
        losses.append(loss.detach())
    accelerator.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
    optimizer.step()
    return torch.stack(losses).sum().item(), not accelerator.optimizer_step_was_skipped


def cache_sft_rankings(model, accelerator, tokenizer, states, limit, top_k, max_tokens, progress):
    indices = range(accelerator.process_index, len(states), accelerator.num_processes)
    local = []
    for step, index in enumerate(indices, 1):
        tokens = generate_group(model, accelerator, tokenizer, states[index]["prompt_ids"], 1, max_tokens, False)[0]
        local.append((index, tokenizer.decode(tokens, skip_special_tokens=True)))
        progress("Cache SFT rankings", step, len(indices))
    responses = gather_object(local)
    by_index = dict(responses)
    if len(responses) != len(states) or by_index.keys() != set(range(len(states))):
        raise RuntimeError("Expected exactly one SFT ranking per state.")
    for index, item in enumerate(states):
        item["sft_response"] = by_index[index]
        item["sft_reference"] = ranking_outcome(tokenizer, item, by_index[index], limit, top_k)


def preference_log_ratio(model, accelerator, example, pad_id):
    prompt, chosen, rejected = example
    completions = (chosen, rejected)
    suffix = max(map(len, completions))
    width = len(prompt) + suffix
    ids = torch.full((2, width), pad_id, dtype=torch.long, device=accelerator.device)
    mask = torch.zeros_like(ids)
    targets = torch.full((2, suffix), -100, dtype=torch.long, device=accelerator.device)
    for index, completion in enumerate(completions):
        tokens = prompt + completion
        ids[index, -len(tokens):] = torch.tensor(tokens, device=accelerator.device)
        mask[index, -len(tokens):] = 1
        targets[index, -len(completion):] = ids[index, -len(completion):]
    with accelerator.autocast():
        logits = model(input_ids=ids, attention_mask=mask,
                       position_ids=(mask.cumsum(-1) - 1).clamp_min(0),
                       use_cache=False, logits_to_keep=suffix + 1).logits[:, :-1]
    log_probs = -F.cross_entropy(logits.float().transpose(1, 2), targets, reduction="none")
    return log_probs[0].sum() - log_probs[1].sum()


def preference_warmup(model, optimizer, accelerator, tokenizer, train, answer_batch, args, limit, top_k,
                      max_tokens, progress, seed):
    order = list(range(len(train)))
    rng = Random(seed)
    rng.shuffle(order)
    if args.branch_selection == "priority":
        order.sort(key=lambda index: (train[index]["cross_session"], is_hard_state(train[index], top_k)),
                   reverse=True)
    unwrapped = accelerator.unwrap_model(model)
    candidates = order[accelerator.process_index::accelerator.num_processes]
    local = []
    examples = []
    generated = 0
    for step, index in enumerate(candidates, 1):
        if generated + 2 > args.preference_answer_budget:
            break
        item = train[index]
        actions = replacement_actions(tokenizer, item, limit, top_k)
        if args.branch_selection == "random":
            alternatives = list(actions)
            rng.shuffle(alternatives)
            actions = iter(alternatives)
        pair = next(actions, None)
        if pair is None:
            continue
        baseline, alternative, first, second, outgoing, incoming, _ = pair
        completions = [
            tokenizer.encode(action, add_special_tokens=False) + [tokenizer.eos_token_id]
            for action in (baseline, alternative)
        ]
        if any(len(tokens) > max_tokens for tokens in completions):
            continue
        result = compare_answer_contexts(tokenizer, item, first["visible_ids"], second["visible_ids"], answer_batch)
        if result is None:
            continue
        generated += 2
        (left, right), statuses = result
        chosen = None
        if left is not None and right is not None and abs(left - right) >= args.preference_min_f1_delta:
            chosen = int(right > left)
            completion_pair = (item["prompt_ids"], completions[chosen], completions[1 - chosen])
            with torch.no_grad():
                reference = preference_log_ratio(unwrapped, accelerator, completion_pair, tokenizer.pad_token_id).item()
            if not torch.isfinite(torch.tensor(reference)):
                raise RuntimeError("Non-finite preference reference log ratio.")
            examples.append((index, completion_pair, reference))
        local.append({
            "sample_id": item["sample_id"], "qa_sign": item["qa_sign"], "trajectory": item["trajectory"],
            "baseline": baseline, "alternative": alternative, "outgoing": outgoing, "incoming": incoming,
            "answer_f1": [left, right], "answer_status": statuses, "chosen": chosen,
            "retrieval_rewards": [first["retrieval_reward"], second["retrieval_reward"]],
        })
        progress("Score one-memory replacements", generated, args.preference_answer_budget)
    logs = gather_object(local)
    examples = sorted(gather_object(examples))
    if accelerator.is_main_process:
        with (args.output_dir / "preference_pairs.jsonl").open("w", encoding="utf-8") as stream:
            for row in logs:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    if not examples:
        accelerator.print("Preference warmup found no usable F1 differences.")
        return {"pairs": len(logs), "preferences": 0, "optimizer_steps": 0}

    loader = accelerator.prepare(DataLoader(range(len(examples)), batch_size=1, shuffle=False))
    model.train()
    updates = 0
    for step, index in enumerate(loader, 1):
        _, example, reference = examples[int(index.item())]
        optimizer.zero_grad(set_to_none=True)
        ratio = preference_log_ratio(model, accelerator, example, tokenizer.pad_token_id)
        loss = -F.logsigmoid(args.preference_beta * (ratio - reference))
        accelerator.backward(loss)
        accelerator.clip_grad_norm_((param for param in model.parameters() if param.requires_grad), 1.0)
        optimizer.step()
        updates += not accelerator.optimizer_step_was_skipped
        progress("Preference warmup", step, len(loader))
    model.eval()
    return {"pairs": len(logs), "preferences": len(examples), "optimizer_steps": updates}


def validate(model, accelerator, tokenizer, states, loader, limit, top_k, max_tokens, progress, *, use_cache):
    started = monotonic()
    scores = []
    for step, index in enumerate(loader, 1):
        item = states[int(index.item())]
        response = item["sft_response"]
        if not use_cache:
            tokens = generate_group(model, accelerator, tokenizer, item["prompt_ids"], 1, max_tokens, False)[0]
            response = tokenizer.decode(tokens, skip_special_tokens=True)
        score = score_ranking(tokenizer, item, response, limit, top_k)
        local = torch.tensor([[
            score["recall"], item["baseline_recall"], score["full"], item["baseline_full"],
            score["valid"], score["selected"] > 0, item["cross_session"], score["reward"],
            item["sft_reference"]["recall"], item["sft_reference"]["full"],
            score["gained"], score["lost"], score["details_gained"], score["details_lost"],
        ]], device=accelerator.device, dtype=torch.float64)
        scores.extend(accelerator.gather_for_metrics(local).cpu().tolist())
        progress("Validation retrieval", step, len(loader))
    return {
        "questions": len(scores),
        "context_evidence_recall": mean(row[0] for row in scores),
        "hybrid_context_evidence_recall": mean(row[1] for row in scores),
        "cross_session_questions": sum(int(row[6]) for row in scores),
        "cross_session_questions_with_all_evidence": sum(int(row[2]) for row in scores),
        "hybrid_cross_session_questions_with_all_evidence": sum(int(row[3]) for row in scores),
        "questions_gaining_evidence": sum(row[0] > row[1] for row in scores),
        "questions_losing_evidence": sum(row[0] < row[1] for row in scores),
        "sft_context_evidence_recall": mean(row[8] for row in scores),
        "sft_cross_session_questions_with_all_evidence": sum(int(row[9]) for row in scores),
        "questions_gaining_sources_vs_sft": sum(row[10] > 0 for row in scores),
        "questions_losing_sources_vs_sft": sum(row[11] > 0 for row in scores),
        "questions_gaining_details_vs_sft": sum(row[12] > 0 for row in scores),
        "questions_losing_details_vs_sft": sum(row[13] > 0 for row in scores),
        "invalid_selections": sum(not row[4] for row in scores),
        "nonempty_selections": sum(bool(row[5]) for row in scores),
        "reward": mean(row[7] for row in scores),
        "seconds": monotonic() - started,
    }


def main():
    parser = argparse.ArgumentParser(description="GRPO for the independent Qwen QA reranker LoRA.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--sft-adapter", type=Path, required=True)
    parser.add_argument("--sft-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, help="LoCoMo CSV directory for training answer labels. Defaults to config.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-6)
    parser.add_argument("--early-stop-patience", type=int, default=0, help="Zero disables early stopping.")
    parser.add_argument("--order-answer-budget", type=int, default=0)
    parser.add_argument("--replacement-answer-budget", type=int, default=16,
                        help="Maximum single-replacement answer generations per rank per GRPO epoch.")
    parser.add_argument("--preference-answer-budget", type=int, default=32,
                        help="Maximum paired answer generations per rank for a single preference warmup pass.")
    parser.add_argument("--branch-selection", choices=("priority", "random"), default="priority",
                        help="Selection strategy for paired QA under the same answer budget.")
    parser.add_argument("--preference-min-f1-delta", type=float, default=0.1)
    parser.add_argument("--preference-beta", type=float, default=0.1)
    parser.add_argument("--replacement-answer-weight", type=float, default=0.5)
    args = parser.parse_args()
    if args.epochs < 1 or args.group_size < 2 or args.learning_rate <= 0 or args.early_stop_patience < 0:
        parser.error("Expected positive epochs and LR, at least two samples, and non-negative patience.")
    if min(args.order_answer_budget, args.replacement_answer_budget, args.preference_answer_budget) < 0:
        parser.error("Answer budgets must be non-negative.")
    if not (0 < args.preference_min_f1_delta <= 1 and args.preference_beta > 0
            and args.replacement_answer_weight >= 0):
        parser.error("Invalid preference or replacement reward settings.")
    answer_enabled = max(args.order_answer_budget, args.replacement_answer_budget, args.preference_answer_budget) >= 2
    if args.output_dir.exists():
        parser.error("Choose a new output directory for this run.")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    answer_format = config.setdefault("qa_answer_format", DEFAULT_QA_ANSWER_FORMAT)
    if answer_format not in QA_ANSWER_FORMATS:
        parser.error(f"Unknown qa_answer_format: {answer_format!r}")
    args.data_dir = args.data_dir or config.get("data_dir")
    limit = int(config["max_prompt_tokens"])
    top_k = int(config["qa_retrieval_top_k"])
    max_tokens = min(RESPONSE_TOKENS, int(config["max_response_tokens"]))
    if limit < 1 or max_tokens < 1:
        parser.error("Expected positive prompt and completion token limits.")
    validate_reranker_data(args.sft_dir, SPLIT_IDS, top_k, False)
    manifest = json.loads((args.sft_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    candidate_method = manifest.get("candidate_method", "hybrid")
    if candidate_method not in QA_CANDIDATE_METHODS:
        parser.error(f"Unknown candidate method in the SFT dataset: {candidate_method!r}")
    if config.get("qa_reranker_candidate_method", candidate_method) != candidate_method:
        parser.error("The configured reranker candidate method must match the SFT dataset.")
    config["qa_reranker_candidate_method"] = candidate_method
    config["qa_reranker_training_manifest"] = manifest
    provenance = args.sft_adapter / "sft_data_provenance.json"
    config["qa_reranker_sft_provenance"] = (
        json.loads(provenance.read_text(encoding="utf-8")) if provenance.is_file() else None
    )

    accelerator = Accelerator(mixed_precision="fp16" if torch.cuda.is_available() else "no")
    if accelerator.distributed_type not in (DistributedType.NO, DistributedType.MULTI_GPU):
        parser.error("Use standalone inference or the DDP Accelerate config for reranker GRPO.")
    progress = Progress(accelerator.is_main_process)
    set_seed(int(config["seed"]), device_specific=True)
    comparison_rng = (
        Random(int(config["seed"]) + accelerator.process_index) if args.branch_selection == "random" else None
    )
    progress.begin("Load reranker")
    progress("Load data and SFT LoRA", 0, 1)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    tokenizer.pad_token_id = tokenizer.eos_token_id
    train = load_states(args.sft_dir, "train", tokenizer, limit, top_k, answer_format)
    validation = load_states(args.sft_dir, "val", tokenizer, limit, top_k, answer_format)
    if answer_enabled:
        if not args.data_dir:
            parser.error("Paired answer rewards need --data-dir or data_dir in the config.")
        if min(int(config.get("qa_batch_size", 2)), int(config["max_answer_tokens"])) < 1:
            parser.error("QA batch size and answer token limit must be positive.")
        attach_training_answers(train, args.data_dir)
    base = AutoModelForCausalLM.from_pretrained(
        args.model_path, local_files_only=True, attn_implementation="sdpa",
        torch_dtype=torch.float16 if accelerator.device.type == "cuda" else torch.float32,
        attention_dropout=0.0,
    )
    model = PeftModel.from_pretrained(base, args.sft_adapter, is_trainable=True)
    if not any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("The SFT LoRA has no trainable parameters.")
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=args.learning_rate, weight_decay=0.0,
    )
    model, optimizer = accelerator.prepare(model, optimizer)
    answer_batch = partial(
        generate_answers, accelerator.unwrap_model(model), tokenizer,
        device=accelerator.device, batch_size=int(config.get("qa_batch_size", 2)),
        max_new_tokens=int(config["max_answer_tokens"]),
    ) if answer_enabled else None
    model.eval()
    progress("Load data and SFT LoRA", 1, 1)
    for split, items in (("train", train), ("val", validation)):
        progress.begin(f"Prepare SFT reference | {split}")
        cache_sft_rankings(model, accelerator, tokenizer, items, limit, top_k, max_tokens, progress)
    hard_indices = [index for index, item in enumerate(train) if is_hard_state(item, top_k)]
    detail_states = sum(bool(item["candidate_details"]) for item in train)
    # All ranks process the same number of groups; each group stays within one rank.
    sampler = torch.Generator().manual_seed(int(config["seed"]))
    train_loader = DataLoader([*range(len(train)), *hard_indices], batch_size=1, shuffle=True, generator=sampler)
    val_loader = DataLoader(range(len(validation)), batch_size=1)
    train_loader, val_loader = accelerator.prepare(train_loader, val_loader)
    progress.finish()
    accelerator.print(f"Fixed states train={len(train)} hard={len(hard_indices)} val={len(validation)} "
                      f"group_size={args.group_size} train_with_detail_labels={detail_states}")

    best_score = None
    best_epoch = 0
    out = args.output_dir
    if accelerator.is_main_process:
        out.mkdir(parents=True, exist_ok=False)
        (out / "run_config.json").write_text(
            json.dumps({**config, **vars(args), "hard_states": len(hard_indices),
                        "train_states_with_detail_labels": detail_states}, default=str, indent=2)
            + "\n", encoding="utf-8",
        )
        with (out / "sft_rankings.jsonl").open("w", encoding="utf-8") as stream:
            for split, items in (("train", train), ("val", validation)):
                for item in items:
                    reference = item["sft_reference"]
                    entry = {key: item[key] for key in ("sample_id", "qa_sign", "trajectory", "sft_response")}
                    stream.write(json.dumps({
                        **entry, "split": split, "visible_ids": reference["visible_ids"],
                        "sources": sorted(reference["sources"]), "details": sorted(reference["details"]),
                        "valid": reference["valid"], "hard": is_hard_state(item, top_k),
                    }, ensure_ascii=False) + "\n")
    accelerator.wait_for_everyone()
    warmed_up = False
    if args.preference_answer_budget >= 2:
        progress.begin("Generate preferences and warm up reranker")
        warmup = preference_warmup(model, optimizer, accelerator, tokenizer, train, answer_batch, args,
                                   limit, top_k, max_tokens, progress,
                                   int(config["seed"]) + accelerator.process_index)
        warmed_up = bool(warmup["optimizer_steps"])
        if warmed_up:
            save_adapter(model, accelerator, out / "preference_adapter")
        # Reset optimizer moments between the preference and on-policy objectives.
        optimizer.state.clear()
        if accelerator.is_main_process:
            (out / "preference_metrics.json").write_text(json.dumps(warmup, indent=2) + "\n", encoding="utf-8")
        progress.finish()
    for epoch in range(args.epochs + 1):
        stats = torch.zeros(19, device=accelerator.device, dtype=torch.float64)
        progress.begin(f"Reranker GRPO | Epoch {epoch}/{args.epochs}")
        if epoch:
            answer_budget = args.order_answer_budget
            replacement_budget = args.replacement_answer_budget
            train_loader.set_epoch(epoch)
            for step, index in enumerate(train_loader, 1):
                item = train[int(index.item())]
                prompt = item["prompt_ids"]
                started = monotonic()
                model.eval()
                completions = generate_group(model, accelerator, tokenizer, prompt, args.group_size, max_tokens, True)
                responses = tokenizer.batch_decode(completions, skip_special_tokens=True)
                scores = [score_ranking(tokenizer, item, response, limit, top_k) for response in responses]
                retrieval_signal = has_retrieval_signal(scores)
                replacement_deltas, replacement_generations, replacement_valid = answer_replacement_deltas(
                    tokenizer, item, scores, answer_batch, replacement_budget, rng=comparison_rng,
                )
                replacement_budget -= replacement_generations
                order_deltas, answer_generations = answer_order_deltas(
                    tokenizer, item, scores, answer_batch, answer_budget,
                )
                answer_budget -= answer_generations
                rewards = [
                    score["reward"] + args.replacement_answer_weight * replacement + 0.2 * order
                    for score, replacement, order in zip(scores, replacement_deltas, order_deltas, strict=True)
                ]
                advantages = relative_advantages(rewards)
                sampled = monotonic()
                model.train()
                loss, updated = update_group(model, optimizer, accelerator, prompt, completions, advantages)
                finished = monotonic()
                stats += stats.new_tensor([
                    1, bool(any(advantages)), updated, loss, mean(rewards), sum(s["valid"] for s in scores),
                    sum(s["gained"] for s in scores), sum(s["lost"] for s in scores),
                    sampled - started, finished - sampled,
                    sum(s["details_gained"] for s in scores), sum(s["details_lost"] for s in scores),
                    replacement_generations,
                    retrieval_signal, bool(answer_generations), any(order_deltas), answer_generations,
                    replacement_valid, any(replacement_deltas),
                ])
                progress("Sample rankings and update LoRA", step, len(train_loader))
        totals = accelerator.reduce(stats, reduction="sum").tolist()
        model.eval()
        metrics = validate(model, accelerator, tokenizer, validation, val_loader, limit, top_k, max_tokens,
                           progress, use_cache=epoch == 0 and not warmed_up)
        score = (metrics["reward"], metrics["cross_session_questions_with_all_evidence"],
                 metrics["context_evidence_recall"],
                 -metrics["invalid_selections"])
        if epoch:
            save_adapter(model, accelerator, out / f"checkpoint-{epoch:04d}")
        if best_score is None or score > best_score:
            save_adapter(model, accelerator, out / "adapter")
            best_score = score
            best_epoch = epoch
        groups = max(1, totals[0])
        progress.finish()
        report = {
            "epoch": epoch, "best_epoch": best_epoch, "train_groups": int(totals[0]),
            "stage": "preference" if epoch == 0 and warmed_up else "sft" if epoch == 0 else "grpo",
            "nonzero_advantage_groups": int(totals[1]),
            "optimizer_steps": int(totals[2] / accelerator.num_processes),
            "mean_loss": totals[3] / groups, "mean_reward": totals[4] / groups,
            "valid_samples": int(totals[5]), "gained_sources": int(totals[6]), "lost_sources": int(totals[7]),
            "mean_rank_sampling_seconds": totals[8] / accelerator.num_processes,
            "mean_rank_update_seconds": totals[9] / accelerator.num_processes,
            "nonzero_advantage_rate": totals[1] / groups,
            "gained_details_vs_sft": int(totals[10]), "lost_details_vs_sft": int(totals[11]),
            "answer_replacement_generations": int(totals[12]),
            "answer_replacement_compared_groups": int(totals[12]) // 2,
            "nonzero_valid_retrieval_groups": int(totals[13]),
            "nonzero_valid_retrieval_rate": totals[13] / groups,
            "answer_order_compared_groups": int(totals[14]),
            "nonzero_answer_order_groups": int(totals[15]),
            "answer_order_generations": int(totals[16]),
            "answer_replacement_valid_groups": int(totals[17]),
            "nonzero_answer_replacement_groups": int(totals[18]),
            "validation": metrics,
        }
        if accelerator.is_main_process:
            with (out / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(report) + "\n")
        accelerator.print(json.dumps(report))
        if epoch and args.early_stop_patience and epoch - best_epoch >= args.early_stop_patience:
            break
    progress.close()
    accelerator.print(f"best_retrieval_epoch={best_epoch} retrieval_adapter={out / 'adapter'}")


if __name__ == "__main__":
    main()
