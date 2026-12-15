from __future__ import annotations

import argparse
import hashlib
import json
from math import isfinite
import os
from pathlib import Path
from random import Random
import shutil
import sys

import torch
import torch.nn.functional as F
from accelerate import Accelerator, DistributedType
from accelerate.utils import set_seed
from peft import get_peft_model, get_peft_model_state_dict
from safetensors.torch import save_file
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from prepare_locomo import SPLIT_IDS

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from memoryr2_v1.policy import lora_config
from memoryr2_v1.json_utils import DEFAULT_QA_ANSWER_FORMAT
from memoryr2_v1.progress import Progress
from memoryr2_v1.prompts import align_manager_supervision, pack_answer_context, trim_prompt_ids
from memoryr2_v1.qa_reranker import (
    CANDIDATE_LIMIT, RESPONSE_TOKENS, evidence_ids, pack_reranker_prompt, rank_selection, supervised_selection,
)
from memoryr2_v1.rewards import evidence_recall


def load_examples(path, split, allowed_ids, role, tokenizer, config, validation=None):
    examples = []
    positive_examples, hard_examples, empty_examples = [], [], []
    seen = set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        row = json.loads(line)
        if row["split"] != split or row["sample_id"] not in allowed_ids:
            raise ValueError(f"Unexpected conversation in {path}: {row['sample_id']}")
        seen.add(row["sample_id"])
        if role == "manager":
            row["prompt"], row["target"] = align_manager_supervision(row["prompt"], row["target"])
        if role == "qa_reranker":
            top_k = int(config["qa_retrieval_top_k"])
            prompt, candidates = pack_reranker_prompt(
                tokenizer, row["question"], row["candidates"], config["max_prompt_tokens"], top_k,
            )
            if not candidates:
                raise ValueError(f"No candidates fit the prompt in {path}: {row['sample_id']}")
            coverages = [{tuple(detail) for detail in record["supporting_details"]} for record in candidates]
            target = supervised_selection(coverages, top_k)
            if split == "train" and not target["selected_memory_ids"] and row["label"] != "empty":
                continue
        else:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": row["prompt"]}],
                tokenize=True, add_generation_prompt=True,
            )
            target = row["target"]
        required_ids = set(row.get("required_dia_ids", []))
        if len(prompt) > config["max_prompt_tokens"] and role == "extractor":
            prefix, dialogue_and_suffix = row["prompt"].split("\nDialogue:\n", 1)
            dialogue, suffix = dialogue_and_suffix.rsplit("\n\nOutput schema:", 1)
            dialogue_lines = dialogue.splitlines()
            required_lines = [
                line for line in dialogue_lines
                if line.startswith("[")
                and line.partition("]")[0].lstrip("[").lower() in required_ids
            ]
            if len(required_lines) != len(required_ids):
                raise ValueError(f"Required labelled turns are missing in {path}: {row['sample_id']}")
            selected = set(required_lines)
            candidates = [line for line in dialogue_lines if line not in selected]
            midpoint = len(candidates) // 2
            candidates.sort(key=lambda line: abs(dialogue_lines.index(line) - midpoint))
            for candidate in candidates:
                trial_lines = [line for line in dialogue_lines if line in selected | {candidate}]
                trial_prompt = (
                    f"{prefix}\nDialogue:\n" + "\n".join(trial_lines)
                    + "\n\nOutput schema:" + suffix
                )
                trial_ids = tokenizer.apply_chat_template(
                    [{"role": "user", "content": trial_prompt}],
                    tokenize=True, add_generation_prompt=True,
                )
                if len(trial_ids) <= config["max_prompt_tokens"]:
                    selected.add(candidate)
            selected_lines = [line for line in dialogue_lines if line in selected]
            prompt_text = (
                f"{prefix}\nDialogue:\n" + "\n".join(selected_lines)
                + "\n\nOutput schema:" + suffix
            )
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt_text}],
                tokenize=True, add_generation_prompt=True,
            )
            if len(prompt) > config["max_prompt_tokens"]:
                raise ValueError(f"Labelled source turns exceed the prompt limit in {row['sample_id']}")
        elif len(prompt) > config["max_prompt_tokens"]:
            raise ValueError(f"{role} prompt exceeds token limit in {row['sample_id']}")
        prompt = trim_prompt_ids(prompt, config["max_prompt_tokens"])
        if role == "extractor":
            target = {"facts": target["facts"][:int(config["max_facts_per_chunk"])]}
        response_limit = config["max_response_tokens"]
        if role == "qa_reranker":
            response_limit = min(response_limit, RESPONSE_TOKENS)
        while True:
            text = json.dumps(target, ensure_ascii=False, separators=(",", ":"))
            ids = tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
            if len(ids) <= response_limit:
                example = (torch.tensor(prompt + ids), len(ids))
                if validation is not None:
                    ranked = row["candidates"] + row.get("fallback_candidates", [])
                    expected = set(row["expected_evidence_ids"])
                    _, visible = pack_answer_context(
                        tokenizer, row["question"], ranked, config["max_prompt_tokens"], top_k=top_k,
                        answer_format=config.get("qa_answer_format", DEFAULT_QA_ANSWER_FORMAT),
                    )
                    validation.append({
                        "question": row["question"],
                        "expected": expected,
                        "answerable": row["answerable"],
                        "cross_session": len({value.split(":", 1)[0] for value in expected}) > 1,
                        "ranked": ranked,
                        "candidates": candidates,
                        "baseline": evidence_recall(expected, evidence_ids(visible)),
                        "supervised": bool(target["selected_memory_ids"]) or row["label"] == "empty",
                    })
                    examples.append((*example, len(validation) - 1))
                elif role == "qa_reranker":
                    positions = target["selected_memory_ids"]
                    if positions:
                        positive_examples.append(example)
                        if any(pos > top_k for pos in positions):
                            hard_examples.append(example)
                    else:
                        empty_examples.append(example)
                else:
                    examples.append(example)
                break
            if role != "extractor" or len(target["facts"]) < 2:
                raise ValueError(f"Target exceeds max_response_tokens in {path}: {row['sample_id']}")
            target = {"facts": target["facts"][:-1]}
            required_ids = {fact["dia_id"] for fact in target["facts"]}
    if role == "qa_reranker" and split == "train":
        Random(int(config["seed"])).shuffle(empty_examples)
        examples = positive_examples + hard_examples + empty_examples[:len(positive_examples) // 3]
        if not positive_examples:
            raise ValueError(f"No supervised positive QA reranker examples in {path}.")
    if seen != set(allowed_ids) or not examples:
        raise ValueError(f"{path} must include all {split} conversations and usable examples.")
    return examples


def example_loss(model, batch):
    ids, target_length = batch[:2]
    length = int(target_length.item())
    output = model(input_ids=ids, logits_to_keep=length + 1, use_cache=False)
    return F.cross_entropy(output.logits[0, :-1].float(), ids[0, -length:])


def augmented_extractor_ids(directory, splits):
    manifest = json.loads((directory / "augmentation_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != "memoryr2-extractor-augmentation-v1":
        raise ValueError("Unexpected extractor augmentation manifest schema.")
    if (set(manifest["locomo_train_ids"]) != set(splits["train"])
            or set(manifest["locomo_validation_ids"]) != set(splits["val"])):
        raise ValueError("Extractor augmentation does not match the LoCoMo split.")
    extra_ids = manifest["synthetic_ids"]
    reserved = {item for ids in splits.values() for item in ids}
    if (not isinstance(extra_ids, list) or not extra_ids
            or any(not isinstance(item, str) or not item.startswith("synthetic-cov-") for item in extra_ids)
            or len(set(extra_ids)) != len(extra_ids) or reserved.intersection(extra_ids)):
        raise ValueError("Expected distinct synthetic training conversations outside the LoCoMo split.")
    for filename in ("extractor_train.jsonl", "extractor_val.jsonl"):
        digest = hashlib.sha256((directory / filename).read_bytes()).hexdigest()
        if digest != manifest["sha256"][filename]:
            raise ValueError(f"Extractor augmentation checksum mismatch: {filename}")
    return set(splits["train"]) | set(extra_ids)


def memory_role_splits(directory, splits, role):
    manifest = json.loads((directory / "memory_role_augmentation_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != "memoryr2-memory-role-augmentation-v1":
        raise ValueError("Unexpected memory role augmentation manifest schema.")
    reserved = {sample_id for ids in splits.values() for sample_id in ids}
    allowed = {}
    for split, label in (("train", "train"), ("val", "validation")):
        if set(manifest[f"locomo_{label}_ids"]) != set(splits[split]):
            raise ValueError("Memory role data does not match the LoCoMo split.")
        synthetic = manifest[f"synthetic_{label}_ids"]
        if (not isinstance(synthetic, list) or not synthetic
                or any(not isinstance(item, str) or not item.startswith("synthetic-memory-cov-")
                       for item in synthetic)
                or len(synthetic) != len(set(synthetic)) or reserved.intersection(synthetic)):
            raise ValueError("Expected distinct synthetic memory conversations outside the LoCoMo split.")
        reserved.update(synthetic)
        allowed[split] = set(synthetic)
        if role == "manager":
            allowed[split].update(splits[split])
        filename = f"{role}_{split}.jsonl"
        checksum = hashlib.sha256((directory / filename).read_bytes()).hexdigest()
        if checksum != manifest["sha256"][filename]:
            raise ValueError(f"Memory role augmentation checksum mismatch: {filename}")
    return allowed


def save_adapter(model, accelerator, output):
    state = accelerator.get_state_dict(model)
    if accelerator.is_main_process:
        output.mkdir(parents=True, exist_ok=True)
        unwrapped = accelerator.unwrap_model(model)
        state = get_peft_model_state_dict(unwrapped, state_dict=state)
        saved = output / "adapter_model.safetensors"
        temporary = saved.with_suffix(".tmp")
        save_file({key: tensor.detach().cpu().contiguous() for key, tensor in state.items()}, str(temporary))
        unwrapped.peft_config["default"].save_pretrained(output)
        os.replace(temporary, saved)
    accelerator.wait_for_everyone()


def validate_reranker_data(directory, splits, top_k, allow_preview):
    manifest = json.loads((directory / "dataset_manifest.json").read_text(encoding="utf-8"))
    if manifest["schema"] != "memoryr2-qa-reranker-sft-v2":
        raise ValueError("Unexpected QA reranker dataset schema.")
    ranking = manifest["candidate_retrieval"]
    if not allow_preview and (ranking["train"] != "hybrid" or ranking["val"] not in {"hybrid", "logged_hybrid"}):
        raise ValueError("Rebuild QA reranker data with --encoder-path to match production hybrid retrieval.")
    if not 1 <= top_k <= CANDIDATE_LIMIT or top_k != manifest["top_k"]:
        raise ValueError("QA reranker Top-K must match the dataset manifest.")
    for split in ("train", "val"):
        if set(manifest["split_ids"][split]) != set(splits[split]):
            raise ValueError(f"Unexpected QA reranker {split} conversations.")
        filename = f"qa_reranker_{split}.jsonl"
        checksum = hashlib.sha256((directory / filename).read_bytes()).hexdigest()
        if checksum != manifest["sha256"][filename]:
            raise ValueError(f"QA reranker checksum mismatch: {filename}")


def score_reranker_batch(model, accelerator, tokenizer, batch, item, config):
    top_k = int(config["qa_retrieval_top_k"])
    limit = int(config["max_prompt_tokens"])
    input_ids = batch[0][:, :-int(batch[1].item())]
    with accelerator.autocast():
        output = accelerator.unwrap_model(model).generate(
            input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
            max_new_tokens=min(RESPONSE_TOKENS, int(config["max_response_tokens"])),
            do_sample=False, top_p=None, top_k=None, temperature=None, use_cache=True,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            synced_gpus=accelerator.distributed_type == DistributedType.DEEPSPEED,
        )
    response = tokenizer.decode(output[0, input_ids.shape[1]:], skip_special_tokens=True)
    ranked, selected, valid = rank_selection(item["ranked"], item["candidates"], response, top_k)
    _, visible = pack_answer_context(
        tokenizer, item["question"], ranked, limit, top_k=top_k,
        answer_format=config.get("qa_answer_format", DEFAULT_QA_ANSWER_FORMAT),
    )
    recall = evidence_recall(item["expected"], evidence_ids(visible))
    return [recall, item["baseline"], item["answerable"] and bool(item["expected"]),
            item["cross_session"], valid, bool(selected)]


def summarize_reranker(scores):
    labeled = [row for row in scores if row[2]]
    cross = [row for row in labeled if row[3]]
    return {
        "answerable_labeled_questions": len(labeled),
        "context_evidence_recall": sum(row[0] for row in labeled) / max(len(labeled), 1),
        "hybrid_context_evidence_recall": sum(row[1] for row in labeled) / max(len(labeled), 1),
        "cross_session_questions": len(cross),
        "cross_session_questions_with_all_evidence": sum(row[0] == 1.0 for row in cross),
        "hybrid_cross_session_questions_with_all_evidence": sum(row[1] == 1.0 for row in cross),
        "questions_gaining_evidence": sum(row[0] > row[1] for row in labeled),
        "questions_losing_evidence": sum(row[0] < row[1] for row in labeled),
        "valid_selections": sum(bool(row[4]) for row in scores),
        "nonempty_selections": sum(bool(row[5]) for row in scores),
    }


def main():
    parser = argparse.ArgumentParser(description="Supervised Qwen LoRA training.")
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).resolve().parent / "configs/train.json",
    )
    parser.add_argument("--role", choices=("extractor", "matcher", "manager", "qa_reranker"), required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--sft-dir", type=Path, required=True)
    parser.add_argument("--extractor-augmentation", action="store_true",
                        help="Allow the synthetic extractor training IDs recorded in the SFT directory.")
    parser.add_argument("--memory-role-augmentation", action="store_true",
                        help="Use the matcher or manager split recorded in the memory role manifest.")
    parser.add_argument("--allow-lexical-preview", action="store_true",
                        help="Allow a local lexical preview dataset for a diagnostic run.")
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument(
        "--early-stop-patience", type=int, default=0,
        help="Stop after this many epochs without a lower validation loss. Zero disables early stopping.",
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.learning_rate <= 0:
        parser.error("Epochs and learning rate must be positive.")
    if args.early_stop_patience < 0:
        parser.error("--early-stop-patience must be non-negative.")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    splits = json.loads(args.split_manifest.read_text(encoding="utf-8"))["split_ids"]
    if {name: set(ids) for name, ids in splits.items()} != {
        name: set(ids) for name, ids in SPLIT_IDS.items()
    }:
        parser.error("Expected the Memory-R2 split with two train, one validation and seven test conversations.")
    if args.extractor_augmentation and args.role != "extractor":
        parser.error("--extractor-augmentation is only available for extractor SFT.")
    if args.memory_role_augmentation and args.role not in {"matcher", "manager"}:
        parser.error("--memory-role-augmentation is only available for matcher and manager SFT.")
    if args.allow_lexical_preview and args.role != "qa_reranker":
        parser.error("--allow-lexical-preview is only available for QA reranker SFT.")
    try:
        if args.role == "qa_reranker":
            validate_reranker_data(args.sft_dir, splits, int(config["qa_retrieval_top_k"]), args.allow_lexical_preview)
        elif args.memory_role_augmentation:
            splits = memory_role_splits(args.sft_dir, splits, args.role)
        elif args.extractor_augmentation:
            splits["train"] = augmented_extractor_ids(args.sft_dir, splits)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))

    use_deepspeed = os.environ.get("ACCELERATE_USE_DEEPSPEED", "").lower() == "true"
    accelerator = (
        Accelerator() if use_deepspeed
        else Accelerator(mixed_precision="fp16" if torch.cuda.is_available() else "no")
    )
    progress = Progress(accelerator.is_main_process)
    progress.begin(f"SFT {args.role}")
    progress("Load tokenizer and data", 0, 1)
    set_seed(int(config["seed"]))
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    loaders = []
    reranker_validation = [] if args.role == "qa_reranker" else None
    for split in ("train", "val"):
        path = args.sft_dir / f"{args.role}_{split}.jsonl"
        rows = load_examples(path, split, splits[split], args.role, tokenizer, config,
                             validation=reranker_validation if split == "val" else None)
        if accelerator.is_main_process:
            progress.finish()
            print(f"SFT {args.role} {split}: {len(rows)} examples", flush=True)
        loaders.append(DataLoader(rows, batch_size=1, shuffle=split == "train"))
    progress("Load tokenizer and data", 1, 1)
    progress("Load model", 0, 1)
    base = AutoModelForCausalLM.from_pretrained(
        args.model_path, local_files_only=True, attn_implementation="sdpa",
        torch_dtype=torch.float16 if accelerator.device.type == "cuda" else torch.float32,
    )
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model = get_peft_model(base, lora_config(config))
    base.config.use_cache = False
    if hasattr(base, "enable_input_require_grads"):
        base.enable_input_require_grads()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)
    model, optimizer, train, val = accelerator.prepare(model, optimizer, *loaders)
    progress("Load model", 1, 1)
    best_loss = float("inf")
    best_epoch = 0
    best_score = None
    for epoch in range(1, args.epochs + 1):
        progress.begin(f"SFT {args.role} | Epoch {epoch}/{args.epochs}")
        model.train()
        progress("Train", 0, len(train))
        train_losses = []
        for index, batch in enumerate(train, 1):
            loss = example_loss(model, batch)
            accelerator.backward(loss)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            train_losses.append(float(loss.detach().item()))
            progress("Train", index, len(train))
        checkpoint = args.output_dir / f"checkpoint-{epoch:04d}"
        progress("Save trained adapter", 0, 1)
        save_adapter(model, accelerator, checkpoint)
        progress("Save trained adapter", 1, 1)
        model.eval()
        progress("Validation loss", 0, len(val))
        losses = []
        reranker_scores = []
        with torch.no_grad():
            for index, batch in enumerate(val, 1):
                loss = example_loss(model, batch)
                if reranker_validation is None:
                    losses.extend(accelerator.gather_for_metrics(loss.reshape(1)).cpu().tolist())
                else:
                    item = reranker_validation[int(batch[2].item())]
                    values = score_reranker_batch(model, accelerator, tokenizer, batch, item, config)
                    metrics = loss.new_tensor([[loss.item(), item["supervised"], *values]], dtype=torch.float32)
                    for gathered in accelerator.gather_for_metrics(metrics).cpu().tolist():
                        if gathered[1]:
                            losses.append(gathered[0])
                        reranker_scores.append(gathered[2:])
                progress("Validation loss", index, len(val))
        validation_loss = sum(losses) / len(losses) if losses else float("inf")
        metrics = {"epoch": epoch, "validation_loss": validation_loss}
        score = (-validation_loss,)
        if reranker_validation is not None:
            metrics.update(summarize_reranker(reranker_scores))
            score = (metrics["context_evidence_recall"],
                     metrics["cross_session_questions_with_all_evidence"], -validation_loss)
            accelerator.print(json.dumps(metrics, ensure_ascii=False))
        progress("Save validated adapter", 0, 1)
        if accelerator.is_main_process:
            validated = checkpoint.with_name(f"{checkpoint.name}-validated")
            validated.mkdir(parents=True, exist_ok=True)
            for filename in ("adapter_config.json", "adapter_model.safetensors"):
                shutil.copy2(checkpoint / filename, validated / filename)
            (validated / "validation_metrics.json").write_text(
                json.dumps(metrics) + "\n",
                encoding="utf-8",
            )
        if isfinite(validation_loss) and (best_score is None or score > best_score):
            progress("Save adapter", 0, 1)
            save_adapter(model, accelerator, args.output_dir)
            best_loss = validation_loss
            best_epoch = epoch
            best_score = score
            progress("Save adapter", 1, 1)
        accelerator.wait_for_everyone()
        progress("Save validated adapter", 1, 1)
        progress.finish()
        selected_loss_label = "selected_val_loss" if reranker_validation is not None else "best_val_loss"
        accelerator.print(f"SFT {args.role} epoch {epoch}: train_loss(rank0)={sum(train_losses) / len(train_losses):.4f} "
                          f"val_loss={validation_loss:.4f} {selected_loss_label}={best_loss:.4f}")
        # Every rank uses the same gathered validation losses.
        if args.early_stop_patience and epoch - best_epoch >= args.early_stop_patience:
            accelerator.print(f"SFT {args.role} early stop at epoch {epoch}")
            break
    if best_epoch == 0:
        raise RuntimeError("SFT produced no finite validation loss. Check the FP16 training run.")
    if accelerator.is_main_process:
        manifests = [args.split_manifest]
        if args.role == "qa_reranker":
            manifests.append(args.sft_dir / "dataset_manifest.json")
        elif args.memory_role_augmentation:
            manifests.append(args.sft_dir / "memory_role_augmentation_manifest.json")
        elif args.extractor_augmentation:
            manifests.append(args.sft_dir / "augmentation_manifest.json")
        provenance = {
            "role": args.role,
            "model": args.model_path,
            "best_epoch": best_epoch,
            "split_ids": {split: sorted(ids) for split, ids in splits.items()},
            "input_sha256": {
                split: hashlib.sha256((args.sft_dir / f"{args.role}_{split}.jsonl").read_bytes()).hexdigest()
                for split in ("train", "val")
            },
            "manifests": {str(path): json.loads(path.read_text(encoding="utf-8")) for path in manifests},
        }
        (args.output_dir / "sft_data_provenance.json").write_text(
            json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
    progress.close()
    accelerator.print(f"SFT {args.role} best_epoch={best_epoch} {selected_loss_label}={best_loss:.6f} "
                      f"adapter={args.output_dir}")


if __name__ == "__main__":
    main()

