from __future__ import annotations

import argparse
import hashlib
import json
from math import isfinite
import os
from pathlib import Path
import shutil
import sys

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import set_seed
from peft import get_peft_model, get_peft_model_state_dict
from safetensors.torch import save_file
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from prepare_locomo import SPLIT_IDS

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from memoryr2_v1.policy import lora_config
from memoryr2_v1.progress import Progress
from memoryr2_v1.prompts import trim_prompt_ids


def load_examples(path, split, allowed_ids, role, tokenizer, config):
    examples = []
    seen = set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        row = json.loads(line)
        if row["split"] != split or row["sample_id"] not in allowed_ids:
            raise ValueError(f"Unexpected conversation in {path}: {row['sample_id']}")
        seen.add(row["sample_id"])
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}],
            tokenize=True, add_generation_prompt=True,
        )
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
        target = row["target"]
        if role == "extractor":
            target = {"facts": target["facts"][:int(config["max_facts_per_chunk"])]}
        while True:
            text = json.dumps(target, ensure_ascii=False, separators=(",", ":"))
            ids = tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
            if len(ids) <= config["max_response_tokens"]:
                examples.append((torch.tensor(prompt + ids), len(ids)))
                break
            if role != "extractor" or len(target["facts"]) < 2:
                raise ValueError(f"Target exceeds max_response_tokens in {path}: {row['sample_id']}")
            target = {"facts": target["facts"][:-1]}
            required_ids = {fact["dia_id"] for fact in target["facts"]}
    if seen != set(allowed_ids) or not examples:
        raise ValueError(f"{path} must include all {split} conversations and usable examples.")
    return examples


def example_loss(model, batch):
    ids, target_length = batch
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


def main():
    parser = argparse.ArgumentParser(description="Supervised Qwen LoRA training.")
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).resolve().parent / "configs/train.json",
    )
    parser.add_argument("--role", choices=("extractor", "matcher", "manager"), required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--sft-dir", type=Path, required=True)
    parser.add_argument("--extractor-augmentation", action="store_true",
                        help="Allow the synthetic extractor training IDs recorded in the SFT directory.")
    parser.add_argument("--memory-role-augmentation", action="store_true",
                        help="Use the matcher or manager split recorded in the memory role manifest.")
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
    if args.memory_role_augmentation and args.role == "extractor":
        parser.error("--memory-role-augmentation is only available for matcher and manager SFT.")
    try:
        if args.memory_role_augmentation:
            splits = memory_role_splits(args.sft_dir, splits, args.role)
        elif args.extractor_augmentation:
            splits["train"] = augmented_extractor_ids(args.sft_dir, splits)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))

    accelerator = Accelerator(mixed_precision="fp16" if torch.cuda.is_available() else "no")
    progress = Progress(accelerator.is_main_process)
    progress.begin(f"SFT {args.role}")
    progress("Load tokenizer and data", 0, 1)
    set_seed(int(config["seed"]))
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    loaders = []
    for split in ("train", "val"):
        path = args.sft_dir / f"{args.role}_{split}.jsonl"
        rows = load_examples(path, split, splits[split], args.role, tokenizer, config)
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
        with torch.no_grad():
            for index, batch in enumerate(val, 1):
                loss = example_loss(model, batch)
                losses.extend(accelerator.gather_for_metrics(loss.reshape(1)).cpu().tolist())
                progress("Validation loss", index, len(val))
        validation_loss = sum(losses) / len(losses)
        progress("Save validated adapter", 0, 1)
        if accelerator.is_main_process:
            validated = checkpoint.with_name(f"{checkpoint.name}-validated")
            validated.mkdir(parents=True, exist_ok=True)
            for filename in ("adapter_config.json", "adapter_model.safetensors"):
                shutil.copy2(checkpoint / filename, validated / filename)
            (validated / "validation_metrics.json").write_text(
                json.dumps({"epoch": epoch, "validation_loss": validation_loss}) + "\n",
                encoding="utf-8",
            )
        if isfinite(validation_loss) and validation_loss < best_loss:
            progress("Save adapter", 0, 1)
            save_adapter(model, accelerator, args.output_dir)
            best_loss = validation_loss
            best_epoch = epoch
            progress("Save adapter", 1, 1)
        accelerator.wait_for_everyone()
        progress("Save validated adapter", 1, 1)
        progress.finish()
        accelerator.print(f"SFT {args.role} epoch {epoch}: train_loss(rank0)={sum(train_losses) / len(train_losses):.4f} "
                          f"val_loss={validation_loss:.4f} best_val_loss={best_loss:.4f}")
        # Every rank uses the same gathered validation losses.
        if args.early_stop_patience and epoch - best_epoch >= args.early_stop_patience:
            accelerator.print(f"SFT {args.role} early stop at epoch {epoch}")
            break
    if best_epoch == 0:
        raise RuntimeError("SFT produced no finite validation loss. Check the FP16 training run.")
    progress.close()
    accelerator.print(f"SFT {args.role} best_epoch={best_epoch} best_val_loss={best_loss:.6f} "
                      f"adapter={args.output_dir}")


if __name__ == "__main__":
    main()

