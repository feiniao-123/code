from __future__ import annotations

import argparse
import json
from pathlib import Path


def completed_adapters(run_dir, sft_adapter):
    with (run_dir / "metrics.jsonl").open(encoding="utf-8") as stream:
        epochs = [json.loads(line)["epoch"] for line in stream if line.strip()]
    if not epochs or epochs != list(range(len(epochs))):
        raise ValueError("Expected consecutively logged epochs starting at epoch 0.")
    adapters = [(0, sft_adapter)]
    warmup_metrics = run_dir / "preference_metrics.json"
    if warmup_metrics.is_file() and json.loads(warmup_metrics.read_text(encoding="utf-8"))["optimizer_steps"]:
        adapters.append((0.5, run_dir / "preference_adapter"))
    adapters.extend((epoch, run_dir / f"checkpoint-{epoch:04d}") for epoch in epochs if epoch)
    for _, path in adapters:
        if not (path / "adapter_config.json").is_file() or not any(
            (path / filename).is_file() for filename in ("adapter_model.safetensors", "adapter_model.bin")
        ):
            raise ValueError(f"Missing LoRA weights or configuration in {path}.")
    return adapters


def best_answer_checkpoint(results):
    return max(results, key=lambda row: (row["answer_f1"], -row["epoch"]))


def main():
    parser = argparse.ArgumentParser(description="Compare SFT and completed GRPO checkpoints on fixed validation memory.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path, required=True, help="Frozen memory-writing adapters.")
    parser.add_argument("--qa-memory-state", type=Path, required=True)
    parser.add_argument("--encoder-path", required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    config = json.loads((args.run_dir / "run_config.json").read_text(encoding="utf-8"))
    adapters = completed_adapters(args.run_dir, Path(config["sft_adapter"]))
    config["model_name_or_path"] = config["model_path"]
    data_dir = args.data_dir or config.get("data_dir")
    if not data_dir:
        parser.error("Evaluation needs --data-dir or data_dir in the run config.")
    from evaluate import Evaluator, TextEncoder, get_split_samples, load_locomo, read_memory_json, save_evaluation
    from memoryr2_v1.progress import Progress

    conversations = get_split_samples(load_locomo(data_dir), "val")
    snapshot = read_memory_json(args.qa_memory_state)
    if len(conversations) != 1 or snapshot.get("sample_id") != conversations[0]["sample_id"]:
        parser.error("The snapshot must belong to the single validation conversation.")
    conversation = conversations[0]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    evaluator = Evaluator(config, args.adapter_dir, TextEncoder(args.encoder_path), "joint", None,
                          qa_reranker=adapters[0][1])
    progress = Progress(True)
    results = []
    hybrid = None
    legacy = None
    try:
        for epoch, adapter in adapters:
            if epoch > 0 and epoch < 1:
                name = "preference"
            else:
                name = f"checkpoint-{epoch:04d}" if epoch else "sft"
            if epoch > 0:
                evaluator.model.set_adapter("extractor")
                evaluator.model.delete_adapter("qa_reranker")
                evaluator.model.load_adapter(adapter, adapter_name="qa_reranker", is_trainable=False)
                evaluator.qa_reranker = adapter
                evaluator.model.eval()
            diagnostics = {}
            progress.begin(name)
            paired_formats = epoch == 0
            rows = evaluator._run_conversation(
                conversation, progress, snapshot=snapshot, diagnostics=diagnostics,
                diagnostic_variants=("reranked",) if epoch else ("hybrid", "reranked"),
                compare_answer_formats=paired_formats,
            )
            progress.finish()
            if epoch == 0:
                hybrid = save_evaluation(diagnostics["hybrid"], "val", "hybrid", args.output_dir / "hybrid.jsonl")
                legacy = save_evaluation(
                    diagnostics["reranked_legacy"], "val", "reranked_legacy",
                    args.output_dir / "sft_legacy.jsonl",
                )
            elif 0 < epoch < 1:
                legacy = save_evaluation(
                    diagnostics["reranked_legacy"], "val", "reranked_legacy",
                    args.output_dir / "preference_legacy.jsonl",
                )
            metrics = save_evaluation(rows, "val", "reranked", args.output_dir / f"{name}.jsonl")
            results.append({"epoch": epoch, "stage": name, "adapter": str(adapter.resolve()), **metrics})
            print(json.dumps(results[-1]), flush=True)
    finally:
        progress.close()
    best = best_answer_checkpoint(results)
    summary = {
        "split": "val", "sample_id": conversation["sample_id"],
        "memory_snapshot": str(args.qa_memory_state.resolve()),
        "best_answer_epoch": best["epoch"],
        "best_answer_stage": best.get("stage", "sft" if best["epoch"] == 0 else "grpo"),
        "best_answer_adapter": best["adapter"],
        "hybrid": hybrid, "legacy_prompt_sft": legacy, "checkpoints": results,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + chr(10), encoding="utf-8")
    print(f"best_answer_epoch={best['epoch']} best_answer_adapter={best['adapter']}")


if __name__ == "__main__":
    main()
