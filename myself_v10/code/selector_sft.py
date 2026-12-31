"""Supervise only the Manager's next-token 0/1 choice on independent synthetic rows."""
import json
import math
from pathlib import Path
from random import Random

import torch
from safetensors.torch import save_file

from memoryr2_v1.memory import write_memory_json
from memoryr2_v1.prompts import encode_chat_prompt


class PairMonitor:
    """Track strict pair accuracy separately from checkpoint tie breakers."""
    def __init__(self, patience=5):
        if patience < 1:
            raise ValueError("Positive SFT patience required")
        self.patience = patience
        self.best = None
        self.stale = 0

    def update(self, row):
        if row["epoch"] == 0:
            return False
        key = (row.get("group_correct",row["both_correct"]), row["accuracy"], -row["val_loss"])
        self.stale = 0 if self.best is None or key[0] > self.best[0][0] else self.stale + 1
        if self.best is None or key > self.best[0]:
            self.best = (key, row)
            return True
        return False

    @property
    def stop(self):
        return self.stale >= self.patience


def load_split(directory, split, tokenizer, limit):
    rows = []
    for line in (directory / (split + ".jsonl")).read_text(encoding="utf-8").splitlines():
        user, target = json.loads(line)["messages"]
        if (user["role"] != "user" or target["role"] != "assistant"
                or target["content"] not in ("0", "1")):
            raise ValueError(f"Invalid {split} example {len(rows)+1}")
        ids = encode_chat_prompt(tokenizer, user["content"])
        if not ids or len(ids) > limit:
            raise ValueError(f"Invalid prompt length {len(ids)} in {split} row {len(rows)+1}")
        rows.append((ids, int(target["content"])))
    if not rows:
        raise ValueError(f"Empty split: {split}")
    return rows


def run_sft(exp, epochs, gather, directory=None):
    directory = directory or Path(__file__).resolve().parent.parent / "retention_sft"
    acc, out, optimizer = exp.acc, exp.out, exp.policy.optimizer
    train, valid = (load_split(directory, name, exp.policy.tokenizer, exp.cfg["prompt_limit"])
                    for name in ("train", "validation"))
    audit = [row for row in map(json.loads, (directory / "audit.jsonl").read_text(encoding="utf-8").splitlines())
             if row["split"] == "validation"]
    if (len(audit) != len(valid) or any(a["line"] != i+1 or a["label"] != y
                                       for i, (a, (_, y)) in enumerate(zip(audit, valid)))):
        raise ValueError("Invalid validation audit alignment")
    if len(train) % acc.num_processes or epochs < 1:
        raise ValueError("SFT requires positive epochs and equal training shards")
    monitor = PairMonitor(exp.config.get("selector_patience", 5))
    duo=bool(exp.config.get("duo"))
    metric="group_correct" if duo else "both_correct"
    exp.log(f"[sft] train={len(train)} validation={len(valid)} lr={exp.config['learning_rate']} "
            f"max_epochs={epochs} patience={monitor.patience} metric={metric}")
    exp.preflight()
    history = []
    for epoch in range(epochs + 1):
        losses = []
        if epoch:
            order = list(range(len(train)))
            Random(exp.config["seed"] + epoch).shuffle(order)
            for step, index in enumerate(order[acc.process_index::acc.num_processes], 1):
                ids, label = train[index]
                optimizer.zero_grad(set_to_none=True)
                logits = exp.choice_logits(ids, True)
                loss = -logits.log_softmax(0)[label]
                acc.backward(loss)
                norm = acc.clip_grad_norm_(exp.params.values(), exp.cfg["max_grad_norm"])
                optimizer.step()
                skipped = acc.optimizer_step_was_skipped
                if not skipped and not (math.isfinite(float(norm)) and torch.isfinite(loss.detach())):
                    raise RuntimeError("Non-finite SFT update")
                losses.append(None if skipped else float(loss.detach()))
                if step % 20 == 0 and step < len(train)//acc.num_processes:
                    exp.log(f"[sft] epoch={epoch}/{epochs} step={step}/{len(train)//acc.num_processes}")
            losses = gather(acc, losses)
            if all(x is None for x in losses):
                raise RuntimeError("All SFT updates were skipped")
        local = []
        for idx in range(acc.process_index, len(valid), acc.num_processes):
            ids, label = valid[idx]
            logits = exp.choice_logits(ids, False)
            local.append((idx, int(logits.argmax()), float(-logits.log_softmax(0)[label])))
        results = sorted(gather(acc, local))
        if [r[0] for r in results] != list(range(len(valid))) or any(not math.isfinite(r[2]) for r in results):
            raise RuntimeError("Invalid SFT validation")
        groups = {}
        correct = [0, 0]
        total = [0, 0]
        for idx, pred, _ in results:
            label = valid[idx][1]
            total[label] += 1
            correct[label] += int(label == pred)
            pair = audit[idx]["pair_id"]
            if pair:
                groups.setdefault(pair, []).append(pred == label)
        if not groups or any(len(group) != 2 for group in groups.values()) or not min(total):
            raise ValueError("Incomplete validation groups")
        used = [x for x in losses if x is not None]
        row = dict(epoch=epoch, train_loss=sum(used)/len(used) if used else None,
                   updates=len(used)//acc.num_processes, skipped=losses.count(None)//acc.num_processes,
                   val_loss=sum(r[2] for r in results)/len(valid), accuracy=sum(correct)/len(valid),
                   keep_recall=correct[1]/total[1], discard_recall=correct[0]/total[0],
                   both_correct=sum(all(v) for v in groups.values())/len(groups))
        if duo:
            groups4={}
            for idx,pred,_ in results:
                groups4.setdefault(audit[idx]["group"],[]).append(pred==valid[idx][1])
            if any(len(g)!=4 for g in groups4.values()):
                raise ValueError("Incomplete four-way validation groups")
            row["group_correct"]=sum(all(g) for g in groups4.values())/len(groups4)
            row["label_0_recall"]=row.pop("discard_recall")
            row["label_1_recall"]=row.pop("keep_recall")
        # Every rank has the same gathered validation rows and takes the same exit.
        save = monitor.update(row)
        row.update(no_improvement=monitor.stale, early_stop=monitor.stop,
                   best_epoch=monitor.best[1]["epoch"] if monitor.best else None)
        history.append(row)
        progress = (f"epoch={epoch}/{epochs} train_loss={row['train_loss']:.4f} "
                    f"steps={row['updates']} skipped={row['skipped']}" if epoch else "baseline")
        details=(f"role={exp.active_role} group_correct={row['group_correct']:.2%} "
                 f"recall0={row['label_0_recall']:.2%} recall1={row['label_1_recall']:.2%}" if duo else
                 f"both_correct={row['both_correct']:.2%} keep={row['keep_recall']:.2%} discard={row['discard_recall']:.2%}")
        exp.log(f"[sft] {progress} val_loss={row['val_loss']:.4f} acc={row['accuracy']:.2%} "
                f"{details} stale={monitor.stale}/{monitor.patience}")
        if acc.is_main_process:
            write_memory_json(out, "history", history)
            (out/f"validation-{epoch:04d}.txt").write_text(
                "".join(str(r[1]) + "\n" for r in results), encoding="utf-8")
            if save:
                tmp = out/"selector.tmp"
                save_file({k: v.detach().cpu().contiguous() for k, v in exp.params.items()}, str(tmp))
                tmp.replace(out/"selector.safetensors")
        acc.wait_for_everyone()
        if monitor.stop:
            exp.log(f"[sft] early stop at epoch={epoch}/{epochs} stale={monitor.stale}/{monitor.patience}")
            break
    if acc.is_main_process:
        best = monitor.best[1]
        write_memory_json(out, "best", dict(best, stopped_epoch=epoch, stopped_early=monitor.stop))
        exp.log(f"[sft] selected epoch={best['epoch']} {metric}={best[metric]:.2%} "
                f"acc={best['accuracy']:.2%}")
    acc.wait_for_everyone()
