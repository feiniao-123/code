"""Train legacy Manager or cooperative Matcher/Manager selectors on fixed trajectories."""
from __future__ import annotations

import argparse
import csv
from datetime import timedelta
import json
import math
from pathlib import Path
import statistics
from time import monotonic

import torch
import torch.distributed as dist
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs, DistributedDataParallelKwargs, set_seed
from safetensors.torch import load_file, save_file
from PIL import Image, ImageDraw, ImageFont

from evaluate import Evaluator, save_evaluation
from prepare_locomo import SPLIT_IDS
from train import merge_config, load_config
from memoryr2_v1.data import load_locomo, get_split_samples
from memoryr2_v1.encoder import TextEncoder
from memoryr2_v1.memory import MemoryBank, write_memory_json
from memoryr2_v1.policy import MultiRolePolicy
from memoryr2_v1.prompts import encode_chat_prompt, trim_prompt_ids
from memoryr2_v1.retention import Quote, RetentionStudy, _read_bank, coverage, source_ids, stored_details
from memoryr2_v1.retention_rl import (
    capture_frame, decision_prompt, decision_score, eligible, items, pair_reward, play, relative_loss, training_plan,
)
from memoryr2_v1.shared_lora import ROLES
from memoryr2_v1.competition import Competition
from memoryr2_v1.residual_v2 import compact_frames, selector_prompt


def gather(acc, rows):
    if acc.num_processes == 1:
        return rows
    parts = [None] * acc.num_processes
    dist.all_gather_object(parts, rows)
    return [r for part in parts for r in part]


def lines(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def mean(values):
    return statistics.fmean(values) if values else 0.


def validate(cfg):
    t = cfg["retention_training"]
    if (cfg["joint_memory"]["private_rank"] != 8 or cfg["joint_memory"]["shared_rank"] != 0
            or cfg.get("recovery") or cfg.get("joint_warmup") or cfg["gradient_accumulation_steps"] != 1
            or not 0 < t["fraction"] <= 1 or not 0 < t["qa_pairs_per_conversation"] <= t["pairs_per_conversation"]
            or not 0 < t["prompt_limit"] <= cfg["max_prompt_tokens"]
            or any(n < 1 for n in t["curriculum"])
            or not all(math.isfinite(t[k]) and t[k] > 0 for k in
                       ("temperature", "logit_limit", "max_grad_norm", "reward_std_floor"))
            or not all(math.isfinite(t[k]) and t[k] >= 0 for k in
                       ("recovery_weight", "future_weight", "cost_weight", "pressure_exponent", "anchor"))
            or not t["future_weight"] or not 0 < cfg["clip_epsilon"] < 1):
        raise ValueError("Invalid retention configuration or incompatible core accounting")


class Experiment:
    def __init__(self, config, acc, policy, encoder):
        self.config, self.acc, self.policy = config, acc, policy
        self.cfg = config["retention_training"]
        self.dynamic = bool(self.cfg.get("competition"))
        self.duo = bool(config.get("duo"))
        self.active_role = "manager"
        self.v2 = self.cfg.get("residual_v2", False)
        self.alternate = "supplement" if self.v2 else "linked"
        self.out = Path(config["output_dir"])
        self.reader = Evaluator(config, None, encoder, "joint", None, policy=policy)
        digits = [policy.tokenizer.encode(x, add_special_tokens=False) for x in ("0", "1")]
        if any(len(d) != 1 for d in digits) or digits[0] == digits[1]:
            raise ValueError("Need distinct single-token labels 0 and 1")
        self.digits = torch.tensor([d[0] for d in digits], device=acc.device)
        self.count = lambda text: len(policy.tokenizer.encode(text, add_special_tokens=False))
        self.params = {k: v for k, v in policy._unwrapped().named_parameters() if v.requires_grad}
        if config.get("v7"):
            self.gate = self.params
            if not self.gate or any(".private.read_gate." not in k for k in self.gate):
                raise ValueError("Only the separate read gate may be optimized")
            # restore() loads the original duo selector into frozen roles only.
            self.params = {k:v for k,v in policy._unwrapped().named_parameters()
                           if ".private.matcher." in k or ".private.manager." in k}
        if self.duo:
            if {k.split(".private.")[-1].split(".")[0] for k in self.params} != {"matcher","manager"}:
                raise ValueError("Unexpected trainable role")
        elif not self.params or any(".private.manager." not in key for key in self.params):
            raise ValueError("Expected only the Manager to be trainable")

    def log(self, message):
        if self.acc.is_main_process:
            print(message, flush=True)

    def preflight(self):
        """Check the actual distributed backward before building caches. Never step the optimizer."""
        quote = Quote("d1:1", "Sam: My dog is named Dot.", 1, "Monday", 10, .1)
        frame = dict(claims=["Sam has a dog."], cap=100, core_tokens=20)
        self.policy.optimizer.zero_grad(set_to_none=True)
        logits = self.logits(frame, quote, grad=True)
        ((logits[1] - logits[0]) / 16.).backward()
        norms = [p.grad.detach().float().norm() for p in self.params.values() if p.grad is not None]
        norm = float(torch.stack(norms).norm()) if norms else 0.
        workers = gather(self.acc, [dict(rank=self.acc.process_index, norm=norm, grads=len(norms))])
        self.policy.optimizer.zero_grad(set_to_none=True)
        self.policy.model.eval()
        expected = sum(".private."+self.active_role+"." in key for key in self.params)
        if not all(w["grads"] == expected and math.isfinite(w["norm"]) and w["norm"] > 0
                   and math.isclose(w["norm"], norm, rel_tol=.001) for w in workers):
            raise RuntimeError(f"{self.active_role} gradient preflight failed: {workers}")
        if self.acc.is_main_process:
            write_memory_json(self.out, "preflight_"+self.active_role if self.duo else "preflight", dict(workers=workers, optimizer_steps=0))
            self.log(f"[preflight] {len(workers)} workers, {self.active_role} grad norm={norm:.5g}")

    def logits(self, frame, quote, grad=False):
        prompt = selector_prompt(frame["active_claims"], quote.text, quote.session_time,
                                 frame["core_tokens"], frame["cap"], quote.cost) if frame.get("residual_v2") else decision_prompt(frame, quote)
        ids = encode_chat_prompt(self.policy.tokenizer, prompt)
        return self.choice_logits(ids, grad)

    def choice_logits(self, ids, grad):
        x = torch.tensor([trim_prompt_ids(ids, self.cfg["prompt_limit"])], device=self.acc.device)
        self.policy._set_adapter(self.active_role)
        self.policy.model.train(grad)
        model = self.policy.model if grad else self.policy._unwrapped()
        with torch.set_grad_enabled(grad), self.acc.autocast():
            return model(input_ids=x, attention_mask=torch.ones_like(x), choice_ids=self.digits)[0].float()

    def build(self, conv):
        """Run once with initial writers. The cache files exclude QA labels."""
        name = conv["sample_id"]
        dest = self.out / "core"
        frames, banks, controls, cursor = [], {}, {}, 0
        study = RetentionStudy(["random", "residual"], self.cfg["fraction"], self.config["seed"])
        def capture(i, bank, facts):
            nonlocal cursor
            chunk = conv["chunks"][i-1]
            frame = capture_frame(bank, chunk, facts, cursor, self.cfg["fraction"])
            frames.append(frame)
            cursor = len(bank.operation_history)
            if i in self.cfg["curriculum"] or i == len(conv["chunks"]):
                banks[str(i)] = bank.export_state()
            study.observe(bank, chunk["turns"], chunk["session_id"], chunk.get("session_time", ""))
            if i == len(conv["chunks"]):
                controls.update({mode: study.view(bank, mode).export_state() for mode in study.modes})
            print(f"[core] {name} {i}/{len(conv['chunks'])} tokens={bank.tokens_used}", flush=True)
        self.reader._run_conversation(conv, capture_writes=capture)
        if not items(frames):
            raise ValueError(f"No feasible quotes for {name}, check budget")
        write_memory_json(dest, name, dict(frames=frames, banks=banks, controls=controls))

    def prepare(self, conversations):
        # Preparation always precedes loading a learned Manager checkpoint.
        source = self.out / "core"
        if self.v2 or self.duo:
            from frozen_v2 import verified_core, HASHES
            source = verified_core()
            if {c["sample_id"]+".json" for c in conversations} != set(HASHES):
                raise ValueError("Frozen conversation set mismatch")
        else:
            for conv in conversations[self.acc.process_index::self.acc.num_processes]:
                if not (source / (conv["sample_id"] + ".json")).is_file():
                    self.build(conv)
        self.acc.wait_for_everyone()
        self.cache = {}
        for conv in conversations:
            name = conv["sample_id"]
            cache = load_config(source / (name + ".json"))
            frames = cache["frames"]
            if [f["chunk_sign"] for f in frames] != [c["chunk_sign"] for c in conv["chunks"]]:
                raise ValueError("Cached trajectory and dataset disagree")
            if self.v2:
                cache["original_frames"] = frames
                cache["frames"] = frames = compact_frames(frames, self.count)
            self.cache[name] = cache
            if self.duo:
                cache["reference"] = {q.dia_id:0. for _,q in items(frames)}
                self.log(f"[core] {name}: verified frozen trajectory, {len(items(frames))} candidates")
                continue
            reference = self.out / "core" / f"{name}-reference.json"
            if not reference.exists():
                gaps = self.gaps(frames)
                if self.acc.is_main_process:
                    write_memory_json(reference.parent, reference.stem, gaps)
            self.acc.wait_for_everyone()
            cache["reference"] = load_config(reference)
            self.log(f"[core] {name}: {len(items(frames))} candidates, reference ready")

    def gaps(self, frames):
        work = items(frames)
        local = []
        for index, quote in work[self.acc.process_index::self.acc.num_processes]:
            logits = self.logits(frames[index], quote)
            local.append((quote.dia_id, float(logits[1] - logits[0])))
        values = dict(gather(self.acc, local))
        if len(values) != len(work) or not all(math.isfinite(x) for x in values.values()):
            raise ValueError("Non-finite scores or duplicate candidate IDs")
        return values

    def scores(self, frames, reference, initial=False):
        gaps = reference if initial else self.gaps(frames)
        return {q.dia_id: decision_score(gaps[q.dia_id], reference[q.dia_id], q, self.cfg)
                for _, q in items(frames)}

    def bank(self, state):
        return MemoryBank.from_state(state, self.reader.encoder, self.count, self.config["memory_token_budget"])

    def probe(self, q, view):
        row, = self.reader._answer_questions([q], view, "terminal_memory", variant="reranked")
        return {k: row[k] for k in ("question", "reference", "prediction", "answer_f1", "citation_f1",
                                    "context_evidence_ids", "retrieved_memory_ids", "reranker_valid_selection")}

    def optimize(self, records, n):
        acc, policy = self.acc, self.policy
        # DDP averages gradients. A padded rank must run the same Manager graph with zero weight.
        per_rank = math.ceil(n / acc.num_processes)
        for step in range(per_rank):
            slot = step * acc.num_processes + acc.process_index
            active = slot < n
            frame, q, score, ref, row = records[step] if active else self.padding
            logits = self.logits(frame, q, grad=True)
            loss, current, kl = relative_loss(logits, score, ref, q, row["advantages"], self.cfg,
                                               self.config["clip_epsilon"], row.get("anchor_score"))
            count = min(acc.num_processes, n - step * acc.num_processes)
            loss = loss * (acc.num_processes / count if active else 0.)
            policy.optimizer.zero_grad(set_to_none=True)
            acc.backward(loss)
            norm = acc.clip_grad_norm_(self.params.values(), self.cfg["max_grad_norm"])
            policy.optimizer.step()
            skipped = acc.optimizer_step_was_skipped
            if not skipped and not (math.isfinite(float(norm)) and math.isfinite(float(loss.detach()))):
                raise RuntimeError("Non-finite Manager update")
            if active:
                row.update(step=step, old_score=score, score_before_step=float(current), kl=float(kl),
                           loss=float(loss.detach()) if torch.isfinite(loss) else None,
                           grad_norm=float(norm) if math.isfinite(float(norm)) else None, skipped=bool(skipped))

    def train_epoch(self, epoch, conversations):
        acc = self.acc
        schedule = self.cfg["curriculum"]
        horizon = schedule[epoch - 1] if epoch <= len(schedule) else None
        started = monotonic()
        logs = []
        for i, conv in enumerate(conversations):
            name = conv["sample_id"]
            cache = self.cache[name]
            frames = cache["frames"][:horizon]
            bank = self.bank(cache["banks"][str(len(frames))])
            qs = eligible(conv["questions"], frames)
            if not qs:
                raise ValueError(f"No training questions in {name} prefix. Increase curriculum length.")
            ref = cache["reference"]
            scores = self.scores(frames, ref)
            seed = self.config["seed"] + epoch * 1000 + i
            game = Competition(frames, scores) if self.dynamic else None
            plan = game.plan(qs, self.cfg, seed) if game else training_plan(frames, qs, self.cfg, seed, scores)
            if game:
                self.reader.qa_candidate_method = "hybrid" if self.v2 else "linked"
            if not plan:
                raise ValueError(f"No trainable quotes in {name}")
            self.log(f"[train] epoch={epoch} {name} sessions={len(frames)} pairs={len(plan)}")
            records = []
            for k in range(acc.process_index, len(plan), acc.num_processes):
                index, q, _ = plan[k]
                if game:
                    result = game.reward(bank, plan[k], qs, self.cfg, self.probe, f"{seed}:{k}")
                    result["anchor_score"] = cache["sft_scores"][q.dia_id]
                else:
                    result = pair_reward(bank, frames, scores, plan[k], qs, self.cfg, self.probe, f"{seed}:{k}")
                result.update(epoch=epoch, sample_id=name, slot=k, sessions=len(frames), prior=q.priority)
                records.append((frames[index], q, scores[q.dia_id], ref[q.dia_id], result))
            j, candidate, _ = plan[0]
            self.padding = (frames[j], candidate, scores[candidate.dia_id], ref[candidate.dia_id],
                            {"advantages": [0., 0.]})
            self.optimize(records, len(plan))
            batch = gather(acc, [row for *_, row in records])
            logs.extend(sorted(batch, key=lambda r: r["slot"]))
        stats = train_stats(logs, epoch, monotonic() - started)
        if acc.is_main_process:
            folder = self.out / f"checkpoint-{epoch:04d}"
            lines(folder / "pairs.jsonl", logs)
            write_memory_json(folder, "training", stats)
            self.log(f"[train] epoch={epoch}/{self.config['epochs']} loss={stats['loss']:.5f} "
                     f"steps={stats['updated_steps']} skipped={stats['skipped_steps']} "
                     f"nonzero={stats['nonzero_pairs']}/{stats['pairs']} "
                     f"F1_changed={stats['qa_nonzero']}/{stats['qa_pairs']} "
                     f"mean_F1_delta={stats['mean_f1_delta']:+.4f}")
        if not stats["updated_steps"] or not stats["nonzero_pairs"]:
            raise RuntimeError("No usable Manager update. Inspect training.json and pairs.jsonl before continuing.")
        return stats

    def evaluate(self, epoch, conv, mode="learned", folder=None, warm_start=False, linked=False,
                 *, prepared_game=None, residual_read=False, read_assist=None, read_cache=None):
        acc = self.acc
        cache = self.cache[conv["sample_id"]]
        frames = prepared_game.frames if prepared_game is not None else cache["frames"]
        core = self.bank(cache["banks"][str(len(frames))])
        directory = folder or self.out / f"checkpoint-{epoch:04d}"
        if self.dynamic:
            self.reader.qa_candidate_method = self.alternate if linked else "hybrid"
            if linked:
                directory = directory/self.alternate
        start = monotonic()
        trace = []
        if mode == "learned":
            baseline_rule = epoch == 0 and not warm_start
            if baseline_rule and self.v2:
                frames = cache["original_frames"]
            if self.duo and not baseline_rule:
                game = prepared_game if prepared_game is not None else self.play_duo(frames)
                scores = game.scores
                if acc.is_main_process:
                    counts=game.summary()
                    if self.config.get("v4"):
                        # Diagnostic only, after the terminal selection is already fixed.
                        gold={k for q in conv["questions"] if q["category"]!=5
                              and str(q.get("answer") or "").strip() for k in q["evidence_ids"]}
                        missing=gold-source_ids(core.records.values())
                        counts.update(core_missing=len(missing),
                            core_missing_restored=len(missing.intersection(game.final)),
                            short_quotes=sum(game.quotes[k].cost<=15 for k in game.final))
                    write_memory_json(directory, "swaps", counts)
            else:
                scores = self.scores(frames, cache["reference"], initial=baseline_rule)
                game = Competition(frames, scores) if self.dynamic and not baseline_rule else None
            if game:
                quotes, trace = game.records(game.final), game.trace
            else:
                quotes = play(frames, scores, trace=trace)
            view = _read_bank(core, quotes)
            if baseline_rule and view.records != cache["controls"]["residual"]["records"]:
                raise RuntimeError("Initial selection must reproduce the rule baseline exactly")
            if acc.is_main_process:
                lines(directory / "decisions.jsonl", [
                    dict(dia_id=q.dia_id, session=q.session_id, text=q.text, score=scores[q.dia_id],
                         admitted=q.dia_id in trace[i], survived=q.dia_id in trace[-1], tokens=q.cost,
                         competition=game.events[q.dia_id] if game else None)
                    for i, q in items(frames)
                ])
        else:
            view = core if mode == "core" else self.bank(cache["controls"][mode])
        if acc.is_main_process:
            write_memory_json(directory, mode + "_memory", view.export_state())
        # QA labels are consumed only after the terminal view has been fixed.
        questions = [q for q in conv["questions"] if q.get("has_complete_evidence")
                     or q["category"] == 5 or str(q.get("answer") or "").strip()]
        local = self.reader._answer_questions(questions[acc.process_index::acc.num_processes], view,
                                              "terminal_memory", variant="reranked",
                                              **({"residual_read": True} if residual_read else {}),
                                              **({"read_assist": read_assist} if read_assist else {}),
                                              **({"read_cache": read_cache} if read_cache else {}))
        rows = sorted(gather(acc, local), key=lambda r: r["qa_sign"])
        if not acc.is_main_process:
            return
        if len(rows) != len(questions) or len(set(r["qa_sign"] for r in rows)) != len(rows):
            raise ValueError("Incomplete validation shards")
        baseline = rows if mode == "core" else read_rows(self.out / "controls/core.jsonl")
        control = {r["qa_sign"]: r for r in baseline}
        if mode == "learned":
            initial = rows if baseline_rule else read_rows(self.out / "checkpoint-0000/learned.jsonl")
            rule = {r["qa_sign"]: r for r in initial}
        extracted = {s for f in frames for s in f["extracted"]}
        core_ids, stored = source_ids(core.records.values()), source_ids(view.records.values())
        detail = stored_details(conv["chunks"], questions, view)
        for row in rows:
            other = control[row["qa_sign"]]
            gold = set(row["expected_evidence"])
            old, new = gold.intersection(other["context_evidence_ids"]), gold.intersection(row["context_evidence_ids"])
            if mode == "learned":
                start_row = rule[row["qa_sign"]]
                old_rule = gold.intersection(start_row["context_evidence_ids"])
                row.update(prediction_rule=start_row["prediction"],
                           answer_f1_delta_vs_rule=row["answer_f1"] - start_row["answer_f1"],
                           gained_context_ids_vs_rule=sorted(new-old_rule),
                           lost_context_ids_vs_rule=sorted(old_rule-new))
            row.update(retention_mode=mode, uses_labels=False, quote_tokens=view.tokens_used - core.tokens_used,
                       stored_detail_recall=detail["detail_recall"], stored_ids=sorted(stored & gold),
                       extracted_ids=sorted(extracted & gold), core_ids=sorted(core_ids & gold),
                       answer_f1_delta_vs_core=row["answer_f1"] - other["answer_f1"],
                       prediction_core=other["prediction"], gained_context_ids=sorted(new-old),
                       lost_context_ids=sorted(old-new), memory_token_budget=core.budget,
                       final_memory_tokens=view.tokens_used, qa_top_k=self.reader.qa_top_k,
                       dialogue_seconds=monotonic() - start)
        summary = save_evaluation(rows, "val", mode, directory / (mode + ".jsonl"))
        if mode == "learned":
            deltas = [row["answer_f1_delta_vs_rule"] for row in rows if row["category"] != 5
                      and str(row["reference"] or "").strip()]
            summary.update(wins_vs_rule=sum(v > 0 for v in deltas), losses_vs_rule=sum(v < 0 for v in deltas),
                           answer_f1_delta_vs_rule=mean(deltas))
        summary.update(epoch=epoch, warm_start=warm_start, coverage=coverage(questions, stored),
                       quote_count=len(view.records)-len(core.records))
        write_memory_json(directory, mode + "_metrics", summary)
        self.log(f"[val] epoch={'sft' if warm_start else epoch} {mode} {self.reader.qa_candidate_method} F1={100*summary['answer_f1']:.2f} "
                 f"delta={100*summary['answer_f1_delta_vs_core']:+.2f} tokens={view.tokens_used} "
                 f"cross={summary['cross_session_questions_with_all_evidence']}/{summary['cross_session_questions']}")
        return summary

    def checkpoint(self, epoch):
        if self.acc.is_main_process:
            dest = self.out / f"checkpoint-{epoch:04d}"
            dest.mkdir(exist_ok=True, parents=True)
            # Do not export this Manager as the ordinary writer: selection has a separate prompt.
            save_file({k: v.detach().cpu().contiguous() for k, v in self.params.items()}, str(dest/"selector.safetensors"))
            scaler = self.acc.scaler
            torch.save({"optimizer": self.policy.optimizer.state_dict(),
                        "scaler": scaler.state_dict() if scaler is not None else None}, dest / "optimizer.pt")
            write_memory_json(dest, "saved", {"epoch": epoch})
        self.acc.wait_for_everyone()

    def restore(self, dest, resume=True):
        weights = load_file(str(dest/"selector.safetensors"))
        if weights.keys() != self.params.keys():
            raise ValueError("Manager parameter names differ")
        with torch.no_grad():
            for key, param in self.params.items():
                if param.shape != weights[key].shape or not torch.isfinite(weights[key]).all():
                    raise ValueError("Invalid selector weights")
                param.copy_(weights[key])
        if resume:
            state = torch.load(dest/"optimizer.pt", map_location="cpu", weights_only=True)
            self.policy.optimizer.load_state_dict(state["optimizer"])
            if self.acc.scaler is not None:
                self.acc.scaler.load_state_dict(state["scaler"])


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def train_stats(logs, epoch, seconds):
    probes = [row for row in logs if row["probe"] is not None]
    steps = {(r["sample_id"], r["step"]): r for r in logs}
    return dict(epoch=epoch, seconds=seconds, pairs=len(logs), sessions=[*sorted({r["sessions"] for r in logs})],
                nonzero_pairs=sum(abs(r["reward_delta"]) > 1e-8 for r in logs),
                positive_pairs=sum(r["reward_delta"] > 0 for r in logs),
                negative_pairs=sum(r["reward_delta"] < 0 for r in logs),
                qa_pairs=len(probes), qa_nonzero=sum(r["f1_delta"] != 0 for r in probes),
                mean_f1_delta=mean([r["f1_delta"] for r in probes]),
                components={k: mean([r["components"][k] for r in logs]) for k in sorted(logs[0]["components"])},
                updated_steps=sum(not r["skipped"] and bool(r["grad_norm"]) for r in steps.values()),
                skipped_steps=sum(r["skipped"] for r in steps.values()),
                loss=mean([r["loss"] for r in logs if r["loss"] is not None]))


def plot_history(out, rows):
    """Render a small live dashboard from committed epochs only."""
    image = Image.new("RGB", (1240, 710), "#f4f7fa")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=17)
    title = ImageFont.load_default(size=25)
    ink, muted = "#142940", "#557088"
    current = rows[-1]
    draw.text((40, 23), f"Quote retention   /   conv-44     •     Epoch {current['epoch']}", ink, font=title)
    draw.text((40, 65), f"Answer F1   {100*current['f1']:.2f}      vs core   {100*current['delta_core']:+.2f}"
              f"      vs rule   {100*current['delta_initial']:+.2f}      Wins / losses   {current['wins']} / {current['losses']}"
              f"      Tokens   {int(current['tokens'])}", muted, font=font)
    def panel(top, heading, series):
        draw.rounded_rectangle((32, top, 1208, top+268), 12, fill="white", outline="#dce5ec")
        draw.text((54, top+15), heading, ink, font=font)
        values = [r[k]*scale for k, _, _, scale in series for r in rows if r[k] is not None]
        lo, hi = math.floor(min(values))-1, math.ceil(max(values))+1
        def point(i, v):
            return (107+1045*i/max(1, len(rows)-1), top+227-162*(v-lo)/(hi-lo))
        for i in range(4):
            value = lo + (hi-lo)*i/3
            x, y = point(0, value)
            draw.line((x, y, 1152, y), "#e4edf4")
            draw.text((49, y-9), f"{value:.1f}", muted, font=font)
        for i, row in enumerate(rows):
            x, y = point(i, lo)
            draw.text((x-4, y+9), str(row["epoch"]), muted, font=font)
        for j, (key, name, color, scale) in enumerate(series):
            x = 430 + 190*j
            draw.rectangle((x, top+21, x+12, top+31), fill=color)
            draw.text((x+19, top+16), name, color, font=font)
            pts = [point(i,r[key]*scale) for i,r in enumerate(rows) if r[key] is not None]
            if len(pts) > 1:
                draw.line(pts, fill=color, width=3)
            for x, y in pts:
                draw.ellipse((x-3, y-3, x+3, y+3), fill=color)
    panel(105, "Validation answer F1  /  100", [
        ("core_f1", "Fixed core", "#758599", 100), ("random_f1", "Random", "#b76c27", 100),
        ("f1", "Manager", "#006a63", 100)])
    panel(392, "Cross-session questions with all sources", [
        ("cross_stored", "Stored", "#345fa5", 1), ("cross_context", "In QA prompt", "#007168", 1)])
    draw.text((42, 677), "Epoch 0 uses rule-based selection. Each subsequent point follows an optimizer epoch.",
              muted, font=font)
    image.save(out / "history.tmp", format="PNG")
    (out / "history.tmp").replace(out / "history.png")


def report(out,duo=False):
    core = load_config(out / "controls/core_metrics.json")
    random_control = load_config(out / "controls/random_metrics.json")
    rows = []
    for path in sorted(out.glob("checkpoint-*/learned_metrics.json")):
        m = load_config(path)
        epoch = m["epoch"]
        stats = load_config(path.parent/"training.json") if epoch else {}
        rows.append(dict(epoch=epoch, f1=m["answer_f1"], citation=m["citation_f1"],
                         core_f1=core["answer_f1"], random_f1=random_control["answer_f1"],
                         delta_core=m["answer_f1"] - core["answer_f1"],
                         delta_initial=m["answer_f1"] - rows[0]["f1"] if rows else 0.,
                         tokens=m["final_memory_tokens_mean"], quotes=m["quote_count"],
                         m_fail=m["stored_m_fail"], details=m["stored_detail_recall"],
                         cross_stored=m["cross_session_all_stored_ids"],
                         cross_context=m["cross_session_questions_with_all_evidence"],
                         wins=m["answer_f1_wins"], losses=m["answer_f1_losses"],
                         wins_rule=m["wins_vs_rule"], losses_rule=m["losses_vs_rule"],
                         pairs=stats.get("pairs", 0), qa_pairs=stats.get("qa_pairs", 0),
                         qa_nonzero=stats.get("qa_nonzero", 0), steps=stats.get("updated_steps", 0),
                         skipped=stats.get("skipped_steps", 0)))
    best = max(rows, key=lambda r: (r["f1"], r["citation"], -r["tokens"]))
    write_memory_json(out, "best_rl_only" if duo else "best", dict(**best, checkpoint=f"checkpoint-{best['epoch']:04d}",
                                      beats_core=best["f1"] > core["answer_f1"],
                                      beats_rule=best["f1"] > rows[0]["f1"]))
    with (out/"history.tmp").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out/"history.tmp").replace(out/"history.csv")
    plot_history(out, rows)
    if duo:
        return
    print(f"[best] epoch={best['epoch']} F1={100*best['f1']:.2f} "
          f"current vs rule={100*rows[-1]['delta_initial']:+.2f}", flush=True)


def comparison(out, patience, alternate="linked"):
    primary = "hybrid" if alternate == "supplement" else "linked"
    candidates = [out/"sft_baseline", *sorted(out.glob("checkpoint-*/"))]
    rows = []
    best = None
    stale = 0
    for dest in candidates:
        if not (dest/alternate/"learned_metrics.json").is_file():
            continue
        ordinary, linked = [load_config(path/"learned_metrics.json") for path in (dest, dest/alternate)]
        if read_rows(dest/"decisions.jsonl") != read_rows(dest/alternate/"decisions.jsonl"):
            raise RuntimeError("Reader comparison requires identical write decisions")
        epoch = ordinary["epoch"]
        decisions = read_rows(dest/"decisions.jsonl")
        counts = [mean([len(q["reranker_candidate_ids"]) for q in read_rows(d/"learned.jsonl")])
                  for d in (dest,dest/alternate)]
        rec = dict(stage=dest.name, epoch=epoch, hybrid=ordinary["answer_f1"], linked=linked["answer_f1"],
                   delta_reader=linked["answer_f1"]-ordinary["answer_f1"], citation=linked["citation_f1"],
                   cross_stored=linked["cross_session_all_stored_ids"],
                   hybrid_candidates=ordinary["cross_session_all_reranker_candidate_evidence_ids"],
                   linked_candidates=linked["cross_session_all_reranker_candidate_evidence_ids"],
                   hybrid_context=ordinary["cross_session_questions_with_all_evidence"],
                   linked_context=linked["cross_session_questions_with_all_evidence"],
                   positive=sum(d["score"]>0 for d in decisions), candidates=len(decisions),
                   hybrid_mean_candidates=counts[0], linked_mean_candidates=counts[1],
                   retained=linked["quote_count"])
        if alternate != "linked":
            rec["citation"] = ordinary["citation_f1"]
            rec["supplement_citation"] = linked["citation_f1"]
            rec["marker_bonus_count"] = sum((d["competition"] or {}).get("marker_bonus",0)>0 for d in decisions)
            rec = {k.replace("linked", alternate): v for k,v in rec.items()}
        rows.append(rec)
        if dest.name != "checkpoint-0000":
            if best is None or rec[primary] > best[primary]:
                best, stale = rec, 0
            else:
                stale += 1
    write_memory_json(out,"comparison",dict(best=best, stale=stale, stop=stale>=patience, rows=rows))
    with (out/"comparison.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if best:
        print(f"[best] {primary}={best['stage']} F1={100*best[primary]:.2f} "
              f"reader_delta={100*rows[-1]['delta_reader']:+.2f} stale={stale}/{patience}",flush=True)


def run(exp, train, val, epochs, resume=False, score=None):
    acc, out = exp.acc, exp.out
    exp.config["epochs"] = epochs
    if not score:
        exp.preflight()
    exp.prepare(train + [val])
    if exp.dynamic:
        exp.restore(Path(exp.config["selector_init"]), resume=False)
        for conv in train:
            cache = exp.cache[conv["sample_id"]]
            cache["sft_scores"] = exp.scores(cache["frames"], cache["reference"])
        # Restore the untrained writer for the rule checkpoint.
        with torch.no_grad():
            for layer in exp.policy._unwrapped().layers.values():
                patch = layer.private["manager"]
                patch.a.weight.copy_(patch.reference_a)
                patch.b.weight.copy_(patch.reference_b)
    if score is not None:
        epoch = load_config(score/"saved.json")["epoch"]
        exp.restore(score, resume=False)
        exp.evaluate(epoch, val, folder=score/"rescore")
        if exp.dynamic:
            exp.evaluate(epoch, val, folder=score/"rescore", linked=True)
        acc.wait_for_everyone()
        return
    for mode in ("core", "random"):
        folder = out / "controls"
        if not (folder/f"{mode}_metrics.json").exists():
            exp.evaluate(0, val, mode=mode, folder=folder)
        acc.wait_for_everyone()
    saved = sorted(out.glob("checkpoint-*/saved.json"))
    if saved and resume:
        dest = saved[-1].parent
        first = load_config(saved[-1])["epoch"]
        exp.restore(dest)
    else:
        first = 0
        exp.checkpoint(0)
    if epochs < first:
        raise ValueError("Requested final epoch precedes latest checkpoint")
    for epoch in range(first, epochs + 1):
        dest = out / f"checkpoint-{epoch:04d}"
        if epoch > first:
            if epoch == 1 and exp.config.get("selector_init"):
                # Keep cached writer trajectories, g0 and the rule baseline unmodified.
                # The first RL update uses SFT weights with a fresh RL optimizer.
                exp.restore(Path(exp.config["selector_init"]), resume=False)
                warm = out / "sft_baseline"
                if not (warm / "learned_metrics.json").exists():
                    exp.evaluate(0, val, folder=warm, warm_start=True)
                acc.wait_for_everyone()
                if exp.dynamic and not (warm/exp.alternate/"learned_metrics.json").exists():
                    exp.evaluate(0, val, folder=warm, warm_start=True, linked=True)
                acc.wait_for_everyone()
            exp.train_epoch(epoch, train)
            exp.checkpoint(epoch)
        if not (dest/"learned_metrics.json").exists():
            exp.evaluate(epoch, val)
        acc.wait_for_everyone()
        if exp.dynamic and not (dest/exp.alternate/"learned_metrics.json").exists():
            exp.evaluate(epoch, val, linked=True)
        acc.wait_for_everyone()
        if acc.is_main_process:
            report(out)
            if exp.dynamic:
                comparison(out, exp.cfg["patience"], exp.alternate)
        acc.wait_for_everyone()
        if exp.dynamic and epoch and load_config(out/"comparison.json")["stop"]:
            exp.log(f"[train] early stop at epoch={epoch}")
            break


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "joint-config", "data-dir", "encoder-path", "model-path", "output-dir"):
        p.add_argument("--" + key, type=Path, required=True)
    for role in ROLES:
        p.add_argument("--" + role.replace("_", "-") + "-sft", type=Path, required=True)
    p.add_argument("--log-dir", type=Path, help="Compatibility with run_v3, logs live inside output-dir")
    p.add_argument("--epochs", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--score", type=Path)
    p.add_argument("--selector-sft", action="store_true")
    p.add_argument("--selector-init", type=Path)
    p.add_argument("--competition", action="store_true")
    p.add_argument("--residual-v2", action="store_true")
    p.add_argument("--duo", action="store_true")
    p.add_argument("--v4", action="store_true")
    p.add_argument("--v5-ac", action="store_true", help="Frozen V4 baseline, then V5-A and V5-C")
    p.add_argument("--v5-bd", action="store_true", help="Frozen V4 baseline, then V5-B and V5-D")
    p.add_argument("--v6", action="store_true", help="Frozen V4 baseline, read assistance and fact transfer")
    p.add_argument("--v7", action="store_true", help="Train the memory read gate")
    p.add_argument("--v8", action="store_true", help="Learn residual write and retention value")
    p.add_argument("--audit-v3", type=Path)
    p.add_argument("--audit-only", action="store_true")
    args = p.parse_args()
    if sum((args.v5_ac,args.v5_bd,args.v6,args.v7,args.v8))>1:
        p.error("Choose one study")
    if (args.v5_ac or args.v5_bd or args.v6 or args.v7 or args.v8) and (not args.v4 or not args.selector_init or args.resume or args.score or args.audit_v3):
        p.error("Study needs a fresh --v4 run with --selector-init and no audit")
    if args.audit_only and not args.audit_v3:
        p.error("--audit-only requires --audit-v3")
    if args.epochs is None:
        args.epochs = 15 if args.selector_sft else 12
    cfg = merge_config(load_config(args.config), load_config(args.joint_config))
    cfg = merge_config(cfg, load_config(Path(__file__).parent/"configs/retention_rl.json"))
    if args.competition:
        if args.selector_sft or not (args.selector_init or args.resume or args.score):
            p.error("Competition requires a selector SFT checkpoint")
        cfg["retention_training"].update(competition=True, curriculum=[], anchor=.15, cost_weight=2.,
                                         recovery_weight=.25, patience=5)
    if args.duo:
        if args.residual_v2 or not (args.competition or args.selector_sft):
            p.error("Invalid duo configuration")
        cfg.update(duo=True,qa_batch_size=2)
        cfg["retention_training"].update(prompt_limit=768,anchor=.15,patience=5)
    if args.v4:
        if not args.duo or not args.competition or args.selector_sft:
            p.error("--v4 requires --duo --competition and a completed duo warm-up")
        cfg.update(v4=True)
        if args.audit_v3:
            cfg.update(v4_audit=str(args.audit_v3.resolve()))
    elif args.audit_v3:
        p.error("--audit-v3 requires --v4")
    if args.residual_v2:
        if not (args.competition or args.selector_sft):
            p.error("Residual v2 requires competition or selector SFT")
        cfg["retention_training"].update(residual_v2=True, citation_weight=.20, context_weight=.30, cross_weight=.15)
    cfg.update(model_name_or_path=str(args.model_path), data_dir=str(args.data_dir), output_dir=str(args.output_dir),
               encoder_path=str(args.encoder_path), epochs=args.epochs)
    cfg.update({f"{role}_sft": str(getattr(args, f"{role}_sft")) for role in ROLES})
    if args.selector_sft:
        if args.resume or args.score or args.selector_init or args.epochs < 1:
            p.error("Use a fresh selector SFT run")
        cfg.update(learning_rate=2e-5, selector_sft=True, selector_patience=5,
                   data_dir=str(Path(__file__).resolve().parent.parent / ("duo_sft" if args.duo else "residual_sft_v2" if args.residual_v2 else "retention_sft")))
    if args.selector_init:
        source = load_config(args.selector_init/"train_config.json")
        if args.residual_v2 != bool(source.get("retention_training",{}).get("residual_v2")):
            p.error("Selector version mismatch")
        if args.duo != bool(source.get("duo")):
            p.error("Mismatched role sets")
        keys = ["model_name_or_path", "joint_memory", "manager_sft"] + (["matcher_sft"] if args.duo else [])
        if (not source.get("selector_sft") or any(source[k] != cfg[k] for k in keys)
                or not (args.selector_init/"best.json").is_file()
                or not (args.selector_init/"selector.safetensors").is_file()):
            p.error("Expected a completed matching selector SFT run")
        cfg["selector_init"] = str(args.selector_init.resolve())
    validate(cfg)
    if args.v5_ac:
        cfg.update(v5_ac=True, epochs=0)
    if args.v5_bd:
        cfg.update(v5_bd=True, epochs=0)
    if args.v6:
        cfg.update(v6=True, epochs=0)
    if args.v7:
        if args.epochs!=15:
            p.error("V7 uses a 15 epoch cap per stage")
        cfg.update(v7=True,read_training=load_config(Path(__file__).parent/"configs/v7.json"))
    if args.v8:
        if args.epochs!=15:
            p.error("V8 uses a 15 epoch cap per stage")
        cfg.update(v8=load_config(Path(__file__).parent/"configs/v8.json"),selector_patience=5)
    if args.epochs < 0 or (args.score and args.resume):
        p.error("Invalid epoch or resume arguments")
    acc = Accelerator(mixed_precision=cfg["mixed_precision"], kwargs_handlers=[
        DistributedDataParallelKwargs(find_unused_parameters=args.duo and not args.v7, broadcast_buffers=False),
        InitProcessGroupKwargs(timeout=timedelta(hours=12)),
    ])
    if acc.num_processes != cfg["group_size"] or acc.device.type != "cuda":
        p.error("Use run_v3.py --retention for the configured GPU group")
    out = args.output_dir
    experiment_type = Experiment
    if args.duo:
        from duo_training import DuoMixin
        class DuoExperiment(DuoMixin, Experiment):
            pass
        experiment_type = DuoExperiment
    set_seed(cfg["seed"] + acc.process_index)
    config_file = out/"train_config.json"
    if args.selector_sft:
        from selector_sft import run_sft
        if config_file.exists():
            p.error("SFT output already exists")
        acc.wait_for_everyone()
        if acc.is_main_process:
            write_memory_json(out, "train_config", cfg)
        acc.wait_for_everyone()
        exp = experiment_type(cfg, acc, MultiRolePolicy(cfg, acc), None)
        if args.duo:
            exp.sft_duo(args.epochs,gather)
        else:
            run_sft(exp, args.epochs, gather, directory=Path(cfg["data_dir"]))
        acc.end_training()
        return
    if args.v7:
        from v7_train import run_v7
        if config_file.exists():
            p.error("Choose a fresh V7 output directory")
        acc.wait_for_everyone()
        if acc.is_main_process:
            write_memory_json(out,"train_config",cfg)
        acc.wait_for_everyone()
        exp = experiment_type(cfg,acc,MultiRolePolicy(cfg,acc),TextEncoder(args.encoder_path))
        run_v7(exp,gather,lines)
        acc.end_training()
        return
    data = load_locomo(args.data_dir)
    train, val = [sorted(get_split_samples(data, split), key=lambda d: d["sample_id"]) for split in ("train", "val")]
    if (set(c["sample_id"] for c in train) != set(SPLIT_IDS["train"]) or len(val) != 1
            or val[0]["sample_id"] != SPLIT_IDS["val"][0]):
        p.error("Expected conv-43 and conv-47 for training and conv-44 for validation")
    if args.resume or args.score:
        saved = load_config(config_file)
        if bool(saved.get("v4"))!=args.v4:
            p.error("Cannot mix V3 and V4 output directories")
        if args.v4 and saved.get("v4_audit"):
            cfg.setdefault("v4_audit",saved["v4_audit"])
        if "selector_init" in saved:
            cfg.setdefault("selector_init", saved["selector_init"])
        if any(saved.get(k) != v for k, v in cfg.items() if k != "epochs"):
            p.error("Run configuration changed. Restore the original config and input paths.")
    elif config_file.exists():
        p.error("Output already exists. Use --resume or choose a fresh directory.")
    acc.wait_for_everyone()
    if acc.is_main_process and not args.score:
        write_memory_json(out, "train_config", cfg)
    acc.wait_for_everyone()
    encoder = TextEncoder(args.encoder_path)
    policy = MultiRolePolicy(cfg, acc)
    exp = experiment_type(cfg, acc, policy, encoder)
    exp.log(f"[start] trainable selector parameters={sum(p.numel() for p in exp.params.values())}, output={out}")
    if args.v8:
        from v8_train import run_v8
        run_v8(exp,train,val[0],gather,lines)
    elif args.v6:
        from v6_study import run_v6
        run_v6(exp,train,val[0],gather,lines)
    elif args.v5_bd:
        from v5_bd_study import run_bd
        run_bd(exp, train, val[0], gather, lines)
    elif args.v5_ac:
        from v5_study import run_study
        run_study(exp, train, val[0], gather, lines)
    elif args.duo:
        exp.run_duo(train,val[0],args.epochs,args.resume,args.score,gather,lines,report,
                    audit_only=args.audit_only)
    else:
        run(exp, train, val[0], args.epochs, args.resume, args.score)
    acc.end_training()


if __name__ == "__main__":
    main()
