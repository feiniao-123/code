from __future__ import annotations

import json
from datetime import datetime
from math import isfinite
from pathlib import Path
from tempfile import mkdtemp

from PIL import Image, ImageDraw, ImageFont


ROLE_SERIES = (
    ("all", "All roles", "#182c45"),
    ("extractor", "Extractor", "#2162a3"),
    ("matcher", "Matcher", "#986000"),
    ("manager", "Manager", "#11785b"),
    ("qa_reranker", "Read", "#8f4b99"),
)


class TrainingImageLog:
    """Write live rollout metrics and per-epoch training charts."""

    def __init__(self, root: Path, run_name: str):
        root.mkdir(parents=True, exist_ok=True)
        self.directory = Path(mkdtemp(prefix=f"{run_name}-", dir=root))
        # mkdtemp can return a relative path on older Python releases.
        self.directory = self.directory.resolve()
        self.sessions = []
        self.sessions_by_key = {}
        self.current_epoch = None
        self.status = "Loading model and adapters"
        self.last_update = None
        self.training = None
        self.validated = None
        self.font = ImageFont.load_default(size=17)
        self.heading = ImageFont.load_default(size=22)
        self.title = ImageFont.load_default(size=32)
        self.run_name = run_name
        self._render()

    def _record(self, event, **values):
        with (self.directory / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            row = {"event": event, "time": datetime.now().astimezone().isoformat(), **values}
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    def session(self, epoch, sample_id, index, stats):
        if epoch != self.current_epoch:
            self.current_epoch = epoch
            self.sessions.clear()
            self.sessions_by_key.clear()
            self.last_update = self.training = self.validated = None
        row = dict(epoch=epoch, sample_id=sample_id, session=index, **stats)
        self._record("session", rank=0, **row)
        self.sessions.append(row)
        self.sessions_by_key[sample_id, index] = row
        self.status = f"Epoch {epoch} / {sample_id} / session {index}"
        self._render()

    def update(self, epoch, sample_id, steps, seconds, chunks):
        self.last_update = dict(epoch=epoch, sample_id=sample_id, steps=steps, seconds=seconds)
        self._record("lora_update", **self.last_update)
        for chunk in chunks:
            self._record("chunk_update", epoch=epoch, sample_id=sample_id, **chunk)
            row = self.sessions_by_key[sample_id, chunk["session"]]
            for role, stats in (("all", chunk), *chunk["roles"].items()):
                for key in ("mean_reward", "mean_loss", "loss_actions"):
                    row[f"{role}_{key}"] = stats[key]
        self.status = f"Epoch {epoch} / {sample_id} / LoRA update complete"
        self._render()

    def epoch(self, stats):
        self.training = stats
        self._record("training_epoch", **stats)
        self.status = f"Epoch {stats['epoch']} / checkpoint saved / validating"
        self._render(archive_epoch=stats["epoch"])

    def validation(self, epoch, stats):
        self.validated = stats
        self._record("validation", epoch=epoch, **stats)
        self.status = f"Epoch {epoch} / validation complete"
        self._render(archive_epoch=epoch)

    def _plot(self, draw, bounds, title, series, *, limit=None, signed=False):
        left, top, right, bottom = bounds
        draw.rounded_rectangle(bounds, radius=12, fill="#ffffff", outline="#cdd8e6")
        draw.text((left + 18, top + 12), title, font=self.heading, fill="#132944")
        if not self.sessions:
            draw.text((left + 18, top + 67), "Waiting for recorded sessions", font=self.font, fill="#56677b")
            return

        x0, y0, x1, y1 = left + 62, top + 54, right - 21, bottom - 67
        n = len(self.sessions)
        observed = [
            value for key, _, _ in series for row in self.sessions
            if (value := row.get(key)) is not None and isfinite(value)
        ]
        if limit is None:
            if signed:
                limit = max((abs(value) for value in observed), default=0) or 0.01
            else:
                limit = max(1, max(observed, default=0))
        lower = -limit if signed else 0.0
        for fraction in (0.0, 0.5, 1.0):
            y = y1 - round(fraction * (y1 - y0))
            value = lower + (limit - lower) * fraction
            draw.line((x0, y, x1, y), fill="#9eafc4" if signed and fraction == 0.5 else "#d6e0ed")
            draw.text((x0 - 9, y), f"{value:.2g}", font=self.font, anchor="rm", fill="#56677b")
        for index in sorted({0, (n - 1) // 2, n - 1}):
            x = x0 + round(index * (x1 - x0) / max(n - 1, 1))
            draw.text((x, y1 + 9), str(index + 1), font=self.font, anchor="mt", fill="#56677b")
        for index in range(1, n):
            if self.sessions[index]["sample_id"] != self.sessions[index - 1]["sample_id"]:
                x = x0 + round((index - 0.5) * (x1 - x0) / max(n - 1, 1))
                draw.line((x, y0, x, y1), fill="#9eafc4")
        legend_x = left + 18
        for key, label, color in series:
            prior = None
            for index, row in enumerate(self.sessions):
                value = row.get(key)
                if value is None or not isfinite(value):
                    prior = None
                    continue
                x = x0 + round(index * (x1 - x0) / max(n - 1, 1))
                y = y1 - round((value - lower) * (y1 - y0) / (limit - lower))
                if prior is not None and row["sample_id"] == self.sessions[index - 1]["sample_id"]:
                    draw.line((prior, (x, y)), fill=color, width=3)
                draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)
                prior = (x, y)
            draw.line((legend_x, bottom - 24, legend_x + 18, bottom - 24), fill=color, width=3)
            draw.text((legend_x + 24, bottom - 24), label, anchor="lm", font=self.font, fill="#132944")
            legend_x += 40 + round(draw.textlength(label, font=self.font))
        if not observed:
            draw.text(((x0 + x1) // 2, (y0 + y1) // 2 + 16), "No values recorded",
                      font=self.font, anchor="mm", fill="#56677b")

    def _render(self, archive_epoch=None):
        image = Image.new("RGB", (1180, 1130), "#eef3f9")
        draw = ImageDraw.Draw(image)
        draw.text((30, 22), "Memory-R2 GRPO", font=self.title, fill="#132944")
        draw.text((30, 67), self.run_name, font=self.font, fill="#56677b")
        draw.text((30, 96), self.status, font=self.heading, fill="#132944")
        self._plot(draw, (30, 142, 1150, 365), "Chunk reward across GPUs (mean per valid action)",
                   tuple((f"{role}_mean_reward", label, color) for role, label, color in ROLE_SERIES),
                   signed=True)
        self._plot(draw, (30, 385, 1150, 608), "Chunk GRPO loss across GPUs (mean per contributing action)",
                   tuple((f"{role}_mean_loss", label, color) for role, label, color in ROLE_SERIES),
                   signed=True)
        self._plot(draw, (30, 628, 580, 837), "Actions contributing to loss", (
            ("all_loss_actions", "Across GPUs", "#182c45"),
        ))
        self._plot(draw, (600, 628, 1150, 837), "Rank 0 session time (seconds)", (
            ("extract_seconds", "Extraction", "#2162a3"),
            ("memory_seconds", "Match / write", "#986000"),
            ("qa_seconds", "QA / scoring", "#11785b"),
        ))
        self._plot(draw, (30, 855, 580, 1015), "Rank 0 facts and questions", (
            ("facts", "Facts", "#2162a3"), ("questions", "Questions answered", "#11785b"),
        ))
        self._plot(draw, (600, 855, 1150, 1015), "Rank 0 QA scores", (
            ("answer_f1", "Answer F1", "#2162a3"), ("citation_f1", "Citation F1", "#11785b"),
        ), limit=1)
        dialogues = " | ".join(dict.fromkeys(row["sample_id"] for row in self.sessions))
        draw.text((30, 1026), f"{len(self.sessions)} chunks this epoch, in session order.  {dialogues}",
                  font=self.font, fill="#56677b")
        if self.last_update:
            row = self.last_update
            draw.text((30, 1050), f"Latest LoRA update  |  {row['sample_id']}  |  "
                      f"{row['steps']} steps  |  {row['seconds']:.1f} s", font=self.font, fill="#132944")
        if self.training:
            row = self.training
            draw.text((30, 1074), f"Training  |  loss {row['loss']:.4f}  |  reward {row['reward']:.4f}  |  "
                      f"answer F1 {row['answer_f1']:.4f}  |  citation F1 {row['citation_f1']:.4f}",
                      font=self.font, fill="#132944")
        if self.validated:
            row = self.validated
            draw.text((30, 1098), f"Validation  |  answer F1 {row['answer_f1']:.4f}  |  "
                      f"citation F1 {row['citation_f1']:.4f}  |  cross-session recall {row['cross_session_recall']:.4f}  |  "
                      f"{row['seconds']:.1f} s", font=self.font, fill="#132944")
        self._save(image, "training.png")
        if archive_epoch is not None:
            self._save(image, f"epoch-{archive_epoch:04d}.png")

    def _save(self, image, filename):
        destination = self.directory / filename
        temporary = destination.with_suffix(".tmp")
        image.save(temporary, format="PNG")
        temporary.replace(destination)

