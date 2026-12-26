import os
import shutil
import sys
import threading
from time import monotonic


class Progress:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.live = sys.stdout.isatty() and os.environ.get("TERM") != "dumb"
        self.started = monotonic()
        self.last = float("-inf")
        self.previous = ""
        self.active = False
        self.ready = False
        self.context = ""
        self.sessions = 0
        self.total_sessions = 0
        self.rollout_seconds = 0.0
        self.session_started = self.started
        self.thread_lock = threading.RLock()
        self.last_line = ""
        self.halt = threading.Event()
        self.heartbeat = None
        if self.live:
            self.heartbeat = threading.Thread(target=self._heartbeat, daemon=True)
            self.heartbeat.start()

    def _heartbeat(self):
        while not self.halt.wait(1.0):
            with self.thread_lock:
                if self.active:
                    width = shutil.get_terminal_size((100, 24)).columns
                    elapsed = int(monotonic() - self.started)
                    suffix = f" {elapsed // 60:02}:{elapsed % 60:02}"
                    line = self.last_line.rsplit(" ", 1)[0]
                    if len(line) + len(suffix) >= width:
                        line = line[:max(1, width - len(suffix) - 1)]
                    print("\r\x1b[2K" + line + suffix, end="", flush=True)

    def begin(self, context):
        self.finish()
        self.context = context
        self.previous = ""
        self.last = float("-inf")
        self.ready = False

    def start_epoch(self, total_sessions):
        self.finish()
        self.sessions = 0
        self.total_sessions = total_sessions
        self.rollout_seconds = 0.0

    def start_rollout(self):
        self.session_started = monotonic()

    def complete_session(self):
        now = monotonic()
        self.rollout_seconds += now - self.session_started
        self.session_started = now
        self.sessions += 1

    def __call__(self, stage, done, total):
        if not self.enabled:
            return
        now = monotonic()
        if stage == self.previous and done < total and now - self.last < (0.2 if self.live else 20):
            return
        elapsed = int(now - self.started)
        count = f"{done}/{total}"
        overall = ""
        if self.total_sessions:
            eta = ""
            if stage.startswith("Rollout") and 0 < self.sessions < self.total_sessions:
                remaining = max(1, int(
                    self.rollout_seconds / self.sessions * (self.total_sessions - self.sessions)
                ))
                eta = f" Rollout ETA {remaining // 3600:02}:{remaining // 60 % 60:02}:{remaining % 60:02}"
            overall = f" S {self.sessions}/{self.total_sessions}{eta}"
        context = f"{self.context}{overall} | " if self.context else ""
        width = shutil.get_terminal_size((100, 24)).columns if self.live else 120
        bar_width = min(20, max(0, width - len(context) - len(stage) - len(count) - 13))
        filled = bar_width * done // total if total else bar_width
        bar = f" [{'#' * filled}{'-' * (bar_width - filled)}]" if bar_width else ""
        elapsed_text = f"{elapsed // 60:02}:{elapsed % 60:02}"
        line = f"{context}{stage} {count}{bar} {elapsed_text}"
        if self.live:
            if len(line) >= width:
                trailing = f" {count} {elapsed_text}"
                leading_width = max(1, width - len(trailing) - 1)
                line = f"{(context + stage)[:leading_width]}{trailing}"[:width - 1]
            with self.thread_lock:
                self.last_line = line
                print("\r\x1b[2K" + line, end="", flush=True)
                self.active = True
                self.ready = True
        else:
            print(f"[progress] {line}", flush=True)
        self.previous, self.last = stage, now

    def finish(self):
        with self.thread_lock:
            if self.active:
                print(flush=True)
                self.active = False

    def close(self):
        self.finish()
        self.halt.set()
        if self.heartbeat:
            self.heartbeat.join(timeout=2)
