"""Stream only training metrics and progress. The launcher keeps raw stderr in debug.log."""
import re
import sys


def progress(lines):
    errors = set()
    for line in lines:
        text = line.strip()
        if text.startswith(("[sft]", "[train]", "[val]", "[best]", "[core]", "[done]", "[preflight]")):
            yield text
        elif text.startswith("Output "):
            yield "[progress] Initializing " + ("SFT" if text.endswith("/sft") else "RL")
        else:
            msg = re.sub(r"^\[rank\d+\]:\s*", "", text)
            if re.match(r"^(?:[\w.]*Error|[\w.]*Exception|[\w.]+\.py: error|ERROR):", msg) and msg not in errors:
                errors.add(msg)
                yield "[error] " + msg


if __name__ == "__main__":
    for message in progress(sys.stdin):
        print(message, flush=True)
