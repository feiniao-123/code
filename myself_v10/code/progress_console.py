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
            yield "[progress] Initializing " + ("V8 memory training" if "/outputs_v8" in text else
                                                "V7 memory training" if "/outputs_v7" in text else
                                                "V6 evaluation" if "/outputs_v6" in text else
                                                "V5 evaluation" if "/outputs_v5" in text else
                                                "SFT" if text.endswith("/sft") else "RL")
        else:
            msg = re.sub(r"^\[rank\d+\]:\s*", "", text)
            if re.match(r"^(?:[\w.]*Error|[\w.]*Exception|[\w.]+\.py: error|ERROR):", msg) and msg not in errors:
                errors.add(msg)
                yield "[error] " + msg


if __name__ == "__main__":
    for message in progress(sys.stdin):
        print(message, flush=True)
