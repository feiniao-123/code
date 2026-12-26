"""Read the exact Competition core trajectories for RL only."""
from pathlib import Path
import hashlib

HASHES = {'conv-43.json': '8e3b5b046a4bce2e1da2d79fad1e8f7b562c00092e9ed8d52d7a8af0cde892a7', 'conv-44.json': '4f7278bb926707c24b64525f0ce22f4147f8c9c1af0ff36efd921959bec18190', 'conv-47.json': 'b499c55cab95091117db38b2fe085879edd02ff9fc49c09b9d40ddd119ade5bc'}

def verified_core():
    folder = Path(__file__).resolve().parent.parent / "frozen_core"
    for name, expected in HASHES.items():
        path = folder / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Wrong competition trajectory: {path}")
    return folder

if __name__ == "__main__":
    print("Verified three original trajectories", verified_core())
