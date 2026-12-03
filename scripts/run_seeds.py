"""Run three independent baseline seeds sequentially (avoids GPU/RAM contention)."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/baseline.json")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--root", type=Path, default=Path("runs/baseline"))
    a = p.parse_args()
    if len(set(a.seeds)) != len(a.seeds):
        p.error("Duplicate seeds")
    if any((a.root / f"seed_{seed}").exists() for seed in a.seeds):
        p.error("A requested run directory already exists; choose a fresh --root or new seeds")
    for seed in a.seeds:
        subprocess.run([sys.executable, "-m", "track1.train", "--config", a.config,
                        "--seed", str(seed), "--output", str(a.root / f"seed_{seed}")], check=True)


if __name__ == "__main__":
    main()
