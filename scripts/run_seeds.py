"""Run independent seeds for the selected experiment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/baseline.json")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--root", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    if a.jobs < 1:
        p.error("--jobs must be positive")
    if len(set(a.seeds)) != len(a.seeds):
        p.error("Duplicate seeds")
    if a.root is None:
        config = json.loads(Path(a.config).read_text(encoding="utf-8"))
        a.root = Path("runs") / config["experiment"]
    if any((a.root / f"seed_{seed}").exists() for seed in a.seeds):
        p.error("A requested run directory already exists; choose a fresh --root or new seeds")
    def run(seed):
        subprocess.run([sys.executable, "-m", "track1.train", "--config", a.config,
                        "--seed", str(seed), "--output", str(a.root / f"seed_{seed}")], check=True)

    with ThreadPoolExecutor(max_workers=a.jobs) as executor:
        list(executor.map(run, a.seeds))


if __name__ == "__main__":
    main()
