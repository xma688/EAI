import csv
import hashlib
import importlib.metadata as metadata
import json
import platform
import subprocess
import sys
from pathlib import Path

import torch


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def runtime_info():
    def git(*args):
        try:
            proc = subprocess.run(["git", *args], capture_output=True, text=True)
        except FileNotFoundError:
            return None
        return proc.stdout.strip() if proc.returncode == 0 else None

    packages = ["minigrid", "gymnasium", "stable-baselines3", "torch", "numpy", "pygame-ce", "tensorboard"]
    root = Path(__file__).resolve().parents[2]
    source_files = sorted((root / "src" / "track1").glob("*.py"))
    source_files += sorted((root / "configs").glob("*.json"))
    source_files += [root / "pyproject.toml", root / "train_minigrid.py"]
    return {
        "python": sys.version, "platform": platform.platform(),
        "processor": platform.processor(), "cpu_count": __import__("os").cpu_count(),
        "cuda_available": torch.cuda.is_available(), "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "packages": {p: metadata.version(p) for p in packages},
        "git_commit": git("rev-parse", "HEAD"), "git_status": git("status", "--porcelain"),
        "source_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in source_files},
        "command": sys.argv,
    }
