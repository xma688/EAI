"""Re-evaluate a checkpoint without any additional training."""
import argparse
from pathlib import Path

import torch
from track1.budget import BudgetPPO
from track1.evaluation import evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--env-id", default="MiniGrid-DoorKey-8x8-v0")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed-start", type=int, default=2000000)
    p.add_argument("--train-seed", type=int, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", type=Path, required=True, help="Output prefix, without extension")
    a = p.parse_args()
    if a.episodes <= 0 or a.seed_start < 0:
        p.error("episodes must be positive and seed-start nonnegative")
    if any(Path(str(a.output) + ext).exists() for ext in [".csv", ".json"]):
        p.error("Output already exists; choose another prefix")
    torch.set_num_threads(1)
    model = BudgetPPO.load(a.model, device=a.device)
    print(evaluate(model, a.env_id, range(a.seed_start, a.seed_start + a.episodes),
                   a.train_seed, model.num_timesteps, "test", a.output))


if __name__ == "__main__":
    main()
