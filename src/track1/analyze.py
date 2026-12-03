"""Aggregate independent seeds; never pool episodes as independent training runs."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from track1.io import write_csv, write_json


def learning_metrics(steps, success):
    steps, success = np.asarray(steps), np.asarray(success)
    auc = float(np.sum(np.diff(steps) * (success[:-1] + success[1:]) / 2))
    reached = steps[success >= 0.8]
    return dict(success_auc=auc, normalized_success_auc=auc / float(steps[-1]),
                steps_to_first_80=int(reached[0]) if len(reached) else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/baseline"))
    p.add_argument("--output", type=Path, default=Path("outputs/baseline"))
    a = p.parse_args()
    summaries = sorted(a.root.glob("seed_*/summary.json"))
    if not summaries:
        p.error("No completed seed_*/summary.json found")
    a.output.mkdir(parents=True, exist_ok=False)
    per_seed, curves, configs = [], [], []
    seen_seeds = set()
    for path in summaries:
        run = json.loads(path.read_text(encoding="utf-8"))
        config = json.loads((path.parent / "config.json").read_text(encoding="utf-8"))
        config.pop("seed")
        if configs and config != configs[0]:
            raise ValueError("Configurations differ beyond training seed; aggregate separately.")
        configs.append(config)
        if run["seed"] in seen_seeds:
            raise ValueError("Duplicate training seed")
        seen_seeds.add(run["seed"])
        with (path.parent / "learning_curve.csv").open(encoding="utf-8") as stream:
            curve = list(csv.DictReader(stream))
        steps = np.array([int(r["checkpoint_step"]) for r in curve])
        rates = np.array([float(r["success_rate"]) for r in curve])
        if curves and not np.array_equal(curves[0][0], steps):
            raise ValueError("Evaluation steps differ between runs")
        curves.append((steps, rates, run["seed"]))
        for final in run["final_evaluations"]:
            per_seed.append(dict(
                seed=run["seed"], env_id=final["env_id"],
                success_rate=final["success_rate"], mean_return=final["mean_return"],
                median_success_steps=final["median_success_steps"],
                **learning_metrics(steps, rates),
                training_seconds=run["training_seconds_excluding_dev"],
                total_wall_seconds=run["total_wall_seconds"],
            ))
    write_csv(a.output / "per_seed.csv", per_seed)
    aggregates = []
    for env_id in sorted({r["env_id"] for r in per_seed}):
        subset = [r for r in per_seed if r["env_id"] == env_id]
        for metric in ["success_rate", "mean_return", "median_success_steps", "normalized_success_auc",
                       "training_seconds", "total_wall_seconds"]:
            values = [r[metric] for r in subset if r[metric] is not None]
            aggregates.append(dict(
                env_id=env_id, metric=metric, seeds=len(subset), valid_seeds=len(values),
                mean=float(np.mean(values)) if values else None,
                std=float(np.std(values, ddof=1)) if len(values) > 1 else None,
            ))
    write_csv(a.output / "summary.csv", aggregates)
    write_json(a.output / "notes.json", {
        "training_seeds": sorted(seen_seeds), "course_three_seed_requirement_met": len(seen_seeds) == 3,
        "uncertainty": "Sample standard deviation across training seeds; undefined for one seed.",
        "auc": "Trapezoidal 6x6 dev success-rate AUC; normalized by training steps.",
        "missing": "No successful episode => median missing; never reached 80% => step missing.",
    })
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for steps, rates, seed in curves:
        ax.plot(steps, rates, alpha=0.4, linewidth=1, label=f"seed {seed}")
    matrix = np.array([c[1] for c in curves])
    mean = matrix.mean(axis=0)
    ax.plot(curves[0][0], mean, color="black", label="mean", linewidth=2)
    if len(curves) > 1:
        std = matrix.std(axis=0, ddof=1)
        ax.fill_between(curves[0][0], np.maximum(0, mean-std), np.minimum(1, mean+std),
                        color="black", alpha=0.12, label="across-seed ±1 SD")
    ax.set(xlabel="Training environment steps", ylabel="6x6 development success rate", ylim=(-0.02, 1.02),
           title=f"{configs[0]['experiment']} ({len(curves)} training seed(s))")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(a.output / "learning_curve.png", dpi=180)
    fig.savefig(a.output / "learning_curve.pdf")
    plt.close(fig)
    print(a.output.resolve())


if __name__ == "__main__":
    main()
