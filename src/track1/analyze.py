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


def load_experiment(root):
    summaries = sorted(root.glob("seed_*/summary.json"))
    if not summaries:
        raise ValueError(f"No completed seed_*/summary.json found in {root}")
    per_seed, curves = [], []
    reference_config = reference_episodes = None
    seen_seeds = set()
    for path in summaries:
        run = json.loads(path.read_text(encoding="utf-8"))
        config = json.loads((path.parent / "config.json").read_text(encoding="utf-8"))
        episodes = json.loads((path.parent / "episode_lists.json").read_text(encoding="utf-8"))
        if config.pop("seed") != run["seed"] or run["status"] != "complete":
            raise ValueError(f"Invalid run metadata in {path}")
        if run["actual_training_steps"] != config["total_steps"]:
            raise ValueError(f"Incomplete training budget in {path}")
        if reference_config is not None and config != reference_config:
            raise ValueError("Configurations differ beyond training seed; aggregate separately.")
        if reference_episodes is not None and episodes != reference_episodes:
            raise ValueError("Evaluation seed lists differ between runs")
        reference_config, reference_episodes = config, episodes
        if run["seed"] in seen_seeds:
            raise ValueError("Duplicate training seed")
        seen_seeds.add(run["seed"])
        with (path.parent / "learning_curve.csv").open(encoding="utf-8") as stream:
            curve = list(csv.DictReader(stream))
        steps = np.array([int(r["checkpoint_step"]) for r in curve])
        rates = np.array([float(r["success_rate"]) for r in curve])
        expected_steps = [*range(0, config["total_steps"], config["eval_every"]), config["total_steps"]]
        if steps.tolist() != expected_steps:
            raise ValueError(f"Unexpected checkpoint sequence in {path}")
        curves.append((steps, rates, run["seed"]))
        for final in run["final_evaluations"]:
            per_seed.append(dict(
                experiment=config["experiment"], seed=run["seed"], env_id=final["env_id"],
                success_rate=final["success_rate"], mean_return=final["mean_return"],
                median_success_steps=final["median_success_steps"],
                **learning_metrics(steps, rates),
                training_seconds=run["training_seconds_excluding_dev"],
                total_wall_seconds=run["total_wall_seconds"],
            ))
    return reference_config, reference_episodes, sorted(seen_seeds), per_seed, curves


METRICS = (
    "success_rate", "mean_return", "median_success_steps", "success_auc",
    "normalized_success_auc", "steps_to_first_80", "training_seconds", "total_wall_seconds",
)


def statistics(values):
    valid = [value for value in values if value is not None]
    return dict(
        seeds=len(values), valid_seeds=len(valid),
        mean=float(np.mean(valid)) if valid else None,
        std=float(np.std(valid, ddof=1)) if len(valid) > 1 else None,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/baseline"))
    p.add_argument("--compare-root", type=Path)
    p.add_argument("--output", type=Path, default=Path("outputs/baseline"))
    a = p.parse_args()
    experiments = [load_experiment(root) for root in (a.root, a.compare_root) if root is not None]
    config, episodes, seeds, _, _ = experiments[0]
    if len(experiments) == 2:
        modified_config, modified_episodes, modified_seeds, _, _ = experiments[1]
        controls = set(config) | set(modified_config)
        controls -= {"experiment", "curriculum"}
        if any(config.get(key) != modified_config.get(key) for key in controls):
            p.error("The comparison must use matching settings apart from the curriculum.")
        if episodes != modified_episodes or seeds != modified_seeds:
            p.error("The comparison must use matching training and evaluation seeds.")
        if config["experiment"] == modified_config["experiment"]:
            p.error("The comparison must use two distinct experiment names.")
    a.output.mkdir(parents=True, exist_ok=False)
    write_csv(a.output / "per_seed.csv", [row for _, _, _, rows, _ in experiments for row in rows])
    aggregates = []
    for settings, _, _, rows, _ in experiments:
        for env_id in sorted({r["env_id"] for r in rows}):
            subset = [r for r in rows if r["env_id"] == env_id]
            for metric in METRICS:
                aggregates.append(dict(experiment=settings["experiment"], env_id=env_id, metric=metric,
                                       **statistics([r[metric] for r in subset])))
    write_csv(a.output / "summary.csv", aggregates)
    if len(experiments) == 2:
        baseline = {(r["env_id"], r["seed"]): r for r in experiments[0][3]}
        comparison = {(r["env_id"], r["seed"]): r for r in experiments[1][3]}
        paired = []
        for env_id in sorted({env_id for env_id, _ in baseline}):
            for metric in METRICS:
                differences = []
                for seed in seeds:
                    original = baseline[env_id, seed][metric]
                    modified = comparison[env_id, seed][metric]
                    differences.append(modified - original if original is not None and modified is not None else None)
                paired.append(dict(env_id=env_id, metric=metric, **statistics(differences)))
        write_csv(a.output / "paired_differences.csv", paired)
    write_json(a.output / "notes.json", {
        "training_seeds": seeds, "course_three_seed_requirement_met": len(seeds) == 3,
        "uncertainty": "Sample standard deviation across training seeds; undefined for one seed.",
        "auc": "Trapezoidal 6x6 dev success-rate AUC; normalized by training steps.",
        "missing": "No successful episode => median missing; never reached 80% => step missing.",
        "paired_differences": "Second experiment minus first, using seeds with a defined metric in both.",
    })
    fig, axes = plt.subplots(1, len(experiments), figsize=(6 * len(experiments), 4.2), sharey=True, squeeze=False)
    for ax, (settings, _, _, _, curves) in zip(axes[0], experiments):
        for steps, rates, seed in curves:
            ax.plot(steps, rates, alpha=0.62, linewidth=1.2, label=f"Seed {seed}")
        matrix = np.array([c[1] for c in curves])
        mean = matrix.mean(axis=0)
        ax.plot(curves[0][0], mean, color="black", label="Mean", linewidth=2)
        if len(curves) > 1:
            std = matrix.std(axis=0, ddof=1)
            ax.fill_between(curves[0][0], np.maximum(0, mean-std), np.minimum(1, mean+std),
                            color="black", alpha=0.12, label="±1 SD across seeds")
        if curriculum := settings.get("curriculum"):
            ax.axvline(curriculum["warmup_steps"], color="0.35", linestyle="--", label="Switch to 6×6")
        ax.set(xlabel="Training environment steps", ylim=(-0.02, 1.02), title=settings["experiment"].capitalize())
        ax.ticklabel_format(axis="x", style="plain")
        ax.locator_params(axis="x", nbins=5)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    axes[0][0].set_ylabel("6×6 development success rate")
    fig.tight_layout()
    fig.savefig(a.output / "learning_curve.png", dpi=180)
    fig.savefig(a.output / "learning_curve.pdf")
    plt.close(fig)
    print(a.output.resolve())


if __name__ == "__main__":
    main()
