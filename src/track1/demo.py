"""Replay four evaluation episodes and create a trajectory figure and short video."""
import argparse
from collections import Counter
import csv
from itertools import pairwise
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from track1.budget import BudgetPPO
from track1.io import write_json
from track1.video import record_episode


FPS = 12


def select_cases(runs):
    candidates = []
    for method in ("baseline", "curriculum"):
        for path in sorted((runs / method).glob("seed_*/evaluations/test_*.csv")):
            with path.open(encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    candidates.append(dict(row, method=method, model=path.parents[1] / "checkpoints/final.zip"))
    selected = []
    for success in (True, False):
        pool = sorted((row for row in candidates if (row["success"] == "True") == success),
                      key=lambda row: (row["env_id"] != f"MiniGrid-DoorKey-{'6x6' if success else '8x8'}-v0",
                                       int(row["train_seed"]), int(row["episode_seed"])))
        if len(pool) < 2:
            for method in ("baseline", "curriculum"):
                for path in sorted((runs / method).glob("seed_*/evaluations/dev_*.csv"), reverse=True):
                    model = path.parents[1] / "checkpoints" / path.name.replace("dev_", "step_").replace(".csv", ".zip")
                    if not model.is_file():
                        continue
                    with path.open(encoding="utf-8") as stream:
                        pool.extend(dict(row, method=method, model=model) for row in csv.DictReader(stream)
                                    if (row["success"] == "True") == success)
                    if len(pool) >= 2:
                        break
                if len(pool) >= 2:
                    break
        if len(pool) < 2:
            raise ValueError(f"Need two evaluated episodes with success={success}")
        first = min(pool, key=lambda row: (row["split"] != "test", row["method"] != "baseline"))
        others = [row for row in pool if row is not first]
        second = min(others, key=lambda row: (row["split"] != "test", row["episode_seed"] == first["episode_seed"],
                                             row["method"] == first["method"],
                                             row["env_id"] != first["env_id"],
                                             row["train_seed"] != first["train_seed"]))
        selected.extend((first, second))
    return selected


def milestones(episode):
    trajectory = episode["trajectory"]
    visited = {tuple(episode["start"]), *(tuple(row["position_after"]) for row in trajectory)}
    dominant_action, action_count = Counter(row["action"] for row in trajectory).most_common(1)[0]
    action_names = ["left", "right", "forward", "pickup", "drop", "toggle", "done"]
    return dict(
        first_key_step=next((row["step"] for row in trajectory if row["carrying_key"]), None),
        first_open_step=next((row["step"] for row in trajectory if row["door_open"]), None),
        distinct_positions=len(visited),
        most_frequent_action=action_names[dominant_action], most_frequent_action_count=action_count,
    )


def font(size, bold=False):
    path = font_manager.findfont(font_manager.FontProperties(weight="bold" if bold else "normal"))
    return ImageFont.truetype(path, size)


def title_frame():
    frame = Image.new("RGB", (896, 512), "#101b30")
    draw = ImageDraw.Draw(frame)
    draw.text((54, 150), "Learning to solve DoorKey", fill="white", font=font(51, True))
    draw.text((58, 233), "PPO baseline and 5×5 → 6×6 curriculum", fill="#c0d7ee", font=font(28))
    draw.text((58, 294), "Four held-out evaluation episodes", fill="#c0d7ee", font=font(23))
    return np.asarray(frame)


def case_frame(frame, episode, step):
    screen = Image.new("RGB", (896, 512), "#101b30")
    screen.paste(Image.fromarray(frame).resize((416, 416), Image.Resampling.NEAREST), (32, 48))
    draw = ImageDraw.Draw(screen)
    board_size = len(episode["layout"])
    outcome = "Goal reached" if episode["success"] else "Goal missed"
    color = "#6ee7bb" if episode["success"] else "#ffb779"
    info = episode["milestones"]
    key = info["first_key_step"]
    door = info["first_open_step"]
    draw.text((478, 51), f'{episode["method"].capitalize()} · {board_size}×{board_size}', fill="white", font=font(31, True))
    draw.text((480, 106), f'Training seed {episode["train_seed"]} · Episode {episode["episode_seed"]}',
              fill="#c0d7ee", font=font(18))
    if episode["split"] == "dev":
        draw.text((480, 133), f'Development · {episode["checkpoint_step"]:,} training steps',
                  fill="#c0d7ee", font=font(17))
    draw.text((480, 173), f'Step {step} / {episode["length"]}', fill="white", font=font(24))
    draw.text((480, 222), "Key picked up" if key is not None and step >= key else "Key not yet picked up",
              fill="#c0d7ee", font=font(22))
    draw.text((480, 258), "Door unlocked" if door is not None and step >= door else "Door still locked",
              fill="#c0d7ee", font=font(22))
    if step == episode["length"]:
        draw.text((480, 327), outcome, fill=color, font=font(28, True))
        draw.text((480, 376), f'{info["distinct_positions"]} distinct positions visited', fill="#c0d7ee", font=font(20))
    draw.text((480, 445), "Full grid shown for visualization", fill="#c0d7ee", font=font(17))
    return np.asarray(screen)


def plot_trajectories(episodes, output):
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    tiles = {"wall": "#384253", "empty": "#f2f4f7", "door": "#efb74c", "key": "#fae48a", "goal": "#79ceaa"}
    for ax, episode in zip(axes.flat, episodes):
        layout = episode["layout"]
        for y, row in enumerate(layout):
            for x, tile in enumerate(row):
                ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=tiles[tile], edgecolor="white"))
                if tile in ("key", "door", "goal"):
                    ax.text(x, y - 0.29, tile.capitalize(), ha="center", va="center", fontsize=7)
        points = [episode["start"], *(row["position_after"] for row in episode["trajectory"])]
        for start, end in pairwise(points):
            if start != end:
                ax.plot([start[0], end[0]], [start[1], end[1]], color="#235ba8", alpha=0.35, linewidth=2)
        ax.scatter(*points[0], s=112, facecolors="none", edgecolors="#235ba8", linewidth=2, zorder=3)
        ax.scatter(*points[-1], s=65, marker="x", color="#b82d42", linewidth=2, zorder=4)
        outcome = "Success" if episode["success"] else "Failure"
        ax.set(title=f'{episode["method"].capitalize()} · {len(layout)}×{len(layout)} · {outcome} in {episode["length"]} steps',
               xlim=(-0.5, len(layout) - 0.5), ylim=(len(layout) - 0.5, -0.5), aspect="equal",
               xticks=[], yticks=[])
        caption = f'Training seed {episode["train_seed"]} · Episode {episode["episode_seed"]}'
        if episode["split"] == "dev":
            caption += f' · Dev at {episode["checkpoint_step"]:,} steps'
        ax.set_xlabel(caption, fontsize=9)
    fig.supxlabel("Circle = start     × = final position     Blue = positions traversed", fontsize=10)
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(output / f"trajectories.{extension}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("outputs/demo"))
    args = parser.parse_args()
    cases = select_cases(args.runs)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    episodes = []
    with imageio.get_writer(str(args.output / "doorkey_demo.mp4"), fps=FPS, pixelformat="yuv420p") as writer:
        title = title_frame()
        for _ in range(3 * FPS):
            writer.append_data(title)
        for index, case in enumerate(cases, start=1):
            model = BudgetPPO.load(case["model"], device="cpu")
            length = int(case["length"])
            frame_steps = np.linspace(0, length, 7 * FPS, dtype=int)
            frames = {}
            episode = record_episode(model, case["env_id"], int(case["episode_seed"]),
                                     frames.__setitem__, set(frame_steps))
            if episode["length"] != length or episode["success"] != (case["success"] == "True"):
                raise RuntimeError(f"Replayed rollout differs from the recorded evaluation: {case}")
            episode.update(method=case["method"], train_seed=int(case["train_seed"]), split=case["split"],
                           checkpoint_step=int(case["checkpoint_step"]), milestones=milestones(episode))
            episodes.append(episode)
            write_json(args.output / f"trajectory_{index}.json", episode)
            rendered = {step: case_frame(frame, episode, step) for step, frame in frames.items()}
            for step in [0] * FPS + frame_steps.tolist() + [length] * (2 * FPS):
                writer.append_data(rendered[step])
    plot_trajectories(episodes, args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
