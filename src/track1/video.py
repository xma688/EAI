"""Record a separate evaluation episode; full-grid rendering is visualization only."""
import argparse
from pathlib import Path

import imageio.v2 as imageio
import torch

from track1.budget import BudgetPPO
from track1.envs import make_env
from track1.io import write_json


def record_episode(model, env_id, episode_seed, on_frame, frame_steps=None):
    env = make_env(env_id, render_mode="rgb_array")
    trajectory, total = [], 0.0
    try:
        obs, _ = env.reset(seed=episode_seed)
        grid = env.unwrapped.grid
        layout = [[grid.get(x, y).type if grid.get(x, y) else "empty" for x in range(grid.width)]
                  for y in range(grid.height)]
        door = next(cell for cell in grid.grid if cell is not None and cell.type == "door")
        start = [int(x) for x in env.unwrapped.agent_pos]
        on_frame(0, env.render())
        while True:
            position_before = [int(x) for x in env.unwrapped.agent_pos]
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(int(action))
            step = len(trajectory) + 1
            carrying = env.unwrapped.carrying
            trajectory.append(dict(step=step, action=int(action), position_before=position_before,
                                   position_after=[int(x) for x in env.unwrapped.agent_pos],
                                   direction=int(env.unwrapped.agent_dir), reward=float(reward),
                                   carrying_key=carrying is not None and carrying.type == "key",
                                   door_open=bool(door.is_open), terminated=bool(terminated),
                                   truncated=bool(truncated)))
            total += float(reward)
            if frame_steps is None or step in frame_steps:
                on_frame(step, env.render())
            if terminated or truncated:
                break
    finally:
        env.close()
    return dict(env_id=env_id, episode_seed=episode_seed, start=start, layout=layout, **{"return": total},
                success=total > 0, length=len(trajectory), trajectory=trajectory,
                policy_input="Only the partial 7x7 symbolic observation. Full-grid state is used for visualization.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--env-id", default="MiniGrid-DoorKey-6x6-v0")
    p.add_argument("--episode-seed", type=int, default=2000000)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--fps", type=int, default=10)
    a = p.parse_args()
    if a.output.suffix.lower() != ".mp4" or a.fps <= 0:
        p.error("Use an .mp4 output and positive fps")
    if a.output.exists() or a.output.with_suffix(".json").exists():
        p.error("Output already exists")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    model = BudgetPPO.load(a.model, device="cpu")
    with imageio.get_writer(str(a.output), fps=a.fps, macro_block_size=1, pixelformat="yuv420p") as writer:
        episode = record_episode(model, a.env_id, a.episode_seed, lambda _, frame: writer.append_data(frame))
    write_json(a.output.with_suffix(".json"), dict(episode, fps=a.fps))
    print(a.output.resolve())


if __name__ == "__main__":
    main()
