"""Record a separate evaluation episode; full-grid rendering is visualization only."""
import argparse
from pathlib import Path

import imageio.v2 as imageio
import torch

from track1.budget import BudgetPPO
from track1.envs import make_env
from track1.io import write_json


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
    env = make_env(a.env_id, render_mode="rgb_array")
    trajectory, total = [], 0.0
    try:
        obs, _ = env.reset(seed=a.episode_seed)
        with imageio.get_writer(str(a.output), fps=a.fps, macro_block_size=1) as writer:
            writer.append_data(env.render())
            while True:
                position_before = [int(x) for x in env.unwrapped.agent_pos]
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(int(action))
                trajectory.append(dict(step=len(trajectory)+1, action=int(action),
                                       position_before=position_before,
                                       position_after=[int(x) for x in env.unwrapped.agent_pos],
                                       direction=int(env.unwrapped.agent_dir), reward=float(reward),
                                       terminated=bool(terminated), truncated=bool(truncated)))
                total += float(reward)
                writer.append_data(env.render())
                if terminated or truncated:
                    break
    finally:
        env.close()
    write_json(a.output.with_suffix(".json"), {
        "env_id": a.env_id, "episode_seed": a.episode_seed, "return": total,
        "success": total > 0, "length": len(trajectory), "fps": a.fps,
        "policy_input": "Only the partial 7x7 symbolic observation; world coordinates logged after actions for analysis.",
        "trajectory": trajectory,
    })
    print(a.output.resolve())


if __name__ == "__main__":
    main()
