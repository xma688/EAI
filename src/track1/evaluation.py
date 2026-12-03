from contextlib import contextmanager
import random
import time

import numpy as np
import torch

from track1.envs import make_env
from track1.io import write_csv, write_json


@contextmanager
def preserve_rng():
    """Dev evaluation must not change the next PPO minibatch/action randomness."""
    py, np_state, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py)
        np.random.set_state(np_state)
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)


def summarize(rows):
    successful = [r["length"] for r in rows if r["success"]]
    return {
        "episodes": len(rows),
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "mean_return": float(np.mean([r["return"] for r in rows])),
        "median_success_steps": float(np.median(successful)) if successful else None,
    }


def evaluate(model, env_id, episode_seeds, train_seed, checkpoint_step, split, output_prefix):
    rows = []
    start = time.perf_counter()
    with preserve_rng():
        env = make_env(env_id)
        try:
            for episode_seed in episode_seeds:
                obs, _ = env.reset(seed=episode_seed)
                total, length, success = 0.0, 0, False
                while True:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, _ = env.step(int(action))
                    total += float(reward)
                    length += 1
                    # Standard DoorKey only gives positive reward upon reaching goal.
                    success = success or reward > 0
                    if terminated or truncated:
                        break
                rows.append(dict(
                    train_seed=train_seed, env_id=env_id, split=split,
                    checkpoint_step=checkpoint_step, episode_seed=episode_seed,
                    success=bool(success), **{"return": total}, length=length,
                    terminated=bool(terminated), truncated=bool(truncated),
                ))
        finally:
            env.close()
    summary = dict(env_id=env_id, split=split, checkpoint_step=checkpoint_step,
                   train_seed=train_seed, **summarize(rows),
                   evaluation_seconds=time.perf_counter() - start)
    write_csv(str(output_prefix) + ".csv", rows)
    write_json(str(output_prefix) + ".json", summary)
    return summary
