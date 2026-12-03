import argparse
import json
import time
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from track1.budget import BudgetPPO
from track1.envs import DoorKeyCurriculum, make_env
from track1.evaluation import evaluate
from track1.features import MinigridFeaturesExtractor
from track1.io import runtime_info, write_csv, write_json


class EvaluationCallback(BaseCallback):
    def __init__(self, config, output):
        super().__init__()
        self.config, self.output, self.history = config, output, []
        self.evaluation_seconds = 0.0
        self.pre_final = None

    def evaluate_dev(self, step, name):
        c = self.config
        summary = evaluate(
            self.model, c["env_id"], range(c["dev_seed_start"], c["dev_seed_start"] + c["eval_episodes"]),
            c["seed"], step, "dev", self.output / "evaluations" / name,
        )
        self.evaluation_seconds += summary["evaluation_seconds"]
        return summary

    def assess(self, step):
        summary = self.evaluate_dev(step, f"dev_{step:09d}")
        self.history.append(summary)
        write_csv(self.output / "learning_curve.csv", self.history)
        self.logger.record("eval/success_rate", summary["success_rate"])
        self.logger.record("eval/mean_return", summary["mean_return"])
        self.logger.dump(step=step)
        print(f"[dev] step={step} success={summary['success_rate']:.3f}", flush=True)

    def _on_training_start(self):
        self.assess(0)

    def _on_step(self):
        step = self.num_timesteps
        if step % self.config["eval_every"] == 0 and step < self.config["total_steps"]:
            # At exact interaction count, before the containing rollout's PPO update.
            self.model.save(self.output / "checkpoints" / f"step_{step:09d}")
            self.assess(step)
        return True

    def _on_rollout_end(self):
        if self.config.get("save_pre_final") and self.num_timesteps == self.config["total_steps"]:
            self.model.save(self.output / "checkpoints" / "pre_final_update")
            self.pre_final = self.evaluate_dev(self.num_timesteps, "pre_final_update_6x6")
            print(f"[pre-final-update] step={self.num_timesteps} success={self.pre_final['success_rate']:.3f}", flush=True)


def validate(c):
    positive = ["total_steps", "eval_every", "eval_episodes", "torch_threads", "features_dim"]
    if any(not isinstance(c[k], int) or c[k] <= 0 for k in positive):
        raise ValueError(f"Positive integers required: {positive}")
    n = c["ppo"]["n_steps"]
    if n < 2 or c["ppo"]["batch_size"] < 2:
        raise ValueError("PPO rollout and batch sizes must be >=2.")
    if c["total_steps"] < 2 or c["total_steps"] % n == 1:
        raise ValueError("Budget would leave a one-sample rollout; choose another smoke budget.")
    if c.get("full_rollouts") and (c["total_steps"] % n or n % c["ppo"]["batch_size"]):
        raise ValueError("Full rollouts require the rollout to divide the budget and the minibatch to divide the rollout.")
    if c["dev_seed_start"] < 0 or c["test_seed_start"] < 0 or c["seed"] < 0:
        raise ValueError("Seeds must be nonnegative.")
    if abs(c["test_seed_start"] - c["dev_seed_start"]) < c["eval_episodes"]:
        raise ValueError("Development and final evaluation seed lists overlap.")
    curriculum = c.get("curriculum")
    if curriculum is not None:
        warmup_steps = curriculum["warmup_steps"]
        if not isinstance(warmup_steps, int) or not 0 < warmup_steps < c["total_steps"]:
            raise ValueError("Curriculum warmup must be a positive integer below the total budget.")
        if curriculum["warmup_env_id"] != "MiniGrid-DoorKey-5x5-v0" or c["env_id"] != "MiniGrid-DoorKey-6x6-v0":
            raise ValueError("DoorKey curriculum requires the 5x5 warmup and 6x6 target.")


def main():
    parser = argparse.ArgumentParser(description="Official MiniGrid CNN + PPO with optional DoorKey curriculum")
    parser.add_argument("--config", default="configs/baseline.json")
    parser.add_argument("--algo", choices=["ppo"], default="ppo")
    for flag, typ in [("seed", int), ("total-steps", int), ("env-id", str), ("device", str),
                      ("eval-episodes", int), ("eval-every", int)]:
        parser.add_argument("--" + flag, type=typ)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    c = json.loads(Path(args.config).read_text(encoding="utf-8"))
    for key in ["seed", "total_steps", "env_id", "device", "eval_episodes", "eval_every"]:
        if getattr(args, key) is not None:
            c[key] = getattr(args, key)
    validate(c)
    output = args.output or Path("runs") / c["experiment"] / f"seed_{c['seed']}"
    output.mkdir(parents=True, exist_ok=False)  # Never silently replace experimental evidence.
    (output / "checkpoints").mkdir()
    torch.set_num_threads(c["torch_threads"])
    write_json(output / "config.json", c)
    write_json(output / "runtime.json", runtime_info())
    write_json(output / "episode_lists.json", {
        split: list(range(c[key], c[key] + c["eval_episodes"]))
        for split, key in [("dev", "dev_seed_start"), ("test", "test_seed_start")]
    })
    monitor_file = output / "train.monitor.csv"
    curriculum = c.get("curriculum")
    if curriculum is None:
        env = make_env(c["env_id"], monitor_file)
    else:
        training_env = DoorKeyCurriculum(curriculum["warmup_env_id"], c["env_id"], curriculum["warmup_steps"])
        env = Monitor(training_env, filename=str(monitor_file),
                      info_keywords=("training_env", "curriculum_truncation"))
    start = time.perf_counter()
    try:
        algorithm = PPO if c.get("full_rollouts") else BudgetPPO
        model = algorithm(
            "CnnPolicy", env, seed=c["seed"], device=c["device"], verbose=1,
            policy_kwargs=dict(features_extractor_class=MinigridFeaturesExtractor,
                               features_extractor_kwargs=dict(features_dim=c["features_dim"]),
                               normalize_images=False), **c["ppo"],
        )
        model.set_logger(configure(str(output / "logs"), ["stdout", "csv", "tensorboard"]))
        callback = EvaluationCallback(c, output)
        model.learn(total_timesteps=c["total_steps"], callback=callback)
        if model.num_timesteps != c["total_steps"]:
            raise RuntimeError("Actual training interactions do not match the requested budget.")
        stage_steps = {c["env_id"]: model.num_timesteps}
        if curriculum is not None:
            stage_steps = training_env.stage_steps
            if stage_steps[curriculum["warmup_env_id"]] != curriculum["warmup_steps"]:
                raise RuntimeError("Actual warmup interactions do not match the curriculum budget.")
        model.save(output / "checkpoints" / "final")
        callback.assess(model.num_timesteps)  # Final policy includes the final PPO update.
        train_and_dev_seconds = time.perf_counter() - start
        final_summaries = []
        for size in [6, 8]:
            final_summaries.append(evaluate(
                model, f"MiniGrid-DoorKey-{size}x{size}-v0",
                range(c["test_seed_start"], c["test_seed_start"] + c["eval_episodes"]),
                c["seed"], model.num_timesteps, "test",
                output / "evaluations" / f"test_{size}x{size}",
            ))
        write_json(output / "summary.json", {
            "status": "complete", "experiment": c["experiment"], "seed": c["seed"],
            "actual_training_steps": model.num_timesteps,
            "training_steps_by_env": stage_steps,
            "training_seconds_excluding_dev": train_and_dev_seconds - callback.evaluation_seconds,
            "development_evaluation_seconds": callback.evaluation_seconds,
            "total_wall_seconds": time.perf_counter() - start,
            "final_evaluations": final_summaries,
            "development_before_final_update": callback.pre_final,
        })
        print(f"Completed: {output.resolve()}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
