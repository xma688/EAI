import random
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from track1.analyze import learning_metrics
from track1.budget import BudgetPPO
from track1.envs import DoorKeyCurriculum, make_env
from track1.evaluation import evaluate, preserve_rng, summarize
from track1.features import MinigridFeaturesExtractor
from track1.train import validate


def test_partial_observations_and_transfer():
    for size in [5, 6, 8]:
        env = make_env(f"MiniGrid-DoorKey-{size}x{size}-v0")
        try:
            obs, _ = env.reset(seed=42)
            assert obs.shape == (7, 7, 3)
            assert env.action_space.n == 7
            assert env.unwrapped.agent_view_size == 7
        finally:
            env.close()


def test_curriculum_switches_inside_rollout_with_same_optimizer():
    torch.set_num_threads(1)
    warmup_id = "MiniGrid-DoorKey-5x5-v0"
    target_id = "MiniGrid-DoorKey-6x6-v0"
    env = DoorKeyCurriculum(warmup_id, target_id, warmup_steps=5)
    try:
        model = BudgetPPO("CnnPolicy", env, n_steps=8, batch_size=4, n_epochs=1,
                          seed=0, device="cpu", policy_kwargs=dict(
                              features_extractor_class=MinigridFeaturesExtractor,
                              normalize_images=False))
        optimizer = model.policy.optimizer
        model.learn(total_timesteps=10)
        assert env.stage_steps == {warmup_id: 5, target_id: 5}
        assert env.unwrapped.width == 6
        assert model.num_timesteps == 10
        assert model._n_updates == 2
        assert model.policy.optimizer is optimizer
    finally:
        env.close()


def test_exact_budget_is_optimized_and_reloadable(tmp_path):
    torch.set_num_threads(1)
    env = make_env("MiniGrid-DoorKey-6x6-v0")
    try:
        model = BudgetPPO("CnnPolicy", env, n_steps=16, batch_size=2, n_epochs=1,
                          seed=0, device="cpu", policy_kwargs=dict(
                              features_extractor_class=MinigridFeaturesExtractor,
                              normalize_images=False))
        model.learn(total_timesteps=34)
        assert model.num_timesteps == 34
        assert model._n_updates == 3  # Includes an update on the final two samples.
        assert model.rollout_buffer.buffer_size == 2
        model.save(tmp_path / "model")
        loaded = BudgetPPO.load(tmp_path / "model", device="cpu")
        obs, _ = env.reset(seed=42)
        np.testing.assert_array_equal(model.predict(obs, deterministic=True)[0],
                                      loaded.predict(obs, deterministic=True)[0])
        first = evaluate(loaded, "MiniGrid-DoorKey-8x8-v0", [123], 0, 34, "test", tmp_path / "a")
        second = evaluate(loaded, "MiniGrid-DoorKey-8x8-v0", [123], 0, 34, "test", tmp_path / "b")
        for key in ["success_rate", "mean_return", "median_success_steps"]:
            assert first[key] == second[key]
    finally:
        env.close()


def test_evaluation_preserves_randomness():
    random.seed(4)
    np.random.seed(4)
    torch.manual_seed(4)
    with preserve_rng():
        expected = (random.random(), np.random.random(), torch.rand(1))
    observed = (random.random(), np.random.random(), torch.rand(1))
    assert expected[:2] == observed[:2]
    assert torch.equal(expected[2], observed[2])


def test_missing_success_and_auc():
    assert summarize([dict(success=False, length=360, **{"return": 0})])["median_success_steps"] is None
    metrics = learning_metrics([0, 50, 100], [0, 0.4, 0.8])
    assert metrics["normalized_success_auc"] == pytest.approx(0.4)
    assert metrics["steps_to_first_80"] == 100
    assert learning_metrics([0, 100], [0, 0])["steps_to_first_80"] is None


@pytest.mark.parametrize("method", ["baseline", "curriculum"])
def test_stable_protocol_uses_full_batches(method):
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "configs" / f"{method}_stable.json").read_text())
    validate(config)
    assert config["total_steps"] == 1_000_000
    assert config["full_rollouts"] and config["save_pre_final"]
    assert config["ppo"]["target_kl"] == 0.02
    assert config["total_steps"] % config["ppo"]["n_steps"] == 0
    invalid = dict(config, total_steps=999_998)
    with pytest.raises(ValueError, match="Full rollouts"):
        validate(invalid)
