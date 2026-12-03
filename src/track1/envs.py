import gymnasium as gym
import minigrid  # noqa: F401 -- registers environments
from minigrid.wrappers import ImgObsWrapper
from stable_baselines3.common.monitor import Monitor


def make_image_env(env_id, render_mode=None):
    """Keep the standard partial symbolic observation, reward and time limit."""
    env = ImgObsWrapper(gym.make(env_id, render_mode=render_mode))
    assert env.observation_space.shape == (7, 7, 3)
    return env


def make_env(env_id: str, monitor_file=None, render_mode=None):
    env = make_image_env(env_id, render_mode)
    return Monitor(env, filename=str(monitor_file) if monitor_file else None)


class DoorKeyCurriculum(gym.Wrapper):
    def __init__(self, warmup_env_id, target_env_id, warmup_steps):
        super().__init__(make_image_env(warmup_env_id))
        self.warmup_steps = warmup_steps
        self.warmup_env_id = warmup_env_id
        self.target_env_id = target_env_id
        self.target_env = make_image_env(target_env_id)
        self.stage_steps = {warmup_env_id: 0, target_env_id: 0}
        self.initial_seed = None

    def reset(self, *, seed=None, options=None):
        if self.stage_steps[self.warmup_env_id] == 0:
            self.initial_seed = seed
        if self.env is not self.target_env and self.stage_steps[self.warmup_env_id] == self.warmup_steps:
            self.env.close()
            self.env = self.target_env
            if seed is None:
                seed = self.initial_seed
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        env_id = self.target_env_id if self.env is self.target_env else self.warmup_env_id
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.stage_steps[env_id] += 1
        switched_mid_episode = (
            env_id == self.warmup_env_id and self.stage_steps[env_id] == self.warmup_steps
            and not (terminated or truncated)
        )
        info.update(training_env=env_id, curriculum_truncation=switched_mid_episode)
        return obs, reward, terminated, truncated or switched_mid_episode, info

    def close(self):
        self.env.close()
        if self.env is not self.target_env:
            self.target_env.close()
