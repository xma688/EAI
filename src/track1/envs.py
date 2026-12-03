import gymnasium as gym
import minigrid  # noqa: F401 -- registers environments
from minigrid.wrappers import ImgObsWrapper
from stable_baselines3.common.monitor import Monitor


def make_env(env_id: str, monitor_file=None, render_mode=None):
    """Keep the standard partial symbolic observation, reward and time limit."""
    env = ImgObsWrapper(gym.make(env_id, render_mode=render_mode))
    assert env.observation_space.shape == (7, 7, 3)
    return Monitor(env, filename=str(monitor_file) if monitor_file else None)
