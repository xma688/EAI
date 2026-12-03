"""Exact single-environment training budget without dropping the final samples."""
from stable_baselines3 import PPO


class BudgetPPO(PPO):
    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps):
        if env.num_envs != 1:
            raise ValueError("Exact-budget baseline supports one training environment.")
        remaining = int(self._total_timesteps - self.num_timesteps)
        steps = min(n_rollout_steps, remaining)
        if steps < 2:
            raise ValueError("Final rollout needs >=2 samples for advantage normalization.")
        if rollout_buffer.buffer_size != steps:
            self.rollout_buffer = self.rollout_buffer_class(
                steps, self.observation_space, self.action_space,
                device=self.device, gamma=self.gamma, gae_lambda=self.gae_lambda,
                n_envs=self.n_envs, **self.rollout_buffer_kwargs,
            )
        return super().collect_rollouts(env, callback, self.rollout_buffer, steps)
