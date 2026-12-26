import gymnasium as gym
import numpy as np
import torch

from rl.core.environment import Environment


class GymEnvironment(Environment):
    """Wraps any Gymnasium env"""

    def __init__(self, name: str, n_envs: int = 4, **kwargs):
        self.env = gym.make_vec(
            name,
            num_envs=n_envs,
            vectorization_mode=gym.VectorizeMode.SYNC,
            **kwargs,
        )
        self.obs_dim = self.env.single_observation_space.shape[0]
        self.n_actions = self.env.single_action_space.n
        self.n_envs = n_envs

    def reset(self):
        obs, _ = self.env.reset()
        return self._t(obs)

    def step(self, action: torch.Tensor):
        obs, reward, terminated, truncated, _ = self.env.step(self._numpy(action).flatten())
        return self._t(obs), self._t(reward), self._t(terminated), self._t(truncated)

    @staticmethod
    def _t(x: np.ndarray, dtype=torch.float32):
        return torch.as_tensor(x, dtype=dtype)

    @staticmethod
    def _numpy(x: torch.Tensor):
        return x.cpu().numpy()
