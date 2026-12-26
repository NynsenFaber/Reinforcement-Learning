from abc import ABC, abstractmethod

import torch


class Environment(ABC):
    obs_dim: int  # Number of observable dimensions
    n_envs: int  # Number of parallel environments
    n_actions: int  # Number of possible actions

    @abstractmethod
    def reset(self) -> torch.Tensor:
        """Start an episode, return the initial state."""

    @abstractmethod
    def step(
        self, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (next_state, reward, terminated, truncated)."""
