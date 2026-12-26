from abc import ABC, abstractmethod

import torch


class Policy(ABC):
    @abstractmethod
    def sample(self, states: torch.Tensor) -> torch.Tensor:
        """states (B, obs_dim) -> actions (B,)"""
