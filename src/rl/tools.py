import random
from collections import deque

import torch


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(self, transition: torch.Tensor) -> None:
        self.buffer.append(transition)

    def sample(self, batch_size: int) -> torch.Tensor:
        return torch.stack(random.sample(self.buffer, batch_size))

    def __len__(self) -> int:
        return len(self.buffer)
