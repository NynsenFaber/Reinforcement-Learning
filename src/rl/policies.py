import torch
import torch.nn as nn

from rl.core.policy import Policy


class EpsilonGreedy(Policy):
    def __init__(self, Q: nn.Module, n_actions: int, epsilon: float):
        self.Q, self.n_actions, self.epsilon = Q, n_actions, epsilon

    def sample(self, states: torch.Tensor) -> torch.Tensor:
        n_events = len(states)
        # Sample greedy actions
        with torch.no_grad():
            actions = self.Q(states).argmax(dim=1)
        # If epsilon = 0 we have a greedy policy
        if self.epsilon > 0:
            # Sample random actions with epsilon probability on each state
            explore = torch.rand(n_events) < self.epsilon
            # actions[explore] is (B, int(explore.sum()), ) size
            actions[explore] = torch.randint(self.n_actions, (int(explore.sum()),))
        return actions
