import torch.nn as nn


class Q_NN(nn.Module):
    """obs -> action logits.
    Standard NN 4 -> 64 -> 64 -> 2 with Tanh activation
    """

    def __init__(self, obs_dim=4, n_actions=2, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, obs):
        return self.net(obs)
