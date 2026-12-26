# Reinforcement Learning

RL algorithms I am studying, trained on Gymnasium environments.

| Path | Content |
|---|---|
| `src/rl/core/` | Abstract classes: `Environment`, `Policy` |
| `src/rl/envs/` | `GymEnvironment`, the `Environment` implementation on Gymnasium |
| `src/rl/algorithms/` | One file per algorithm: SARSA, Q learning, DQN (Q learning complete) |
| `src/rl/networks.py`, `src/rl/policies.py`, `src/rl/tools.py` | Shared pieces: Q network, epsilon-greedy policy, replay buffer |
| `notebooks/simulation.py` | Notebook (`# %%` cells): training, then simulation |
| `notebooks/SARSA_and_Q_learning.ipynb` | Original study notebook |

```sh
uv sync                         # create the environment
uv run notebooks/simulation.py  # train and simulate
uv run pytest                   # tests
uv run ruff check .             # lint
uv run ruff format .            # format
```

New algorithm: add a file in `src/rl/algorithms/` that depends only on `Environment`, never on Gymnasium.
