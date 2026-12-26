# Reinforcement Learning

This repository contains RL algorithm I am studying. I write the algorithms on general objects and environments. The algorithms are written to work with Pytorch tensor and for environments that can be run in parallel. So far it contains 
- SARSA
- Qlearning
- DQN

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

