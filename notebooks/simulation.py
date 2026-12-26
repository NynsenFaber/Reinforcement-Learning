# %% [markdown]
# # Model-Free Control. SARSA and Q learning
#
# Train every algorithm on CartPole-v1, then simulate the learned greedy policies.
# Run cell by cell in VS Code / PyCharm, or all at once with `uv run notebooks/simulation.py`.

# %%
import logging

import torch

from rl.algorithms.dqn import QLearningComplete, QLearningCompleteParams
from rl.algorithms.q_learning import QLearning, QLearningParams
from rl.algorithms.sarsa import SARSA, SARSAParams
from rl.core.environment import Environment
from rl.core.policy import Policy
from rl.envs.gymnasium import GymEnvironment
from rl.networks import Q_NN
from rl.policies import EpsilonGreedy

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
    force=True,
)

# %% [markdown]
# # Training

# %%
ENV_NAME = "CartPole-v1"
ALPHA = 1e-3  # Learning rate
GAMMA = 0.99  # Discount factor
EPSILON = 0.1  # Greedy policy parameter
BATCH_SIZE = 16  # Number of parallel environments
N_STEPS = 50_000
LOG_EVERY = 1000

# Only for Q learning complete
REPLAY_BUFFER_SIZE = 5_000
REPLAY_BUFFER_BATCH_SIZE = 64
UPDATE_FREQUENCY = 200

# %% [markdown]
# ## SARSA

# %%
params = SARSAParams(ALPHA, GAMMA, EPSILON, N_STEPS, BATCH_SIZE, LOG_EVERY)
env = GymEnvironment(ENV_NAME, n_envs=BATCH_SIZE)
Q_SARSA = Q_NN(env.obs_dim, env.n_actions)

SARSA(env, Q_SARSA, params)

# %% [markdown]
# ## Q learning

# %%
params = QLearningParams(ALPHA, GAMMA, EPSILON, N_STEPS, BATCH_SIZE, LOG_EVERY)
env = GymEnvironment(ENV_NAME, n_envs=BATCH_SIZE)
Q_QLearning = Q_NN(env.obs_dim, env.n_actions)

QLearning(env, Q_QLearning, params)

# %% [markdown]
# ## Q learning with replay buffer and target network

# %%
params = QLearningCompleteParams(
    ALPHA,
    GAMMA,
    EPSILON,
    N_STEPS,
    BATCH_SIZE,
    REPLAY_BUFFER_SIZE,
    REPLAY_BUFFER_BATCH_SIZE,
    UPDATE_FREQUENCY,
    LOG_EVERY,
)
env = GymEnvironment(ENV_NAME, n_envs=BATCH_SIZE)
Q_QLearningComplete = Q_NN(env.obs_dim, env.n_actions)

QLearningComplete(env, Q_QLearningComplete, params)

# %% [markdown]
# # Simulate


# %%
def simulate(env: Environment, policy: Policy) -> None:
    s = env.reset()

    total_reward = torch.zeros(env.n_envs)  # return per env
    done = torch.zeros(env.n_envs, dtype=torch.bool)  # finished its first episode?

    while not done.all():
        action = policy.sample(s)
        s, reward, terminated, truncated = env.step(action)

        total_reward += reward * ~done  # ignore envs already finished
        done |= terminated.bool() | truncated.bool()

    print(
        f"Episodes finished! Return: mean {total_reward.mean():.1f} | "
        f"std {total_reward.std():.1f} | "
        f"min {total_reward.min():.0f} | max {total_reward.max():.0f}"
    )


# %%
simulator = GymEnvironment(ENV_NAME, n_envs=256)

for name, Q in {
    "SARSA": Q_SARSA,
    "Q Learning": Q_QLearning,
    "Q Learning Complete": Q_QLearningComplete,
}.items():
    print(f"{name} simulation")
    simulate(simulator, EpsilonGreedy(Q, simulator.n_actions, 0))
