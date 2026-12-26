import pytest
import torch

from rl.algorithms.dqn import QLearningComplete, QLearningCompleteParams
from rl.algorithms.q_learning import QLearning, QLearningParams
from rl.algorithms.sarsa import SARSA, SARSAParams
from rl.core.environment import Environment
from rl.envs.gymnasium import GymEnvironment
from rl.networks import Q_NN
from rl.policies import EpsilonGreedy

N_ENVS = 8


class OneStepEnv(Environment):
    """Reward = action, episode ends at once. Next step is the fake autoreset one.

    The autoreset step pays a misleading reward for action 0, so an algorithm that trains on it
    learns the wrong action.
    """

    obs_dim, n_envs, n_actions = 4, N_ENVS, 2

    def reset(self):
        self.resetting = False
        return torch.ones(self.n_envs, self.obs_dim)

    def step(self, action):
        reward = 10.0 * (1 - action) if self.resetting else action.float()
        done = torch.full((self.n_envs,), float(not self.resetting))
        self.resetting = not self.resetting
        return torch.ones(self.n_envs, self.obs_dim), reward, done, torch.zeros(self.n_envs)


def params(algorithm, log_every):
    base = dict(
        alpha=0.05, gamma=0.99, epsilon=0.3, n_steps=600, batch_size=N_ENVS, log_every=log_every
    )
    if algorithm is SARSA:
        return SARSAParams(**base)
    if algorithm is QLearning:
        return QLearningParams(**base)
    return QLearningCompleteParams(
        **base, replay_buffer_size=500, replay_buffer_batch_size=32, update_frequency=20
    )


@pytest.mark.parametrize("log_every", [None, 100])
@pytest.mark.parametrize("algorithm", [SARSA, QLearning, QLearningComplete])
def test_learns_best_action(algorithm, log_every):
    torch.manual_seed(0)
    env, Q = OneStepEnv(), Q_NN()
    algorithm(env, Q, params(algorithm, log_every))
    q = Q(torch.ones(1, 4))[0]
    assert q.tolist() == pytest.approx([0.0, 1.0], abs=0.1)


def test_gym_environment_shapes_and_autoreset():
    env = GymEnvironment("CartPole-v1", n_envs=N_ENVS)
    assert (env.obs_dim, env.n_actions) == (4, 2)
    assert env.reset().shape == (N_ENVS, 4)

    push_left = torch.zeros(N_ENVS, dtype=torch.long)
    for _ in range(50):
        s, r, terminated, truncated = env.step(push_left)
        assert s.shape == (N_ENVS, 4)
        assert r.shape == terminated.shape == truncated.shape == (N_ENVS,)
        if terminated[0]:
            break
    assert terminated[0]
    # The algorithms mask the step after termination: it must be a reset that pays nothing
    _, r, terminated, _ = env.step(push_left)
    assert r[0] == 0 and not terminated[0]


def test_epsilon_zero_is_greedy():
    Q, states = Q_NN(), torch.randn(100, 4)
    assert torch.equal(EpsilonGreedy(Q, 2, 0).sample(states), Q(states).argmax(dim=1))
