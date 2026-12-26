import copy
import logging
from dataclasses import dataclass

import torch
import torch.nn as nn

from rl.core.environment import Environment
from rl.policies import EpsilonGreedy
from rl.tools import ReplayBuffer


@dataclass
class QLearningCompleteParams:
    alpha: float
    gamma: float
    epsilon: float
    n_steps: int
    batch_size: int
    replay_buffer_size: int
    replay_buffer_batch_size: int
    update_frequency: int
    log_every: int | None = None


def QLearningComplete(env: Environment, Q: nn.Module, p: QLearningCompleteParams) -> None:
    """
    Q-learning with replay buffer and target network (DQN). After termination the environment
    restarts, thus the transition termination -> start is not valid and is never stored.
    """
    logging.getLogger("QLearning").info("Start Q Learning")

    # We want to release the Q function producing the highest mean return
    max_mean_ret = float("-inf")
    best_state = None

    # Target network: frozen copy of Q, synced every update_frequency steps
    Q_target = copy.deepcopy(Q)
    # Epsilon greedy policy
    policy_behaviour = EpsilonGreedy(Q, env.n_actions, p.epsilon)
    # Target policy, greedy on the target network
    policy_target = EpsilonGreedy(Q_target, env.n_actions, 0)
    # Optimizer for the Q function, SGD
    opt = torch.optim.SGD(Q.parameters(), lr=p.alpha)
    # Replay Buffer
    replay_buffer = ReplayBuffer(p.replay_buffer_size)

    # Start the environment
    s = env.reset()
    was_done = torch.zeros(p.batch_size, dtype=torch.bool)

    # Episode return, running return of the current episode, per env
    ep_ret = torch.zeros(p.batch_size)
    loss = torch.tensor(float("nan"))
    finished = []  # returns of episodes finished since last log

    for t in range(p.n_steps):
        # take action and observe new state
        a = policy_behaviour.sample(s)
        s_next, r, terminated, truncated = env.step(a)

        # Populate the Replay Buffer, one row per env: [s | a | r | s_next | terminated]
        valid = ~was_done  # skip the fake autoreset transitions
        batch = torch.cat([s, a[:, None], r[:, None], s_next, terminated[:, None]], dim=1)
        for transition in batch[valid]:
            replay_buffer.push(transition)

        # Train once the buffer has enough transitions
        if len(replay_buffer) >= p.replay_buffer_batch_size:
            # Sample transitions to compute uncorrelated expected TD error
            transitions = replay_buffer.sample(p.replay_buffer_batch_size)
            b_s, b_a, b_r, b_s_next, b_term = transitions.split(
                [env.obs_dim, 1, 1, env.obs_dim, 1], dim=1
            )
            b_a = b_a.squeeze(1).long()  # back to integer, it is used as an index
            b_r, b_term = b_r.squeeze(1), b_term.squeeze(1)
            idx = torch.arange(p.replay_buffer_batch_size)

            # semi-gradient update
            with torch.no_grad():
                # Take best action according to the target policy
                b_a_next = policy_target.sample(b_s_next)
                q_next = Q_target(b_s_next)[idx, b_a_next]
                # If terminated, no future value: target = r
                target = b_r + p.gamma * (1 - b_term) * q_next

            q = Q(b_s)[idx, b_a]
            loss = 0.5 * ((target - q) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

        # Sync the target network
        if (t + 1) % p.update_frequency == 0:
            Q_target.load_state_dict(Q.state_dict())

        s = s_next
        was_done = terminated.bool() | truncated.bool()

        # Cumulative return
        ep_ret += r * valid  # fake autoreset step doesn't count
        finished += ep_ret[was_done].tolist()  # compute the return after termination
        ep_ret[was_done] = 0  # reset to zero returns after autoreset

        if p.log_every and (t + 1) % p.log_every == 0:
            mean_ret = sum(finished) / len(finished) if finished else float("nan")
            logging.getLogger("QLearning").info(
                "step %7d | episodes %4d | mean return %7.1f | loss %.4f",
                t + 1,
                len(finished),
                mean_ret,
                loss.item(),
            )
            finished = []
            if mean_ret >= max_mean_ret:
                max_mean_ret = mean_ret
                # save the weights of the Q function
                best_state = copy.deepcopy(Q.state_dict())

    if best_state is not None:
        Q.load_state_dict(best_state)
