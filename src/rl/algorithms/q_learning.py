import copy
import logging
from dataclasses import dataclass

import torch
import torch.nn as nn

from rl.core.environment import Environment
from rl.policies import EpsilonGreedy


@dataclass
class QLearningParams:
    alpha: float
    gamma: float
    epsilon: float
    n_steps: int
    batch_size: int
    log_every: int | None = None


def QLearning(env: Environment, Q: nn.Module, p: QLearningParams) -> None:
    """
    QLearning algorithm with batching and next step validation mask. The procedure after termination
    is to restart the environment, thus the transition termination -> start is not valid
    and must be not used to train the Q function.
    """
    logging.getLogger("QLearning").info("Start Q Learning")

    # We want to release the Q function producing the highest mean return
    max_mean_ret = float("-inf")
    best_state = None

    # Epsilon greedy policy
    policy_behaviour = EpsilonGreedy(Q, env.n_actions, p.epsilon)
    # Target policy
    policy_target = EpsilonGreedy(Q, env.n_actions, 0)
    # Optimizer for the Q function, SGD
    opt = torch.optim.SGD(Q.parameters(), lr=p.alpha)

    # Start the environment
    s = env.reset()
    was_done = torch.zeros(p.batch_size, dtype=torch.bool)

    if p.log_every:
        # Episode return, running return of the current episode, per env
        ep_ret = torch.zeros(p.batch_size)
        finished = []  # returns of episodes finished since last log
        loss = torch.tensor(float("nan"))

    for t in range(p.n_steps):
        # take action and observe new state
        a = policy_behaviour.sample(s)
        s_next, r, terminated, truncated = env.step(a)

        # Take best action according to the target policy
        a_next = policy_target.sample(s_next)

        # semi-gradient update
        with torch.no_grad():
            q_next = Q(s_next)[torch.arange(p.batch_size), a_next]
            # If terminated, no future value: target = r
            target = r + p.gamma * (1 - terminated) * q_next

        q = Q(s)[torch.arange(p.batch_size), a]

        valid = ~was_done
        if valid.any():
            loss = 0.5 * ((target - q)[valid] ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

        s = s_next
        was_done = terminated.bool() | truncated.bool()

        if p.log_every:
            # Logging: accumulate returns, collect finished episodes
            ep_ret += r * valid  # fake autoreset step doesn't count
            finished += ep_ret[was_done].tolist()  # compute the return after termination
            ep_ret[was_done] = 0  # reset to zero returns after autoreset

            if (t + 1) % p.log_every == 0:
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
