from collections.abc import Callable, Iterable

import gymnasium as gym
import numpy as np
import pandas as pd

from src.agents import GAMMA
from src.discretization import Discretizer
from src.episodes import play_episode

# Reset seeds of the evaluation episodes, different from the seeds 0 to 4 used in training
EVAL_SEEDS = range(10_000, 10_100)
# Used once, for the final comparison: these episodes play no part in choosing the parameters
TEST_SEEDS = range(20_000, 20_100)


def greedy_policy(table: np.ndarray, discretizer: Discretizer) -> Callable[[np.ndarray], int]:
    # Always plays the best action of the table. A tie means actions never tried, and taking the
    # first one instead of a random one makes every episode repeatable
    def choose_action(obs: np.ndarray) -> int:
        return int(np.argmax(table[discretizer(obs)]))

    return choose_action


def evaluate(choose_action: Callable[[np.ndarray], int], env: gym.Env, reset_seeds: Iterable[int]) -> pd.DataFrame:
    # Plays one episode per reset seed, without learning
    episodes = []
    for reset_seed in reset_seeds:
        rewards = play_episode(env, choose_action, reset_seed)["rewards"]
        discounts = GAMMA ** np.arange(len(rewards))
        episodes.append({
            "reset_seed": reset_seed,
            "return": rewards.sum(),
            "discounted return": (discounts * rewards).sum(),
            "solved (%)": 100 * (rewards.sum() >= 200),
            "steps": len(rewards),
        })
    return pd.DataFrame(episodes)
