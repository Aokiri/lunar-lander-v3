import gymnasium as gym
import pandas as pd

from src.agents import AccountantAgent, QTableAgent, RandomAgent
from src.discretization import Discretizer

N_STEPS = 500_000
# Epsilon reaches its minimum after 80% of the training, so the last part is almost greedy
DECAY_STEPS = 400_000
TRAIN_SEEDS = range(5)

Agent = RandomAgent | AccountantAgent | QTableAgent


def train(agent: Agent, env: gym.Env, discretizer: Discretizer, n_steps: int, seed: int) -> pd.DataFrame:
    # Trains for a fixed number of steps and keeps the return of every finished episode
    episodes = []
    episode_return = 0.0
    # Only the first reset gets the seed: the environment draws the next episodes from it
    obs, _ = env.reset(seed=seed)
    state = discretizer(obs)
    for step in range(1, n_steps + 1):
        action = agent.choose_action(state)
        obs, reward, terminated, truncated, _ = env.step(action)
        next_state = discretizer(obs)
        agent.update(state, action, reward, next_state, terminated)
        state = next_state
        episode_return += reward
        if terminated or truncated:
            episodes.append({"step": step, "return": episode_return})
            episode_return = 0.0
            obs, _ = env.reset()
            state = discretizer(obs)
    return pd.DataFrame(episodes)
