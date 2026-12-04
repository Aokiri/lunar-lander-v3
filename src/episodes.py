from collections.abc import Callable

import gymnasium as gym
import numpy as np


def play_episode(env: gym.Env, choose_action: Callable[[np.ndarray], int], seed: int) -> dict:
    # Plays one episode and keeps everything that happened, step by step
    obs, _ = env.reset(seed=seed)
    observations = [obs]
    actions = []
    rewards = []
    frames = []
    if env.render_mode == "rgb_array":
        frames.append(env.render())
    while True:
        action = choose_action(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        observations.append(obs)
        actions.append(action)
        rewards.append(reward)
        if env.render_mode == "rgb_array":
            frames.append(env.render())
        if terminated or truncated:
            break
    return {
        "observations": np.array(observations),
        "actions": np.array(actions),
        "rewards": np.array(rewards),
        "frames": frames,
    }