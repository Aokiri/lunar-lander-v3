import copy
from collections.abc import Callable

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from torch import nn

# One CPU thread: the network is small, and the results do not depend on the number of cores
torch.set_num_threads(1)

GAMMA = 0.99
LEARNING_RATE = 5e-4
BATCH_SIZE = 64
REPLAY_SIZE = 100_000
# The first steps only fill the replay buffer with random actions
WARMUP_STEPS = 5_000
# One optimizer update every 4 steps of the environment
UPDATE_EVERY = 4
# The target network copies the online network every 250 updates
SYNC_EVERY = 250


def make_model() -> nn.Sequential:
    # 8 observation values in, one Q-value per action out
    return nn.Sequential(nn.Linear(8, 64), nn.ELU(), nn.Linear(64, 64), nn.ELU(), nn.Linear(64, 4))


class ReplayBuffer:
    """Keeps the last REPLAY_SIZE transitions and returns random batches of them."""

    def __init__(self, seed: int) -> None:
        self._states = np.zeros((REPLAY_SIZE, 8), dtype=np.float32)
        self._actions = np.zeros(REPLAY_SIZE, dtype=np.int64)
        self._rewards = np.zeros(REPLAY_SIZE, dtype=np.float32)
        self._next_states = np.zeros((REPLAY_SIZE, 8), dtype=np.float32)
        self._terminated = np.zeros(REPLAY_SIZE, dtype=bool)
        self._n_added = 0
        self._rng = np.random.default_rng(seed)

    def add(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, terminated: bool) -> None:
        # When the buffer is full, the index goes back to 0 and replaces the oldest transition
        i = self._n_added % REPLAY_SIZE
        self._states[i] = state
        self._actions[i] = action
        self._rewards[i] = reward
        self._next_states[i] = next_state
        self._terminated[i] = terminated
        self._n_added += 1

    def sample(self) -> tuple[torch.Tensor, ...]:
        n_stored = min(self._n_added, REPLAY_SIZE)
        i = self._rng.integers(n_stored, size=BATCH_SIZE)
        return (
            torch.as_tensor(self._states[i]),
            torch.as_tensor(self._actions[i]),
            torch.as_tensor(self._rewards[i]),
            torch.as_tensor(self._next_states[i]),
            torch.as_tensor(self._terminated[i]),
        )


def dqn_next(online: nn.Module, target: nn.Module, next_states: torch.Tensor) -> torch.Tensor:
    # The target network chooses the best action and also gives its value
    return target(next_states).max(dim=1).values


def double_next(online: nn.Module, target: nn.Module, next_states: torch.Tensor) -> torch.Tensor:
    # The online network chooses the action and the target network gives its value
    best_actions = online(next_states).argmax(dim=1, keepdim=True)
    return target(next_states).gather(1, best_actions).squeeze(1)


NEXT_VALUE = {"dqn": dqn_next, "double_dqn": double_next}


def network_policy(model: nn.Module) -> Callable[[np.ndarray], int]:
    # Always plays the action with the highest Q-value
    def choose_action(obs: np.ndarray) -> int:
        with torch.no_grad():
            return int(model(torch.as_tensor(obs)).argmax())

    return choose_action


def training_step(method: str, online: nn.Module, target: nn.Module, replay: ReplayBuffer,
                  optimizer: torch.optim.Optimizer) -> None:
    states, actions, rewards, next_states, terminated = replay.sample()
    # The targets are fixed numbers for this update, so they need no gradient
    with torch.no_grad():
        next_values = NEXT_VALUE[method](online, target, next_states)
        # ~terminated is 0 after a crash or a landing, where there is no future reward
        targets = rewards + GAMMA * next_values * ~terminated
    # Only the Q-value of the action that was played is corrected
    predictions = online(states).gather(1, actions.unsqueeze(1)).squeeze(1)
    loss = nn.functional.mse_loss(predictions, targets)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def train_dqn(method: str, env: gym.Env, n_steps: int, seed: int,
              sync_every: int = SYNC_EVERY) -> tuple[nn.Module, pd.DataFrame]:
    # Same loop as train() for the tables, with a replay buffer and two networks
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    online = make_model()
    target = copy.deepcopy(online)
    optimizer = torch.optim.Adam(online.parameters(), lr=LEARNING_RATE)
    replay = ReplayBuffer(seed)
    policy = network_policy(online)

    episodes = []
    episode_return = 0.0
    n_updates = 0
    obs, _ = env.reset(seed=seed)
    for step in range(1, n_steps + 1):
        # Same schedule as the Q-table: from 1 to 0.05 during the first 80% of the training
        epsilon = max(0.05, 1 - 0.95 * step / (0.8 * n_steps))
        if step <= WARMUP_STEPS or rng.random() < epsilon:
            action = int(rng.integers(4))
        else:
            action = policy(obs)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        replay.add(obs, action, reward, next_obs, terminated)
        obs = next_obs
        episode_return += reward

        if step > WARMUP_STEPS and step % UPDATE_EVERY == 0:
            training_step(method, online, target, replay, optimizer)
            n_updates += 1
            if n_updates % sync_every == 0:
                target.load_state_dict(online.state_dict())

        if terminated or truncated:
            episodes.append({"step": step, "return": episode_return})
            episode_return = 0.0
            obs, _ = env.reset()
    return online, pd.DataFrame(episodes)
