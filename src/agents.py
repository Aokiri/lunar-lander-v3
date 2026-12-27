import numpy as np

# Starting values of the Q-learning agent
ALPHA = 0.1
GAMMA = 0.99
EPSILON_START = 1.0
EPSILON_END = 0.05


def best_action(values: np.ndarray, rng: np.random.Generator) -> int:
    # argmax always returns the first maximum, so in a state never visited (all zeros) it would
    # always choose action 0. Ties are broken at random
    best = np.flatnonzero(values == values.max())
    return int(rng.choice(best))


class RandomAgent:
    """Chooses every action with the same probability and learns nothing."""

    def __init__(self, n_actions: int, seed: int) -> None:
        self._n_actions = n_actions
        self._rng = np.random.default_rng(seed)

    def choose_action(self, state: tuple[int, ...]) -> int:
        return int(self._rng.integers(self._n_actions))

    def update(self, state: tuple[int, ...], action: int, reward: float,
               next_state: tuple[int, ...], terminated: bool) -> None:
        pass


class AccountantAgent:
    """Adds up the reward of each action in each state and repeats the action with the highest total."""

    def __init__(self, state_shape: tuple[int, ...], n_actions: int, seed: int) -> None:
        self._totals = np.zeros(state_shape + (n_actions,))
        self._rng = np.random.default_rng(seed)

    @property
    def table(self) -> np.ndarray:
        return self._totals

    def choose_action(self, state: tuple[int, ...]) -> int:
        return best_action(self._totals[state], self._rng)

    def update(self, state: tuple[int, ...], action: int, reward: float,
               next_state: tuple[int, ...], terminated: bool) -> None:
        self._totals[state][action] += reward


class QTableAgent:
    """Q-learning with an epsilon-greedy policy."""

    def __init__(self, state_shape: tuple[int, ...], n_actions: int, decay_steps: int, seed: int,
                 alpha: float = ALPHA, gamma: float = GAMMA) -> None:
        self._q = np.zeros(state_shape + (n_actions,))
        self._n_actions = n_actions
        self._alpha = alpha
        self._gamma = gamma
        self._epsilon = EPSILON_START
        # Epsilon goes down in a straight line and reaches EPSILON_END after decay_steps updates
        self._epsilon_step = (EPSILON_START - EPSILON_END) / decay_steps
        self._rng = np.random.default_rng(seed)

    @property
    def table(self) -> np.ndarray:
        return self._q

    def choose_action(self, state: tuple[int, ...]) -> int:
        if self._rng.random() < self._epsilon:
            return int(self._rng.integers(self._n_actions))
        return best_action(self._q[state], self._rng)

    def update(self, state: tuple[int, ...], action: int, reward: float,
               next_state: tuple[int, ...], terminated: bool) -> None:
        target = reward
        # After a crash or a landing there is no next state, so there is no future reward to add
        if not terminated:
            target += self._gamma * self._q[next_state].max()
        self._q[state][action] += self._alpha * (target - self._q[state][action])
        self._epsilon = max(EPSILON_END, self._epsilon - self._epsilon_step)