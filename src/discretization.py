import numpy as np

# Ranges of the 6 continuous values, read from the histograms of section 4 of 01_environment.
# They cover almost every step of the random agent and the heuristic one.
LOW = np.array([-1.0, -0.2, -1.5, -1.6, -1.0, -1.0])
HIGH = np.array([1.0, 1.6, 1.5, 0.5, 1.0, 1.0])
N_BINS = 6


class Discretizer:
    """Maps an observation to a tuple of bin indices, which works as an index of the Q-table."""
    
    def __init__(self, n_bins: int = N_BINS) -> None:
        self._n_bins = n_bins
        self._edges = []
        for low, high in zip(LOW, HIGH):
            edges = np.linspace(low, high, n_bins + 1)
            # Only the inner edges: a value outside the range falls in the first or last bin
            self._edges.append(edges[1:-1])
            
    @property
    def shape(self) -> tuple[int, ...]:
        # n_bins for each continuous value and 2 for each leg flag
        return (self._n_bins,) * 6 + (2, 2)
    
    @property
    def edges(self) -> list[np.ndarray]:
        return self._edges
    
    def __call__(self, obs: np.ndarray) -> tuple[int, ...]:
        indices = []
        for i in range(6):
            indices.append(int(np.digitize(obs[i], self._edges[i])))
        indices.append(int(obs[6]))
        indices.append(int(obs[7]))
        return tuple(indices)