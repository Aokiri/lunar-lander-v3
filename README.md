# LunarLander-v3 with Reinforcement Learning

I train agents to land a spaceship in the `LunarLander-v3` environment of Gymnasium, from one that acts at random to a Deep Q-Network. The table-based agent learns to fall better, and the neural network learns to land.

| Random agent | Q-table agent | DQN agent |
|---|---|---|
| ![Random agent crashing](gifs/01_environment/random_episode.gif) | ![Q-table agent missing the landing](gifs/04_dqn/q_table.gif) | ![DQN agent landing on the pad](gifs/04_dqn/dqn.gif) |

## Results

Mean of 5 training seeds on the same 100 test episodes. The three agents trained for 2,000,000 steps, and an episode counts as solved with 200 points or more.

| Agent | Return | Solved episodes |
|---|---|---|
| Q-table | -22.3 | 9.0% |
| DQN | 225.1 | 83.0% |
| Double DQN | 225.7 | 78.2% |

## Notebooks

They are meant to be read in order. The `html/` folder has a version of each one that opens in the browser without installing anything.

| Notebook | Content | Task |
|---|---|---|
| `01_environment.ipynb` | Observations, actions and reward of the environment | 1 |
| `02_simple_agents.ipynb` | Random, accounting and Q-table agents | 2 |
| `03_q_learning_tuning.ipynb` | Number of bins, learning rate, discount and training length of the Q-table agent | 3 |
| `04_dqn.ipynb` | DQN and Double DQN compared with the Q-table | 4 |

## How to run it

I used Python 3.13 on Windows.

```
pip install -r requirements.txt
```

Open the notebooks from the root of the repository, so that they find `src/` and `results/`. They load the saved results by default. To train everything again, set `RETRAIN = True` in the setup cell of each notebook:

| Notebook | Saved in | Time to train again |
|---|---|---|
| `02_simple_agents.ipynb` | `results/02_simple_agents/` | about 7 minutes |
| `03_q_learning_tuning.ipynb` | `results/03_q_learning_tuning/` | more than an hour |
| `04_dqn.ipynb` | `results/04_dqn/` | about 3 hours |

All the training runs on the CPU, also the networks, with fixed seeds.

## Code in `src/`

- `environment.py`: creates the environment and names its observations and actions.
- `episodes.py`: plays one episode and keeps everything that happens in it.
- `discretization.py`: turns an observation into a state of the Q-table.
- `agents.py`: the random, accounting and Q-table agents.
- `training.py`: trains those agents for a fixed number of steps.
- `dqn.py`: the network, the replay buffer and the training of DQN and Double DQN.
- `evaluation.py`: plays the evaluation and test episodes without exploration.
- `gifs.py` and `style.py`: save the GIFs and define the color of each agent.
