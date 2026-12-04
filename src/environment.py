import gymnasium as gym

ENV_ID = "LunarLander-v3"
# Names of the 8 observation values, in the order the environment returns them
OBS_NAMES = ["x", "y", "vx", "vy", "angle", "angular_velocity", "left_leg", "right_leg"]
ACTION_NAMES = ["nothing", "left engine", "main engine", "right engine"]


def make_env(render: bool = False) -> gym.Env:
    # rgb_array returns each frame as an image array, which is needed to record GIFs
    render_mode = "rgb_array" if render else None
    # Could've used gym.make(...).env, but that drops the TimeLimit wrapper (1000 steps),
    # and an agent that hovers without landing would play a single endless episode.
    return gym.make(ENV_ID, render_mode=render_mode)