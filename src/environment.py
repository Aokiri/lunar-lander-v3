import gymnasium as gym

ENV_ID = "LunarLander-v3"

def make_env(render: bool = False) -> gym.Env:
    # rgb_array returns each frame as an image array, which is needed to record GIFs
    render_mode = "rgb_array" if render else None
    return gym.make(ENV_ID, render_mode=render_mode)