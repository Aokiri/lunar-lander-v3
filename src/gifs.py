from pathlib import Path

import numpy as np
from PIL import Image


def save_gif(frames: list[np.ndarray], path: str, every: int = 2) -> None:
    # Half size and every second frame keep a 150-step episode around 100 KB
    images = []
    for frame in frames[::every]:
        image = Image.fromarray(frame)
        images.append(image.resize((image.width // 2, image.height // 2)))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # The environment runs at 50 frames per second, so 20 ms per step plays in real time
    images[0].save(path, save_all=True, append_images=images[1:], duration=20 * every, loop=0)