"""Input/output utilities for saving frames and GIFs."""
import os
import numpy as np
from PIL import Image


def save_frames(steps, pick, output_dir="ot_frames", prefix="frame"):
    """Save selected frames as PNG files and all steps as a GIF.

    Parameters
    ----------
    steps : list of (H, W) arrays
        All animation frames
    pick : array of int
        Indices of steps to save as individual PNGs
    output_dir : str
        Directory to save files
    prefix : str
        Prefix for PNG filenames
    """
    os.makedirs(output_dir, exist_ok=True)
    for old in os.listdir(output_dir):
        os.remove(os.path.join(output_dir, old))

    for n_, k in enumerate(pick):
        Image.fromarray(np.rint(steps[k]).astype(np.uint8)).save(
            f"{output_dir}/{prefix}_{n_:02d}_step{k:03d}.png"
        )

    gif = [Image.fromarray(np.rint(f).astype(np.uint8)).resize((224, 224), Image.NEAREST) for f in steps]
    gif = [gif[0]] * 4 + gif + [gif[-1]] * 4  # hold at both ends
    gif[0].save(f"{output_dir}/all_steps.gif", save_all=True, append_images=gif[1:], duration=120, loop=0)

    return len(pick), len(steps)
