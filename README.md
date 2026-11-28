# c2f-ot-pixel-permutation

My version of Spu7Nix's Obamify algorithm that treats it as a 3-channel, discrete 3D optimal transport problem.

3D optimal transport between images, carried out by pixel swaps.

## Overview

This package implements 3D optimal transport between grayscale images where each pixel is treated as a particle in 3D space: `(row, col, λ·L)`, where `L` is the pixel's luminosity and `λ` is a scaling factor. The optimal transport plan is executed through a series of particle swaps, creating smooth morphing animations between images.

## Features

- **Exact 3D Optimal Transport**: Computes exact OT plans using the POT library
- **Swap-based Execution**: Carries out transport plans through intelligent pixel swaps
- **Coarse-to-Fine Planning**: Hierarchical approach for more coherent transformations
- **MNIST Integration**: Built-in support for MNIST dataset
- **Animation Generation**: Saves intermediate frames as PNGs and GIFs

## Installation

```bash
pip install -e .
```

Or install with development dependencies:

```bash
pip install -e ".[dev]"
```

## Quick Start

```python
import numpy as np
from c2f_ot_pixel_permutation import load_mnist_test, run_ot_swap

# Load MNIST data
images, labels = load_mnist_test()

# Get first digit 1 and first digit 0
src_idx = int(np.nonzero(labels == 1)[0][0])
tgt_idx = int(np.nonzero(labels == 0)[0][0])

src = images[src_idx].astype(np.float64)
tgt = images[tgt_idx].astype(np.float64)

# Run the full pipeline
result = run_ot_swap(src, tgt, L=1.0, n_inter=8, show=True)

print(f"Completed in {result['n_steps']} steps")
print(f"3D OT cost: {result['cost']:.3f}")
print(f"Mean particle travel: {result['mean_travel']:.2f} pixels")
```

## Advanced Usage

### Using Coarse-to-Fine Planning

```python
from c2f_ot_pixel_permutation import run_ot_swap, c2f_permutation

# Use coarse-to-fine planning for more coherent transformations
result = run_ot_swap(
    src, tgt,
    L=1.0,
    plan_fn=lambda s, t, ls: c2f_permutation(s, t, ls, factor=4)
)
```

### Saving Frames

```python
from c2f_ot_pixel_permutation import run_ot_swap, save_frames

result = run_ot_swap(src, tgt, L=1.0, show=False)

# Save frames to disk
n_png, n_gif = save_frames(
    result['steps'],
    result['shown'],
    output_dir="output_frames"
)
print(f"Saved {n_png} PNGs and {n_gif} frame GIF")
```

### Low-Level API

```python
from c2f_ot_pixel_permutation import ot_permutation_3d, execute_plan_by_swaps

# Compute OT plan
H, W = src.shape
lum_scale = H / 255
perm, P, M = ot_permutation_3d(src, tgt, lum_scale)

# Execute plan by swaps
frames = execute_plan_by_swaps(src, perm)
```

## Parameters

### `run_ot_swap`

- **`src, tgt`**: `(H, W)` arrays of luminosities (0 = empty space)
- **`L`**: Luminosity weight rescaling (`LUM_SCALE = L * H / 255`). Higher values make particles seek matching brightness, lower values prioritize distance.
- **`n_inter`**: Number of intermediate images to show
- **`title`**: Optional figure title
- **`show`**: Whether to display the matplotlib figure
- **`plan_fn`**: Optional custom planning function `(src, tgt, lum_scale) -> permutation`

### `c2f_permutation`

- **`factor`**: Pooling ratio for pyramid (default 4)
- **`n_levels`**: Number of pyramid levels (default: auto)
- **`return_levels`**: Return detailed level information

## How It Works

### 1. 3D Transport Plan

Each pixel with luminosity `L > 0` is a particle at position `(row, col, λ·L)`. The cost of moving a particle from position `p` to `q` includes both spatial distance and luminosity mismatch:

```
cost = ||(r_p, c_p, λ·L_p) - (r_q, c_q, λ·L_q)||²
```

### 2. Swap Execution

Particles move to their destinations through swaps:
- Each step processes particles farthest-first
- Particles swap with empty pixels or opposite-traveling particles along their path
- Deadlocks are resolved by forced swaps
- Process always terminates at the planned configuration

### 3. Coarse-to-Fine (Optional)

For more coherent transformations:
1. Build image pyramids via average pooling
2. Solve OT at coarsest level
3. Refine at each finer level with windowed constraints
4. Keeps neighboring pixels together during transport

## Package Structure

```
c2f_ot_pixel_permutation/
├── __init__.py          # Main package exports
├── core.py              # Core OT and swap execution
├── coarse_to_fine.py    # Hierarchical planning
├── data.py              # MNIST data loading
├── pipeline.py          # High-level run_ot_swap function
└── io.py                # Frame saving utilities
```

## Requirements

- Python ≥ 3.8
- numpy ≥ 1.20.0
- matplotlib ≥ 3.3.0
- POT ≥ 0.9.0
- pillow ≥ 8.0.0
- scipy ≥ 1.7.0

## License

MIT

## Credits

Based on Spu7Nix's Obamify algorithm. This implementation treats the problem as discrete 3D optimal transport with pixel swaps.
