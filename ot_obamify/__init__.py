"""OT-Obamify: 3D optimal transport with pixel swaps."""

__version__ = "0.1.0"

from .core import ot_permutation_3d, execute_plan_by_swaps, line_cells
from .coarse_to_fine import (
    c2f_permutation,
    permutation_cost,
    particles_of,
    complete_permutation,
    assign_particles,
    build_pyramid,
)
from .data import load_mnist_test
from .pipeline import run_ot_swap
from .io import save_frames
from .regularized import (
    fgw_permutation,
    fgw_mapping,
    laplace_permutation,
    laplace_mapping,
)
from .evaluation import (
    coherence_metrics,
    particle_colours,
    track_image,
    compare_methods,
)

__all__ = [
    "ot_permutation_3d",
    "execute_plan_by_swaps",
    "line_cells",
    "c2f_permutation",
    "permutation_cost",
    "particles_of",
    "complete_permutation",
    "assign_particles",
    "build_pyramid",
    "load_mnist_test",
    "run_ot_swap",
    "save_frames",
    "fgw_permutation",
    "fgw_mapping",
    "laplace_permutation",
    "laplace_mapping",
    "coherence_metrics",
    "particle_colours",
    "track_image",
    "compare_methods",
]
