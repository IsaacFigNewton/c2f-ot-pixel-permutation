"""High-level pipeline function for OT swap execution."""
import time
import numpy as np
import matplotlib.pyplot as plt
from .core import ot_permutation_3d, execute_plan_by_swaps
from .coarse_to_fine import permutation_cost


def run_ot_swap(src, tgt, n_inter=8, title=None, show=True, plan_fn=None, L=1.0):
    """3D OT plan, swap execution and visualisation for two greyscale images.

    Parameters
    ----------
    src, tgt : (H, W) arrays of luminosities (0 = empty space)
    n_inter  : number of intermediate images to show (fewer if the run has fewer steps)
    title    : optional figure title
    show     : draw the figure
    plan_fn  : optional plan_fn(src, tgt, lum_scale) -> permutation, to swap in another
               plan construction (sections 7-9). Default: exact 3D OT (ot_permutation_3d).
    L        : rescales the luminosity weight, LUM_SCALE = L * H / 255 (L = 1: the full
               grey range counts the same as the image height)

    Returns a dict with the permutation, the plan, the OT cost, all steps and the
    indices of the frames that were shown.
    """
    src = np.asarray(src, dtype=np.float64)
    tgt = np.asarray(tgt, dtype=np.float64)
    H, W = src.shape
    lum_scale = L * H / 255

    # 1) 3D OT plan (a permutation)
    t0 = time.time()
    if plan_fn is None:
        perm, P, M = ot_permutation_3d(src, tgt, lum_scale)
        cost = float((P * M).sum())
    else:
        perm, P = plan_fn(src, tgt, lum_scale), None
        cost = permutation_cost(src, tgt, lum_scale, perm)
    plan_time = time.time() - t0

    # 2) carry it out by swaps
    steps = execute_plan_by_swaps(src, perm)
    K = len(steps) - 1
    planned = np.zeros(H * W)
    planned[perm] = src.ravel()
    assert np.array_equal(steps[-1].ravel(), planned), "end state differs from the plan"
    assert all(np.array_equal(np.sort(f.ravel()), np.sort(src.ravel())) for f in steps), "luminosities changed"

    # 3) choose the intermediate steps to show with logarithmic-style step sizes
    # First 4 images: step size 1, images 5-6: step size 2, beyond that: step size 4
    if K - 1 >= n_inter:
        # Build logarithmic-style progression
        pick = [0]  # Always start at 0 (source)
        current = 0
        image_count = 0

        while current < K and image_count < n_inter:
            if image_count < 4:
                # First 4 intermediate images: step size = 1
                current = min(current + 1, K)
            elif image_count < 6:
                # Images 5-6: step size = 2
                current = min(current + 2, K)
            else:
                # Beyond image 6: step size = 4
                current = min(current + 4, K)

            if current > pick[-1]:  # Avoid duplicates
                pick.append(current)
                image_count += 1

        # Ensure we always end at K
        if pick[-1] != K:
            pick[-1] = K

        pick = np.array(pick, dtype=int)
    else:
        pick = np.arange(K + 1)

    particles = np.nonzero(src.ravel() > 0)[0]
    a_rc = np.column_stack(np.unravel_index(particles, (H, W)))
    b_rc = np.column_stack(np.unravel_index(perm[particles], (H, W)))
    travel = np.sqrt(((a_rc - b_rc) ** 2).sum(1))
    end_err = np.abs(steps[-1] - tgt).mean()

    if show:
        n_panels = len(pick) + 2
        fig, ax = plt.subplots(1, n_panels, figsize=(1.9 * n_panels, 2.6))
        overlay = np.zeros((H, W, 3))
        overlay[..., 0] = src / 255
        overlay[..., 2] = tgt / 255
        ax[0].imshow(overlay)
        for k in range(len(particles)):
            ax[0].plot([a_rc[k, 1], b_rc[k, 1]], [a_rc[k, 0], b_rc[k, 0]], color="white", lw=0.4, alpha=0.6)
        ax[0].set_title("plan (red→blue)", fontsize=9)
        for a, k in zip(ax[1:-1], pick):
            a.imshow(steps[k], cmap="gray", vmin=0, vmax=255)
            a.set_title("source" if k == 0 else f"end (step {K})" if k == K else f"step {k}", fontsize=9)
        ax[-1].imshow(tgt, cmap="gray", vmin=0, vmax=255)
        ax[-1].set_title("target", fontsize=9)
        for a in ax:
            a.axis("off")
        n_shown = len(pick) - 2
        plt.suptitle((title + "  |  " if title else "") +
                     f"L = {L:g} (LUM_SCALE = {lum_scale:.3f}), {K} steps, {n_shown} intermediate shown, "
                     f"mean travel {travel.mean():.2f} px, mean |end - target| = {end_err:.1f}",
                     y=1.04, fontsize=10)
        plt.tight_layout()
        plt.show()

    return dict(perm=perm, plan=P, cost=cost, steps=steps, shown=pick, n_steps=K,
                mean_travel=float(travel.mean()), end_error=float(end_err),
                plan_time=plan_time, lum_scale=lum_scale)
