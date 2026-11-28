"""Evaluation metrics and visualization for comparing OT methods."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb


def _neighbour_pairs(mask):
    """4-neighbour pairs (flat indices) of True pixels."""
    H, W = mask.shape
    ids = np.arange(H * W).reshape(H, W)
    pairs = []
    for a, b in [(ids[:, :-1], ids[:, 1:]), (ids[:-1, :], ids[1:, :])]:
        m = mask.ravel()[a.ravel()] & mask.ravel()[b.ravel()]
        pairs.append(np.column_stack([a.ravel()[m], b.ravel()[m]]))
    return np.concatenate(pairs)


def coherence_metrics(src, perm):
    """How well neighbouring pixels stay together under a permutation.

    disp_jump    : mean |displacement(p) - displacement(p')| over neighbouring source particles
                   (0 = locally rigid motion)
    origin_spread: mean source distance between pixels that end up as neighbours
                   (1 = neighbours in the result came from neighbouring pixels; large =
                   the shape is assembled from far-apart pieces)
    """
    H, W = src.shape
    N = H * W
    rc = np.column_stack(np.unravel_index(np.arange(N), (H, W))).astype(float)
    ink = src.ravel() > 0
    disp = rc[perm] - rc
    sp = _neighbour_pairs(src > 0)
    disp_jump = np.linalg.norm(disp[sp[:, 0]] - disp[sp[:, 1]], axis=1).mean()
    inv = np.empty(N, dtype=int)
    inv[perm] = np.arange(N)
    end_ink = np.zeros(N, dtype=bool)
    end_ink[perm[ink]] = True
    ep = _neighbour_pairs(end_ink.reshape(H, W))
    origin_spread = np.linalg.norm(rc[inv[ep[:, 0]]] - rc[inv[ep[:, 1]]], axis=1).mean()
    return float(disp_jump), float(origin_spread)


def particle_colours(src):
    """RGB colour per pixel: hue = angle around the ink centroid, brightness = luminosity."""
    H, W = src.shape
    rr, cc = np.mgrid[0:H, 0:W].astype(float)
    w = src / src.sum()
    r0, c0 = (w * rr).sum(), (w * cc).sum()
    hue = (np.arctan2(rr - r0, cc - c0) / (2 * np.pi)) % 1.0
    rad = np.hypot(rr - r0, cc - c0)
    sat = 0.35 + 0.65 * np.clip(rad / max(rad[src > 0].max(), 1), 0, 1)
    rgb = hsv_to_rgb(np.dstack([hue, sat, np.clip(src / 255.0, 0, 1)]))
    rgb[src <= 0] = 0
    return rgb


def track_image(src, perm, colours):
    """Image of the end state where each particle keeps its source colour."""
    H, W = src.shape
    out = np.zeros((H * W, 3))
    out[perm] = colours.reshape(-1, 3)
    return out.reshape(H, W, 3)


def compare_methods(src, tgt, results_dict, show_tracking=True):
    """Compare multiple OT methods with metrics and visualizations.

    Parameters
    ----------
    src, tgt : (H, W) arrays
        Source and target images
    results_dict : dict
        Dictionary mapping method names to result dicts from run_ot_swap
    show_tracking : bool
        If True, show color-tracking visualization

    Returns
    -------
    metrics_df : dict
        Dictionary of metrics for each method
    """
    w = max(16, max(len(n) for n in results_dict))
    print(
        f"{'method':{w}s} {'3D OT cost':>11s} {'disp jump':>10s} {'origin spread':>14s} "
        f"{'|end-target|':>13s} {'swap steps':>11s} {'plan time':>10s}"
    )

    metrics = {}
    for name, r in results_dict.items():
        dj, osp = coherence_metrics(src, r["perm"])
        r["disp_jump"] = dj
        r["origin_spread"] = osp
        metrics[name] = {
            "cost": r["cost"],
            "disp_jump": dj,
            "origin_spread": osp,
            "end_error": r["end_error"],
            "n_steps": r["n_steps"],
            "plan_time": r["plan_time"],
        }
        print(
            f"{name:{w}s} {r['cost']:>11.3f} {dj:>10.2f} {osp:>14.2f} "
            f"{r['end_error']:>13.1f} {r['n_steps']:>11d} {r['plan_time']:>9.1f}s"
        )

    if show_tracking:
        colours = particle_colours(src)
        fig, ax = plt.subplots(1, len(results_dict) + 2, figsize=(3 * (len(results_dict) + 2), 3.4))
        ax[0].imshow(colours)
        ax[0].set_title("source, coloured by angle")
        for a, (name, r) in zip(ax[1:], results_dict.items()):
            a.imshow(track_image(src, r["perm"], colours))
            a.set_title(f"{name}\norigin spread {r['origin_spread']:.2f}", fontsize=10)
        ax[-1].imshow(tgt, cmap="gray", vmin=0, vmax=255)
        ax[-1].set_title("target")
        for a in ax:
            a.axis("off")
        plt.suptitle("Where each source pixel ended up", y=1.02)
        plt.tight_layout()
        plt.show()

    return metrics
