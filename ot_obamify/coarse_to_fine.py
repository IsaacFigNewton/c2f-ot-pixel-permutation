"""Coarse-to-fine OT plan construction."""
import numpy as np
import ot
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching


def particles_of(img, lum_scale):
    """Flat indices, (row, col) positions and luminosity coordinates of non-zero pixels."""
    H, W = img.shape
    idx = np.nonzero(img.ravel() > 0)[0]
    rc = np.column_stack(np.unravel_index(idx, (H, W))).astype(np.float64)
    return idx, rc, lum_scale * img.ravel()[idx].astype(np.float64)


def complete_permutation(N, particle_idx, dest):
    """Full permutation of N pixels: particles go to `dest`, empty pixels fill the rest."""
    perm = -np.ones(N, dtype=int)
    perm[particle_idx] = dest
    free_src = np.setdiff1d(np.arange(N), particle_idx)
    free_dst = np.setdiff1d(np.arange(N), dest)
    perm[free_src] = free_dst
    return perm


def assign_particles(pos, z, tgt_z, windows=None, dense_limit=2e7):
    """Send each particle to its own target pixel, at minimum total 3D cost.

    pos     : (n, 2) particle positions (row, col), in grid units (may be fractional)
    z       : (n,)   particle luminosity coordinate (lum_scale * L)
    tgt_z   : (H, W) target luminosity coordinate (lum_scale * L_target)
    windows : None (any pixel allowed) or (n, 4) int boxes [r0, r1, c0, c1], inclusive,
              restricting where each particle may go

    This is the same objective as `ot_permutation_3d`, solved only over the particles:
        sum_i ||(pos_i, z_i) - (x_q, z_q)||^2  +  sum_{q not covered} z_q^2
      = const + sum_i [ ||(pos_i, z_i) - (x_q, z_q)||^2 - z_q^2 ]
    so empty space is never modelled explicitly. It is solved with ot.emd: particle
    rows have mass 1, candidate pixels have capacity 1, and one dummy "empty space" row
    absorbs the leftover capacity at cost 0. Integer masses give an integral (0/1)
    plan. For very large problems it falls back to scipy's sparse assignment solver.
    Returns dest (n,), distinct flat pixel indices.
    """
    H, W = tgt_z.shape
    n = len(pos)
    zq_all = tgt_z.ravel().astype(np.float64)
    if n == 0:
        return np.zeros(0, dtype=int)

    if windows is None:
        I = np.repeat(np.arange(n), H * W)
        Q = np.tile(np.arange(H * W), n)
    else:
        I_list, Q_list = [], []
        for i, (r0, r1, c0, c1) in enumerate(windows):
            rr, cc = np.mgrid[r0:r1 + 1, c0:c1 + 1]
            q = (rr * W + cc).ravel()
            I_list.append(np.full(q.size, i)); Q_list.append(q)
        I, Q = np.concatenate(I_list), np.concatenate(Q_list)

    rq, cq = Q // W, Q % W
    zq = zq_all[Q]
    cost = (pos[I, 0] - rq) ** 2 + (pos[I, 1] - cq) ** 2 + (z[I] - zq) ** 2 - zq ** 2

    cols = np.unique(Q)
    m = len(cols)
    assert m >= n, "not enough candidate pixels"
    if n * m <= dense_limit:
        cpos = np.searchsorted(cols, Q)
        big = (np.abs(cost).max() + 1.0) * (2 * n + 2)            # never worth using
        Mx = np.full((n + 1, m), big)
        Mx[I, cpos] = cost
        Mx[n, :] = 0.0                                              # dummy empty-space row
        a = np.r_[np.ones(n), m - n].astype(np.float64)
        b = np.ones(m)
        if m == n:
            Mx, a = Mx[:n], a[:n]
        G = ot.emd(a, b, Mx, numItermax=10_000_000)
        j = G[:n].argmax(axis=1)
        assert np.allclose(G[np.arange(n), j], 1.0), "plan is not 0/1"
        assert np.all(Mx[np.arange(n), j] < big), "plan used a forbidden pixel"
        dest = cols[j]
    else:                                                           # large: sparse LAP
        w = cost - cost.min() + 1.0                                 # shift keeps argmin, makes weights > 0
        A = csr_matrix((w, (I, Q)), shape=(n, H * W))
        _, dest = min_weight_full_bipartite_matching(A)
    assert len(np.unique(dest)) == n
    return dest


def _axis_factors(shape, factor):
    return tuple(factor if s > 1 else 1 for s in shape)


def downsample(img, f):
    """Average-pool by (fr, fc)."""
    fr, fc = f
    H, W = img.shape
    return img.reshape(H // fr, fr, W // fc, fc).mean(axis=(1, 3))


def build_pyramid(img, factor=4, n_levels=None):
    """[finest, ..., coarsest] by repeated factor:1 average pooling per axis.

    Stops when an axis is no longer divisible by the factor, or would drop below 2
    cells, or after n_levels levels. 256x256 with factor 4 gives 256, 64, 16, 4.
    """
    levels = [np.asarray(img, dtype=np.float64)]
    f = _axis_factors(levels[0].shape, factor)
    while n_levels is None or len(levels) < n_levels:
        cur = levels[-1]
        ok = all(fa == 1 or (s % fa == 0 and s // fa >= 2) for s, fa in zip(cur.shape, f))
        if not ok:
            break
        levels.append(downsample(cur, f))
    return levels, f


def c2f_permutation(src, tgt, lum_scale, factor=4, n_levels=None, return_levels=False):
    """Coarse-to-fine 3D OT plan as a pixel permutation.

    1. Build average-pooled pyramids of source and target (factor:1 per axis).
    2. Coarsest level: exact 3D OT assignment of coarse particles (any coarse cell allowed).
    3. Each finer level: a fine particle whose parent coarse cell was sent to coarse
       cell D may only go to fine cells inside D's block, widened by half a coarse cell
       on every side (factor/2 fine cells; with factor 4 that is an 8x8 window).
       Windows of different parents overlap, so the sub-plans of all coarse cells are
       solved together, as one OT with the window restriction, which guarantees no
       fine pixel is claimed twice. A solution always exists, because each coarse
       particle's children fit into its own destination block.
    Positions are measured in each level's own cell units, and the luminosity weight is
    scaled to match (lum_scale / total downsampling factor), so costs have the same
    shape at every level.
    """
    src_lv, f = build_pyramid(src, factor, n_levels)
    tgt_lv, _ = build_pyramid(tgt, factor, len(src_lv))
    n_lv = len(src_lv)
    fr, fc = f
    hr, hc = fr // 2, fc // 2                       # half a coarse cell, in fine cells
    info = []

    dest_map = None                                 # coarse destination per coarse cell (flat), -1 = empty
    for lev in range(n_lv - 1, -1, -1):              # coarsest -> finest
        s, t = src_lv[lev], tgt_lv[lev]
        H, W = s.shape
        ls = lum_scale / (fr ** lev if fr > 1 else fc ** lev)
        idx, rc, z = particles_of(s, ls)
        if dest_map is None:
            windows = None
        else:
            Wc = W // fc
            pr, pc = rc[:, 0].astype(int) // fr, rc[:, 1].astype(int) // fc
            D = dest_map[pr * Wc + pc]
            assert np.all(D >= 0), "a fine particle has an empty parent"
            Dr, Dc = D // Wc, D % Wc
            windows = np.column_stack([
                np.clip(Dr * fr - hr, 0, H - 1), np.clip(Dr * fr + fr - 1 + hr, 0, H - 1),
                np.clip(Dc * fc - hc, 0, W - 1), np.clip(Dc * fc + fc - 1 + hc, 0, W - 1)])
        dest = assign_particles(rc, z, ls * t, windows=windows)
        if windows is not None:
            dr, dc = dest // W, dest % W
            assert np.all((dr >= windows[:, 0]) & (dr <= windows[:, 1]) &
                          (dc >= windows[:, 2]) & (dc <= windows[:, 3]))
        dest_map = -np.ones(H * W, dtype=int)
        dest_map[idx] = dest
        info.append(dict(shape=(H, W), src=s, tgt=t, particles=idx, dest=dest, windows=windows))

    perm = complete_permutation(src.size, idx, dest)
    return (perm, info) if return_levels else perm


def permutation_cost(src, tgt, lum_scale, perm):
    """3D OT objective of a permutation, same units as (P * M).sum() from ot_permutation_3d."""
    H, W = src.shape
    N = H * W
    zt = lum_scale * np.asarray(tgt, dtype=np.float64).ravel()
    idx, rc, z = particles_of(src, lum_scale)
    q = perm[idx]
    c = ((rc[:, 0] - q // W) ** 2 + (rc[:, 1] - q % W) ** 2 + (z - zt[q]) ** 2).sum()
    uncovered = np.ones(N, dtype=bool); uncovered[q] = False
    return float((c + (zt[uncovered] ** 2).sum()) / N)
