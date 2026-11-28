"""Coarse-to-fine OT plan construction.

`c2f_permutation` builds a pixel permutation level by level, from a coarse pyramid
level down to the full image. Two optional extensions handle the failure modes of the
plain version:

* mass_aware=True: coarse blocks carry their real ink (particle) count, and each
  destination block offers separate capacity for ink pixels and for black pixels. A
  block's particles can then be split across several destination blocks, instead of
  the whole block being matched one-to-one with a single coarse cell whatever ink
  either holds.
* alpha > 0: every coarse level is solved as a fused Gromov-Wasserstein (FGW) problem,
  so blocks that are close together in the source stay close together in the result.
  Without this, the coarse plan is plain OT and tears the shape apart between blocks.
"""
import warnings

import numpy as np
import ot
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching


class InfeasibleAssignment(ValueError):
    """The allowed destinations cannot absorb all particles."""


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


def assign_particles(pos, z, tgt_z, windows=None, dense_limit=2e7, candidates=None):
    """Send each particle to its own target pixel, at minimum total 3D cost.

    pos        : (n, 2) particle positions (row, col), in grid units (may be fractional)
    z          : (n,)   particle luminosity coordinate (lum_scale * L)
    tgt_z      : (H, W) target luminosity coordinate (lum_scale * L_target)
    windows    : None (any pixel allowed) or (n, 4) int boxes [r0, r1, c0, c1], inclusive,
                 restricting where each particle may go
    candidates : alternative to `windows`: a list of n int arrays, the flat pixel indices
                 each particle may go to

    This is the same objective as `ot_permutation_3d`, solved only over the particles:
        sum_i ||(pos_i, z_i) - (x_q, z_q)||^2  +  sum_{q not covered} z_q^2
      = const + sum_i [ ||(pos_i, z_i) - (x_q, z_q)||^2 - z_q^2 ]
    so empty space is never modelled explicitly. It is solved with ot.emd: particle
    rows have mass 1, candidate pixels have capacity 1, and one dummy "empty space" row
    absorbs the leftover capacity at cost 0. Integer masses give an integral (0/1)
    plan. For very large problems it falls back to scipy's sparse assignment solver.
    Raises InfeasibleAssignment if the allowed pixels cannot take every particle.
    Returns dest (n,), distinct flat pixel indices.
    """
    H, W = tgt_z.shape
    n = len(pos)
    zq_all = tgt_z.ravel().astype(np.float64)
    if n == 0:
        return np.zeros(0, dtype=int)

    if candidates is not None:
        I = np.concatenate([np.full(len(c), i) for i, c in enumerate(candidates)])
        Q = np.concatenate([np.asarray(c, dtype=int) for c in candidates])
    elif windows is None:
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
    if m < n:
        raise InfeasibleAssignment("not enough candidate pixels")
    # Shift to non-negative costs. Every particle row has fixed mass, so this only adds a
    # constant to the objective; it is needed because ot.emd reports an all-negative
    # cost matrix as infeasible (and returns a zero plan).
    cost = cost - cost.min()
    if n * m <= dense_limit:
        cpos = np.searchsorted(cols, Q)
        big = (cost.max() + 1.0) * (2 * n + 2)                     # never worth using
        Mx = np.full((n + 1, m), big)
        Mx[I, cpos] = cost
        Mx[n, :] = 0.0                                              # dummy empty-space row
        a = np.r_[np.ones(n), m - n].astype(np.float64)
        b = np.ones(m)
        if m == n:
            Mx, a = Mx[:n], a[:n]
        G = ot.emd(a, b, Mx, numItermax=10_000_000)
        j = G[:n].argmax(axis=1)
        if not np.all(Mx[np.arange(n), j] < big):
            raise InfeasibleAssignment("plan needs a forbidden pixel")
        assert np.allclose(G[np.arange(n), j], 1.0), "plan is not 0/1"
        dest = cols[j]
    else:                                                           # large: sparse LAP
        w = cost + 1.0                                              # weights must be > 0
        A = csr_matrix((w, (I, Q)), shape=(n, H * W))
        try:
            _, dest = min_weight_full_bipartite_matching(A)
        except ValueError as e:
            raise InfeasibleAssignment(str(e)) from e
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


# ------------------------------------------------------------------ level descriptions

def _pool_sum(a, b):
    br, bc = b
    H, W = a.shape
    return a.reshape(H // br, br, W // bc, bc).sum(axis=(1, 3))


def _level_sources(src, lum_scale, b, mass_aware):
    """Source "particles" of one level, in full-resolution units.

    mass_aware : one per block with ink; mass = number of ink pixels, position = ink
                 centroid, z = mean luminosity coordinate of its ink pixels.
    otherwise  : one per block with ink; mass 1, position = block centre,
                 z = lum_scale * mean luminosity over the whole block (the original rule).
    Returns block flat indices, mass, positions (k, 2), z.
    """
    H, W = src.shape
    rr, cc = np.mgrid[0:H, 0:W].astype(np.float64)
    ink = (src > 0).astype(np.float64)
    area = b[0] * b[1]
    if mass_aware:
        cnt = _pool_sum(ink, b).ravel()
        sel = np.nonzero(cnt > 0)[0]
        pos = np.column_stack([_pool_sum(rr * ink, b).ravel()[sel], _pool_sum(cc * ink, b).ravel()[sel]]) / cnt[sel, None]
        z = _pool_sum(lum_scale * src * ink, b).ravel()[sel] / cnt[sel]
        mass = cnt[sel]
    else:
        avg = _pool_sum(src.astype(np.float64), b).ravel() / area
        sel = np.nonzero(avg > 0)[0]
        pos = np.column_stack([_pool_sum(rr, b).ravel()[sel], _pool_sum(cc, b).ravel()[sel]]) / area
        z = lum_scale * avg[sel]
        mass = np.ones(len(sel))
    return sel, mass, pos, z


def _level_nodes(tgt, lum_scale, b, mass_aware):
    """Target "nodes" (destinations with a capacity) of one level, in full-resolution units.

    mass_aware : up to two nodes per block: its ink pixels (capacity = count, position =
                 their centroid, z = their mean luminosity coordinate) and its black pixels
                 (capacity = count, position = their centroid, z = 0).
    otherwise  : one node per block, capacity 1, position = block centre,
                 z = lum_scale * mean luminosity over the block.
    Returns node block flat indices, capacity, positions (m, 2), z.
    """
    H, W = tgt.shape
    rr, cc = np.mgrid[0:H, 0:W].astype(np.float64)
    area = b[0] * b[1]
    if not mass_aware:
        nb = (H // b[0]) * (W // b[1])
        pos = np.column_stack([_pool_sum(rr, b).ravel(), _pool_sum(cc, b).ravel()]) / area
        z = lum_scale * _pool_sum(tgt.astype(np.float64), b).ravel() / area
        return np.arange(nb), np.ones(nb), pos, z
    blocks, caps, poss, zs = [], [], [], []
    ink = (tgt > 0).astype(np.float64)
    for mask, is_ink in [(ink, True), (1.0 - ink, False)]:
        cnt = _pool_sum(mask, b).ravel()
        sel = np.nonzero(cnt > 0)[0]
        p = np.column_stack([_pool_sum(rr * mask, b).ravel()[sel], _pool_sum(cc * mask, b).ravel()[sel]]) / cnt[sel, None]
        z = (_pool_sum(lum_scale * tgt * mask, b).ravel()[sel] / cnt[sel]) if is_ink else np.zeros(len(sel))
        blocks.append(sel); caps.append(cnt[sel]); poss.append(p); zs.append(z)
    return np.concatenate(blocks), np.concatenate(caps), np.vstack(poss), np.concatenate(zs)


# ------------------------------------------------------------------ one coarse level

def _capacity_emd(mass, cap, Mx):
    """min <Mx, G> s.t. rows sum to `mass`, columns sum to at most `cap` (dummy slack row)."""
    slack = cap.sum() - mass.sum()
    if slack < -1e-9:
        raise InfeasibleAssignment("allowed capacity is smaller than the mass")
    if slack > 1e-12:
        a = np.r_[mass, slack]
        Mz = np.vstack([Mx, np.zeros((1, Mx.shape[1]))])
    else:
        a, Mz = mass, Mx
    G, log = ot.emd(a, cap, Mz, numItermax=10_000_000, log=True)
    if log["warning"] is not None:
        raise RuntimeError(f"ot.emd failed: {log['warning']}")
    return G[:len(mass)]


def _solve_level(mass, cs, zs, cap, ct, zt, cand, alpha, fw_iter=100, fw_tol=1e-7):
    """Plan one coarse level: transport `mass` onto node capacities within `cand`.

    Feature cost (the full-resolution 3D cost averaged over a block, dropping terms that
    are constant per source):  ||c_i - c_k||^2 - 2 z_i z_k.
    alpha = 0 : exact capacity-constrained OT (one ot.emd).
    alpha > 0 : fused Gromov-Wasserstein, (1 - alpha) <M, G> + alpha * GW(G), where GW
                penalises changes in pairwise distances: source-block centroid distances
                C1 vs destination-node centroid distances C2. Solved by conditional
                gradient (Frank-Wolfe), with the capacity-constrained ot.emd as the linear
                step, an exact line search, and a start from the alpha = 0 plan. Masses are
                normalised to sum 1 inside, so alpha means what it does in POT's FGW.
    Returns (G, cols): G (n, len(cols)) in particle-mass units, over node indices `cols`.
    """
    n = len(mass)
    if cand is None:
        cols = np.arange(len(cap))
        allowed = np.ones((n, len(cols)), dtype=bool)
    else:
        cols = np.unique(np.concatenate(cand))
        allowed = np.zeros((n, len(cols)), dtype=bool)
        for i, c in enumerate(cand):
            allowed[i, np.searchsorted(cols, c)] = True
    M = ot.dist(cs, ct[cols]) - 2.0 * zs[:, None] * zt[cols][None, :]
    lo, hi = M[allowed].min(), M[allowed].max()
    Mn = (M - lo) / (hi - lo + 1e-12)                     # same argmin: total mass is fixed
    big = 1e6
    Mn[~allowed] = big

    P = mass.sum()
    p, c_ = mass / P, cap[cols] / P

    def lmo(grad):
        g = grad - grad[allowed].min()                    # non-negative (see assign_particles)
        Gs = _capacity_emd(p, c_, np.where(allowed, g, big))
        if np.any(Gs[~allowed] > 1e-9):
            raise InfeasibleAssignment("level plan needs a forbidden destination")
        return Gs

    G = lmo(Mn)
    if alpha > 0 and n > 1:
        C1 = ot.dist(cs, cs, metric="euclidean"); C2 = ot.dist(ct[cols], ct[cols], metric="euclidean")
        s = max(C1.max(), C2.max(), 1e-12); C1 /= s; C2 /= s
        C2sq = C2 ** 2
        Mlin = np.where(allowed, Mn, 0.0)

        def grad_of(G):
            q = G.sum(0)
            return (1 - alpha) * Mlin + alpha * (2.0 * (C2sq @ q)[None, :] - 4.0 * C1 @ G @ C2)

        for _ in range(fw_iter):
            g = grad_of(G)
            D = lmo(g) - G
            slope = (g * D).sum()
            if slope > -fw_tol:
                break
            qD = D.sum(0)
            curv = alpha * (qD @ C2sq @ qD - 2.0 * (D * (C1 @ D @ C2)).sum())
            if curv > 1e-15:
                step = min(1.0, -slope / (2 * curv))
            else:
                step = 1.0
            G = G + step * D
    return G * P, cols


# ------------------------------------------------------------------ the pyramid

def c2f_permutation(src, tgt, lum_scale, factor=4, n_levels=None, return_levels=False,
                    mass_aware=False, alpha=0.0, fw_iter=100, support_min=0.5,
                    structure_max_size=4e6):
    """Coarse-to-fine 3D OT plan as a pixel permutation.

    1. Build a pyramid with a factor:1 ratio per axis (e.g. 256 -> 64 -> 16 -> 4).
    2. Coarsest level: plan the coarse sources onto the coarse destinations, with no
       restriction on where they may go.
    3. Each finer level: a source whose parent block was sent to coarse block D may
       only go to destinations inside D's block, widened by half a coarse cell on every
       side (factor/2 cells, i.e. an 8x8 window for factor 4). When the parent was split
       across several blocks (mass_aware or alpha > 0), the window is the union over all
       of them. All sub-plans of a level are solved together, so no destination is
       over-filled.
    4. Full resolution: exact one-to-one assignment of pixels within those windows.

    Parameters
    ----------
    mass_aware : coarse sources carry their ink-pixel counts, and destination blocks
                 offer separate ink and black capacity (see _level_sources/_level_nodes).
                 False reproduces the original rule: every coarse cell is one unit,
                 matched one-to-one.
    alpha      : structure weight for the coarse levels (FGW; 0 = plain OT). A float, or
                 one value per coarse level, coarsest first.
    fw_iter    : conditional-gradient iterations per coarse level when alpha > 0.
    support_min: a parent's destination counts if it receives at least this much mass
                 (in particles). The largest destination always counts. If the windows
                 turn out too tight, every destination with any mass is used, then the
                 windows widen until the level is feasible.
    structure_max_size: skip the structure term on levels whose plan matrix would
                 exceed this many entries (FGW is dense); a warning is issued.

    Positions are in full-resolution pixel units and luminosity uses `lum_scale` on
    every level. With mass_aware=False and alpha=0 this gives the same plans as the
    original level-unit formulation (all costs on a level are scaled by the same
    factor).
    """
    src = np.asarray(src, dtype=np.float64); tgt = np.asarray(tgt, dtype=np.float64)
    src_lv, f = build_pyramid(src, factor, n_levels)
    n_lv = len(src_lv)
    fr, fc = f
    H, W = src.shape
    alphas = np.broadcast_to(np.asarray(alpha, dtype=np.float64), (max(n_lv - 1, 1),)) \
        if np.ndim(alpha) == 0 else np.asarray(alpha, dtype=np.float64)
    if n_lv > 1 and len(alphas) != n_lv - 1:
        raise ValueError(f"alpha needs {n_lv - 1} values (one per coarse level)")

    info = []
    parent = None          # dict describing the previous (coarser) level's plan
    for k, lev in enumerate(range(n_lv - 1, -1, -1)):            # coarsest -> finest
        b = (fr ** lev, fc ** lev)
        Hl, Wl = H // b[0], W // b[1]
        finest = lev == 0
        sblk, mass, cs, zs = _level_sources(src, lum_scale, b, mass_aware or finest)
        nblk, cap, ct, zt = _level_nodes(tgt, lum_scale, b, mass_aware or finest)

        def candidates_for(widen, min_mass):
            """Allowed node indices per source, from the parent's plan (None = anywhere)."""
            if parent is None:
                return None
            Wp = Wl // fc
            hr, hc = fr // 2 + widen * fr, fc // 2 + widen * fc
            blk_nodes = {}
            for j, blk in enumerate(nblk):
                blk_nodes.setdefault(int(blk), []).append(j)
            cache, out = {}, []
            for blk in sblk:
                r, c = divmod(int(blk), Wl)
                pb = (r // fr) * Wp + (c // fc)
                if pb not in cache:
                    dests = parent["support"](pb, min_mass)
                    cells = set()
                    for D in dests:
                        Dr, Dc = divmod(int(D), Wp)
                        r0, r1 = max(Dr * fr - hr, 0), min(Dr * fr + fr - 1 + hr, Hl - 1)
                        c0, c1 = max(Dc * fc - hc, 0), min(Dc * fc + fc - 1 + hc, Wl - 1)
                        rr, cc = np.mgrid[r0:r1 + 1, c0:c1 + 1]
                        cells.update((rr * Wl + cc).ravel().tolist())
                    cache[pb] = np.array(sorted(j for cell in cells for j in blk_nodes.get(cell, [])), dtype=int)
                out.append(cache[pb])
            return out

        attempts = [(0, support_min), (0, 1e-9)] + [(w, 1e-9) for w in range(1, 2 * max(Hl, Wl))]
        for widen, min_mass in (attempts if parent is not None else [(0, 0)]):
            cand = candidates_for(widen, min_mass)
            try:
                if finest:
                    pix_cand = None if cand is None else [nblk[c] for c in cand]
                    dest = assign_particles(cs, zs, lum_scale * tgt, candidates=pix_cand)
                    G, cols = None, None
                else:
                    a = alphas[k] if n_lv > 1 else 0.0
                    ncols = len(cap) if cand is None else len(np.unique(np.concatenate(cand)))
                    if a > 0 and len(mass) * ncols > structure_max_size:
                        warnings.warn(f"level {Hl}x{Wl}: plan too large for the structure term, using alpha=0")
                        a = 0.0
                    G, cols = _solve_level(mass, cs, zs, cap, ct, zt, cand, a, fw_iter)
                break
            except InfeasibleAssignment:
                continue
        else:
            raise RuntimeError("no feasible plan found")   # unreachable: windows end up covering everything
        if widen or (parent is not None and min_mass < support_min):
            warnings.warn(f"level {Hl}x{Wl}: windows had to be relaxed (widen={widen})")

        if finest:
            info.append(dict(shape=(Hl, Wl), particles=sblk, dest=dest, candidates=cand))
        else:
            node_blk = nblk[cols]
            row_of = {int(blk): i for i, blk in enumerate(sblk)}

            def support(pb, min_mass, G=G, node_blk=node_blk, row_of=row_of):
                row = G[row_of[pb]]
                keep = row >= min_mass
                keep[np.argmax(row)] = True
                return np.unique(node_blk[keep])

            parent = dict(support=support)
            info.append(dict(shape=(Hl, Wl), sources=sblk, mass=mass, nodes=nblk[cols], capacity=cap[cols],
                             plan=G, candidates=cand))

    perm = complete_permutation(src.size, info[-1]["particles"], info[-1]["dest"])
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
