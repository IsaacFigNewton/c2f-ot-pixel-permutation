"""Core 3D optimal transport and swap execution."""
import numpy as np
import ot


def ot_permutation_3d(src, tgt, lum_scale):
    """Exact 3D OT plan between the pixels of two images, as a permutation.

    A pixel with luminosity L > 0 is a particle at the 3D point
    (row, col, lum_scale * L). Pixels with L = 0 are empty space. All N pixels
    get equal mass 1/N, so the optimal plan from ot.emd is a permutation:
    every source pixel is sent to exactly one target pixel.

    Cost of sending source pixel p to target pixel q:
      * p is a particle: squared 3D distance ||(r_p, c_p, z_p) - (r_q, c_q, z_q)||^2,
        which counts both how far it travels and how much its (preserved)
        luminosity differs from the target's.
      * p is empty space: z_q^2. Empty space has no position, so rearranging it
        is free, but leaving a bright target pixel uncovered costs its luminosity^2.
    Returns (perm, P, M) where perm[p] = flat index of p's destination.
    """
    H, W = src.shape
    N = H * W
    rr, cc = np.mgrid[0:H, 0:W]
    zs, zt = lum_scale * src.ravel().astype(np.float64), lum_scale * tgt.ravel().astype(np.float64)
    Xs = np.column_stack([rr.ravel(), cc.ravel(), zs]).astype(np.float64)
    Xt = np.column_stack([rr.ravel(), cc.ravel(), zt]).astype(np.float64)
    M = ot.dist(Xs, Xt, metric="sqeuclidean")
    M[zs == 0, :] = zt[None, :] ** 2                     # empty source pixels
    w = np.full(N, 1.0 / N)
    P = ot.emd(w, w, M, numItermax=10_000_000)
    perm = P.argmax(axis=1)
    assert len(np.unique(perm)) == N and np.allclose(P[np.arange(N), perm], 1.0 / N), \
        "OT plan is not a permutation"
    return perm, P, M


def line_cells(p, q):
    """Grid cells on the Bresenham line from p to q, excluding p and including q."""
    (r, c), (r1, c1) = p, q
    dr, dc = abs(r1 - r), abs(c1 - c)
    sr, sc = (1 if r1 > r else -1), (1 if c1 > c else -1)
    err, out = dc - dr, []
    while (r, c) != (r1, c1):
        e2 = 2 * err
        if e2 > -dr:
            err -= dr; c += sc
        if e2 < dc:
            err += dc; r += sr
        out.append((r, c))
    return out


def execute_plan_by_swaps(src, perm, max_steps=100_000):
    """Carry out a pixel permutation by swaps, keeping each particle's luminosity.

    Particles are the source pixels with luminosity > 0; pixels with luminosity 0
    are empty space. Particle i must travel from its start cell to dest[i].
    In each step, every particle that has not arrived, taken farthest-first,
    scans the cells on its straight (Bresenham) path to its destination and swaps
    with the NEAREST cell that is either
      * empty (luminosity 0), or
      * holding a particle travelling in the opposite direction
        (direction vectors have a negative dot product, and the swap brings that
        particle closer to its own destination).
    Particles moving the same way, or already arrived, are jumped over. A cell
    can take part in at most one swap per step. Every swap brings the mover
    strictly closer to its destination.

    If no swap is possible in a step (a deadlock), the farthest stuck particle
    swaps with whoever sits on its destination. That particle then arrives and
    never moves again, so the process always ends.

    Returns a list of frames (images), from the source to the end state.
    """
    H, W = src.shape
    flat = src.ravel()
    ids = np.nonzero(flat > 0)[0]
    n = len(ids)
    pos = np.column_stack(np.unravel_index(ids, (H, W)))           # (n, 2) current cells
    dest = np.column_stack(np.unravel_index(perm[ids], (H, W)))     # (n, 2) destinations
    val = flat[ids].astype(np.float64)
    occ = -np.ones((H, W), dtype=int)                               # particle id per cell, -1 = empty
    occ[pos[:, 0], pos[:, 1]] = np.arange(n)

    def render():
        img = np.zeros((H, W))
        img[pos[:, 0], pos[:, 1]] = val
        return img

    def d2(a, b):
        return int((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)

    def do_swap(i, cell):
        """Move particle i into `cell`, and whatever was there (empty or a particle) into i's cell."""
        p = (int(pos[i, 0]), int(pos[i, 1]))
        j = occ[cell]
        occ[cell], occ[p] = i, j
        pos[i] = cell
        if j >= 0:
            pos[j] = p
        return j

    frames = [render()]
    for step in range(max_steps):
        remaining = ((pos - dest) ** 2).sum(1)
        if not remaining.any():
            break
        locked = np.zeros((H, W), dtype=bool)
        moved = np.zeros(n, dtype=bool)
        n_swaps = 0
        for i in np.argsort(-remaining, kind="stable"):            # farthest first
            if remaining[i] == 0 or moved[i]:
                continue
            p, d = (int(pos[i, 0]), int(pos[i, 1])), (int(dest[i, 0]), int(dest[i, 1]))
            if locked[p]:
                continue
            here = d2(p, d)
            dir_i = (d[0] - p[0], d[1] - p[1])
            for cell in line_cells(p, d):
                if locked[cell] or d2(cell, d) >= here:
                    continue
                j = occ[cell]
                if j < 0:
                    ok = True                                       # empty pixel in the way
                else:
                    dj = (int(dest[j, 0]), int(dest[j, 1]))
                    qj = (int(pos[j, 0]), int(pos[j, 1]))
                    dir_j = (dj[0] - qj[0], dj[1] - qj[1])
                    ok = (not moved[j] and dir_j != (0, 0)
                          and dir_i[0] * dir_j[0] + dir_i[1] * dir_j[1] < 0
                          and d2(p, dj) < d2(qj, dj))               # opposite traveller
                if ok:
                    j = do_swap(i, cell)
                    locked[p] = locked[cell] = True
                    moved[i] = True
                    if j >= 0:
                        moved[j] = True
                    n_swaps += 1
                    break
        if n_swaps == 0:                                            # deadlock: forced swap
            i = int(np.argmax(remaining))
            d = (int(dest[i, 0]), int(dest[i, 1]))
            do_swap(i, d)
        frames.append(render())
    else:
        raise RuntimeError("did not finish within max_steps")
    return frames
