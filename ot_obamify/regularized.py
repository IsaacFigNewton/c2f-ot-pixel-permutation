"""Regularized OT methods: FGW and Laplacian smoothness."""
import numpy as np
import ot
import ot.gromov
import ot.da
from .coarse_to_fine import particles_of, complete_permutation, assign_particles


def _round_to_permutation(src, tgt, lum_scale, mapped_rc, round_lum=0.05):
    """Turn a fractional plan into a pixel permutation.

    `mapped_rc` is each source particle's barycentric destination (row, col) under the
    fractional plan. Particles are assigned to distinct pixels by minimising
        ||mapped_i - x_q||^2 + round_lum * [(z_i - z_q)^2 - z_q^2]
    (exactly, with assign_particles). The fractional plan has already balanced
    luminosity against distance, so round_lum is kept small: round_lum = 1 re-solves
    the full 3D OT from the mapped positions, and bright particles then grab bright
    pixels wherever they are, which scrambles the coherent motion the regularised plan
    found. round_lum = 0 keeps the motion most coherent but matches luminosity worst.
    """
    idx, _, z = particles_of(src, lum_scale)
    s = np.sqrt(round_lum)  # scale z so the 3D cost has weight round_lum
    dest = assign_particles(
        mapped_rc, s * z, s * lum_scale * np.asarray(tgt, dtype=np.float64)
    )
    return complete_permutation(src.size, idx, dest)


def fgw_mapping(src, tgt, lum_scale, alpha=0.9):
    """Fused Gromov-Wasserstein plan between the two particle clouds -> barycentric positions.

    Features: the 3D points (row, col, lum_scale * L), feature cost = squared distance.
    Structure: the Euclidean distances between particles within each image.
    alpha = 0 is plain OT, and alpha -> 1 cares only about preserving distances between
    particles (pure GW, which can flip or rotate the shape). Started from the
    plain-OT plan.
    """
    _, rs, zs = particles_of(src, lum_scale)
    _, rt, zt = particles_of(tgt, lum_scale)
    Xs, Xt = np.column_stack([rs, zs]), np.column_stack([rt, zt])
    M = ot.dist(Xs, Xt)
    M /= M.max()
    C1 = ot.dist(rs, rs, metric="euclidean")
    C2 = ot.dist(rt, rt, metric="euclidean")
    c = max(C1.max(), C2.max())
    C1 /= c
    C2 /= c  # common scale: sizes stay comparable
    p, q = ot.unif(len(rs)), ot.unif(len(rt))
    G0 = ot.emd(p, q, M)
    G = ot.gromov.fused_gromov_wasserstein(
        M, C1, C2, p, q, loss_fun="square_loss", alpha=alpha, G0=G0
    )
    return (G @ rt) / G.sum(1, keepdims=True)


def laplace_mapping(src, tgt, lum_scale, eta=1.0, k=8):
    """OT with Laplacian smoothness regularisation on displacements -> barycentric positions.

    ot.da.emd_laplace with reg='disp' penalises differences between the displacements
    of particles that are k-nearest neighbours (in 3D), so neighbouring pixels are
    pushed to move by similar vectors. `eta` sets the strength (0 = plain OT).
    """
    _, rs, zs = particles_of(src, lum_scale)
    _, rt, zt = particles_of(tgt, lum_scale)
    Xs, Xt = np.column_stack([rs, zs]), np.column_stack([rt, zt])
    M = ot.dist(Xs, Xt)
    M /= M.max()
    p, q = ot.unif(len(rs)), ot.unif(len(rt))
    G = ot.da.emd_laplace(
        p, q, Xs, Xt, M, sim="knn", sim_param=k, reg="disp", eta=eta, alpha=0.5
    )
    return (G @ rt) / G.sum(1, keepdims=True)


def fgw_permutation(src, tgt, lum_scale, alpha=0.9, round_lum=0.05):
    """FGW plan rounded to a pixel permutation."""
    return _round_to_permutation(
        src, tgt, lum_scale, fgw_mapping(src, tgt, lum_scale, alpha), round_lum
    )


def laplace_permutation(src, tgt, lum_scale, eta=1.0, k=8, round_lum=0.05):
    """Laplacian-regularised plan rounded to a pixel permutation."""
    return _round_to_permutation(
        src, tgt, lum_scale, laplace_mapping(src, tgt, lum_scale, eta, k), round_lum
    )
