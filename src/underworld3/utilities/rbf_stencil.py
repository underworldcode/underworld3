"""Local RBF-FD stencil weights that reproduce linear fields exactly.

Inverse-distance (Shepard) weights are positive and sum to one, so they
reproduce a *constant* exactly but not a linear field: any field with a
gradient is smeared, and the error does not vanish as the stencil tightens.

The weights built here do reproduce linears. For a target point
:math:`x^*` and its :math:`m` nearest source points :math:`x_j`, solve the
small saddle-point system

.. math::

    \\begin{bmatrix} A & P \\\\ P^{T} & 0 \\end{bmatrix}
    \\begin{bmatrix} w \\\\ \\lambda \\end{bmatrix}
    = \\begin{bmatrix} \\varphi(|x^* - x_j|) \\\\ 1,\\; x^* \\end{bmatrix}

with :math:`A_{ij} = \\varphi(|x_i - x_j|)`, the polyharmonic (thin-plate)
kernel :math:`\\varphi(r) = r^2 \\log r`, and the affine tail
:math:`P = [1,\\; x_j]`. The lower block *is* the reproduction constraint
:math:`P^{T} w = [1,\\; x^*]`, so

.. math::

    \\sum_j w_j = 1, \\qquad \\sum_j w_j x_j = x^*

hold to round-off by construction — constants and linears are exact. The
weights depend only on geometry, so one solve serves every data component.

Cost is one dense :math:`(m + d + 1)^3` solve per target point, and the
result is sparse: :math:`m` non-zeros per row.

This module is deliberately pure NumPy with no PETSc dependency; it is the
numeric core behind ``KDTree.rbf_interpolator_local(..., order=1)``.
"""

import numpy as np

# The kernel is not scale-invariant: under r -> s.r it gains an r^2 log(s)
# term, which is quadratic and therefore NOT absorbed by the affine tail. So
# every stencil is solved in a local frame (target at the origin, farthest
# neighbour at unit radius); conditioning is then independent of the absolute
# stencil size, and both tolerances below are dimensionless.
_RANK_TOL = 1.0e-8       # smallest/largest singular value of the affine block
_REPRODUCTION_TOL = 1.0e-6  # residual of the two reproduction identities

# Peak working set per chunk of the stacked saddle matrices. Sized for memory,
# not speed: the full (N, m+d+1, m+d+1) stack for a million targets would be
# gigabytes.
_CHUNK_BYTES = 64 * 1024 * 1024

# The amplification limit of a swarm variable's order-1 nodal proxy (#1443).
# A row's weights sum to 1, so with A = sum_j |w_j| its node lies within
# (A - 1) / 2 times its neighbours' spread outside their range. A row with A
# above this limit (a node outside its stencil, in a corner the flow emptied,
# where the affine fit extrapolates without bound) is re-solved on a wider
# stencil and, if that is still past the limit, takes the bounded
# inverse-distance weights; every other row is unchanged, bit for bit.
#
# What it does not do: a row within the limit can still put its node up to
# 4.5 times its stencil's spread outside the stencil's range, and the ordinary
# overshoot of a linear-exact fit at a sharp interface (about 10-25% of the
# step in thermochemical convection) is untouched. A field that must stay in
# range (a thickness, damage) needs proxy_order=0 or proxy_sampling="project".
#
# Why 10: in thermochemical convection the rows past 3 reach about 7% of the
# proxy by 60 steps, and gating them moves vrms by about 5e-4, more than the
# change from one rank to two; at 10 the change is within that spread. The
# calibration is 2-D, where a freshly filled swarm's rows stay near 2. In 3-D a
# freshly filled swarm already has a few boundary rows past 10 (0.4-2.6%
# measured); the wider stencil brings them back under it, linear-exact, at the
# cost of the retry.
PROXY_AMPLIFICATION_LIMIT = 10.0


def affine_trend(target_coords, neighbour_coords, values):
    """Least-squares affine fit of ``values`` over each stencil.

    Returns the fit evaluated at the target and at each neighbour, which is
    what a limiter needs in order to bound the *non-affine* part of an
    interpolant without touching its linear part.

    Parameters
    ----------
    target_coords : numpy.ndarray
        Shape ``(n_targets, dim)``.
    neighbour_coords : numpy.ndarray
        Shape ``(n_targets, nnn, dim)``.
    values : numpy.ndarray
        Stencil data, shape ``(n_targets, nnn, n_components)``.

    Returns
    -------
    at_target : numpy.ndarray
        Shape ``(n_targets, n_components)``.
    at_neighbours : numpy.ndarray
        Shape ``(n_targets, nnn, n_components)``.
    """
    target_coords = np.ascontiguousarray(target_coords, dtype=np.float64)
    neighbour_coords = np.ascontiguousarray(neighbour_coords, dtype=np.float64)

    n_targets, nnn, _ = neighbour_coords.shape

    # Local frame again, so the constant column and the coordinate columns are
    # comparably scaled and the fit is not dominated by the offset.
    offsets = neighbour_coords - target_coords[:, None, :]
    radius = np.linalg.norm(offsets, axis=2).max(axis=1)
    y = offsets / np.where(radius > 0.0, radius, 1.0)[:, None, None]

    P = np.concatenate([np.ones((n_targets, nnn, 1)), y], axis=2)
    # pinv rather than solve: a rank-deficient stencil gives the minimum-norm
    # fit instead of raising, and those points are limited conservatively.
    coefficients = np.linalg.pinv(P) @ values

    # The target sits at the origin of the local frame, so its affine value is
    # the constant coefficient.
    return coefficients[:, 0, :], P @ coefficients


def _polyharmonic(r):
    """:math:`\\varphi(r) = r^2 \\log r`, with :math:`\\varphi(0) = 0`."""
    # The clip only keeps log() finite at coincident points; r**2 drives the
    # product to zero there regardless of the value substituted.
    safe = np.where(r > 0.0, r, 1.0)
    return np.where(r > 0.0, r ** 2 * np.log(safe), 0.0)


def _solve_stencils(matrices, rhs):
    """Batched saddle-point solve, tolerant of an exactly singular member.

    ``np.linalg.solve`` raises for the whole batch if any one matrix is
    singular, and gives no way to tell which. The pre-screen in
    :func:`linear_exact_weights` removes the common case; this catches the
    residue by falling back to the pseudo-inverse for that chunk, which never
    raises. The post-solve reproduction check then rejects anything the
    pseudo-inverse merely papered over.
    """
    try:
        return np.linalg.solve(matrices, rhs[..., None])[..., 0]
    except np.linalg.LinAlgError:
        return (np.linalg.pinv(matrices) @ rhs[..., None])[..., 0]


def linear_exact_weights(target_coords, neighbour_coords, amplification_limit=None):
    """Stencil weights that reproduce constant and linear fields exactly.

    Parameters
    ----------
    target_coords : numpy.ndarray
        Points to interpolate to, shape ``(n_targets, dim)``.
    neighbour_coords : numpy.ndarray
        Source points of each target's stencil, shape
        ``(n_targets, nnn, dim)``. Normally the ``nnn`` nearest neighbours
        from a kd-tree query.
    amplification_limit : float, optional
        A row whose weights have ``sum_j |w_j|`` above this is flagged
        ``degenerate`` too (and zeroed): the weights reproduce linears, but the
        result can leave the neighbouring values by up to that many times their
        spread, which happens when the target lies well outside a thin stencil.
        ``None`` (default): no such test.

    Returns
    -------
    weights : numpy.ndarray
        Shape ``(n_targets, nnn)``. Interpolate with
        ``(weights[:, :, None] * data[stencil]).sum(axis=1)``.
    degenerate : numpy.ndarray
        Boolean, shape ``(n_targets,)``. True where the stencil could not
        support an affine fit — collinear neighbours in 2D, coplanar in 3D,
        or a stencil that collapsed onto its target — and, with
        ``amplification_limit``, where the fit amplifies past the limit.

    Warnings
    --------
    **Rows flagged ``degenerate`` are returned as ZEROS.** A caller that
    ignores the mask gets a silent interpolation to zero, which is worse than
    an inaccurate answer. This is a raw kernel: it has no kd-tree, so it can
    neither widen the stencil nor fall back to inverse distance.

    Prefer :meth:`underworld3.ckdtree.KDTree.interpolation_matrix` unless you
    genuinely need the bare weights. It builds the same weights, then widens
    degenerate stencils and falls back to inverse distance with a warning, so
    its rows are never empty.

    Notes
    -----
    ``nnn`` must be at least ``dim + 2``. At exactly ``dim + 1`` the affine
    block is square, the constraint alone determines the weights, and the
    scheme degenerates to bare barycentric interpolation on the neighbour
    simplex — which is singular whenever those points are collinear or
    coplanar, a common situation near boundaries and in graded meshes.
    """
    target_coords = np.ascontiguousarray(target_coords, dtype=np.float64)
    neighbour_coords = np.ascontiguousarray(neighbour_coords, dtype=np.float64)

    n_targets, nnn, dim = neighbour_coords.shape
    if target_coords.shape != (n_targets, dim):
        raise ValueError(
            f"target_coords has shape {target_coords.shape}, expected "
            f"({n_targets}, {dim}) to match neighbour_coords "
            f"{neighbour_coords.shape}."
        )
    if nnn < dim + 2:
        raise ValueError(
            f"A linear-exact stencil needs at least dim + 2 = {dim + 2} "
            f"neighbours, got nnn = {nnn}. At dim + 1 the affine tail is "
            "exactly determined and the scheme reduces to barycentric "
            "interpolation on the neighbour simplex, which is singular for "
            "collinear (2D) or coplanar (3D) neighbours."
        )

    weights = np.zeros((n_targets, nnn), dtype=np.float64)
    degenerate = np.zeros(n_targets, dtype=bool)

    # Budget the two largest per-row temporaries: the stacked saddle matrices
    # (size x size) and the pairwise offset array (nnn x nnn x dim) that the
    # kernel distances are formed from. The latter is easy to overlook and is
    # the bigger of the two in 3D.
    size = nnn + dim + 1
    bytes_per_row = 8 * (size * size + nnn * nnn * dim)
    rows_per_chunk = max(1, _CHUNK_BYTES // bytes_per_row)

    for start in range(0, n_targets, rows_per_chunk):
        stop = min(start + rows_per_chunk, n_targets)
        _weights_for_chunk(
            target_coords[start:stop],
            neighbour_coords[start:stop],
            weights[start:stop],
            degenerate[start:stop],
        )

    if amplification_limit is not None:
        amplifies = ~degenerate & (np.abs(weights).sum(axis=1) > amplification_limit)
        weights[amplifies] = 0.0
        degenerate |= amplifies

    return weights, degenerate


def _weights_for_chunk(targets, neighbours, weights_out, degenerate_out):
    """Fill one chunk of ``weights``/``degenerate`` in place."""
    n_chunk, nnn, dim = neighbours.shape

    # Local frame: target at the origin, farthest neighbour at unit radius.
    offsets = neighbours - targets[:, None, :]
    radius = np.linalg.norm(offsets, axis=2).max(axis=1)
    collapsed = radius <= 0.0            # every neighbour sits on the target
    scale = np.where(collapsed, 1.0, radius)
    y = offsets / scale[:, None, None]

    # Affine block, and its rank as the primary degeneracy test.
    P = np.concatenate([np.ones((n_chunk, nnn, 1)), y], axis=2)
    singular_values = np.linalg.svd(P, compute_uv=False)
    rank_deficient = singular_values[:, -1] <= _RANK_TOL * singular_values[:, 0]

    healthy = ~(collapsed | rank_deficient)
    degenerate_out[...] = ~healthy
    if not healthy.any():
        return

    y_h = y[healthy]
    P_h = P[healthy]
    n_h = y_h.shape[0]
    size = nnn + dim + 1

    pair_distance = np.linalg.norm(y_h[:, :, None, :] - y_h[:, None, :, :], axis=3)

    matrices = np.zeros((n_h, size, size), dtype=np.float64)
    matrices[:, :nnn, :nnn] = _polyharmonic(pair_distance)
    matrices[:, :nnn, nnn:] = P_h
    matrices[:, nnn:, :nnn] = np.transpose(P_h, (0, 2, 1))

    # RHS: kernel from the target (the origin) to each neighbour, then the
    # polynomial basis evaluated at the origin, [1, 0, ..., 0].
    rhs = np.zeros((n_h, size), dtype=np.float64)
    rhs[:, :nnn] = _polyharmonic(np.linalg.norm(y_h, axis=2))
    rhs[:, nnn] = 1.0

    w = _solve_stencils(matrices, rhs)[:, :nnn]

    # Validate the answer rather than guessing a condition number: these two
    # identities are what the whole construction is for.
    partition_error = np.abs(w.sum(axis=1) - 1.0)
    linear_error = np.linalg.norm(
        np.einsum("nm,nmd->nd", w, y_h), axis=1
    )
    reproduced = (
        np.isfinite(w).all(axis=1)
        & (partition_error <= _REPRODUCTION_TOL)
        & (linear_error <= _REPRODUCTION_TOL)
    )

    accepted = np.zeros(n_chunk, dtype=bool)
    accepted[healthy] = reproduced
    weights_out[accepted] = w[reproduced]
    degenerate_out[...] = ~accepted
