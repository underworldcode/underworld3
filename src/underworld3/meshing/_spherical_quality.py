"""Distributed shape optimisation for the finest level of a spherical shell."""

import warnings
from itertools import combinations

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

from underworld3.cython.petsc_discretisation import petsc_dm_find_labeled_points_local
from underworld3.utilities.unit_aware_array import UnitAwareArray
from underworld3.discretisation.discretisation_mesh import (
    _flag_on_every_sharer,
    _sum_over_sharers,
)
from underworld3.utilities._plex_topology import closure_points


def _signed_quality(p):
    """Minimum signed corner scaled Jacobian for each tetrahedron."""
    a, b, c = (p[:, 1:] - p[:, :1]).transpose(1, 0, 2)
    volume6 = np.sum(a * np.cross(b, c), axis=1)
    lengths = np.linalg.norm(p[:, :, None] - p[:, None, :], axis=3)
    lengths[:, range(4), range(4)] = 1
    return np.sqrt(2) * volume6 / lengths.prod(axis=2).max(axis=1)


def _owned_cells(dm):
    """Return each tetrahedron once globally, in positive geometric orientation."""
    lo, _ = dm.getDepthStratum(0)
    first, last = dm.getHeightStratum(0)
    owned = np.arange(first, last, dtype=PETSc.IntType)[
        dm.getCellNumbering().getIndices() >= 0
    ]
    return (closure_points(dm, owned, 0).reshape(-1, 4) - lo)[:, [1, 0, 2, 3]]


# Inverse edge matrix of a regular unit tetrahedron.
_REFERENCE = np.linalg.inv(np.linalg.cholesky((np.eye(3) + 1.0) / 2).T)


def _condition(points, gradient=True):
    """Normalised Frobenius condition number and its vertex derivatives."""
    F = (points[:, 1:] - points[:, :1]).transpose(0, 2, 1) @ _REFERENCE
    a, b, c = F.transpose(2, 0, 1)
    bc = np.cross(b, c)
    det = np.einsum("ij,ij->i", a, bc)
    if np.any(det <= 0):
        return np.full(len(F), np.inf), None
    norm = np.einsum("ijk,ijk->i", F, F)
    H = np.stack((bc, np.cross(c, a), np.cross(a, b)), axis=2) / det[:, None, None]
    invnorm = np.einsum("ijk,ijk->i", H, H)

    value = np.sqrt(norm * invnorm) / 3
    if not gradient:
        return value, None
    B = H @ H.transpose(0, 2, 1) @ H
    G = value[:, None, None] * (F / norm[:, None, None] - B / invnorm[:, None, None])
    grad = (G @ _REFERENCE.T).transpose(0, 2, 1)
    return value, np.concatenate((-grad.sum(axis=1, keepdims=True), grad), axis=1)


def _limit(step, cap):
    length = np.linalg.norm(step, axis=1)
    step *= np.divide(cap, length, out=np.ones_like(length), where=length > cap)[
        :, None
    ]


def _project(x, wall, bounds):
    x[wall] *= (bounds[wall] / np.linalg.norm(x[wall], axis=1))[:, None]


def _smooth(dm, x, cells, bounds, fixed):
    """Backtrack collectively so no rank accepts an inverted tetrahedron."""
    comm = dm.comm.tompi4py()
    wall = bounds > 0
    # Scale the displacement using the local average incident edge size.
    degree = np.bincount(cells.ravel(), minlength=len(x)).astype(float)
    lengths = np.zeros(len(x))
    chunks = [cells[i : i + 32768] for i in range(0, len(cells), 32768)]
    for block in chunks:
        y = x[block]
        h = np.sqrt(
            (2 / 3) * np.sum((y - y.mean(axis=1, keepdims=True)) ** 2, axis=(1, 2))
        )
        np.add.at(lengths, block, h[:, None])
    shared, _ = _sum_over_sharers(
        dm, np.column_stack((degree, lengths, np.zeros_like(lengths)))
    )
    degree = np.maximum(shared[:, 0], 1)
    scale = shared[:, 1] / degree
    alpha = 0.08
    for _ in range(16):
        grad = np.zeros_like(x)
        energy = 0.0
        for block in chunks:
            values, partial = _condition(x[block])
            energy += values.sum()
            np.add.at(grad, block, partial)
        energy = comm.allreduce(float(energy))
        grad, _ = _sum_over_sharers(dm, grad)
        normal = x[wall] / bounds[wall, None]
        grad[wall] -= normal * np.sum(grad[wall] * normal, axis=1, keepdims=True)
        direction = -grad * (scale**2 / degree)[:, None]
        direction[fixed] = 0
        _limit(direction, 0.12 * scale)
        for _ in range(18):
            trial = x + alpha * direction
            _project(trial, wall, bounds)
            energy_trial = sum(_condition(trial[b], False)[0].sum() for b in chunks)
            if comm.allreduce(float(energy_trial)) < energy:
                x[:] = trial
                alpha = min(1.0, alpha * 1.5)
                break
            alpha *= 0.5
        else:
            break


def _grade(x, radii):
    """Compress the inner part of each radial interval by up to 35 percent."""
    r = np.linalg.norm(x, axis=1)
    for lower, upper in zip(radii, radii[1:]):
        inside = (lower < r) & (r < upper)
        radius = r[inside]
        shift = 0.35 * (radius - lower) * (upper - radius) / (upper - lower)
        x[inside] *= (1 - shift / radius)[:, None]


def _quality(comm, x, cells):
    q = np.empty(len(cells))
    shortest = np.inf
    for start in range(0, len(cells), 32768):
        block = slice(start, start + 32768)
        p = x[cells[block]]
        q[block] = _signed_quality(p)
        for i, j in combinations(range(4), 2):
            shortest = min(shortest, np.linalg.norm(p[:, i] - p[:, j], axis=1).min())
    return q, comm.allreduce(float(shortest), op=MPI.MIN)


def _minimum(comm, q):
    return comm.allreduce(
        float(np.min(np.where(np.isfinite(q), q, -np.inf), initial=np.inf)), op=MPI.MIN
    )


def _repair(dm, x, cells, bounds, fixed, q, shortest, planes):
    """Average linearised corner corrections and retain the best valid iterate."""
    comm = dm.comm.tompi4py()
    wall = bounds > 0
    # Even permutations place the active corner first without changing orientation.
    order = np.array([[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]])
    target = 0.209  # Margin above 0.2 for competing constraints.
    velocity = np.zeros_like(x)
    best = x.copy()
    best_quality = _minimum(comm, q)
    cap = 0.07 * shortest
    # Damped momentum helps when several constraints compete at a vertex.
    for _ in range(1500):
        if best_quality > 0.200001:
            break
        ids = cells[q < target]
        pts = x[ids]
        a, b, c = (pts[:, 1:] - pts[:, :1]).transpose(1, 0, 2)
        det = np.sqrt(2) * np.sum(a * np.cross(b, c), axis=1)
        ab, ac, ad, bc, bd, cd = [
            np.linalg.norm(v, axis=1) for v in (a, b, c, b - a, c - a, c - b)
        ]
        prod = np.column_stack((ab * ac * ad, ab * bc * bd, ac * bc * cd, ad * bd * cd))
        scores = det[:, None] / prod
        i, j = np.where(scores < target)
        corners = ids[i[:, None], order[j]]
        p = x[corners]
        edges = p[:, 1:] - p[:, :1]
        grad = (
            np.sqrt(2)
            * np.cross(edges[:, [1, 2, 0]], edges[:, [2, 0, 1]])
            / prod[i, j, None, None]
        )
        grad -= (
            scores[i, j, None, None] * edges / np.sum(edges**2, axis=2, keepdims=True)
        )
        grad = np.concatenate((-grad.sum(axis=1, keepdims=True), grad), axis=1)
        # Restrict boundary corrections to the tangent plane.
        normal = p[wall[corners]] / bounds[corners][wall[corners]][:, None]
        grad[wall[corners]] -= normal * np.sum(
            normal * grad[wall[corners]], axis=1, keepdims=True
        )
        # The cut planes pass through the origin, so their normals are
        # tangent to the spherical walls. Keep intersections of cuts fixed.
        for mask, normal in planes:
            on_cut = mask[corners]
            grad[on_cut] -= (grad[on_cut] @ normal)[:, None] * normal
        gap = target - scores[i, j]
        grad[fixed[corners]] = 0
        norm2 = np.sum(grad**2, axis=(1, 2))
        corr = (
            grad
            * np.divide(gap, norm2, out=np.zeros_like(gap), where=norm2 > 0)[
                :, None, None
            ]
        )
        delta = np.zeros_like(x)
        np.add.at(delta, corners, corr)
        weights = np.bincount(corners.ravel(), minlength=len(x))
        delta, count = _sum_over_sharers(dm, delta)
        if not count:
            break
        weights, _ = _sum_over_sharers(dm, np.repeat(weights[:, None], 3, axis=1))
        moving = weights[:, 0] > 0
        velocity[~moving] = 0
        step = 0.88 * velocity[moving] + 1.25 * delta[moving] / weights[moving]
        _limit(step, cap)
        velocity[moving] = step
        x[moving] += step
        _project(x, moving & wall, bounds)
        # Re-evaluate the entire star of every moved vertex, including neighbours.
        affected = np.flatnonzero(
            moving[cells[:, 0]]
            | moving[cells[:, 1]]
            | moving[cells[:, 2]]
            | moving[cells[:, 3]]
        )
        for start in range(0, len(affected), 32768):
            block = affected[start : start + 32768]
            q[block] = _signed_quality(x[cells[block]])
        worst = _minimum(comm, q)
        if worst <= 0:
            break
        if worst > best_quality:
            best_quality = worst
            best[:] = x
    x[:] = best
    return best_quality


def _improve_shell(mesh, radii, radial_grading, sides=()):
    """Move finest-level vertices only. Keep the original DM until validation."""
    dm = mesh.dm
    comm = dm.comm.tompi4py()
    if comm.allreduce(bool(mesh._refinement_left_off_surface), op=MPI.LOR):
        # Reprojecting these vertices would undo the refinement inversion guard.
        return
    x = dm.getCoordinatesLocal().array.reshape(-1, 3).copy()
    cells = _owned_cells(dm)
    bounds = np.zeros(len(x))
    fixed = np.zeros(len(x), dtype=bool)
    planes = []
    cuts = np.zeros(len(x), dtype=int)
    for name in (*radii, *sides, "Centre"):
        # A partition may hold a shared vertex without its incident wall face.
        local = np.zeros(len(x), dtype=bool)
        if dm.hasLabel(name):
            local[petsc_dm_find_labeled_points_local(dm, name)] = True
        vertices, _ = _flag_on_every_sharer(dm, local)
        if name in radii and radii[name] > 0:
            bounds[vertices] = radii[name]
        elif name in sides:
            cuts[vertices] += 1
            normal = sides[name]
            planes.append((vertices, normal / np.linalg.norm(normal)))
        else:
            fixed[vertices] = True
    radial_wall = bounds > 0
    fixed |= cuts > 1
    bounds[fixed] = 0
    initial, _ = _quality(comm, x, cells)
    baseline = _minimum(comm, initial)
    if baseline <= 0:
        raise ValueError("Spherical smoothing requires positive tetrahedra")
    del initial
    _smooth(dm, x, cells, bounds, fixed | (cuts > 0))
    if radial_grading:
        # Grade the sides along their rays too, avoiding shear at the cut.
        interior = ~radial_wall
        graded = x[interior]
        _grade(graded, sorted(radii.values()))
        x[interior] = graded
    q, shortest = _quality(comm, x, cells)
    if _minimum(comm, q) <= 0:
        raise ValueError(
            "Radial grading inverted a tetrahedron. Reduce the base cell size."
        )
    worst = _repair(dm, x, cells, bounds, fixed, q, shortest, planes)
    if worst <= 0.2:
        if comm.rank == 0:
            warnings.warn(
                f"Shell repair missed the scaled Jacobian target of 0.2. "
                f"Best minimum including the original mesh is {max(baseline,worst):.5g}.",
                RuntimeWarning,
                stacklevel=3,
            )
        if worst < baseline:
            return
    mesh.deform(UnitAwareArray(x, units="dimensionless"))
