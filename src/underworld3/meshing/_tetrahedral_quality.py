"""Distributed shape optimisation for tetrahedra with geometry constraints."""

import warnings

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

from underworld3.cython.petsc_discretisation import petsc_dm_find_labeled_points_local
from underworld3.discretisation.discretisation_mesh import (
    _flag_on_every_sharer,
    _sum_over_sharers,
)
from underworld3.utilities._plex_topology import closure_points


def _signed_quality(p, *, with_shortest=False):
    """Minimum signed corner scaled Jacobian for each tetrahedron."""
    a, b, c = (p[:, 1:] - p[:, :1]).transpose(1, 0, 2)
    volume6 = np.sum(a * np.cross(b, c), axis=1)
    # Six edge lengths suffice for all four corner denominators.
    ab, ac, ad, bc, bd, cd = (
        np.sqrt(np.einsum("ij,ij->i", v, v)) for v in (a, b, c, b - a, c - a, c - b)
    )
    largest = np.maximum.reduce((ab * ac * ad, ab * bc * bd, ac * bc * cd, ad * bd * cd))
    quality = np.sqrt(2) * volume6 / largest
    if with_shortest:
        return quality, min(edge.min() for edge in (ab, ac, ad, bc, bd, cd))
    return quality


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
        q[block], local_min = _signed_quality(p, with_shortest=True)
        shortest = min(shortest, local_min)
    return q, comm.allreduce(float(shortest), op=MPI.MIN)


def _minimum(comm, q):
    return comm.allreduce(
        float(np.min(np.where(np.isfinite(q), q, -np.inf), initial=np.inf)), op=MPI.MIN
    )


def _facet_constraints(dm, x, labels):
    """Find displacements common to every incident labelled triangle plane.

    Sum n n^T over incident faces. Its null space is the tangent plane on a
    flat patch, a line on a crease, and zero at a corner. Synchronise before
    diagonalisation so a partition boundary cannot hide a crease.
    """
    first, last = dm.getHeightStratum(1)
    faces = []
    for name in labels:
        if dm.hasLabel(name):
            _, points = dm.getLabel(name).convertToSection()
            ids = points.getIndices()
            faces.extend(ids[(first <= ids) & (ids < last)])
    packed = np.zeros((len(x), 6))
    row, col = np.triu_indices(3)
    tri = np.empty((0, 3), dtype=int)
    if faces:
        tri = closure_points(dm, faces, 0) - dm.getDepthStratum(0)[0]
        a, b, c = x[tri].transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        n /= np.linalg.norm(n, axis=1)[:, None]
        np.add.at(packed, tri, (n[:, row] * n[:, col])[:, None, :])
    for start in (0, 3):
        packed[:, start : start + 3], _ = _sum_over_sharers(
            dm, packed[:, start : start + 3]
        )
    surface = np.any(packed, axis=1)
    gram = np.empty((np.count_nonzero(surface), 3, 3))
    gram[:, row, col] = gram[:, col, row] = packed[surface]
    values, vectors = np.linalg.eigh(gram)
    constrained = values > 1.0e-12 * values[:, -1:]
    fixed = np.zeros(len(x), dtype=bool)
    fixed[surface] = constrained[:, 0]
    # Index only the surface rows when projecting a batch of corner gradients.
    index = np.full(len(x), -1, dtype=int)
    index[surface] = np.arange(len(gram))
    tangent = (vectors * (~constrained)[:, None, :]) @ vectors.transpose(0, 2, 1)
    return index, tangent, fixed, tri


def _preserves_facets(tri, before, after):
    """Check each sliding facet against its original plane and winding."""
    for start in range(0, len(tri), 32768):
        block = tri[start : start + 32768]
        a, b, c = before[block].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        displacement = after[block] - before[block]
        drift = np.einsum("ijk,ik->ij", displacement, normal)
        scale = np.max(np.abs(before[block]), axis=(1, 2))
        if not np.all(np.abs(drift) <= 1.0e-12 * scale[:, None]):
            return False
        u, v, w = after[block].transpose(1, 0, 2)
        if not np.all(np.sum(np.cross(v - u, w - u) * normal, axis=1) > 0):
            return False
    return True


def _repair(
    dm, x, cells, bounds, fixed, q, shortest, planes, minimum=0.2, sliding=None
):
    """Weight corner corrections by inverse squared quality and keep the best mesh."""
    comm = dm.comm.tompi4py()
    wall = bounds > 0
    # Even permutations place the active corner first without changing orientation.
    order = np.array([[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]])
    target = minimum + min(0.009, (1.0 - minimum) / 2)
    # Aim beyond the acceptance threshold, but stop pushing corners that
    # already have a small safety margin. Their neighbours can reactivate them.
    active_limit = min(minimum + 0.002, target)
    best_quality = _minimum(comm, q)
    if best_quality > minimum:
        return best_quality
    worst = best_quality
    velocity = np.zeros_like(x)
    best = x.copy()
    # Limit momentum relative to the globally shortest edge so every copy
    # of a shared vertex takes the same bounded step.
    cap = 0.12 * shortest
    # Damped momentum helps when several constraints compete at a vertex.
    # Fixed interfaces can prevent further progress. Use the collective
    # minimum so all ranks stop together, even those without poor cells.
    last_progress = 0
    for iteration in range(1500):
        if best_quality > minimum or iteration - last_progress >= 100:
            break
        ids = cells[q < active_limit]
        pts = x[ids]
        a, b, c = (pts[:, 1:] - pts[:, :1]).transpose(1, 0, 2)
        det = np.sqrt(2) * np.sum(a * np.cross(b, c), axis=1)
        ab, ac, ad, bc, bd, cd = [
            np.linalg.norm(v, axis=1) for v in (a, b, c, b - a, c - a, c - b)
        ]
        prod = np.column_stack((ab * ac * ad, ab * bc * bd, ac * bc * cd, ad * bd * cd))
        scores = det[:, None] / prod
        i, j = np.where(scores < active_limit)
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
        # Project displacements onto box faces or radial cuts.
        for mask, normal in planes:
            on_cut = mask[corners]
            grad[on_cut] -= (grad[on_cut] @ normal)[:, None] * normal
        if sliding is not None:
            index, tangent = sliding
            rows = index[corners]
            on_face = rows >= 0
            grad[on_face] = np.einsum(
                "ijk,ik->ij", tangent[rows[on_face]], grad[on_face]
            )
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
        # A long neighbour can pull a sliver through its opposite face.
        # Give the lowest signed Jacobians priority at shared vertices.
        # The floor only bounds the weight near floating-point zero.
        weight = (target / np.maximum(scores[i, j], np.finfo(float).eps)) ** 2
        np.add.at(delta, corners, corr * weight[:, None, None])
        weights = np.bincount(
            corners.ravel(), weights=np.repeat(weight, 4), minlength=len(x)
        )
        delta, count = _sum_over_sharers(dm, delta)
        if not count:
            break
        weights, _ = _sum_over_sharers(dm, np.repeat(weights[:, None], 3, axis=1))
        moving = weights[:, 0] > 0
        velocity[~moving] = 0
        step = 0.88 * velocity[moving] + 1.25 * delta[moving] / weights[moving]
        # Keep the initial cap for slivers. Allow at most 10% growth per
        # sweep, reducing the limit immediately if the global minimum falls.
        fraction = max(0.12, min(0.45, 6.0 * worst))
        cap = min(1.1 * cap, fraction * shortest)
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
            if worst - best_quality > 1.0e-12:
                last_progress = iteration
            best_quality = worst
            best[:] = x
    x[:] = best
    return best_quality


def _quality_target(
    refinement, smooth, minimum, *, tetrahedral=True, radial_grading=False
):
    """Resolve defaults before running Gmsh, including direct and repair-only requests."""
    refined = refinement is not None and refinement > 0
    if radial_grading and not (tetrahedral and refined and smooth):
        raise ValueError("radial_grading requires a smoothed, refined tetrahedral mesh")
    if minimum is None:
        return 0.2 if tetrahedral and refined and smooth else None
    if not tetrahedral:
        raise ValueError("min_scaled_jacobian requires tetrahedra")
    if not isinstance(minimum, (float, int, np.floating)) or not 0 < minimum < 1:
        raise ValueError("min_scaled_jacobian must be strictly between 0 and 1")
    return float(minimum)


_BOX_PLANES = {
    "Left": (1, 0, 0),
    "Right": (1, 0, 0),
    "Front": (0, 1, 0),
    "Back": (0, 1, 0),
    "Bottom": (0, 0, 1),
    "Top": (0, 0, 1),
}


def _improve_tetrahedra(
    mesh,
    minimum,
    smooth,
    *,
    radii=None,
    radial_grading=False,
    centre=(0.0, 0.0, 0.0),
    sides=None,
    pinned=(),
    slide_on=(),
):
    """Optimise the finest coordinates, or a fresh distributed DM before Mesh setup."""
    fresh = isinstance(mesh, PETSc.DMPlex)
    dm = mesh if fresh else mesh.dm
    comm = dm.comm.tompi4py()
    if not fresh and comm.allreduce(bool(mesh._refinement_left_off_surface), op=MPI.LOR):
        # Reprojecting these vertices would undo the refinement inversion guard.
        return
    radii = radii or {}
    sides = sides or {}
    x = dm.getCoordinatesLocal().array.reshape(-1, 3) - np.asarray(centre)
    cells = _owned_cells(dm)
    bounds = np.zeros(len(x))
    fixed = np.zeros(len(x), dtype=bool)
    planes = []
    cuts = np.zeros(len(x), dtype=int)
    for name in (*radii, *sides, *pinned):
        # A partition may hold a shared vertex without its incident wall face.
        local = np.zeros(len(x), dtype=bool)
        if fresh and dm.hasLabel(name):
            # Visit only the labelled points, never the complete depth strata.
            v0, v1 = dm.getDepthStratum(0)
            f0, f1 = dm.getHeightStratum(1)
            values = dm.getLabel(name).getValueIS()
            for value in values.getIndices() if values else ():
                index = dm.getStratumIS(name, int(value))
                if not index:
                    continue
                ids = index.getIndices()
                local[ids[(ids >= v0) & (ids < v1)] - v0] = True
                faces = ids[(ids >= f0) & (ids < f1)]
                if len(faces):
                    local[closure_points(dm, faces, 0).ravel() - v0] = True
        elif dm.hasLabel(name):
            local[petsc_dm_find_labeled_points_local(dm, name)] = True
        vertices, _ = _flag_on_every_sharer(dm, local)
        if name in radii and radii[name] > 0:
            bounds[vertices] = radii[name]
        elif name in sides:
            cuts[vertices] += 1
            normal = np.asarray(sides[name], dtype=float)
            planes.append((vertices, normal / np.linalg.norm(normal)))
        else:
            fixed |= vertices
    sliding = None
    if slide_on:
        index, tangent, corners, tri = _facet_constraints(dm, x, slide_on)
        sliding = index, tangent
        fixed |= corners
    radial_wall = bounds > 0
    fixed |= cuts > 1
    bounds[fixed] = 0
    q, shortest = _quality(comm, x, cells)
    baseline = _minimum(comm, q)
    if baseline <= 0:
        raise ValueError("Quality optimisation requires positive tetrahedra")
    if smooth:
        del q
        hold = fixed | (cuts > 0)
        if sliding is not None:
            hold |= index >= 0
        _smooth(dm, x, cells, bounds, hold)
        if radial_grading:
            # Radial scaling keeps cuts, segmented seams and axes on their rays.
            interior = ~radial_wall
            graded = x[interior]
            _grade(graded, sorted(radii.values()))
            x[interior] = graded
        q, shortest = _quality(comm, x, cells)
        if _minimum(comm, q) <= 0:
            raise ValueError(
                "Radial grading inverted a tetrahedron. Reduce the base cell size."
            )
    elif baseline > minimum:
        return
    worst = _repair(dm, x, cells, bounds, fixed, q, shortest, planes, minimum, sliding)
    if worst <= minimum:
        if comm.rank == 0:
            warnings.warn(
                f"Tetrahedral repair missed the scaled Jacobian target of {minimum:g}. "
                f"Best minimum including the original mesh is {max(baseline,worst):.5g}.",
                RuntimeWarning,
                stacklevel=3,
            )
        if worst < baseline:
            return
    if sliding is not None:
        before = dm.getCoordinatesLocal().array.reshape(-1, 3)
        valid = _preserves_facets(tri, before, x + centre)
        if not comm.allreduce(valid, op=MPI.LAND):
            if comm.rank == 0:
                warnings.warn(
                    "Quality repair would change a constrained facet. "
                    "Keeping the original mesh.",
                    RuntimeWarning,
                    stacklevel=3,
                )
            return
    if fresh:
        # No field, hierarchy or spatial index exists yet. Mesh will initialise
        # these once, using the corrected coordinates.
        vec = dm.getCoordinatesLocal()
        vec.array.reshape(-1, 3)[:] = x + centre
        dm.setCoordinatesLocal(vec)
        return
    # Called only during construction, before fields or history exist. Keep
    # analytic boundary callbacks and sync the finest hierarchy coordinates.
    with mesh._coord_mutation():
        mesh._deform_mesh(x + centre)
