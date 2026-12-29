r"""
Particle swarm management for Lagrangian tracking.

This module provides particle swarm (point cloud) data structures for
tracking material properties through deformation. Swarms enable Lagrangian
representations of material history, composition, and other quantities
that move with the flow.

**SwarmType** -- PETSc swarm type specification (BASIC or PIC).

**SwarmVariable** -- Variable storing values at particle locations with
mesh-based proxy for use in symbolic expressions.

**IndexSwarmVariable** -- Integer-valued swarm variable for material indexing.

The swarm module integrates with PETSc's DMSwarm for parallel particle
management and provides automatic population, advection, and repopulation
capabilities.

See Also
--------
underworld3.discretisation : Mesh discretisation classes.
underworld3.systems.ddt : Time derivative schemes using swarms.
"""
from posixpath import pardir
import contextlib
import petsc4py.PETSc as PETSc

import numpy as np
import sympy
import h5py
import os
import warnings
import weakref
from typing import Optional, Tuple

import underworld3 as uw
from underworld3.utilities._api_tools import Stateful
from underworld3.utilities._api_tools import uw_object
from underworld3.utilities.mathematical_mixin import MathematicalMixin

import underworld3.timing as timing
from underworld3.discretisation.discretisation_mesh_variables import _mark_made_by, _owned_name

comm = uw.mpi.comm

from enum import Enum


# We can grab this type from the PETSc module
class _ReadOnlyCoordinateSnapshot(np.ndarray):
    """Read-only view returned by the deprecated ``swarm.points`` /
    ``swarm.data`` reads.

    Plain read-only ndarrays refuse writes with numpy's bare
    "assignment destination is read-only" — no pointer to the working
    interfaces. This view carries the guidance (#379 item 1).

    Non-``__setitem__`` mutation routes (``fill``, ``sort``,
    ``np.copyto``, in-place operators, ``out=`` ufuncs) are refused by
    the read-only flag with numpy's own error; when the mesh carries
    units the ``UnitAwareArray`` wrapper likewise stays non-writeable
    but surfaces numpy's message rather than this guidance. Deliberately
    re-enabling ``snapshot.base.flags.writeable`` writes only into the
    DETACHED copy — never the swarm.
    """

    _GUIDANCE = (
        "swarm.points / swarm.data is a read-only snapshot (issue #379): "
        "its writable stack ran collective particle migration per write "
        "and could deadlock in parallel. Write coordinates via "
        "swarm.coords = values (physical units), or "
        "swarm._particle_coordinates.data[...] (model units) — masked "
        "writes are supported inside 'with swarm.migration_control():'."
    )

    def __setitem__(self, key, value):
        raise ValueError(self._GUIDANCE)


def _candidate_ranks(boxes, centroids, coords, n):
    """The first ``n`` ranks a point is offered to, ``(m, n)``, -1 past the end
    of its list. Rank-local: the same for a point on whichever rank holds it.

    A point's list is the ranks whose inflated domain box
    (``Mesh._get_domain_boxes``) contains it, nearest domain centroid first:
    the only ranks whose domain can contain it. A point in no box (outside the
    mesh by more than a cell) is offered to its nearest centroid only, where it
    is left, as before. A rank with no cells has an empty box and no finite
    centroid, so it is never offered a point."""
    lo, hi = boxes
    coords = np.asarray(coords, dtype=float).reshape(-1, lo.shape[1])
    out = np.full((len(coords), n), -1, dtype=np.int64)
    for s in range(0, len(coords), 4096):
        X = coords[s:s + 4096]
        inside = np.all((X[:, None, :] >= lo[None]) & (X[:, None, :] <= hi[None]), axis=2)
        d = np.linalg.norm(X[:, None, :] - centroids[None], axis=2)
        nearest = np.argmin(d, axis=1)
        d = np.where(inside, d, np.inf)
        order = np.argsort(d, axis=1, kind="stable")[:, :n]
        ok = np.isfinite(np.take_along_axis(d, order, axis=1))
        block = np.where(ok, order, -1)
        none = ~inside.any(axis=1)
        block[none] = -1
        block[none, 0] = nearest[none]
        out[s:s + 4096] = block
    return out


def _coordinate_row_keys(coords):
    """One opaque key per coordinate row, for exact set membership.

    Used by :meth:`Swarm.migrate` to remember which points a rank has already
    claimed, so the round loop does not reclassify them. The identity has to be
    the coordinate rather than the index: ``dm.migrate`` does not preserve the
    local ordering, so an index from the previous round refers to a different
    particle after the move.

    The comparison is on the exact bit pattern, so this matches only points
    whose coordinates are identical — which is what migration produces, since
    it moves values without touching them.
    """

    a = np.ascontiguousarray(coords, dtype=np.float64)

    return a.view(np.dtype((np.void, a.dtype.itemsize * a.shape[1]))).reshape(-1)


class SwarmType(Enum):
    """
    PETSc swarm type specification.

    Determines how particles are managed by PETSc's DMSwarm infrastructure.

    Attributes
    ----------
    DMSWARM_BASIC : int
        Basic point cloud without mesh association.
    DMSWARM_PIC : int
        Particle-in-cell mode with automatic mesh cell tracking.
        Particles are migrated between MPI ranks as they move across
        cell boundaries.
    """

    DMSWARM_BASIC = 0
    DMSWARM_PIC = 1


# Note - much of the setup is necessarily the same as the MeshVariable
# and the duplication should be removed.

from underworld3.utilities.dimensionality_mixin import DimensionalityMixin


#: Which sampling rules each proxy target can offer. ``proxy_location`` chooses
#: WHERE the assembler reads the particle data; ``proxy_sampling`` chooses WHAT
#: it reads there. The two axes are not fully independent: a per-cell
#: least-squares fit is a reconstruction by construction, and the Voronoi share
#: needs the cell-major integration-point layout to restrict itself to a cell.
_PROXY_SAMPLING_BY_LOCATION = {
    "nodes": ("reconstruct", "project"),
    "integration_points": ("reconstruct", "share"),
    "cells": ("reconstruct",),
}

#: ``"nearest"`` is deliberately absent above. Reading one particle's value
#: whole is the MATERIAL mapping, and a material is an
#: :class:`IndexSwarmVariable` — it carries the label, presents one level set
#: per material, and lets the properties be blended by that partition of unity.
#: Carrying a property field directly on the particles and sampling it is the
#: route this does not offer: it puts the constitutive relationship on the
#: particles, where the solver cannot reach the pieces it needs.
_NO_HAND_ROLLED_MATERIALS = (
    "a nearest-particle read is the material mapping, and a material is an "
    "IndexSwarmVariable: it carries the label, presents one level set per "
    "material, and blends the properties through that partition of unity "
    "(see createMask). Building the property field itself on the particles is "
    "deliberately not offered — the solver needs the constitutive law, not a "
    "sampled answer to it."
)

_PROXY_SAMPLING_WHY = {
    ("nodes", "nearest"): _NO_HAND_ROLLED_MATERIALS,
    ("integration_points", "nearest"): _NO_HAND_ROLLED_MATERIALS,
    ("cells", "nearest"): _NO_HAND_ROLLED_MATERIALS,
    ("cells", "share"): (
        "a 'cells' proxy already uses every particle in the cell, by fitting "
        "them. The share is the integration-point equivalent: use "
        "proxy_location='integration_points'."
    ),
    ("nodes", "share"): (
        "the share partitions a cell between its integration points, and a "
        "NODE is shared between cells, so there is no cell to restrict to. Use "
        "proxy_location='integration_points'."
    ),
}


def _validate_proxy_sampling(proxy_location, proxy_sampling):
    """Check a (location, sampling) pair and return the sampling rule.

    Raises rather than silently ignoring an unavailable combination: a
    material mapping that quietly did something other than what was asked is
    exactly the failure this machinery exists to prevent.
    """
    allowed = _PROXY_SAMPLING_BY_LOCATION.get(proxy_location)
    if allowed is None:
        raise ValueError(
            "proxy_location must be 'nodes', 'integration_points' or 'cells', "
            f"not {proxy_location!r}"
        )
    if proxy_sampling in allowed:
        return proxy_sampling
    if proxy_sampling not in ("reconstruct", "nearest", "share", "project"):
        raise ValueError(
            "proxy_sampling must be 'reconstruct', 'project', 'nearest' or 'share', "
            f"not {proxy_sampling!r}"
        )
    why = _PROXY_SAMPLING_WHY.get((proxy_location, proxy_sampling), "")
    raise ValueError(
        f"proxy_sampling={proxy_sampling!r} is not available for "
        f"proxy_location={proxy_location!r} (offered: {', '.join(allowed)})"
        + (" — " + why if why else "")
    )


def _validate_index_proxy_sampling(proxy_location, proxy_sampling):
    """Resolve ``proxy_sampling`` for a level-set (index) variable.

    The level sets of an :class:`IndexSwarmVariable` are built differently at
    each target — a distance-weighted nodal fill, a per-cell least-squares
    fraction, or a direct read at the integration points — so the sampling
    axis only opens up for the last of those. ``None`` means "the sensible
    one for this location".
    """
    if proxy_location not in _PROXY_SAMPLING_BY_LOCATION:
        raise ValueError(
            "proxy_location must be 'nodes', 'integration_points' or 'cells', "
            f"not {proxy_location!r}"
        )
    if proxy_location != "integration_points":
        if proxy_sampling not in (None, "reconstruct"):
            raise ValueError(
                f"proxy_sampling={proxy_sampling!r} is only available for "
                "proxy_location='integration_points'. A 'nodes' level set is a "
                "distance-weighted fill and a 'cells' level set is a "
                "least-squares fraction; neither takes a sampling rule."
            )
        return "reconstruct"
    if proxy_sampling is None:
        return "nearest"
    if proxy_sampling not in ("nearest", "share"):
        raise ValueError(
            "proxy_sampling for an IndexSwarmVariable at the integration points "
            f"must be 'nearest' (a material label, sharp) or 'share' (material "
            f"fractions from every particle), not {proxy_sampling!r}"
        )
    return proxy_sampling


def _read_failure(err, *paths):
    """The message and class for a saved file that could not be read, to agree
    over the ranks. A built-in class is kept (it takes the message alone); any
    other becomes a RuntimeError naming it."""
    names = ", ".join(os.path.abspath(p) for p in paths)
    message = f"cannot read {names}: {type(err).__name__}: {err}"
    error = type(err) if type(err).__module__ == "builtins" else RuntimeError
    try:
        error(message)
    except Exception:
        error = RuntimeError
    return message, error


def _proxy_scalar_in_model_units(value, target_units, what, meaning):
    """A proxy option (``proxy_empty``, ``proxy_empty_radius``) in the model
    units the proxy is compared in. A plain number is taken as already in
    model units. A quantity must carry the dimension of ``target_units`` (the
    variable's units, or a length); it is converted to them and
    non-dimensionalised. A quantity of another dimension, or one given where
    the target has no units, is refused."""
    if value is None:
        return None
    q = getattr(value, "_pint_qty", None)
    if q is None and hasattr(value, "magnitude") and hasattr(value, "dimensionality"):
        q = value
    if q is None:
        return float(value)
    from underworld3.scaling import units as ureg
    if not uw.get_default_model().has_units():
        raise ValueError(
            f"{what} is given with units ({q.units}), but the model has no reference "
            f"quantities, so it has no units to read them in: give {what} as a plain "
            f"number in model units, or set the model's reference quantities")
    if target_units is None:
        raise ValueError(
            f"{what} is given with units ({q.units}), but the variable has none: give "
            f"{what} as a plain number in model units, or give the variable units")
    target = ureg.Quantity(1.0, str(target_units))
    if q.dimensionality != target.dimensionality:
        raise ValueError(
            f"{what} must be in {meaning} ({target.units}, dimension {target.dimensionality}), "
            f"not {q.units} (dimension {q.dimensionality})")
    nd = uw.non_dimensionalise(q.to(target.units))
    nd = getattr(nd, "magnitude", getattr(nd, "value", nd))
    return float(nd)


def _coordinates_problem(points, cdim):
    """(message, class) when ``points`` is not an ``(n, cdim)`` numpy array,
    else ``(None, None)``: the add methods' input check, as a verdict that
    can be agreed over the ranks."""
    if not isinstance(points, np.ndarray):
        return "'coordinateArray' must be provided as a numpy array", TypeError
    if not len(points.shape) == 2:
        return "The 'coordinateArray' is expected to be two dimensional.", ValueError
    if not points.shape[1] == cdim:
        return (
            "The 'coordinateArray' must have shape (n, cdim), where 'n' is the "
            "number of particles to add, and 'cdim' is the embedding (coordinate) "
            f"dimensionality of the supporting mesh ({cdim}); got shape {points.shape}. "
            "A rank adding no particle passes np.zeros((0, cdim))."
        ), ValueError
    return None, None


class SwarmVariable(DimensionalityMixin, MathematicalMixin, Stateful, uw_object):
    r"""
    Variable supported by a particle swarm (point cloud).

    A SwarmVariable stores values at discrete particle locations and provides
    a mesh-based proxy representation for use in symbolic expressions. This
    enables Lagrangian tracking of material properties through deformation.

    Collective: every rank creates the variable, together, before the swarm
    holds particles, because the swarm's fields must match on every rank and
    the "already populated" refusal is agreed over the ranks.

    Parameters
    ----------
    name : str
        Identifier for this variable (must be unique within the swarm).
    swarm : Swarm
        The supporting particle swarm.
    size : int or tuple, optional
        Shape specification: int for vectors, tuple for matrices.
        If None, inferred from ``vtype``.
    vtype : VarType, optional
        Variable type (SCALAR, VECTOR, TENSOR, SYM_TENSOR, MATRIX).
        If None, inferred from ``size``.
    dtype : type, default=float
        Data type for storage (float or int).
    proxy_location : {"nodes", "integration_points", "cells"}, default="nodes"
        Where the proxy lives. ``"nodes"``: a nodal mesh variable of
        ``proxy_degree`` / ``proxy_continuous``, reconstructed from the
        particles at its nodes and interpolated by the basis wherever the
        weak form reads it. ``"integration_points"``: an
        :class:`~underworld3.discretisation.IntegrationPointVariable`
        reconstructed from the nearest particles at every integration point
        and read there directly, with no second interpolation (the
        Ellipsis / Underworld PIC-LIP mapping); a material interface keeps
        its sub-cell position, and the proxy has no gradient of its own: a
        derivative of its symbol in a WEAK FORM is refused (see ``"cells"``
        below for the remedy), while ``uw.function.evaluate`` of the same
        derivative answers by fitting the values per cell first.
        ``proxy_degree`` / ``proxy_continuous`` are ignored in that case. ``"cells"``: a discontinuous mesh variable
        of ``proxy_degree`` holding, in every cell, the least-squares
        polynomial through the particles that cell holds (a thin cell takes
        a linear fit to the particles nearest its centroid, an empty cell
        keeps its previous value). THIS is the target to choose when a solve
        needs a gradient: the level sets are polynomials, so they
        differentiate directly in a weak form, with no projection solve
        (degree 2 recovers the gradient of a quadratic particle field to
        2e-7). Exact for
        polynomial particle fields up to ``proxy_degree``, integrated exactly
        by the default rule, sharp at cell edges, with a gradient, and no
        neighbour search across ranks; see
        :class:`~underworld3.utilities.cell_polynomial_projection.CellPolynomialProjector`.
        ``proxy_continuous`` is ignored (the proxy is discontinuous).
    proxy_degree : int, default=1
        Polynomial degree for the mesh proxy variable.
    proxy_continuous : bool, default=True
        Whether the proxy uses continuous (True) or discontinuous (False)
        interpolation.
    proxy_sampling : {"reconstruct", "share"}, default="reconstruct"
        How the particle values become a value at each proxy point.
        ``proxy_location`` says *where* the assembler reads; this says *what*
        it reads there.

        - ``"reconstruct"``: a weighted fit over the ``nnn`` nearest
          particles, exact for linear fields. What a smooth field wants.
        - ``"project"``: ``proxy_location="nodes"`` only. The lumped
          projection: every particle adds its value times its cell's basis
          functions, and its basis functions alone, into two nodal fields;
          the mesh's own assembly sums them across ranks (no particle
          exchange, no neighbour search); each node is the ratio, a weighted
          mean of the particles in the cells around it, bounded by their
          values and independent of the partition up to round-off. On a mesh
          split along a fault, a particle reaches only its own cell's nodes,
          so each side keeps its own value at the split. Continuous P1
          only (``proxy_degree=1``, ``proxy_continuous=True``): the bound
          rests on a non-negative basis. The
          proxy's own field carries no constrained (Dirichlet) dofs; one that
          did would keep its rank's partial sum there, since the assembly
          sums only the free dofs.
        - ``"share"``: the mean over the particles this point speaks for —
          those whose nearest integration point *within their own cell* is
          this one (the cell-restricted Voronoi share). Every particle reaches
          the assembly, weighted by the sub-region it represents, which is
          what a HISTORY wants: stress, damage, accumulated strain, anything
          whose value was earned by being advected. Requires
          ``proxy_location="integration_points"``.

        There is no nearest-particle option here. Sampling one particle's
        value whole is the *material* mapping, and materials are built from
        :class:`IndexSwarmVariable`, which carries the label and presents one
        level set per material for the properties to be blended by. Putting a
        property field on the particles and sampling it hands the solver an
        answer where it needs a constitutive law, so it is not offered.

        ``"cells"`` fits a polynomial per cell and takes ``"reconstruct"``
        only; ``"share"`` needs the cell-major integration-point layout. An
        unavailable combination raises rather than being quietly ignored.
    proxy_empty : float, optional
        ``proxy_location="cells"`` or ``"nodes"``: the default value the
        proxy takes where there are no particles (any value: zero for a
        damage that is absent there, a background value otherwise). For
        cells: the value of a
        cell that holds no particles (and of every cell on a rank that holds
        none). For nodes (with ``proxy_empty_radius``): the value of a node
        with no particle within that distance (and of every node on a rank
        that holds none); the others reconstruct from their nearest particles
        as usual. By default an
        empty cell keeps its previous fit, which is right for a swarm that fills
        the mesh and is momentarily thin. A SPARSE swarm, seeded only where a
        field is non-zero (damage made along a fault, say), states the value
        that absence means: ``proxy_empty=0.0``. A cell with particles but too
        few for its own fit still takes the patch fit to its nearest particles.
    proxy_min_weight : float, optional
        ``proxy_sampling="project"`` only: a node whose summed basis weight
        (the particles' P1 basis values there, over every cell touching it) is
        at or below this counts as having no particles and takes
        ``proxy_empty`` (or keeps its value if none is given). Default 0: any
        particle in a touching cell counts. A small floor keeps a lone particle
        in the far corner of a cell from setting a node by itself.
    proxy_order : {0, 1}, default=1
        ``proxy_location="nodes"``: the reconstruction's order. ``1`` (the
        default) reproduces linear fields exactly, and its affine tail can
        extrapolate past the neighbouring values where the field steps
        sharply. A node whose fit would amplify its particles' values by more
        than ``rbf_stencil.PROXY_AMPLIFICATION_LIMIT`` (10; the sum of the
        magnitudes of its weights: a node outside its particles, in a corner
        the flow emptied) is refitted on a wider stencil, or else takes the
        bounded weights of order 0; every other node keeps the linear fit.
        The limit stops runaway values, not overshoot: a node within it can
        still lie up to 4.5 times its neighbours' spread outside their
        range, and the ordinary overshoot at a sharp interface is
        unchanged. A field that must stay in range (a thickness, damage)
        needs ``proxy_order=0`` or ``proxy_sampling="project"`` (a lumped
        weighted mean, with ``proxy_degree=1``). ``0``, bounded Shepard
        weights, keeps every node within its neighbours' range: what a
        history field (damage, accumulated strain) wants, as
        ``Swarm.repopulate`` uses for new particles. Any other
        ``proxy_location`` refuses ``proxy_order=0``.
    proxy_empty_radius : float, optional
        ``proxy_location="nodes"`` with ``proxy_empty``: the distance (model
        units) beyond which a node counts as having no particles. About one
        cell keeps the field's edge where the particles end. The reconstruction
        then also uses the shadow particles, those of neighbour ranks within
        twice this distance of the rank's nodes, so a node at a rank seam sees
        the particles on both sides of it, and the proxy does not depend on
        how the mesh is split. The exchange is meant for a sparse swarm: each
        rank receives the particles within twice the radius of its part of
        the mesh, a share that grows as the parts shrink, so a dense swarm
        pays for it on every refresh. Each node reads only the particles
        within the radius: with its whole stencil inside, the fit; with
        fewer inside, their bounded inverse-distance mean; with none, the
        stated value. The proxy is therefore the same however the mesh is
        split. Where a node's stencil crosses the radius (at a band's edge,
        or as particles move) it changes from the fit to the mean, and its
        value can step there while staying within its particles' values.
    varsymbol : str, optional
        LaTeX symbol for display. Defaults to ``name``.
    rebuild_on_cycle : bool, default=True
        No effect. Retained for backward compatibility with the removed
        particle-recycling (streak swarm) feature.
    units : str or pint.Unit, optional
        Physical units for this variable (e.g., 'kelvin', 'Pa').
        Requires reference quantities to be set on the model.

    See Also
    --------
    MeshVariable : Variable supported by mesh nodes.
    Swarm : Container for particle locations.

    Examples
    --------
    Create a temperature field on a swarm:

    >>> swarm = uw.swarm.Swarm(mesh)
    >>> T = swarm.add_variable("T", size=1, vtype=uw.VarType.SCALAR)
    >>> T.data[:] = 1600.0  # Set initial temperature

    Create a velocity field:

    >>> v = swarm.add_variable("v", size=mesh.dim, vtype=uw.VarType.VECTOR)

    Notes
    -----
    SwarmVariables are essential for tracking material properties that
    advect with the flow. The mesh proxy enables their use in finite
    element formulations while particle storage preserves Lagrangian
    history.
    """

    @timing.routine_timer_decorator
    def __init__(
        self,
        name,
        swarm,
        size=None,  # only needed if MATRIX type
        vtype=None,
        dtype=float,
        proxy_degree=1,
        proxy_continuous=True,
        proxy_location="nodes",
        proxy_sampling="reconstruct",
        proxy_empty=None,
        proxy_empty_radius=None,
        proxy_order=1,
        proxy_min_weight=None,
        _register=True,
        _proxy=True,
        varsymbol=None,
        rebuild_on_cycle=True,
        units=None,
        units_backend=None,
    ):
        if name in swarm.vars.keys():
            raise ValueError("Variable with name {} already exists on swarm.".format(name))

        import re
        import sympy
        import math

        if varsymbol is None:
            varsymbol = name

        self.name = name
        self.clean_name = re.sub(r"[^a-zA-Z0-9_]", "", name)
        self.symbol = varsymbol

        self._swarm_ref = weakref.ref(swarm)
        self.shape = size

        mesh = swarm.mesh

        if vtype == None:
            # Note: on a cd-1 mesh (dim < cdim, e.g. SphericalManifold),
            # vector fields are stored with ``cdim`` components in the
            # embedded coordinate space (tangent-constrained 3-vectors
            # on a 2-manifold) and the SwarmVariable coord cache is
            # built with size == mesh.cdim. We accept either dim or
            # cdim as a vector match; on volume meshes dim == cdim so
            # the two branches coincide.
            if isinstance(size, int) and size == 1:
                vtype = uw.VarType.SCALAR
            elif isinstance(size, int) and (size == mesh.dim or size == mesh.cdim):
                vtype = uw.VarType.VECTOR
            elif isinstance(size, tuple):
                if (
                    (size[0] == mesh.dim and size[1] == mesh.dim)
                    or (size[0] == mesh.cdim and size[1] == mesh.cdim)
                ):
                    vtype = uw.VarType.TENSOR
                else:
                    vtype = uw.VarType.MATRIX
            else:
                raise ValueError(
                    "Unable to infer variable type from `num_components`. Please explicitly set the `vtype` parameter."
                )

        self.vtype = vtype

        # Store unit metadata for variable
        # Convert string units to Pint Unit objects for consistency with MeshVariable
        if units is not None:
            from underworld3.function.quantities import _refuse_a_field_in_an_offset_unit
            _refuse_a_field_in_an_offset_unit(units, f"swarm variable {name!r}")
            if isinstance(units, str):
                # Parse string units to Pint Unit object
                # uw.units('K') returns a Quantity (1 kelvin), so we extract .units to get the Unit
                self._units = uw.units(units).units
            elif hasattr(units, "dimensionality"):
                # Already a pint.Unit object
                self._units = units
            else:
                # Fallback: store as-is (shouldn't happen)
                self._units = units

            # units_backend parameter is deprecated - Pint is the only supported backend
            if units_backend is not None and units_backend != "pint":
                raise ValueError(
                    f"Unknown units backend: {units_backend}. Only 'pint' is supported."
                )
        else:
            self._units = None

        # STRICT UNITS MODE CHECK
        # Enforce units-scales contract: variables with units require reference quantities
        if units is not None:
            model = uw.get_default_model()

            # Check if strict mode is enabled
            if uw.is_strict_units_active() and not model.has_units():
                raise ValueError(
                    f"Strict units mode: Cannot create swarm variable '{name}' with units='{units}' "
                    f"when model has no reference quantities.\n\n"
                    f"Options:\n"
                    f"  1. Set reference quantities FIRST:\n"
                    f"     model = uw.get_default_model()\n"
                    f"     model.set_reference_quantities(\n"
                    f"         domain_depth=uw.quantity(1000, 'km'),\n"
                    f"         plate_velocity=uw.quantity(5, 'cm/year')\n"
                    f"     )\n\n"
                    f"  2. Remove units parameter (use plain numbers):\n"
                    f"     swarm.add_variable('{name}', ...)  # No units\n\n"
                    f"  3. Disable strict mode (not recommended):\n"
                    f"     uw.use_strict_units(False)\n"
                )

            # If not strict mode and no reference quantities, warn as before
            if not model.has_units():
                warnings.warn(
                    f"\nSwarm variable '{name}' has units '{units}' but no reference quantities are set.\n"
                    f"Call model.set_reference_quantities() before creating variables with units.\n"
                    f"Variable will use scaling_coefficient=1.0, which may lead to poor numerical conditioning.\n"
                    f"Consider enabling strict mode: uw.use_strict_units(True)",
                    UserWarning
                )

        if not isinstance(vtype, uw.VarType):
            raise ValueError(
                "'vtype' must be an instance of 'Variable_Type', for example `underworld.VarType.SCALAR`."
            )

        if vtype == uw.VarType.SCALAR:
            self.num_components = 1
            self.shape = (1, 1)
            self.cpt_map = 0
        elif vtype == uw.VarType.VECTOR:
            # On manifold meshes (dim != cdim) coordinate-like vector
            # fields carry cdim components in the embedding space. Honor
            # the explicitly supplied size when it matches cdim; default
            # to mesh.dim otherwise. On volume meshes the two coincide.
            if isinstance(size, int) and size == mesh.cdim:
                self.num_components = mesh.cdim
                self.shape = (1, mesh.cdim)
                self.cpt_map = tuple(range(0, mesh.cdim))
            else:
                self.num_components = mesh.dim
                self.shape = (1, mesh.dim)
                self.cpt_map = tuple(range(0, mesh.dim))
        elif vtype == uw.VarType.TENSOR:
            self.num_components = mesh.dim * mesh.dim
            self.shape = (mesh.dim, mesh.dim)
        elif vtype == uw.VarType.SYM_TENSOR:
            self.num_components = math.comb(mesh.dim + 1, 2)
            self.shape = (mesh.dim, mesh.dim)
        elif vtype == uw.VarType.MATRIX:
            self.num_components = self.shape[0] * self.shape[1]

        self._data_container = np.empty(self.shape, dtype=object)

        if (dtype == float) or (dtype == "float") or (dtype == np.float64):
            self.dtype = float
            petsc_type = PETSc.ScalarType
        elif (dtype == int) or (dtype == "int") or (dtype == np.int32) or (dtype == np.int64):
            self.dtype = int
            petsc_type = PETSc.IntType
        else:
            raise TypeError(
                f"Provided dtype={dtype} is not supported. Supported types are 'int' and 'float'."
            )
        self._petsc_dtype = petsc_type

        if _register:
            # Check if swarm is already populated - PETSc doesn't allow registering
            # new fields after DMSwarmFinalizeFieldRegister() has been called
            # agreed over the ranks: the count is rank-local and the next step collective
            problem = None
            if self.swarm.local_size > 0:
                problem = (
                    f"Cannot add variable '{name}' to swarm: swarm is already populated "
                    f"with {self.swarm.local_size} particles. Variables must be created "
                    f"before calling swarm.populate() or any other operation that adds particles.\n"
                    f"\nCorrect usage:\n"
                    f"  swarm = uw.swarm.Swarm(mesh)\n"
                    f"  variable = swarm.add_variable('{name}', {size})  # Create variables first\n"
                    f"  swarm.populate(fill_param=3)  # Then populate with particles"
                )
            if getattr(self.swarm, "_building", False):
                # the swarm's own variables, made in Swarm.__init__ before any
                # rank can hold a particle: no agreement, so that building a
                # swarm stays free of communication
                if problem is not None:
                    raise RuntimeError(problem)
            else:
                uw.mpi.collective_raise(problem)

            self.swarm.dm.registerField(self.clean_name, self.num_components, dtype=petsc_type)

        self._data = None
        self._cached_data = None
        # add to swarms dict

        self.swarm._vars[self.clean_name] = self

        # Initialize proxy flags first before creating proxy variable
        self._updating_proxy = False  # Flag to prevent recursive proxy updates
        self._proxy_stale = True  # Flag to track if proxy needs updating (lazy evaluation)

        # proxy variable
        self._proxy = _proxy
        self._vtype = vtype
        self._proxy_degree = proxy_degree
        self._proxy_continuous = proxy_continuous
        if proxy_location not in ("nodes", "integration_points", "cells"):
            raise ValueError(
                "proxy_location must be 'nodes', 'integration_points' or 'cells', "
                f"not {proxy_location!r}"
            )
        self._cell_projector = None
        self._proxy_location = proxy_location
        self._proxy_sampling = _validate_proxy_sampling(proxy_location, proxy_sampling)
        if proxy_empty is not None and proxy_location == "integration_points":
            raise ValueError(
                "proxy_empty is available for proxy_location='cells' and 'nodes' "
                f"(not {proxy_location!r})"
            )
        if (proxy_empty is not None and proxy_location == "nodes" and proxy_empty_radius is None
                and proxy_sampling != "project"):
            raise ValueError(
                "proxy_empty with proxy_location='nodes' needs proxy_empty_radius: a node "
                "with no particle within it takes proxy_empty"
            )
        if proxy_empty_radius is not None and (proxy_empty is None or proxy_location != "nodes"
                                               or proxy_sampling == "project"):
            raise ValueError("proxy_empty_radius goes with proxy_empty and proxy_location='nodes' "
                             "(reconstruct); a projection's support is the particles' cells")
        if proxy_min_weight is not None and proxy_sampling != "project":
            raise ValueError("proxy_min_weight goes with proxy_sampling='project'")
        if proxy_sampling == "project" and (proxy_degree != 1 or not proxy_continuous):
            raise ValueError(
                "proxy_sampling='project' needs a continuous P1 proxy (proxy_degree=1, "
                f"proxy_continuous=True; not {proxy_degree!r}, {proxy_continuous!r}): the "
                "projection is a ratio of basis-weighted sums, bounded only where the basis "
                "is non-negative, as the P1 basis is; a higher-order basis goes negative and "
                "the ratio can take any value")
        self._proxy_min_weight = 0.0 if proxy_min_weight is None else float(proxy_min_weight)
        proxy_empty = _proxy_scalar_in_model_units(
            proxy_empty, getattr(self, "_units", None), "proxy_empty",
            "the variable's units")
        proxy_empty_radius = _proxy_scalar_in_model_units(
            proxy_empty_radius, "meter", "proxy_empty_radius", "a length")
        if proxy_empty_radius is not None and not proxy_empty_radius > 0:
            raise ValueError(f"proxy_empty_radius must be positive, not {proxy_empty_radius!r}")
        self._proxy_empty = proxy_empty
        self._proxy_empty_radius = proxy_empty_radius
        if proxy_order not in (0, 1):
            raise ValueError(f"proxy_order must be 0 or 1, not {proxy_order!r}")
        if proxy_order != 1 and proxy_sampling == "project":
            raise ValueError(
                f"proxy_order={proxy_order!r} does not apply to proxy_sampling='project': the "
                "projection is a weighted mean, bounded already, with no order to choose")
        if proxy_order != 1 and proxy_location != "nodes":
            raise ValueError(
                f"proxy_order={proxy_order!r} applies to proxy_location='nodes' only "
                f"(not {proxy_location!r}): it is the order of the nodal reconstruction"
            )
        self._proxy_order = proxy_order
        self._create_proxy_variable()

        # Inert: kept for backward compatibility with the removed
        # particle-recycling (streak swarm) feature.
        self._rebuild_on_cycle = rebuild_on_cycle
        self._register = _register

        from collections import namedtuple

        SwarmVariable_ij = namedtuple("SwarmVariable_ij", ["data", "sym"])

        if self._proxy:
            for i in range(0, self.shape[0]):
                for j in range(0, self.shape[1]):
                    self._data_container[i, j] = SwarmVariable_ij(
                        data=f"SwarmVariable[...].data is only available within mesh.access() context",
                        sym=self.sym[i, j],
                    )

        # Initialize DimensionalityMixin
        DimensionalityMixin.__init__(self)

        super().__init__()

        # Array interface now unified using NDArray_With_Callback (no legacy/enhanced split)
        self._array_cache = None
        self._flat_data_cache = None

        # Register with default model for orchestration
        uw.get_default_model()._register_variable(self.name, self)

        return

    @property
    def units(self):
        """Return the units associated with this variable."""
        return self._units

    @units.setter
    def units(self, value):
        """Set the units for this variable."""
        from underworld3.function.quantities import _refuse_a_field_in_an_offset_unit
        _refuse_a_field_in_an_offset_unit(value, f"swarm variable {self.name!r}")
        # Convert string units to Pint Unit objects for consistency
        if value is not None and isinstance(value, str):
            self._units = uw.units(value).units
        else:
            self._units = value

    @property
    def has_units(self):
        """Check if this variable has units."""
        return self._units is not None

    def _create_canonical_data_array(self, initial_data=None):
        """
        Create the single canonical data array with PETSc synchronization.
        This is the ONLY method that creates arrays with PETSc callbacks.

        Returns data in shape (-1, num_components) using pack_raw/unpack_raw methods.

        Parameters
        ----------
        initial_data : numpy.ndarray, optional
            Initial data for the array. If None, fetches current data from PETSc.

        Returns
        -------
        NDArray_With_Callback
            Canonical array object with callback for automatic PETSc synchronization
        """
        if initial_data is None:
            # Use unpack_raw to get flat format (-1, num_components)
            initial_data = self.unpack_raw_data_from_petsc(squeeze=False)

            # Handle case where unpack returns None (swarm not initialized)
            if initial_data is None:
                initial_data = np.zeros(
                    (0, self.num_components), dtype=self._petsc_dtype
                )

        # Create NDArray_With_Callback for flat data
        array_obj = uw.utilities.NDArray_With_Callback(
            initial_data,
            owner=self,
            disable_inplace_operators=False,  # Allow operations like existing arrays
        )

        # Single canonical callback for PETSc synchronization. The
        # add_canonical_callback dispatch guarantees `array` IS the canonical
        # storage (views resolved to it, fancy-index copies skipped), so the
        # pack below always covers every local particle — never a
        # partition-dependent subset (#376).
        def canonical_data_callback(array, change_context):
            """ONLY callback that handles PETSc synchronization - prevents conflicts"""
            # Resolve the variable through the owner weakref (like the mesh
            # callback) rather than closing over self: the callback list
            # lives on the canonical array, so a strong self-capture here
            # would be a var <-> array reference cycle.
            var = array.owner
            if var is None:
                # Array outlived its variable (teardown / swarm rebuild)
                return

            # Only act on data-changing operations
            data_changed = change_context.get("data_has_changed", True)
            if not data_changed:
                return

            # While migration is suppressed, DEFER the PETSc pack rather than
            # discarding the write: the DMSwarm layout may be mid-change, so
            # packing now could corrupt it, but the user's values must survive
            # in the canonical array. They are flushed to PETSc by
            # Swarm._flush_pending_petsc_sync() when the migration-control
            # context exits (SWARM-04: previously these writes were silently
            # lost — nothing re-packed, and migrate()'s trailing invalidation
            # destroyed the only copy).
            if getattr(var.swarm, "_migration_disabled", False):
                var.swarm._pending_petsc_sync.add(var.clean_name)
                return

            # STEP 1: Ensure array has correct canonical shape before PETSc sync
            canonical_array = np.atleast_2d(array)
            if canonical_array.shape != (array.shape[0], var.num_components):
                # Reshape to canonical format: (-1, num_components)
                canonical_array = canonical_array.reshape(-1, var.num_components)

            # STEP 1: Sync to PETSc using established method with correct shape
            var.pack_raw_data_to_petsc(canonical_array)

            # Coordinate writes may strand particles on the wrong rank. Mark
            # the swarm for DEFERRED migration — migrate() itself is
            # collective and must not run from a per-write callback (ranks
            # write unevenly → deadlock). The migration happens at the next
            # collective point: migration-control context exit or solve entry
            # (SWARM-03; the class docstring's automatic-migration promise).
            if getattr(var.swarm, "_coord_var", None) is var:
                var.swarm._needs_migration = True

            # STEP 2: Handle variable-specific updates (like IndexSwarmVariable proxy marking)
            if hasattr(var, "_on_data_changed"):
                var._on_data_changed()

        # Register through the central view/copy guard
        array_obj.add_canonical_callback(canonical_data_callback)
        return array_obj

    def _deferred_canonical_flush(self):
        """Rank-local flush target for ``uw.synchronised_array_update``.

        Re-resolves the LIVE canonical at flush time: migration inside the
        context invalidates and rebuilds it, and flushing a pinned
        pre-migration array would resurrect stale values. (A migrate()
        issued inside the context forfeits unflushed writes made before
        it — the flush stays consistent with the post-migration layout.)
        """
        from underworld3.utilities.nd_array_callback import fire_canonical_callbacks

        fire_canonical_callbacks(self.data)

    def _create_array_view(self):
        """
        Create array view of canonical data using appropriate conversion strategy.

        Strategy depends on variable complexity:
        - Scalars/Vectors: Simple reshape operations
        - 2D+ Tensors: Complex pack/unpack operations

        Returns
        -------
        ArrayView
            Array-like object that delegates changes back to canonical data
        """
        if self._is_simple_variable():
            return self._create_simple_array_view()
        else:
            return self._create_tensor_array_view()

    def _is_simple_variable(self):
        """Check if this is a simple scalar/vector variable (not a complex tensor)"""
        return len(self.shape) <= 1 or (len(self.shape) == 2 and self.shape[1] == 1)

    def _create_simple_array_view(self):
        """Array view for scalars/vectors using simple reshape operations"""
        import numpy as np

        class SimpleSwarmArrayView:
            def __init__(self, parent_var):
                self.parent = parent_var

            def _get_array_data(self):
                # Simple reshape: (-1, num_components) -> (N, a, b)
                data = self.parent.data
                # For simple variables, reshape to (N, a, b) format
                reshaped = data.reshape(data.shape[0], *self.parent.shape)

                # Apply dimensionalization if needed
                import underworld3 as uw
                from .utilities.unit_aware_array import UnitAwareArray

                # Check if variable has units and model has reference quantities
                model = uw.get_default_model()
                has_units = hasattr(self.parent, "units") and self.parent.units is not None

                if has_units and model.has_units():
                    # Variable has units - wrap with UnitAwareArray
                    from .scaling import units as ureg
                    var_units = self.parent.units
                    if isinstance(var_units, str):
                        var_units = ureg(var_units)

                    # If ND scaling is active, data is non-dimensional and needs dimensionalization
                    if uw.is_nondimensional_scaling_active():
                        # Get dimensionality
                        pint_qty = 1.0 * var_units
                        dimensionality = dict(pint_qty.dimensionality)

                        # Dimensionalize: ND → dimensional using model reference scales
                        # This returns a UnitAwareArray with SI base units
                        dimensional_values = uw.dimensionalise(reshaped, target_dimensionality=dimensionality)

                        # Convert from SI base units to variable's units (e.g., m/s → cm/yr)
                        return dimensional_values.to(var_units)
                    else:
                        # ND scaling not active - data is already dimensional
                        return UnitAwareArray(reshaped, units=var_units)
                else:
                    # No units - return plain array
                    return reshaped

            def __getitem__(self, key):
                return self._get_array_data()[key]

            def __setitem__(self, key, value):
                import underworld3 as uw

                # PRINCIPLE (2025-11-27): When units are active and variable has units,
                # we REQUIRE unit-aware input to avoid ambiguity. Plain arrays are ambiguous:
                # are they dimensional or non-dimensional? We don't guess.
                #
                # - Use .array for unit-aware assignment (requires UnitAwareArray)
                # - Use .data for non-dimensional assignment (plain arrays OK)

                has_unit_info = hasattr(value, 'magnitude') or hasattr(value, 'value')
                model = uw.get_default_model()
                var_has_units = hasattr(self.parent, 'units') and self.parent.units is not None
                units_active = model.has_units() and uw.is_nondimensional_scaling_active()

                if not has_unit_info and var_has_units and units_active:
                    # Plain array assigned to unit-aware variable with scaling active
                    # This is ambiguous - reject with helpful error
                    var_units = self.parent.units
                    raise ValueError(
                        f"Cannot assign plain array to '{self.parent.name}.array' when units are active.\n"
                        f"\n"
                        f"The variable '{self.parent.name}' has units '{var_units}', but the assigned\n"
                        f"value has no unit information. This is ambiguous: should the values be\n"
                        f"interpreted as dimensional (in {var_units}) or non-dimensional?\n"
                        f"\n"
                        f"Solutions:\n"
                        f"  1. Wrap with units: UnitAwareArray(data, units='{var_units}')\n"
                        f"  2. Use uw.function.evaluate() which returns unit-aware arrays\n"
                        f"  3. For non-dimensional values, use: {self.parent.name}.data[...] = value\n"
                    )

                # Get current NON-DIMENSIONAL array data
                # Note: We use data directly here, not _get_array_data() which dimensionalizes
                raw_data = self.parent.data
                array_data = raw_data.reshape(raw_data.shape[0], *self.parent.shape)
                # Create a copy to modify (avoid modifying view directly)
                modified_data = array_data.copy()

                if has_unit_info:
                    # Value has units - need full conversion pipeline
                    if model.has_units() and var_has_units:
                        from .scaling import units as ureg

                        # Step 1: Convert to variable's units
                        target_units_str = self.parent.units if isinstance(self.parent.units, str) else str(self.parent.units)
                        converted = value.to(target_units_str)

                        # Extract numerical value
                        if hasattr(converted, 'value'):
                            dimensional_value = converted.value
                        elif hasattr(converted, 'magnitude'):
                            dimensional_value = converted.magnitude
                        else:
                            dimensional_value = float(converted)

                        # Step 2: Non-dimensionalize if scaling active
                        if uw.is_nondimensional_scaling_active():
                            target_units = ureg(target_units_str)
                            temp_qty = uw.quantity(dimensional_value, target_units)
                            nd_value = uw.non_dimensionalise(temp_qty)
                            if hasattr(nd_value, 'value'):
                                value = nd_value.value
                            elif hasattr(nd_value, 'magnitude'):
                                value = nd_value.magnitude
                            else:
                                value = nd_value
                        else:
                            value = dimensional_value
                    else:
                        # No units mode - just extract value/magnitude
                        if hasattr(value, 'value'):
                            value = value.value
                        elif hasattr(value, 'magnitude'):
                            value = value.magnitude
                        else:
                            value = float(value)

                # Update the specific elements
                modified_data[key] = value
                # Reshape back to canonical data format: ensure exact shape match
                reshaped_data = modified_data.reshape(-1, self.parent.num_components)
                self.parent.data[:] = reshaped_data

            # Reduction methods follow the MeshVariable array-view contract:
            # scalar (float) for single-component variables, per-component
            # tuple for multi-component variables (LE-07 / BF-11).
            #
            # NOTE: these are simple arithmetic reductions over the particle
            # values. Swarm particles are generally non-uniformly distributed
            # in space, so mean()/std() only APPROXIMATE the spatial
            # statistics — use mesh integrals of the proxy field for
            # spatially-accurate statistics.

            def _per_component_reduction(self, reduction):
                data = self._get_array_data()
                if self.parent.num_components == 1:
                    return float(reduction(data))
                flat = np.asarray(data).reshape(data.shape[0], -1)
                return tuple(
                    float(reduction(flat[:, i])) for i in range(self.parent.num_components)
                )

            def max(self):
                """Maximum (float for scalars, per-component tuple otherwise)."""
                return self._per_component_reduction(np.max)

            def min(self):
                """Minimum (float for scalars, per-component tuple otherwise)."""
                return self._per_component_reduction(np.min)

            def mean(self):
                """Arithmetic particle mean (float for scalars, per-component tuple otherwise)."""
                return self._per_component_reduction(np.mean)

            def sum(self):
                """Sum (float for scalars, per-component tuple otherwise)."""
                return self._per_component_reduction(np.sum)

            def std(self):
                """Arithmetic particle standard deviation (float for scalars, per-component tuple otherwise)."""
                return self._per_component_reduction(np.std)

            @property
            def shape(self):
                return self._get_array_data().shape

            @property
            def dtype(self):
                return self._get_array_data().dtype

            def __array__(self, dtype=None, copy=None):
                """Support for numpy functions like np.allclose(), np.isfinite(), etc.

                numpy 2.0 calls __array__ with dtype/copy keywords; honour them.
                """
                arr = self._get_array_data()
                if dtype is not None:
                    arr = arr.astype(dtype, copy=bool(copy))
                elif copy:
                    arr = arr.copy()
                return arr

            def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
                """Support for numpy universal functions"""
                # Convert all SimpleSwarmArrayView inputs to arrays
                converted_inputs = []
                for input in inputs:
                    if hasattr(input, "_get_array_data"):  # Duck typing for array views
                        converted_inputs.append(input._get_array_data())
                    else:
                        converted_inputs.append(input)

                # Apply the ufunc to the converted inputs
                return ufunc(*converted_inputs, **kwargs)

            def delay_callback(self, description="array operation"):
                """Delegate to parent's canonical data delay_callback method"""
                return self.parent.data.delay_callback(description)

        return SimpleSwarmArrayView(self)

    def _create_tensor_array_view(self):
        """Array view for complex tensors using pack/unpack operations"""
        import numpy as np

        class TensorSwarmArrayView:
            def __init__(self, parent_var):
                self.parent = parent_var

            def _get_array_data(self):
                # Use complex pack/unpack for tensor layouts
                unpacked = self.parent.unpack_uw_data_from_petsc(squeeze=False)

                # Apply dimensionalization if needed
                import underworld3 as uw
                from .utilities.unit_aware_array import UnitAwareArray

                # Check if variable has units and model has reference quantities
                model = uw.get_default_model()
                has_units = hasattr(self.parent, "units") and self.parent.units is not None

                if has_units and model.has_units():
                    # Variable has units - wrap with UnitAwareArray
                    from .scaling import units as ureg
                    var_units = self.parent.units
                    if isinstance(var_units, str):
                        var_units = ureg(var_units)

                    # If ND scaling is active, data is non-dimensional and needs dimensionalization
                    if uw.is_nondimensional_scaling_active():
                        # Get dimensionality
                        pint_qty = 1.0 * var_units
                        dimensionality = dict(pint_qty.dimensionality)

                        # Dimensionalize: ND → dimensional using model reference scales
                        # This returns a UnitAwareArray with SI base units
                        dimensional_values = uw.dimensionalise(unpacked, target_dimensionality=dimensionality)

                        # Convert from SI base units to variable's units (e.g., m/s → cm/yr)
                        return dimensional_values.to(var_units)
                    else:
                        # ND scaling not active - data is already dimensional
                        return UnitAwareArray(unpacked, units=var_units)
                else:
                    # No units - return plain array
                    return unpacked

            def __getitem__(self, key):
                return self._get_array_data()[key]

            def __setitem__(self, key, value):
                import underworld3 as uw

                # PRINCIPLE (2025-11-27): When units are active and variable has units,
                # we REQUIRE unit-aware input to avoid ambiguity. Plain arrays are ambiguous:
                # are they dimensional or non-dimensional? We don't guess.
                #
                # - Use .array for unit-aware assignment (requires UnitAwareArray)
                # - Use .data for non-dimensional assignment (plain arrays OK)

                has_unit_info = hasattr(value, 'magnitude') or hasattr(value, 'value')
                model = uw.get_default_model()
                var_has_units = hasattr(self.parent, 'units') and self.parent.units is not None
                units_active = model.has_units() and uw.is_nondimensional_scaling_active()

                if not has_unit_info and var_has_units and units_active:
                    # Plain array assigned to unit-aware variable with scaling active
                    # This is ambiguous - reject with helpful error
                    var_units = self.parent.units
                    raise ValueError(
                        f"Cannot assign plain array to '{self.parent.name}.array' when units are active.\n"
                        f"\n"
                        f"The variable '{self.parent.name}' has units '{var_units}', but the assigned\n"
                        f"value has no unit information. This is ambiguous: should the values be\n"
                        f"interpreted as dimensional (in {var_units}) or non-dimensional?\n"
                        f"\n"
                        f"Solutions:\n"
                        f"  1. Wrap with units: UnitAwareArray(data, units='{var_units}')\n"
                        f"  2. Use uw.function.evaluate() which returns unit-aware arrays\n"
                        f"  3. For non-dimensional values, use: {self.parent.name}.data[...] = value\n"
                    )

                # Current NON-DIMENSIONAL values, read from the CANONICAL
                # array rather than from the PETSc field.
                #
                # Reading PETSc here made every write inside
                # uw.synchronised_array_update() overwrite the one before it:
                # that context defers the PETSc pack, so the field still held
                # the pre-context values and each __setitem__ started from
                # them. Two component writes to one swarm variable kept only
                # the last, silently -- and writing a vector or tensor one
                # component at a time inside that context is exactly what the
                # data-access guide recommends. Mesh variables were never
                # affected: their view writes through the canonical array.
                # (Not _get_array_data(), which dimensionalises.)
                array_data = self.parent._unpack_data_to_array_format(
                    np.asarray(self.parent.data)
                )
                # Create a copy to modify (avoid modifying view directly)
                modified_data = array_data.copy()

                if has_unit_info:
                    # Value has units - need full conversion pipeline
                    if model.has_units() and var_has_units:
                        from .scaling import units as ureg

                        # Step 1: Convert to variable's units
                        target_units_str = self.parent.units if isinstance(self.parent.units, str) else str(self.parent.units)
                        converted = value.to(target_units_str)

                        # Extract numerical value
                        if hasattr(converted, 'value'):
                            dimensional_value = converted.value
                        elif hasattr(converted, 'magnitude'):
                            dimensional_value = converted.magnitude
                        else:
                            dimensional_value = float(converted)

                        # Step 2: Non-dimensionalize if scaling active
                        if uw.is_nondimensional_scaling_active():
                            target_units = ureg(target_units_str)
                            temp_qty = uw.quantity(dimensional_value, target_units)
                            nd_value = uw.non_dimensionalise(temp_qty)
                            if hasattr(nd_value, 'value'):
                                value = nd_value.value
                            elif hasattr(nd_value, 'magnitude'):
                                value = nd_value.magnitude
                            else:
                                value = nd_value
                        else:
                            value = dimensional_value
                    else:
                        # No units mode - just extract value/magnitude
                        if hasattr(value, 'value'):
                            value = value.value
                        elif hasattr(value, 'magnitude'):
                            value = value.magnitude
                        else:
                            value = float(value)

                # Update the specific elements
                modified_data[key] = value
                # A symmetric tensor stores one value per off-diagonal PAIR,
                # so a write to one half has to be carried to the other; see
                # SwarmVariable._mirror_symmetric_pairs.
                self.parent._mirror_symmetric_pairs(array_data, modified_data)
                # Pack back to canonical data format
                packed_data = self.parent._pack_array_to_data_format(modified_data)
                self.parent.data[:] = packed_data

            # Reduction methods follow the MeshVariable array-view contract:
            # scalar (float) for single-component variables, per-component
            # tuple for multi-component variables (LE-07 / BF-11). Components
            # are ordered as in the flat canonical layout.
            #
            # NOTE: these are simple arithmetic reductions over the particle
            # values. Swarm particles are generally non-uniformly distributed
            # in space, so mean()/std() only APPROXIMATE the spatial
            # statistics — use mesh integrals of the proxy field for
            # spatially-accurate statistics.

            def _per_component_reduction(self, reduction):
                data = self._get_array_data()
                if self.parent.num_components == 1:
                    return float(reduction(data))
                flat = np.asarray(data).reshape(data.shape[0], -1)
                return tuple(
                    float(reduction(flat[:, i])) for i in range(self.parent.num_components)
                )

            def max(self):
                """Maximum (float for scalars, per-component tuple otherwise)."""
                return self._per_component_reduction(np.max)

            def min(self):
                """Minimum (float for scalars, per-component tuple otherwise)."""
                return self._per_component_reduction(np.min)

            def mean(self):
                """Arithmetic particle mean (float for scalars, per-component tuple otherwise)."""
                return self._per_component_reduction(np.mean)

            def sum(self):
                """Sum (float for scalars, per-component tuple otherwise)."""
                return self._per_component_reduction(np.sum)

            def std(self):
                """Arithmetic particle standard deviation (float for scalars, per-component tuple otherwise)."""
                return self._per_component_reduction(np.std)

            @property
            def shape(self):
                return self._get_array_data().shape

            @property
            def dtype(self):
                return self._get_array_data().dtype

            def __array__(self, dtype=None, copy=None):
                """Support for numpy functions like np.allclose(), np.isfinite(), etc.

                numpy 2.0 calls __array__ with dtype/copy keywords; honour them.
                """
                arr = self._get_array_data()
                if dtype is not None:
                    arr = arr.astype(dtype, copy=bool(copy))
                elif copy:
                    arr = arr.copy()
                return arr

            def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
                """Support for numpy universal functions"""
                # Convert all TensorSwarmArrayView inputs to arrays
                converted_inputs = []
                for input in inputs:
                    if hasattr(input, "_get_array_data"):  # Duck typing for array views
                        converted_inputs.append(input._get_array_data())
                    else:
                        converted_inputs.append(input)

                # Apply the ufunc to the converted inputs
                return ufunc(*converted_inputs, **kwargs)

            def delay_callback(self, description="array operation"):
                """Delegate to parent's canonical data delay_callback method"""
                return self.parent.data.delay_callback(description)

        return TensorSwarmArrayView(self)

    def _mirror_symmetric_pairs(self, before, after):
        """Carry an off-diagonal write across to its mirror entry.

        Only for a symmetric variable, whose ``(i, j)`` and ``(j, i)`` share
        one stored value. Writing one half and leaving the other stale loses
        the write; changing both to different values asks for something the
        storage cannot hold and is refused.
        """
        if self.vtype != uw.VarType.SYM_TENSOR or after.ndim < 3:
            return
        rows, cols = after.shape[1], after.shape[2]
        for i in range(rows):
            for j in range(i + 1, cols):
                upper_moved = not np.array_equal(after[:, i, j], before[:, i, j])
                lower_moved = not np.array_equal(after[:, j, i], before[:, j, i])
                if upper_moved and not lower_moved:
                    after[:, j, i] = after[:, i, j]
                elif lower_moved and not upper_moved:
                    after[:, i, j] = after[:, j, i]
                elif upper_moved and lower_moved and not np.array_equal(
                    after[:, i, j], after[:, j, i]
                ):
                    raise ValueError(
                        f"'{self.clean_name}' is a symmetric tensor: components "
                        f"[{i}, {j}] and [{j}, {i}] share one stored value and "
                        "cannot be set to different values in a single assignment."
                    )

    def _unpack_data_to_array_format(self, flat_data):
        """Canonical ``(N, components)`` -> array ``(N, a, b)``.

        The inverse of :meth:`_pack_array_to_data_format`, and the read half
        of a read-modify-write on the canonical array. Follows
        ``_data_layout``, so a symmetric tensor's shared off-diagonal column
        appears at both ``(i, j)`` and ``(j, i)``.
        """
        flat_data = np.asarray(flat_data)
        shape = self.shape
        unpacked = np.empty((flat_data.shape[0], *shape), dtype=flat_data.dtype)
        for i in range(shape[0]):
            for j in range(shape[1]):
                unpacked[:, i, j] = flat_data[:, self._data_layout(i, j)]
        return unpacked

    def _pack_array_to_data_format(self, array_data):
        """Convert array format (N,a,b) back to canonical data format (N,components)

        A flat reshape is wrong for a symmetric tensor: the ``(N, dim, dim)``
        view has ``dim*dim`` entries and storage holds only the independent
        ones, so reshaping produced ``(N, 4)`` for a ``(N, 3)`` variable and
        the assignment failed to broadcast. ``_data_layout`` is the mapping
        that ``pack_uw_data_to_petsc`` uses; follow it.
        """
        # Empty-partition guard: an N=0 array has total size 0, so numpy cannot
        # infer the -1 component dimension ("cannot reshape array of size 0 into
        # shape (0,newaxis)"). This bites a rank that owns no local particles
        # during a parallel read_timestep. Compute the component count from the
        # trailing dims explicitly.
        if array_data.size == 0:
            return array_data.reshape(array_data.shape[0], self.num_components)

        # A single row or column has one order. Anything else follows the layout.
        if array_data.ndim < 3 or 1 in array_data.shape[1:]:
            return array_data.reshape(array_data.shape[0], -1)

        packed = np.empty(
            (array_data.shape[0], self.num_components), dtype=array_data.dtype
        )
        for i in range(array_data.shape[1]):
            for j in range(array_data.shape[2]):
                packed[:, self._data_layout(i, j)] = array_data[:, i, j]
        return packed

    # Legacy methods preserved for backward compatibility (now do nothing)
    def use_legacy_array(self):
        """Deprecated: Array interface is now unified using NDArray_With_Callback"""
        pass

    def use_enhanced_array(self):
        """Deprecated: Array interface is now unified using NDArray_With_Callback"""
        pass

    def sync_disabled(self, description="batch operation"):
        """
        Context manager to disable automatic synchronization for batch operations.
        Now uses NDArray_With_Callback's delay_callback mechanism.

        Parameters
        ----------
        description : str
            Description of the batch operation for debugging
        """
        # Use NDArray_With_Callback's built-in delay mechanism
        return self.array.delay_callback(description)

    ## Should be a single master copy (mesh variable / swarm variable)
    def _data_layout(self, i, j=None):
        # mapping

        if self.vtype == uw.VarType.SCALAR:
            return 0
        if self.vtype == uw.VarType.VECTOR:
            if i < 0 or j < 0:
                return self.swarm.dim
            else:
                if j is None:
                    return i
                elif i == 0:
                    return j
                else:
                    raise IndexError(
                        f"Vectors have shape {self.swarm.dim} or {(1, self.swarm.dim)} "
                    )
        if self.vtype == uw.VarType.TENSOR:
            if self.swarm.dim == 2:
                if i < 0 or j < 0:
                    return 4
                else:
                    return ((0, 1), (2, 3))[i][j]
            else:
                if i < 0 or j < 0:
                    return 9
                else:
                    return ((0, 1, 2), (3, 4, 5), (6, 7, 8))[i][j]

        if self.vtype == uw.VarType.SYM_TENSOR:
            if self.swarm.dim == 2:
                if i < 0 or j < 0:
                    return 3
                else:
                    return ((0, 2), (2, 1))[i][j]
            else:
                if i < 0 or j < 0:
                    return 6
                else:
                    return ((0, 3, 4), (3, 1, 5), (4, 5, 2))[i][j]

        if self.vtype == uw.VarType.MATRIX:
            if i < 0 or j < 0:
                return self.shape[0] * self.shape[1]
            else:
                return i + j * self.shape[0]

    @property
    def _proxy_stale(self):
        """Whether the proxy mesh variable is behind the particles."""
        return getattr(self, "_proxy_stale_flag", False)

    @_proxy_stale.setter
    def _proxy_stale(self, value):
        """Set staleness; each proxy mesh variable keeps a copy, with a weak
        reference to the swarm and to this variable, so an evaluation that
        reads it can tell a proxy that can never be refreshed (its swarm or
        this variable gone) and is behind the particles (#1398), without
        holding either. A fresh proxy also records the swarm's population
        generation it was fitted at."""
        self._proxy_stale_flag = bool(value)
        owner = weakref.ref(self)
        swarm_ref = getattr(self, "_swarm_ref", None)
        swarm = swarm_ref() if swarm_ref is not None else None
        for proxy in self._proxy_mesh_variables():
            proxy._proxy_stale_mirror = bool(value)
            proxy._proxy_swarm_ref = swarm_ref
            proxy._proxy_owner_ref = owner
            if not value and swarm is not None:
                # the particles it was fitted from: once this variable is gone,
                # a later population (a migration, an add) is what says the
                # proxy is behind, as nothing is left to mark it (#1398)
                proxy._proxy_fitted_generation = swarm._population_generation

    def _proxy_mesh_variables(self):
        """The proxy mesh variables this variable refreshes (and their base
        variables, which is what an expression's symbols name)."""
        found = []
        for proxy in [getattr(self, "_meshVar", None)] + list(
                getattr(self, "_meshLevelSetVars", None) or []):
            if proxy is None:
                continue
            found.append(proxy)
            base = getattr(proxy, "_base_var", None)
            if base is not None:
                found.append(base)
        return found

    def _create_proxy_variable(self):
        # release if defined
        old_meshVar = getattr(self, "_meshVar", None)
        self._meshVar = None

        if self._proxy:
            proxy_name = _owned_name(
                self.swarm.mesh, "proxy_" + self.clean_name,
                lambda k: f"proxy_{k}_{self.clean_name}", self)

            # REINIT policy: a swarm proxy is re-projected from the
            # *particles* on next access, so a mesh adapt should NOT
            # interpolate the old proxy values onto the new node
            # layout — that would freeze stale per-particle data on the
            # new mesh and miss particle migration. The helper marks the
            # var stale via _mark_reinit_stale; we wire that callback
            # below to set ``self._proxy_stale = True`` so the next
            # access re-projects.
            if getattr(self, "_proxy_location", "nodes") == "integration_points":
                # Particles -> integration points directly: the assembler reads
                # the stored values at the rule with no basis interpolation.
                self._meshVar = uw.discretisation.IntegrationPointVariable(
                    proxy_name,
                    self.swarm.mesh,
                    self.shape,
                    self._vtype,
                    varsymbol=r"\left<" + self.symbol + r"\right>_q",
                    remesh_policy="reinit",
                    units=self._units,
                )
            elif getattr(self, "_proxy_location", "nodes") == "cells":
                # Particles -> a polynomial per cell (least squares); read by
                # the assembler through the ordinary discontinuous basis.
                self._meshVar = uw.discretisation.MeshVariable(
                    proxy_name,
                    self.swarm.mesh,
                    self.shape,
                    self._vtype,
                    degree=self._proxy_degree,
                    continuous=False,
                    varsymbol=r"\left<" + self.symbol + r"\right>_c",
                    remesh_policy="reinit",
                    units=self._units,
                )
                self._cell_projector = None
            else:
                self._meshVar = uw.discretisation.MeshVariable(
                    proxy_name,
                    self.swarm.mesh,
                    self.shape,
                    self._vtype,
                    degree=self._proxy_degree,
                    continuous=self._proxy_continuous,
                    varsymbol=r"\left<" + self.symbol + r"\right>",
                    remesh_policy="reinit",
                    # The proxy is what `var.sym` resolves to, so it advertises
                    # the same units as the variable it stands for. Without this,
                    # evaluating a proxied symbol returned the NON-DIMENSIONAL
                    # number with no units attached, as though it were the answer
                    # (issue #439). Stored data stays non-dimensional either way.
                    units=self._units,
                )
            _mark_made_by(self._meshVar, self)
            # The remesh helper calls this on REINIT vars after an
            # adapt. It holds the SwarmVariable weakly: the proxy's mesh
            # owns the proxy, and a strong capture made that mesh keep the
            # variable, its swarm's next mesh, and that mesh's solvers.
            variable_ref = weakref.ref(self)

            def _mark_proxy_stale():
                variable = variable_ref()
                if variable is not None:
                    variable._proxy_stale = True

            # On the base variable, which is what mesh.vars holds and the remesh
            # pass reads (#866); on the wrapper too, for anything holding that.
            self._meshVar._remesh_reinit_callback = _mark_proxy_stale
            base = getattr(self._meshVar, "_base_var", None)
            if base is not None:
                base._remesh_reinit_callback = _mark_proxy_stale
            self._proxy_stale = True     # not yet projected; marks the new proxy (#1398)

    def _update(self):
        """
        Mark proxy mesh variable as stale for lazy evaluation.
        The actual update happens when the proxy is accessed.
        """

        # if not proxied, nothing to do. return.
        if not self._meshVar:
            return

        # Mark proxy as stale for lazy evaluation (avoids immediate PETSc access conflicts)
        self._proxy_stale = True

        return

    # NB: laziness is safe because freshness is enforced where the proxy's
    # numbers are READ, and agreed over the ranks there:
    # `Swarm._sync_before_assembly()` refreshes every stale proxy, on every
    # rank together, from Mesh.update_lvec (solves, the default evaluate,
    # integrals), from the evaluate entries (the other modes) and from the
    # writers. `.sym` does not refresh: it returns the symbol only, because a
    # refresh on the rank's own flag hung after a write some ranks did not
    # make. This method is the refresh itself, run only where
    # every rank has agreed to.
    def _warn_if_fossil(self):
        """True when the parent swarm is gone (the variable holds it by weak
        reference, see :meth:`_update_proxy_if_stale`); then a stale proxy
        can never be refreshed, which is said once. Rank-local."""
        if self._swarm_ref is not None and self._swarm_ref() is not None:
            return False
        if not getattr(self, "_proxy_stale", False):
            return True
        import warnings

        warnings.warn(
            f"{type(self).__name__} '{self.clean_name}': the parent swarm no longer "
            "exists; the proxy mesh variable retains its last projection and "
            "cannot be refreshed. It is behind the particles, so evaluating it is "
            "refused (#1398).",
            stacklevel=3,
        )
        # Never try to refresh it again, but leave the proxies marked stale:
        # the symbol may still be taken, and evaluation refuses it (#1398).
        self._proxy_stale_flag = False
        return True

    @uw.collective_operation
    def _refresh_proxy_collective(self):
        """Bring the proxy up to date, on every rank together.

        For library code that reads the proxy mesh variable's numbers
        directly. Refreshes every stale proxy of this variable's swarm,
        agreed over the ranks (:meth:`Swarm._sync_before_assembly`).
        """
        self.swarm._sync_before_assembly()

    def _update_proxy_if_stale(self):
        """
        Actually update the proxy mesh variable if it's marked as stale.
        This implements lazy evaluation to avoid PETSc access conflicts.
        """

        # if not proxied, nothing to do. return.
        if not self._meshVar:
            return

        # Only update if stale and not already updating
        if not self._proxy_stale or self._updating_proxy:
            return

        # Lifetime contract: variables hold their parent swarm by WEAK
        # reference (a strong back-reference would cycle with the swarm's
        # own strong _coord_var/_X0 members and defer DMSwarm destruction
        # from refcount-immediate to gc time — the transient-evaluation-
        # swarm leak guarded by tests/test_0006_memory_leak.py). A variable
        # that outlives its swarm is therefore a symbolic FOSSIL: its proxy
        # keeps the last projection and can never be refreshed — say so
        # loudly instead of raising from deep inside a .sym access.
        # Particle-data paths (.data, rbf_interpolate, ...) still raise
        # via the .swarm property guard.
        if self._warn_if_fossil():
            return

        try:
            self._updating_proxy = True
            if getattr(self, "_proxy_location", "nodes") == "cells":
                self._cells_to_meshVar(self._meshVar)
            else:
                self._rbf_to_meshVar(self._meshVar, order=getattr(self, "_proxy_order", 1))
            self._proxy_stale = False  # Mark as fresh
        finally:
            self._updating_proxy = False

        return

    def _cells_to_meshVar(self, meshVar):
        """Refresh a ``proxy_location="cells"`` proxy: a least-squares polynomial
        per cell through the particles it holds (see
        :class:`~underworld3.utilities.cell_polynomial_projection.CellPolynomialProjector`).

        Rank-local: each rank fits the cells it holds from the particles it
        holds; the proxy's own ghost synchronisation delivers owned values
        to the neighbours. The starved-rank guard and the collective
        read-then-write sequence mirror :meth:`_rbf_to_meshVar`.
        """
        from underworld3.utilities.cell_polynomial_projection import CellPolynomialProjector

        if meshVar.mesh != self.swarm.mesh:
            if hasattr(self, "_meshVar") and meshVar is self._meshVar:
                self._create_proxy_variable()
                meshVar = self._meshVar
            else:
                raise RuntimeError("Cannot map a swarm to a different mesh")

        current_values = np.array(meshVar.data[...], copy=True)
        empty = getattr(self, "_proxy_empty", None)

        if empty is not None and self.swarm.local_size <= 0:
            # A sparse swarm (particles only where the field is defined): a rank
            # holding none has no information, and every cell it holds takes the
            # stated value rather than keeping a stale fit.
            Values = np.full_like(current_values, float(empty))
        elif self.swarm.local_size <= 1 and empty is None:
            if self.swarm._population_generation > 0:
                import warnings

                warnings.warn(
                    f"Swarm proxy update: rank {uw.mpi.rank} holds "
                    f"{max(self.swarm.local_size, 0)} particles; proxy variable "
                    f"'{getattr(meshVar, 'clean_name', meshVar.name)}' left "
                    "unchanged on this rank.",
                    stacklevel=2,
                )
            Values = current_values
        else:
            projector = self._cell_projector
            if (
                projector is None
                or projector.var is not meshVar
                or projector.geometry_version != self.swarm.mesh._geometry_version
            ):
                projector = CellPolynomialProjector(meshVar)
                self._cell_projector = projector
            raw_data = self.unpack_raw_data_from_petsc(squeeze=False)
            Values = projector.fit(
                self.swarm._particle_coordinates.data, raw_data, old=current_values,
                empty=empty,
            )

        meshVar.data[...] = Values[...]
        return

    # Maybe rbf_interpolate for this one and meshVar is a special case
    def _share_to_integration_points(self, meshVar, values):
        r"""Values at the integration points by the cell-restricted Voronoi share.

        Each particle is assigned to the nearest integration point *of its own
        cell*, and each point reads the mean over the particles assigned to
        it. Every particle reaches the assembly exactly once, weighted by the
        sub-region of the cell it represents — the nearest-particle rule, by
        contrast, discards whichever particles are not closest to a rule point,
        which at ten per cell is most of them.

        A rule point whose share is empty (an under-filled or empty cell) falls
        back to the nearest particle anywhere on this rank, which is the same
        answer ``proxy_sampling="nearest"`` would have given it. The count of
        such points is kept on ``self._share_empty`` — a persistently non-zero
        value means the swarm is too thin for the rule, and
        :meth:`Swarm.repopulate` is the fix.

        Parameters
        ----------
        meshVar : IntegrationPointVariable
            The proxy being filled.
        values : ndarray, shape (Np, ncomp)
            Particle values, non-dimensional.

        Returns
        -------
        ndarray, shape (ncells * Nq, ncomp)
        """
        from underworld3.utilities.particle_share import (
            share_assignment,
            share_average,
        )

        ipc = np.asarray(meshVar.integration_points)      # (ncells, Nq, cdim)
        npoints = ipc.shape[0] * ipc.shape[1]
        values = np.asarray(values, dtype=float)
        values = values.reshape(values.shape[0], -1)

        flat = share_assignment(
            ipc, np.asarray(self.swarm._particle_coordinates.data),
            self.swarm._owning_cells(),
        )
        means, counts = share_average(flat, values, npoints)

        empty = counts == 0
        self._share_empty = int(empty.sum())
        if self._share_empty:
            _, nearest = self.swarm._get_kdtree().query(
                ipc.reshape(-1, ipc.shape[-1])[empty], k=1, sqr_dists=False
            )
            means[empty] = values[np.asarray(nearest).reshape(-1)]

        return means

    def _project_to_nodes(self, meshVar, current_values):
        """The lumped projection onto a continuous nodal proxy
        (``proxy_sampling="project"``): sum(N d) / sum(N) at every node, the
        sums assembled from each rank's own particles through the mesh's
        local-to-global ADD. Collective (the assembly)."""
        from petsc4py import PETSc
        from underworld3.cython.petsc_quadrature_fe import cell_affine_maps, tabulate

        mesh = meshVar.mesh
        nc = meshVar.num_components
        X = np.asarray(self.swarm._particle_coordinates.data, dtype=np.float64).reshape(-1, mesh.cdim)
        iset, subdm = mesh.dm.createSubDM(meshVar.field_id)
        section = subdm.getLocalSection()
        lnum, lw = subdm.createLocalVec(), subdm.createLocalVec()
        lnum.zeroEntries()
        lw.zeroEntries()
        if X.shape[0]:
            D = np.asarray(self.unpack_raw_data_from_petsc(squeeze=False), dtype=np.float64).reshape(
                X.shape[0], -1
            )
            cells = np.asarray(mesh._robust_owning_cells(X), dtype=np.int64)
            ok = cells >= 0
            if ok.any():
                c = cells[ok]
                v0, invJ, _ = cell_affine_maps(mesh.dm)
                xi = np.einsum("cij,cj->ci", invJ[c], X[ok] - v0[c]) - 1.0
                fe = mesh.dm.getField(meshVar.field_id)[0]
                B = tabulate(fe, xi)[:, 0::nc, 0]                    # (Np, Nb) scalar basis
                ucells, inv = np.unique(c, return_inverse=True)
                Nb = B.shape[1]
                A = np.zeros((ucells.shape[0], Nb, nc))
                W = np.zeros((ucells.shape[0], Nb))
                np.add.at(A, inv, B[:, :, None] * D[ok][:, None, :])
                np.add.at(W, inv, B)
                # the closure assembly is a DMPlex call: the field's sub-DM shares the mesh's topology, so
                # the mesh's plex places the sub-DM's section and vectors
                for k, cell in enumerate(ucells):
                    mesh.dm.setVecClosure(section, lnum, int(cell), A[k].ravel(), addv=PETSc.InsertMode.ADD_VALUES)
                    mesh.dm.setVecClosure(section, lw, int(cell), np.repeat(W[k], nc),
                                        addv=PETSc.InsertMode.ADD_VALUES)
        gnum, gw = subdm.createGlobalVec(), subdm.createGlobalVec()
        gnum.zeroEntries()
        gw.zeroEntries()
        subdm.localToGlobal(lnum, gnum, addv=PETSc.InsertMode.ADD_VALUES)
        subdm.localToGlobal(lw, gw, addv=PETSc.InsertMode.ADD_VALUES)
        subdm.globalToLocal(gnum, lnum, addv=PETSc.InsertMode.INSERT_VALUES)
        subdm.globalToLocal(gw, lw, addv=PETSc.InsertMode.INSERT_VALUES)
        num = np.array(lnum.array).reshape(-1, nc)
        w = np.array(lw.array).reshape(-1, nc)
        for v in (lnum, lw, gnum, gw):
            v.destroy()
        iset.destroy()
        subdm.destroy()
        empty = getattr(self, "_proxy_empty", None)
        held = w <= self._proxy_min_weight
        Values = np.where(held, 0.0, num / np.where(held, 1.0, w))
        if empty is not None:
            Values[held] = float(empty)
        else:
            Values[held] = np.asarray(current_values).reshape(Values.shape)[held]
        return Values.reshape(np.asarray(current_values).shape)

    def _shadow_particles(self, coords, halo):
        """This rank's particles and values plus the shadow particles: those of
        every other rank lying within ``halo`` of the bounding box of
        ``coords`` (this rank's proxy nodes). Collective: every rank sends each
        other rank its particles inside that rank's widened box. The swarm is
        meant to be sparse (``proxy_empty``), so the exchange is small.
        """
        from mpi4py import MPI  # noqa: F401  (uw.mpi.comm is an mpi4py communicator)

        comm = uw.mpi.comm
        X = np.asarray(self.swarm._particle_coordinates.data, dtype=np.float64).reshape(
            -1, self.swarm.cdim
        )
        if X.shape[0]:
            D = np.asarray(self.unpack_raw_data_from_petsc(squeeze=False), dtype=np.float64).reshape(
                X.shape[0], -1
            )
        else:
            D = np.zeros((0, self.num_components))
        if coords.shape[0]:
            box = (coords.min(axis=0) - halo, coords.max(axis=0) + halo)
        else:
            box = None
        boxes = comm.allgather(box)
        send = []
        for r, b in enumerate(boxes):
            if r == comm.rank or b is None or X.shape[0] == 0:
                send.append(None)
                continue
            inside = np.all((X >= b[0]) & (X <= b[1]), axis=1)
            send.append((X[inside], D[inside]) if inside.any() else None)
        recv = comm.alltoall(send)
        parts_x = [X] + [q[0] for q in recv if q is not None]
        parts_d = [D] + [q[1] for q in recv if q is not None]
        return np.vstack(parts_x), np.vstack(parts_d)

    def _rbf_to_meshVar(self, meshVar, nnn=None, verbose=False, order=1,
                        monotone=False, gated=True):
        """
        Refresh a proxy mesh variable from the particles.

        Each proxy node gathers from its ``nnn`` nearest particles. The
        default weights reproduce linear fields exactly (``order=1``), so a
        field with a uniform gradient transfers without smearing; ``nnn`` and
        ``order`` are resolved in :meth:`rbf_interpolate`.

        ``gated`` applies the proxy's amplification limit
        (``rbf_stencil.PROXY_AMPLIFICATION_LIMIT``, order 1 only). A transfer
        that is not a swarm proxy (``adaptivity.mesh2mesh_meshVariable``)
        passes ``False`` and keeps the plain linear-exact weights.

        Todo: caching the k-d trees etc for the proxy-mesh-variable nodal points
        Todo: some form of global fall-back for when there are no particles on a processor
        """

        # Mapping to the coordinates of the variable from the
        # particle coords

        if meshVar.mesh != self.swarm.mesh:
            # If this is our own proxy variable and mesh has changed, recreate it
            if hasattr(self, "_meshVar") and meshVar is self._meshVar:
                self._create_proxy_variable()
                # Use the newly created proxy variable
                meshVar = self._meshVar
            else:
                raise RuntimeError("Cannot map a swarm to a different mesh")

        # coords_nd, NOT coords: the swarm kd-tree is built from
        # _particle_coordinates.data, which is always non-dimensional, while
        # MeshVariable.coords dimensionalises once the model has reference
        # quantities (issue #426).
        new_coords = meshVar.coords_nd

        # Starved-rank guard (SWARM-07): with <= 1 local particles there is
        # nothing meaningful to interpolate — rbf_interpolate would return
        # silent zeros. Keep this rank's current proxy nodal values instead,
        # and say so. NB: MeshVariable reads/writes perform collective ghost
        # synchronisation, so EVERY rank must execute the same read-then-write
        # sequence; only the values differ on starved ranks.
        current_values = np.array(meshVar.data[...], copy=True)
        empty = getattr(self, "_proxy_empty", None)
        radius = getattr(self, "_proxy_empty_radius", None)

        if getattr(self, "_proxy_sampling", "reconstruct") == "project":
            Values = self._project_to_nodes(meshVar, current_values)
        elif empty is not None:
            # A sparse swarm: every node reconstructs from this rank's particles
            # AND the shadow particles (neighbour ranks' particles within the
            # halo of this rank's nodes), so a node at a rank seam sees the
            # particles on both sides of it; a node with no particle within the
            # radius takes the stated value. Collective (the shadow exchange).
            # Every node is fitted only from particles within the radius, so the result
            # cannot depend on which rank's particles happen to be nearest (the shadow
            # halo, twice the radius, holds every particle within the radius of a node):
            # a node whose whole stencil lies within the radius takes the fit; one with
            # fewer particles within the radius than the stencil takes their bounded
            # (inverse-distance, order-0) mean; one with none takes the stated value.
            X, D = self._shadow_particles(np.asarray(new_coords), 2.0 * float(radius))
            Values = np.full_like(current_values, float(empty))
            if X.shape[0] > 0:
                coords = np.ascontiguousarray(new_coords)
                r = float(radius)
                # The stencil size that makes a node "full" is the same on every rank
                # (2(dim+1), or nnn if given), not capped by how many particles this
                # rank happens to see: capped, a rank holding fewer particles than the
                # stencil would fit nodes another rank (or one rank) averages.
                k_full = nnn if nnn is not None else 2 * (self.swarm.mesh.dim + 1)
                full_nnn, full_order = self._resolve_stencil(k_full, order, max(X.shape[0], k_full))
                k_query = min(k_full, X.shape[0])
                kdt = uw.kdtree.KDTree(np.ascontiguousarray(X))
                dist, idx = kdt.query(coords, k=k_query, sqr_dists=False)
                dist = np.asarray(dist, dtype=np.float64).reshape(coords.shape[0], -1)
                idx = np.asarray(idx).reshape(coords.shape[0], -1)
                if X.shape[0] >= k_full:
                    full = dist[:, k_full - 1] <= r
                else:
                    full = np.zeros(coords.shape[0], dtype=bool)
                partial = (dist[:, 0] <= r) & ~full
                if full.any():
                    from underworld3.utilities import rbf_stencil
                    Values[full] = np.asarray(kdt.rbf_interpolator_local(
                        coords[full], np.ascontiguousarray(D), full_nnn,
                        order=full_order, monotone=monotone,
                        amplification_limit=(rbf_stencil.PROXY_AMPLIFICATION_LIMIT
                                             if gated and full_order == 1 else None),
                    )).reshape(-1, Values.shape[1])
                if partial.any():
                    d = dist[partial]
                    inside = d <= r
                    exact = inside & (d <= 1.0e-14 * max(r, 1.0e-300))
                    w = np.where(inside, 1.0 / np.maximum(d, 1.0e-300), 0.0)
                    hit = exact.any(axis=1)
                    w[hit] = exact[hit].astype(np.float64)   # a particle on the node gives its own value
                    vals = D[idx[partial]]                       # (n, k, ncomp)
                    Values[partial] = np.einsum("nk,nkc->nc", w, vals) / w.sum(axis=1)[:, None]
        elif self.swarm.local_size <= 1:
            # Warn only once the swarm has ever held particles: proxied
            # variables are created (and their .sym touched) before
            # populate(), and that expected pre-population state should not
            # generate noise.
            if self.swarm._population_generation > 0:
                import warnings

                warnings.warn(
                    f"Swarm proxy update: rank {uw.mpi.rank} holds "
                    f"{max(self.swarm.local_size, 0)} particles; proxy variable "
                    f"'{getattr(meshVar, 'clean_name', meshVar.name)}' left "
                    "unchanged on this rank.",
                    stacklevel=2,
                )
            Values = current_values
        elif getattr(self, "_proxy_sampling", "reconstruct") == "share":
            Values = self._share_to_integration_points(
                meshVar, self.unpack_raw_data_from_petsc(squeeze=False)
            )
        elif monotone:
            # The limiter is data-dependent, so it cannot ride on a cached
            # geometry-only operator; take the direct path.
            Values = self.rbf_interpolate(
                new_coords, verbose=verbose, nnn=nnn, order=order, monotone=monotone
            )
        else:
            raw_data = self.unpack_raw_data_from_petsc(squeeze=False)
            resolved_nnn, resolved_order = self._resolve_stencil(
                nnn, order, raw_data.shape[0]
            )
            operator = self.swarm._proxy_interpolation_operator(
                meshVar, resolved_nnn, 2, resolved_order, gated=gated
            )
            Values = operator @ raw_data

        meshVar.data[...] = Values[...]

        return

    # # Need to be able to unpack as well
    # def pack_raw_data_to_petsc(self, data_array):
    #     """Convert an array in the correct shape for the underlying variable into something that can be loaded into
    #     the flat storage structure used by PETSc in a numpy assigment (with index broadcasting etc)
    #     """

    #     shape = self.shape
    #     storage_size = self._data_layout(-1)
    #     data_array_3d = data_array.reshape(-1, *self.shape)

    #     with self.swarm.access(self):
    #         for i in range(shape[0]):
    #             for j in range(shape[1]):
    #                 ij = self._data_layout(i, j)
    #                 self._data[:, ij] = data_array_3d[:, i, j]

    #     return

    @staticmethod
    def _warn_deprecated_sync(sync):
        """One-cycle keyword shim for the removed no-op ``sync=`` argument on
        the four pack/unpack methods (it never had an effect)."""
        if sync is not None:
            import warnings
            warnings.warn(
                "the 'sync' argument never had an effect and is deprecated; "
                "remove it",
                DeprecationWarning, stacklevel=3)

    def _refuse_rows_on_a_never_populated_swarm(self, rows):
        """A swarm with no particle yet holds no values: writing none is a
        no-op, and writing some is an error that says why (#702)."""
        if rows.shape[0] > 0:
            raise RuntimeError(
                f"Cannot write {rows.shape[0]} value(s) to swarm variable "
                f"'{self.name}': its swarm has never been populated (no particles "
                f"were added on this rank). Populate the swarm first.")

    def pack_uw_data_to_petsc(self, data_array, sync=None):
        """
        Enhanced pack method that directly accesses PETSc field without access() context.
        Designed for the new swarmVariable.array interface.

        Parameters
        ----------
        data_array : numpy.ndarray
            Array data to pack into PETSc field
        sync : deprecated
            Never had an effect; deprecated (one DeprecationWarning if passed).
        """
        self._warn_deprecated_sync(sync)
        shape = self.shape
        data_array_3d = data_array.reshape(-1, *self.shape)

        if self.swarm._never_populated:
            self._refuse_rows_on_a_never_populated_swarm(data_array_3d)
            return

        # Direct PETSc field access without context manager
        petsc_data = self.swarm.dm.getField(self.clean_name).reshape((-1, self.num_components))

        try:
            # Pack data using same layout as original method
            for i in range(shape[0]):
                for j in range(shape[1]):
                    ij = self._data_layout(i, j)
                    petsc_data[:, ij] = data_array_3d[:, i, j]

            # Increment variable state to track changes
            self._increment()

            # Update the proxy mesh variable if one exists (for integral calculations)
            self._update()

        finally:
            # Always restore the field
            self.swarm.dm.restoreField(self.clean_name)

    # def unpack_raw_data_to_petsc(self, squeeze=True):
    #     """Return an array in the correct shape for the underlying variable from
    #     the flat storage structure used by PETSc. By default, use numpy squeeze to remove additional
    #     dimensions (keep those dimensions to leave all data as 3D array - scalars being shape (1,1), vectors
    #     being (1,dim) and so on)
    #     """

    #     shape = self.shape

    #     with self.swarm.access():
    #         points = self._data.shape[0]
    #         data_array_3d = np.empty(shape=(points, *shape), dtype=self._data.dtype)

    #         for i in range(shape[0]):
    #             for j in range(shape[1]):
    #                 ij = self._data_layout(i, j)
    #                 data_array_3d[:, i, j] = self._data[:, ij]

    #     if squeeze:
    #         return data_array_3d.squeeze()
    #     else:
    #         return data_array_3d

    def unpack_uw_data_from_petsc(self, squeeze=True, sync=None):
        """
        Enhanced unpack method that directly accesses PETSc field without access() context.
        Designed for the new swarmVariable.array interface.

        Parameters
        ----------
        squeeze : bool
            Whether to squeeze singleton dimensions (default True)
        sync : deprecated
            Never had an effect; deprecated (one DeprecationWarning if passed).
        """
        self._warn_deprecated_sync(sync)
        shape = self.shape

        if self.swarm._never_populated:
            # no particle here, and the field cannot be read yet (#702): the
            # empty array an empty rank gives, in the field's own dtype
            data_array_3d = np.zeros((0, *shape), dtype=self._petsc_dtype)
            return data_array_3d.squeeze() if squeeze else data_array_3d

        # Direct PETSc field access without context manager
        petsc_data = self.swarm.dm.getField(self.clean_name).reshape((-1, self.num_components))

        try:
            # Unpack data using same layout as original method
            points = petsc_data.shape[0]
            data_array_3d = np.empty(shape=(points, *shape), dtype=petsc_data.dtype)

            for i in range(shape[0]):
                for j in range(shape[1]):
                    ij = self._data_layout(i, j)
                    data_array_3d[:, i, j] = petsc_data[:, ij]

        finally:
            # Always restore the field
            self.swarm.dm.restoreField(self.clean_name)

        if squeeze:
            return data_array_3d.squeeze()
        else:
            return data_array_3d

    def pack_raw_data_to_petsc(self, data_array, sync=None):
        """
        Pack data array to PETSc using traditional data shape (-1, num_components).
        Direct PETSc access without access() context for backward compatibility.

        Parameters
        ----------
        data_array : numpy.ndarray
            Array data in traditional flat format (-1, num_components)
        sync : deprecated
            Never had an effect; deprecated (one DeprecationWarning if passed).
        """
        self._warn_deprecated_sync(sync)
        import numpy as np

        # Convert to expected shape: (-1, num_components)
        data_array = np.atleast_2d(data_array)
        if data_array.shape[1] != self.num_components:
            raise ValueError(
                f"Data array must have shape (-1, {self.num_components}), got {data_array.shape}"
            )

        if self.swarm._never_populated:
            self._refuse_rows_on_a_never_populated_swarm(data_array)
            return

        # Direct PETSc field access without context manager
        petsc_data = self.swarm.dm.getField(self.clean_name).reshape((-1, self.num_components))

        try:
            # Direct assignment in traditional flat format
            petsc_data[:] = data_array

            # Increment variable state to track changes
            self._increment()

            # Update the proxy mesh variable if one exists (for integral calculations)
            self._update()

        finally:
            # Always restore the field
            self.swarm.dm.restoreField(self.clean_name)

        return

    def unpack_raw_data_from_petsc(self, squeeze=True, sync=None):
        """
        Unpack data from PETSc in traditional data shape (-1, num_components).
        Direct PETSc access without access() context for backward compatibility.

        Parameters
        ----------
        squeeze : bool
            Whether to remove singleton dimensions (default True)
        sync : deprecated
            Never had an effect; deprecated (one DeprecationWarning if passed).

        Returns
        -------
        numpy.ndarray
            Array data in traditional flat format (-1, num_components)
        """
        self._warn_deprecated_sync(sync)
        import numpy as np

        # Check if swarm has any particles before accessing field
        swarm_size = self.swarm.local_size
        if swarm_size <= 0:
            # Swarm not populated yet, return empty array. Keep the field's
            # PETSc dtype so that an empty rank's array agrees with a
            # non-empty rank's (a float64 default here made the collective
            # parallel-HDF5 create_dataset in ``save`` see different dtypes
            # across ranks and deadlock on close for ``int`` variables).
            return np.zeros((0, self.num_components), dtype=self._petsc_dtype)

        # Direct PETSc field access without context manager
        field_data = self.swarm.dm.getField(self.clean_name)
        if field_data is None:
            # Field not properly initialized, restore and return empty array
            self.swarm.dm.restoreField(self.clean_name)
            return np.zeros((0, self.num_components), dtype=self._petsc_dtype)

        petsc_data = field_data.reshape((-1, self.num_components))

        try:
            # Return data in traditional flat format
            result = petsc_data.copy()

        finally:
            # Always restore the field
            self.swarm.dm.restoreField(self.clean_name)

        if squeeze:
            return result.squeeze()
        else:
            return result

    def describe(self, depth=4):
        """What this swarm variable is, as data: its symbol, shape, type and
        how it is proxied onto the mesh."""
        from underworld3.utilities.describe import record
        facts = {
            "symbol": str(getattr(self, "symbol", "")),
            "shape": str(getattr(self, "shape", "")),
            "type": getattr(getattr(self, "vtype", None), "name", None),
            "proxy": bool(getattr(self, "_proxy", False)),
            "proxy location": str(getattr(self, "_proxy_location", "")),
            "proxy degree": getattr(self, "_proxy_degree", None),
            "proxy continuous": bool(getattr(self, "_proxy_continuous", True)),
        }
        return record("swarm_variable", getattr(self, "name", None),
                      f"{facts['type'] or 'particle field'}, proxied at {facts['proxy location'] or 'nodes'}",
                      facts=facts)

    def _resolve_stencil(self, nnn, order, n_particles):
        """Stencil size and reproduction order this rank can actually support.

        A rank holding fewer particles than the affine tail needs cannot
        support a linear fit, so it degrades to inverse distance rather than
        failing the whole refresh. Shared by the direct and the cached-operator
        paths so they cannot disagree about what they asked for.
        """
        if nnn is None:
            nnn = 2 * (self.swarm.mesh.dim + 1)
        nnn = min(nnn, n_particles)
        if order == 1 and nnn < self.swarm.mesh.dim + 2:
            order = 0
        return nnn, order

    def rbf_interpolate(self, new_coords, verbose=False, nnn=None, order=1,
                        monotone=False):
        """
        Radial basis function interpolation of particle data to arbitrary points.

        By default this reproduces constant *and linear* fields exactly
        (``order=1``): a polyharmonic kernel with an affine tail over the
        ``nnn`` nearest particles. Inverse-distance weighting (``order=0``)
        reproduces only constants, so any field with a gradient is smeared by
        an error that does not vanish as the particles crowd together.

        Parameters
        ----------
        new_coords : numpy.ndarray
            Target coordinates of shape (N, dim) to interpolate to.
        verbose : bool, default=False
            Print diagnostic information during interpolation.
        nnn : int, optional
            Number of nearest neighbours to use. Defaults to
            ``2 * (mesh.dim + 1)`` — comfortably above the ``dim + 2`` that the
            affine tail needs, so that near-degenerate particle neighbourhoods
            do not have to fall back.
        order : int, default=1
            Polynomial reproduction order: 1 (constants and linears exact) or
            0 (constants only, inverse distance). Drops to 0 automatically on a
            rank holding too few particles to determine the affine tail.
        monotone : bool or str, default=False
            Limit the non-affine part of the interpolant to the non-affine
            variation present in the particle stencil. The local linear trend
            is preserved, so this does not cost linear exactness.

        Returns
        -------
        numpy.ndarray
            Interpolated values at the target coordinates.
        """
        # An inverse-distance mapping is quite robust here ... as long
        # as we take care of the case where some nodes coincide (likely if used with mesh2mesh)
        # We try to eliminate contributions from recently remeshed particles

        import numpy as np

        # Get data directly from PETSc to avoid circular callback dependencies
        raw_data = self.unpack_raw_data_from_petsc(squeeze=False)
        data_size = raw_data.shape

        # What to do if there are no particles: never SILENTLY return zeros
        # (SWARM-07) — a starved rank writing these into a proxy corrupts it.
        # (Silent only for a swarm that has never been populated: proxied
        # variables legitimately touch this path at creation time.)
        if data_size[0] <= 1:
            if self.swarm._population_generation > 0:
                import warnings

                warnings.warn(
                    f"rbf_interpolate: rank {uw.mpi.rank} holds only "
                    f"{data_size[0]} particles of swarm variable "
                    f"'{self.clean_name}' — returning zeros for this rank's "
                    "query points.",
                    stacklevel=2,
                )
            return np.zeros((new_coords.shape[0], data_size[1]))

        nnn, order = self._resolve_stencil(nnn, order, data_size[0])

        # Use direct PETSc access to avoid callback circular dependency
        D = raw_data.copy()
        kdt = self.swarm._get_kdtree()
        values = kdt.rbf_interpolator_local(
            new_coords, D, nnn, verbose=verbose, order=order, monotone=monotone
        )

        return values

    @property
    def swarm(self):
        """
        The swarm this variable belongs to (accessed via weak reference).
        Raises RuntimeError if the swarm has been garbage collected.
        """
        if self._swarm_ref is None:
            raise RuntimeError("SwarmVariable has no swarm reference (internal error)")

        swarm = self._swarm_ref()
        if swarm is None:
            raise RuntimeError(
                f"Swarm for variable '{self.clean_name}' has been garbage collected. "
                "Variables cannot outlive their parent swarm."
            )
        return swarm

    @property
    def old_data(self):
        """TESTING: Original data property implementation."""
        if self._data is None:
            raise RuntimeError("Data must be accessed via the swarm `access()` context manager.")
        return self._data

    @property
    def data(self):
        """
        Canonical data storage in flat format for internal operations.

        Returns particle data in shape ``(-1, num_components)`` regardless of
        variable type. Values are always **non-dimensional** (no unit conversion).

        This property handles PETSc synchronization. The ``.array`` property is
        a view of this with shape conversion.

        When to Use
        -----------
        - **Variable-to-variable transfers**: Copying data between swarm variables
          avoids redundant unit conversions
        - **Low-level operations**: Direct access to particle data
        - **Backward compatibility**: Existing code using flat format

        For general user access, prefer ``.array`` which provides a structured shape.

        Returns
        -------
        NDArray_With_Callback
            Array with shape ``(-1, num_components)`` with automatic PETSc sync.

        Examples
        --------
        >>> # Efficient variable-to-variable copy
        >>> new_material.data[...] = old_material.data[...]

        >>> # Check data shape
        >>> scalar_var.data.shape  # (n_particles, 1)
        >>> vector_var.data.shape  # (n_particles, dim)

        See Also
        --------
        array : Structured format ``(N, a, b)`` for general access.
        sym : Symbolic representation for equations.
        """
        # Cache and reuse canonical data object to avoid field access conflicts
        # Use direct __dict__ check to avoid MathematicalMixin recursion
        if "_canonical_data" not in self.__dict__ or self._canonical_data is None:
            # Create the single canonical data array with PETSc sync
            self._canonical_data = self._create_canonical_data_array()

        return self._canonical_data

    @property
    def array(self):
        """
        Primary interface for reading and writing particle data.

        Returns a structured array view with shape ``(N, a, b)`` where ``N`` is
        the number of particles and ``(a, b)`` depends on the variable type:

        - Scalar: ``(N, 1, 1)``
        - Vector: ``(N, 1, dim)``
        - Tensor: ``(N, dim, dim)``

        Returns
        -------
        NDArray
            Array view that delegates changes back to canonical storage.

        Examples
        --------
        >>> # Scalar field initialization
        >>> material_property.array[:, 0, 0] = 1e21  # Set viscosity

        >>> # Vector field
        >>> velocity.array[:, 0, 0] = vx_values  # x-component
        >>> velocity.array[:, 0, 1] = vy_values  # y-component

        >>> # Reading values
        >>> max_visc = material_property.array[:, 0, 0].max()

        Notes
        -----
        This property is a view of the canonical ``.data`` property with
        automatic shape conversion. All modifications trigger proxy variable
        updates for mesh interpolation.

        See Also
        --------
        data : Flat format ``(-1, components)`` for variable-to-variable transfers.
        sym : Symbolic representation for use in equations.
        """
        return self._create_array_view()

    @array.setter
    def array(self, array_value):
        """
        Set variable data through the view's write path, as MeshVariable does.

        For an :class:`IndexSwarmVariable` the write is collective (it
        refreshes the mask proxies): every rank makes it, outside
        ``swarm.migration_control()``; see the class docstring.

        The view's ``__setitem__`` converts units and packs tensor layouts.
        Writing the magnitude straight into ``.data`` stored a dimensional
        number as non-dimensional (#993).
        """
        view = self.array
        shape = tuple(np.shape(view))
        given = tuple(np.shape(array_value))
        if (hasattr(array_value, "reshape") and given != shape and given[:1] == shape[:1]
                and tuple(d for d in given[1:] if d != 1) == tuple(d for d in shape[1:] if d != 1)):
            # Shapes that differ only by axes of length one, (N, 2, 1) for a
            # vector viewed as (N, 1, 2) say, hold the entries in the same order;
            # the old setter accepted them, so this one does too.
            array_value = array_value.reshape(shape)
        view[...] = array_value

    @property
    def sym(self):
        r"""Symbolic representation for use in equations.

        Returns the symbolic expression from the proxy mesh variable,
        which can be used in SymPy expressions for constitutive models,
        boundary conditions, etc.

        Returns
        -------
        sympy.Matrix
            Symbolic matrix expression.

        Notes
        -----
        The symbol stands for the proxy mesh variable. Taking it does not
        refresh the proxy: whatever reads the proxy's numbers (a solve,
        ``uw.function.evaluate``, an integral, a write) refreshes it first,
        on every rank together.
        """
        self._warn_if_fossil()
        return self._meshVar.sym

    @property
    def sym_1d(self):
        r"""Flattened symbolic representation.

        Returns the symbolic expression as a 1D (column) vector form,
        useful for Voigt notation in tensor calculations.

        Returns
        -------
        sympy.Matrix
            Flattened symbolic expression.
        """
        return self._meshVar.sym_1d

    # Global statistics methods (MPI-aware) for particle data
    # Note: Only methods that make sense for non-uniformly distributed particles
    # are provided. Mean/RMS/variance are NOT provided because particles cluster
    # unevenly in the domain, making these statistics misleading.

    @uw.collective_operation
    def global_max(self, axis=None, out=None, keepdims=False):
        """
        Maximum value across all MPI ranks.

        Finds the maximum value of the particle property across all processors.
        Useful for finding extreme values in particle swarm data.

        Parameters
        ----------
        axis : None, int, or tuple of ints, optional
            Axis or axes along which to operate. By default, flattened input is used.
        out : None, optional
            Alternative output array (not supported, kept for API compatibility).
        keepdims : bool, optional
            If True, reduced axes are left as dimensions with size one.

        Returns
        -------
        UWQuantity or scalar
            Maximum value with units preserved (if variable has units).

        Examples
        --------
        >>> max_temp = temperature_swarm.global_max()
        >>> print(f"Maximum temperature: {max_temp}")

        Notes
        -----
        This is a collective operation - all ranks must call it.
        The result is identical on all ranks.
        """
        from underworld3.utilities.unit_aware_array import UnitAwareArray

        # Wrap data in UnitAwareArray to use its global_max implementation
        temp_array = UnitAwareArray(self.data, units=self._units)
        return temp_array.global_max(axis=axis, out=out, keepdims=keepdims)

    @uw.collective_operation
    def global_min(self, axis=None, out=None, keepdims=False):
        """
        Minimum value across all MPI ranks.

        Finds the minimum value of the particle property across all processors.
        Useful for finding extreme values in particle swarm data.

        Parameters
        ----------
        axis : None, int, or tuple of ints, optional
            Axis or axes along which to operate. By default, flattened input is used.
        out : None, optional
            Alternative output array (not supported, kept for API compatibility).
        keepdims : bool, optional
            If True, reduced axes are left as dimensions with size one.

        Returns
        -------
        UWQuantity or scalar
            Minimum value with units preserved (if variable has units).

        Examples
        --------
        >>> min_pressure = pressure_swarm.global_min()
        >>> print(f"Minimum pressure: {min_pressure}")

        Notes
        -----
        This is a collective operation - all ranks must call it.
        The result is identical on all ranks.
        """
        from underworld3.utilities.unit_aware_array import UnitAwareArray

        temp_array = UnitAwareArray(self.data, units=self._units)
        return temp_array.global_min(axis=axis, out=out, keepdims=keepdims)

    @uw.collective_operation
    def global_sum(self, axis=None, out=None, keepdims=False):
        """
        Sum of values across all MPI ranks.

        Computes the sum of particle property values across all processors.

        Parameters
        ----------
        axis : None, int, or tuple of ints, optional
            Axis or axes along which to operate. By default, flattened input is used.
        out : None, optional
            Alternative output array (not supported, kept for API compatibility).
        keepdims : bool, optional
            If True, reduced axes are left as dimensions with size one.

        Returns
        -------
        UWQuantity or scalar
            Sum with units preserved (if variable has units).

        Notes
        -----
        This is a collective operation - all ranks must call it.
        The result is identical on all ranks.

        Warning: This sum is NOT a physical domain-integrated quantity because
        particles are non-uniformly distributed. For domain integration, use
        the proxy mesh variable with uw.maths.Integral().
        """
        from underworld3.utilities.unit_aware_array import UnitAwareArray

        temp_array = UnitAwareArray(self.data, units=self._units)
        return temp_array.global_sum(axis=axis, out=out, keepdims=keepdims)

    @uw.collective_operation
    def global_norm(self, ord=None):
        """
        L2 norm (Frobenius norm) across all MPI ranks.

        Computes the L2 norm of particle property values: sqrt(sum(x**2))
        across all processors.

        Parameters
        ----------
        ord : {non-zero int, inf, -inf, 'fro', 'nuc'}, optional
            Order of the norm (default: None = 2-norm)

        Returns
        -------
        UWQuantity or scalar
            L2 norm with units preserved (if variable has units).

        Notes
        -----
        This is a collective operation - all ranks must call it.
        The result is identical on all ranks.

        For vectors, computes the Frobenius norm treating the array as flattened.

        Warning: This norm is NOT a physical domain-integrated quantity because
        particles are non-uniformly distributed.
        """
        from underworld3.utilities.unit_aware_array import UnitAwareArray

        temp_array = UnitAwareArray(self.data, units=self._units)
        return temp_array.global_norm(ord=ord)

    @uw.collective_operation
    def global_size(self):
        """
        Total particle count across all MPI ranks.

        Returns the total number of particles across all processors.
        Useful for population monitoring and load balancing diagnostics.

        Returns
        -------
        int
            Total number of particles across all ranks.

        Examples
        --------
        >>> total_particles = swarm_var.global_size()
        >>> local_particles = swarm_var.data.shape[0]
        >>> print(f"Rank has {local_particles} of {total_particles} particles")

        Notes
        -----
        This is a collective operation - all ranks must call it.
        The result is identical on all ranks.
        """
        from underworld3.utilities.unit_aware_array import UnitAwareArray

        temp_array = UnitAwareArray(self.data, units=self._units)
        return temp_array.global_size()

    @timing.routine_timer_decorator
    def save(
        self,
        filename: int,
        compression: Optional[bool] = False,
        compressionType: Optional[str] = "gzip",
        force_sequential=False,
    ):
        """

        Save the swarm variable to a h5 file.

        Parameters
        ----------
        filename :
            The filename of the swarm variable to save to disk.
        compression :
            Add compression to the h5 files (saves space but increases write times with increasing no. of processors)
        compressionType :
            Type of compression to use, 'gzip' and 'lzf' supported. 'gzip' is default. Compression also needs to be set to 'True'.

        force_sequential : activate the serial version of hdf5

        """
        if h5py.h5.get_config().mpi == False and comm.size > 1 and comm.rank == 0:
            warnings.warn(
                "Collective IO not possible as h5py not available in parallel mode. Switching to sequential. This will be slow for models running on multiple processors",
                stacklevel=2,
            )
        if compression == True and comm.rank == 0:
            warnings.warn("Compression may slow down write times", stacklevel=2)
        if filename.endswith(".h5") == False:
            raise RuntimeError("The filename must end with .h5")

        local_data = self.data[:]
        local_n = local_data.shape[0]
        n_components = self.num_components

        if h5py.h5.get_config().mpi == True and not force_sequential:
            # BUGFIX(#151): the previous parallel path called
            #   h5f.create_dataset("data", data=self.data[:])
            # collectively, but each rank passed its own local-sized array.
            # In parallel HDF5 every rank must specify the *same* dataset
            # shape on a collective create_dataset; passing different shapes
            # leaves HDF5's internal metadata inconsistent so the collective
            # close never synchronises, producing a silent hang.
            #
            # Fix: allgather the per-rank sizes, create the dataset at the
            # global shape, then each rank writes its own slice.
            sizes = comm.allgather(local_n)
            total_n = sum(sizes)
            offset = sum(sizes[: comm.rank])

            with h5py.File(f"{filename[:-3]}.h5", "w", driver="mpio", comm=comm) as h5f:
                if compression == True:
                    dset = h5f.create_dataset(
                        "data",
                        shape=(total_n, n_components),
                        dtype=local_data.dtype,
                        chunks=True,
                        compression=compressionType,
                    )
                else:
                    dset = h5f.create_dataset(
                        "data",
                        shape=(total_n, n_components),
                        dtype=local_data.dtype,
                    )
                if local_n > 0:
                    dset[offset : offset + local_n] = local_data
        else:
            # Sequential fallback: rank 0 creates the file and writes its slab,
            # then each higher rank appends in turn. Indentation here matters —
            # the barrier/loop must be outside the rank-0 branch so all ranks
            # synchronise (the previous version nested them inside, leaving
            # higher ranks' data unwritten and rank 0 deadlocked at the
            # barrier with no peers).
            if comm.rank == 0:
                with h5py.File(f"{filename[:-3]}.h5", "w") as h5f:
                    if compression == True:
                        h5f.create_dataset(
                            "data",
                            data=local_data,
                            chunks=True,
                            maxshape=(None, n_components),
                            compression=compressionType,
                        )
                    else:
                        h5f.create_dataset(
                            "data",
                            data=local_data,
                            chunks=True,
                            maxshape=(None, n_components),
                        )

            comm.barrier()
            for proc in range(1, comm.size):
                if comm.rank == proc and local_n > 0:
                    with h5py.File(f"{filename[:-3]}.h5", "a") as h5f:
                        incoming_size = h5f["data"].shape[0]
                        h5f["data"].resize((incoming_size + local_n), axis=0)
                        h5f["data"][incoming_size:] = local_data
                comm.barrier()

        ## Add swarm variable unit metadata to the file
        import json

        # Use preferred selective_ranks pattern for unit metadata
        with uw.selective_ranks(0) as should_execute:
            if should_execute:
                with h5py.File(f"{filename[:-3]}.h5", "a") as h5f:
                    # Add swarm variable unit metadata
                    swarm_metadata = {
                        "coordinate_units": (
                            str(self.swarm.coordinate_units)
                            if hasattr(self.swarm, "coordinate_units")
                            else None
                        ),
                        "variable_units": (
                            str(self.units) if hasattr(self, "units") and self.units else None
                        ),
                        "variable_dimensionality": (
                            str(self.dimensionality) if hasattr(self, "dimensionality") else None
                        ),
                        "units_backend": "pint" if self.has_units else None,
                        "proxy_degree": self._proxy_degree,
                        "num_components": self.num_components,
                        "variable_name": self.name,
                    }

                    # Store in dataset attributes
                    if "data" in h5f:
                        h5f["data"].attrs["units_metadata"] = json.dumps(swarm_metadata)

        # Same quiescence contract as Swarm.save (issue #330): all ranks
        # wait for rank 0's metadata append so an immediate reopen cannot
        # hit HDF5 file locking.
        comm.barrier()

        return

    @timing.routine_timer_decorator
    def write_proxy(self, filename: str):
        """Write this variable's proxy mesh variable to an HDF5 file.

        The proxy is the RBF-interpolated mesh-variable image of the
        particle data (built when the variable was created with
        ``proxy_degree > 0``); this writes that mesh field via
        ``MeshVariable.write``, which is often the most convenient
        checkpoint/visualisation form of particle data.

        Parameters
        ----------
        filename : str
            Output file path, passed directly to
            ``MeshVariable.write`` (conventionally ``*.h5``).

        Notes
        -----
        If the variable has no proxy (``proxy_degree=0`` /
        ``_proxy=False``), nothing is written; a message is printed and
        the call returns.
        """
        # if not proxied, nothing to do. return.
        if not self._meshVar:
            uw.pprint("No proxy mesh variable that can be saved")
            return

        self._refresh_proxy_collective()
        self._meshVar.write(filename)

        return

    @timing.routine_timer_decorator
    def read_timestep(
        self,
        data_filename: str,
        swarmID: str,
        data_name: str,
        index: int,
        outputPath="",
    ):
        """Restore this variable's values from a saved timestep.

        Reads the checkpoint files written by ``Swarm.write_timestep``
        and maps the saved (coordinate, value) pairs onto the *current*
        particles by nearest-neighbour interpolation — the live swarm
        need not have the same particle count or positions as the saved
        one.

        Filename convention (matching ``Swarm.write_timestep(
        data_filename, swarmID, swarmVars=[...], outputPath=...,
        index=...)``):

        * swarm coordinates:
          ``{outputPath}/{data_filename}.{swarmID}.{index:05}.h5``
        * this variable's data:
          ``{outputPath}/{data_filename}.{swarmID}.{data_name}.{index:05}.h5``

        Rank 0 reads both files, so they must exist and be readable there
        (``RuntimeError`` when missing, the read's own error class otherwise),
        and every rank raises the same error.

        Parameters
        ----------
        data_filename : str
            Base name used when the checkpoint was written. (Note: the
            corresponding parameter on ``Swarm.read_timestep`` is
            spelled ``base_filename`` — the two signatures predate a
            common convention.)
        swarmID : str
            Swarm identifier used when the checkpoint was written
            (``swarm_id`` on ``Swarm.read_timestep``).
        data_name : str
            The saved variable's ``name`` (``Swarm.write_timestep``
            embeds each variable's ``.name`` in its data filename).
        index : int
            Timestep index (zero-padded to five digits in the
            filename).
        outputPath : str, optional
            Directory holding the checkpoint files (default: current
            directory).

        Notes
        -----
        MPI-collective. Rank 0 reads the saved data in one shot; the
        saved points are then routed to their owning ranks with the
        same migration rule the live swarm uses, so the rank-local
        nearest-neighbour lookup always sees the correct neighbours.
        """
        # mesh.write_timestep( "test", meshUpdates=False, meshVars=[X], outputPath="", index=0)
        # swarm.write_timestep("test", "swarm", swarmVars=[var], outputPath="", index=0)

        output_base_name = os.path.join(outputPath, data_filename)
        swarmFilename = output_base_name + f".{swarmID}.{index:05}.h5"
        filename = output_base_name + f".{swarmID}.{data_name}.{index:05}.h5"

        print(f"Reading swarm information from {swarmFilename}", flush=True)
        print(f"Reading variable information from {filename}", flush=True)

        # Memory-bounded parallel read. Rank 0 reads the saved file in one
        # shot (this is not chunked — the file is the smallest copy of the
        # data and we hold it for the duration of one ``add_particles`` call;
        # streaming hyperslabs is a follow-up if rank-0 RAM becomes the
        # binding constraint). Saved (coord, value) pairs are then pushed
        # into a transient routing swarm and migrated *with the same rule
        # the live swarm uses* — ``points_in_domain`` plus the centroid
        # fallback inside ``Swarm.migrate``. That co-locates a saved point
        # and the corresponding live particle on the same rank, so the
        # rank-local KDTree always sees the right neighbour.

        n_components = self.num_components
        dim = self.swarm.mesh.dim

        # Only rank 0 reads, so only rank 0 checks the files; its verdict
        # (a file missing or unreadable) is agreed before the collective
        # routing below.
        X_chunk = np.empty((0, dim), dtype=np.float64)
        D_chunk = np.empty((0, n_components), dtype=np.float64)
        problem, error = None, RuntimeError
        if uw.mpi.rank == 0:
            missing = [path for path in (swarmFilename, filename)
                       if not os.path.isfile(os.path.abspath(path))]  # easier to debug abs path
            if missing:
                problem = f"{os.path.abspath(missing[0])} does not exist"
            else:
                try:
                    with (
                        h5py.File(f"{filename}", "r") as h5f_data,
                        h5py.File(f"{swarmFilename}", "r") as h5f_swarm,
                    ):
                        file_dtype = h5f_data["data"].dtype
                        X_chunk = h5f_swarm["coordinates"][()].reshape(-1, dim)
                        D_chunk = h5f_data["data"][()].reshape(-1, n_components)
                        saved_meta = h5f_data["data"].attrs.get("units_metadata")
                except Exception as err:
                    problem, error = _read_failure(err, swarmFilename, filename)
                else:
                    # outside the read's try, so an error-filter warning is not
                    # reported as a read failure
                    # a variable saved when it could be declared in degC: read
                    # into this one, in K, with the mesh variable's message
                    # (decided here, given after the collective verdict below)
                    if saved_meta is not None:
                        import json
                        from underworld3.discretisation.discretisation_mesh_variables import (
                            _saved_in_an_offset_unit)
                        try:
                            meta = json.loads(saved_meta)
                        except (TypeError, ValueError):
                            meta = None
                        saved_units = meta.get("variable_units") if isinstance(meta, dict) else None
                        if isinstance(saved_units, str):
                            _saved_in_an_offset_unit(filename, data_name, saved_units)
                    if self.dtype != file_dtype:
                        warnings.warn(
                            f"{os.path.basename(filename)} dtype ({file_dtype}) "
                            f"does not match {self.name} swarm variable dtype "
                            f"({self.dtype}) which may result in a loss of data.",
                            stacklevel=2,
                        )
        uw.mpi.collective_raise(problem, error=error)
        from underworld3.discretisation.discretisation_mesh_variables import (
            _give_offset_unit_notices)
        _give_offset_unit_notices(stacklevel=3)

        tmp_swarm = uw.swarm.Swarm(self.swarm.mesh)
        saved = SwarmVariable(
            "_read_timestep_saved",
            tmp_swarm,
            vtype=uw.VarType.MATRIX,
            size=(1, n_components),
            dtype=float,
            _proxy=False,
            varsymbol=r"\cal{S}",
        )

        size_before = max(tmp_swarm.dm.getLocalSize(), 0)
        tmp_swarm.add_particles_with_global_coordinates(X_chunk, migrate=False)
        tmp_swarm._invalidate_canonical_data()
        saved.array[size_before:, 0, :] = D_chunk[:, :]

        # Use the same migration rule as the live swarm so saved points and
        # live particles at the same coordinate land on the same rank.
        # ``delete_lost_points=False`` keeps points that ``points_in_domain``
        # rejects on every rank; they fall through to the centroid fallback
        # inside ``Swarm.migrate`` and end up somewhere deterministic.
        tmp_swarm.migrate(remove_sent_points=True, delete_lost_points=False)

        landed_X = tmp_swarm._particle_coordinates.array[...].reshape(-1, dim)
        landed_D = saved.array[:, 0, :]

        if landed_X.shape[0] == 0:
            warnings.warn(
                f"[rank {uw.mpi.rank}] read_timestep: no saved swarm points "
                f"landed locally; '{self.name}' on this rank will not be updated",
                stacklevel=2,
            )
        else:
            kdt = uw.kdtree.KDTree(landed_X)
            # The file holds the storage layout (``save`` writes ``self.data``),
            # one column per stored component, so it goes back into the storage
            # layout: the raw inverse of the write. ``self.array[:, 0, :]`` is
            # that layout only for scalars and vectors; a tensor's array is
            # (N, dim, dim) and a symmetric one stores fewer columns (#984).
            self.data[...] = kdt.rbf_interpolator_local(
                self.swarm._particle_coordinates.data, landed_D, nnn=1
            )

        return


class IndexSwarmVariable(SwarmVariable):
    """
    Integer-valued swarm variable for material tracking.

    IndexSwarmVariable stores integer indices at particle locations, typically
    used for tracking distinct material types. It automatically generates
    symbolic mask expressions for each material index, enabling material-
    dependent properties in constitutive models.

    Collective writes: a write to ``.array`` refreshes the mask proxies, which
    is collective, so every rank makes the write, together, even a rank whose
    selection is empty (``material.array[mask] = 1`` with ``mask`` all False is
    fine; the same write under ``if uw.mpi.rank == 0:`` hangs). Inside
    ``swarm.migration_control()`` the writes are deferred to its exit, which
    every rank leaves together, so there the ranks may write unevenly (not
    when nested inside ``migration_disabled()``, whose exit is rank-local).
    This is the rule mesh-variable writes follow with
    ``uw.synchronised_array_update()``, which does not cover swarm variables.

    Parameters
    ----------
    name : str
        Variable name for identification and I/O.
    swarm : Swarm
        Parent swarm object.
    indices : int
        Number of distinct material indices (default 1).
    proxy_degree : int
        Polynomial degree for mesh projection (default 1).
    proxy_continuous : bool
        Whether mesh proxy is continuous (default True).
    proxy_location : {"integration_points", "nodes", "cells"}, default="integration_points"
        Where the level sets live.

        ``"integration_points"`` (the default): the level sets are stored at
        the points where the assembler evaluates the weak form, so a material
        interface keeps its sub-cell position and each mask is exactly 0 or 1
        (the Ellipsis / Underworld particle-in-cell material mapping). These
        level sets have no gradient of their own, so a derivative of a mask in
        a weak form is refused rather than silently answered with zero;
        ``uw.function.evaluate`` still answers, by fitting per cell.

        ``"nodes"``: a continuous field per material. A node on an interface
        averages both materials, so the cells either side see a property that
        is neither, and the smear is about one cell wide however many
        particles you add — it is a property of the basis, not of the swarm.
        Kept for continuity with existing models; measurably the worst of the
        three at an interface (layered Couette: 8.0e-2 against 1.8e-7).

        ``"cells"``: a polynomial material fraction per cell, clamped to
        [0, 1] and renormalised. Sharp at cell edges and DIFFERENTIABLE — the
        one to choose when a solve needs the gradient of a material property.

        ``proxy_continuous`` applies only to ``"nodes"``.
    proxy_sampling : {"nearest", "share"}, optional
        Only for ``proxy_location="integration_points"``; defaults to
        ``"nearest"``.

        ``"nearest"``: each integration point takes the material of its
        nearest particle, so the masks are 0 or 1 and sum to 1 by
        construction. Nothing is mixed, so no mixing assumption is made. The
        error falls as particles are added until the quadrature rule limits
        it — about eight particles per cell on P2 velocity, after which the
        mesh, not the swarm, is what to refine.

        ``"share"``: each integration point takes the material FRACTIONS of
        the particles it speaks for (the cell-restricted Voronoi share), so a
        cell the interface crosses carries fractional masks. Use it when the
        material genuinely is a sub-cell mixture rather than an interface, and
        note the trap: :meth:`createMask` blends properties arithmetically,
        which is a Voigt (equal-strain-rate) average, and on a sharp contrast
        that does not converge with particle density — 3.5e-2 flat, against
        1.2e-2 for the same masks blended harmonically. Fractions are only
        worth having when you have chosen the mixing rule deliberately.

    Examples
    --------
    >>> material = IndexSwarmVariable("M", swarm, indices=3)
    >>> material.data[:] = 0  # Set all particles to material 0
    >>> # Use sym[i] as multiplier for material i properties
    >>> viscosity = material.sym[0] * 1e20 + material.sym[1] * 1e21

    See Also
    --------
    SwarmVariable : Base class for particle-supported variables.
    """

    @timing.routine_timer_decorator
    def __init__(
        self,
        name,
        swarm,
        indices=1,
        proxy_degree=1,
        proxy_continuous=True,
        proxy_location="integration_points",
        proxy_sampling=None,
        update_type=0,
        npoints=5,
        radius=0.5,
        npoints_bc=2,
        ind_bc=None,
        varsymbol=None,
    ):
        self.indices = indices
        proxy_sampling = _validate_index_proxy_sampling(proxy_location, proxy_sampling)
        if update_type != 0 and proxy_location != "nodes":
            import warnings

            warnings.warn(
                f"update_type={update_type} selects between two NODAL fill "
                f"algorithms and has no effect at proxy_location="
                f"{proxy_location!r}; pass proxy_location='nodes' if that is "
                "what you meant.",
                stacklevel=2,
            )
        self._cell_projector = None
        self.nnn = npoints
        self.radius_s = radius  # **2 # changed to radius
        self.update_type = update_type
        if self.update_type == 1:
            self.nnn_bc = npoints_bc
            self.ind_bc = ind_bc

        # These are the things we require of the generic swarm variable type
        super().__init__(
            name,
            swarm,
            size=1,
            vtype=None,
            dtype=int,
            proxy_degree=proxy_degree,
            proxy_continuous=proxy_continuous,
            _proxy=False,
            varsymbol=varsymbol,
        )
        # AFTER super().__init__, which sets _proxy_location / _proxy_sampling
        # from its own defaults (this class does not forward the arguments,
        # since the base single-proxy _meshVar is not built here at all).
        self._proxy_location = proxy_location
        self._proxy_sampling = proxy_sampling

        # The indices variable defines how many "level set" maps we create as components in the proxy variable

        import sympy

        self._MaskArray = sympy.Matrix.zeros(1, self.indices)
        self._meshLevelSetVars = [None] * self.indices

        for i in range(indices):
            # "_<k>_" keeps its trailing separator through cleaning, so the
            # numbered names of different indices cannot coincide.
            lname = _owned_name(
                self.swarm.mesh, name + R"^{[" + str(i) + R"]}",
                lambda k, i=i: f"{name}_{k}_" + R"^{[" + str(i) + R"]}", self)
            if proxy_location == "integration_points":
                self._meshLevelSetVars[i] = uw.discretisation.IntegrationPointVariable(
                    lname, self.swarm.mesh,
                )
            elif proxy_location == "cells":
                self._meshLevelSetVars[i] = uw.discretisation.MeshVariable(
                    lname, self.swarm.mesh, num_components=1,
                    degree=proxy_degree, continuous=False,
                )
            else:
                self._meshLevelSetVars[i] = uw.discretisation.MeshVariable(
                    lname, self.swarm.mesh, num_components=1,
                    degree=proxy_degree, continuous=proxy_continuous,
                )
            _mark_made_by(self._meshLevelSetVars[i], self)
            self._MaskArray[0, i] = self._meshLevelSetVars[i].sym[0, 0]

        # Initialize lazy evaluation state
        self._proxy_stale = True  # Proxy variables need initial update

        return

    def _update(self):
        """
        Backward compatibility wrapper for _update_proxy_variables.

        Maintains existing API while implementing lazy evaluation internally.
        """
        self._update_proxy_variables()

    def _on_data_changed(self):
        """
        Hook called by unified data callback when canonical data changes.

        For IndexSwarmVariable, this marks proxy variables as stale for lazy evaluation.
        This replaces the complex custom array override with a simple hook.
        """
        self._proxy_stale = True

    def _update_proxy_if_stale(self):
        """
        Refresh the level-set proxy variables if they are marked stale.

        Overrides the base implementation (which requires ``self._meshVar``;
        an IndexSwarmVariable keeps its proxies in ``_meshLevelSetVars``
        instead). Called by the agreed refresh only
        (``Swarm._sync_before_assembly``).
        """
        if not self._proxy_stale or self._updating_proxy:
            return

        # Fossil-variable contract — see the base implementation: a
        # variable that outlives its (weakly-referenced) parent swarm keeps
        # the last level-set projection and warns instead of raising.
        if self._warn_if_fossil():
            return

        try:
            self._updating_proxy = True
            self._update_proxy_variables()
            self._proxy_stale = False
        finally:
            self._updating_proxy = False

    # This is the sympy vector interface - it's meaningless if these are not spatial arrays
    @property
    def sym(self):
        """
        Symbolic mask array: one level-set proxy per material index.

        Taking it does not refresh the proxies; whatever reads their numbers
        refreshes them first, on every rank together (see
        :attr:`SwarmVariable.sym`).
        """
        self._warn_if_fossil()
        return self._MaskArray

    @property
    def sym_1d(self):
        """
        One-dimensional symbolic mask array (alias for :attr:`sym`).

        Returns the same symbolic mask array as :attr:`sym`, provided for API
        compatibility with other variable types that distinguish between
        multi-dimensional and flattened representations.

        Returns
        -------
        sympy.Matrix
            Symbolic mask array of shape (indices, 1).

        See Also
        --------
        sym : Primary symbolic mask array access.
        """
        return self._MaskArray

    # We can  also add a __getitem__ call to access each mask

    def __getitem__(self, index):
        return self.sym[index]

    def createMask(self, funcsList):
        """
        Create a material-weighted symbolic expression from per-material values.

        This method creates a SymPy expression that combines multiple material
        properties using the index variable's symbolic masks. The result can be
        used directly in Underworld's solver equations.

        Parameters
        ----------
        funcsList : list or tuple
            List of values or symbolic expressions, one per material index.
            Length must equal :attr:`indices`.

        Returns
        -------
        sympy.Basic
            Symbolic expression: ``sum(funcsList[i] * mask[i] for i in indices)``.

        Raises
        ------
        RuntimeError
            If ``funcsList`` is not a list/tuple or has wrong length.

        Examples
        --------
        >>> # Define viscosity per material
        >>> viscosity = material.createMask([1e21, 1e20, 1e22])  # 3 materials
        >>> # Use in solver
        >>> stokes.constitutive_model.viscosity = viscosity

        See Also
        --------
        visMask : Create visualization mask showing material indices.
        """

        if not isinstance(funcsList, (tuple, list)):
            raise RuntimeError("Error input for createMask() - wrong type of input")

        if len(funcsList) != self.indices:
            raise RuntimeError("Error input for createMask() - wrong length of input")

        symo = sympy.S.Zero
        for i in range(self.indices):
            symo += funcsList[i] * self._MaskArray[i]

        return symo

    def viewMask(self, expr):
        """
        Decompose a masked expression into per-material components.

        .. note::
            This method is not yet implemented. Currently returns None.

        Takes a symbolic expression created by :meth:`createMask` and extracts
        the individual material-specific components.

        Parameters
        ----------
        expr : sympy.Basic
            A masked symbolic expression created by :meth:`createMask`.

        Returns
        -------
        list or None
            List of symbolic expressions, one per material index.
            Currently returns None (not implemented).

        See Also
        --------
        createMask : Create a masked expression from per-material values.
        """
        # TODO: Implement decomposition of masked expressions
        # output = []
        # for i in range(self.indices):
        #     tmp = {}
        #     for j in range(self.indices):
        #         if i == j: pass
        #         tmp
        # return output
        pass

    def visMask(self):
        """
        Create a visualization mask showing material indices.

        Returns a symbolic expression where each material region shows its
        index value (0, 1, 2, ...). Useful for visualization and debugging
        of material distributions.

        Returns
        -------
        sympy.Basic
            Symbolic expression evaluating to material index at each point.

        Examples
        --------
        >>> vis_field = material.visMask()
        >>> values = uw.function.evaluate(vis_field, swarm.data)
        >>> # values[i] gives material index at particle i

        See Also
        --------
        createMask : Create arbitrary material-weighted expressions.
        """
        return self.createMask(list(range(self.indices)))

    def view(self):
        """
        Show information on IndexSwarmVariable
        """
        uw.pprint(f"IndexSwarmVariable {self}")
        uw.pprint(f"Numer of indices {self.indices}")

    def _update_index_proxies_from_particles(self):
        r"""Fill the level sets directly from the particles, with no nodal step.

        ``proxy_location="integration_points"`` with ``proxy_sampling="nearest"``
        (the default): every integration point takes the material of its
        NEAREST PARTICLE, so each level set is exactly 0 or 1 there and the
        masks sum to 1 by construction. That is the Ellipsis / Underworld
        particle-in-cell material mapping: the interface keeps its sub-cell
        position, no node averages two materials, and no reconstruction can
        overshoot into a negative viscosity.

        ``proxy_sampling="share"``: every integration point takes the material
        FRACTIONS of the particles it speaks for — those whose nearest
        integration point within their own cell is this one. Every particle
        contributes; a cell the interface crosses carries fractional masks.
        See the class docstring for when that is what you want, and for the
        mixing-rule trap that comes with it.

        ``proxy_location="cells"``: each level set is the least-squares
        polynomial through the cell's own particle indicators
        (:class:`~underworld3.utilities.cell_polynomial_projection.CellPolynomialProjector`),
        clamped to :math:`[0, 1]` and renormalised so the masks still sum to 1.
        A material fraction per cell, with a gradient, sharp at cell edges.
        """
        from underworld3.utilities.cell_polynomial_projection import CellPolynomialProjector

        # Collective read/write sequence: every rank walks the same variables
        # (only the values differ), as in the nodal path's starved-rank guard.
        # One particle is enough here, unlike the nodal path's weighted
        # average: the nearest-particle answer is well defined from a single
        # particle, and the cell fit falls back to its patch. Only a rank with
        # NO particles has nothing to say.
        starved = self.swarm.local_size < 1
        if starved:
            if self.swarm._population_generation > 0:
                import warnings

                warnings.warn(
                    f"IndexSwarmVariable proxy update: rank {uw.mpi.rank} holds "
                    f"{max(self.swarm.local_size, 0)} particles; level-set "
                    f"variables for '{self.clean_name}' left unchanged on this rank.",
                    stacklevel=2,
                )
            for var in self._meshLevelSetVars:
                var.data[:, 0] = var.data[:, 0]          # keep, but write collectively
            return

        Xp = np.asarray(self.swarm._particle_coordinates.data)
        idx = np.asarray(self.data).reshape(-1).astype(int)
        indicator = (idx[:, None] == np.arange(self.indices)[None, :]).astype(float)

        if self._proxy_location == "integration_points":
            if self._proxy_sampling == "share":
                # A mean of rows that each sum to 1 still sums to 1, and the
                # empty-share fallback is one particle's 0/1 row, so the masks
                # remain a partition of unity whatever the sampling density.
                U = self._share_to_integration_points(
                    self._meshLevelSetVars[0], indicator
                )
            else:
                # Every level set is stored at the same points, so the
                # nearest-particle lookup is done once for all of them.
                tree = uw.kdtree.KDTree(Xp)
                _, nearest = tree.query(
                    np.asarray(self._meshLevelSetVars[0].coords_nd),
                    k=1, sqr_dists=False,
                )
                U = indicator[np.asarray(nearest).reshape(-1)]
            for ii, var in enumerate(self._meshLevelSetVars):
                var.data[:, 0] = U[:, ii]
            return

        # "cells": one fit for every index at once (the level sets share a basis)
        projector = self._cell_projector
        if (projector is None or projector.var is not self._meshLevelSetVars[0]
                or projector.geometry_version != self.swarm.mesh._geometry_version):
            projector = CellPolynomialProjector(self._meshLevelSetVars[0])
            self._cell_projector = projector
        old = np.column_stack([np.asarray(v.data[:, 0]) for v in self._meshLevelSetVars])
        U = projector.fit(Xp, indicator, old=old)
        # A fitted indicator can leave [0, 1]; clamp, then renormalise so the
        # masks remain a partition of unity (createMask stays a weighted mean).
        U = np.clip(U, 0.0, 1.0)
        total = U.sum(axis=1)
        good = total > 1.0e-12
        U[good] /= total[good, None]
        for ii, var in enumerate(self._meshLevelSetVars):
            var.data[:, 0] = U[:, ii]

    def _update_proxy_variables(self):
        """
        This method updates the proxy mesh (vector) variable for the index variable on the current swarm locations

        Here is how it works:

            1) for each particle, create a distance-weighted average on the node data
            2) for each index in the set, we create a mask mesh variable by mapping 1.0 wherever the
               index matches and 0.0 where it does not.

        NOTE: If no material is identified with a given nodal value, the default is to impose
        a near-neighbour hunt for a valid material and set that one

        ## ToDo: This should be revisited to match the updated master copy of _update

        update_type 0: assign the particles to the nearest mesh_levelset nodes, and calculate the value on nodes from them.
        update_type 1: calculate the material property value on mesh_levelset nodes from the nearest N particles directly.

        ``proxy_location`` other than ``"nodes"`` takes neither route: see
        :meth:`_update_index_proxies_from_particles`.
        """
        if self._proxy_location != "nodes":
            self._update_index_proxies_from_particles()
            return
        # Starved-rank guard (SWARM-07): with <= 1 local particles the
        # nearest-neighbour machinery cannot run — KDTree construction on an
        # empty coordinate array raises IndexError, aborting/hanging the
        # collective proxy update — and there is nothing to project anyway.
        # Leave this rank's level-set nodal values unchanged and warn. Every
        # rank still enters the (collective) access contexts below so ranks
        # holding particles can proceed.
        starved = self.swarm.local_size <= 1
        if starved and self.swarm._population_generation > 0:
            # (silent for a never-populated swarm — creation-time .sym
            # touches are expected; see the equivalent guard in
            # _rbf_to_meshVar)
            import warnings

            warnings.warn(
                f"IndexSwarmVariable proxy update: rank {uw.mpi.rank} holds "
                f"{max(self.swarm.local_size, 0)} particles; level-set "
                f"variables for '{self.clean_name}' left unchanged on this "
                "rank.",
                stacklevel=2,
            )

        if self.update_type == 0:
            if not starved:
                # Use non-dimensional coordinates for internal level set KDTree
                kd = self._meshLevelSetVars[0]._get_kdtree()

                n_distance, n_indices = kd.query(
                    self.swarm._particle_coordinates.data, k=self.nnn, sqr_dists=False
                )
                kd_swarm = self.swarm._get_kdtree()
                # n, d, b = kd_swarm.find_closest_point(self._meshLevelSetVars[0].coords)
                # coords_nd: kd_swarm indexes non-dimensional particle
                # coordinates (issue #426).
                d, n = kd_swarm.query(
                    self._meshLevelSetVars[0].coords_nd, k=1, sqr_dists=False
                )

                # Which (particle, node) pairs are valid:
                # - node is at same distance as the nearest node
                # - node is within radius_s
                is_nearest = np.isclose(n_distance, n_distance[:, [0]])
                within_radius = n_distance < self.radius_s
                valid = is_nearest & within_radius

                # IDW weights (only for valid pairs; others zeroed)
                weights = 1.0 / (n_distance + 1e-16)
                weights[~valid] = 0.0

                # Total weight per node — material independent, compute once
                n_mesh_nodes = self._meshLevelSetVars[0].data.shape[0]
                w = np.zeros(n_mesh_nodes)
                np.add.at(w, n_indices, weights)

            for ii in range(self.indices):
                meshVar = self._meshLevelSetVars[ii]

                # MeshVariable reads/writes perform collective ghost
                # synchronisation, so every rank must execute exactly the
                # same read-then-write sequence per level set: compute into
                # a LOCAL buffer first, then issue a single symmetric write.
                # (The previous in-context formulation issued a
                # data-dependent number of writes per rank — the deferred
                # sync at access-exit then ran mismatched collectives.)
                final_values = np.array(meshVar.data[:, 0], copy=True)

                if not starved:
                    # Material presence mask: (n_particles, 1) for broadcasting
                    mat_mask = (self.data.flatten() == ii).astype(weights.dtype)[:, None]

                    # Weighted sum per node
                    node_values = np.zeros(final_values.shape[0])
                    np.add.at(node_values, n_indices, weights * mat_mask)

                    # Normalize
                    node_values[w > 0] /= w[w > 0]
                    final_values = node_values

                    # if there is no material found,
                    # impose a near-neighbour hunt for a valid material and set that one
                    ind_w0 = np.where(w == 0.0)[0]
                    if len(ind_w0) > 0:
                        ind_ = np.where(self.data[n[ind_w0]] == ii)[0]
                        if len(ind_) > 0:
                            final_values[ind_w0[ind_]] = 1.0

                # single symmetric write (starved ranks write back their
                # current values, i.e. the proxy is left unchanged there)
                meshVar.data[:, 0] = final_values
        elif self.update_type == 1:
            if not starved:
                kd = uw.kdtree.KDTree(self.swarm._particle_coordinates.data)
                # coords_nd: the tree above is non-dimensional (issue #426).
                n_distance, n_indices = kd.query(
                    self._meshLevelSetVars[0].coords_nd, k=self.nnn, sqr_dists=False
                )

                # IDW weights and validity mask for all (node, particle) pairs
                valid = n_distance < self.radius_s
                a = 1.0 / (n_distance + 1e-16)
                a[~valid] = 0.0

                # Total weight per node (material-independent)
                w = a.sum(axis=1)

                # Handle boundary nodes: restrict to nnn_bc particles
                if hasattr(self, 'ind_bc') and self.ind_bc is not None:
                    bc_idx = np.array(list(self.ind_bc))
                    bc_idx = bc_idx[bc_idx < a.shape[0]]
                    if len(bc_idx) > 0:
                        valid_bc = n_distance[bc_idx, :self.nnn_bc] < self.radius_s
                        a_bc = 1.0 / (n_distance[bc_idx, :self.nnn_bc] + 1e-16)
                        a_bc[~valid_bc] = 0.0
                        w_bc = a_bc.sum(axis=1)

                        a[bc_idx] = 0.0
                        a[bc_idx, :self.nnn_bc] = a_bc
                        w[bc_idx] = w_bc

            for ii in range(self.indices):
                meshVar = self._meshLevelSetVars[ii]

                # MeshVariable reads/writes perform collective ghost
                # synchronisation, so every rank must execute exactly the
                # same read-then-write sequence per level set (same pattern
                # as update_type=0 above). Starved ranks read their current
                # proxy values and write them back unchanged; populated ranks
                # compute and write new values.
                final_values = np.array(meshVar.data[:, 0], copy=True)

                if not starved:
                    # Material presence at each (node, particle) pair
                    # self.data has shape (n_particles, 1); flatten to (n_particles,)
                    # so fancy indexing yields (n_nodes, nnn) — matching `a`.
                    mat_present = (self.data.flatten()[n_indices] == ii).astype(a.dtype)

                    # Weighted sum per node, then normalize
                    node_values = (a * mat_present).sum(axis=1)
                    node_values[w > 0] /= w[w > 0]
                    final_values = node_values

                    # if there is no material found,
                    # impose a near-neighbour hunt for a valid material and set that one
                    ind_w0 = np.where(w == 0.0)[0]
                    if len(ind_w0) > 0:
                        ind_ = np.where(self.data[n_indices[ind_w0]] == ii)[0]
                        if len(ind_) > 0:
                            final_values[ind_w0[ind_]] = 1.0

                # single symmetric write (starved ranks write back their
                # current values, i.e. the proxy is left unchanged there)
                meshVar.data[:, 0] = final_values
        return


## New - Basic Swarm (no PIC skillz)
## What is missing:
##  - no celldm
##  - PIC layouts of particles are not directly available / must be done by hand
##  - No automatic migration - must compute ranks for the particle swarms
##  - No automatic definition of coordinate fields (need to add by hand)


# How far from a facet centroid, in facet extents (the largest centroid-to-corner
# distance), a point the analytic closure did not restore can still be outside the
# mesh: it lies in the gap between a flat facet and the curved wall, within an
# extent of that facet's centroid plus the gap's depth (the sagitta, a small
# fraction of an extent). Half an extent of margin.
_FACET_REACH = 1.5


class _InteriorGrid:
    """A uniform grid over a mesh's boundary facets marking the cells that lie
    wholly inside the mesh and beyond reach of every facet, for setting interior
    points aside with one array lookup (#1446)."""

    # cells at most: the grid is built once per facet geometry, one tree query
    # per cell; cells of half an extent where that allows
    MAX_CELLS = 200_000

    def __init__(self, fpts, normals, centroids, extent, tree):
        corners = fpts.reshape(-1, fpts.shape[-1])
        dim = corners.shape[1]
        span = corners.max(axis=0) - corners.min(axis=0)
        cell = max(0.5 * extent, float(np.prod(span) / self.MAX_CELLS) ** (1.0 / dim))
        self.lo = corners.min(axis=0) - cell
        self.cell = cell
        self.shape = tuple(int(n) for n in np.ceil((span + 2.0 * cell) / cell).astype(int))
        centres = self.lo + (np.indices(self.shape).reshape(dim, -1).T + 0.5) * cell
        dc, ic = tree.query(np.ascontiguousarray(centres), k=1, sqr_dists=False)
        dc = np.asarray(dc, dtype=float).reshape(-1)
        ic = np.asarray(ic).reshape(-1)
        side = np.einsum("pd,pd->p", centres - centroids[ic], normals[ic])
        half_diagonal = 0.5 * cell * np.sqrt(dim)
        # every point of such a cell is beyond reach (_FACET_REACH) of every
        # centroid, and the cell's centre is inside its nearest facet's plane by
        # more than the cell's half diagonal
        self.interior = ((dc > _FACET_REACH * extent + half_diagonal)
                         & (side < -half_diagonal)).reshape(self.shape)

    def holds_interior(self, pts):
        """True for each point in an interior cell (False off the grid)."""
        g = np.floor((pts - self.lo) / self.cell).astype(np.int64)
        on = np.all((g >= 0) & (g < np.array(self.shape)), axis=1)
        out = np.zeros(pts.shape[0], dtype=bool)
        out[on] = self.interior[tuple(g[on].T)]
        return out


def _facet_search_structures(fpts, normals):
    """``(centroids, extent, tree, grid)`` for a facet geometry: the facet
    centroids, the largest centroid-to-corner distance, a kd-tree on the
    centroids and an :class:`_InteriorGrid`."""
    centroids = fpts.mean(axis=1)
    extent = float(np.max(np.linalg.norm(fpts - centroids[:, None, :], axis=2)))
    tree = uw.kdtree.KDTree(np.ascontiguousarray(centroids))
    grid = _InteriorGrid(fpts, normals, centroids, extent, tree)
    return centroids, extent, tree, grid


class Swarm(Stateful, uw_object):
    """
    A basic particle swarm implementation for Lagrangian particle tracking and data storage.

    The UW `Swarm` class provides a simplified particle management system that uses
    PETSc's DMSWARM_BASIC type. Unlike the standard `Swarm` class, this implementation
    does not rely on PETSc to determine ranks for particle migration but instead uses
    our own kdtree neighbour-domain computations.

    This class is preferred for most operations except where particle / cell relationships
    are always required.

    Parameters
    ----------
    mesh : uw.discretisation.Mesh
        The mesh object that defines the computational domain for particle operations.
        Particles will be associated with this mesh for spatial queries and operations.
    recycle_rate : int, optional
        Particle recycling (streak swarms) is NOT implemented: values > 1
        raise ``NotImplementedError``. The parameter is retained so that
        existing calls passing the default (0 or 1, meaning no recycling)
        keep working.
    verbose : bool, optional
        Enable verbose output for debugging and monitoring particle operations.
        Default is False.

    Examples
    --------
    Create a basic swarm and populate with particles:

    >>> import underworld3 as uw
    >>> mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0,0), maxCoords=(1,1))
    >>> swarm = uw.swarm.Swarm(mesh=mesh)
    >>> swarm.populate(fill_param=2)

    Add custom particle data:

    >>> temperature = swarm.add_variable("temperature", 1)
    >>> velocity = swarm.add_variable("velocity", mesh.dim)

    Particle migration after coordinate updates:

    Note: writing particle coordinates (via ``swarm._particle_coordinates.data``
    or the ``coords`` setter) marks the swarm for migration; the collective
    ``migrate()`` itself is DEFERRED to the next collective point — a
    ``migration_control()`` context exit, an explicit ``swarm.migrate()``,
    or solve entry — never run per-write (uneven writes would deadlock).

    Note: `swarm.populate` uses a the mesh point locations for discontinuous interpolants to
    determine the particle locations.

    """

    instances = 0

    def describe(self, depth=4):
        """What this swarm is, as data: its particle count and its mesh, with
        its variables as children."""
        from underworld3.utilities.describe import record
        facts = {"mesh": getattr(getattr(self, "mesh", None), "name", None)}
        try:
            facts["particles on this rank"] = int(self.local_size)
        except Exception:
            pass
        children = []
        if depth > 0:
            try:
                variables = list(self.vars.values())
            except Exception:
                variables = []
            for var in variables:
                if hasattr(var, "describe"):
                    try:
                        children.append(var.describe(depth=depth - 1))
                    except Exception:
                        continue
        summary = "particle swarm" + (f", {facts['particles on this rank']} particles on this rank"
                                      if "particles on this rank" in facts else "")
        return record("swarm", getattr(self, "name", None), summary, facts=facts, children=children)

    @timing.routine_timer_decorator
    def __init__(self, mesh, recycle_rate=0, verbose=False, clip_to_mesh=True):
        # Particle recycling (streak swarms) was excised in 2026-07: the
        # machinery had been broken (NameError) and untested for some time
        # (audit finding SWARM-08). Refuse rather than crash later.
        if recycle_rate > 1:
            raise NotImplementedError(
                "Particle recycling / streak swarms (recycle_rate > 1) are not "
                "implemented. Construct the Swarm without recycle_rate and manage "
                "particle re-seeding explicitly (e.g. add_particles_with_coordinates)."
            )

        Swarm.instances += 1

        self.verbose = verbose
        self._clip_to_mesh = clip_to_mesh

        import underworld3 as uw

        model = uw.get_default_model()

        # Register mesh with model if not already present
        model._register_mesh(mesh)

        # The swarm holds its mesh. Found by id in the model's weak registry,
        # a mesh nobody else held was freed under the swarm at the next
        # collection, and an unrelated later mesh at a reused address could
        # answer for it.
        self._mesh = mesh

        self._model_ref = weakref.ref(model)
        self.dim = mesh.dim
        self.cdim = mesh.cdim

        # The mesh geometry the particles were last binned on
        self._mesh_geometry_version = mesh._geometry_version

        # Informational counter incremented at every particle-population
        # mutation site (populate, migrate, add_particles_*, advection
        # remesh). NOT a snapshot-restore invalidation gate — restore
        # rebuilds the local population from the snapshot regardless of
        # what happened in between. Useful for logging, debugging, and
        # any cache that wants to know "did the population change?"
        # See docs/developer/design/in_memory_checkpoint_design.md.
        self._population_generation = 0

        # Register this swarm with the mesh for coordinate change notifications
        mesh.register_swarm(self)

        self.dm = PETSc.DMSwarm().create()
        # Use cdim (embedding dim), not dim (topological). On manifold
        # meshes (e.g. SphericalManifold: dim=2, cdim=3) coordinates are
        # cdim-vectors and the DMSwarmPIC_coor field is registered at
        # cdim blocksize. Setting the swarm's intrinsic dim here keeps
        # PETSc's bookkeeping consistent with the coord-field shape.
        # On volume meshes dim == cdim so this is a no-op.
        self.dm.setDimension(self.cdim)
        self.dm.setType(SwarmType.DMSWARM_BASIC.value)
        self._data = None

        ####

        # Retained attribute: always 0 or 1 (no recycling) — see the
        # NotImplementedError guard above.
        self.recycle_rate = recycle_rate

        # dictionary for variables
        # Using WeakValueDictionary to prevent circular references
        self._vars = weakref.WeakValueDictionary()

        # add variable to handle particle coords - match name from PIC_Swarm for consistency
        self._building = True
        self._coord_var = SwarmVariable(
            "DMSwarmPIC_coor",
            self,
            self.cdim,
            dtype=float,
            _register=True,
            _proxy=False,
            rebuild_on_cycle=False,
        )

        # add variable to handle particle ranks - this exists on the PETSc machinery already
        self._rank_var = SwarmVariable(
            "DMSwarm_rank",
            self,
            1,
            dtype=int,
            _register=False,
            _proxy=False,
            rebuild_on_cycle=False,
        )

        # add variable to hold swarm coordinates during position updates
        self._X0 = uw.swarm.SwarmVariable(
            "DMSwarm_X0",
            self,
            self.cdim,
            dtype=float,
            _register=True,
            _proxy=False,
            rebuild_on_cycle=False,
        )
        self._building = False

        self._X0_uninitialised = True
        # Callables run at the top of advection(), before any particle moves:
        # a Lagrangian history registers its first sampling here so it sees
        # the field at the launch positions, not at the landing ones.
        self._pre_advection_hooks = []
        # Population control: a dict of repopulate() keyword arguments (or
        # None). When set, advection() ends with repopulate(**population_control)
        # so no cell is left starved before the next fit of a cells proxy.
        self.population_control = None
        # Outflow walls (#1446): boundary names a particle may leave through,
        # and the counts of those that did (cumulative, and in the last step).
        self._outflow_boundaries = ()
        self.left_through = {}
        self.left_through_last_step = {}
        self._index = None
        # Particle -> proxy-node transfer operators, keyed by geometry and
        # stencil and shared by every proxied variable of this swarm. Entries
        # carry the kd-tree they were built from, so they self-invalidate.
        self._proxy_interpolation_cache = {}
        self._proxy_cache_geometry_version = None
        self._migration_disabled = False

        # Deterministic (SPMD-consistent) creation index — used to order
        # collective per-swarm operations identically on every rank.
        self._instance_number = Swarm.instances

        # Names of variables whose canonical writes were made while
        # _migration_disabled was set: the PETSc pack is deferred (not
        # discarded) and flushed by _flush_pending_petsc_sync() at context
        # exit (SWARM-04).
        self._pending_petsc_sync = set()

        # Set when particle coordinates are written through the modern
        # interface; the actual (collective) migrate() is deferred to the
        # next collective point — migration-context exit or solve entry —
        # never run per-write, which would deadlock when ranks write
        # unevenly (SWARM-03).
        self._needs_migration = False

        # SPMD-consistent guard: while True, _sync_before_assembly() must NOT
        # run the deferred migration. Set by advection() around its substep
        # loop — its velocity evaluations pass through Mesh.update_lvec(), and
        # a migrate() there would reorder particle rows between the coordinate
        # array and the velocity array captured from it. advection() runs its
        # own migrate() at the end.
        self._deferred_migration_suspended = False

        super().__init__()

        # Register with the same model already captured in self._model_ref
        # above (not a fresh ``get_default_model()`` call) so that
        # ``__del__`` deregisters from the same registry it registered with,
        # even if the default model is swapped mid-session.
        model._register_swarm(self)

    def __del__(self):
        """Cleanup swarm: unregister from mesh and model, destroy the DM.

        Three steps: drop the mesh-side weak-set entry, drop the model-side
        registry entry (which also forgets any SwarmVariables that belonged
        to this swarm), and call ``self.dm.destroy()`` to release the PETSc
        DMSwarm and its registered fields.

        Historically the model registry kept a strong reference to every
        swarm and ``__del__`` did not call ``dm.destroy()`` — both leaks
        accumulated quickly inside time-stepping loops that build transient
        swarms (global expression evaluation, checkpoint reads, mesh
        adaptation transfers). The registry is now a ``WeakValueDictionary``
        and ``__del__`` cleans up its own resources.
        """
        try:
            if hasattr(self, "mesh") and self.mesh is not None:
                self.mesh.unregister_swarm(self)
        except (AttributeError, ReferenceError, RuntimeError):
            # Mesh/Model may have already been garbage collected, which is fine
            pass
        try:
            model = self._model_ref() if hasattr(self, "_model_ref") else None
            if model is not None:
                model._unregister_swarm(self)
        except (AttributeError, ReferenceError, RuntimeError):
            pass
        try:
            if hasattr(self, "dm") and self.dm is not None:
                self.dm.destroy()
        except Exception:
            # DM may already have been destroyed (e.g. by Mesh.adapt) or
            # PETSc may be finalising. Either way, nothing more we can do.
            pass

    def _invalidate_canonical_data(self):
        """Drop cached array views on the coordinates and every registered variable.

        Required after any operation that bypasses :meth:`Swarm.migrate` but
        still mutates particle layout — notably the bare ``self.dm.migrate(...)``
        used by round-trip evaluation patterns. Calling :meth:`Swarm.migrate`
        already does this internally; call this directly only when you used the
        underlying DMSwarm migrate.
        """
        if hasattr(self, "_particle_coordinates") and self._particle_coordinates is not None:
            self._particle_coordinates._canonical_data = None
        # ``self._vars`` may be a WeakValueDictionary whose values disappear
        # asynchronously during GC; iterate a snapshot.
        for var in list(self._vars.values()):
            if hasattr(var, "_canonical_data"):
                var._canonical_data = None
            # Mark the proxy stale (lazy) so it re-interpolates on next access.
            # NB: set the flag directly rather than calling var._update() —
            # IndexSwarmVariable._update() is EAGER (_update_proxy_variables),
            # so calling it here re-interpolates the proxy on every invalidation
            # (i.e. every swarm.access write), an O(100 MiB) leak over a time loop
            # (tests/test_0006_memory_leak.py). The proxy refreshes where it is
            # next read, on every rank together (_sync_before_assembly).
            if hasattr(var, "_proxy_stale"):
                var._proxy_stale = True

        # Invalidate cached spatial index
        self._kdtree = None
        self._owning_cells_cache = None

    def _flush_pending_petsc_sync(self, agree=True):
        """Pack canonical arrays written while migration was suppressed.

        Writes made inside ``migration_control()`` / ``migration_disabled()``
        land in each variable's canonical array but their PETSc pack is
        deferred (see the sync callbacks). This flushes them into the DMSwarm
        fields. Called on migration-context exit and defensively at
        :meth:`migrate` entry; a no-op when nothing is pending (SWARM-04).

        COLLECTIVE when ``agree`` (from :meth:`migrate`, :meth:`repopulate`
        and a deferring ``migration_control`` exit): the names pending on any
        rank are flushed on every rank, in one order, because packing an
        :class:`IndexSwarmVariable` refreshes its proxies collectively; a rank
        that wrote nothing to a variable still enters that refresh. So inside
        ``migration_control()`` the ranks may write unevenly (#1355). A layout
        mismatch on one rank is raised on every rank.

        A ``disable=True`` exit passes ``agree=False``: it flushes and raises
        on its own rank, since that context need not be entered on every rank.
        """
        pending, self._pending_petsc_sync = self._pending_petsc_sync, set()
        if agree:
            # the union of every rank's pending names, so each collective
            # proxy refresh below is entered on every rank (#1355)
            names = sorted(set().union(*uw.mpi.comm.allgather(sorted(pending))))
        else:
            # no exchange: this exit need not be collective, and under the
            # collective-write contract every rank pends the same names here
            names = sorted(pending)
        flush = []
        problem = None
        for name in names:
            var = self._vars.get(name, None)
            if var is None:
                continue
            canonical = getattr(var, "_canonical_data", None)
            if name not in pending or canonical is None:
                # nothing to pack here (written on other ranks only, or the
                # cache was invalidated after the write, so PETSc already
                # holds the data); the proxy refresh is still entered
                flush.append((var, None))
                continue
            arr = np.asarray(canonical).reshape(-1, var.num_components)
            if arr.shape[0] != max(self.dm.getLocalSize(), 0) and problem is None:
                problem = (
                    f"Cannot flush deferred writes for swarm variable "
                    f"'{name}': cached array has {arr.shape[0]} rows but the "
                    f"DMSwarm holds {self.local_size} particles. The "
                    "particle layout changed while migration was disabled."
                )
            flush.append((var, arr))
        # the pending writes are rank-local, the callers collective (a context
        # exit, migrate, repopulate): a mismatch on one rank is raised on all
        if agree:
            uw.mpi.collective_raise(problem)
        elif problem is not None:
            raise RuntimeError(problem)
        for var, arr in flush:
            if arr is not None:
                var.pack_raw_data_to_petsc(arr)   # refreshes the proxy
                if self._coord_var is var:
                    self._needs_migration = True
            elif agree:
                var._update()                     # the same refresh, nothing packed
            else:
                continue                          # as before: nothing to do here
            # every rank that took part marks the proxy alike
            if hasattr(var, "_on_data_changed"):
                var._on_data_changed()

    def _sync_before_assembly(self):
        """Collective: bring PETSc-facing swarm state up to date for a solve.

        Called from ``Mesh.update_lvec()`` — the common entry point where
        assembly pulls variable data — this performs, in order:

        1. any DEFERRED particle migration (coordinates written through the
           modern interface mark ``_needs_migration`` instead of migrating
           per-write, which would deadlock under uneven writes — SWARM-03);
        2. a refresh of stale proxy mesh variables. This is where a reader
           of the proxy's numbers gets it refreshed: ``.sym`` returns the
           symbol and does not refresh, so everything that
           reads them comes through here first (issue #215 Bug 3 / issue
           #289). An IndexSwarmVariable also refreshes at its writes, which
           are collective.

        Rank-local flags are combined with a global MAX reduction so every
        rank takes the same sequence of collective actions even when writes
        were rank-uneven. Repeated calls are no-ops (flag-guarded).

        Inside ``migration_control()`` / ``migration_disabled()`` there is no
        migration, and the refresh still runs, for proxies stale from before
        the context; a plain SwarmVariable's writes made inside it are
        deferred, not stale, and reach the proxy after the exit (an
        IndexSwarmVariable's refresh reads its canonical array, which holds
        them already). A migration still pending at entry stays pending, so a
        proxy refreshed here may be fitted from particles not yet in their
        cells; the next migration marks it stale again. One case waits for
        the exit: a coordinate write pending on any rank. The refresh takes
        the particle positions from the canonical coordinates and the values
        from the DMSwarm, so it would pair new positions with old values.
        """
        if self._migration_disabled:
            if uw.mpi.size > 1:
                # the solve, evaluate or integral that brought us here runs on
                # every rank, and so does this reduction
                coords_pending = uw.mpi.comm.allreduce(
                    int(self._coord_var.clean_name in self._pending_petsc_sync),
                    op=uw.MPI.MAX) > 0
            else:
                coords_pending = self._coord_var.clean_name in self._pending_petsc_sync
            if not coords_pending:
                self._refresh_stale_proxies()
            return

        # A swarm with no particles anywhere has nothing to migrate or
        # project — leave proxies stale (they refresh after population)
        # rather than issue spurious starved-rank warnings pre-populate.
        global_count = max(self.local_size, 0)
        if uw.mpi.size > 1:
            global_count = uw.mpi.comm.allreduce(global_count, op=uw.MPI.MAX)
        if global_count == 0:
            return

        # A mesh coordinate change (deform, adaptation, a mover, a snapshot
        # restore) strands particles in cells that moved; nothing re-bins them
        # since the read-trigger on swarm.points was retired (#379 item 1: a
        # collective on READ was itself a parallel hazard). Solve entry is the
        # collective point that notices the mesh geometry changed.
        #
        # Not while the coordinates are being changed: the field transfer of a
        # move evaluates on the pre-move nodes, and ephemeral_coords evaluates
        # on a trial geometry. Re-binning onto those would cost a migration for
        # nothing and would delete particles that lie outside them. Both
        # scopes are entered on every rank together. After an ephemeral
        # excursion the geometry is the committed one again under a new
        # version, which costs one migration at the next solve.
        mesh = self.mesh
        changing = (getattr(mesh, "_in_remesh_transfer", False)
                    or getattr(mesh, "_coord_mutation_depth", 0) > 0)
        if (not changing
                and getattr(self, "_mesh_geometry_version", None) != mesh._geometry_version):
            self._needs_migration = True
            self._mesh_geometry_version = mesh._geometry_version

        if not self._deferred_migration_suspended:
            needs_migration = bool(self._needs_migration)
            if uw.mpi.size > 1:
                needs_migration = (
                    uw.mpi.comm.allreduce(int(needs_migration), op=uw.MPI.MAX) > 0
                )
            if needs_migration:
                self.migrate()

        self._refresh_stale_proxies()

    def _refresh_stale_proxies(self):
        """Refresh every proxy stale on any rank, on every rank together."""
        # Deterministic variable order: the refresh performs collective
        # mesh-variable writes, so all ranks must visit variables in the
        # same sequence.
        for name in sorted(self._vars.keys()):
            var = self._vars.get(name)
            if var is None:
                continue
            has_proxy = (
                getattr(var, "_meshVar", None) is not None
                or isinstance(var, IndexSwarmVariable)
            )
            if not has_proxy:
                continue
            stale = bool(getattr(var, "_proxy_stale", False))
            if uw.mpi.size > 1:
                stale = uw.mpi.comm.allreduce(int(stale), op=uw.MPI.MAX) > 0
            if stale:
                var._proxy_stale = True  # align ranks before the collective refresh
                var._update_proxy_if_stale()

    def _proxy_interpolation_operator(self, meshVar, nnn, p, order, gated=True):
        """Sparse particle -> proxy-node transfer, shared across variables.

        ``gated`` applies the proxy's amplification limit at order 1 (#1443);
        the limit is part of the cache key, so gated and plain operators are
        cached apart.

        The weights depend only on geometry, so every proxied variable whose
        proxy has the same degree and continuity on the same mesh needs the
        SAME operator. Measured: a refresh is ~75% weight solve, and the cost
        of refreshing K proxied variables on one swarm scales linearly with K
        (4 variables cost 3.95x one in 2D, 4.08x in 3D) because each solves
        for identical weights independently. Building the operator once per
        (geometry, stencil) collapses that to one solve plus K sparse
        products.

        Validity is tied to the kd-tree *instance* rather than to a flag, so
        the cache cannot outlive the particle positions it was built from:
        ``migrate()`` drops ``_kdtree``, the next lookup sees a different
        object and rebuilds. A stale entry therefore keeps its old tree alive
        until it is replaced -- one tree per distinct key, which is bounded by
        the number of proxy discretisations in use.
        """
        # Two independent things can invalidate an operator, and each is
        # handled where it can be detected structurally rather than by a flag
        # someone has to remember to set:
        #
        #   mesh geometry  -- any change of the node coordinates (a deform, an
        #                     adaptation, a mover, a snapshot restore, and the
        #                     transient ones of a field transfer or
        #                     ephemeral_coords) bumps mesh._geometry_version. The whole
        #                     cache is dropped, because every entry was built
        #                     against the old node positions. Keying on the
        #                     version instead would keep the dead entries
        #                     forever, one set per mesh generation.
        #   particle motion -- migrate() replaces the kd-tree, so an entry that
        #                     does not carry the current tree is stale.
        version = self.mesh._geometry_version
        if self._proxy_cache_geometry_version != version:
            self._proxy_interpolation_cache.clear()
            self._proxy_cache_geometry_version = version

        from underworld3.utilities import rbf_stencil

        kdtree = self._get_kdtree()
        limit = rbf_stencil.PROXY_AMPLIFICATION_LIMIT if gated and order == 1 else None
        key = (meshVar.degree, meshVar.continuous, nnn, p, order, limit)

        cached = self._proxy_interpolation_cache.get(key)
        if cached is not None and cached[0] is kdtree:
            return cached[1]

        operator = kdtree.interpolation_matrix(
            meshVar.coords_nd, nnn=nnn, p=p, order=order, amplification_limit=limit
        )
        self._proxy_interpolation_cache[key] = (kdtree, operator)
        return operator

    def _owning_cells(self):
        """Local owning cell of every particle, cached until they move.

        A UW3 swarm is ``DMSWARM_BASIC``: PETSc keeps no cell id for us, so
        the cell has to be located. That is the expensive half of any
        cell-local particle operation, and several of them (the Voronoi share,
        a population census, a per-cell fit) want the same answer within one
        update, so it is cached here and dropped wherever ``_kdtree`` is.

        Returns
        -------
        ndarray, shape (local_size,), int64
            Local cell index, or ``-1`` for a particle the local mesh does not
            contain (one in flight between ranks, or just outside an open
            boundary).
        """
        if getattr(self, "_owning_cells_cache", None) is None:
            X = np.asarray(self._particle_coordinates.data)
            self._owning_cells_cache = (
                np.asarray(self.mesh._robust_owning_cells(X), dtype=np.int64)
                if X.shape[0]
                else np.zeros(0, dtype=np.int64)
            )
        return self._owning_cells_cache

    def _get_kdtree(self):
        """
        Return a cached KDTree for the swarm particle coordinates.
        Invalidated automatically whenever particles migrate or positions change.
        """
        # Note: self.data returns unit-aware array if units are active,
        # but kdtree construction expects non-dimensional values.
        # Use _particle_coordinates.data directly.
        if not hasattr(self, "_kdtree") or self._kdtree is None:
            self._kdtree = uw.kdtree.KDTree(self._particle_coordinates.data)

        return self._kdtree

    def _route_by_nearest_centroid(self):
        """Migrate every particle to the rank whose domain-centroid is closest.

        This is a deterministic alternative to :meth:`migrate`: the destination
        is a pure function of the coordinate, computed identically on every
        rank. Two swarms migrated this way are guaranteed to place equal
        coordinates on the same rank — which the standard ``migrate`` does not
        guarantee at partition boundaries (vertex DOFs sitting on a shared face
        can return ``True`` from ``points_in_domain`` on multiple ranks).

        Used by checkpoint readers and any consumer that needs source data and
        query coordinates to converge on the same rank without relying on
        PETSc's DOF distribution.
        """
        # collective: a swarm no rank has populated has nothing to route
        if self._agree_never_populated():
            return
        centroids = self.mesh._get_domain_centroids()
        centroid_kdt = uw.kdtree.KDTree(centroids)

        coords = self.dm.getField("DMSwarmPIC_coor").reshape(-1, self.cdim).copy()
        self.dm.restoreField("DMSwarmPIC_coor")

        if coords.shape[0] > 0:
            _, owner_rank = centroid_kdt.query(coords, k=1, sqr_dists=False)
            rank_arr = self.dm.getField("DMSwarm_rank")
            # ``DMSwarm_rank`` shape varies by PETSc version: 1-D ``(N,)`` on
            # 3.21, 2-D ``(N, 1)`` on 3.25+. ``reshape(-1)`` flattens either
            # form into a writable view into the same buffer.
            rank_arr.reshape(-1)[:] = owner_rank.astype(rank_arr.dtype, copy=False)
            self.dm.restoreField("DMSwarm_rank")

        self.dm.migrate(remove_sent_points=True)
        uw.mpi.barrier()
        self._invalidate_canonical_data()

    @property
    def mesh(self):
        """The mesh this swarm operates on"""
        return self._mesh

    @mesh.setter
    def mesh(self, new_mesh):
        """
        Assign swarm to a new mesh with dimensional validation and proxy updates.

        Collective: every rank sets it, together. The particles are migrated
        onto the new mesh's partition, inside ``migration_disabled()`` too (each rank then holds the particles in
        its part of the new mesh; any outside the new mesh are handled as
        ``migrate()`` handles them), cells found on the old mesh are dropped,
        and the proxy mesh variables are made again on the new mesh.

        Parameters
        ----------
        new_mesh : uw.discretisation.Mesh
            New mesh to assign this swarm to

        Raises
        ------
        ValueError
            If new mesh has incompatible dimensions
        """
        model = self._model_ref()
        if model is None:
            raise RuntimeError("Model has been garbage collected")

        # Register new mesh with model
        model._register_mesh(new_mesh)

        if new_mesh is self._mesh:
            # Check if swarm is already compatible with target mesh
            if self.dim == new_mesh.dim and self.cdim == new_mesh.cdim:
                # Dimensions match, check if proxy variables need updating
                proxy_vars_updated = True
                for var in self._vars.values():
                    if (
                        hasattr(var, "_proxy")
                        and var._proxy
                        and hasattr(var, "_meshVar")
                        and var._meshVar
                    ):
                        if var._meshVar.mesh is not new_mesh:
                            proxy_vars_updated = False
                            break
                if proxy_vars_updated:
                    return  # No change needed

        # Use swarm's current dimensions for validation (not model.mesh which may have been auto-updated)
        current_dim = self.dim
        current_cdim = self.cdim

        # Critical dimensional validation
        if new_mesh.dim != current_dim:
            raise ValueError(
                f"Cannot assign swarm to mesh with different coordinate dimension. "
                f"Current swarm dim={current_dim}, new mesh dim={new_mesh.dim}. "
                f"Swarm particles and variables are sized for {current_dim}D space."
            )

        if new_mesh.cdim != current_cdim:
            raise ValueError(
                f"Cannot assign swarm to mesh with different embedding dimension. "
                f"Current swarm cdim={current_cdim}, new mesh cdim={new_mesh.cdim}."
            )

        # Update model's mesh and handle all swarm transitions
        model._update_mesh_for_swarm(self, new_mesh)

        # Update swarm's mesh reference
        self._mesh = new_mesh

        # Update swarm's cached dimensions
        self.dim = new_mesh.dim
        self.cdim = new_mesh.cdim

        # Move the particles onto the new mesh (#1396). A swarm's DMSwarm has
        # no cell DM to re-point (DMSWARM_BASIC); what tied it to the old mesh
        # was each particle's rank (the old mesh's partition) and its cached
        # owning cell. Drop what was found on the old mesh, then migrate,
        # collectively as this setter is, so each rank holds the particles in
        # its part of the new mesh, before the proxies are made there.
        # Migrate inside migration_disabled() too, as
        # _force_migration_after_mesh_change does: migrate() would return at
        # once, and the geometry version stamped below would stop anything
        # from moving the swarm later, leaving particles outside the new mesh
        # with no cell, and proxies that are never fitted there.
        self._owning_cells_cache = None
        self._kdtree = None
        disabled, self._migration_disabled = self._migration_disabled, False
        try:
            self.migrate()
        finally:
            self._migration_disabled = disabled

        # Recreate all proxy variables for new mesh
        for var in self._vars.values():
            var._create_proxy_variable()  # Safe for all variables (proxied or not)

        self._mesh_geometry_version = new_mesh._geometry_version

    @property
    def local_size(self):
        r"""Number of particles on this MPI rank.

        Returns
        -------
        int
            Local particle count. A swarm that has never been populated
            holds none: 0, never PETSc's -1 for that state (see
            :attr:`_never_populated`).

        See Also
        --------
        dm.getLocalSize : Underlying PETSc method.
        """
        return max(self.dm.getLocalSize(), 0)

    @property
    def _never_populated(self):
        """True while no particle has been added to this swarm on this rank.

        PETSc reports the local size as -1 until the first add, and
        ``DMSwarm.getField`` cannot be read in that state (#702). RANK-LOCAL:
        every rank is in it until the first add, but an add on some ranks
        only leaves the others in it, so a collective path must not branch
        on it rank by rank (:meth:`migrate` agrees it over the ranks)."""
        return self.dm.getLocalSize() < 0

    def _agree_never_populated(self):
        """COLLECTIVE: whether no rank has ever added a particle to this swarm.

        When some rank has, a rank still never populated (an add made on some
        ranks only) is given a local size of 0, as an add of no particles
        gives it, so it takes part in the collective that follows as any
        empty rank does, and every rank takes the same branch."""
        never = self._never_populated
        n_never = int(uw.mpi.comm.allreduce(int(never), op=uw.MPI.SUM))
        if n_never == uw.mpi.size:
            return True
        if never:
            # as add_particles_with_coordinates sizes a first add of no points
            npoints = 1 if PETSc.Sys.getVersion() < (3, 24, 0) else 0
            self.dm.finalizeFieldRegister()
            self.dm.addNPoints(npoints=npoints)
        return False

    # We could probably use a global_size property too

    @property
    def data(self):
        r"""Particle coordinates (alias for :attr:`points`; read-only snapshot).

        .. deprecated:: 0.99.0
            Use :attr:`coords` instead.

        Returns
        -------
        numpy.ndarray
            Particle coordinate array of shape ``(n_particles, dim)``.
        """
        return self.points

    @property
    def points(self):
        """
        Swarm particle coordinates in physical units (read-only snapshot).

        .. deprecated:: 0.99.0
            Read coordinates via :attr:`coords`; write them via the
            ``coords`` setter (physical units) or
            ``swarm._particle_coordinates.data`` (model units).

        The returned array is a detached, read-only copy. The previous
        writable wrapper ran collective particle migration from inside a
        per-write callback, which deadlocks when ranks write unevenly, and
        reading it could force a collective migration after mesh changes —
        so a read performed on some ranks only could hang (#379). Like
        ``mesh.points`` (BF-18), the write path is removed rather than
        repaired.

        Returns
        -------
        numpy.ndarray or UnitAwareArray
            Particle coordinates (with units if mesh.units is set).
        """
        import warnings

        warnings.warn(
            "swarm.points is deprecated, use swarm.coords instead",
            DeprecationWarning,
            stacklevel=2,
        )

        # Current coordinates from PETSc (model coordinates); none on a swarm
        # never populated, whose field cannot be read (#702)
        if self._never_populated:
            model_coords = np.zeros((0, self.cdim))
        else:
            model_coords = (self.dm.getField("DMSwarmPIC_coor").reshape((-1, self.cdim))).copy()
            self.dm.restoreField("DMSwarmPIC_coor")

        # Scale model coordinates to physical coordinates
        if hasattr(self.mesh.CoordinateSystem, "_scaled") and self.mesh.CoordinateSystem._scaled:
            coords = model_coords * self.mesh.CoordinateSystem._length_scale
            scaled_to_si = True
        else:
            coords = model_coords
            scaled_to_si = False

        coords.flags.writeable = False
        coords = coords.view(_ReadOnlyCoordinateSnapshot)

        if hasattr(self.mesh, "units") and self.mesh.units is not None:
            from underworld3.utilities.unit_aware_array import UnitAwareArray

            # The _length_scale factor converts model coordinates to SI
            # metres, so scaled values are labelled "meter" — the same
            # convention as mesh.X.coords. Labelling metre magnitudes with
            # mesh.units (e.g. kilometres) was a 1000x label/value
            # mismatch (issue #386).
            return UnitAwareArray(
                coords, units="meter" if scaled_to_si else self.mesh.units)

        return coords

    @points.setter
    def points(self, value):
        """Removed. Write coordinates via :attr:`coords` or
        ``swarm._particle_coordinates.data``.

        The deprecated setter wrote through a cached callback wrapper whose
        per-write callback ran collective migration — ranks writing unevenly
        deadlocked in parallel, and the masked-write idiom its own
        documentation advertised raised through the same wrapper (#379).
        """
        raise AttributeError(
            "Assigning to swarm.points has been removed (issue #379): its "
            "per-write callback ran collective particle migration and could "
            "deadlock in parallel. Use swarm.coords = values (physical "
            "units), or write swarm._particle_coordinates.data[...] (model "
            "units) — masked writes are supported inside "
            "'with swarm.migration_control():'."
        )

    @property
    def _particle_coordinates(self):
        return self._coord_var

    @property
    def coords(self):
        """
        Swarm particle coordinates in physical units.

        This is the primary public interface for accessing particle coordinates.
        Coordinates are automatically converted from internal model units to
        physical units based on the model's reference quantities.

        Returns
        -------
        UWQuantity or numpy.ndarray
            Particle coordinates in physical units with shape (n_particles, dim).
            If model has reference quantities, returns UWQuantity with appropriate
            length units. Otherwise returns plain array.

        Notes
        -----
        - Coordinates are converted from model units to physical units automatically
        - For internal use with model units, access `swarm._particle_coordinates.data`
        - Setting coordinates accepts either physical units or plain numbers

        Examples
        --------
        >>> coords_physical = swarm.coords  # Get physical coordinates
        >>> swarm.coords = new_coords_with_units  # Set from physical units

        See Also
        --------
        swarm.units : Get the unit specification for coordinates
        """
        # Get internal model-unit coordinates
        model_coords = self._particle_coordinates.data

        # Convert to physical units if reference quantities are set
        import underworld3 as uw
        model = uw.get_default_model()

        # If no reference quantities, return raw coordinates (model units = physical units)
        if not model.has_units_active():
            return model_coords

        # Try to convert to physical units; fall back to raw coordinates if
        # length scale is not defined (e.g., only temperature_diff was set)
        try:
            return uw.scaling.dimensionalise(model_coords, uw.units.meter)
        except ValueError:
            # Length scale not available - return raw model-unit coordinates
            return model_coords

    @coords.setter
    def coords(self, value):
        """
        Set swarm particle coordinates from physical units.

        Accepts coordinates with units or plain numbers. If units are provided,
        they are converted to model units automatically. If plain numbers are
        provided, they are assumed to be in the correct unit system.

        Parameters
        ----------
        value : array-like or UWQuantity
            New coordinates. Can be:
            - Array with units (e.g., values * uw.units.km)
            - Plain array (assumed to be in model units or physical units depending on context)
        """
        import underworld3 as uw

        # Convert physical → non-dimensional units
        model_coords = uw.scaling.non_dimensionalise(value)

        # Set internal coordinates
        self._particle_coordinates.data[...] = model_coords

    @property
    def units(self):
        """
        Unit specification for swarm coordinates.

        Returns the physical unit string for coordinates based on the model's
        reference quantities. This indicates what units the coordinates are in
        when accessed via the `coords` property.

        Returns
        -------
        str or None
            Unit string for coordinates (e.g., 'kilometer', 'meter'), or None
            if no reference quantities are set

        Examples
        --------
        >>> print(swarm.units)  # 'kilometer' if length_scale was set in km
        >>> coords = swarm.coords  # Coordinates in kilometers
        """
        # Coordinates have length dimensions
        import underworld3 as uw

        model = uw.get_default_model()

        # Check if model has reference quantities
        if not hasattr(model, "_pint_registry"):
            return None

        # Get length scale from model
        try:
            scales = model.get_fundamental_scales()
            if "length" in scales:
                length_scale = scales["length"]
                if hasattr(length_scale, "_pint_qty"):
                    return str(length_scale._pint_qty.units)
                elif hasattr(length_scale, "units"):
                    return str(length_scale.units)
        except:
            pass

        return None

    @property
    def clip_to_mesh(self):
        """
        Whether particles are clipped to remain within mesh boundaries.

        When True (default), particles that move outside the mesh domain
        during advection or coordinate updates are removed or repositioned
        to stay within bounds. When False, particles can exist outside the
        mesh domain.

        Returns
        -------
        bool
            Current clipping state.

        See Also
        --------
        dont_clip_to_mesh : Context manager to temporarily disable clipping.
        """
        return self._clip_to_mesh

    @clip_to_mesh.setter
    def clip_to_mesh(self, value):
        """Set whether particles should be clipped to mesh boundaries."""
        self._clip_to_mesh = bool(value)

    def dont_clip_to_mesh(self):
        """
        Context manager that temporarily disables mesh clipping for the swarm.
        `swarm.migrate` is called automatically when exiting the context.

        Collective: every rank enters and leaves it together, because the
        exit migrates.

        Usage:
            with swarm.dont_clip_to_mesh():
                # swarm operations that should not be clipped to mesh
                swarm.data = new_positions

        """

        class _ClipToggleContext:
            def __init__(self, swarm):
                self.swarm = swarm
                self.original_value = None

            def __enter__(self):
                self.original_value = self.swarm._clip_to_mesh
                self.swarm._clip_to_mesh = False
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                self.swarm._clip_to_mesh = self.original_value
                self.swarm.migrate()

        return _ClipToggleContext(self)

    def migration_disabled(self):
        """
        Legacy context manager that completely disables migration.
        Use migration_control(disable=True) for new code.

        Context manager that temporarily disables particle migration for the swarm.
        Migration is NOT called when exiting the context. Writes made inside
        the context are packed to PETSc at exit (only the migration is
        suppressed — data is never discarded). A SwarmVariable's writes are
        deferred, not stale: a solve or evaluate inside the context reads the
        values from before it (see :meth:`migration_control`).

        Usage:
            with swarm.migration_disabled():
                # swarm operations that should not trigger migration
                swarm.data = new_positions
                # ... other operations ...
                # migrate() will be skipped during these operations

        """
        return self.migration_control(disable=True)

    def migration_control(self, disable=False):
        """
        Context manager to control particle migration behavior.

        Collective with ``disable=False`` (the default): every rank enters and
        leaves it together, because the exit decides over the ranks whether to
        migrate, then migrates on every rank or on none. With ``disable=True``
        the exit only packs the writes made inside it, on each rank.

        Parameters
        ----------
        disable : bool
            If False (default), migration is deferred until context exit.
            If True, migration is completely disabled.

        Examples
        --------
        Defer migration until end (default)::

            coords = swarm._particle_coordinates.data
            with swarm.migration_control():
                coords[mask1] += delta1
                coords[mask2] *= scale
                # Migration happens HERE on exit

        Completely disable migration::

            with swarm.migration_control(disable=True):
                # Operations where migration should never happen
                # No migration on exit

        In both modes, variable/coordinate writes made inside the context are
        flushed to the underlying DMSwarm at exit — only the migration itself
        is deferred (default) or skipped (``disable=True``).

        A SwarmVariable write inside the context is deferred, not stale: a
        solve or ``uw.function.evaluate`` inside it reads the values from
        before the context, and the values written inside it only after the
        exit. (An IndexSwarmVariable's proxies are fitted from its canonical
        array, which already holds the writes.) A
        proxy that was stale before the context is refreshed by such a read
        as usual, unless a coordinate write is pending on some rank; then it
        waits for the exit too.
        """

        class _MigrationControlContext:
            def __init__(self, swarm, disable):
                self.swarm = swarm
                self.disable = disable
                self.original_value = None
                self.initial_size = None

            def __enter__(self):
                self.original_value = self.swarm._migration_disabled
                self.swarm._migration_disabled = True
                if not self.disable:
                    # PETSc's own count (-1 while never populated): a first
                    # add of no particles changes it, as any add does
                    self.initial_size = self.swarm.dm.getLocalSize()
                return self

            def __exit__(self, exc_type, exc_val, exc_tb):
                self.swarm._migration_disabled = self.original_value

                # Flush writes deferred while the flag was set — suppressing
                # migration must not discard data (SWARM-04). Skipped only
                # when an enclosing context still holds the flag (it flushes
                # on its own exit).
                if not self.swarm._migration_disabled:
                    # disable=True is not agreed on purpose: that context need not be
                    # collective, and under the collective-write contract its pending
                    # names are the same on every rank (#1355; data-access.md, which
                    # also says a migration_control() nested in it loses the promise)
                    self.swarm._flush_pending_petsc_sync(agree=not self.disable)

                # Perform deferred migration if not disabled and not still blocked
                if not self.disable and not self.swarm._migration_disabled:
                    # Check if particle positions might have changed. The
                    # count is rank-local, the migration collective: migrate
                    # only if no rank's count changed, on every rank alike
                    unchanged = int(self.swarm.dm.getLocalSize() == self.initial_size)
                    if uw.mpi.comm.allreduce(unchanged, op=uw.MPI.MIN):
                        self.swarm.migrate()
                        for var in self.swarm._vars.values():
                            var._update()

        return _MigrationControlContext(self, disable)

    @timing.routine_timer_decorator
    @uw.collective_operation
    def populate(
        self,
        fill_param: Optional[int] = 1,
    ):
        """
        Populate the swarm with particles throughout the domain.

        Collective: every rank calls it, together, including a rank whose part
        of the mesh holds no cells.

        Parameters
        ----------
        fill_param:
            Parameter determining the particle count per cell (per dimension)
            for the given layout, using the mesh degree.

        Raises
        ------
        RuntimeError
            If the swarm has already been initialized with particles.
        """

        # agreed over the ranks: the count is rank-local and the next step collective
        problem = None
        if self.local_size > 0:
            problem = (
                f"Cannot populate swarm that already has {self.local_size} particles. "
                "populate() is only for swarm initialization."
            )
        uw.mpi.collective_raise(problem)

        self.fill_param = fill_param

        newp_coords0 = self.mesh._get_coords_for_basis(fill_param, continuous=False)
        newp_cells0 = self.mesh.get_closest_local_cells(newp_coords0)

        valid = newp_cells0 != -1
        newp_coords = newp_coords0[valid]
        newp_cells = newp_cells0[valid]

        self.dm.finalizeFieldRegister()

        # PETSc < 3.24 has an off-by-one bug in addNPoints when swarm size is initially zero
        # It allocates N-1 instead of N, so we add +1 to compensate
        # PETSc 3.24+ fixed this bug, so we use the exact count
        from petsc4py import PETSc
        if PETSc.Sys.getVersion() >= (3, 24, 0):
            self.dm.addNPoints(newp_coords.shape[0])
        else:
            self.dm.addNPoints(newp_coords.shape[0] + 1)

        coords = self.dm.getField("DMSwarmPIC_coor").reshape((-1, self.cdim))
        ranks = self.dm.getField("DMSwarm_rank")
        coords[...] = newp_coords[...]
        ranks[...] = uw.mpi.rank
        self.dm.restoreField("DMSwarmPIC_coor")
        self.dm.restoreField("DMSwarm_rank")

        # Invalidate cached data — the swarm was just given its particles.
        # Any canonical `.data` array created before populate() (legitimate:
        # variables must be created first) is sized for the empty swarm and
        # would otherwise hide every particle from reads and corrupt writes
        # (SWARM-17, same stale-cache class as #216).
        self._invalidate_canonical_data()

        # Informational: particle population just changed.
        self._population_generation += 1

        return

    @timing.routine_timer_decorator
    @uw.collective_operation
    def migrate(
        self,
        remove_sent_points=True,
        delete_lost_points=None,
        max_its=10,
    ):
        """
        Migrate swarm across processes after coordinates have been updated.

        Collective: every rank calls it, together, including ranks with no
        particles; a swarm that has never been populated migrates as an empty
        one.

        The algorithm uses a global kD-tree for the centroids of the domains to decide the particle mpi.rank (send to the closest)
        If the particles are mis-assigned to a particular mpi.rank, the next choice is the second-closest and so on.

        A few particles are still not found after this distribution process which probably means they are just outside the mesh.
        If some points remain lost, they will be deleted if `delete_lost_points` is set.

        Implementation note:
            We retained (above) the name `DMSwarmPIC_coor` for the particle field to allow this routine to be inherited by a PIC swarm
            which has this field pre-defined. (We'd need to add a cellid field as well, and re-compute it upon landing)
        """

        if self._migration_disabled:
            return

        # Deferred writes must reach the DMSwarm before we read coordinates
        # from it below (no-op unless a migration-suppressed context left
        # pending packs behind, SWARM-04).
        self._flush_pending_petsc_sync()

        # No rank has ever added a particle: nothing to move, and the
        # coordinate field cannot be read in that state (it raised "negative
        # dimensions are not allowed"). Agreed over the ranks; a rank left
        # unpopulated by an add on the others is sized 0 and migrates empty.
        if self._agree_never_populated():
            self._invalidate_canonical_data()
            self._needs_migration = False
            self._deferred_migration_suspended = False
            return

        # Informational: migration may move or drop particles. Bump
        # unconditionally; restore is not gated on this counter so a
        # conservative no-op bump is harmless.
        self._population_generation += 1

        from time import time

        if delete_lost_points is None:
            delete_lost_points = self.clip_to_mesh

        mesh_domain_kdtree = self.mesh._get_domain_kdtree()

        # This will only worry about particles that are not already claimed !
        #

        swarm_coord_array = (self.dm.getField("DMSwarmPIC_coor").reshape((-1, self.cdim))).copy()
        self.dm.restoreField("DMSwarmPIC_coor")

        in_or_not = self.mesh.points_in_domain(
            swarm_coord_array,
        )

        # The working set for the round loop below. Seeded with what this first
        # pass claimed; it only ever grows, because a point in this rank's
        # domain stays in it.
        claimed_keys = _coordinate_row_keys(swarm_coord_array[in_or_not])

        num_points_in_domain = np.count_nonzero(in_or_not == True)
        num_points_not_in_domain = np.count_nonzero(in_or_not == False)
        not_my_points = np.where(in_or_not == False)[0]

        uw.mpi.barrier()

        global_unclaimed_points = int(
            uw.utilities.gather_data(num_points_not_in_domain, bcast=True, dtype=int).sum()
        )

        global_claimed_points = int(
            uw.utilities.gather_data(num_points_in_domain, bcast=True, dtype=int).sum()
        )

        # Unlikely, but we should check this
        uw.mpi.barrier()
        if global_unclaimed_points == 0:
            # No particle needs to change rank, but we were still called
            # because coordinates and/or the population may have changed
            # (in-place coordinate writes, addNPoints, serial advection).
            # The cached canonical arrays, the particle kd-tree, and the
            # proxy variables are stale regardless of whether anything
            # moved between ranks. Skipping this invalidation froze proxy
            # mesh variables after serial advection (issue #289) and left
            # wrong-sized `.data` caches after particle addition
            # (SWARM-01/SWARM-02, 2026-07 audit).
            self._invalidate_canonical_data()
            self._needs_migration = False
            # any explicit/terminal migrate ends an advection suspension
            self._deferred_migration_suspended = False
            return

        # Migrate particles between processes (if there are more than one of them)

        if uw.mpi.size > 1:
            # Each unclaimed point is offered, round by round, to the ranks
            # whose inflated domain box contains it, nearest centroid first
            # (_candidate_ranks), and stays where it is when its list is
            # exhausted. No "no progress" exit: a point inside the mesh near a
            # seam is first offered to its own rank, which claims nothing, and
            # an exit there stranded it (#1093). The per-point list bounds the
            # cost instead: a point outside the mesh, near a wall or in a hole,
            # takes as many rounds as boxes hold it (one or two), and one in no
            # box takes one, to its nearest domain. No point is ever sent to a
            # rank with no cells. The rounds stop when no point has a candidate
            # left, or at the cap.
            boxes = self.mesh._get_domain_boxes()          # collective, every rank
            centroids = self.mesh._get_domain_centroids()  # collective, every rank
            seeking = not_my_points
            for it in range(0, min(max_its, uw.mpi.size)):

                swarm_rank_array = self.dm.getField("DMSwarm_rank").reshape(-1)
                swarm_coord_array = self.dm.getField("DMSwarmPIC_coor").reshape(-1, self.cdim)

                if seeking.shape[0] > 0:
                    dest = _candidate_ranks(boxes, centroids,
                                            swarm_coord_array[seeking], it + 1)[:, it]
                    swarm_rank_array[seeking] = np.where(dest >= 0, dest, uw.mpi.rank)

                self.dm.restoreField("DMSwarm_rank")
                self.dm.restoreField("DMSwarmPIC_coor")

                # Now we send the points (basic migration)
                self.dm.migrate(remove_sent_points=True)
                uw.mpi.barrier()

                swarm_coord_array = self.dm.getField("DMSwarmPIC_coor").reshape(-1, self.cdim)

                # Only classify what we have not already claimed. A point this
                # rank has found to be in its domain stays in its domain: the
                # coordinates do not change during migration and neither does
                # the mesh. Re-testing it on every round is what made the
                # per-rank classification work grow with the round count (a
                # fixed 47k-point global set was offered to points_in_domain
                # 238k times at np=4).
                #
                # The bookkeeping is by COORDINATE rather than by index because
                # `dm.migrate` does not preserve the local ordering — measured,
                # retained points are not left at the front — so an index from
                # the previous round means nothing after the move. Two
                # particles sharing a coordinate share the answer, so a
                # collision is harmless.
                keys_now = _coordinate_row_keys(swarm_coord_array)
                already = np.isin(keys_now, claimed_keys)

                # UNCONDITIONAL: points_in_domain is COLLECTIVE — it reaches
                # get_max_radius() before any short-circuit, precisely so that a
                # rank with nothing to classify still joins the reduction (the
                # #405 treatment, stated in its own source). Calling it only
                # when this rank has undecided points deadlocks as soon as one
                # rank runs out of them, which is what an earlier draft of this
                # did at np=4.
                in_or_not = already.copy()
                undecided = np.where(~already)[0]
                in_or_not[undecided] = self.mesh.points_in_domain(
                    swarm_coord_array[undecided]
                )

                newly_claimed = np.where(in_or_not & ~already)[0]
                if newly_claimed.size:
                    claimed_keys = np.concatenate(
                        [claimed_keys, keys_now[newly_claimed]]
                    )

                not_my_points = np.where(in_or_not == False)[0]
                # the unclaimed points with a candidate left for the next round
                if not_my_points.size and it + 1 < min(max_its, uw.mpi.size):
                    nxt = _candidate_ranks(boxes, centroids,
                                           swarm_coord_array[not_my_points], it + 2)[:, it + 1]
                    seeking = not_my_points[nxt >= 0]
                else:
                    seeking = not_my_points[:0]
                self.dm.restoreField("DMSwarmPIC_coor")

                uw.mpi.barrier()

                if uw.mpi.comm.allreduce(int(seeking.size)) == 0:
                    break

        # Missing points for deletion if required
        if delete_lost_points:
            uw.mpi.barrier()
            if len(not_my_points) > 0:
                indices = np.sort(not_my_points)[::-1]
                for index in indices:
                    self.dm.removePointAtIndex(index)

        # Invalidate all cached data after migration.
        # Any particle movement (send, receive, or balanced swap) makes
        # cached arrays stale — both size and values may have changed.
        self._invalidate_canonical_data()
        self._needs_migration = False
        # any explicit/terminal migrate ends an advection suspension
        self._deferred_migration_suspended = False

        return

    def _force_migration_after_mesh_change(self):
        """
        Force migration of swarm particles after mesh coordinate changes.

        This method bypasses the normal migration_disabled check since mesh
        coordinate changes require swarm particles to be re-distributed
        regardless of migration disabled state.
        """
        # Temporarily override migration disabled state
        original_migration_disabled = self._migration_disabled
        self._migration_disabled = False

        try:
            # Disable variable array callbacks during migration to prevent corruption
            # Collect all variable arrays and disable their callbacks
            disabled_arrays = []
            for var in self._vars.values():
                if hasattr(var, "_array_cache") and var._array_cache is not None:
                    var._array_cache.disable_callbacks()
                    disabled_arrays.append(var._array_cache)

            try:
                # Perform standard migration
                self.migrate(remove_sent_points=True, delete_lost_points=True)
            finally:
                # Re-enable variable array callbacks
                for array_cache in disabled_arrays:
                    array_cache.enable_callbacks()

        finally:
            # Restore original migration disabled state
            self._migration_disabled = original_migration_disabled

    @timing.routine_timer_decorator
    @uw.collective_operation
    def add_particles_with_coordinates(self, coordinatesArray) -> int:
        """Add particles at given coordinates, keeping only locally-owned points.

        Collective: every rank calls it, together, because it ends in a
        particle migration. Each rank filters the array it is given and adds
        only the points that fall within its own part of the mesh, so the same
        global coordinate array may be passed to every rank without creating
        duplicates. A rank with nothing to add passes an empty ``(0, dim)``
        array; a call on some ranks only (for example under
        ``if len(points):``) hangs in the migration.

        This is the recommended method for user code.  For pre-partitioned
        data where each rank already holds only its own points, this method
        also works correctly.

        Parameters
        ----------
        coordinatesArray : numpy.ndarray
            Coordinates of new particles, shape ``(n, dim)``.

        Returns
        --------
        npoints : int
            Number of points actually added on this rank.
        """

        # agreed over the ranks: each rank passes its own array, and the add
        # ends in a collective migration
        problem, error = _coordinates_problem(coordinatesArray, self.mesh.cdim)
        uw.mpi.collective_raise(problem, error=error or ValueError)

        # A point on a partition seam is claimed by every rank on the seam; it
        # goes to the lowest of them, so it is added once.
        valid = self.mesh._points_owned_here(coordinatesArray, strict_validation=True)
        valid_coordinates = coordinatesArray[valid]
        npoints = len(valid_coordinates)
        swarm_size = self.dm.getLocalSize()

        # -1 means no particles have been added yet (PETSc interface change)
        if swarm_size == -1:
            swarm_size = 0
            # PETSc < 3.24 has an off-by-one bug in addNPoints when swarm size is initially zero
            # It allocates N-1 instead of N, so we add +1 to compensate
            # PETSc 3.24+ fixed this bug, so we use the exact count
            from petsc4py import PETSc
            if PETSc.Sys.getVersion() < (3, 24, 0):
                npoints = npoints + 1

        self.dm.finalizeFieldRegister()
        self.dm.addNPoints(npoints=npoints)

        if npoints > 0:
            coords = self.dm.getField("DMSwarmPIC_coor").reshape((-1, self.cdim))
            ranks = self.dm.getField("DMSwarm_rank")
            coords[swarm_size::, :] = valid_coordinates[:, :]
            ranks[swarm_size::] = uw.mpi.rank
            self.dm.restoreField("DMSwarm_rank")
            self.dm.restoreField("DMSwarmPIC_coor")

        self.dm.migrate(remove_sent_points=True)

        # Invalidate cached data — particle count changed after addNPoints + migrate
        self._invalidate_canonical_data()

        # Informational: addNPoints + direct dm.migrate path doesn't go
        # through Swarm.migrate, so bump explicitly.
        self._population_generation += 1

        return npoints

    @timing.routine_timer_decorator
    def add_particles_with_global_coordinates(
        self,
        globalCoordinatesArray,
        migrate=True,
        delete_lost_points=True,
    ) -> int:
        """Insert the full coordinate array on every rank (low-level primitive).

        Collective with ``migrate=True`` (the default): every rank calls it,
        together, because it ends in a particle migration. A rank with nothing
        to add passes an empty ``(0, dim)`` array; a call on some ranks only
        (for example under ``if len(points):``) hangs. With ``migrate=False``
        the insertion is rank-local, and the migration that must follow it is
        collective.

        Every rank inserts **all** supplied points into its local swarm.
        There is no locality filtering and no deduplication: migration is a
        scatter that routes each inserted particle to the rank owning its
        location, so passing the same array on every rank at ``np`` processes
        yields ``np`` copies of every point.

        Correct usage is one of:

        - ``migrate=False``, where each rank deliberately keeps a full copy
          of the points (the global-evaluation / mesh-transfer pattern), or
        - input that is pre-partitioned across ranks — or supplied on rank 0
          only, with empty ``(0, dim)`` arrays elsewhere — followed by
          migration to route each point to its owner.

        For general use, prefer :meth:`add_particles_with_coordinates`,
        which accepts a rank-identical array and filters non-local points so
        each point is added exactly once.

        Parameters
        ----------
        globalCoordinatesArray : numpy.ndarray
            Coordinates of new particles, shape ``(n, dim)``.
        migrate : bool
            Run PETSc swarm migration after insertion (default True).
        delete_lost_points : bool
            Remove particles that fall outside any rank's domain
            during migration (default True).

        Returns
        --------
        npoints : int
            Number of points added on this rank before migration.
        """

        # agreed over the ranks when the add migrates (collective); with
        # migrate=False each rank inserts on its own and refuses on its own
        problem, error = _coordinates_problem(globalCoordinatesArray, self.mesh.cdim)
        if migrate:
            uw.mpi.collective_raise(problem, error=error or ValueError)
        elif problem is not None:
            raise error(problem)

        npoints = len(globalCoordinatesArray)
        swarm_size = self.dm.getLocalSize()

        # -1 means no particles have been added yet
        if swarm_size == -1:
            swarm_size = 0
            # PETSc < 3.24 has an off-by-one bug in addNPoints when swarm size is initially zero
            # It allocates N-1 instead of N, so we add +1 to compensate
            # PETSc 3.24+ fixed this bug, so we use the exact count
            from petsc4py import PETSc
            if PETSc.Sys.getVersion() < (3, 24, 0):
                npoints = npoints + 1

        self.dm.finalizeFieldRegister()
        self.dm.addNPoints(npoints=npoints)

        # Informational: population changed even if migrate=False is
        # passed (in which case Swarm.migrate's bump wouldn't fire).
        self._population_generation += 1

        # Add new points with provided coords
        # Record the current rank (migration needs to know where we start from !)

        coords = self.dm.getField("DMSwarmPIC_coor").reshape((-1, self.cdim))
        ranks = self.dm.getField("DMSwarm_rank")
        coords[swarm_size::, :] = globalCoordinatesArray[:, :]
        ranks[swarm_size::] = uw.mpi.rank
        self.dm.restoreField("DMSwarm_rank")
        self.dm.restoreField("DMSwarmPIC_coor")

        # Invalidate cached data — the particle count changed via addNPoints
        # (mirrors add_particles_with_coordinates). This must not be left to
        # migrate(): with migrate=False nothing else invalidates, and every
        # cached `.data` array keeps the old particle count (SWARM-01).
        self._invalidate_canonical_data()

        if migrate:
            self.migrate(remove_sent_points=True, delete_lost_points=delete_lost_points)

        return npoints

    @timing.routine_timer_decorator
    @uw.collective_operation
    def save(
        self,
        filename: int,
        compression: Optional[bool] = False,
        compressionType: Optional[str] = "gzip",
        force_sequential=False,
    ):
        """

        Save the swarm coordinates to a h5 file.

        Collective: every rank calls it, together, because the file is written
        with parallel HDF5, or rank by rank between barriers without it. A
        rank that holds no particles still calls it.

        Parameters
        ----------
        filename :
            The filename of the swarm checkpoint file to save to disk.
        compression :
            Add compression to the h5 files (saves space but increases write times with increasing no. of processors)
        compressionType :
            Type of compression to use, 'gzip' and 'lzf' supported. 'gzip' is default. Compression also needs to be set to 'True'.



        """
        if h5py.h5.get_config().mpi == False and comm.size > 1 and comm.rank == 0:
            warnings.warn(
                "Collective IO not possible as h5py not available in parallel mode. Switching to sequential. This will be slow for models running on multiple processors",
                stacklevel=2,
            )
        if filename.endswith(".h5") == False:
            raise RuntimeError("The filename must end with .h5")
        if compression == True and comm.rank == 0:
            warnings.warn("Compression may slow down write times", stacklevel=2)

        if h5py.h5.get_config().mpi == True and not force_sequential:
            # BUGFIX(#151): the previous parallel path called
            #   h5f.create_dataset("coordinates", data=points_data_copy)
            # collectively, but each rank passed its own local-sized array.
            # In parallel HDF5 every rank must specify the *same* dataset
            # shape on a collective create_dataset; passing different shapes
            # leaves HDF5's internal metadata inconsistent so the collective
            # close never synchronises, producing a silent hang.
            #
            # Fix: allgather the per-rank sizes, create the dataset at the
            # global shape, then each rank writes its own slice.
            points_data_copy = self._particle_coordinates.data[:].copy()
            local_n = points_data_copy.shape[0]
            cdim = points_data_copy.shape[1]
            sizes = comm.allgather(local_n)
            total_n = sum(sizes)
            offset = sum(sizes[: comm.rank])

            with h5py.File(f"{filename[:-3]}.h5", "w", driver="mpio", comm=comm) as h5f:
                if compression == True:
                    dset = h5f.create_dataset(
                        "coordinates",
                        shape=(total_n, cdim),
                        dtype=points_data_copy.dtype,
                        chunks=True,
                        compression=compressionType,
                    )
                else:
                    dset = h5f.create_dataset(
                        "coordinates",
                        shape=(total_n, cdim),
                        dtype=points_data_copy.dtype,
                    )
                if local_n > 0:
                    dset[offset : offset + local_n] = points_data_copy

            del points_data_copy

        else:
            # Sequential fallback: rank 0 creates the file and writes its slab,
            # then each higher rank appends in turn.
            #
            # MODEL-UNIT coordinates, exactly like the parallel branch above:
            # the deprecated `self.points` used here previously applied the
            # model length scale, so sequential checkpoints differed from
            # parallel ones by that factor and could not round-trip through
            # read_timestep, which re-inserts raw model-unit coordinates
            # (SWARM-19 / BF-17).
            points_data_copy = self._particle_coordinates.data[:].copy()
            local_n = points_data_copy.shape[0]

            if comm.rank == 0:
                with h5py.File(f"{filename[:-3]}.h5", "w") as h5f:
                    if compression == True:
                        h5f.create_dataset(
                            "coordinates",
                            data=points_data_copy,
                            chunks=True,
                            maxshape=(None, points_data_copy.shape[1]),
                            compression=compressionType,
                        )
                    else:
                        h5f.create_dataset(
                            "coordinates",
                            data=points_data_copy,
                            chunks=True,
                            maxshape=(None, points_data_copy.shape[1]),
                        )

            comm.barrier()
            for i in range(1, comm.size):
                if comm.rank == i and local_n > 0:
                    # BUGFIX(#151): the previous version referenced an undefined
                    # ``data_copy`` here; passive swarms with a zero-particle
                    # rank would have raised NameError. Use the local
                    # ``points_data_copy`` we already have.
                    with h5py.File(f"{filename[:-3]}.h5", "a") as h5f:
                        existing_size = h5f["coordinates"].shape[0]
                        h5f["coordinates"].resize((existing_size + local_n), axis=0)
                        h5f["coordinates"][existing_size:] = points_data_copy
                comm.barrier()

            del points_data_copy

        ## Add swarm coordinate unit metadata to the file
        import json

        # Use preferred selective_ranks pattern for coordinate metadata
        with uw.selective_ranks(0) as should_execute:
            if should_execute:
                with h5py.File(f"{filename[:-3]}.h5", "a") as h5f:
                    # Add swarm coordinate unit metadata
                    swarm_coord_metadata = {
                        "coordinate_units": (
                            str(self.coordinate_units)
                            if hasattr(self, "coordinate_units")
                            else None
                        ),
                        "coordinate_dimensionality": (
                            str(self.coordinate_dimensionality)
                            if hasattr(self, "coordinate_dimensionality")
                            else None
                        ),
                        "swarm_type": type(self).__name__,
                        "mesh_type": type(self.mesh).__name__ if hasattr(self, "mesh") else None,
                        "dimension": self.dim,
                    }

                    # Store in coordinates dataset attributes
                    if "coordinates" in h5f:
                        h5f["coordinates"].attrs["swarm_metadata"] = json.dumps(
                            swarm_coord_metadata
                        )

        # The file must be quiescent when save() returns on EVERY rank:
        # without this barrier, non-zero ranks return while rank 0 still
        # holds the file open for the metadata append, and an immediate
        # reopen (e.g. read_timestep right after write_timestep) hits HDF5
        # file locking (BlockingIOError, errno 35) — issue #330.
        comm.barrier()

        return

    @timing.routine_timer_decorator
    def read_timestep(
        self,
        base_filename: str,
        swarm_id: str,
        index: int,
        outputPath: Optional[str] = "",
        migrate=True,
    ):
        """Restore the swarm's particle coordinates from a saved timestep.

        Collective with ``migrate=True`` (the default): every rank calls it,
        together, because the particles read are placed by a collective add
        and migration. With ``migrate=False`` every rank inserts the saved
        particles on its own, and the migration that must follow it is
        collective.

        Adds particles at the coordinates saved by
        ``Swarm.write_timestep``; call this on a freshly-built swarm
        *before* restoring variable values with
        ``SwarmVariable.read_timestep``. File read (matching
        ``write_timestep(filename, swarmname, index, outputPath=...)``):

        ``{outputPath}/{base_filename}.{swarm_id}.{index:05}.h5``

        Parameters
        ----------
        base_filename : str
            Base name used when the checkpoint was written
            (``filename`` on ``write_timestep``; note
            ``SwarmVariable.read_timestep`` spells it
            ``data_filename`` — the two signatures predate a common
            convention).
        swarm_id : str
            Swarm identifier used when the checkpoint was written
            (``swarmname`` on ``write_timestep``).
        index : int
            Timestep index (zero-padded to five digits in the
            filename).
        outputPath : str, optional
            Directory holding the checkpoint files (default: current
            directory).
        migrate : bool, optional
            ``True`` (default): every rank reads the saved coordinates
            and keeps only the points it owns — the parallel restore
            path. ``False``: every rank keeps a full copy of the saved
            swarm, including points outside the local (or entire)
            domain — useful for debugging, visualisation, or when the
            mesh has been adapted since the save.
        """
        output_base_name = os.path.join(outputPath, base_filename)
        swarm_file = output_base_name + f".{swarm_id}.{index:05}.h5"

        if migrate:
            # Keep-local restore: every rank reads the saved coordinates
            # (plain read-only h5py) and add_particles_with_coordinates
            # keeps only the points this rank owns — no communication, no
            # rank-0 memory hotspot. The cost is np-fold read amplification,
            # which scalable/striped parallel filesystems absorb, so this is
            # the right default; rank-0-routed reading remains the pattern
            # in SwarmVariable.read_timestep pending its own reconsideration.
            # Reading everywhere and inserting via the *global* method with
            # migration restores one copy of the swarm per rank — migration
            # is a scatter with no deduplication (issue #324).
            # every rank reads; a file missing or unreadable on some ranks
            # (a file system that is not shared) is agreed before the add
            coordinates, problem, error = None, None, RuntimeError
            try:
                with h5py.File(f"{swarm_file}", "r") as h5f:
                    coordinates = h5f["coordinates"][:]
            except Exception as err:
                problem, error = _read_failure(err, swarm_file)
            uw.mpi.collective_raise(problem, error=error)

            self.add_particles_with_coordinates(coordinates)
        else:
            # No migration: every rank keeps a full copy of the saved swarm.
            # Skipping migration also preserves points that fall outside the
            # mesh, which migration would delete (useful for debugging /
            # visualisation, or when adapting the mesh).
            with h5py.File(f"{swarm_file}", "r") as h5f:
                coordinates = h5f["coordinates"][:]

            self.add_particles_with_global_coordinates(coordinates, migrate=False)

        return

    @timing.routine_timer_decorator
    @uw.collective_operation
    def add_variable(
        self,
        name,
        size=1,
        dtype=float,
        proxy_degree=2,
        units=None,
    ):
        """
        Add a variable to the swarm.

        Collective: every rank calls it, together, because the variable is
        registered on every rank's swarm and its proxy mesh variable
        (``proxy_degree > 0``) is created on the mesh.

        Variables must be created before the swarm is populated with particles.
        Once swarm.populate() or similar methods are called, PETSc finalizes
        field registration and no new variables can be added.

        Parameters
        ----------
        name : str
            Variable name
        size : int, default 1
            Number of components (1 for scalar, 2-3 for vector, etc.)
        dtype : type, default float
            Data type (float or int)
        proxy_degree : int, default 2
            Degree for mesh proxy variable interpolation
        units : str, optional
            Physical units for this variable (e.g., "kg/m^3", "m/s")

        Returns
        -------
        SwarmVariable
            The created swarm variable

        Raises
        ------
        RuntimeError
            If swarm is already populated with particles

        Examples
        --------
        Correct usage:
        >>> swarm = uw.swarm.Swarm(mesh)
        >>> material = swarm.add_variable("material", 1, dtype=int)
        >>> temperature = swarm.add_variable("temperature", 1)
        >>> swarm.populate(fill_param=3)  # Populate after creating variables

        Incorrect usage (will raise error):
        >>> swarm = uw.swarm.Swarm(mesh)
        >>> swarm.populate(fill_param=3)
        >>> material = swarm.add_variable("material", 1)  # ERROR!
        """
        # Check early to provide a clear error message
        # agreed over the ranks: the count is rank-local and the next step collective
        problem = None
        if self.local_size > 0:
            problem = (
                f"Cannot add variable '{name}' to swarm: swarm is already populated "
                f"with {self.local_size} particles. Variables must be created "
                f"before calling swarm.populate() or any other operation that adds particles.\n"
                f"\nCorrect usage:\n"
                f"  swarm = uw.swarm.Swarm(mesh)\n"
                f"  variable = swarm.add_variable('{name}', {size})  # Create variables first\n"
                f"  swarm.populate(fill_param=3)  # Then populate with particles"
            )
        uw.mpi.collective_raise(problem)

        return SwarmVariable(
            name,
            self,
            size,
            dtype=dtype,
            proxy_degree=proxy_degree,
            units=units,
        )

    @timing.routine_timer_decorator
    @uw.collective_operation
    def petsc_save_checkpoint(
        self,
        swarmName: str,
        index: int,
        outputPath: Optional[str] = "",
    ):
        """

        Save the swarm and its variables to h5 files with an XDMF file,
        ``{outputPath}{swarmName}_{index:05d}.xmf``, that points at them.

        Collective: every rank calls it, together, because it writes through
        :meth:`write_timestep`.

        The data is written by :meth:`write_timestep`, with ``swarmName`` as
        both its file name and swarm name, so
        ``read_timestep(swarmName, swarmName, index, outputPath)`` restores
        it. (PETSc's ``DMSwarm.viewXDMF``, which wrote a ``.pbin``, needs an
        active cell DM from PETSc 3.25, and these swarms have none.)

        Parameters
        ----------
        swarmName :
            Name of the swarm to save.
        index :
            An index which might correspond to the timestep or output number (for example).
        outputPath :
            Path to save the data. If left empty it will save the data in the current working directory.
        """
        import shutil

        swarm_vars = [var for name, var in self._vars.items() if not name.startswith("DMSwarm")]
        self.write_timestep(swarmName, swarmName, index, swarmVars=swarm_vars,
                            outputPath=outputPath)
        if uw.mpi.rank == 0:
            written = os.path.join(outputPath, swarmName) + f".{swarmName}.{index:05d}.xdmf"
            # the h5 files it names are in the same directory
            shutil.copyfile(written, f"{outputPath}{swarmName}_{index:05d}.xmf")
        uw.mpi.barrier()

    @timing.routine_timer_decorator
    @uw.collective_operation
    def write_timestep(
        self,
        filename: str,
        swarmname: str,
        index: int,
        swarmVars: Optional[list] = None,
        outputPath: Optional[str] = "",
        time: Optional[int] = None,
        compression: Optional[bool] = False,
        compressionType: Optional[str] = "gzip",
        force_sequential: Optional[bool] = False,
    ):
        """

        Save data to h5 and a corresponding xdmf for visualisation using h5py.

        Collective: every rank calls it, together, because the swarm and its
        variables are written with parallel HDF5.

        Parameters
        ----------
        swarmName :
            Name of the swarm to save.
        swarmVars :
            List of swarm objects to save.
        index :
            An index which might correspond to the timestep or output number (for example).
        outputPath :
            Path to save the data. If left empty it will save the data in the current working directory.
        time :
            Attach the time to the generated xdmf.
        compression :
            Whether to compress the h5 files [bool].
        compressionType :
            The type of compression to use. 'gzip' and 'lzf' are the supported types, with 'gzip' as the default.
        """

        # This will eliminate the issue of whether or not to put path separators in the
        # outputPath. Also does the right thing if outputPath is ""

        output_base_name = os.path.join(outputPath, filename) + "." + swarmname

        # check the directory where we will write checkpoint
        dir_path = os.path.dirname(output_base_name)  # get directory

        # the directory must exist and be writable; agreed over the ranks,
        # since a file system that is not shared can differ from rank to rank
        problem = None
        if not os.path.exists(os.path.abspath(dir_path)):  # easier to debug abs
            problem = f"{os.path.abspath(dir_path)} does not exist"
        elif not os.access(os.path.abspath(dir_path), os.W_OK):
            problem = f"No write access to {os.path.abspath(dir_path)}"
        uw.mpi.collective_raise(problem)

        # could also try to coerce this to be a list and raise if it fails (tuple, singleton ... )
        # also ... why the typechecking if this can still happen

        if swarmVars is not None and not isinstance(swarmVars, list):
            raise RuntimeError("`swarmVars` does not appear to be a list.")

        else:
            ### save the swarm particle location
            self.save(
                filename=f"{output_base_name}.{index:05d}.h5",
                compression=compression,
                compressionType=compressionType,
                force_sequential=force_sequential,
            )

        #### Generate a h5 file for each field
        if swarmVars != None:
            for field in swarmVars:
                field.save(
                    filename=f"{output_base_name}.{field.name}.{index:05d}.h5",
                    compression=compression,
                    compressionType=compressionType,
                    force_sequential=force_sequential,
                )

        if uw.mpi.rank == 0:
            ### only need to combine the h5 files to a single xdmf on one proc
            with open(f"{output_base_name}.{index:05d}.xdmf", "w") as xdmf:
                # Write the XDMF header
                xdmf.write('<?xml version="1.0" ?>\n')
                xdmf.write('<Xdmf xmlns:xi="http://www.w3.org/2001/XInclude" Version="2.0">\n')
                xdmf.write("<Domain>\n")
                xdmf.write(f'<Grid Name="{output_base_name}.{index:05d}" GridType="Uniform">\n')

                if time != None:
                    xdmf.write(f'	<Time Value="{time}" />\n')

                # Write the grid element for the HDF5 dataset
                with h5py.File(f"{output_base_name}.{index:05}.h5", "r") as h5f:
                    xdmf.write(
                        f'	<Topology Type="POLYVERTEX" NodesPerElement="{h5f["coordinates"].shape[0]}"> </Topology>\n'
                    )
                    if h5f["coordinates"].shape[1] == 2:
                        xdmf.write('		<Geometry Type="XY">\n')
                    elif h5f["coordinates"].shape[1] == 3:
                        xdmf.write('		<Geometry Type="XYZ">\n')
                    xdmf.write(
                        f'			<DataItem Format="HDF" NumberType="Float" Precision="8" Dimensions="{h5f["coordinates"].shape[0]} {h5f["coordinates"].shape[1]}">{os.path.basename(h5f.filename)}:/coordinates</DataItem>\n'
                    )
                    xdmf.write("		</Geometry>\n")

                # Write the attribute element for the field
                if swarmVars != None:
                    for field in swarmVars:
                        with h5py.File(
                            f"{output_base_name}.{field.name}.{index:05d}.h5", "r"
                        ) as h5f:
                            if h5f["data"].dtype == np.int32:
                                xdmf.write(
                                    f'	<Attribute Type="Scalar" Center="Node" Name="{field.name}">\n'
                                )
                                xdmf.write(
                                    f'			<DataItem Format="HDF" NumberType="Int" Precision="4" Dimensions="{h5f["data"].shape[0]} {h5f["data"].shape[1]}">{os.path.basename(h5f.filename)}:/data</DataItem>\n'
                                )
                            elif h5f["data"].shape[1] == 1:
                                xdmf.write(
                                    f'	<Attribute Type="Scalar" Center="Node" Name="{field.name}">\n'
                                )
                                xdmf.write(
                                    f'			<DataItem Format="HDF" NumberType="Float" Precision="8" Dimensions="{h5f["data"].shape[0]} {h5f["data"].shape[1]}">{os.path.basename(h5f.filename)}:/data</DataItem>\n'
                                )
                            elif h5f["data"].shape[1] == 2 or h5f["data"].shape[1] == 3:
                                xdmf.write(
                                    f'	<Attribute Type="Vector" Center="Node" Name="{field.name}">\n'
                                )
                                xdmf.write(
                                    f'			<DataItem Format="HDF" NumberType="Float" Precision="8" Dimensions="{h5f["data"].shape[0]} {h5f["data"].shape[1]}">{os.path.basename(h5f.filename)}:/data</DataItem>\n'
                                )
                            else:
                                xdmf.write(
                                    f'	<Attribute Type="Tensor" Center="Node" Name="{field.name}">\n'
                                )
                                xdmf.write(
                                    f'			<DataItem Format="HDF" NumberType="Float" Precision="8" Dimensions="{h5f["data"].shape[0]} {h5f["data"].shape[1]}">{os.path.basename(h5f.filename)}:/data</DataItem>\n'
                                )

                            xdmf.write("	</Attribute>\n")
                else:
                    pass

                # Write the XDMF footer
                xdmf.write("</Grid>\n")
                xdmf.write("</Domain>\n")
                xdmf.write("</Xdmf>\n")

    @property
    def vars(self):
        r"""List of SwarmVariables attached to this swarm.

        Returns
        -------
        list
            List of :class:`SwarmVariable` objects defined on this swarm.
        """
        return self._vars

    # ----- Unitary snapshot / restore -----
    #
    # See ``src/underworld3/checkpoint/snapshot.py`` and
    # ``docs/developer/design/in_memory_checkpoint_design.md``. Capture
    # records the per-rank particle layout and user-variable arrays.
    # Restore rebuilds the local population from the snapshot rather
    # than refusing on counter mismatch — restore is precisely for the
    # case where particles have moved / migrated / been repopulated.

    def _snapshot_stable_name(self) -> str:
        """Per-process stable name. ``instance_number`` comes from uw_object."""
        return f"swarm_{self.instance_number}"

    def snapshot_payload(self) -> dict:
        """Return a self-contained dict describing this swarm's state.

        Captured: per-rank particle coordinates (from
        ``DMSwarmPIC_coor``) and every user swarm-variable's data
        array. PETSc-internal variables (``DMSwarmPIC_coor``,
        ``DMSwarm_X0``) are excluded — their
        contents either come from the captured coords or are
        regenerated on the next solve.
        """
        if self._never_populated:
            # no particle here yet, and the field cannot be read (#702)
            coords = np.zeros((0, self.dim))
        else:
            coord_field = self.dm.getField("DMSwarmPIC_coor").reshape(
                (-1, self.dim)
            )
            coords = np.asarray(coord_field).copy()
            self.dm.restoreField("DMSwarmPIC_coor")

        var_arrays: dict = {}
        for var in list(self._vars.values()):
            if var.name.startswith("DMSwarm"):
                continue
            var_arrays[var.clean_name] = np.asarray(var.data).copy()

        trace = getattr(self, "_characteristics", None)
        return {
            "name": self._snapshot_stable_name(),
            "mesh_name": self.mesh.name,
            "population_generation": int(self._population_generation),
            "coords": coords,
            "vars": var_arrays,
            # the mid-time advection's trace: which velocity level is valid
            # and the length of the step it belongs to
            "characteristics": trace._step_state() if trace is not None else None,
        }

    @uw.collective_operation
    def apply_snapshot_payload(self, payload: dict) -> None:
        """Rebuild this swarm's local particle population from a payload.

        Collective: every rank calls it, together, because a rank that
        restores no particle into a fresh swarm is agreed into an empty rank,
        and the variable writes refresh their proxies.

        Algorithm:

        0. Check the payload's variables (names both ways, and shapes)
           against the live swarm, agreed over the ranks, so a refusal
           leaves the swarm as it was (#1354).
        1. Drop every current local particle (``dm.removePoint`` from
           the end is O(1) per call, O(N) total).
        2. Add the captured-rank's particles back via the raw PETSc
           primitives — ``addNPoints`` then writing the coord field
           directly. We deliberately bypass
           :meth:`add_particles_with_coordinates` because that method
           filters via ``points_in_domain`` (slow) and triggers
           ``dm.migrate`` (unnecessary — saved coords were already
           local at capture time, and the mesh hasn't changed).
        3. Write captured per-variable data back. The local particle
           count matches the captured count because we just put the
           same particles back in the same order.

        This bumps ``_population_generation`` once (from the addNPoints
        step in restore), which is correct: the population *did* just
        change. Downstream consumers that care can compare against the
        captured value in ``payload['captured_population_generation']``.
        """
        from underworld3.checkpoint.snapshot import SnapshotInvalidatedError

        saved_coords = np.asarray(payload["coords"])
        n_saved = int(saved_coords.shape[0])

        # Step 0: check the payload against the live swarm BEFORE the
        # population is touched, so a refusal leaves the swarm as it was
        # (#1354). The variable sets must match both ways: a live user
        # variable missing from the snapshot would keep stale contents after
        # the rebuild (Copilot review on #195), and a snapshot variable
        # missing from the swarm has nowhere to go. Each saved array must be
        # (n_saved, num_components), the shape ``.data`` has after the
        # rebuild. The verdict is agreed over the ranks: the shapes are per
        # rank, and the steps below are collective.
        current_user_vars = {
            var.clean_name: var
            for var in self._vars.values()
            if not var.name.startswith("DMSwarm")
        }
        extras = set(current_user_vars) - set(payload["vars"])
        problem = None
        if extras:
            problem = (
                f"swarm {self._snapshot_stable_name()!r}: variables "
                f"{sorted(extras)!r} exist on the live swarm but were "
                f"not in the snapshot. Restore would leave them with "
                f"incoherent data after the population rebuild — add "
                f"them before the snapshot was taken, or remove them "
                f"before restoring."
            )
        for var_clean_name, saved in payload["vars"].items():
            if problem is not None:
                break
            var = current_user_vars.get(var_clean_name)
            if var is None:
                problem = (
                    f"swarm {self._snapshot_stable_name()!r}: variable "
                    f"{var_clean_name!r} from snapshot is not present"
                )
            elif np.shape(saved) != (n_saved, var.num_components):
                problem = (
                    f"swarm {self._snapshot_stable_name()!r}: variable "
                    f"{var_clean_name!r} data shape mismatch — restored "
                    f"{(n_saved, var.num_components)} vs snapshot {np.shape(saved)}"
                )
        uw.mpi.collective_raise(problem, error=SnapshotInvalidatedError)


        # Step 1: clear local population. removePoint() removes the last
        # particle, so this is O(N) total.
        while self.dm.getLocalSize() > 0:
            self.dm.removePoint()

        # Step 2: re-add. add raw points, write coords + ranks directly.
        # A failure here is rank-local and agreed below, before the
        # collective steps that follow.
        problem = None
        if n_saved > 0:
            self.dm.finalizeFieldRegister()
            self.dm.addNPoints(npoints=n_saved)

            coord_field = self.dm.getField("DMSwarmPIC_coor").reshape(
                (-1, self.dim)
            )
            if coord_field.shape != saved_coords.shape:
                problem = (
                    f"swarm {self._snapshot_stable_name()!r}: after "
                    f"addNPoints({n_saved}) the coord field has shape "
                    f"{coord_field.shape}, expected {saved_coords.shape}"
                )
            else:
                coord_field[...] = saved_coords
            self.dm.restoreField("DMSwarmPIC_coor")

            if problem is None:
                rank_field = self.dm.getField("DMSwarm_rank")
                rank_field[...] = uw.mpi.rank
                self.dm.restoreField("DMSwarm_rank")
        uw.mpi.collective_raise(problem, error=SnapshotInvalidatedError)

        # a rank that restored no particle into a fresh swarm is still never
        # populated while the others are not: it becomes an empty rank, so
        # the variable writes below (and their proxy updates) run alike
        self._agree_never_populated()

        # Invalidate canonical-data caches — the underlying arrays
        # have been reallocated by the addNPoints path.
        self._invalidate_canonical_data()

        # The raw PETSc primitives used above (removePoint loop +
        # addNPoints + direct field writes) deliberately bypass
        # Swarm.migrate / add_particles_with_coordinates, so they do
        # not touch _population_generation. Bump it explicitly here
        # for consistency with the other mutation sites — a restore
        # IS a population change, downstream consumers should see it.
        # (Comment rewritten per Copilot review on #195.)
        self._population_generation += 1

        # Step 3: write captured per-variable data (checked in step 0).
        for var_clean_name, saved in payload["vars"].items():
            var = current_user_vars[var_clean_name]
            # Write THROUGH the canonical array (not a detached
            # np.asarray view) so the PETSc pack callback fires.
            # Writing into the view mutated only the cached copy: the
            # DMSwarm field kept its post-realloc garbage, and the first
            # cache invalidation after restore (e.g. migrate() at the end
            # of advection) silently replaced the restored values with
            # that garbage (exposed by the SWARM-01 invalidation fix).
            var.data[...] = saved

        # The mid-time advection's trace: a trace built since the capture (or a
        # payload without one) goes back to its state before any step.
        trace = getattr(self, "_characteristics", None)
        if trace is not None:
            trace._restore_step_state(payload.get("characteristics"))

    def access(self, *writeable_vars: SwarmVariable):
        """
        Dummy access manager that provides deferred sync for backward compatibility.
        Uses NDArray_With_Callback.delay_callbacks_global() internally.

        This is a compatibility wrapper that allows existing code using the access()
        context manager to work with the new direct-access variable interfaces.
        All variable modifications are deferred and synchronized at context exit.

        Parameters
        ----------
        writeable_vars
            Variables that will be modified (ignored - all variables are writable
            with the new interface, this parameter is kept for API compatibility)

        Returns
        -------
        Context manager that defers variable synchronization until exit

        Notes
        -----
        This method is deprecated. New code should access variable.data or
        variable.array directly without requiring an access context.
        """
        import underworld3.utilities

        class DummyAccessContext:
            def __init__(self, swarm, writeable_vars):
                self.swarm = swarm
                self.writeable_vars = writeable_vars
                self.delay_context = None

            def __enter__(self):
                # Use NDArray_With_Callback global delay context for deferred sync
                self.delay_context = (
                    underworld3.utilities.NDArray_With_Callback.delay_callbacks_global(
                        "swarm.access compatibility"
                    )
                )
                return self.delay_context.__enter__()

            def __exit__(self, exc_type, exc_val, exc_tb):
                # This triggers all accumulated callbacks from all variables
                if self.delay_context:
                    return self.delay_context.__exit__(exc_type, exc_val, exc_tb)
                return False

        return DummyAccessContext(self, writeable_vars)

    ## Better to have one master copy - this one is cut'n'pasted from
    ## the MeshVariable class

    def _data_layout(self, i, j=None):
        # mapping

        if self.vtype == uw.VarType.SCALAR:
            return 0
        if self.vtype == uw.VarType.VECTOR:
            if j is None:
                return i
            elif i == 0:
                return j
            else:
                raise IndexError(f"Vectors have shape {self.mesh.dim} or {(1, self.mesh.dim)} ")
        if self.vtype == uw.VarType.TENSOR:
            if self.mesh.dim == 2:
                return ((0, 1), (2, 3))[i][j]
            else:
                return ((0, 1, 2), (3, 4, 5), (6, 7, 8))[i][j]

        if self.vtype == uw.VarType.SYM_TENSOR:
            if self.mesh.dim == 2:
                return ((0, 2), (2, 1))[i][j]
            else:
                return ((0, 3, 4), (3, 1, 5), (4, 5, 2))[i][j]

        if self.vtype == uw.VarType.MATRIX:
            return i + j * self.shape[0]

    @timing.routine_timer_decorator
    @uw.collective_operation
    def repopulate(
        self,
        min_per_cell=None,
        max_per_cell=None,
        values=None,
        nnn=None,
        order=0,
        nearest=None,
        verbose=False,
    ):
        """Add particles to cells that hold too few, remove from cells that hold
        too many, so every cell can support a well-posed fit of its particles.

        Collective: every rank calls it, together, because the new particles
        are located over the ranks.

        The trigger is the per-cell census (owning cells from the strict
        locator). A starved cell is filled from its own lattice, the points
        ``populate`` uses (degree ``fill_param``, cell interior), choosing the
        lattice points farthest from the particles already present. A new
        particle takes, for every variable, the RBF reconstruction from the
        nearest existing particles at its position: bounded Shepard weights by
        default (``order=0``), since a starved cell is where the neighbours
        are far and a linear-exact tail extrapolates (measured: values of 100
        on a field bounded by 1 in the emptied corners of a rotating box);
        ``order=1`` gives the linear-exact reconstruction. ``values`` overrides
        a variable with a callable ``f(coords) -> (n, components)`` or a
        constant, an inflow datum for instance. A cell above
        ``max_per_cell`` loses its most redundant particles, those closest to
        a neighbour in the same cell.

        Rank-local placement (a cell is filled by the rank that owns it), but
        collective: every rank must call it, the domain test reduces.

        Parameters
        ----------
        min_per_cell : int, optional
            Particles a cell must hold; default the lattice count of
            ``fill_param`` (the density ``populate`` gave).
        max_per_cell : int, optional
            Cap above which particles are removed; default no removal.
        values : dict, optional
            ``{variable or name: callable or constant}`` for new particles.
        nnn : int, optional
            Neighbours in the RBF reconstruction (default ``2 (dim + 1)``).
        order : {0, 1}, optional
            RBF reconstruction order for new particles: 0 bounded (default),
            1 linear-exact.
        nearest : variable, name, or list of them, optional
            Variables (or names) a new particle takes whole from its nearest
            existing neighbour instead of by reconstruction. INTEGER-valued
            variables are always in this set: a material index is a label, and
            the average of two labels is not a label. Use it for any other
            field that must stay one of its own values.

        Returns
        -------
        (added, removed) : the counts on this rank. New particles follow the
            existing ones in storage order, so the last ``added`` rows of every
            variable are the ones just created.
        """
        mesh = self.mesh
        dim = self.cdim
        fill = getattr(self, "fill_param", None) or 1
        lattice = np.asarray(mesh._get_coords_for_basis(fill, continuous=False))
        c0, c1 = mesh.dm.getHeightStratum(0)
        ncells = c1 - c0
        n_lat = lattice.shape[0] // max(ncells, 1)
        if min_per_cell is None:
            min_per_cell = n_lat
        if max_per_cell is not None:
            min_per_cell = min(min_per_cell, max_per_cell)   # a cap below the lattice count wins

        # Every rank must reach the (collective) domain test before any
        # rank-local branch; the census itself is rank-local.
        lat_owned = np.asarray(mesh.points_in_domain(lattice, strict_validation=True), dtype=bool)
        self._flush_pending_petsc_sync()
        X = np.array(self._particle_coordinates.data, copy=True) if self.local_size > 0 \
            else np.zeros((0, dim))
        # The census and the Voronoi-share proxy fill want the same answer, and
        # locating particles is the expensive half of both, so take the swarm's
        # cached assignment (dropped whenever the particles move).
        cells = self._owning_cells()
        if cells.shape[0] != X.shape[0]:                # cache raced the copy above
            cells = (np.asarray(mesh._robust_owning_cells(X), dtype=np.int64)
                     if X.shape[0] else np.zeros(0, np.int64))
        npc = np.bincount(cells[cells >= 0], minlength=ncells)
        lat_cells = np.asarray(mesh._robust_owning_cells(lattice), dtype=np.int64)
        owned = np.zeros(ncells, dtype=bool)
        owned[lat_cells[lat_owned & (lat_cells >= 0)]] = True

        added = removed = 0

        # ---- removal: the most redundant particles of over-full cells ----------
        if max_per_cell is not None and X.shape[0] > 1:
            drop = []
            over = np.nonzero(owned & (npc > max_per_cell))[0]
            if over.shape[0] > 0:
                # nearest-neighbour distance of every particle, one kd-tree query
                d2, _ = uw.kdtree.KDTree(X).query(X, k=2)
                nearest_all = np.sqrt(np.asarray(d2).reshape(X.shape[0], -1)[:, 1])
            for c in over:
                idx = np.nonzero(cells == c)[0]
                surplus = int(npc[c] - max_per_cell)
                drop.extend(idx[np.argsort(nearest_all[idx])[:surplus]].tolist())
            if drop:
                # PETSc removes a point by copying the LAST point into its
                # slot (DMSwarmDataBucketRemovePointAtIndex), so the survivors
                # are reordered in storage. The reconstruction below reads
                # values in storage order, and the tree it is built on must
                # share it: the same moves are replayed on the local copies
                # (#784). Descending order, so a moved point is never one
                # still to be removed.
                last = X.shape[0]
                for index in sorted(drop, reverse=True):
                    self.dm.removePointAtIndex(int(index))
                    last -= 1
                    if index != last:
                        X[index] = X[last]
                        cells[index] = cells[last]
                X, cells = X[:last], cells[:last]
                removed = len(drop)
                npc = np.bincount(cells[cells >= 0], minlength=ncells)
                self._invalidate_canonical_data()

        # ---- addition: starved cells, lattice points farthest from particles -
        need = np.where(owned, np.maximum(min_per_cell - npc, 0), 0)
        new_coords = []
        if need.sum() > 0:
            cand_ok = lat_owned & (lat_cells >= 0) & (need[np.maximum(lat_cells, 0)] > 0)
            cand = lattice[cand_ok]
            cand_cells = lat_cells[cand_ok]
            if X.shape[0] > 0:
                dist, _ = uw.kdtree.KDTree(X).query(cand, k=1, sqr_dists=False)
                dist = np.asarray(dist).reshape(-1)
            else:
                dist = np.zeros(cand.shape[0])
            sort_idx = np.lexsort((-dist, cand_cells))       # by cell, farthest first
            cand, cand_cells, dist = cand[sort_idx], cand_cells[sort_idx], dist[sort_idx]
            # rank within cell
            start = np.searchsorted(cand_cells, np.arange(ncells), side="left")
            rank_in_cell = np.arange(cand.shape[0]) - start[cand_cells]
            take = rank_in_cell < need[cand_cells]
            new_coords = cand[take]

        n_new = int(len(new_coords))
        if n_new > 0:
            n_old = max(self.dm.getLocalSize(), 0)
            nnn = nnn or 2 * (dim + 1)
            nnn = min(nnn, max(n_old, 1))
            rbf_order = order if nnn >= dim + 2 else 0
            operator = None
            nearest_row = None
            if n_old > 0:
                tree = uw.kdtree.KDTree(X)
                operator = tree.interpolation_matrix(
                    np.asarray(new_coords), nnn=nnn, p=2, order=rbf_order)
                _, nearest_row = tree.query(np.asarray(new_coords), k=1)
                nearest_row = np.asarray(nearest_row).reshape(-1)
            nearest_spec = nearest or ()
            if isinstance(nearest_spec, str) or not hasattr(nearest_spec, "__iter__"):
                nearest_spec = (nearest_spec,)          # a bare name or variable
            nearest_set = set()
            for item in nearest_spec:
                nearest_set.add(item if isinstance(item, str) else getattr(item, "clean_name", item))
            # raw values of every variable at the old particles, BEFORE the add
            raw_old = {}
            for name, var in self._vars.items():
                if var is self._particle_coordinates or var.clean_name in (
                        "DMSwarmPIC_coor", "DMSwarm_rank", "DMSwarm_X0"):
                    continue
                raw_old[name] = np.asarray(var.unpack_raw_data_from_petsc(squeeze=False)).reshape(n_old, -1)

            self.dm.finalizeFieldRegister()
            # PETSc < 3.24 under-allocates by one on the first add to an empty
            # swarm (the workaround populate() carries).
            from petsc4py import PETSc
            n_alloc = n_new + (1 if (n_old == 0 and PETSc.Sys.getVersion() < (3, 24, 0)) else 0)
            self.dm.addNPoints(n_alloc)
            coords = self.dm.getField("DMSwarmPIC_coor").reshape((-1, dim))
            coords[n_old:, :] = np.asarray(new_coords)
            self.dm.restoreField("DMSwarmPIC_coor")
            ranks = self.dm.getField("DMSwarm_rank")
            ranks.reshape(-1)[n_old:] = uw.mpi.rank
            self.dm.restoreField("DMSwarm_rank")
            x0 = getattr(self, "_X0", None)
            if x0 is not None:
                f = self.dm.getField(x0.clean_name).reshape((-1, dim))
                f[n_old:, :] = np.asarray(new_coords)
                self.dm.restoreField(x0.clean_name)

            values = values or {}
            for name, var in self._vars.items():
                if name not in raw_old:
                    continue
                spec = values.get(var, values.get(name, values.get(var.clean_name)))
                ncomp = raw_old[name].shape[1] if n_old > 0 else var.num_components
                # A label cannot be averaged: integer variables (a material
                # index) take their nearest neighbour's value whole.
                take_nearest = (
                    name in nearest_set
                    or var.clean_name in nearest_set
                    or np.issubdtype(np.dtype(getattr(var, "_petsc_dtype", float)), np.integer)
                )
                if spec is not None:
                    vals = spec(np.asarray(new_coords)) if callable(spec) else spec
                    vals = np.broadcast_to(np.asarray(vals, dtype=float).reshape(n_new, -1) if np.ndim(vals) > 0 else vals, (n_new, ncomp))
                elif take_nearest and nearest_row is not None:
                    vals = raw_old[name][nearest_row]
                elif operator is not None:
                    vals = operator @ raw_old[name]
                else:
                    vals = np.zeros((n_new, ncomp))
                f = self.dm.getField(var.clean_name).reshape((-1, ncomp))
                f[n_old:, :] = np.asarray(vals).reshape(n_new, ncomp).astype(f.dtype, copy=False)
                self.dm.restoreField(var.clean_name)
            added = n_new
            self._invalidate_canonical_data()

        if added or removed:
            self._population_generation += 1
        if verbose:
            print(f"repopulate: rank {uw.mpi.rank} added {added}, removed {removed} "
                  f"(cells starved {int((need > 0).sum())})", flush=True)
        return added, removed


    @timing.routine_timer_decorator
    @uw.collective_operation
    def advection(
        self,
        V_fn,
        delta_t,
        order=2,
        corrector=False,
        restore_points_to_domain_func=None,
        evalf=False,
        step_limit=False,
        midtime_velocity=False,
        characteristics=None,
    ):
        r"""Advect the particle swarm through one timestep of a velocity field.

        Particle positions are updated with an explicit Runge-Kutta step
        of :math:`\dot{\mathbf{x}} = \mathbf{V}(\mathbf{x})`. Velocity
        is sampled with a *global* evaluation (off-rank sample points
        are resolved collectively), so the call is MPI-collective: every
        rank must make it, including ranks holding no particles. On
        completion the swarm is migrated so each particle lands on the
        rank owning its new location.

        Walls are closed by default: a particle that crosses one is put back
        inside the mesh (the mesh's ``return_coords_to_bounds``, then its
        boundary facets). A particle that crosses a wall named in
        :attr:`outflow_boundaries` is removed at the end of the step and
        counted in :attr:`left_through`. Nothing enters through an outflow
        wall, so where flow comes in through one the region behind it empties
        of particles (see :attr:`outflow_boundaries`).

        Parameters
        ----------
        V_fn : vector UW function / sympy expression
            Velocity field, evaluated at particle locations. Any
            expression accepted by :func:`uw.function.evaluate`,
            e.g. ``stokes.u.sym``.
        delta_t : float or UWQuantity
            Timestep. Non-dimensionalised internally
            (``uw.scaling.non_dimensionalise``), so a dimensional time
            (e.g. ``uw.quantity(1000, "year")``) is valid when scaling
            is active; a plain float is taken to be in model units,
            consistent with the model-unit velocity.
        order : int, optional
            Runge-Kutta order: ``2`` (default) is the midpoint scheme;
            any other value falls back to first-order forward Euler.
        corrector : bool, optional
            Historical predictor-corrector option; currently inert (the
            corrector block is disabled). Retained for call
            compatibility. Default ``False``.
        restore_points_to_domain_func : callable, optional
            Deprecated and ignored (it has not been applied since 2024):
            assign ``mesh.return_coords_to_bounds`` to change how a
            particle is put back, or name the walls it may leave through
            in :attr:`outflow_boundaries`.
        evalf : bool, optional
            Historical flag selecting RBF (``evalf``) velocity
            sampling; currently inert — velocity is always sampled with
            ``uw.function.global_evaluate``. Default ``False``.
        midtime_velocity : bool, optional
            Take the mid-point velocity of the RK2 step at the mid TIME,
            :math:`v^n + \tfrac{r}{2}(v^n - v^{n-1})` with :math:`r` the ratio
            of this step to the last (:math:`\tfrac32 v^n - \tfrac12 v^{n-1}`
            for equal steps), from a
            :class:`~underworld3.systems.ddt.CharacteristicTrace` the swarm
            owns (the previous velocity is cached by evaluation at the nodes
            at the end of each call). Second order in an unsteady flow; a
            steady flow is unchanged. Off by default. Ignored when the step
            is substepped.
        characteristics : CharacteristicTrace, optional
            A solver's shared trace to take the mid-time velocity from
            instead of a swarm-owned one (its levels are the solver's).
        step_limit : bool, optional
            If ``True``, split ``delta_t`` into substeps no larger than
            :meth:`estimate_dt` (roughly one element crossing per
            substep). Default ``False`` here; note
            :meth:`NodalPointSwarm.advection` defaults it to ``True``.
        """
        if self._agree_never_populated():
            # DMSwarm reports -1 until particles have been added on some rank (#702);
            # an EMPTY rank of a populated swarm is size 0 and is handled below.
            # Agreed over the ranks, so every rank raises or none does.
            raise RuntimeError(
                "This swarm has never been populated (no particles were added on any "
                "rank): call populate() or add_particles_with_coordinates() before advection."
            )
        if restore_points_to_domain_func is not None:
            import warnings
            warnings.warn(
                "Swarm.advection(restore_points_to_domain_func=...) is deprecated "
                "and has no effect: assign mesh.return_coords_to_bounds, or name "
                "the walls particles may leave through in swarm.outflow_boundaries.",
                DeprecationWarning, stacklevel=2,
            )
        # Convert delta_t to model units if it has units
        # This ensures consistent arithmetic: velocity is in model units, so time must be too
        import underworld3 as uw

        delta_t_model = uw.scaling.non_dimensionalise(delta_t)
        # The particle arithmetic is in model units: a velocity read by
        # global_evaluate comes back dimensional in a units model and is reduced.
        from underworld3.systems.ddt import _to_nondim_ndarray

        def _nondim_velocity(value):
            return np.asarray(_to_nondim_ndarray(value))[:, 0, :]

        dt_limit = self.estimate_dt(V_fn)

        if step_limit and dt_limit is not None:
            substeps = int(max(1, round(abs(delta_t_model) / dt_limit)))
        else:
            substeps = 1

        if uw.mpi.rank == 0 and self.verbose:
            print(f"Substepping {substeps} / {abs(delta_t) / dt_limit}, {delta_t} ")

        for hook in list(getattr(self, "_pre_advection_hooks", ())):
            hook()

        # The particle count before the move. advection() is collective, so
        # the reduction is safe here; the count after the migrate at the end
        # is what decides whether this step kept the particle set fixed.
        n_before = uw.mpi.comm.allreduce(max(self.local_size, 0), op=uw.MPI.SUM)

        # X0 holds the particle location at the start of advection
        # This is needed because the particles may be migrated off-proc
        # during timestepping. Probably not needed - use global evaluation instead

        X0 = self._X0

        V_fn_matrix = self.mesh.vector.to_matrix(V_fn)

        # Particles that crossed an outflow wall: held where the closed restore
        # puts them for the rest of the step (so every later evaluation is
        # inside the mesh), then removed once, after the substep loop. Rows keep
        # their order through the loop (migration is suspended).
        outflow = self._outflow_values()
        parked = np.zeros(max(self.local_size, 0), dtype=bool)
        parked_label = np.full(parked.shape[0], -1, dtype=np.int64)

        # Use current velocity to estimate where the particles would have
        # landed in an implicit step. WE CANT DO THIS WITH SUB-STEPPING unless
        # We have a lot more information about the previous launch point / timestep
        # Also: how does this interact with the particle restoration function ?

        # if corrector == True and not self._X0_uninitialised:
        #     with self.access(self._particle_coordinates):
        #         v_at_Vpts = np.zeros_like(self.data)

        #         if evalf:
        #             for d in range(self.dim):
        #                 v_at_Vpts[:, d] = uw.function.evalf(
        #                     V_fn_matrix[d], self.data
        #                 ).reshape(-1)
        #         else:
        #             for d in range(self.dim):
        #                 v_at_Vpts[:, d] = uw.function.evaluate(
        #                     V_fn_matrix[d], self.data
        #                 ).reshape(-1)

        #         corrected_position = X0.data.copy() + delta_t * v_at_Vpts
        #         if restore_points_to_domain_func is not None:
        #             corrected_position = restore_points_to_domain_func(
        #                 corrected_position
        #             )

        #         updated_current_coords = 0.5 * (corrected_position + self.data.copy())

        #         # validate_coords to ensure they live within the domain (or there will be trouble)

        #         if restore_points_to_domain_func is not None:
        #             updated_current_coords = restore_points_to_domain_func(
        #                 updated_current_coords
        #             )

        #         self.data[...] = updated_current_coords[...]

        #         del updated_current_coords
        #         del v_at_Vpts

        # Suspend the deferred (solve-entry) migration for the duration of
        # the substep loop: the velocity evaluations below pass through
        # Mesh.update_lvec(), and a migrate() firing there would reorder
        # particle rows between the coordinate array and the velocity array
        # captured from it. advection() performs its own migrate() at the end.
        # Mid-time velocity for the RK2 mid-point stage: from the solver's
        # shared trace when given, else a swarm-owned one (levels recorded at
        # the end of each call). The levels, not the step cache, feed the
        # expression, so a shared trace needs no step delimiting here.
        trace = characteristics
        owns_trace = False
        if trace is None and midtime_velocity:
            trace = self._characteristics_for(V_fn)
            owns_trace = True
        v_mid_matrix = V_fn_matrix
        if trace is not None and substeps == 1:
            v_mid_matrix = trace.midtime_expr(delta_t_model)

        # The boundary facets are checked once, collectively, for the whole step
        # (the mesh does not move during it), not on every restore.
        facet_hold = contextlib.ExitStack()
        self._exact_clamp_this_step = None
        try:
            self._deferred_migration_suspended = True

            # Whether the box's clamp is exact, decided once for the step and
            # agreed over the ranks: it chooses whether the collective facet test
            # runs, so a rank that answered alone could leave the others waiting.
            # Decided, and the hold entered, inside the try, so a failure in
            # either still releases the suspended migration below.
            if self.mesh.dim == self.mesh.cdim and self._restore_against_facets:
                self._exact_clamp_this_step = self.mesh._analytic_closure_is_exact_on_every_rank()
            if self.mesh.dim == self.mesh.cdim and (
                    outflow or (self._restore_against_facets
                                and not self._exact_clamp_this_step)):
                facet_hold.enter_context(self.mesh._facet_geometry_held())

            # Wrap this whole thing in sub-stepping loop
            for step in range(0, substeps):

                X0.array[:, 0, :] = self._particle_coordinates.data[...]

                # Mid point algorithm (2nd order)

                if order == 2:
                    if self.verbose:
                        print(f"Advection (2nd): {self.local_size} - swarm points", flush=True)

                    # Use internal model-unit coordinates directly (no conversion needed)
                    v_at_Vpts = np.zeros_like(self._particle_coordinates.data[...])

                    # First evaluate the velocity at the launch points. This must
                    # be a GLOBAL evaluation: no migration happens inside the
                    # substep loop (deferred migration is suspended above, so
                    # arrays keep a stable row order), which means from substep 2
                    # onward a particle can sit outside this rank's domain — a
                    # rank-local evaluation silently extrapolates wrong values
                    # for it (SWARM-16 / BF-16).

                    v_at_Vpts[...] = _nondim_velocity(uw.function.global_evaluate(
                        V_fn_matrix, self._particle_coordinates.data
                    ))

                    mid_pt_coords = (
                        self._particle_coordinates.data[...]
                        + 0.5 * delta_t_model * v_at_Vpts / substeps
                    )

                    # This will re-position particles in periodic domains (etc)
                    mid_pt_coords = self._return_particles_to_mesh(mid_pt_coords)

                    # Now do a **Global** evaluation
                    # (since the mid-points might have moved off-proc)
                    #

                    v_at_Vpts[...] = _nondim_velocity(uw.function.global_evaluate(v_mid_matrix, mid_pt_coords))

                    new_coords = X0.array[:, 0, :] + delta_t_model * v_at_Vpts / substeps

                    new_coords = self._land(new_coords, outflow, parked, parked_label)

                    # Set the new particle positions (and automatically migrate)
                    self._particle_coordinates.data[...] = new_coords[...]

                    del new_coords
                    del v_at_Vpts

                # forward Euler (1st order)
                else:
                    coords = self._particle_coordinates.data
                    if self.verbose:
                        print(f"1. Advection (1st): {coords.shape} v {self.local_size} - swarm point shape", flush=True)

                    v_at_Vpts = np.zeros_like(coords)
                    v_at_Vpts[...] = _nondim_velocity(uw.function.global_evaluate(V_fn_matrix, coords[...]))

                    if self.verbose:
                        print(f"2. Advection (1st): {coords.shape} v {self.local_size} - swarm point shape", flush=True)

                    new_coords = coords[...] + delta_t_model * v_at_Vpts / substeps

                    if self.verbose:
                        print(f"3. Advection (1st): {coords.shape} v {self.local_size} - swarm point shape", flush=True)

                    new_coords = self._land(new_coords, outflow, parked, parked_label)

                    self._particle_coordinates.data[...] = new_coords[...]

            ## End of substepping loop
            self._deferred_migration_suspended = False
            if owns_trace:
                trace.finish_step(delta_t_model)   # the velocity used this step becomes v^{n-1}

            # Re-route particles to their owning ranks and remove any that
            # have genuinely left the domain. Use the default max_its so that
            # boundary particles whose owner is the 2nd/3rd-closest centroid
            # get reclaimed via the kdtree retry — max_its=1 here was an
            # accidental regression that deleted boundary particles (issue #175,
            # reported by @bknight1).
            if outflow:
                self._remove_the_particles_that_left(outflow, parked, parked_label)
        finally:
            # released however the step ends, so a refusal or a failure inside
            # it does not leave the swarm's deferred migration switched off
            self._deferred_migration_suspended = False
            self._exact_clamp_this_step = None
            facet_hold.close()

        self.migrate(
            delete_lost_points=True,
        )

        if self.population_control is not None:
            self.repopulate(**self.population_control)

        self._note_advection(delta_t_model, substeps, order, n_before)
        return

    @property
    def outflow_boundaries(self):
        """Names of the walls particles may leave through (#1446).

        A particle that ends a step outside the mesh, nearest a boundary facet
        of one of these walls, is removed at the end of the step and counted in
        :attr:`left_through` (cumulative) and :attr:`left_through_last_step`,
        per wall. Every other wall is closed: a particle crossing it is put back
        inside. Set it once, as a list of boundary names or ``mesh.boundaries``
        members; every advection uses it. Empty (the default) changes nothing.

        The nearest facet decides, so at a corner where an open wall meets a
        closed one a particle goes the way of the wall it is nearer. The walls
        are the mesh's current facets, so an open wall follows a deformed mesh.
        Only walls on the outside of the mesh can be named; ``All_Boundaries``
        opens every wall at once. The mesh must be simplicial (triangles or
        tetrahedra) and of the same dimension as its coordinates; others are
        refused when the walls are set. Setting it is collective.

        Nothing comes in through an outflow wall: particles only leave. Where
        the flow enters through it (all of it, or part, as on a wall with
        recirculation), no new particles arrive to fill the space, so the
        region behind that part of the wall empties of particles as the
        material there is carried inward. Inflow, which adds particles at a
        wall, is not built yet; until it is, name only walls the flow leaves
        through, or use population control to refill emptied cells.
        """
        return list(self._outflow_boundaries)

    @outflow_boundaries.setter
    def outflow_boundaries(self, names):
        names = [getattr(n, "name", n) for n in (names or [])]
        mesh = self.mesh
        exterior = [b.name for b in mesh._boundaries_that_mark_faces()
                    if not mesh._boundary_is_internal(b.name)]
        unknown = [n for n in names if n not in exterior]
        if unknown:
            raise ValueError(
                f"outflow_boundaries: {unknown} are not walls on the outside of "
                f"this mesh; the walls are {exterior}."
            )
        # refused now, not at the first advection: outflow reads which wall each
        # boundary facet belongs to, which only a simplicial mesh of full
        # dimension provides (collective, as the facet geometry is)
        if names and (mesh.dim != mesh.cdim or mesh._boundary_facet_labels() is None):
            raise NotImplementedError(
                "outflow_boundaries needs the mesh's boundary facets, which this mesh "
                "does not provide: it needs a simplicial mesh (triangles or "
                "tetrahedra) of the same dimension as its coordinates."
            )
        self._outflow_boundaries = tuple(dict.fromkeys(names))
        self.left_through = {n: 0 for n in self._outflow_boundaries}
        self.left_through_last_step = {n: 0 for n in self._outflow_boundaries}

    def _outflow_values(self):
        """``{facet bit: name}`` of the outflow walls (bit k for member k of
        ``mesh.boundaries``, as the facet labels carry them); empty if none."""
        if not self._outflow_boundaries:
            return {}
        bit = {b.name: 1 << k for k, b in enumerate(self.mesh.boundaries)}
        return {bit[n]: n for n in self._outflow_boundaries}

    def _land(self, coords, outflow, parked, parked_label):
        """End-of-substep positions: particles that crossed an outflow wall are
        parked (first crossing only) with that wall's label; every particle is
        then put back inside by the closed restore; parked particles keep the
        position they were parked at. Collective."""
        if outflow:
            mesh = self.mesh
            labels = mesh._boundary_facet_labels()
            if labels is None:
                raise NotImplementedError(
                    "outflow_boundaries needs the mesh's boundary facets, which "
                    "this mesh does not provide (not simplicial, or a surface mesh)."
                )
            pts = np.asarray(coords, dtype=float)
            candidates = np.flatnonzero(self._facet_restore_candidates(pts))
            _, found, _, outside = mesh._nearest_boundary_facets(pts[candidates])
            # the first outflow wall the nearest facet belongs to
            first = np.zeros(found.shape[0], dtype=np.int64)
            for b in outflow:
                first = np.where((first == 0) & ((labels[found] & b) != 0), b, first)
            hit = candidates[outside & (first != 0)]
            hit_label = first[outside & (first != 0)]
            newly = np.zeros(pts.shape[0], dtype=bool)
            newly[hit] = True
            newly &= ~parked
            parked_label[newly] = hit_label[~parked[hit]]
        coords = self._return_particles_to_mesh(coords)
        if outflow:
            held = parked & ~newly
            if held.any():
                coords[held] = np.asarray(self._particle_coordinates.data)[held]
            parked |= newly
        return coords

    def _remove_the_particles_that_left(self, outflow, parked, parked_label):
        """Remove this rank's parked particles, once, and count them per outflow
        wall with one reduction over the ranks. Collective."""
        import underworld3 as uw
        names = list(outflow.values())
        local = np.array([int(np.count_nonzero(parked_label[parked] == b)) for b in outflow],
                         dtype=np.int64)
        total = np.zeros_like(local)
        uw.mpi.comm.Allreduce(local, total, op=uw.MPI.SUM)
        self.left_through_last_step = {n: int(c) for n, c in zip(names, total)}
        for n, c in zip(names, total):
            self.left_through[n] = self.left_through.get(n, 0) + int(c)
        drop = np.flatnonzero(parked)
        # the flush is collective: every rank, whether or not it removes any
        self._flush_pending_petsc_sync()
        if drop.size:
            # descending, so that a point moved into a removed slot (PETSc copies
            # the last point there) is never one still to be removed
            for index in drop[::-1]:
                self.dm.removePointAtIndex(int(index))
            self._invalidate_canonical_data()

    #: Swarm advection restores particles against the mesh's real boundary facets
    #: as well as its analytic closure (#1446). The nodal-point swarm keeps the
    #: mesh's restore alone, as the semi-Lagrangian trace-back does.
    _restore_against_facets = True

    def _facet_restore_candidates(self, pts, within_reach=False):
        """Points that may lie outside the mesh's boundary facets, found without
        the facet restore's per-point loop: on the outer side of the plane of one
        of the nearest facets (by centroid). With ``within_reach``, also within
        reach of a centroid (``_FACET_REACH`` extents), which is where a point left by an
        analytic closure can be, or outside its nearest facet's plane. None
        where the mesh has no facets. Collective (the facet geometry is)."""
        fpts, normals = self.mesh._boundary_facet_geometry()
        if fpts is None:
            return None
        # the facet arrays are replaced whenever the boundary moves, so their
        # identity keys the centroid tree
        cached = getattr(self, "_facet_centroid_tree", None)
        if cached is None or cached[0] is not fpts:
            cached = self._facet_centroid_tree = (fpts,) + _facet_search_structures(fpts, normals)
        _, centroids, extent, tree, grid = cached
        near = np.zeros(pts.shape[0], dtype=bool)
        rows = np.arange(pts.shape[0])
        if pts.shape[0]:
            # a point in a grid cell that lies wholly inside the mesh, beyond
            # reach of every facet, is no candidate: one array lookup sets most
            # interior points aside before any tree query
            rows = rows[~grid.holds_interior(pts)]
        if within_reach and rows.size:
            # One query with k = 1 for the rest, and the wider query below only
            # for the points it keeps: those in the
            # boundary layer (within reach of a centroid, where an
            # analytic closure leaves a point it did not restore) and those on
            # the outer side of their nearest facet's plane, wherever they are
            # (a closure that no longer matches the walls, after a mover has
            # moved one, can leave a point farther out).
            sub = np.ascontiguousarray(pts[rows])
            d1, i1 = tree.query(sub, k=1, sqr_dists=False)
            d1 = np.asarray(d1, dtype=float).reshape(-1)
            i1 = np.asarray(i1).reshape(-1)
            side1 = np.einsum("pd,pd->p", sub - centroids[i1], normals[i1])
            rows = rows[(d1 <= _FACET_REACH * extent) | (side1 > -1.0e-6 * extent)]
        if rows.size:
            # the nearest facet is among the 2 dim nearest centroids; a point
            # outside it is on the outer side of its plane (a round-off margin
            # keeps a point on the plane)
            sub = np.ascontiguousarray(pts[rows])
            k = min(2 * self.mesh.cdim, centroids.shape[0])
            _, idx = tree.query(sub, k=k, sqr_dists=False)
            idx = np.asarray(idx).reshape(rows.size, -1)
            side = np.einsum("pkd,pkd->pk", sub[:, None, :] - centroids[idx], normals[idx])
            near[rows] = side.max(axis=1) > -1.0e-6 * extent
        return near

    def _return_particles_to_mesh(self, coords):
        """Put particles that left the mesh back inside it.

        First the mesh's own ``return_coords_to_bounds`` (the analytic closure,
        or the facet restore once the mesh has deformed). On a curved mesh the
        closure tests the radius, while the mesh's outer wall is made of
        straight edges (flat faces) between nodes on the circle (sphere): a
        particle between an edge and the arc has r < R, is not restored, and
        the final migrate deletes it without a word (measured: 12 of 13940
        particles in 100 steps of convection in a closed annulus). So anything
        still outside the real boundary facets is then restored onto them. A
        point on a facet, where the box's face clamp puts it, is inside by the
        facet restore's side test and is left where it is; but it is tested,
        since the candidate test keeps a point on a plane (round-off margin).
        An undeformed box skips the test altogether (its clamp is exact: see
        ``Mesh._analytic_closure_is_exact``).

        The analytic closure has already returned everything beyond the curved
        wall, so a particle still outside the mesh lies in the thin gap beside a
        facet: on the outer side of that facet's plane. One kd-tree query finds
        each particle's nearest facets (by centroid), and only a particle on or
        beyond one of their planes goes through the facet restore.

        Collective whenever the facet restore runs: every rank calls it.
        """
        mesh = self.mesh
        fn = mesh.return_coords_to_bounds
        if fn is not None:
            coords = fn(coords)
        facet_restore = mesh._facet_return_coords_to_bounds
        # a surface mesh (dimension below its coordinate dimension) has no
        # facets in this sense: its own closure, if any, is the whole restore
        # nor needs one where the closure is exact (an undeformed box)
        if not self._restore_against_facets or fn == facet_restore or mesh.dim != mesh.cdim:
            return coords
        # (agreed over the ranks: decided once per advection step, or here)
        exact = getattr(self, "_exact_clamp_this_step", None)
        if exact is None:
            exact = mesh._analytic_closure_is_exact_on_every_rank()
        if exact:
            return coords
        pts = np.asarray(coords, dtype=float)
        near = self._facet_restore_candidates(pts, within_reach=True)
        if near is None:
            return coords
        restored = facet_restore(np.ascontiguousarray(pts[near]))
        if near.any():
            coords = np.array(pts, copy=True)
            coords[near] = restored
        return coords

    def _characteristics_for(self, V_fn):
        """The swarm-owned :class:`CharacteristicTrace` for ``V_fn`` (rebuilt
        when the velocity expression changes)."""
        from underworld3.systems.ddt import CharacteristicTrace, _matrix_of

        tr = getattr(self, "_characteristics", None)
        if tr is None or not (tr.V_fn is V_fn or sympy.Matrix(_matrix_of(tr.V_fn)) == sympy.Matrix(_matrix_of(V_fn))):
            tr = CharacteristicTrace(self.mesh, V_fn, midtime_velocity=True)
            self._characteristics = tr
        return tr

    def _adjoint_support(self, n_before, n_after):
        """Whether this advection admits a discrete adjoint.

        The Runge-Kutta step in position is an explicit ODE step and is
        differentiable; migration is a permutation. What is not is a change
        in the NUMBER of particles — a particle removed on leaving the domain
        changes the dimension of the state, and there is no linear map to
        transpose. So the rule is one line: the step is adjointable exactly
        when the particle set is fixed across it. That is checkable, and this
        checks it.
        """
        if n_after != n_before:
            return (False,
                    f"the particle set changed: {n_before} -> {n_after} "
                    f"({n_before - n_after:+d} removed on leaving the domain, "
                    f"or repopulated); the state changed dimension")
        return (True,
                "explicit Runge-Kutta step in position on a fixed particle set; "
                "migration is a permutation")

    def _note_advection(self, dt, substeps, order, n_before):
        """Tell the model's open step that this swarm moved.

        Recorded with the particle count before and after, because that count
        is the adjoint verdict — and because a swarm that quietly lost forty
        particles to the boundary is the kind of thing a run should say.
        A no-op outside a ``model.step`` block.
        """
        try:
            n_after = uw.mpi.comm.allreduce(max(self.local_size, 0), op=uw.MPI.SUM)
            supported, why = self._adjoint_support(n_before, n_after)
            uw.get_default_model()._record_step_event(
                "swarm_advect", f"{type(self).__name__}#{self.instance_number}",
                part=f"{type(self).__name__}#{self.instance_number}",
                dt=float(dt), substeps=int(substeps), order=int(order),
                n_before=int(n_before), n_after=int(n_after),
                adjoint={"supported": bool(supported), "reason": why},
            )
        except Exception:
            # Charter S4 — sanctioned: the same rule as the history shift in
            # systems/ddt.py. Noting that a swarm advected is a RECORD of work
            # already done; failing to write it (no open model.step, no default
            # model) must not undo the advection itself.
            pass

    @timing.routine_timer_decorator
    @uw.collective_operation
    def estimate_dt(self, V_fn):
        """
        Calculates an appropriate advective timestep for the given
        mesh and velocity configuration.

        Collective: every rank calls it, together, because the time step is
        reduced over the ranks.
        """
        # we'll want to do this on an element by element basis
        # for more general mesh

        # first let's extract a max global velocity magnitude
        import math
        import numpy as np

        vel = uw.function.evaluate(V_fn, self._particle_coordinates.data, evalf=True)

        # If vel is unit-aware (UnitAwareArray), nondimensionalise it to get
        # consistent nondimensional values that match mesh._cell_radii
        # Note: .magnitude returns physical units, which would be wrong here
        if hasattr(vel, "units") and vel.units is not None:
            vel = uw.non_dimensionalise(vel)
        elif hasattr(vel, "magnitude"):
            # Plain UWQuantity without units context - use magnitude
            vel = vel.magnitude

        # Ensure vel is a plain numpy array in flat (n_particles, dim) form.
        # evaluate() returns matrix-shaped (n, 1, dim) arrays; indexing that
        # shape as vel[:, 1] hit the size-1 axis and the swallowed IndexError
        # made estimate_dt() return None for every non-trivial velocity —
        # silently disabling advection's step_limit substepping (BF-16).
        vel = np.asarray(vel)
        if vel.ndim == 3:
            # Guard against empty ranks: an array of size 0 cannot be
            # reshaped with a `-1` axis (NumPy cannot infer the implied
            # dimension from zero elements) — e.g. (0, 1, dim) -> (0, -1)
            # raises ValueError. A zero-particle rank legitimately has no
            # velocities and contributes 0 to the global max below.
            if vel.size == 0:
                vel = np.zeros((0, vel.shape[2]) if vel.ndim >= 3 else (0,))
            else:
                vel = vel.reshape(vel.shape[0], -1)

        try:
            magvel_squared = vel[:, 0] ** 2 + vel[:, 1] ** 2
            if self.mesh.dim == 3:
                magvel_squared += vel[:, 2] ** 2

            max_magvel = math.sqrt(magvel_squared.max())

        except (ValueError, IndexError):
            # Sanctioned: a rank holding zero particles has an empty vel
            # array (its .max() raises); it contributes zero to the
            # global maximum below.
            max_magvel = 0.0

        from mpi4py import MPI

        max_magvel_glob = comm.allreduce(max_magvel, op=MPI.MAX)

        min_dx = self.mesh.get_min_radius()

        # The assumption should be that we cross one or two elements (2-4 radii), not more,
        # in a single step (order 2, means one element per half-step or something
        # that we can broadly interpret that way)

        if max_magvel_glob != 0.0:
            return min_dx / max_magvel_glob
        else:
            return None


class NodalPointSwarm(Swarm):
    r"""BASIC_Swarm with particles located at the coordinate points of a meshVariable

    .. deprecated:: 2026-07
        ``NodalPointSwarm`` is deprecated and will be removed in the next
        release cycle. The semi-Lagrangian history managers in
        ``uw.systems.ddt`` no longer use it and there are no remaining
        internal callers.

    The swarmVariable `X0` is defined so that the particles can "snap back" to their original locations
    after they have been moved.

    The purpose of this Swarm is to manage sample points for advection schemes based on upstream sampling
    (method of characteristics etc)"""

    # the semi-Lagrangian sweep keeps the mesh's own restore, as the trace-back does
    _restore_against_facets = False

    def __init__(
        self,
        trackedVariable: uw.discretisation.MeshVariable,
        verbose=False,
    ):
        import warnings

        warnings.warn(
            "NodalPointSwarm is deprecated and will be removed in the next "
            "release cycle. Use the semi-Lagrangian history managers in "
            "uw.systems.ddt, or a plain Swarm populated at the variable's "
            "coordinates.",
            DeprecationWarning,
            stacklevel=2,
        )

        self.trackedVariable = trackedVariable
        self.swarmVariable = None

        mesh = trackedVariable.mesh

        # Keyword-explicit: Swarm.__init__ takes recycle_rate as its second
        # positional parameter, so a positional `verbose` here used to land
        # in recycle_rate and be silently discarded (SWARM-11).
        super().__init__(mesh, verbose=verbose, clip_to_mesh=False)

        nswarm = self

        meshVar_name = trackedVariable.clean_name
        meshVar_symbol = trackedVariable.symbol

        ks = str(self.instance_number)
        name = f"{meshVar_name}_star"
        symbol = rf"{{ {meshVar_symbol} }}^{{ <*> }}"

        self.swarmVariable = uw.swarm.SwarmVariable(
            name,
            nswarm,
            vtype=trackedVariable.vtype,
            _proxy=False,
            varsymbol=symbol,
        )

        # The launch point location
        name = f"ns_X0_{ks}"
        symbol = r"X0^{*^{{[" + ks + "]}}}"
        nX0 = uw.swarm.SwarmVariable(name, nswarm, nswarm.dim, _proxy=False)

        # The launch point index
        name = f"ns_I_{ks}"
        symbol = r"I^{*^{{[" + ks + "]}}}"
        nI0 = uw.swarm.SwarmVariable(name, nswarm, 1, dtype=int, _proxy=False)

        # The launch point processor rank
        name = f"ns_R0_{ks}"
        symbol = r"R0^{*^{{[" + ks + "]}}}"
        nR0 = uw.swarm.SwarmVariable(name, nswarm, 1, dtype=int, _proxy=False)

        nswarm.dm.finalizeFieldRegister()
        # PETSc < 3.24 has an off-by-one bug in addNPoints when swarm size is initially zero
        # It allocates N-1 instead of N, so we add +1 to compensate
        # PETSc 3.24+ fixed this bug, so we use the exact count
        from petsc4py import PETSc
        npts_to_add = trackedVariable.coords.shape[0]
        if PETSc.Sys.getVersion() < (3, 24, 0):
            npts_to_add = npts_to_add + 1
        nswarm.dm.addNPoints(npts_to_add)

        coords = nswarm.dm.getField("DMSwarmPIC_coor").reshape((-1, nswarm.dim))
        ranks = nswarm.dm.getField("DMSwarm_rank").reshape((-1, 1))
        coords[...] = trackedVariable.coords[...]
        ranks[...] = uw.mpi.rank

        cellid = self.mesh.get_closest_cells(
            coords,
        )

        # Move slightly within the chosen cell to avoid edge effects
        centroid_coords = self.mesh._centroids[cellid]

        shift = 0.001
        coords[:, :] = (1.0 - shift) * coords[:, :] + shift * centroid_coords[:, :]

        nswarm.dm.restoreField("DMSwarmPIC_coor")
        nswarm.dm.restoreField("DMSwarm_rank")

        nswarm.dm.migrate(remove_sent_points=True)

        nX0.data[:, :] = coords
        nI0.data[:, 0] = range(0, coords.shape[0])

        self._nswarm = nswarm
        self._nX0 = nX0
        self._nI0 = nI0
        self._nR0 = nR0

        return

    @timing.routine_timer_decorator
    @uw.collective_operation
    def advection(
        self,
        V_fn,
        delta_t,
        order=2,
        corrector=False,
        restore_points_to_domain_func=None,
        evalf=False,
        step_limit=True,
    ):
        """Advect the nodal-point swarm one timestep (semi-Lagrangian sweep).

        Collective: every rank calls it, together, including ranks holding no
        points.

        Records each particle's launch point (its home mesh node) and
        origin rank, then delegates to :meth:`Swarm.advection`. The
        recorded launch data is what lets semi-Lagrangian schemes return
        sampled values to the node the particle departed from after the
        (possibly off-rank) trajectory.

        Parameters are those of :meth:`Swarm.advection`, with one
        difference: ``step_limit`` defaults to ``True`` — trajectories
        are substepped to at most ~one element crossing per substep
        (see :meth:`Swarm.estimate_dt`), which keeps the node-return
        bookkeeping robust for large ``delta_t``.
        """
        self._X0.data[...] = self._nX0.data[...]

        self._nR0.data[...] = uw.mpi.rank

        super().advection(
            V_fn,
            delta_t,
            order,
            corrector,
            restore_points_to_domain_func,
            evalf,
            step_limit,
        )

        return


## New - Basic Swarm (no PIC skillz)
## What is missing:
##  - no celldm
##  - PIC layouts of particles are not directly available / must be done by hand
##  - No automatic migration - must compute ranks for the particle swarms
##  - No automatic definition of coordinate fields (need to add by hand)


# Materials live in their own module (this one is long enough) but belong to
# the swarm namespace: a MaterialSwarm IS a Swarm. Imported at the end so the
# submodule can import Swarm and IndexSwarmVariable from here.
from underworld3.swarm_materials import MaterialSwarm  # noqa: E402,F401


def _ids_of(meshvars):
    """``id``s of the mesh variables, wrapper and base alike."""
    ids = set()
    for mv in meshvars:
        ids.add(id(mv))
        base = getattr(mv, "_base_var", None)
        if base is not None:
            ids.add(id(base))
    return ids


def _proxy_ids(var):
    """``id``s of the mesh variables standing for ``var``'s proxy."""
    meshvars = list(getattr(var, "_meshLevelSetVars", None) or [])
    if getattr(var, "_meshVar", None) is not None:
        meshvars.append(var._meshVar)
    return _ids_of(meshvars)


def _refuse_proxies_never_refreshed(meshvars):
    """Refuse, on every rank together, reading a swarm proxy that can never be
    refreshed and is behind its particles (#1398).

    A swarm variable holds its swarm by weak reference, and the swarm holds
    its variables the same way. Once either has been collected while the
    proxy was behind (never projected, or the particles changed since), its
    numbers never match the particles again. Each rank says, per proxy read,
    whether its swarm or variable is gone there and whether it is behind
    there; a proxy that is gone on any rank and behind on any rank is refused.
    Where only the variable is gone, the proxy is behind once the live
    swarm's population generation has moved on since the fit (a migration
    bumps it, whether or not a particle moved: refused on the safe side), or
    while a coordinate write waits for its migration.
    The decision is agreed before any refresh: a refresh is collective, and a
    rank whose swarm is gone takes no part in it.

    Collective whenever ``meshvars`` holds a swarm proxy. Every caller runs on
    every rank with the same ``meshvars`` (an evaluate or a gradient that
    reads a proxy, a solve), so every rank agrees, in the same order.
    """
    proxies = [mv for mv in meshvars if hasattr(mv, "_proxy_owner_ref")]
    if not proxies:
        return
    state = {}
    for mv in proxies:
        swarm_ref = getattr(mv, "_proxy_swarm_ref", None)
        owner_ref = mv._proxy_owner_ref
        swarm = swarm_ref() if swarm_ref is not None else None
        variable_gone = owner_ref() is None
        gone = (swarm_ref is not None and swarm is None) or variable_gone
        behind = bool(getattr(mv, "_proxy_stale_mirror", False))
        if variable_gone and swarm is not None:
            # nothing marks it behind once its variable is gone; the live
            # swarm's population moving on since the fit does, and so does a
            # coordinate write still waiting for its migration (swarm.coords =,
            # a plain write, a write inside migration_disabled()), which has
            # not moved the population on yet
            fitted = getattr(mv, "_proxy_fitted_generation", None)
            behind = (behind or fitted is None
                      or swarm._population_generation > fitted
                      or bool(getattr(swarm, "_needs_migration", False)))
        name = getattr(mv, "clean_name", getattr(mv, "name", "?"))
        was_gone, was_behind = state.get(name, (False, False))
        state[name] = (was_gone or gone, was_behind or behind)
    if uw.mpi.size > 1:
        agreed = {}
        for rank_state in uw.mpi.comm.allgather(state):
            for name, (gone, behind) in rank_state.items():
                was_gone, was_behind = agreed.get(name, (False, False))
                agreed[name] = (was_gone or gone, was_behind or behind)
        state = agreed
    refused = sorted(name for name, (gone, behind) in state.items() if gone and behind)
    if refused:
        raise RuntimeError(
            f"reading the proxy {', '.join(refused)} of a swarm variable that, or whose "
            "swarm, has been garbage collected while the proxy was not up to date: it "
            "can never be refreshed, and its values do not match the particles. "
            "Variables cannot outlive their parent swarm: keep the swarm and the "
            "variable while an expression that reads it is used.")


def _meshvars_read_by(exprs):
    """The mesh variables the expressions read, found as ``extract_meshes``
    finds their meshes: by the applied functions' variable references."""
    import sympy
    from underworld3.function.expressions import UWexpression
    found = []
    for fn in exprs:
        if isinstance(fn, UWexpression):
            fn = fn.sym
        if not hasattr(fn, "atoms"):
            continue
        for atom in fn.atoms(sympy.Function):
            ref = getattr(type(atom), "meshvar", None)
            var = ref() if callable(ref) else ref
            if var is not None and all(var is not v for v in found):
                found.append(var)
    return found


def _sync_swarms_holding(mesh, meshvars):
    """Refresh, agreed over the ranks, every swarm on ``mesh`` whose proxy is
    one of ``meshvars``, and every surface variable whose proxy is; nothing
    when none is.

    For a reader of mesh-variable numbers that does not pass through
    ``Mesh.update_lvec``. Collective when it acts: the caller runs on every
    rank (an evaluate, a gradient), and ``meshvars`` is the same on each, so
    every rank finds the same swarms, in the same order.
    """
    if mesh is None:
        return
    _refuse_proxies_never_refreshed(meshvars)       # agreed, before any refresh (#1398)
    wanted = _ids_of(meshvars)
    for swarm in sorted(getattr(mesh, "_registered_swarms", ()),
                        key=lambda s: s._instance_number):
        if any(_proxy_ids(var) & wanted for var in list(swarm._vars.values())):
            swarm._sync_before_assembly()
    # surface variables' proxies, by the same rule
    from underworld3.meshing.surfaces import _refresh_surface_proxies
    _refresh_surface_proxies(mesh, wanted)


def _sync_swarms_read_by(expr):
    """:func:`_sync_swarms_holding` for the mesh variables ``expr`` reads."""
    import sympy
    from underworld3.function.expressions import mesh_vars_in_expression
    mesh, varfns, derivfns = mesh_vars_in_expression(sympy.sympify(expr))
    if mesh is None:
        return
    meshvars = [fn.meshvar() for fn in varfns] + list(derivfns)
    _sync_swarms_holding(mesh, meshvars)
