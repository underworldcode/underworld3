"""Rotated strong free-slip for the Stokes saddle (the implementation behind
``solver.add_rotated_freeslip_bc``): build a per-node rotation Q from boundary
normals, then drive ONE manual Newton/Picard loop that rotates the residual and
tangent every iteration (Ĵ=Q J Qᵀ, F̂=Q F), imposes v_n = ũ_n strongly on the
rotated normal rows (ũ_n = 0 is pure free-slip; a datum enters cold starts via the
first increment's affine lift, feasible iterates thereafter), rotates back u=Qᵀû,
removes the rigid-rotation gauge, and exposes σ_nn as the constraint reaction.
A linear model is simply the loop converging after its first increment — there is
no separate linear path and no up-front nonlinearity probe.

Each increment is solved by a self-contained fieldsplit-Schur KSP by default: the
velocity block is geometric FMG on the custom prolongation whenever this solver has a
hierarchy — registered by ``set_custom_fmg``, owned by an ``adapt()`` child mesh, or,
for a Stokes solve, the mesh's own refinement levels (``_rotated_mesh_levels_wanted``)
— which is the PREFERRED route, else GAMG; the option bundle for both is the shared one
in ``underworld3.utilities.multigrid_options``, so the rotated velocity block is
configured identically to the native and standard custom-P routes.
The Schur complement is preconditioned by the native 1/mu pressure mass (plus the
constraint's own pressure term, when it has one: the Pmat p-p block, exactly the
standard path's ``schur_precondition=a11``), with a
constant-pressure nullspace on the inner Schur solve for enclosed domains; direct
MUMPS LU is opt-in via ``solver._rotated_use_lu``.
σ_nn / dynamic topography reuse the shared Consistent-Boundary-Flux de-smear in
``underworld3.utilities.boundary_flux``.
"""
import numpy as np
import sympy
from petsc4py import PETSc

# Rank-safe printing only (mpi.pprint). Safe at module top: underworld3.mpi is a
# leaf module loaded before underworld3.utilities in the package __init__.
from underworld3 import mpi

# Shared Consistent-Boundary-Flux machinery (the σ_nn recovery is a rotated-frame reading
# of the same primitive): the consolidated-label boundary stratum, the lumped/consistent
# boundary-mass de-smear, and the scalar-field hand-off all live in `boundary_flux`.
from underworld3.utilities.boundary_flux import (
    _boundary_stratum_is, _desmear, write_boundary_scalar_field)

# The outward-orientation rule for a boundary facet is shared with the two sibling
# accumulators (Mesh._assemble_boundary_normal, boundary_flux._node_normals) so the
# three cannot drift apart again — they did, and #564 was the bill.
from underworld3.utilities.facet_normals import facet_measure_and_normal

# The multigrid option bundles are owned in ONE place and shared with the native
# and standard custom-P routes, so the rotated velocity block cannot be
# configured differently from the others (#468).
from underworld3.utilities import multigrid_options

# Monotonic counter so each rotated solve gets a UNIQUE PETSc options prefix. With a
# fixed prefix, sequential rotated solves (e.g. two solvers in one script, or one
# solver in a time-stepping loop) share and re-set the same global-options keys; the
# per-solve prefix plus the delValue cleanup below keeps each solve's options local
# and stops the global database growing / emitting "unused option" warnings.
_ROT_SOLVE_COUNT = 0


def _warn_if_ksp_diverged(ksp, kind):
    """Emit a rank-0 warning if a KSP finished on a KSP_DIVERGED_* reason
    (negative converged-reason). ``ksp.solve`` never raises on divergence, so
    without this the linear rotated-freeslip solvers here would return a
    partial answer to the caller silently — which is exactly what let the 3D
    rotation-nullspace bug (#306) go unnoticed until it produced clearly-wrong
    physics in a downstream test."""
    reason = int(ksp.getConvergedReason())
    # Convention: > 0 == converged, < 0 == diverged, 0 == KSP_CONVERGED_ITERATING
    # (should not happen after ksp.solve() returns; warn if it does). Matches
    # petsc_generic_snes_solvers.pyx:2979.
    if reason > 0:
        return
    its = int(ksp.getIterationNumber())
    try:
        rnorm = float(ksp.getResidualNorm())
    except Exception:
        rnorm = float("nan")
    mpi.pprint(f"[rotated_bc] WARNING: {kind} KSP did NOT converge "
               f"(reason={reason}, iterations={its}, |r|={rnorm:.3e}); "
               f"proceeding with the last iterate.")


def _hard_linear_failure(ksp):
    """True when an outer rotated linear solve failed hard: a preconditioner
    that failed, a breakdown, a NaN, a residual that grew. The iteration cap
    (-3, petsc4py's DIVERGED_MAX_IT) is not one: it leaves an increment the line
    search can still use. The reason is a global quantity of the KSP."""
    reason = int(ksp.getConvergedReason())
    return reason < 0 and reason != -3


# --------------------------------------------------------------------------- #
#  Rotation construction
# --------------------------------------------------------------------------- #

# PETSc section field ids of the Stokes saddle unknowns (fixed by the solver's
# DM field registration order: velocity first, pressure second).
_VELOCITY_FIELD = 0

#: Boundary spec name for the tangency constraint of a sheet on a manifold:
#: ``(SHEET_TANGENCY, normal)`` in ``solver._rotated_freeslip_bcs`` constrains
#: ``u . n = 0`` at EVERY velocity node, with the analytic surface normal, so a
#: velocity carried in the embedding space stays in the tangent plane.
SHEET_TANGENCY = "__sheet_tangency__"
_PRESSURE_FIELD = 1

# A rigid rotation counts as an EXACT null mode of the constrained problem when
# its relative violation of the rotated v_n = 0 rows, and of the operator, is
# below this.
_ROTATION_MODE_TOL = 1e-8
# Largest condition number of (I - Mᵀ Z), taken against the identity's scale as
# max(1, σ_max) / σ_min, that the rotation-gauge correction accepts (#1338). The
# correction's error is at most this factor times the loop's own target (the
# correction solves are held to it), so 1e2 costs at most two digits of the solve's
# tolerance. Above it the gauge is removed along the modes instead, with a warning.
# Measured on the shell at cell 0.3: 1.03.
_GAUGE_CORRECTION_MAX_CONDITION = 1.0e2


def _boundary_spec(spec):
    """Normalize one entry of a rotated-free-slip boundary list to ``(name, normal)``:
    a bare boundary name means the geometric facet normal (``normal=None``); a
    ``(name, normal)`` pair carries an analytic/constant normal override (see
    ``_boundary_velocity_nodes`` for the normal conventions)."""
    return spec if isinstance(spec, tuple) else (spec, None)


def _point_coord(dm, dim, cvec, csec, v0, v1, q):
    """Coordinate of a DMPlex point (vertex → its coord; higher point → mean of
    its closure vertices)."""
    if v0 <= q < v1:
        return cvec[csec.getOffset(q) // dim]
    clo = dm.getTransitiveClosure(q)[0]
    verts = [int(c) for c in clo if v0 <= c < v1]
    return np.mean([cvec[csec.getOffset(v) // dim] for v in verts], axis=0)


# The datum's net flux through a boundary declared enclosed, relative to its
# scale: F = ∫ g ds and S = ∫ |g| ds over the walls that carry a datum, by facet
# quadrature at the mesh's qdegree (#1296). Measured (annuli and a box,
# h 0.2 and 0.1): a flux-free datum on walls whose nodes slid along the circle
# gives F/S = 5e-4 at h 0.2, falling as h^2 (discretisation); walls whose shape
# moved give a real flux, 7e-3 to 5e-2; a datum with a net flux into a closed
# box gives 1. Above _NET_FLUX_REFUSE the datum is refused, 40x above the
# coarse discretisation level and 50x below the box; from _NET_FLUX_WARN up it
# is warned about, since real and discretisation fluxes can mix at coarse h.
_NET_FLUX_REFUSE = 2.0e-2
_NET_FLUX_WARN = 1.0e-3

# The loop's absolute floor when the user sets no snes_atol (#1423): c·S, with S
# the residual of the problem at rest (zero velocity and pressure, the wall datum
# in place, the stress history in the fields) and c = min(this, rtol), so a
# tolerance tighter than the constant is honoured. A fixed floor of 1e-11 made a
# linear problem's answer depend on its load: below a load of about 1e-7 the floor
# alone decided, and from 1e-10 the zero guess was accepted as converged.
# Measured, the smallest ||F̂||/S a converged solve reaches: 1e-15 to 1e-13 at
# viscosity contrasts up to 1e4, 2e-12 to 2e-11 at 1e6, 8e-11 at 1e8 (annuli, a
# shell, a large hydrostatic pressure, a datum, a viscoelastic fault near steady
# state); 1e-9 is ten times the worst. At load 1, S was 1e-2 to 1e-1 on those
# meshes, so the floor is looser than the old one there, never tighter. Round-off
# grows with the contrast and the refinement: contrasts of 1e8 to 1e10 may need a
# user snes_atol.
_ROTATED_FLOOR_RELATIVE = 1.0e-9


def _datum_net_flux(solver, datum_specs):
    """``(F, S)`` for the datums in ``datum_specs`` ({boundary: g}); collective."""
    import underworld3 as uw

    F = S = 0.0
    from underworld3.function.expressions import unwrap_expression

    for boundary, g in (datum_specs or {}).items():
        # F and S on one footing: the datum unwrapped once to its non-dimensional
        # form, then integrated as it is and as its modulus. A dimensional datum
        # integrated as given and under Abs came back at two scales (a review).
        g = sympy.sympify(unwrap_expression(g, mode="nondimensional"))
        F += float(uw.maths.BdIntegral(solver.mesh, g, boundary).evaluate())
        S += float(uw.maths.BdIntegral(solver.mesh, sympy.Abs(g), boundary).evaluate())
    return F, S


def _refuse_a_field_normal(normal, boundary):
    """Refuse a ``normal=`` that holds a field. It takes an expression of the
    mesh coordinates, evaluated at each wall node; a mesh variable's ``.sym`` is a
    function of the coordinates, passes the check for stray symbols, and failed
    inside ``lambdify`` with a SyntaxError (#1263). The expression is the
    same on every rank, so every rank refuses alike."""
    if not isinstance(normal, sympy.MatrixBase):
        return
    from sympy.core.function import AppliedUndef
    from underworld3.function.expressions import unwrap
    fields = set()
    for c in normal:
        expr = sympy.sympify(unwrap(c, keep_constants=False, return_self=False))
        fields |= {str(f.func) for f in expr.atoms(AppliedUndef)}
    if fields:
        raise ValueError(
            f"add_rotated_freeslip_bc: normal= for boundary '{boundary}' holds the "
            f"field(s) {sorted(fields)}. normal= takes an expression of the mesh "
            f"coordinates (mesh.X), such as X / |X| on a spherical wall, or a "
            f"constant; it is evaluated at each wall node, and a field is not. "
            f"Leave normal=None for the geometric normal of the mesh's own wall.")


def _normal_source(solver, normal, boundary):
    """``(sym_fn, const_normal)`` for an analytic / constant normal spec: a
    lambdified numpy callable of ``mesh.X`` for a sympy normal (unwrapped first,
    so a curvilinear ``unit_e_0`` reduces to mesh coordinates), or the constant
    vector; ``(None, None)`` for the geometric facet normal."""
    cdim = solver.mesh.cdim
    if normal is None:
        return None, None
    if isinstance(normal, sympy.Matrix):
        _refuse_a_field_normal(normal, boundary)
        from underworld3.function.expressions import unwrap
        comps = [sympy.sympify(unwrap(normal[0, k], keep_constants=False,
                                      return_self=False))
                 for k in range(cdim)]
        # unwrap returns raw coordinate BaseScalars, and SymPy's global cache can
        # hand back a structurally equal expression built on an EARLIER mesh's
        # scalars (same name, same hash, not equal to this mesh's UWCoordinates).
        # Re-tag by name onto this solver's mesh before the stray check, as
        # fault_contact does (#501). A second FreeSurface in a units model after
        # reset_default_model was refused here.
        by_name = {str(xk): xk for xk in solver.mesh.X}
        retag = {sym: by_name[str(sym)] for c in comps for sym in c.free_symbols
                 if str(sym) in by_name and sym is not by_name[str(sym)]}
        if retag:
            comps = [c.subs(retag) for c in comps]
        stray = set().union(*[c.free_symbols for c in comps]) \
            - set(solver.mesh.X)
        if stray:
            raise ValueError(
                f"analytic normal for boundary '{boundary}' contains "
                f"symbols {sorted(map(str, stray))} that are not mesh "
                "coordinates — express it in mesh.X (e.g. radial X/|X|).")
        return sympy.lambdify(list(solver.mesh.X), comps, "numpy"), None
    return None, np.asarray(normal, dtype=float).ravel()


def _manifold_velocity_nodes(solver, normal):
    """Every DMPlex point carrying velocity DOFs, each with the analytic unit
    normal of the surface at its coordinate — the sheet-tangency constraint of
    a velocity carried in the embedding space of a manifold mesh. The normal is
    a function of the node coordinate, so every rank computes the same value
    and nothing is reduced."""
    if normal is None:
        raise ValueError(
            "the sheet-tangency constraint needs the analytic surface normal "
            "(e.g. mesh.CoordinateSystem.unit_e_0 on a sphere); a manifold has "
            "no facet normal to fall back on.")
    dm = solver.dm
    cdim = solver.mesh.cdim
    csec = dm.getCoordinateSection()
    cvec = np.asarray(dm.getCoordinatesLocal().array).reshape(-1, cdim)
    v0, v1 = dm.getDepthStratum(0)
    lsec = dm.getLocalSection()
    sym_fn, const_normal = _normal_source(solver, normal, SHEET_TANGENCY)
    pStart, pEnd = lsec.getChart()
    nodes = []
    for q in range(pStart, pEnd):
        if lsec.getFieldDof(q, _VELOCITY_FIELD) <= 0:
            continue
        x = (_point_coord(dm, cdim, cvec, csec, v0, v1, q)
             if sym_fn is not None else None)
        nodes.append((q, _unit_normal(sym_fn, const_normal, x)))
    return nodes


def _unit_normal(sym_fn, const_normal, x):
    """The analytic normal ``sym_fn`` at ``x``, or the constant one, to unit length
    (``sym_fn, const_normal`` from :func:`_normal_source`)."""
    ne = (np.asarray(sym_fn(*x), dtype=float).ravel() if sym_fn is not None
          else np.array(const_normal, dtype=float).ravel())
    return ne / (np.linalg.norm(ne) + 1e-30)


def _boundary_velocity_nodes(solver, boundary, normal=None):
    """DMPlex points carrying velocity DOFs on `boundary`, each with the unit normal
    the wall's constraint is imposed along: the facet-weighted geometric normal
    (the derivation is in :func:`_wall_nodes_and_normals`). Dimension-general.

    On a free-slip wall a given ``normal`` (a sympy ``1×dim`` Matrix or a constant
    vector) does not change the direction of the constraint (#1168). It sets only
    the normal's SENSE: where
    the given normal points against the domain-outward facet normal (``X/|X|`` on an
    inner arc), the facet normal is reversed, so a wall-normal datum ``u·n̂ = g`` and
    the traction read from the reaction keep the orientation the caller chose. The
    given normal itself is used for the declared rigid-rotation modes, which are
    tested against it (:func:`_constraint_and_given_normals`). A wall carrying a
    prescribed wall-normal datum is constrained along its given normal, the datum's
    direction.

    Why not constrain along the given normal: on a faceted curved wall the given
    normal differs from the facet-weighted one at each node, so the continuity row
    tested with a constant pressure holds a weighted sum of the wall slip fixed, a
    constraint the continuous problem does not have. A manufactured solution on an
    elliptical annulus kept a 63 to 67 % velocity error under refinement, and on an
    annulus whose wall nodes had slid along the circles 32 to 34 % (#1168); on the
    direct-LU route the pressure pin then replaced a real equation. Constraining
    along the facet-weighted normal keeps the constant pressure a null vector.

    Returns ``[(point, n̂), ...]``. COLLECTIVE.
    """
    return _constraint_and_given_normals(solver, boundary, normal)[0]


def _constraint_and_given_normals(solver, boundary, normal=None):
    """``(nodes, given)`` for `boundary`: ``nodes`` as :func:`_boundary_velocity_nodes`
    returns them, and ``given`` mapping each of those points to the given ``normal``
    there (empty when ``normal`` is None). COLLECTIVE: every rank makes the same calls.

    A wall that carries a prescribed wall-normal datum (``solver._rotated_freeslip_datum``,
    a free surface's ``ũ_n`` for example) is constrained along its given normal: the
    datum is a velocity along that direction (``u . ẑ = ḣ`` for a surface moving
    vertically), and the caller's flux gauge is taken along it. Only a free-slip wall
    (no datum) is constrained along the facet normal (#1168)."""
    if normal is None:
        return _wall_nodes_and_normals(solver, boundary, None), {}
    given_nodes = _wall_nodes_and_normals(solver, boundary, normal)
    given = dict(given_nodes)
    if boundary in (getattr(solver, "_rotated_freeslip_datum", None) or {}):
        return given_nodes, given
    facet = _wall_nodes_and_normals(solver, boundary, None)
    nodes = []
    for q, n in facet:
        g = given.get(q)
        # the given normal's sense: a node the given path lacks keeps the facet sense
        nodes.append((q, -n if g is not None and float(np.dot(n, g)) < 0.0 else n))
    return nodes, given


def _wall_nodes_and_normals(solver, boundary, normal=None):
    """DMPlex points carrying velocity DOFs on `boundary`, each with an outward
    unit normal. Dimension-general (2D edges, 3D faces).

    `normal` selects the normal source (per boundary):
      * None      — geometric facet normal from PETSc ``computeCellGeometryFVM``,
                    accumulated to the facet closure points weighted by the facet
                    MEASURE (edge length in 2D, face area in 3D). The weight is
                    what makes the constraint consistent with the assembly — see
                    the note below.
      * sympy 1×dim Matrix — an analytic normal (function of mesh.X); evaluated
                    at each node's coordinate (radial ``X/|X|`` on a spherical
                    cap; a constant on a planar side of a regional spherical
                    box). Exact for the true surface, which is a different thing
                    from being consistent with the straight-facet assembly, so
                    since #1168 it is the constraint direction only on a wall
                    with a datum; a free-slip wall takes the facet normal and
                    the given one sets its sense — see "What a given normal
                    does" in ``docs/developer/subsystems/rotated-freeslip.md``.
      * (dim,) array — a constant normal vector.
    Returns ``[(point, n̂), ...]``.

    Why the geometric normals are MEASURE-weighted (issue #560)
    -----------------------------------------------------------
    A boundary node sitting on more than one facet — a vertex in 2D, a vertex or an
    edge-midpoint in 3D — gets ONE nodal normal, while the assembler integrates the
    boundary term facet by facet. The rotated frame's free tangential row therefore
    collects, for a constant pressure :math:`p`,

    .. math::
        r_i = p \\sum_f \\left(\\int_f \\phi_i\\, ds\\right)\\, (\\hat t_i \\cdot n_f)

    which vanishes for every tangent :math:`\\hat t_i` only when the nodal normal is
    parallel to :math:`\\sum_f (\\int_f \\phi_i\\, ds)\\, n_f`. For simplicial P1 and P2
    velocity the basis integral over a facet is the facet measure times a constant that
    does not depend on which facet it is, so the measure IS the right weight. That is
    EXACT for every simplicial facet (2D P2 vertex :math:`|f|/6`; 3D P1 vertex
    :math:`|f|/3`; 3D P2 edge-midpoint :math:`|f|/3`; the 3D P2 vertex integral is
    identically zero, so that row is consistent whatever normal it is given) and for
    every 2D facet at any degree, a facet being a 1D element there. On a **non-affine
    3D quad facet** (a deformed hex) the Jacobian varies across the facet, so the
    measure is the leading-order weight rather than the exact one — measured, a
    deformed hex box retains a residual ~7-16x its flat control while the bisector
    leaves 3e8-2e9 times more, so the weighting is a large improvement there but not
    exact.

    Normalising each facet normal to unit length before accumulating — what this
    function used to do — gives the BISECTOR :math:`n_1 + n_2` instead, which is
    correct only where the facets are equal. On a kinked boundary with unequal facets
    the constant-pressure vector then stops being a null vector of the constrained
    operator, the pressure gauge goes unpinned, and the answer picks up a round-off
    seeded offset (#560).

    An axis-aligned wall is unchanged to the last bit: its facet normals have exactly
    0/±1 components, so :math:`\\sum_f |f| n_f` normalises to the same floats as
    :math:`\\sum_f n_f` whatever the weights. A flat but TILTED wall can move by one
    ulp, which is why this reads "axis-aligned" and not "flat".

    Parallel
    --------
    The sum is over ALL facets meeting the node, so it has to be completed ACROSS
    RANKS: each boundary facet is labelled on exactly one rank, and a node on a
    partition seam has its adjacent facets split between ranks (both edges are in the
    local mesh, only one carries the label). Accumulating rank-locally would give a
    seam node the wrong normal and make the answer rank-count dependent. The weighted
    contributions are therefore summed over the DMPlex point SF before normalising, so
    every rank ends with a bit-identical normal at a shared node. The reduction is
    COLLECTIVE — a rank owning no facet of this boundary still takes part.

    The analytic-normal path does not sum the normal: it is a function of the node
    coordinate, evaluated once per node after the node set is complete, so every rank
    holding the node computes the same value to the bit. It does complete the node SET
    across ranks, summing a marker by the same scatter: a rank can own a node whose
    labelled facets all sit on neighbours, and that node would otherwise get no
    constraint row (#935). Both paths are therefore collective.
    """
    dm = solver.dm
    dim = solver.mesh.cdim
    csec = dm.getCoordinateSection()
    cvec = np.asarray(dm.getCoordinatesLocal().array).reshape(-1, dim)
    v0, v1 = dm.getDepthStratum(0)
    lsec = dm.getLocalSection()
    # Boundary facets via the consolidated "UW_Boundaries" label (per-boundary labels do
    # not survive mesh adaptation); raises a clear error for an unknown boundary name.
    # In parallel a rank may hold NO facet of this boundary → a null IS; guard it
    # (calling getIndices() on a null IS would segfault). Such a rank contributes
    # nothing but must NOT return early: the cross-rank sum below is collective, and
    # it can still return nodes, ones it owns whose facets sit on neighbours (#935).
    sis = _boundary_stratum_is(dm, solver.mesh, boundary)
    facets = ([int(z) for z in sis.getIndices()]
              if (sis and sis.getSize() > 0) else [])
    fS, fE = dm.getHeightStratum(1)              # facets (edges in 2D, faces in 3D)

    def coord(q):
        return _point_coord(dm, dim, cvec, csec, v0, v1, q)

    # analytic / constant normal specs. An analytic (sympy) normal is LAMBDIFIED
    # once into a fast numpy callable — per-node sympy .subs() is orders of magnitude
    # slower and, in parallel, serialises on the rank that owns the boundary (the
    # others idle), which looked like a hang. Components are UNWRAPPED first so a
    # normal written in curvilinear terms (e.g. ``mesh.CoordinateSystem.unit_e_0``,
    # whose UWexpressions hide the Cartesian coordinates behind ``r`` etc.) reduces
    # to pure mesh.X before lambdify — otherwise the generated function references
    # the curvilinear symbol by bare name and dies with a NameError at call time.
    sym_fn, const_normal = _normal_source(solver, normal, boundary)

    # velocity node → Σ_f measure · n̂_f (geometric), or a marker per facet (analytic,
    # whose normal does not come from the facet)
    nacc = {}
    marker = np.ones(dim)
    for f in facets:
        if not (fS <= f < fE):
            continue
        # facet outward normal, and the measure the boundary term is integrated over.
        #
        # The orientation rule lives in ONE place, `facet_measure_and_normal`:
        # outward = away from the one cell this boundary facet belongs to, which is
        # the domain's outward normal on ANY boundary, convex or not, and which needs
        # no global reference point. Read its docstring for why the obvious
        # alternative (away from the mean of the mesh coordinates) is both rank-local
        # and inward on a concave boundary, and for the internal-boundary guard.
        #
        # CONVENTION, and it is user-visible: on a concave boundary — an annulus or
        # shell INNER arc, the CMB — this is the opposite of what UW3 produced before
        # #560, so σ_nn and dynamic topography read there through the GEOMETRIC normal
        # reverse sign against earlier releases. The new sign is the one the
        # docstrings have always claimed ("outward"). An analytic ``normal=`` is used
        # exactly as given and is NOT reoriented, so ``X/|X|`` on an inner arc points
        # into the domain and disagrees in sign with the default — see "Which normal
        # to use" in ``docs/developer/subsystems/rotated-freeslip.md``.
        if normal is None:
            vol, ne, _exterior = facet_measure_and_normal(dm, f)
            contribution = vol * ne
        else:
            contribution = marker
        # all velocity points on this facet (closure): verts + edges(3D) + the facet
        clo = dm.getTransitiveClosure(f)[0]
        for q in (int(c) for c in clo):
            if lsec.getFieldDof(q, _VELOCITY_FIELD) <= 0:
                continue
            nacc[q] = nacc.get(q, np.zeros(dim)) + contribution

    # The geometric sum, or the analytic path's node set, completed across ranks: a
    # rank can own a node whose labelled facets all sit on neighbours, and without
    # it the node gets no constraint row (#935). The analytic normal is then taken
    # once per node, so every rank holding the node computes the same value.
    nacc = _sum_node_vectors_across_ranks(solver, nacc)
    if normal is not None:
        nacc = {q: _unit_normal(sym_fn, const_normal,
                                coord(q) if sym_fn is not None else None)
                for q in nacc}

    return [(q, v / (np.linalg.norm(v) + 1e-30))
            for q, v in sorted(nacc.items())
            if np.linalg.norm(v) > 0.0]


def _sum_node_vectors_across_ranks(solver, contribs):
    """Complete a per-node sum over boundary facets across ranks: ``{point: vector}``
    restricted to this rank's facets in, the sum over EVERY rank's facets out — the same
    value on every rank that holds the node. The geometric normal sums
    ``Σ_f |f| n̂_f``; the analytic normal sums a marker, to complete its node set.

    Each boundary facet is labelled on exactly one rank, and on the rank that owns it
    (measured: no facet is labelled twice and none is labelled away from its owner), so
    a plain ADD is exact and needs no de-duplication.

    The sum rides the DM's point star forest, ``dim`` doubles per point: each rank's
    contributions are reduced onto the point's owner and the total is broadcast back
    to every copy. It used to ride the velocity field's local-to-global scatter, which
    carries no DOF an essential condition constrains: at a node where a rotated wall
    meets a wall pinning one component, that component kept each rank's own
    contribution, zero on a rank holding none of the node's facets. The normal there
    then depended on the partition (#941), and so did the traction read at the node
    and, since #939, the value the corner's reduced constraint takes from the pinned
    part of the normal. Every component is summed now.

    COLLECTIVE — a rank owning no facet of this boundary still takes part.
    """
    from mpi4py import MPI

    dm = solver.dm
    dim = solver.mesh.cdim
    if dm.comm.getSize() == 1:
        return contribs

    pStart, pEnd = dm.getChart()
    local = np.zeros((pEnd - pStart, dim))
    for q, v in contribs.items():
        local[q - pStart] = v
    total = local.copy()
    sf = dm.getPointSF()
    unit = MPI.DOUBLE.Create_contiguous(dim)
    unit.Commit()
    try:
        # leaves (copies this rank does not own) add onto their owner's row; the
        # owner's own contribution is already in its row of `total`
        sf.reduceBegin(unit, local, total, MPI.SUM)
        sf.reduceEnd(unit, local, total, MPI.SUM)
        # and every copy takes the owner's total (separate buffers: the owner's
        # rows are the roots, the copies' rows the leaves)
        summed = total.copy()
        sf.bcastBegin(unit, total, summed, MPI.REPLACE)
        sf.bcastEnd(unit, total, summed, MPI.REPLACE)
    finally:
        unit.Free()
    # LOAD-BEARING: a point off this boundary contributes nothing anywhere, so its
    # total is exactly zero and it is dropped here
    rows = np.flatnonzero(np.any(summed != 0.0, axis=1))
    return {int(r) + pStart: summed[r].copy() for r in rows}


def _eval_datum(dspec, coords, solver):
    """Prescribed wall-normal velocity datum at an array of node coordinates. A number
    is uniform; a sympy expression / MeshVariable ``.sym`` is evaluated (interpolated)
    at the coordinates."""
    if isinstance(dspec, (int, float, np.floating, np.integer)):
        return np.full(len(coords), float(dspec))
    import underworld3 as uw
    return np.asarray(uw.function.evaluate(dspec, np.ascontiguousarray(coords))).flatten()


def _datum_batches(boundaries, datum_specs, datum_nodes, coordinates, dim):
    """Schedule datum evaluation by registered boundary, including empty ranks.

    FE datum evaluation updates a mesh local vector collectively. Scheduling
    by locally owned nodes (or local expression identities) can give ranks
    different call counts/orders and deadlock before the first Stokes solve.
    Registration order is common to all ranks; coordinate arrays may be empty.
    """
    for spec in boundaries:
        name, _ = _boundary_spec(spec)
        dspec = datum_specs.get(name)
        if dspec is None:
            continue
        items = [(row, q, sign) for row, q, boundary, sign in datum_nodes if boundary == name]
        coords = np.asarray([coordinates[q] for _, q, _ in items], dtype=float).reshape(-1, dim)
        yield dspec, coords, items


def build_rotation(solver, boundaries, datum_specs=None):
    """Global sparse rotation Q on the composite saddle vector: identity except a
    per-node (normal,tangential) block at each velocity node of `boundaries`.
    Returns ``(Q, Qt, normal_rows, datum_map)`` where normal_rows are the global rows
    carrying the rotated NORMAL velocity component (v_n = n̂·v) to be strongly
    constrained, and ``datum_map`` is ``{global_row: value}`` giving the prescribed
    ``v_n`` at each simple (single-normal) constrained node — empty for pure free-slip
    (``u.n = 0``). ``datum_specs`` maps a boundary name to its datum (a constant, sympy
    expression, or field ``.sym``); absent/None ⇒ free-slip on that boundary.
    """
    dm = solver.dm
    lsec = dm.getLocalSection()
    l2g = dm.getLGMap()
    dim = solver.mesh.cdim

    # gather all normals per velocity node across the boundaries (and, per node, the
    # datum of the boundary it came from — the surface's ũ_n for a prescribed-normal
    # solve; None for free-slip).
    node_normals = {}
    node_dspec = {}
    node_specs = {}
    # a given-normal wall's own normal at each of its nodes, which a declared mode's
    # test reads instead of the node's merged frame (#968)
    node_given = {}
    for spec in boundaries:
        name, normal = _boundary_spec(spec)
        dspec = None if datum_specs is None else datum_specs.get(name)
        # a wall's constraint is along its facet-weighted normal; a given normal
        # sets that normal's sense and is what the declared modes are tested against
        # (#1168). A manifold has no facet normal: its sheet tangency takes the given
        # one as before.
        if name == SHEET_TANGENCY:
            nodes = _manifold_velocity_nodes(solver, normal)
            given = dict(nodes) if normal is not None else {}
        else:
            nodes, given = _constraint_and_given_normals(solver, name, normal=normal)
        for q, nrm in nodes:
            node_normals.setdefault(q, []).append(nrm)
            node_specs.setdefault(q, set()).add(name)
            if normal is not None and q in given:
                node_given.setdefault(q, []).append((name, given[q]))
            if dspec is not None:
                node_dspec.setdefault(q, name)

    # Split-fault contact pairs (fault_contact.add_frictionless_fault_bc):
    # their 2·dim mean/jump blocks widen the widest row of Q.
    fault_names = getattr(solver, "_fault_contact_faults", [])
    # On a surface mesh every node carries the sheet-tangency constraint; a
    # paired fault node takes it through its PAIR block instead (the mean and
    # jump rows along the surface normal), so it leaves the wall-block set.
    manifold = solver.mesh.dim < solver.mesh.cdim
    pair_nodes_by_fault = {}
    if fault_names and manifold:
        from underworld3.utilities import fault_contact
        # the pairing fails rank-locally (a label mismatch, a vanishing analytic
        # normal); the verdict is exchanged before any rank goes on to the
        # collective Q assembly, as in the pair-block assembly below
        problem = None
        try:
            for fname in fault_names:
                pair_nodes_by_fault[fname] = fault_contact._fault_pair_nodes(solver, fname)
        except (RuntimeError, ValueError) as err:
            problem = str(err)
        fault_contact._collective_raise(problem)
        for fname in fault_names:
            for q_plus, q_minus, _nrm in pair_nodes_by_fault[fname]:
                for q in (q_plus, q_minus):
                    if q in node_normals and node_specs[q] <= {SHEET_TANGENCY}:
                        del node_normals[q]

    # Distributed Q with the assembled operator's ROW layout. Q is identity except a
    # per-node dim×dim orthonormal block; because a node's dim velocity components
    # live on a SINGLE DMPlex point owned by ONE rank, each block is entirely within
    # that rank's diagonal portion — no off-rank columns. Each rank sets ONLY its
    # owned rows (ghost copies of a shared boundary node are skipped: their global
    # rows fall outside [rstart, rend)). A fault PAIR block spans two points, but
    # both are rank-local (a seam-touching fault is redistributed onto one rank
    # before the split), so the diagonal-portion argument carries over unchanged.
    # The row layout comes from the solver's Jacobian. _build() leaves the SNES
    # set up only on some paths (with essential conditions registered it is;
    # without them the matrix is never created), so set it up here rather than
    # read a null matrix — that was a segmentation fault (test_1085).
    A = solver.snes.getJacobian()[0]
    if A is None or A.handle == 0:
        solver.snes.setUp()
        A = solver.snes.getJacobian()[0]
    rstart, rend = A.getOwnershipRange()
    nloc = rend - rstart
    N = A.getSize()[0]
    Q = PETSc.Mat().create(comm=dm.comm)
    Q.setSizes(((nloc, N), (nloc, N)))
    Q.setType("aij")
    Q.setPreallocationNNZ((2 * dim if fault_names else dim, 0))
    Q.setOption(PETSc.Mat.Option.NEW_NONZERO_ALLOCATION_ERR, False)
    for i in range(rstart, rend):
        Q.setValue(i, i, 1.0)                    # identity default (owned rows)

    normal_rows = []
    # each given-normal wall's owned velocity rows (-1 for a component an essential
    # condition removed) and its own normal there: a declared mode is tested against
    # these, not against the merged frame of a node where walls meet (#968)
    given_dofs = {}
    datum_nodes = []                             # (global row, point, boundary name, normal sign)
    pinned_value_conflicts = []
    # rotated rows that carry a pinned value at a partly constrained node (#939)
    pin_datum = {}
    pins_live = False
    for q, nrms in node_normals.items():
        lo = lsec.getFieldOffset(q, _VELOCITY_FIELD)
        grows = [int(l2g.apply([lo + c])[0]) for c in range(dim)]
        free = [c for c in range(dim) if grows[c] >= 0]
        # components an essential condition holds (read from the section, so a
        # ghost copy of the node gives the same answer as its owner)
        pinned = [int(c) for c in lsec.getFieldConstraintIndices(q, _VELOCITY_FIELD)]
        pin = None
        if pinned and q not in node_dspec:
            pin = _pinned_values_at(solver, dm, q, pinned, nrms)
            pins_live = pins_live or pin[3]
        if not free:                             # every component pinned already
            conflict = _pinned_value_along_normal(pin, nrms)
            if conflict is not None:
                pinned_value_conflicts.append(conflict)
            continue
        if len(free) < dim:
            # PARTIALLY CONSTRAINED NODE — a rotated wall meeting an essential one.
            # Some components are constrained out of the global vector (g < 0) and
            # the rest are free. This used to `continue`, which left the wall-normal
            # component UNCONSTRAINED at those nodes: the wall leaked at its own end
            # points while every interior node was exact. Measured on a unit box with
            # a rotated lid and component free slip on the other three walls,
            # max|u_y| on the lid was 4.0e-3 against |u|max 2.5e-2 — 16%, entirely at
            # the two corners — and the solve differed from the equivalent component
            # Dirichlet lid by 2e-3 globally, with an exact linear solve on both
            # sides (issue #616; the corner reaction of #608 is the same node).
            #
            # The constraint is still imposable on what is left: with the pinned
            # components at their values g_P, n̂·v = 0 reduces to
            # n̂_F·v_F = -n̂_P·g_P on the free subspace F (#939). Build the frame
            # there, constrain its normal rows, and give them that value.
            if q in node_dspec:
                # A prescribed v_n datum at such a node needs the pinned components'
                # values to reduce the affine constraint, which are not read here.
                # Preserve the previous behaviour rather than impose the wrong datum.
                _warn_once_partial_datum()
                continue
            M = np.array(nrms, dtype=float)
            Mf = M[:, free]
            scale = float(np.linalg.norm(M))
            if float(np.linalg.norm(Mf)) <= 1e-12 * max(scale, 1.0):
                # the normal lies entirely in the pinned subspace: the pinned value
                # decides v.n there, and nothing free is left to correct it
                conflict = _pinned_value_along_normal(pin, nrms)
                if conflict is not None:
                    pinned_value_conflicts.append(conflict)
                continue
            # the free components' share of each wall's condition: the least-squares
            # v_F with M_F v_F = -M_P g_P. With one normal (a wall meeting a pin) it
            # is exact; a residual means the node's walls ask for more than the free
            # components can give, which is reported as before.
            v_free = np.zeros(len(free))
            if pin is not None:
                values, walls, known, _live = pin
                if values:
                    cols = sorted(values)
                    b = -M[:, cols] @ np.array([values[c] for c in cols])
                    v_free = np.linalg.lstsq(Mf, b, rcond=None)[0]
                    left_over = float(np.linalg.norm(Mf @ v_free - b))
                    if left_over > 1.0e-12 * max(float(np.linalg.norm(b)), 1.0e-300):
                        pinned_value_conflicts.append((walls, left_over, known))
                if not known:
                    pinned_value_conflicts.append((walls, 0.0, False))
            rows = [grows[c] for c in free]
            if not (rstart <= rows[0] < rend):   # not owned by this rank → skip
                continue
            _, svf, Vtf = np.linalg.svd(Mf)
            rf = int((svf > 1e-8 * (svf[0] if svf.size else 1.0)).sum())
            for i in range(len(free)):
                for j in range(len(free)):
                    Q.setValue(rows[i], rows[j], float(Vtf[i, j]))
            normal_rows.extend(rows[:rf])
            for i in range(rf):
                held = float(Vtf[i] @ v_free)
                if held != 0.0:
                    pin_datum[rows[i]] = held
            for name, nrm in node_given.get(q, ()):
                given_dofs.setdefault(name, []).append((grows, nrm))
            continue
        if not (rstart <= grows[0] < rend):      # not owned by this rank → skip
            continue
        # DIMENSION-GENERAL constraint frame: the accumulated normals span a rank-r
        # subspace the velocity must be orthogonal to (r=1 face → constrain v_n;
        # r=2 edge → constrain 2, free the edge tangent; r=dim corner → v=0). The SVD
        # right vectors are a complete orthonormal frame E; Q's node block rows = E
        # (rotated component i = E[i]·v); constrain the first r rotated rows.
        M = np.array(nrms, dtype=float)
        _, sv, Vt = np.linalg.svd(M)
        r = int((sv > 1e-8 * (sv[0] if sv.size else 1.0)).sum())
        for i in range(dim):
            for j in range(dim):
                Q.setValue(grows[i], grows[j], float(Vt[i, j]))
        normal_rows.extend(grows[:r])            # constrain the r normal-space rows
        for name, nrm in node_given.get(q, ()):
            given_dofs.setdefault(name, []).append((grows, nrm))
        # A prescribed v_n datum is only well-defined at a SIMPLE node (one normal,
        # r=1): the rotated row grows[0] carries E[0]·v with E[0]=Vt[0]=±n̂ (SVD sign
        # ambiguity), so the constrained component is sgn·v_n. Store sgn = sign(Vt[0]·n̂)
        # to impose v_n=datum via row value sgn·datum. A corner/edge (r>1) has no single
        # normal → free-slip there (datum ignored), consistent with u=0 pinning.
        if r == 1 and q in node_dspec:
            nn = M.sum(axis=0); nn = nn / (np.linalg.norm(nn) + 1e-30)
            sgn = 1.0 if float(np.dot(Vt[0], nn)) >= 0.0 else -1.0
            datum_nodes.append((grows[0], q, node_dspec[q], sgn))

    _report_pinned_values_along_normals(solver, pinned_value_conflicts)

    # Split-fault contact: one orthogonal 2·dim block per coincident DOF pair,
    # transforming (v⁺, v⁻) to mean/jump components in the fault (n̂,t̂) frame —
    # mean rows written on the Plus point's rows, jump rows on the Minus
    # point's. The jump-NORMAL row joins the constrained set (no opening,
    # datum 0); the jump-tangent (slip) row stays free, which IS the
    # frictionless zero-shear-traction condition — its conjugate reaction is
    # the shear traction and an unconstrained row carries none. (A future
    # datum on the slip row is jump-only prescribed slip; a nonlinear relation
    # on it is friction.)
    if fault_names:
        from underworld3.utilities import fault_contact
        s2 = 1.0 / np.sqrt(2.0)
        # A sheet moving along its normal (the datum of SHEET_TANGENCY): a pair
        # node takes the tangency through its pair block, so the MEAN row along
        # the surface normal carries the datum there, (v+ + v-)/sqrt2 . e = sqrt2 w
        # with e the frame's surface-normal vector (sign against the analytic
        # normal); the jump row stays at 0. Without this the fault nodes stood
        # still while the sheet breathed (measured: a datum error of 0.018 against
        # an amplitude of 0.1, and spurious stress along the trace).
        sheet_dspec = None if datum_specs is None else datum_specs.get(SHEET_TANGENCY)
        sheet_normal_fn = None
        if manifold and sheet_dspec is not None:
            for spec in boundaries:
                name_s, normal_s = _boundary_spec(spec)
                if name_s == SHEET_TANGENCY:
                    sheet_normal_fn, sheet_normal_const = _normal_source(solver, normal_s, SHEET_TANGENCY)
            pcsec = dm.getCoordinateSection()
            pcvec = np.asarray(dm.getCoordinatesLocal().array).reshape(-1, dim)
            pv0, pv1 = dm.getDepthStratum(0)
        # Rank-local failures in this block (a pairing/label mismatch or a
        # vanishing analytic normal inside _fault_pair_nodes, a fault node
        # shared with a wall boundary, a pair straddling ranks) must not
        # leave the peers blocked in the collective Q assembly below —
        # collect the verdict and raise it identically on every rank.
        # ``fault_names`` is registration state, identical across ranks, so
        # every rank reaches the verdict exchange.
        problem = None
        try:
            for fname in fault_names:
                pairs = (pair_nodes_by_fault[fname] if fname in pair_nodes_by_fault
                         else fault_contact._fault_pair_nodes(solver, fname))
                for q_plus, q_minus, nrm in pairs:
                    if q_plus in node_normals or q_minus in node_normals:
                        raise ValueError(
                            f"fault {fname!r} shares a node with a rotated "
                            "free-slip boundary; a point cannot carry both a "
                            "wall block and a pair block.")
                    # The tangent frame: one in-fault direction in 2-D, two
                    # in 3-D. Shared with the interface assembler's slip
                    # rows — _tangent_frame is the single authority. The
                    # specific in-plane directions carry no physics: both
                    # slip rows are free (frictionless) or enter through
                    # |V| (laws).
                    frame = fault_contact._pair_frame(solver, q_plus, nrm)
                    gp, gm = [], []
                    for q, rows in ((q_plus, gp), (q_minus, gm)):
                        lo = lsec.getFieldOffset(q, _VELOCITY_FIELD)
                        rows.extend(int(l2g.apply([lo + c])[0])
                                    for c in range(dim))
                    if any(g < 0 for g in gp + gm):
                        continue
                    owned_p = rstart <= gp[0] < rend
                    owned_m = rstart <= gm[0] < rend
                    if owned_p != owned_m:
                        # Structurally impossible after the fault-aware
                        # redistribution (the split runs rank-interior),
                        # but "impossible by the seam rules" is exactly
                        # where surprises have lived — keep the check,
                        # and make its verdict collective like the rest.
                        raise RuntimeError(
                            "fault_contact: a coincident pair straddles "
                            "ranks — the split's redistribution should "
                            "make this impossible.")
                    if not owned_p:
                        continue
                    for i, e in enumerate(frame):
                        for row, sgn in ((gp[i], +1.0), (gm[i], -1.0)):
                            for j in range(dim):
                                Q.setValue(row, gp[j], s2 * float(e[j]))
                                Q.setValue(row, gm[j],
                                           sgn * s2 * float(e[j]))
                    normal_rows.append(gm[0])      # [v]·n̂ = 0, datum 0
                    if manifold:
                        # both sides tangent to the surface: the jump and the
                        # mean along the surface normal (the frame's last
                        # vector) are pinned; the slip row stays free
                        normal_rows.append(gm[2])
                        normal_rows.append(gp[2])
                        if sheet_dspec is not None:
                            xq = _point_coord(dm, dim, pcvec, pcsec, pv0, pv1, q_plus)
                            ne = _unit_normal(sheet_normal_fn, sheet_normal_const, xq)
                            sgn_e = 1.0 if float(np.dot(np.asarray(frame[2], dtype=float).ravel(), ne)) >= 0 else -1.0
                            # row gp[2] = s2 (v+ + v-) . e = s2 * 2 w * sgn_e
                            datum_nodes.append((gp[2], q_plus, SHEET_TANGENCY, 2.0 * s2 * sgn_e))
        except (RuntimeError, ValueError) as err:
            problem = str(err)
        fault_contact._collective_raise(problem)

    Q.assemble()
    Qt = Q.transpose(PETSc.Mat())

    # Every rank evaluates every registered datum, even with no owned nodes.
    # FE expressions contain collectives; local-only batching can deadlock.
    datum_map = {}
    if datum_specs is not None:
        csec = dm.getCoordinateSection()
        cvec = np.asarray(dm.getCoordinatesLocal().array).reshape(-1, dim)
        v0, v1 = dm.getDepthStratum(0)
        coordinates = {q: _point_coord(dm, dim, cvec, csec, v0, v1, q)
                       for _, q, _, _ in datum_nodes}
        for dspec, coords, items in _datum_batches(
                boundaries, datum_specs, datum_nodes, coordinates, dim):
            vals = _eval_datum(dspec, coords, solver)
            for (grow0, _, sgn), val in zip(items, vals):
                # A zero datum IS free-slip; leave those rows out so an all-zero datum
                # takes the untouched free-slip RHS path and is bit-identical to it.
                if val != 0.0:
                    datum_map[grow0] = float(sgn * val)
    # a pinned value at a partly constrained node is a datum on its reduced row
    # (#939); a zero one is left out, as a zero datum is
    datum_map.update(pin_datum)
    # a fixed pin's datum is kept with a cached rotation and reused with it
    solver._rotated_pin_datum = dict(pin_datum)
    # whether any pin at such a node can change between solves (the clock, a
    # named expression, a field): the rotation is then rebuilt at every solve,
    # so the value is read again (a cached rotation would keep its first value).
    # The same on every rank.
    from mpi4py import MPI
    solver._rotated_pins_live = bool(mpi.comm.allreduce(bool(pins_live), op=MPI.LOR))
    solver._rotated_given_wall_dofs = {
        name: (np.array([g for g, _n in entries], dtype=np.int64).reshape(-1, dim),
               np.array([n for _g, n in entries], dtype=float).reshape(-1, dim))
        for name, entries in given_dofs.items()}
    return Q, Qt, sorted(set(normal_rows)), datum_map


def _essential_value(bc, component, dim):
    """What an essential condition prescribes on velocity ``component``: its
    expression, or ``None`` where it leaves that component free."""
    components = list(range(dim)) if bc.components is None else [int(c) for c in bc.components]
    if component not in components:
        return None
    # one entry per field component, or (the older components= form) one per
    # listed component
    value = bc.fn[component] if len(bc.fn) == dim else bc.fn[components.index(component)]
    return None if value in (sympy.oo, -sympy.oo) else value


def _value_at_point(solver, value, x):
    """``value`` at the coordinates ``x`` as a float, or ``None`` where it cannot be
    known without evaluating a field (constants, coordinates and the model clock
    are known here; a mesh variable is not)."""
    from underworld3.function.expressions import unwrap
    expr = sympy.sympify(unwrap(sympy.sympify(value), keep_constants=False, return_self=False))
    # A stored condition carries each coordinate as the mesh.X symbol or as the
    # base scalar of mesh.N, which compare equal; replace whichever object the
    # expression itself holds.
    axes = list(zip(solver.mesh.X, solver.mesh.N.base_scalars()))
    at_x = {symbol: float(x[i]) for symbol in expr.free_symbols
            for i, names in enumerate(axes) if symbol in names}
    # xreplace on a lone symbol hands back the plain float
    expr = sympy.sympify(expr.xreplace(at_x))
    return float(expr) if expr.is_number else None


def _pinned_values_at(solver, dm, point, pinned, normals):
    """The essential values at ``point`` on the ``pinned`` velocity components that
    the rotated walls' ``normals`` see (#939).

    Returns ``(values, walls, known, live)``: ``{component: value}`` for the values
    that could be evaluated here and are nonzero, the essential walls whose values
    contribute, whether every value could be evaluated, and whether any value is
    not identically zero as written (one that follows the model clock is live at
    t = 0). Rank-local; a value that cannot be read is reported as unknown, never
    raised, so every rank reaches the collective steps after it.
    """
    dim = len(normals[0])
    values = {}
    walls = []
    known = True
    live = False
    x = None
    for bc in solver.essential_bcs:
        if bc.f_id != _VELOCITY_FIELD or not dm.hasLabel(bc.boundary):
            continue
        if dm.getLabel(bc.boundary).getValue(point) < 0:
            continue
        for c in pinned:
            if not any(float(n[c]) != 0.0 for n in normals):
                continue
            if x is None:
                csec = dm.getCoordinateSection()
                cvec = np.asarray(dm.getCoordinatesLocal().array).reshape(-1, dim)
                v0, v1 = dm.getDepthStratum(0)
                x = _point_coord(dm, dim, cvec, csec, v0, v1, point)
            try:
                value = _essential_value(bc, c, dim)
                number = None if value is None else _value_at_point(solver, value, x)
            except Exception:
                # Sanctioned: this is a diagnostic on the ranks that hold a shared
                # node, ahead of a collective report. Whatever a user's expression
                # does when read here, the rank must reach that report, so a value
                # that cannot be read is reported as one, not raised.
                value, number = bc, None
            if value is None:
                continue
            try:
                # Read as written, before any unwrapping: the model clock (mesh.t)
                # and any named expression unwrap to their values now, zero at a
                # first solve, which says nothing about the next one. A value that
                # can change between solves is live: a named expression or the
                # clock (a symbol other than a coordinate) or a field (an applied
                # function). A number or an expression of the coordinates alone is
                # fixed on a fixed mesh, and a moved mesh tears the cache down.
                written = sympy.sympify(value)
                from sympy.core.function import AppliedUndef
                from sympy.vector.scalar import BaseScalar
                live = live or bool(
                    {a for a in written.free_symbols if not isinstance(a, BaseScalar)}
                    or written.atoms(AppliedUndef))
            except Exception:
                # Sanctioned: as above, a value that cannot be read is taken as live
                live = True
            if number is None:
                known = False
            elif number == 0.0:
                continue
            else:
                values[c] = number
            if bc.boundary not in walls:
                walls.append(bc.boundary)
    return values, walls, known, live


def _pinned_value_along_normal(pin, normals):
    """How far the pinned values ``pin`` (from :func:`_pinned_values_at`) break the
    rotated wall's condition at a node where it cannot be met: every velocity
    component pinned, or a wall normal that lies wholly in the pinned components.
    Returns ``(walls, size, known)``, the largest |n_P . g_P| over the node's
    normals, or ``None`` when nothing contributes."""
    if pin is None:
        return None
    values, walls, known, _live = pin
    if not walls:
        return None
    size = max(abs(sum(float(n[c]) * g for c, g in values.items())) for n in normals)
    # a normal that is axis-aligned up to round-off against a pinned value: nothing
    # to report (the product is round-off of the value, not a broken condition)
    if known and size <= 1.0e-12 * max((abs(g) for g in values.values()), default=0.0):
        return None
    return walls, size, known


def _report_pinned_values_along_normals(solver, conflicts):
    """Say, once per solver and essential wall, that a rotated wall's condition is
    not met at a node it shares with that wall. COLLECTIVE: every rank calls it,
    with its own (possibly empty) list."""
    largest = {}
    for rank_conflicts in mpi.comm.allgather(conflicts):
        for walls, size, known in rank_conflicts:
            for wall in walls:
                seen_size, seen_known = largest.get(wall, (0.0, True))
                largest[wall] = (max(seen_size, size), seen_known and known)
    reported = solver.__dict__.setdefault("_rotated_pinned_value_walls_reported", set())
    for wall in sorted(set(largest) - reported):
        reported.add(wall)
        size, known = largest[wall]
        found = (f"has a component of {size:.3g} along the wall normal that the free "
                 f"velocity components there cannot cancel (every component is pinned, "
                 f"or the walls meeting there ask for more than is left free), so v.n "
                 f"there is not the prescribed one" if known else
                 "could not be evaluated at the node and may have a component along "
                 "the wall normal; the wall's condition there is reduced as if it were "
                 "zero, so v.n may not be the prescribed one")
        mpi.pprint(f"[rotated_bc] WARNING: a rotated wall shares a node with the essential "
                   f"BC on {wall!r}, whose prescribed value there {found}. Other nodes "
                   f"are unaffected (#939).")


_PARTIAL_DATUM_WARNED = [False]


def _warn_once_partial_datum():
    """A prescribed wall-normal datum at a node shared with an essential BC is not
    reduced here, so that node keeps the pre-#616 behaviour (unconstrained). Say so
    once rather than silently."""
    if not _PARTIAL_DATUM_WARNED[0]:
        _PARTIAL_DATUM_WARNED[0] = True
        print("[rotated_bc] WARNING: a prescribed v_n datum sits on a node shared "
              "with an essential BC; the wall-normal component is left free there "
              "(the affine reduction against the pinned components is not "
              "implemented). Free-slip nodes are unaffected.")


def _zero_rows_local(vec, normal_rows):
    """Zero ``vec`` at the global rows ``normal_rows`` using ownership-relative
    local indices (indexing the local slice with global rows overflows on any rank
    whose ownership does not start at 0 — the np>1 crash class)."""
    rs, re = vec.getOwnershipRange()
    loc = np.asarray([g - rs for g in normal_rows if rs <= g < re], dtype=np.int64)
    a = vec.getArray()
    a[loc] = 0.0
    vec.setArray(a)


def _set_rows_local(vec, row_val_map):
    """Set ``vec[g] = val`` for ``{global_row: val}`` using ownership-relative local
    indices (the np>1-safe counterpart of :func:`_zero_rows_local`). Used to restore a
    prescribed rotated normal datum (v_n = ũ_n) after the solve's v_n=0 cleanup."""
    rs, re = vec.getOwnershipRange()
    a = vec.getArray()
    for g, val in row_val_map.items():
        if rs <= g < re:
            a[g - rs] = val
    vec.setArray(a)


# --------------------------------------------------------------------------- #
#  Cross-solve workspace reuse (issue #417)
#
#  Repeated rotated free-slip solves used to rebuild the whole linear
#  workspace every time: the rotation Q, the PtAP'd operator, the fieldsplit
#  Schur KSP/PC and its GAMG (or FMG) hierarchy. In a time-stepping loop that
#  is both slow (distributed assembly + PCSetUp every step) and an allocator
#  high-water problem (a fresh KSP/PC object graph per step). The cache below
#  keeps the workspace alive on the solver between solves, split by what each
#  piece actually depends on:
#
#  * GEOMETRY tier — Q/Qt, the constrained rows, the fault pair blocks and
#    the custom-FMG prolongation depend only on the mesh, the boundary specs
#    and the fault registration. They are reused whenever the geometry
#    signature matches, and torn down by the solver's own rebuild paths
#    (_reset / the _build full-rebuild teardown), which fire on mesh.deform,
#    BC changes and every is_setup=False invalidation.
#  * STRUCTURE tier — Ahat, the Schur pmat Mp and the KSP/PC context are
#    reused as OBJECTS with their values refreshed in place (ptap-with-result
#    / createSubMatrix-with-submat / setOperators), exactly the pattern the
#    Newton loop already uses between its own iterations. This is always
#    correct regardless of any change-detection: values are reassembled.
#  * FAST PATH — iteration 0 of the Newton loop may additionally skip the
#    Jacobian assembly / ptap / PCSetUp entirely when the operator key proves
#    nothing operator-relevant changed. A wrong skip cannot produce a wrong
#    answer: the loop measures the TRUE residual at every iterate and every
#    iteration after the first always reassembles, so a stale operator costs
#    one extra increment, never a stale solution (the structural safety net
#    that the state-counter-keyed original lacked).
#
#  The cache is forfeited entirely (correctness first) for the paths where
#  reuse is not provably sound: direct-LU solves, prescribed-datum solves
#  (the datum is re-evaluated from possibly-changed fields inside
#  build_rotation), and fault interface laws (the interface tangent and the
#  Picard-lagged normal stress are solution-dependent state).
# --------------------------------------------------------------------------- #

def _operator_coefficient_variables(solver):
    """Mesh variables that can change the assembled Stokes OPERATOR (not just
    the RHS): everything reachable from the constitutive parameters, the
    constraint term, the penalty and the saddle preconditioner. The solver's
    own unknowns are excluded (the solve writes them every time). Expressions
    are unwrapped first so variables hidden inside nested UWexpressions are
    seen (the "unwrap before extracting atoms" rule).

    Returns a tuple of variables, or ``None`` when the enumeration fails —
    the caller must then treat the operator as always-changed (no fast path;
    the structural refresh path is used every solve)."""
    from underworld3.function.expressions import mesh_vars_in_expression, unwrap

    expressions = []
    try:
        expressions.append(solver.constraints)
        expressions.append(solver.penalty)
        saddle_preconditioner = getattr(solver, "saddle_preconditioner", None)
        if saddle_preconditioner is not None:
            expressions.append(saddle_preconditioner)
        parameters = getattr(solver.constitutive_model, "Parameters", None)
        if parameters is not None:
            for name in parameters._list_valid_parameters(type(parameters)):
                expressions.append(getattr(parameters, name))
    except Exception:
        return None

    variables = set()
    for expression in expressions:
        expression = getattr(expression, "sym", expression)
        if expression is None or not hasattr(expression, "args"):
            continue
        try:
            expression = unwrap(expression, keep_constants=False,
                                return_self=False)
            _, regular, derivatives = mesh_vars_in_expression(
                sympy.sympify(expression))
        except Exception:
            return None
        variables.update(fn.meshvar() for fn in regular)
        variables.update(derivatives)

    unknowns = {getattr(variable, "_base_var", variable)
                for variable in solver.fields.values()}
    variables = {getattr(variable, "_base_var", variable)
                 for variable in variables}
    variables.difference_update(unknowns)
    return tuple(sorted(variables, key=lambda variable: variable._uw_id))


def _coefficient_states(variables):
    """UW data-version counters of the operator coefficient variables."""
    return tuple(variable._state for variable in variables)


def _operator_constants_signature(solver):
    """Signature of everything that reaches the compiled kernels OUTSIDE
    mesh-variable data: the packed ``constants[]`` values and the JIT bundle
    key.

    This closes the blind spot the original PR #418 cache had: a rampable
    UWexpression constant changes VALUE with no ``_state`` bump anywhere (the
    #416 live-constants contract — every δ-continuation and viscosity-ramp
    driver relies on it), so a key built from MeshVariable state counters
    alone reported "unchanged" for a 2x viscosity ramp. The packed constants
    ARE the values the kernels will assemble with, so comparing them closes
    the gap exactly — at the cost of also invalidating on RHS-only constant
    changes, which errs toward reassembly (robust generality). The JIT key
    covers a function rewire in place (new kernels on the same DM), where the
    manifest itself is replaced. If the manifest cannot be read, return None:
    the caller must forfeit the fast path."""
    from underworld3.utilities._jitextension import _pack_constants
    try:
        manifest = getattr(solver, "constants_manifest", None)
        values = tuple(float(v) for v in _pack_constants(manifest)) \
            if manifest else ()
    except Exception:
        return None
    jit_key = getattr(solver, "_current_jit_cache_key", None)
    if jit_key is None:
        jit_key = getattr(solver, "_last_jit_cache_key", None)
    return (str(jit_key), values)


def _rotated_geometry_signature(solver, boundaries):
    """Signature of everything the GEOMETRY tier of the workspace was built
    from: the boundary specs (name + normal), the fault-contact registration
    (names + analytic-normal overrides), the mesh's declared rotation modes (#906)
    and the DM identity. All entries are registration state, identical across
    ranks."""
    dm = solver.dm
    sig_declared = repr(getattr(solver.mesh, "_nullspace_rotations", None))
    sig_boundaries = tuple((name, repr(normal))
                           for name, normal in map(_boundary_spec, boundaries))
    sig_faults = tuple(getattr(solver, "_fault_contact_faults", []) or [])
    sig_fault_normals = repr(sorted(
        (k, repr(v))
        for k, v in getattr(solver, "_fault_normal_overrides", {}).items()))
    return (sig_boundaries, sig_faults, sig_fault_normals, sig_declared,
            dm.handle if dm is not None else 0)


def _destroy_rotated_linear_cache(cache):
    """Release the persistent rotated-free-slip workspace. The custom-FMG
    prolongation list is only DEREFERENCED (its coarse Mats are shared with
    the solver's registered multigrid hierarchy); in parallel what it alone held
    is freed by the collective garbage cleanup that ends a solve which built a new
    workspace (#1007)."""
    if not cache:
        return
    _destroy_rotated_ksp_ctx(cache.get("ctx"))
    cache["ctx"] = None
    for key in ("Ahat", "Q", "Qt"):
        obj = cache.get(key)
        if obj is not None:
            obj.destroy()
            cache[key] = None
    cache["custom_Pl"] = None


# --------------------------------------------------------------------------- #
#  The rotated solve
# --------------------------------------------------------------------------- #
# PETSc SNESConvergedReason values, named rather than spelled as integers at
# the point of use.
_SNES_CONVERGED_FNORM_RELATIVE = 2
_SNES_CONVERGED_SNORM_RELATIVE = 4
_SNES_DIVERGED_LINEAR_SOLVE = -3
_SNES_DIVERGED_MAX_IT = -5
_SNES_DIVERGED_LINE_SEARCH = -6


def _global_pressure_pin(dm):
    """The one pressure DOF the direct-LU gauge pin fixes, as ``(row, pinned)``.
    Row only, so the B^T coupling is kept; only the direct solve needs it, the
    iterative path fixes the pressure gauge with the constant-pressure null space.

    The DOF is the lowest global pressure row: each rank offers its lowest owned
    one and the minimum is taken over the ranks, so exactly one row is pinned at
    any rank count. ``row`` is that global row on the rank that owns it and None
    elsewhere; ``pinned`` is the same on every rank and says whether a pin exists,
    so the collective ``zeroRows`` is called by all ranks or by none. Each rank
    used to pin the first pressure DOF of its own chart, so at np > 1 every rank
    fixed one, the gauge was over-constrained and the answer depended on the
    partition (#348).

    A pressure Dirichlet condition already fixes the gauge, so then nothing is
    pinned (``(None, False)`` on every rank); a pin there would replace a real
    pressure equation.

    The pin is a correct gauge only where constant pressure is an exact null mode
    of the constrained operator. Where it is not (an open boundary, a given
    normal that is not the wall's) the pinned row replaces a real equation and
    the direct solve converges to a different problem (#348). COLLECTIVE."""
    from mpi4py import MPI

    lsec, gsec = dm.getLocalSection(), dm.getGlobalSection()
    pS, pE = gsec.getChart()
    lowest = None
    constrained = 0
    for q in range(pS, pE):
        # the local section carries the constraint counts
        cdof = lsec.getFieldConstraintDof(q, _PRESSURE_FIELD)
        constrained += cdof
        if lsec.getFieldDof(q, _PRESSURE_FIELD) - cdof > 0:
            offset = gsec.getFieldOffset(q, _PRESSURE_FIELD)
            if offset >= 0 and (lowest is None or offset < lowest):
                lowest = offset
    if mpi.comm.allreduce(int(constrained), op=MPI.MAX) > 0:
        return None, False
    none = np.iinfo(np.int64).max
    row = mpi.comm.allreduce(none if lowest is None else int(lowest), op=MPI.MIN)
    if row == none:
        return None, False
    return (row if row == lowest else None), True


def _exact_mode_velocity_pins(modes):
    """The velocity rows the direct-LU route pins to fix exact rotation modes, one
    per mode, as a list of global rows that is the same on every rank.

    Where the admitted rotations are exact null vectors of the constrained operator
    (an annulus as built), the direct factorisation is singular along them and
    returns them with an arbitrary amplitude (about 1e10 on an annulus at cell 0.1),
    which costs about ten digits when the gauge is removed at the end. With the
    modes projected out of the right-hand side, so that it is consistent, the
    equation at a row where a mode is nonzero is implied by the others; replacing it
    with ``u_i = 0`` (and the right-hand side there with zero) makes the operator
    nonsingular without changing the solution, and the gauge removal then takes the
    mode out exactly. The rows are chosen by greedy pivoting on the mode vectors:
    for each mode, after eliminating it at the rows already chosen, the row of its
    largest entry, ties to the lowest global row. Chosen by value and index, not by
    position. COLLECTIVE: every rank calls it with the same modes."""
    from mpi4py import MPI

    def entry(vec, row):
        # the owner reads the entry, every rank gets it
        rs, re = vec.getOwnershipRange()
        local = float(vec.getArray(readonly=True)[row - rs]) if rs <= row < re else 0.0
        return mpi.comm.allreduce(local, op=MPI.SUM)

    pins, eliminated = [], []
    none = np.iinfo(np.int64).max
    for m in modes:
        w = m.copy()
        for row, prev in eliminated:
            w.axpy(-entry(w, row) / entry(prev, row), prev)
        rs, _re = w.getOwnershipRange()
        a = np.abs(w.getArray(readonly=True))
        local_max = float(a.max()) if a.size else 0.0
        global_max = mpi.comm.allreduce(local_max, op=MPI.MAX)
        if global_max <= 0.0:
            w.destroy()
            continue
        local_row = (rs + int(np.flatnonzero(a == global_max)[0])
                     if a.size and local_max == global_max else none)
        row = int(mpi.comm.allreduce(local_row, op=MPI.MIN))
        pins.append(row)
        eliminated.append((row, w))
    for _row, w in eliminated:
        w.destroy()
    return pins


def _exact_rotated_modes(solver, Q, normal_rows):
    """The admitted rotation modes that are exact null vectors of the constrained
    operator, orthonormal, in the rotated frame (owned vectors). The direct-LU route
    projects these out of its right-hand side and pins one row per mode
    (:func:`_exact_mode_velocity_pins`); inexact modes (a faceted shell) are left to
    the gauge correction after the solve. Leaves the solver's mode records and the
    direct route's warnings to the gauge removal at the end. COLLECTIVE."""
    gauge = {"offered": 0, "modes": [], "declared": None}
    ortho, inexact_flags = _admitted_gauge_modes(solver, Q, normal_rows, gauge,
                                                 forward=False)
    modes = []
    for w, inexact in zip(ortho, inexact_flags):
        if not inexact:
            r = w.duplicate()
            Q.mult(w, r)
            modes.append(r)
        w.destroy()
    return modes


def _owned_rows(vec, rows):
    """The rows of ``rows`` this rank owns in ``vec``'s layout: each rank passes its
    own to a collective ``zeroRows``."""
    rs, re = vec.getOwnershipRange()
    return [g for g in rows if rs <= g < re]


def _admitted_gauge_modes(solver, Q, normal_rows, gauge, forward=True):
    """The rigid-rotation modes the constrained problem admits as its gauge, as an
    orthonormal list (physical frame, owned vectors) with, for each, whether it is
    inexact: a declared mode the faceted walls satisfy only to a violation, whose
    constrained rows are zeroed to make it compatible but which is then not a null
    vector of Â. The exact modes come first, so each inexact one is orthogonalised
    against them. Records the per-mode decision in ``gauge``. ``forward=False`` (the
    adjoint) leaves the solver's records and the direct route's warning alone.
    COLLECTIVE: every rank walks the same mode list, same order."""
    dm = solver.dm
    live = []
    flags, _note = _declared_mode_flags(solver)
    gauge["declared"] = _rotations_declared(solver.mesh)
    gauge["exempt"] = flags
    # the direct-LU route builds no null space, so its verdict on the declared
    # modes is this one
    if (forward and gauge["declared"]
            and getattr(solver, "_rotated_declared_modes_exempt", None) is None):
        solver._rotated_declared_modes_exempt = list(flags)
        solver._rotated_declared_tested_walls = _given_normal_walls(solver)
    declared_dofs = _declared_mode_given_dofs(solver)
    given_rejected = []
    for tg, declared in zip(_rigid_rotation_modes(solver), flags):
        gauge["offered"] += 1
        if _mode_satisfies_constraints(solver, Q, normal_rows, tg,
                                       report=gauge["modes"], declared=declared,
                                       declared_dofs=declared_dofs):
            inexact = declared and gauge["modes"][-1]["viol"] >= _ROTATION_MODE_TOL
            if declared:
                # the constraint-compatible mode: v_n = 0 stays exact when
                # it is projected out of U (#906)
                tr = _rotated_compatible(Q, tg, normal_rows)
                m = tg.duplicate()
                Q.multTranspose(tr, m)
                tr.destroy()
                live.append((m, inexact))
            else:
                live.append((tg.copy(), False))  # owned copy — pool vec goes back below
        elif gauge["modes"][-1]["rejected_by"] == "given_wall":
            given_rejected.append(gauge["modes"][-1]["given_viol"])
        dm.restoreGlobalVec(tg)
    # the iterative route warned when it built its null space; the direct-LU
    # route builds none, so this verdict is the only one it gets
    if forward and getattr(solver, "_rotated_use_lu", False):
        _warn_given_wall_rejections(solver, given_rejected, len(flags))
    live.sort(key=lambda entry: entry[1])
    ortho, inexact_flags = [], []
    for w, inexact in live:
        for q in ortho:
            w.axpy(-w.dot(q), q)
        nrm = w.norm()
        if nrm > 1e-14:
            w.scale(1.0 / nrm)
            ortho.append(w)
            inexact_flags.append(inexact)
        else:
            w.destroy()
    return ortho, inexact_flags


def _finalize_rotated_solution(solver, U, Q, normal_rows, remove_rotation_gauge,
                               solve_constrained=None):
    """Remove the rigid-rotation gauge (if it is a genuine null space of the
    constrained problem), scatter the composite global vector ``U`` into the
    velocity/pressure fields, and refresh the enhanced-variable caches. Shared by
    every exit of the rotated solve. Returns whether the gauge was
    removed.

    ``solve_constrained``, from :func:`_constrained_mode_solver`, solves the
    constrained operator for the gauge correction. With it, when a declared mode
    that the faceted walls satisfy only to a violation is admitted, the gauge is
    removed along the directions the solve's remaining equations leave free, the
    span of ``Â⁻¹ M`` (:func:`_remove_gauge_along_constrained_modes`); without it,
    or with exact modes only, along the modes themselves."""
    dm = solver.dm
    # Remove the rigid-rotation gauge — every mode that is a genuine null space of
    # the constrained problem (closed circular free-slip: one; full spherical
    # shell: all three); on straight walls the constraint pins the rotations, and
    # projecting would corrupt the solution.
    # Done on the GLOBAL vector U with PETSc dots (parallel-correct ownership — a
    # local nodal sum would double-count shared nodes at rank boundaries). The
    # surviving modes are orthonormalised (Gram-Schmidt) before projection — the
    # three 3D modes are not mutually orthogonal on a general mesh.
    # COLLECTIVE: all ranks walk the same mode list, same order.
    removed = False
    # What the gauge decision actually was, recorded for the caller. Two solves
    # of the same system that both converge can still differ by an admitted
    # gauge mode, and until this was recorded there was no way to see which of
    # them admitted what.
    gauge = {"offered": 0, "modes": [], "orthonormal": 0, "removed": False,
             "requested": bool(remove_rotation_gauge), "declared": None}
    if remove_rotation_gauge:
        ortho, inexact_flags = _admitted_gauge_modes(solver, Q, normal_rows, gauge)
        gauge["orthonormal"] = len(ortho)
        gauge["along_constrained_modes"] = False
        if any(inexact_flags) and solve_constrained is not None:
            # The residual drops the equations along each admitted mode, so the
            # remaining equations leave the state free along Â⁻¹m, not along m:
            # on a faceted shell the declared rotations are not null vectors of Â
            # (‖Â m‖ a few parts in a thousand of the velocity diagonal). Removing
            # the gauge along m left a warm and a fresh solve of the same shell
            # 1e-2 apart; along Â⁻¹m every solve lands on the one state orthogonal
            # to the modes (#1338).
            gauge["along_constrained_modes"] = _remove_gauge_along_constrained_modes(
                U, ortho, inexact_flags, Q, normal_rows, solve_constrained)
            gauge["constrained_solves"] = list(getattr(solve_constrained, "stats", []))
            gauge["correction_condition"] = getattr(solve_constrained, "condition", None)
        if gauge["along_constrained_modes"]:
            removed = True
            for q in ortho:
                q.destroy()
        else:
            if any(inexact_flags):
                # no constrained solve to hand (an exit before any operator was
                # built, or a direct solve that reported failure), or (I - Mᵀ Z)
                # too ill-conditioned to trust: the gauge is removed along the
                # modes, as before #1338
                gauge["along_constrained_modes_skipped"] = True
                condition = getattr(solve_constrained, "condition", None)
                gauge["correction_condition"] = condition
                if condition is not None and not condition < _GAUGE_CORRECTION_MAX_CONDITION:
                    mpi.pprint(
                        f"[rotated_bc] WARNING: the rotation-gauge correction's system "
                        f"(I - Mᵀ Z) has condition number {condition:.3e}, above "
                        f"{_GAUGE_CORRECTION_MAX_CONDITION:.0e} (the correction could cost more "
                        f"than two digits of the solve's tolerance): the directions the "
                        f"solve leaves free are not resolved from the declared modes, "
                        f"so the gauge is removed along the modes instead (#1338). "
                        f"The answer can then depend on the initial guess along "
                        f"those directions.")
            for q in ortho:
                U.axpy(-U.dot(q), q)
                q.destroy()
                removed = True
    gauge["removed"] = removed
    solver._rotated_gauge_report = gauge

    # scatter U → velocity/pressure fields, completing each field's essential
    # (Dirichlet) DOFs. Those are absent from the global vector, so a plain
    # per-field scatter leaves them at ZERO — silently wrong wherever the datum
    # g != 0 (an inhomogeneous Dirichlet wall next to a rotated boundary, #497).
    # The insertion must run on the FULL dm, where the auxiliary vector lives:
    # a sub-DM insertion segfaults when a BC datum references another
    # MeshVariable. _scatter_global_to_fields does exactly that (boundary FEM on
    # the parent local vector, then the per-field split) and carries the same
    # cache-invalidation tail as the native post-solve copy-back.
    # TODO(BUG): DMPlexSNESComputeBoundaryFEM inserts at time=PETSC_MIN_REAL, so
    # a mesh.t-dependent essential datum is written as garbage — same defect on
    # the native copy-back path. See issue #410.
    solver._scatter_global_to_fields(U)
    return removed


def _remove_gauge_along_constrained_modes(U, ortho, inexact_flags, Q, normal_rows,
                                          solve_constrained):
    """Remove from ``U`` (physical frame) the component the solve's remaining
    equations leave free, onto the one state orthogonal to the admitted modes
    ``ortho`` (orthonormal, ``M``). Returns False, changing nothing, if no
    constrained solve is available. COLLECTIVE: every rank walks the same modes.

    The remaining equations are ``(I - P)(Â u + b̂) = 0``, ``P`` the projection onto
    the modes (the residual drops the equations along them). Their solutions are a
    state plus the span of ``Â⁻¹ M``, not of ``M``: on a faceted shell ``Â M`` is not
    zero. With ``c = Mᵀ U`` the answer is ``U - M c + z``, where ``z`` is orthogonal
    to the modes and ``(I - P) Â z = (I - P) Â M c``: it keeps the remaining equations
    as ``U`` had them and has no component along the modes. ``solve_constrained``
    gives ``z`` (:func:`_constrained_mode_solver`)."""
    if not any(inexact_flags):
        return False
    k = len(ortho)
    MtU = np.array([q.dot(U) for q in ortho])
    ortho_rot = []
    for q in ortho:
        q_rot = q.duplicate()
        Q.mult(q, q_rot)
        ortho_rot.append(q_rot)
    # One solve per inexact mode: z_j with (I - P) Â z_j = (I - P) Â m_j. The
    # answer is U - (M - Z) a with (I - Mᵀ Z) a = Mᵀ U. The solve's z is not
    # orthogonal to the modes (Mᵀ Z is not zero), so a comes from this k x k
    # system, not from Mᵀ U alone. An exact mode has Â m = 0 and needs no solve.
    # Each solve is held to the share of the loop's residual target that its mode
    # carries into the answer, 1 / (k |c_j|) of it with c = Mᵀ U.
    Z = []
    try:
        for j, (q_rot, inexact) in enumerate(zip(ortho_rot, inexact_flags)):
            if not inexact:
                z = q_rot.duplicate()
                z.set(0.0)
                Z.append(z)
                continue
            z = solve_constrained(q_rot, ortho_rot, weight=k * abs(MtU[j]))
            if z is None:
                return False
            Z.append(z)
        G = np.eye(k) - np.array([[ortho_rot[i].dot(Z[j]) for j in range(k)]
                                  for i in range(k)])
        # The same matrix on every rank (global dots), so the same verdict. Its
        # natural scale is the identity, so the condition is taken against it:
        # max(1, σ_max) / σ_min, which also reads a G near zero as ill-conditioned
        # (the plain σ_max / σ_min does not see its size).
        sigma = np.linalg.svd(G, compute_uv=False)
        condition = (float(max(1.0, sigma[0]) / sigma[-1]) if sigma[-1] > 0.0
                     else float("inf"))
        solve_constrained.condition = condition
        if not condition < _GAUGE_CORRECTION_MAX_CONDITION:
            # (I - Mᵀ Z) near singular: the free directions are not resolved from
            # the modes, and a would amplify the solves' error by this factor.
            return False
        a = np.linalg.solve(G, MtU)
        correction_rot = ortho_rot[0].duplicate()
        correction_rot.set(0.0)
        for aj, q_rot, z in zip(a, ortho_rot, Z):
            correction_rot.axpy(float(aj), q_rot)
            correction_rot.axpy(-float(aj), z)
        _zero_rows_local(correction_rot, normal_rows)
        correction = U.duplicate()
        Q.multTranspose(correction_rot, correction)
        U.axpy(-1.0, correction)
        correction.destroy()
        correction_rot.destroy()
        return True
    finally:
        for v in Z + ortho_rot:
            v.destroy()


def _constrained_mode_solver(solver, ctx, Aop, normal_rows, use_lu, pressure_vec,
                             abs_target):
    """A ``solve_constrained(m, modes, weight)`` for
    :func:`_remove_gauge_along_constrained_modes`: for an admitted mode ``m``
    (rotated frame), a ``z`` with ``(I - P) Â z = (I - P) Â m``, ``P`` the projection
    onto the admitted ``modes``. Then ``m - z`` lies in the kernel of the solve's
    remaining equations.

    Iterative route: one solve of ``Â z = Â m`` with the KSP the solve built, its null
    space (the admitted modes and, for an enclosed domain, the constant pressure) as
    it is. That KSP satisfies the projected equations, so the solve is of the
    problem's own kind and well conditioned. It is held to ``abs_target / weight``:
    ``abs_target`` is the Newton loop's own increment target in residual units, and
    ``weight`` how much of this mode the answer carries, so the correction changes
    the remaining equations by no more than the loop itself accepted. (Solving
    ``Â w = m`` without the modes in the null space reaches the same directions
    against the near-singular rotations: on a shell at cell 0.3 that took 86 to
    131 s per mode, with the pressure sub-solve at its cap, against about 15 s for
    the whole solve.)

    Direct-LU route: no null space, and ``Â`` (pinned: the pressure row and one
    velocity row per exact mode) is factored exactly, so ``z = m - Â⁻¹ m`` by
    back-substitution. The pins keep ``Â`` non-singular when exact modes are admitted
    too, so this runs for an inexact mode in a mixed set (not yet exercised by a
    test); it returns None only if the solve itself reports failure.

    Each solve's iterations, reason, wall time and sub-solve caps are kept on
    ``solve.stats``. COLLECTIVE."""
    import time

    ksp = ctx["ksp"]

    def solve(m_rot, modes, weight=1.0):
        start = time.perf_counter()
        capped_before = dict(ctx.get("sub_capped", {}))
        z = Aop.createVecRight()
        z.set(0.0)
        if use_lu:
            # Â (pinned) is factored exactly and has no null space here, so
            # z = m - Â⁻¹ m: then (I - P) Â z = (I - P)(Â m - m) = (I - P) Â m.
            w = Aop.createVecRight()
            w.set(0.0)
            b = m_rot.copy()
            ksp.solve(b, w)
            b.destroy()
            if ksp.getConvergedReason() <= 0:
                w.destroy()
                z.destroy()
                return None
            m_rot.copy(z)
            z.axpy(-1.0, w)
            w.destroy()
        else:
            b = Aop.createVecLeft()
            Aop.mult(m_rot, b)
            nsp = ctx.get("nsp")
            if nsp is not None:
                nsp.remove(b)
            target = (None if abs_target is None
                      else abs_target / max(weight, 1.0e-300))
            _set_absolute_target(ksp, target, b, ctx)
            ksp.solve(b, z)
            b.destroy()
            _warn_if_ksp_diverged(ksp, kind="rotated gauge correction")
            if pressure_vec is not None:
                # the constant pressure is the solve's own gauge, fixed elsewhere
                z.axpy(-z.dot(pressure_vec), pressure_vec)
        _zero_rows_local(z, normal_rows)
        capped = ctx.get("sub_capped", {})
        solve.stats.append({
            "its": int(ksp.getIterationNumber()),
            "reason": int(ksp.getConvergedReason()),
            "seconds": round(time.perf_counter() - start, 3),
            "sub_capped": {kk: capped.get(kk, 0) - capped_before.get(kk, 0)
                           for kk in capped}})
        return z

    solve.stats = []
    solve.condition = None
    return solve


def _gather_fields_to_global(solver):
    """Composite global vector built from the solver's current velocity/pressure
    field values (the warm-start initial guess for the rotated Newton loop)."""
    dm = solver.dm
    U = dm.createGlobalVec()
    U.set(0.0)
    for name, var in solver.fields.items():
        sg = U.getSubVector(solver._subdict[name][0])
        solver._subdict[name][1].localToGlobal(var.vec, sg)
        U.restoreSubVector(solver._subdict[name][0], sg)
    return U


def _impose_normal_constraint(u, Q, Qt, normal_rows, datum_map=None):
    """Impose the strong affine constraint ``v_n = ũ_n`` exactly on the composite
    vector ``u``, in place: rotate to the boundary frame (``û = Q u``), zero the
    constrained normal rows, set the prescribed-datum rows to ``sgn·ũ_n``
    (``datum_map``; empty/None ⇒ pure free-slip ``v_n = 0``), rotate back
    (``u = Qᵀ û``). Q is orthogonal, so this is the exact affine projection onto
    the constraint-satisfying set. Keeping every Newton iterate feasible this way
    is what lets the increment problem stay HOMOGENEOUS (``n̂·δ = 0``) — the
    datum never touches the tangent or the increment RHS."""
    uh = u.duplicate()                       # transient projection buffer
    Q.mult(u, uh)
    _zero_rows_local(uh, normal_rows)
    if datum_map:
        _set_rows_local(uh, datum_map)
    Qt.mult(uh, u)
    uh.destroy()


def _backtracking_line_search(u, d, rnorm, rotated_residual, Q, Qt, normal_rows,
                              datum_map=None, max_halvings=8):
    """Backtracking line search on ‖F̂‖ for the rotated Newton/Picard update
    ``u + α d`` (full step α=1 first, halved on failure). Cheap insurance far from
    the solution; α=1 is accepted immediately near it. Every trial iterate is
    snapped back onto the strong ``v_n = ũ_n`` constraint (``datum_map``; free-slip
    when empty) before its residual is measured, so ‖F̂‖ is always evaluated at a
    feasible point.

    Owns all its temporaries' destroys: on acceptance the input ``u`` is destroyed
    and replaced by the accepted iterate. Returns ``(u, improved)``; ``improved``
    is False when no step reduced the residual below ``rnorm`` — the iteration has
    stalled (typically because it is already at the solution) and the caller should
    stop rather than accept a non-decreasing step. Also returns the accepted step
    length ``alpha`` (0.0 on a stall), which the loop records per increment."""
    alpha = 1.0
    for _ls in range(max_halvings):
        utry = u.copy()
        utry.axpy(alpha, d)
        _impose_normal_constraint(utry, Q, Qt, normal_rows, datum_map)
        Ftry = rotated_residual(utry)
        fnorm = Ftry.norm()
        Ftry.destroy()
        if fnorm < rnorm:
            u.destroy()
            return utry, True, alpha
        utry.destroy()
        alpha *= 0.5
    return u, False, 0.0


def solve_rotated_freeslip(solver, boundaries, remove_rotation_gauge=True,
                           verbose=False, zero_init_guess=True, picard=0,
                           rtol=None, atol=None, stol=1.0e-8, max_it=50,
                           force_operator_refresh=False):
    """THE rotated strong-free-slip solve (linear and nonlinear models alike): a
    manual outer Newton/Picard loop that rotates the residual F(u), the Jacobian
    J(u) and the strong ``v_n = ũ_n`` constraint (``ũ_n = 0`` for pure free-slip;
    a prescribed wall-normal datum via ``solver._rotated_freeslip_datum``) EVERY
    iteration, reusing the validated self-contained rotated fieldsplit-Schur solve
    (``_solve_rotated_iterative``, incl. custom geometric FMG / GAMG velocity block
    and the rotated coupled null space) for each Newton increment.

    A LINEAR model needs no separate path: the first increment from a cold start is
    assembled at rest and already solves the problem (with a datum it is exactly the
    affine-lift solve), so the loop converges at the next residual check — one
    linear solve, plus two cheap residual evaluations. There is therefore no
    up-front nonlinearity probe; the loop self-terminates. Direct LU per increment
    (a serial PC-free diagnostic arbiter, e.g. for TI anisotropy experiments) is
    opt-in via ``solver._rotated_use_lu``.

    Why a manual loop rather than ``snes.solve()``: the rotated operator ``Q A Qᵀ``
    (a ``ptap`` result) carries no DM field information, so PETSc's DM-coupled
    fieldsplit + geometric-MG cannot precondition it (SUBPC_ERROR); the increment
    must be solved by the IS-based self-contained fieldsplit. Driving that from a
    manual Newton loop keeps the whole validated linear machinery and imposes the
    strong constraint exactly at every iterate.

    Each iteration (unknown carried in the CARTESIAN frame ``u``; the increment is
    solved in the rotated frame ``û = Q u``). Every ACCEPTED iterate is FEASIBLE
    (``v_n = ũ_n`` imposed exactly), so increments satisfy the homogeneous
    constraint ``n̂·δ = 0`` and the datum never enters the tangent. The one
    exception is a cold start with a non-zero datum, where the first increment
    carries the datum jump through the affine lift (see the initial-guess comment
    in the body — snapping the zero state onto the datum creates a boundary-strip
    strain state whose nonlinear tangent is unusable):
      * ``F = computeFunction(u)``  → Cartesian residual (native essential BCs on
        other boundaries already applied by the DM);
      * ``F̂ = Q F``, zero ``F̂`` at the constrained normal rows (the constraint
        residual is 0 there — the iterate is feasible); converge on ‖F̂‖;
      * ``Ĵ = Q J(u) Qᵀ`` with ``zeroRowsColumns(normal_rows)``;
      * solve ``Ĵ δ̂ = −F̂``, ``δ = Qᵀ δ̂``, with a ‖F̂‖ backtracking line search;
      * ``u += α δ`` and re-impose ``v_n = ũ_n`` exactly.

    The tangent used by ``computeJacobian`` is the solver's own (``consistent_jacobian``
    → Picard / Newton / continuation), so the rotated loop inherits the same tangent
    the standard path would use. The converged Cartesian residual is stashed as the
    constraint reaction for σ_nn recovery (``boundary_normal_traction``).

    Tangent / warmup handling (mirrors the standard ``solve`` path so nothing is
    silently ignored):

    * ``consistent_jacobian == "continuation"`` — a two-phase Picard→Newton solve via
      the ``constants[]``-routed blend α: phase 1 holds α=0 (frozen/Picard tangent) to
      the loose ``solver.newton_switch_rtol`` (and at least ``picard`` iterations if
      given) to enter Newton's basin; phase 2 sets α=1 (consistent Newton tangent) and
      drives to the requested tolerance. α is restored to 0 afterwards.
    * ``consistent_jacobian is True`` (the default, consistent Newton) with
      ``picard > 0`` — exactly ``picard`` Picard steps, then Newton, on the blended
      Jacobian ``solve()`` compiles for the warm-up; ``solve()`` passes the cold start's
      automatic step as ``picard=1`` (``_plan_picard_warmup``). Called directly, without
      that compile, a nonlinear residual **raises** ``NotImplementedError`` rather than
      silently ignoring the request.
    * ``consistent_jacobian is False`` (frozen/Picard) — the whole solve is already the
      frozen tangent, so ``picard`` is inherently satisfied.

    Returns
    -------
    dict
        The solve result consumed by ``boundary_normal_traction`` /
        ``dynamic_topography_field`` (as their ``solve_result`` argument), with keys:

        * ``"Q"``, ``"Qt"`` — the rotation and its transpose (PETSc Mats);
        * ``"reaction"`` — the converged Cartesian residual F(u), stashed as the
          constraint reaction for σ_nn recovery (for a linear residual this equals
          the assembled ``A·u − b`` exactly);
        * ``"U"`` — the Cartesian solution (the zero guess when ``"linear_failure"``
          is set);
        * ``"linear_failure"`` — ``None``, or the message the caller raises: a
          cold start whose first linear solve failed, with no opt-out (#907). The
          fields are then not written, and ``"rotation_gauge"`` is ``None``;
        * ``"normal_rows"`` — global rows of the constrained normal components;
        * ``"boundaries"`` — the boundary specs the rotation was built from;
        * ``"rotation_gauge_removed"`` — whether a rigid-rotation gauge was projected out;
        * ``"rotation_gauge"`` — how that was decided: how many rigid-body modes
          were offered, and per mode the constraint violation, the operator
          violation and the verdict. Two solves of the same system that both
          converge can still differ by an admitted gauge mode, and this is the
          only place that decision is visible;
        * ``"ksp_reason"`` — converged-reason of the LAST Newton increment's KSP;
        * ``"ksp_its"`` — list of linear iteration counts, one per Newton iteration;
        * ``"nonlinear_iterations"``, ``"converged"`` — outer-loop count (the number
          of Newton increments solved, ``== len(ksp_its)``) and status;
        * ``"rnorm"``, ``"rnorm0"`` — the final rotated residual norm ‖F̂‖ and the
          first one measured, at the initial guess (zero on a cold start whose only
          forcing is a prescribed datum; the solve report then gives no reduction);
        * ``"ref"`` — the scale the relative tolerance is measured against: the
          largest of ``rnorm0``, ``fnorm_rest`` where the rest-state residual was
          measured, and, on a cold start that lifts a datum, the norm of the
          lifted right-hand side on the free rows (the forcing the datum exerts
          on the interior, #883);
        * ``"atol_floor"``, ``"floor_scale"`` — the absolute floor of the test
          ``‖F̂‖ <= rtol·ref + atol`` and its scale S (#1423): with no user
          ``snes_atol`` the floor is ``min(1e-9, rtol)·S``, S the residual at rest
          (zero velocity and pressure, the wall datum imposed, the stress history
          in the fields); a user's ``snes_atol``, zero included, is the floor as
          given and S is None;
        * ``"fnorm_rest"`` — the rest-state residual ‖F̂(0)‖, measured only for a
          warm start of a stationary equation; ``None`` otherwise;
        * ``"rnorm_history"`` — the residual norm at each pass of the loop, the
          final measuring pass included;
        * ``"line_search_alpha"`` — the step length taken for each increment: 1 for
          a full step, the backtracked fraction, or 0 where the increment was
          not applied (a step-norm exit, or a line search that stalled);
        * ``"vel_its_last"``, ``"pres_its_last"`` — per increment, the iteration
          counts of the velocity and pressure sub-solves at their last
          application in that increment; ``None`` entries on the direct and
          vector routes, which have no such sub-solves. Both lists are empty
          when no increment was solved: a warm start that converges at
          iteration 0, or a cold start with zero residual and no datum;
        * ``"continuation_switched"`` — whether the Picard→Newton tangent switch fired;
        * ``"picard_steps"`` — the Picard (frozen-tangent) iterations taken first;
        * ``"continuation_switch_iteration"`` — the iteration it fired at (``None``
          if it did not);
        * ``"rotation_reused"`` — the GEOMETRY tier (Q/Qt/constrained rows/
          prolongation) came from the cross-solve cache;
        * ``"workspace_reused"`` — the iteration-0 operator fast path fired
          (Jacobian assembly, ptap and PCSetUp all skipped — see the workspace
          reuse block comment above ``_operator_coefficient_variables``).

    ``force_operator_refresh=True`` disables the iteration-0 fast path for this
    solve (used by ``time=`` solves: the DM time reaches the kernels through
    ``petsc_t``, which no state counter or constants value can see).

    ``max_it`` caps the Newton increments; the solver passes a user-set
    ``snes_max_it``, else 50 (#920). The pass after the last increment only
    measures the residual, so a solve that converges in ``max_it`` reports
    converged, and ``max_it=0`` is one residual evaluation (a cold datum lift
    is then not applied). A negative cap carries PETSc's meaning: -3
    (``PETSC_UNLIMITED``) lifts the cap to PETSc's function-count limit of
    10000, and -1 and -2 are the default of 50.
    Staged Picard steps count against the cap, unlike the standard path's
    warm-up.
    """
    # this solve's verdict on the declared modes: from the null space it builds, or from
    # the cached one it reuses; None until either is known
    solver._rotated_declared_modes_exempt = None
    if getattr(solver, "snes", None) is None:
        solver._setup_pointwise_functions()
        solver._setup_discretisation()
        solver._setup_solver()
    dm = solver.dm
    snes = solver.snes
    snes.setUp()
    # Attach the auxiliary vector before ANY assembly. Callers that enter this
    # loop directly (fault_contact.solve_with_fault) bypass the native solve()
    # preamble that normally does this, so a form referencing an auxiliary
    # MeshVariable would read a NULL aux array in the first kernel (segfault),
    # and a repeat solve would read STALE auxiliary values after the fields
    # change between calls. Redundant (and cheap) when the native dispatch
    # already attached it.
    solver.mesh.update_lvec()
    solver.dm.setAuxiliaryVec(solver.mesh.lvec, None)
    # record=False: the public solve() that dispatched here has already
    # announced this solver to the step transcript. This push is for THIS
    # function's own assembly; recording it again reports one operator as two.
    solver._update_constants(record=False)
    if rtol is None:
        rtol = float(solver.tolerance)
    # atol=None: the absolute floor follows the problem's size (#1423); a number
    # (a user's snes_atol, zero included) is absolute and used as given
    atol_user = atol
    floor_c = min(_ROTATED_FLOOR_RELATIVE, rtol)
    # A negative cap carries PETSc's meaning. PETSC_UNLIMITED lifts the cap;
    # PETSc still stops at its function-count limit (snes_max_funcs, 10000),
    # and this loop evaluates one residual per increment, so it stops there
    # too. PETSC_DETERMINE and PETSC_CURRENT are the default of 50 (PETSc
    # refuses anything lower when it reads the option).
    if max_it == PETSc.UNLIMITED:
        max_it = 10000
    elif max_it < 0:
        max_it = 50

    # Resolve the tangent / warmup policy (see the docstring). ``continuation`` runs a
    # staged α=0 → α=1 solve. Under the consistent tangent (the default) picard>0 runs
    # the same staging on the blended Jacobian that solve() compiled for it
    # (_plan_picard_warmup, staged_loop), including the cold start's automatic step;
    # the frozen tangent already satisfies a warmup.
    mode = getattr(solver, "consistent_jacobian", False)
    continuation = (mode == "continuation"
                    or (mode is True and bool(picard) and picard > 0
                        and getattr(solver, "_picard_blend", False)))
    if picard and not continuation and mode is True:
        # The ONLY place linearity must be known in advance (hence the lazy probe —
        # two trial assemblies, paid only by this contradictory configuration): a
        # Picard warmup is meaningless for a linear residual, so ignore it there;
        # for a genuinely nonlinear model pure Newton has no frozen tangent
        # compiled in to warm up with, so fail loudly.
        # Reached only when the blended Jacobian was not compiled for the warm-up,
        # i.e. by calling this function directly without solve()'s planning
        # (_plan_picard_warmup compiles it whenever it plans a step).
        if solver._residual_is_nonlinear():
            raise NotImplementedError(
                f"rotated loop (rotated free slip or a fault contact): a Picard->Newton "
                f"warm-up (picard={picard}) under consistent_jacobian=True needs the "
                "blended Jacobian, which solve() compiles when it plans the warm-up; this "
                "solver reached the loop without it. Call it through solver.solve(picard=N), "
                "or use consistent_jacobian='continuation', or drop picard to run pure "
                "Newton.")
        picard = 0
    switch_rtol = max(float(getattr(solver, "newton_switch_rtol", 1.0e-2)), rtol)
    if continuation:
        solver._set_newton_alpha(0.0)            # start in the Picard phase

    # Q, the custom-FMG prolongation, the coupled null space and the datum values
    # depend only on the geometry / normals / prescribed surface field (NOT the
    # solution), so build them ONCE and reuse each step. The datum ũ_n enters the
    # iteration ONLY through the feasible-iterate projection below: every iterate
    # carries v_n = ũ_n exactly, so the Newton increment satisfies the HOMOGENEOUS
    # constraint n̂·δ = 0 and the per-iteration operator treatment (zeroRowsColumns
    # with no lift, tangent transparency, custom_Pl, nullspace) is unchanged from
    # pure free-slip.
    datum_specs = getattr(solver, "_rotated_freeslip_datum", None)
    # Direct LU per increment: no FMG prolongation / null space to build — the
    # gauge is fixed by one pressure pin instead (see _global_pressure_pin).
    use_lu = bool(getattr(solver, "_rotated_use_lu", False))
    # The pin is decided ONCE, here, because the residual has to agree with the
    # operator about it. The direct path replaces the pinned pressure row with
    # the identity, so that equation is no longer part of the system being
    # solved; a residual that still counts it can never fall below whatever sits
    # there, and the loop then iterates to max_it against a floor it has itself
    # defined as unreachable. Measured before this was hoisted: the velocity
    # residual reached 6e-12 at the first increment and the remaining |F̂| was
    # the pinned DOF alone, bit-identical for eight further no-op iterations.
    lu_pin, lu_pinned = (_global_pressure_pin(dm) if (use_lu and "pressure" in solver._subdict)
                         else (None, False))
    # the velocity rows pinned to fix exact rotation modes on the direct route, the
    # same list on every rank (set with the modes, on the first Newton step)
    lu_velocity_pins = []
    interface_laws = bool(getattr(solver, "_fault_interface_laws", {}))

    # ---- cross-solve workspace cache (issue #417; see the block comment
    # above _operator_coefficient_variables for the tier design) ----
    # Forfeited for LU (per-solve pin/factorisation), prescribed datum (the
    # datum values are re-evaluated from possibly-changed fields inside
    # build_rotation) and fault interface laws (solution-dependent interface
    # tangent + Picard-lagged normal stress) — correctness first.
    cache_allowed = not (use_lu or datum_specs or interface_laws)
    cache = getattr(solver, "_rotated_linear_cache", None)
    if cache is not None and not cache_allowed:
        _destroy_rotated_linear_cache(cache)
        solver._rotated_linear_cache = None
        cache = None

    geometry_sig = _rotated_geometry_signature(solver, boundaries) \
        if cache_allowed else None
    coefficient_variables = None
    coefficient_states = None
    operator_sig = None
    if cache_allowed:
        # The constants signature carries the JIT key: the kernels the cached
        # enumeration was read from. The enumeration is reused only for the same
        # kernels; a rewire that adds a coefficient variable re-enumerates, so
        # the new variable is watched whether or not the rewire also tore the
        # workspace down (#546, m3).
        current_sig = _operator_constants_signature(solver)
        cached_sig = cache.get("operator_sig") if cache is not None else None
        same_kernels = (current_sig is not None and cached_sig is not None
                        and cached_sig[0] == current_sig[0])
        if cache is not None and cache.get("geometry_sig") == geometry_sig \
                and same_kernels and cache.get("coefficient_variables") is not None:
            coefficient_variables = cache["coefficient_variables"]
        else:
            coefficient_variables = _operator_coefficient_variables(solver)
        if coefficient_variables is not None:
            coefficient_states = _coefficient_states(coefficient_variables)
            # The state counters alone are BLIND to rampable UWexpression
            # constants (#416: value changes bump nothing) — the constants
            # signature is the other half of the key.
            operator_sig = current_sig

    op_ok = False
    if cache is not None:
        geom_ok = cache.get("geometry_sig") == geometry_sig
        # the KSP context was built for one tolerance: its KSP tolerances and which
        # rotations it projects (_projection_threshold) follow it. A new tolerance
        # drops the context alone; the rotation, the operator and the prolongation
        # are the geometry's, and rebuilding the prolongation costs memory (#964 r5)
        tol_ok = cache.get("tolerance") == float(solver.tolerance)
        op_ok = (geom_ok
                 and not force_operator_refresh
                 and coefficient_states is not None
                 and operator_sig is not None
                 and cache.get("coefficient_states") == coefficient_states
                 and cache.get("operator_sig") == operator_sig)
        # COLLECTIVE verdict: state counters are bumped by rank-local data
        # writes, so a rank-divergent match here would desync the collective
        # assembly/PCSetUp calls the verdict gates (the np>1 deadlock class).
        if mpi.size > 1:
            verdicts = mpi.comm.allgather((bool(geom_ok), bool(op_ok), bool(tol_ok)))
            geom_ok = all(v[0] for v in verdicts)
            op_ok = all(v[1] for v in verdicts)
            tol_ok = all(v[2] for v in verdicts)
        if not geom_ok:
            # Null before destroying — same double-destroy discipline as
            # _reset_rotated_solver_cache (#543 review, m4).
            solver._rotated_linear_cache = None
            stale, cache = cache, None
            _destroy_rotated_linear_cache(stale)
        elif not tol_ok:
            _destroy_rotated_ksp_ctx(cache.get("ctx"))
            cache["ctx"] = None
        if cache is not None and not op_ok:
            # The operator values are about to be refreshed in place; poison
            # the stored key NOW so an exception mid-refresh cannot leave a
            # stale signature that later matches half-updated values.
            cache["operator_sig"] = None

    if cache is not None:
        Q, Qt = cache["Q"], cache["Qt"]
        normal_rows = cache["normal_rows"]
        # cache_allowed excludes datum solves; a fixed pin's datum rides the cache
        datum_map = dict(cache.get("pin_datum", {}))
        custom_Pl = cache.get("custom_Pl")
        rotation_reused = True
    else:
        Q, Qt, normal_rows, datum_map = build_rotation(solver, boundaries, datum_specs)
        custom_Pl = None if use_lu else _build_rotated_custom_Pl(solver, Q, normal_rows)
        rotation_reused = False
        if getattr(solver, "_rotated_pins_live", False):
            # a pinned value on a reduced row is read at every solve (#939)
            cache_allowed = False

    # The iteration-0 fast path: skip Jacobian assembly / ptap / PCSetUp when
    # the operator key proves nothing operator-relevant changed AND the
    # previous solve behaved linearly (converged in <= 1 increment). For a
    # genuinely nonlinear model the cached operator is the LAST solve's
    # converged tangent, not this iterate's, so the skip would only trade one
    # assembly for one wasted increment — the linear hint is self-measured,
    # no up-front nonlinearity probe.
    reuse_operator = bool(cache is not None and op_ok
                          and cache.get("linear_hint", False))
    workspace_reused = False

    # Interface constitutive laws (fault_contact.add_viscous_fault_bc /
    # add_coulomb_fault_bc): the assembler caches the fault-trace geometry
    # once; each iterate it adds the interface force ∫τ(V)δV to the rotated
    # residual and the CONSISTENT tangent 2·(dτ/dV)·M to the rotated
    # operator — full Newton in V, the stiff direction. (Only a future
    # reaction-fed σ_n argument would be Picard-lagged, by choice.)
    interface = None
    if interface_laws:
        from underworld3.utilities import fault_contact
        interface = fault_contact._InterfaceAssembler(solver)
    # The null space is built INSIDE the loop, after the first Jacobian assembly:
    # _mode_satisfies_constraints verifies each candidate mode against the
    # ASSEMBLED operator (‖J·m‖ ≈ 0), which an unassembled J cannot support.
    # A cached ctx carries the (geometry-tier) null space it was built with.
    nsp = cache["ctx"].get("nsp") if (cache is not None
                                      and cache.get("ctx")) else None

    # initial guess (cartesian, composite): warm-start from the fields or zero.
    # A prescribed datum on a COLD start is imposed through the FIRST increment's
    # affine lift (zeroRowsColumns x/b at the rest-state tangent),
    # NOT by snapping the zero state: v_n = ũ_n over a zero interior manufactures an
    # extreme boundary-strip strain rate whose shear-thinning tangent linearises so
    # badly that no line-searched step descends (measured: first step 4 orders too
    # large, f(α) > f(0) down to α=2⁻¹¹). Assembling the first tangent at rest and
    # letting the increment carry the datum jump gives the smooth regularised-
    # viscosity response instead; every later iterate is feasible and the
    # increments are homogeneous. A warm start is assumed smooth (the previous
    # converged state) and takes the exact affine snap directly.
    # x̂ (the prescribed rotated-frame datum as a composite vector) does double
    # duty, as in the linear path: its collective PETSc norm is the rank-consistent
    # datum-activity flag (datum_map is rank-local — per-rank branching on it
    # desyncs the zeroRowsColumns variant and the line-search collectives, the
    # np>1 deadlock class), and it is the ready-made lift vector for the
    # cold-start first increment.
    xhat = dm.createGlobalVec()
    xhat.set(0.0)
    _set_rows_local(xhat, datum_map)
    datum_active = xhat.norm() > 0.0
    lift_datum = datum_active and zero_init_guess
    if not lift_datum:
        xhat.destroy()
        xhat = None
    if zero_init_guess:
        u = dm.createGlobalVec()
        u.set(0.0)
    else:
        u = _gather_fields_to_global(solver)
    # a zero initial guess, read before the datum is imposed on it: a failed
    # first step would leave nothing (#907)
    cold_start = zero_init_guess or u.norm() == 0.0
    if not lift_datum:
        _impose_normal_constraint(u, Q, Qt, normal_rows, datum_map)

    J, Jp = snes.getJacobian()[:2]
    # A vector solver (the thin sheet) has the velocity alone: no pressure
    # block, no Schur complement, no pressure gauge. Every pressure site below
    # is gated on this.
    has_pressure = "pressure" in solver._subdict
    pres_is = solver._subdict["pressure"][0] if has_pressure else None
    Fc = dm.createGlobalVec()
    reaction = dm.createGlobalVec()          # the final (un-zeroed) Cartesian residual

    # Reused across Newton iterations: the rotated operator (ptap-with-result), the
    # 1/mu pressure-mass Schur pmat (values refreshed in place), the constraint
    # diagonal scale (frozen at the first tangent — only the magnitude matters),
    # and the KSP/PC context (fieldsplit ISs, FMG hierarchy, GAMG setup survive).
    # A cross-solve cache seeds all of them — the STRUCTURE tier: same objects,
    # values refreshed in place unless the iteration-0 fast path fires.
    Ahat = cache["Ahat"] if cache is not None else None
    Atot = None
    ctx = cache["ctx"] if cache is not None else None
    Mp = ctx["Mp"] if ctx is not None else None
    if ctx is not None and "sub_capped" in ctx:
        # the counts are this solve's, not the cached context's lifetime
        ctx["sub_capped"].update(velocity=0, pressure=0)
    if ctx is not None:
        # the cached null space is this solve's, even when it exits at its first
        # residual check, and so is the verdict on the declared modes it was built with
        solver._rotated_declared_modes_exempt = ctx.get("declared_exempt")
    diag_scale = cache["diag_scale"] if cache is not None else None
    lin_its = []
    # per-iteration records for campaign diagnostics: |F̂| at each iteration start,
    # and the step accepted for each increment (0.0: not applied)
    rnorm_history = []
    line_search_alpha = []
    # velocity / pressure sub-KSP LAST-APPLICATION counts, one per Newton increment
    # (iterative path only — the direct-LU path has no sub-KSPs and records None)
    vel_its_last = []
    pres_its_last = []

    # With the constant-pressure nullspace active, the outer residual is measured
    # in the pressure-gauge QUOTIENT space: the inner KSP projects the constant
    # mode out of every increment (it is the gauge of an enclosed incompressible
    # domain), so the loop cannot reduce that component and must not measure it.
    # On a DEFORMED faceted boundary the component is not exactly zero — free
    # tangential DOFs carry a small net flux through the node-vs-facet normal
    # mismatch, an irreducible discrete incompatibility (measured: an unprojected
    # outer norm floors at rel ~2e-3, 100% pressure rows, and the line search
    # stalls against the constant offset). This mirrors PETSc's own projected
    # residual for singular systems. The Cartesian reaction stash is UNPROJECTED
    # (σ_nn reads velocity rows only).
    use_pnull = has_pressure and bool(getattr(solver, "_petsc_use_pressure_nullspace", False))
    # the datum's net flux, when the domain is declared enclosed (#1296)
    datum_flux = _datum_net_flux(solver, datum_specs) if (use_pnull and datum_specs) else None
    datum_flux_ratio = (abs(datum_flux[0]) / datum_flux[1]
                        if datum_flux and datum_flux[1] > 0.0 else 0.0)
    solver._rotated_datum_flux = datum_flux
    if _NET_FLUX_WARN < datum_flux_ratio <= _NET_FLUX_REFUSE:
        mpi.pprint(f"[rotated_bc] WARNING: the wall-normal datum has a net flux of "
                   f"{datum_flux[0]:.3e} ({datum_flux_ratio:.2e} of its scale ∫|g| ds = "
                   f"{datum_flux[1]:.3e}) through a boundary declared enclosed "
                   f"(petsc_use_pressure_nullspace). This is a real flux of the datum on "
                   f"the walls as they are (a moved wall changes the datum's flux): the "
                   f"solution violates mass conservation by that amount.")
    # L2 norm of the LAST projected-out gauge component (|mean|·√N over the
    # pressure rows) — kept observable so an INCOMPATIBLE datum cannot hide
    # behind the projection (see the guard after the Newton loop).
    pnull_gauge = [0.0]
    # The rigid-rotation gauge likewise: when rotation modes are a genuine null
    # space of the operator (a drag-free sheet on a sphere, a free-slip shell),
    # the inner KSP cannot reduce the residual's component along them, so the
    # outer norm is measured in that quotient space too. A viscous forcing has no
    # such component by construction; a viscoelastic stress history on the
    # faceted surface does (measured: the Newton loop floored at rel 1e-4 on a
    # tidally flexed Maxwell sheet, with the linear solves converged).
    rot_modes = []                           # orthonormal, velocity-only, rotated frame
    rnull_gauge = [0.0]

    def _collect_rotation_modes(nullspace):
        for m in rot_modes:
            m.destroy()
        rot_modes.clear()
        if nullspace is None:
            return
        for v in nullspace.getVecs():
            if has_pressure:
                sp = v.getSubVector(pres_is)
                is_pressure = sp.norm() > 0.0
                v.restoreSubVector(pres_is, sp)
                if is_pressure:
                    continue
            m = v.copy()
            for q in rot_modes:                      # Gram-Schmidt
                m.axpy(-m.dot(q), q)
            nm = m.norm()
            if nm > 0.0:
                m.scale(1.0 / nm)
                rot_modes.append(m)
            else:
                m.destroy()

    _collect_rotation_modes(nsp)

    def rotated_residual(uvec, keep_cartesian=False):
        snes.computeFunction(uvec, Fc)
        if keep_cartesian:
            Fc.copy(reaction)                # stash the Cartesian reaction for σ_nn
            if interface is not None:
                # Picard-lag the reaction-fed normal stress into the laws:
                # the stash IS the pure transmitted traction at this iterate
                # (the interface force is added below, after it). Updated
                # only at ITERATION STARTS — line-search trials
                # (keep_cartesian=False) evaluate against the frozen sigma,
                # which is what makes the lag a consistent comparison.
                # Iteration 0 sees a zero state: a reaction-fed law starts
                # frictionless and tightens as the stress field forms.
                interface.update_normal_stress(solver, reaction)
        Fh = Fc.duplicate()
        Q.mult(Fc, Fh)
        if interface is not None:
            # interface constitutive force on the slip rows, evaluated at
            # THIS iterate (the pair's equal-and-opposite tractions, already
            # in the rotated frame)
            interface.residual_add(solver, uvec, Fh)
        _zero_rows_local(Fh, normal_rows)
        if use_pnull:
            sp = Fh.getSubVector(pres_is)
            n_p = sp.getSize()
            mean = sp.sum() / max(n_p, 1)
            sp.shift(-mean)                  # project out the pressure-gauge mode
            Fh.restoreSubVector(pres_is, sp)
            pnull_gauge[0] = abs(mean) * (max(n_p, 1) ** 0.5)
        if lu_pin is not None:
            # Same reason as normal_rows: the pinned row is not an equation the
            # solve is trying to satisfy, so it is not evidence about convergence.
            # AFTER the gauge projection: zeroed first, the pinned row's residual
            # became a pressure mean that the projection spread over every other
            # pressure row, which then solved a shifted problem. A pin beside a
            # Dirichlet wall, where the lifted velocity has divergence, stalled
            # the direct solve at 2e-5 and 4-6 % off in slip (#899).
            _zero_rows_local(Fh, [lu_pin])
        if rot_modes:
            removed = 0.0
            for m in rot_modes:              # project out the rotation-gauge modes
                c = Fh.dot(m)
                Fh.axpy(-c, m)
                removed += c * c
            rnull_gauge[0] = removed ** 0.5
        return Fh

    # Convergence reference, by the equation's rule (_resolved_reference_rule,
    # docs/developer/design/CONVERGENCE_REFERENCE_POLICY_2026-11.md). A stationary
    # equation measures max(initial residual, REST-STATE residual ‖F̂(0)‖): a warm
    # start's own initial residual is small, and rtol relative to it demands
    # ever-more absolute accuracy the better the guess (the warm-start rtol trap: the
    # FS time loop stalled at rel~2e-3 of its warm start while being far below
    # tolerance on the physical scale). The rest-state residual is the problem's
    # intrinsic forcing scale; a cold start's r0 IS that scale, so nothing changes
    # there. An equation with memory (a viscoelastic step) measures its own initial
    # residual, the step's change: ‖F̂(0)‖ there is the whole field.
    fnorm_rest = None
    if not zero_init_guess and solver._resolved_reference_rule() == "stationary":
        z = dm.getGlobalVec()
        z.set(0.0)
        Fz = rotated_residual(z)
        fnorm_rest = Fz.norm()
        Fz.destroy()
        dm.restoreGlobalVec(z)

    # The scale S of the absolute floor (#1423): the residual at rest, with the
    # wall datum imposed and the history in the fields. A cold start's r0 is that
    # residual (a lifted datum joins below), and so is a stationary warm start's
    # rest-state residual; a warm start of an equation with memory (whose
    # reference is the step's own r0) or one with a datum (which F̂(0) ignores)
    # measures it here, one residual more. Collective: every rank takes the same
    # branch (zero_init_guess, the reference rule and the datum flag agree).
    def rest_scale():
        z = dm.getGlobalVec()
        z.set(0.0)
        if datum_active:
            _impose_normal_constraint(z, Q, Qt, normal_rows, datum_map)
        Fz = rotated_residual(z)
        n = Fz.norm()
        Fz.destroy()
        dm.restoreGlobalVec(z)
        return n

    s_rest = None
    if atol_user is None and not zero_init_guess and (fnorm_rest is None or datum_active):
        s_rest = rest_scale()

    # A default warm start whose old field is a worse guess than zero starts from
    # rest, the wall datum imposed (#1450; the rule and its exclusions are the
    # solver's, _may_start_from_zero_in_place_of). The comparison is with the load
    # scale S, floored as the reference is for an equation that declares its
    # round-off. One residual more, only for a stationary warm start the solve chose
    # itself. Collective: every rank takes the same branch.
    started_from_zero = False
    if (not zero_init_guess and fnorm_rest is not None
            and getattr(solver, "_start_from_zero_if_worse", False)):
        S = s_rest if s_rest is not None else (rest_scale() if datum_active else fnorm_rest)
        round_off = getattr(solver, "_residual_round_off", None)
        if round_off is not None and rtol > 0:
            S = max(S, round_off(u.getSize()) / rtol)
        Fu = rotated_residual(u)
        r_old = Fu.norm()
        Fu.destroy()
        if solver._may_start_from_zero_in_place_of(r_old, S):
            u.set(0.0)
            _impose_normal_constraint(u, Q, Qt, normal_rows, datum_map)
            cold_start = True
            started_from_zero = True

    def floor_for(ref_now):
        """``(atol, S)`` for the current reference: the user's floor as given, or
        ``min(1e-9, rtol)·S``."""
        if atol_user is not None:
            return atol_user, None
        scale = ref_now if s_rest is None else max(ref_now, s_rest)
        return floor_c * scale, scale

    atol, floor_scale = atol_user, None
    r0 = None
    ref = None
    last_reason = 0
    iters = 0
    did_assemble = False
    converged = False
    # Reported on the SNES at the end. The loop, not the SNES, is the nonlinear
    # solve for a rotated problem: every SNES call inside it evaluates ONE
    # residual or tangent, so the SNES's own reason describes a linear step and
    # stays 0 for the solve as a whole. The generic solver's convergence check
    # reads ``snes.getConvergedReason() > 0``, so leaving it unset reports every
    # rotated solve as unconverged — including ones that converged at rel 1e-8.
    exit_reason = _SNES_DIVERGED_MAX_IT
    linear_failure = None
    # a failed preconditioner stays latched in the KSP (PCMG and PCREDUNDANT
    # never reset it): a workspace that failed hard is not cached
    failed_hard = False
    phase = "picard" if continuation else "newton"
    switch_iteration = None
    picard_steps = 0                     # Picard (frozen-tangent) iterations taken
    # max_it increments, then one more pass that only measures the residual,
    # as PETSc's SNES tests after its max_it-th update: a cap of N then
    # reports a solve that converged in N as converged, and a cap of 0 is one
    # residual evaluation (#920)
    for iters in range(max_it + 1):
        Fhat = rotated_residual(u, keep_cartesian=True)
        rnorm = Fhat.norm()
        rnorm_history.append(float(rnorm))
        if r0 is None:
            r0 = rnorm
            ref = max(r0, fnorm_rest) if fnorm_rest is not None else r0
            # An equation whose loads can balance at rest (an initial stress in
            # equilibrium) declares its residual's round-off, and the reference
            # is floored there as on the classic route (_reference_residual).
            # Solvers that declare none are unchanged.
            round_off = getattr(solver, "_residual_round_off", None)
            if round_off is not None and rtol > 0:
                ref = max(ref, round_off(u.getSize()) / rtol)
            atol, floor_scale = floor_for(ref)
        if verbose:
            mpi.pprint(f"[rotated_bc] nonlinear iter {iters:2d}  |F̂|={rnorm:.6e}  "
                       f"rel={rnorm/(ref+1e-300):.3e}  [{phase}]")
        # residual convergence (relative to the reference scale, plus an absolute
        # floor, relative to the problem's size, so an already-converged warm start
        # does not chase machine noise).
        if rnorm <= rtol * ref + atol and not (lift_datum and iters == 0):
            # (the lift of a cold-start datum rides the first increment, so a
            # zero residual at u = 0 is not convergence until it has been applied)
            converged = True
            exit_reason = _SNES_CONVERGED_FNORM_RELATIVE
            Fhat.destroy()
            break
        if iters == max_it:
            Fhat.destroy()
            break
        # Switch the frozen (Picard, α=0) tangent to the consistent (Newton, α=1) one.
        # Under consistent_jacobian=True, `picard` means what it means on the standard
        # path: exactly that many Picard steps, then Newton (the cold start's automatic
        # one is picard=1). Under "continuation", once the residual has dropped into
        # Newton's basin (the loose newton_switch_rtol) and at least `picard` Picard
        # iterations have run. The basin is measured against the convergence
        # reference, not r0: a warm start is already in the basin, and against its
        # own residual it had to shrink that a hundredfold under Picard first (12 of
        # 13 iterations on the power-law box).
        in_basin = mode is True or rnorm <= switch_rtol * ref
        if (continuation and phase == "picard" and in_basin
                and iters >= picard and not (lift_datum and iters == 0)):
            solver._set_newton_alpha(1.0)
            phase = "newton"
            switch_iteration = iters
            picard_steps = iters
            if verbose:
                mpi.pprint(f"[rotated_bc] continuation: Picard→Newton at iter {iters} "
                           f"(rel |F̂| {rnorm/(ref+1e-300):.2e})")
        # Iteration 0 may ride the cross-solve fast path: the cached Ahat still
        # holds the rotated, constraint-eliminated operator and the cached
        # KSP/PC is set up on it. Every LATER iteration always reassembles —
        # that, plus the exact residual measured at every iterate, is the
        # structural safety net: a wrong skip costs one extra increment, never
        # a stale solution.
        assemble = not (reuse_operator and iters == 0)
        if assemble:
            did_assemble = True
            snes.computeJacobian(u, J, Jp)   # Jp carries the 1/mu mass (Schur pmat)
            if Ahat is None:
                Ahat = J.ptap(Qt)
            else:
                J.ptap(Qt, result=Ahat)      # same nonzero pattern → in-place refresh
        else:
            workspace_reused = True
        # The interface tangent is REASSEMBLED at every iterate (that is
        # what makes it consistent Newton, dtau/dV at the current slip
        # rates) and added to a COPY: the ptap-with-result refresh above
        # owns Ahat's structure, and injected entries would be
        # stale-or-doubled on the next refresh.
        #
        # The copy is made once and refreshed IN PLACE after that, so the KSP
        # is handed the same Mat with the same nonzero pattern at every
        # iterate, as on the contact path. A new Mat each iterate left the
        # multigrid smoothing with iterate 0's operator (#894), even with an
        # identical pattern: a new Pmat object resets the PC's nonzero state,
        # so the fieldsplit builds a new velocity block, and PCSetUp_MG keeps
        # the finest smoother's operator unless it is the PC's own.
        # The tangent's pattern is fixed by the fault facets, and Ahat's by
        # the ptap, so both stay inside the pattern of the first copy.
        # The direct-LU path still takes a fresh sum each iterate: it has no
        # multigrid to go stale.
        if interface is not None:
            Khat = interface.tangent(solver, u)
            if Atot is None or use_lu:
                if Atot is not None:
                    Atot.destroy()
                Atot = Ahat.copy()
                Atot.axpy(1.0, Khat,
                          structure=PETSc.Mat.Structure.DIFFERENT_NONZERO_PATTERN)
            else:
                Ahat.copy(Atot, structure=PETSc.Mat.Structure.SUBSET_NONZERO_PATTERN)
                Atot.axpy(1.0, Khat,
                          structure=PETSc.Mat.Structure.SUBSET_NONZERO_PATTERN)
            Khat.destroy()
            Aop = Atot
        else:
            Aop = Ahat
        modes_new = False
        if not use_lu:
            if ctx is None:
                Mp = _pressure_mass_schur_pmat(solver) if has_pressure else None
                nsp = _rotated_nullspace(solver, Q, normal_rows)   # J assembled above
                _collect_rotation_modes(nsp)
                modes_new = True
            else:
                # a cached workspace keeps its null space, and the verdict on the
                # declared modes it was built with
                solver._rotated_declared_modes_exempt = ctx.get("declared_exempt")
                if assemble and Mp is not None:
                    Jp.createSubMatrix(pres_is, pres_is, submat=Mp)   # viscosity may be u-dependent
        elif ctx is None and remove_rotation_gauge:
            # The direct route's operator is singular along an exact rotation mode
            # (an annulus): the factorisation returned the mode at an arbitrary
            # amplitude, about 1e10, and removing it at the end cost about ten digits
            # (the forward stalled at 7e-10 against 1e-10; the adjoint's multiplier
            # came back 4e10 along the rotation). The exact modes are projected out of
            # the residual, as on the iterative route, which makes the right-hand side
            # consistent, and one row per mode is pinned below.
            for m in rot_modes:
                m.destroy()
            rot_modes.clear()
            rot_modes.extend(_exact_rotated_modes(solver, Q, normal_rows))
            lu_velocity_pins = _exact_mode_velocity_pins(rot_modes)
            modes_new = True
        if modes_new:
            if rot_modes and iters == 0:
                # The modes exist only from here on an uncached solve (#884):
                # iteration 0's residual, r0 and the rest-state residual were
                # measured with the component the solve cannot reduce, which
                # every later residual, and a cached re-solve's, leave out. They
                # are measured in the same quotient space now, before the line
                # search starts from rnorm. Every rank holds the same modes.
                for m in rot_modes:
                    Fhat.axpy(-Fhat.dot(m), m)
                rnorm = Fhat.norm()
                rnorm_history[-1] = float(rnorm)
                r0 = rnorm
                if fnorm_rest is not None:
                    z = dm.getGlobalVec()
                    z.set(0.0)
                    Fz = rotated_residual(z)
                    fnorm_rest = Fz.norm()
                    Fz.destroy()
                    dm.restoreGlobalVec(z)
                if s_rest is not None:
                    s_rest = rest_scale()
                ref = max(r0, fnorm_rest) if fnorm_rest is not None else r0
                atol, floor_scale = floor_for(ref)
        if diag_scale is None:
            diag_scale = _velocity_diag_scale(Aop, solver)
        bhat = Fhat.copy()
        bhat.scale(-1.0)
        if lift_datum and iters == 0:
            # cold-start lift: the increment FROM ZERO carries the datum jump —
            # b̂[rows] = diag·x̂ and the eliminated columns' A[:,cols]·x̂ are
            # subtracted from the other rows. For a LINEAR model this increment IS
            # the whole solve; the loop converges at the next residual check.
            Aop.zeroRowsColumns(normal_rows, diag=diag_scale, x=xhat, b=bhat)
            xhat.destroy()
            xhat = None
            # The datum's own scale joins the reference (#883): the lifted
            # right-hand side on the free rows, the forcing the datum exerts on the
            # interior. At u = 0 the residual ignores the datum, so a cold start
            # forced by the datum alone has r0 = 0, and one with a weak body force
            # beside it has r0 at the body force's scale; either way the
            # increment that carries the datum is measured against a reference
            # that does not see it. The norm is collective, on every rank.
            lifted = bhat.copy()
            _zero_rows_local(lifted, normal_rows)
            ref = max(ref, lifted.norm())
            lifted.destroy()
            atol, floor_scale = floor_for(ref)
            # A declared pressure null space says the domain is enclosed, so the
            # datum's net normal flux must vanish: one with a real net flux has no
            # solution, and was only warned about after the solve (#1296).
            # F/S is the datum's own surface integral against its scale, the same
            # on every rank (collective quadrature), so every rank refuses alike.
            if datum_flux_ratio > _NET_FLUX_REFUSE:
                linear_failure = (
                    f"[rotated_bc] the wall-normal datum has a net flux of "
                    f"{datum_flux[0]:.4e} through the walls that carry it "
                    f"({datum_flux_ratio:.2e} of its scale ∫|g| ds = "
                    f"{datum_flux[1]:.4e}), into a domain declared enclosed "
                    f"(petsc_use_pressure_nullspace). An incompressible flow in an "
                    f"enclosed domain has no net boundary flux, so this has no "
                    f"solution. Make the datum's surface integral zero on the walls "
                    f"as they are, or leave a wall open (a natural or traction "
                    f"condition) and unset the pressure null space.")
                exit_reason = _SNES_DIVERGED_LINEAR_SOLVE
                bhat.destroy()
                Fhat.destroy()
                break
        elif assemble:
            Aop.zeroRowsColumns(normal_rows, diag=diag_scale)
        # else: the cached Aop already carries the eliminated constraint
        # rows/cols from the solve that built it — re-zeroing would bump the
        # Mat state and force PCSetUp, defeating the fast path.
        if use_lu:
            if ctx is None:
                ksp_lu = PETSc.KSP().create(comm=dm.comm)
                ksp_lu.setType("preonly")
                pc_lu = ksp_lu.getPC()
                pc_lu.setType("lu")
                pc_lu.setFactorSolverType("mumps")
                # The SAME pin the residual excludes — one decision, not two.
                ctx = {"ksp": ksp_lu, "Mp": None, "pin": lu_pin, "pinned": lu_pinned}
            pin = ctx["pin"]
            if ctx["pinned"] or lu_velocity_pins:
                # Without KEEP_NONZERO_PATTERN zeroRows compresses the pinned row
                # out of Ahat's pattern, and the next increment's in-place
                # ptap(result=Ahat) then writes into it: a malloc error on the
                # owning rank at np > 1 while the others wait in a collective.
                Aop.setOption(PETSc.Mat.Option.KEEP_NONZERO_PATTERN, True)
                # collective: every rank calls it, each with the pinned rows it owns
                # (the pressure pin, and one velocity row per exact rotation mode,
                # whose equation the consistent right-hand side makes redundant)
                rows = ([] if pin is None else [pin]) + _owned_rows(bhat, lu_velocity_pins)
                Aop.zeroRows(rows, diag=1.0)
                _zero_rows_local(bhat, rows)
            ctx["ksp"].setOperators(Aop)      # values changed in place → refactor
            dhat = Aop.createVecRight()
            dhat.set(0.0)
            ctx["ksp"].solve(bhat, dhat)
            last_reason = ctx["ksp"].getConvergedReason()
            hard, kind = _hard_linear_failure(ctx["ksp"]), "rotated direct-LU"
            if not hard:
                _warn_if_ksp_diverged(ctx["ksp"], kind)
            # parity with the iterative path's exact v_n cleanup (LU is exact only
            # to factorisation round-off at the decoupled constraint rows)
            _zero_rows_local(dhat, normal_rows)
        elif has_pressure:
            dhat, last_reason, ctx = _solve_rotated_iterative(
                solver, Aop, bhat, Q, Qt, normal_rows,
                custom_Pl=custom_Pl, nsp=nsp, Mp=Mp, verbose=False, ctx=ctx,
                refresh_operator=assemble,
                abs_target=_increment_target(rtol * ref + atol))
            hard, kind = ctx["hard_failure"], "rotated fieldsplit-Schur"
        else:
            dhat, last_reason, ctx = _solve_rotated_vector(
                solver, Aop, bhat, normal_rows,
                custom_Pl=custom_Pl, nsp=nsp, ctx=ctx, refresh_operator=assemble,
                abs_target=_increment_target(rtol * ref + atol))
            hard, kind = ctx["hard_failure"], "rotated vector"
        lin_its.append(ctx["ksp"].getIterationNumber())
        vel_its_last.append(ctx.get("vel_its_last"))
        pres_its_last.append(ctx.get("pres_its_last"))
        failed_hard = failed_hard or hard
        if hard:
            # A cold start with no step accepted has produced nothing: raise
            # (#907), after the normal teardown below, and leave the fields as
            # they were. A warm start keeps the caller's own state, and an
            # accepted step keeps that iterate: those warn, the line search
            # rejects the failed increment, and the loop's verdict stands.
            if (cold_start and not any(a > 0 for a in line_search_alpha)
                    and not solver.tolerate_linear_failure):
                reason = int(ctx["ksp"].getConvergedReason())
                from underworld3.systems.solve_report import ksp_reason_string
                linear_failure = (
                    f"[rotated_bc] the {kind} linear solve failed on the first Newton "
                    f"step of a cold start: {ksp_reason_string(reason)} (reason "
                    f"{reason}) after {int(ctx['ksp'].getIterationNumber())} "
                    f"iterations. No solution was produced and the fields were not "
                    f"written. Set solver.tolerate_linear_failure = True to warn and "
                    f"continue instead.")
                exit_reason = _SNES_DIVERGED_LINEAR_SOLVE
                dhat.destroy()
                bhat.destroy()
                Fhat.destroy()
                break
            _warn_if_ksp_diverged(ctx["ksp"], kind)
        d = dm.createGlobalVec()
        Qt.mult(dhat, d)
        # step-norm convergence (SNES_CONVERGED_SNORM): a tiny Newton step means we
        # are at the solution — the exit for a warm start that is already converged
        # (otherwise the relative test above, with a tiny r0, chatters near machine
        # level). ‖u‖=0 on a cold start ⇒ this never fires prematurely (d is large).
        # A tiny step alone does NOT prove convergence — a stiff tangent (power-law
        # at the regularisation floor) also produces tiny increments at a large
        # residual — so the exit is VERIFIED against the reference scale (which
        # includes the rest-state residual ‖F̂(0)‖ for warm starts): a warm start
        # at the solution passes; a stagnating crawl does not. On verification
        # failure the tiny step goes through the NORMAL line search instead: if it
        # still improves, the crawl proceeds (bounded by max_it); if not, the
        # stall exit ends the loop honestly.
        step_converged = d.norm() <= stol * (u.norm() + 1e-30)
        if step_converged:
            step_converged = rnorm <= rtol * ref + atol
            if not step_converged:
                mpi.pprint(f"[rotated_bc] step-norm at rel |F̂| = "
                           f"{rnorm / (ref + 1e-300):.2e} of the reference "
                           f"residual — stagnation-or-crawl, continuing to iterate.")
        improved = False
        if lift_datum and iters == 0 and not hard:
            # accept the lift step unconditionally (it is the smooth rest-state
            # response — the standard first-Picard warmup; a line search against
            # ‖F̂(0)‖, which ignores the datum mismatch, would be meaningless) and
            # snap the datum rows exactly (the KSP cleanup zeroed them).
            u.axpy(1.0, d)
            _impose_normal_constraint(u, Q, Qt, normal_rows, datum_map)
            step_converged = False
            improved = True
            line_search_alpha.append(1.0)
        elif not step_converged:
            u, improved, alpha = _backtracking_line_search(
                u, d, rnorm, rotated_residual, Q, Qt, normal_rows, datum_map)
            line_search_alpha.append(alpha)
        else:
            line_search_alpha.append(0.0)    # step-norm exit: the increment is not applied
        # every per-iteration temporary dies HERE, on all exit paths
        dhat.destroy()
        d.destroy()
        bhat.destroy()
        Fhat.destroy()
        if step_converged:
            converged = True
            exit_reason = _SNES_CONVERGED_SNORM_RELATIVE
            break
        if not improved:
            exit_reason = _SNES_DIVERGED_LINE_SEARCH
            break

    # Restore a clean frozen (Picard) tangent for any subsequent solve (next time
    # step), matching the standard _continuation_solve which leaves alpha at 0.
    if continuation:
        solver._set_newton_alpha(0.0)

    # The true outer-iteration COUNT is the number of Newton increments solved — one
    # linear solve per increment, so len(lin_its). The loop index `iters` undercounts
    # by one on the step-norm / line-search-stall exits (the increment of the final
    # pass is solved before the break) and matches on the residual and cap exits.
    newton_its = len(lin_its)

    # Publish the loop's verdict on the SNES, so that reading the converged
    # reason after a rotated solve reports the rotated solve.
    snes.setConvergedReason(exit_reason)

    # The loop can exhaust max_it or stall in the line search (`not improved`) without
    # meeting the residual / step-norm criteria. Warn — as the standard SNES path does
    # on divergence — so an unconverged iterate left in the fields is not silent.
    if not converged and not linear_failure:      # a raise follows otherwise
        rel = (rnorm / (ref + 1e-300)) if ref is not None else float("nan")
        mpi.pprint(f"[rotated_bc] WARNING: nonlinear rotated free-slip did NOT converge "
                   f"in {newton_its} iterations (rel |F̂| = {rel:.2e} of the reference "
                   f"residual); the fields hold the last (unconverged) iterate.")
        if ref is not None and 0.0 < atol and rnorm <= 100.0 * atol:
            mpi.pprint(f"[rotated_bc] note: the residual ({rnorm:.2e}) is within 100 "
                       f"times the absolute floor ({atol:.2e}); the solve may have "
                       f"reached rounding level (high viscosity contrasts can). "
                       f"snes_atol sets the floor.")

    # The quotient projection makes the outer test blind to the pressure-gauge
    # component. A COMPATIBLE datum leaves that component at discretisation
    # level; an INCOMPATIBLE one (net wall-normal flux into an enclosed
    # incompressible domain) parks an O(forcing) constant there — and the loop
    # above would report convergence while mass conservation is violated.
    # Surface the component: readable state always, loud when it dominates.
    # A declared mode the faceted constraints satisfy only to a violation s (the
    # slack) carries a component of a torque-free forcing too, about s²/3 of the
    # forcing scale; a torque of 1% of the forcing carries 1.7e-2 (#906's shell,
    # s = 0.016 and 0.0042). An exact mode has s = 0.
    slack = getattr(solver, "_rotated_null_mode_slack", 0.0)
    solver._rotated_rotation_gauge_residual = rnull_gauge[0] if rot_modes else 0.0
    if rot_modes and converged and rnull_gauge[0] > 10.0 * max(
            rnorm, atol, slack ** 2 * (ref or 0.0)):
        mpi.pprint(f"[rotated_bc] WARNING: converged in the rotation-gauge QUOTIENT "
                   f"space, but the projected-out rigid-rotation component "
                   f"({rnull_gauge[0]:.2e}) dominates the residual ({rnorm:.2e}): the "
                   f"forcing has a net torque, which free-slip walls cannot balance.")
    for m in rot_modes:
        m.destroy()
    rot_modes.clear()
    if use_pnull:
        solver._rotated_pressure_gauge_residual = pnull_gauge[0]
        if converged and pnull_gauge[0] > 10.0 * max(rnorm, atol):
            if datum_flux is not None and datum_flux_ratio <= _NET_FLUX_WARN:
                mpi.pprint(f"[rotated_bc] note: the projected-out pressure-gauge "
                           f"component (|F̂_p·1|/√N = {pnull_gauge[0]:.2e}) exceeds the "
                           f"converged residual ({rnorm:.2e}), but the datum's own net "
                           f"flux is {datum_flux_ratio:.2e} of its scale: the component "
                           f"comes from the wall discretisation (nodes moved along the "
                           f"wall), not from a mass-conservation violation, and falls "
                           f"with the mesh size.")
            elif datum_flux is not None:
                mpi.pprint(f"[rotated_bc] WARNING: converged in the pressure-gauge "
                           f"QUOTIENT space, but the projected-out gauge component "
                           f"(|F̂_p·1|/√N = {pnull_gauge[0]:.2e}) dominates the "
                           f"converged residual ({rnorm:.2e}). The wall-normal datum "
                           f"carries a net boundary flux this enclosed incompressible "
                           f"domain cannot absorb — the velocity field violates mass "
                           f"conservation at that level. Check the datum's surface "
                           f"integral (solver._rotated_pressure_gauge_residual holds "
                           f"this number).")
            else:
                mpi.pprint(f"[rotated_bc] WARNING: converged in the pressure-gauge "
                           f"QUOTIENT space, but the projected-out gauge component "
                           f"(|F̂_p·1|/√N = {pnull_gauge[0]:.2e}) dominates the "
                           f"converged residual ({rnorm:.2e}). There is no wall-normal "
                           f"datum, so the constant pressure is not a null mode of the "
                           f"constrained operator here (a wall that is not normal-"
                           f"constrained, or a discretisation of the walls that leaves a "
                           f"net flux); the velocity field does not conserve mass at "
                           f"that level (solver._rotated_pressure_gauge_residual holds "
                           f"this number).")

    Fc.destroy()                     # residual output buffer (reaction persists in the result dict)
    # The gauge is removed while the operator and its KSP are still at hand: an
    # inexact declared mode is removed along Â⁻¹m, which takes a solve on them.
    # On a raised failure the fields keep what they held (the caller raises).
    solve_constrained = None
    if (not linear_failure and remove_rotation_gauge and ctx is not None
            and ctx.get("ksp") is not None):
        pressure_vec = None
        if use_pnull and ctx.get("nsp") is not None:
            for vec in ctx["nsp"].getVecs():
                sp = vec.getSubVector(pres_is)
                is_pressure = sp.norm() > 0.0
                vec.restoreSubVector(pres_is, sp)
                if is_pressure:
                    pressure_vec = vec
        solve_constrained = _constrained_mode_solver(
            solver, ctx, ctx["ksp"].getOperators()[0], normal_rows, use_lu, pressure_vec,
            abs_target=_increment_target(rtol * ref + atol) if ref is not None else None)
    # the loop's own sub-solve caps, before the gauge correction adds its solve
    loop_sub_capped = (None if use_lu or "sub_capped" not in (ctx or {})
                       else dict(ctx["sub_capped"]))
    removed = (False if linear_failure
               else _finalize_rotated_solution(solver, u, Q, normal_rows, remove_rotation_gauge,
                                               solve_constrained=solve_constrained))
    if not rotation_reused:
        # A new workspace was built: the old one, its prolongation list and the
        # builders' intermediates were dropped, here or by the solver's own reset when
        # a reassigned expression rebuilt its DM, which happens before this function
        # runs. In parallel petsc4py defers each destroy to a collective
        # PETSc.garbage_cleanup, which only a new mesh ran, so every rebuild kept
        # about 7 MB per rank (#1007). It runs at the end of the solve, once the new
        # workspace has replaced what the old one shared. Whether the rotation was
        # reused is the same on every rank (the reset is collective and the cache
        # verdict allgathered), so this is collective.
        mpi._free_petsc_garbage(solver.dm.comm)
    # a workspace persists with no KSP context when this solve built none (a warm
    # start already converged after a tolerance change): the next solve builds it
    if (cache_allowed and Ahat is not None and not use_lu and not failed_hard
            and (ctx is not None or cache is not None)):
        # Persist the workspace for the next solve. The stored key describes
        # the operator values Ahat now holds; linear_hint records whether
        # this solve behaved linearly (<= 1 increment), which is what
        # licenses the iteration-0 fast path next time. Q/Qt are SHARED with
        # the result dict below — one Python wrapper each, so teardown and
        # GC compose.
        solver._rotated_linear_cache = {
            "geometry_sig": geometry_sig,
            "tolerance": float(solver.tolerance),
            "Q": Q, "Qt": Qt, "normal_rows": normal_rows,
            "pin_datum": dict(getattr(solver, "_rotated_pin_datum", {})),
            "custom_Pl": custom_Pl,
            "Ahat": Ahat, "diag_scale": diag_scale, "ctx": ctx,
            "coefficient_variables": coefficient_variables,
            "coefficient_states": coefficient_states,
            # The stored key must describe what Ahat HOLDS: valid if this
            # solve reassembled (values current), or if the fast path rode a
            # key-matched operator untouched. A poisoned solve that exited at
            # iteration 0 without assembling must not persist a fresh key
            # against unrefreshed values (#543 review, m2).
            "operator_sig": (operator_sig if (did_assemble or reuse_operator)
                             else None),
            "linear_hint": bool(converged and newton_its <= 1),
        }
    else:
        if cache_allowed:
            # nothing solvable was built (e.g. an already-converged warm start
            # on a fresh solver) — leave no partial cache behind.
            solver._rotated_linear_cache = None
        _destroy_rotated_ksp_ctx(ctx)        # KSP/PC + the owned Schur pmat
        if Ahat is not None:
            Ahat.destroy()                   # the reused rotated operator
    if Atot is not None:
        Atot.destroy()                       # rotated operator + interface term
    if xhat is not None:
        xhat.destroy()                       # unused lift vector (loop exited before it)

    _say_velocity_pc_option_is_unread(
        solver, "direct-LU" if use_lu else (ctx or {}).get("velocity_pc"))
    return {"Q": Q, "Qt": Qt, "reaction": reaction, "U": u,
            # the message the solver raises, after recording this result (#907)
            "linear_failure": linear_failure,
            "normal_rows": normal_rows, "boundaries": list(boundaries),
            "rotation_gauge_removed": removed,
            # per-mode record of the gauge decision (offered / accepted / the
            # violations that decided it) — see _finalize_rotated_solution
            "rotation_gauge": (None if linear_failure
                               else getattr(solver, "_rotated_gauge_report", None)),
            "ksp_reason": last_reason,
            "nonlinear_iterations": newton_its, "converged": converged,
            "ksp_its": lin_its, "rnorm": rnorm, "rnorm0": r0,
            # the rest-state residual ‖F̂(0)‖ (warm starts only; None cold) and the
            # reference the convergence and switch tests compare against
            "fnorm_rest": fnorm_rest, "ref": ref,
            # a default warm start that left its old field for rest (#1450)
            "started_from_zero": started_from_zero,
            # the absolute floor of this solve and its scale S, the rest-state
            # residual (None when the user set snes_atol, which is used as given)
            "atol_floor": atol, "floor_scale": floor_scale,
            "rnorm_history": rnorm_history, "line_search_alpha": line_search_alpha,
            "vel_its_last": vel_its_last, "pres_its_last": pres_its_last,
            # applications of each sub-solve that stopped at its cap, over the
            # whole solve (#625); None without sub-KSPs (direct LU, the sheet)
            "sub_capped": loop_sub_capped,
            # keyed on use_lu, NOT on `ctx is None`: the iterative path also exits
            # with ctx unset when a warm start is already converged at increment 0.
            "velocity_pc": "direct-LU" if use_lu else (ctx or {}).get("velocity_pc"),
            "schur_pre": "none" if use_lu else (ctx or {}).get("schur_pre"),
            "velocity_pc_type": None if use_lu else (ctx or {}).get("velocity_pc_type"),
            "projected_null_modes": None if use_lu else (ctx or {}).get("projected_null_modes"),
            "null_mode_ratios": None if use_lu else (ctx or {}).get("null_mode_ratios"),
            "null_mode_threshold": None if use_lu else (ctx or {}).get("null_mode_threshold"),
            # the coarse-level solve of the custom FMG: "redundant" (LU with the
            # zero-pivot shift) or the asked-for "gamg" (None without one)
            "coarse_solve": None if use_lu else (ctx or {}).get("coarse_solve"),
            "continuation_switched": continuation and phase == "newton",
            # the Picard increments taken: those before the switch, or every
            # increment when the loop ended still in the Picard phase
            "picard_steps": picard_steps if phase == "newton" else (
                len(lin_its) if continuation else 0),
            "continuation_switch_iteration": switch_iteration,
            "rotation_reused": rotation_reused,
            "workspace_reused": workspace_reused,
            # per declared mode, whether it kept every facet-averaged wall in place and
            # so its exemption from the constraint test there (None: the mesh declares
            # none); the walls with a given normal, on which it was still tested
            # against that normal (#968), are declared_modes_tested_walls
            "declared_modes_exempt": getattr(solver, "_rotated_declared_modes_exempt", None),
            "declared_modes_tested_walls": getattr(solver, "_rotated_declared_tested_walls", None)}



def solve_rotated_adjoint(solver, J, b, verbose=False):
    r"""The discrete adjoint of the last rotated free-slip solve: ``Âᵀ μ̂ = b̂``.

    The forward solve never runs ``snes.solve``. It rotates the Jacobian into the
    per-node boundary frame, eliminates the wall-normal rows, and inverts
    ``Â = Q J Qᵀ`` in its own Krylov loop (:func:`solve_rotated_freeslip`). The
    adjoint is the transpose of THAT operator, not of ``J``: the constraint is part
    of the system the forward solve inverted, so the adjoint carries it too.

    Everything follows from ``Q`` being orthogonal. Writing ``μ̂ = Q μ`` and
    ``b̂ = Q b``, ``⟨μ̂, Â δ̂⟩ = ⟨μ, J δ⟩`` and ``⟨b̂, δ̂⟩ = ⟨b, δ⟩``, so the rotated
    adjoint system IS the physical one expressed in the boundary frame, and
    ``μ = Qᵀ μ̂`` takes the answer back. ``zeroRowsColumns`` commutes with
    transposition — it zeroes the row AND the column and puts a scalar on the
    diagonal — so eliminating the constrained rows from ``Âᵀ`` gives exactly the
    transpose of the operator the forward solve ran on. That is the discrete
    statement that the dual of a strong constraint is a strong homogeneous
    constraint on the same degrees of freedom: ``μ·n̂ = 0`` on the wall.

    ``J`` must already be assembled at the state the forward solve ended in, with
    the CONSISTENT tangent. The caller owns that choice: a forward that ran Picard
    leaves the frozen-viscosity operator on the SNES, which is not ``∂R/∂u``, and
    transposing it would be silently wrong.

    **Where there IS a null space, it is projected out of the right-hand side**
    (iterative path; the direct-LU path fixes the pressure gauge with the same
    pressure pin the forward solve uses and builds none). A boundary with an
    essential condition removes it altogether — `_rotated_nullspace` then returns
    None and the gradient is unambiguous, which is the configuration to prefer
    when a sensitivity is what you are after. A free-slip
    enclosed domain has an undetermined pressure level and, on an annulus or
    shell, an undetermined rigid rotation. The forward solve fixes the gauge
    afterwards; the adjoint cannot, because the multiplier has no rest state to
    be fixed against. So the component of ``b`` along those modes is removed
    (``nsp.remove``) and ``μ`` is returned modulo them. A misfit that is itself
    invariant under a rigid rotation loses nothing to this; one that is not is
    asking for the sensitivity of a quantity the forward problem does not
    determine, and the projection is what says so.

    Parameters
    ----------
    solver
        The solver that did the forward solve, still holding
        ``_rotated_freeslip_info`` from it.
    J : petsc4py.PETSc.Mat
        The Jacobian, assembled at the converged state with the consistent
        tangent. The pressure-mass Schur block is read from the solver's Pmat, so
        assemble both (``snes.computeJacobian(x, J, Jp)``).
    b : petsc4py.PETSc.Vec
        The dual right-hand side on the composite global vector, in the PHYSICAL
        frame — the same thing ``dual_of`` builds for the unrotated path.

    Returns
    -------
    (petsc4py.PETSc.Vec, int)
        ``μ`` in the physical frame and the KSP converged reason (positive means
        converged). The caller owns the vector. What is exactly zero is the
        wall-normal COMPONENT — ``(Q μ)`` at ``normal_rows`` — not the rows of
        ``μ`` itself, which carry the tangential multiplier once rotated back.
    """
    info = getattr(solver, "_rotated_freeslip_info", None)
    if info is None:
        raise RuntimeError(
            "solve_rotated_adjoint: no rotated forward solve to take the adjoint "
            "of. The rotation Q is built by solve_rotated_freeslip — call solve() "
            "first, and take the adjoint about the state it ended in.")
    Q, Qt = info.get("Q"), info.get("Qt")
    # The result dict SHARES Q/Qt with the cross-solve cache, and
    # _reset_rotated_solver_cache destroys that cache while deliberately keeping
    # the result dict alive (its reaction vector outlives the workspace, which is
    # what boundary_normal_traction needs). The rotation does NOT outlive it, so
    # reading Q here after a reset would be a use-after-free rather than a wrong
    # answer. Say what happened instead.
    if Q is None or Qt is None or Q.handle == 0 or Qt.handle == 0:
        raise RuntimeError(
            "solve_rotated_adjoint: the rotation from the last rotated solve has "
            "been released — the solver was reset or reconfigured since (see "
            "_reset_rotated_solver_cache), and Q is shared with the workspace that "
            "reset destroys. Re-run solve() and take the adjoint about that state.")
    # Q covers the boundaries of the LAST solve. add_rotated_freeslip_bc appends
    # and sets is_setup False, but the gate that would catch that in adjoint_solve
    # is bypassed once the adjoint kernel is installed — so a boundary registered
    # between two adjoints would silently run on a rotation that does not cover
    # it. Compare the sets rather than trust the ordering.
    registered = list(getattr(solver, "_rotated_freeslip_bcs", None) or [])
    if list(info.get("boundaries") or []) != registered:
        raise RuntimeError(
            f"solve_rotated_adjoint: the rotated boundaries changed since the "
            f"forward solve — the rotation covers {info.get('boundaries')}, the "
            f"solver now carries {registered}. Re-run solve() so Q and the "
            f"constrained rows describe the problem being differentiated.")
    normal_rows = info["normal_rows"]
    dm = solver.dm
    use_lu = bool(getattr(solver, "_rotated_use_lu", False))

    # Build the operator the forward solve ACTUALLY INVERTED — ptap, then the
    # constraint elimination, then (direct path only) the gauge pin — and
    # transpose that whole thing ONCE. Transposing at the end rather than
    # reproducing each step in transposed form is what makes this exactly Mᵀ:
    # ``zeroRowsColumns`` commutes with transposition, but ``zeroRows`` does NOT
    # (its transpose is zeroCols), so a pinned operator assembled the other way
    # round would be the transpose of a different matrix.
    Ahat = J.ptap(Qt)
    diag_scale = _velocity_diag_scale(Ahat, solver)
    Ahat.zeroRowsColumns(normal_rows, diag=diag_scale)
    pin, pinned = _global_pressure_pin(dm) if use_lu else (None, False)
    # the forward solve's exact rotation modes and their pinned rows (direct route
    # only): the same vectors, so the same rows
    exact_modes = _exact_rotated_modes(solver, Q, normal_rows) if use_lu else []
    velocity_pins = _exact_mode_velocity_pins(exact_modes)
    if pinned or velocity_pins:
        # the forward solve's pins, and collective like them
        layout = Ahat.createVecLeft()
        rows = ([] if pin is None else [pin]) + _owned_rows(layout, velocity_pins)
        layout.destroy()
        Ahat.zeroRows(rows, diag=1.0)
    AhatT = Ahat.transpose(PETSc.Mat())
    Ahat.destroy()

    bhat = AhatT.createVecRight()
    Q.mult(b, bhat)
    # The constrained rows carry no equation in the forward system, so they carry
    # no adjoint equation either; zeroing here is what makes μ·n̂ = 0 exact rather
    # than merely converged.
    _zero_rows_local(bhat, normal_rows)

    if use_lu:
        ksp = PETSc.KSP().create(comm=dm.comm)
        ksp.setType("preonly")
        pc = ksp.getPC()
        pc.setType("lu")
        pc.setFactorSolverType("mumps")
        ksp.setOperators(AhatT)
        # The forward answer is the solution orthogonal to the exact modes of the
        # equations that remain once the modes are projected out of the right-hand
        # side: the bordered problem. Its adjoint projects the misfit gradient the
        # same way, solves the pinned transpose (whose pinned columns make it
        # nonsingular, and whose solution is then exactly that of the transpose
        # equations), and keeps the multiplier orthogonal to the modes.
        for m in exact_modes:
            bhat.axpy(-bhat.dot(m), m)
        muhat = AhatT.createVecRight()
        muhat.set(0.0)
        ksp.solve(bhat, muhat)
        reason = int(ksp.getConvergedReason())
        _warn_if_ksp_diverged(ksp, kind="rotated adjoint direct-LU")
        for m in exact_modes:
            muhat.axpy(-muhat.dot(m), m)
        _zero_rows_local(muhat, normal_rows)
        _correct_adjoint_gauge(solver, Q, Qt, normal_rows, muhat, _constrained_mode_solver(
            solver, {"ksp": ksp}, AhatT, normal_rows, True, None, None))
        ksp.destroy()
    else:
        # The saddle structure survives transposition. UW3 assembles the velocity
        # flux as τ − p·I against +div u, so the operator is [[A, −Bᵀ], [B, 0]]
        # and its transpose is [[Aᵀ, Bᵀ], [−B, 0]] — the OFF-DIAGONAL SIGNS SWAP,
        # the blocks do not move. The Schur complement keeps both its sparsity and
        # its sign (the two swapped signs cancel in B A⁻ᵀ Bᵀ), so the 1/mu pressure
        # mass, the fieldsplit and the custom-FMG prolongation all still apply.
        Mp = _pressure_mass_schur_pmat(solver)
        # The rigid-body modes are null modes of Âᵀ as well as Â: a rotation has
        # zero strain rate, so it is annihilated by ∫C:ε(·):ε(·) read from either
        # side, whatever the symmetry of C. The same is true of the constant
        # pressure mode, whose only coupling is through the off-diagonal block,
        # which transposition moves but does not remove. `_mode_satisfies_constraints`
        # verifies admission against J, not Jᵀ; the argument above is why that is
        # the same test, and `test_0022_rotated_adjoint` measures it on a tangent
        # with no major symmetry rather than leaving it as an argument.
        #
        # _rotated_nullspace records its mode count on the SOLVER, where the
        # forward solve reports it. An adjoint must not change what the next
        # forward solve reports, so put it back below.
        # the forward's null-mode record, which _rotated_nullspace rewrites and a
        # cached forward solve reads again
        record = ("_rotated_velocity_null_modes", "_rotated_null_mode_slack",
                  "_rotated_declared_modes_exempt")
        before = {name: getattr(solver, name) for name in record if hasattr(solver, name)}
        nsp = _rotated_nullspace(solver, Q, normal_rows)
        # The prolongation depends only on Q and the mesh hierarchy, so the
        # forward's is reusable, and is reused where it exists: a build per adjoint
        # costs the prolongation each time, and in parallel the dropped list waits
        # for the next garbage cleanup (#1007).
        cache = getattr(solver, "_rotated_linear_cache", None)
        if cache is not None and cache.get("Q") is Q and cache.get("custom_Pl"):
            custom_Pl = cache["custom_Pl"]
        else:
            custom_Pl = _build_rotated_custom_Pl(solver, Q, normal_rows)
        muhat, reason, ctx = _solve_rotated_iterative(
            solver, AhatT, bhat, Q, Qt, normal_rows, verbose=verbose,
            custom_Pl=custom_Pl, nsp=nsp, Mp=Mp, ctx=None)
        reason = int(reason)
        if ctx["hard_failure"]:      # the adjoint reports it; it does not raise
            _warn_if_ksp_diverged(ctx["ksp"], kind="rotated adjoint fieldsplit-Schur")
        else:
            pressure_vec = None
            if getattr(solver, "_petsc_use_pressure_nullspace", False) and nsp is not None:
                pres_is = solver._subdict["pressure"][0]
                for vec in nsp.getVecs():
                    sp = vec.getSubVector(pres_is)
                    is_pressure = sp.norm() > 0.0
                    vec.restoreSubVector(pres_is, sp)
                    if is_pressure:
                        pressure_vec = vec
            _correct_adjoint_gauge(solver, Q, Qt, normal_rows, muhat, _constrained_mode_solver(
                solver, ctx, AhatT, normal_rows, False, pressure_vec,
                float(solver.tolerance) * bhat.norm()))
        _destroy_rotated_ksp_ctx(ctx)
        for name in record:
            if name in before:
                setattr(solver, name, before[name])
            elif hasattr(solver, name):
                delattr(solver, name)

    for m in exact_modes:
        m.destroy()
    mu = dm.createGlobalVec()
    Qt.mult(muhat, mu)

    muhat.destroy()
    bhat.destroy()
    AhatT.destroy()
    return mu, reason


def _correct_adjoint_gauge(solver, Q, Qt, normal_rows, muhat, solve_constrained):
    """Give the rotated adjoint the gauge the forward solve took (#1338).

    Where an admitted declared mode is inexact (a faceted shell), the forward answer
    is the state orthogonal to the modes ``M`` that satisfies the equations the solve
    keeps: the bordered problem ``Â u + M λ = -b̂``, ``Mᵀ u = 0``. Its adjoint is the
    bordered transpose, ``Mᵀ μ = 0`` with ``(I - P)(Âᵀ μ - g) = 0``. A solve with ``M``
    as the null space of ``Âᵀ`` satisfies the second and leaves ``μ`` free along
    ``Â⁻ᵀ M``; the correction the forward solve uses, on ``Âᵀ``, removes that
    component (:func:`_remove_gauge_along_constrained_modes`). Measured on a shell at
    cell 0.3, against a central finite difference at step 1e-4: the gradient was 3.2e-5
    off without it and 2.5e-8 off with it (the finite difference's own step error, 1e-3
    against 1e-4, is 2.4e-6). With exact modes only nothing changes. ``muhat`` (rotated frame) is corrected in place; the record is kept on
    ``solver._rotated_adjoint_gauge_report``. COLLECTIVE."""
    gauge = {"offered": 0, "modes": [], "declared": None}
    ortho, inexact_flags = _admitted_gauge_modes(solver, Q, normal_rows, gauge,
                                                 forward=False)
    gauge["along_constrained_modes"] = False
    if any(inexact_flags):
        mu = muhat.duplicate()
        Qt.mult(muhat, mu)
        gauge["along_constrained_modes"] = _remove_gauge_along_constrained_modes(
            mu, ortho, inexact_flags, Q, normal_rows, solve_constrained)
        gauge["constrained_solves"] = list(getattr(solve_constrained, "stats", []))
        gauge["correction_condition"] = getattr(solve_constrained, "condition", None)
        if gauge["along_constrained_modes"]:
            Q.mult(mu, muhat)
            _zero_rows_local(muhat, normal_rows)
        mu.destroy()
    for q in ortho:
        q.destroy()
    solver._rotated_adjoint_gauge_report = gauge


def _say_velocity_pc_option_is_unread(solver, velocity_pc):
    """Say once per solver and value that a ``fieldsplit_velocity_pc_type`` of the
    user's own is not read by the rotated route, and which method the solve used
    (``velocity_pc``, as ``_rotated_freeslip_info`` records it). Its velocity
    block is built here, from index sets, as geometric multigrid on a hierarchy
    or GAMG; the choice is made with ``solver.preconditioner`` or
    ``custom_mg.set_custom_fmg``. A value set before the first solve also turns
    the automatic mesh levels off (the option counts as the user's own
    preconditioner), so a refined mesh then gets GAMG; set after an automatic
    solve, the levels already taken are kept.

    A value is the user's when it differs from the one UW3 recorded writing
    (``_user_overridden_pc_options``), the same test the option bundles use, so a
    user's "gamg" is not told: it is the value UW3 writes there itself. The value
    is the same on every rank, so rank 0 alone prints and the record is kept on
    every rank."""
    if getattr(solver, "_pc_option_prefix", None) != "fieldsplit_velocity_":
        return
    value = dict(solver._user_overridden_pc_options).get("pc_type")
    if value is None or getattr(solver, "_velocity_pc_option_told", None) == value:
        return
    from underworld3 import mpi
    used = {"custom-FMG": "geometric multigrid on the levels it was given",
            "GAMG": "GAMG (the option turns the mesh's automatic levels off)",
            "direct-LU": "a direct LU solve"}.get(velocity_pc, str(velocity_pc))
    mpi.pprint(
        f"[rotated_bc] NOTICE: fieldsplit_velocity_pc_type = {value!r} is not read by "
        f"a solve with rotated free slip, which builds its velocity block itself; "
        f"this solve used {used}. Choose with solver.preconditioner = 'gamg' or "
        f"'fmg', or register levels with custom_mg.set_custom_fmg.")
    solver._velocity_pc_option_told = value


def _rotated_mesh_levels_wanted(solver):
    """Whether a rotated solve takes its mesh's own refinement levels as its
    velocity block's geometric multigrid without being asked.

    Native FMG cannot serve a rotated solve (its fieldsplit is built from index
    sets, not the DM), so before this a Stokes solve on a refined mesh ran its
    velocity block on GAMG unless the levels were registered by hand. On a
    spherical shell at np 4, GAMG reached its 200-iteration cap where the
    registered levels took 9 iterations. The automatic choice is limited to
    what was measured and approved: a Stokes velocity block (the mixed
    elasticity solver, a Stokes subclass, is left out on purpose), a mesh with
    refinement levels and no split-node fault, and a solver whose preconditioner
    is "auto" or "fmg" and not set by the user's own options. A registration
    (set_custom_fmg) and an adapt child's own tail are resolved before this is
    read. A failed build of these levels is not tried again until the mesh
    moves. Every input is a setting every rank holds, so the answer is agreed.
    """
    from underworld3.systems.solvers import SNES_Stokes
    from underworld3.systems.elasticity import SNES_Elasticity_Mixed
    if not isinstance(solver, SNES_Stokes) or isinstance(solver, SNES_Elasticity_Mixed):
        return False
    mesh = solver.mesh
    if len(getattr(mesh, "dm_hierarchy", None) or ()) < 2:
        return False
    if getattr(mesh, "_fault_specs", None):
        return False
    if (getattr(solver, "_preconditioner", "auto") not in ("auto", "fmg")
            or getattr(solver, "_pc_user_override", False)
            or getattr(solver, "_pc_option_prefix", "") is None):
        return False
    failed_at = getattr(solver, "_auto_mesh_levels_failed_at", "never")
    if failed_at != "never" and failed_at == getattr(mesh, "_move_version", None):
        return False
    return True


def _build_rotated_custom_Pl(solver, Q, normal_rows):
    """The rotated custom-FMG prolongation list [*coarse, Q_v·P_fine] for the
    velocity block, or None if this solver has no hierarchy. Depends only on Q and
    the mesh (NOT the solution), so the rotated Newton loop builds it ONCE and reuses
    it across Newton iterations (the prolongation build is the expensive part).

    The hierarchy is resolved by ``custom_mg.build_transfers``, which is the same
    rule the standard path uses: an explicit ``set_custom_fmg`` registration wins,
    otherwise a MESH-OWNED coarse tail (what ``mesh.adapt()`` leaves on a
    refinement child) is picked up opportunistically. That mesh-owned pickup used
    to be unreachable from here — the standard path's injection hook runs after
    the rotated dispatch has already returned — so an adapt child under rotated
    free-slip silently lost its multigrid and solved on GAMG (#467). This is the
    ``adapt-on-top-faults`` workflow's own configuration."""
    from underworld3.utilities import custom_mg
    # Same None discipline as auto_inject_custom_mg: the contract is a 2-tuple,
    # but "no hierarchy" must degrade to the default preconditioner, never raise.
    # An automatic pickup kept from an earlier solve stands for the levels as
    # they were: after a move it is dropped and resolved again, so the levels
    # follow the finest mesh and the transfers are rebuilt on them.
    cached = getattr(solver, "_custom_mg", None)
    if (isinstance(cached, dict) and cached.get("auto_cached")
            and cached.get("move_version") is not None
            and cached["move_version"] != getattr(solver.mesh, "_move_version", None)):
        solver._custom_mg = None
    resolved = custom_mg.build_transfers(
        solver, field_id=0, prefer_mesh_levels=_rotated_mesh_levels_wanted(solver))
    h, Ps = resolved if resolved is not None else (None, None)
    if h is None or Ps is None:
        # Loud, not silent: a GAMG velocity block on a fault or free-slip mesh is
        # a symptom of a mesh built without its multigrid tail (a gmsh mesh with a
        # conforming patch, a split that dropped the tail), not a configuration
        # anyone chooses — it crawls against the sub-solve cap on 3-D fault
        # meshes. Ruling 2026-10-17: flag the fallback every time it happens.
        explicit_gamg = getattr(solver, "_preconditioner", "auto") == "gamg"
        if explicit_gamg or getattr(solver, "_pc_user_override", False):
            # GAMG was chosen, or the user's own velocity pc_type, which
            # _say_velocity_pc_option_is_unread has told is not read: not a symptom
            pass
        elif getattr(solver, "_auto_mesh_levels_failure_told", "never") == \
                getattr(solver.mesh, "_move_version", None):
            pass                    # the failed build already said what happened
        elif not getattr(solver, "_rotated_gamg_fallback_warned", False):
            # the advice fits the mesh (#887): a mesh built with refinement=N
            # carries its coarse levels without this solver having registered
            # them, and adapt() on a manifold does not keep its vertices on the
            # surface, so it is no advice for a sheet
            mesh = solver.mesh
            # a saddle-point solver's hierarchy is its velocity block's: without
            # field_id=0 the registration builds for the full DOF set and fails
            field = (", field_id=0" if "pressure" in (getattr(solver, "_subdict", None) or {})
                     else "")
            if getattr(solver, "_preconditioner", "auto") == "fmg" and len(
                    getattr(mesh, "dm_hierarchy", None) or ()) < 2:
                advice = ("preconditioner='fmg' was asked for, but this mesh has no "
                          "refinement levels: build it with refinement=N, or "
                          "register levels with custom_mg.set_custom_fmg.")
            elif len(getattr(mesh, "dm_hierarchy", None) or ()) > 1:
                advice = ("This mesh was refined and carries its coarse levels, "
                          "which a rotated solve does not take automatically here "
                          "(a faulted mesh, or a solver other than Stokes): "
                          "register them with custom_mg.set_custom_fmg(solver, "
                          f"mesh.multigrid_levels[:-1]{field}).")
            elif mesh.dim < mesh.cdim:
                advice = ("Build the manifold with refinement levels and register "
                          "them with custom_mg.set_custom_fmg.")
            else:
                advice = ("Build the mesh with refinement levels or through "
                          "adapt() so a coarse tail rides through, and register it "
                          f"with custom_mg.set_custom_fmg(solver, levels{field}).")
            # A tight datum solve on the fallback asks for less than it can give
            # (#1301): measured, not a law, so it is said only then.
            floor = ""
            if (float(solver.tolerance) < 1.0e-9
                    and getattr(solver, "_rotated_freeslip_datum", None)):
                floor = (f" With a wall-normal datum this fallback was measured to "
                         f"stall near 1e-10 relative (an annulus, 4e-10 at cell size "
                         f"0.2 and 1.2e-10 at 0.1), above the requested tolerance "
                         f"{float(solver.tolerance):.1e}; a registered hierarchy "
                         f"(custom FMG) reached about 2e-12 on the same case.")
            mpi.pprint("[rotated_bc] WARNING: no multigrid hierarchy is registered "
                       "for this solver (no set_custom_fmg registration, no adapt "
                       "tail); the velocity block falls back to GAMG. " + advice + floor)
            solver._rotated_gamg_fallback_warned = True
        return None
    walls = bool(getattr(solver, "_rotated_freeslip_bcs", None))
    coupled = bool(getattr(solver, "_coupled_fields", None))
    # TODO(BUG): the per-level rotation below numbers the velocity alone, and a
    # split holding coupled fields has a multi-field transfer
    # (CustomMGHierarchy._build_multifield); with coupled fields the coarse levels
    # stay Cartesian, as before the per-level rotation existed.
    if not coupled and (getattr(h, "has_split_levels", False) or
                        (walls and getattr(h, "drop_orphans", False))):
        # Per-level rotation: a split coarse level takes its own pair
        # rotation and loses its opening rows; under rotated free-slip walls
        # every coarse level takes the wall rotation and loses its normal
        # rows (a Cartesian coarse level under a rotated finest keeps wall
        # unknowns the fine operator barely reaches, and the smoother's
        # nodal block inversion meets a zero pivot); the unknowns no fine
        # unknown reaches are then dropped (utilities.fault_mg).
        from underworld3.utilities.fault_mg import rotated_split_transfers
        Pl = rotated_split_transfers(solver, h, Ps, Q, normal_rows)
        solver._custom_mg_rotated_levels = True
        if getattr(solver, "_custom_mg", None) is None:
            solver._custom_mg = _kept_pickup(solver, h)
        return Pl
    # split 0: velocity plus any coupled fields, in the numbering the multi-field
    # transfer was built in; Q is the identity on the coupled rows
    vel_is = _velocity_split_is(solver)
    vis = np.asarray(vel_is.getIndices())
    g2blk = {int(g): k for k, g in enumerate(vis)}
    Qv = Q.createSubMatrix(vel_is, vel_is)
    Pfine = Qv.matMult(Ps[-1])
    Qv.destroy()                    # only the product is kept
    # The constrained rows (rotated normals, fault-pair contact rows) take
    # no coarse correction. ``g2blk`` enumerates THIS rank's entries of the
    # velocity IS, so its values are local block rows; zeroRows takes
    # global ones, which on the sub-matrix are the rank's ownership offset
    # plus the local index. Passing the local index zeroed the wrong rows
    # on every rank but the first (#671): a rank's own constrained rows
    # kept their coarse correction while rows of the first rank lost
    # theirs — and where those were the only fine images of a coarse
    # DOF, the Galerkin coarse operator got a zero row PETSc could not
    # repair (MatGalerkin writes an identity diagonal that was never
    # allocated).
    rstart = Pfine.getOwnershipRange()[0]
    nrows_blk = sorted({rstart + g2blk[g] for g in normal_rows
                        if g in g2blk})
    Pfine.zeroRows(nrows_blk, diag=0.0)
    Pl = list(Ps[:-1]) + [Pfine]
    if getattr(h, "drop_orphans", False):
        # Unreached coarse unknowns are dropped, never injected, AFTER the
        # finest's constrained rows are zeroed: a coarse wall node's normal
        # component is reached only through those rows (or, on an axis,
        # through tangential rows weighted by a vanishing sine), and kept it
        # is a zero Galerkin diagonal. The finest's layout (and its FAC
        # patch rows) is untouched.
        from underworld3.utilities.fault_mg import record_repairs, restrict_unreached
        repairs = []
        Pl = restrict_unreached(Pl, solver.dm.comm, repairs)
        record_repairs(solver, repairs, h)
        rows = getattr(h, "level_patch_rows", None)
        if rows is not None:
            h.level_patch_rows = [None] * (len(rows) - 1) + [rows[-1]]
    # Remember an opportunistic mesh-owned pickup, so a later solve on this solver
    # (rotated or not) reuses the hierarchy instead of re-resolving it.
    if getattr(solver, "_custom_mg", None) is None:
        solver._custom_mg = _kept_pickup(solver, h)
    return Pl


def _kept_pickup(solver, h):
    """The record a resolved hierarchy is kept under on the solver. An automatic
    pickup of the mesh's own levels is marked as a resolution product
    (``auto_cached``, which a later explicit preconditioner choice drops) and
    carries the mesh's move count, so a move resolves it again."""
    keep = {"mode": "hierarchy", "hierarchy": h, "verbose": False}
    if getattr(h, "_automatic_source", False):
        keep["auto_cached"] = True
        keep["move_version"] = getattr(solver.mesh, "_move_version", None)
    return keep


def _pressure_mass_schur_pmat(solver):
    """The native 1/mu pressure-mass Schur preconditioner block, extracted from the
    solver's assembled Pmat — the SAME p-p block the standard path uses via
    ``pc_fieldsplit_schur_precondition=a11`` (the DS JacobianPreconditioner term
    ``_pp_P_G0``: ``_pp_G0``, plus :math:`|\partial h_0/\partial p|` when the
    constraint depends on the pressure). Q is identity on pressure, so the block
    needs no rotation.
    Returns None (→ selfp fallback) when the Pmat is not distinct from the operator
    or the block was not assembled. The CALLER must have assembled the Pmat
    (``snes.computeJacobian(x, J, Jp)``) and owns the returned Mat."""
    A, P = solver.snes.getJacobian()[:2]
    if P is None or P.handle == A.handle:
        return None
    pres_is = solver._subdict["pressure"][0]
    Mp = P.createSubMatrix(pres_is, pres_is)
    if Mp.norm() == 0.0:                               # not assembled → useless
        Mp.destroy()
        return None
    return Mp


def _sum_abs_deterministic(values):
    """sum |values|, the same bits wherever ``values`` sits in memory (#1341).

    ``math.fsum`` rounds once, from the exact sum, so neither the summation order
    nor the array's alignment can move it. BLAS dasum (PETSc's ``NORM_1``) can:
    on AVX-512 OpenBLAS the same data at different offsets from a 64-byte boundary
    gives one of two results an ulp apart.

    It must read ``values`` where they sit and never copy them into a fresh
    buffer: test_1089 checks it at 8 offsets, and a sum that copied first (a
    NORM_1 on a new Vec, say) would put every offset at the same alignment and
    pass while still depending on it."""
    import math

    return math.fsum(np.abs(np.asarray(values)).tolist())


def _velocity_diag_scale(Ahat, solver):
    """Mean |diag| of the (rotated) velocity block — the representative diagonal
    for constraint rows (see the zeroRowsColumns call sites). Collective on
    ``Ahat``'s communicator.

    Deterministic from run to run at a given rank count (#1341): each rank's
    sum is :func:`_sum_abs_deterministic`, and the ranks' sums are gathered on the
    operator's communicator and summed the same way. (fsum of per-rank fsums,
    divided by n, rounds more than once, so it is reproducible, not the correctly
    rounded mean.) It was ``NORM_1``, which is BLAS dasum; on AVX-512 OpenBLAS
    dasum depends on the array's alignment, and getSubVector's array lands
    somewhere new each call. The ulp went into the eliminated rows' diagonal and
    moved Krylov round-off: a warm re-solve's pressure sub-solve took 12, 13 or
    its 200 cap from run to run."""
    import math

    d = Ahat.getDiagonal()
    vis = solver._subdict["velocity"][0]
    sub = d.getSubVector(vis)
    n = sub.getSize()
    local = _sum_abs_deterministic(sub.getArray(readonly=True))
    d.restoreSubVector(vis, sub)
    d.destroy()
    comm = Ahat.getComm().tompi4py()
    s = math.fsum(comm.allgather(local)) / max(n, 1)
    return float(s) if s > 0.0 else 1.0


def _destroy_rotated_ksp_ctx(ctx):
    """Release a reusable rotated-KSP context and its owned PETSc objects."""
    if ctx is None:
        return
    if ctx.get("schur_roundoff") is not None:
        # it holds the velocity sub-KSP, and with it the multigrid, so it goes first
        ctx["schur_roundoff"].destroy()
        ctx["schur_roundoff"] = None
    if ctx.get("ksp") is not None:
        ctx["ksp"].destroy()
        ctx["ksp"] = None
    if ctx.get("pc") is not None:
        # this reference alone keeps the fieldsplit PC, its sub-KSPs and the null-mode
        # projection around the multigrid alive (#963); in parallel petsc4py defers the
        # destruction of a dropped reference, so release it here
        ctx["pc"].destroy()
        ctx["pc"] = None
    if ctx.get("Mp") is not None:
        ctx["Mp"].destroy()
        ctx["Mp"] = None
    if ctx.get("nsp") is not None:
        ctx["nsp"].destroy()
        ctx["nsp"] = None
    if ctx.get("cns") is not None:
        ctx["cns"].destroy()
        ctx["cns"] = None


def _velocity_split_is(solver):
    """Global index set of split 0 of the rotated saddle: the velocity, plus every
    coupled volume field (``add_coupled_field``), as the native grouped split has
    it (``pc_fieldsplit_0_fields = 0,<coupled ids>``). A coupled field outside both
    splits would leave part of the operator unsolved.

    With coupled fields it is the index set of ``dm.createSubDM([0, ids...])``, the
    numbering the multi-field custom-MG transfer is built in
    (``CustomMGHierarchy._build_multifield``), so the split block, its rotation and
    its prolongation all agree. Collective."""
    coupled = getattr(solver, "_coupled_fields", None) or []
    if not coupled:
        return solver._subdict["velocity"][0]
    fields = tuple([0] + [int(c.field._solver_field_id) for c in coupled])
    # Built once per DM and field set: createSubDM is collective and the loop asks
    # for this every Newton iteration. The cache is tied to the solver's _subdict,
    # which every rank rebuilds with the DM (a field added or removed), so the
    # "still valid?" test is the same on every rank; holding the dict keeps its
    # identity from being reused.
    cached = getattr(solver, "_rotated_split_is", None)
    if cached is not None and cached[0] is solver._subdict and cached[1] == fields:
        return cached[2]
    if cached is not None:
        cached[2].destroy()
    split_is, subdm = solver.dm.createSubDM(list(fields))
    subdm.destroy()
    solver._rotated_split_is = (solver._subdict, fields, split_is)
    return split_is
# A Schur right-hand side within this many machine epsilons of the round-off of its own
# terms carries nothing to solve for (#910). Measured as r0 / (eps ||A10| |x_u||) at
# pressure iteration 0 (833 decisions over two machines):
#   - cold solves: 5.7e9 (test_1018's late Newton increments) to 2e15, about 6.7e14
#     on the annulus; never fired (forcing 1e3 to 1e10, mu 1e-8 to 1e2);
#   - genuine warm corrections: 1.8e8 at mu 1, down to 1.45e6 (test_1157 at mu 1e-4)
#     and 2.27e6, where the warm pressure comes from a 1e-6 solve and its correction
#     is itself near the outer tolerance;
#   - every PC_FAILED (-11) on development: 2.4 to 301;
#   - solves development ran to the 200 cap: 363 to 3e4, and 3.9e5 to 6.5e5
#     (test_1018's workspace reuse, test_1158's second solve, a power-law warm
#     re-solve at tolerance 1e-9). There the floor is the velocity sub-solve's
#     error carried through A10 x_u, not eps, and stopping saves ~100x that solve.
# The margins are narrow at both ends, and a wrong decision costs iterations, not
# accuracy: the outer FGMRES converges to its tolerance either way (every misfire
# measured matched the direct solve as closely). A genuine correction skipped costs an
# outer iteration, whose Krylov vector can then run its own Schur solve to the cap
# (mu 1e-6 at threshold 1e7; the power-law re-solve at 1e6: outer 3 to 4, velocity
# iterations 1458 to 2246). A grind not stopped costs the cap or a -11. The ratio of
# one solve moves with the partition near 1e6 (test_1158: 6.5e5 at np 1, 1.4e6 at
# np 2), so its count there is not np-invariant; the decision is rank-uniform.
_SCHUR_ROUNDOFF = 1.0e6 * np.finfo(float).eps


class _SchurRoundoffTest:
    """A convergence test, prepended on the pressure (Schur) sub-KSP, that stops it at
    iteration 0 when its right-hand side is round-off (#910).

    Under the full factorisation the Schur solve takes ``b_p - A10 x_u``, with
    ``x_u = A00^-1 b_u`` solved first. A warm start whose pressure equations already
    hold has ``b_p`` at round-off, and ``A10 x_u`` is the divergence of a
    divergence-free increment: zero by the physics, so the right-hand side is the
    rounding of a sum whose terms are ``|A10| |x_u|``. A relative tolerance on that
    asked for a cut below what the arithmetic carries. The solve ran to its cap, a
    velocity solve per iteration, or the noise grew past the divergence tolerance at
    FGMRES's restart and the outer solve failed at iteration 0 (PC_FAILED).

    The scale is the sub-solve's own: the outer FGMRES hands the fieldsplit unit
    Krylov vectors, so nothing in the outer residual's units sets it. It is taken
    when the Schur solve starts, from the velocity sub-KSP's solution (the
    factorisation's ``x_u``; the Schur complement's inner solves have not run yet at
    iteration 0). A right-hand side above the threshold is not touched (the measured
    populations and margins are with ``_SCHUR_ROUNDOFF``), and after iteration 0 the
    default test decides. Skipping a correction that is round-off
    next to ``x_u`` cannot stall the outer solve: its next Krylov vector carries
    whatever pressure residual is left, at unit scale. COLLECTIVE (two norms on every
    rank, one decision from the global residual)."""

    def __init__(self, Ahat, vel_is, pres_is, vel_ksp):
        self.vel_is, self.pres_is = vel_is, pres_is
        self.vel_ksp = vel_ksp
        self.A10 = None
        self.abs_A10 = None
        self.abs_x = None
        self.work = None
        self.fired = 0
        self.refresh(Ahat)

    def refresh(self, Ahat):
        """Read ``|A10|`` from the operator's current values."""
        self.A10 = Ahat.createSubMatrix(self.pres_is, self.vel_is, submat=self.A10)
        ip, jj, vv = self.A10.getValuesCSR()
        if self.abs_A10 is None:
            self.abs_A10 = self.A10.copy()
        self.abs_A10.setValuesCSR(ip, jj, np.abs(vv))
        self.abs_A10.assemble()

    def __call__(self, ksp, its, rnorm):
        if its != 0:
            return PETSc.KSP.ConvergedReason.ITERATING
        x = self.vel_ksp.getSolution()
        if self.abs_x is None:
            self.abs_x = x.duplicate()
            self.work = self.abs_A10.createVecLeft()
        x.copy(self.abs_x)
        self.abs_x.abs()
        self.abs_A10.mult(self.abs_x, self.work)
        if rnorm <= _SCHUR_ROUNDOFF * self.work.norm():
            self.fired += 1
            return PETSc.KSP.ConvergedReason.CONVERGED_ATOL
        return PETSc.KSP.ConvergedReason.ITERATING

    def destroy(self):
        for name in ("A10", "abs_A10", "abs_x", "work"):
            obj = getattr(self, name)
            if obj is not None:
                obj.destroy()
                setattr(self, name, None)
        # a dropped reference is released late in parallel and would keep the
        # velocity KSP and its multigrid alive past the context (test_1142)
        if self.vel_ksp is not None:
            self.vel_ksp.destroy()
        self.vel_ksp = None


# An admitted rotation is projected out of the velocity preconditioner (#963) when its
# Jacobi-scaled residual, max |(D^-1 A m)_i| / max |m_i|, is at or below
# _projection_threshold(tol). Each row is scaled by its own diagonal, so the measure is
# local and a viscosity contrast does not move it (6.2e-4 at a contrast of 1, 5.6e-4 at
# 1e8, same mesh); it tracks the mode's constraint violation, 2 to 3 times it. An exact
# mode gives 1e-15 (analytic normal) to 4e-11 (gmsh's rounding of the circle). The
# Frobenius scale it replaced, |A m| / (|A|_F |m|), took its size from the stiffest
# cells: a contrast of 1e5 classed a faceted rotation as exact and projected it (#964,
# round 3).
#
# What projecting a near-null mode costs scales with the solve tolerance and grows with
# the rank count (#964, round 4, a Linux workstation, walls slid along their circles). At tol 1e-9,
# np 2, projecting paid at 62 tol (19464 GMRES orthogonalisations against 140115 left)
# and cost at 180 tol (49014 against 10528); at 620 tol it cost 2x at np 2 and 4.5x at
# np 4; at tol 1e-11 a mode at 6.2e-8 projected ran the velocity solve into its cap.
# Hence _NEAR_NULL_PER_TOL times the tolerance, capped at 1e-6 (where the loose solves
# cost the same either way) and floored at 1e-10, so that a mode exact to rounding is
# always projected: left unprojected it makes the count depend on the BLAS kernel.
_EXACT_NULL_MODE_TOL = 1.0e-6
_NEAR_NULL_PER_TOL = 100.0
_EXACT_NULL_MODE_FLOOR = 1.0e-10


def _projection_threshold(tol):
    """The Jacobi-scaled residual at or below which an admitted rotation is projected
    out of the velocity preconditioner, for a solve at tolerance ``tol``."""
    return max(_EXACT_NULL_MODE_FLOOR, min(_EXACT_NULL_MODE_TOL, _NEAR_NULL_PER_TOL * tol))


def _exact_velocity_null_modes(A_vv, modes, threshold=_EXACT_NULL_MODE_TOL):
    """The vectors of ``modes`` (velocity-block copies of the admitted rotations) whose
    Jacobi-scaled residual ``max |(D^-1 A_vv m)_i| / max |m_i|`` is at or below
    ``threshold``, orthonormalised, and that ratio for every mode. The others
    are destroyed. A near-null mode (a declared rotation on a faceted wall, where
    ``A_vv m`` is the faceting error) is left to the multigrid. COLLECTIVE."""
    if not modes:
        return [], []
    inv_diag = A_vv.getDiagonal()
    d = np.abs(inv_diag.getArray())
    d[d == 0.0] = 1.0
    inv_diag.setArray(1.0 / d)
    work = modes[0].duplicate()
    exact, ratios = [], []
    for m in modes:
        A_vv.mult(m, work)
        work.pointwiseMult(work, inv_diag)
        ratio = (work.norm(PETSc.NormType.NORM_INFINITY)
                 / m.norm(PETSc.NormType.NORM_INFINITY))
        ratios.append(float(ratio))
        if ratio <= threshold:
            exact.append(m)
        else:
            m.destroy()
    work.destroy()
    inv_diag.destroy()
    for i, m in enumerate(exact):
        for q in exact[:i]:
            m.axpy(-m.dot(q), q)
        m.normalize()
    return exact, ratios


class _NullModeProjectedPC:
    """The velocity block's preconditioner with its exact null modes projected out of
    what it is given and what it returns, ``z = P M (P r)``, ``P = I - sum m m^T`` (#963).

    When the rotated constraint leaves a rotation exact (an analytic normal on a circle
    or sphere), the velocity block is singular along it. A multigrid cycle returns a
    rounding-level component along the mode in each direction it makes. The KSP's null
    space does not remove that, because it acts on the right-hand side and the solution
    only, so the inner FGMRES floors near 1e-7 against its 3.3e-11. Whether rounding
    puts the floor above the tolerance depended on the OpenBLAS kernel: the test_1064
    annulus stalled under Zen, Haswell and Core2 and finished under SkylakeX. The mode
    is in the null space attached to the outer solve, so the solution loses nothing by
    keeping it out of the preconditioned directions."""

    def __init__(self, inner, modes):
        self.inner = inner
        self.modes = modes
        self.work = modes[0].duplicate()

    def _project(self, v):
        for m in self.modes:
            v.axpy(-v.dot(m), m)

    def setUp(self, pc):
        self.inner.setUp()

    def apply(self, pc, x, y):
        x.copy(self.work)
        self._project(self.work)
        self.inner.apply(self.work, y)
        self._project(y)

    def destroy(self, pc):
        # the KSP gave up its reference to the wrapped multigrid when the shell took its
        # place, so the shell owns it; in parallel petsc4py defers destruction, and the
        # whole hierarchy outlived every solve (19 MB an adjoint solve at np 2)
        if self.inner is not None:
            self.inner.destroy()
            self.inner = None
        for m in self.modes:
            m.destroy()
        self.modes = []
        if self.work is not None:
            self.work.destroy()
            self.work = None


def _project_exact_null_modes(vel_ksp, nsp, vel_is, comm, tol):
    """Wrap ``vel_ksp``'s preconditioner in :class:`_NullModeProjectedPC` when the
    admitted rotations in ``nsp`` include modes its operator annihilates to
    :func:`_projection_threshold` of the solve tolerance ``tol``. Returns the number of
    modes projected, and the Jacobi-scaled residual of each admitted mode. COLLECTIVE."""
    inner = vel_ksp.getPC()
    A_vv, P_vv = inner.getOperators()
    modes, ratios = _exact_velocity_null_modes(A_vv, _velocity_null_modes(nsp, vel_is),
                                               threshold=_projection_threshold(tol))
    if not modes:
        return 0, ratios
    shell = PETSc.PC().createPython(_NullModeProjectedPC(inner, modes), comm=comm)
    shell.setOperators(A_vv, P_vv)
    vel_ksp.setPC(shell)
    shell.setUp()
    return len(modes), ratios


# An increment's linear solves stop once their residual is this fraction of the
# Newton target (inexact Newton): the next residual is then inside the target. The
# native routes use the same fraction (_LINEAR_TARGET_FRACTION in the solvers). None
# turns the floor off, so a test can count what the cycle alone does.
_INCREMENT_TARGET_FRACTION = 0.1


def _increment_target(newton_target):
    """The absolute residual an increment's linear solves need reach: a fraction of
    the Newton loop's target (#911). :func:`_set_absolute_target` caps it at the same
    fraction of each solve's own right-hand side. An estimate of the round-off floor,
    10 eps |A|_F |u|, stood here first: it overstated round-off at least 300 times on
    test_1136's power-law box, whose loop it stalled at 3.4e-9 against a target of
    1.1e-11, where development converges."""
    if _INCREMENT_TARGET_FRACTION is None:
        return None
    return _INCREMENT_TARGET_FRACTION * float(newton_target)


def _set_absolute_target(ksp, abs_target, bhat, ctx):
    """Hold an increment's linear solve to the Newton loop's floor ``abs_target``.

    The outer KSP takes it as its absolute tolerance, capped at
    ``_INCREMENT_TARGET_FRACTION * |bhat|``, so every increment cuts its own residual
    at least tenfold and a target at or above the residual never gives a zero step;
    the native routes cap their floor the same way. Every rotated KSP is FGMRES, which
    measures the true residual, so the outer tolerance is in the residual's own units.

    The fieldsplit sub-KSPs keep their configured relative tolerances, the margins
    below the outer tolerance they were given, scaled by how far the floor has relaxed
    the outer target: by ``(abs_target / |bhat|) / rtol``, never below 1 and capped at
    the fraction. An absolute tolerance on them, in the outer residual's units, was
    the first form: the pressure solve then stopped at 6 iterations in place of 15
    on test_1087's single increment, and the fault slip moved 2.2e-4 at tolerance
    1e-6 (a review). Scaled this way an increment whose residual is far
    above the target, a first increment above all, is solved as before, and only the
    last increments of a tight solve relax (#911).

    The configured values are kept on ``ctx`` and put back when ``abs_target`` is
    None (the floor switched off) or not finite (a NaN residual, which the solve
    must fail on with its own reason; PETSc refuses the tolerance, error 63).
    COLLECTIVE (one norm)."""
    pc = ksp.getPC()
    subs = list(pc.getFieldSplitSubKSP()) if pc.getType() == "fieldsplit" else []
    base = ctx.get("floor_base")
    if base is None:
        rtol, atol = ksp.getTolerances()[:2]
        base = ctx["floor_base"] = {"rtol": rtol, "atol": atol,
                                    "sub_rtol": [sub.getTolerances()[0] for sub in subs]}
    bnorm = bhat.norm() if abs_target is not None else 0.0
    if abs_target is None or not np.isfinite(abs_target) or not np.isfinite(bnorm) \
            or bnorm <= 0.0:
        ksp.setTolerances(atol=base["atol"])
        for sub, rtol0 in zip(subs, base["sub_rtol"]):
            sub.setTolerances(rtol=rtol0)
        return
    target = min(abs_target, _INCREMENT_TARGET_FRACTION * bnorm)
    ksp.setTolerances(atol=max(base["atol"], target))
    relaxed = max(1.0, (target / bnorm) / max(base["rtol"], 1.0e-300))
    for sub, rtol0 in zip(subs, base["sub_rtol"]):
        sub.setTolerances(rtol=max(rtol0, min(rtol0 * relaxed, _INCREMENT_TARGET_FRACTION)))


def _solve_rotated_iterative(solver, Ahat, bhat, Q, Qt, normal_rows, verbose=False,
                             custom_Pl=None, nsp=None, Mp=None, ctx=None,
                             refresh_operator=True, abs_target=None):
    """Solve the rotated saddle with a SELF-CONTAINED fieldsplit-Schur KSP on the
    rotated operator. The velocity block is geometric FMG on the CUSTOM prolongation
    (PR#290, rotated) whenever the solver has a hierarchy — ``set_custom_fmg`` or a
    mesh-owned ``adapt()`` tail — else GAMG. Both bundles come from
    ``utilities.multigrid_options``, shared with the native and standard routes.

    A plain rotated Mat has no DM field info, so UW3's DM-coupled fieldsplit cannot
    split it — we build the split from EXPLICIT velocity/pressure index sets. For the
    custom-FMG case the velocity sub-PC gets our prolongation via ``setMGInterpolation``
    (needs no DM); the rotated block A_vv = Q_v A_vv Q_vᵀ is formed from Âhat
    automatically and only the FINE prolongation is rotated (Galerkin coarse ops
    auto-correct). NO direct solve of the fine system.

    Preconditioning parity with the native solve (the Schur-iteration fix):
      * ``Mp`` — the 1/mu pressure-mass block from the native Pmat
        (``_pressure_mass_schur_pmat``) is installed as a USER Schur preconditioner,
        exactly what the standard path uses via ``schur_precondition=a11``. Without
        it (Mp=None) the Schur pre falls back to selfp, which degrades badly on
        curved/deformed boundaries and variable viscosity.
      * the pressure sub-solve mirrors the native FGMRES+GASM at the solver
        tolerance; the constant-pressure nullspace is attached to the Schur
        complement for enclosed domains (the hand-built IS fieldsplit does not
        inherit it from the operator).

    ``custom_Pl`` / ``nsp`` are built by the CALLER (once, reused each Newton step;
    the null-space mode verification needs the assembled Jacobian, which only the
    caller can guarantee); None simply means "no hierarchy" / "no null modes".

    Returns ``(Uhat, reason, ctx)``. Passing ``ctx`` back in reuses the KSP/PC
    across Newton iterations — the fieldsplit ISs, Schur USER pmat and FMG
    prolongations survive; only the operator-values refresh is paid. The caller
    must keep ``Ahat``/``Mp`` the SAME Mat objects (values updated in place) and
    release the context with ``_destroy_rotated_ksp_ctx`` when done.

    ``refresh_operator=False`` is the cross-solve fast path for an exactly
    unchanged matrix: the KSP/PC/GAMG hierarchy is left untouched and only the
    right-hand side changes."""
    from underworld3.utilities import custom_mg
    dm = solver.dm
    vel_is = _velocity_split_is(solver)
    pres_is = solver._subdict["pressure"][0]

    if ctx is None:
        _coarse = None                     # no custom FMG, no coarse solve of ours
        # rotated coupled null space (pressure-const ⊕ Q·rotation) on the operator —
        # built by the CALLER (the Newton loop, after the first Jacobian assembly:
        # the mode verification needs the assembled operator).
        if nsp is not None:
            Ahat.setNullSpace(nsp)
            Ahat.setTransposeNullSpace(nsp)

        # UNIQUE prefix per KSP (see _ROT_SOLVE_COUNT) so concurrent rotated solves
        # do not share global-options state; the keys are removed after setup.
        global _ROT_SOLVE_COUNT
        _ROT_SOLVE_COUNT += 1
        pfx = f"rotfs{_ROT_SOLVE_COUNT}_"
        opts = PETSc.Options()
        tol = float(solver.tolerance)
        cfg = {
            "ksp_type": "fgmres", "ksp_rtol": str(tol), "ksp_max_it": "300",
            "pc_type": "fieldsplit", "pc_fieldsplit_type": "schur",
            "pc_fieldsplit_schur_fact_type": "full",
            # Pressure sub-solve at native-path parity (pyx Stokes defaults):
            # FGMRES at 0.1 x tol, GASM on the 1/mu mass (jacobi if only selfp
            # exists).
            #
            # The 0.1 is the MARGIN, and it is the point. The Citcom design this
            # configuration descends from (Moresi & Solomatov 1995) makes the inner
            # solves deliberately inexact, which is why the outer/Schur Krylov must
            # be flexible (fgmres, above) — inexact inner solves perturb the search
            # directions. But inexact is bounded: an inner solve must still converge
            # WELL BELOW the tolerance demanded of the outer solve. This path used to
            # ask for `tol` while the outer KSP also asks for `tol` — no margin at
            # all, the inner solve permitted to be no better than the answer it
            # feeds. Restoring the margin costs ~17% wall clock with identical outer
            # iteration counts (measured, both velocity-block routes, isotropic and
            # TI); a too-loose inner solve fails by silent stagnation, not loudly.
            "fieldsplit_pres_ksp_type": "fgmres",
            # TODO(MEASURE): the 0.1 margin sits BELOW the floor the inexact
            # velocity solve leaves in the Schur residual (measured on the
            # fault-network layouts: the pressure residual falls 5e-3 in 20
            # iterations, then creeps to the 200 cap at ~7e-6 relative, each
            # iteration a velocity-preconditioner apply). The attribute is
            # the knob for the measurement in
            # docs/developer/design/fault-parallel-placement-2026-09.md;
            # the resolved rule replaces it.
            "fieldsplit_pres_ksp_rtol": str(
                getattr(solver, "_rotated_pres_rtol", tol * 0.1)),
            "fieldsplit_pres_ksp_max_it": "200",
        }
        if Mp is not None:
            cfg["fieldsplit_pres_pc_type"] = "gasm"
        else:
            cfg["pc_fieldsplit_schur_precondition"] = "selfp"
            cfg["fieldsplit_pres_pc_type"] = "jacobi"
        if custom_Pl is None:
            # GAMG fallback velocity block. The bundle is the SHARED one (see
            # utilities.multigrid_options), so it cannot drift from what the
            # standard path applies. NOTE: the custom-FMG route is the preferred
            # velocity block — this applies only when no hierarchy is available.
            # No stale keys to clear: `pfx` is unique per rotated solve.
            cfg.update({
                "fieldsplit_vel_ksp_type": "fgmres",
                "fieldsplit_vel_ksp_rtol": str(tol * 0.033),
                "fieldsplit_vel_ksp_max_it": "200",
            })
            cfg.update({f"fieldsplit_vel_{key}": value for key, value
                        in multigrid_options.gamg_bundle().settings.items()})
        else:
            # Custom-FMG velocity block, wrapped in a short FGMRES — NOT `preonly`.
            # PCFieldSplit applies the Schur complement S = A11 - A10 A00^-1 A01
            # through THIS velocity KSP, so `preonly` replaces A00^-1 with a single
            # multigrid cycle and the pressure Krylov is handed a different system
            # S~ != S, preconditioned by a 1/mu mass built for S.
            #
            # Measured (annulus, weak plane reaching the constrained boundary,
            # eta_1/eta_0 = 1e-3, transversely isotropic): under `preonly` the
            # pressure residual falls 4.4e4 in ~16 iterations and then STAGNATES at
            # a floor ~3.1e-7, burning the remaining 184 iterations of its cap for
            # nothing, every outer iteration — 9 outer iterations total. Under
            # FGMRES it converges 1.1e8 monotonically in 17 pressure iterations — 1
            # outer. The isotropic control moves the same way (5 -> 1), so this is
            # the Schur application and not the anisotropy.
            #
            # NB the Schur application is bitwise reproducible under both settings
            # (measured), so the floor is NOT "the operator changes between
            # applications" — it is S~ being the wrong system. The precise origin of
            # the floor (most likely a range/nullspace inconsistency between S~ and
            # the constant-pressure null space attached to S below) is not isolated.
            #
            # rtol and max_it are the native path's (0.033 x tol, 200), as is the
            # GAMG fallback above. The FMG cycle reaches 0.1 x tol in ~11 iterations
            # and would be cheaper there, but a sub-solve tolerance is a guardrail:
            # the conservative value is the default and loosening it is the caller's
            # risk to take.
            cfg.update({
                "fieldsplit_vel_ksp_type": "fgmres",
                "fieldsplit_vel_ksp_rtol": str(tol * 0.033),
                "fieldsplit_vel_ksp_max_it": "200",
            })
        for k, v in cfg.items():
            opts[pfx + k] = v
        try:
            ksp = PETSc.KSP().create(comm=dm.comm)
            ksp.setOptionsPrefix(pfx)
            ksp.setOperators(Ahat)
            pc = ksp.getPC()
            pc.setType("fieldsplit")
            pc.setFieldSplitIS(("vel", vel_is), ("pres", pres_is))
            ksp.setFromOptions()
            if Mp is not None:
                pc.setFieldSplitSchurPreType(
                    PETSc.PC.FieldSplitSchurPreType.USER, Mp)
            pc.setUp()
            if custom_Pl is not None:                 # geometric FMG via custom P
                vel_pc = pc.getFieldSplitSubKSP()[0].getPC()
                A_vv, P_vv = vel_pc.getOperators()
                vel_pc.reset()
                vel_pc.setOperators(A_vv, P_vv)
                # The coarse solve is the shared bundle's redundant LU with a
                # nonzero factor shift (#901). The Galerkin-coarsened rotated
                # block inherits the rigid rotations the constraint leaves (a
                # closed circle: one; a spherical shell: three), but only
                # nearly: on every hierarchy measured it is near-singular, not
                # singular (lambda_min/lambda_max 2.0e-5 to 2.4e-8 on the
                # annulus, 2.8e-4 on the shell), and plain LU gives the SVD's
                # answer at its iteration counts. The shift acts only on a
                # pivot below PETSc's zero-pivot tolerance, the case behind
                # #306 (a coarse level that is the fine operator itself), and
                # gives the SVD's answer there too. The coarse LU reads it from
                # the bundle at vel_pc.setUp(); the `finally` drops the keys. It replaced a dense SVD of the
                # gathered matrix, O(n^3) on every rank (64 s at np 1, 102 s
                # at np 4 to factor a 614-cell shell bottom level). GAMG on
                # the coarse level only when asked for, for a bottom level too
                # large to gather (set_custom_fmg(coarse_solve="gamg")).
                _gamg = custom_mg._registered_coarse_solve(solver) == "gamg"
                _coarse = "gamg" if _gamg else "redundant"
                _modes = _velocity_null_modes(nsp, vel_is) if _gamg else []
                _near = (_rotated_rigid_body_modes(solver, Q, normal_rows, vel_is)
                         if _gamg else [])
                # FAC patch smoothing (#629): the hierarchy that built custom_Pl
                # recorded each level's patch/halo rows; row numbering is the
                # velocity-block reduced numbering on both paths, and the split
                # is per-node so the per-node rotation Q does not disturb it.
                _hier = (getattr(solver, "_custom_mg", None) or {}).get("hierarchy")
                _rows = getattr(_hier, "level_patch_rows", None)
                _fac_keys = custom_mg._configure_pcmg(
                    vel_pc, custom_Pl, coarse=_coarse,
                    smoother=solver._mg_smoother_variant,
                    patch_rows=_rows,
                    null_modes=_modes, near_null=_near)
                for _m in _modes + _near:
                    _m.destroy()
                vel_pc.setUp()
                if getattr(solver, "_custom_mg_rotated_levels", False):
                    # Rotated coarse levels: a wall node keeps one tangential
                    # row beside the two-row nodes, and the inode SOR's 2x2
                    # block inversion met a zero pivot on the Galerkin
                    # operators of a developed temperature field (four
                    # ranks on the Zhong & Gurnis annulus, 2026-10-14) with
                    # every scalar diagonal healthy; without the inode
                    # grouping the same solve converged in 9 iterations to
                    # the two-rank answer. The finest operator is untouched,
                    # and so is level 0, which is not smoothed by SOR:
                    # re-assembling it here moved its state, so the coarse PC
                    # was set up a second time at its first application, and
                    # an SVD was factored twice (#901). Its LU keeps the
                    # inode kernel at every np now; it had it at np > 1 already,
                    # where it factors a gathered copy, and lost it only at
                    # np 1, where it factors this operator.
                    for _l in range(1, vel_pc.getMGLevels() - 1):
                        _A = vel_pc.getMGSmoother(_l).getOperators()[0]
                        _A.setOption(PETSc.Mat.Option.USE_INODES, False)
                        _A.assemble()
                # The FAC blocks read their solver from the keys the `finally`
                # drops:
                # set them up while the keys are there (#892).
                custom_mg._set_up_fac_smoothers(vel_pc, _fac_keys)
                if _hier is not None:
                    _hier._record_installed_patch(solver, _rows)
            # an exact rotation (an analytic normal on a circle or sphere) is kept
            # out of the velocity preconditioner's directions (#963)
            n_projected, mode_ratios = 0, []
            if custom_Pl is not None:
                n_projected, mode_ratios = _project_exact_null_modes(
                    pc.getFieldSplitSubKSP()[0], nsp, vel_is, dm.comm, tol)
            # Constant-pressure nullspace on the Schur COMPLEMENT (enclosed
            # domains): the IS-built fieldsplit does not propagate the coupled
            # nullspace to the inner Schur solve, which is otherwise singular
            # and grinds against its iteration cap every outer iteration.
            cns = None
            if getattr(solver, "_petsc_use_pressure_nullspace", False):
                S = pc.getFieldSplitSubKSP()[1].getOperators()[0]
                cns = PETSc.NullSpace().create(constant=True, comm=dm.comm)
                S.setNullSpace(cns)
            # a Schur right-hand side at round-off stops at iteration 0 (#910)
            _vel_sub, _pres_sub = pc.getFieldSplitSubKSP()
            schur_roundoff = _SchurRoundoffTest(Ahat, vel_is, pres_is, _vel_sub)
            _pres_sub.addConvergenceTest(schur_roundoff, prepend=True)
        finally:
            # all options consumed by setFromOptions/setUp — the KSP's own, and
            # the multigrid bundle and FAC keys under the velocity sub-PC's
            # prefix, which is derived from `pfx` — drop them so the global
            # database stays clean (and bounded under time-stepping), on the
            # error path too.
            _drop_options_under(pfx)
        # Every application of a sub-solve that stopped at its cap, counted over
        # the solve (#625). The velocity KSP is applied once per Schur MatMult and
        # the pressure KSP once per outer application, so the last-application
        # counts below miss a cap hit on any earlier one. PETSc does not treat
        # DIVERGED_MAX_IT on a sub-KSP as a failure. The reason is global to the
        # KSP, so every rank counts alike.
        sub_capped = {"velocity": 0, "pressure": 0}

        def _counting(block):
            def post_solve(sub_ksp, _rhs, _x):
                if sub_ksp.getConvergedReason() == PETSc.KSP.ConvergedReason.DIVERGED_MAX_IT:
                    sub_capped[block] += 1
            return post_solve

        for _sub, _block in zip(pc.getFieldSplitSubKSP(), ("velocity", "pressure")):
            _sub.setPostSolve(_counting(_block))
        ctx = {"ksp": ksp, "pc": pc, "Mp": Mp, "nsp": nsp, "cns": cns,
               "sub_capped": sub_capped,
               "schur_roundoff": schur_roundoff,
               "declared_exempt": getattr(solver, "_rotated_declared_modes_exempt", None),
               "custom_Pl": custom_Pl, "pfx": pfx,
               # which preconditioner this solve actually got — reported so a model
               # (or a test) can assert on it instead of inferring it from timings
               "velocity_pc": "custom-FMG" if custom_Pl is not None else "GAMG",
               "coarse_solve": _coarse,
               "schur_pre": "1/mu-mass" if Mp is not None else "selfp",
               "projected_null_modes": n_projected,
               "null_mode_ratios": mode_ratios,
               "null_mode_threshold": (_projection_threshold(tol) if custom_Pl is not None
                                       else None)}
        # Mirror the degraded arms into the solver-wide fallback record (#484):
        # the ctx keys above stay authoritative for this path's own tests, but
        # "was anything substituted?" must be answerable in ONE place for any
        # solver. Recorded only when a substitution actually happened.
        if custom_Pl is None:
            solver._record_pc_fallback(
                "rotated.velocity_pc",
                requested="custom-P geometric MG on the rotated velocity block",
                installed="GAMG",
                reason="unavailable",
                detail="no multigrid hierarchy (set_custom_fmg or a mesh-owned "
                       "adapt tail) is available to the rotated path")
        if Mp is None:
            solver._record_pc_fallback(
                "rotated.schur_pre",
                requested="1/mu pressure-mass Schur preconditioner",
                installed="selfp + jacobi",
                reason="unavailable",
                detail="the native pressure-mass Pmat block could not be built; "
                       "selfp degrades on curved/deformed boundaries and "
                       "variable viscosity")
    else:
        ksp = ctx["ksp"]
        nsp = ctx["nsp"]
        # Same Mat objects, new values (ptap-with-result / createSubMatrix-with-
        # submat) — poke the KSP so PCSetUp refreshes on the changed operator.
        # refresh_operator=False is the cross-solve fast path for a provably
        # unchanged matrix: leave the KSP/PC/GAMG setup untouched entirely.
        if refresh_operator:
            ksp.setOperators(Ahat)
            if ctx.get("schur_roundoff") is not None:
                ctx["schur_roundoff"].refresh(Ahat)

    if nsp is not None:
        nsp.remove(bhat)                              # project EVERY rhs

    # An increment of the Newton loop need only bring its residual well inside the
    # loop's own target; its relative tolerance alone asks for that fraction of THIS
    # increment's residual, which for the last increment is far below round-off
    # (1e-11 of a 1e-9 residual, #911). The floor stops the outer solve there, and
    # relaxes the sub-solves by as much; early increments, whose residual is large,
    # are untouched.
    _set_absolute_target(ksp, abs_target, bhat, ctx)
    Uhat = Ahat.createVecRight()
    Uhat.set(0.0)
    ksp.solve(bhat, Uhat)
    # a hard failure is the caller's to judge (raise, or warn and go on)
    ctx["hard_failure"] = _hard_linear_failure(ksp)
    if not ctx["hard_failure"]:
        _warn_if_ksp_diverged(ksp, kind="rotated fieldsplit-Schur")
    # An identity constraint row in an ITERATIVE solve only drives its residual
    # (= û_i) below tolerance, so û_i ~ tol, not exactly 0. Because zeroRowsColumns
    # made these DOFs fully decoupled (row AND column zeroed), û_i affects no other
    # equation → setting them to exactly 0 here makes the strong v_n=0 BC exact
    # independent of the iterative tolerance, without perturbing the rest.
    _zero_rows_local(Uhat, normal_rows)
    # Sub-KSP diagnostics: the OUTER count alone hides a degraded inner solve — a
    # full Schur factorisation with a good pressure mass converges in ~1 outer
    # iteration while the pressure sub-solve grinds against its cap underneath.
    #
    # These are LAST-APPLICATION samples, not work: KSPGetIterationNumber reports
    # the most recent solve, and the velocity KSP is applied once per Schur MatMult
    # (i.e. once per pressure Krylov iteration). They are named `_last` so they are
    # not mistaken for the summed counts the solver_health report uses as its work
    # axis — wiring the rotated path into SolverInstrumentation.sub_reports() is the
    # proper fix and is not done here.
    vel_ksp, pres_ksp = ctx["pc"].getFieldSplitSubKSP()
    ctx["vel_its_last"] = vel_ksp.getIterationNumber()
    ctx["pres_its_last"] = pres_ksp.getIterationNumber()
    vel_pc_now = vel_ksp.getPC()
    if vel_pc_now.getType() == "python":          # the projection around the real PC (#963)
        vel_pc_now = vel_pc_now.getPythonContext().inner
    ctx["velocity_pc_type"] = vel_pc_now.getType()
    # A velocity FGMRES that exhausts its cap returns KSP_DIVERGED_ITS, which
    # KSPCheckSolve deliberately does NOT escalate — so without this it degrades
    # silently. (`preonly` could never fail, which is why the check is new.)
    if not ctx["hard_failure"]:     # a hard outer failure is the caller's to report
        _warn_if_ksp_diverged(vel_ksp, kind="rotated fieldsplit velocity sub-solve")
    if verbose:
        mpi.pprint(f"[rotated_bc] velocity block = {ctx['velocity_pc']} "
                   f"(PC {ctx['velocity_pc_type']}); Schur pre = {ctx['schur_pre']}; "
                   f"outer KSP {ksp.getConvergedReason()} in "
                   f"{ksp.getIterationNumber()} its (last apply: vel "
                   f"{ctx['vel_its_last']}, pres {ctx['pres_its_last']})")
    return Uhat, ksp.getConvergedReason(), ctx


def _solve_rotated_vector(solver, Ahat, bhat, normal_rows, custom_Pl=None, nsp=None,
                          ctx=None, refresh_operator=True, abs_target=None):
    """Solve the rotated operator of a single-field (vector) solver — the thin
    sheet — with one KSP on the whole matrix: geometric FMG on the custom
    prolongation when the solver has a hierarchy, else the shared GAMG bundle
    with the solver's block size. The saddle-point counterpart is
    ``_solve_rotated_iterative``; this one has no Schur complement and no
    pressure gauge. Same ``(Uhat, reason, ctx)`` contract and the same context
    reuse across Newton iterations."""
    from underworld3.utilities import custom_mg, multigrid_options
    dm = solver.dm
    if ctx is None:
        _coarse = None                     # no custom FMG, no coarse solve of ours
        if nsp is not None:
            Ahat.setNullSpace(nsp)
            Ahat.setTransposeNullSpace(nsp)
        global _ROT_SOLVE_COUNT
        _ROT_SOLVE_COUNT += 1
        pfx = f"rotvec{_ROT_SOLVE_COUNT}_"
        opts = PETSc.Options()
        tol = float(solver.tolerance)
        cfg = {"ksp_type": "fgmres", "ksp_rtol": str(tol), "ksp_max_it": "500"}
        if custom_Pl is None:
            cfg.update(multigrid_options.gamg_bundle(
                block_size=getattr(solver, "_pc_block_size", 1)).settings)
        for k, v in cfg.items():
            opts[pfx + k] = v
        try:
            ksp = PETSc.KSP().create(comm=dm.comm)
            ksp.setOptionsPrefix(pfx)
            ksp.setOperators(Ahat)
            pc = ksp.getPC()
            ksp.setFromOptions()
            if custom_Pl is not None:
                # redundant LU with the zero-pivot shift, as on the saddle
                # route; asked-for GAMG takes its own near-null space here
                # (this route has no frame rotation to carry the rigid-body
                # modes) and the verified rotations as its null space
                _gamg = custom_mg._registered_coarse_solve(solver) == "gamg"
                _coarse = "gamg" if _gamg else "redundant"
                _modes = _velocity_null_modes(nsp) if _gamg else []
                _hier = (getattr(solver, "_custom_mg", None) or {}).get("hierarchy")
                _rows = getattr(_hier, "level_patch_rows", None)
                _fac_keys = custom_mg._configure_pcmg(
                    pc, custom_Pl, coarse=_coarse,
                    smoother=solver._mg_smoother_variant,
                    patch_rows=_rows,
                    null_modes=_modes)
                for _m in _modes:
                    _m.destroy()
                pc.setUp()
                custom_mg._set_up_fac_smoothers(pc, _fac_keys)
                if _hier is not None:
                    _hier._record_installed_patch(solver, _rows)
            else:
                pc.setUp()
        finally:
            _drop_options_under(pfx)
        ctx = {"ksp": ksp, "pc": pc, "Mp": None, "nsp": nsp, "cns": None,
               "declared_exempt": getattr(solver, "_rotated_declared_modes_exempt", None),
               "custom_Pl": custom_Pl, "pfx": pfx,
               "velocity_pc": "custom-FMG" if custom_Pl is not None else "GAMG",
               "coarse_solve": _coarse,
               "schur_pre": "none"}
        if custom_Pl is None:
            solver._record_pc_fallback(
                "rotated.velocity_pc",
                requested="custom-P geometric MG on the rotated operator",
                installed="GAMG",
                reason="unavailable",
                detail="no multigrid hierarchy (set_custom_fmg or a mesh-owned "
                       "adapt tail) is available to the rotated path")
    else:
        ksp = ctx["ksp"]
        nsp = ctx["nsp"]
        if refresh_operator:
            ksp.setOperators(Ahat)
    if nsp is not None:
        nsp.remove(bhat)
    _set_absolute_target(ksp, abs_target, bhat, ctx)    # the increment floor, as the saddle route
    Uhat = Ahat.createVecRight()
    Uhat.set(0.0)
    ksp.solve(bhat, Uhat)
    ctx["hard_failure"] = _hard_linear_failure(ksp)
    if not ctx["hard_failure"]:
        _warn_if_ksp_diverged(ksp, kind="rotated vector")
    # exact at the decoupled constraint rows, independent of the iterative tolerance
    _zero_rows_local(Uhat, normal_rows)
    ctx["velocity_pc_type"] = ksp.getPC().getType()
    return Uhat, ksp.getConvergedReason(), ctx


def _drop_options_under(prefix):
    """Remove every option under ``prefix`` from the global database. A rotated
    solve writes its KSP, fieldsplit, multigrid and FAC keys under a prefix
    unique to that solve; this runs in the solve's ``finally``, so a set-up
    that raises leaves nothing behind either. Not collective."""
    opts = PETSc.Options()
    for name in list(opts.getAll()):
        if name.startswith(prefix):
            opts.delValue(name)


def _rotated_compatible(Q, g, normal_rows):
    """``Q·g``, a new vector, with the constrained normal rows zeroed: a mode made
    exactly compatible with the strong v_n = 0 constraint. Collective."""
    t = g.duplicate()
    Q.mult(g, t)
    _zero_rows_local(t, normal_rows)
    return t


def _rotated_rigid_body_modes(solver, Q, normal_rows, vel_is):
    """Copies of the velocity parts of the rigid-body modes in the rotated
    frame, the constrained normal rows zeroed: the near-null space of a GAMG
    coarse solve on the rotated saddle route. Collective."""
    out = []
    for g in _rigid_body_modes(solver):
        t = _rotated_compatible(Q, g, normal_rows)
        sub = t.getSubVector(vel_is)
        out.append(sub.copy())
        t.restoreSubVector(vel_is, sub)
        t.destroy()
        solver.dm.restoreGlobalVec(g)
    return out


def _velocity_null_modes(nsp, vel_is=None):
    """Copies of the nonzero velocity parts of the rotated null space ``nsp``:
    the verified rigid rotations (the constant-pressure vector has none).
    ``vel_is`` selects the velocity block of the saddle system; ``None`` takes
    the vectors whole (the vector problem). Collective."""
    if nsp is None:
        return []
    out = []
    for vec in nsp.getVecs():
        if vel_is is None:
            m = vec.copy()
        else:
            sub = vec.getSubVector(vel_is)
            m = sub.copy()
            vec.restoreSubVector(vel_is, sub)
        if m.norm() > 0.0:
            out.append(m)
        else:
            m.destroy()
    return out


def _rotated_nullspace(solver, Q, normal_rows):
    """Coupled Stokes null space in the rotated frame: constant pressure, plus every
    rigid rotation Q·mode that is a genuine null space of the constraints — one
    mode (-y,x) in 2D, up to THREE (e_k×r) in 3D (all three on a spherical shell
    with free-slip inner and outer boundaries; leaving them off makes the outer
    Krylov grind against a near-singular operator and pollutes the solution with
    arbitrary rotation content). Returns a PETSc.NullSpace on the composite
    vector, or None.

    Each vector is ZEROED at the constrained normal rows so it is exactly compatible
    with the strong v_n=0 constraint. Without this, a rotation-mode vector that is
    only ~O(h²)-small at the constrained rows (curved boundary: the normal in Q is
    sampled at the chord midpoint, the rotation at the true P2 node) would, when
    PETSc projects the solution onto the null space, inject a spurious wall-normal
    component — a strong BC must be exact, independent of the iterative solve.
    """
    dm = solver.dm
    vecs = []
    # constant pressure (Q = identity on pressure → unchanged)
    if getattr(solver, "_petsc_use_pressure_nullspace", False):
        pv = dm.createGlobalVec()                  # persists inside the returned NullSpace
        pv.set(0.0)
        pis = solver._subdict["pressure"][0]
        sp = pv.getSubVector(pis)
        sp.set(1.0)
        pv.restoreSubVector(pis, sp)
        pv.normalize()
        vecs.append(pv)
    # rigid rotations (rotated), each only if it satisfies the constraints.
    # COLLECTIVE: all ranks walk the same mode list, same order.
    n_rot = 0
    slack = 0.0
    flags, note = _declared_mode_flags(solver)
    declared_dofs = _declared_mode_given_dofs(solver)
    given_rejected = []
    for tg, declared in zip(_rigid_rotation_modes(solver), flags):
        report = []
        if _mode_satisfies_constraints(solver, Q, normal_rows, tg, report=report,
                                       declared=declared, declared_dofs=declared_dofs):
            tr = tg.duplicate()                    # tr persists in the NullSpace
            Q.mult(tg, tr)
            vecs.append(tr)
            n_rot += 1
            viol = report[-1]["viol"]
            if viol >= _ROTATION_MODE_TOL:
                slack = max(slack, viol)
        elif report and report[-1]["rejected_by"] == "given_wall":
            given_rejected.append(report[-1]["given_viol"])
        dm.restoreGlobalVec(tg)                    # tg transient → return to pool
    # The VELOCITY-block null-mode count (the constant-pressure mode lives in
    # the pressure block): the rotations removed from the answer, reported by
    # the solve; an asked-for GAMG coarse solve takes them as its null space.
    solver._rotated_velocity_null_modes = n_rot
    # the largest constraint violation of an admitted mode: 0 when every mode
    # is exact; read by the net-torque guard after the Newton loop
    solver._rotated_null_mode_slack = slack
    # which declared modes were exempt from the constraint test on the facet-averaged
    # walls: a deformed wall (a free-surface step) takes the exemption away, and the
    # solve says why; a wall with a given normal is tested against it all the same
    declared_any = _rotations_declared(solver.mesh)
    solver._rotated_declared_modes_exempt = flags if declared_any else None
    solver._rotated_declared_tested_walls = (
        _given_normal_walls(solver) if declared_any else None)
    if note is not None:
        _warn_declared_modes_refused(note)
    _warn_given_wall_rejections(solver, given_rejected, len(flags))
    if not vecs:
        return None
    # Make every null-space vector EXACTLY compatible with the strong v_n=0
    # constraint (zero at the constrained rows), then orthonormalise. This is what
    # keeps the wall-normal velocity exact under an iterative solve.
    for w in vecs:
        _zero_rows_local(w, normal_rows)
    ortho = []
    for w in vecs:
        for u in ortho:
            w.axpy(-w.dot(u), u)
        nrm = w.norm()
        if nrm > 1e-14:
            w.scale(1.0 / nrm)
            ortho.append(w)
    return PETSc.NullSpace().create(constant=False, vectors=ortho, comm=dm.comm)


def _mode_satisfies_constraints(solver, Q, normal_rows, tg, tol=_ROTATION_MODE_TOL,
                                report=None, declared=False, declared_dofs=None):
    """True iff the rigid-body mode ``tg`` is a genuine null mode of the
    constrained problem: it satisfies all rotated v_n=0 constraints (Q·tg ~0 on
    every constrained normal row; a declared mode that keeps every wall is exempt,
    see ``declared``) AND it is a null vector of the assembled operator (‖J·tg‖ ~0 against the velocity diagonal scale). The operator test
    is what catches pinning the rotated rows cannot see — an ESSENTIAL no-slip
    on another boundary leaves the mode tangential to the rotated wall (first
    test passes) while the eliminated operator is NOT null on it; admitting it
    then projects an irreducible component out of every increment RHS, and the
    Newton residual floors at that component's magnitude instead of converging
    (measured: rel ~2e-5 plateau on the essential-inner + rotated-outer annulus).
    (A closed circular free-slip boundary admits its one rotation; a full
    spherical shell admits all three; straight/partial walls and any essential
    BC pin them.)

    The caller must have ASSEMBLED the solver's Jacobian at some iterate; an
    unassembled J (norm 0) skips the operator test rather than passing every
    mode through a vacuous 0 ≈ 0.

    COLLECTIVE: every rank runs the same global-vector ops. Do NOT early-return on
    a per-rank ``not normal_rows`` — in parallel a rank may own no boundary node
    (empty normal_rows) while others do, and an early return there would desync the
    collective norms below and deadlock.

    ``report``, if given, is a list this appends one dict to per call: the
    constraint violation, the operator violation (``None`` when the constraint
    test already rejected the mode) and the verdict. Whether a mode is admitted
    decides whether a gauge component is projected out of the answer, so when
    two solves of the same system disagree this is the first thing to look at
    — but nothing in the returned dict was observable before.

    ``declared``: the mode is one the mesh declares (#906). Its constraint
    violation is recorded but does not reject it: the callers zero its
    constrained rows, which makes it exactly compatible with v_n = 0, and on a
    faceted sphere the facet-averaged normal leaves a declared rotation a
    discretisation-sized violation (0.008-0.016 on #906's shell). The operator
    test still applies, so a no-slip wall that pins it rejects it.

    ``declared_dofs``: with ``declared``, the ``(rows, normals)`` of the walls that
    take a given normal when the others take the facet-averaged one
    (:func:`_declared_mode_given_dofs`, #968). The mode is tested there against
    each wall's own normal, ``n . mode``, not against the constrained rows: where a
    given wall meets a facet-averaged one the node's frame carries the facet
    average too. An exact normal passes to round-off; a wrong one rejects the mode
    (``rejected_by: "given_wall"``). COLLECTIVE: every rank passes its own nodes,
    none on a rank that owns none.
    """
    tr = tg.duplicate()
    Q.mult(tg, tr)
    full = tr.norm()                              # parallel norm
    viol = _row_violation(tr, normal_rows, full)
    tr.destroy()                                  # transient duplicate
    given_viol = (None if declared_dofs is None or not declared
                  else _given_normal_violation(tg, *declared_dofs, full))
    if viol >= tol and not declared:
        if report is not None:
            report.append({"viol": float(viol), "op_viol": None, "given_viol": None,
                           "accepted": False, "rejected_by": "constraint"})
        return False
    if given_viol is not None and given_viol >= tol:
        if report is not None:
            report.append({"viol": float(viol), "op_viol": None, "given_viol": given_viol,
                           "accepted": False, "rejected_by": "given_wall"})
        return False
    # operator-nullity: rigid rotation has exactly zero strain in the discrete
    # space (P2 contains linear fields, affine cells integrate the form exactly),
    # so a genuine null mode gives assembly round-off; a pinned mode leaves O(1)
    # boundary-strip rows.
    J = solver.snes.getJacobian()[0]
    Jm = tg.duplicate()
    J.mult(tg, Jm)
    jn = Jm.norm()
    Jm.destroy()
    if jn == 0.0 and J.norm() == 0.0:             # J never assembled → cannot verify
        if report is not None:
            report.append({"viol": float(viol), "op_viol": None,
                           "accepted": True, "rejected_by": "unassembled-J"})
        return True
    op_viol = jn / (_velocity_diag_scale(J, solver) * (tg.norm() + 1e-30))
    if report is not None:
        report.append({"viol": float(viol), "op_viol": float(op_viol),
                       "given_viol": given_viol, "accepted": bool(op_viol < tol),
                       "rejected_by": None if op_viol < tol else "operator"})
    return op_viol < tol


def _given_normal_violation(tg, rows, normals, full):
    """``sqrt(sum (n . tg)^2)`` over the nodes ``rows`` (owned, ``(k, dim)``, -1 for
    a removed component) with their normals ``normals``, over ``full``. A removed
    component is held at zero, so it adds nothing. COLLECTIVE."""
    rs, _re = tg.getOwnershipRange()
    arr = tg.getArray()
    local = 0.0
    if rows.size:
        present = rows >= 0
        values = np.where(present, arr[np.where(present, rows - rs, 0)], 0.0)
        local = float(np.sum(np.sum(normals * values, axis=1) ** 2))
    return float(np.sqrt(mpi.comm.allreduce(local))) / (full + 1e-30)


def _row_violation(tr, rows, full):
    """``||tr||`` on the global ``rows`` (each rank passes the rows it owns) over
    ``full``. COLLECTIVE."""
    rs, re = tr.getOwnershipRange()
    loc = np.asarray([g - rs for g in rows if rs <= g < re], dtype=np.int64)
    trc = tr.duplicate()
    trc.set(0.0)
    tra = trc.getArray()
    tra[loc] = tr.getArray()[loc]
    trc.setArray(tra)
    viol = trc.norm() / (full + 1e-30)
    trc.destroy()
    return float(viol)


def _wall_normal_loads(solver, boundary, solve_result):
    """The normal load the constraint reaction puts on each node of ``boundary``:
    ``(xs, loads, owned)``, with ``loads[i] = -n̂_i·r_c`` (σ_nn's sign) and ``owned[i]``
    whether this rank owns node i. Both readers of the reaction take it from here.

    The Cartesian reaction r_c is copied into a zeroed local vector: ``globalToLocal``
    does not write the components an essential condition constrains, so they read zero
    and contribute nothing to σ_nn (#936). A node belongs to the rank that owns its
    first free component; a node with none carries no load and belongs to no rank.
    """
    dm = solver.dm
    dim = solver.mesh.cdim
    # Cartesian nodal reaction r_c = F(u) at the converged state, stashed by the
    # solve driver (the final ``computeFunction`` residual; for a linear residual
    # this equals the assembled A·u−b exactly).
    rc = solve_result["reaction"]                # owned by the result dict — do NOT destroy
    rstart, rend = rc.getOwnershipRange()
    rcl = dm.getLocalVec()
    try:
        # a pooled vector holds whatever its last user left
        rcl.set(0.0)
        dm.globalToLocal(rc, rcl)
        rca = np.asarray(rcl.getArray())
        lsec = dm.getLocalSection()
        l2g = dm.getLGMap()
        csec = dm.getCoordinateSection()
        cvec = np.asarray(dm.getCoordinatesLocal().array).reshape(-1, dim)
        v0, v1 = dm.getDepthStratum(0)
        normal = dict(_boundary_spec(s) for s in solve_result["boundaries"]).get(boundary)
        xs, loads, owned = [], [], []
        for q, nrm in _boundary_velocity_nodes(solver, boundary, normal=normal):
            lo = lsec.getFieldOffset(q, _VELOCITY_FIELD)
            free = [int(g) for g in l2g.apply(list(range(lo, lo + dim))) if g >= 0]
            xs.append(_point_coord(dm, dim, cvec, csec, v0, v1, q))
            # n̂·r_c, not the rotated frame's normal row: corner-correct
            loads.append(-float(np.dot(nrm, rca[lo:lo + dim])))
            owned.append(bool(free) and rstart <= free[0] < rend)
    finally:
        dm.restoreLocalVec(rcl)
    return np.array(xs), np.array(loads), np.array(owned, dtype=bool)


def boundary_normal_traction(solver, boundary, solve_result, mass="auto"):
    """Boundary normal traction σ_nn on `boundary` from the constraint reaction of the
    last rotated-free-slip solve (``solve_result`` is the dict returned by
    ``solve_rotated_freeslip`` — see its
    Returns section for the keys). Returned mean-removed (the ρg·h gauge), as
    ``(xs, sigma)`` with one entry per boundary velocity node on this rank.

    σ_nn is recovered from the CARTESIAN nodal reaction r_c = A·u − b: the nodal load
    is R_i = n̂_i · r_c(node_i), where n̂_i is THIS boundary's outward normal at node i.

    SIGN. ``n̂_i`` is whatever :func:`_boundary_velocity_nodes` produced for this
    boundary, so σ_nn is measured along that direction. The geometric default is the
    DOMAIN's outward normal everywhere, which on a concave boundary (an annulus or
    shell inner arc) points toward the centre of curvature — the opposite of what UW3
    produced before #560, so σ_nn and the dynamic topography built on it reverse sign
    there against earlier releases. With a given ``normal=``, σ_nn is read along the
    facet normal (the direction the free-slip constraint holds, #1168) with the given
    normal's sense, so ``X/|X|`` on an inner arc yields the other sign. See
    "Which way is outward" in ``docs/developer/subsystems/rotated-freeslip.md``.
    Projecting the Cartesian reaction onto the boundary normal (rather than reading the
    rotated frame's normal row) is corner-correct — at a node shared with another
    rotated-free-slip boundary the rotated frame's first row is a mix of both walls'
    normals, but n̂·r_c is the true normal traction for this boundary. At a node an
    essential wall also constrains (a corner with a Dirichlet wall), the constrained
    components are not in the reaction vector and read zero, so they contribute
    nothing to σ_nn (#936). The pointwise σ_nn is the boundary-mass de-smear of R.

    ``mass`` selects the de-smear:
      * ``"auto"`` (default) — lumped for 2D traces and 3D P1 triangles,
        MIDPOINT-RECONSTRUCTED for 3D P2 triangles.
      * ``"lumped"`` — the diagonal row-sum mass. It is monotone for supported traces,
        but invalid for 3D P2 triangles because their vertex row sums are exactly zero.
      * ``"consistent"`` — the full trace mass. Its 3D P2 MIDPOINT values are
        superconvergent (0.1–1.5% on the Zhong l=2 shell at every penalty), and that is
        the reason to choose it. Its VERTEX values are not usable: the zero vertex row
        sums make M singular on constants there, so M⁻¹ amplifies any perturbation of
        the load by O(1) independently of h (7.6% low at ``penalty=0``, 28% at 10,
        79% at 100) — the vertex-integral checkerboard (#404), measured in #633.
      * ``"p1"`` — P1-PROJECTED recovery on a 3D P2 trace (edge-midpoint loads folded
        onto vertices, lumped P1 triangle mass). Monotone and sound, but it discards the
        superconvergent midpoints along with the unusable vertices. On a P1 trace,
        identical to ``"lumped"``.
      * ``"midpoint"`` — the ``"auto"`` choice on a 3D P2 trace (#633). The consistent
        solve, keeping its superconvergent midpoint values, with the VERTEX values
        reconstructed from them: on each facet the three midpoints determine a unique
        linear function, so a vertex reads its two adjacent midpoints and subtracts the
        opposite one, averaged over incident facets. Beats ``"p1"`` on worst-node error
        at every resolution measured (h 0.25 → 0.11), by 1.8x to 4.9x. On a P1 trace,
        identical to ``"lumped"``.

    Parallel-safe: r_c is scattered to a local vector (ghosts included) and read by LOCAL
    section offset. In 3D, coordinate-keyed reactions and boundary elements are gathered
    to rank zero, which assembles and solves the global boundary-mass system once before
    scattering each rank's recovered values. The mean-removal gauge remains global. Only
    triangular P1/P2 traces are supported in 3D.
    """
    xs, loads, _owned = _wall_normal_loads(solver, boundary, solve_result)
    # σ_nn = −(nodal reaction), de-smeared by the SHARED boundary-mass primitive and
    # mean-removed (the ρg·h gauge). partial_reaction=False: the reaction here comes from
    # the ASSEMBLED global operator Q(A·u−b), already complete at every node (ranks agree
    # at a partition-cut node — must OVERWRITE, not sum, else shared nodes double-count).
    return xs, _desmear(solver, boundary, xs, loads, mass,
                        remove_mean=True, partial_reaction=False)


def boundary_normal_traction_integral(solver, boundary, solve_result, fn,
                                      remove_mean=True):
    r"""Return ``integral((sigma_nn - mean) * fn, boundary)`` directly from the
    assembled rotated-constraint reaction.

    This is the weak/integral counterpart of :func:`boundary_normal_traction`.
    It contracts the nodal reaction with ``fn`` at the velocity interpolation
    nodes before any pointwise boundary-mass recovery. On curved P2 boundaries
    this is a fitted quantity and therefore does not consume the slowly
    converging recovered vertex values described in issue #414.

    Each assembled reaction degree of freedom is counted on its owning rank,
    followed by an MPI sum on the mesh communicator. The operation does not
    gather boundary topology or recovered values onto rank zero.
    ``remove_mean=True`` removes the constant-traction gauge using boundary
    integrals of ``fn`` and one.
    """
    if not isinstance(remove_mean, (bool, np.bool_)):
        raise TypeError("remove_mean must be True or False.")

    import underworld3 as uw

    fn = sympy.sympify(fn)
    # refused from fn itself, the same on every rank: a refusal from the
    # evaluated values was raised only by the ranks holding wall nodes, and
    # the others waited in the reduction below
    if isinstance(fn, sympy.MatrixBase) and fn.shape != (1, 1):
        raise ValueError(
            f"fn must be a scalar, one value per boundary node; got a matrix of "
            f"shape {fn.shape}.")
    comm = solver.dm.comm.tompi4py()
    # each node counted once, on its owner; the loads are boundary_normal_traction's
    xs, loads, owned = _wall_normal_loads(solver, boundary, solve_result)
    owned_reactions = loads[owned]

    # evaluate is collective when fn reads a mesh variable: every rank makes
    # the call, a rank owning no node on the wall with no points
    coords = np.ascontiguousarray(xs[owned], dtype=float).reshape(-1, solver.mesh.cdim)
    weights = np.asarray(uw.function.evaluate(fn, coords), dtype=float).reshape(-1)
    if owned_reactions.size:
        if weights.size == 1 and len(owned_reactions) != 1:
            weights = np.full(len(owned_reactions), float(weights[0]))
        if weights.size != len(owned_reactions):
            raise ValueError("fn must evaluate to one scalar per boundary node.")
        local_weighted = float(np.dot(owned_reactions, weights))
        local_total = float(np.sum(owned_reactions))
    else:
        local_weighted = 0.0
        local_total = 0.0

    weighted = float(comm.allreduce(local_weighted))
    if not remove_mean:
        return weighted

    total = float(comm.allreduce(local_total))
    area = float(uw.maths.BdIntegral(solver.mesh, fn=1.0, boundary=boundary).evaluate())
    if not np.isfinite(area) or area <= 0.0:
        raise RuntimeError(f"Boundary {boundary!r} has non-positive area {area}.")
    fn_integral = float(
        uw.maths.BdIntegral(solver.mesh, fn=fn, boundary=boundary).evaluate()
    )
    return weighted - (total / area) * fn_integral


def dynamic_topography_field(solver, boundary, solve_result, field,
                             buoyancy_scale=1.0, mass="auto"):
    """Populate a scalar MeshVariable ``field`` with the dynamic topography
    :math:`h = -(\\sigma_{nn}-\\overline{\\sigma_{nn}})/(\\Delta\\rho\\,g)` on ``boundary``,
    recovered from the rotated-free-slip constraint reaction. ``mass="auto"`` uses
    lumped recovery where valid and midpoint-reconstructed recovery for 3D P2
    triangles.
    Interior nodes are left untouched. Returns ``field``.

    This is the hand-off to the free-surface machinery: the 3-number topography
    integrator drives node motion from a surface field, so σ_nn is written onto the
    boundary nodes of a P1 (or higher) scalar field it can read / BdIntegral. Parallel-
    safe: the recovery is partition-independent and the write is local (each rank fills
    its own boundary nodes, matched by coordinate to the recovery output).
    """
    dim = solver.mesh.cdim
    xs, sig = boundary_normal_traction(solver, boundary, solve_result, mass=mass)
    # σ_nn is already mean-removed (the ρg·h gauge); topography h = -σ_nn / (Δρ g).
    def key(c):
        return tuple(round(float(t), 9) for t in np.asarray(c).ravel()[:dim])
    hmap = {key(x): -float(s) / buoyancy_scale for x, s in zip(np.asarray(xs), np.asarray(sig))}
    # shared bulk field write (parallel-safe: write ONCE, not per node)
    return write_boundary_scalar_field(solver, field, hmap, dim)


def _rigid_rotation_fields(c, cdim):
    """The rigid rotations at the points ``c``: ``[(-y,x)]`` in 2D, ``[e_k×r]``
    for k=x,y,z in 3D."""
    if cdim == 2:
        return [np.column_stack([-c[:, 1], c[:, 0]])]
    x, y, z = c[:, 0], c[:, 1], c[:, 2]
    zero = np.zeros_like(x)
    return [np.column_stack([zero, -z, y]),      # e_x × r
            np.column_stack([z, zero, -x]),      # e_y × r
            np.column_stack([-y, x, zero])]      # e_z × r


def _rotations_declared(mesh):
    """True when the mesh declares its rotation null modes (#906): a factory for
    a closed surface did, or a user assigned ``mesh.nullspace_rotations``. An
    empty declaration counts: the mesh has none."""
    return getattr(mesh, "_nullspace_rotations", None) is not None


# A declared rotation leaves a rotated wall in place when every vertex of the wall lies
# at one distance from the rotation's centre, to this relative tolerance (#906).
_WALL_INVARIANCE_TOL = 1.0e-9


def _affine_rotation(mode, X):
    """``(A, m0)`` with ``mode(x) = A x + m0`` and A antisymmetric and nonzero, from the
    sympy field ``mode`` of the coordinates ``X``, or None when it is not that."""
    cdim = len(X)
    f = sympy.lambdify(X, list(sympy.Matrix(mode)), "numpy")
    m0 = np.asarray(f(*np.zeros(cdim)), dtype=float)
    A = np.column_stack([np.asarray(f(*e), dtype=float) - m0 for e in np.eye(cdim)])
    scale = np.linalg.norm(A)
    probe = np.linspace(0.3, 1.7, cdim)
    affine = np.allclose(np.asarray(f(*probe), dtype=float), m0 + A @ probe,
                         rtol=1.0e-12, atol=1.0e-12 * max(scale, 1.0))
    if scale == 0.0 or not affine or np.linalg.norm(A + A.T) > 1.0e-12 * scale:
        return None
    return A, m0


def _declared_centre(mesh):
    """The one point about which every mode the mesh declares rotates, or None when
    there is none: a mode that is not a rigid rotation (a screw has a part along its
    axis), modes about different points, or axes that meet in a line (a single
    declared rotation in 3-D). Each mode ``A x + m0`` vanishes on its axis, so the
    centre solves every ``A c = -m0`` at once."""
    X = list(mesh.X)
    blocks = [_affine_rotation(mode, X) for mode in mesh._nullspace_rotations]
    if not blocks or any(b is None for b in blocks):
        return None
    A = np.vstack([b[0] for b in blocks])
    rhs = -np.concatenate([b[1] for b in blocks])
    centre, _res, rank, _sv = np.linalg.lstsq(A, rhs, rcond=None)
    if rank < mesh.cdim:
        return None
    misfit = np.linalg.norm(A @ centre - rhs)
    if misfit > 1.0e-10 * np.linalg.norm(A) * max(1.0, np.linalg.norm(centre)):
        return None
    return centre


def _wall_vertex_rows(dm, name):
    """Rows of the local coordinate array for the vertices in the closure of the
    facets labelled ``name`` on this rank: the wall rotated free slip constrains. A
    label can also hold points off the wall (SegmentedSphericalShell's ``Upper``
    labels interior vertices directly), so its own vertex stratum is not read."""
    rows = set()
    # dm.getLabel never returns None: a missing name gives a label with a null
    # handle, and a query on it is a segmentation fault (#1163).
    if not dm.hasLabel(name):
        return np.empty(0, dtype=np.int64)
    label = dm.getLabel(name)
    fs, fe = dm.getHeightStratum(1)
    vs, ve = dm.getDepthStratum(0)
    csec = dm.getCoordinateSection()
    cdim = dm.getCoordinateDim()
    values = label.getValueIS()
    for value in (values.getIndices() if values else ()):
        points = label.getStratumIS(int(value))
        if not points:
            continue
        for facet in points.getIndices():
            if fs <= facet < fe:
                for q in dm.getTransitiveClosure(int(facet))[0]:
                    if vs <= q < ve:
                        rows.add(csec.getOffset(int(q)) // cdim)
    return np.fromiter(rows, dtype=np.int64, count=len(rows))


def _declared_mode_flags(solver):
    """For each mode :func:`_rigid_rotation_modes` returns, whether it is exempt from
    the constraint-row test (#906), and the reason to warn when an exemption the mesh
    asked for was refused (None otherwise). COLLECTIVE.

    The test compares a mode with the normals of the constrained rows. On a faceted
    sphere the facet-averaged normal is not radial at the nodes, so a true rotation
    fails it by the faceting error. A declared mode is exempt when that is the only
    reason it could fail:

    - the exemption covers the facet-averaged walls (``normal=None``); a wall with a
      given normal is tested against that normal instead, which an exact normal passes
      to round-off (:func:`_declared_mode_given_walls`, #968). Every wall's constraint
      is along its facet-weighted normal (#1168), so a given-normal wall leaves the
      rotation the same faceting-sized violation of the constrained rows;
    - the declared modes are rigid rotations about one point, their centre;
    - every facet-averaged wall's vertices, the closure of its labelled facets, are
      equidistant from that centre to ``_WALL_INVARIANCE_TOL``: the wall is a sphere
      (a circle in 2-D) about it. Faceting keeps vertices on the sphere and only edge
      midpoints off it. A deformed wall fails, a free surface after its first step
      for example, and so does any other surface of revolution.

    A mode that is not exempt takes the test like an undeclared one. Every mode gets
    the same verdict. The coordinates are the DM's, which are non-dimensional.
    """
    from mpi4py import MPI

    mesh = solver.mesh
    cdim = mesh.cdim
    if not _rotations_declared(mesh):
        return [False] * (1 if cdim == 2 else 3), None
    n_modes = len(mesh._nullspace_rotations)
    if n_modes == 0:
        # the mesh declares that it has no rotation: nothing to exempt or warn about
        return [], None
    specs = [_boundary_spec(spec) for spec in getattr(solver, "_rotated_freeslip_bcs", [])]
    # the walls the exemption covers: a given-normal wall is tested against its given
    # normal instead (:func:`_declared_mode_given_walls`). Every wall is constrained
    # along its facet-weighted normal (#1168), so a rotation fails the constraint rows
    # by the faceting error on a given-normal wall too.
    specs = [(name, normal) for name, normal in specs if normal is None]

    centre = _declared_centre(mesh)
    if centre is None:
        return [False] * n_modes, (
            "the rotation modes the mesh declares are not rigid rotations about one "
            "point, so they are not exempt from the constraint test")

    dm = mesh.dm
    coords = dm.getCoordinatesLocal().array.reshape(-1, cdim)
    # every wall's nearest and furthest vertex, reduced over all ranks before any
    # verdict, so every rank reaches every reduction
    spread = []
    for name, _normal in specs:
        rows = (np.arange(coords.shape[0]) if name == SHEET_TANGENCY
                else _wall_vertex_rows(dm, name))
        d = np.linalg.norm(coords[rows] - centre, axis=1)
        lo = mpi.comm.allreduce(float(d.min()) if d.size else np.inf, op=MPI.MIN)
        hi = mpi.comm.allreduce(float(d.max()) if d.size else -np.inf, op=MPI.MAX)
        spread.append((name, (hi - lo) / hi if hi > 0.0 else 0.0))
    for name, rel in spread:
        if rel > _WALL_INVARIANCE_TOL:
            return [False] * n_modes, (
                f"rotated wall {name!r} is not a sphere about the rotation centre "
                f"{np.round(centre, 12).tolist()}: its vertices' distances from it "
                f"spread over {rel:.2g} of the radius, against "
                f"{_WALL_INVARIANCE_TOL:g}. The declared rotation modes therefore take "
                f"the constraint test, and where they fail it the answer may carry a "
                f"rigid rotation that the solve does not remove and still reports "
                f"converged. If the walls were moved rigidly (a translation by "
                f"mesh.deform, for example), declare the rotation about their new "
                f"centre: set mesh.nullspace_rotations (#969)")
    return [True] * n_modes, None


def _given_normal_walls(solver):
    """Every rotated wall that takes a given normal: the walls a declared mode is
    tested on against that normal (all of them with the constraint rows when no wall
    takes the facet-averaged normal). Reported as ``declared_modes_tested_walls``."""
    specs = [_boundary_spec(spec) for spec in getattr(solver, "_rotated_freeslip_bcs", [])]
    return [name for name, normal in specs if normal is not None]


def _declared_mode_given_walls(solver):
    """The rotated walls that take a given normal: a declared mode is tested on them
    against that normal (#968), every wall being constrained along its facet-weighted
    normal (#1168). Empty when no wall takes a given normal. The same on every rank."""
    specs = [_boundary_spec(spec) for spec in getattr(solver, "_rotated_freeslip_bcs", [])]
    return [name for name, normal in specs if normal is not None]


def _declared_mode_given_dofs(solver):
    """``(rows, normals)`` for :func:`_declared_mode_given_walls` on this rank: each
    owned node's velocity rows (``(k, dim)``, -1 for a component an essential
    condition removed) and that wall's own normal there, from
    :func:`build_rotation`; None when no wall is tested."""
    walls = _declared_mode_given_walls(solver)
    if not walls:
        return None
    dim = solver.mesh.cdim
    by_wall = getattr(solver, "_rotated_given_wall_dofs", {})
    parts = [by_wall[name] for name in walls if name in by_wall]
    rows = np.concatenate([p[0] for p in parts]) if parts else np.empty((0, dim), np.int64)
    normals = np.concatenate([p[1] for p in parts]) if parts else np.empty((0, dim))
    return rows, normals


def _warn_given_wall_rejections(solver, violations, offered):
    """Say, once, that the given-wall test rejected ``len(violations)`` of the
    ``offered`` declared modes (#968). ``violations`` is reduced over the ranks, so
    every rank calls this alike."""
    if not violations:
        return
    what = ("The declared rotation mode is not removed" if offered == 1 else
            f"{len(violations)} of the {offered} declared rotation modes are not removed")
    kept = "that rotation" if len(violations) == 1 else "those rotations"
    _warn_declared_modes_refused(
        f"{what}: "
        f"the rotated walls {_declared_mode_given_walls(solver)} take a given normal "
        f"that a rotation about the mesh's centre is not tangent to (violation up to "
        f"{max(violations):.2g} against {_ROTATION_MODE_TOL:g}), so the answer keeps "
        f"{kept}. Give those walls the normal of a surface of revolution "
        f"about that centre, or the facet-averaged normal")


def _warn_declared_modes_refused(note):
    """Say, once, why the declared rotation modes are not exempt (#906)."""
    import warnings

    with mpi.selective_ranks(0) as selected:
        if selected:
            warnings.warn(f"{note} (#906).", UserWarning)


def _declared_rotation_fields(mesh, c):
    """The mesh's declared rotation modes evaluated at the points ``c``, one
    ``(N, cdim)`` array per mode, or None when the mesh declares nothing (the
    Cartesian rotations are then offered and detected, as before)."""
    if not _rotations_declared(mesh):
        return None
    X = list(mesh.X)
    fields = []
    for mode in mesh._nullspace_rotations:
        cols = []
        for comp in sympy.Matrix(mode):
            f = sympy.lambdify(X, comp, "numpy")
            cols.append(np.broadcast_to(np.asarray(f(*c.T), dtype=float), (c.shape[0],)))
        fields.append(np.column_stack(cols))
    return fields


def _rigid_rotation_modes(solver):
    """The rigid-body rotation modes as composite GLOBAL vectors (velocity DOFs
    only, zero pressure): the modes the mesh declares
    (``mesh.nullspace_rotations``, #906), or, for a mesh that declares none, the
    Cartesian rotations ``[(-y,x)]`` in 2D, ``[e_k×r]`` for
    k=x,y,z in 3D — a spherical shell with free-slip on both boundaries has all
    THREE, and so does a sheet on the surface of a sphere (embedding dimension
    three), whose tangency constraint every Killing field satisfies. Parallel-safe: built via localToGlobal on the velocity sub-DM, so
    shared nodes are handled by PETSc, not double-counted. The vectors are
    borrowed from the DM pool — every one must go back via
    ``dm.restoreGlobalVec``. COLLECTIVE: all ranks build the same mode list."""
    # the model's own (non-dimensional) coordinates: the declared modes are written
    # in them, and a unit-aware array would not combine with a plain offset (#877)
    c = solver.Unknowns.u.coords_nd
    fields = _declared_rotation_fields(solver.mesh, c)
    if fields is None:
        fields = _rigid_rotation_fields(c, solver.mesh.cdim)
    return _velocity_field_modes(solver, fields)


def _rigid_body_modes(solver):
    """The Cartesian rigid-body modes, translations then rotations, as composite
    GLOBAL vectors (velocity DOFs only). They are a near-null space for GAMG,
    not a null space: no constraint is checked. Borrowed from the DM pool like
    :func:`_rigid_rotation_modes`. COLLECTIVE."""
    c = solver.Unknowns.u.coords_nd
    cdim = solver.mesh.cdim
    translations = []
    for k in range(cdim):
        t = np.zeros((c.shape[0], cdim))
        t[:, k] = 1.0
        translations.append(t)
    return _velocity_field_modes(solver, translations + _rigid_rotation_fields(c, cdim))


def _velocity_field_modes(solver, fields):
    """Each nodal velocity field in ``fields`` (non-dimensional, one row per local
    velocity node, in the local vector's order) as a composite global vector, through
    localToGlobal on the velocity sub-DM."""
    dm = solver.dm
    vis, sub = solver._subdict["velocity"][0], solver._subdict["velocity"][1]
    local = sub.createLocalVec()
    modes = []
    for f in fields:
        # the fields are non-dimensional (from coords_nd), as the vectors are; going
        # through the velocity variable's .array would scale them, or refuse a plain
        # array when the variable carries units (#877)
        local.array[...] = np.asarray(f, dtype=float).ravel()
        tg = dm.getGlobalVec()
        tg.set(0.0)
        sg = tg.getSubVector(vis)
        sub.localToGlobal(local, sg)
        tg.restoreSubVector(vis, sg)
        _complete_mode_on_coupled_fields(solver, tg)
        modes.append(tg)
    local.destroy()
    return modes


def _complete_mode_on_coupled_fields(solver, tg):
    """Give a rigid-rotation mode its coupled-field part, in place.

    The rotation fixes only the velocity; a coupled field takes the values that make
    its own rows of the operator vanish on the mode, ``c = -A_cc^-1 A_cu u_rot``,
    from the assembled Jacobian. A field a rotation leaves unchanged (a scalar
    invariant such as the micromorphic chi) gets zero, since ``A_cu u_rot = 0``; a
    Cosserat micro-rotation gets the rotation rate. No per-model knowledge is
    needed. Collective; a no-op without coupled fields."""
    coupled = getattr(solver, "_coupled_fields", None) or []
    if not coupled:
        return
    J = solver.snes.getJacobian()[0]
    if J is None or not J.assembled:
        raise RuntimeError(
            "rigid-rotation mode with coupled fields: the Jacobian must be assembled "
            "before the mode is built")
    uis = solver._subdict["velocity"][0]
    # every coupled field together, in the DM's own numbering (one index set for
    # the sub-matrix and the sub-vector alike)
    cis, cdm = solver.dm.createSubDM([int(c.field._solver_field_id) for c in coupled])
    cdm.destroy()
    A_cu = J.createSubMatrix(cis, uis)
    ur = tg.getSubVector(uis)
    rhs = A_cu.createVecLeft()
    A_cu.mult(ur, rhs)
    tg.restoreSubVector(uis, ur)
    A_cu.destroy()
    if rhs.norm(PETSc.NormType.NORM_INFINITY) > 0.0:     # a global norm: rank-uniform
        rhs.scale(-1.0)
        A_cc = J.createSubMatrix(cis, cis)
        ksp = PETSc.KSP().create(comm=A_cc.getComm())
        ksp.setOperators(A_cc)
        ksp.setType("gmres")
        ksp.getPC().setType("gamg")
        ksp.setTolerances(rtol=1.0e-12, atol=0.0, max_it=500)
        c = A_cc.createVecRight()
        c.set(0.0)
        ksp.solve(rhs, c)
        _warn_if_ksp_diverged(ksp, "rigid-rotation mode, coupled-field part")
        sub = tg.getSubVector(cis)
        c.copy(sub)
        tg.restoreSubVector(cis, sub)
        ksp.destroy(); A_cc.destroy(); c.destroy()
    rhs.destroy()
    cis.destroy()
