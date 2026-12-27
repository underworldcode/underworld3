"""A closed curved wall keeps every particle that crosses it (#1446).

The outer wall of an annulus or spherical-shell mesh is made of straight edges (flat
faces in 3-D) between nodes on the circle (sphere). The mesh's analytic restore tests the
radius, so a particle that ends a step between an edge and the arc (r < R, but outside
the mesh) is not restored, and the advection's final migrate deletes it without a word:
measured, a closed annulus in free-slip convection lost 12 of 13940 particles in 100
steps. Swarm advection now also restores against the mesh's real boundary facets.

The mesh's own ``return_coords_to_bounds`` (what the semi-Lagrangian trace-back uses) is
unchanged, and a box, whose walls are flat, gives the same particles as before.
"""
import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]


def _push_outward(mesh, swarm, distance, steps):
    """Advect with a unit radial velocity, ``distance`` in all, in ``steps`` steps."""
    x = mesh.X
    r = sympy.sqrt(sum(xi**2 for xi in x))
    v = sympy.Matrix([[xi / r for xi in x]])
    for _ in range(steps):
        swarm.advection(v, distance / steps)


def _total(swarm):
    return uw.mpi.comm.allreduce(swarm.local_size)


def test_a_closed_annulus_keeps_every_particle_pushed_into_its_outer_wall():
    mesh = uw.meshing.Annulus(radiusInner=0.55, radiusOuter=1.0, cellSize=1.0 / 16, qdegree=2)
    swarm = uw.swarm.Swarm(mesh)
    swarm.populate(fill_param=3)
    n0 = _total(swarm)
    _push_outward(mesh, swarm, 0.1, 5)
    assert _total(swarm) == n0


def test_a_closed_spherical_shell_keeps_every_particle_pushed_into_its_outer_wall():
    mesh = uw.meshing.SphericalShell(radiusInner=0.55, radiusOuter=1.0, cellSize=0.25, qdegree=2)
    swarm = uw.swarm.Swarm(mesh)
    swarm.populate(fill_param=2)
    n0 = _total(swarm)
    _push_outward(mesh, swarm, 0.1, 5)
    assert _total(swarm) == n0


def test_a_box_puts_crossing_particles_on_its_wall_as_before():
    """The issue's box: particles that cross y = 0 land exactly on it (the face clamp),
    every one is kept, and no particle is moved off the wall by the facet restore."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.1, qdegree=3)
    swarm = uw.swarm.Swarm(mesh)
    swarm.populate(fill_param=3)
    y0 = np.asarray(swarm._particle_coordinates.data)[:, 1].copy()
    n0 = _total(swarm)
    crossing = uw.mpi.comm.allreduce(int((y0 < 0.25).sum()))
    for _ in range(5):
        swarm.advection(sympy.Matrix([[0, -1]]), 0.05)
    y = np.asarray(swarm._particle_coordinates.data)[:, 1]
    assert _total(swarm) == n0
    assert uw.mpi.comm.allreduce(int((y == 0.0).sum())) == crossing


def test_the_mesh_restore_the_trace_back_uses_is_unchanged():
    """On an undeformed annulus, ``return_coords_to_bounds`` is still the analytic
    radial closure: a point beyond the outer wall goes to 0.99 of its radius, and a
    point in the gap between an edge and the arc is left where it is."""
    mesh = uw.meshing.Annulus(radiusInner=0.55, radiusOuter=1.0, cellSize=1.0 / 16, qdegree=2)
    fn = mesh.return_coords_to_bounds
    assert fn is mesh._analytic_return_coords_to_bounds
    pts = np.array([[1.01, 0.0], [0.0, 1.0 - 1.0e-4]])
    out = fn(pts.copy())
    assert np.allclose(out[0], [0.99, 0.0], rtol=0, atol=1e-14)
    assert np.array_equal(out[1], pts[1])


# --- the facet restore on other kinds of mesh, and its cache key -------------------


def test_a_swarm_on_a_closed_surface_mesh_advects_as_before():
    """A spherical manifold (2-D in 3-D) has no boundary facets in the facet
    restore's sense; its own closure is the whole restore, as it was."""
    mesh = uw.meshing.SphericalManifold(radius=1.0, cellSize=0.3)
    x, y, _ = mesh.X
    swarm = uw.swarm.Swarm(mesh)
    swarm.populate(fill_param=2)
    n0 = _total(swarm)
    swarm.advection(sympy.Matrix([[-y, x, 0]]), 0.01)
    assert _total(swarm) == n0


def test_the_facet_restore_refuses_a_surface_mesh_and_says_what_to_do():
    """A boundary surface (1-D in 2-D) has no analytic closure, so its restore is the
    facet restore, which assumed equal dimensions and raised IndexError. It now
    refuses with the remedy, and a swarm on it advects once a closure is assigned."""
    box = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                            cellSize=0.1)
    surface = box.extract_surface("Top")
    with pytest.raises(NotImplementedError, match="return_coords_to_bounds"):
        surface.return_coords_to_bounds(np.array([[0.5, 1.0]]))

    def onto_the_top(coords):
        coords[:, 0] = np.clip(coords[:, 0], 0.0, 1.0)
        coords[:, 1] = 1.0
        return coords

    surface.return_coords_to_bounds = onto_the_top
    swarm = uw.swarm.Swarm(surface)
    swarm.populate(fill_param=2)
    n0 = _total(swarm)
    swarm.advection(sympy.Matrix([[0.1, 0]]), 0.01)
    assert _total(swarm) == n0


def test_a_second_mesh_on_the_same_dm_sees_the_walls_move():
    """Two Mesh objects on one DM keep separate geometry counters. A move through the
    first that keeps the coordinate sum (a shear about y = 0.5) used to leave the
    second restoring to the old top wall: (0.5, 1.05), inside the new domain, went to
    y = 1.0. The PETSc coordinate vector in the cache key sees the move."""
    m = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                          cellSize=0.1)
    m2 = uw.discretisation.Mesh(m.dm)
    m2.deform(np.asarray(m2.X.coords, dtype=float).copy())
    P = np.array([[0.5, 1.05]])
    m2.return_coords_to_bounds(P.copy())                 # build the cache
    X = np.asarray(m.X.coords, dtype=float).copy()
    d = 0.2 * (X[:, 1] - 0.5)
    m.deform(np.column_stack([X[:, 0] - d, X[:, 1] + d]))
    out = np.asarray(m2.return_coords_to_bounds(P.copy()))
    assert np.array_equal(out, P), out


def test_the_cache_key_reads_no_deprecated_accessor():
    import warnings
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mesh._boundary_facet_geometry()
    assert not [w for w in caught if "mesh.data" in str(w.message)]


# --- a box's face clamp is exact, so the facet test is skipped until the mesh moves ---


def _box_with_a_dented_right_wall(move):
    """A box whose right wall is pushed in by up to 0.1 at mid-height (a concave
    dent: a point to the right of the dent has x < 1, so the face clamp leaves it
    outside the mesh), moved through ``move(mesh, new_coords)``."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.1, qdegree=2)
    swarm = uw.swarm.Swarm(mesh)
    swarm.populate(fill_param=3)
    assert mesh._analytic_closure_is_exact
    X = np.array(mesh.X.coords, copy=True)
    X[:, 0] -= 0.1 * X[:, 0] * np.sin(np.pi * X[:, 1])
    move(mesh, X)
    return mesh, swarm


@pytest.mark.parametrize("move", [
    pytest.param(lambda mesh, X: mesh.deform(X), id="deform"),
    pytest.param(lambda mesh, X: mesh._deform_mesh(X), id="mover"),   # what the movers call
])
def test_a_box_with_a_moved_wall_keeps_every_particle(move):
    mesh, swarm = _box_with_a_dented_right_wall(move)
    assert not mesh._analytic_closure_is_exact
    n0 = _total(swarm)
    for _ in range(5):
        swarm.advection(sympy.Matrix([[1, 0]]), 0.04)
    assert _total(swarm) == n0


def test_an_assigned_closure_is_not_taken_as_exact():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.1, qdegree=2)
    assert mesh._analytic_closure_is_exact
    mesh.return_coords_to_bounds = lambda coords: np.clip(coords, 0.0, 1.0)
    assert not mesh._analytic_closure_is_exact


def test_an_undeformed_box_skips_the_facet_test(monkeypatch):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0, 0.0),
                                             maxCoords=(1.0, 1.0, 1.0), cellSize=0.25,
                                             qdegree=2)
    swarm = uw.swarm.Swarm(mesh)
    swarm.populate(fill_param=2)
    calls = []
    monkeypatch.setattr(type(swarm), "_facet_restore_candidates",
                        lambda self, *a, **k: calls.append(1))
    n0 = _total(swarm)
    swarm.advection(sympy.Matrix([[0, 0, 1]]), 0.2)
    assert calls == [] and _total(swarm) == n0


@pytest.mark.parametrize("make", [
    pytest.param(lambda: uw.meshing.Annulus(radiusInner=0.55, radiusOuter=1.0,
                                            cellSize=1.0 / 16, qdegree=2), id="annulus"),
    pytest.param(lambda: uw.meshing.UnstructuredSimplexBox(
        minCoords=(0.0, 0.0, 0.0), maxCoords=(1.0, 1.0, 1.0), cellSize=0.1, qdegree=2),
        id="box3d"),
])
def test_the_interior_grid_sets_aside_only_points_far_inside(make):
    """A point the grid calls interior is inside the mesh and beyond reach of
    every facet centroid; a good share of the points is set aside."""
    from underworld3.swarm import _FACET_REACH, _facet_search_structures

    mesh = make()
    fpts, normals = mesh._boundary_facet_geometry()
    centroids, extent, _, grid = _facet_search_structures(fpts, normals)
    rng = np.random.default_rng(3)
    lo, hi = fpts.reshape(-1, mesh.cdim).min(axis=0), fpts.reshape(-1, mesh.cdim).max(axis=0)
    pts = lo - 0.2 + (hi - lo + 0.4) * rng.random((40000, mesh.cdim))
    held = grid.holds_interior(pts)
    _, _, _, outside = mesh._nearest_boundary_facets(np.ascontiguousarray(pts[held]))
    assert not outside.any()
    d, _ = uw.kdtree.KDTree(np.ascontiguousarray(centroids)).query(
        np.ascontiguousarray(pts[held]), k=1, sqr_dists=False)
    assert np.all(np.asarray(d) > _FACET_REACH * extent)
    # the padded grid's volume is about 1.4^dim times the mesh's bounding box
    assert held.sum() > 0.05 * len(pts)


@pytest.mark.parametrize("uneven", [False, True], ids=["even edges", "uneven edges"])
def test_every_point_in_the_gap_between_a_facet_and_the_circle_is_a_candidate(uneven):
    """Points between each outer-wall edge of an annulus and the circle (r < R, but
    outside the mesh), all along the edge and up to its ends, where the nearest
    centroid can be the next edge's, are all passed to the facet restore. With
    uneven edges (alternate wall nodes slid along the circle, long and short edges
    in turn) the nearest centroid near a vertex is often the neighbour's, and the
    point is inside that edge's line: only the reach finds it."""
    R = 1.0
    mesh = uw.meshing.Annulus(radiusInner=0.55, radiusOuter=R, cellSize=1.0 / 16, qdegree=2)
    swarm = uw.swarm.Swarm(mesh)
    if uneven:
        X = np.array(mesh.X.coords, copy=True)
        r = np.linalg.norm(X, axis=1)
        wall = np.flatnonzero(np.abs(r - R) < 1.0e-9)
        th = np.arctan2(X[wall, 1], X[wall, 0])
        wall = wall[np.argsort(th)]
        th = np.sort(th)
        step = 2.0 * np.pi / wall.size
        th[::2] += 0.35 * step                 # alternate nodes, along the circle
        X[wall] = R * np.c_[np.cos(th), np.sin(th)]
        mesh._deform_mesh(X)
    fpts, _ = mesh._boundary_facet_geometry()
    outer = fpts[np.all(np.abs(np.linalg.norm(fpts, axis=2) - R) < 1.0e-6, axis=1)]
    t = np.r_[np.linspace(0.002, 0.998, 60), 1.0e-4, 1.0 - 1.0e-4]
    pts = []
    for a, b in outer:
        chord = a[None, :] + t[:, None] * (b - a)[None, :]
        rc = np.linalg.norm(chord, axis=1)
        for depth in (0.1, 0.5, 0.9):         # fraction of the way from edge to circle
            pts.append(chord * (1.0 + depth * (R / rc - 1.0))[:, None])
    pts = np.concatenate(pts)
    _, _, _, outside = mesh._nearest_boundary_facets(np.ascontiguousarray(pts))
    assert outside.mean() > 0.9                  # (a few round to the edge itself)
    near = swarm._facet_restore_candidates(pts, within_reach=True)
    assert near[outside].all()


# --- reference quantities: the facets are in model units, as the particles are ---


@pytest.fixture
def reference_quantities():
    """A model with reference quantities, so mesh.X.coords is in metres while the
    particles are in model units; the default model is restored afterwards."""
    uw.reset_default_model()
    uw.get_default_model().set_reference_quantities(
        shell_thickness=uw.quantity(2200, "km"),
        thermal_diffusivity=uw.quantity(1e-6, "m**2/s"),
        mantle_viscosity=uw.quantity(1e22, "Pa*s"),
        temperature_contrast=uw.quantity(2500, "K"))
    yield
    uw.reset_default_model()


@pytest.mark.parametrize("make", [
    pytest.param(lambda: uw.meshing.Annulus(radiusInner=0.55, radiusOuter=1.0,
                                            cellSize=1.0 / 16, qdegree=2), id="annulus"),
    pytest.param(lambda: uw.meshing.SphericalShell(radiusInner=0.55, radiusOuter=1.0,
                                                   cellSize=0.25, qdegree=2), id="shell"),
])
def test_a_closed_curved_mesh_with_reference_quantities_keeps_its_particles_still(
        reference_quantities, make):
    """At zero velocity no particle moves and none is lost (all were deleted when the
    facets were built in metres)."""
    mesh = make()
    swarm = uw.swarm.Swarm(mesh)
    swarm.populate(fill_param=2)
    X0 = np.array(swarm._particle_coordinates.data, copy=True)
    swarm.advection(sympy.Matrix([[0] * mesh.cdim]), uw.quantity(1.0, "Myr"))
    X1 = np.asarray(swarm._particle_coordinates.data)
    assert X1.shape == X0.shape
    assert np.max(np.abs(X1 - X0)) == 0.0


def test_the_facet_geometry_is_in_model_units(reference_quantities):
    mesh = uw.meshing.Annulus(radiusInner=0.55, radiusOuter=1.0, cellSize=1.0 / 16, qdegree=2)
    fpts, _ = mesh._boundary_facet_geometry()
    r = np.linalg.norm(fpts, axis=2)
    assert r.max() <= 1.0 + 1.0e-9 and r.min() >= 0.55 - 1.0e-2


def test_a_move_through_a_second_mesh_on_the_same_dm_lapses_the_exact_clamp():
    m = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                          cellSize=0.1)
    assert m._analytic_closure_is_exact
    m2 = uw.discretisation.Mesh(m.dm)
    X = np.array(m2.X.coords, dtype=float, copy=True)
    X[:, 0] -= 0.1 * X[:, 0] * np.sin(np.pi * X[:, 1])
    m2.deform(X)
    assert not m._analytic_closure_is_exact


def test_reading_the_facet_geometry_leaves_the_coordinates_and_the_cache_alone():
    """The facets are read from the coordinate vector without a writable view (which
    bumps its state when the view is released): the geometry is cached across calls
    and nothing keyed on the coordinates' state is invalidated by reading them.
    Reading through ``.array`` instead of ``.array_r`` fails both checks: the state
    moves, and the cache, keyed on that state, rebuilds."""
    mesh = uw.meshing.Annulus(radiusInner=0.55, radiusOuter=1.0, cellSize=1.0 / 8, qdegree=2)
    first = mesh._boundary_facet_geometry()[0]
    state = mesh.dm.getCoordinatesLocal().stateGet()
    second = mesh._boundary_facet_geometry()[0]
    assert second is first
    assert mesh.dm.getCoordinatesLocal().stateGet() == state


def test_releasing_a_writable_view_of_the_coordinates_keeps_the_flag_and_the_cache():
    """Releasing a writable view (``.array``) moves the coordinate vector's state
    with no value changed; parallel point location did it on every advection step.
    The exact clamp holds and the facet geometry is not rebuilt; a value written
    through the vector still lapses the clamp and rebuilds the geometry."""
    box = uw.meshing.UnstructuredSimplexBox(
        minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=1.0 / 8)
    assert box._analytic_closure_is_exact
    first = box._boundary_facet_geometry()[0]
    state = box.dm.getCoordinatesLocal().stateGet()
    np.asarray(box.dm.getCoordinatesLocal().array).sum()
    assert box.dm.getCoordinatesLocal().stateGet() != state
    assert box._analytic_closure_is_exact
    assert box._boundary_facet_geometry()[0] is first

    cvec = box.dm.getCoordinatesLocal()
    a = cvec.array
    a[0] += 1.0e-3
    del a
    assert not box._analytic_closure_is_exact
    assert box._boundary_facet_geometry()[0] is not first


@pytest.mark.parametrize("where", ["decision", "hold"])
def test_a_failure_deciding_the_clamp_or_entering_the_hold_leaves_migration_on(where):
    # Both happen after advection suspends the swarm's deferred migration; a
    # failure in either must not leave it suspended, or the swarm stops
    # migrating for good.
    mesh = uw.meshing.UnstructuredSimplexBox(
        minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=1.0 / 12)
    if where == "hold":
        # the hold is entered only when the clamp is not exact: deform the box
        X = np.asarray(mesh.X.coords, dtype=float).copy()
        X[:, 0] *= 1.0 - 0.1 * np.sin(np.pi * X[:, 1])
        mesh.deform(X)
    swarm = uw.swarm.Swarm(mesh)
    swarm.populate(fill_param=2)
    v = sympy.Matrix([[2.0 * (c - 0.5) for c in mesh.X]])
    dt = 0.5 * float(mesh.get_min_radius())
    swarm.advection(v, dt)
    n0 = swarm.dm.getSize()

    class Injected(RuntimeError):
        pass

    def fail(*args, **kwargs):
        raise Injected(where)

    name = ("_analytic_closure_is_exact_on_every_rank" if where == "decision"
            else "_facet_geometry_held")
    original = getattr(mesh, name)
    setattr(mesh, name, fail)
    with pytest.raises(Injected):
        swarm.advection(v, dt)
    setattr(mesh, name, original)

    assert swarm._deferred_migration_suspended is False
    assert swarm._exact_clamp_this_step is None
    swarm.advection(v, dt)
    assert swarm.dm.getSize() == n0
