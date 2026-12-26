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
