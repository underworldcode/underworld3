"""Particles leave a swarm through the walls labelled as outflow (#1446).

Every wall used to be closed to a swarm: a particle crossing it was put back on or
just inside it, so a model kept the material that had left. In the issue's box, a
uniform flow (0, -1) carried 658 of 2420 particles across y = 0, and all 2420
remained, 658 of them sitting on the wall.

``swarm.outflow_boundaries`` names the walls that are open. A particle outside the
mesh whose nearest boundary facet carries one of those labels is removed at the end of
the step, once, by the rank holding it, and counted per label in
``swarm.left_through``. Every other wall is closed as before, and with no label set
nothing changes.
"""
import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]


def _total(swarm):
    return uw.mpi.comm.allreduce(swarm.local_size)


def _box(deform=None):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.1, qdegree=3)
    if deform is not None:
        mesh.deform(deform(np.asarray(mesh.X.coords, dtype=float).copy()))
    swarm = uw.swarm.Swarm(mesh)
    swarm.populate(fill_param=3)
    return mesh, swarm


def _downward(swarm, distance=0.25, steps=5):
    for _ in range(steps):
        swarm.advection(sympy.Matrix([[0, -1]]), distance / steps)


def _below(swarm, y):
    yy = np.asarray(swarm._particle_coordinates.data)[:, 1]
    return uw.mpi.comm.allreduce(int((yy < y).sum()))


def test_the_issues_box_loses_the_particles_that_cross_its_open_floor():
    mesh, swarm = _box()
    n0 = _total(swarm)
    leaving = _below(swarm, 0.25)
    swarm.outflow_boundaries = ["Bottom"]
    _downward(swarm)
    assert _total(swarm) == n0 - leaving
    assert swarm.left_through == {"Bottom": leaving}
    assert _below(swarm, 1.0e-12) == 0


def test_a_boundary_can_be_named_by_its_enum_member():
    mesh, swarm = _box()
    leaving = _below(swarm, 0.25)
    swarm.outflow_boundaries = [mesh.boundaries.Bottom]
    _downward(swarm)
    assert swarm.left_through == {"Bottom": leaving}


def test_the_count_is_cumulative_and_per_step():
    mesh, swarm = _box()
    swarm.outflow_boundaries = ["Bottom"]
    leaving_first = _below(swarm, 0.1)
    swarm.advection(sympy.Matrix([[0, -1]]), 0.1)
    assert swarm.left_through_last_step == {"Bottom": leaving_first}
    leaving_second = _below(swarm, 0.1)
    swarm.advection(sympy.Matrix([[0, -1]]), 0.1)
    assert swarm.left_through_last_step == {"Bottom": leaving_second}
    assert swarm.left_through == {"Bottom": leaving_first + leaving_second}


def test_a_closed_wall_is_unchanged_bit_for_bit():
    """The flow leaves through the floor, which is not labelled: the particles are the
    ones they were with no label at all."""
    _, plain = _box()
    _, labelled = _box()
    labelled.outflow_boundaries = ["Top"]
    _downward(plain)
    _downward(labelled)
    assert np.array_equal(np.asarray(plain._particle_coordinates.data),
                          np.asarray(labelled._particle_coordinates.data))
    assert labelled.left_through == {"Top": 0}


def test_no_label_leaves_the_swarm_as_it_was():
    _, swarm = _box()
    n0 = _total(swarm)
    swarm.outflow_boundaries = []
    _downward(swarm)
    assert _total(swarm) == n0
    assert swarm.left_through == {}


def test_the_open_wall_follows_a_deformed_mesh():
    """The floor moved down to y = -0.1: only particles that cross the new floor
    leave, and the deformed mesh's restore (the facet restore) keeps the label."""
    def lower_the_floor(X):
        X[:, 1] = -0.1 + 1.1 * X[:, 1]
        return X
    mesh, swarm = _box(lower_the_floor)
    n0 = _total(swarm)
    leaving = _below(swarm, 0.25 - 0.1)
    swarm.outflow_boundaries = ["Bottom"]
    _downward(swarm)
    assert _total(swarm) == n0 - leaving
    assert swarm.left_through == {"Bottom": leaving}


def test_an_annulus_loses_what_crosses_its_open_outer_wall():
    """A unit radial flow for a distance 0.1: every particle that started within 0.1
    of the outer wall leaves, give or take those that end in the thin gap between an
    edge of the mesh and the circle."""
    Ro = 1.0
    mesh = uw.meshing.Annulus(radiusInner=0.55, radiusOuter=Ro, cellSize=1.0 / 16, qdegree=2)
    swarm = uw.swarm.Swarm(mesh)
    swarm.populate(fill_param=3)
    n0 = _total(swarm)
    r0 = np.hypot(*np.asarray(swarm._particle_coordinates.data).T)
    beyond = uw.mpi.comm.allreduce(int((r0 > Ro - 0.1).sum()))
    sagitta = Ro * (1.0 - np.cos(np.pi / 102))       # outer wall: 102 edges
    near = uw.mpi.comm.allreduce(int((np.abs(r0 + 0.1 - Ro) < 2 * sagitta).sum()))
    swarm.outflow_boundaries = ["Upper"]
    x, y = mesh.X
    r = sympy.sqrt(x**2 + y**2)
    for _ in range(5):
        swarm.advection(sympy.Matrix([[x / r, y / r]]), 0.02)
    left = swarm.left_through["Upper"]
    assert abs(left - beyond) <= near
    assert _total(swarm) == n0 - left


def test_an_unknown_boundary_is_refused_with_the_valid_names():
    mesh, swarm = _box()
    with pytest.raises(ValueError, match="Bottom"):
        swarm.outflow_boundaries = ["Floor"]


def test_restore_points_to_domain_func_is_deprecated():
    _, swarm = _box()
    with pytest.warns(DeprecationWarning, match="restore_points_to_domain_func"):
        swarm.advection(sympy.Matrix([[0, -1]]), 0.01,
                        restore_points_to_domain_func=lambda c: c)


def test_the_issues_box_with_reference_quantities_loses_exactly_its_leavers():
    """The open floor in model units, as the particles are. The box is off the origin,
    so a wall in metres (the facets were built from mesh.X.coords) is nowhere near it."""
    uw.reset_default_model()
    uw.get_default_model().set_reference_quantities(
        shell_thickness=uw.quantity(2200, "km"),
        thermal_diffusivity=uw.quantity(1e-6, "m**2/s"),
        mantle_viscosity=uw.quantity(1e22, "Pa*s"),
        temperature_contrast=uw.quantity(2500, "K"))
    try:
        mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.5, 0.5), maxCoords=(1.5, 1.5),
                                                 cellSize=0.1, qdegree=3)
        swarm = uw.swarm.Swarm(mesh)
        swarm.populate(fill_param=3)
        n0 = swarm.local_size
        y0 = np.array(swarm._particle_coordinates.data)[:, 1]
        leaving = int((y0 < 0.75).sum())
        swarm.outflow_boundaries = ["Bottom"]
        for _ in range(5):
            swarm.advection(sympy.Matrix([[0, -1]]), 0.05)     # model units
        assert swarm.local_size == n0 - leaving
        assert swarm.left_through == {"Bottom": leaving}
    finally:
        uw.reset_default_model()


def test_a_quad_mesh_is_refused_when_the_walls_are_set():
    mesh = uw.meshing.StructuredQuadBox(elementRes=(8, 8), minCoords=(0.0, 0.0),
                                        maxCoords=(1.0, 1.0), qdegree=2)
    swarm = uw.swarm.Swarm(mesh)
    swarm.populate(fill_param=2)
    with pytest.raises(NotImplementedError, match="simplicial"):
        swarm.outflow_boundaries = ["Bottom"]
    assert swarm.outflow_boundaries == []


def test_a_failure_inside_the_step_releases_the_deferred_migration(monkeypatch):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.2, qdegree=2)
    swarm = uw.swarm.Swarm(mesh)
    swarm.populate(fill_param=2)

    def fail(*args, **kwargs):
        raise RuntimeError("inside the step")

    monkeypatch.setattr(type(swarm), "_land", fail)
    with pytest.raises(RuntimeError, match="inside the step"):
        swarm.advection(sympy.Matrix([[0, -1]]), 0.01)
    assert not swarm._deferred_migration_suspended
