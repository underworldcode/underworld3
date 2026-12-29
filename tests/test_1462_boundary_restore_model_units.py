"""The boundary restore works in model units when the model has reference quantities
(#1462).

Once a mesh is deformed, ``mesh.return_coords_to_bounds`` is the general facet
restore. It built its facets from ``mesh.data``, which is in metres when the model
has reference quantities, while the points it restores (particles, semi-Lagrangian
trace-back feet) are in model units: every point was sent to a wall about a million
times too far away.
"""
import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]


def _set_references():
    uw.get_default_model().set_reference_quantities(
        domain_depth=uw.quantity(2200, "km"),
        thermal_diffusivity=uw.quantity(1e-6, "m**2/s"),
        mantle_viscosity=uw.quantity(1e22, "Pa*s"),
        temperature_difference=uw.quantity(2500, "K"))


@pytest.fixture
def reference_quantities():
    """Reference quantities set, so mesh.data is in metres while particles and
    trace-back feet are in model units; the default model is restored afterwards."""
    uw.reset_default_model()
    _set_references()
    yield
    uw.reset_default_model()


def _dented_box(cell_size=0.1):
    """A unit box whose right wall is pushed in (model units): deformed, so its
    restore is the facet restore."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=cell_size, qdegree=2)
    X = np.array(mesh._coords, copy=True)
    X[:, 0] -= 0.1 * X[:, 0] * np.sin(np.pi * X[:, 1])
    mesh.deform(X)
    return mesh


def _squashed_annulus():
    """An annulus flattened by 5% in y (model units): deformed, facet restore."""
    mesh = uw.meshing.Annulus(radiusInner=0.55, radiusOuter=1.0, cellSize=0.1, qdegree=2)
    X = np.array(mesh._coords, copy=True)
    X[:, 1] *= 0.95
    mesh.deform(X)
    return mesh


def test_the_facet_geometry_is_in_model_units(reference_quantities):
    mesh = _squashed_annulus()
    fpts, _ = mesh._boundary_facet_geometry()
    r = np.linalg.norm(fpts, axis=2)
    assert r.max() <= 1.0 + 1.0e-9 and r.min() >= 0.5


def _advected_through_a_dented_wall(units):
    uw.reset_default_model()
    if units:
        _set_references()
    mesh = _dented_box()
    swarm = uw.swarm.Swarm(mesh)
    swarm.populate(fill_param=3)
    for _ in range(5):
        swarm.advection(sympy.Matrix([[1, 0]]), 0.04)        # model units
    P = np.array(swarm._particle_coordinates.data, copy=True)
    uw.reset_default_model()
    return P


def test_a_deformed_box_moves_its_particles_the_same_with_reference_quantities():
    """Particles pushed against a dented wall: the same particles survive, in the same
    places, with and without reference quantities (the facets in metres sent every
    particle the restore touched outside the mesh, and it was deleted)."""
    plain = _advected_through_a_dented_wall(units=False)
    scaled = _advected_through_a_dented_wall(units=True)
    assert scaled.shape == plain.shape
    assert np.allclose(scaled, plain, rtol=0.0, atol=1.0e-12)


def test_a_point_outside_a_deformed_annulus_comes_back_to_its_wall(reference_quantities):
    """The restore the trace-back calls: a point beyond the outer wall comes back to
    it, an interior point is unchanged."""
    mesh = _squashed_annulus()
    pts = np.array([[1.2, 0.0], [0.0, 0.8]])
    out = np.asarray(mesh.return_coords_to_bounds(pts.copy()))
    assert 0.9 < np.linalg.norm(out[0]) <= 1.0
    assert np.array_equal(out[1], pts[1])


def _one_slcn_step_on_a_deformed_annulus(units):
    """T (model units) after one AdvDiffusionSLCN step on a squashed annulus,
    rotating with an inward radial flow, so feet from the outer wall leave the mesh
    and are restored. The same model-unit problem with or without reference
    quantities."""
    uw.reset_default_model()
    if units:
        _set_references()
        sc = uw.get_default_model().get_fundamental_scales()
        Ls = sc["length"].to("m").magnitude
        ts = sc["time"].to("s").magnitude
        Ts = sc["temperature"].to("K").magnitude
    mesh = _squashed_annulus()
    T = uw.discretisation.MeshVariable("T", mesh, 1, degree=2,
                                       **({"units": "K"} if units else {}))
    x, y = mesh.X
    if units:
        Lq = uw.quantity(Ls, "m")
        x, y = x / Lq, y / Lq
    r = sympy.sqrt(x**2 + y**2)
    V = sympy.Matrix([[-2 * y - x / r, 2 * x - y / r]])
    if units:
        Vq = uw.quantity(Ls / ts, "m/s")
        V = sympy.Matrix([[Vq * c for c in V]])
    adv = uw.systems.AdvDiffusionSLCN(mesh, u_Field=T, V_fn=V, order=1)
    adv.constitutive_model = uw.constitutive_models.DiffusionModel
    adv.constitutive_model.Parameters.diffusivity = (
        uw.quantity(1e-6, "m**2/s") if units else 1.0)
    adv.add_dirichlet_bc(uw.quantity(Ts, "K") if units else 1.0, "Lower")
    adv.add_dirichlet_bc(uw.quantity(0, "K") if units else 0.0, "Upper")
    adv.tolerance = 1.0e-8
    Tc = np.asarray(getattr(T.coords, "magnitude", T.coords)) / (Ls if units else 1.0)
    s = np.clip((np.linalg.norm(Tc, axis=1) - 0.52) / 0.48, 0.0, 1.0)
    T0 = (1 - s) + 0.2 * np.sin(3 * np.arctan2(Tc[:, 1], Tc[:, 0])) * np.sin(np.pi * s)
    if units:
        from underworld3.utilities.unit_aware_array import UnitAwareArray
        T.array[:, 0, 0] = UnitAwareArray(T0 * Ts, units="kelvin")
    else:
        T.array[:, 0, 0] = T0
    adv.solve(timestep=uw.quantity(0.01 * ts, "s") if units else 0.01, zero_init_guess=False)
    Ta = T.array[:, 0, 0]
    out = np.asarray(getattr(Ta, "magnitude", Ta)) / (Ts if units else 1.0)
    uw.reset_default_model()
    return out


def test_a_semi_lagrangian_step_on_a_deformed_annulus_is_the_same_with_reference_quantities():
    """Facets in metres moved the restored feet a million times too far: one step
    differed from the no-units answer by 0.55 in a temperature of order 1. The bound
    sits well above the 3e-4 by which the two runs differ on an undeformed annulus
    too, where this restore is not used: that difference is not the restore's."""
    plain = _one_slcn_step_on_a_deformed_annulus(units=False)
    scaled = _one_slcn_step_on_a_deformed_annulus(units=True)
    assert np.max(np.abs(scaled - plain)) < 5.0e-3
