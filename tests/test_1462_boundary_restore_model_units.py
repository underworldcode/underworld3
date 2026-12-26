"""The boundary restore works in model units when the model has reference quantities
(#1462).

The general facet restore (``mesh.return_coords_to_bounds`` on every deformed mesh,
and on every mesh with no analytic closure, a SphericalShell for one) built its
facets from ``mesh.data``, which is in metres when the model has reference
quantities, while the points it restores (particles, semi-Lagrangian trace-back
feet) are in model units. Measured on development: one advection step lost all 48200
particles of an undeformed SphericalShell and 5533 of 6140 of a deformed box.
"""
import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]


@pytest.fixture
def reference_quantities():
    """Reference quantities set, so mesh.data and mesh.X.coords are in metres while
    particles are in model units; the default model is restored afterwards."""
    uw.reset_default_model()
    uw.get_default_model().set_reference_quantities(
        shell_thickness=uw.quantity(2200, "km"),
        thermal_diffusivity=uw.quantity(1e-6, "m**2/s"),
        mantle_viscosity=uw.quantity(1e22, "Pa*s"),
        temperature_contrast=uw.quantity(2500, "K"))
    yield
    uw.reset_default_model()


def _shell():
    return uw.meshing.SphericalShell(radiusInner=0.55, radiusOuter=1.0, cellSize=0.25,
                                     qdegree=2)


def _radial(mesh, sign):
    x = mesh.X
    r = sympy.sqrt(sum(xi**2 for xi in x))
    return sympy.Matrix([[sign * xi / r for xi in x]])


def test_the_facet_geometry_is_in_model_units(reference_quantities):
    mesh = _shell()
    fpts, _ = mesh._boundary_facet_geometry()
    r = np.linalg.norm(fpts, axis=2)
    assert r.max() <= 1.0 + 1.0e-9 and r.min() >= 0.5
    # the restore's inset is in the same units
    assert float(mesh.get_min_radius()) < 1.0


@pytest.mark.parametrize("sign", [1, -1], ids=["outward", "inward"])
def test_a_spherical_shell_with_reference_quantities_keeps_its_particles(
        reference_quantities, sign):
    mesh = _shell()
    swarm = uw.swarm.Swarm(mesh)
    swarm.populate(fill_param=2)
    n0 = swarm.local_size
    for _ in range(3):
        swarm.advection(_radial(mesh, sign), 0.05)          # model units
    assert swarm.local_size == n0
    # every particle is inside the mesh (its flat inner faces lie inside r = 0.55):
    # the restore leaves them all where they are
    P = np.array(swarm._particle_coordinates.data, copy=True)
    assert np.array_equal(np.asarray(mesh.return_coords_to_bounds(P.copy())), P)
    assert np.linalg.norm(P, axis=1).max() <= 1.0 + 1.0e-9


def test_a_deformed_box_with_reference_quantities_keeps_its_particles(reference_quantities):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.1, qdegree=2)
    swarm = uw.swarm.Swarm(mesh)
    swarm.populate(fill_param=3)
    X = np.array(mesh._coords, copy=True)                    # model units
    X[:, 0] -= 0.1 * X[:, 0] * np.sin(np.pi * X[:, 1])       # dent the right wall
    mesh.deform(uw.utilities.unit_aware_array.UnitAwareArray(X, units="dimensionless"))
    n0 = swarm.local_size
    for _ in range(5):
        swarm.advection(sympy.Matrix([[1, 0]]), 0.04)
    assert swarm.local_size == n0


def test_a_trace_back_foot_is_restored_onto_the_shell(reference_quantities):
    """The semi-Lagrangian trace-back calls mesh.return_coords_to_bounds on its feet:
    a foot beyond the outer wall comes back to it, and an interior one is unchanged."""
    mesh = _shell()
    feet = np.array([[1.2, 0.0, 0.0], [0.0, 0.8, 0.0]])
    out = np.asarray(mesh.return_coords_to_bounds(feet.copy()))
    assert 0.9 < np.linalg.norm(out[0]) <= 1.0
    assert np.array_equal(out[1], feet[1])


def _one_slcn_step_on_a_shell(units):
    """T (model units) after one AdvDiffusionSLCN step on a SphericalShell, rotating
    about z with an inward radial flow, so feet from the outer wall leave the mesh and
    are restored. The same model-unit problem with or without reference quantities."""
    uw.reset_default_model()
    model = uw.get_default_model()
    if units:
        model.set_reference_quantities(
            shell_thickness=uw.quantity(2200, "km"),
            thermal_diffusivity=uw.quantity(1e-6, "m**2/s"),
            mantle_viscosity=uw.quantity(1e22, "Pa*s"),
            temperature_contrast=uw.quantity(2500, "K"))
        sc = model.get_fundamental_scales()
        Ls = sc["length"].to("m").magnitude
        ts = sc["time"].to("s").magnitude
        Ts = sc["temperature"].to("K").magnitude
    mesh = uw.meshing.SphericalShell(radiusInner=0.55, radiusOuter=1.0, cellSize=0.3,
                                     qdegree=3)
    T = uw.discretisation.MeshVariable("T", mesh, 1, degree=2,
                                       **({"units": "K"} if units else {}))
    x, y, z = mesh.X
    if units:
        Lq = uw.quantity(Ls, "m")
        Vq = uw.quantity(Ls / ts, "m/s")
        x, y, z = x / Lq, y / Lq, z / Lq
    r = sympy.sqrt(x**2 + y**2 + z**2)
    V = sympy.Matrix([[-2 * y - x / r, 2 * x - y / r, -z / r]])
    if units:
        V = sympy.Matrix([[Vq * c for c in V]])
    adv = uw.systems.AdvDiffusionSLCN(mesh, u_Field=T, V_fn=V, order=1)
    adv.constitutive_model = uw.constitutive_models.DiffusionModel
    adv.constitutive_model.Parameters.diffusivity = (
        uw.quantity(1e-6, "m**2/s") if units else 1.0)
    adv.add_dirichlet_bc(uw.quantity(Ts, "K") if units else 1.0, "Lower")
    adv.add_dirichlet_bc(uw.quantity(0, "K") if units else 0.0, "Upper")
    adv.tolerance = 1.0e-8
    Tc = T.coords
    X = np.asarray(getattr(Tc, "magnitude", Tc)) / (Ls if units else 1.0)
    s = (np.linalg.norm(X, axis=1) - 0.55) / 0.45
    T0 = (1 - s) + 0.2 * np.sin(3 * np.arctan2(X[:, 1], X[:, 0])) * np.sin(np.pi * s)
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


def test_a_semi_lagrangian_step_on_a_shell_is_the_same_with_reference_quantities():
    """The trace-back's restore in metres moved feet a million times too far: one
    step differed from the no-units answer by up to 0.58 in a temperature of order 1
    at this cell size (0.61 at 0.2). Now the two agree to round-off."""
    plain = _one_slcn_step_on_a_shell(units=False)
    scaled = _one_slcn_step_on_a_shell(units=True)
    assert np.max(np.abs(scaled - plain)) < 1.0e-10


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
