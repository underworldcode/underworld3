"""The Dirichlet-datum part of an adjoint sensitivity, on every rank count.

``_essential_datum_owner`` asked PETSc for each boundary's points with
``getStratumIS``. On a rank holding no point of that boundary, PETSc hard-aborts
for a value missing from the rank's own value set, and otherwise returns an IS
wrapping a NULL handle, not ``None``, whose first use segfaults. Every datum
sensitivity died at np 2, with or without units.

A datum that reads a mesh variable then hung: its derivative was evaluated once
per owned node, each evaluation collective, and ranks own different numbers of
nodes. It is now evaluated once per condition and component, on every rank.

The baseline is a central difference of the forward solve, which uses no
adjoint machinery.

    mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_0035_adjoint_datum_sensitivity_parallel.py
"""
import pytest
import sympy

import underworld3 as uw

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_2, pytest.mark.tier_b,
              pytest.mark.timeout(600)]


@pytest.mark.parametrize("datum", ["coordinates", "field"])
@pytest.mark.parametrize("references", [False, True], ids=["no units", "units"])
def test_a_lid_datum_gradient_matches_central_differences(references, datum):
    if references:
        uw.get_default_model().set_reference_quantities(
            length=uw.quantity(30, "km"), viscosity=uw.quantity(1e21, "Pa*s"),
            time=uw.quantity(1, "Myr"))
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=1 / 8)
    x, y = mesh.X
    alpha = uw.expression(r"\alpha", 2.0, "lid speed")
    stokes = uw.systems.Stokes(mesh)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    # One viscosity in model units: explicit in a units model, where a bare number
    # for a dimensional parameter is refused (ruling, 2026-11-13).
    stokes.constitutive_model.Parameters.shear_viscosity_0 = (
        uw.quantity(1e21, "Pa*s") if references else 1.0)
    # One model length: a coordinate inside a function is divided by a length
    # in a units model (ruling, 2026-11-19); the argument keeps its value.
    L = uw.expression("L", uw.quantity(30, "km"), "one model length") if references else 1
    stokes.bodyforce = sympy.Matrix([0, -sympy.sin(sympy.pi * x / L)])
    # The lid speed is a velocity: one model velocity times a profile in one
    # model length (1 and 1 without reference quantities), so every value is
    # unchanged and the datum has the velocity field's dimension.
    if references:
        one = lambda units: uw.dimensionalise(
            1.0, target_dimensionality=dict((1.0 * uw.units(units)).dimensionality))
        V = uw.expression(r"V_{lid}", one("m/s"), "one model velocity")
        L_lid = uw.expression(r"L_{lid}", one("m"), "one model length")
    else:
        V, L_lid = 1, 1
    lid = alpha * V * (x / L_lid) * (1 - x / L_lid)
    if datum == "field":
        g = uw.discretisation.MeshVariable("g_lid", mesh, 1, degree=1)
        g.data[:, 0] = 1.0 + 0.3 * g.coords_nd[:, 0]
        lid = lid * g.sym[0]
    stokes.add_dirichlet_bc((lid, 0.0), "Top")
    for wall in ("Bottom", "Left", "Right"):
        stokes.add_dirichlet_bc((0.0, 0.0), wall)
    stokes.tolerance = 1.0e-11
    stokes.solve()
    u = stokes.Unknowns.u
    misfit = u.sym[1] * sympy.sin(sympy.pi * x / L) + u.sym[0] * y / L   # both terms a velocity

    adjoint = stokes.gradient(misfit, parameters=[alpha])["parameters"][alpha]

    h = 1e-4 * 2.0
    values = []
    for a in (2.0 + h, 2.0 - h):
        alpha.sym = a
        stokes.solve(zero_init_guess=True)
        values.append(float(stokes.gradient(misfit, parameters=[])["J"]))
    alpha.sym = 2.0
    assert adjoint == pytest.approx((values[0] - values[1]) / (2 * h), rel=1e-6)
