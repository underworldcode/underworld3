"""Mixed-degree FE layout and cross-field Jacobian regression."""

import numpy as np
import pytest
import sympy

import underworld3 as uw


pytestmark = pytest.mark.level_1


@pytest.mark.tier_a
def test_mixed_field_layout_field_bcs_and_cross_jacobian():
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(3, 3), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), qdegree=4
    )
    velocity = uw.discretisation.MeshVariable("mixed_velocity", mesh, 2, degree=2)
    total_pressure = uw.discretisation.MeshVariable(
        "mixed_total_pressure", mesh, 1, degree=1, continuous=True
    )
    fluid_pressure = uw.discretisation.MeshVariable(
        "mixed_fluid_pressure", mesh, 1, degree=1, continuous=True
    )

    residuals = (
        (
            sympy.Matrix([velocity.sym[0, 0], velocity.sym[0, 1]]),
            sympy.zeros(2, 2),
        ),
        (
            sympy.Matrix([total_pressure.sym[0] + 2 * fluid_pressure.sym[0] - 5]),
            sympy.zeros(1, 2),
        ),
        (
            sympy.Matrix([3 * total_pressure.sym[0] + fluid_pressure.sym[0] - 5]),
            sympy.zeros(1, 2),
        ),
    )
    solver = uw.systems.SNES_MixedField(
        mesh,
        fields=(velocity, total_pressure, fluid_pressure),
        residuals=residuals,
        field_names=("velocity", "total_pressure", "fluid_pressure"),
    )
    solver.add_dirichlet_bc((0.0, 0.0), "Bottom", field_id=0)
    solver.add_dirichlet_bc(1.0, "Left", field_id=1)
    solver.add_dirichlet_bc(2.0, "Right", field_id=2)
    solver.tolerance = 1.0e-10
    solver.petsc_options["snes_rtol"] = 1.0e-10
    solver.petsc_options["snes_atol"] = 1.0e-10
    solver.petsc_options["snes_max_it"] = 5
    solver.petsc_options["ksp_type"] = "preonly"
    solver.petsc_options["pc_type"] = "lu"
    solver.petsc_options["pc_factor_mat_solver_type"] = "mumps"

    assert [bc.f_id for bc in solver.essential_bcs] == [0, 1, 2]
    solver.solve(zero_init_guess=True)

    assert solver.dm.getNumFields() == 3
    degrees = [
        solver.dm.getField(index)[0].getBasisSpace().getDegree()[0]
        for index in range(3)
    ]
    assert degrees == [2, 1, 1]
    assert solver.snes.getConvergedReason() > 0
    assert solver.snes.getIterationNumber() <= 2
    np.testing.assert_allclose(velocity.array[:, 0, :], 0.0, rtol=0.0, atol=1.0e-9)
    np.testing.assert_allclose(total_pressure.array[:, 0, 0], 1.0, rtol=0.0, atol=1.0e-9)
    np.testing.assert_allclose(fluid_pressure.array[:, 0, 0], 2.0, rtol=0.0, atol=1.0e-9)
