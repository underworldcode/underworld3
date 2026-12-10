r"""Nitsche free slip with a viscoelastic model gives the free-slip answer (#1391).

``add_nitsche_bc`` built its boundary traction from the constitutive model's flux
at the moment it was called. A viscoelastic model is not elastic until its step
``dt_elastic`` is set, which a solve does later, so the traction it took was the
viscous :math:`2\eta\dot\varepsilon`: the wrong stiffness and no stress history,
while the volume used :math:`2\eta_{\mathrm{eff}}(\dot\varepsilon - \ldots)`. The
answer after one step was 0.80 (BDF-1) and 0.29 (ETD-1) off in relative L2.

The baseline is rotated free slip on the same box, exact for ``v . n = 0``. A
viscous model there is 4.4e-4 from it (Nitsche's own discretisation error at
8 x 8, Q2/P1); so is a viscoelastic one whose step was set before the condition
was added, which is the order the fix must not depend on. The bound is 2e-3.
Each case is a fresh model in its own process state: the step is set only by the
solve.
"""
import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b]

BOUND = 2.0e-3


@pytest.fixture(autouse=True)
def _reset():
    uw.reset_default_model()
    yield
    uw.reset_default_model()


def _one_step(integrator, boundary):
    mesh = uw.meshing.StructuredQuadBox(elementRes=(8, 8), minCoords=(0.0, 0.0),
                                        maxCoords=(1.0, 1.0))
    x, y = mesh.X
    v = uw.discretisation.MeshVariable("v", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable("p", mesh, 1, degree=1)
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    cm = uw.constitutive_models.ViscoElasticPlasticFlowModel(
        stokes.Unknowns, order=1, integrator=integrator, objective_rate="none")
    stokes.constitutive_model = cm
    cm.Parameters.shear_viscosity_0 = 1.0
    cm.Parameters.shear_modulus = 1.0
    stokes.bodyforce = sympy.Matrix([sympy.sin(sympy.pi * y),
                                     sympy.cos(sympy.pi * x) * (1 + x)])
    for wall in ("Left", "Right", "Top", "Bottom"):
        if boundary == "nitsche":
            stokes.add_nitsche_bc(0.0, wall)
        else:
            stokes.add_rotated_freeslip_bc(0, wall)
    stokes.petsc_use_pressure_nullspace = True
    stokes.tolerance = 1.0e-10
    stokes.solve(timestep=1.0, zero_init_guess=True)
    assert stokes.snes.getConvergedReason() > 0
    return np.asarray(v.array).ravel().copy()


@pytest.mark.parametrize("integrator", ["bdf", "etd"])
def test_nitsche_free_slip_with_a_viscoelastic_model_matches_rotated(integrator):
    exact = _one_step(integrator, "rotated")
    uw.reset_default_model()
    nitsche = _one_step(integrator, "nitsche")
    err = np.linalg.norm(nitsche - exact) / np.linalg.norm(exact)
    assert err < BOUND, (integrator, err)
