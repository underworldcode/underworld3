r"""Nitsche conditions read the viscoelastic stress the volume reads (#1391).

``add_nitsche_bc`` built its boundary traction and penalty from the constitutive
model's flux and ``K`` at the moment it was called. A viscoelastic model is not
elastic until its step ``dt_elastic`` is set, which a solve does later, so the
boundary took the viscous :math:`2\eta\dot\varepsilon`: the wrong stiffness and
no stress history, while the volume used
:math:`2\eta_{\mathrm{eff}}(\dot\varepsilon - \ldots)`. Both Nitsche variants
did this: the Stokes saddle point and the vector solver (``SNES_Vector``, used by
the thin sheet).

Stokes: the baseline is rotated free slip on the same box, exact for
``v . n = 0``. A viscous model there is 4.4e-4 from it (Nitsche's own
discretisation error at 8 x 8, Q2/P1). One step from rest (dt 1): development
0.80 (BDF-1) and 0.29 (ETD-1); fixed 4.4e-4 and 3.1e-4; bound 2e-3. Three steps
(dt 0.5), so that a stress history is carried: development 0.35 (BDF-2) and 0.55
(ETD-2); fixed 2.1e-3 and 3.8e-4; bound 5e-3. The fixed three-step error is
discretisation: BDF-2 falls to 2.4e-4 at 16 x 16 and 2.9e-5 at 32 x 32.

Both variants: the answer must not depend on whether the step was set before or
after the condition was added. On development the two orders differed by 0.80
and 0.29 (Stokes, BDF-1 and ETD-1) and 7.7e-2 and 3.1e-2 (thin sheet). After the
fix both orders build the same kernels, so the bound is round-off, 1e-10.
"""
import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b]

AGAINST_ROTATED = 2.0e-3
AGAINST_ROTATED_WITH_HISTORY = 5.0e-3
ORDER_INDEPENDENT = 1.0e-10


@pytest.fixture(autouse=True)
def _reset():
    uw.reset_default_model()
    yield
    uw.reset_default_model()


def _box():
    return uw.meshing.StructuredQuadBox(elementRes=(8, 8), minCoords=(0.0, 0.0),
                                        maxCoords=(1.0, 1.0))


def _force(mesh):
    x, y = mesh.X
    return sympy.Matrix([sympy.sin(sympy.pi * y), sympy.cos(sympy.pi * x) * (1 + x)])


def _maxwell(unknowns, integrator, step_first, order=1):
    cm = uw.constitutive_models.ViscoElasticPlasticFlowModel(
        unknowns, order=order, integrator=integrator, objective_rate="none")
    cm.Parameters.shear_viscosity_0 = 1.0
    cm.Parameters.shear_modulus = 1.0
    if step_first:
        cm.Parameters.dt_elastic = 1.0
    return cm


def _stokes(integrator, boundary, step_first=False, order=1, steps=1, dt=1.0):
    mesh = _box()
    v = uw.discretisation.MeshVariable("v", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable("p", mesh, 1, degree=1)
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    stokes.constitutive_model = _maxwell(stokes.Unknowns, integrator, step_first, order)
    stokes.bodyforce = _force(mesh)
    for wall in ("Left", "Right", "Top", "Bottom"):
        if boundary == "nitsche":
            stokes.add_nitsche_bc(0.0, wall)
        else:
            stokes.add_rotated_freeslip_bc(0, wall)
    stokes.petsc_use_pressure_nullspace = True
    stokes.tolerance = 1.0e-10
    for _ in range(steps):
        stokes.solve(timestep=dt, zero_init_guess=True)
        assert stokes.snes.getConvergedReason() > 0
    return np.asarray(v.array).ravel().copy()


def _sheet(integrator, step_first):
    mesh = _box()
    sheet = uw.systems.ThinSheet(mesh)
    sheet.constitutive_model = _maxwell(sheet.Unknowns, integrator, step_first)
    sheet.bodyforce = _force(mesh)
    sheet.add_essential_bc([0, None], "Left")
    sheet.add_essential_bc([0, None], "Right")
    sheet.add_nitsche_bc(0.0, "Top")
    sheet.add_nitsche_bc(0.0, "Bottom")
    sheet.tolerance = 1.0e-10
    sheet.solve(timestep=1.0, zero_init_guess=True)
    assert sheet.snes.getConvergedReason() > 0
    return np.asarray(sheet.u.array).ravel().copy()


def _rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


@pytest.mark.parametrize("integrator", ["bdf", "etd"])
def test_nitsche_free_slip_with_a_viscoelastic_model_matches_rotated(integrator):
    exact = _stokes(integrator, "rotated")
    uw.reset_default_model()
    nitsche = _stokes(integrator, "nitsche")
    err = _rel(nitsche, exact)
    assert err < AGAINST_ROTATED, (integrator, err)


@pytest.mark.parametrize("integrator", ["bdf", "etd"])
def test_nitsche_free_slip_carries_the_stress_history(integrator):
    exact = _stokes(integrator, "rotated", order=2, steps=3, dt=0.5)
    uw.reset_default_model()
    nitsche = _stokes(integrator, "nitsche", order=2, steps=3, dt=0.5)
    err = _rel(nitsche, exact)
    assert err < AGAINST_ROTATED_WITH_HISTORY, (integrator, err)


@pytest.mark.parametrize("integrator", ["bdf", "etd"])
def test_stokes_nitsche_does_not_depend_on_when_the_step_is_set(integrator):
    late = _stokes(integrator, "nitsche", step_first=False)
    uw.reset_default_model()
    early = _stokes(integrator, "nitsche", step_first=True)
    err = _rel(late, early)
    assert err < ORDER_INDEPENDENT, (integrator, err)


@pytest.mark.parametrize("integrator", ["bdf", "etd"])
def test_vector_nitsche_does_not_depend_on_when_the_step_is_set(integrator):
    late = _sheet(integrator, step_first=False)
    uw.reset_default_model()
    early = _sheet(integrator, step_first=True)
    err = _rel(late, early)
    assert err < ORDER_INDEPENDENT, (integrator, err)
