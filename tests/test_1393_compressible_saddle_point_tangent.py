r"""A constraint that depends on the pressure has its pressure tangent.

The saddle-point solver's constraint row, ``constraints``, is settable. A
compressible one,

.. math:: \nabla\cdot\mathbf u + p/K = 0,

depends on the pressure, and the Newton tangent of that row has a
pressure-pressure block, :math:`\partial h_0/\partial p = 1/K`. Without that block
Newton's step is wrong in the pressure and the iteration degrades to a fixed
point: measured on the problem below before the block was assembled
(2026-12-10), more than 40 iterations, contracting by about 0.9 per iteration
after the first few, to reach the answer a linear problem should reach in one.

The problem is Lamé's thick-walled cylinder in plane strain, under internal
pressure, on a quarter annulus, posed as a Stokes problem: viscosity
:math:`\mu`, and the constraint :math:`\nabla\cdot\mathbf u + p/\lambda = 0` (the
viscous flux :math:`2\mu\boldsymbol\varepsilon` is not deviatoric, so the pressure
that makes it Hooke's law is :math:`-\lambda\operatorname{tr}\boldsymbol\varepsilon`).
The closed form is the baseline: relative :math:`L^2` error 2.832e-4 at
:math:`h = 0.1`, P2–P1, as measured with the slow iteration converged.

An incompressible constraint does not depend on the pressure: its tangent and
preconditioner are unchanged, which the existing Stokes suites hold.
"""

import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = pytest.mark.level_2

MU, LAM = 1.0, 1.0
A_IN, B_OUT, P_IN = 0.5, 1.0, 1.0


@pytest.mark.tier_b
def test_a_linear_compressible_saddle_point_solve_takes_one_newton_step():
    mesh = uw.meshing.QuarterAnnulus(radiusOuter=B_OUT, radiusInner=A_IN, angle=45,
                                     cellSize=0.1, qdegree=4)
    x, y = mesh.X
    r = sympy.sqrt(x**2 + y**2)
    A = P_IN * A_IN**2 / (B_OUT**2 - A_IN**2)
    B = P_IN * A_IN**2 * B_OUT**2 / (B_OUT**2 - A_IN**2)
    u_r = A / (2 * (LAM + MU)) * r + B / (2 * MU) / r
    exact = sympy.Matrix([[u_r * x / r, u_r * y / r]])

    stokes = uw.systems.Stokes(mesh, degree=2)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.constitutive_model.Parameters.shear_viscosity_0 = MU
    stokes.constraints = sympy.Matrix([stokes.div_u + stokes.p.sym[0] / LAM])
    # minus the traction of the pressure in the bore (outward normal -r_hat)
    stokes.add_natural_bc(-P_IN * sympy.Matrix([[x / r, y / r]]), "Lower")
    for name in ("Upper", "Left", "Right"):
        stokes.add_essential_bc(exact, name)
    stokes.tolerance = 1.0e-8
    stokes.solve()

    assert stokes.snes.getConvergedReason() > 0
    # one Newton step on a linear problem; a second only if the inner solve
    # stopped short of the outer tolerance
    assert stokes.snes.getIterationNumber() <= 2

    err = stokes.u.sym - exact
    rel = np.sqrt(uw.maths.Integral(mesh, err.dot(err)).evaluate()
                  / uw.maths.Integral(mesh, exact.dot(exact)).evaluate())
    assert rel < 1.25 * 2.832e-4
