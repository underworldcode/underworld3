r"""A constraint that depends on the pressure has its pressure tangent.

The saddle-point solver's constraint row, ``constraints``, is settable. A
compressible one,

.. math:: \nabla\cdot\mathbf u + p/\kappa = 0,

depends on the pressure, and the Newton tangent of that row has a
pressure-pressure block, :math:`\partial h_0/\partial p = 1/\kappa`. Without that
block Newton's step was wrong in the pressure and the iteration a fixed point:
on the cylinder below, 84 Newton iterations with the cap raised, and
``DIVERGED_MAX_IT`` at the default cap of 50 (measured 2026-12-10), for a linear
problem that one step solves. The pressure preconditioner gains
:math:`|\partial h_0/\partial p|`, the Schur complement's compressible part; a row
written with the opposite sign must not cancel the :math:`1/\mu` term. A
constraint that reads the pressure gradient gets that part of its tangent too.

The cylinder is Lamé's, in plane strain, under internal pressure, on a quarter
annulus, posed as a Stokes problem: viscosity :math:`\mu`, constraint
:math:`\nabla\cdot\mathbf u + p/\lambda = 0` (the viscous flux
:math:`2\mu\boldsymbol\varepsilon` is not deviatoric, so the pressure that makes it
Hooke's law is :math:`-\lambda\operatorname{tr}\boldsymbol\varepsilon`, the constant
:math:`-\lambda A/(\lambda + \mu) = -1/6`). Baselines at :math:`h = 0.1`, P2–P1,
measured 2026-12-26 on SegmentofAnnulus(angleExtent=90) (the earlier
QuarterAnnulus region was skewed, #1442): displacement relative :math:`L^2`
error 1.1146e-3, pressure 6.041e-3.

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
# relative L2 errors at h = 0.1 on SegmentofAnnulus(angleExtent=90), measured 2026-12-26
U_ERROR, P_ERROR = 1.1146e-3, 6.041e-3


def _cylinder(sign=1, saddle_preconditioner=None):
    mesh = uw.meshing.SegmentofAnnulus(radiusOuter=B_OUT, radiusInner=A_IN, angleExtent=90.0,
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
    stokes.constraints = sympy.Matrix([sign * (stokes.div_u + stokes.p.sym[0] / LAM)])
    if saddle_preconditioner is not None:
        stokes.saddle_preconditioner = saddle_preconditioner
    # minus the traction of the pressure in the bore (outward normal -r_hat)
    stokes.add_natural_bc(-P_IN * sympy.Matrix([[x / r, y / r]]), "Lower")
    for name in ("Upper", "Left", "Right"):
        stokes.add_essential_bc(exact, name)
    stokes.tolerance = 1.0e-8
    stokes.solve()
    return stokes, mesh, exact


def _relative_l2(mesh, field, exact):
    err = field - exact
    return float(np.sqrt(uw.maths.Integral(mesh, err.dot(err)).evaluate()
                         / uw.maths.Integral(mesh, exact.dot(exact)).evaluate()))


@pytest.mark.tier_b
def test_a_linear_compressible_saddle_point_solve_takes_one_newton_step():
    """One Newton step, and the closed form to within 1% in the displacement and
    2% in the pressure (the block that was missing)."""
    stokes, mesh, exact = _cylinder()
    assert stokes.snes.getConvergedReason() > 0
    assert stokes.snes.getIterationNumber() == 1
    assert _relative_l2(mesh, stokes.u.sym, exact) < 1.01 * U_ERROR
    p_exact = sympy.Matrix([[-LAM * (P_IN * A_IN**2 / (B_OUT**2 - A_IN**2)) / (LAM + MU)]])
    assert _relative_l2(mesh, sympy.Matrix(stokes.p.sym), p_exact) < 1.02 * P_ERROR


@pytest.mark.tier_b
def test_the_constraint_row_may_be_written_with_either_sign():
    """:math:`-(\\nabla\\cdot\\mathbf u + p/\\lambda) = 0` at :math:`\\mu = \\lambda` is the same
    problem. With the signed term in the preconditioner its pressure block was
    :math:`(1/\\mu - 1/\\lambda)M = 0` and the solve divided by zero."""
    stokes, mesh, exact = _cylinder(sign=-1)
    assert stokes.snes.getConvergedReason() > 0
    assert stokes.snes.getIterationNumber() == 1
    assert _relative_l2(mesh, stokes.u.sym, exact) < 1.01 * U_ERROR


@pytest.mark.tier_b
def test_a_saddle_preconditioner_given_as_a_matrix_takes_the_compressible_term():
    """A user's 1x1 matrix preconditioner, accepted for an incompressible problem,
    is accepted for a compressible one too."""
    stokes, mesh, exact = _cylinder(saddle_preconditioner=sympy.Matrix([[1 / MU]]))
    assert stokes.snes.getConvergedReason() > 0
    assert stokes.snes.getIterationNumber() == 1
    assert _relative_l2(mesh, stokes.u.sym, exact) < 1.01 * U_ERROR


@pytest.mark.tier_b
def test_the_preconditioner_carries_the_compressible_term_under_variable_viscosity():
    """Viscosity across three decades, :math:`\\lambda = 1`. Measured 2026-12-10, the
    inner pressure solve's iterations at its last application: 11 with
    :math:`1/\\mu + |\\partial h_0/\\partial p|` in the pressure preconditioner; 41
    with the term's sign flipped, :math:`1/\\mu - \\partial h_0/\\partial p` (Newton
    still takes one step); its cap of 200 with :math:`1/\\mu` alone (Newton takes
    two). One Newton step, and at most 20 pressure iterations, are the
    contract."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=1 / 16, qdegree=3)
    x, y = mesh.X
    stokes = uw.systems.Stokes(mesh, degree=2)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.constitutive_model.Parameters.shear_viscosity_0 = sympy.exp(sympy.log(1000.0) * x)
    stokes.constraints = sympy.Matrix([stokes.div_u + stokes.p.sym[0] / 1.0])
    stokes.bodyforce = sympy.Matrix([[0, sympy.sin(sympy.pi * x) * sympy.cos(sympy.pi * y)]])
    for name in ("Bottom", "Left", "Right"):
        stokes.add_essential_bc((0.0, 0.0), name)
    stokes.tolerance = 1.0e-8
    stokes.solve(zero_init_guess=True)
    assert stokes.snes.getConvergedReason() > 0
    assert stokes.snes.getIterationNumber() == 1
    pressure_solve = stokes.snes.getKSP().getPC().getFieldSplitSubKSP()[1]
    assert pressure_solve.getIterationNumber() <= 20


@pytest.mark.tier_b
def test_a_constraint_on_the_pressure_gradient_gets_that_tangent_too():
    """:math:`\\nabla\\cdot\\mathbf u + p/2 + 0.05\\,\\partial p/\\partial x = 0` is linear: one
    Newton step. With only :math:`\\partial h_0/\\partial p` assembled it took 144
    (measured 2026-12-10)."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=1 / 8, qdegree=3)
    x, y = mesh.X
    stokes = uw.systems.Stokes(mesh, degree=2)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.constitutive_model.Parameters.shear_viscosity_0 = 1.0
    stokes.bodyforce = sympy.Matrix([[0, -sympy.sin(3 * x)]])
    p = stokes.p.sym[0]
    stokes.constraints = sympy.Matrix([stokes.div_u + p / 2 + 0.05 * p.diff(x)])
    stokes.add_essential_bc((0.0, 0.0), "Bottom")
    stokes.add_essential_bc((0.5, None), "Left")
    stokes.add_essential_bc((-0.5, None), "Right")
    stokes.tolerance = 1.0e-8
    stokes.solve(zero_init_guess=True)
    assert stokes.snes.getConvergedReason() > 0
    assert stokes.snes.getIterationNumber() == 1


@pytest.mark.tier_b
def test_the_adjoint_kernels_transpose_the_pressure_gradient_term():
    """The adjoint's operator is assembled from transposed kernels. The (1,1)
    block's pressure-gradient term is g1 in the forward operator and must be g2
    in the adjoint: with it, the adjoint kernels give the transpose to round-off;
    with g1 left in place the (1,1) block would not be transposed."""
    from test_0022_adjoint_operator_from_kernels import _adjoint_versus_transpose

    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=1 / 6, qdegree=3)
    x, y = mesh.X
    stokes = uw.systems.Stokes(mesh, degree=2)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.constitutive_model.Parameters.shear_viscosity_0 = 1.0
    stokes.bodyforce = sympy.Matrix([[0, -sympy.sin(3 * x)]])
    p = stokes.p.sym[0]
    stokes.constraints = sympy.Matrix([stokes.div_u + p / 2 + 0.3 * p.diff(x)])
    stokes.add_essential_bc((0.0, 0.0), "Bottom")
    stokes.add_essential_bc((0.5, None), "Left")
    stokes.add_essential_bc((-0.5, None), "Right")
    stokes.solve(zero_init_guess=True)
    error, asymmetry = _adjoint_versus_transpose(stokes)
    assert asymmetry > 1e-3
    assert error < 1e-12
