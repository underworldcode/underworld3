r"""The adjoint of a rotated free-slip solve on a spherical shell matches finite differences.

On a shell with rotated free slip on both walls the three declared rotations are
admitted, and on the faceted walls they are not null vectors of the constrained
operator :math:`\hat A` (row 33). The forward solve's answer is the state orthogonal
to the modes :math:`M` that satisfies the equations the solve keeps, the solution of
the bordered problem :math:`\hat A u + M\lambda = -\hat b`, :math:`M^T u = 0`. Its
adjoint is the bordered transpose: :math:`M^T\mu = 0` and
:math:`(I - P)(\hat A^T\mu - g) = 0`. Taking :math:`M` as the null space of
:math:`\hat A^T` alone leaves :math:`\mu` free along :math:`\hat A^{-T}M`, and the
gradient then misses the forward answer's dependence on the parameter through those
directions: measured 3e-5 relative on this case, against a finite-difference spread
of 2.4e-6 between its two step sizes.

Both rotated routes are checked: the iterative one and the direct-LU one, each
against finite differences through its own forward solve. Before row 33 the iterative
route was already consistent (its forward and adjoint both took the modes as the
gauge: 6.2e-6), while the direct-LU route was not (1.4e-3): its forward removed the
gauge along the modes and its adjoint, with no null space, solved the unbordered
transpose.

The baseline is the central finite difference of the same objective through the same
forward solve (every solve cold, at tolerance 1e-10), at step 1e-4; the step-size
error is measured beside it.

Serial; about six minutes for both routes.
"""

import numpy as np
import pytest
import sympy

import underworld3 as uw
from underworld3.adjoint import misfit_duals

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b]

ETA = 0.2
STEP = 1.0e-4


@pytest.fixture(scope="module", params=["iterative", "direct-LU"])
def shell_gradient(request):
    route = request.param
    tag = "i" if route == "iterative" else "l"
    mesh = uw.meshing.SphericalShell(radiusOuter=1.0, radiusInner=0.5, cellSize=0.3,
                                     qdegree=3)
    X = mesh.X
    r = sympy.sqrt(X[0] ** 2 + X[1] ** 2 + X[2] ** 2)
    v = uw.discretisation.MeshVariable(f"V0022s{tag}", mesh, 3, degree=2)
    p = uw.discretisation.MeshVariable(f"P0022s{tag}", mesh, 1, degree=1)
    v_obs = uw.discretisation.MeshVariable(f"Vo0022s{tag}", mesh, 3, degree=2)
    eta_1 = uw.expression(r"\eta_1", ETA, "viscosity gradient parameter")
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.constitutive_model.Parameters.shear_viscosity_0 = 1 + eta_1 * r**2
    stokes.bodyforce = ((X[0] * X[1] + X[2] ** 2) / r**2
                        * sympy.sin(sympy.pi * (r - 0.5) / 0.5)
                        * sympy.Matrix([X[0] / r, X[1] / r, X[2] / r]))
    stokes.add_rotated_freeslip_bc(0, "Lower")
    stokes.add_rotated_freeslip_bc(0, "Upper")
    stokes.petsc_use_pressure_nullspace = True
    stokes.tolerance = 1.0e-10
    stokes._rotated_use_lu = route == "direct-LU"

    def solve_at(value):
        eta_1.sym = sympy.Float(value)
        stokes.solve(zero_init_guess=True)

    # observations from another parameter, so the misfit is not stationary here
    solve_at(0.5)
    v_obs.array[...] = np.asarray(v.array)
    misfit = sympy.Rational(1, 2) * sum((v.sym[i] - v_obs.sym[i]) ** 2 for i in range(3))

    def J_at(value):
        solve_at(value)
        return float(uw.maths.Integral(mesh, misfit).evaluate())

    J_at(ETA)
    gauge = stokes._rotated_freeslip_info["rotation_gauge"]
    dual = misfit_duals(misfit, [v])[v]
    dual.array[...] = -np.asarray(dual.array)
    mu = uw.discretisation.MeshVariable(f"mu0022s{tag}", mesh, 3, degree=2)
    lam = uw.discretisation.MeshVariable(f"lam0022s{tag}", mesh, 1, degree=1)
    stokes.adjoint_solve((dual, None), target=(mu, lam))
    adjoint = float(stokes.sensitivity(mu, eta_1))
    fd = (J_at(ETA + STEP) - J_at(ETA - STEP)) / (2 * STEP)
    fd_wide = (J_at(ETA + 10 * STEP) - J_at(ETA - 10 * STEP)) / (20 * STEP)
    return {"adjoint": adjoint, "fd": fd, "fd_wide": fd_wide, "gauge": gauge}


def test_the_forward_solve_corrects_its_declared_gauge(shell_gradient):
    """The case this file is for: the forward removed the gauge along the free
    directions, not along the modes."""
    assert shell_gradient["gauge"]["along_constrained_modes"]


def test_the_shell_gradient_matches_finite_differences(shell_gradient):
    """Measured 2026-12-01: 2.5e-8 at step 1e-4 (development, whose forward and adjoint
    both take the modes as the gauge: 6.2e-6); with the adjoint taking the modes as
    the null space of the transpose alone, 3.2e-5. The finite difference's step error
    (1e-3 against 1e-4) is checked first, measured 2.4e-6, so the bound is not set
    inside it."""
    adjoint, fd, fd_wide = (shell_gradient[k] for k in ("adjoint", "fd", "fd_wide"))
    step_error = abs(fd_wide / fd - 1)
    assert step_error < 5.0e-6, f"finite-difference step error {step_error:.2e}"
    assert abs(adjoint / fd - 1) < 1.5e-5, (adjoint, fd, abs(adjoint / fd - 1))
