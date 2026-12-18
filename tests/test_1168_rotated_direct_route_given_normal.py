"""The rotated direct-LU route with a given normal on a faceted curved wall.

A given normal that differs from the facet normal at the wall nodes (here the exact
radial normal on an annulus whose wall nodes have slid along their circles, as a
mesh mover with slip leaves them) makes the constant pressure no longer a null mode
of the constrained operator. The sum of the continuity rows is then a real equation
(#1168), and it is the one the direct route's pressure pin replaces. The iterative
route solves every row; the direct route used to drop the pinned one, so it reached a
different answer, with a net divergence, after several outer iterations of a linear
problem: the pressure-mean projection of its residual does not match its pinned
operator.

The baselines are exact:
- a direct solve of a linear problem with a consistent operator takes one outer
  iteration;
- the P1 pressure test functions sum to one, so a solution of every continuity row
  has a zero integral of div u, to round-off;
- both routes solve the same discrete problem, so they agree to the solve tolerance.
"""

import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b]


def _slid_annulus():
    """Every vertex slides along its circle; interior vertices also move radially by an
    amount that vanishes at both walls. The wall facets become unequal."""
    mesh = uw.meshing.Annulus(radiusOuter=1.0, radiusInner=0.5, cellSize=0.2, qdegree=3)
    X = np.array(mesh.X.coords)
    r = np.linalg.norm(X, axis=1)
    theta = np.arctan2(X[:, 1], X[:, 0])
    theta = theta + 0.05 * np.sin(3.0 * theta)
    r = r + 0.02 * np.sin(np.pi * (r - 0.5) / 0.5) * np.cos(2.0 * theta)
    mesh.deform(np.column_stack([r * np.cos(theta), r * np.sin(theta)]))
    return mesh


def _solve(tag, direct):
    mesh = _slid_annulus()
    x, y = mesh.X
    r = sympy.sqrt(x**2 + y**2)
    rhat = sympy.Matrix([[x / r, y / r]])
    v = uw.discretisation.MeshVariable(f"V1168d{tag}", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable(f"P1168d{tag}", mesh, 1, degree=1)
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.constitutive_model.Parameters.shear_viscosity_0 = 1 + 0.2 * r**2
    stokes.bodyforce = ((x * y + y**2) / r**2 * sympy.sin(sympy.pi * (r - 0.5) / 0.5)) * rhat.T
    stokes.add_rotated_freeslip_bc(0, "Lower", normal=rhat)
    stokes.add_rotated_freeslip_bc(0, "Upper", normal=rhat)
    stokes.petsc_use_pressure_nullspace = True
    stokes.tolerance = 1.0e-10
    stokes._rotated_use_lu = direct
    stokes.solve(zero_init_guess=True)
    info = stokes._rotated_freeslip_info
    assert info["converged"], info
    net = float(uw.maths.Integral(mesh, sympy.diff(v.sym[0], x) + sympy.diff(v.sym[1], y)).evaluate())
    size = float(uw.maths.Integral(mesh, sympy.sqrt(v.sym.dot(v.sym))).evaluate())
    v._sync_lvec_to_gvec()
    owned = np.array(v._gvec.array)
    return info, net, size, np.concatenate(uw.mpi.comm.allgather(owned))


def test_the_direct_route_solves_every_continuity_row():
    info, net, size, u_direct = _solve("l", direct=True)
    _i, net_iter, _s, u_iter = _solve("i", direct=False)
    # the iterative route solves every row: measured 1.7e-14 against a size of order 1e-3
    assert abs(net_iter) < 1.0e-10 * size, f"iterative route: integral of div u {net_iter:.3e}"
    assert abs(net) < 1.0e-10 * size, (
        f"direct route: integral of div u {net:.3e} (size {size:.3e}); a continuity row was "
        f"replaced by the pressure pin")
    assert info["nonlinear_iterations"] == 1, (
        f"direct route took {info['nonlinear_iterations']} outer iterations on a linear problem")
    dv = np.linalg.norm(u_direct - u_iter) / np.linalg.norm(u_iter)
    assert dv < 1.0e-7, f"direct and iterative velocities differ by {dv:.3e}"
