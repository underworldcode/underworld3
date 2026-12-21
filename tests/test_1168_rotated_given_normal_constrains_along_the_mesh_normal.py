"""A rotated wall with a given normal is constrained along the mesh normal (#1168).

``add_rotated_freeslip_bc(0, wall, normal=n)`` imposes ``u . n_h = 0`` along the
facet-weighted (mesh) normal ``n_h``, the default's direction. The given ``n`` sets
only the normal's sense (the orientation of a wall-normal datum and of the traction
read from the reaction) and is what the declared rigid-rotation modes are tested
against.

Constraining along the given normal itself, as before, added a constraint the
continuous problem does not have: on a faceted curved wall the given normal differs
from the facet-weighted one at each node, so the continuity row tested with a
constant pressure held a weighted sum of the wall slip fixed. Where the wall's
facets are unequal (the nodes of an annulus slid along its circles, as a mesh mover
or adaptation leaves them) the velocity stopped converging: 32 to 34 % off a
manufactured solution at every resolution, against second-order convergence with
the default normal.

The fixture: the annulus 1/2 < r < 1 with its nodes slid along their circles,
theta -> theta + 0.1 sin 2 theta, which leaves the wall chords unequal. The load is
the body force of an exact Stokes solution with free slip on both walls
(stream function Phi h + Phi^2 K, Phi = (r^2 - 1)(r^2 - 1/4), h = 2 x y, so a slip
like sin 2 theta; p = x y; viscosity 1). The baselines are exact: the given radial
normal and the default normal impose the same constraint, so they give the same
answer to the solve tolerance; and the answer converges to the exact solution at
second order.
"""

import numpy as np
import pytest
import sympy as sp

import underworld3 as uw

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b]

_x, _y = sp.symbols("x y", real=True)


def _manufactured():
    """The exact velocity, pressure and body force (sympy, in x and y)."""
    x, y = _x, _y
    h = 2 * x * y
    phi = x**2 + y**2 - 1
    phi_i = x**2 + y**2 - sp.Rational(1, 4)
    Phi = phi * phi_i

    def velocity(psi):
        return sp.Matrix([psi.diff(y), -psi.diff(x)])

    grad = velocity(Phi * h).jacobian([x, y])
    S = grad + grad.T

    def traction_with(level):
        g = sp.Matrix([level.diff(x), level.diff(y)])
        tg = sp.Matrix([-g[1], g[0]])
        return (tg.T * S * g)[0], g.dot(g)

    T_o, g2_o = traction_with(phi)
    T_i, g2_i = traction_with(phi_i)
    K = (phi_i * T_o / (2 * g2_o**2) - phi * T_i / (2 * g2_i**2)) / (phi_i**3 - phi**3)
    u = velocity(Phi * h + Phi**2 * K)
    p = x * y
    lap = sp.Matrix([u[0].diff(x, 2) + u[0].diff(y, 2), u[1].diff(x, 2) + u[1].diff(y, 2)])
    f = -lap + sp.Matrix([p.diff(x), p.diff(y)])
    return u, p, f


def _slid_annulus(cell):
    """The annulus with its nodes slid along their circles (radii unchanged)."""
    mesh = uw.meshing.Annulus(radiusOuter=1.0, radiusInner=0.5, cellSize=cell, qdegree=4)
    xy = np.array(mesh.X.coords)
    r = np.hypot(xy[:, 0], xy[:, 1])
    th = np.arctan2(xy[:, 1], xy[:, 0])
    th = th + 0.1 * np.sin(2.0 * th)
    mesh._deform_mesh(np.stack([r * np.cos(th), r * np.sin(th)], axis=1))
    return mesh


def _solve(mesh, tag, given):
    X, Y = mesh.X
    _u, _p, f = _manufactured()
    on_mesh = {_x: X, _y: Y}
    v = uw.discretisation.MeshVariable(f"U1168{tag}", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable(f"P1168{tag}", mesh, 1, degree=1)
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.constitutive_model.Parameters.shear_viscosity_0 = 1
    stokes.saddle_preconditioner = 1.0
    stokes.bodyforce = f.T.xreplace(on_mesh)
    stokes.tolerance = 1.0e-10
    stokes.petsc_use_pressure_nullspace = True
    stokes.petsc_options["fieldsplit_velocity_ksp_type"] = "preonly"
    stokes.petsc_options["fieldsplit_velocity_pc_type"] = "lu"
    stokes.petsc_options["fieldsplit_velocity_pc_factor_mat_solver_type"] = "mumps"
    radial = sp.Matrix([[X, Y]]) / sp.sqrt(X**2 + Y**2)
    for wall in ("Upper", "Lower"):
        if given:
            stokes.add_rotated_freeslip_bc(0, wall, normal=radial)
        else:
            stokes.add_rotated_freeslip_bc(0, wall)
    stokes.solve(zero_init_guess=True)
    assert stokes._rotated_freeslip_info["converged"]
    return v


def _error_modulo_rotation(mesh, v):
    """||u_h - u_e|| / ||u_e||, each with its least-squares rigid rotation removed
    (free slip on two concentric circles leaves the rotation to the gauge)."""
    X, Y = mesh.X
    u_e = _manufactured()[0].T.xreplace({_x: X, _y: Y})
    rot = sp.Matrix([[-Y, X]])
    I_rr = uw.maths.Integral(mesh, rot.dot(rot)).evaluate()
    om_e = uw.maths.Integral(mesh, u_e.dot(rot)).evaluate() / I_rr
    om_h = uw.maths.Integral(mesh, v.sym.dot(rot)).evaluate() / I_rr
    du = (v.sym - om_h * rot) - (u_e - om_e * rot)
    ue = u_e - om_e * rot
    return float(np.sqrt(uw.maths.Integral(mesh, du.dot(du)).evaluate()
                         / uw.maths.Integral(mesh, ue.dot(ue)).evaluate()))


def test_a_given_normal_gives_the_default_normal_answer_on_unequal_facets():
    mesh = _slid_annulus(0.1)
    v_given = _solve(mesh, "g", given=True)
    v_default = _solve(mesh, "d", given=False)
    diff = v_given.sym - v_default.sym
    rel = float(np.sqrt(uw.maths.Integral(mesh, diff.dot(diff)).evaluate()
                        / uw.maths.Integral(mesh, v_default.sym.dot(v_default.sym)).evaluate()))
    # the same constraint, so the same answer to the solve tolerance (1e-10). Measured
    # 2026-12-15: 0.33 before this change (the given normal's extra constraint).
    assert rel < 1.0e-8, f"the given and default normals differ by {rel:.3e} (relative)"


def test_a_given_normal_converges_on_unequal_facets():
    errors = []
    for cell in (0.1, 0.05):
        mesh = _slid_annulus(cell)
        errors.append(_error_modulo_rotation(mesh, _solve(mesh, f"c{cell}", given=True)))
    rate = np.log2(errors[0] / errors[1])
    # measured with the default normal on this fixture: 1.44e-2 and 2.61e-3 (rate 2.5);
    # with the given normal constrained along itself: 32 % and 34 %, no convergence
    assert errors[1] < 5.0e-3, f"error at cell 0.05 is {errors[1]:.3e}"
    assert rate > 1.8, f"observed order {rate:.2f} (errors {errors[0]:.3e}, {errors[1]:.3e})"
