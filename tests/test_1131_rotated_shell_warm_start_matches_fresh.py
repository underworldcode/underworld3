"""A warm re-solve of a free-slip shell lands on the answer a fresh solve gives.

A spherical shell with rotated free slip on both walls declares its three rigid
rotations (#906). On the faceted walls the rotations, with their constrained normal
rows zeroed (``m``), are not null vectors of the constrained operator ``Â``:
``‖Â m‖`` is a few parts in a thousand of the velocity diagonal. The solve drops
the equations along ``m`` from its residual, so the remaining equations leave the
state free along the three directions ``Â⁻¹ m``; Krylov history and the initial
guess decide where a solve lands along them. Removing the gauge along ``m`` itself
then leaves that difference in the answer: a warm re-solve and a fresh solve of the
same problem disagreed by 1e-2 (velocity, modulo the rotations), at a solve
tolerance of 1e-8 (UNFILED 99). Removing it along ``Â⁻¹ m`` puts every solve on the
one state that satisfies the remaining equations and is orthogonal to the declared
modes (row 33).

The baseline is exact: the two solves solve the same discrete problem, so they must
agree to the solve tolerance, the velocity as it is and the pressure modulo its
constant; and the answer carries no declared rotation.
"""

import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b]


def _shell_solver(mesh, T, tag, tolerance):
    v = uw.discretisation.MeshVariable(f"V1131w{tag}", mesh, 3, degree=2)
    p = uw.discretisation.MeshVariable(f"P1131w{tag}", mesh, 1, degree=1)
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.constitutive_model.Parameters.shear_viscosity_0 = 1.0 + T.sym[0]
    X = mesh.X
    r = sympy.sqrt(X[0] ** 2 + X[1] ** 2 + X[2] ** 2)
    stokes.bodyforce = ((X[0] * X[1] + X[2] ** 2) / r**2
                        * sympy.sin(sympy.pi * (r - 0.5) / 0.5)
                        * sympy.Matrix([X[0] / r, X[1] / r, X[2] / r]))
    stokes.add_rotated_freeslip_bc(0, "Lower")
    stokes.add_rotated_freeslip_bc(0, "Upper")
    stokes.petsc_use_pressure_nullspace = True
    stokes.tolerance = tolerance
    return v, p, stokes


def _gathered(var):
    """Every node once, in the DM's global numbering: each rank's owned entries of the
    variable's global vector, gathered in rank order. Ghost copies are not in the
    global vector, so no node is counted twice and none is matched by its position."""
    var._sync_lvec_to_gvec()
    owned = np.array(var._gvec.array).reshape(-1, var.num_components)
    return np.concatenate(uw.mpi.comm.allgather(owned), axis=0)


def _gathered_coordinates(var, tag):
    """The coordinates of ``var``'s nodes in the same global order as :func:`_gathered`:
    written into a vector variable of the same degree and gathered the same way."""
    mesh = var.mesh
    X = uw.discretisation.MeshVariable(f"X1131w{tag}", mesh, mesh.dim, degree=var.degree)
    X.array[:, 0, :] = np.asarray(X.coords)
    return _gathered(X)


# Cells 0.4 and 0.3 are two different meshes on which a warm re-solve and a fresh one
# disagreed by 2.9e-2 and 1.8e-2 (velocity) before row 33, and agree to 7e-9 and 3.5e-9
# after it; the pair takes about 2.5 min serial (measured 2026-12-01). Cell 0.2 (1.1e-2
# before, 2.8e-9 after) takes about 17 min, so it is level 3 and kept off the default CI
# path by scripts/test.sh's --deselect.
@pytest.mark.parametrize("cell", [0.4, 0.3, pytest.param(0.2, marks=pytest.mark.level_3)])
def test_a_warm_re_solve_matches_a_fresh_solve(cell):
    mesh = uw.meshing.SphericalShell(radiusOuter=1.0, radiusInner=0.5, cellSize=cell,
                                     qdegree=3)
    T = uw.discretisation.MeshVariable(f"T1131w{cell}", mesh, 1, degree=1)
    v, p, warm = _shell_solver(mesh, T, "w", 1.0e-8)
    warm.solve()                                   # cold, at T = 0
    T.array[...] = 1.0
    warm.solve(zero_init_guess=False)              # warm, from the T = 0 answer
    vf, pf, fresh = _shell_solver(mesh, T, "f", 1.0e-10)
    fresh.solve()                                  # fresh, at T = 1
    assert warm._rotated_freeslip_info["converged"]
    assert fresh._rotated_freeslip_info["converged"]

    vw, pw = _gathered(v), _gathered(p)
    vF, pF = _gathered(vf), _gathered(pf)
    X = _gathered_coordinates(vf, cell)
    dv = np.linalg.norm(vw - vF) / np.linalg.norm(vF)
    dp = (np.linalg.norm((pw - pw.mean()) - (pF - pF.mean()))
          / np.linalg.norm(pF - pF.mean()))
    # the warm solve's own tolerance, with a margin for the norm it is measured in
    assert dv < 1.0e-7, f"warm and fresh velocities differ by {dv:.3e} (relative)"
    assert dp < 1.0e-7, f"warm and fresh pressures differ by {dp:.3e} (relative, modulo the constant)"

    # no rigid rotation left in the answer: its share along the exact rotations
    B = np.stack([np.cross(np.eye(3)[k], X).ravel() for k in range(3)], 1)
    coef, *_ = np.linalg.lstsq(B, vF.ravel(), rcond=None)
    share = np.linalg.norm(B @ coef) / np.linalg.norm(vF)
    # measured 2e-16 (round-off): the gauge removal leaves the answer orthogonal to
    # the declared modes, which on the shell span the rigid rotations but for the
    # zeroed constrained rows
    assert share < 1.0e-12, f"the fresh answer carries a rigid rotation of {share:.3e} of its norm"
