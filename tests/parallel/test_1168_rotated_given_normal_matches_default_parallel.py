"""A given normal on a rotated wall imposes the mesh normal's constraint, at every
rank count (#1168).

A rotated free-slip wall with a given ``normal=`` is constrained along the
facet-weighted (mesh) normal, as the default is; the given normal only sets that
normal's sense and is what the declared rigid-rotation modes are tested against.
So on any mesh the given radial normal and the default normal give the same
answer to the solve tolerance, and no warning about an extra constraint is
printed: there is none. (Constrained along the given normal itself, as before, a
closed domain gained a constraint on the wall slip that the continuous problem
does not have, and the solve warned about it.)

The fixture: the annulus 1/2 < r < 1 with its nodes slid along their circles,
theta -> theta + 0.1 sin 2 theta (unequal wall chords, where the old constraint
did the most damage), loaded by a radial body force cos(4 theta). The comparison
is a global integral, so it is the same on every rank and reads no coordinates.
"""
import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b,
              pytest.mark.timeout(300, method="thread")]

OLD_WARNING = "constant-pressure continuity row"


def _slid_annulus():
    mesh = uw.meshing.Annulus(radiusOuter=1.0, radiusInner=0.5, cellSize=0.25)
    xy = np.array(mesh.X.coords)
    r = np.hypot(xy[:, 0], xy[:, 1])
    th = np.arctan2(xy[:, 1], xy[:, 0])
    th = th + 0.1 * np.sin(2.0 * th)
    mesh._deform_mesh(np.stack([r * np.cos(th), r * np.sin(th)], axis=1))
    return mesh


def _solve(mesh, tag, given):
    v = uw.discretisation.MeshVariable(f"V1168p{tag}", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable(f"P1168p{tag}", mesh, 1, degree=1)
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.constitutive_model.Parameters.shear_viscosity_0 = 1
    stokes.petsc_use_pressure_nullspace = True
    stokes.tolerance = 1.0e-10
    x, y = mesh.X
    r = sympy.sqrt(x**2 + y**2)
    stokes.bodyforce = sympy.Matrix([x / r, y / r]) * sympy.cos(4 * sympy.atan2(y, x))
    radial = sympy.Matrix([[x / r, y / r]])
    for wall in ("Upper", "Lower"):
        if given:
            stokes.add_rotated_freeslip_bc(0, wall, normal=radial)
        else:
            stokes.add_rotated_freeslip_bc(0, wall)
    stokes.solve(zero_init_guess=True)
    assert stokes._rotated_freeslip_info["converged"]
    return v


def test_a_given_normal_matches_the_default_and_does_not_warn(capsys):
    mesh = _slid_annulus()
    v_given = _solve(mesh, "g", given=True)
    v_default = _solve(mesh, "d", given=False)
    out = capsys.readouterr().out
    diff = v_given.sym - v_default.sym
    rel = float(np.sqrt(uw.maths.Integral(mesh, diff.dot(diff)).evaluate()
                        / uw.maths.Integral(mesh, v_default.sym.dot(v_default.sym)).evaluate()))
    verdicts = uw.mpi.comm.allgather(rel < 1.0e-8)
    assert all(verdicts), f"the given and default normals differ by {rel:.3e} (relative)"
    assert OLD_WARNING not in out
