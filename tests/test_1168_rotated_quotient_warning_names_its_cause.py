"""The rotated solve's pressure-gauge warning names the cause it has, not a datum it lacks.

With the constant-pressure null space declared, the rotated loop measures its residual
in the pressure-gauge quotient space and warns when the projected-out component
dominates the converged residual. That warning blamed a wall-normal datum's net flux
in every case. With no datum, on a closed domain whose rotated walls take a given
normal that varies along a faceted wall, the cause is the extra constraint of #1168:
the constant pressure is then not a null mode of the constrained operator. On the
direct-LU route the pressure pin replaces that equation, so the component is large.

The baseline is the warning's own text: it names #1168 and does not mention a datum.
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


def test_the_quotient_warning_without_a_datum_names_the_given_normal(capsys):
    mesh = _slid_annulus()
    x, y = mesh.X
    r = sympy.sqrt(x**2 + y**2)
    rhat = sympy.Matrix([[x / r, y / r]])
    v = uw.discretisation.MeshVariable("V1168w", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable("P1168w", mesh, 1, degree=1)
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.constitutive_model.Parameters.shear_viscosity_0 = 1 + 0.2 * r**2
    stokes.bodyforce = ((x * y + y**2) / r**2 * sympy.sin(sympy.pi * (r - 0.5) / 0.5)) * rhat.T
    stokes.add_rotated_freeslip_bc(0, "Lower", normal=rhat)
    stokes.add_rotated_freeslip_bc(0, "Upper", normal=rhat)
    stokes.petsc_use_pressure_nullspace = True
    stokes.tolerance = 1.0e-10
    stokes._rotated_use_lu = True
    capsys.readouterr()
    stokes.solve(zero_init_guess=True)
    printed = capsys.readouterr().out
    with uw.selective_ranks(0) as selected:
        if selected:
            lines = [line for line in printed.splitlines() if "QUOTIENT" in line]
            assert lines, f"no pressure-gauge warning was printed:\n{printed}"
            assert "datum" not in lines[0], lines[0]
            assert "#1168" in lines[0], lines[0]
