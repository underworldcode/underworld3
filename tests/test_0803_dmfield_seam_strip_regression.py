"""DMFieldEvaluate cannot evaluate inside a periodic seam element (#1346).

``uw.function._dmfield_evaluate.dmfield_evaluate`` evaluates a ``MeshVariable``
through PETSc's ``DMFieldEvaluate``. For a periodic DM, ``DMFieldEvaluate_DS``
locates each point with ``DMLocatePoints`` — which reads PETSc's per-cell
UNWRAPPED chart (``DMPlexGetCellCoordinates``) and therefore finds the seam
element — and then converts the point to reference coordinates with
``DMPlexCoordinatesToReference``, which reads ``DMGetCoordinatesLocal``, the RAW
vertex chart. In the seam element the raw chart runs from ``L - dx`` back to
``0``, so a query in the strip ``(L - dx, L]`` maps outside the reference cell
and PETSc's own clamp collapses it onto the ``x = L - dx`` vertex.

The observable symptom: every value in the strip is the field's value at
``x = L - dx``, and the identified pair ``x = 0`` / ``x = L`` disagrees with
itself. ``uw.function.evaluate`` does not have the defect — its reference-
coordinate solve is UW3's own (``petsc_tools.c``) and reads the localized
chart — so the two evaluation routes disagree on the same mesh.

This is a PETSc-side gap: the fix belongs where the reference coordinates are
computed (``DMFieldEvaluate_DS``), and it drops out for any element type whose
inverse is computed with ``DMPlexGetCellCoordinates`` (the affine/simplex path
already does; the tensor path does not). The UW3-side route, if PETSc will not
take it, is to locate and solve per cell ourselves and call
``DMFieldEvaluateFE`` with the cell's own chart; that is a restructure, not a
patch, and it is not attempted here.

``strict=False`` on purpose: this records the gap, and the test flips to XPASS
— without failing the suite — on the day the reference-coordinate solve reads
the localized chart.
"""

from enum import Enum

import numpy as np
import pytest
from petsc4py import PETSc

import underworld3 as uw
from underworld3.function._dmfield_evaluate import dmfield_evaluate

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]

LX, H, NX, NY = 2.0, 1.0, 40, 20
DX = LX / NX


class PeriodicBdry(Enum):
    Bottom = 1
    Top = 3


@pytest.fixture(scope="module")
def periodic_box():
    uw.reset_default_model()
    dm = PETSc.DMPlex().createBoxMesh(
        faces=[NX, NY], lower=[0.0, 0.0], upper=[LX, H],
        simplex=False, periodic=[True, False], interpolate=True,
    )
    mesh = uw.discretisation.Mesh(
        dm, degree=1, boundaries=PeriodicBdry,
        coordinate_system_type=uw.coordinates.CoordinateSystemType.CARTESIAN,
        qdegree=3,
    )
    yield mesh
    uw.reset_default_model()


# strict=False on purpose: this records a gap in PETSc, so it must XPASS (not
# fail) on the day the reference-coordinate solve reads the localized chart.
@pytest.mark.xfail(
    strict=False,
    reason="DMFieldEvaluate's reference-coordinate solve reads the raw vertex "
    "chart (DMPlexCoordinatesToReference / DMGetCoordinatesLocal) instead of "
    "PETSc's per-cell localized chart on a periodic mesh, so a query in the "
    "seam strip clamps to the x = L - dx vertex. Root cause is PETSc-side "
    "(DMFieldEvaluate_DS); the UW3 route would be a DMFieldEvaluateFE "
    "per-cell restructure. issue #1346",
)
def test_dmfield_evaluate_in_the_seam_strip(periodic_box):
    mesh = periodic_box
    field = uw.discretisation.MeshVariable("dmfield_seam_f", mesh, 1, degree=1)
    field.array[:, 0, 0] = np.cos(np.pi * np.asarray(mesh._coords)[:, 0])

    xs = np.array([0.0, LX - DX + 4e-3, LX - DX + 1e-2, LX - 1e-2, LX])
    pts = np.column_stack([xs, np.full(len(xs), 0.5123)])
    values, _, _ = dmfield_evaluate(field, pts, gradient=False)
    values = np.asarray(values).ravel()
    truth = np.cos(np.pi * xs)

    # The P1 interpolation error of cos(pi x) on a cell of width h is
    # (pi^2 / 2) s (h - s); 3e-3 covers the largest of these.
    report = ", ".join(
        f"x={x:.4f}: got {v:.5f} want {t:.5f} (err {v - t:+.2e})"
        for x, v, t in zip(xs, values, truth))
    assert np.all(np.abs(values - truth) <= 3e-3), (
        "DMFieldEvaluate outside P1 tolerance in the seam strip: " + report)

    assert abs(values[0] - values[-1]) <= 1e-12, (
        f"the identified pair x = 0 and x = {LX} disagree: "
        f"{values[0]:.6f} vs {values[-1]:.6f}")
