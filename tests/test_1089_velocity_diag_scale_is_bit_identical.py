"""The rotated route's constraint-row diagonal scale is deterministic (UNFILED 89).

``_velocity_diag_scale`` (the mean |diag| of the rotated velocity block, written on
the eliminated wall-normal rows by ``zeroRowsColumns``) was ``NORM_1`` of a
sub-vector, which is BLAS dasum. On AVX-512 OpenBLAS dasum of the same data gives
one of two results an ulp apart depending on where the array sits in memory, and
getSubVector's array lands somewhere new on each call. The ulp moved Krylov
round-off: on a rotated free-slip annulus with viscosity 1 + T, re-solved warm after
T changes from 0 to 1, the pressure sub-solve took 12, 13 or its 200 cap from run
to run at np 2, with the same answer.

- the per-rank sum gives the same bits for the same data at every memory offset
  (dasum, measured on the review machine, does not);
- the scale is the same on repeated calls and on freshly assembled operators, and
  it is computed through that helper (so a scale rewired to NORM_1 fails here in
  serial too).
"""
import numpy as np
import pytest
import sympy

import underworld3 as uw
from underworld3.utilities import rotated_bc

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b]

OFFSETS = 8
CALLS = 10


def _at_offset(values, offset):
    """``values`` copied into a buffer ``offset`` doubles past a 64-byte boundary."""
    buf = np.empty(values.size + 16)
    base = (-(buf.ctypes.data // 8)) % 8
    view = buf[base + offset: base + offset + values.size]
    view[:] = values
    return view


@pytest.mark.parametrize("n", [384, 1536, 20011])
def test_the_per_rank_sum_does_not_depend_on_where_the_array_sits(n):
    # random data: dasum of these differs by offset for 89 of 90 vectors on AVX-512
    values = np.random.default_rng(n).standard_normal(n)
    sums = {rotated_bc._sum_abs_deterministic(_at_offset(values, k)).hex()
            for k in range(OFFSETS)}
    assert len(sums) == 1, sorted(sums)


def test_the_diagonal_scale_is_the_same_on_every_call_and_every_assembly(monkeypatch):
    mesh = uw.meshing.Annulus(radiusOuter=1.0, radiusInner=0.5, cellSize=0.2, qdegree=3)
    T = uw.discretisation.MeshVariable("T1089", mesh, 1, degree=1)
    v = uw.discretisation.MeshVariable("V1089", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable("P1089", mesh, 1, degree=1)
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.constitutive_model.Parameters.shear_viscosity_0 = 1.0 + T.sym[0]
    X = mesh.X
    r = sympy.sqrt(X[0] ** 2 + X[1] ** 2)
    th = sympy.atan2(X[1], X[0])
    stokes.bodyforce = (sympy.cos(3 * th) * sympy.sin(sympy.pi * (r - 0.5) / 0.5)
                        * sympy.Matrix([X[0] / r, X[1] / r]))
    stokes.add_rotated_freeslip_bc(0, "Lower")
    stokes.add_rotated_freeslip_bc(0, "Upper")
    stokes.petsc_use_pressure_nullspace = True
    stokes.tolerance = 1.0e-8
    stokes.solve()

    J, Qt = stokes.snes.getJacobian()[0], stokes._rotated_freeslip_info["Qt"]
    calls = []
    original = rotated_bc._sum_abs_deterministic

    def counted(values):
        calls.append(len(values))
        return original(values)

    monkeypatch.setattr(rotated_bc, "_sum_abs_deterministic", counted)
    scales = set()
    for _ in range(CALLS):
        # a freshly assembled operator each time: new arrays, new placements
        Ahat = J.ptap(Qt)
        for _ in range(3):
            scales.add(rotated_bc._velocity_diag_scale(Ahat, stokes).hex())
        Ahat.destroy()
    # development: two values an ulp apart (dasum's alignment)
    assert len(scales) == 1, sorted(scales)
    # every call went through the deterministic sum, once per call
    assert len(calls) == 3 * CALLS, len(calls)
