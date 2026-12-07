"""The rotation-gauge correction refuses a system it cannot resolve (row 33).

``_remove_gauge_along_constrained_modes`` solves ``(I - Mᵀ Z) a = Mᵀ U`` for the
component of the answer the solve leaves free. When that matrix is near singular the
free directions are not resolved from the modes; the correction then changes nothing,
records the condition number, and the caller removes the gauge along the modes as
before. These cases drive the function directly with small vectors and a stand-in for
the correction solve, so the two branches are exercised exactly:

  * ``z = 0``: ``(I - Mᵀ Z) = I``, condition 1, and the answer is made orthogonal to the
    modes (``U - M Mᵀ U``);
  * ``z = m``: ``(I - Mᵀ Z) = 0``, infinitely ill-conditioned: refused, ``U`` unchanged.
"""

import numpy as np
import pytest
from petsc4py import PETSc

from underworld3.utilities.rotated_bc import (_GAUGE_CORRECTION_MAX_CONDITION,
                                              _remove_gauge_along_constrained_modes)

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]

N = 12


def _vec(values):
    v = PETSc.Vec().createSeq(N, comm=PETSc.COMM_SELF)
    v.setArray(np.asarray(values, dtype=float))
    return v


def _setup():
    Q = PETSc.Mat().createAIJ([N, N], nnz=1, comm=PETSc.COMM_SELF)
    for i in range(N):
        Q.setValue(i, i, 1.0)
    Q.assemble()
    rng = np.random.default_rng(1131)
    basis, _ = np.linalg.qr(rng.standard_normal((N, 2)))
    ortho = [_vec(basis[:, j]) for j in range(2)]
    U = _vec(rng.standard_normal(N))
    return Q, ortho, U


def _stand_in(kind):
    def solve(m, modes, weight=1.0):
        z = m.duplicate()
        if kind == "zero":
            z.set(0.0)
        else:
            m.copy(z)
        return z

    solve.stats = []
    solve.condition = None
    return solve


def test_a_well_conditioned_system_makes_the_answer_orthogonal_to_the_modes():
    Q, ortho, U = _setup()
    before = U.getArray().copy()
    solve = _stand_in("zero")
    assert _remove_gauge_along_constrained_modes(U, ortho, [True, True], Q, [], solve)
    assert solve.condition == pytest.approx(1.0)
    M = np.column_stack([q.getArray() for q in ortho])
    expected = before - M @ (M.T @ before)
    np.testing.assert_allclose(U.getArray(), expected, rtol=0, atol=1e-14)


def test_an_ill_conditioned_system_is_refused_and_changes_nothing():
    Q, ortho, U = _setup()
    before = U.getArray().copy()
    solve = _stand_in("mode")
    assert not _remove_gauge_along_constrained_modes(U, ortho, [True, True], Q, [], solve)
    assert not solve.condition < _GAUGE_CORRECTION_MAX_CONDITION
    np.testing.assert_array_equal(U.getArray(), before)
