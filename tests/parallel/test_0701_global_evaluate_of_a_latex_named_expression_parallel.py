r"""global_evaluate of a bare named expression with a LaTeX name, in parallel (#1405).

At np 2 the points are owned by different ranks; each rank asks for all of
them, and the answers agree with the exact values.

    python scripts/mpi_supervisor.py --silence 60 -- mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_0701_global_evaluate_of_a_latex_named_expression_parallel.py
"""
import numpy as np
import pytest
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a,
              pytest.mark.timeout(120, method="thread")]

_POINTS = np.array([[0.1, 0.1], [0.5, 0.5], [0.9, 0.2], [0.2, 0.9]])


@pytest.fixture
def mesh():
    uw.reset_default_model()
    yield uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                            cellSize=0.25)
    uw.reset_default_model()


def _values(result):
    return np.asarray(getattr(result, "magnitude", result), dtype=float).ravel()


@pytest.mark.mpi(min_size=2)
def test_a_constitutive_model_expression(mesh):
    stokes = uw.systems.Stokes(mesh)
    stokes.constitutive_model = uw.constitutive_models.ViscoPlasticFlowModel
    cm = stokes.constitutive_model
    cm.Parameters.shear_viscosity_0 = 1.0
    cm.Parameters.yield_stress = 1.0
    u = stokes.Unknowns.u
    u.data[:, 0] = np.asarray(u.coords)[:, 1]
    u.data[:, 1] = 0.0
    got = _values(uw.function.global_evaluate(cm._strainrate_inv_II, _POINTS))
    assert got == pytest.approx(0.5, rel=1e-6)


@pytest.mark.mpi(min_size=2)
def test_a_user_named_latex_expression(mesh):
    T = uw.discretisation.MeshVariable("T_lnp", mesh, 1, degree=1)
    T.data[:, 0] = np.asarray(T.coords)[:, 0]
    e = uw.expression(r"\phi_{\mathrm{a}}", 2 * T.sym[0], "twice T")
    got = _values(uw.function.global_evaluate(e, _POINTS))
    assert got == pytest.approx(2 * _POINTS[:, 0], rel=1e-10)
