r"""global_evaluate of a bare named expression with a LaTeX name (#1405).

``uw.function.global_evaluate(e)`` of a ``UWexpression`` whose name is a LaTeX
string, such as ``ViscoPlasticFlowModel._strainrate_inv_II`` (``\dot\varepsilon_{II}``),
raised a SyntaxError inside the lambdified source: the expression reads mesh
variables, so it was passed on as given, and the symbol's LaTeX name was
printed into the generated Python. ``evaluate(e)``, ``global_evaluate(e.sym)``
and ``global_evaluate(uw.unwrap(e))`` worked. It is now unwrapped as evaluate
unwraps it, and gives evaluate's values.
"""
import numpy as np
import pytest
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

_POINTS = np.array([[0.5, 0.5], [0.25, 0.75], [0.8, 0.3]])


@pytest.fixture
def mesh():
    uw.reset_default_model()
    yield uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                            cellSize=0.25)
    uw.reset_default_model()


def _values(result):
    return np.asarray(getattr(result, "magnitude", result), dtype=float).ravel()


def test_a_constitutive_model_expression(mesh):
    """The strain-rate invariant of a simple shear u = (y, 0) is 1/2."""
    stokes = uw.systems.Stokes(mesh)
    stokes.constitutive_model = uw.constitutive_models.ViscoPlasticFlowModel
    cm = stokes.constitutive_model
    cm.Parameters.shear_viscosity_0 = 1.0
    cm.Parameters.yield_stress = 1.0
    u = stokes.Unknowns.u
    u.data[:, 0] = np.asarray(u.coords)[:, 1]
    u.data[:, 1] = 0.0
    e = cm._strainrate_inv_II
    assert "\\" in str(e)                              # a LaTeX name
    got = _values(uw.function.global_evaluate(e, _POINTS))
    assert got == pytest.approx(_values(uw.function.evaluate(e, _POINTS)), rel=1e-10)
    assert got == pytest.approx(_values(uw.function.global_evaluate(e.sym, _POINTS)),
                                rel=1e-10)
    assert got == pytest.approx(0.5, rel=1e-6)


def test_a_user_named_latex_expression(mesh):
    T = uw.discretisation.MeshVariable("T_ln", mesh, 1, degree=1)
    T.data[:, 0] = np.asarray(T.coords)[:, 0]          # T = x, exact at degree 1
    e = uw.expression(r"\phi_{\mathrm{a}}", 2 * T.sym[0], "twice T")
    got = _values(uw.function.global_evaluate(e, _POINTS))
    assert got == pytest.approx(_values(uw.function.evaluate(e, _POINTS)), rel=1e-10)
    assert got == pytest.approx(2 * _POINTS[:, 0], rel=1e-10)
