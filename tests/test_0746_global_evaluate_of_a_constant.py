r"""global_evaluate of an expression of named constants (UNFILED 105).

``uw.function.global_evaluate(uw.expression("c", 3.0), points)`` raised
NameError: the expression went to the evaluator as given, and a named
constant's symbol was not defined where it was lambdified (``evaluate`` reduced
it first). A named quantity failed the same way. An expression that reads no
mesh data now goes as its reduced form; the result is the one ``evaluate``
gives, value and units, with and without reference quantities.
"""
import numpy as np
import pytest
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

q = uw.quantity


def _e(name, value):
    return uw.expression(name, value, name)


@pytest.fixture(params=[False, True], ids=["no-references", "references"])
def model(request):
    uw.reset_default_model()
    if request.param:
        uw.get_default_model().set_reference_quantities(
            length=q(1000, "km"), time=q(1, "Myr"), mass=q(1e24, "kg"),
            temperature=q(1000, "K"))
    yield
    uw.reset_default_model()


@pytest.mark.parametrize("make", [
    lambda: _e("c_ge", 3.0),
    lambda: _e("c2_ge", 3.0) * 2,
    lambda: _e("L_ge", q(2, "km")),
    lambda: _e("v_ge", q(5, "cm/yr")) * _e("t_ge", q(2, "Myr")),
    lambda: _e("outer_ge", _e("inner_ge", q(2, "km"))),
    lambda: q(2, "km"),
], ids=["named-number", "named-number-times-2", "named-km", "velocity-times-time",
        "named-in-named-km", "bare-quantity"])
def test_global_evaluate_matches_evaluate(model, make):
    if uw.get_default_model().has_units():
        mesh = uw.meshing.StructuredQuadBox(
            elementRes=(2, 2), minCoords=(q(0, "km"), q(0, "km")),
            maxCoords=(q(1000, "km"), q(1000, "km")))
        pts = q(np.array([[250.0, 250.0], [750.0, 500.0]]), "km")
    else:
        mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2), minCoords=(0.0, 0.0),
                                            maxCoords=(1.0, 1.0))
        pts = np.array([[0.25, 0.25], [0.75, 0.5]])
    e = make()
    local = uw.function.evaluate(e, pts)
    glob = uw.function.global_evaluate(e, pts)
    assert np.allclose(np.asarray(glob), np.asarray(local))
    assert str(getattr(glob, "units", None)) == str(getattr(local, "units", None))


@pytest.mark.parametrize("make", [
    lambda: _e("pc_ge", q(50, "percent")),
    lambda: _e("rat_ge", q(3, "m")) / _e("len_ge", q(2, "m")),
], ids=["named-percent", "ratio-of-lengths"])
def test_a_dimensionless_result_is_labelled_alike(model, make):
    """global_evaluate labelled a dimensionless result None where evaluate
    labels it dimensionless; the two now agree, value and label."""
    if uw.get_default_model().has_units():
        mesh = uw.meshing.StructuredQuadBox(
            elementRes=(2, 2), minCoords=(q(0, "km"), q(0, "km")),
            maxCoords=(q(1000, "km"), q(1000, "km")))
        pts = q(np.array([[250.0, 250.0]]), "km")
    else:
        mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2), minCoords=(0.0, 0.0),
                                            maxCoords=(1.0, 1.0))
        pts = np.array([[0.25, 0.25]])
    e = make()
    local = uw.function.evaluate(e, pts)
    glob = uw.function.global_evaluate(e, pts)
    assert np.allclose(np.asarray(glob), np.asarray(local))
    assert str(getattr(glob, "units", None)) == str(getattr(local, "units", None))
