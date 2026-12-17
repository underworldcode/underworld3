"""A user expression cannot take a name that Underworld3's own expressions hold (#1407).

Named expressions are registered by name: ``uw.expression(name, ...)`` with a name
already registered returns that expression and sets its value. Two names are held by
Underworld3 itself:

- ``t``, the model time that every mesh's ``mesh.t`` reads;
- ``\\varepsilon``, ``uw.maths.functions.vanishing``, the small value that keeps
  denominators finite in regularised forms.

A user expression called ``t`` used to become the model time and set it (a constant
of 3.0 made every time-dependent condition read time 3.0), and one called
``\\varepsilon`` used to set the regulariser. Both are refused now, naming the clash,
and leave the library's expression as it was. A user name registered again by the
user still returns the same expression with its new value, as before.

The baselines are exact: the model time and the regulariser keep their values to the
bit, and the refusal names the clash.
"""

import pytest
import sympy

import underworld3 as uw
from underworld3.function.expressions import UWexpression

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]


def _box():
    return uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.5)


def test_a_user_expression_named_t_is_refused_and_leaves_the_model_time():
    mesh = _box()
    time_before = uw.unwrap(mesh.t)
    with pytest.raises(ValueError, match=r"'t'.*model time"):
        uw.expression(r"t", 3.0, "a user constant that happens to be called t")
    assert uw.unwrap(mesh.t) == time_before


def test_a_user_expression_named_varepsilon_is_refused_and_leaves_the_regulariser():
    vanishing = uw.maths.functions.vanishing
    value_before = uw.unwrap(vanishing)
    with pytest.raises(ValueError, match=r"varepsilon"):
        uw.expression(r"\varepsilon", 2.5, "a user's strain rate")
    assert uw.unwrap(vanishing) == value_before
    assert value_before == sympy.Float(1.0e-18)


def test_a_mesh_does_not_take_over_a_user_expression_named_t(monkeypatch):
    """A user ``t`` made before any mesh holds the name; building a mesh then refuses
    rather than turning the user's expression into the model time."""
    monkeypatch.delitem(UWexpression._expr_names, "t", raising=False)
    user_t = uw.expression(r"t", 3.0, "a user constant made before any mesh")
    with pytest.raises(ValueError, match=r"'t'"):
        _box()
    assert uw.unwrap(user_t) == 3.0


def test_every_mesh_reads_the_same_model_time():
    first, second = _box(), _box()
    assert first.t is second.t


def test_a_user_name_registered_again_is_the_same_expression_with_its_new_value():
    k1 = uw.expression(r"k_{1407}", 1.0, "a user coefficient")
    k2 = uw.expression(r"k_{1407}", 2.0, "the same coefficient, set again")
    assert k2 is k1
    assert uw.unwrap(k1) == 2.0


def _round_trips():
    import copy
    import pickle

    return {"copy": copy.copy, "deepcopy": copy.deepcopy,
            "pickle": lambda obj: pickle.loads(pickle.dumps(obj))}


@pytest.mark.parametrize("how", ["copy", "deepcopy", "pickle"])
def test_copying_or_pickling_an_owned_expression_returns_it(how):
    """Copying or pickling the model time or the regulariser rebuilds the expression by
    name. That rebuild is the library's own, so it returns the library's expression, as
    it did before names were owned; it is not a user taking the name."""
    from underworld3.maths.functions import vanishing

    mesh = _box()
    round_trip = _round_trips()[how]
    assert round_trip(vanishing) is vanishing
    assert round_trip(mesh.t) is mesh.t


@pytest.mark.parametrize("how", ["copy", "deepcopy", "pickle"])
def test_copying_or_pickling_an_expression_holding_owned_names_keeps_its_value(how):
    """An expression that holds both (the regulariser sits in the visco-elastic
    relaxation factor, the history weights and the coordinate transforms) copies and
    pickles with the same value, and a user expression named t is still refused."""
    from underworld3.maths.functions import vanishing

    mesh = _box()
    expr = 2 * vanishing + mesh.t
    out = _round_trips()[how](expr)
    assert float(uw.unwrap(out)) == float(uw.unwrap(expr))
    with pytest.raises(ValueError, match=r"'t'.*model time"):
        uw.expression(r"t", 3.0, "a user constant that happens to be called t")
