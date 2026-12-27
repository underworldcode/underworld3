r"""A slice's fill() converts a value with units, as an assignment does.

Without reference quantities a slice of a variable's ``.array`` is a view of the
stored numbers, and ``fill`` wrote the value's magnitude as it was: on a 1/s
variable ``fill(2 1/ms)`` stored 2 (an assignment stores 2000), and ``fill(2 m)``
was taken without a word (an assignment refuses it). ``fill`` now converts and
refuses as the assignment does. With reference quantities a slice is a converted
copy and a write into it is refused, as before.
"""
import numpy as np
import pytest
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

q = uw.quantity


@pytest.fixture(params=["no-references", "references"])
def variable(request):
    uw.reset_default_model()
    strict = uw.is_strict_units_active()
    if request.param == "references":
        uw.get_default_model().set_reference_quantities(
            length=q(1, "km"), time=q(1, "s"), mass=q(1, "kg"), temperature=q(1000, "K"))
    else:
        uw.use_strict_units(False)
    mesh = uw.meshing.StructuredQuadBox(elementRes=(3, 3))
    S = uw.discretisation.MeshVariable(f"S_fill_{request.param[:2]}", mesh, 1, degree=1,
                                       units="1/s")
    S.array[...] = q(1, "1/s")
    yield request.param, S
    uw.use_strict_units(strict)
    uw.reset_default_model()


def _shown(S, rows=slice(0, 2)):
    return np.asarray(S.array[rows].to("1/s")).ravel()


@pytest.mark.parametrize("value, expected", [
    (q(2, "1/s"), 2.0),
    (q(2, "1/ms"), 2000.0),
    (q(120, "1/min"), 2.0),
], ids=["own-units", "mixed-units", "per-minute"])
def test_a_slice_fill_converts_a_value_with_units(variable, value, expected):
    mode, S = variable
    if mode == "references":
        with pytest.raises(ValueError, match="write through the variable"):
            S.array[0:2].fill(value)
        return
    S.array[0:2].fill(value)
    assert np.allclose(_shown(S), expected)
    assert np.allclose(_shown(S, slice(2, None)), 1.0)     # the rest untouched
    S.array[0:2] = value                                     # the assignment agrees
    assert np.allclose(_shown(S), expected)


def test_a_slice_fill_refuses_a_different_dimension(variable):
    mode, S = variable
    match = "write through the variable" if mode == "references" else "cannot write a value in"
    with pytest.raises(ValueError, match=match):
        S.array[0:2].fill(q(2, "m"))
    assert np.allclose(_shown(S), 1.0)


def test_a_slice_fill_with_a_plain_number_is_as_before(variable):
    mode, S = variable
    if mode == "references":
        with pytest.raises(ValueError, match="write through the variable"):
            S.array[0:2].fill(2.0)
        return
    S.array[0:2].fill(2.0)
    assert np.allclose(_shown(S), 2.0)
