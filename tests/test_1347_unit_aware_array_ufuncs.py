"""Elementwise ufuncs and powers on a UnitAwareArray carry its units (#1333).

np.sqrt, square, cbrt, reciprocal, abs, negative, positive, np.power with a
scalar exponent and the ** operator all returned a plain ndarray: the units
were dropped, so a length's square root or square read as a bare number. The
array now dispatches by ufunc class:

* powers (sqrt, cbrt, square, reciprocal, power or ** with a scalar exponent):
  the units are raised to that power. Offset units (degC) refuse, as pint does;
* sign and magnitude (absolute, fabs, negative, positive): the same units;
* transcendental (exp, log, sin, ...): a dimensionless input only, converted to
  plain numbers first (a ratio of lengths, degrees to radians); anything else
  is refused.

Arithmetic between arrays keeps its own handling; plain ndarrays are not
touched.
"""
import numpy as np
import pytest

import underworld3 as uw
from underworld3.utilities.unit_aware_array import UnitAwareArray

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]


def _ua(values, units):
    return UnitAwareArray(np.asarray(values, dtype=float), units=units)


def _units(x):
    return getattr(x, "units", None)


def _same(units, expected):
    return units is not None and (1 * units).to(expected).magnitude == pytest.approx(1.0)


@pytest.mark.parametrize("op, values, units, expected_values, expected_units", [
    (np.sqrt, [1.0, 4.0, 9.0], "m**2", [1.0, 2.0, 3.0], "m"),
    (np.cbrt, [1.0, 8.0, 27.0], "m**3", [1.0, 2.0, 3.0], "m"),
    (np.square, [1.0, 2.0, 3.0], "m", [1.0, 4.0, 9.0], "m**2"),
    (np.reciprocal, [1.0, 2.0, 4.0], "s", [1.0, 0.5, 0.25], "1/s"),
    (lambda a: np.power(a, 0.5), [1.0, 4.0, 9.0], "m**2", [1.0, 2.0, 3.0], "m"),
    (lambda a: a ** 2, [1.0, 2.0, 3.0], "m/s", [1.0, 4.0, 9.0], "m**2/s**2"),
    (lambda a: a ** 0.5, [4.0, 9.0], "m**2", [2.0, 3.0], "m"),
], ids=["sqrt", "cbrt", "square", "reciprocal", "power-scalar", "pow-operator-2", "pow-operator-half"])
def test_a_power_raises_the_units_to_it(op, values, units, expected_values, expected_units):
    result = op(_ua(values, units))
    assert isinstance(result, UnitAwareArray), type(result)
    assert _same(_units(result), expected_units), _units(result)
    np.testing.assert_allclose(np.asarray(result), expected_values)


@pytest.mark.parametrize("op", [np.abs, np.fabs, np.negative, np.positive,
                                lambda a: -a, lambda a: +a, abs],
                         ids=["abs", "fabs", "negative", "positive", "neg-operator",
                              "pos-operator", "builtin-abs"])
def test_sign_and_magnitude_keep_the_units(op):
    a = _ua([-1.0, 2.0, -3.0], "kg")
    result = op(a)
    assert isinstance(result, UnitAwareArray), type(result)
    assert _same(_units(result), "kg")
    np.testing.assert_allclose(np.asarray(result), op(np.asarray(a)))


def test_a_transcendental_takes_a_dimensionless_input():
    ratio = _ua([1.0, 2.0], "m/km")                     # dimensionless: 0.001, 0.002
    np.testing.assert_allclose(np.asarray(np.exp(ratio)), np.exp([0.001, 0.002]))
    angle = _ua([90.0, 180.0], "degree")
    np.testing.assert_allclose(np.asarray(np.sin(angle)), [1.0, 0.0], atol=1e-12)


@pytest.mark.parametrize("op", [np.exp, np.log, np.sin, np.tanh],
                         ids=["exp", "log", "sin", "tanh"])
def test_a_transcendental_of_a_dimensioned_input_is_refused(op):
    with pytest.raises(ValueError, match="dimensionless"):
        op(_ua([1.0, 2.0], "m"))


@pytest.mark.parametrize("op", [np.sqrt, np.square, lambda a: a ** 2, np.reciprocal],
                         ids=["sqrt", "square", "pow-operator", "reciprocal"])
def test_an_offset_unit_refuses_a_power(op):
    with pytest.raises(ValueError, match="offset"):
        op(_ua([10.0, 20.0], "degC"))


def test_an_exponent_with_units_or_varying_is_refused():
    a = _ua([1.0, 2.0], "m")
    with pytest.raises(ValueError, match="exponent"):
        np.power(a, np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="exponent"):
        2.0 ** a


def test_an_array_without_units_is_left_alone():
    a = UnitAwareArray(np.array([1.0, 4.0]))
    result = np.sqrt(a)
    assert _units(result) is None
    np.testing.assert_allclose(np.asarray(result), [1.0, 2.0])


# Arithmetic between arrays (folded in from the same review): a product or a
# quotient of two arrays with the SAME units took the addition path in
# _check_unit_compatibility and kept the operand's units: m * m gave m, m / m
# gave m.

def test_a_product_of_the_same_units_squares_them():
    a = _ua([1.0, 2.0], "m")
    result = a * _ua([3.0, 4.0], "m")
    assert _same(_units(result), "m**2"), _units(result)
    np.testing.assert_allclose(np.asarray(result), [3.0, 8.0])
    assert _same(_units(a * a), "m**2"), _units(a * a)


def test_a_quotient_of_the_same_units_is_dimensionless():
    result = _ua([3.0, 8.0], "m") / _ua([1.0, 2.0], "m")
    units = _units(result)
    assert units is None or (1 * units).dimensionless, units
    np.testing.assert_allclose(np.asarray(result), [3.0, 4.0])


def test_converted_products_and_quotients_stay_as_they_were():
    k, m = _ua([1.0, 2.0], "km"), _ua([1.0, 2.0], "m")
    product = k * m
    assert _same(_units(product), "km**2"), _units(product)
    np.testing.assert_allclose(np.asarray(product), [0.001, 0.004])
    np.testing.assert_allclose(np.asarray(k / m), [1000.0, 1000.0])


def test_a_matrix_product_multiplies_the_units():
    A, B = _ua(np.eye(2) * 2.0, "m"), _ua(np.ones((2, 2)), "s")
    for result in (A @ B, np.matmul(A, B)):
        assert isinstance(result, UnitAwareArray), type(result)
        assert _same(_units(result), "m*s"), _units(result)
        np.testing.assert_allclose(np.asarray(result), np.full((2, 2), 2.0))
    assert _same(_units(A @ A), "m**2"), _units(A @ A)


def test_a_dot_product_of_two_vectors_keeps_the_units():
    a, b = _ua([1.0, 2.0], "m"), _ua([3.0, 4.0], "s")
    result = np.dot(a, b)
    assert _same(getattr(result, "units", None), "m*s"), result
    assert float(getattr(result, "magnitude", result)) == pytest.approx(11.0)


# --- review round 2 (#1333, widened) ------------------------------------
# NumPy's function forms (np.sum, np.mean, ...) raised TypeError: the array's
# __array_function__ returned NotImplemented for every function outside a short
# list. In-place operators and out= kept the old label. Offset units passed
# through abs and negative. A pint quantity on the left mislabelled the product.

def _q_units(x):
    """The units of an array or a scalar quantity result."""
    return getattr(x, "units", None)


def _q_value(x):
    return np.asarray(getattr(x, "magnitude", x), dtype=float)


@pytest.mark.parametrize("op, expected_value, expected_units", [
    (np.sum, 6.0, "m"),
    (np.mean, 2.0, "m"),
    (np.std, np.std([1.0, 2.0, 3.0]), "m"),
    (np.var, np.var([1.0, 2.0, 3.0]), "m**2"),
    (np.linalg.norm, np.sqrt(14.0), "m"),
    (np.prod, 6.0, "m**3"),
    (np.median, 2.0, "m"),
    (np.max, 3.0, "m"),
    (np.min, 1.0, "m"),
    (np.ptp, 2.0, "m"),
], ids=["sum", "mean", "std", "var", "norm", "prod", "median", "max", "min", "ptp"])
def test_a_reduction_function_carries_the_units(op, expected_value, expected_units):
    result = op(_ua([1.0, 2.0, 3.0], "m"))
    assert _same(_q_units(result), expected_units), (result, _q_units(result))
    assert float(_q_value(result)) == pytest.approx(expected_value)


@pytest.mark.parametrize("op, expected_values, expected_units", [
    (np.cumsum, [1.0, 3.0, 6.0], "m"),
    (np.diff, [1.0, 1.0], "m"),
    (np.sort, [1.0, 2.0, 3.0], "m"),
    (lambda a: np.sum(np.stack([a, a]), axis=0), [2.0, 4.0, 6.0], "m"),
    (lambda a: np.prod(np.stack([a, a]), axis=0), [1.0, 4.0, 9.0], "m**2"),
    (lambda a: np.var(np.stack([a, a]), axis=0), [0.0, 0.0, 0.0], "m**2"),
], ids=["cumsum", "diff", "sort", "sum-axis", "prod-axis", "var-axis"])
def test_an_array_function_carries_the_units(op, expected_values, expected_units):
    result = op(_ua([1.0, 2.0, 3.0], "m"))
    assert isinstance(result, UnitAwareArray), type(result)
    assert _same(_units(result), expected_units), _units(result)
    np.testing.assert_allclose(np.asarray(result), expected_values)


@pytest.mark.parametrize("op, expected_value", [
    (lambda a, b: np.einsum("i,i", a, b), 11.0),
    (np.inner, 11.0),
], ids=["einsum", "inner"])
def test_a_contraction_multiplies_the_units(op, expected_value):
    result = op(_ua([1.0, 2.0], "m"), _ua([3.0, 4.0], "s"))
    assert _same(_q_units(result), "m*s"), (result, _q_units(result))
    assert float(_q_value(result)) == pytest.approx(expected_value)


def test_an_outer_product_and_einsum_to_an_array_multiply_the_units():
    a, b = _ua([1.0, 2.0], "m"), _ua([3.0, 4.0], "s")
    for result in (np.outer(a, b), np.einsum("i,j->ij", a, b)):
        assert isinstance(result, UnitAwareArray), type(result)
        assert _same(_units(result), "m*s"), _units(result)
        np.testing.assert_allclose(np.asarray(result), [[3.0, 4.0], [6.0, 8.0]])


def test_a_cumulative_product_is_refused():
    # each entry has a different power of the units: no single unit to give it
    a = _ua([1.0, 2.0, 3.0], "m")
    for op in (np.cumprod, lambda x: x.cumprod()):
        with pytest.raises(ValueError, match="cumulative product"):
            op(a)


def test_an_index_function_gives_plain_indices():
    a = _ua([3.0, 1.0, 2.0], "m")
    assert int(np.argmax(a)) == 0 and int(np.argmin(a)) == 1
    np.testing.assert_array_equal(np.argsort(a), [1, 2, 0])
    assert _units(np.argsort(a)) is None


def test_an_unhandled_function_is_refused_with_a_way_out():
    # a plain answer from a function that does not know about units reads as a
    # bare number; refuse and name the way to ask for one
    a = _ua([1.0, 2.0, 3.0], "m")
    with pytest.raises(TypeError, match=r"np\.asarray|magnitude"):
        np.gradient(a)


def test_a_function_on_an_array_without_units_runs_as_on_a_plain_array():
    a = UnitAwareArray(np.array([1.0, 2.0, 3.0]))
    assert float(np.sum(a)) == pytest.approx(6.0)
    np.testing.assert_allclose(np.gradient(a), [1.0, 1.0, 1.0])


@pytest.mark.parametrize("name", ["sum", "mean", "std", "var", "prod", "max", "min", "cumsum"])
def test_the_method_form_matches_the_function_form(name):
    a = _ua([1.0, 2.0, 3.0], "m")
    method, function = getattr(a, name)(), getattr(np, name)(a)
    assert _same(_q_units(method), str(_q_units(function))), (method, function)
    np.testing.assert_allclose(_q_value(method), _q_value(function))


# In-place and out=: the result's units, not the target's old label.

def _inplace(op, units="m"):
    a = _ua([1.0, 2.0], units)
    return op(a)


def _pow2(a):
    a **= 2
    return a


def _times_m(a):
    a *= _ua([1.0, 1.0], "m")
    return a


def _over_m(a):
    a /= _ua([1.0, 2.0], "m")
    return a


def _plus_km(a):
    a += _ua([1.0, 1.0], "km")
    return a


def _sqrt_out(a):
    np.sqrt(a, out=a)
    return a


def _multiply_out(a):
    np.multiply(a, a, out=a)
    return a


@pytest.mark.parametrize("op, expected_values, expected_units", [
    (_pow2, [1.0, 4.0], "m**2"),
    (_times_m, [1.0, 2.0], "m**2"),
    (_over_m, [1.0, 1.0], "dimensionless"),
    (_plus_km, [1001.0, 1002.0], "m"),
    (_sqrt_out, [1.0, np.sqrt(2.0)], "m**0.5"),
    (_multiply_out, [1.0, 4.0], "m**2"),
], ids=["ipow", "imul", "idiv", "iadd-km", "sqrt-out", "multiply-out"])
def test_an_in_place_result_carries_the_new_units(op, expected_values, expected_units):
    result = _inplace(op)
    units = _units(result)
    if expected_units == "dimensionless":
        assert units is None or (1 * units).dimensionless, units
    else:
        assert _same(units, expected_units), units
    np.testing.assert_allclose(np.asarray(result), expected_values)


def test_an_in_place_scaling_keeps_the_units():
    a = _ua([1.0, 2.0], "m")
    a *= 2.0
    assert _same(_units(a), "m")
    np.testing.assert_allclose(np.asarray(a), [2.0, 4.0])


# Offset units (degC): a sign or a magnitude of an offset temperature has no
# meaning (pint refuses it on a scalar); the pint error from a product is
# given in our words.

@pytest.mark.parametrize("op", [np.abs, np.fabs, np.negative, lambda a: -a, abs],
                         ids=["abs", "fabs", "negative", "neg-operator", "builtin-abs"])
def test_an_offset_unit_refuses_a_sign_or_magnitude(op):
    with pytest.raises(ValueError, match="offset"):
        op(_ua([-10.0, 20.0], "degC"))


@pytest.mark.parametrize("op", [lambda a, b: a @ b, np.dot, np.inner, np.outer],
                         ids=["matmul", "dot", "inner", "outer"])
def test_an_offset_unit_refuses_a_product_in_our_words(op):
    with pytest.raises(ValueError, match="offset"):
        op(_ua([10.0, 20.0], "degC"), _ua([10.0, 20.0], "degC"))


# Mixed operands and the remaining ufuncs.

def test_a_pint_quantity_on_the_left_multiplies_the_units():
    ureg = uw.scaling.units
    a = _ua([1.0, 2.0], "m")
    product = (2.0 * ureg.m) * a
    assert _same(_q_units(product), "m**2"), _q_units(product)
    np.testing.assert_allclose(_q_value(product), [2.0, 4.0])
    quotient = (2.0 * ureg.s) / a
    assert _same(_q_units(quotient), "s/m"), _q_units(quotient)
    np.testing.assert_allclose(_q_value(quotient), [2.0, 1.0])


def test_a_pint_quantity_on_the_left_adds_in_consistent_units():
    ureg = uw.scaling.units
    total = (1.0 * ureg.km) + _ua([1.0, 2.0], "m")
    np.testing.assert_allclose(_q_value((1 * _q_units(total)).to("m").magnitude
                                        * _q_value(total)), [1001.0, 1002.0])


@pytest.mark.parametrize("op, expected_values", [
    (np.hypot, [5.0, 5.0]),
    (np.maximum, [4.0, 4.0]),
    (np.minimum, [3.0, 3.0]),
], ids=["hypot", "maximum", "minimum"])
def test_a_binary_ufunc_of_the_same_units_keeps_them(op, expected_values):
    result = op(_ua([3.0, 4.0], "m"), _ua([4.0, 3.0], "m"))
    assert isinstance(result, UnitAwareArray), type(result)
    assert _same(_units(result), "m"), _units(result)
    np.testing.assert_allclose(np.sort(np.asarray(result)), np.sort(expected_values))


def test_a_binary_ufunc_of_mixed_units_converts():
    result = np.maximum(_ua([500.0, 2000.0], "m"), _ua([1.0, 1.0], "km"))
    assert _same(_units(result), "m"), _units(result)
    np.testing.assert_allclose(np.asarray(result), [1000.0, 2000.0])
    with pytest.raises(ValueError, match="units"):
        np.hypot(_ua([1.0], "m"), _ua([1.0], "s"))


def test_a_vector_matrix_product_agrees_with_dot():
    a = _ua([1.0, 2.0, 3.0], "m")
    for result in (a @ a, np.matmul(a, a), np.dot(a, a)):
        assert _same(_q_units(result), "m**2"), (type(result), _q_units(result))
        assert float(_q_value(result)) == pytest.approx(14.0)


@pytest.mark.parametrize("join, shape", [(np.stack, (2, 3)), (np.vstack, (2, 3)),
                                         (np.hstack, (6,)), (np.concatenate, (6,))],
                         ids=["stack", "vstack", "hstack", "concatenate"])
def test_a_join_keeps_numpy_shape_and_the_units(join, shape):
    # np.stack, vstack and hstack all concatenated: stack([a, a]) had shape (6,)
    a = _ua([1.0, 2.0, 3.0], "m")
    result = join([a, a])
    assert result.shape == shape and _same(_units(result), "m"), (result.shape, _units(result))


def test_a_product_of_two_arrays_without_units_is_a_plain_product():
    # the units of an array without units (None) were read as the unit "None"
    a, b = UnitAwareArray(np.array([1.0, 2.0])), UnitAwareArray(np.array([3.0, 4.0]))
    np.testing.assert_allclose(np.asarray(a * b), [3.0, 8.0])
    np.testing.assert_allclose(np.asarray(a + b), [4.0, 6.0])


# The arithmetic ufuncs called as functions (np.add, np.multiply, ...) gave a
# plain array where the operators gave units: they now give what the operator
# gives.

@pytest.mark.parametrize("func, op", [
    (np.add, lambda a, b: a + b), (np.subtract, lambda a, b: a - b),
    (np.multiply, lambda a, b: a * b), (np.divide, lambda a, b: a / b),
    (np.true_divide, lambda a, b: a / b),
], ids=["add", "subtract", "multiply", "divide", "true_divide"])
@pytest.mark.parametrize("pair", ["m-km", "m-s", "m-scalar", "plain-m"])
def test_an_arithmetic_ufunc_matches_its_operator(func, op, pair):
    left, right = {
        "m-km": (_ua([1.0, 2.0], "m"), _ua([1.0, 3.0], "km")),
        "m-s": (_ua([1.0, 2.0], "m"), _ua([2.0, 4.0], "s")),
        "m-scalar": (_ua([1.0, 2.0], "m"), 2.0),
        "plain-m": (np.array([1.0, 2.0]), _ua([2.0, 4.0], "m")),
    }[pair]
    try:
        expected = op(left, right)
    except ValueError:
        with pytest.raises(ValueError):
            func(left, right)
        return
    result = func(left, right)
    e_units, r_units = _units(expected), _units(result)
    if e_units is None:
        assert r_units is None or (1 * r_units).dimensionless, r_units
    else:
        assert _same(r_units, str(e_units)), (r_units, e_units)
    np.testing.assert_allclose(np.asarray(result), np.asarray(expected))


def test_an_arithmetic_ufunc_converts_like_the_operator():
    total = np.add(_ua([1.0, 2.0], "m"), _ua([1.0, 1.0], "km"))
    assert _same(_units(total), "m"), _units(total)
    np.testing.assert_allclose(np.asarray(total), [1001.0, 1002.0])


# --- review round 3 ------------------------------------------------------------
# Comparisons with a quantity, offset arithmetic, // and %, the ufunc methods,
# column_stack / dstack, and the shape-only functions.

def _q(value, units):
    return uw.scaling.units.Quantity(value, units)


def test_a_pint_quantity_compares_with_an_array_in_both_directions():
    a = _ua([1.0, 2.0, 3.0], "m")
    two = _q(2.0, "m")
    np.testing.assert_array_equal(two == a, [False, True, False])
    np.testing.assert_array_equal(two < a, [False, False, True])
    np.testing.assert_array_equal(two > a, [True, False, False])
    np.testing.assert_array_equal(a > two, [False, False, True])
    np.testing.assert_array_equal(a <= two, [True, True, False])
    np.testing.assert_array_equal(np.where(a > 1 * a.units, 1, 0), [0, 1, 1])


def test_a_comparison_converts_compatible_units():
    a = _ua([1.0, 2.0, 3.0], "m")
    np.testing.assert_array_equal(a == _q(2000.0, "mm"), [False, True, False])
    np.testing.assert_array_equal(a < _ua([1.0, 1.0, 1.0], "km"), [True, True, True])
    np.testing.assert_array_equal(_q(0.0025, "km") > a, [True, True, False])


def test_a_comparison_of_incompatible_units():
    # numpy's answer for == between things that cannot be equal; an order is refused
    a = _ua([1.0, 2.0], "m")
    np.testing.assert_array_equal(a == _q(2.0, "s"), [False, False])
    np.testing.assert_array_equal(a != _q(2.0, "s"), [True, True])
    with pytest.raises(ValueError, match="units"):
        a < _q(2.0, "s")


def test_a_comparison_with_a_plain_number_reads_it_in_the_array_units():
    a = _ua([1.0, 2.0, 3.0], "m")
    np.testing.assert_array_equal(a > 1.5, [False, True, True])
    np.testing.assert_array_equal(a == 2.0, [False, True, False])


# Offset units follow pint's scalars: a sum of temperatures is refused, a
# difference is a delta, a mean and a maximum are temperatures.

def _degc(values=(10.0, 20.0, 30.0)):
    return _ua(list(values), "degC")


@pytest.mark.parametrize("op", [lambda a, b: a + b, np.add], ids=["operator", "function"])
def test_a_sum_of_two_temperatures_is_refused(op):
    with pytest.raises(ValueError, match="offset"):
        op(_degc(), _degc())


@pytest.mark.parametrize("op", [lambda a, b: a - b, np.subtract], ids=["operator", "function"])
def test_a_difference_of_two_temperatures_is_a_delta(op):
    result = op(_degc((30.0, 40.0)), _degc((10.0, 10.0)))
    assert _same(_units(result), "delta_degC"), _units(result)
    np.testing.assert_allclose(np.asarray(result), [20.0, 30.0])


def test_a_temperature_plus_a_delta_is_a_temperature():
    result = _degc((10.0, 20.0)) + _ua([5.0, 5.0], "delta_degC")
    assert _units(result) == uw.scaling.units.degC, _units(result)
    np.testing.assert_allclose(np.asarray(result), [15.0, 25.0])


@pytest.mark.parametrize("op", [np.sum, np.cumsum, np.var, np.std, np.add.reduce,
                                np.add.accumulate, lambda a: a.sum(), lambda a: a.std()],
                         ids=["sum", "cumsum", "var", "std", "add.reduce", "add.accumulate",
                              "sum-method", "std-method"])
def test_a_sum_of_temperatures_is_refused(op):
    with pytest.raises(ValueError, match="offset"):
        op(_degc())


def test_a_mean_maximum_and_difference_of_temperatures():
    a = _degc()

    def in_degc(q):                     # a scalar quantity may be held in kelvin
        return _q(float(_q_value(q)), _q_units(q)).to("degC").magnitude

    assert in_degc(np.mean(a)) == pytest.approx(20.0)
    assert in_degc(np.max(a)) == pytest.approx(30.0)
    d = np.diff(a)
    assert _same(_units(d), "delta_degC"), _units(d)
    np.testing.assert_allclose(np.asarray(d), [10.0, 10.0])


# Pre-existing, in the same territory.

def test_a_double_negation_keeps_the_units():
    a = _ua([1.0, -2.0], "m")
    assert _same(_units(-(-a)), "m")
    np.testing.assert_allclose(np.asarray(-(-a)), [1.0, -2.0])


def test_an_array_without_units_over_one_with_units_inverts_them():
    result = UnitAwareArray(np.array([2.0, 4.0])) / _ua([1.0, 2.0], "m")
    assert _same(_units(result), "1/m"), _units(result)
    np.testing.assert_allclose(np.asarray(result), [2.0, 2.0])


def test_floor_division_and_remainder_convert_first():
    m, km = _ua([1.0, 2.0, 3.0], "m"), _ua([1.0, 1.0, 1.0], "km")
    for q in (m // km, np.floor_divide(m, km)):
        assert _units(q) is None or (1 * _units(q)).dimensionless, _units(q)
        np.testing.assert_allclose(np.asarray(q), [0.0, 0.0, 0.0])
    for r in (m % km, np.remainder(m, km), np.fmod(m, km)):
        assert _same(_units(r), "m"), _units(r)
        np.testing.assert_allclose(np.asarray(r), [1.0, 2.0, 3.0])
    r = m % 2.0
    assert _same(_units(r), "m")
    np.testing.assert_allclose(np.asarray(r), [1.0, 0.0, 1.0])
    s = _ua([1.0, 1.0, 1.0], "s")
    for op in (lambda: m // s, lambda: m % s):
        with pytest.raises(ValueError, match="units"):
            op()


def test_the_ufunc_methods_carry_the_units():
    a = _ua([1.0, 2.0, 3.0], "m")
    total = np.add.reduce(a)
    assert _same(_q_units(total), "m") and float(_q_value(total)) == pytest.approx(6.0)
    assert _same(_q_units(np.maximum.reduce(a)), "m")
    product = np.multiply.reduce(a)
    assert _same(_q_units(product), "m**3") and float(_q_value(product)) == pytest.approx(6.0)
    running = np.add.accumulate(a)
    assert _same(_units(running), "m")
    np.testing.assert_allclose(np.asarray(running), [1.0, 3.0, 6.0])
    outer = np.multiply.outer(a, _ua([1.0, 2.0], "s"))
    assert _same(_units(outer), "m*s") and outer.shape == (3, 2)
    with pytest.raises(ValueError, match="cumulative product"):
        np.multiply.accumulate(a)


@pytest.mark.parametrize("join, shape", [(np.column_stack, (3, 2)), (np.dstack, (1, 3, 2))],
                         ids=["column_stack", "dstack"])
def test_column_stack_and_dstack_keep_the_units(join, shape):
    a = _ua([1.0, 2.0, 3.0], "m")
    result = join([a, a])
    assert result.shape == shape and _same(_units(result), "m"), (result.shape, _units(result))
    with pytest.raises(ValueError, match="units"):
        join([a, _ua([1.0, 2.0, 3.0], "s")])


@pytest.mark.parametrize("op, shape", [
    (lambda a: np.reshape(a, (3, 2)), (3, 2)),
    (np.copy, (2, 3)),
    (np.transpose, (3, 2)),
    (lambda a: np.squeeze(a[None]), (2, 3)),
    (np.ravel, (6,)),
    (lambda a: np.swapaxes(a, 0, 1), (3, 2)),
    (lambda a: np.expand_dims(a, 0), (1, 2, 3)),
    (lambda a: np.concatenate([a, a]), (4, 3)),
], ids=["reshape", "copy", "transpose", "squeeze", "ravel", "swapaxes", "expand_dims",
        "concatenate"])
def test_a_shape_function_keeps_the_units(op, shape):
    a = _ua(np.arange(6.0).reshape(2, 3), "m")
    result = op(a)
    assert isinstance(result, UnitAwareArray) and result.shape == shape, (type(result), np.shape(result))
    assert _same(_units(result), "m"), _units(result)
    np.testing.assert_allclose(np.sort(np.asarray(result).ravel()),
                               np.sort(np.tile(np.arange(6.0), result.size // 6)))


# A uw quantity on the left: + and - gave a UWQuantity holding an array, / of
# the same units raised, where * gave an array. Every operator now gives what
# the array on the right gives: an array with units.

@pytest.mark.parametrize("op, q_units, expected_values, expected_units", [
    (lambda q, a: q + a, "m", [3.0, 4.0, 5.0], "m"),
    (lambda q, a: q - a, "m", [1.0, 0.0, -1.0], "m"),
    (lambda q, a: q * a, "m", [2.0, 4.0, 6.0], "m**2"),
    (lambda q, a: q / a, "s", [2.0, 1.0, 2.0 / 3.0], "s/m"),
    (lambda q, a: q + a, "km", [2001.0, 2002.0, 2003.0], "m"),
], ids=["add", "subtract", "multiply", "divide", "add-km"])
def test_a_uw_quantity_on_the_left_gives_an_array(op, q_units, expected_values, expected_units):
    q, a = uw.function.quantity(2.0, q_units), _ua([1.0, 2.0, 3.0], "m")
    result = op(q, a)
    assert isinstance(result, UnitAwareArray), type(result)
    values = _q(np.asarray(result), _units(result)).to(expected_units).magnitude
    np.testing.assert_allclose(values, expected_values)


def test_a_uw_quantity_over_an_array_in_the_same_units_is_dimensionless():
    result = uw.function.quantity(2.0, "m") / _ua([1.0, 2.0, 4.0], "m")
    units = _units(result)
    assert units is None or (1 * units).dimensionless, units
    np.testing.assert_allclose(np.asarray(result), [2.0, 1.0, 0.5])


def test_a_uw_quantity_on_the_left_of_an_incompatible_sum_is_refused():
    with pytest.raises(ValueError):
        uw.function.quantity(2.0, "s") + _ua([1.0, 2.0], "m")


# An offset temperature with a delta or with kelvin, + and - both ways, in
# degC and degF: the answer is pint's on scalars. A delta moves a temperature;
# kelvin is pint's absolute temperature, so degC + K is refused (a sum of two
# temperatures) and degC - K is their difference, a delta. Before, the kelvin
# were converted to degC as a point and added: 20 degC + 10 K gave -243.15.

_OTHERS = {
    "array": lambda v, u: _ua([v, v], u),
    "pint": lambda v, u: _q(v, u),
    "uw-quantity": lambda v, u: uw.function.quantity(v, u),
}


@pytest.mark.parametrize("kind", list(_OTHERS))
@pytest.mark.parametrize("base, other_units", [
    ("degC", "delta_degC"), ("degC", "K"), ("degF", "delta_degF"), ("degF", "K"),
    ("degF", "delta_degC")])
@pytest.mark.parametrize("op", ["a+b", "a-b", "b+a", "b-a"])
def test_offset_arithmetic_gives_pints_answer(kind, base, other_units, op):
    import operator
    apply = {"a+b": lambda a, b: a + b, "a-b": lambda a, b: a - b,
             "b+a": lambda a, b: b + a, "b-a": lambda a, b: b - a}[op]
    try:
        expected = apply(_q(20.0, base), _q(10.0, other_units))
    except Exception:
        expected = None
    # Two combinations depart from pint (the rule of uw.quantity, #1376):
    # a point less an absolute temperature (a - b with b in K) means a step
    # down, where pint reads K as absolute; a difference less a point (b - a
    # with b a delta) is not a temperature on any scale. Both are refused.
    departs = ((op == "a-b" and other_units == "K")
               or (op == "b-a" and other_units.startswith("delta_")))
    a, b = _ua([20.0, 20.0], base), _OTHERS[kind](10.0, other_units)
    if expected is None or departs:
        with pytest.raises(ValueError):
            apply(a, b)
        return
    result = apply(a, b)
    assert isinstance(result, UnitAwareArray), type(result)
    got = _q(np.asarray(result), _units(result)).to(expected.units).magnitude
    np.testing.assert_allclose(got, [expected.magnitude] * 2)
    assert _q(1.0, _units(result)).dimensionality == expected.dimensionality


# --- full pass ---------------------------------------------------------------
# A scale of an offset temperature, temperature scales compared, divmod,
# ufunc.at and reduceat, a uw quantity in degC on the left, km // m.

@pytest.mark.parametrize("op", [
    lambda a: a * 2, lambda a: 2 * a, lambda a: a / 2, lambda a: a // 2,
    lambda a: np.multiply(a, 2), lambda a: np.divide(a, 2),
], ids=["mul", "rmul", "div", "floordiv", "np.multiply", "np.divide"])
def test_a_scale_of_an_offset_temperature_is_refused(op):
    # pint refuses 20 degC * 2: the answer depends on the scale's zero
    with pytest.raises(ValueError, match="offset"):
        op(_degc())


def _imul(a):
    a *= 2


def _idiv(a):
    a /= 2


def _multiply_into(a):
    np.multiply(a, 2, out=a)


@pytest.mark.parametrize("op", [_imul, _idiv, _multiply_into], ids=["imul", "idiv", "multiply-out"])
def test_an_in_place_scale_of_an_offset_temperature_is_refused_and_leaves_it(op):
    a = _degc()
    with pytest.raises(ValueError, match="offset"):
        op(a)
    np.testing.assert_allclose(np.asarray(a), [10.0, 20.0, 30.0])
    assert _units(a) == uw.scaling.units.degC


def test_a_scale_of_a_temperature_difference_is_accepted():
    d = _ua([1.0, 2.0, 3.0], "delta_degC")
    result = d * 2
    assert _same(_units(result), "delta_degC")
    np.testing.assert_allclose(np.asarray(result), [2.0, 4.0, 6.0])
    d *= 2
    np.testing.assert_allclose(np.asarray(d), [2.0, 4.0, 6.0])


@pytest.fixture
def _units_model():
    model = uw.get_default_model()
    model.set_reference_quantities(
        length=uw.quantity(10, "km"), viscosity=uw.quantity(1e21, "Pa*s"),
        velocity=uw.quantity(10, "mm/yr"))
    yield model
    uw.reset_default_model()


def test_a_scale_of_a_celsius_field_in_place_is_refused(_units_model):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.5)
    C = uw.discretisation.MeshVariable("C_1347", mesh, 1, degree=1, units="degC")
    C.array[...] = uw.quantity(20.0, "degC")
    with pytest.raises(ValueError, match="offset"):
        C.array[...] *= 2
    values = np.asarray(C.array[...].to("degC") if hasattr(C.array[...], "to") else C.array[...])
    np.testing.assert_allclose(values, 20.0)


def test_temperature_scales_compare_after_conversion():
    c = _ua([-10.0, 20.0, 30.0], "degC")
    f = _ua([50.0, 68.0, 86.0], "degF")                  # 10, 20, 30 degC
    np.testing.assert_array_equal(c < f, [True, False, False])
    np.testing.assert_array_equal(c == f, [False, True, True])
    np.testing.assert_array_equal(c >= f, [False, True, True])
    np.testing.assert_array_equal(f > c, [True, False, False])
    np.testing.assert_array_equal(c != f, [True, False, False])


def test_a_conversion_does_not_change_exact_comparisons_of_lengths():
    m, km = _ua([999.0, 1000.0, 1001.0], "m"), _ua([1.0, 1.0, 1.0], "km")
    np.testing.assert_array_equal(m < km, [True, False, False])
    np.testing.assert_array_equal(m == km, [False, True, False])
    np.testing.assert_array_equal(m > km, [False, False, True])


def test_divmod_converts_first():
    m, km = _ua([1.0, 2.0, 3.0], "m"), _ua([1.0, 1.0, 1.0], "km")
    q, r = np.divmod(m, km)
    assert _units(q) is None or (1 * _units(q)).dimensionless, _units(q)
    np.testing.assert_allclose(np.asarray(q), [0.0, 0.0, 0.0])
    assert _same(_units(r), "m"), _units(r)
    np.testing.assert_allclose(np.asarray(r), [1.0, 2.0, 3.0])
    q, r = divmod(_ua([2500.0], "m"), km[:1])
    np.testing.assert_allclose(np.asarray(q), [2.0])
    np.testing.assert_allclose(np.asarray(r), [500.0])
    with pytest.raises(ValueError, match="units"):
        np.divmod(m, _ua([1.0, 1.0, 1.0], "s"))


def test_floor_division_of_an_integral_ratio_is_exact():
    # km // m was floored in km after a conversion: 999, 499, 333
    km, m = _ua([1.0, 2.0, 3.0], "km"), _ua([1.0, 4.0, 9.0], "m")
    np.testing.assert_allclose(np.asarray(km // m), [1000.0, 500.0, 333.0])
    np.testing.assert_allclose(np.asarray(np.floor_divide(km, m)), [1000.0, 500.0, 333.0])
    r = km % m
    assert _same(_units(r), "km"), _units(r)
    np.testing.assert_allclose(np.asarray(r), [0.0, 0.0, 0.003], atol=1e-12)   # 3000 % 9 = 3 m


def test_ufunc_at_converts_or_refuses_in_our_words():
    a = _ua([1.0, 2.0, 3.0], "m")
    np.add.at(a, [0], _q(1.0, "km"))
    np.testing.assert_allclose(np.asarray(a), [1001.0, 2.0, 3.0])
    assert _same(_units(a), "m")
    np.subtract.at(a, [1], _ua([1.0], "m"))
    np.testing.assert_allclose(np.asarray(a), [1001.0, 1.0, 3.0])
    np.maximum.at(a, [2], _q(0.01, "km"))
    np.testing.assert_allclose(np.asarray(a), [1001.0, 1.0, 10.0])
    for op in (lambda: np.add.at(a, [0], 1.0),                # a plain number into metres
               lambda: np.add.at(a, [0], _q(1.0, "s")),
               lambda: np.multiply.at(a, [0], _q(2.0, "m"))):  # the units would change in one entry
        with pytest.raises(ValueError, match="units"):
            op()
    np.testing.assert_allclose(np.asarray(a), [1001.0, 1.0, 10.0])
    t = _degc()
    np.add.at(t, [0], _q(5.0, "delta_degC"))
    np.testing.assert_allclose(np.asarray(t), [15.0, 20.0, 30.0])
    with pytest.raises(ValueError, match="offset"):
        np.add.at(t, [0], _q(5.0, "degC"))


def test_reduceat_carries_the_units():
    a = _ua([1.0, 2.0, 3.0, 4.0], "m")
    result = np.add.reduceat(a, [0, 2])
    assert _same(_units(result), "m"), _units(result)
    np.testing.assert_allclose(np.asarray(result), [3.0, 7.0])
    np.testing.assert_allclose(np.asarray(np.maximum.reduceat(a, [0, 2])), [2.0, 4.0])
    with pytest.raises(ValueError, match="factors"):
        np.multiply.reduceat(a, [0, 2])


def test_a_uw_quantity_in_degc_on_the_left_of_a_difference_gives_a_delta():
    # it was labelled kelvin: the uw quantity holds 5 degC as 278.15 K
    result = uw.function.quantity(5.0, "degC") - _degc()
    assert _units(result) == uw.scaling.units.delta_degC, _units(result)
    np.testing.assert_allclose(np.asarray(result), [-5.0, -15.0, -25.0])
    back = _degc() - uw.function.quantity(5.0, "degC")
    assert _units(back) == uw.scaling.units.delta_degC, _units(back)
    np.testing.assert_allclose(np.asarray(back), [5.0, 15.0, 25.0])


def test_non_finite_values_compare_exactly_across_units():
    # the conversion tolerance took inf - inf = nan: inf m > 1 km read False
    inf, nan = np.inf, np.nan
    m = _ua([inf, -inf, inf, nan, 5.0], "m")
    km = _ua([1.0, 1.0, inf, nan, inf], "km")
    np.testing.assert_array_equal(m > km, [True, False, False, False, False])
    np.testing.assert_array_equal(m < km, [False, True, False, False, True])
    np.testing.assert_array_equal(m == km, [False, False, True, False, False])
    np.testing.assert_array_equal(m != km, [True, True, False, True, True])
    np.testing.assert_array_equal(m >= km, [True, False, True, False, False])
    c, f = _ua([inf, -inf], "degC"), _ua([inf, -inf], "degF")
    np.testing.assert_array_equal(c == f, [True, True])
    np.testing.assert_array_equal(c > f, [False, False])
