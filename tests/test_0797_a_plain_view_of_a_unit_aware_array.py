r"""``a.view(np.ndarray)`` of a unit-aware array is a plain array (#1328).

The override of ``view`` wrapped every view back into a UnitAwareArray, also the
plain one asked for with ``a.view(np.ndarray)``. ``UnitAwareArray.to`` hands that
view to pint, whose offset conversion (kelvin to degC) subtracts 273.15 from it,
and a unit-checked array refused a dimensionless scalar: ``T.array`` on a degC
field raised with scaling on.
"""
import numpy as np
import pytest
import underworld3 as uw
from underworld3.utilities.unit_aware_array import UnitAwareArray

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]


def test_a_view_as_ndarray_is_plain():
    a = UnitAwareArray(np.array([300.0, 310.0]), units="kelvin")
    v = a.view(np.ndarray)
    assert type(v) is np.ndarray
    assert type(a.view(type=np.ndarray)) is np.ndarray
    assert isinstance(a.view(), UnitAwareArray) and str(a.view().units) == "kelvin"
    assert a.view(np.float64).dtype == np.float64        # a dtype is still a dtype
    ints = UnitAwareArray(np.array([1, 2, 3]), units="meter")
    plain = ints.view(np.ndarray)
    assert type(plain) is np.ndarray and plain.dtype == ints.dtype
    assert np.array_equal(plain, [1, 2, 3])               # not reinterpreted
    assert np.allclose(np.asarray(ints.to("mm")), [1000, 2000, 3000])


def test_kelvin_converts_to_celsius():
    a = UnitAwareArray(np.array([300.0, 310.0]), units="kelvin")
    assert np.allclose(np.asarray(a.to("degC")), [26.85, 36.85])


def test_a_field_given_celsius_reads_its_array_in_celsius_with_scaling_on():
    uw.reset_default_model()
    uw.get_default_model().set_reference_quantities(
        length=uw.quantity(1000, "m"), time=uw.quantity(1, "day"),
        mass=uw.quantity(1000, "kg"), temperature=uw.quantity(1000, "K"))
    try:
        mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2), minCoords=(0.0, 0.0),
                                            maxCoords=(1.0, 1.0))
        T = uw.discretisation.MeshVariable("T_c97", mesh, 1, degree=1, units="K")
        T.array[...] = uw.quantity(20, "degC")
        values = np.asarray(T.array.to("degC"), dtype=float).reshape(-1)
        assert np.allclose(values, 20.0)
        assert np.allclose(np.asarray(T.array, dtype=float).reshape(-1), 293.15)
    finally:
        uw.reset_default_model()


@pytest.mark.parametrize("dtype", [np.int64, np.float32, np.float64])
def test_view_copy_and_to_keep_the_values_of_any_dtype(dtype):
    """A plain view, a copy and a conversion keep the values for every dtype: an
    int64 array's view was reinterpreted as float64 ([4.9e-324, ...])."""
    a = UnitAwareArray(np.array([1, 2, 3], dtype=dtype), units="meter")
    plain = a.view(np.ndarray)
    assert type(plain) is np.ndarray and plain.dtype == dtype
    assert np.array_equal(plain, [1, 2, 3])
    by_type = a.view(type=np.ndarray)                    # the keyword form, too
    assert by_type.dtype == dtype and np.array_equal(np.asarray(by_type), [1, 2, 3])
    c = a.copy()
    assert c.dtype == dtype and np.array_equal(np.asarray(c), [1, 2, 3])
    assert str(c.units) == "meter"
    assert np.allclose(np.asarray(a.to("mm")), [1000, 2000, 3000])


@pytest.mark.parametrize("units, value", [("degC", 20.0), ("degF", 68.0)])
@pytest.mark.parametrize("references", [True, False],
                         ids=["with references", "without references"])
def test_a_field_given_an_offset_temperature_reads_its_array(units, value, references):
    """A field in K given a temperature in degC or degF reads it back in that
    unit. With reference quantities (scaling on) and without them (SI;
    reference quantities with scaling off is refused)."""
    uw.reset_default_model()
    strict = uw.is_strict_units_active()
    if references:
        uw.get_default_model().set_reference_quantities(
            length=uw.quantity(1000, "m"), time=uw.quantity(1, "day"),
            mass=uw.quantity(1000, "kg"), temperature=uw.quantity(1000, "K"))
    else:
        uw.use_strict_units(False)      # a field with units without references
    try:
        mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2), minCoords=(0.0, 0.0),
                                            maxCoords=(1.0, 1.0))
        T = uw.discretisation.MeshVariable(f"T_{units}97", mesh, 1, degree=1, units="K")
        T.array[...] = uw.quantity(value, units)
        assert np.allclose(np.asarray(T.array.to(units), dtype=float).reshape(-1), value)
        assert np.allclose(np.asarray(T.array, dtype=float).reshape(-1), 293.15)
    finally:
        uw.reset_default_model()
        uw.use_strict_units(strict)


@pytest.mark.parametrize("dtype", [np.int64, np.float32])
@pytest.mark.parametrize("make", [lambda a: a.view(None, np.ndarray),
                                  lambda a: a.view(type=np.ndarray)],
                         ids=["none-dtype-then-type", "type-keyword"])
def test_a_type_alone_keeps_the_dtype(dtype, make):
    """A type given alone (a None dtype, then the type) keeps the array's dtype:
    an explicit dtype=None reads as float64 in numpy, and reinterpreted an int64
    array's bytes (or raised on float32)."""
    a = UnitAwareArray(np.array([1, 2, 3], dtype=dtype), units="m")
    v = make(a)
    assert type(v) is np.ndarray
    assert v.dtype == dtype
    assert v.tolist() == [1, 2, 3]
