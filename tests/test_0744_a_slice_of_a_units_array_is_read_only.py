r"""A converted slice of a units-aware ``.array`` is read-only (#1332).

With units, ``T.array[:2]`` is a converted copy of the stored numbers, not a
view of them, so ``v = T.array[:2]; v[...] = uw.quantity(800, "K")`` changed the
copy and the write was lost with no error. A held slice is now read-only: a
write into it (setitem, ``np.copyto``, a ufunc with ``out=``) is refused with a
hint to write through the variable, and ``np.asarray`` of it is read-only too,
so nothing is lost silently. Writing through the variable works as before and
converts: ``T.array[:2] = value``, and the augmented forms ``T.array[k] *= 2``
(the in-place operator returns a new array, which Python then stores through
the variable). A copy, or an array computed from a slice, is an ordinary array.
A variable without units keeps numpy's view semantics, and so does a slice that
is the stored numbers themselves: without reference quantities, a field in SI
units (K, m/s) is stored as it is shown, so a write into its slice lands, with
a quantity converted to the field's units and a wrong dimension refused.
"""
import numpy as np
import pytest
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

q = uw.quantity
_HINT = "write through the variable"

# The meshes are 4x4 elements so that every rank holds nodes at up to 4 ranks:
# the checks read each rank's own values, and a 2x2 box leaves two of four
# ranks with none (an empty slice, an IndexError).


@pytest.fixture(params=["with-references", "without-references"])
def units_model(request):
    """Both modes: references set (scaled), and none (values in SI)."""
    uw.reset_default_model()
    strict = uw.is_strict_units_active()
    if request.param == "with-references":
        uw.get_default_model().set_reference_quantities(
            length=q(1000, "km"), time=q(1, "Myr"), mass=q(1e24, "kg"),
            temperature=q(1000, "K"))
    else:
        uw.use_strict_units(False)
    yield uw.meshing.StructuredQuadBox(elementRes=(4, 4), minCoords=(q(0, "km"), q(0, "km")),
                                       maxCoords=(q(1000, "km"), q(1000, "km")))
    uw.use_strict_units(strict)
    uw.reset_default_model()


@pytest.fixture
def scaled_model():
    """With references: every units slice is a converted (scaled) copy."""
    uw.reset_default_model()
    uw.get_default_model().set_reference_quantities(
        length=q(1000, "km"), time=q(1, "Myr"), mass=q(1e24, "kg"),
        temperature=q(1000, "K"))
    yield uw.meshing.StructuredQuadBox(elementRes=(4, 4), minCoords=(q(0, "km"), q(0, "km")),
                                       maxCoords=(q(1000, "km"), q(1000, "km")))
    uw.reset_default_model()


@pytest.fixture
def si_model():
    """Without references: values are stored in SI, so a slice of a field in SI
    units is a view of the stored numbers, and one in other units a converted
    copy."""
    uw.reset_default_model()
    strict = uw.is_strict_units_active()
    uw.use_strict_units(False)
    yield uw.meshing.StructuredQuadBox(elementRes=(4, 4), minCoords=(q(0, "km"), q(0, "km")),
                                       maxCoords=(q(1000, "km"), q(1000, "km")))
    uw.use_strict_units(strict)
    uw.reset_default_model()


def _field(mesh, name, units, value, ncomp=1):
    v = uw.discretisation.MeshVariable(name, mesh, ncomp, degree=1, units=units)
    v.array[...] = value
    return v


def _values(var):
    return np.asarray(var.array, dtype=float).ravel()


def _assert_slice_written(var, n, written, start):
    """``var.array[:n] = x`` was stored as ``written`` (in the variable's units),
    and the other rows kept ``start``.

    A write through the variable is rank-local by local row and is then
    synchronised, so a row that is a ghost copy of a node owned elsewhere takes
    its owner's value. Only the rows this rank owns are checked: owned rows in the
    slice hold ``written``, owned rows outside it hold ``start``. In serial every
    row is owned. Reduced over the ranks (LAND) so they pass or fail together,
    and a rank that dropped its part of the write fails all of them."""
    values = _values(var)
    # which local rows this rank owns (collective); on the wrapped base variable
    owned = np.asarray(getattr(var, "_base_var", var)._owned_row_mask(), dtype=bool)
    inside = np.arange(values.size) < n
    ok = bool(np.all(np.isclose(values[owned & inside], written))
              and np.all(np.isclose(values[owned & ~inside], start)))
    comm = uw.mpi.comm
    checked = comm.allreduce(int(np.count_nonzero(owned & inside)), op=uw.mpi._MPI.SUM)
    assert checked > 0, "no rank owns a row of the slice: nothing was checked"
    assert comm.allreduce(ok, op=uw.mpi._MPI.LAND), "an owned row is not the written or kept value"


# --- a held slice refuses writes, with the hint ---------------------------------


@pytest.mark.parametrize("model, units, start, write, kept", [
    ("scaled_model", "K", q(500, "K"), q(800, "K"), 500.0),
    ("scaled_model", "K", q(20, "degC"), q(30, "degC"), 293.15),     # given in degC
    ("scaled_model", "m/s", q(2, "m/s"), q(5, "m/s"), 2.0),
    ("si_model", "km", q(2, "km"), q(5, "km"), 2.0),
], ids=["references-K", "references-given-degC", "references-m/s", "SI-km"])
def test_a_write_into_a_held_converted_slice_is_refused(request, model, units, start,
                                                        write, kept):
    T = _field(request.getfixturevalue(model), f"T_ro1_{units.replace('/', '_')}",
               units, start)
    v = T.array[:2]
    with pytest.raises(ValueError, match=_HINT):
        v[...] = write
    with pytest.raises(ValueError, match=_HINT):
        v[1:][...] = write                                # a view of the slice
    with pytest.raises(ValueError, match=_HINT):
        v.fill(1.0)
    assert _values(T) == pytest.approx(kept)


def test_copyto_and_an_out_ufunc_into_a_held_slice_are_refused(scaled_model):
    T = _field(scaled_model, "T_ro2", "K", q(500, "K"))
    v = T.array[:2]
    with pytest.raises(ValueError, match=_HINT):
        np.copyto(v, np.asarray(v) * 2)
    with pytest.raises(ValueError, match=_HINT):
        np.copyto(dst=v, src=np.asarray(v) * 2)           # by keyword
    with pytest.raises(ValueError, match=_HINT):
        np.multiply(v, 2, out=v)
    assert _values(T) == pytest.approx(500.0)


def test_a_plain_array_or_a_reshape_of_a_held_slice_is_read_only(scaled_model):
    """np.asarray of the slice shares its buffer, which is read-only: a write
    raises rather than being lost."""
    T = _field(scaled_model, "T_ro3", "K", q(500, "K"))
    plain = np.asarray(T.array[:2])
    with pytest.raises(ValueError):
        plain[0] = 1.0
    reshaped = T.array[:2].reshape(-1)
    with pytest.raises(ValueError, match=_HINT):
        T.array[:2].transpose()[...] = q(1, "K")
    with pytest.raises(ValueError, match=_HINT):
        reshaped[0] = q(1, "K")
    with pytest.raises(ValueError):
        np.asarray(reshaped)[0] = 1.0
    assert _values(T) == pytest.approx(500.0)


# --- without references, a slice of a field in SI units is a view ---------------


@pytest.mark.parametrize("units, start, op, expected", [
    ("K", q(500, "K"), lambda v: v.__imul__(2), 1000.0),
    ("K", q(500, "K"), lambda v: v.__itruediv__(2), 250.0),
    ("K", q(500, "K"), lambda v: v.__iadd__(q(10, "K")), 510.0),
    ("K", q(500, "K"), lambda v: v.__iadd__(q(10000, "mK")), 510.0),
    ("K", q(500, "K"), lambda v: v.__isub__(q(10, "K")), 490.0),
    ("K", q(500, "K"), lambda v: v.__setitem__(Ellipsis, q(800000, "mK")), 800.0),
    ("K", q(500, "K"), lambda v: v.__setitem__(Ellipsis, 800.0), 800.0),
    ("K", q(500, "K"), lambda v: v.fill(800.0), 800.0),
    ("K", q(500, "K"), lambda v: np.multiply(v, 2, out=v), 1000.0),
    ("m/s", q(2, "m/s"), lambda v: v.__imul__(3), 6.0),
    ("m/s", q(2, "m/s"), lambda v: v.__setitem__(Ellipsis, q(100, "cm/s")), 1.0),
    ("m/s", q(2, "m/s"), lambda v: v.__iadd__(q(100, "cm/s")), 3.0),
    ("K", q(20, "degC"), lambda v: v.__setitem__(Ellipsis, q(30, "degC")), 303.15),
], ids=["K-mul", "K-div", "K-add", "K-add-mK", "K-sub", "K-set-mK", "K-set-plain",
        "K-fill", "K-out", "m/s-mul", "m/s-set-cm/s", "m/s-add-cm/s", "K-given-degC"])
def test_a_write_into_a_held_si_slice_lands(si_model, units, start, op, expected):
    """No conversion happened, so the slice is the stored numbers: a write into
    it lands (rank-local), with a quantity converted to the variable's units."""
    T = _field(si_model, f"T_si_{units.replace('/', '_')}", units, start)
    v = T.array[:2]
    op(v)
    assert _values(T)[:2] == pytest.approx(expected)
    assert _values(T)[2:] == pytest.approx(start.magnitude)


def test_a_wrong_dimension_into_a_held_si_slice_is_refused(si_model):
    T = _field(si_model, "T_si_dim", "K", q(500, "K"))
    v = T.array[:2]
    with pytest.raises(Exception, match="(?i)dimension"):
        v[...] = q(1, "m")
    with pytest.raises(Exception, match="(?i)dimension"):
        v += q(1, "m/s")
    with pytest.raises(Exception, match="(?i)units"):
        v *= q(2, "K")                                     # would change its units
    assert _values(T) == pytest.approx(500.0)


# --- writes through the variable work, and convert ------------------------------


@pytest.mark.parametrize("units, start, op, expected", [
    ("K", q(500, "K"), lambda a: a.__imul__(2), 1000.0),
    ("K", q(500, "K"), lambda a: a.__itruediv__(2), 250.0),
    ("K", q(500, "K"), lambda a: a.__iadd__(q(10, "K")), 510.0),
    ("K", q(500, "K"), lambda a: a.__isub__(q(10, "K")), 490.0),
    ("K", q(500, "K"), lambda a: a.__iadd__(q(10000, "mK")), 510.0),
    ("K", q(20, "degC"), lambda a: a.__iadd__(q(10, "delta_degC")), 303.15),
    ("m/s", q(2, "m/s"), lambda a: a.__imul__(3), 6.0),
    ("m/s", q(2, "m/s"), lambda a: a.__iadd__(q(100, "cm/s")), 3.0),
], ids=["K-mul", "K-div", "K-add", "K-sub", "K-add-mK", "K-given-degC-add-a-delta",
        "m/s-mul", "m/s-add-cm/s"])
def test_augmented_assignment_through_the_variable_works(units_model, units, start, op, expected):
    """T.array[k] op= x: the in-place operator returns a new array, which Python
    stores through the variable's own assignment, converting it."""
    T = _field(units_model, f"T_aug_{units.replace('/', '_')}", units, start)
    key = (slice(None), 0, 0)
    T.array[key] = op(T.array[key])                       # what `T.array[key] op= x` does
    assert _values(T) == pytest.approx(expected)


def test_adding_a_temperature_difference_to_a_field_given_degc(units_model):
    # a field in K, given 20 degC, takes a difference and reads 30 degC
    C = _field(units_model, "C_delta", "K", q(20, "degC"))
    C.array[:, 0, 0] += q(10, "delta_degC")
    assert _values(C) == pytest.approx(303.15)
    assert np.asarray(C.array.to("degC"), dtype=float).ravel() == pytest.approx(30.0)


def test_a_power_through_the_variable_is_not_lost(units_model):
    """A units array's ** returns plain numbers (it has no units rule for
    powers). With references, storing them is refused as ambiguous; without,
    plain numbers are SI. Either way nothing is lost or changed silently."""
    T = _field(units_model, "T_pow", "K", q(500, "K"))
    try:
        T.array[:, 0, 0] **= 1
    except ValueError:
        pass
    assert _values(T) == pytest.approx(500.0)


def test_a_wrong_dimension_through_the_variable_is_refused(units_model):
    T = _field(units_model, "T_dim", "K", q(500, "K"))
    with pytest.raises(Exception):
        T.array[:, 0, 0] += q(1, "m")
    with pytest.raises(Exception):
        T.array[:2] = q(1, "m/s")
    assert _values(T) == pytest.approx(500.0)


def test_the_augmented_statement_itself_works(units_model):
    T = _field(units_model, "T_stmt", "K", q(500, "K"))
    T.array[:, 0, 0] *= 2
    T.array[:, 0, 0] += q(1, "K")
    assert _values(T) == pytest.approx(1001.0)


def test_a_slice_assigned_through_the_variable_converts(units_model):
    T = _field(units_model, "T_conv", "K", q(500, "K"))
    T.array[:2] = q(800000, "mK")
    _assert_slice_written(T, 2, 800.0, 500.0)
    C = _field(units_model, "C_conv", "K", q(20, "degC"))
    C.array[:2] = q(30, "degC")
    _assert_slice_written(C, 2, 303.15, 293.15)


# --- copies and results are ordinary arrays --------------------------------------


def test_a_copy_and_a_result_are_writable(units_model):
    T = _field(units_model, "T_cp", "K", q(500, "K"))
    c = T.array[:2].copy()
    c[...] = q(1, "K")
    w = T.array[:2] * 2
    w[0] = q(7, "K")
    assert _values(T) == pytest.approx(500.0)


def test_a_variable_without_units_keeps_its_views():
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(elementRes=(4, 4), minCoords=(0.0, 0.0),
                                        maxCoords=(1.0, 1.0))
    U = uw.discretisation.MeshVariable("U_view", mesh, 1, degree=1)
    U.data[:] = 1.0
    v = U.array[:2]
    v[...] = 5.0
    if uw.mpi.size == 1:
        assert np.asarray(U.data).ravel()[:3] == pytest.approx([5.0, 5.0, 1.0])
    else:
        _assert_slice_written(U, 2, 5.0, 1.0)         # ghost rows take their owner's value
    uw.reset_default_model()
