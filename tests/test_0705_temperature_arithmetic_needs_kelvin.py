r"""Arithmetic with a temperature needs kelvin.

A temperature given in degC or degF is stored in kelvin, but in arithmetic it was
read in ways that differed by form: a named 1000 degC times a named 3e-5 /K gave
0.0382 (1273.15 K) with no message, the same with plain quantities was refused,
and ``20 degC + 5 delta_degC`` or ``T2 - T1`` followed a set of offset rules.
Now any arithmetic with a degC or degF temperature is refused with one message,
which says what to write: ``uw.quantity(20, "degC").to("K")``, and a temperature
difference in K. That holds for plain quantities, named expressions (when built
and, after a reassignment, when read), arrays, and a reference temperature.
Giving a value in degC, and reading a result with ``.to("degC")``, still work.
"""
import numpy as np
import pytest
import sympy
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

q = uw.quantity
_REFUSED = r'needs kelvin.*\.to\("K"\)'
_POINT = np.array([[0.5, 0.5]])


@pytest.fixture(autouse=True, params=["no-references", "references"])
def model(request):
    uw.reset_default_model()
    if request.param == "references":
        uw.get_default_model().set_reference_quantities(
            length=q(1, "km"), time=q(1, "s"), mass=q(1, "kg"), temperature=q(1000, "K"))
    yield request.param
    uw.reset_default_model()


def _expr(name, value):
    return uw.expression(name, value, name)


# --- plain quantities ----------------------------------------------------------

_PLAIN = {
    "times-a-number": lambda T: T * 2,
    "a-number-times": lambda T: 2 * T,
    "over-a-number": lambda T: T / 2,
    "a-number-over": lambda T: 2 / T,
    "times-a-quantity": lambda T: T * q(3e-5, "1/K"),
    "a-quantity-times": lambda T: q(3e-5, "1/K") * T,
    "squared": lambda T: T ** 2,
    "negated": lambda T: -T,
    "plus-a-difference": lambda T: T + q(5, "delta_degC"),
    "less-a-difference": lambda T: T - q(5, "delta_degC"),
    "plus-kelvin": lambda T: T + q(5, "K"),
    "less-kelvin": lambda T: T - q(300, "K"),
    "less-a-point": lambda T: T - q(10, "degC"),
    "a-point-less": lambda T: q(30, "degC") - T,
    "a-difference-less": lambda T: q(5, "delta_degC") - T,
}


@pytest.mark.parametrize("unit, value", [("degC", 20), ("degF", 68)])
@pytest.mark.parametrize("form", list(_PLAIN))
def test_plain_arithmetic_with_a_degC_or_degF_temperature_is_refused(form, unit, value):
    with pytest.raises(ValueError, match=_REFUSED):
        _PLAIN[form](q(value, unit))


def test_the_message_names_the_temperature_and_its_unit():
    with pytest.raises(ValueError, match=r"20 degree_Celsius"):
        q(20, "degC") * 2


# --- named expressions: refused when built, or when read -------------------------

_NAMED = dict(_PLAIN, **{
    "plus-a-named-difference": lambda T: T + _expr("dT_n", q(5, "delta_degC")),
    "a-named-point-less": lambda T: _expr("T2_n", q(30, "degC")) - T,
    "a-named-kelvin-less": lambda T: _expr("T3_n", q(303.15, "K")) - T,
    "times-a-named-quantity": lambda T: _expr("alpha_n", q(3e-5, "1/K")) * T,
    "arrhenius": lambda T: sympy.exp(_expr("E_n", q(1e5, "J/mol"))
                                     / (_expr("R_n", q(8.314, "J/mol/K")) * T)),
})


@pytest.mark.parametrize("form", list(_NAMED))
def test_named_arithmetic_with_a_degC_temperature_is_refused_when_read(form):
    """Refused when built, or, for a form kept symbolic, when unwrapped."""
    T = _expr(f"T_{form}", q(20, "degC"))
    with pytest.raises(ValueError, match=_REFUSED):
        uw.unwrap(_NAMED[form](T), keep_constants=False)


@pytest.mark.parametrize("form", ["times-a-named-quantity", "negated", "squared",
                                  "a-named-point-less", "arrhenius"])
def test_named_arithmetic_with_a_degC_temperature_is_refused_by_evaluate(form):
    uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                      cellSize=0.5)
    T = _expr(f"Te_{form}", q(20, "degC"))
    with pytest.raises(ValueError, match=_REFUSED):
        uw.function.evaluate(_NAMED[form](T), _POINT)


@pytest.mark.parametrize("form", ["times-a-named-quantity", "negated", "squared",
                                  "a-named-kelvin-less", "arrhenius"])
def test_a_reassignment_to_degC_is_refused_when_read(form):
    """Built with T in kelvin, then T reassigned to a degC temperature: the
    expression already built is refused when it is next read."""
    T = _expr(f"Tr_{form}", q(293.15, "K"))
    e = _NAMED[form](T)
    uw.unwrap(e, keep_constants=False)                  # fine in kelvin
    T.sym = q(20, "degC")
    with pytest.raises(ValueError, match=_REFUSED):
        uw.unwrap(e, keep_constants=False)


def test_a_matrix_of_lone_degC_temperatures_is_read_and_one_in_arithmetic_is_not():
    Tb, Tt = _expr("Tb_m", q(20, "degC")), _expr("Tt_m", q(30, "degC"))
    read = uw.function.evaluate(sympy.Matrix([[Tb, Tt]]), _POINT)
    values = np.asarray(read.to("K").magnitude if hasattr(read, "to") else read).ravel()
    if uw.get_default_model().has_units_active() and not hasattr(read, "to"):
        pytest.fail(f"no units on {read!r}")
    assert np.allclose(values, [293.15, 303.15])
    with pytest.raises(ValueError, match=_REFUSED):
        uw.unwrap(sympy.Matrix([[Tb, 2 * sympy.Symbol("x") * Tt]]), keep_constants=False)


def test_a_named_degC_temperature_alone_is_read():
    """No arithmetic: a named temperature read alone is its kelvin value."""
    T = _expr("T_alone", q(20, "degC"))
    alone = float(uw.unwrap(T, keep_constants=False))
    assert alone == pytest.approx(float(uw.unwrap(_expr("K_alone", q(293.15, "K")),
                                                  keep_constants=False)))


# --- arrays --------------------------------------------------------------------

@pytest.mark.parametrize("make", [
    lambda a: a * 2,
    lambda a: a + q(5, "delta_degC"),
    lambda a: a - q(np.array([10.0, 10.0, 10.0]), "degC"),
    lambda a: a * q(3e-5, "1/K"),
], ids=["times-a-number", "plus-a-difference", "less-a-point", "times-a-quantity"])
def test_arithmetic_with_a_degC_array_is_refused(make):
    with pytest.raises(ValueError, match=_REFUSED):
        make(q(np.array([0.0, 20.0, 100.0]), "degC"))


def test_arithmetic_with_a_degC_unit_aware_array_is_refused():
    from underworld3.utilities.unit_aware_array import UnitAwareArray
    a = UnitAwareArray(np.array([0.0, 20.0]), units="degC")
    for make in (lambda a: a * 2, lambda a: a + 5, lambda a: a - a, lambda a: -a):
        with pytest.raises(ValueError, match=_REFUSED):
            make(a)


# --- a reference temperature -----------------------------------------------------

@pytest.mark.parametrize("unit", ["degC", "degF"])
def test_a_reference_temperature_in_degC_or_degF_is_refused(unit):
    """A scale: 1000 degC silently became 1273.15 K."""
    uw.reset_default_model()
    with pytest.raises(ValueError, match=_REFUSED):
        uw.get_default_model().set_reference_quantities(
            length=q(1, "km"), time=q(1, "s"), mass=q(1, "kg"), temperature=q(1000, unit))


# --- what still works --------------------------------------------------------------

def test_converted_to_kelvin_it_multiplies():
    assert (q(20, "degC").to("K") * q(3e-5, "1/K")).value == pytest.approx(0.0087945)
    assert (q(68, "degF").to("K") * 2).to("K").value == pytest.approx(586.3)
    assert (q(20, "degC").to("K") - q(10, "degC").to("K")).to("K").value == pytest.approx(10.0)


def test_a_named_temperature_converted_to_kelvin_multiplies():
    T = _expr("T_k", q(20, "degC").to("K"))
    assert (T * 2).value == pytest.approx(586.3)
    assert _expr("T_k2", q(20, "degC")).to("K").value == pytest.approx(293.15)


def test_an_array_converted_to_kelvin_multiplies():
    a = q(np.array([0.0, 20.0, 100.0]), "degC").to("K") * 2
    assert np.allclose(np.asarray(a.value), [546.3, 586.3, 746.3])


def test_a_result_reads_in_degC():
    assert q(293.15, "K").to("degC").value == pytest.approx(20.0)
    assert q(20, "degC").to("degC").value == pytest.approx(20.0)


def test_a_difference_in_delta_degC_still_multiplies():
    """Not taught, but pint gives it: a delta_degC is a multiplicative unit."""
    assert (q(5, "delta_degC") * 2).to("K").value == pytest.approx(10.0)


# --- fields are declared in kelvin ---------------------------------------------

_FIELD_REFUSED = r'declare the field in K.*\.to\("K"\).*\.to\("degC"\)'


def _mesh():
    return uw.meshing.StructuredQuadBox(elementRes=(4, 4), minCoords=(0.0, 0.0),
                                        maxCoords=(1.0, 1.0))


@pytest.mark.parametrize("unit", ["degC", "degF", "degree_Celsius"])
def test_a_mesh_variable_in_degC_or_degF_is_refused(unit):
    with pytest.raises(ValueError, match=_FIELD_REFUSED):
        uw.discretisation.MeshVariable(f"Tm_{unit}", _mesh(), 1, units=unit)


@pytest.mark.parametrize("unit", ["degC", "degF"])
def test_a_swarm_variable_in_degC_or_degF_is_refused(unit):
    swarm = uw.swarm.Swarm(_mesh())
    with pytest.raises(ValueError, match=_FIELD_REFUSED):
        swarm.add_variable(f"Ts_{unit}", 1, units=unit)


def test_a_surface_variable_in_degC_is_refused():
    from underworld3.meshing.surfaces import SurfaceVariable
    with pytest.raises(ValueError, match=_FIELD_REFUSED):
        SurfaceVariable("Tsurf", surface=None, units="degC")


def test_setting_a_field_s_units_to_degC_is_refused():
    strict = uw.is_strict_units_active()
    uw.use_strict_units(False)
    try:
        mesh = _mesh()
        T = uw.discretisation.MeshVariable("Tset", mesh, 1, units="K")
        with pytest.raises(ValueError, match=_FIELD_REFUSED):
            T._base_var.units = "degC"      # the public variable has no setter
        s = uw.swarm.Swarm(mesh).add_variable("Tsset", 1, units="K")
        with pytest.raises(ValueError, match=_FIELD_REFUSED):
            s.units = "degF"
    finally:
        uw.use_strict_units(strict)


@pytest.mark.parametrize("named", [False, True], ids=["plain", "named"])
def test_a_degC_boundary_value_on_a_kelvin_field_converts(model, named):
    """A boundary value given in degC on a field in K converts, as before, plain
    or as a named expression."""
    if model == "no-references":
        pytest.skip("a field with units needs reference quantities (strict units)")
    mesh = uw.meshing.StructuredQuadBox(elementRes=(4, 4), minCoords=(0.0, 0.0),
                                        maxCoords=(q(1, "km"), q(1, "km")))
    T = uw.discretisation.MeshVariable(f"Tbc{int(named)}", mesh, 1, degree=1, units="K")
    p = uw.systems.Poisson(mesh, u_Field=T)
    p.constitutive_model = uw.constitutive_models.DiffusionModel
    p.constitutive_model.Parameters.diffusivity = q(1, "m**2/s")
    p.f = 0.0 * q(1, "K/s")
    bottom, top = q(20, "degC"), q(30, "degC")
    if named:
        bottom, top = _expr("Tbot", bottom), _expr("Ttop", top)
    p.add_dirichlet_bc(bottom, "Bottom")
    p.add_dirichlet_bc(top, "Top")
    p.solve()
    values = np.asarray(T.array).ravel()
    from mpi4py import MPI                      # no one rank need hold both walls
    lowest = uw.mpi.comm.allreduce(float(np.min(values, initial=np.inf)), op=MPI.MIN)
    highest = uw.mpi.comm.allreduce(float(np.max(values, initial=-np.inf)), op=MPI.MAX)
    assert np.isclose(lowest, 293.15, atol=1e-6)
    assert np.isclose(highest, 303.15, atol=1e-6)


def test_a_field_saved_in_degC_is_read_in_as_kelvin(model, tmp_path):
    """A file written when a field could be declared in degC stays readable: its
    values are read into a field in K, with one message when they were written
    in degC (with reference quantities). Without reference quantities the values
    were written as the model's numbers, kelvin, under a degC label, and are
    read as they were."""
    import h5py, warnings
    out = uw.mpi.comm.bcast(str(tmp_path), root=0)     # one folder for every rank
    strict = uw.is_strict_units_active()
    uw.use_strict_units(model == "references")
    try:
        mesh = uw.meshing.StructuredQuadBox(elementRes=(4, 4), minCoords=(0.0, 0.0),
                                            maxCoords=(1.0, 1.0))
        T = uw.discretisation.MeshVariable("T", mesh, 1, degree=1, units="K")
        T.array[...] = q(300, "K") if model == "references" else 300.0
        mesh.write_timestep("old", index=0, outputPath=out, meshVars=[T])
        uw.mpi.barrier()
        if uw.mpi.rank == 0:          # as the earlier writer left a degC field
            with h5py.File(f"{out}/old.mesh.T.00000.h5", "r+") as h:
                field = h["fields/T"]
                if model == "references":
                    field[...] = field[()] - 273.15
                    field.attrs["model_to_physical_scale"] = 1000.0 - 273.15
                field.attrs["units"] = "degree_Celsius"
        uw.mpi.barrier()

        mesh2 = uw.discretisation.Mesh(f"{out}/old.mesh.00000.h5")
        T2 = uw.discretisation.MeshVariable("T", mesh2, 1, degree=1, units="K")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            T2.read_timestep("old", "T", 0, outputPath=out)
        said = [w for w in caught if "read in as K" in str(w.message)]
        if model == "references" and uw.mpi.rank == 0:
            assert len(said) == 1, [str(w.message) for w in caught]
        if model == "no-references":
            assert not said
        values = np.asarray(T2.array).ravel()
        assert np.allclose(values, 300.0, atol=1e-9), (values.min(), values.max())
    finally:
        uw.use_strict_units(strict)


# --- one element of a degC array -------------------------------------------------
# One element of an array in degC was a bare number holding the degC magnitude,
# so T.array.to("degC")[0,0,0] * alpha gave 0.0300 for 1000 degC (right: 0.0382,
# from 1273.15 K) with no message; so did .item(), iterating, and evaluate's
# result read in degC. An element is now a 0-d array in degC: arithmetic with it
# is refused like the array's, .to("K") converts it, and it still prints,
# formats, plots and writes as the degC number it is.

_ALPHA = q(3e-5, "1/K")
_ARRAY_REFUSED = r'needs kelvin.*A\.to\("K"\) for an array'


def _degC(values=(20.0, 30.0, 40.0), unit="degC"):
    from underworld3.utilities.unit_aware_array import UnitAwareArray
    return UnitAwareArray(np.array(values), units=unit)


_ELEMENT = {
    "index": lambda A: A[0],
    "item": lambda A: A.item(0),
    "iterate": lambda A: next(iter(A)),
    "negative-index": lambda A: A[-1],
    "flat-index": lambda A: A.flat[0],
    "flat-iterate": lambda A: next(iter(A.flat)),
    "take": lambda A: A.take(0),
}


@pytest.mark.parametrize("unit", ["degC", "degF"])
@pytest.mark.parametrize("take", list(_ELEMENT))
@pytest.mark.parametrize("form", ["times-a-quantity", "a-quantity-times", "times-a-number",
                                  "plus-a-number", "negated"])
def test_arithmetic_with_one_element_of_a_degC_array_is_refused(take, form, unit):
    element = _ELEMENT[take](_degC(unit=unit))
    make = {"times-a-quantity": lambda t: t * _ALPHA, "a-quantity-times": lambda t: _ALPHA * t,
            "times-a-number": lambda t: t * 2, "plus-a-number": lambda t: t + 1,
            "negated": lambda t: -t}[form]
    with pytest.raises(ValueError, match=_REFUSED):
        make(element)


@pytest.mark.parametrize("take", list(_ELEMENT))
def test_one_element_of_a_degC_array_converts_to_kelvin(take):
    element = _ELEMENT[take](_degC((1000.0, 20.0, 30.0)))
    if take == "negative-index":
        element = _degC((20.0, 30.0, 1000.0))[-1]
    got = element.to("K") * _ALPHA
    assert float(np.asarray(getattr(got, "magnitude", got))) == pytest.approx(1273.15 * 3e-5)


def test_one_element_of_a_degC_array_reads_as_its_degC_number():
    """What degC is read for: printing, formatting, float, plotting, writing."""
    import io
    A = _degC()
    t = A[0]
    assert str(t).startswith("20.0") and "degree_Celsius" in str(t)
    assert f"{t:.1f}" == "20.0"
    assert float(t) == 20.0
    assert t > 15 and not t > 25
    assert np.allclose(np.asarray([A[0], A[2]], dtype=float), [20.0, 40.0])
    assert np.allclose([float(x) for x in A], [20.0, 30.0, 40.0])
    buf = io.StringIO()
    np.savetxt(buf, np.asarray(A))          # np.savetxt(A) itself refuses any units
    assert np.allclose(np.loadtxt(io.StringIO(buf.getvalue())), [20.0, 30.0, 40.0])
    assert ",".join(f"{x:.2f}" for x in A) == "20.00,30.00,40.00"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    line, = plt.plot([0, 1], [A[0], A[1]])
    assert np.allclose(np.asarray(line.get_ydata(), dtype=float), [20.0, 30.0])
    plt.close("all")


def test_one_element_of_a_kelvin_array_is_still_its_number():
    A = _degC((293.15, 300.0), unit="K")
    assert type(A[0]) is np.float64 and A[0] == pytest.approx(293.15)
    assert A.item(0) == pytest.approx(293.15) and type(A.item(0)) is float
    assert [type(x) for x in A] == [np.float64, np.float64]


def test_one_element_of_a_field_read_in_degC_is_refused_in_arithmetic(model):
    if model == "no-references":
        pytest.skip("a field with units needs reference quantities (strict units)")
    mesh = uw.meshing.StructuredQuadBox(elementRes=(4, 4), minCoords=(0.0, 0.0),
                                        maxCoords=(q(1, "km"), q(1, "km")))
    T = uw.discretisation.MeshVariable("Tel", mesh, 1, degree=1, units="K")
    T.array[...] = q(1000, "degC").to("K")
    at = uw.function.evaluate(T.sym, _POINT).to("degC")      # collective
    reads = {}
    if T.array.shape[0]:
        reads["array"] = T.array.to("degC")[0, 0, 0]
        reads["array-flat"] = T.array.to("degC").flat[0]
        reads["array-take"] = T.array.to("degF").take(0).to("degC")
    if at.size:
        reads["evaluate"] = at[0, 0, 0]
        reads["evaluate-flat"] = at.flat[0]
    for how, t in reads.items():
        with pytest.raises(ValueError, match=_REFUSED):
            t * _ALPHA
        got = t.to("K") * _ALPHA
        assert float(np.asarray(getattr(got, "magnitude", got))) == pytest.approx(
            1273.15 * 3e-5, rel=1e-9), how


def test_the_message_for_an_array_says_convert_the_array():
    with pytest.raises(ValueError, match=_ARRAY_REFUSED):
        _degC() * 2
    with pytest.raises(ValueError, match=_ARRAY_REFUSED):
        _degC()[0] * 2


def test_a_swarm_variable_saved_in_degC_is_read_in_as_kelvin_with_the_notice(model, tmp_path):
    """As for a mesh variable: a swarm variable written when it could be declared
    in degC is read into a variable in K with one notice, in both modes."""
    import h5py, json, warnings
    out = uw.mpi.comm.bcast(str(tmp_path), root=0)     # one folder for every rank
    strict = uw.is_strict_units_active()
    uw.use_strict_units(model == "references")
    try:
        mesh = uw.meshing.StructuredQuadBox(elementRes=(3, 3), minCoords=(0.0, 0.0),
                                            maxCoords=(1.0, 1.0))
        swarm = uw.swarm.Swarm(mesh)
        S = swarm.add_variable("Tsw", 1, units="K")
        swarm.populate(fill_param=2)
        S.array[...] = q(300, "K") if model == "references" else 300.0
        swarm.write_timestep("old", "sw", swarmVars=[S], outputPath=out, index=0)
        uw.mpi.barrier()
        if uw.mpi.rank == 0:          # as the earlier writer labelled a degC variable
            with h5py.File(f"{out}/old.sw.Tsw.00000.h5", "r+") as h:
                meta = json.loads(h["data"].attrs["units_metadata"])
                meta["variable_units"] = "degree_Celsius"
                h["data"].attrs["units_metadata"] = json.dumps(meta)
        uw.mpi.barrier()

        swarm2 = uw.swarm.Swarm(mesh)
        S2 = swarm2.add_variable("Tsw2", 1, units="K")
        swarm2.populate(fill_param=2)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            S2.read_timestep("old", "sw", "Tsw", 0, outputPath=out)
        said = [w for w in caught if "read in as K" in str(w.message)]
        if uw.mpi.rank == 0:
            assert len(said) == 1, [str(w.message) for w in caught]
        values = np.asarray(S2.array, dtype=float).ravel()
        assert np.allclose(values, 300.0, atol=1e-9), (values.min(), values.max())
    finally:
        uw.use_strict_units(strict)


def test_one_element_converted_to_kelvin_keeps_its_units_in_arithmetic():
    """A 0-d array's arithmetic gave a bare number (units dropped); it now gives
    a quantity, as a reduction (A.max()) does."""
    heat = _degC((1000.0, 20.0))[0].to("K") * q(4.0, "J/kg/K")
    assert heat.to("J/kg").magnitude == pytest.approx(1273.15 * 4.0), repr(heat)
    expansion = _degC((1000.0, 20.0))[0].to("K") * _ALPHA        # dimensionless
    assert float(np.asarray(getattr(expansion, "magnitude", expansion))) == pytest.approx(
        1273.15 * 3e-5)
    doubled = _degC((20.0,))[0].to("K") * 2
    assert float(doubled.to("K").magnitude) == pytest.approx(586.3)
    assert (_degC((20.0,))[0].to("K") > 290) is not None      # comparisons still plain


def test_one_element_of_a_degC_array_rounds():
    t = round(_degC((20.26,))[0], 1)
    assert float(t) == pytest.approx(20.3) and f"{t:.1f}" == "20.3"
    with pytest.raises(ValueError, match=_REFUSED):
        t * 2
    assert round(_degC((20.6,))[0]) == 21


# --- .flat and .take() of a degC array -------------------------------------------
# C.flat[0], iterating C.flat and C.take(0) gave the bare degC number, so
# C.flat[0] * alpha gave 0.0300 for 1000 degC with no message (right: 0.0382).
# They give one element, as indexing does; on arrays in other units they are
# numpy's.

def test_flat_and_take_of_a_many_dimensional_degC_array_give_elements():
    C = _degC((1000.0, 20.0, 30.0, 40.0)).reshape(2, 2, 1)
    for how, t in {"flat": C.flat[0], "flat-iterate": next(iter(C.flat)),
                   "take": C.take(0), "take-negative": C.take(-1)}.items():
        with pytest.raises(ValueError, match=_REFUSED):
            t * _ALPHA
    assert float(C.flat[0].to("K") * _ALPHA) == pytest.approx(1273.15 * 3e-5)
    assert [float(x) for x in C.flat] == [1000.0, 20.0, 30.0, 40.0]
    assert len(C.flat) == 4
    part = C.flat[1:3]                       # a slice is an array in degC, refused
    assert np.allclose(np.asarray(part), [20.0, 30.0])
    with pytest.raises(ValueError, match=_ARRAY_REFUSED):
        part * 2
    taken = C.take([0, 3])
    assert np.allclose(np.asarray(taken), [1000.0, 40.0])
    with pytest.raises(ValueError, match=_ARRAY_REFUSED):
        taken * 2


def test_flat_and_take_of_a_kelvin_array_are_numpy_s():
    A = _degC((293.15, 300.0, 310.0), unit="K")
    assert type(A.flat[0]) is np.float64 and A.flat[0] == pytest.approx(293.15)
    assert type(A.take(1)) is np.float64 and A.take(1) == pytest.approx(300.0)
    assert [type(x) for x in A.flat] == [np.float64] * 3
    A.flat[2] = 5.0                          # writing through .flat still works
    assert np.asarray(A)[2] == 5.0


def test_writing_through_flat_into_a_degC_array_still_works():
    C = _degC((20.0, 30.0))
    C.flat[1] = 35.0
    assert np.allclose(np.asarray(C), [20.0, 35.0])


def test_an_element_from_flat_assigned_into_a_kelvin_field_converts(model):
    if model == "references":
        mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2), minCoords=(0.0, 0.0),
                                            maxCoords=(q(1, "km"), q(1, "km")))
    else:
        mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2))
    strict = uw.is_strict_units_active()
    uw.use_strict_units(model == "references")
    try:
        T = uw.discretisation.MeshVariable("Tflat", mesh, 1, degree=1, units="K")
        C = _degC((1000.0, 20.0))
        with uw.synchronised_array_update():
            T.array[...] = C.flat[0]
        values = np.asarray(T.array.to("K")).ravel()
        assert np.allclose(values, 1273.15), (values.min(), values.max())
    finally:
        uw.use_strict_units(strict)


# --- abs() and round() of a quantity ----------------------------------------------
# A 0-d result with units is now a UWQuantity where it was a bare number, so
# abs() and round() of it must still work: they give a quantity in its units.

def _metres(value):
    from underworld3.utilities.unit_aware_array import UnitAwareArray
    return UnitAwareArray(np.asarray(value), units="m")


def test_abs_of_a_quantity_keeps_its_units():
    for v in (q(-3.0, "m"), -_metres(2.0) * 1.5):
        a = abs(v)
        assert a.to("m").magnitude == pytest.approx(abs(float(np.asarray(v.to("m").magnitude))))
        b = np.abs(v)
        assert float(np.asarray(b.to("m").magnitude)) == pytest.approx(
            float(a.to("m").magnitude))
    assert abs(q(-2.0, "km")).to("m").magnitude == pytest.approx(2000.0)
    assert abs(q(-4.0)) == pytest.approx(4.0)


def test_abs_of_a_degC_temperature_is_refused_like_its_negation():
    with pytest.raises(ValueError, match=_REFUSED):
        -q(20, "degC")
    with pytest.raises(ValueError, match=_REFUSED):
        abs(q(20, "degC"))
    assert abs(q(20, "degC").to("K")).to("K").magnitude == pytest.approx(293.15)


def test_round_of_a_quantity_keeps_its_units():
    r = round(q(3.333, "m"), 1)
    assert r.to("m").magnitude == pytest.approx(3.3) and str(r.units) == "meter"
    whole = round(q(3.6, "m"))                  # a quantity, as pint gives: not a bare 4
    assert isinstance(whole, uw.function.quantities.UWQuantity), repr(whole)
    assert whole.to("m").magnitude == 4 and str(whole.units) == "meter"
    assert round(q(3.6, "km")).to("km").magnitude == 4
    assert round(q(3.6)) == 4 and isinstance(round(q(3.6)), int)    # no units: a number
    n = np.round(q(3.333, "m"), 1)
    assert n.to("m").magnitude == pytest.approx(3.3)
    m = round(_metres(2.0) * 3.333, 2)
    assert float(np.asarray(m.to("m").magnitude)) == pytest.approx(6.67)
    assert float(np.asarray(np.round(_metres(2.0) * 3.333, 1).to("m").magnitude)) \
        == pytest.approx(6.7)


@pytest.mark.parametrize("value, unit, ndigits, shown", [
    (20.26, "degC", 1, 20.3),
    (20.6, "degC", None, 21.0),
    (68.34, "degF", 1, 68.3),
    (68.4, "degF", 0, 68.0),
    (-12.345, "degC", 2, -12.35),
])
def test_round_of_a_degC_or_degF_quantity_rounds_in_its_own_unit(value, unit, ndigits, shown):
    """round() rounded the kelvin number and gave kelvin: round(q(20.26, "degC"), 1)
    gave 293.4 K, which is 20.25 degC. It rounds the number in its own unit and
    keeps that unit, and the result is still a point on that scale."""
    for given in (q(value, unit), q(value, unit).to("K").to(unit)):
        for r in (round(given, ndigits), given.round(0 if ndigits is None else ndigits),
                  np.round(given, 0 if ndigits is None else ndigits)):
            assert str(r.units) == str(q(1, unit).to(unit).units), repr(r)
            assert float(r.to(unit).magnitude) == pytest.approx(shown, abs=1e-9), repr(r)
            assert float(r.to("K").magnitude) == pytest.approx(
                q(shown, unit).to("K").magnitude), repr(r)
            with pytest.raises(ValueError, match=_REFUSED):
                r * 2
    assert round(q(293.41, "K"), 1).to("K").magnitude == pytest.approx(293.4)


# --- the notice of an old degC file is collective ---------------------------------
# The notice was given on rank 0 inside the read: with warnings turned into
# errors it raised there alone, and the other ranks waited in the read's next
# collective. It is given after the read's collective verdict, and an error is
# raised on every rank. A swarm file's units_metadata that is JSON but not a
# dict made rank 0 raise AttributeError alone; it is read as before.

def _old_swarm_file(model, out, meta_edit):
    import h5py, json
    mesh = uw.meshing.StructuredQuadBox(elementRes=(3, 3), minCoords=(0.0, 0.0),
                                        maxCoords=(1.0, 1.0))
    swarm = uw.swarm.Swarm(mesh)
    S = swarm.add_variable("Tsw", 1, units="K")
    swarm.populate(fill_param=2)
    S.array[...] = q(300, "K") if model == "references" else 300.0
    swarm.write_timestep("old", "sw", swarmVars=[S], outputPath=out, index=0)
    uw.mpi.barrier()
    if uw.mpi.rank == 0:
        with h5py.File(f"{out}/old.sw.Tsw.00000.h5", "r+") as h:
            h["data"].attrs["units_metadata"] = meta_edit(
                json.loads(h["data"].attrs["units_metadata"]))
    uw.mpi.barrier()
    swarm2 = uw.swarm.Swarm(mesh)
    S2 = swarm2.add_variable("Tsw2", 1, units="K")
    swarm2.populate(fill_param=2)
    return swarm2, S2          # the variable needs its swarm kept alive


def _degC_meta(meta):
    import json
    meta["variable_units"] = "degree_Celsius"
    return json.dumps(meta)


@pytest.mark.parametrize("odd", ["[1, 2]", '"text"', "3", '{"variable_units": 5}'])
def test_a_swarm_file_with_odd_units_metadata_is_read(model, tmp_path, odd):
    import warnings
    out = uw.mpi.comm.bcast(str(tmp_path), root=0)
    strict = uw.is_strict_units_active()
    uw.use_strict_units(model == "references")
    try:
        swarm2, S2 = _old_swarm_file(model, out, lambda meta: odd)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            S2.read_timestep("old", "sw", "Tsw", 0, outputPath=out)
        assert not [w for w in caught if "read in as K" in str(w.message)]
        values = np.asarray(S2.array, dtype=float).ravel()
        assert np.allclose(values, 300.0, atol=1e-9)
    finally:
        uw.use_strict_units(strict)


def test_the_swarm_notice_as_an_error_raises_on_every_rank(model, tmp_path):
    import warnings
    out = uw.mpi.comm.bcast(str(tmp_path), root=0)
    strict = uw.is_strict_units_active()
    uw.use_strict_units(model == "references")
    try:
        swarm2, S2 = _old_swarm_file(model, out, _degC_meta)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(UserWarning, match="read in as K"):
                S2.read_timestep("old", "sw", "Tsw", 0, outputPath=out)
        uw.mpi.barrier()                       # every rank got here: no hang
    finally:
        uw.use_strict_units(strict)


def test_the_mesh_notice_as_an_error_raises_on_every_rank(model, tmp_path):
    if model == "no-references":
        pytest.skip("the notice is given for a file read with reference quantities")
    import h5py, warnings
    out = uw.mpi.comm.bcast(str(tmp_path), root=0)
    mesh = uw.meshing.StructuredQuadBox(elementRes=(4, 4), minCoords=(0.0, 0.0),
                                        maxCoords=(1.0, 1.0))
    T = uw.discretisation.MeshVariable("Tme", mesh, 1, degree=1, units="K")
    T.array[...] = q(300, "K")
    mesh.write_timestep("olde", index=0, outputPath=out, meshVars=[T])
    uw.mpi.barrier()
    if uw.mpi.rank == 0:
        with h5py.File(f"{out}/olde.mesh.Tme.00000.h5", "r+") as h:
            field = h["fields/Tme"]
            field[...] = field[()] - 273.15
            field.attrs["units"] = "degree_Celsius"
    uw.mpi.barrier()
    mesh2 = uw.discretisation.Mesh(f"{out}/olde.mesh.00000.h5")
    T2 = uw.discretisation.MeshVariable("Tme", mesh2, 1, degree=1, units="K")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning, match="read in as K"):
            T2.read_timestep("olde", "Tme", 0, outputPath=out)
    uw.mpi.barrier()
