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
    assert np.isclose(values.min(), 293.15, atol=1e-6)
    assert np.isclose(values.max(), 303.15, atol=1e-6)


def test_a_field_saved_in_degC_is_read_in_as_kelvin(model, tmp_path):
    """A file written when a field could be declared in degC stays readable: its
    values are read into a field in K, with one message when they were written
    in degC (with reference quantities). Without reference quantities the values
    were written as the model's numbers, kelvin, under a degC label, and are
    read as they were."""
    import h5py, warnings
    out = str(tmp_path)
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
