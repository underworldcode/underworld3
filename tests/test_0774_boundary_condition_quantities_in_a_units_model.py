r"""A boundary condition given as a quantity, in a model with reference quantities (#1238).

``add_condition`` replaced a ``uw.quantity`` or pint Quantity by its SI magnitude
and applied that number in model units. With a 10 mm/yr velocity reference a wall
at 5 mm/yr was given 1.58e-10 where 0.5 is right, a factor of 3e9, with no
warning. The same value as a ``uw.expression`` was right. Essential and natural
conditions share the code, in a tuple and as a single value.

An older path divides a plain number by the field's ``scaling_coefficient``.
For a velocity on a field the solver made (which carries units) that happened
to give the model value, but not when the fields were passed in without units
(the issue's case: scale 1), nor for a scalar field without units, nor for a
traction (divided by the velocity scale). A quantity is now non-dimensionalised
directly and not divided again.

The recorded value is checked against the model value worked out by hand from
the references, and two solves check the wall moves at it. Without reference
quantities the model works in SI, and the SI magnitude is still the value.
"""
import numpy as np
import pytest
import sympy
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]

# 10 km, 1e21 Pa s, 10 mm/yr: the stress scale is eta*V/L.
_YEAR = 365.25 * 24 * 3600
_STRESS = 1e21 * (10e-3 / _YEAR) / 10e3


@pytest.fixture
def units_model():
    model = uw.get_default_model()
    model.set_reference_quantities(
        length=uw.quantity(10, "km"), viscosity=uw.quantity(1e21, "Pa*s"),
        velocity=uw.quantity(10, "mm/yr"))
    yield model
    uw.reset_default_model()


def _stokes(fields_without_units=False):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    if fields_without_units:
        v = uw.discretisation.MeshVariable("v_q", mesh, 2, degree=2)
        p = uw.discretisation.MeshVariable("p_q", mesh, 1, degree=1)
        st = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    else:
        st = uw.systems.Stokes(mesh)
    st.constitutive_model = uw.constitutive_models.ViscousFlowModel
    st.constitutive_model.Parameters.shear_viscosity_0 = uw.expression(
        r"\eta_b", uw.quantity(1e21, "Pa*s"), "viscosity")
    return st


def _recorded(bc):
    fn = bc.fn if hasattr(bc, "fn") else bc.fn_f
    return [float(v) for v in fn if v != sympy.oo]


@pytest.mark.parametrize("make", [lambda: uw.quantity(5, "mm/yr"),
                                  lambda: 5 * uw.units("mm/yr")],
                         ids=["uw.quantity", "pint"])
def test_an_essential_quantity_is_recorded_in_model_units(units_model, make):
    st = _stokes()
    st.add_essential_bc((make(), None), "Left")
    assert _recorded(st.essential_bcs[-1]) == pytest.approx([0.5])


@pytest.mark.parametrize("fields_without_units", [False, True],
                         ids=["solver's fields", "fields passed without units"])
def test_the_wall_moves_at_the_quantity(units_model, fields_without_units):
    st = _stokes(fields_without_units)
    st.add_essential_bc((uw.quantity(5, "mm/yr"), 0.0), "Left")
    st.add_essential_bc((0.0, 0.0), "Right")
    st.solve(zero_init_guess=True)
    v = st.Unknowns.u
    left = np.isclose(np.asarray(v.coords_nd)[:, 0], 0.0)
    assert v.data[left, 0] == pytest.approx(0.5)


def test_a_natural_quantity_is_recorded_in_model_units(units_model):
    st = _stokes()
    st.add_natural_bc((0.0, uw.quantity(1, "MPa")), "Top")
    assert _recorded(st.natural_bcs[-1]) == pytest.approx([0.0, 1e6 / _STRESS])


def test_a_single_quantity_is_recorded_in_model_units(units_model):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    poisson = uw.systems.Poisson(mesh)
    poisson.add_dirichlet_bc(uw.quantity(5, "km"), "Left")
    assert _recorded(poisson.essential_bcs[-1]) == pytest.approx([0.5])


def test_without_reference_quantities_the_si_magnitude_is_the_value():
    st = _stokes()
    st.add_essential_bc((uw.quantity(5, "mm/yr"), None), "Left")
    assert _recorded(st.essential_bcs[-1]) == pytest.approx([5e-3 / _YEAR])


def test_a_dimension_without_a_reference_is_in_si():
    """No temperature reference: a kelvin field runs at scale 1, in SI, and a
    boundary temperature is its SI magnitude (test_0812's Poisson problem)."""
    uw.get_default_model().set_reference_quantities(
        length=uw.quantity(10, "km"), viscosity=uw.quantity(1e21, "Pa*s"),
        velocity=uw.quantity(10, "mm/yr"))
    try:
        mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                                 cellSize=0.25)
        T = uw.discretisation.MeshVariable("T_q", mesh, 1, degree=1, units="K")
        poisson = uw.systems.Poisson(mesh, u_Field=T)
        poisson.add_dirichlet_bc(uw.quantity(300, "K"), "Left")
        assert _recorded(poisson.essential_bcs[-1]) == pytest.approx([300.0])
    finally:
        uw.reset_default_model()


def test_a_quantity_of_the_wrong_dimension_is_refused_on_a_field_with_units(units_model):
    """1 MPa on a velocity wall: refused, naming both dimensions, rather than
    converted to a believable number in the wrong units."""
    st = _stokes()
    with pytest.raises(ValueError, match=r"\[mass\].*\[length\] / \[time\]"):
        st.add_essential_bc((uw.quantity(1, "MPa"), None), "Left")
    st.add_essential_bc((uw.quantity(1, "m/s"), None), "Left")      # the field's dimension


def test_a_pure_number_on_a_field_without_units_is_accepted(units_model):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    poisson = uw.systems.Poisson(mesh)
    poisson.add_dirichlet_bc(0.5, "Left")
    assert _recorded(poisson.essential_bcs[-1]) == pytest.approx([0.5])


@pytest.mark.parametrize("value", [uw.quantity(1300, "K"), uw.quantity(1026.85, "degC"),
                                   uw.quantity(0, "degC")], ids=["K", "degC", "0 degC"])
def test_a_temperature_on_a_celsius_field_is_accepted(units_model, value):
    """An offset unit: the field's dimension is read from the unit itself. The
    recorded value is the temperature in kelvin over the model's temperature
    scale (one kelvin here: no temperature reference), and a field held at it on
    both walls reads it back."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    T = uw.discretisation.MeshVariable("T_c", mesh, 1, degree=1, units="degC")
    poisson = uw.systems.Poisson(mesh, u_Field=T)
    poisson.constitutive_model = uw.constitutive_models.DiffusionModel
    poisson.constitutive_model.Parameters.diffusivity = uw.quantity(1e-6, "m**2/s")
    poisson.add_dirichlet_bc(value, "Left")
    poisson.add_dirichlet_bc(value, "Right")
    kelvin = float(value.to("K").magnitude) if hasattr(value, "to") else float(value)
    assert _recorded(poisson.essential_bcs[-1]) == pytest.approx([kelvin])
    poisson.solve()
    read = uw.function.evaluate(T.sym[0], np.array([[0.5, 0.5]]))
    assert float(np.asarray(read.to("K").magnitude).ravel()[0]) == pytest.approx(kelvin, rel=1e-5)


def test_a_length_on_a_celsius_field_is_refused(units_model):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    T = uw.discretisation.MeshVariable("T_c2", mesh, 1, degree=1, units="degC")
    poisson = uw.systems.Poisson(mesh, u_Field=T)
    with pytest.raises(ValueError, match=r"essential \(Dirichlet\) condition on 'Left'"):
        poisson.add_dirichlet_bc(uw.quantity(5, "km"), "Left")


# --- Plain numbers on a field with units (ruling, 2026-11-14, extended) ---


def test_a_plain_number_on_a_field_with_units_is_refused(units_model):
    st = _stokes()
    with pytest.raises(ValueError, match=r"plain number 0.5 .* uw.quantity\(0.5, "):
        st.add_essential_bc((0.5, None), "Left")
    with pytest.raises(ValueError, match="natural \\(Neumann\\)"):
        st.add_natural_bc((0.0, 3.0), "Top")


def test_zero_on_a_field_with_units_is_accepted(units_model):
    st = _stokes()
    st.add_essential_bc((0.0, 0.0), "Bottom")
    st.add_essential_bc((None, 0), "Left")
    assert _recorded(st.essential_bcs[-1]) == pytest.approx([0.0])


def test_a_lone_expression_is_one_entry(units_model):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    T = uw.discretisation.MeshVariable("T_e", mesh, 1, degree=1, units="K")
    poisson = uw.systems.Poisson(mesh, u_Field=T)
    T_wall = uw.expression(r"T_w", uw.quantity(300, "K"), "wall temperature")
    poisson.add_dirichlet_bc(T_wall, "Left")
    assert uw.unwrap(poisson.essential_bcs[-1].fn[0], keep_constants=False) == pytest.approx(300.0)


# --- The parallel review of #1312 at f9438460 -----------------------------


@pytest.mark.parametrize("value", [sympy.pi, sympy.sqrt(2), 2 * sympy.E], ids=["pi", "sqrt2", "2E"])
def test_a_constant_expression_is_a_plain_number(units_model, value):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    T = uw.discretisation.MeshVariable("T_k", mesh, 1, degree=1, units="K")
    poisson = uw.systems.Poisson(mesh, u_Field=T)
    with pytest.raises(ValueError, match="plain number"):
        poisson.add_dirichlet_bc((value,), "Left")


def test_zero_on_an_offset_unit_is_refused(units_model):
    """0 on a degC field records 0 K, -273.15 degC: not the same in every unit."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    T = uw.discretisation.MeshVariable("T_z", mesh, 1, degree=1, units="degC")
    poisson = uw.systems.Poisson(mesh, u_Field=T)
    with pytest.raises(ValueError, match="offset unit"):
        poisson.add_dirichlet_bc(0.0, "Left")
    poisson.add_dirichlet_bc(uw.quantity(0, "degC"), "Left")


def test_a_lone_value_on_a_vector_field_is_refused(units_model):
    st = _stokes()
    with pytest.raises(ValueError, match=r"1 value\(s\) for the field"):
        st.add_essential_bc(0.0, "Left")
    with pytest.raises(ValueError, match=r"1 value\(s\) for the field"):
        st.add_essential_bc((0.0,), "Left")      # a one-entry tuple sets x only, too


def test_a_lone_expression_of_the_wrong_dimension_is_refused(units_model):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    T = uw.discretisation.MeshVariable("T_l", mesh, 1, degree=1, units="K")
    poisson = uw.systems.Poisson(mesh, u_Field=T)
    L = uw.expression("L_w", uw.quantity(5, "km"), "a length")
    with pytest.raises(ValueError, match="field's units"):
        poisson.add_dirichlet_bc(L, "Left")


def test_a_basal_traction_given_with_units_is_taken(units_model):
    st = _stokes()
    st.add_basal_traction([uw.quantity(1, "MPa"), 0], "Bottom")
    with pytest.raises(ValueError, match="plain number"):
        st.add_basal_traction([3.0, 0], "Bottom")



# --- The parallel review of #1312 at bd3a4091 -----------------------------


def _celsius(units_model, units="degC"):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    T = uw.discretisation.MeshVariable(f"T_{units}", mesh, 1, degree=1, units=units)
    return mesh, T, uw.systems.Poisson(mesh, u_Field=T)


@pytest.mark.parametrize("units", ["degC", "degF"])
def test_a_zero_flux_on_an_offset_unit_is_accepted(units_model, units):
    """The insulating wall: a zero flux is zero in any units."""
    _mesh, _T, poisson = _celsius(units_model, units)
    poisson.add_natural_bc(0.0, "Top")


def test_a_lone_celsius_expression_on_a_celsius_field_is_accepted(units_model):
    mesh, T, poisson = _celsius(units_model)
    other = uw.discretisation.MeshVariable("T_other", mesh, 1, degree=1, units="degC")
    poisson.add_dirichlet_bc(other.sym[0, 0], "Left")
    poisson.add_dirichlet_bc(0.5 * other.sym[0, 0], "Right")


def test_a_lone_value_and_its_one_tuple_are_checked_alike(units_model):
    """Dimensionless: taken in both forms. A length on a K field: refused in both."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    _x, y = mesh.X
    T = uw.discretisation.MeshVariable("T_t", mesh, 1, degree=1, units="K")
    poisson = uw.systems.Poisson(mesh, u_Field=T)
    poisson.add_dirichlet_bc(sympy.sin(sympy.pi * y / uw.expression("W_t", uw.quantity(10, "km"), "w")), "Left")
    poisson.add_dirichlet_bc((sympy.sin(sympy.pi * y / uw.expression("W_u", uw.quantity(10, "km"), "w")),), "Left")
    for value in (y, (y,), 1 - y, (1 - y,)):
        with pytest.raises(ValueError, match="field's units"):
            poisson.add_dirichlet_bc(value, "Left")


def test_a_basal_traction_checks_each_entry(units_model):
    st = _stokes()
    with pytest.raises(ValueError, match="not a traction"):
        st.add_basal_traction([uw.quantity(5, "km"), 0], "Bottom")
    with pytest.raises(ValueError, match="component 1: the plain number 3.0"):
        st.add_basal_traction([uw.quantity(1, "MPa"), 3.0], "Bottom")


def test_a_complex_value_is_refused_and_a_0d_array_is_a_plain_number(units_model):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    T = uw.discretisation.MeshVariable("T_c0", mesh, 1, degree=1, units="K")
    poisson = uw.systems.Poisson(mesh, u_Field=T)
    with pytest.raises(ValueError, match="not a real number"):
        poisson.add_dirichlet_bc((sympy.I,), "Left")
    with pytest.raises(ValueError, match="plain number 0.5"):
        poisson.add_dirichlet_bc((np.array(0.5),), "Left")


# --- The parallel review of #1312 at 9adc2c9a -----------------------------


@pytest.mark.parametrize("make", [
    lambda x, tau: sympy.Matrix([0, 0]),
    lambda x, tau: sympy.Matrix([tau * sympy.sin(sympy.pi * x), 0]),
    lambda x, tau: [sympy.Integer(0), 0],
    lambda x, tau: [sympy.S.Zero, sympy.S.Zero],
    lambda x, tau: (sympy.Float(0), 0.0),
], ids=["zero-matrix", "symbolic-matrix", "Integer0", "S.Zero", "Float0"])
def test_a_basal_traction_takes_a_matrix_and_sympy_zeros(units_model, make):
    st = _stokes()
    x, _y = st.mesh.X
    tau = uw.expression(r"\tau_b", uw.quantity(1, "MPa"), "a traction")
    given = make(x, tau)
    st.add_basal_traction(given, "Bottom")
    recorded = list(st.natural_bcs[-1].fn_f)
    assert len(recorded) == 2
    for value, entry in zip(recorded, list(given)):
        # the natural condition records minus the traction
        assert sympy.simplify(value + sympy.sympify(entry)) == 0


def test_a_basal_traction_of_the_wrong_length_is_refused_with_a_message(units_model):
    st = _stokes()
    for wrong in ([uw.quantity(1, "MPa")], sympy.Matrix([0, 0, 0])):
        with pytest.raises(ValueError, match="one entry per component"):
            st.add_basal_traction(wrong, "Bottom")


def test_a_basal_traction_checks_each_entry_of_a_matrix(units_model):
    st = _stokes()
    with pytest.raises(ValueError, match="component 0: the plain number 3"):
        st.add_basal_traction(sympy.Matrix([3, 0]), "Bottom")


def test_a_basal_quantity_without_units_is_refused_with_a_message(units_model):
    st = _stokes()
    with pytest.raises(ValueError, match="without units"):
        st.add_basal_traction([uw.quantity(0.5), 0], "Bottom")


def test_an_expression_in_kelvin_on_a_dimensionless_field_is_refused(units_model):
    """As the bare quantity q(300 K) is; plain numbers stay accepted there."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    phi = uw.discretisation.MeshVariable("phi_d", mesh, 1, degree=1, units="dimensionless")
    poisson = uw.systems.Poisson(mesh, u_Field=phi)
    poisson.add_dirichlet_bc(0.5, "Left")
    T0 = uw.expression("T_d", uw.quantity(300, "K"), "a temperature")
    with pytest.raises(ValueError, match="field's units"):
        poisson.add_dirichlet_bc(T0, "Left")
    with pytest.raises(ValueError):
        poisson.add_dirichlet_bc(uw.quantity(300, "K"), "Left")


@pytest.mark.parametrize("units_on", [True, False], ids=["units", "no-units"])
def test_more_values_than_components_are_refused(units_model, units_on):
    st = _stokes(fields_without_units=not units_on)
    with pytest.raises(ValueError, match="3 values .* 2 components"):
        st.add_dirichlet_bc((0.0, 0.0, 0.0), "Left")


@pytest.mark.parametrize("value", [sympy.I, sympy.zoo, sympy.nan, float("nan")],
                         ids=["I", "zoo", "sympy-nan", "float-nan"])
def test_a_value_that_is_not_real_is_refused_on_a_dimensionless_field(units_model, value):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    phi = uw.discretisation.MeshVariable("phi_nr", mesh, 1, degree=1, units="dimensionless")
    poisson = uw.systems.Poisson(mesh, u_Field=phi)
    poisson.add_dirichlet_bc(0.5, "Left")
    with pytest.raises(ValueError, match="not a real number"):
        poisson.add_dirichlet_bc(value, "Left")


def test_a_coordinate_profile_is_refused_on_a_dimensionless_field(units_model):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    x, y = mesh.X
    phi = uw.discretisation.MeshVariable("phi_cp", mesh, 1, degree=1, units="dimensionless")
    poisson = uw.systems.Poisson(mesh, u_Field=phi)
    for value in (x, 1 - y):
        with pytest.raises(ValueError, match="field's units"):
            poisson.add_dirichlet_bc(value, "Left")


# --- The full review of #1312 at 1cee2404 ----------------------------------


def test_a_rotated_free_slip_datum_meets_the_plain_number_rule(units_model):
    """The wall-normal datum u.n of a rotated free-slip wall is a velocity: a
    plain nonzero number is ambiguous there too; zero is taken."""
    st = _stokes()
    with pytest.raises(ValueError, match=r"plain number 2 .* uw.quantity\(2, "):
        st.add_rotated_freeslip_bc(2.0, "Top")
    for zero in (0, 0.0, sympy.S.Zero, np.float64(0.0)):
        st.add_rotated_freeslip_bc(zero, "Bottom")


@pytest.mark.parametrize("make", [lambda: uw.quantity(5, "mm/yr"),
                                  lambda: 5 * uw.units("mm/yr")],
                         ids=["uw.quantity", "pint"])
def test_a_rotated_free_slip_datum_given_as_a_quantity_is_taken(units_model, make):
    """The refusal of a plain datum hints uw.quantity(2, "<units>"); that form
    raised a bare SympifyError. A quantity is recorded in model units: 5 mm/yr
    on a 10 mm/yr velocity scale is 0.5. A length is refused."""
    st = _stokes()
    st.add_rotated_freeslip_bc(make(), "Top")
    assert float(st._rotated_freeslip_datum["Top"]) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="is in kilometer"):
        st.add_rotated_freeslip_bc(uw.quantity(5, "km"), "Bottom")


def test_a_rotated_free_slip_datum_quantity_without_references_is_si():
    uw.reset_default_model()
    strict = uw.is_strict_units_active()
    uw.use_strict_units(False)
    try:
        st = _stokes()
        st.add_rotated_freeslip_bc(uw.quantity(5, "mm/yr"), "Top")
        assert float(st._rotated_freeslip_datum["Top"]) == pytest.approx(5e-3 / _YEAR)
    finally:
        uw.reset_default_model()
        uw.use_strict_units(strict)


def test_a_nitsche_datum_meets_the_plain_number_rule_and_is_dimension_checked(units_model):
    st = _stokes()
    with pytest.raises(ValueError, match=r"plain number 2 .* uw.quantity\(2, "):
        st.add_nitsche_bc(2.0, "Top")
    with pytest.raises(ValueError, match="is in kilometer"):
        st.add_nitsche_bc(uw.quantity(5, "km"), "Top")
    st.add_nitsche_bc(0.0, "Top")


@pytest.mark.parametrize("make, where", [
    (lambda: (uw.expression("a_pn", 2.0, "a plain two"), None), "velocity"),
    (lambda: uw.expression("T_pn", 300.0, "a plain 300"), "temperature"),
], ids=["named-in-a-tuple", "named-lone-value"])
def test_a_named_plain_number_meets_the_plain_number_rule(units_model, make, where):
    """A uw.expression holding a plain number, without units, is that number:
    it is refused as one, rather than taken unread (2 meant 20 mm/yr, 300
    meant 300,000 K)."""
    if where == "velocity":
        st = _stokes()
        with pytest.raises(ValueError, match="plain number 2"):
            st.add_essential_bc(make(), "Left")
        st.add_essential_bc((uw.expression("z_pn", 0.0, "zero"), None), "Left")
    else:
        mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                                 cellSize=0.25)
        T = uw.discretisation.MeshVariable("T_pn", mesh, 1, degree=1, units="K")
        poisson = uw.systems.Poisson(mesh, u_Field=T)
        with pytest.raises(ValueError, match="plain number 300"):
            poisson.add_dirichlet_bc(make(), "Left")
