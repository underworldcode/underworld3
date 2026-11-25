"""The units contract of ``evaluate`` (#771, #904, #881, #786, #844).

Louis's ruling, 2026-11-13:

- ``evaluate`` is the dimensional output gateway: in a model with reference
  quantities it returns dimensional values. It REFUSES an expression that mixes a
  field without units with a leaf that has units, because the field's stored
  number is non-dimensional with no known dimension and the product is
  incoherent (#771, #904). A field without units on its own is a pure number
  and is returned as one.
- Solver fields carry units: ``Stokes(mesh)`` in a units model creates its
  velocity in m/s and its pressure in Pa, so the default path never builds the
  mix. A field passed in is kept, whichever of the two it is (#844).
- With no reference quantities, parameter defaults carry no units (#881).
- A point outside the domain is refused (#786). "Outside" is measured with a
  scale taken from the mesh, so a query on the boundary or a roundoff past it is
  answered as before.

Reference quantities: 30 km, 1e24 Pa s and 2.5 mm/yr, so V/L = 2.64e-15 1/s.
"""
import numpy as np
import sympy
import pytest

import underworld3 as uw

_PTS = np.array([[0.5, 0.5]])


@pytest.fixture
def units_model():
    orchestration_model = uw.get_default_model()
    orchestration_model.set_reference_quantities(
        length=uw.quantity(30, "km"),
        viscosity=uw.quantity(1e24, "Pa*s"),
        velocity=uw.quantity(2.5, "mm/year"),
    )
    yield orchestration_model
    uw.reset_default_model()


def _box(cell=0.25):
    return uw.meshing.UnstructuredSimplexBox(
        minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=cell
    )


def _shear(v):
    """An ND unit shear, dvx/dy = 1 in model units."""
    v.data[:, 0] = np.asarray(v.coords_nd)[:, 1]
    v.data[:, 1] = 0.0


def _E01(mesh, v):
    x, y = mesh.X
    return 0.5 * (v.sym[0].diff(y) + v.sym[1].diff(x))


# --- the gateway and the refusal (#771, #904) -------------------------------------


@pytest.mark.level_2
@pytest.mark.tier_b
def test_a_unitless_field_times_a_dimensional_constant_is_refused(units_model):
    mesh = _box()
    v = uw.discretisation.MeshVariable("v_nu_760", mesh, 2, degree=2)  # no units
    _shear(v)
    eta = uw.expression(r"\eta_{760}", uw.quantity(1e24, "Pa*s"), "viscosity")
    with pytest.raises(ValueError, match="units") as raised:
        uw.function.evaluate(2 * eta * _E01(mesh, v), _PTS)
    # The message names the unitless field and the dimensional leaf.
    assert "v_nu_760" in str(raised.value)
    assert r"\eta_{760}" in str(raised.value)


@pytest.mark.level_2
@pytest.mark.tier_b
def test_the_refusal_also_holds_in_global_evaluate(units_model):
    mesh = _box()
    T = uw.discretisation.MeshVariable("T_nu_760", mesh, 1, degree=1)  # no units
    T.data[:, 0] = 7.0
    eta = uw.expression(r"\eta_{760g}", uw.quantity(1e24, "Pa*s"), "viscosity")
    with pytest.raises(ValueError, match="T_nu_760"):
        uw.function.global_evaluate(T.sym[0] * eta, _PTS)


@pytest.mark.level_2
@pytest.mark.tier_b
def test_a_unitless_field_alone_is_a_pure_number(units_model):
    mesh = _box()
    v = uw.discretisation.MeshVariable("v_alone_760", mesh, 2, degree=2)
    _shear(v)
    r = uw.function.evaluate(_E01(mesh, v), _PTS)
    assert getattr(r, "units", None) is None
    assert np.asarray(r).ravel()[0] == pytest.approx(0.5)


@pytest.mark.level_2
@pytest.mark.tier_b
def test_with_units_on_every_leaf_the_gateway_is_dimensional(units_model):
    mesh = _box()
    v = uw.discretisation.MeshVariable("v_u_760", mesh, 2, degree=2, units="m/s")
    _shear(v)
    eta = uw.expression(r"\eta_{760u}", uw.quantity(1e24, "Pa*s"), "viscosity")
    scale = uw.quantity(2.5, "mm/year").to("m/s").magnitude / 30e3
    E01 = uw.function.evaluate(_E01(mesh, v), _PTS)
    tau = uw.function.evaluate(2 * eta * _E01(mesh, v), _PTS)
    assert float(np.asarray(E01.to("1/s")).ravel()[0]) == pytest.approx(0.5 * scale, rel=1e-6)
    assert float(np.asarray(tau.to("Pa")).ravel()[0]) == pytest.approx(1e24 * scale, rel=1e-6)


@pytest.mark.level_2
@pytest.mark.tier_b
def test_two_dimensions_each_come_back_in_their_own_units(units_model):
    """A single uniform factor cannot pass this: viscosity and density have
    different reference scales."""
    eta = uw.expression(r"\eta_{760d}", uw.quantity(1e23, "Pa*s"), "viscosity")
    rho = uw.expression(r"\rho_{760d}", uw.quantity(2700, "kg/m**3"), "density")
    _box()
    assert float(np.asarray(uw.function.evaluate(eta, _PTS).to("Pa*s")).ravel()[0]) == pytest.approx(1e23)
    assert float(np.asarray(uw.function.evaluate(rho, _PTS).to("kg/m**3")).ravel()[0]) == pytest.approx(2700)


# --- solver fields carry units, and a field passed in is kept (#844) --------------


@pytest.mark.level_2
@pytest.mark.tier_b
def test_stokes_creates_its_fields_with_units_in_a_units_model(units_model):
    mesh = _box()
    st = uw.systems.Stokes(mesh)
    assert st.Unknowns.u.units is not None and st.Unknowns.p.units is not None
    assert uw.quantity(1, st.Unknowns.u.units).to("m/s").magnitude > 0
    assert uw.quantity(1, st.Unknowns.p.units).to("Pa").magnitude > 0


@pytest.mark.level_2
@pytest.mark.tier_b
def test_stokes_default_stress_evaluates_in_pascal(units_model):
    mesh = _box()
    st = uw.systems.Stokes(mesh)
    st.constitutive_model = uw.constitutive_models.ViscousFlowModel
    st.constitutive_model.Parameters.shear_viscosity_0 = uw.quantity(1e24, "Pa*s")
    _shear(st.Unknowns.u)
    tau = uw.function.evaluate(st.stress[0, 1], _PTS)
    scale = uw.quantity(2.5, "mm/year").to("m/s").magnitude / 30e3
    assert float(np.asarray(tau.to("Pa")).ravel()[0]) == pytest.approx(1e24 * scale, rel=1e-6)


@pytest.mark.level_2
@pytest.mark.tier_b
def test_stokes_without_units_creates_fields_without_units():
    mesh = _box()
    st = uw.systems.Stokes(mesh)
    assert st.Unknowns.u.units is None and st.Unknowns.p.units is None


def _solve_cavity(st):
    st.constitutive_model = uw.constitutive_models.ViscousFlowModel
    st.constitutive_model.Parameters.shear_viscosity_0 = 1.0
    st.add_dirichlet_bc((1.0, 0.0), "Top")
    for wall in ("Bottom", "Left", "Right"):
        st.add_dirichlet_bc((0.0, 0.0), wall)
    st.petsc_use_pressure_nullspace = True
    st.solve()


@pytest.mark.level_2
@pytest.mark.tier_b
def test_stokes_keeps_a_velocity_passed_without_a_pressure():
    mesh = _box()
    v = uw.discretisation.MeshVariable("v_844", mesh, 2, degree=2)
    st = uw.systems.Stokes(mesh, velocityField=v)
    assert st.Unknowns.u is v
    assert st.Unknowns.p.degree == 1
    _solve_cavity(st)
    assert float(np.abs(np.asarray(v.data)).max()) == pytest.approx(1.0)


@pytest.mark.level_2
@pytest.mark.tier_b
def test_stokes_keeps_a_pressure_passed_without_a_velocity():
    """The solver numbers its own fields since #1170, so a pressure created before
    the velocity Stokes creates beside it is kept, and the solve writes into it."""
    mesh = _box()
    p = uw.discretisation.MeshVariable("p_844", mesh, 1, degree=1)
    st = uw.systems.Stokes(mesh, pressureField=p)
    assert st.Unknowns.p is p
    assert st.Unknowns.u.degree == 2
    _solve_cavity(st)
    # The same problem with the fields Stokes creates itself, on the same mesh.
    reference = uw.systems.Stokes(mesh)
    _solve_cavity(reference)
    assert np.allclose(np.asarray(p.data), np.asarray(reference.Unknowns.p.data),
                       rtol=1e-8, atol=1e-10)
    assert np.allclose(np.asarray(st.Unknowns.u.data),
                       np.asarray(reference.Unknowns.u.data), rtol=1e-8, atol=1e-10)


@pytest.mark.level_2
@pytest.mark.tier_b
def test_a_passed_field_of_the_wrong_degree_is_refused():
    """A passed field whose degree does not match ``degree`` is refused: the field
    created beside it takes its degree from ``degree``, so a P1 velocity would get
    a P1 pressure, and a P2 pressure a P2 velocity with a continuous pressure."""
    mesh = _box()
    # A P1 velocity on simplices is refused outright and pointed to P2/P1 (#1197).
    v1 = uw.discretisation.MeshVariable("v1_844", mesh, 2, degree=1)
    with pytest.raises(ValueError, match="degree=2"):
        uw.systems.Stokes(mesh, velocityField=v1)
    p2 = uw.discretisation.MeshVariable("p2_844", mesh, 1, degree=2)
    with pytest.raises(ValueError, match="degree=3"):
        uw.systems.Stokes(mesh, pressureField=p2)
    # A degree that fits is accepted: P3 velocity, P2 pressure created beside it.
    v3 = uw.discretisation.MeshVariable("v3_844", mesh, 2, degree=3)
    st3 = uw.systems.Stokes(mesh, velocityField=v3, degree=3)
    assert st3.Unknowns.u is v3 and st3.Unknowns.p.degree == 2


@pytest.mark.level_2
@pytest.mark.tier_b
def test_without_reference_quantities_the_solve_stores_what_it_did():
    """The baseline: no units model, so nothing about the stored values changes."""
    mesh = _box()
    st = uw.systems.Stokes(mesh)
    _solve_cavity(st)
    assert st.Unknowns.u.units is None
    assert float(np.abs(np.asarray(st.Unknowns.u.data)).max()) == pytest.approx(1.0)


@pytest.mark.level_2
@pytest.mark.tier_b
def test_stokes_is_refused_in_a_kinematic_model():
    """Length and time but no mass: purely kinematic, so a solver that needs
    stress is refused, naming the missing scale (ruling, 2026-11-13)."""
    uw.get_default_model().set_reference_quantities(
        length=uw.quantity(30, "km"), time=uw.quantity(1, "Myr"))
    try:
        mesh = _box()
        with pytest.raises(ValueError, match="mass"):
            uw.systems.Stokes(mesh)
    finally:
        uw.reset_default_model()


# --- no reference quantities: no units on parameter defaults (#881) ---------------


@pytest.mark.level_2
@pytest.mark.tier_b
def test_viscoplastic_stress_is_plain_without_reference_quantities():
    mesh = _box()
    st = uw.systems.Stokes(mesh)
    st.constitutive_model = uw.constitutive_models.ViscoPlasticFlowModel
    st.constitutive_model.Parameters.shear_viscosity_0 = 1.0
    st.constitutive_model.Parameters.yield_stress = 1
    s = uw.function.evaluate(st.stress, _PTS)
    assert getattr(s, "units", None) is None
    assert uw.get_units(st.stress) is None


# --- points outside the domain (#786) ----------------------------------------------


@pytest.mark.level_2
@pytest.mark.tier_b
def test_a_point_far_outside_the_mesh_is_refused():
    mesh = _box()
    T = uw.discretisation.MeshVariable("T_786", mesh, 1, degree=1)
    T.data[:, 0] = np.asarray(T.coords)[:, 0]
    with pytest.raises(ValueError, match="outside"):
        uw.function.evaluate(T.sym[0], np.array([[6.0e4, -3.0e4], [0.5, 0.5]]))


@pytest.mark.level_2
@pytest.mark.tier_b
def test_a_point_on_or_just_past_the_boundary_is_answered():
    mesh = _box()
    T = uw.discretisation.MeshVariable("T_786b", mesh, 1, degree=1)
    T.data[:, 0] = np.asarray(T.coords)[:, 0]
    pts = np.array([[1.0, 0.5], [1.0 + 1e-9, 0.5], [0.5, -1e-9]])
    vals = np.asarray(uw.function.evaluate(T.sym[0], pts)).ravel()
    assert vals == pytest.approx([1.0, 1.0, 0.5], abs=1e-6)


@pytest.mark.level_2
@pytest.mark.tier_b
def test_a_caller_that_asks_for_the_extrapolation_mask_gets_it_instead():
    mesh = _box()
    T = uw.discretisation.MeshVariable("T_786c", mesh, 1, degree=1)
    T.data[:, 0] = 1.0
    _, mask = uw.function.evaluate(
        T.sym[0], np.array([[6.0e4, -3.0e4], [0.5, 0.5]]), check_extrapolated=True
    )
    assert list(np.asarray(mask).ravel()) == [True, False]


@pytest.mark.level_2
@pytest.mark.tier_b
def test_a_derivative_at_a_point_far_outside_is_refused():
    """#999's case, serial: the velocity gradient and one of its components with
    one point outside the mesh. The refusal comes before any evaluation, so it is
    the same for a derivative as for a field."""
    mesh = _box(0.2)
    x, y = mesh.X
    V = uw.discretisation.MeshVariable("V_999", mesh, 2, degree=2)
    c = np.asarray(V.coords_nd)
    V.data[:, 0] = c[:, 0] ** 2
    V.data[:, 1] = c[:, 0] * c[:, 1]
    pts = np.array([[0.3, 0.4], [0.6, 0.7], [1.5, 0.5]])
    for expr in (V.sym.jacobian(mesh.X[:2]), V.sym[0].diff(x)):
        with pytest.raises(ValueError, match="outside"):
            uw.function.evaluate(expr, pts)
        with pytest.raises(ValueError, match="outside"):
            uw.function.global_evaluate(expr, pts)


@pytest.mark.level_1
@pytest.mark.tier_b
def test_a_variable_passed_itself_is_read_through_its_sym():
    """``evaluate(v, pts)`` with the variable, not ``v.sym``, is answered inside the
    mesh and refused far outside it, as ``v.sym`` is (test_0820 passes ``v``)."""
    mesh = _box()
    v = uw.discretisation.MeshVariable("v_itself_760", mesh, 2, degree=2)
    _shear(v)
    inside = np.asarray(uw.function.evaluate(v, _PTS)).ravel()
    assert inside[0] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="outside"):
        uw.function.evaluate(v, np.array([[6.0e4, -3.0e4]]))


@pytest.mark.level_1
@pytest.mark.tier_b
def test_a_field_inside_a_named_expression_is_checked_too():
    mesh = _box()
    T = uw.discretisation.MeshVariable("T_wrapped_760", mesh, 1, degree=1)
    T.data[:, 0] = 1.0
    wrapped = uw.expression(r"w_{760}", 2 * T.sym[0], "wrapped field")
    with pytest.raises(ValueError, match="outside"):
        uw.function.evaluate(wrapped, np.array([[6.0e4, -3.0e4]]))


@pytest.mark.level_1
@pytest.mark.tier_b
def test_a_dimensionless_field_times_a_dimensional_constant_is_not_refused(units_model):
    """A field declared dimensionless is a known pure number (a weakening
    multiplier, say), unlike a field with no units at all."""
    mesh = _box()
    seed = uw.discretisation.MeshVariable("seed_760", mesh, 1, degree=1, units="dimensionless")
    seed.data[:, 0] = 0.5
    C0 = uw.expression(r"C_{760}", uw.quantity(1.0e6, "Pa"), "cohesion")
    tau = uw.function.evaluate(C0 * seed.sym[0], _PTS)
    assert float(np.asarray(tau.to("Pa")).ravel()[0]) == pytest.approx(5.0e5)


@pytest.mark.level_2
@pytest.mark.tier_b
def test_a_remap_after_a_move_is_not_refused():
    """The library's own resampling at moved nodes can ask about points more than
    a cell outside the old geometry; the far-point refusal is for user queries."""
    mesh = _box()
    T = uw.discretisation.MeshVariable("T_remap_760", mesh, 1, degree=1)
    T.data[:, 0] = np.asarray(T.coords_nd)[:, 0]
    new = np.asarray(mesh._coords).copy() * 1.6      # nodes moved well outside
    mesh.deform(new)
    assert np.isfinite(np.asarray(T.data)).all()


def _T_and_constants(mesh):
    T = uw.discretisation.MeshVariable(f"T_red_{id(mesh)}", mesh, 1, degree=1)
    T.data[:, 0] = 2.0
    e1 = uw.expression(r"\eta_{1,r}", uw.quantity(1e21, "Pa*s"), "eta1")
    e0 = uw.expression(r"\eta_{0,r}", uw.quantity(1e24, "Pa*s"), "eta0")
    return T, e1, e0


@pytest.mark.level_1
@pytest.mark.tier_b
def test_a_viscosity_contrast_beside_a_unitless_field_is_a_pure_number(units_model):
    """``T * eta1/eta0``: the dimensional leaves reduce to a pure number, so this
    is not a mix (H1, review of #1182). 2.0 * 1e-3."""
    T, e1, e0 = _T_and_constants(_box())
    r = uw.function.evaluate(T.sym[0] * e1 / e0, _PTS)
    assert float(np.asarray(r).ravel()[0]) == pytest.approx(2.0e-3)


@pytest.mark.level_1
@pytest.mark.tier_b
def test_an_arrhenius_factor_beside_a_unitless_field_is_a_pure_number(units_model):
    T, _e1, _e0 = _T_and_constants(_box())
    E = uw.expression("E_r", uw.quantity(3.0e5, "J/mol"), "activation energy")
    R = uw.expression("R_r", uw.quantity(8.314, "J/(mol*K)"), "gas constant")
    T0 = uw.expression("T_{0,r}", uw.quantity(1600, "K"), "reference temperature")
    r = uw.function.evaluate(T.sym[0] * sympy.exp(-E / (R * T0)), _PTS)
    assert float(np.asarray(r).ravel()[0]) == pytest.approx(2.0 * np.exp(-3.0e5 / (8.314 * 1600)))


@pytest.mark.level_1
@pytest.mark.tier_b
def test_a_unitless_field_times_one_dimensional_constant_is_still_refused(units_model):
    T, e1, _e0 = _T_and_constants(_box())
    with pytest.raises(ValueError, match="units"):
        uw.function.evaluate(T.sym[0] * e1, _PTS)
    with pytest.raises(ValueError, match="units"):
        uw.function.evaluate(T.sym[0] + e1, _PTS)


@pytest.mark.level_1
@pytest.mark.tier_b
def test_a_p0_pressure_alone_is_pointed_to_the_stable_pair():
    """degree=1 would pair a P0 pressure with a P1 velocity, which locks."""
    mesh = _box()
    p0 = uw.discretisation.MeshVariable("p0_844", mesh, 1, degree=0, continuous=False)
    with pytest.raises(ValueError, match="degree=2"):
        uw.systems.Stokes(mesh, pressureField=p0)


# --- bare numbers for dimensional parameters (ruling, 2026-11-13) ------------------


@pytest.mark.level_1
@pytest.mark.tier_b
def test_a_bare_viscosity_is_refused_in_a_units_model(units_model):
    st = uw.systems.Stokes(_box())
    st.constitutive_model = uw.constitutive_models.ViscousFlowModel
    with pytest.raises(ValueError, match=r"uw\.quantity\(1\.0, \"Pa\*s\"\)"):
        st.constitutive_model.Parameters.shear_viscosity_0 = 1.0
    st.constitutive_model.Parameters.shear_viscosity_0 = uw.quantity(1e21, "Pa*s")


@pytest.mark.level_1
@pytest.mark.tier_b
def test_zero_and_numbers_inside_expressions_are_not_refused(units_model):
    st = uw.systems.Stokes(_box())
    st.constitutive_model = uw.constitutive_models.ViscoPlasticFlowModel
    P = st.constitutive_model.Parameters
    P.yield_stress_min = 0
    eta = uw.expression(r"\eta_{b}", uw.quantity(1e21, "Pa*s"), "viscosity")
    P.shear_viscosity_0 = 2 * eta


@pytest.mark.level_1
@pytest.mark.tier_b
def test_a_bare_viscosity_is_fine_without_reference_quantities():
    st = uw.systems.Stokes(_box())
    st.constitutive_model = uw.constitutive_models.ViscousFlowModel
    st.constitutive_model.Parameters.shear_viscosity_0 = 1.0


@pytest.mark.level_2
@pytest.mark.tier_b
def test_the_default_viscosity_is_refused_when_first_read(units_model):
    """The default viscosity 1 has no units in a units model. It used to give a
    stress of 3.17e-16 labelled 1/s; it is refused at the first evaluate or solve
    that reads it."""
    mesh = _box()
    st = uw.systems.Stokes(mesh)
    st.constitutive_model = uw.constitutive_models.ViscousFlowModel
    with pytest.raises(ValueError, match="left at its default"):
        uw.function.evaluate(st.stress[0, 1], _PTS)
    st.add_dirichlet_bc((uw.quantity(1, "cm/yr"), uw.quantity(0, "cm/yr")), "Top")
    st.add_dirichlet_bc((uw.quantity(0, "cm/yr"), uw.quantity(0, "cm/yr")), "Bottom")
    with pytest.raises(ValueError, match="left at its default"):
        st.solve()


# --- dimensional arguments to transcendental functions -----------------------------


def _arrhenius_constants():
    e1 = uw.expression(r"\eta_{1,t}", uw.quantity(1e21, "Pa*s"), "eta1")
    e0 = uw.expression(r"\eta_{0,t}", uw.quantity(1e24, "Pa*s"), "eta0")
    E = uw.expression("E_t", uw.quantity(3.0e5, "J/mol"), "activation energy")
    R = uw.expression("R_t", uw.quantity(8.314, "J/(mol*K)"), "gas constant")
    T0 = uw.expression("T_{0,t}", uw.quantity(1600, "K"), "reference temperature")
    return e1, e0, E, R, T0


@pytest.mark.level_1
@pytest.mark.tier_b
@pytest.mark.parametrize("func", ["exp", "log", "sin", "tanh"])
def test_a_dimensional_argument_is_refused(units_model, func):
    """``exp(eta1)`` has no meaning: a transcendental function needs a
    dimensionless argument (``T*exp(eta1)`` was accepted)."""
    _box()
    e1, _e0, _E, _R, _T0 = _arrhenius_constants()
    with pytest.raises(ValueError, match=func):
        uw.function.evaluate(getattr(sympy, func)(e1), _PTS)


@pytest.mark.level_1
@pytest.mark.tier_b
def test_a_dimensional_exponent_is_refused(units_model):
    _box()
    e1, _e0, _E, _R, _T0 = _arrhenius_constants()
    with pytest.raises(ValueError, match="power"):
        uw.function.evaluate(sympy.Integer(2) ** e1, _PTS)


@pytest.mark.level_1
@pytest.mark.tier_b
def test_dimensionless_arguments_are_accepted(units_model):
    _box()
    e1, e0, E, R, T0 = _arrhenius_constants()
    r1 = uw.function.evaluate(sympy.exp(e1 / e0), _PTS)
    r2 = uw.function.evaluate(sympy.exp(-E / (R * T0)), _PTS)
    assert float(np.asarray(r1).ravel()[0]) == pytest.approx(np.exp(1e-3))
    assert float(np.asarray(r2).ravel()[0]) == pytest.approx(np.exp(-3.0e5 / (8.314 * 1600)))


@pytest.mark.level_1
@pytest.mark.tier_b
def test_coordinates_divided_by_a_length_are_dimensionless_arguments(units_model):
    """``sin(pi*x/W)`` and ``exp(x/L)``: a coordinate carries length, so divided by
    a length it is a dimensionless argument (a regression found in the parallel review of #1197)."""
    mesh = _box()
    x, y = mesh.X
    W = uw.expression("W_c", uw.quantity(30, "km"), "width")
    r = uw.function.evaluate(sympy.sin(sympy.pi * x / W) + sympy.exp(x / W), _PTS)
    assert float(np.asarray(r).ravel()[0]) == pytest.approx(1.0 + np.exp(0.5))


@pytest.mark.level_1
@pytest.mark.tier_b
def test_a_bare_coordinate_in_a_function_is_refused_and_the_message_shows_the_fix(units_model):
    """``sin(pi*x)`` is refused (Louis's ruling): the message names the coordinate
    and shows the division by a length."""
    mesh = _box()
    x, _y = mesh.X
    with pytest.raises(ValueError, match=r"is a length here.*/W"):
        uw.function.evaluate(sympy.sin(sympy.pi * x), _PTS)


@pytest.mark.level_1
@pytest.mark.tier_b
@pytest.mark.parametrize("func", ["erfc", "asinh", "atanh"])
def test_every_applied_function_needs_a_dimensionless_argument(units_model, func):
    """By rule, not a list: functions beyond exp, log and the trigonometric ones."""
    _box()
    e1, _e0, _E, _R, _T0 = _arrhenius_constants()
    with pytest.raises(ValueError, match=func):
        uw.function.evaluate(getattr(sympy, func)(e1), _PTS)


@pytest.mark.level_1
@pytest.mark.tier_b
def test_a_dimensional_argument_is_refused_at_the_parameter_setter(units_model):
    """A viscosity of eta0*exp(eta1) would run a solve; it is refused when set."""
    st = uw.systems.Stokes(_box())
    st.constitutive_model = uw.constitutive_models.ViscousFlowModel
    e1, e0, _E, _R, _T0 = _arrhenius_constants()
    with pytest.raises(ValueError, match="exp"):
        st.constitutive_model.Parameters.shear_viscosity_0 = e0 * sympy.exp(e1)
    st.constitutive_model.Parameters.shear_viscosity_0 = e0 * sympy.exp(-e1 / e0)


# --- The parallel review of #1197 at cca957b4 -------------------------------------
# The verdict was cached per expression; a named expression keeps its identity
# when its value is reassigned, so the verdict went stale in both directions.


@pytest.mark.level_1
@pytest.mark.tier_b
def test_a_constant_made_dimensionless_after_a_refusal_is_accepted(units_model):
    _box()
    eta = uw.expression(r"\eta_{4}", uw.quantity(1e21, "Pa*s"), "made dimensionless later")
    with pytest.raises(ValueError, match="exp"):
        uw.function.evaluate(sympy.exp(eta), _PTS)
    eta.sym = 0.5
    r = uw.function.evaluate(sympy.exp(eta), _PTS)
    assert float(np.asarray(r).ravel()[0]) == pytest.approx(np.exp(0.5))


@pytest.mark.level_1
@pytest.mark.tier_b
def test_a_constant_made_dimensional_after_an_acceptance_is_refused(units_model):
    _box()
    eta = uw.expression(r"\eta_{5}", 0.5, "made dimensional later")
    uw.function.evaluate(sympy.exp(eta), _PTS)
    eta.sym = uw.quantity(1e21, "Pa*s")
    with pytest.raises(ValueError, match="exp"):
        uw.function.evaluate(sympy.exp(eta), _PTS)


@pytest.mark.level_1
@pytest.mark.tier_b
def test_a_length_scale_made_a_number_after_an_acceptance_is_refused(units_model):
    mesh = _box()
    x, _y = mesh.X
    W = uw.expression("W_2", uw.quantity(30, "km"), "made a number later")
    uw.function.evaluate(sympy.exp(x / W), _PTS)
    W.sym = 2.0
    with pytest.raises(ValueError, match="N.x/W"):
        uw.function.evaluate(sympy.exp(x / W), _PTS)


@pytest.mark.level_1
@pytest.mark.tier_b
def test_the_verdict_cache_is_bounded(units_model):
    from underworld3.function import functions_unit_system as fus
    _box()
    _e1, e0, _E, _R, _T0 = _arrhenius_constants()
    for k in range(2000):
        fus._refuse_dimensional_function_argument(sympy.exp(e0 / e0 * (k + 1)))
    assert len(fus._argument_dimension_cache) <= fus._ARGUMENT_DIMENSION_CACHE_SIZE
    assert len(fus._expression_verdict_cache) <= fus._ARGUMENT_DIMENSION_CACHE_SIZE


@pytest.mark.level_1
@pytest.mark.tier_b
def test_atan2_of_two_lengths_is_an_angle(units_model):
    """The angle of a ratio: its two arguments share a dimension."""
    mesh = _box()
    x, y = mesh.X
    r = uw.function.evaluate(sympy.atan2(y, x), _PTS)
    assert float(np.asarray(r).ravel()[0]) == pytest.approx(np.pi / 4)
    e1, *_ = _arrhenius_constants()
    with pytest.raises(ValueError, match="atan2"):
        uw.function.evaluate(sympy.atan2(y, e1), _PTS)


@pytest.mark.level_1
@pytest.mark.tier_b
def test_the_annulus_angle_evaluates_in_a_units_model(units_model):
    """The library's own theta, Piecewise((0, x == 0), (atan2(y, x), True))."""
    ann = uw.meshing.Annulus(radiusOuter=1.0, radiusInner=0.5, cellSize=0.2)
    point = np.array([[0.7, 0.3]])
    r = uw.function.evaluate(ann.CoordinateSystem.R[1], point)
    assert float(np.asarray(r).ravel()[0]) == pytest.approx(np.arctan2(0.3, 0.7))


@pytest.mark.level_1
@pytest.mark.tier_b
def test_a_bare_coordinate_in_the_body_force_is_refused_when_set(units_model):
    mesh = _box()
    x, _y = mesh.X
    st = uw.systems.Stokes(mesh)
    f = uw.expression("f_b", uw.quantity(1.0, "Pa/m"), "force density")
    with pytest.raises(ValueError, match="bodyforce"):
        st.bodyforce = sympy.Matrix([0, f * sympy.sin(sympy.pi * x)])
    W = uw.expression("W_b", uw.quantity(30, "km"), "width")
    st.bodyforce = sympy.Matrix([0, f * sympy.sin(sympy.pi * x / W)])


@pytest.mark.level_1
@pytest.mark.tier_b
def test_a_bare_coordinate_in_an_integral_is_refused(units_model):
    mesh = _box()
    x, _y = mesh.X
    uw.discretisation.MeshVariable("q_i", mesh, 1, degree=1)   # PETSc integrates over a field
    with pytest.raises(ValueError, match="Integral"):
        uw.maths.Integral(mesh, sympy.sin(sympy.pi * x))
    W = uw.expression("W_i", uw.quantity(30, "km"), "width")
    uw.maths.Integral(mesh, sympy.sin(sympy.pi * x / W)).evaluate()


@pytest.mark.level_2
@pytest.mark.tier_b
def test_a_parameter_whose_inner_value_becomes_dimensional_is_refused_at_the_solve(units_model):
    """Set when dimensionless, made dimensional afterwards: the solve checks."""
    st = uw.systems.Stokes(_box())
    st.constitutive_model = uw.constitutive_models.ViscousFlowModel
    _e1, e0, _E, _R, _T0 = _arrhenius_constants()
    k = uw.expression("k_s", 0.5, "made dimensional later")
    st.constitutive_model.Parameters.shear_viscosity_0 = e0 * sympy.exp(k)
    for wall in ("Top", "Bottom", "Left", "Right"):
        st.add_essential_bc((0.0, 0.0), wall)
    k.sym = uw.quantity(1e21, "Pa*s")
    with pytest.raises(ValueError, match="solve"):
        st.solve()


@pytest.mark.level_1
@pytest.mark.tier_b
def test_the_hint_for_a_field_points_to_a_reference_not_a_coordinate(units_model):
    mesh = _box()
    T = uw.discretisation.MeshVariable("T_h", mesh, 1, degree=1, units="K")
    with pytest.raises(ValueError) as refused:
        uw.function.evaluate(sympy.exp(T.sym[0]), _PTS)
    assert "coordinate" not in str(refused.value)
    assert "T/T0" in str(refused.value)


@pytest.mark.level_1
@pytest.mark.tier_b
def test_the_hint_for_a_power_shows_the_power(units_model):
    mesh = _box()
    x, _y = mesh.X
    with pytest.raises(ValueError, match=r"2\*\*\(\.\.\. N\.x/W \.\.\.\)"):
        uw.function.evaluate(2 ** x, _PTS)


# --- The parallel review of #1197 at 883f1c52 -------------------------------------
# get_units read a sum of dimensionless terms as "unknown", and then took the
# units of the first field in it: T/T0 - 1 came back in kelvin, so the
# normalised Arrhenius factor was refused while the same factor written as a
# product was accepted.


def _temperature_field(mesh):
    """1400 K. The model has no temperature reference, so kelvin runs at scale
    1 and the model value is written directly. (With a temperature reference
    E/R is not divided by it, a separate defect: UNFILED item 17.)"""
    T = uw.discretisation.MeshVariable("T_a", mesh, 1, degree=1, units="K")
    T.data[:] = 1400.0
    return T


@pytest.mark.level_1
@pytest.mark.tier_b
@pytest.mark.parametrize("form", ["T/T0 - 1", "E/(R T) - E/(R T0)", "T/T0 + x/W", "E (1/T - 1/T0)/R"])
def test_a_sum_of_dimensionless_terms_is_a_dimensionless_argument(units_model, form):
    mesh = _box()
    x, _y = mesh.X
    T = _temperature_field(mesh).sym[0]
    _e1, _e0, E, R, T0 = _arrhenius_constants()
    W = uw.expression("W_a", uw.quantity(30, "km"), "width")
    argument = {"T/T0 - 1": T / T0 - 1,
                "E/(R T) - E/(R T0)": E / (R * T) - E / (R * T0),
                "T/T0 + x/W": T / T0 + x / W,
                "E (1/T - 1/T0)/R": E * (1 / T - 1 / T0) / R}[form]
    assert uw.get_units(argument) == uw.units.dimensionless
    uw.function.evaluate(sympy.exp(argument), _PTS)


@pytest.mark.level_1
@pytest.mark.tier_b
def test_the_two_normalised_arrhenius_forms_evaluate_equal(units_model):
    mesh = _box()
    T = _temperature_field(mesh).sym[0]
    _e1, _e0, E, R, T0 = _arrhenius_constants()
    as_a_sum = uw.function.evaluate(sympy.exp(E / (R * T) - E / (R * T0)), _PTS)
    as_a_product = uw.function.evaluate(sympy.exp(E * (1 / T - 1 / T0) / R), _PTS)
    expected = np.exp(3.0e5 / 8.314 * (1 / 1400.0 - 1 / 1600.0))
    assert float(np.asarray(as_a_sum).ravel()[0]) == pytest.approx(expected, rel=1e-6)
    assert float(np.asarray(as_a_product).ravel()[0]) == pytest.approx(expected, rel=1e-6)


@pytest.mark.level_1
@pytest.mark.tier_b
def test_a_sum_of_terms_with_different_dimensions_is_refused_naming_them(units_model):
    mesh = _box()
    T = _temperature_field(mesh).sym[0]
    W = uw.expression("W_m", uw.quantity(30, "km"), "width")
    with pytest.raises(ValueError, match="different dimensions") as refused:
        uw.function.evaluate(T + W, _PTS)
    assert "W_m" in str(refused.value) and "T_a" in str(refused.value)


# --- The parallel review of #1197 at 7355f469 -------------------------------------


@pytest.mark.level_1
@pytest.mark.tier_b
@pytest.mark.parametrize("form", ["T/T0 + k", "beta*C - gamma*T/T0"])
def test_a_plain_parameter_or_unitless_field_beside_a_ratio_is_a_pure_number(units_model, form):
    """A term with no units beside a dimensionless ratio is a pure number; the
    sum does not take the first field's kelvin."""
    mesh = _box()
    T = _temperature_field(mesh).sym[0]
    C = uw.discretisation.MeshVariable("C_a", mesh, 1, degree=1)
    C.data[:] = 0.3
    _e1, _e0, _E, _R, T0 = _arrhenius_constants()
    k = uw.expression("k_a", 0.5, "plain parameter")
    beta = uw.expression(r"\beta_a", 2.0, "plain parameter")
    gamma = uw.expression(r"\gamma_a", 4.0, "plain parameter")
    argument, expected = {
        "T/T0 + k": (T / T0 + k, 1400 / 1600 + 0.5),
        "beta*C - gamma*T/T0": (beta * C.sym[0] - gamma * T / T0, 0.6 - 4 * 1400 / 1600),
    }[form]
    assert uw.get_units(argument) == uw.units.dimensionless
    r = uw.function.evaluate(sympy.exp(argument), _PTS)
    assert float(np.asarray(r).ravel()[0]) == pytest.approx(np.exp(expected), rel=1e-9)


@pytest.mark.level_1
@pytest.mark.tier_b
def test_a_mismatched_sum_is_refused_at_the_setter(units_model):
    """eta0 + T, Pa s plus K, outside any function."""
    mesh = _box()
    T = _temperature_field(mesh).sym[0]
    st = uw.systems.Stokes(mesh)
    st.constitutive_model = uw.constitutive_models.ViscousFlowModel
    _e1, e0, _E, _R, _T0 = _arrhenius_constants()
    with pytest.raises(ValueError, match="different dimensions"):
        st.constitutive_model.Parameters.shear_viscosity_0 = e0 + T


@pytest.mark.level_1
@pytest.mark.tier_b
def test_the_mismatch_message_prints_a_negated_constant_as_its_number(units_model):
    mesh = _box()
    x, _y = mesh.X
    c = uw.quantity(-3.5, "K")
    with pytest.raises(ValueError) as refused:
        uw.function.evaluate(x - c, _PTS)
    assert "--" not in str(refused.value)
    assert "3.5" in str(refused.value) and "same dimension" in str(refused.value)


# --- The parallel review of #1197 at 5bac99b5 -----------------------------
# Min, Max and Piecewise read as pure numbers, so a viscosity floor, cap or
# layer beside a viscosity was a mismatched sum.


def _stokes_with(viscosity):
    mesh = _box()
    st = uw.systems.Stokes(mesh)
    st.constitutive_model = uw.constitutive_models.ViscousFlowModel
    st.constitutive_model.Parameters.shear_viscosity_0 = viscosity
    for wall in ("Top", "Bottom", "Left", "Right"):
        st.add_essential_bc((0.0, 0.0), wall)
    return st


@pytest.mark.level_2
@pytest.mark.tier_b
@pytest.mark.parametrize("form", ["floor and cap", "layer"])
def test_a_viscosity_with_min_max_or_piecewise_sets_and_solves(units_model, form):
    e1, e0, E, R, T0 = _arrhenius_constants()
    eta_max = uw.expression(r"\eta_{max}", uw.quantity(1e25, "Pa*s"), "cap")
    W = uw.expression("W_p", uw.quantity(30, "km"), "width")
    mesh = _box()
    x, _y = mesh.X
    viscosity = {
        "floor and cap": e1 + sympy.Min(e1 * sympy.exp(E / (R * T0)), eta_max),
        "layer": e0 + sympy.Piecewise((e1, x > W / 2), (e0, True)),
    }[form]
    assert uw.get_units(viscosity) is not None
    st = uw.systems.Stokes(mesh)
    st.constitutive_model = uw.constitutive_models.ViscousFlowModel
    st.constitutive_model.Parameters.shear_viscosity_0 = viscosity
    for wall in ("Top", "Bottom", "Left", "Right"):
        st.add_essential_bc((0.0, 0.0), wall)
    st.solve()


@pytest.mark.level_1
@pytest.mark.tier_b
def test_max_of_two_temperatures_over_one_is_dimensionless(units_model):
    mesh = _box()
    T = _temperature_field(mesh).sym[0]
    _e1, _e0, _E, _R, T0 = _arrhenius_constants()          # T0 1600 K, T 1400 K
    r = uw.function.evaluate(sympy.exp(sympy.Max(T, T0) / T0 - 1), _PTS)
    assert float(np.asarray(r).ravel()[0]) == pytest.approx(1.0)


@pytest.mark.level_1
@pytest.mark.tier_b
def test_a_min_of_different_dimensions_is_refused(units_model):
    mesh = _box()
    T = _temperature_field(mesh).sym[0]
    e1, *_ = _arrhenius_constants()
    with pytest.raises(ValueError, match="Min of terms with different dimensions"):
        uw.function.evaluate(sympy.Min(e1, T), _PTS)


@pytest.mark.level_1
@pytest.mark.tier_b
@pytest.mark.parametrize("form", ["number", "dimensionless quantity", "non-dimensionalised"])
def test_a_dimensionless_constant_beside_a_length_is_read_in_model_units(units_model, form):
    """Dimensionless is dimensionless, whatever form it comes in."""
    mesh = _box()
    x, _y = mesh.X
    c = {"number": 0.25,
         "dimensionless quantity": uw.quantity(0.25, "dimensionless"),
         "non-dimensionalised": uw.non_dimensionalise(uw.quantity(7.5, "km"))}[form]
    r = uw.function.evaluate(x - c, _PTS)
    assert float(np.asarray(getattr(r, "magnitude", r)).ravel()[0]) == pytest.approx(
        float(np.asarray(uw.function.evaluate(x - 0.25, _PTS).magnitude).ravel()[0]))


@pytest.mark.level_2
@pytest.mark.tier_b
def test_a_sum_made_mismatched_by_a_reassignment_is_refused_at_the_solve(units_model):
    """A sum with a coordinate in it (a sum of constants only is folded into one
    constant when set, and does not follow its parts)."""
    _e1, e0, _E, _R, _T0 = _arrhenius_constants()
    k = uw.expression("k_v", uw.quantity(1e22, "Pa*s"), "made a temperature later")
    W = uw.expression("W_v", uw.quantity(30, "km"), "width")
    mesh = _box()
    x = mesh.X[0]
    st = uw.systems.Stokes(mesh)
    st.constitutive_model = uw.constitutive_models.ViscousFlowModel
    st.constitutive_model.Parameters.shear_viscosity_0 = e0 + k * x / W
    for wall in ("Top", "Bottom", "Left", "Right"):
        st.add_essential_bc((0.0, 0.0), wall)
    st.solve()
    k.sym = uw.quantity(300, "K")
    with pytest.raises(ValueError, match="different dimensions"):
        st.solve()



# --- The parallel review of #1197 at 199955d2 ----------------------------


@pytest.mark.level_1
@pytest.mark.tier_b
def test_a_plastic_branch_with_a_velocity_without_units_is_not_refused(units_model):
    """The Spiegelman form: with a velocity field without units the strain-rate
    invariant has none, so C/(2*edot_II) reads as Pa; its units are partly
    unknown and it is not compared with the viscosity."""
    mesh = _box()
    v = uw.discretisation.MeshVariable("v_pl", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable("p_pl", mesh, 1, degree=1)
    st = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    st.constitutive_model = uw.constitutive_models.ViscousFlowModel
    _e1, e0, _E, _R, _T0 = _arrhenius_constants()
    C = uw.expression("C_pl", uw.quantity(1e8, "Pa"), "cohesion")
    edot_II = st.Unknowns.Einv2
    st.constitutive_model.Parameters.shear_viscosity_0 = sympy.Min(e0, C / (2 * edot_II))


@pytest.mark.level_1
@pytest.mark.tier_b
def test_max_with_the_field_above_the_reference_gives_its_value(units_model):
    mesh = _box()
    T = _temperature_field(mesh).sym[0]                     # 1400 K
    T0 = uw.expression("T_{0,m}", uw.quantity(1000, "K"), "reference temperature")
    r = uw.function.evaluate(sympy.exp(sympy.Max(T, T0) / T0 - 1), _PTS)
    assert float(np.asarray(r).ravel()[0]) == pytest.approx(np.exp(0.4))


# --- The parallel review of #1197 at cace7153 ----------------------------


@pytest.mark.level_1
@pytest.mark.tier_b
def test_a_max_with_a_branch_of_unknown_units_is_unknown(units_model):
    """Max(T, x*U), U a field without units: not kelvin (the x*U branch's model
    value labelled with T's units), but unknown."""
    mesh = _box()
    x, _y = mesh.X
    T = _temperature_field(mesh).sym[0]
    U = uw.discretisation.MeshVariable("U_m", mesh, 1, degree=1)
    U.data[:] = 2.0
    expression = sympy.Max(T, x * U.sym[0])
    assert uw.get_units(expression) is None
    r = uw.function.evaluate(expression, _PTS)
    assert not hasattr(r, "units") or uw.get_units(r) is None or not dict(
        (1 * uw.units(str(uw.get_units(r)))).dimensionality)


@pytest.mark.level_1
@pytest.mark.tier_b
def test_a_known_unit_product_with_a_unitless_field_in_a_function_is_compared(units_model):
    """T*exp(U) is a temperature: U is inside a function, whose result is a pure
    number, so the sum with a viscosity is refused."""
    mesh = _box()
    T = _temperature_field(mesh).sym[0]
    U = uw.discretisation.MeshVariable("U_e", mesh, 1, degree=1)
    _e1, e0, _E, _R, _T0 = _arrhenius_constants()
    with pytest.raises(ValueError, match="different dimensions"):
        uw.function.evaluate(T * sympy.exp(U.sym[0]) + e0, _PTS)


@pytest.mark.level_1
@pytest.mark.tier_b
def test_a_regularised_plastic_branch_with_a_velocity_without_units_is_not_refused(units_model):
    """Spiegelman's denominator: a named epsilon beside the strain-rate
    invariant. A constant does not make the sum known."""
    mesh = _box()
    v = uw.discretisation.MeshVariable("v_rg", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable("p_rg", mesh, 1, degree=1)
    st = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    st.constitutive_model = uw.constitutive_models.ViscousFlowModel
    _e1, e0, _E, _R, _T0 = _arrhenius_constants()
    C = uw.expression("C_rg", uw.quantity(1e8, "Pa"), "cohesion")
    eps = uw.expression(r"\varepsilon_{rg}", 1e-12, "regularisation")
    st.constitutive_model.Parameters.shear_viscosity_0 = sympy.Min(
        e0, C / (2 * eps + 2 * st.Unknowns.Einv2))
