r"""Without reference quantities, a quantity stands for its SI base value (#1325).

In a model with no reference quantities, a quantity given in units other than SI
base units reached the kernels by its bare magnitude: a viscosity of 1e-6 MPa s
was used as 1e-6 Pa s (velocity a million times too high), a diffusivity in mm²/s
as m²/s, a permeability in mm/s as m/s, a body force in kPa/m as Pa/m, a source in
K/hour as K/s, and ``evaluate`` of 1000 mm gave 1000. Boundary values given as
quantities were converted already.

Each case solves (or evaluates) the same physical problem with the value in SI
units and in other units: the answers must agree. Plain numbers and SI quantities
give bit-identical answers to each other, as before.
"""
import numpy as np
import pytest
import sympy
import underworld3 as uw

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b]

q = uw.quantity


def _expr(name, value):
    return uw.expression(name, value, name)


@pytest.fixture(autouse=True)
def no_references():
    uw.reset_default_model()
    yield
    uw.reset_default_model()


def _box():
    return uw.meshing.StructuredQuadBox(elementRes=(4, 4), minCoords=(0.0, 0.0),
                                        maxCoords=(1000.0, 1000.0))


def _poisson(kappa=1.0, f=1e-3, left=0.0, flux=None):
    mesh = _box()
    T = uw.discretisation.MeshVariable("T", mesh, 1, degree=1)
    s = uw.systems.Poisson(mesh, u_Field=T)
    s.constitutive_model = uw.constitutive_models.DiffusionModel
    s.constitutive_model.Parameters.diffusivity = kappa
    s.f = f
    s.add_dirichlet_bc(left, "Left")
    s.add_dirichlet_bc(0.0, "Right")
    if flux is not None:
        s.add_natural_bc(flux, "Top")
    s.solve()
    return np.array(T.data)


def _stokes(eta=1.0, bodyforce=(0.0, -1.0), lid=0.0):
    mesh = _box()
    s = uw.systems.Stokes(mesh)
    s.constitutive_model = uw.constitutive_models.ViscousFlowModel
    s.constitutive_model.Parameters.shear_viscosity_0 = eta
    s.bodyforce = bodyforce
    s.add_dirichlet_bc((lid, 0.0), "Top")
    s.add_dirichlet_bc((0.0, 0.0), "Bottom")
    s.add_dirichlet_bc((None, 0.0), "Left")
    s.add_dirichlet_bc((None, 0.0), "Right")
    s.solve()
    return np.array(s.Unknowns.u.data)


def _darcy(k=1e-5, f=1e-6):
    mesh = _box()
    h = uw.discretisation.MeshVariable("h", mesh, 1, degree=1)
    v = uw.discretisation.MeshVariable("v", mesh, 2, degree=1)
    s = uw.systems.SteadyStateDarcy(mesh, h_Field=h, v_Field=v)
    s.constitutive_model = uw.constitutive_models.DarcyFlowModel
    s.constitutive_model.Parameters.permeability = k
    s.constitutive_model.Parameters.s = sympy.Matrix([0, 0]).T
    s.f = f
    s.add_dirichlet_bc(0.0, "Left")
    s.add_dirichlet_bc(0.0, "Right")
    s.solve()
    return np.array(h.data)


def _advdiff(kappa=1.0):
    mesh = _box()
    T = uw.discretisation.MeshVariable("T", mesh, 1, degree=1)
    V = uw.discretisation.MeshVariable("V", mesh, 2, degree=2)
    s = uw.systems.AdvDiffusionSLCN(mesh, u_Field=T, V_fn=V.sym)
    s.constitutive_model = uw.constitutive_models.DiffusionModel
    s.constitutive_model.Parameters.diffusivity = kappa
    s.add_dirichlet_bc(1.0, "Left")
    s.add_dirichlet_bc(0.0, "Right")
    s.solve(timestep=1e5)
    return np.array(T.data)


def _evaluate(value):
    return np.asarray(uw.function.evaluate(value, np.array([[500.0, 500.0]]))).ravel()


def _field_times(evaluate, value):
    """A field times a quantity expression, as a model's expressions are."""
    mesh = _box()
    T = uw.discretisation.MeshVariable("T_ev", mesh, 1, degree=1)
    T.data[...] = 2.0
    return np.asarray(evaluate(T.sym[0] * value, np.array([[500.0, 500.0]]))).ravel()


# (name, run, the value in SI units, the same value in other units); the values
# are made inside the test (lambdas), not at import
_CASES = [
    ("poisson-diffusivity-quantity", lambda v: _poisson(kappa=v),
     lambda: q(1.0, "m**2/s"), lambda: q(1e6, "mm**2/s")),
    ("poisson-diffusivity-expression", lambda v: _poisson(kappa=v),
     lambda: _expr("k_si", q(1.0, "m**2/s")), lambda: _expr("k_mm", q(1e6, "mm**2/s"))),
    ("poisson-source-quantity", lambda v: _poisson(f=v),
     lambda: q(1e-3, "K/s"), lambda: q(3.6, "K/hour")),
    ("darcy-source-quantity", lambda v: _darcy(f=v),
     lambda: q(1e-6, "1/s"), lambda: q(3.6e-3, "1/hour")),
    ("poisson-source-expression", lambda v: _poisson(f=v),
     lambda: _expr("f_si", q(1e-3, "K/s")), lambda: _expr("f_h", q(3.6, "K/hour"))),
    ("poisson-dirichlet-quantity", lambda v: _poisson(left=v),
     lambda: q(1.0, "K"), lambda: q(1000.0, "mK")),
    ("poisson-flux-quantity", lambda v: _poisson(flux=v),
     lambda: q(1e-3, "K*m/s"), lambda: q(1.0, "K*mm/s")),
    ("advdiff-diffusivity-quantity", lambda v: _advdiff(kappa=v),
     lambda: q(1.0, "m**2/s"), lambda: q(1e6, "mm**2/s")),
    ("darcy-permeability-quantity", lambda v: _darcy(k=v),
     lambda: q(1e-5, "m/s"), lambda: q(1e-2, "mm/s")),
    ("stokes-viscosity-quantity", lambda v: _stokes(eta=v),
     lambda: q(1.0, "Pa*s"), lambda: q(1e-6, "MPa*s")),
    ("stokes-viscosity-expression", lambda v: _stokes(eta=v),
     lambda: _expr("e_si", q(1.0, "Pa*s")), lambda: _expr("e_mpa", q(1e-6, "MPa*s"))),
    ("stokes-velocity-bc-quantity", lambda v: _stokes(bodyforce=(0.0, 0.0), lid=v),
     lambda: q(1.0, "m/s"), lambda: q(100.0, "cm/s")),
    ("stokes-bodyforce-quantity", lambda v: _stokes(bodyforce=(0.0, v)),
     lambda: q(-1.0, "Pa/m"), lambda: q(-1e-3, "kPa/m")),
    ("stokes-bodyforce-expression", lambda v: _stokes(bodyforce=sympy.Matrix([[0, v]])),
     lambda: _expr("g_si", q(-1.0, "Pa/m")), lambda: _expr("g_k", q(-1e-3, "kPa/m"))),
    ("evaluate-expression", _evaluate,
     lambda: _expr("L_si", q(1.0, "m")), lambda: _expr("L_mm", q(1000.0, "mm"))),
    ("evaluate-field-times-expression", lambda v: _field_times(uw.function.evaluate, v),
     lambda: _expr("Lf_si", q(1.0, "m")), lambda: _expr("Lf_mm", q(1000.0, "mm"))),
    ("global-evaluate-field-times-expression",
     lambda v: _field_times(uw.function.global_evaluate, v),
     lambda: _expr("Lg_si", q(1.0, "m")), lambda: _expr("Lg_mm", q(1000.0, "mm"))),
]


@pytest.mark.parametrize("name, run, si, other", _CASES, ids=[c[0] for c in _CASES])
def test_a_quantity_in_any_units_gives_the_si_answer(name, run, si, other):
    a, b = run(si()), run(other())
    scale = np.abs(a).max()
    assert scale > 0
    # round-off near zero in an iterative solve is relative to the field's size
    assert np.allclose(b, a, rtol=1e-9, atol=1e-9 * scale), name


@pytest.mark.parametrize("name, run, plain, si", [
    ("poisson-diffusivity", lambda v: _poisson(kappa=v), 2.0, lambda: q(2.0, "m**2/s")),
    ("stokes-viscosity", lambda v: _stokes(eta=v), 3.0, lambda: q(3.0, "Pa*s")),
    ("darcy-permeability", lambda v: _darcy(k=v), 2e-5, lambda: q(2e-5, "m/s")),
], ids=["poisson", "stokes", "darcy"])
def test_a_plain_number_and_an_si_quantity_are_bit_identical(name, run, plain, si):
    """Bitwise in serial. On more than one rank a parallel solve is not bitwise
    repeatable even for the same input (two plain Stokes solves at 4 ranks differ
    by about 4e-16 of the field's size), so there the bound is round-off: 1e-12 of
    the field's largest value, far below any units slip (a factor of 1000 or more)."""
    a, b = run(plain), run(si())
    if uw.mpi.size == 1:
        assert np.array_equal(a, b), name
    else:
        # global maxima, so every rank passes or fails together
        MAX = uw.mpi._MPI.MAX
        scale = uw.mpi.comm.allreduce(float(np.abs(a).max()) if a.size else 0.0, op=MAX)
        diff = uw.mpi.comm.allreduce(float(np.abs(b - a).max()) if a.size else 0.0, op=MAX)
        assert scale > 0, name
        assert diff <= 1e-12 * scale, (name, diff, scale)


def test_a_temperature_parameter_is_its_absolute_or_difference_value():
    """An offset temperature is a point, read as its absolute temperature; a
    difference is a difference (pint's offset-temperature rules), never a bare 20."""
    assert _evaluate(_expr("T20c", q(20.0, "degC")))[0] == pytest.approx(293.15)
    assert _evaluate(_expr("T68f", q(68.0, "degF")))[0] == pytest.approx(293.15)
    assert _evaluate(_expr("dT5", q(5.0, "delta_degC")))[0] == pytest.approx(5.0)
    assert _evaluate(_expr("dT9f", q(9.0, "delta_degF")))[0] == pytest.approx(5.0)


def test_non_dimensionalise_without_references_is_the_si_value():
    assert float(uw.non_dimensionalise(q(1000.0, "mm"))) == pytest.approx(1.0)
    assert float(uw.non_dimensionalise(q(1.0, "MPa*s"))) == pytest.approx(1e6)
    assert float(uw.non_dimensionalise(3.0 * uw.units("km"))) == pytest.approx(3000.0)


def test_a_source_quantity_with_references_is_the_expression_source():
    """With reference quantities and scaling on, a bare-quantity Poisson source is
    converted by its own dimension, as the same source in an expression is (it was
    5000 times too small on development)."""
    uw.reset_default_model()
    uw.get_default_model().set_reference_quantities(
        length=uw.quantity(1000, "m"), time=uw.quantity(1, "day"),
        mass=uw.quantity(1000, "kg"), temperature=uw.quantity(10, "K"))
    try:
        def solve(source):
            mesh = uw.meshing.StructuredQuadBox(
                elementRes=(4, 4), minCoords=(uw.quantity(0, "m"), uw.quantity(0, "m")),
                maxCoords=(uw.quantity(1000, "m"), uw.quantity(1000, "m")))
            T = uw.discretisation.MeshVariable("T_r", mesh, 1, degree=1, units="K")
            s = uw.systems.Poisson(mesh, u_Field=T)
            s.constitutive_model = uw.constitutive_models.DiffusionModel
            s.constitutive_model.Parameters.diffusivity = q(1.0, "m**2/s")
            s.f = source
            s.add_dirichlet_bc(q(0.0, "K"), "Left")
            s.add_dirichlet_bc(q(0.0, "K"), "Right")
            s.solve()
            return np.array(T.data)
        as_quantity = solve(q(3.6, "K/hour"))
        as_expression = solve(_expr("f_ref", q(3.6, "K/hour")))
        assert np.abs(as_expression).max() > 0
        assert np.allclose(as_quantity, as_expression, rtol=1e-9,
                           atol=1e-9 * np.abs(as_expression).max())
    finally:
        uw.reset_default_model()


@pytest.mark.parametrize("held, declared", [
    (uw.quantity(1, "km"), "km"),
    (uw.quantity(2.5, "MPa*s"), "MPa*s"),
    (uw.quantity(3, "cm/yr"), "cm/yr"),
    (uw.quantity(9, "delta_degF"), "delta_degF"),
    (uw.quantity(68, "degF"), "degF"),
    (uw.quantity(20, "degC"), "degC"),
], ids=["km", "MPa-s", "cm-per-yr", "delta-degF", "degF", "degC"])
def test_the_value_and_the_units_pair_without_reference_quantities(held, declared):
    """unwrap gives the SI value, so get_units gives its SI units: joined, they
    are the quantity given (1000 labelled km was 1000 km)."""
    uw.reset_default_model()
    x = uw.expression(f"x_pair_{declared.replace('/', '_').replace('*', '_')}", held, "x")
    value = float(uw.unwrap(x, keep_constants=False))
    joined = uw.quantity(value, str(uw.get_units(x)))
    assert joined.to(declared)._pint_qty.magnitude == pytest.approx(held.to(declared)._pint_qty.magnitude)


@pytest.mark.parametrize("held, declared", [
    (uw.quantity(1, "km"), "km"), (uw.quantity(9, "delta_degF"), "delta_degF"),
    (uw.quantity(68, "degF"), "degF"),
], ids=["km", "delta-degF", "degF"])
def test_evaluate_pairs_its_value_and_units_without_reference_quantities(held, declared):
    uw.reset_default_model()
    uw.meshing.StructuredQuadBox(elementRes=(2, 2), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0))
    x = uw.expression(f"x_ev_{declared}", held, "x")
    result = uw.function.evaluate(x, np.array([[0.5, 0.5]]))
    joined = uw.quantity(float(np.asarray(result).ravel()[0]), str(result.units))
    assert joined.to(declared)._pint_qty.magnitude == pytest.approx(held.to(declared)._pint_qty.magnitude)


@pytest.mark.parametrize("make, km", [
    (lambda L1, x, T: L1 * x, lambda x: x),
    (lambda L1, x, T: T * L1, lambda x: 2.0),
    (lambda L1, x, T: L1 * x + q(500, "m") * x, lambda x: 1.5 * x),
], ids=["L1-times-x", "field-times-L1", "mixed-sum-times-x"])
def test_a_quantity_with_a_coordinate_or_a_field_pairs(make, km):
    """evaluate at a point x, a field T = 2, L1 = 1 km: the value and its label are
    the hand value (L1*x labelled km read 500 km at x = 0.5).

    evaluate is rank-local (a rank that does not hold the point extrapolates, one
    with no cells returns NaN), so the point is inside this rank's own cells, on
    a mesh with cells on every rank at up to 4 ranks. In serial it is the first
    cell's centre."""
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(elementRes=(4, 4), minCoords=(0.0, 0.0),
                                        maxCoords=(1.0, 1.0))
    T = uw.discretisation.MeshVariable("T_pair", mesh, 1, degree=1)
    T.data[:] = 2.0
    e = make(_expr("L1_pair", q(1, "km")), mesh.X[0], T.sym[0])
    point = np.asarray(mesh._centroids)[:1]
    expected = km(float(point[0, 0]))
    result = uw.function.evaluate(e, point)
    joined = uw.quantity(float(np.asarray(result).ravel()[0]), str(result.units))
    assert joined.to("km")._pint_qty.magnitude == pytest.approx(expected)
    assert uw.quantity(float(uw.function.evaluate(e, point).ravel()[0]),
                       str(uw.get_units(e))).to("km")._pint_qty.magnitude == pytest.approx(expected)


def test_a_source_built_from_a_quantity_times_a_coordinate_is_its_si_value():
    """f = L1*x/(1 m) with L1 = 1 km solves as f = 1000*x."""
    uw.reset_default_model()
    values = []
    for name in ("quantity", "plain"):
        mesh = uw.meshing.StructuredQuadBox(elementRes=(4, 4), minCoords=(0.0, 0.0),
                                            maxCoords=(1.0, 1.0))
        u = uw.discretisation.MeshVariable(f"u_src_{name}", mesh, 1, degree=1)
        s = uw.systems.Poisson(mesh, u_Field=u)
        s.constitutive_model = uw.constitutive_models.DiffusionModel
        x = mesh.X[0]
        s.f = (_expr(f"L1_src_{name}", q(1, "km")) * x / q(1, "m")) if name == "quantity" else 1000.0 * x
        s.add_dirichlet_bc(0.0, "Left")
        s.add_dirichlet_bc(0.0, "Right")
        s.solve()
        values.append(float(np.asarray(u.data).max()))
    assert values[0] == pytest.approx(values[1], rel=1e-9)


def _probes():
    """The non-SI quantity of every case above, named."""
    out = []
    for name, _run, _si, other in _CASES:
        held = other()
        if not isinstance(held, uw.function.expressions.UWexpression):
            held = _expr(f"p_{name}", held)
        out.append((name, held))
    return out


def test_every_probe_pairs_its_value_and_units():
    """quantity(unwrap(x), get_units(x)) is x, for each probe of this file."""
    uw.reset_default_model()
    for name, x in _probes():
        held = x._sym
        value = float(uw.unwrap(x, keep_constants=False))
        joined = uw.quantity(value, str(uw.get_units(x)))
        declared = str(held._pint_qty.units)
        assert joined.to(declared)._pint_qty.magnitude == pytest.approx(
            held._pint_qty.magnitude), name


def _joined(result):
    return uw.quantity(float(np.asarray(result).ravel()[0]), str(result.units))


@pytest.mark.parametrize("make, declared, expected", [
    (lambda x: _expr("outer_nest", _expr("inner_nest", q(1, "km"))) * x, "km", 0.5),
    (lambda x: _expr("outer3_nest", _expr("mid_nest", _expr("in3_nest", q(1, "km")))) * x,
     "km", 0.5),
    (lambda x: q(1, "km"), "km", 1.0),
    (lambda x: _expr("pc_named", q(50, "percent")), "percent", 50.0),
    (lambda x: _expr("degc_named", q(293.15, "K").to("degC")), "degC", 20.0),
], ids=["named-in-named-times-x", "three-names-deep-times-x", "bare-quantity",
        "named-percent", "named-K-as-degC"])
def test_evaluate_pairs_through_nested_names_bare_quantities_and_scaled_units(
        make, declared, expected):
    """evaluate at x = 0.5: the value joined with its label is the hand value.
    A named quantity inside another name read its own-unit magnitude (0.5 m for
    0.5 km); a bare quantity gave its SI number with its declared label (1000
    km); a named percent gave its base number with the percent label (0.5%)."""
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2), minCoords=(0.0, 0.0),
                                        maxCoords=(1.0, 1.0))
    result = uw.function.evaluate(make(mesh.X[0]), np.array([[0.5, 0.5]]))
    assert _joined(result).to(declared)._pint_qty.magnitude == pytest.approx(expected)
