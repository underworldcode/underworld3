r"""A named quantity times or over a number or a bare quantity follows a later
reassignment (#1447).

``L*2``, ``2*L``, ``L/2``, ``2/L``, ``L*q``, ``q*L``, ``L/q`` and ``q/L`` (``L`` a
named quantity, ``q`` a bare one), and ``q - T`` (``T`` a named temperature), were
folded into a new quantity when built. Reassigning ``L`` afterwards changed
nothing, in ``unwrap``, in ``evaluate`` and in every later solve, while ``-L``,
``L**2`` and ``L1 - L2`` followed it. Each is now a named expression that holds
the symbolic product. Its ``.value``, ``.units`` and ``.to()`` are read from
the operands when they are called, so ``.value``, ``evaluate`` and the solver
give one answer. Its hash and equality do not change when an operand does.
Every case runs without reference quantities and with them (scaling on).
"""
import numpy as np
import pytest
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

q = uw.quantity
_POINT = np.array([[0.5, 0.5]])


@pytest.fixture(autouse=True, params=["no-references", "references"])
def model(request):
    uw.reset_default_model()
    if request.param == "references":
        uw.get_default_model().set_reference_quantities(
            length=q(1, "km"), time=q(1, "s"), mass=q(1, "kg"),
            temperature=q(100, "K"))
    yield request.param
    uw.reset_default_model()


def _expr(name, value):
    return uw.expression(name, value, name)


def _reduce(e):
    return float(uw.unwrap(e, keep_constants=False))


def _reduced(quantity):
    """What ``unwrap`` gives for this quantity held alone: the value a product
    equal to it must unwrap to, in either mode."""
    return _reduce(_expr(f"ref_{id(quantity)}", quantity))


def _evaluated_si(e):
    """``evaluate`` at a point, in SI base units."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.5)
    r = uw.function.evaluate(e, _POINT)
    magnitude = float(np.asarray(getattr(r, "magnitude", r)).ravel()[0])
    units = getattr(r, "units", None)
    if units is None:
        return magnitude
    return float(q(magnitude, str(units)).to_base_units()._pint_qty.magnitude)


def _si(quantity):
    return float(quantity.to_base_units()._pint_qty.magnitude)


# form: (build, the expected result for L, as a quantity)
_FORMS = {
    "named-times-a-number": (lambda L: L * 2, lambda Lq: Lq * 2),
    "a-number-times-named": (lambda L: 2 * L, lambda Lq: Lq * 2),
    "named-over-a-number": (lambda L: L / 2, lambda Lq: Lq / 2),
    "a-number-over-named": (lambda L: 2 / L, lambda Lq: 2 / Lq),
    "named-times-a-quantity": (lambda L: L * q(2, "s"), lambda Lq: Lq * q(2, "s")),
    "a-quantity-times-named": (lambda L: q(2, "s") * L, lambda Lq: Lq * q(2, "s")),
    "named-over-a-quantity": (lambda L: L / q(2, "s"), lambda Lq: Lq / q(2, "s")),
    "a-quantity-over-named": (lambda L: q(2, "s") / L, lambda Lq: q(2, "s") / Lq),
}
_BEFORE, _AFTER = q(1, "km"), q(3, "km")


@pytest.mark.parametrize("form", list(_FORMS))
def test_a_product_follows_a_reassignment(form):
    """Built once; ``unwrap``, ``evaluate`` and ``.value`` before and after ``L``
    is reassigned agree with the product of the current values."""
    make, expected = _FORMS[form]
    L = _expr(f"L_{form}", _BEFORE)
    e = make(L)
    for Lq in (_BEFORE, _AFTER):
        L.sym = Lq
        want = expected(Lq)
        assert _reduce(e) == pytest.approx(_reduced(want), rel=1e-12)
        assert _evaluated_si(e) == pytest.approx(_si(want), rel=1e-12)
        assert _si(q(e.value, str(e.units))) == pytest.approx(_si(want), rel=1e-12)
        assert _si(e.to_base_units().quantity) == pytest.approx(_si(want), rel=1e-12)


@pytest.mark.parametrize("form", list(_FORMS))
def test_a_product_reports_its_units_before_evaluation(form):
    """``.units`` and ``uw.get_units`` are the product's units, before anything
    is evaluated, and stay so after a reassignment."""
    make, expected = _FORMS[form]
    L = _expr(f"Lu_{form}", _BEFORE)
    e = make(L)
    want = expected(_BEFORE)._pint_qty.dimensionality
    for _ in range(2):
        assert e.has_units
        assert (1 * e.units).dimensionality == want
        assert (1 * uw.get_units(e)).dimensionality == want
        L.sym = _AFTER


def test_a_rate_times_a_named_time_is_a_length_in_centimetres():
    """The units read as the folded product's did (centimetre, as in test_0741),
    and the value follows the time."""
    t = _expr("t_cm", q(1, "Myr"))
    product = q(5, "cm/year") * t
    for tq, metres in ((q(1, "Myr"), 5e4), (q(2, "Myr"), 1e5)):
        t.sym = tq
        assert "centimeter" in str(product.units)
        assert (1 * uw.get_units(product)).dimensionality == q(1, "m")._pint_qty.dimensionality
        assert _si(q(product.value, str(product.units))) == pytest.approx(metres)


def test_a_bare_temperature_less_a_named_one_follows_a_reassignment():
    """``q - T`` in kelvin: a difference, 10 K, then 5 K after ``T`` is reassigned."""
    T = _expr("T_rs", q(20, "degC").to("K"))
    d = q(30, "degC").to("K") - T
    assert _reduce(d) == pytest.approx(_reduced(q(10, "K")))
    T.sym = q(25, "degC").to("K")
    assert _reduce(d) == pytest.approx(_reduced(q(5, "K")))
    assert _si(q(d.value, str(d.units))) == pytest.approx(5.0)


@pytest.mark.parametrize("bare", [q(30, "degC"), q(5, "delta_degC")], ids=["point", "difference"])
def test_a_bare_quantity_less_a_named_degC_temperature_is_refused(bare):
    """Arithmetic with a temperature needs kelvin: in degC it is refused."""
    T = _expr("T_rf", q(20, "degC"))
    with pytest.raises(ValueError, match=r'needs kelvin.*\.to\("K"\)'):
        _reduce(bare - T)


def test_hash_and_equality_do_not_change_with_an_operand():
    L = _expr("L_hash", _BEFORE)
    e = L * 2
    table = {e: "product"}
    before = hash(e)
    L.sym = _AFTER
    assert hash(e) == before
    assert e == e
    assert table[e] == "product"


def test_a_chain_fifty_deep_follows_a_reassignment():
    """((L*2)*3/q)... fifty levels: the right value before and after."""
    L = _expr("L_chain", q(1, "m"))
    e = L
    for _ in range(50):
        e = (e * 2) * 3 / q(6, "dimensionless")
    for Lq in (q(1, "m"), q(4, "m")):
        L.sym = Lq
        assert _si(q(e.value, str(e.units))) == pytest.approx(_si(Lq), rel=1e-12)
        assert _reduce(e) == pytest.approx(_reduced(Lq), rel=1e-12)


@pytest.mark.parametrize("route", ["graph", "expanded"])
def test_a_reassignment_reaches_the_next_solve(route, model):
    """A source (2*k)*(1 K): k reassigned between two solves changes the second.
    With references, the field is in K and the diffusivity in m**2/s, so the
    source is in K/s."""
    uw.use_jit_route(route)
    try:
        mesh = uw.meshing.StructuredQuadBox(elementRes=(4, 4), minCoords=(0.0, 0.0),
                                            maxCoords=(1.0, 1.0))
        references = model == "references"
        u = uw.discretisation.MeshVariable(f"u_prod_{route}", mesh, 1, degree=1,
                                           units="K" if references else None)
        k = _expr(f"k_prod_{route}", q(1, "1/s"))
        s = uw.systems.Poisson(mesh, u_Field=u)
        s.constitutive_model = uw.constitutive_models.DiffusionModel
        if references:
            s.constitutive_model.Parameters.diffusivity = q(1, "m**2/s")
            s.f = (2 * k) * q(1, "K")
        else:
            s.f = (2 * k) * q(1, "s")
        s.add_dirichlet_bc(0.0, "Left")
        s.add_dirichlet_bc(0.0, "Right")
        s.solve()
        first = float(np.asarray(u.data).max())
        k.sym = q(5, "1/s")
        s.solve()
        assert float(np.asarray(u.data).max()) == pytest.approx(first * 5.0, rel=1e-9)
    finally:
        uw.use_jit_route(None)


# --- every way a named operand's value is written reaches the product ------------

def _by_setter(L, new):
    L.sym = new


def _by_direct_assignment(L, new):
    # as constitutive models, snapshots and the parameter descriptor write it
    L._sym = new


def _by_copy(L, new):
    L.copy(_expr(f"src_{id(new)}", new))


def _by_redeclaring_the_name(L, new):
    # uw.expression with an existing name returns that expression, re-initialised
    uw.expression(L.name, new, L.name)


@pytest.mark.parametrize("write", [_by_setter, _by_direct_assignment, _by_copy,
                                   _by_redeclaring_the_name],
                         ids=["setter", "direct-assignment", "copy", "redeclared-name"])
def test_every_writer_of_an_operand_reaches_the_product(write):
    """The folded value is cached against the operands' held values: each
    writer replaces that object, so the next read folds afresh. Read before the
    write, so a stale cache would show."""
    L = _expr("L_writer", _BEFORE)
    e = (L * 2) / q(4, "s")                      # a product of a product
    assert _si(q(e.value, str(e.units))) == pytest.approx(_si(_BEFORE * 2 / q(4, "s")))
    write(L, _AFTER)
    want = _AFTER * 2 / q(4, "s")
    assert _si(q(e.value, str(e.units))) == pytest.approx(_si(want))
    assert _reduce(e) == pytest.approx(_reduced(want))


def test_a_constitutive_parameter_set_again_reaches_the_product(model):
    """A product of a model parameter follows the parameter when it is set again
    (the descriptor writes the parameter's value in place)."""
    mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2), minCoords=(0.0, 0.0),
                                        maxCoords=(1.0, 1.0))
    v = uw.discretisation.MeshVariable("v_param", mesh, 2, degree=2,
                                       units="m/s" if model == "references" else None)
    p = uw.discretisation.MeshVariable("p_param", mesh, 1, degree=1,
                                       units="Pa" if model == "references" else None)
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    params = stokes.constitutive_model.Parameters
    params.shear_viscosity_0 = q(1e21, "Pa*s")
    eta = params.shear_viscosity_0
    e = eta * 2
    assert _si(q(e.value, str(e.units))) == pytest.approx(2e21)
    params.shear_viscosity_0 = q(3e21, "Pa*s")
    assert params.shear_viscosity_0 is eta
    assert _si(q(e.value, str(e.units))) == pytest.approx(6e21)


# ----------------------------------------------------------------------------
# Products and quotients as a class, against values worked out by hand
# ----------------------------------------------------------------------------
# Named operands (L, K, M, U), bare quantities (s5, km1, mm250) and a number,
# prefixed and unprefixed, one and two deep. Each expected value is the plain
# float arithmetic of the operands' SI magnitudes; its units are those of the
# same arithmetic on pint quantities in SI. Nothing is compared with what
# another build gives. A fold that picks a prefixed unit (3 m / 5 s folds to
# 600 mm/s) must not change what evaluate, unwrap or .value report.

_NAMED = {"L": ("3", "m"), "K": ("2", "km"), "M": ("2", "s"), "U": ("4", "ms")}
_BARE = {"s5": ("5", "s"), "km1": ("1", "km"), "mm250": ("250", "mm")}
_ALL = list(_NAMED) + list(_BARE) + ["2"]
_PREFIXED = {"K", "U", "km1", "mm250"}


def _one_deep():
    return [f"{a}{op}{b}" for a in _ALL for b in _ALL for op in "*/"
            if a in _NAMED or b in _NAMED]


def _two_deep():
    forms = []
    for f in _one_deep():
        # the inner product folds; the outer one reads the fold
        forms += [f"({f}){op}{c}" for op in "*/" for c in ("M", "mm250", "2")]
        forms += [f"{c}{op}({f})" for op in "*/" for c in ("K", "2")]
    return forms[::5]           # every fifth: each operand, prefix and order still met


_CLASS_FORMS = _one_deep() + _two_deep()


def _hand(form):
    """The SI value and the SI dimensionality of ``form``, by plain arithmetic."""
    from underworld3.scaling import units as ureg
    floats, pints = {}, {}
    for name, (number, unit) in {**_NAMED, **_BARE}.items():
        si = ureg.Quantity(float(number), unit).to_base_units()
        floats[name], pints[name] = float(si.magnitude), si
    value = eval(form, {}, floats)
    dims = (1 * eval(form, {}, pints)).dimensionality
    return float(value), dims


def _operands(tag):
    env = {name: _expr(f"{name}_{tag}", q(float(number), unit))
           for name, (number, unit) in _NAMED.items()}
    env.update({name: q(float(number), unit) for name, (number, unit) in _BARE.items()})
    return env


@pytest.mark.parametrize("form", _CLASS_FORMS)
def test_products_of_prefixed_and_named_operands_give_the_hand_value(form, model):
    """``evaluate`` (in SI), ``.value`` with ``.units`` and, without reference
    quantities, ``unwrap`` (the SI number) each give the hand value and
    dimension of the product or quotient."""
    want, dims = _hand(form)
    tag = abs(hash((form, model))) % 10**8
    e = eval(form, {}, _operands(tag))
    got = _evaluated_si(e)
    assert got == pytest.approx(want, rel=1e-10), f"evaluate {form}: {got} against {want}"
    units = uw.get_units(e)
    if units is not None or dims:
        assert (1 * units).dimensionality == dims
    if getattr(e, "value", None) is not None and getattr(e, "units", None) is not None:
        held = _si(q(e.value, str(e.units)))
        assert held == pytest.approx(want, rel=1e-10), f".value {form}: {held} against {want}"
    if model == "no-references":
        assert _reduce(e) == pytest.approx(want, rel=1e-10), f"unwrap {form}"


def test_a_named_product_inside_other_expressions_gives_the_hand_value(model):
    """A fold with a prefixed unit (3 m / 5 s is 600 mm/s) read as an atom of a
    larger expression: inside a named wrapper, and times a coordinate (no
    reference quantities, where a coordinate is a plain number)."""
    L = _expr(f"L_inside_{model}", q(3, "m"))
    inner = L / q(5, "s")
    wrapper = uw.expression(f"W_inside_{model}", inner * 2, "W")
    assert _evaluated_si(wrapper) == pytest.approx(1.2, rel=1e-10)
    if model == "no-references":
        mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                                 cellSize=0.5)
        e = inner * mesh.X[0]
        r = uw.function.evaluate(e, _POINT)
        got = float(np.asarray(getattr(r, "magnitude", r)).ravel()[0])
        assert got == pytest.approx(0.6 * _POINT[0, 0], rel=1e-10)
