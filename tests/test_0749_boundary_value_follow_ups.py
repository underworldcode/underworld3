r"""Boundary values: the follow-ups to UNFILED 90 (UNFILED 119).

- A complex with no imaginary part, ``(1+0j,)`` or a lone ``1+0j``, slipped past
  the ambiguous-plain-number refusal (or met "Unsupported BC conds"): it is its
  real part now.
- A condition with every component free (a lone ``sympy.oo``, ``(None,)`` on
  a scalar field, ``(None, None)``) prescribed nothing and failed at solve with
  an IndexError.
- A float or numpy infinity in any component was read as a free component,
  silently; it is refused as not finite. The free markers are None and
  ``sympy.oo`` (or ``-sympy.oo``).
- ``uw.quantity(nan, "K")``'s refusal names the quantity, with its units.
- A ``uw.expression`` holding nan or I was taken (NaN in the solution, or a solve
  error), and a symbolic value that is not real anywhere (``I*x``) was solved
  with I as 0.
- ``True`` was taken as 1, and a string inside a tuple failed only when the JIT
  compiled.
- ``uw.quantity(0.5)`` without units raised an AttributeError on every boundary
  path.
- ``None`` in a basal traction raised a TypeError that named nothing: it is a
  free component, as in ``add_natural_bc``.
"""
import numpy as np
import pytest
import sympy
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]


@pytest.fixture
def no_references():
    uw.reset_default_model()
    yield
    uw.reset_default_model()


@pytest.fixture
def units_model():
    uw.reset_default_model()
    uw.get_default_model().set_reference_quantities(
        length=uw.quantity(10, "km"), viscosity=uw.quantity(1e21, "Pa*s"),
        velocity=uw.quantity(10, "mm/yr"), temperature=uw.quantity(1000, "K"))
    yield
    uw.reset_default_model()


def _mesh():
    return uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.5)


def _poisson(units=None):
    mesh = _mesh()
    T = uw.discretisation.MeshVariable("T_fu", mesh, 1, degree=1, units=units)
    poisson = uw.systems.Poisson(mesh, u_Field=T)
    poisson.constitutive_model = uw.constitutive_models.DiffusionModel
    return mesh, poisson


def _stokes():
    mesh = _mesh()
    st = uw.systems.Stokes(mesh)
    st.constitutive_model = uw.constitutive_models.ViscousFlowModel
    return mesh, st


def test_a_complex_with_no_imaginary_part_meets_the_plain_number_refusal(units_model):
    _mesh_, poisson = _poisson(units="K")
    for value in ((1.0,), (1 + 0j,), (np.complex128(1 + 0j),), 1 + 0j, np.complex128(1 + 0j)):
        with pytest.raises(ValueError, match="plain number 1 .* is ambiguous"):
            poisson.add_dirichlet_bc(value, "Left")
    for zero in ((0j,), 0j):
        poisson.add_dirichlet_bc(zero, "Left")               # zero needs no units
        assert float(poisson.essential_bcs[-1].fn[0]) == 0.0


@pytest.mark.parametrize("value", [sympy.oo, (None,), (sympy.oo,), (-sympy.oo,)],
                         ids=["lone-oo", "None-tuple", "oo-tuple", "minus-oo-tuple"])
def test_every_component_free_is_refused(no_references, value):
    """As an all-free condition (#1309): it constrains nothing."""
    _mesh_, poisson = _poisson()
    with pytest.raises(ValueError, match="constrains nothing"):
        poisson.add_dirichlet_bc(value, "Left")
    _mesh_, st = _stokes()
    with pytest.raises(ValueError, match="constrains nothing"):
        st.add_dirichlet_bc((None, sympy.oo), "Left")
    st.add_dirichlet_bc((None, 0.0), "Left")                 # one free component is fine


@pytest.mark.parametrize("given", [(0.0, float("inf")), (0.0, np.float32("-inf")),
                                   (np.array(float("inf")), 0.0)],
                         ids=["float-inf", "float32-minus-inf", "0d-inf"])
def test_a_float_infinity_in_any_component_is_refused(no_references, given):
    """It was read as a free component, silently: (0, float('inf')) left the
    second component free. The free markers are None and sympy.oo."""
    _mesh_, st = _stokes()
    for add in (st.add_dirichlet_bc, st.add_natural_bc):
        with pytest.raises(ValueError, match=r"is not finite\. Mark a free component with None"):
            add(given, "Left")
    st.add_dirichlet_bc((0.0, sympy.oo), "Left")              # the documented marker
    assert list(st.essential_bcs[-1].components) == [0]


def test_a_quantity_of_nan_is_named_with_its_units(units_model):
    _mesh_, poisson = _poisson(units="K")
    with pytest.raises(ValueError, match=r"the value nan \[kelvin\] is not a real number"):
        poisson.add_dirichlet_bc(uw.quantity(float("nan"), "K"), "Left")


@pytest.mark.parametrize("held", [float("nan"), sympy.I, sympy.zoo], ids=["nan", "I", "zoo"])
def test_a_named_expression_is_judged_by_its_value(no_references, held):
    _mesh_, poisson = _poisson()
    e = uw.expression(f"e_fu_{abs(hash(str(held)))}", held, "a boundary value")
    with pytest.raises(ValueError, match="is not a real number"):
        poisson.add_dirichlet_bc(e, "Left")
    with pytest.raises(ValueError, match="is not a real number"):
        poisson.add_natural_bc((e,), "Top")


def test_a_symbolic_value_that_is_not_real_is_refused(no_references):
    mesh, poisson = _poisson()
    x, y = mesh.X
    with pytest.raises(ValueError, match="is not a real number"):
        poisson.add_dirichlet_bc(sympy.I * x, "Left")
    poisson.add_dirichlet_bc(sympy.sin(sympy.pi * y), "Left")   # real: taken
    poisson.add_dirichlet_bc(sympy.re(2 + 3 * sympy.I) * x, "Left")


@pytest.mark.parametrize("value", [True, (True,), np.bool_(True), (np.bool_(False),)],
                         ids=["True", "True-tuple", "np-bool", "np-bool-tuple"])
def test_a_boolean_is_refused(no_references, value):
    _mesh_, poisson = _poisson()
    with pytest.raises(ValueError, match="is a boolean"):
        poisson.add_dirichlet_bc(value, "Left")


def test_a_string_in_a_tuple_is_refused_when_it_is_set(no_references):
    _mesh_, st = _stokes()
    with pytest.raises(ValueError, match=r"component 1: the value '0\.5' is a str"):
        st.add_dirichlet_bc((0.0, "0.5"), "Left")


def test_a_quantity_without_units_is_its_number(no_references):
    _mesh_, poisson = _poisson()
    poisson.add_dirichlet_bc(uw.quantity(0.5), "Left")
    poisson.add_dirichlet_bc((uw.quantity(0.5),), "Right")
    assert [float(bc.fn[0]) for bc in poisson.essential_bcs] == [0.5, 0.5]


def test_none_in_a_basal_traction_is_refused(no_references):
    """A traction, like any natural condition, has no free component (#1309):
    None in a basal traction is refused, naming add_basal_traction and what to
    give instead (it raised a TypeError that named nothing). 0.0 is taken."""
    _mesh_, st = _stokes()
    with pytest.raises(ValueError, match=r"add_basal_traction on 'Bottom' component 1: "
                                         r"None is not a traction.*0\.0"):
        st.add_basal_traction([0.5, None], "Bottom")
    assert not st.natural_bcs
    st.add_basal_traction([0.5, 0.0], "Bottom")
    assert float(st.natural_bcs[-1].fn_f[0]) == -0.5


@pytest.mark.parametrize("given, text", [
    ((0.0, True), r"component 1: the value True is a boolean"),
    ((0.0, float("inf")), r"component 1: the value inf is not finite\.$"),
    ((0.0, "abc"), r"component 1: the value 'abc' is a str"),
], ids=["boolean", "inf", "string"])
def test_a_basal_traction_meets_the_same_refusals(no_references, given, text):
    """(0, True) raised a TypeError from the row, (0, inf) was silently free,
    (0, "abc") was taken as the symbol -abc."""
    _mesh_, st = _stokes()
    with pytest.raises(ValueError, match=r"add_basal_traction on 'Bottom' " + text):
        st.add_basal_traction(list(given), "Bottom")


def test_a_quantity_that_is_infinite_is_not_a_free_marker(no_references):
    _mesh_, st = _stokes()
    with pytest.raises(ValueError, match=r"is not finite\. Mark a free component with None"):
        st.add_dirichlet_bc((0.0, uw.quantity(float("inf"), "m/s")), "Left")


def test_an_expression_holding_an_infinity_is_refused(no_references):
    """It was taken as a component held at oo; the free marker is sympy.oo or None
    given directly."""
    _mesh_, st = _stokes()
    e = uw.expression("e_inf_fu", sympy.oo, "an infinity")
    with pytest.raises(ValueError, match="holds an infinity.*sympy.oo or None directly"):
        st.add_dirichlet_bc((0.0, e), "Left")


def test_the_all_free_message_is_on_one_line(no_references):
    _mesh_, st = _stokes()
    with pytest.raises(ValueError, match="None is not a traction") as refused:
        st.add_basal_traction([None, None], "Bottom")
    assert "\n" not in str(refused.value)
