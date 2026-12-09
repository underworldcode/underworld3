r"""A boundary value that is not a real number is refused in every model (UNFILED 90).

The refusal of nan, zoo and complex constants ran only inside the units checks,
so a nan was taken on a field without units and in a model without reference
quantities. ``np.float32`` and a 0-d array as a lone value met an
"Unsupported BC conds" message that did not say what was given;
``uw.quantity(nan, "K")`` was taken; and a basal traction ``[nan, 0]`` was called
an ambiguous plain number. A Python or numpy complex inside a tuple was solved
as 0, and a lone infinity freed every component. A value that differs by rank is in
tests/parallel/test_0794_boundary_value_differs_by_rank_parallel.py.
"""
import numpy as np
import pytest
import sympy
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

_NOT_REAL = [float("nan"), np.float32("nan"), np.float64("nan"), sympy.nan, sympy.zoo,
             sympy.I, np.array(float("nan"))]
_IDS = ["float-nan", "float32-nan", "float64-nan", "sympy-nan", "zoo", "I", "0d-nan"]


@pytest.fixture
def units_model():
    model = uw.get_default_model()
    model.set_reference_quantities(
        length=uw.quantity(10, "km"), viscosity=uw.quantity(1e21, "Pa*s"),
        velocity=uw.quantity(10, "mm/yr"), temperature=uw.quantity(1000, "K"))
    yield model
    uw.reset_default_model()


def _poisson(units=None):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.5)
    T = uw.discretisation.MeshVariable("T_nr", mesh, 1, degree=1, units=units)
    return mesh, uw.systems.Poisson(mesh, u_Field=T)


@pytest.mark.parametrize("value", _NOT_REAL, ids=_IDS)
def test_without_reference_quantities(value):
    uw.reset_default_model()
    _mesh, poisson = _poisson()
    for given in (value, (value,)):
        with pytest.raises(ValueError, match="not a real number"):
            poisson.add_dirichlet_bc(given, "Left")
    with pytest.raises(ValueError, match="not a real number"):
        poisson.add_natural_bc(value, "Top")


@pytest.mark.parametrize("value", _NOT_REAL, ids=_IDS)
def test_on_a_field_without_units_in_a_units_model(units_model, value):
    _mesh, poisson = _poisson()
    with pytest.raises(ValueError, match="not a real number"):
        poisson.add_dirichlet_bc(value, "Left")


@pytest.mark.parametrize("value", [np.float32(0.5), np.float64(0.5), np.array(0.5),
                                   np.int64(2)],
                         ids=["float32", "float64", "0d-array", "int64"])
def test_a_numpy_number_is_a_lone_value(value):
    uw.reset_default_model()
    _mesh, poisson = _poisson()
    poisson.add_dirichlet_bc(value, "Left")
    recorded = [float(v) for v in poisson.essential_bcs[-1].fn if v != sympy.oo]
    assert recorded == [float(value)]


def test_an_unsupported_value_is_named():
    uw.reset_default_model()
    _mesh, poisson = _poisson()
    with pytest.raises(ValueError, match="Unsupported BC conds 'Left!'.*a str"):
        poisson.add_dirichlet_bc("Left!", "Left")


def test_a_quantity_of_nan_is_refused(units_model):
    _mesh, poisson = _poisson(units="K")
    with pytest.raises(ValueError, match="not a real number"):
        poisson.add_dirichlet_bc(uw.quantity(float("nan"), "K"), "Left")


@pytest.mark.parametrize("references", [True, False], ids=["references", "no references"])
def test_a_basal_traction_of_nan_is_not_real(references):
    uw.reset_default_model()
    if references:
        uw.get_default_model().set_reference_quantities(
            length=uw.quantity(10, "km"), viscosity=uw.quantity(1e21, "Pa*s"),
            velocity=uw.quantity(10, "mm/yr"))
    try:
        mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                                 cellSize=0.5)
        st = uw.systems.Stokes(mesh)
        st.constitutive_model = uw.constitutive_models.ViscousFlowModel
        st.constitutive_model.Parameters.shear_viscosity_0 = (
            uw.quantity(1e21, "Pa*s") if references else 1.0)
        for given in ([float("nan"), 0], [np.array(float("nan")), 0]):
            with pytest.raises(ValueError, match="add_basal_traction on 'Bottom' component 0: "
                                                 "the value nan is not a real number"):
                st.add_basal_traction(given, "Bottom")
    finally:
        uw.reset_default_model()


def _stokes():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.5)
    st = uw.systems.Stokes(mesh)
    st.constitutive_model = uw.constitutive_models.ViscousFlowModel
    return st


@pytest.mark.parametrize("given", [(2j,), (np.complex128(2j),)], ids=["complex", "complex128"])
def test_a_complex_in_a_tuple_is_refused(given):
    """It was recorded as 2.0*I and solved as 0."""
    uw.reset_default_model()
    _mesh, poisson = _poisson()
    with pytest.raises(ValueError, match="the value 2j is not a real number"):
        poisson.add_dirichlet_bc(given, "Left")
    st = _stokes()
    for add in (st.add_dirichlet_bc, st.add_natural_bc):
        with pytest.raises(ValueError, match="component 1: the value 2j is not a real number"):
            add((0, given[0]), "Left")


def test_a_constant_not_known_to_be_real_is_refused_with_evalf_named():
    """exp(I/7) + exp(-I/7) is real, but sympy cannot tell; it was solved as 2."""
    uw.reset_default_model()
    _mesh, poisson = _poisson()
    value = sympy.exp(sympy.I / 7) + sympy.exp(-sympy.I / 7)
    with pytest.raises(ValueError, match=r"is not known to be real.*evalf"):
        poisson.add_dirichlet_bc(value, "Left")
    poisson.add_dirichlet_bc(value.evalf(chop=True), "Left")


@pytest.mark.parametrize("value", [float("inf"), np.float32("inf"), -np.float64("inf")],
                         ids=["float", "float32", "minus-float64"])
def test_a_lone_infinity_is_refused(value):
    """It freed every component, and the solve failed with an IndexError. It is
    refused as an all-free condition (#1309)."""
    uw.reset_default_model()
    _mesh, poisson = _poisson()
    with pytest.raises(ValueError, match="constrains nothing"):
        poisson.add_dirichlet_bc(value, "Left")


# --- the scalar wall datum of a rotated free-slip wall and of a Nitsche condition --

_WALL_NOT_REAL = [float("nan"), np.float64("nan"), sympy.nan, sympy.zoo, sympy.I, 2j,
                  np.complex128(2j), np.array(float("nan"))]
_WALL_IDS = ["float-nan", "float64-nan", "sympy-nan", "zoo", "I", "complex",
             "numpy-complex", "0d-nan"]


def _stokes(velocity_units=None):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.5)
    v = uw.discretisation.MeshVariable("v_wall", mesh, 2, degree=2, units=velocity_units)
    p = uw.discretisation.MeshVariable("p_wall", mesh, 1, degree=1)
    st = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    st.constitutive_model = uw.constitutive_models.ViscousFlowModel
    return st


@pytest.mark.parametrize("method", ["add_rotated_freeslip_bc", "add_nitsche_bc"])
@pytest.mark.parametrize("value", _WALL_NOT_REAL, ids=_WALL_IDS)
@pytest.mark.parametrize("references", [False, True],
                         ids=["without references", "with references"])
def test_a_wall_datum_that_is_not_real_is_refused(method, value, references):
    """The wall datum u.n (rotated free slip) or u.d (Nitsche) skipped the check:
    without reference quantities nan, complex and zoo were taken; with them nan
    was called a plain number, a complex was taken, and zoo raised a TypeError."""
    uw.reset_default_model()
    strict = uw.is_strict_units_active()
    try:
        if references:
            uw.get_default_model().set_reference_quantities(
                length=uw.quantity(10, "km"), viscosity=uw.quantity(1e21, "Pa*s"),
                velocity=uw.quantity(10, "mm/yr"))
            st = _stokes("mm/yr")
        else:
            uw.use_strict_units(False)
            st = _stokes()
        with pytest.raises(ValueError, match="not a real number"):
            getattr(st, method)(value, "Top")
        assert not getattr(st, "_rotated_freeslip_datum", {})
    finally:
        uw.reset_default_model()
        uw.use_strict_units(strict)


def test_a_wall_datum_quantity_of_nan_is_refused():
    uw.reset_default_model()
    uw.get_default_model().set_reference_quantities(
        length=uw.quantity(10, "km"), viscosity=uw.quantity(1e21, "Pa*s"),
        velocity=uw.quantity(10, "mm/yr"))
    try:
        st = _stokes("mm/yr")
        with pytest.raises(ValueError, match="not a real number"):
            st.add_rotated_freeslip_bc(uw.quantity(float("nan"), "mm/yr"), "Top")
    finally:
        uw.reset_default_model()
