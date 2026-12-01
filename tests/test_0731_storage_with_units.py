r"""TransientDarcy's specific storage and Richards' moisture capacity have units (UNFILED 96).

Specific storage is per unit length (1/m). Its default was a bare 1, which means
1/m without reference quantities and 1/L0 in model units with them, so the same
script gave a different head in each units mode (110.7 m against 0.12 m for one
step on a 1000 m box with scaling on). The setter refused a quantity
(SympifyError), so units could be given only through a ``uw.expression``.

The default is now 1/m, held with its units, in a model with reference
quantities on a field with units; a quantity of 1/length is taken, another
dimension refused; a bare nonzero number is refused there, as a bare number for
a dimensional parameter is.
"""
import numpy as np
import pytest
import sympy
import underworld3 as uw

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b]

_DAY = 86400.0


def _model(units):
    uw.reset_default_model()
    if units:
        uw.get_default_model().set_reference_quantities(
            length=uw.quantity(1000, "m"), time=uw.quantity(1, "day"),
            mass=uw.quantity(1000, "kg"), temperature=uw.quantity(10, "K"))


def _darcy(units):
    # a structured mesh: the same nodes in every units mode, so fields compare node
    # for node (gmsh builds a 1000 m box and a model-unit box differently)
    if units:
        mesh = uw.meshing.StructuredQuadBox(
            elementRes=(4, 4), minCoords=(uw.quantity(0, "m"), uw.quantity(0, "m")),
            maxCoords=(uw.quantity(1000, "m"), uw.quantity(1000, "m")))
    else:
        mesh = uw.meshing.StructuredQuadBox(elementRes=(4, 4), minCoords=(0.0, 0.0),
                                            maxCoords=(1000.0, 1000.0))
    h = uw.discretisation.MeshVariable("h", mesh, 1, degree=1, units="m" if units else None)
    v = uw.discretisation.MeshVariable("v", mesh, 2, degree=1, units="m/s" if units else None)
    s = uw.systems.TransientDarcy(mesh, h_Field=h, v_Field=v)
    s.constitutive_model = uw.constitutive_models.DarcyFlowModel
    s.constitutive_model.Parameters.permeability = uw.quantity(1e-5, "m/s") if units else 1e-5
    s.constitutive_model.Parameters.s = sympy.Matrix([0, 0]).T
    s.f = (uw.expression("f_s", uw.quantity(1e-6, "1/s"), "source") if units else 1e-6)
    s.add_dirichlet_bc(uw.quantity(0, "m") if units else 0.0, "Left")
    s.add_dirichlet_bc(uw.quantity(0, "m") if units else 0.0, "Right")
    return s, h


def _step(units, storage=None):
    _model(units)
    try:
        s, h = _darcy(units)
        if storage is not None:
            s.storage = storage
        s.solve(timestep=uw.quantity(1, "day") if units else _DAY)
        return np.asarray(h.array if units else h.data, dtype=float).reshape(-1)
    finally:
        uw.reset_default_model()


def test_the_default_storage_is_the_same_in_si_and_with_scaling():
    si = _step(False)
    scaled = _step(True)
    assert np.abs(si).max() > 0
    assert np.allclose(scaled, si, rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("make", [lambda: uw.quantity(2, "1/m"), lambda: 2 * uw.units("1/m"),
                                  lambda: uw.quantity(2e-3, "1/mm"),
                                  lambda: uw.expression("S_2", uw.quantity(2, "1/m"), "storage")],
                         ids=["quantity", "raw-pint", "per-mm", "expression"])
def test_a_storage_with_units_is_taken_and_agrees_with_si(make):
    si = _step(False, storage=2.0)
    scaled = _step(True, storage=make())
    assert np.allclose(scaled, si, rtol=1e-6, atol=1e-12)


def test_a_storage_of_another_dimension_is_refused():
    _model(True)
    try:
        s, _h = _darcy(True)
        with pytest.raises(ValueError, match="per unit length"):
            s.storage = uw.quantity(2, "Pa")
        with pytest.raises(ValueError, match="per unit length"):      # inside an
            s.storage = uw.expression("S_pa", uw.quantity(2, "Pa"), "s")  # expression
    finally:
        uw.reset_default_model()


@pytest.mark.parametrize("make", [lambda: np.int64(2), lambda: np.float32(2.0),
                                  lambda: uw.expression("S_two", 2, "storage"),
                                  lambda: 2 * uw.expression("S_one", 1, "storage"),
                                  lambda: uw.expression("S_one_b", 1, "storage") * 2.0,
                                  lambda: uw.expression("S_one_c", 1, "storage") + 1],
                         ids=["int64", "float32", "expression-of-2", "2-times-expression",
                              "expression-times-2.0", "expression-plus-1"])
def test_a_plain_storage_in_any_form_is_refused_with_references(make):
    _model(True)
    try:
        s, _h = _darcy(True)
        with pytest.raises(ValueError, match="ambiguous"):
            s.storage = make()
    finally:
        uw.reset_default_model()


def test_a_non_si_storage_without_references_is_its_si_value():
    """2e-3 1/mm is 2 1/m; without reference quantities it was its bare magnitude
    (with UNFILED 103 a quantity there is its SI value)."""
    si = _step(False, storage=2.0)
    _model(False)
    try:
        s, h = _darcy(False)
        s.storage = uw.quantity(2e-3, "1/mm")
        s.solve(timestep=_DAY)
        assert np.allclose(np.asarray(h.data).reshape(-1), si, rtol=1e-9, atol=1e-12)
    finally:
        uw.reset_default_model()


def test_a_plain_storage_is_refused_with_references_and_taken_without():
    _model(True)
    try:
        s, _h = _darcy(True)
        with pytest.raises(ValueError, match="ambiguous"):
            s.storage = 2.0
        s.storage = 0.0                     # zero means the same in any units
        assert float(s.storage) == 0.0
    finally:
        uw.reset_default_model()
    _model(False)
    s, _h = _darcy(False)
    s.storage = 2.0
    assert float(s.storage) == 2.0


def test_richards_capacity_takes_units_alike():
    _model(True)
    try:
        mesh = uw.meshing.UnstructuredSimplexBox(
            minCoords=(uw.quantity(0, "m"), uw.quantity(0, "m")),
            maxCoords=(uw.quantity(1, "m"), uw.quantity(1, "m")), cellSize=uw.quantity(0.5, "m"))
        psi = uw.discretisation.MeshVariable("psi", mesh, 1, degree=1, units="m")
        r = uw.systems.Richards(mesh, psi_Field=psi)
        per_length = (1 / uw.units("m")).dimensionality      # the default, 1/m
        assert uw.units(str(uw.get_units(r.capacity))).dimensionality == per_length
        r.capacity = uw.quantity(0.1, "1/m")
        with pytest.raises(ValueError, match="per unit length"):
            r.capacity = uw.quantity(0.1, "m")
        with pytest.raises(ValueError, match="ambiguous"):
            r.capacity = 0.1
    finally:
        uw.reset_default_model()


@pytest.mark.parametrize("make", [lambda: 2j, lambda: sympy.I, lambda: uw.expression("S_c", sympy.I, "s")],
                         ids=["python-complex", "sympy-I", "expression-of-I"])
def test_a_complex_storage_is_refused_with_a_message(make):
    _model(True)
    try:
        s, _h = _darcy(True)
        with pytest.raises(ValueError, match="not a real number"):
            s.storage = make()
    finally:
        uw.reset_default_model()


def test_an_expression_of_a_storage_quantity_is_checked_for_dimension():
    """2*S with S a storage quantity is taken; with S in Pa it is refused."""
    _model(True)
    try:
        s, _h = _darcy(True)
        s.storage = 2 * uw.expression("S_q", uw.quantity(1e-4, "1/m"), "s")
        with pytest.raises(ValueError, match="per unit length"):
            s.storage = 2 * uw.expression("S_pa2", uw.quantity(2, "Pa"), "s")
    finally:
        uw.reset_default_model()


def test_a_storage_times_a_coordinate_is_refused_by_dimension_with_references():
    """E(1e-4 1/m) * x is dimensionless with reference quantities (x has length
    units there); it was taken, and solved differently in the two units modes.
    Without references a coordinate has no units, so the product is not judged."""
    _model(True)
    try:
        s, _h = _darcy(True)
        x = s.mesh.X[0]
        with pytest.raises(ValueError, match="per unit length"):
            s.storage = uw.expression("S_x", uw.quantity(1e-4, "1/m"), "s") * x
    finally:
        uw.reset_default_model()


def _richards(units):
    _model(units)
    if units:
        mesh = uw.meshing.StructuredQuadBox(
            elementRes=(2, 2), minCoords=(uw.quantity(0, "m"), uw.quantity(0, "m")),
            maxCoords=(uw.quantity(1, "m"), uw.quantity(1, "m")))
    else:
        mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2), minCoords=(0.0, 0.0),
                                            maxCoords=(1.0, 1.0))
    psi = uw.discretisation.MeshVariable("psi_g", mesh, 1, degree=1,
                                         units="m" if units else None)
    return uw.systems.Richards(mesh, psi_Field=psi), psi


@pytest.mark.parametrize("units", [False, True, "si-units"],
                         ids=["si", "references", "si-with-units"])
@pytest.mark.parametrize("Ss", [0.0, "quantity"], ids=["Ss-zero", "Ss-per-m"])
def test_a_head_dependent_gardner_capacity_is_taken(units, Ss):
    """gardner_C is a Piecewise: 0 (or Ss) above the water table, alpha (theta_s -
    theta_r) exp(alpha psi) below. Its units were read whole, as dimensionless,
    and the dimensional alpha inside made it look like a quantity whose units
    cancel, so a valid capacity was refused. Each branch is now checked: 1/m."""
    from underworld3.utilities.retention_curves import gardner_C
    strict = uw.is_strict_units_active()
    try:
        if units == "si-units":
            # no reference quantities, a head in metres (strict units off)
            uw.reset_default_model()
            uw.use_strict_units(False)
            mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2), minCoords=(0.0, 0.0),
                                                maxCoords=(1.0, 1.0))
            psi = uw.discretisation.MeshVariable("psi_gs", mesh, 1, degree=1, units="m")
            r = uw.systems.Richards(mesh, psi_Field=psi)
        else:
            r, psi = _richards(units)
        with_units = bool(units)
        alpha = uw.expression("alpha_g", uw.quantity(1, "1/m") if with_units else 1.0, "alpha")
        Ss_value = (uw.expression("Ss_g", uw.quantity(1e-4, "1/m") if with_units else 1e-4, "Ss")
                    if Ss == "quantity" else 0.0)
        r.capacity = gardner_C(psi.sym[0], 0.1, 0.4, alpha, Ss=Ss_value)
    finally:
        uw.use_strict_units(strict)
        uw.reset_default_model()


def test_a_gardner_capacity_of_another_dimension_is_refused():
    from underworld3.utilities.retention_curves import gardner_C
    try:
        r, psi = _richards(True)
        wrong = uw.expression("Ss_w", uw.quantity(1e-4, "Pa"), "Ss")
        with pytest.raises(ValueError, match="per unit length"):
            r.capacity = gardner_C(psi.sym[0], 0.1, 0.4,
                                   uw.expression("alpha_w", uw.quantity(1, "1/m"), "a"), Ss=wrong)
    finally:
        uw.reset_default_model()


def test_a_storage_plus_a_plain_number_is_refused_with_references():
    """S + 1: the 1 means 1/m without reference quantities but 1/L0 with them.
    Each term is checked: with references the plain term is ambiguous."""
    _model(True)
    try:
        s, _h = _darcy(True)
        S = uw.expression("S_p1", uw.quantity(1, "1/m"), "S")
        with pytest.raises(ValueError, match="ambiguous"):
            s.storage = S + 1
        s.storage = S + uw.expression("S_p2", uw.quantity(1, "1/m"), "S2")
    finally:
        uw.reset_default_model()
    _model(False)
    try:
        s, _h = _darcy(False)
        s.storage = uw.expression("S_p3", uw.quantity(1, "1/m"), "S") + 1   # SI: 1 is 1/m
    finally:
        uw.reset_default_model()


@pytest.mark.parametrize("units", [False, True], ids=["si", "references"])
@pytest.mark.parametrize("make", [
    lambda: uw.quantity(2j, "1/m"),
    lambda: 2j * uw.units("1/m"),
    lambda: uw.expression("S_cx", uw.quantity(2j, "1/m"), "S"),
    lambda: uw.quantity(np.array([1.0, 2.0]), "1/m"),
], ids=["complex", "raw-pint-complex", "named-complex", "array"])
def test_a_storage_quantity_must_be_a_real_scalar(units, make):
    _model(units)
    try:
        s, _h = _darcy(units)
        with pytest.raises(ValueError, match="real number|single value"):
            s.storage = make()
    finally:
        uw.reset_default_model()


def test_a_capacity_quantity_must_be_a_real_scalar():
    try:
        r, _psi = _richards(True)
        with pytest.raises(ValueError, match="real number"):
            r.capacity = uw.quantity(2j, "1/m")
    finally:
        uw.reset_default_model()


@pytest.mark.parametrize("curve", ["van_genuchten_C", "gardner_C", "haverkamp_C"])
def test_a_plain_ss_in_a_retention_capacity_points_to_a_named_quantity(curve):
    """With reference quantities and a head in metres, a plain nonzero Ss inside
    a retention capacity is refused, and the message says how to give it: a
    retention function takes a named quantity, not a bare one."""
    from underworld3.utilities import retention_curves
    try:
        r, psi = _richards(True)
        # Haverkamp's alpha is a length to the power beta (m**2 for beta = 2)
        alpha_units = "m**2" if curve == "haverkamp_C" else "1/m"
        alpha = uw.expression(f"alpha_{curve}", uw.quantity(1, alpha_units), "alpha")
        shape = {"van_genuchten_C": (2.0,), "gardner_C": (), "haverkamp_C": (2.0,)}[curve]
        make = getattr(retention_curves, curve)
        with pytest.raises(ValueError, match=r"uw\.expression\('Ss', uw\.quantity\(1e-05, '1/m'\)\)"):
            r.capacity = make(psi.sym[0], 0.1, 0.4, alpha, *shape, Ss=1e-5)
        named_Ss = uw.expression(f"Ss_{curve}", uw.quantity(1e-5, "1/m"), "Ss")
        r.capacity = make(psi.sym[0], 0.1, 0.4, alpha, *shape, Ss=named_Ss)
    finally:
        uw.reset_default_model()


def test_a_plain_alpha_in_the_unsaturated_branch_is_not_compared():
    """A plain alpha makes the unsaturated branch a term of a field and plain
    numbers, which states no units: it is taken, as before."""
    from underworld3.utilities.retention_curves import gardner_C
    try:
        r, psi = _richards(True)
        r.capacity = gardner_C(psi.sym[0], 0.1, 0.4, 1.0)
    finally:
        uw.reset_default_model()
