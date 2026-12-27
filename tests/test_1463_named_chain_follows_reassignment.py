r"""A product of a named quantity follows a reassignment at any depth of names (#1463).

With units, a number or a quantity times (or over) a named quantity is a named
product whose value is folded from its operands (#1465). A constitutive
parameter is itself a named expression holding the user's named expression, so
the operand the solvers multiply is one name or more away from the quantity. If
only the operand's own ``_sym`` is followed, ``1*eta`` and ``1/eta`` (the Stokes
Jacobian and pressure preconditioner) and ``2*G`` (the solid laws' stress) keep
the value they had when the solver was built, and changing ``eta.sym`` or
``G.sym`` between two solves of one solver gives

- Stokes: the right answer slowly or not at all (60 Newton steps and
  DIVERGED_MAX_IT instead of 1; the Jacobian 0.24 off finite differences);
- ``LinearElastic`` and ``ElastoPlastic``: the answer for the OLD shear modulus
  (15% off after a threefold change), and a changed bulk modulus slowly.

Here the whole chain of names is followed, to the object at its end.

Fixtures are small (a 2-D box of 0.25 cells); each compares one solver, solved,
changed and solved again, with a solver built fresh at the new value.
"""

import numpy as np
import pytest
import sympy

import underworld3 as uw
from underworld3.function import expressions as E

pytestmark = pytest.mark.level_2

q = uw.quantity


@pytest.fixture(autouse=True)
def reset_model_state():
    uw.reset_default_model()
    uw.use_strict_units(False)
    uw.use_nondimensional_scaling(False)
    yield
    uw.reset_default_model()
    uw.use_strict_units(False)
    uw.use_nondimensional_scaling(False)


# ---------------------------------------------------------------- the chain itself

@pytest.mark.tier_a
def test_a_product_three_names_deep_follows_the_end_of_the_chain():
    c = uw.expression("c_chain3", q(2.0, "Pa"), "end")
    b = uw.expression("b_chain3", c, "middle")
    a = uw.expression("a_chain3", b, "start")
    twice, inverse = 2 * a, 1 / a
    assert isinstance(twice, E._NamedProduct) and isinstance(inverse, E._NamedProduct)
    assert twice.value == pytest.approx(4.0) and inverse.value == pytest.approx(0.5)
    c.sym = q(3.0, "Pa")
    assert twice.value == pytest.approx(6.0) and inverse.value == pytest.approx(1 / 3)


@pytest.mark.tier_a
def test_a_middle_name_reassigned_to_another_object_is_followed():
    c = uw.expression("c_mid", q(2.0, "Pa"), "end")
    b = uw.expression("b_mid", c, "middle")
    a = uw.expression("a_mid", b, "start")
    twice = 2 * a
    assert twice.value == pytest.approx(4.0)
    other = uw.expression("d_mid", q(7.0, "Pa"), "another end")
    b.sym = other                       # the middle now holds a different name
    assert twice.value == pytest.approx(14.0)
    other.sym = q(8.0, "Pa")            # and that name is followed in turn
    assert twice.value == pytest.approx(16.0)
    b.sym = q(11.0, "Pa")               # the middle now holds a quantity itself
    assert twice.value == pytest.approx(22.0)
    c.sym = q(100.0, "Pa")              # the old end no longer matters
    assert twice.value == pytest.approx(22.0)


@pytest.mark.tier_a
def test_a_long_chain_is_followed_once_per_name():
    end = uw.expression("z_long_0", q(1.0, "Pa"), "end")
    e = end
    for i in range(300):
        e = uw.expression(f"z_long_{i + 1}", e, "link")
    last, held = E._end_of_names(e)
    assert last is end and held is end._sym
    end.sym = q(2.0, "Pa")
    assert E._end_of_names(e)[1] is end._sym


@pytest.mark.tier_a
def test_a_cycle_of_names_ends_the_walk():
    """A cycle cannot be evaluated (its value recurses, as before this change);
    the walk stops at the name it has passed, and says so."""
    x = uw.expression("x_cycle", q(1.0, "Pa"), "x")
    y = uw.expression("y_cycle", x, "y")
    x.sym = y
    last, held = E._end_of_names(y)
    assert held is E._A_CYCLE and last in (x, y)
    assert not E._a_held_named_quantity(y)


# ---------------------------------------------------------------- Stokes

def _dense(M):
    C = M.copy()
    A = np.asarray(C.convert("dense").getDenseArray()).copy()
    C.destroy()
    return A


def _stokes_model(units):
    if units:
        uw.get_default_model().set_reference_quantities(
            length=q(1000, "km"), velocity=q(1, "cm/year"), viscosity=q(1e21, "Pa*s"),
            temperature=q(1000, "K"))
        L = q(1000, "km")
    else:
        L = 1.0
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0 * L, 0.0 * L), maxCoords=(L, L),
                                             cellSize=0.25 * L, qdegree=3)
    v = uw.discretisation.MeshVariable("V1463", mesh, 2, degree=2,
                                       units="cm/year" if units else None)
    p = uw.discretisation.MeshVariable("P1463", mesh, 1, degree=1,
                                       units="MPa" if units else None)
    return mesh, v, p


def _stokes(mesh, v, p, eta, units):
    x, y = mesh.X
    st = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    st.constitutive_model = uw.constitutive_models.ViscousFlowModel
    st.constitutive_model.Parameters.shear_viscosity_0 = eta
    width = uw.expression("Lx1463", q(1000, "km"), "width") if units else 1.0
    rho_g = uw.expression("rhog1463", q(3.3e4, "Pa/m"), "weight") if units else 1.0
    st.bodyforce = sympy.Matrix([[0, -rho_g * sympy.sin(sympy.pi * x / width)
                                  * sympy.cos(sympy.pi * y / width)]])
    for wall in ("Left", "Right", "Bottom", "Top"):
        st.add_dirichlet_bc((0.0, 0.0), wall)
    st.petsc_use_pressure_nullspace = True
    st.tolerance = 1.0e-6
    st.petsc_options["snes_max_it"] = 20
    if hasattr(st, "check_pressure_error"):
        st.check_pressure_error = False
    return st


def _jacobians_at(st, X):
    J, P, _ = st.snes.getJacobian()
    st.snes.computeJacobian(X, J, P)
    return _dense(J), _dense(P)


@pytest.mark.tier_b
@pytest.mark.parametrize("units", [True, False], ids=["units", "no_units"])
@pytest.mark.parametrize("depth", [1, 3], ids=["the_name", "three_names_deep"])
def test_a_viscosity_changed_between_solves_reaches_the_jacobian(units, depth):
    """After eta doubles, the next solve takes one Newton step (the problem is
    linear), and the Jacobian and the preconditioner at its solution are a fresh
    solver's."""
    from underworld3.utilities.rotated_bc import _gather_fields_to_global
    mesh, v, p = _stokes_model(units)

    def viscosity(value, tag):
        end = uw.expression(f"eta_{tag}", q(value, "Pa*s") if units else value, "viscosity")
        e = end
        for i in range(depth - 1):
            e = uw.expression(f"eta_{tag}_{i}", e, "a name for the viscosity")
        return end, e

    end, eta = viscosity(1e21 if units else 1.0, "old")
    st = _stokes(mesh, v, p, eta, units)
    st.solve(zero_init_guess=True)
    end.sym = q(2e21, "Pa*s") if units else 2.0
    st.solve()
    steps = st.snes.getIterationNumber()
    assert st.snes.getConvergedReason() > 0
    X = _gather_fields_to_global(st)
    J_old, P_old = _jacobians_at(st, X)

    _, eta_new = viscosity(2e21 if units else 2.0, "new")
    fresh = _stokes(mesh, v, p, eta_new, units)
    fresh.solve(zero_init_guess=True)
    Y = _gather_fields_to_global(fresh)
    Y.array[...] = X.array
    J_new, P_new = _jacobians_at(fresh, Y)
    assert steps <= 1
    assert np.linalg.norm(J_old - J_new) <= 1.0e-10 * np.linalg.norm(J_new)
    assert np.linalg.norm(P_old - P_new) <= 1.0e-10 * np.linalg.norm(P_new)


# ---------------------------------------------------------------- the solid laws

_L, _MU, _K, _RHO_G = 2000.0, 30.0e9, 50.0e9, 3.0e4
_COUNT = [0]


def _block(units, form, law, mu_value, K_value, mesh=None):
    if mesh is None:
        if units:
            uw.get_default_model().set_reference_quantities(
                domain_size=q(1, "km"), rock_rigidity=q(10, "GPa"), loading_time=q(1, "kyr"))
            uw.use_nondimensional_scaling(True)
            corners = dict(minCoords=(q(0, "m"), q(0, "m")), maxCoords=(q(_L, "m"), q(_L, "m")))
        else:
            corners = dict(minCoords=(0.0, 0.0), maxCoords=(_L, _L))
        mesh = uw.meshing.StructuredQuadBox(elementRes=(6, 6), **corners)
    cls = uw.systems.Elasticity if form == "displacement" else uw.systems.Elasticity_Mixed
    solver = cls(mesh)
    solver.constitutive_model = getattr(uw.constitutive_models.solid, law)
    P = solver.constitutive_model.Parameters
    _COUNT[0] += 1
    n = _COUNT[0]
    mu = uw.expression(rf"\mu_{{1463,{n}}}", q(mu_value, "Pa") if units else mu_value, "shear modulus")
    K = uw.expression(rf"K_{{1463,{n}}}", q(K_value, "Pa") if units else K_value, "bulk modulus")
    P.shear_modulus = mu
    P.bulk_modulus = K
    if law == "ElastoPlastic":
        # far above the stress the load makes (rho g L = 60 MPa): every step is
        # elastic, so a solver that has taken steps and a fresh one hold the same
        # (zero) plastic strain, and their answers can be compared exactly
        P.cohesion = q(1.0e12, "Pa") if units else 1.0e12
    rho_g = q(_RHO_G, "Pa/m") if units else _RHO_G
    solver.bodyforce = (0.0 * rho_g, -rho_g)
    solver.add_essential_bc((0.0, 0.0), "Bottom")
    solver.tolerance = 1.0e-10
    return mesh, solver, mu, K


def _displacement(solver, units):
    u = solver.u.array
    return np.asarray(u.to("m").magnitude if (units and hasattr(u, "to")) else u, dtype=float)


@pytest.mark.tier_b
@pytest.mark.parametrize("units", [True, False], ids=["units", "no_units"])
@pytest.mark.parametrize("form", ["displacement", "mixed"])
@pytest.mark.parametrize("law", ["LinearElastic", "ElastoPlastic"])
@pytest.mark.parametrize("modulus", ["shear", "bulk"])
def test_a_modulus_changed_between_solves_gives_the_new_answer(units, form, law, modulus):
    """A threefold change of the named modulus: the next solve gives a fresh
    solver's displacement, in at most one Newton step more than the fresh solver
    takes. Before the fix a changed shear modulus gave the old modulus's answer
    (0.39 off where the answer is 0.36, with units), and a changed bulk modulus
    took 20 to 28 steps against 1 or 2.

    One step more, not the same number: the displacement form's GAMG
    preconditioner keeps its interpolation when the matrix changes with the same
    pattern (PETSc's default), so the first step after a shear change can land
    just above the 1e-10 target (3.4 against 2.6) where a fresh solver's lands
    at 1.3. With ``pc_gamg_reuse_interpolation`` off the steps are equal; the
    matrix itself is the fresh solver's (measured)."""
    mesh, solver, mu, K = _block(units, form, law, _MU, _K)
    solver.solve()
    if modulus == "shear":
        mu.sym = q(3 * _MU, "Pa") if units else 3 * _MU
        new = dict(mu_value=3 * _MU, K_value=_K)
    else:
        K.sym = q(3 * _K, "Pa") if units else 3 * _K
        new = dict(mu_value=_MU, K_value=3 * _K)
    solver.solve()
    steps = solver.snes.getIterationNumber()
    changed = _displacement(solver, units)

    _, fresh, _, _ = _block(units, form, law, mesh=mesh, **new)
    fresh.solve()
    reference = _displacement(fresh, units)
    assert np.abs(changed - reference).max() <= 1.0e-7 * np.abs(reference).max()
    assert steps <= max(fresh.snes.getIterationNumber(), 1) + 1


@pytest.mark.tier_b
@pytest.mark.parametrize("form", ["displacement", "mixed"])
def test_no_frozen_product_of_a_named_modulus_reaches_a_yielding_law(form):
    """With units and a yielding ElastoPlastic (where a solver that has taken
    steps and a fresh one hold different plastic strains, so their answers do not
    compare): after the shear modulus changes, every product of a named quantity
    among the solver's run-time constants is a named product, and the value the
    solver packs for it is its current value."""
    from underworld3.utilities._jitextension import _pack_constants
    mesh, solver, mu, K = _block(True, form, "ElastoPlastic", _MU, _K)
    solver.constitutive_model.Parameters.cohesion = q(1.0e7, "Pa")
    solver.solve()
    mu.sym = q(3 * _MU, "Pa")
    solver._update_constants()
    packed = _pack_constants(solver.constants_manifest)
    products = [(i, e) for i, e in solver.constants_manifest
                if str(getattr(e, "name", "")).startswith("(")]
    assert products, "the law multiplies its modulus by a number"
    for i, e in products:
        assert isinstance(e, E._NamedProduct), f"slot {i} {e.name} is a frozen snapshot"
    # the same slots, packed by a solver built fresh at the new modulus
    _, fresh, _, _ = _block(True, form, "ElastoPlastic", 3 * _MU, _K, mesh=mesh)
    fresh.constitutive_model.Parameters.cohesion = q(1.0e7, "Pa")
    fresh.petsc_options["snes_max_it"] = 0
    try:
        fresh.solve()
    except Exception:
        pass
    fresh_packed = {str(e.name): float(_pack_constants(fresh.constants_manifest)[i])
                    for i, e in fresh.constants_manifest
                    if str(getattr(e, "name", "")).startswith("(")}
    for i, e in products:
        name = str(e.name)
        if name in fresh_packed:
            assert float(packed[i]) == pytest.approx(fresh_packed[name], rel=1e-12), name


# ------------------------------------- an operand that becomes a plain number (#1465)

_PLAIN_FORMS = {
    # build from L, and the hand value from what L holds
    "named-times-a-number": (lambda L: L * 2, lambda x: x * 2),
    "a-number-times-named": (lambda L: 2 * L, lambda x: 2 * x),
    "named-over-a-number": (lambda L: L / 4, lambda x: x / 4),
    "a-number-over-named": (lambda L: 2 / L, lambda x: 2 / x),
    "named-times-a-quantity": (lambda L: L * q(3.0, "s"), lambda x: x * q(3.0, "s")),
    "a-quantity-over-named": (lambda L: q(3.0, "s") / L, lambda x: q(3.0, "s") / x),
}
_POINT = np.array([[0.5, 0.5]])


def _with_references(references):
    if references:
        uw.get_default_model().set_reference_quantities(
            length=q(1, "km"), time=q(1, "s"), mass=q(1, "kg"), temperature=q(100, "K"))


def _magnitude(x):
    return float(getattr(x, "value", x))


def _unwrapped(e):
    return float(uw.unwrap(e, keep_constants=False))


def _held_alone(x):
    """What unwrap gives for this value held alone in a name."""
    _COUNT[0] += 1
    return _unwrapped(uw.expression(rf"H_{{{_COUNT[0]}}}", x, "held"))


def _evaluated_si(e):
    uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=0.5)
    r = uw.function.evaluate(e, _POINT)
    magnitude = float(np.asarray(getattr(r, "magnitude", r)).ravel()[0])
    units = getattr(r, "units", None)
    if units is None:
        return magnitude
    return float(q(magnitude, str(units)).to_base_units()._pint_qty.magnitude)


def _si(x):
    return float(x.to_base_units()._pint_qty.magnitude) if hasattr(x, "to_base_units") \
        else float(x)


def _outcome(f):
    """A call's result, or the type of what it raised: two objects that should
    behave alike are compared on this."""
    try:
        r = f()
    except Exception as e:      # noqa: BLE001 - the outcome is what is compared
        return type(e).__name__
    return (round(_magnitude(r), 12), str(getattr(r, "units", None)))


def _reads_like(P, x):
    """P reads as the value x does when x is held alone in a name: value, units,
    quantity, to(), unwrap and evaluate."""
    _COUNT[0] += 1
    alone = uw.expression(rf"A_{{{_COUNT[0]}}}", x, "alone")
    assert _magnitude(P.value) == pytest.approx(_magnitude(x), rel=1e-12)
    assert str(P.units) == str(getattr(x, "units", None))
    assert _magnitude(P.quantity) == pytest.approx(_magnitude(alone.quantity), rel=1e-12)
    target = "ms" if getattr(x, "units", None) is not None and "second" in str(x.units) \
        else "m"
    assert _outcome(lambda: P.to(target)) == _outcome(lambda: alone.to(target))
    assert _unwrapped(P) == pytest.approx(_held_alone(x), rel=1e-12)
    assert _evaluated_si(P) == pytest.approx(_si(x), rel=1e-12)


@pytest.mark.tier_a
@pytest.mark.parametrize("form", list(_PLAIN_FORMS))
@pytest.mark.parametrize("references", [False, True], ids=["no_references", "references"])
def test_a_named_product_whose_operand_becomes_a_number_is_the_plain_product(references, form):
    """``L.sym = 5.0`` after ``2*L`` was built: the product reads as ``2*5.0``.
    Before #1465 a frozen product kept the old value; with #1465 ``.value``
    raised AttributeError."""
    _with_references(references)
    build, hand = _PLAIN_FORMS[form]
    _COUNT[0] += 1
    L = uw.expression(rf"L_{{plain,{_COUNT[0]}}}", q(2.0, "m"), "length")
    P = build(L)
    assert isinstance(P, E._NamedProduct)
    L.sym = 5.0
    _reads_like(P, hand(5.0))


@pytest.mark.tier_a
@pytest.mark.parametrize("form", list(_PLAIN_FORMS))
@pytest.mark.parametrize("references", [False, True], ids=["no_references", "references"])
def test_a_number_that_becomes_a_quantity_again_is_followed(references, form):
    """The reverse: the operand goes quantity, number, quantity; the product
    follows each, back to a quantity with units."""
    _with_references(references)
    build, hand = _PLAIN_FORMS[form]
    _COUNT[0] += 1
    L = uw.expression(rf"L_{{back,{_COUNT[0]}}}", q(2.0, "m"), "length")
    P = build(L)
    L.sym = 5.0
    _reads_like(P, hand(5.0))
    L.sym = q(4.0, "m")
    _reads_like(P, hand(q(4.0, "m")))


@pytest.mark.tier_a
@pytest.mark.parametrize("references", [False, True], ids=["no_references", "references"])
def test_a_product_built_on_a_number_follows_it_into_a_quantity(references):
    """``2*L`` built while L held a number is a plain symbolic product; L then
    becomes a quantity, and unwrap and evaluate give the quantity's product."""
    _with_references(references)
    _COUNT[0] += 1
    L = uw.expression(rf"L_{{num,{_COUNT[0]}}}", 5.0, "length")
    P = 2 * L
    L.sym = q(3.0, "m")
    assert _unwrapped(P) == pytest.approx(_held_alone(q(6.0, "m")), rel=1e-12)
    assert _evaluated_si(P) == pytest.approx(6.0, rel=1e-12)


@pytest.mark.tier_b
@pytest.mark.parametrize("references", [False, True], ids=["no_references", "references"])
def test_a_solve_reads_a_named_product_whose_operand_became_a_number(references):
    """``2*L`` with L a quantity, then ``L.sym = 5.0``: a Poisson solve reads the
    product as 10, as a solver built fresh on 10 does. Without reference
    quantities it is the source; with them, a model refuses a plain diffusivity,
    so it scales one (1 m^2/s times the product)."""
    _with_references(references)

    def poisson(factor):
        mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                                 cellSize=0.25)
        _COUNT[0] += 1
        u = uw.discretisation.MeshVariable(f"Up{_COUNT[0]}", mesh, 1, degree=2)
        solver = uw.systems.Poisson(mesh, u_Field=u)
        solver.constitutive_model = uw.constitutive_models.DiffusionModel
        if references:
            solver.constitutive_model.Parameters.diffusivity = q(1.0, "m**2/s") * factor
            solver.f = q(1.0e-6, "1/s")
        else:
            solver.constitutive_model.Parameters.diffusivity = 1.0
            solver.f = factor
        for wall in ("Left", "Right", "Top", "Bottom"):
            solver.add_dirichlet_bc(0.0, wall)
        solver.tolerance = 1e-10
        return solver, u

    _COUNT[0] += 1
    L = uw.expression(rf"L_{{solve,{_COUNT[0]}}}", q(2.0, "m"), "length")
    P = 2 * L
    L.sym = 5.0
    solver, u = poisson(P)
    solver.solve()
    fresh, uf = poisson(uw.expression(rf"F_{{solve,{_COUNT[0]}}}", 10.0, "fresh"))
    fresh.solve()
    a, b = np.asarray(u.array).ravel(), np.asarray(uf.array).ravel()
    assert np.linalg.norm(b) > 0
    assert np.linalg.norm(a - b) <= 1e-9 * np.linalg.norm(b)
