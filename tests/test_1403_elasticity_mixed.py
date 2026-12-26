r"""Mixed displacement-pressure elasticity, ``uw.systems.Elasticity_Mixed``.

The saddle-point form of the elasticity solver: the pressure is an unknown, and
the constraint row is the compressible one,

.. math::

    \operatorname{tr}\boldsymbol\varepsilon - \operatorname{tr}\boldsymbol\varepsilon^{\rm in}
        + P/K = 0, \qquad P = p - \lambda_{\rm pen}\,\mu\,\nabla\cdot\mathbf u ,

with :math:`P` the mechanical pressure (the solved :math:`p` itself when the
augmented-Lagrangian penalty is zero). It is the form for a nearly
incompressible material, where the displacement form locks. Its laws, loads,
initial stress and boundary conditions are the displacement form's.

Every test asserts against a closed form or an exactness property:

- the traction patch test, exact to solver precision, in 2-D and 3-D;
- Lamé's cylinder, at :math:`\nu = 1/4` and at :math:`\nu = 0.4999`, where the
  error stays that of the compressible case (no locking);
- one Newton step for the linear problem (the saddle point assembles the
  constraint's pressure tangent);
- the penalty: in the continuum it changes nothing but the multiplier; discretely
  it moves the solution from the mixed form's (zero penalty, the pressure term
  :math:`-K\,\Pi\nabla\cdot\mathbf u` projected onto the pressure space) to the
  displacement form's (:math:`K/\mu`, where the multiplier vanishes): at
  :math:`K/\mu` the solution is the displacement form's, exactly;
- an initial stress relaxing to its closed-form strain, and a balanced one
  converging at rest;
- the refusals: a constraint, a pressure null space, the DEVSS split, a flow
  law, Nitsche.
"""

import numpy as np
import pytest
import sympy

import underworld3 as uw
from test_1401_elasticity_static import AFFINE_2D, AFFINE_3D, TIGHT, _max_rel, _rel_l2

# The saddle point's iterative solve leaves the pressure of an exact problem at
# about 1e-9 relative (measured 1.1e-9 on the 3-D patch at tolerance 1e-10).
PRESSURE_TIGHT = 1.0e-8

pytestmark = pytest.mark.level_2

MU = 1.0
# Lamé's cylinder at h = 0.1, P2-P1, relative L2 error, measured 2026-12-26 on the
# mixed form on SegmentofAnnulus(angleExtent=90): 1.118e-3 at nu = 1/4 (the
# compressible Stokes route, the same continuous problem, gives 1.1146e-3, test_1393)
# and 2.172e-4 at nu = 0.4999 (the displacement form locks there at 1.399e-3).
# Within 5% at nu = 1/4, and 10% at 0.4999, where the error is small enough that
# the meshes from different platforms' gmsh builds move it by 5%.
LAME_BOUND = {0.25: 1.05 * 1.118e-3, 0.4999: 1.10 * 2.172e-4}


def _mixed(mesh, K, degree=2, tolerance=1.0e-10):
    solver = uw.systems.Elasticity_Mixed(mesh, degree=degree)
    solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
    solver.constitutive_model.Parameters.shear_modulus = MU
    solver.constitutive_model.Parameters.bulk_modulus = K
    solver.tolerance = tolerance
    return solver


def _hooke(u_exact, X, K):
    """The stress of a displacement written in the coordinates, plane strain or 3-D."""
    dim = len(X)
    grad = sympy.Matrix(u_exact).reshape(1, dim).jacobian(sympy.Matrix(X))
    eps = (grad + grad.T) / 2
    lam = K - sympy.Rational(2, 3) * MU
    return lam * eps.trace() * sympy.eye(dim) + 2 * MU * eps


@pytest.mark.tier_b
@pytest.mark.parametrize("dim", [2, 3])
def test_affine_displacement_with_tractions_is_exact(dim):
    """Dirichlet data on the faces through the origin, minus the traction on the
    others: the solve is the affine field, and the pressure its constant
    :math:`-K\\operatorname{tr}\\boldsymbol\\varepsilon`."""
    K = 5.0 / 3.0
    A = AFFINE_2D if dim == 2 else AFFINE_3D
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0,) * dim, maxCoords=(1.0,) * dim,
                                             cellSize=0.25 if dim == 2 else 0.5)
    exact = sympy.Matrix(A) * sympy.Matrix(mesh.X).T
    sigma = _hooke(exact, list(mesh.X), K)
    solver = _mixed(mesh, K)
    fixed = ("Left", "Bottom") if dim == 2 else ("Left", "Front", "Bottom")
    loaded = ((("Right", [1, 0]), ("Top", [0, 1])) if dim == 2 else
              (("Right", [1, 0, 0]), ("Back", [0, 1, 0]), ("Top", [0, 0, 1])))
    for name in fixed:
        solver.add_essential_bc(exact.T, name)
    for name, n in loaded:
        solver.add_natural_bc(-(sigma * sympy.Matrix(n)).T, name)
    solver.solve()
    assert _max_rel(solver.u, lambda c: c @ A.T) < TIGHT
    pressure = -K * float(np.trace(A))
    p = np.asarray(solver.p.array).reshape(-1)
    assert np.abs(p - pressure).max() < PRESSURE_TIGHT * abs(pressure)


A_IN, B_OUT, P_IN = 0.5, 1.0, 1.0


def _lame(K, penalty=None):
    mesh = uw.meshing.SegmentofAnnulus(radiusOuter=B_OUT, radiusInner=A_IN, angleExtent=90.0,
                                       cellSize=0.1, qdegree=4)
    x, y = mesh.X
    r = sympy.sqrt(x**2 + y**2)
    lam = K - 2.0 * MU / 3.0
    A = P_IN * A_IN**2 / (B_OUT**2 - A_IN**2)
    B = P_IN * A_IN**2 * B_OUT**2 / (B_OUT**2 - A_IN**2)
    u_r = A / (2 * (lam + MU)) * r + B / (2 * MU) / r
    exact = sympy.Matrix([[u_r * x / r, u_r * y / r]])
    solver = _mixed(mesh, K)
    if penalty is not None:
        solver.penalty = penalty
    solver.add_natural_bc(-P_IN * sympy.Matrix([[x / r, y / r]]), "Lower")
    for name in ("Upper", "Left", "Right"):
        solver.add_essential_bc(exact, name)
    solver.solve()
    return solver, mesh, exact


@pytest.mark.tier_b
@pytest.mark.parametrize("nu", [0.25, 0.4999])
def test_lame_cylinder_does_not_lock(nu):
    """:math:`K = 2\\mu(1+\\nu)/(3(1-2\\nu))`: :math:`5\\mu/3` at :math:`\\nu = 1/4` and
    :math:`4999.67\\mu` at 0.4999. One Newton step, and an error within 5% (10% at
    0.4999) of the measured one at each (no locking: the displacement form's is 1.40e-3 at
    0.4999)."""
    K = 2 * MU * (1 + nu) / (3 * (1 - 2 * nu))
    solver, mesh, exact = _lame(K)
    assert solver.snes.getConvergedReason() > 0
    assert solver.snes.getIterationNumber() == 1
    assert _rel_l2(mesh, solver.u, exact) < LAME_BOUND[nu]


@pytest.mark.tier_b
def test_at_the_penalty_k_over_mu_the_mixed_form_is_the_displacement_form():
    """With the constraint written in the mechanical pressure, the penalty
    :math:`K/\\mu` makes the constraint row :math:`p/K = 0`: the multiplier vanishes
    and the momentum flux is the displacement form's. The displacement then equals
    ``Elasticity``'s on the same mesh, to the solver tolerance; a penalty of one
    lies between the two forms and is as accurate as either."""
    K = 5.0 / 3.0
    mixed, mesh, exact = _lame(K, penalty=K / MU)
    u_mixed = np.asarray(mixed.u.array).copy()
    assert np.abs(np.asarray(mixed.p.array)).max() < 1.0e-8 * K * np.abs(u_mixed).max()

    x, y = mesh.X
    r = sympy.sqrt(x**2 + y**2)
    displacement = uw.systems.Elasticity(mesh, degree=2)
    displacement.constitutive_model = uw.constitutive_models.solid.LinearElastic
    displacement.constitutive_model.Parameters.shear_modulus = MU
    displacement.constitutive_model.Parameters.bulk_modulus = K
    displacement.tolerance = 1.0e-10
    displacement.add_natural_bc(-P_IN * sympy.Matrix([[x / r, y / r]]), "Lower")
    for name in ("Upper", "Left", "Right"):
        displacement.add_essential_bc(exact, name)
    displacement.solve()
    u_displacement = np.asarray(displacement.u.array)
    assert np.abs(u_mixed - u_displacement).max() < 1.0e-8 * np.abs(u_displacement).max()

    between, mesh_b, exact_b = _lame(K, penalty=1.0)
    assert _rel_l2(mesh_b, between.u, exact_b) < LAME_BOUND[0.25]


@pytest.mark.tier_b
def test_initial_stress_relaxes_to_the_closed_form_strain():
    """As in the displacement form: a prestress diag(s_x, s_y) on rollers relaxes
    to the uniform strain that cancels it, which the space contains."""
    K = 5.0 / 3.0
    lam = K - 2.0 * MU / 3.0
    s_x, s_y = 0.3, -0.5
    tr = -(s_x + s_y) / (2 * (lam + MU))
    e_xx, e_yy = -(s_x + lam * tr) / (2 * MU), -(s_y + lam * tr) / (2 * MU)
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    solver = _mixed(mesh, K)
    solver.initial_stress = sympy.Matrix([[s_x, 0], [0, s_y]])
    solver.add_essential_bc([0.0, None], "Left")
    solver.add_essential_bc([None, 0.0], "Bottom")
    solver.solve()
    assert _max_rel(solver.u, lambda c: np.column_stack([e_xx * c[:, 0], e_yy * c[:, 1]])) < TIGHT


@pytest.mark.tier_b
def test_a_lithostatic_initial_stress_under_gravity_converges_at_rest():
    """A lithostatic prestress balancing gravity leaves the body at rest, and the
    solve converges at its default tolerance."""
    H, rho_g, K = 1.0, 2.0, 5.0 / 3.0
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, H),
                                             cellSize=0.25)
    y = mesh.X[1]
    solver = uw.systems.Elasticity_Mixed(mesh)
    solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
    solver.constitutive_model.Parameters.shear_modulus = MU
    solver.constitutive_model.Parameters.bulk_modulus = K
    solver.initial_stress = -rho_g * (H - y) * sympy.eye(2)
    solver.bodyforce = [0.0, -rho_g]
    solver.add_essential_bc([0.0, 0.0], "Bottom")
    solver.add_essential_bc([0.0, None], "Left")
    solver.add_essential_bc([0.0, None], "Right")
    solver.solve()
    assert solver.snes.getConvergedReason() > 0
    assert np.abs(np.asarray(solver.u.array)).max() < 1.0e-10 * rho_g * H**2 / MU


@pytest.mark.tier_b
def test_what_the_mixed_form_refuses():
    """The constraint is the law's, the pressure has no null space (the
    constraint's P term removes it), and the DEVSS split, a flow law and Nitsche
    do not apply."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.5)
    solver = _mixed(mesh, 5.0 / 3.0)
    with pytest.raises(AttributeError, match="constraint"):
        solver.constraints = sympy.Matrix([solver.div_u])
    with pytest.raises(ValueError, match="null space"):
        solver.petsc_use_pressure_nullspace = True
    with pytest.raises(ValueError, match="null space"):
        solver.petsc_use_nullspace = True
    with pytest.raises(NotImplementedError, match="DEVSS"):
        solver.devss_viscosity = 1.0
    with pytest.raises(NotImplementedError, match="rotated_freeslip"):
        solver.add_nitsche_bc(0.0, "Right")
    with pytest.raises(TypeError, match="solid"):
        solver.constitutive_model = uw.constitutive_models.ViscousFlowModel
    with pytest.raises(NotImplementedError, match="gauge"):
        solver.set_pressure_gauge("Top")
    with pytest.raises(NotImplementedError, match="time step"):
        solver.estimate_dt()
    with pytest.raises(ValueError, match="above K/mu"):
        solver.penalty = 2.0 * (5.0 / 3.0) / MU
    assert "displacement" in uw.systems.Elasticity_Mixed.describe_class()["facts"]["unknown"]


@pytest.mark.tier_b
def test_the_penalty_is_checked_against_the_moduli_at_every_solve():
    """A penalty above :math:`K/\\mu` is refused when the solve starts, however it
    got there: set before the law, made so by changing a modulus afterwards, or
    given as a named expression changed afterwards. A negative penalty is refused
    when set. A shear modulus of zero is not divided by."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.5)
    before_the_law = uw.systems.Elasticity_Mixed(mesh)
    before_the_law.penalty = 10.0
    before_the_law.constitutive_model = uw.constitutive_models.solid.LinearElastic
    before_the_law.constitutive_model.Parameters.shear_modulus = MU
    before_the_law.constitutive_model.Parameters.bulk_modulus = 5.0 / 3.0
    with pytest.raises(ValueError, match="above K/mu"):
        before_the_law.solve()

    softened = _mixed(mesh, 5000.0)
    softened.penalty = 100.0
    softened.constitutive_model.Parameters.bulk_modulus = 5.0 / 3.0
    with pytest.raises(ValueError, match="above K/mu"):
        softened.solve()

    named = _mixed(mesh, 5.0 / 3.0)
    with pytest.raises(ValueError, match="above K/mu"):
        named.penalty = uw.expression(r"\lambda_{\rm aug}", 10.0, "a penalty")
    changed = uw.expression(r"\lambda_{\rm aug,2}", 1.0, "a penalty")
    named.penalty = changed
    changed.sym = 10.0
    with pytest.raises(ValueError, match="above K/mu"):
        named.solve()

    with pytest.raises(ValueError, match="negative"):
        named.penalty = -1.0

    rigidless = _mixed(mesh, 5.0 / 3.0)
    with pytest.raises(ValueError, match="shear_modulus must be positive"):
        rigidless.constitutive_model.Parameters.shear_modulus = 0.0
    rigidless.constitutive_model.Parameters.shear_modulus.sym = 0.0     # past the setter
    rigidless.penalty = 1.0                                             # no division
    with pytest.raises(ValueError, match="shear_modulus must be positive"):
        rigidless.solve()


@pytest.mark.tier_b
def test_the_default_pressure_preconditioner_holds_a_bulk_modulus_jump():
    """The default preconditioner term :math:`K/\\mu` scales the pressure block to
    the Schur complement of the row written in stress, so the pressure sub-solve
    does not grow with :math:`K`. Across a jump from :math:`K = 5/3` to 5000 the
    last pressure sub-solve takes 9 iterations with the default and 53 with a
    constant term (175 at half the cell size; measured 2026-12-11)."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.2)
    x, y = mesh.X
    solver = uw.systems.Elasticity_Mixed(mesh)
    solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
    solver.constitutive_model.Parameters.shear_modulus = MU
    solver.constitutive_model.Parameters.bulk_modulus = (
        5.0 / 3.0 + (5000.0 - 5.0 / 3.0) * (1 + sympy.tanh(40 * (x - 0.5))) / 2)
    solver.bodyforce = [0.3 * sympy.sin(2 * y), -1.0 + 0.5 * x]
    solver.add_essential_bc([0.0, 0.0], "Bottom")
    solver.add_essential_bc([0.0, None], "Left")
    solver.add_essential_bc([0.0, None], "Right")
    solver.add_natural_bc([0.0, 1.0e-2], "Top")
    solver.solve()
    assert solver.snes.getConvergedReason() > 0
    pressure = [k for k in solver.snes.getKSP().getPC().getFieldSplitSubKSP()
                if k.getOptionsPrefix().endswith("pressure_")]
    assert len(pressure) == 1
    assert pressure[0].getIterationNumber() <= 20


@pytest.mark.tier_b
@pytest.mark.parametrize("case", ["confined", "rotated SI lithostatic"])
def test_a_prestress_at_rest_converges_on_either_route(case):
    """As in the displacement form: a confining stress on rollers on every wall,
    which acts only on the constrained rows, and an SI lithostatic block with
    rotated free slip on its sides, both at rest, converge at the default
    tolerance."""
    if case == "confined":
        L, rho_g, mu, bulk = 1.0, 0.0, MU, 5.0 / 3.0
    else:
        L, rho_g, mu, bulk = 1.0e4, 2.7e4, 3.0e10, 5.0e10
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(L, L),
                                             cellSize=L / 4)
    y = mesh.X[1]
    solver = uw.systems.Elasticity_Mixed(mesh)
    solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
    solver.constitutive_model.Parameters.shear_modulus = mu
    solver.constitutive_model.Parameters.bulk_modulus = bulk
    if case == "confined":
        solver.initial_stress = -1.0e6 * sympy.eye(2)
        scale = 1.0e6 / mu
        solver.add_essential_bc([0.0, None], "Left")
        solver.add_essential_bc([0.0, None], "Right")
        solver.add_essential_bc([None, 0.0], "Bottom")
        solver.add_essential_bc([None, 0.0], "Top")
    else:
        solver.initial_stress = -rho_g * (L - y) * sympy.eye(2)
        solver.bodyforce = [0.0, -rho_g]
        scale = rho_g * L**2 / mu
        solver.add_essential_bc([0.0, 0.0], "Bottom")
        solver.add_rotated_freeslip_bc(0.0, "Left")
        solver.add_rotated_freeslip_bc(0.0, "Right")
    solver.solve()
    assert solver.snes.getConvergedReason() > 0
    assert np.abs(np.asarray(solver.u.array)).max() < 1.0e-10 * scale


@pytest.mark.tier_b
def test_the_mixed_form_shares_the_displacement_forms_refusals_and_tolerance():
    """No displacement condition, a fault condition: refused. The default
    tolerance is 1e-6."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.5)
    solver = uw.systems.Elasticity_Mixed(mesh)
    assert solver.tolerance == 1.0e-6
    solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
    solver.add_natural_bc([0.0, 1.0], "Top")
    solver.add_natural_bc([0.0, -1.0], "Bottom")
    with pytest.raises(ValueError, match="rigid-body"):
        solver.solve()
    with pytest.raises(NotImplementedError, match="fault"):
        solver.add_fault_bc(0.0, "Fault")


@pytest.mark.tier_b
def test_a_declared_rigid_body_basis_answers_the_refusal():
    """Tractions alone, a pressure q on the top and bottom, with the three
    rigid-body modes declared: the solve is accepted, and the stress is the
    uniaxial compression, exactly (the displacement is affine)."""
    q = 1.0e-2
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    x, y = mesh.X
    solver = _mixed(mesh, 5.0 / 3.0)
    solver.add_natural_bc([0.0, q], "Top")           # a pressure q: q n, n = +y
    solver.add_natural_bc([0.0, -q], "Bottom")       # n = -y
    solver.petsc_velocity_nullspace_basis = [sympy.Matrix([[1, 0]]), sympy.Matrix([[0, 1]]),
                                             sympy.Matrix([[-y, x]])]
    solver.solve()
    assert solver.snes.getConvergedReason() > 0
    points = np.array([[0.3, 0.4], [0.7, 0.2], [0.5, 0.8]])
    sigma = np.asarray(uw.function.evaluate(solver.stress, points)).reshape(-1, 2, 2)
    assert np.abs(sigma[:, 1, 1] + q).max() < 1.0e-6 * q
    assert np.abs(sigma[:, 0, 0]).max() < 1.0e-6 * q
    assert np.abs(sigma[:, 0, 1]).max() < 1.0e-6 * q


def _column(K, q, tolerance=None, prestress=False):
    """A confined column: base fixed, sides on rollers, a pressure q on the top.
    The strain is uniaxial, u_y = -q y / (K + 4 mu / 3): purely volumetric as
    K/mu grows. With ``prestress``, a lithostatic initial stress balancing a body
    force is added under the same load."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    y = mesh.X[1]
    solver = uw.systems.Elasticity_Mixed(mesh)
    solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
    solver.constitutive_model.Parameters.shear_modulus = MU
    solver.constitutive_model.Parameters.bulk_modulus = K
    if prestress:
        solver.initial_stress = -2.0 * (1.0 - y) * sympy.eye(2)
        solver.bodyforce = [0.0, -2.0]
    if tolerance is not None:
        solver.tolerance = tolerance
    solver.add_essential_bc([0.0, 0.0], "Bottom")
    solver.add_essential_bc([0.0, None], "Left")
    solver.add_essential_bc([0.0, None], "Right")
    solver.add_natural_bc([0.0, q], "Top")          # a pressure q: q n
    solver.solve()
    assert solver.snes.getConvergedReason() > 0
    return solver


@pytest.mark.tier_b
@pytest.mark.parametrize("K", [5.0 / 3.0, 5000.0])
@pytest.mark.parametrize("prestress", [False, True])
def test_a_nearly_incompressible_column_converges_at_the_default_tolerance(K, prestress):
    """The column's displacement is volumetric, and at :math:`K/\\mu = 5000` nearly
    zero. At the default tolerance it must match the closed form to the
    tolerance, relative to itself, with or without a balanced prestress under
    the load. With the constraint row in strain units the row's residual was
    :math:`K` times too small to count, and the solve stopped 5% off (measured
    2026-12-11)."""
    q = 1.0e-3
    solver = _column(K, q, prestress=prestress)
    coords = np.asarray(solver.u.coords)
    u_y = np.asarray(solver.u.array).reshape(-1, 2)[:, 1]
    exact = -q * coords[:, 1] / (K + 4.0 * MU / 3.0)
    assert np.abs(u_y - exact).max() < solver.tolerance * np.abs(exact).max()


@pytest.mark.tier_b
def test_the_solvers_own_displacement_is_in_metres_with_reference_quantities():
    """Both forms make their displacement in metres in a model with reference
    quantities (the saddle point's own field would be a velocity, in m/s)."""
    uw.reset_default_model()
    try:
        uw.get_default_model().set_reference_quantities(
            domain_size=uw.quantity(1, "km"), rock_rigidity=uw.quantity(10, "GPa"),
            loading_time=uw.quantity(1, "kyr"))
        uw.use_nondimensional_scaling(True)
        mesh = uw.meshing.StructuredQuadBox(elementRes=(2, 2))
        for form in (uw.systems.Elasticity, uw.systems.Elasticity_Mixed):
            solver = form(mesh)
            assert str(solver.u.units) in ("meter", "m")
    finally:
        uw.reset_default_model()
        uw.use_nondimensional_scaling(False)


@pytest.mark.tier_b
@pytest.mark.parametrize("form", ["Elasticity", "Elasticity_Mixed"])
def test_before_a_law_the_stress_says_what_is_missing(form):
    """The pressure and the stress are the law's. Read before a law is given,
    they raise an AttributeError that says to give one (hasattr stays False);
    it was a bare 'NoneType' has no attribute (2026-12-18)."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.5)
    solver = getattr(uw.systems, form)(mesh)
    for what in ("pressure", "stress_deviator", "stress"):
        with pytest.raises(AttributeError, match="constitutive_model"):
            getattr(solver, what)
        assert not hasattr(solver, what)
    solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
    for what in ("pressure", "stress_deviator", "stress"):
        assert getattr(solver, what) is not None


@pytest.mark.tier_b
def test_a_mixed_solve_at_rest_converges_at_once():
    """No load and zero boundary data: the residual is exactly zero, and the
    saddle point converges before any iteration, with the displacement and
    the pressure zero. It ended DIVERGED_LINE_SEARCH, the answer right, before
    the zero-residual fix (#1416)."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.5)
    solver = uw.systems.Elasticity_Mixed(mesh)
    solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
    solver.add_essential_bc([0.0, 0.0], "Bottom")
    solver.solve()
    assert solver.snes.getConvergedReason() > 0
    assert solver.snes.getIterationNumber() == 0
    for var in (solver.u, solver.p):
        assert uw.mpi.comm.allreduce(float(np.abs(np.asarray(var.array)).max(initial=0.0)),
                                     op=uw.MPI.MAX) == 0.0


def _pulled_block(form, load, rotated=False, tolerance=None):
    """A unit block, its base fixed, pulled up by ``load`` on its top; with
    ``rotated``, its left side slips freely on the rotated route."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.1)
    solver = getattr(uw.systems, form)(mesh)
    solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
    solver.constitutive_model.Parameters.shear_modulus = MU
    solver.constitutive_model.Parameters.bulk_modulus = 5.0 / 3.0
    if tolerance is not None:
        solver.tolerance = tolerance
    solver.add_essential_bc([0.0, 0.0], "Bottom")
    if rotated:
        solver.add_rotated_freeslip_bc(0.0, "Left")
    solver.add_natural_bc([0.0, -load], "Top")
    return solver


@pytest.mark.tier_b
@pytest.mark.parametrize("rotated", [False, True], ids=["plain", "rotated"])
@pytest.mark.parametrize("form", ["Elasticity", "Elasticity_Mixed"])
def test_a_small_load_has_the_unit_loads_answer_scaled(form, rotated):
    """A linear problem's answer scales with its load, however small the load is in
    model units. With the shared solvers' absolute tolerances (1e-6 of the
    tolerance on the linear solve, 1e-11 on the rotated Newton loop) it did not: at
    a load of 1e-7 the displacement was 1e-6 to 1e-5 off, at 1e-12 16% to all of
    it, reported converged except in the mixed form's last case (2026-12-23)."""
    unit = None
    for load in (1.0, 1.0e-7, 1.0e-12):
        solver = _pulled_block(form, load, rotated)
        solver.solve()
        assert solver.snes.getConvergedReason() > 0
        u = np.array(solver.u.data) / load
        unit = u if unit is None else unit
        size, error = (uw.mpi.comm.allreduce(float(np.abs(a).max(initial=0.0)), op=uw.MPI.MAX)
                       for a in (unit, u - unit))
        assert error < 1.0e-9 * size, (load, error / size)


@pytest.mark.tier_b
@pytest.mark.parametrize("form", ["Elasticity", "Elasticity_Mixed"])
def test_the_solves_targets_are_relative_unless_the_user_sets_one(form):
    """The solvers put no absolute tolerance and no step-norm test on a solve, at
    their default tolerance or one that is set. A user's own values are the ones
    the solve uses: the SNES's whenever they are set, the linear solve's until
    ``tolerance`` is set again, which derives the linear tolerances anew."""
    solver = _pulled_block(form, 1.0)
    for tolerance in (None, 1.0e-8):
        if tolerance is not None:
            solver.tolerance = tolerance
        solver.solve()
        _rtol, atol, stol, _max_it = solver.snes.getTolerances()
        assert (atol, stol) == (0.0, 0.0)
        assert solver.snes.getKSP().getTolerances()[1] == 0.0
    own = {"snes_atol": 1.0e-13, "snes_stol": 1.0e-9, "ksp_atol": 1.0e-15}
    for key, value in own.items():
        solver.petsc_options[key] = value
    for tolerance, linear in ((None, own["ksp_atol"]), (1.0e-7, 0.0)):
        if tolerance is not None:
            solver.tolerance = tolerance
        for _again in range(2):
            solver.solve()
            _rtol, atol, stol, _max_it = solver.snes.getTolerances()
            assert (atol, stol) == (own["snes_atol"], own["snes_stol"])
            assert solver.snes.getKSP().getTolerances()[1] == linear


@pytest.mark.tier_b
@pytest.mark.parametrize("rotated", [False, True], ids=["plain", "rotated"])
@pytest.mark.parametrize("form", ["Elasticity", "Elasticity_Mixed"])
def test_a_spring_loaded_solve_repeated_at_its_answer_converges(form, rotated):
    """A stiff spring pushes the top of a block down. The solve measures its
    increment (the spring's term at rest is the penalty, not the load), so one
    repeated at its own answer has only round-off to reduce. It converges, and the
    displacement stays."""
    solver = _pulled_block(form, 0.0, rotated)
    depth, stiffness = 1.0e-2, 1.0e3 * MU
    # minus the traction; the block's own (zero) load on the top stays beside it
    solver.add_natural_bc(stiffness * (solver.u.sym[1] + depth) * sympy.Matrix([[0, 1]]), "Top")
    for _first in range(2):              # the first is held to the penalty's scale, 1e3 loose
        solver.solve()
    first = np.array(solver.u.data)
    for _again in range(3):
        solver.solve()
        assert solver.snes.getConvergedReason() > 0
    assert solver._resolved_reference_rule() == "increment"
    moved = uw.mpi.comm.allreduce(float(np.abs(np.asarray(solver.u.data) - first).max(initial=0.0)),
                                  op=uw.MPI.MAX)
    assert moved < 1.0e-6 * depth
