r"""Static linear elasticity in displacement form, ``uw.systems.Elasticity``.

Every test asserts against a closed form:

- **Patch tests.** An affine displacement has a constant stress and no body
  force. The finite element space contains it, so the solve reproduces it to
  solver precision. With Dirichlet data everywhere this tests the space and the
  solve only (any symmetric positive stiffness reproduces the field); with
  tractions on part of the boundary, in 2-D and 3-D, it tests the stress the
  law and the solver build, its volumetric part included.
- **The traction sign.** ``add_natural_bc`` takes the boundary term of the
  residual, which is minus the traction: :math:`-\boldsymbol\sigma\cdot\hat{\mathbf n}`.
  A pressure :math:`p` on a boundary is :math:`p\,\hat{\mathbf n}`.
- **Lamé's thick-walled cylinder** in plane strain, under internal pressure, on a
  quarter annulus. The boundary is a polygon, so the error falls at about second
  order at P2 as well as P1 (degree-1 geometry); between these two gmsh meshes,
  whose sizes do not halve exactly, the measured orders are 1.66 (P1) and 2.09
  (P2).
- **A manufactured solution** on a box: convergence order 2 at P1 and 3 at P2.
- **An initial stress** with traction-free faces relaxes to the uniform strain
  :math:`-\mathsf C^{-1}\boldsymbol\sigma_0`, which the space contains exactly. One
  in equilibrium with its loads (balanced by its face tractions, or lithostatic
  under gravity) leaves the body at rest, and the solve converges at the
  solver's default tolerance.

Baselines measured 2026-12-10 with a hand-written elastic flux on the generic
vector solver, before the solver class existed (gmsh meshes; serial). The class
reproduces them to 0.02%; the bounds allow 5% for another platform's gmsh.
Lamé, re-measured 2026-12-26 on SegmentofAnnulus(angleExtent=90), the quarter
annulus (the earlier QuarterAnnulus region was skewed, #1442): P1 4.461e-3
(h = 0.1) and 1.069e-3 (h = 0.05); P2 1.111e-3 and 2.782e-4.
Manufactured P1 9.673e-3 (n = 8) and 2.527e-3 (n = 16); P2 2.711e-4 and 3.553e-5.
"""

import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = pytest.mark.level_2

MU, LAM = 1.0, 1.0                    # nu = 1/4
K = LAM + 2.0 * MU / 3.0
TIGHT = 1.0e-9                        # a solve that should be exact, relative


def _solver(mesh, degree):
    solver = uw.systems.Elasticity(mesh, degree=degree)
    solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
    solver.constitutive_model.Parameters.shear_modulus = MU
    solver.constitutive_model.Parameters.bulk_modulus = K
    solver.tolerance = 1.0e-10
    return solver


def _stress(u_exact, X):
    """Plane-strain or 3-D stress of a displacement written in the coordinates."""
    dim = len(X)
    grad = sympy.Matrix(u_exact).reshape(1, dim).jacobian(sympy.Matrix(X))
    eps = (grad + grad.T) / 2
    return LAM * eps.trace() * sympy.eye(dim) + 2 * MU * eps


def _rel_l2(mesh, u, exact):
    err = u.sym - exact
    num = uw.maths.Integral(mesh, err.dot(err)).evaluate()
    den = uw.maths.Integral(mesh, exact.dot(exact)).evaluate()
    return float(np.sqrt(num / den))


def _max_rel(u, exact_fn):
    coords = np.asarray(u.coords)
    got = np.asarray(u.array).reshape(coords.shape[0], -1)
    want = exact_fn(coords)
    return float(np.abs(got - want).max() / np.abs(want).max())


# ----------------------------------------------------------------------------
# patch tests
# ----------------------------------------------------------------------------

AFFINE_2D = np.array([[0.3, -0.2], [0.1, 0.4]])
AFFINE_3D = np.array([[0.3, -0.2, 0.05], [0.1, 0.4, -0.15], [0.2, 0.0, -0.1]])


@pytest.mark.tier_b
@pytest.mark.parametrize("dim,degree", [(2, 1), (2, 2), (3, 1)])
def test_affine_displacement_with_dirichlet_data_is_exact(dim, degree):
    """Dirichlet data from an affine field everywhere: the solve is that field."""
    A = AFFINE_2D if dim == 2 else AFFINE_3D
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0,) * dim, maxCoords=(1.0,) * dim,
                                             cellSize=0.25 if dim == 2 else 0.5)
    exact = sympy.Matrix(A) * sympy.Matrix(mesh.X).T
    solver = _solver(mesh, degree)
    names = ("Bottom", "Top", "Left", "Right") + (("Front", "Back") if dim == 3 else ())
    for name in names:
        solver.add_essential_bc(exact.T, name)
    solver.solve()
    assert _max_rel(solver.u, lambda c: c @ A.T) < TIGHT


@pytest.mark.tier_b
@pytest.mark.parametrize("degree", [1, 2])
def test_affine_displacement_with_tractions_is_exact(degree):
    """Dirichlet data on two faces and the traction of the same affine field on
    the other two, given as ``-sigma . n``: the solve is that field. A traction
    with the wrong sign moves it by the size of the field itself."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    exact = sympy.Matrix(AFFINE_2D) * sympy.Matrix(mesh.X).T
    sigma = _stress(exact, list(mesh.X))
    solver = _solver(mesh, degree)
    solver.add_essential_bc(exact.T, "Left")
    solver.add_essential_bc(exact.T, "Bottom")
    solver.add_natural_bc(-(sigma * sympy.Matrix([1, 0])).T, "Right")
    solver.add_natural_bc(-(sigma * sympy.Matrix([0, 1])).T, "Top")
    solver.solve()
    assert _max_rel(solver.u, lambda c: c @ AFFINE_2D.T) < TIGHT


@pytest.mark.tier_b
def test_affine_displacement_with_tractions_is_exact_in_3d():
    """The 3-D traction patch: Dirichlet data on the three faces through the
    origin (Left, Front, Bottom), minus the traction on the other three (Right
    +x, Back +y, Top +z). Exact to solver precision, so the 3-D volumetric stress
    and the closure are the ones the field implies."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0, 0.0),
                                             maxCoords=(1.0, 1.0, 1.0), cellSize=0.5)
    exact = sympy.Matrix(AFFINE_3D) * sympy.Matrix(mesh.X).T
    sigma = _stress(exact, list(mesh.X))
    solver = _solver(mesh, 1)
    for name in ("Left", "Front", "Bottom"):
        solver.add_essential_bc(exact.T, name)
    for name, n in (("Right", [1, 0, 0]), ("Back", [0, 1, 0]), ("Top", [0, 0, 1])):
        solver.add_natural_bc(-(sigma * sympy.Matrix(n)).T, name)
    solver.solve()
    assert _max_rel(solver.u, lambda c: c @ AFFINE_3D.T) < TIGHT


# ----------------------------------------------------------------------------
# Lamé's cylinder
# ----------------------------------------------------------------------------

A_IN, B_OUT, P_IN = 0.5, 1.0, 1.0
# second order expected, against the meshes' own size ratio: cell sizes asked to
# halve give 154 and 590 cells on a macOS laptop (158 coarse cells on a Linux
# server). Measured 2.13 at P1 and 2.06 at P2 on SegmentofAnnulus(angleExtent=90)
# (2026-12-26).
LAME_ORDER = 1.7


def _lame(h, degree):
    mesh = uw.meshing.SegmentofAnnulus(radiusOuter=B_OUT, radiusInner=A_IN, angleExtent=90.0,
                                       cellSize=h, qdegree=max(2, 2 * degree))
    x, y = mesh.X
    r = sympy.sqrt(x**2 + y**2)
    A = P_IN * A_IN**2 / (B_OUT**2 - A_IN**2)
    B = P_IN * A_IN**2 * B_OUT**2 / (B_OUT**2 - A_IN**2)
    u_r = A / (2 * (LAM + MU)) * r + B / (2 * MU) / r
    exact = sympy.Matrix([[u_r * x / r, u_r * y / r]])
    solver = _solver(mesh, degree)
    # the pressure in the bore, on a face whose outward normal is -r_hat:
    # p n = -p r_hat
    solver.add_natural_bc(-P_IN * sympy.Matrix([[x / r, y / r]]), "Lower")
    for name in ("Upper", "Left", "Right"):
        solver.add_essential_bc(exact, name)
    solver.solve()
    cells = uw.mpi.comm.allreduce(mesh.dm.getHeightStratum(0)[1]
                                  - mesh.dm.getHeightStratum(0)[0])
    return _rel_l2(mesh, solver.u, exact), cells


@pytest.mark.tier_b
@pytest.mark.parametrize("degree,coarse,fine", [(1, 4.461e-3, 1.069e-3),
                                                 (2, 1.111e-3, 2.782e-4)])
def test_lame_cylinder_matches_the_closed_form(degree, coarse, fine):
    """Errors within 5% of the measured baselines, and about second order
    (the polygonal boundary limits P2 to the same order as P1), measured
    against the two meshes' own size ratio: their cell sizes are asked to
    halve, and gmsh does not quite halve them."""
    (e_coarse, n_coarse), (e_fine, n_fine) = _lame(0.1, degree), _lame(0.05, degree)
    assert e_coarse < 1.05 * coarse
    assert e_fine < 1.05 * fine
    h_ratio = np.sqrt(n_fine / n_coarse)          # same area, so h ~ cells^(-1/2)
    assert np.log(e_coarse / e_fine) / np.log(h_ratio) > LAME_ORDER


# ----------------------------------------------------------------------------
# a manufactured solution
# ----------------------------------------------------------------------------


def _manufactured(n, degree):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=1.0 / n, qdegree=max(2, 2 * degree))
    x, y = mesh.X
    exact = sympy.Matrix([[sympy.sin(sympy.pi * x) * sympy.cos(sympy.pi * y),
                           x**2 * y + sympy.sin(2 * y)]])
    sigma = _stress(exact, [x, y])
    div_sigma = sympy.Matrix([[sympy.diff(sigma[0, 0], x) + sympy.diff(sigma[0, 1], y),
                               sympy.diff(sigma[1, 0], x) + sympy.diff(sigma[1, 1], y)]])
    solver = _solver(mesh, degree)
    solver.bodyforce = -div_sigma          # div sigma + f = 0
    for name in ("Top", "Bottom", "Left", "Right"):
        solver.add_essential_bc(exact, name)
    solver.solve()
    return _rel_l2(mesh, solver.u, exact)


@pytest.mark.tier_b
@pytest.mark.parametrize("degree,coarse,fine,order", [(1, 9.673e-3, 2.527e-3, 1.8),
                                                       (2, 2.711e-4, 3.553e-5, 2.8)])
def test_manufactured_solution_converges_at_the_element_order(degree, coarse, fine, order):
    """Order :math:`k + 1` in :math:`L^2` at P\\ :math:`k`, within 5% of the baselines."""
    e_coarse, e_fine = _manufactured(8, degree), _manufactured(16, degree)
    assert e_coarse < 1.05 * coarse
    assert e_fine < 1.05 * fine
    assert np.log2(e_coarse / e_fine) > order


# ----------------------------------------------------------------------------
# initial stress
# ----------------------------------------------------------------------------


@pytest.mark.tier_b
@pytest.mark.parametrize("degree", [1, 2])
def test_initial_stress_relaxes_to_the_closed_form_strain(degree):
    """A uniform prestress :math:`\\operatorname{diag}(s_x, s_y)` on rollers, with the
    other faces free, relaxes until the total stress vanishes. In plane strain
    :math:`\\operatorname{tr}\\boldsymbol\\varepsilon = -(s_x + s_y)/(2(\\lambda + \\mu))` and
    :math:`\\varepsilon_{ii} = -(s_i + \\lambda\\operatorname{tr}\\boldsymbol\\varepsilon)/(2\\mu)`,
    so :math:`\\mathbf u = (\\varepsilon_{xx}x, \\varepsilon_{yy}y)`, which the space contains.
    A prestress entering with the wrong sign doubles nothing: it reverses the field."""
    s_x, s_y = 0.3, -0.5
    tr = -(s_x + s_y) / (2 * (LAM + MU))
    e_xx = -(s_x + LAM * tr) / (2 * MU)
    e_yy = -(s_y + LAM * tr) / (2 * MU)
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    solver = _solver(mesh, degree)
    solver.initial_stress = sympy.Matrix([[s_x, 0], [0, s_y]])
    solver.add_essential_bc([0.0, None], "Left")
    solver.add_essential_bc([None, 0.0], "Bottom")
    solver.solve()
    assert _max_rel(solver.u, lambda c: np.column_stack([e_xx * c[:, 0], e_yy * c[:, 1]])) < TIGHT


def _converged_at_rest(solver, load_scale):
    """The solve converged, at the solver's default tolerance, and left the body at
    rest: the displacement is round-off against the one the load would cause."""
    assert solver.snes.getConvergedReason() > 0
    u = np.asarray(solver.u.array)
    assert np.abs(u).max() < 1.0e-10 * load_scale


@pytest.mark.tier_b
def test_an_initial_stress_balanced_by_its_tractions_converges_at_rest():
    r"""A uniform prestress whose faces carry its own traction is in equilibrium:
    :math:`F(0)` vanishes to round-off although each load is finite. The solve
    must converge to :math:`\mathbf u = 0`, not report divergence measured against
    a zero reference (it did, before the target was floored at the round-off of
    the loads taken separately)."""
    sigma0 = sympy.Matrix([[0.3, 0.2], [0.2, -0.5]])
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    solver = uw.systems.Elasticity(mesh, degree=2)
    solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
    solver.constitutive_model.Parameters.shear_modulus = MU
    solver.constitutive_model.Parameters.bulk_modulus = K
    solver.initial_stress = sigma0
    solver.add_essential_bc([0.0, 0.0], "Left")
    solver.add_essential_bc([0.0, 0.0], "Bottom")
    solver.add_natural_bc(-(sigma0 * sympy.Matrix([1, 0])).T, "Right")
    solver.add_natural_bc(-(sigma0 * sympy.Matrix([0, 1])).T, "Top")
    solver.solve()
    _converged_at_rest(solver, 0.5 / MU)


@pytest.mark.tier_b
def test_a_lithostatic_initial_stress_under_gravity_converges_at_rest():
    r""":math:`\boldsymbol\sigma_0 = -\rho g (H - y)\mathbf I` balances the body force
    :math:`-\rho g\hat{\mathbf y}` with a free top, rollers on the sides and a fixed
    base: the body stays at rest, and the solve converges at its default
    tolerance."""
    H, rho_g = 1.0, 2.0
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, H),
                                             cellSize=0.25)
    y = mesh.X[1]
    solver = uw.systems.Elasticity(mesh, degree=2)
    solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
    solver.constitutive_model.Parameters.shear_modulus = MU
    solver.constitutive_model.Parameters.bulk_modulus = K
    solver.initial_stress = -rho_g * (H - y) * sympy.eye(2)
    solver.bodyforce = [0.0, -rho_g]
    solver.add_essential_bc([0.0, 0.0], "Bottom")
    solver.add_essential_bc([0.0, None], "Left")
    solver.add_essential_bc([0.0, None], "Right")
    solver.solve()
    _converged_at_rest(solver, rho_g * H**2 / MU)


@pytest.mark.tier_b
@pytest.mark.parametrize("P", [1.0, 1.0e6])
def test_a_prestress_balanced_by_its_constraints_converges_at_rest(P):
    r"""A uniform confining stress :math:`-P\mathbf I` with rollers on every wall:
    the prestress acts only on the constrained normal rows, so :math:`F(0)` is
    round-off in every row the solve sees, and so are the other loads (there are
    none). Measured against the loads without the prestress, the solve ran to
    its iteration cap with :math:`\mathbf u` right (DIVERGED_MAX_IT at P = 1 and
    1e6, 2026-12-11)."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    solver = uw.systems.Elasticity(mesh, degree=2)
    solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
    solver.constitutive_model.Parameters.shear_modulus = MU
    solver.constitutive_model.Parameters.bulk_modulus = K
    solver.initial_stress = -P * sympy.eye(2)
    solver.add_essential_bc([0.0, None], "Left")
    solver.add_essential_bc([0.0, None], "Right")
    solver.add_essential_bc([None, 0.0], "Bottom")
    solver.add_essential_bc([None, 0.0], "Top")
    solver.solve()
    _converged_at_rest(solver, P / MU)


@pytest.mark.tier_b
def test_a_lithostatic_prestress_on_rotated_free_slip_converges_at_rest():
    r"""In SI magnitudes (a 10 km block, :math:`\rho g` = 2.7e4 Pa/m, 30 and 50 GPa),
    base fixed, free slip on the sides through ``add_rotated_freeslip_bc``. The
    rotated route took its own reference, without the round-off floor, and stopped
    with DIVERGED_LINE_SEARCH at :math:`|\mathbf u|` = 1.5e-14; strong rollers
    converged (2026-12-11)."""
    L, rho_g, mu, bulk = 1.0e4, 2.7e4, 3.0e10, 5.0e10
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(L, L),
                                             cellSize=L / 4)
    y = mesh.X[1]
    solver = uw.systems.Elasticity(mesh, degree=2)
    solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
    solver.constitutive_model.Parameters.shear_modulus = mu
    solver.constitutive_model.Parameters.bulk_modulus = bulk
    solver.initial_stress = -rho_g * (L - y) * sympy.eye(2)
    solver.bodyforce = [0.0, -rho_g]
    solver.add_essential_bc([0.0, 0.0], "Bottom")
    solver.add_rotated_freeslip_bc(0.0, "Left")
    solver.add_rotated_freeslip_bc(0.0, "Right")
    solver.solve()
    _converged_at_rest(solver, rho_g * L**2 / mu)


@pytest.mark.tier_b
def test_a_body_held_by_tractions_alone_is_refused():
    """With no displacement condition the rigid-body motions are undetermined:
    the solve reported convergence with an arbitrary displacement and a stress
    right only to 7e-4 (2026-12-11). It is refused."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.5)
    solver = _solver(mesh, 2)
    solver.add_natural_bc([0.0, 1.0], "Top")
    solver.add_natural_bc([0.0, -1.0], "Bottom")
    with pytest.raises(ValueError, match="rigid-body"):
        solver.solve()


@pytest.mark.tier_b
def test_a_fault_condition_is_refused():
    """``add_fault_bc``'s law is viscous (a slip rate, a viscosity per length):
    on a displacement it would read a slip as a slip rate. Faults come later."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.5)
    with pytest.raises(NotImplementedError, match="fault"):
        _solver(mesh, 2).add_fault_bc(0.0, "Fault")


@pytest.mark.tier_b
def test_the_default_tolerance_is_the_one_the_solve_uses():
    """1e-6 (the maintainer's ruling, 2026-12-11): at the solvers' shared 1e-4,
    run at the SNES default rtol of 1e-3, Lame's cylinder was 7.5e-4 from a tight
    solve, more than its P2 discretisation error."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.5)
    solver = uw.systems.Elasticity(mesh)
    assert solver.tolerance == 1.0e-6
    solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
    solver.add_essential_bc([0.0, 0.0], "Bottom")
    solver.bodyforce = [0.0, -1.0]
    solver.solve()
    assert solver.snes.getTolerances()[0] == solver.tolerance


@pytest.mark.tier_b
@pytest.mark.parametrize("eps", [1.0e-2, 1.0e-4, 1.0e-6])
def test_a_small_load_on_a_balanced_prestress_is_solved_to_the_tolerance(eps):
    r"""A rupture problem's load: a perturbation on a prestress in equilibrium. The
    lithostatic block of the test above, with a pressure :math:`\epsilon\rho g H` on
    its top. Solved at the default tolerance, the displacement must agree with a
    solve at 1e-12 to within the default tolerance, relative to itself. A
    reference taken from the separate loads (the larger of the prestress's and
    the body force's) lost the perturbation: 1.3e-3 relative at eps = 1e-2, all
    of it at eps = 1e-4 (measured 2026-12-10)."""
    H, rho_g = 1.0, 2.0
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, H),
                                             cellSize=0.25)
    y = mesh.X[1]

    def solve(tolerance):
        solver = uw.systems.Elasticity(mesh, degree=2)
        solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
        solver.constitutive_model.Parameters.shear_modulus = MU
        solver.constitutive_model.Parameters.bulk_modulus = K
        solver.initial_stress = -rho_g * (H - y) * sympy.eye(2)
        solver.bodyforce = [0.0, -rho_g]
        solver.add_essential_bc([0.0, 0.0], "Bottom")
        solver.add_essential_bc([0.0, None], "Left")
        solver.add_essential_bc([0.0, None], "Right")
        # a pressure on the top, outward normal +y: p n
        solver.add_natural_bc([0.0, eps * rho_g * H], "Top")
        if tolerance is not None:
            solver.tolerance = tolerance
        solver.solve()
        assert solver.snes.getConvergedReason() > 0
        return np.asarray(solver.u.array).copy(), solver.tolerance

    u_default, tolerance = solve(None)
    u_tight, _ = solve(1.0e-12)
    scale = np.abs(u_tight).max()
    assert scale > 0.1 * eps * rho_g * H**2 / MU
    assert np.abs(u_default - u_tight).max() < tolerance * scale
