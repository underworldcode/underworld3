r"""The gravity restoring traction: a displaced surface or density interface
on a fixed mesh, in small strain.

``add_gravity_restoring_bc(drho_g, boundary)`` adds the traction
:math:`\mathbf t = -\Delta\rho\,g\,(\mathbf u\cdot\hat{\mathbf n})\hat{\mathbf n}`: the
weight of the material displaced across the boundary (for a free surface,
:math:`\Delta\rho` is the density of the rock; at a density interface, the
contrast). With the lithostatic state in the initial stress it is what gives a
relaxed body isostatic support.

The oracles are closed forms. A column (rollers on its sides) on an inviscid
substrate, the restoring traction on its top and its base, under a pressure q:
uniaxial strain, :math:`u_y = u_b + \varepsilon y`, with

.. math::

    u_b = -\frac{q}{k_b + k_t + k_t k_b H/M}, \qquad \varepsilon = \frac{k_b u_b}{M},

:math:`M = K + 4\mu/3` elastic and :math:`M = K` fully relaxed. A Maxwell column
steps between them by a scalar recurrence. An annulus, its inner wall fixed and
its outer wall loaded and restored, checks the normal on a curved boundary
against Lamé's solution.
"""

import numpy as np
import pytest
import sympy

import underworld3 as uw
from test_1401_elasticity_static import _rel_l2

pytestmark = pytest.mark.level_2

MU, K, ETA = 1.0, 5.0 / 3.0, 1.0
K_TOP, K_BASE, Q = 0.5, 2.0, 1.0e-3

FORMS = {"displacement": uw.systems.Elasticity, "mixed": uw.systems.Elasticity_Mixed}


def _global_max(local):
    from mpi4py import MPI
    return uw.mpi.comm.allreduce(float(local), op=MPI.MAX)


def _column_closed_form(M, H=1.0):
    u_b = -Q / (K_BASE + K_TOP + K_TOP * K_BASE * H / M)
    return u_b, u_b + K_BASE * u_b / M * H


def _column(form, dim, law="LinearElastic"):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0,) * dim, maxCoords=(1.0,) * dim,
                                             cellSize=0.5)
    solver = FORMS[form](mesh)
    solver.constitutive_model = getattr(uw.constitutive_models.solid, law)
    model = solver.constitutive_model
    model.Parameters.shear_modulus = MU
    model.Parameters.bulk_modulus = K
    if law == "MaxwellViscoelastic":
        model.Parameters.shear_viscosity = ETA
    solver.tolerance = 1.0e-12
    sides = ("Left", "Right") + (("Front", "Back") if dim == 3 else ())
    for i, (a, b) in enumerate(zip(sides[::2], sides[1::2])):
        row = [None] * dim
        row[i] = 0.0
        solver.add_essential_bc(row, a)
        solver.add_essential_bc(row, b)
    load = [0.0] * dim
    load[-1] = Q
    solver.add_natural_bc(load, "Top")                 # a pressure q: q n
    solver.add_gravity_restoring_bc(K_TOP, "Top")
    solver.add_gravity_restoring_bc(K_BASE, "Bottom")
    return solver


def _base_and_top(solver, dim):
    """u_y = u_b + eps y with eps < 0: the base is the largest u_y any rank
    holds, the top the smallest."""
    u_y = np.asarray(solver.u.array).reshape(-1, dim)[:, -1]
    return _global_max(u_y.max(initial=-np.inf)), -_global_max(-u_y.min(initial=np.inf))


@pytest.mark.tier_b
@pytest.mark.parametrize("form,dim", [("displacement", 2), ("mixed", 2), ("displacement", 3),
                                      ("mixed", 3)])
def test_an_elastic_column_floats_at_its_closed_form(form, dim):
    """The column sinks into its substrate until the base's restoring traction
    carries the load less what the top's carries: no displacement condition
    holds it vertically."""
    solver = _column(form, dim)
    solver.solve()
    assert solver.snes.getConvergedReason() > 0
    u_b, u_t = _base_and_top(solver, dim)
    exact_b, exact_t = _column_closed_form(K + 4 * MU / 3)
    assert abs(u_b - exact_b) < 1.0e-9 * abs(exact_b)
    assert abs(u_t - exact_t) < 1.0e-9 * abs(exact_t)


@pytest.mark.tier_b
@pytest.mark.parametrize("form,dim", [("mixed", 2), ("mixed", 3)])
def test_a_maxwell_column_relaxes_to_isostatic_support(form, dim):
    """Each backward-Euler step against the scalar recurrence (the stresses
    balance the two restoring tractions and the load at every step), and the
    relaxed column, a fluid of bulk modulus K, at its closed form."""
    solver = _column(form, dim, law="MaxwellViscoelastic")
    solver.solve()
    v, dt = 0.0, 1.0
    x = dt * MU / ETA
    for _ in range(6):
        solver.solve(timestep=dt)
        a = K + (4 * MU / 3) / (1 + x)
        b = 2 * MU * v / (1 + x)
        eps = (-Q + b * (1 + K_TOP / K_BASE)) / (a * (1 + K_TOP / K_BASE) + K_TOP)
        sigma = a * eps - b
        u_b = sigma / K_BASE
        v = v + x / (1 + x) * (2 * eps / 3 - v)
        base, top = _base_and_top(solver, dim)
        assert abs(base - u_b) < 1.0e-9 * abs(u_b)
        assert abs(top - (u_b + eps)) < 1.0e-9 * abs(u_b + eps)
    for _ in range(30):
        solver.solve(timestep=5.0)
    base, top = _base_and_top(solver, dim)
    exact_b, exact_t = _column_closed_form(K)
    assert abs(base - exact_b) < 1.0e-6 * abs(exact_b)
    assert abs(top - exact_t) < 1.0e-6 * abs(exact_t)


# measured 2026-12-15, P2: 4.567e-3 at cellSize 0.1 and 1.154e-3 at 0.05, order
# 1.99 (the pressure alone gives 4.806e-3 and 1.212e-3: the error is the
# polygonal boundary's, not the restoring traction's)
ANNULUS_BOUND = 1.05 * 4.567e-3


@pytest.mark.tier_b
def test_the_restoring_traction_reads_the_normal_of_a_curved_wall():
    """A plane-strain annulus, its inner wall fixed, under a pressure q and the
    restoring traction k on its outer wall: Lamé's solution
    :math:`u_r = A(r - a^2/r)` with
    :math:`A[2(\\lambda+\\mu) + 2\\mu a^2/b^2 + k(b - a^2/b)] = -q`."""
    a, b, k, q = 0.5, 1.0, 3.0, 1.0e-3
    lam = K - 2 * MU / 3
    A = -q / (2 * (lam + MU) + 2 * MU * a**2 / b**2 + k * (b - a**2 / b))
    def solve(restored, h=0.1):
        mesh = uw.meshing.Annulus(radiusOuter=b, radiusInner=a, cellSize=h, qdegree=4)
        x, y = mesh.X
        r = sympy.sqrt(x**2 + y**2)
        exact = sympy.Matrix([[A * (r - a**2 / r) * x / r, A * (r - a**2 / r) * y / r]])
        solver = uw.systems.Elasticity(mesh, degree=2)
        solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
        solver.constitutive_model.Parameters.shear_modulus = MU
        solver.constitutive_model.Parameters.bulk_modulus = K
        solver.tolerance = 1.0e-12
        solver.add_essential_bc([0.0, 0.0], "Lower")
        solver.add_natural_bc(q * mesh.Gamma, "Upper")       # a pressure q: q n
        if restored:
            solver.add_gravity_restoring_bc(k, "Upper")
        solver.solve()
        assert solver.snes.getConvergedReason() > 0
        return _rel_l2(mesh, solver.u, exact)

    coarse, fine = solve(restored=True), solve(restored=True, h=0.05)
    assert coarse < ANNULUS_BOUND
    assert np.log2(coarse / fine) > 1.8              # second order: no error of its own
    assert solve(restored=False) > 0.1               # the traction carries a share of the load


@pytest.mark.tier_b
def test_what_the_restoring_traction_refuses():
    """Its coefficient is a weight per volume (Pa/m): another dimension is
    refused, and so is a plain number where the displacement has units."""
    uw.reset_default_model()
    try:
        uw.get_default_model().set_reference_quantities(
            domain_size=uw.quantity(1, "km"), rock_rigidity=uw.quantity(10, "GPa"),
            loading_time=uw.quantity(1, "kyr"))
        uw.use_nondimensional_scaling(True)
        mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                                 cellSize=0.5)
        solver = uw.systems.Elasticity(mesh)
        solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
        solver.add_gravity_restoring_bc(uw.quantity(3300 * 9.8, "Pa/m"), "Top")
        with pytest.raises(ValueError, match="dimension"):
            solver.add_gravity_restoring_bc(uw.quantity(1.0, "Pa"), "Top")
        with pytest.raises(ValueError, match="ambiguous|units"):
            solver.add_gravity_restoring_bc(3.0e4, "Top")
    finally:
        uw.reset_default_model()
        uw.use_nondimensional_scaling(False)
