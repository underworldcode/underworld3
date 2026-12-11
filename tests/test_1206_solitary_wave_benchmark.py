"""Simpson & Spiegelman (2011) solitary porosity-wave benchmark.

Two implementations of the same benchmark live in this module, and the second
is checked against the first.  The dimensionless two-field magma-migration
system, scaled by the compaction length and written in a frame moving with the
wave (Simpson & Spiegelman, *J. Sci. Comput.* **49**, 268-290, 2011,
doi:10.1007/s10915-011-9461-y)::

    D phi/Dt = phi**m P                     (porosity evolution)
    [-div(phi**n grad) + phi**m] P = -div(phi**n e_d)   (compaction pressure)

with ``Dphi/Dt = dphi/dt + v.grad(phi)`` the material derivative in a frame of
constant velocity ``v`` and ``e_d`` the unit vector along gravity.  A frame
moving with the wave sets ``v = -c e_d``, so the wave is stationary and a long
run fits in a bounded box; ``v = 0`` is the lab frame, where the wave
translates at ``c``.

**Part 1** solves that system directly: one ``uw.systems.SNES_MixedField``
holding ``(P, phi)`` at degree 2, with the paper's Crank-Nicolson time rule and
SUPG stabilisation of the advected porosity.  Solving the two fields together
rather than in a Picard split is what makes the time step second order: the
source ``phi**m P`` is evaluated at ``n+1`` inside the same Newton solve.

**Part 2** runs the same physics through the shipped
``uw.systems.TwoPhaseStokesDarcy`` and ``uw.systems.AdvDiffusion``, whose
compaction rows are

    div(2 eta [eps(u_s) - (1/3) div(u_s) I]) - grad(p_c + p_f) + f = 0   (momentum)
    div(u_s) + xi_inv p_c = 0                                            (mass)
    -div[kappa (grad(p_f) - s)] + darcy_source = -xi_inv p_c             (Darcy)

Taking the divergence of the momentum row and using ``div(u_s) = -xi_inv p_c``
gives ``laplacian[(1 + (4/3) eta/xi) p_c + p_f] = 0``, so on a decaying solution
``p_c = -p_f / (1 + (4/3) eta/xi)`` and the correspondence is

============================  ==================================================
S&S                           three-field solver
============================  ==================================================
``P`` (compaction pressure)   ``p_f``, to O((eta/xi)^2)
``-xi P``                     ``p_c``, with ``xi`` the effective ``xi + (4/3) eta``
``phi**m`` (``xi_inv``)       the ``xi_inv`` argument
``phi**n`` (mobility)         ``fluid_model.Parameters.permeability``
``-div(phi**n e_d)``          ``darcy_source = n phi**(n-1) d(phi)/dy``
free flux ``grad(P).n = 0``   the natural Darcy row
``P = 0`` on the top          Dirichlet ``p_f = 0`` on ``Top``
``v`` (frame velocity)        the ``AdvDiffusion`` advection velocity
============================  ==================================================

Three of those entries are approximations rather than identities, and the tests
measure each one: ``p_f = P`` only up to the harmonic part of
``(1 + (4/3) eta/xi) p_c + p_f``; S&S's ``phi**m P`` source is ``div(u_s)`` for
``m = 0``, *not* ASPECT's ``(1 - phi) div(u_s)``; and the reduced model advects
porosity with the frame velocity, not with ``u_s``.  The last two are the
``tier_c`` tests near the end: they pin the size of the gap, so a later
"simplification" cannot quietly adopt one of the wrong forms.

Nothing in Part 2 is new physics -- the correspondence is textbook McKenzie
(1984) compaction theory.  The tests pin each step of it.

The benchmarks, in both parts: the closed-form 1-D solution for ``n = 3, m = 0``
(Eq. 8) is an implicit radius-porosity relation, and its inversion is itself
checked against the third-order ODE it solves (Eq. 6); a stationary wave keeps
its shape and its amplitude ``A = (c - 1)/2``; in the lab frame the peak
translates at ``c``; the time step is second order; and the 2-D ``n = 3, m = 0,
c = 5`` case reproduces the tabulated peak porosity 2.33407 (Table 4).

Boundary conditions follow the paper: ``(phi, P) = (1, 0)`` on the top edge and
free flux (``grad(P).n = 0``) on the other three sides.  Discretisation: the
mesh is 2 cells wide and 64 compaction lengths long, with direct LU at the small
2-field and 3-field sizes, so every comparison is deterministic.

Equation numbers follow the journal version.  The arXiv source (arXiv:1009.0297)
numbers the same relations one lower, so its Eq. (7) is the implicit
radius-porosity relation and its Eq. (10) the radial form used for the 2-D
profile.

Run: python -m pytest tests/test_1206_solitary_wave_benchmark.py -v
"""

import numpy as np
import pytest
import sympy
from scipy.integrate import solve_bvp, solve_ivp
from scipy.optimize import brentq

import underworld3 as uw


pytestmark = pytest.mark.level_3

#: Wave speed of the benchmark: the 1-D peak amplitude is ``(c - 1)/2 = 2``.
SPEED = 5.0

#: Shear viscosity of the matrix.  Any value below 3/4 leaves a positive bulk
#: viscosity once the (4/3) eta shear contribution is absorbed.
SHEAR_VISCOSITY = 0.25

#: Bulk viscosity chosen so that ``xi + (4/3) eta = 1``, the S&S value for m=0.
BULK_VISCOSITY = 1.0 - (4.0 / 3.0) * SHEAR_VISCOSITY

#: ``p_c / p_f`` predicted by the divergence-of-momentum identity.
PRESSURE_RATIO = -1.0 / (1.0 + (4.0 / 3.0) * SHEAR_VISCOSITY / BULK_VISCOSITY)

#: Domain: 64 compaction lengths, as in S&S, so both tails are below 1e-7.
LENGTH = 64.0

#: Peak porosity tabulated for the 2-D runs in Simpson & Spiegelman Table 4
#: (n, m, c) -> amplitude.
TABLE4_AMPLITUDES = {
    (3, 0, 5.0): 2.33407,
    (3, 0, 10.0): 5.18711,
}


# ---------------------------------------------------------------------------
# Closed-form one-dimensional profile (paper Eq. 8)
# ---------------------------------------------------------------------------


def _closed_form_radius(phi, amplitude):
    """Radius ``r`` at which the 1-D solitary wave has porosity ``phi``.

    Paper Eq. 8, written in ``u = sqrt(A - phi)`` so the square-root branch
    point at the peak (``phi -> A``) is resolved analytically::

        r = sqrt(A + 1/2) * | -2u + log((s - u)/(s + u))/s |,   s = sqrt(A - 1)
    """
    u = np.sqrt(np.maximum(amplitude - np.asarray(phi, dtype=float), 0.0))
    s = np.sqrt(amplitude - 1.0)
    with np.errstate(divide="ignore"):
        bracket = -2.0 * u + (1.0 / s) * np.log((s - u) / (s + u))
    return np.sqrt(amplitude + 0.5) * np.abs(bracket)


def _porosity_at_radius(radius, amplitude):
    """Invert Eq. 8: porosity at radius ``radius``, by root finding in ``u``.

    ``r(u)`` is smooth and strictly decreasing on ``u in [0, sqrt(A-1))``, so
    Brent's method converges to machine precision.  At ``u -> sqrt(A-1)``
    (``phi -> 1``) the bracket diverges, which is the exponential tail.
    """
    s = np.sqrt(amplitude - 1.0)

    def residual(u):
        with np.errstate(divide="ignore"):
            bracket = -2.0 * u + (1.0 / s) * np.log((s - u) / (s + u))
        return np.sqrt(amplitude + 0.5) * abs(bracket) - radius

    u = brentq(residual, 0.0, s * (1.0 - 1.0e-14), xtol=1.0e-15, rtol=4.0 * np.finfo(float).eps)
    return amplitude - u**2


def _one_dimensional_profile(coordinates, centre, speed):
    """Porosity of the ``n = 3, m = 0`` solitary wave, peak at ``centre``."""
    amplitude = 0.5 * (speed - 1.0)
    radius = np.abs(np.asarray(coordinates, dtype=float) - centre)
    return np.array([_porosity_at_radius(float(r), amplitude) for r in radius])


def _radial_profile(speed, dimension=2, n=3, outer=48.0, inner=1.0e-3):
    """Radial solitary wave from paper Eq. 11, as a ``solve_bvp`` solution.

    The third-order ODE is carried as three first-order equations in
    ``(phi, phi', I)`` with ``I(r) = int_r^inf phi**n ((1/s) phi')' ds``::

        phi'  = w
        w'    = [(phi - 1) - (phi**n - 1)/c + (d - 1) I] / phi**n
        I'    = -phi**n (w' r - w) / r**2

    with ``w(0) = 0``, ``phi(inf) = 1`` and ``I(inf) = 0``.  The peak value
    ``phi(0)`` is an output, which is why this doubles as the Table 4 check.
    """

    def ode(radius, state):
        phi, gradient, integral = state
        curvature = (
            (phi - 1.0) - (phi**n - 1.0) / speed + (dimension - 1) * integral
        ) / phi**n
        return np.vstack(
            (gradient, curvature, -phi**n * (curvature * radius - gradient) / radius**2)
        )

    def boundary(left, right):
        return np.array([left[1], right[0] - 1.0, right[2]])

    radius = np.concatenate(
        ([inner], np.geomspace(2.0 * inner, 20.0, 400), np.linspace(21.0, outer, 200))
    )
    guess = 1.0 + 1.5 * np.exp(-((radius / 5.0) ** 2))
    state = np.vstack((guess, np.gradient(guess, radius), np.zeros_like(radius)))
    solution = solve_bvp(ode, boundary, radius, state, tol=1.0e-8, max_nodes=20000)
    assert solution.success, solution.message
    return solution


# ---------------------------------------------------------------------------
# The two-field reference model on SNES_MixedField
# ---------------------------------------------------------------------------


def _build_reference_model(
    c=5.0, length=64.0, drift=0.0, cells_y=256, cells_x=2, dt=0.25
):
    """Mesh, variables and the single SNES system for ``(P, phi)``.

    ``drift`` is the wave speed relative to the frame: the frame velocity is
    ``v = -c + drift``, so ``drift = 0`` leaves the wave stationary (the
    paper's setup) and ``drift = c`` is the lab frame (``v = 0``).
    """
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(cells_x, cells_y),
        minCoords=(0.0, 0.0),
        maxCoords=(cells_x * length / cells_y, length),
        qdegree=4,
    )
    x, y = mesh.X
    variable = uw.discretisation.MeshVariable
    P = variable("P", mesh, 1, degree=2, continuous=True)
    phi = variable("phi", mesh, 1, degree=2, continuous=True)
    phi_old = variable("phi_old", mesh, 1, degree=2, continuous=True)
    P_old = variable("P_old", mesh, 1, degree=2, continuous=True)

    n, m, theta = 3, 0, 0.5
    velocity = -c + drift
    P_sym = P.sym[0]
    phi_sym = phi.sym[0]

    # Pressure row: -div(phi^n grad P) + phi^m P = -div(phi^n e_d) with
    # e_d = +y, so the right-hand side is +d(phi^n)/dy and free flux
    # (grad(P).n = 0) is the natural boundary condition.
    pressure_source = phi_sym**m * P_sym + n * phi_sym ** (n - 1) * sympy.diff(phi_sym, y)
    pressure_flux = phi_sym**n * sympy.Matrix(
        [[sympy.diff(P_sym, x), sympy.diff(P_sym, y)]]
    )

    # Porosity row: Crank-Nicolson in time, SUPG in space.  The old time
    # levels are separate variables so the residual keeps one expression for
    # the whole run (their *values* change, their symbols do not).
    transport = (phi_sym - phi_old.sym[0]) / dt
    transport += theta * velocity * sympy.diff(phi_sym, y)
    transport += (1.0 - theta) * velocity * sympy.diff(phi_old.sym[0], y)
    transport -= theta * phi_sym**m * P_sym
    transport -= (1.0 - theta) * phi_old.sym[0] ** m * P_old.sym[0]
    h = float(length) / cells_y
    tau = 1.0 / np.sqrt((2.0 / dt) ** 2 + (2.0 * abs(velocity) / h) ** 2)
    transport_flux = sympy.Matrix([[0.0, tau * transport * velocity]])

    solver = uw.systems.SNES_MixedField(
        mesh,
        [P, phi],
        [(pressure_source, pressure_flux), (transport, transport_flux)],
        field_names=["P", "phi"],
    )
    solver.add_dirichlet_bc(sympy.Matrix([0.0]), "Top", field_id=0)
    solver.add_dirichlet_bc(sympy.Matrix([1.0]), "Top", field_id=1)
    solver.tolerance = 1.0e-11
    solver.petsc_options["snes_max_it"] = 30
    solver.petsc_options["snes_rtol"] = 1.0e-11
    solver.petsc_options["snes_atol"] = 1.0e-13
    solver.petsc_options["ksp_type"] = "preonly"
    solver.petsc_options["pc_type"] = "lu"

    # A stand-alone elliptic solve supplies the *initial* compaction pressure.
    # The coupled residual above is a time step, so using it to initialise
    # would take a step from P_old = 0 and start the run off the solution.
    P_init = variable("P_init", mesh, 1, degree=2, continuous=True)
    P_init_sym = P_init.sym[0]
    elliptic = uw.systems.SNES_MixedField(
        mesh,
        [P_init],
        [
            (
                phi_sym**m * P_init_sym + n * phi_sym ** (n - 1) * sympy.diff(phi_sym, y),
                phi_sym**n
                * sympy.Matrix([[sympy.diff(P_init_sym, x), sympy.diff(P_init_sym, y)]]),
            )
        ],
        field_names=["P_init"],
    )
    elliptic.add_dirichlet_bc(sympy.Matrix([0.0]), "Top", field_id=0)
    elliptic.tolerance = 1.0e-12
    elliptic.petsc_options["snes_max_it"] = 20
    elliptic.petsc_options["ksp_type"] = "preonly"
    elliptic.petsc_options["pc_type"] = "lu"

    return {
        "mesh": mesh,
        "solver": solver,
        "elliptic": elliptic,
        "P": P,
        "P_init": P_init,
        "phi": phi,
        "phi_old": phi_old,
        "P_old": P_old,
        "c": c,
        "drift": drift,
        "dt": dt,
        "time": 0.0,
    }


def _copy(destination, source):
    """Copy one mesh variable's values onto another on the same mesh."""
    with uw.synchronised_array_update():
        destination.array[:] = source.array[:]


def _initialise_reference(model, centre, values=None):
    """Set the porosity profile and the matching initial pressure."""
    phi = model["phi"]
    if values is None:
        values = _one_dimensional_profile(phi.coords[:, 1], centre, model["c"])
    with uw.synchronised_array_update():
        model["phi"].array[:, 0, 0] = values
        model["phi_old"].array[:, 0, 0] = values
        for name in ("P", "P_old", "P_init"):
            model[name].array[:, 0, 0] = 0.0
    model["elliptic"].solve(zero_init_guess=True)
    _copy(model["P"], model["P_init"])
    _copy(model["P_old"], model["P"])
    model["centre"] = float(centre)
    return model


def _advance_reference(model, nsteps):
    """Take ``nsteps`` coupled Crank-Nicolson steps; returns the last Newton count."""
    iterations = 0
    for _ in range(nsteps):
        model["solver"].solve(zero_init_guess=False)
        assert int(model["solver"].snes.getConvergedReason()) > 0
        iterations = int(model["solver"].snes.getIterationNumber())
        _copy(model["P_old"], model["P"])
        _copy(model["phi_old"], model["phi"])
        model["time"] += model["dt"]
    return iterations


def _column(model, field="phi"):
    """The profile on the ``x = min`` column, as ``(y, values)`` ordered by y."""
    coordinates = model[field].coords
    selected = np.abs(coordinates[:, 0] - coordinates[:, 0].min()) < 1.0e-9
    y = coordinates[selected, 1]
    values = model[field].array[selected, 0, 0]
    order = np.argsort(y)
    return y[order], values[order]


def _peak(model):
    """Parabola-refined peak position and porosity from the ``x = min`` column."""
    y, values = _column(model)
    index = int(np.argmax(values))
    if 0 < index < len(y) - 1:
        denominator = values[index - 1] - 2.0 * values[index] + values[index + 1]
        shift = 0.5 * (values[index - 1] - values[index + 1]) / denominator
        position = y[index] + shift * 0.5 * (y[index + 1] - y[index - 1])
    else:
        position = y[index]
    return position, float(values[index])


def _relative_l2(model, y_peak):
    """Discrete L2 error of the porosity against the analytic profile."""
    values = model["phi"].array[:, 0, 0]
    exact = _one_dimensional_profile(model["phi"].coords[:, 1], y_peak, model["c"])
    return float(np.sqrt(np.sum((values - exact) ** 2) / np.sum(exact**2)))


# ---------------------------------------------------------------------------
# Part 1 tests
# ---------------------------------------------------------------------------


@pytest.mark.tier_a
def test_closed_form_inversion_matches_the_solitary_wave_ode():
    """Eq. 8, inverted, must solve the third-order ODE it came from (Eq. 6).

    Two independent checks of the inversion that builds every initial
    condition below: symbolically, that the porosity-radius relation
    satisfies ``-c(phi-1) + (phi^3-1) + c phi^3 phi'' = 0``; numerically,
    that it agrees with a direct integration of that ODE from the peak.
    """
    speed = 5.0
    amplitude = 0.5 * (speed - 1.0)
    assert amplitude == 2.0

    # --- symbolic: Eq. 8 satisfies Eq. 6 --------------------------------
    phi = sympy.symbols("phi", positive=True)
    A = sympy.Integer(2)
    s = sympy.sqrt(A - phi)
    bracket = -2 * s + (1 / sympy.sqrt(A - 1)) * sympy.log(
        (sympy.sqrt(A - 1) - s) / (sympy.sqrt(A - 1) + s)
    )
    radius = sympy.sqrt((A + sympy.Rational(1, 2)) * bracket**2)
    d1 = sympy.diff(radius, phi)
    d2 = sympy.diff(radius, phi, 2)
    curvature = -d2 / d1**3  # phi'' = -r''/r'^3
    residual = -speed * (phi - 1) + (phi**3 - 1) + speed * phi**3 * curvature
    for value in (sympy.Rational(6, 5), sympy.Rational(3, 2), sympy.Rational(19, 10)):
        assert abs(float(sympy.N(residual.subs(phi, value)))) < 1.0e-12

    # --- the relation is monotone, with r(A) = 0 -------------------------
    radii = _closed_form_radius(np.linspace(1.0 + 1e-6, amplitude - 1e-9, 200), amplitude)
    assert np.all(np.diff(radii) < 0.0)
    assert _closed_form_radius(amplitude, amplitude) == pytest.approx(0.0, abs=1.0e-12)

    # --- round trip: phi -> r -> phi -------------------------------------
    for value in (1.0001, 1.05, 1.2, 1.5, 1.8, 1.95, 1.999):
        back = _porosity_at_radius(float(_closed_form_radius(value, amplitude)), amplitude)
        assert back == pytest.approx(value, rel=0.0, abs=1.0e-11)

    # --- independent integration of phi'' = [(phi-1) - (phi^3-1)/c]/phi^3
    def ode(_radius, state):
        porosity, gradient = state
        return [gradient, ((porosity - 1.0) - (porosity**3 - 1.0) / speed) / porosity**3]

    solution = solve_ivp(
        ode,
        (0.0, 25.0),
        [amplitude, 0.0],
        rtol=1.0e-12,
        atol=1.0e-14,
        dense_output=True,
        method="Radau",
        max_step=0.01,
    )
    for radius in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
        assert _porosity_at_radius(radius, amplitude) == pytest.approx(
            float(solution.sol(radius)[0]), rel=0.0, abs=1.0e-11
        )

    # --- the paper's domain size puts the tail below 1e-7 ---------------
    assert _porosity_at_radius(0.5 * 64.0, amplitude) - 1.0 < 1.0e-7
    print(
        "closed form: phi'' residual < 1e-12, round trip < 1e-11, "
        f"ODE agreement < 1e-11, tail at r=32 is {_porosity_at_radius(32.0, amplitude) - 1.0:.2e}"
    )


@pytest.mark.tier_b
def test_stationary_wave_keeps_its_shape():
    """A wave at rest in its own frame holds the analytic profile at t > 0.

    Frame velocity ``v = -c``.  Twelve steps at ``h = 0.25`` reproduce the
    profile to between 3e-8 and 2e-7 in relative L2 for ``dt`` from 0.5 to
    0.125 (the exact solution is stationary, so the residual error is the
    spatial discretisation's and hardly depends on ``dt``).  The 1e-6
    tolerance is seven times the worst of those.
    """
    model = _initialise_reference(
        _build_reference_model(c=5.0, drift=0.0, dt=0.25), centre=32.0
    )
    _advance_reference(model, 12)

    error = _relative_l2(model, 32.0)
    position, amplitude = _peak(model)
    tolerance = 1.0e-6
    print(
        f"stationary wave after t={model['time']:.2f}: relative L2 error {error:.3e} "
        f"(tolerance {tolerance:.1e}), peak at {position:.4f} (expected 32), "
        f"peak porosity {amplitude:.9f}"
    )
    assert error < tolerance
    assert position == pytest.approx(32.0, abs=1.0e-4)


@pytest.mark.tier_b
def test_peak_amplitude_is_half_the_excess_speed():
    """The ``n = 3, m = 0`` wave conserves ``A = (c - 1)/2``.

    Measured drift over eight stationary steps is 2e-8; 1e-6 is the
    tolerance, i.e. fifty times the observed change and still two orders below
    the 1e-3 relative accuracy the paper quotes at ``h = 0.25``.
    """
    speed = 5.0
    model = _initialise_reference(
        _build_reference_model(c=speed, drift=0.0, dt=0.25), centre=32.0
    )
    initial = float(model["phi"].array.max())
    _advance_reference(model, 8)
    final = float(model["phi"].array.max())
    expected = 0.5 * (speed - 1.0)

    print(
        f"amplitude: initial {initial:.10f}, after t={model['time']:.2f} {final:.10f}, "
        f"analytic (c-1)/2 = {expected:.10f}, drift {final - initial:+.2e}"
    )
    assert initial == pytest.approx(expected, abs=1.0e-8)
    assert final == pytest.approx(expected, abs=1.0e-6)


@pytest.mark.tier_b
def test_wave_speed_in_the_lab_frame():
    """With ``v = 0`` the peak translates ``c * t``.

    Twenty steps at ``dt = 0.1`` from a wave centred at ``y = 24`` give
    4.988 instead of 5 (0.24% slow); the tolerance is 0.5%, and the error
    falls fourfold per halving of ``dt``.  The wave starts mid-domain so that
    neither tail sits on a boundary.
    """
    speed = 5.0
    centre = 24.0
    model = _initialise_reference(
        _build_reference_model(c=speed, drift=speed, dt=0.1), centre=centre
    )
    start, _ = _peak(model)
    _advance_reference(model, 20)
    end, amplitude = _peak(model)

    measured = (end - start) / model["time"]
    print(
        f"lab frame: peak {start:.4f} -> {end:.4f} over t={model['time']:.2f}; "
        f"speed {measured:.4f} (exact {speed}), relative error "
        f"{abs(measured / speed - 1.0):.2e}, peak porosity {amplitude:.7f}"
    )
    assert abs(measured / speed - 1.0) < 5.0e-3


@pytest.mark.slow
@pytest.mark.tier_b
def test_time_step_is_second_order():
    """Halving ``dt`` quarters the error, as the paper reports.

    The wave is given a drift of ``c/2`` relative to the frame so that it
    genuinely evolves: at rest the exact solution is a steady state and the
    temporal error is invisible no matter what the scheme is.  Measured
    orders are 1.99 and 1.99 over ``dt = 0.4 -> 0.1`` at ``h = 0.25``.
    """
    speed, drift = 5.0, 2.5
    errors = []
    for dt in (0.4, 0.2, 0.1):
        model = _initialise_reference(
            _build_reference_model(c=speed, drift=drift, dt=dt), centre=20.0
        )
        iterations = _advance_reference(model, int(round(2.0 / dt)))
        errors.append(_relative_l2(model, 20.0 + drift * model["time"]))
        print(f"  dt={dt:.2f} (CFL {speed * dt / 0.25:.1f}): error {errors[-1]:.4e}, "
              f"Newton iterations {iterations}")

    orders = np.log(np.array(errors[:-1]) / np.array(errors[1:])) / np.log(2.0)
    print(f"temporal convergence: errors {errors}, observed orders {orders}")
    assert np.all(np.abs(orders - 2.0) < 0.3), orders
    assert errors[-1] < 2.5e-4


@pytest.mark.slow
@pytest.mark.tier_b
def test_two_dimensional_table4_amplitude():
    """The 2-D ``n = 3, m = 0, c = 5`` peak matches Table 4's 2.33407.

    The radial profile comes from the boundary-value problem of Eq. 11 (it
    reproduces the tabulated amplitude to 1e-6 on its own); the finite
    element run then has to hold it.  Two Crank-Nicolson steps at ``h = 0.5``
    leave the peak within 1.3e-6 of the tabulated value; 1e-5 is the
    tolerance, eight times that and still four digits of the table.
    """
    speed, n, m = 5.0, 3, 0
    expected = TABLE4_AMPLITUDES[(n, m, speed)]

    profile = _radial_profile(speed, dimension=2)
    semi_analytic = float(profile.y[0][0])
    print(f"radial BVP peak porosity {semi_analytic:.8f} (Table 4: {expected})")
    assert semi_analytic == pytest.approx(expected, rel=1.0e-5)

    length, cells, dt = 64.0, 128, 0.05
    model = _build_reference_model(
        c=speed, drift=0.0, length=length, cells_y=cells, cells_x=cells, dt=dt
    )
    coordinates = model["phi"].coords
    radius = np.hypot(coordinates[:, 0] - 0.5 * length, coordinates[:, 1] - 0.5 * length)
    values = profile.sol(np.clip(radius, 1.0e-3, 47.0))[0]
    _initialise_reference(model, centre=0.5 * length, values=values)
    initial = float(model["phi"].array.max())
    _advance_reference(model, 2)
    final = float(model["phi"].array.max())

    print(
        f"2-D h={length / cells:.2f} dt={dt}: peak {initial:.8f} -> {final:.8f} "
        f"after t={model['time']:.2f}; relative error against Table 4 "
        f"{abs(final / expected - 1.0):.2e}"
    )
    assert abs(final / expected - 1.0) < 1.0e-5


# ---------------------------------------------------------------------------
# The two-field system run through the shipped solver
# ---------------------------------------------------------------------------


def _build_solver_model(c=SPEED, cells_y=128, dt=0.1, frame="moving", source="div",
                 midpoint=True, advect="frame", length=LENGTH, cells_x=2):
    """Mesh, fields and the three-field system in its S&S correspondence.

    ``frame`` is ``"moving"`` (transport advection ``-c``, so the wave is
    stationary, as in the paper's runs) or ``"lab"`` (no advection, so the wave
    speed is whatever the physics gives).  ``source`` selects ``"div"``
    (``div(u_s)``, the reduced-model form) or ``"one_minus"`` (ASPECT's
    ``(1 - phi) div(u_s)``).  ``advect`` selects the transport velocity:
    ``"frame"`` (the frame shift above) or ``"solid"`` (``u_s``, the full
    two-phase form).  ``midpoint`` extrapolates the porosity to ``t + dt/2``
    before solving the flow; without it the split is first order.
    """
    uw.reset_default_model()
    h = length / cells_y
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(cells_x, cells_y),
        minCoords=(0.0, 0.0),
        maxCoords=(cells_x * h, length),
        qdegree=5,
    )
    x, y = mesh.X
    variable = uw.discretisation.MeshVariable
    phi = variable("phi", mesh, 1, degree=2, continuous=True)
    phi_star = variable("phi_star", mesh, 1, degree=2, continuous=True)
    phi_previous = variable("phi_previous", mesh, 1, degree=2, continuous=True)
    u_s = variable("u_s", mesh, mesh.dim, degree=2, continuous=True)
    p_c = variable("p_c", mesh, 1, degree=1, continuous=True)
    p_f = variable("p_f", mesh, 1, degree=1, continuous=True)
    source_field = variable("source", mesh, 1, degree=2, continuous=True)

    # The mobility is a function of the *extrapolated* porosity, not of the
    # transport unknown: AdvDiffusion owns phi's history and cannot be re-solved.
    mobility_porosity = phi_star.sym[0]
    n = 3
    solver = uw.systems.TwoPhaseStokesDarcy(
        mesh, u_s, p_c, p_f, xi_inv=1.0 / BULK_VISCOSITY, pressure_mode="compaction"
    )
    solver.solid_model.Parameters.shear_viscosity_0 = SHEAR_VISCOSITY
    solver.fluid_model.Parameters.permeability = mobility_porosity**n
    solver.fluid_model.Parameters.s = sympy.Matrix([[0.0, 0.0]])
    # -div(phi^n e_d) with e_d = +y moved into the volume, so that the natural
    # Darcy condition is the free-flux grad(p_f).n = 0 that S&S impose.
    solver.darcy_source = (
        n * mobility_porosity ** (n - 1) * sympy.diff(mobility_porosity, y)
    )
    solver.petsc_options["ksp_type"] = "preonly"
    solver.petsc_options["pc_type"] = "lu"
    solver.petsc_options["snes_rtol"] = 1.0e-11
    solver.petsc_options["snes_atol"] = 1.0e-13
    solver.petsc_options["snes_max_it"] = 30
    solver.tolerance = 1.0e-11

    # No flow through any wall, free slip along it: u_x = 0 on Left/Right and
    # u_y = 0 on Top/Bottom.  `oo` leaves the other component unconstrained.
    solver.add_condition(0, "dirichlet", sympy.Matrix([[0.0, sympy.oo]]), "Left")
    solver.add_condition(0, "dirichlet", sympy.Matrix([[0.0, sympy.oo]]), "Right")
    solver.add_condition(0, "dirichlet", sympy.Matrix([[sympy.oo, 0.0]]), "Top")
    solver.add_condition(0, "dirichlet", sympy.Matrix([[sympy.oo, 0.0]]), "Bottom")
    # S&S: P = 0 on the top edge.  Everywhere else the Darcy row is natural,
    # which is their free-flux condition.
    solver.add_dirichlet_bc(sympy.Matrix([0.0]), "Top", field_id=2)

    if advect == "solid":
        velocity = u_s.sym
    elif advect == "frame":
        velocity = sympy.Matrix([[0.0, 0.0 if frame == "lab" else -c]])
    else:
        raise ValueError("advect must be 'frame' or 'solid'")
    transport = uw.systems.AdvDiffusion(mesh, phi, velocity, order=1, theta=0.5)
    transport.constitutive_model.Parameters.diffusivity = 0.0
    transport.f = source_field.sym[0]
    transport.add_dirichlet_bc(1.0, "Top")

    return {
        "mesh": mesh,
        "solver": solver,
        "transport": transport,
        "phi": phi,
        "phi_star": phi_star,
        "phi_previous": phi_previous,
        "u_s": u_s,
        "p_c": p_c,
        "p_f": p_f,
        "source_field": source_field,
        "c": c,
        "dt": dt,
        "h": h,
        "frame": frame,
        "source_kind": source,
        "midpoint": midpoint,
        "time": 0.0,
    }


def _write(field, values):
    with uw.synchronised_array_update():
        field.array[:, 0, 0] = values


def _solve_flow(model):
    """Solve the three-field system; returns the Newton iteration count."""
    model["solver"].solve(zero_init_guess=False)
    reason = int(model["solver"].snes.getConvergedReason())
    assert reason > 0, f"Stokes-Darcy solve failed: SNES reason {reason}"
    return int(model["solver"].snes.getIterationNumber())


def _update_source(model):
    """Evaluate the compaction source at the current flow solution."""
    divergence = model["mesh"].vector.divergence(model["u_s"].sym)
    if model["source_kind"] == "one_minus":
        divergence = (1.0 - model["phi_star"].sym[0]) * divergence
    elif model["source_kind"] != "div":
        raise ValueError(model["source_kind"])
    values = uw.function.evaluate(divergence, model["source_field"].coords).reshape(-1)
    _write(model["source_field"], values)
    return values


def _initialise_solver(model, centre):
    """Set the exact profile, then the flow and source that go with it."""
    phi = model["phi"]
    values = _one_dimensional_profile(phi.coords[:, 1], centre, model["c"])
    _write(phi, values)
    _write(model["phi_star"], values)
    _write(model["phi_previous"], values)
    _write(model["source_field"], np.zeros_like(values))
    _solve_flow(model)
    _update_source(model)
    model["centre"] = float(centre)
    return model


def _step_solver(model):
    current = np.array(model["phi"].array[:, 0, 0], copy=True)
    if model["midpoint"]:
        predicted = 1.5 * current - 0.5 * model["phi_previous"].array[:, 0, 0]
    else:
        predicted = current
    _write(model["phi_star"], predicted)
    _solve_flow(model)
    _update_source(model)
    model["transport"].solve(timestep=model["dt"])
    _write(model["phi_previous"], current)
    model["time"] += model["dt"]


def _advance_solver(model, nsteps):
    for _ in range(nsteps):
        _step_solver(model)
    return model


# Tests: does the three-field system *be* S&S's two-field system?
# ---------------------------------------------------------------------------


@pytest.mark.tier_b
def test_three_field_rows_reduce_to_the_simpson_spiegelman_system():
    """The shipped rows satisfy the S&S correspondence to solver accuracy.

    One flow solve on the exact profile (no time stepping) with
    ``xi = 1 - (4/3) eta``, so ``xi + (4/3) eta = 1``.  Four identities:

    * ``p_c = -p_f / (1 + (4/3) eta/xi)`` -- the divergence-of-momentum
      relation (measured 2e-7 relative, independent of ``h``: it is the linear
      solve's residual, not the discretisation);
    * ``div(u_s) = -xi_inv p_c = p_f`` -- the mass row is S&S's
      ``phi**m P`` source with ``phi**m = 1``;
    * ``p_t = p_c + p_f = [(4/3) eta/xi]/(1 + (4/3) eta/xi) p_f`` -- the total
      pressure is *not* zero (1/3 of ``p_f`` here), which is exactly the term
      S&S's reduced model drops; it is what the ``xi + (4/3) eta`` absorption
      accounts for;
    * ``u_s,y = -c (phi - 1)`` -- the compaction flow that
      ``div(u_s) = P = -c d(phi)/dy`` implies, to second-order spatial accuracy.
    """
    model = _initialise_solver(_build_solver_model(cells_y=128), centre=32.0)
    p_f = model["p_f"].array[:, 0, 0]
    p_c = model["p_c"].array[:, 0, 0]
    scale = float(np.abs(p_f).max())
    assert scale > 0.1  # the solve actually produced a pressure

    ratio_residual = float(np.abs(p_c - PRESSURE_RATIO * p_f).max()) / scale
    divergence = uw.function.evaluate(
        model["mesh"].vector.divergence(model["u_s"].sym), model["p_f"].coords
    ).reshape(-1)
    mass_residual = float(np.abs(divergence - p_f).max()) / scale
    total_over_fluid = float(np.abs(p_c + p_f).max()) / scale
    expected_total = (
        (4.0 / 3.0) * SHEAR_VISCOSITY / BULK_VISCOSITY
    ) / (1.0 + (4.0 / 3.0) * SHEAR_VISCOSITY / BULK_VISCOSITY)
    vertical_velocity = model["u_s"].array[:, 0, 1]
    compaction_flow = float(
        np.abs(vertical_velocity + SPEED * (model["phi_star"].array[:, 0, 0] - 1.0)).max()
    )

    informative = np.abs(p_f) > 1.0e-6 * scale
    print(
        f"mapping: p_c/p_f = {float(np.median(p_c[informative] / p_f[informative])):.6f} "
        f"(predicted {PRESSURE_RATIO:.6f}), residual {ratio_residual:.2e}; "
        f"|div u_s - p_f|/|p_f| = {mass_residual:.2e}; "
        f"|p_t|/|p_f| = {total_over_fluid:.6f} (predicted {expected_total:.6f}); "
        f"|u_y + c(phi-1)| = {compaction_flow:.2e} (|u_s| ~ {np.abs(vertical_velocity).max():.3f})"
    )
    assert ratio_residual < 1.0e-6
    # The divergence here is recovered at the vertices by the Clement gradient,
    # not assembled by the solve, and that recovery changed in #1363: a
    # discontinuous source field now reads the field rather than its first dofs.
    # The solve itself did not move -- p_c/p_f, p_t/p_f and the compaction flow
    # above agree to every printed digit -- but the recovered divergence does:
    # 4.5e-7 before that change, 3.9e-6 after. The tolerance was 1.0e-6 against
    # the old recovery and is now ten times the measured value.
    assert mass_residual < 1.0e-5
    assert abs(total_over_fluid - expected_total) < 1.0e-4
    assert compaction_flow < 1.0e-2


# ---------------------------------------------------------------------------
# Tests: shape, amplitude, speed
# ---------------------------------------------------------------------------


@pytest.mark.tier_b
def test_stationary_wave_keeps_the_reference_shape():
    """A wave held still by the frame velocity holds the S&S profile.

    Frame velocity ``-c`` in the transport; twelve steps at ``dt = 0.25``.  The
    measured relative L2 error is 4.4e-4 at ``h = 0.5`` and 1.1e-4 at
    ``h = 0.25`` -- second order in ``h``, i.e. the discretisation of the P1
    pressure, not the time step (a stationary solution has no temporal error).
    The peak wanders 4e-3 (``h = 0.5``) and 1e-3 (``h = 0.25``) over the run,
    against the 15 compaction lengths it would travel unframed, so the 1e-2
    position tolerance is 2.5 times the measured drift and still two orders
    below a framing error.
    """
    model = _initialise_solver(_build_solver_model(cells_y=128, dt=0.25), centre=32.0)
    _advance_solver(model, 12)
    error = _relative_l2(model, 32.0)
    position, amplitude = _peak(model)
    tolerance = 1.0e-3
    print(
        f"stationary: t={model['time']:.2f}, relative L2 error {error:.3e} "
        f"(tolerance {tolerance:.0e}), peak at {position:.4f} (32), "
        f"peak porosity {amplitude:.7f}"
    )
    assert error < tolerance
    assert position == pytest.approx(32.0, abs=1.0e-2)


@pytest.mark.tier_b
def test_stationary_wave_keeps_the_reference_amplitude():
    """The peak porosity stays at ``A = (c-1)/2 = 2``.

    Same run as the shape test.  The peak drifts by 1.0e-3 at ``h = 0.5`` and
    2.6e-4 at ``h = 0.25``: the discrete steady state of the three-field system
    sits that far from the analytic profile, quadratically in ``h``.  The 3e-3
    tolerance is three times the measured drift; test_1152's fully coupled
    two-field scheme holds 2e-8 at the same instant, so what this test measures
    is the price of the P1 pressure space, not a formulation gap.
    """
    model = _initialise_solver(_build_solver_model(cells_y=128, dt=0.25), centre=32.0)
    initial = float(model["phi"].array.max())
    _advance_solver(model, 12)
    final = float(model["phi"].array.max())
    expected = 0.5 * (model["c"] - 1.0)
    tolerance = 3.0e-3
    print(
        f"amplitude: {initial:.8f} -> {final:.8f} after t={model['time']:.2f}; "
        f"analytic (c-1)/2 = {expected:.8f}; drift {final - initial:+.2e} "
        f"(tolerance {tolerance:.0e})"
    )
    assert initial == pytest.approx(expected, abs=1.0e-8)
    assert final == pytest.approx(expected, abs=tolerance)


@pytest.mark.slow
@pytest.mark.tier_b
def test_wave_speed_is_emergent_in_the_lab_frame():
    """With no advection imposed, the peak moves at the S&S speed.

    Nothing in the setup fixes the wave speed: the transport is
    ``d(phi)/dt = div(u_s)`` and the translation comes out of the compaction
    pressure the elliptic solve produces.  Twenty steps at ``dt = 0.1`` from
    ``y = 24`` give 5.014 instead of 5 (0.29% fast); the tolerance is 1%, and
    the error falls fourfold per halving of ``dt`` (see the order test).
    """
    start_centre = 24.0
    model = _initialise_solver(_build_solver_model(cells_y=128, dt=0.1, frame="lab"),
                        centre=start_centre)
    start, _ = _peak(model)
    _advance_solver(model, 20)
    end, amplitude = _peak(model)
    measured = (end - start) / model["time"]
    print(
        f"lab frame: peak {start:.4f} -> {end:.4f} over t={model['time']:.2f}; "
        f"speed {measured:.4f} (exact {SPEED}), relative error "
        f"{abs(measured / SPEED - 1.0):.2e}, peak porosity {amplitude:.7f}"
    )
    assert abs(measured / SPEED - 1.0) < 1.0e-2


# ---------------------------------------------------------------------------
# Tests: the temporal order of the split, and why it is what it is
# ---------------------------------------------------------------------------


@pytest.mark.tier_b
def test_split_step_is_second_order_with_the_midpoint_source():
    """Halving ``dt`` quarters the error when the source is at the midpoint.

    The flow fields are instantaneous, so the split's order is set by *where*
    the source ``div(u_s)`` is evaluated.  Extrapolating
    ``phi* = 1.5 phi^n - 0.5 phi^(n-1)``, solving the flow there and taking one
    Crank-Nicolson transport step is the midpoint rule: measured orders 2.09
    and 1.86 over ``dt = 0.2 -> 0.05`` at ``h = 0.5``.  The wave moves, so the
    comparison is against the analytic profile at ``c t``.
    """
    errors = []
    for dt in (0.2, 0.1, 0.05):
        model = _initialise_solver(_build_solver_model(cells_y=128, dt=dt, frame="lab"), centre=24.0)
        _advance_solver(model, int(round(1.0 / dt)))
        errors.append(_relative_l2(model, 24.0 + SPEED * model["time"]))
        print(f"  midpoint dt={dt:.3f} (CFL {SPEED * dt / model['h']:.1f}): "
              f"error {errors[-1]:.3e}")

    orders = np.log(np.array(errors[:-1]) / np.array(errors[1:])) / np.log(2.0)
    print(f"midpoint split: errors {errors}, observed orders {orders}")
    assert np.all(np.abs(orders - 2.0) < 0.3), orders
    assert errors[-1] < 2.0e-3


@pytest.mark.tier_c
def test_source_lag_makes_the_split_first_order():
    """Solving the flow at ``phi^n`` instead of the midpoint is first order.

    The companion of the previous test, and the reason the time loop carries
    the extrapolated field at all: with the source lagged, the transport is
    explicit in ``div(u_s)`` and the observed order drops to 1.05 over
    ``dt = 0.2 -> 0.1``, with an error seven times larger than the midpoint
    scheme's at ``dt = 0.1``.  Asserting it keeps a later "simplification" from
    silently costing the scheme an order.
    """
    errors = []
    for dt in (0.2, 0.1):
        model = _initialise_solver(
            _build_solver_model(cells_y=128, dt=dt, frame="lab", midpoint=False), centre=24.0
        )
        _advance_solver(model, int(round(1.0 / dt)))
        errors.append(_relative_l2(model, 24.0 + SPEED * model["time"]))
        print(f"  lagged dt={dt:.3f}: error {errors[-1]:.3e}")

    order = float(np.log(errors[0] / errors[1]) / np.log(2.0))
    print(f"lagged source: errors {errors}, observed order {order:.3f}")
    assert 0.7 < order < 1.4, order
    assert errors[0] > 4.0e-3


# ---------------------------------------------------------------------------
# Tests: the two formulation gaps, measured
# ---------------------------------------------------------------------------


@pytest.mark.tier_c
def test_one_minus_porosity_source_does_not_reproduce_the_benchmark():
    """ASPECT's ``(1 - phi) div(u_s)`` is not S&S's ``phi**m P`` at O(1) phi.

    Mass conservation gives ``D(phi)/Dt = (1 - phi) div(u_s)``; S&S's reduced
    model replaces ``(1 - phi)`` by 1, which is the ``phi_0 -> 0`` limit.  This
    benchmark is written in dimensionless porosity whose background is 1, so
    ``1 - phi`` runs from 0 to -1 across the wave instead of staying at 1, and
    the factor flips the sign of the source where the wave is.  Measured: the
    peak grows from 2 to 2.63 and the wave stalls, a relative L2 error of 0.41
    against 1.1e-4 for ``div(u_s)``.  The test pins the discrepancy rather than
    tolerating it: any model that wants ASPECT's prefactor must also carry the
    small-porosity scaling that makes it harmless.
    """
    results = {}
    for source in ("div", "one_minus"):
        model = _initialise_solver(
            _build_solver_model(cells_y=128, dt=0.25, source=source), centre=32.0
        )
        _advance_solver(model, 6)
        results[source] = (_peak(model), _relative_l2(model, 32.0))
        print(f"  source={source:9s}: peak porosity {results[source][0][1]:.6f}, "
              f"relative L2 error {results[source][1]:.3e}")

    reference_error = results["div"][1]
    prefactored_peak = results["one_minus"][0][1]
    prefactored_error = results["one_minus"][1]
    assert reference_error < 1.0e-3
    assert prefactored_error > 0.1
    assert prefactored_peak > 2.4  # the source sign flip drives the peak up


@pytest.mark.slow
@pytest.mark.tier_c
def test_solid_advection_is_outside_the_reduced_model():
    """Advecting porosity with ``u_s`` instead of the frame shears the wave off.

    The reduced model's ``v`` is a frame velocity; the matrix velocity is
    dropped by the same small-porosity ordering.  It cannot be dropped
    silently: ``div(u_s) = P`` forces ``u_s,y = -c (phi - 1)`` (asserted above),
    so including ``u_s.grad(phi)`` replaces the translation speed ``c`` by
    ``c (2 - phi)``, which vanishes at the peak: the wave is sheared instead of
    translated.  Measured over ten steps: the peak averages 1.25 instead of 5
    (and the average keeps changing with run length, which is the signature of
    a non-rigid wave), the amplitude sags to 1.90 and the shape error is 0.12
    against 2.7e-3.  This is the price of the full two-phase model, not a solver
    defect, and it is why the benchmark comparison uses the frame velocity.
    """
    results = {}
    for advect in ("frame", "solid"):
        model = _initialise_solver(
            _build_solver_model(cells_y=128, dt=0.1, frame="lab", advect=advect), centre=24.0
        )
        start, _ = _peak(model)
        _advance_solver(model, 10)
        end, amplitude = _peak(model)
        results[advect] = ((end - start) / model["time"], amplitude,
                           _relative_l2(model, 24.0 + SPEED * model["time"]))
        print(f"  advect={advect:5s}: speed {results[advect][0]:.4f}, "
              f"peak porosity {amplitude:.7f}, "
              f"relative L2 error {results[advect][2]:.3e}")

    assert abs(results["frame"][0] / SPEED - 1.0) < 1.5e-2
    # The full two-phase advection is not a small correction to the reduced
    # model: it costs more than half the wave speed and an order of magnitude
    # in shape.
    assert abs(results["solid"][0] / SPEED - 1.0) > 0.5
    assert results["solid"][2] > 10.0 * results["frame"][2]


# ---------------------------------------------------------------------------
# Guard: the reference helpers this file imports still behave
# ---------------------------------------------------------------------------


@pytest.mark.tier_a
def test_reference_helpers_agree_with_the_closed_form():
    """The closed-form reference this module compares against is S&S Eq. 8.

    A cheap tripwire: if the 1-D reference is edited, every tolerance in this
    file silently changes meaning, so check two radii against Eq. 8 directly.
    """
    amplitude = 0.5 * (SPEED - 1.0)
    for radius in (1.0, 4.0, 12.0):
        porosity = _porosity_at_radius(radius, amplitude)
        assert _closed_form_radius(porosity, amplitude) == pytest.approx(
            radius, rel=1.0e-12
        )
    assert _one_dimensional_profile(np.array([32.0]), 32.0, SPEED)[0] == pytest.approx(
        amplitude, rel=0.0, abs=1.0e-12
    )
    print(
        f"reference helpers: r(1)={_closed_form_radius(_porosity_at_radius(1.0, amplitude), amplitude):.10f}, "
        f"r(4)={_closed_form_radius(_porosity_at_radius(4.0, amplitude), amplitude):.10f}, "
        f"r(12)={_closed_form_radius(_porosity_at_radius(12.0, amplitude), amplitude):.10f}"
    )
