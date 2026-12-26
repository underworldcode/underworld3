"""A Stokes solve estimates its pressure error and warns when it is large (#1448).

With a sharp viscosity jump the outer solve can stop with the pressure wrong by
10 % (a jump of 1e4 at the default tolerance) and say nothing: it stops on one
residual norm, which the momentum rows dominate. After the solve, the residual of
the pressure equation as solved, r_p, gives the error: the Schur complement S is
spectrally equivalent to the viscosity-weighted pressure mass M_{1/eta}, so
e_p ~ M_{1/eta}^{-1} r_p. The estimate is its size relative to the pressure, with the
depth profile removed where the mesh has a depth direction. It covers the linear
solve, not an unfinished nonlinear iteration.

Fixture: the box of #1448, cell size 0.1, one refinement, a viscosity jump at
x = 0.5, a sinusoidal body force, free-slip walls. Measured on development
(2026-12-26, a macOS laptop), the pressure error against a solve at 1e-10 is 0.11
at the default tolerance and 1.1e-6 at 1e-8 for a jump of 1e4. The estimate,
through M_{1/eta}, reads 0.55 of the error in the same norm on this box.
"""
import warnings

import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = pytest.mark.level_2

THRESHOLD = 1.0e-2   # the library's warning threshold, PRESSURE_ERROR_WARNING_THRESHOLD


def _box():
    return uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.1, refinement=1, qdegree=3)


def _stokes(mesh, jump, tag, walls="dirichlet", saddle_preconditioner=None,
            compressible=None, tolerance=None):
    x, y = mesh.X
    v = uw.discretisation.MeshVariable(f"V{tag}", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable(f"P{tag}", mesh, 1, degree=1, continuous=True)
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    eta = sympy.Piecewise((jump, x > 0.5), (1.0, True))
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.constitutive_model.Parameters.shear_viscosity_0 = eta
    stokes.petsc_options["snes_type"] = "ksponly"
    if saddle_preconditioner is not None:      # the default is 1 / viscosity
        stokes.saddle_preconditioner = saddle_preconditioner
    stokes.bodyforce = sympy.Matrix([[0, -sympy.sin(sympy.pi * x) * sympy.cos(sympy.pi * y)]])
    if compressible is not None:
        stokes.constraints = sympy.Matrix([stokes.div_u + p.sym[0] / compressible])
    if walls == "rotated":
        for wall in ("Left", "Right", "Bottom", "Top"):
            stokes.add_rotated_freeslip_bc(0, wall)
    elif walls == "nitsche":
        for wall in ("Left", "Right", "Bottom", "Top"):
            stokes.add_nitsche_bc(0, wall)
    else:
        for wall, cond in (("Left", (0.0, None)), ("Right", (0.0, None)),
                           ("Bottom", (None, 0.0)), ("Top", (None, 0.0))):
            stokes.add_dirichlet_bc(cond, wall)
    if compressible is None:
        stokes.petsc_use_pressure_nullspace = True
    if tolerance is not None:
        stokes.tolerance = tolerance
    return stokes


def _solve(stokes):
    """Solve, and return the pressure-error warnings it gave."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stokes.solve(zero_init_guess=True)
    return [str(w.message) for w in caught if "pressure error" in str(w.message)]


def _demeaned(values):
    return values - values.mean()


@pytest.mark.tier_b
def test_a_converged_solve_with_a_wrong_pressure_warns_once():
    """Jump 1e4, default tolerance: converged, the pressure about 11 % off, and one
    warning that gives the estimate, says it covers the linear solve only, and
    suggests a tolerance. The estimate stays on the solver."""
    mesh = _box()
    loose = _stokes(mesh, 1.0e4, "loose")
    messages = _solve(loose)
    assert loose.snes.getConvergedReason() > 0

    assert len(messages) == 1, messages
    message = messages[0]
    assert f"{loose.pressure_error_estimate:.1e}" in message
    assert "linear solve" in message and "nonlinear" in message
    assert "solver.tolerance" in message
    assert "dynamic pressure" in message          # a box has a depth direction
    assert loose.pressure_error_relative_to == "dynamic pressure"
    assert loose.pressure_error_estimate > THRESHOLD


def _dynamic(p):
    """Nodal pressure with its mean and its depth profile (a degree-8 Legendre fit
    in y over the unit box) removed: the reference the library reports against on a
    box, written out here (serial)."""
    values = _demeaned(np.asarray(p.array).reshape(-1))
    depth = 2.0 * np.asarray(p.coords)[:, 1] - 1.0
    fit = np.polynomial.legendre.legfit(depth, values, 8)
    return values - np.polynomial.legendre.legval(depth, fit)


@pytest.mark.tier_b
def test_the_estimate_tracks_the_true_pressure_error():
    """Against the same solve at 1e-10, in the same norm (the reference's dynamic
    pressure): the true error is 0.36 of it and the estimate 0.20, a ratio of 0.55
    (0.57 at a jump of 1e2; measured 2026-12-26). The bound is the spectral
    equivalence of the Schur complement and M_{1/eta}, whose constant is about 2
    here."""
    mesh = _box()
    loose = _stokes(mesh, 1.0e4, "loose")
    reference = _stokes(mesh, 1.0e4, "ref", tolerance=1.0e-10)
    _solve(loose)
    _solve(reference)
    assert loose.pressure_error_relative_to == "dynamic pressure"
    difference = _demeaned(np.asarray(loose.p.array).reshape(-1)) - _demeaned(
        np.asarray(reference.p.array).reshape(-1))
    error = float(np.linalg.norm(difference) / np.linalg.norm(_dynamic(reference.p)))
    assert 0.2 < error < 0.5, error                 # the fixture shows the effect
    ratio = loose.pressure_error_estimate / error
    assert 0.45 < ratio < 0.7, (loose.pressure_error_estimate, error)


@pytest.mark.tier_b
def test_a_tight_solve_does_not_warn_and_keeps_its_estimate():
    """Jump 1e4 at 1e-8: the error is about 1e-6, so no warning, and the estimate
    is still kept."""
    stokes = _stokes(_box(), 1.0e4, "tight", tolerance=1.0e-8)
    assert _solve(stokes) == []
    assert stokes.pressure_error_estimate is not None
    assert stokes.pressure_error_estimate < 1.0e-4


@pytest.mark.tier_b
def test_turning_the_check_off_changes_no_answer():
    """The same loose solve with the check on and off: bit-identical fields, and
    no warning or estimate when it is off."""
    mesh = _box()
    on = _stokes(mesh, 1.0e4, "on")
    off = _stokes(mesh, 1.0e4, "off")
    off.check_pressure_error = False
    assert len(_solve(on)) == 1
    assert _solve(off) == []
    assert off.pressure_error_estimate is None
    assert np.array_equal(np.asarray(on.u.array), np.asarray(off.u.array))
    assert np.array_equal(np.asarray(on.p.array), np.asarray(off.p.array))


@pytest.mark.tier_b
def test_the_rotated_free_slip_route_is_checked_too():
    """Jump 1e6 at the default tolerance on the rotated route: pressure error 0.8
    on development, so a warning."""
    stokes = _stokes(_box(), 1.0e6, "rot", walls="rotated")
    messages = _solve(stokes)
    assert len(messages) == 1, messages
    assert stokes.pressure_error_estimate > THRESHOLD


@pytest.mark.tier_b
def test_a_given_saddle_preconditioner_gives_the_same_estimate():
    """The same 1/eta written as a different expression is not the solver's
    default, so the estimate takes its own weighted mass matrix; it must equal the
    one read from the Schur preconditioner. The solves are the same."""
    mesh = _box()
    x, _ = mesh.X
    default = _stokes(mesh, 1.0e4, "dflt")
    given = _stokes(mesh, 1.0e4, "given",
                    saddle_preconditioner=sympy.Piecewise((1.0e-4, x > 0.5), (1.0, True)))
    _solve(default)
    _solve(given)
    assert np.allclose(np.asarray(given.p.array), np.asarray(default.p.array), rtol=1e-10)
    assert given.pressure_error_estimate == pytest.approx(default.pressure_error_estimate,
                                                          rel=1.0e-6)


@pytest.mark.tier_b
def test_the_estimate_reads_the_pressure_equation_not_div_u():
    """A compressible constraint, div u + p/kappa = 0, solved tightly: its residual
    is small, while div u is not (it equals -p/kappa), so an estimate built on
    div u would read about 1 here."""
    stokes = _stokes(_box(), 1.0, "comp", compressible=1.0, tolerance=1.0e-8)
    assert _solve(stokes) == []
    assert stokes.pressure_error_estimate < 1.0e-4


@pytest.mark.tier_b
def test_a_nitsche_wall_adds_its_continuity_term_to_the_residual():
    """Nitsche free-slip puts a term on the pressure rows at the wall, where u.n
    leaks: solved tightly the residual with that term is small, the volume term
    alone is not."""
    stokes = _stokes(_box(), 1.0e2, "nit", walls="nitsche", tolerance=1.0e-8)
    stokes.petsc_use_pressure_nullspace = True
    assert _solve(stokes) == []
    assert stokes.pressure_error_estimate < 1.0e-4
