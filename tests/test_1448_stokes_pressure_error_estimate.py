"""A Stokes solve estimates its pressure error and warns when it is large (#1448).

With a sharp viscosity jump the outer solve can stop with the dynamic pressure a
third wrong and say nothing: it stops on one residual norm, which the momentum rows
dominate. After the solve the residual of the pressure equation, r, gives a lumped
estimate of the error, e_i = 2 r_i eta_i / d_i (d the row sums of the pressure mass
matrix, eta the viscosity at the node). It owns no solver, variable or option, and is
skipped, with the reason kept, where it would have to build one or cannot be trusted.

Fixture: the box of #1448, cell size 0.1, one refinement, a viscosity jump at
x = 0.5, a sinusoidal body force, free-slip walls. Measured 2026-12-27 on a macOS
laptop.
"""
import warnings

import numpy as np
import pytest
import sympy

import underworld3 as uw
from underworld3.utilities import pressure_error as pe

pytestmark = pytest.mark.level_2

THRESHOLD = pe.PRESSURE_ERROR_WARNING_THRESHOLD


def _box(regular=False):
    return uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.1, refinement=1, qdegree=3,
                                             regular=regular)


def _stokes(mesh, jump, tag, walls="dirichlet", tolerance=None, penalty=None,
            pressure_degree=1, continuous=True, viscosity=None):
    x, y = mesh.X
    v = uw.discretisation.MeshVariable(f"V{tag}", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable(f"P{tag}", mesh, 1, degree=pressure_degree,
                                       continuous=continuous)
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.constitutive_model.Parameters.shear_viscosity_0 = (
        viscosity if viscosity is not None else sympy.Piecewise((jump, x > 0.5), (1.0, True)))
    stokes.petsc_options["snes_type"] = "ksponly"
    stokes.bodyforce = sympy.Matrix([[0, -sympy.sin(sympy.pi * x) * sympy.cos(sympy.pi * y)]])
    if walls == "rotated":
        for wall in ("Left", "Right", "Bottom", "Top"):
            stokes.add_rotated_freeslip_bc(0, wall)
    else:
        for wall, cond in (("Left", (0.0, None)), ("Right", (0.0, None)),
                           ("Bottom", (None, 0.0)), ("Top", (None, 0.0))):
            stokes.add_dirichlet_bc(cond, wall)
    stokes.petsc_use_pressure_nullspace = True
    if tolerance is not None:
        stokes.tolerance = tolerance
    if penalty is not None:
        stokes.penalty = penalty
    return stokes


def _solve(stokes, **kwargs):
    """Solve, and return the pressure-error warnings it gave."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stokes.solve(zero_init_guess=True, **kwargs)
    return [str(w.message) for w in caught if "pressure-error" in str(w.message)
            or "pressure error" in str(w.message)]


def _demeaned(values):
    return values - values.mean()


def _true_error(loose, reference):
    """||p - p_ref|| over the reference's dynamic pressure, means removed."""
    b = _demeaned(np.asarray(reference.p.array).reshape(-1))
    a = _demeaned(np.asarray(loose.p.array).reshape(-1))
    depth = 2.0 * np.asarray(reference.p.coords)[:, 1] - 1.0
    dynamic = b - np.polynomial.legendre.legval(depth, np.polynomial.legendre.legfit(depth, b, 8))
    return float(np.linalg.norm(a - b) / np.linalg.norm(dynamic))


def _same_fields_estimate(source, mesh, jump, tag, **kwargs):
    """The estimate of a solver built afresh for ``source``'s fields."""
    other = _stokes(mesh, jump, tag, **kwargs)
    other.check_pressure_error = False
    other.solve(zero_init_guess=True)
    other.u.array[...] = np.asarray(source.u.array)
    other.p.array[...] = np.asarray(source.p.array)
    return pe.estimate_pressure_error(other)[0]


@pytest.mark.tier_b
def test_a_converged_solve_with_a_wrong_pressure_warns_once():
    """Jump 1e4 at the default tolerance: converged, the estimate 0.36, one warning
    that gives it, says it covers the linear solve, and suggests a tolerance. The
    estimate is on the solver and its solve report. The same solve again does not
    warn."""
    stokes = _stokes(_box(), 1.0e4, "once")
    messages = _solve(stokes)
    assert stokes.snes.getConvergedReason() > 0
    assert len(messages) == 1, messages
    assert f"{stokes.pressure_error_estimate:.1e}" in messages[0]
    assert "linear solve" in messages[0] and "solver.tolerance" in messages[0]
    assert stokes.pressure_error_relative_to == "dynamic pressure"
    assert stokes.pressure_error_estimate > THRESHOLD
    record = stokes.solve_report.pressure_error
    assert record == {"estimate": stokes.pressure_error_estimate,
                      "relative_to": "dynamic pressure", "skipped": None}
    assert stokes.solve_history[-1] is stokes.solve_report
    assert _solve(stokes) == []


@pytest.mark.tier_b
def test_it_warns_again_only_when_three_times_worse():
    """One solver, the tolerance changed between solves. Estimates (measured):
    4.5e-3 at 1e-5, 4.8e-2 at 1e-4, 0.36 at 1e-3, about 0.1 at 2e-4. The first
    above 1 % warns; the same again does not; 7 times worse warns; 2 times better
    than that does not."""
    stokes = _stokes(_box(), 1.0e4, "rewarn", tolerance=1.0e-5)
    counts = []
    for tolerance in (1.0e-5, 1.0e-4, 1.0e-4, 1.0e-3, 2.0e-4):
        stokes.tolerance = tolerance
        counts.append(len(_solve(stokes)))
    assert counts == [0, 1, 0, 1, 0], counts


@pytest.mark.tier_b
def test_the_estimate_tracks_the_true_pressure_error():
    """Against the same solve at 1e-10, in the same norm. The jump cuts through the
    elements of this unstructured mesh. On 70 cases the estimate read 0.4 to 3.2
    times the true error (10th to 90th percentile); here 1.0. The band is 0.5 to 2."""
    mesh = _box()
    loose = _stokes(mesh, 1.0e4, "loose")
    reference = _stokes(mesh, 1.0e4, "ref", tolerance=1.0e-10)
    reference.check_pressure_error = False
    _solve(loose)
    _solve(reference)
    error = _true_error(loose, reference)
    assert 0.2 < error < 0.5, error                 # the fixture shows the effect
    ratio = loose.pressure_error_estimate / error
    assert 0.5 < ratio < 2.0, (loose.pressure_error_estimate, error)


@pytest.mark.tier_b
def test_a_tight_solve_does_not_warn():
    stokes = _stokes(_box(), 1.0e4, "tight", tolerance=1.0e-8)
    assert _solve(stokes) == []
    assert stokes.pressure_error_estimate < THRESHOLD


@pytest.mark.tier_b
def test_switched_off_there_is_no_estimate_and_no_warning():
    stokes = _stokes(_box(), 1.0e4, "off")
    stokes.check_pressure_error = False
    assert _solve(stokes) == []
    assert stokes.pressure_error_estimate is None
    assert "switched off" in stokes.pressure_error_skipped
    assert stokes.solve_report.pressure_error["skipped"] == stokes.pressure_error_skipped


@pytest.mark.tier_b
def test_a_discontinuous_linear_pressure_on_simplices_is_skipped_and_p0_is_not():
    """P2 with discontinuous P1 on triangles is not inf-sup stable: at constant
    viscosity the default tolerance left the pressure 15 % wrong in the slopes
    within each element, and the estimate read 2e-4. It is skipped with the reason.
    A piecewise-constant pressure is estimated (2.7 to 3.2 times the true error)."""
    mesh = _box()
    dp1 = _stokes(mesh, 1.0e4, "dp1", continuous=False)
    assert _solve(dp1) == []
    assert dp1.pressure_error_estimate is None
    assert "inf-sup" in dp1.pressure_error_skipped
    p0 = _stokes(mesh, 1.0e4, "p0", pressure_degree=0, continuous=False)
    _solve(p0)
    assert p0.pressure_error_skipped is None
    assert p0.pressure_error_estimate > THRESHOLD


def _power_law(mesh):
    """A strain-rate-dependent viscosity held in a named quantity, two levels down."""
    x, y = mesh.X
    probe = _stokes(mesh, 1.0, "probe_pl")
    edot = probe.strainrate
    second = uw.function.expression(
        r"\dot\varepsilon_{II}",
        sympy.sqrt(sum(edot[i, j] ** 2 for i in range(2) for j in range(2)) / 2 + 1.0e-12),
        "strain-rate invariant")
    eta = uw.function.expression(r"\eta_{pl}", 1.0 / (1.0 + second), "power-law viscosity")
    return eta, probe


@pytest.mark.tier_b
@pytest.mark.parametrize("rheology", ["power_law", "yield", "viscoelastic_plastic"])
def test_a_viscosity_with_a_velocity_gradient_is_skipped_and_nothing_is_built(rheology):
    """Its evaluation at the nodes would project the gradient into a work variable,
    which a snapshot would carry and a fresh build lack. The estimate is skipped with
    the reason, and the mesh's variables, its solver register and the object count
    are the same before and after the estimate."""
    from underworld3.utilities._api_tools import uw_object
    mesh = _box()
    if rheology == "power_law":
        eta, stokes = _power_law(mesh)
        stokes.constitutive_model.Parameters.shear_viscosity_0 = eta
        stokes.petsc_options["snes_type"] = "newtonls"
        solve_kwargs = {}
    elif rheology == "yield":
        stokes = _stokes(mesh, 1.0e2, "yld")
        stokes.constitutive_model = uw.constitutive_models.ViscoPlasticFlowModel
        stokes.constitutive_model.Parameters.shear_viscosity_0 = 1.0
        stokes.constitutive_model.Parameters.yield_stress = 0.05
        stokes.petsc_options["snes_type"] = "newtonls"
        solve_kwargs = {}
    else:
        stokes = _stokes(mesh, 1.0e2, "vep")
        stokes.constitutive_model = uw.constitutive_models.ViscoElasticPlasticFlowModel(
            stokes.Unknowns, order=1)
        model = stokes.constitutive_model.Parameters
        model.shear_viscosity_0 = 1.0
        model.shear_modulus = 1.0
        model.dt_elastic = 0.1
        model.yield_stress = 0.05
        stokes.petsc_options["snes_type"] = "newtonls"
        solve_kwargs = {"timestep": 0.1}
    stokes.check_pressure_error = False
    stokes.solve(zero_init_guess=True, **solve_kwargs)
    before = (sorted(mesh.vars), len(mesh._equation_systems_register), uw_object._obj_count)
    stokes.check_pressure_error = True
    pe.report_pressure_error(stokes)
    after = (sorted(mesh.vars), len(mesh._equation_systems_register), uw_object._obj_count)
    assert stokes.pressure_error_estimate is None
    assert "velocity gradient" in stokes.pressure_error_skipped
    assert after == before


@pytest.mark.tier_b
def test_a_linear_estimate_builds_nothing():
    from underworld3.utilities._api_tools import uw_object
    mesh = _box()
    stokes = _stokes(mesh, 1.0e4, "nothing")
    stokes.check_pressure_error = False
    _solve(stokes)
    before = (sorted(mesh.vars), len(mesh._equation_systems_register), uw_object._obj_count)
    stokes.check_pressure_error = True
    pe.report_pressure_error(stokes)
    after = (sorted(mesh.vars), len(mesh._equation_systems_register), uw_object._obj_count)
    assert stokes.pressure_error_estimate is not None
    assert after == before


@pytest.mark.tier_b
def test_linear_viscoelasticity_is_covered():
    """The effective viscosity of a linear viscoelastic model, eta G dt / (eta + G dt),
    holds no gradient; the stress history enters the momentum flux, not the
    viscosity. So the estimate is made (0.42 of the true error measured on a step)."""
    stokes = _stokes(_box(), 1.0e2, "ve")
    stokes.constitutive_model = uw.constitutive_models.ViscoElasticPlasticFlowModel(
        stokes.Unknowns, order=1)
    stokes.constitutive_model.Parameters.shear_viscosity_0 = 1.0
    stokes.constitutive_model.Parameters.shear_modulus = 10.0
    stokes.constitutive_model.Parameters.dt_elastic = 0.1
    _solve(stokes, timestep=0.1)
    assert stokes.pressure_error_skipped is None
    assert stokes.pressure_error_estimate is not None


@pytest.mark.tier_b
def test_with_a_penalty_the_estimate_reads_high_within_its_bound():
    """The grad-div penalty, lambda eta div u in the momentum flux, adds lambda eta to
    the local inverse of the Schur complement, so the weight is (1 + lambda) eta.
    Without it the estimate read 0.30 of the true error at a penalty of 10 and 0.02 at
    100; with it, 1.5 to 4 at s = 2 on a box. Here it reads 3.9."""
    mesh = _box()
    loose = _stokes(mesh, 1.0e4, "pen", penalty=10.0)
    reference = _stokes(mesh, 1.0e4, "pen_ref", penalty=10.0, tolerance=1.0e-10)
    reference.check_pressure_error = False
    _solve(loose)
    _solve(reference)
    error = _true_error(loose, reference)
    assert 0.1 < error < 0.4, error
    ratio = loose.pressure_error_estimate / error
    assert 1.5 < ratio < 6.0, (loose.pressure_error_estimate, error)


@pytest.mark.tier_b
def test_a_penalty_changed_between_solves_is_followed():
    mesh = _box()
    stokes = _stokes(mesh, 1.0e2, "pch", penalty=10.0)
    _solve(stokes)
    stokes.penalty = 100.0
    _solve(stokes)
    assert stokes.pressure_error_estimate == pytest.approx(
        _same_fields_estimate(stokes, mesh, 1.0e2, "p100", penalty=100.0), rel=1.0e-10)
    assert stokes.pressure_error_estimate > 2.0 * _same_fields_estimate(
        stokes, mesh, 1.0e2, "p10", penalty=10.0)


@pytest.mark.tier_b
def test_a_deform_between_solves_is_followed():
    """The mass row sums are kept per mesh state. After the mesh moves, the reused
    solver's estimate must be that of a solver built afresh on the moved mesh for
    the same fields, and must differ from the estimate of those fields before."""
    mesh = _box()
    stokes = _stokes(mesh, 1.0e4, "dfm")
    _solve(stokes)
    unmoved = pe.estimate_pressure_error(stokes)[0]
    c = np.asarray(mesh.X.coords)
    moved = c.copy()
    moved[:, 0] += 0.05 * np.sin(np.pi * c[:, 0]) * np.sin(np.pi * c[:, 1])
    mesh.deform(moved)
    _solve(stokes)
    fields_before = (np.asarray(stokes.u.array).copy(), np.asarray(stokes.p.array).copy())
    expected = _same_fields_estimate(stokes, mesh, 1.0e4, "dfm_fresh")
    assert np.array_equal(np.asarray(stokes.p.array), fields_before[1])
    assert stokes.pressure_error_estimate == pytest.approx(expected, rel=1.0e-10)
    assert abs(stokes.pressure_error_estimate - unmoved) > 1.0e-3 * unmoved


@pytest.mark.tier_b
def test_a_viscosity_changed_between_solves_is_followed():
    mesh = _box()
    stokes = _stokes(mesh, 1.0e4, "vch")
    _solve(stokes)
    first = stokes.pressure_error_estimate
    x = mesh.X[0]
    stokes.constitutive_model.Parameters.shear_viscosity_0 = sympy.Piecewise((1.0e2, x > 0.5), (1.0, True))
    _solve(stokes)
    assert stokes.pressure_error_estimate == pytest.approx(
        _same_fields_estimate(stokes, mesh, 1.0e2, "vch_fresh"), rel=1.0e-10)
    assert abs(stokes.pressure_error_estimate - first) > 0.1 * first


def _fixed_fields(stokes):
    """Velocity and pressure set from formulas at their nodes: the estimate is then a
    function of the fields alone."""
    xv = np.asarray(stokes.u.coords)
    stokes.u.array[:, 0, 0] = xv[:, 0] * xv[:, 1]
    stokes.u.array[:, 0, 1] = xv[:, 0] ** 2 - xv[:, 1] ** 2 + 0.3 * xv[:, 1]
    xp = np.asarray(stokes.p.coords)
    stokes.p.array[:, 0, 0] = np.cos(np.pi * xp[:, 0]) * xp[:, 1] + xp[:, 1] ** 2


# On a PETSc-built quadrilateral box (no mesh generator), measured 2026-12-27.
FIXED_FIELDS_ESTIMATE = 242479.452485


def _quad_box():
    return uw.meshing.StructuredQuadBox(elementRes=(16, 16), minCoords=(0.0, 0.0),
                                        maxCoords=(1.0, 1.0), qdegree=3)


@pytest.mark.tier_b
def test_the_estimate_of_fixed_fields_and_its_null_space():
    """With the fields fixed the estimate is a number, pinned here; it removes the
    mean of the error under the pressure null space. A constant added to the pressure
    is not an error: without the pressure's mean removed, 1e6 added would make the
    total pressure the reference and the estimate collapse."""
    mesh = _quad_box()
    stokes = _stokes(mesh, 1.0e4, "fix")
    stokes.check_pressure_error = False
    _solve(stokes)
    _fixed_fields(stokes)
    estimate, relative_to = pe.estimate_pressure_error(stokes)
    assert relative_to == "dynamic pressure"
    assert estimate == pytest.approx(FIXED_FIELDS_ESTIMATE, rel=1.0e-8)
    stokes.p.array[:, 0, 0] += 1.0e6
    assert pe.estimate_pressure_error(stokes)[0] == pytest.approx(estimate, rel=1.0e-8)


@pytest.mark.tier_b
def test_an_error_inside_the_estimate_never_escapes_a_converged_solve(monkeypatch):
    """The solve returns; the failure is said once, the estimate is None and the
    reason is kept; a second solve says nothing more."""
    def broken(solver):
        raise RuntimeError("broken on purpose")
    monkeypatch.setattr(pe, "_lumped_mass", broken)
    stokes = _stokes(_box(), 1.0e4, "broken")
    first = _solve(stokes)
    assert stokes.snes.getConvergedReason() > 0
    assert len(first) == 1 and "could not be made" in first[0], first
    assert stokes.pressure_error_estimate is None
    assert "broken on purpose" in stokes.pressure_error_skipped
    assert _solve(stokes) == []


@pytest.mark.tier_b
def test_the_rotated_route_estimates_too():
    stokes = _stokes(_box(), 1.0e4, "rot", walls="rotated")
    _solve(stokes)
    assert stokes.pressure_error_skipped is None
    assert 0.0 < stokes.pressure_error_estimate < np.inf
