"""A Stokes solve estimates its pressure error and warns when it is large (#1448).

With a sharp viscosity jump the outer solve can stop with the dynamic pressure a
third wrong (a jump of 1e4 at the default tolerance) and say nothing: it stops on
one residual norm, which the momentum rows dominate. After the solve, the residual
of the pressure equation as solved, r_p, gives an estimate of the error: projected
onto the pressure space, multiplied by the viscosity and projected again,
e_p ~ M_1^{-1} M_eta M_1^{-1} r_p. The estimate is its size relative to the
pressure, with the depth profile removed where the mesh has a depth direction. It
covers the linear solve, not an unfinished nonlinear iteration.

Fixture: the box of #1448, cell size 0.1, one refinement, a viscosity jump at
x = 0.5, a sinusoidal body force, free-slip walls. Measured (2026-12-27, a macOS
laptop) against a solve at 1e-10, in the reference's dynamic pressure, the error is
0.36 at the default tolerance for a jump of 1e4, and the estimate 0.31.
"""
import warnings

import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = pytest.mark.level_2

THRESHOLD = 1.0e-2   # the library's warning threshold, PRESSURE_ERROR_WARNING_THRESHOLD


def _box(regular=False):
    return uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.1, refinement=1, qdegree=3,
                                             regular=regular)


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
    """Jump 1e4, default tolerance: converged, the total pressure about 11 % off, and one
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


def _true_error(loose, reference):
    """||p - p_ref|| over the reference's dynamic pressure, means removed."""
    difference = _demeaned(np.asarray(loose.p.array).reshape(-1)) - _demeaned(
        np.asarray(reference.p.array).reshape(-1))
    return float(np.linalg.norm(difference) / np.linalg.norm(_dynamic(reference.p)))


@pytest.mark.tier_b
def test_the_estimate_tracks_the_true_pressure_error():
    """Against the same solve at 1e-10, in the same norm (the reference's dynamic
    pressure). The jump at x = 0.5 cuts through the elements of this unstructured
    mesh. The band 0.67 to 1.5 is the range measured where a jump cuts elements or
    the viscosity is smooth (15 cases, box and annulus, jumps 1e2 to 1e6, default
    and 1e-6 tolerances: 0.75 to 1.46; 2026-12-27); here it is 0.86. The inverse of
    the Schur preconditioning matrix read 0.55 here."""
    mesh = _box()
    loose = _stokes(mesh, 1.0e4, "loose")
    reference = _stokes(mesh, 1.0e4, "ref", tolerance=1.0e-10)
    _solve(loose)
    _solve(reference)
    assert loose.pressure_error_relative_to == "dynamic pressure"
    error = _true_error(loose, reference)
    assert 0.2 < error < 0.5, error                 # the fixture shows the effect
    ratio = loose.pressure_error_estimate / error
    assert 0.67 < ratio < 1.5, (loose.pressure_error_estimate, error)


@pytest.mark.tier_b
def test_a_jump_along_element_edges_reads_high_within_its_looser_bound():
    """The same jump on a regular mesh, where x = 0.5 is a line of element edges.
    The viscosity is averaged arithmetically over each node's support, so a node on
    the interface takes about the stiff viscosity while its error follows the weak
    side: the estimate reads high, 6.6 times here (1 to 3 times on a conforming
    weak layer, inclusion and fault ribbon; 2026-12-27). The bound states that it
    reads high, by less than 10 times."""
    mesh = _box(regular=True)
    loose = _stokes(mesh, 1.0e4, "edge")
    reference = _stokes(mesh, 1.0e4, "edge_ref", tolerance=1.0e-10)
    _solve(loose)
    _solve(reference)
    error = _true_error(loose, reference)
    assert error > 1.0e-3, error                    # the solve left an error to estimate
    ratio = loose.pressure_error_estimate / error
    assert 3.0 < ratio < 10.0, (loose.pressure_error_estimate, error)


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
    """A saddle preconditioner given as an expression (the same 1/eta) changes
    neither the solve nor the estimate, which is built from the viscosity, not
    from the preconditioner."""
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



_SNAPSHOT_SCRIPT = """
import sys
import numpy as np
import sympy
import underworld3 as uw

mode, check, path = sys.argv[1], sys.argv[2] == "on", sys.argv[3]
mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                         cellSize=0.2, qdegree=3)
x, y = mesh.X


def stokes(tag, viscoelastic):
    v = uw.discretisation.MeshVariable("V" + tag, mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable("P" + tag, mesh, 1, degree=1, continuous=True)
    s = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    if viscoelastic:
        s.constitutive_model = uw.constitutive_models.ViscoElasticPlasticFlowModel(
            s.Unknowns, order=1)
        s.constitutive_model.Parameters.shear_viscosity_0 = 1.0
        s.constitutive_model.Parameters.shear_modulus = 1.0
        s.constitutive_model.Parameters.dt_elastic = 0.1
    else:
        s.constitutive_model = uw.constitutive_models.ViscousFlowModel
    s.bodyforce = sympy.Matrix([[0, -sympy.sin(sympy.pi * x)]])
    for wall in ("Left", "Right", "Bottom", "Top"):
        s.add_dirichlet_bc((0.0, 0.0), wall)
    s.check_pressure_error = check
    return s


def history(s):
    return repr(float(np.abs(np.asarray(s.Unknowns.DFDt.psi_star[0].array)).max()))


# A solves before B is built, so A's first estimate comes before B's number.
A = stokes("A", False)
A.solve()
B = stokes("B", True)
# The first viscoelastic step makes mesh variables of its own (a trace, a
# history copy, a tensor evaluation), some named by object number; a snapshot
# carries them and an unstepped build lacks them, so the restoring build steps
# once too, and a shifted number would make the restore refuse.
B.solve(timestep=0.1)
if mode == "save":
    B.solve(timestep=0.1)
    uw.get_default_model().save_state(file=path)
else:
    print("BEFORE", history(B))
    uw.get_default_model().load_state(path)
print("SNAPSHOT", B.name, B.state.has_solution, history(B), A.name)
B.solve(timestep=0.1)                      # and the restored model steps on
print("SNAPSHOT stepped", B.pressure_error_estimate is None)
"""


@pytest.mark.tier_b
@pytest.mark.skipif(uw.mpi.size > 1, reason="runs its own serial processes")
def test_a_snapshot_restores_a_later_solver_whatever_the_check(tmp_path):
    """The estimate's two projections are made at the first solve. Numbered like
    any object, they moved every solver built after that solve to another name
    (a viscoelastic solver was Solver_28_ with the check on, Solver_18_ with it
    off), and a snapshot stores each solver's state under its name: restored
    into a build with the check the other way, the state was dropped without a
    word, and a history variable named by number refused the restore. Held in
    variables of their own, the snapshot also carried those variables, and a
    fresh build that had none refused the restore. Each pair of builds saves in
    one process and restores in a fresh one."""
    import os
    import subprocess
    import sys
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OMPI_", "PMI", "PMIX"))}
    env["OMP_NUM_THREADS"] = "1"

    def run(mode, check, path):
        out = subprocess.run([sys.executable, "-c", _SNAPSHOT_SCRIPT, mode, check, path],
                             env=env, cwd=str(tmp_path), capture_output=True, text=True,
                             timeout=300)
        assert out.returncode == 0, (mode, check, out.stdout[-1000:], out.stderr[-2000:])
        return [line.split()[1:] for line in out.stdout.splitlines()
                if line.startswith(("SNAPSHOT", "BEFORE"))]

    for saved_with, loaded_with in (("on", "off"), ("off", "on"), ("on", "on")):
        path = str(tmp_path / f"{saved_with}_{loaded_with}.snap.h5")
        saved = run("save", saved_with, path)
        loaded = run("load", loaded_with, path)
        assert saved[0][1] == "True"
        assert loaded[0] != saved[0][2:3]          # one step's history is not two
        # B kept its name, and its step state and stress history came back to it
        assert loaded[1] == saved[0], (saved_with, loaded_with, saved, loaded)
        assert loaded[2] == ["stepped", str(loaded_with == "off")]


@pytest.mark.tier_b
def test_repeated_estimates_add_no_options_and_no_steps():
    """The estimate's projections are built once and assembled without a solve.
    Built afresh for every estimate, they added PETSc options at every solve
    (73 to 346 over 40 solves) and about 1 MB each; solved, they were steps in
    the transcript and picked up the mesh's multigrid levels."""
    from petsc4py import PETSc
    stokes = _stokes(_box(), 1.0e2, "repeat")
    _solve(stokes)
    _solve(stokes)
    masses = stokes._pressure_error_mass
    built = (masses.plain, masses.viscous, masses.plain.snes, masses.viscous.snes)
    options = len(PETSc.Options().getAll())
    for _ in range(10):
        _solve(stokes)
        assert stokes.pressure_error_estimate is not None
    assert len(PETSc.Options().getAll()) == options
    masses = stokes._pressure_error_mass
    now = (masses.plain, masses.viscous, masses.plain.snes, masses.viscous.snes)
    assert all(a is b for a, b in zip(built, now))   # built once, not per estimate
