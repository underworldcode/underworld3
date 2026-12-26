"""#1423: the rotated loop's absolute floor follows the problem's own size.

The rotated Newton loop (``solve_rotated_freeslip``) stops at
``‖F̂‖ <= rtol·ref + atol``. With a fixed ``atol = 1e-11`` a linear problem was not
scale invariant: at small loads the floor alone decided, so a solve reported
success with a short step (loads 1e-7 to 1e-9) or with zero velocity at
iteration 0 (1e-10 and below), and a warm-started viscoelastic step was
accepted unchanged once its residual fell below 1e-11. The floor is now
``c·S``, with ``S`` the residual of the problem at rest (zero velocity and
pressure, the wall datum in place, the stress history in the fields) and
``c = min(1e-9, rtol)``; a user's ``snes_atol``, zero included, is absolute
and wins.

A linear problem must therefore give the same answer, divided by its load,
at every load.
"""
import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = pytest.mark.tier_b


@pytest.fixture(autouse=True)
def _reset():
    uw.reset_default_model()
    yield
    uw.reset_default_model()


_COUNT = [0]


def _annulus_stokes(mesh, load, datum=None, tolerance=None, options=None):
    """A no-slip inner wall and rotated free slip on the outer wall of an
    annulus, driven by ``load * r_hat cos(2 theta)`` and, if given, a wall-normal
    datum ``datum * cos(2 theta)`` on the outer wall (no net flux)."""
    _COUNT[0] += 1
    k = _COUNT[0]
    x, y = mesh.X
    v = uw.discretisation.MeshVariable(f"V{k}", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable(f"P{k}", mesh, 1, degree=1)
    st = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    st.constitutive_model = uw.constitutive_models.ViscousFlowModel
    st.constitutive_model.Parameters.shear_viscosity_0 = 1
    st.petsc_use_pressure_nullspace = True
    r = sympy.sqrt(x**2 + y**2)
    th = sympy.atan2(y, x)
    st.bodyforce = load * sympy.Matrix([x / r, y / r]) * sympy.cos(2 * th)
    st.add_dirichlet_bc((0.0, 0.0), "Lower")
    st.add_rotated_freeslip_bc(0.0 if datum is None else datum * sympy.cos(2 * th), "Upper")
    if tolerance is not None:
        st.tolerance = tolerance
    for key, val in (options or {}).items():
        st.petsc_options[key] = val
    return st, v


def _velocity(v):
    """This rank's nodal values. Comparisons go through ``_rel``, which sums
    over every rank, so each rank takes the same decision."""
    return np.asarray(v.array).ravel().copy()


@pytest.fixture(scope="module")
def annulus():
    return uw.meshing.Annulus(radiusOuter=1.0, radiusInner=0.5, cellSize=0.15)


def _rel(a, b):
    """Relative L2 difference over every rank's values (collective)."""
    num = uw.mpi.comm.allreduce(float(np.sum((a - b) ** 2)), uw.MPI.SUM)
    den = uw.mpi.comm.allreduce(float(np.sum(b**2)), uw.MPI.SUM)
    return np.sqrt(num / den)


def _all_zero(u):
    """True on every rank when every rank's values are zero (collective)."""
    return uw.mpi.comm.allreduce(bool(np.all(u == 0.0)), uw.MPI.LAND)


@pytest.mark.level_2
def test_annulus_answer_scales_with_the_load(annulus):
    """Loads 1e-14 to 1e6: the same answer, divided by the load, every time,
    each a converged solve that took a step."""
    ref = None
    for load in (1.0, 1.0e-6, 1.0e-10, 1.0e-14, 1.0e3, 1.0e6):
        st, v = _annulus_stokes(annulus, load)
        st.solve()
        info = st._rotated_freeslip_info
        u = _velocity(v) / load
        if ref is None:
            ref = u
        assert st.solve_report.converged, load
        assert info["nonlinear_iterations"] >= 1, load
        assert _rel(u, ref) < 1.0e-8, (load, _rel(u, ref))


@pytest.mark.level_2
def test_user_snes_atol_is_absolute_and_wins(annulus):
    """A user's ``snes_atol`` is used as given: a large one accepts the zero
    guess at once, whatever the load, and an explicit zero is a zero floor."""
    st, v = _annulus_stokes(annulus, 1.0, options={"snes_atol": 1.0e3})
    st.solve()
    info = st._rotated_freeslip_info
    assert info["converged"] and info["nonlinear_iterations"] == 0
    assert info["atol_floor"] == 1.0e3

    st, v = _annulus_stokes(annulus, 1.0e-12, options={"snes_atol": 0.0})
    st.solve()
    info = st._rotated_freeslip_info
    assert info["atol_floor"] == 0.0
    assert info["converged"] and info["nonlinear_iterations"] >= 1


@pytest.mark.level_2
def test_default_floor_is_relative_to_the_rest_state(annulus):
    """With no user ``snes_atol`` the floor is ``min(1e-9, rtol)`` times the
    rest-state scale, reported with it. At load 1e-12 the residual at rest is
    about 1e-13, far below the old fixed floor of 1e-11: the solve must still
    take a step and leave a non-zero answer."""
    st, v = _annulus_stokes(annulus, 1.0e-12)
    st.solve()
    info = st._rotated_freeslip_info
    assert info["converged"]
    assert info["nonlinear_iterations"] >= 1
    assert not _all_zero(_velocity(v))
    S = info["floor_scale"]
    assert S > 0.0
    # abs=0: the floor is about 1e-22 here, which approx's default absolute
    # tolerance (1e-12) would accept whatever its value
    assert info["atol_floor"] == pytest.approx(
        min(1.0e-9, float(st.tolerance)) * S, rel=1.0e-12, abs=0.0)


@pytest.mark.level_2
def test_a_tight_tolerance_is_honoured(annulus):
    """At tolerance 1e-10 the cold solve ends within about 2 * tol * S: the
    floor does not loosen a tolerance tighter than its own constant. At load
    1e-3, S is about 1e-4, so 2 * tol * S is about 1e-14, below any fixed floor
    of 1e-11."""
    tol = 1.0e-10
    st, v = _annulus_stokes(annulus, 1.0e-3, tolerance=tol)
    st.solve()
    info = st._rotated_freeslip_info
    assert info["converged"]
    S = info["ref"]
    assert info["rnorm"] <= 2.0 * tol * S, (info["rnorm"], 2.0 * tol * S)
    # the floor's constant is the tolerance here, not 1e-9
    assert info["atol_floor"] == pytest.approx(tol * info["floor_scale"],
                                               rel=1.0e-12, abs=0.0)


@pytest.mark.level_2
def test_rest_state_converges_with_no_iterations(annulus):
    """No load and no datum: converged at once, a zero field, no NaN."""
    st, v = _annulus_stokes(annulus, 0.0)
    st.solve()
    info = st._rotated_freeslip_info
    u = _velocity(v)
    assert info["converged"]
    assert info["nonlinear_iterations"] == 0
    assert uw.mpi.comm.allreduce(bool(np.all(np.isfinite(u))), uw.MPI.LAND)
    assert _all_zero(u)
    assert np.isfinite(info["rnorm"])


@pytest.mark.level_2
def test_warm_start_with_a_datum_scales_with_the_datum(annulus):
    """A problem driven by its wall datum alone, warm-started from the
    solution for a nearby datum: the warm solve's answer, divided by the datum
    scale, is the same at scales 1 and 1e-9."""
    answers, scales = [], []
    for scale in (1.0, 1.0e-9):
        st, v = _annulus_stokes(annulus, 0.0, datum=0.1 * scale)
        st.solve()
        st2, v2 = _annulus_stokes(annulus, 0.0, datum=0.11 * scale)
        v2.array[...] = v.array[...]
        st2.solve(zero_init_guess=False)
        info = st2._rotated_freeslip_info
        assert info["converged"], scale
        assert info["nonlinear_iterations"] >= 1, scale
        # the floor's scale includes the datum: the residual at rest with the
        # datum imposed, which is the cold solve's reference for the same datum
        # (about 8 times this warm start's own r0)
        cold, _ = _annulus_stokes(annulus, 0.0, datum=0.11 * scale)
        cold.solve()
        scales.append((info.get("floor_scale"), cold._rotated_freeslip_info["ref"],
                       info["ref"]))
        answers.append(_velocity(v2) / scale)
    assert _rel(answers[1], answers[0]) < 1.0e-8, _rel(answers[1], answers[0])
    for S_warm, S_cold, ref_warm in scales:
        assert S_warm == pytest.approx(S_cold, rel=1.0e-3), (S_warm, S_cold, ref_warm)


def _maxwell_fault_slip(scale, dt=0.05, steps=30):
    """The #1423 repro: a Maxwell host (G = 1, eta = 1000) with a viscous split
    fault (eta_f = 0.5) under a held shear load. Linear, so slip/scale must not
    depend on the scale. Returns slip/scale at the fault centre per step."""
    from underworld3.utilities import fault_contact as FC

    uw.reset_default_model()
    base = uw.meshing.UnstructuredSimplexBox(minCoords=(-2.0, -1.0), maxCoords=(2.0, 1.0),
                                             cellSize=0.25, regular=False, qdegree=3,
                                             refinement=1)
    mesh = base.add_fault(("Fault", np.array([[-0.5, 0.0], [0.5, 0.0]])))
    v = uw.discretisation.MeshVariable("U", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable("P", mesh, 1, degree=0, continuous=False)
    history = uw.systems.ddt.EulerianSUPG(mesh, sympy.Matrix.zeros(2, 2), v.sym,
                                          vtype=uw.VarType.SYM_TENSOR, degree=1,
                                          continuous=False, order=1, smoothing=0.0,
                                          transport_on_update=False)
    st = uw.systems.Stokes(mesh, velocityField=v, pressureField=p, DFDt=history)
    st.constitutive_model = uw.constitutive_models.ViscoElasticPlasticFlowModel(
        st.Unknowns, order=1)
    st.constitutive_model.Parameters.shear_viscosity_0 = 1000.0
    st.constitutive_model.Parameters.shear_modulus = 1.0
    st.constitutive_model.Parameters.dt_elastic = dt
    ts, tn = 0.0118 * scale, 0.02 * scale
    st.add_natural_bc(-sympy.Matrix([[ts, -tn]]), "Top")
    st.add_natural_bc(-sympy.Matrix([[tn, -ts]]), "Left")
    st.add_natural_bc(-sympy.Matrix([[-tn, ts]]), "Right")
    st.add_dirichlet_bc((0.0, 0.0), "Bottom")
    st.add_fault_bc(0.5, "Fault")
    slip, out = 0.0, []
    for k in range(steps):
        st.solve(timestep=dt, zero_init_guess=(k == 0))
        info = st._rotated_freeslip_info
        # gathered: the pairs are rank-local, and a rank without any would
        # raise at the argmin while the others wait in the next solve
        c, j, n = FC.fault_pair_jumps(st, "Fault", info, gather=True)
        tangent = np.column_stack([-n[:, 1], n[:, 0]])
        V = np.einsum("ij,ij->i", j, tangent)[np.argmin(np.abs(c[:, 0]))]
        slip += V * dt
        out.append((slip / scale, info["nonlinear_iterations"], info["converged"],
                    info["rnorm0"], info.get("floor_scale")))
    return out


@pytest.mark.level_3
def test_maxwell_fault_steps_scale_with_the_load():
    """30 warm-started viscoelastic steps at loads 1 and 1e-6: the same slip,
    divided by the load, and the same iteration count at every step."""
    a = _maxwell_fault_slip(1.0)
    b = _maxwell_fault_slip(1.0e-6)
    for k, ((s1, i1, ok1, _, _), (s2, i2, ok2, _, _)) in enumerate(zip(a, b)):
        assert ok1 and ok2, k
        assert i1 == i2, (k, i1, i2)
        assert abs(s2 - s1) <= 1.0e-8 * abs(s1), (k, s1, s2)


@pytest.mark.level_3
def test_steady_viscoelastic_steps_are_still_solved():
    """Warm-started viscoelastic steps run into steady creep (dt = 0.5), where
    each step's own starting residual falls to about 2e-8 of the residual at
    rest. Every step must still take a Newton step: the floor is measured
    against the residual at rest (with the stress history in place), not the
    step's own small r0, and its constant is small enough to leave such a step
    to the tolerance."""
    out = _maxwell_fault_slip(1.0, dt=0.5, steps=15)
    S0 = out[0][4]
    for k, (_, its, ok, r0, S) in enumerate(out):
        assert ok, k
        assert its >= 1, (k, its, r0 / S)
        # the scale on a warm step is the residual at rest, which stays near
        # the cold step's (1.5e-2 to 1.7e-2 here), not the step's own r0
        assert S >= 0.5 * S0, (k, S, S0, r0)
    # the run reaches the regime this test is about
    assert out[-1][3] / out[-1][4] < 1.0e-6, out[-1][3] / out[-1][4]
