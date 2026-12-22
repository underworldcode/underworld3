"""A frictionless split-node fault in a Maxwell host stops slipping once its load is held (#1314).

A shear load held on a box with a frictionless fault: the slip at the fault centre is
the elastic crack's, reached in the first step, and after it the host only creeps
(Maxwell time 1000, so about 1e-4 of the slip over the interval). The slip at the end
of the interval is therefore the same at any time step: the reporter's criterion.

With the stress history carried on a continuous P1 grid (the default on a faulted mesh
until this fix), the history's projection drops the part of each step's stress that a
continuous field cannot hold, and the next step makes it again by slipping: a fixed
slip per step, whatever the step. Measured on this fixture: the slip grew by 17 % over
four steps of 0.05 and by 29 % over eight steps of 0.025, while a discontinuous history
grew by 1.5e-4 and 1.75e-4 and ended at the same slip to seven digits at both steps.
"""
import numpy as np
import pytest
import sympy

import underworld3 as uw
from underworld3.utilities import fault_contact

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b]

G, ETA, TAU_S, TAU_N = 1.0, 1000.0, 0.0118, 0.02
HELD_FOR = 0.2


@pytest.fixture(autouse=True)
def _reset():
    uw.reset_default_model()
    yield
    uw.reset_default_model()


def _centre_slip_after(dt, history=None):
    """Slip at the fault centre: after the first step, and after HELD_FOR."""
    base = uw.meshing.UnstructuredSimplexBox(minCoords=(-2.0, -1.0), maxCoords=(2.0, 1.0),
                                             cellSize=0.25, regular=False, qdegree=3,
                                             refinement=1)
    mesh = base.add_fault(("Fault", np.array([[-0.5, 0.0], [0.5, 0.0]])))
    v = uw.discretisation.MeshVariable("U", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable("P", mesh, 1, degree=0, continuous=False)
    dfdt = history(mesh, v) if history is not None else None
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p, DFDt=dfdt)
    stokes.constitutive_model = uw.constitutive_models.ViscoElasticPlasticFlowModel(
        stokes.Unknowns, order=1)
    params = stokes.constitutive_model.Parameters
    params.shear_viscosity_0 = ETA
    params.shear_modulus = G
    params.dt_elastic = dt
    stokes.tolerance = 1.0e-8
    stokes.add_natural_bc(-sympy.Matrix([[TAU_S, -TAU_N]]), "Top")
    stokes.add_natural_bc(-sympy.Matrix([[TAU_N, -TAU_S]]), "Left")
    stokes.add_natural_bc(-sympy.Matrix([[-TAU_N, TAU_S]]), "Right")
    stokes.add_dirichlet_bc((0.0, 0.0), "Bottom")
    stokes.add_fault_bc(0, "Fault")

    slip, first = 0.0, None
    for step in range(int(round(HELD_FOR / dt))):
        stokes.solve(timestep=dt, zero_init_guess=(step == 0))
        info = stokes._rotated_freeslip_info
        assert info["converged"]
        coords, jumps, normals = fault_contact.fault_pair_jumps(stokes, "Fault", info)
        tangents = np.column_stack([-normals[:, 1], normals[:, 0]])
        rate = np.einsum("ij,ij->i", jumps, tangents)[np.argmin(np.abs(coords[:, 0]))]
        slip += rate * dt
        first = slip if first is None else first
    return first, slip


def _discontinuous_history(mesh, v):
    return uw.systems.ddt.EulerianSUPG(
        mesh, sympy.Matrix.zeros(2, 2), v.sym, vtype=uw.VarType.SYM_TENSOR,
        degree=v.degree - 1, continuous=False, order=1, smoothing=0.0,
        transport_on_update=False)


# "discontinuous" is a control: the store passed in by hand, which held the slip
# before the default did
@pytest.mark.parametrize("history", [None, _discontinuous_history],
                         ids=["default", "discontinuous-control"])
def test_the_held_slip_does_not_depend_on_the_time_step(history):
    first_coarse, coarse = _centre_slip_after(0.05, history)
    first_fine, fine = _centre_slip_after(0.025, history)
    # after the first step the host only creeps: about 1.5e-4 of the slip here
    assert abs(coarse - first_coarse) / first_coarse < 1.0e-3
    assert abs(fine - first_fine) / first_fine < 1.0e-3
    # and the slip at the end of the interval is the same at both steps
    assert abs(coarse - fine) / fine < 1.0e-4


# Under a held traction the stress in a homogeneous incompressible Maxwell host is
# the same at every step, so the slip follows the exact creep law,
# s(t) = s0 (1 + t / tau) with tau = eta / G: V / s = 1 / (tau + t) at every point,
# and a first-order step reproduces it exactly once the stress is steady. A store
# that dropped stress at each save would add slip of its own and break the ratio.
# Here tau = 1, so the creep is as large as the elastic slip over the interval, on
# an inclined fault off the centre of the box.

@pytest.mark.parametrize("dt", [0.1, 0.05])
def test_the_slip_follows_the_exact_maxwell_creep_law(dt):
    tau, held_for = 1.0, 0.4
    base = uw.meshing.UnstructuredSimplexBox(minCoords=(-2.0, -1.0), maxCoords=(2.0, 1.0),
                                             cellSize=0.25, regular=False, qdegree=3)
    tips = np.array([[-0.9, -0.35], [0.3, 0.25]])
    mesh = base.add_fault(("Fault", tips))
    v = uw.discretisation.MeshVariable("U", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable("P", mesh, 1, degree=0, continuous=False)
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    stokes.constitutive_model = uw.constitutive_models.ViscoElasticPlasticFlowModel(
        stokes.Unknowns, order=1)
    params = stokes.constitutive_model.Parameters
    params.shear_viscosity_0 = tau * G
    params.shear_modulus = G
    params.dt_elastic = dt
    stokes.tolerance = 1.0e-8
    stokes.add_natural_bc(-sympy.Matrix([[TAU_S, -TAU_N]]), "Top")
    stokes.add_natural_bc(-sympy.Matrix([[TAU_N, -TAU_S]]), "Left")
    stokes.add_natural_bc(-sympy.Matrix([[-TAU_N, TAU_S]]), "Right")
    stokes.add_dirichlet_bc((0.0, 0.0), "Bottom")
    stokes.add_fault_bc(0, "Fault")

    middle = tips.mean(axis=0)
    slip = 0.0
    steps = int(round(held_for / dt))
    for step in range(steps):
        stokes.solve(timestep=dt, zero_init_guess=(step == 0))
        info = stokes._rotated_freeslip_info
        assert info["converged"]
        coords, jumps, normals = fault_contact.fault_pair_jumps(stokes, "Fault", info)
        tangents = np.column_stack([-normals[:, 1], normals[:, 0]])
        here = np.argmin(np.linalg.norm(coords - middle, axis=1))
        rate = np.einsum("ij,ij->i", jumps, tangents)[here]
        slip += rate * dt
    # measured: 2e-9 at dt 0.1 and 8e-9 at 0.05 (the solve's tolerance is 1e-8);
    # the continuous store this replaced was off by 41 % and 46 %
    assert abs(rate / slip * (tau + steps * dt) - 1.0) < 1.0e-6


# The default does not transport the stress, so a faulted run is told when the
# material has moved half a cell diameter (the longest edge of the largest cell at
# the node) from where its stress was stored: the net displacement since the
# history was made.

def _faulted_shear():
    from test_1107_stress_history_fault_guard import faulted_box, ve_stokes
    return ve_stokes(faulted_box())            # simple shear, the largest speed 0.5


def test_material_moved_half_a_cell_off_the_store_is_noticed():
    stokes = _faulted_shear()                  # cells about 1/16 across: 0.05 a step
    with pytest.warns(RuntimeWarning, match="cell diameters since"):
        for _ in range(2):
            stokes.solve(timestep=0.1)


def test_material_that_stays_within_its_cell_is_not_noticed():
    import warnings
    stokes = _faulted_shear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(3):
            stokes.solve(timestep=1.0e-3)      # 5e-4 a step
    assert not [w for w in caught if "cell diameters since" in str(w.message)]


# A notice never stops a run. The count is held per velocity node, so a velocity
# whose local vector changes size (an adapted, remeshed or repartitioned mesh) starts
# the count again; here a count sized for another mesh stands in for that change.

def test_a_velocity_of_another_size_starts_the_count_again():
    stokes = _faulted_shear()
    stokes.solve(timestep=1.0e-3)
    stokes._net_displacement = np.zeros((3, 2))
    stokes.solve(timestep=1.0e-3)
    rows = stokes.u.vec.array.size // 2
    assert stokes._net_displacement.shape == (rows, 2)
    assert stokes._cell_at_the_nodes.shape == (rows,)


def test_the_notice_waits_when_no_step_is_recorded():
    stokes = _faulted_shear()
    stokes.solve(timestep=1.0e-3)
    held = stokes._net_displacement.copy()
    stokes.DFDt._dt = None
    stokes._notice_material_moved_off_the_store()
    assert np.array_equal(stokes._net_displacement, held)

