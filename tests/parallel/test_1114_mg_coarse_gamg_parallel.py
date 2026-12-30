"""GAMG as the coarse-level solve of the geometric multigrid, asked for (#901).

For a coarsest mesh too large for every rank to factor, the coarse level can be
solved by GAMG instead of the gathered LU: ``set_custom_fmg(...,
coarse_solve="gamg")``. It is never a default and never automatic, so nothing
else exercises it. This test keeps it from rotting, on the rotated route (an
annulus with rotated free slip on both walls, where the rigid-body near-null
space is carried into the wall frame) and on the standard route (a no-slip
Stokes box). Contract: the live coarse PC is the GAMG solve; the answer is the
gathered LU's, solved in the same run, to 1e-8; and GAMG costs no more velocity
or Schur iterations than that same-run gathered LU, give or take ITS_SLACK. The
counts move with the partition (Schur 9 or 10 on the rotated route and 15 to 17 on
the standard one, np 2 to 8 on a Linux workstation), so a fixed ceiling pinned at
some rank counts failed at others; GAMG and the gathered LU took the same counts
at np 2, 3, 4, 6 and 8 there. A coarse solve that weakened the multigrid shows as
extra outer iterations against the exact coarse solve on the same partition.

The recorded answer is a baseline, held to 1e-7. At solver tolerance 1e-6 the
answer itself moves with the partition and the host: the standard box's gathered
LU is 7.9e-9 from it at np 1 (a laptop, Apple M4 Max) and 1.2e-8 and 1.5e-8 at np 2 and 4 (CI's
environment on an HPC cluster), where GAMG and LU in one run agree to 4.5e-11 or better.
That agreement is the two solves stopping well past the tolerance, not a
guarantee: a Schur solve that stops one iteration earlier (tolerance 3e-6 on
the rotated route) moves them 2.4e-9 apart. The same-run bound is 1e-8; a
coarse solve that changed the problem solved would miss it by far more.
The annulus is a gmsh mesh, so the baseline is gated on the mesh's fingerprint;
the same-run comparison holds on any mesh.

    mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_1114_mg_coarse_gamg_parallel.py
"""
import numpy as np
import pytest
import sympy

import underworld3 as uw
from underworld3.utilities import custom_mg

from serial_reference import mesh_fingerprint

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_2, pytest.mark.tier_b,
              pytest.mark.timeout(600)]

# The gathered-LU answer at np 2 (redundant LU; on the rotated route the SVD
# coarse solve gave it too) and the mesh's fingerprint (owned cells, volume).
# GAMG against the same run's gathered LU, and against the baseline:
CASES = {
    "rotated": {"vrms": 4.7900648436, "fingerprint": (640, 2.3561872025)},
    "standard": {"vrms": 1.597852740266e-01, "fingerprint": (512, 1.0)},
}
SAME_RUN_RTOL = 1.0e-8
# (velocity, Schur) iterations GAMG may take beyond the same run's gathered LU: equal
# at every rank count measured; one Schur iteration of room for another platform.
ITS_SLACK = (0, 1)
BASELINE_RTOL = 1.0e-7


def _vrms(mesh, v):
    vol = float(uw.maths.Integral(mesh, sympy.Integer(1)).evaluate())
    return float(np.sqrt(uw.maths.Integral(mesh, v.sym.dot(v.sym)).evaluate() / vol))


def _iterations(route, stokes):
    """(velocity, Schur) iterations of the last solve; asserts it converged."""
    if route == "rotated":
        info = stokes._rotated_freeslip_info
        assert info["converged"], info
        return (info["vel_its_last"][-1], info["pres_its_last"][-1])
    assert stokes.snes.getConvergedReason() > 0
    vel_ksp, pres_ksp = stokes.snes.getKSP().getPC().getFieldSplitSubKSP()
    return (vel_ksp.getIterationNumber(), pres_ksp.getIterationNumber())


def _stokes(route, coarse_solve):
    if route == "rotated":
        mesh = uw.meshing.Annulus(radiusOuter=1.0, radiusInner=0.5, cellSize=0.4,
                                  refinement=2, qdegree=3)
    else:
        mesh = uw.meshing.UnstructuredSimplexBox(
            minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=0.25, refinement=2,
            regular=True, qdegree=3)
    tag = f"{route}{coarse_solve}"
    v = uw.discretisation.MeshVariable(f"V1114{tag}", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable(f"P1114{tag}", mesh, 1, degree=1)
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.constitutive_model.Parameters.shear_viscosity_0 = 1.0
    X = mesh.X
    if route == "rotated":
        r = sympy.sqrt(X[0] ** 2 + X[1] ** 2)
        th = sympy.atan2(X[1], X[0])
        stokes.bodyforce = (1.0e3 * sympy.cos(4 * th) * sympy.sin(sympy.pi * (r - 0.5) / 0.5)
                            * sympy.Matrix([X[0] / r, X[1] / r]))
        for wall in ("Lower", "Upper"):
            stokes.add_rotated_freeslip_bc(0, wall)
    else:
        stokes.bodyforce = sympy.Matrix(
            [0, 1.0e2 * sympy.sin(sympy.pi * X[0]) * sympy.sin(sympy.pi * X[1])])
        for wall in ("Bottom", "Top", "Left", "Right"):
            stokes.add_dirichlet_bc((0.0, 0.0), wall)
    stokes.petsc_use_pressure_nullspace = True
    stokes.tolerance = 1.0e-6
    custom_mg.set_custom_fmg(stokes, mesh._coarse_level_meshes()[:-1], field_id=0,
                             coarse_solve=coarse_solve)
    return mesh, v, stokes


@pytest.mark.parametrize("route", ["rotated", "standard"])
def test_gamg_on_the_coarse_level_when_asked_for(monkeypatch, route):
    seen = {}
    configure = custom_mg._configure_pcmg

    def configure_seen(pc, Ps, **kw):
        out = configure(pc, Ps, **kw)
        seen["pc"] = pc
        return out

    monkeypatch.setattr(custom_mg, "_configure_pcmg", configure_seen)
    case = CASES[route]
    mesh, v, stokes = _stokes(route, "gamg")
    stokes.solve(zero_init_guess=True)

    coarse_pc = seen["pc"].getMGCoarseSolve().getPC()
    assert coarse_pc.getType() == "python"
    assert isinstance(coarse_pc.getPythonContext(), custom_mg.GamgCoarseSolve)
    if route == "rotated":
        assert stokes._rotated_freeslip_info["coarse_solve"] == "gamg"
    its = _iterations(route, stokes)
    vrms = _vrms(mesh, v)

    # the gathered LU on the same mesh and partition, in this run
    lu_mesh, lu_v, lu_stokes = _stokes(route, None)
    assert mesh_fingerprint(lu_mesh) == mesh_fingerprint(mesh)
    lu_stokes.solve(zero_init_guess=True)
    vrms_lu = _vrms(lu_mesh, lu_v)
    its_lu = _iterations(route, lu_stokes)
    # GAMG on the coarse level costs no more outer iterations than the exact
    # (gathered LU) coarse solve on the same mesh and partition, give or take
    # ITS_SLACK.
    for k, name in enumerate(("velocity", "Schur")):
        assert its[k] <= its_lu[k] + ITS_SLACK[k], (name, its, its_lu)
    assert abs(vrms - vrms_lu) <= SAME_RUN_RTOL * vrms_lu, (vrms, vrms_lu)

    cells, volume = mesh_fingerprint(mesh)
    if cells != case["fingerprint"][0] or abs(volume - case["fingerprint"][1]) > 1.0e-9:
        pytest.skip(f"this host built a different mesh ({cells}, {volume:.10f}; "
                    f"recorded {case['fingerprint']}): the recorded answer does not apply")
    assert abs(vrms - case["vrms"]) <= BASELINE_RTOL * case["vrms"], vrms
