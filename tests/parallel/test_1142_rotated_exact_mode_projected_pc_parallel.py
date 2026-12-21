"""The exact-rotation projection in the rotated velocity preconditioner, in parallel (#963).

At np 2 the inner velocity solve of test_1064's analytic-normal annulus stalled under
some OpenBLAS kernels until the job was killed; the projection fixes that (the serial
file, tests/test_1142_rotated_exact_mode_projected_pc.py, carries the forced-kernel
check). Since #1168 a given normal no longer sets the constraint direction, so that
wrapped annulus has no exact mode any more; the exact mode is the factory annulus's
declared rotation on its own two refinements, as in the serial file. Here, on every
rank:

- one mode is projected, the inner velocity solve converges in a few cycles, and the
  outer solve converges;
- destroying the solve's workspace destroys the multigrid the projection wraps. In
  parallel petsc4py defers the destruction of a dropped reference, and before the fix
  the whole hierarchy outlived every solve: 533 to 1106 MB over 31 adjoint solves at
  np 2, against 535 to 551 MB without the projection (a Linux workstation, on 108f9dee).

    mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_1142_rotated_exact_mode_projected_pc_parallel.py
"""
import numpy as np
import pytest
import sympy

import underworld3 as uw
from underworld3.utilities import custom_mg, rotated_bc

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_2, pytest.mark.tier_b,
              pytest.mark.timeout(300)]

RI, RO = 0.5, 1.0


def _velocity_projection(ctx):
    """The projection wrapping the velocity multigrid. Asserted to be a python PC first,
    so a solve that installed no projection fails here, not in getPythonContext()."""
    pc = ctx["pc"].getFieldSplitSubKSP()[0].getPC()
    assert pc.getType() == "python", (
        f"the velocity sub-PC is {pc.getType()!r}, not the python projection: "
        "no exact mode was projected")
    return pc.getPythonContext()


def test_the_projection_holds_and_is_released_on_every_rank():
    fine = uw.meshing.Annulus(radiusInner=RI, radiusOuter=RO, cellSize=0.2,
                              refinement=2, qdegree=3)
    coarse = fine._coarse_level_meshes()[:-1]
    x, y = fine.X
    r = sympy.sqrt(x ** 2 + y ** 2)
    th = sympy.atan2(y, x)
    v = uw.discretisation.MeshVariable("Vp", fine, 2, degree=2, continuous=True)
    p = uw.discretisation.MeshVariable("Pp", fine, 1, degree=1, continuous=True)
    s = uw.systems.Stokes(fine, velocityField=v, pressureField=p)
    s.constitutive_model = uw.constitutive_models.ViscousFlowModel
    s.constitutive_model.Parameters.shear_viscosity_0 = 1.0
    s.bodyforce = sympy.Matrix([[x / r * sympy.cos(4 * th) * (r - RI) * (RO - r) * 40.0,
                                 y / r * sympy.cos(4 * th) * (r - RI) * (RO - r) * 40.0]])
    s.add_rotated_freeslip_bc(0, "Lower")
    s.add_rotated_freeslip_bc(0, "Upper")
    s.tolerance = 1e-9
    s.saddle_preconditioner = 1.0
    s.petsc_use_pressure_nullspace = True
    s.petsc_options["snes_type"] = "ksponly"
    custom_mg.set_custom_fmg(s, coarse, builder="barycentric", field_id=0)
    s.solve()
    info = s._rotated_freeslip_info
    solved = uw.mpi.comm.allgather((info["ksp_reason"] > 0, info["projected_null_modes"],
                                    max(info["vel_its_last"]) <= 10))

    ctx = s._rotated_linear_cache["ctx"]
    inner = _velocity_projection(ctx).inner
    rotated_bc._destroy_rotated_ksp_ctx(ctx)
    released = uw.mpi.comm.allgather(not inner.handle)

    assert set(solved) == {(True, 1, True)}, (solved, info["vel_its_last"])
    assert all(released), released
