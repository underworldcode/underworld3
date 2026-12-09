"""A 3-D boundary-flux recovery refusal is raised on every rank (#1360).

The 3-D boundary-flux recovery behind ``boundary_normal_traction`` refuses a
wall it cannot take (quadrilateral facets, a trace that is not P1 or complete
P2) facet by facet. The refusal was raised there, before the recovery's gather,
so only the ranks holding the wall's facets raised. A rank holding none waited
in the gather, or in the bcast after it, and the job hung: confirmed at np 2
and 3 on development, on the hex box below. The refusal now goes to rank 0 with
the gather, and the bcast raises the lowest rank's on every rank.

Run: mpirun -n 3 python -m pytest --with-mpi tests/parallel/test_1364_boundary_flux_refusal_reaches_every_rank_parallel.py
"""
import pytest
import sympy

import underworld3 as uw

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_2, pytest.mark.tier_b,
              pytest.mark.timeout(180)]


def test_a_hex_wall_is_refused_on_every_rank_with_a_rank_off_the_wall():
    mesh = uw.meshing.StructuredQuadBox(elementRes=(12, 2, 2), minCoords=(0.0, 0.0, 0.0),
                                        maxCoords=(6.0, 1.0, 1.0))
    label = mesh.dm.getLabel("Left")
    held = 0
    if label is not None:
        held = sum(label.getStratumSize(int(v)) for v in label.getValueIS().getIndices())
    held = uw.mpi.comm.allgather(held)
    assert 0 in held, f"fixture: every rank holds Left points {held}; the case needs one that holds none"

    v = uw.discretisation.MeshVariable("V1364", mesh, 3, degree=2)
    p = uw.discretisation.MeshVariable("P1364", mesh, 1, degree=1)
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.constitutive_model.Parameters.shear_viscosity_0 = 1.0
    x = mesh.X[0]
    stokes.bodyforce = sympy.Matrix([[0.0, 0.0, sympy.cos(sympy.pi * x)]])
    for wall in ("Left", "Right", "Top", "Front", "Back"):
        stokes.add_rotated_freeslip_bc(0, wall)
    stokes.add_dirichlet_bc((0.0, 0.0, 0.0), "Bottom")
    stokes.petsc_options["snes_type"] = "ksponly"
    stokes.solve()

    with pytest.raises(NotImplementedError, match="requires triangular facets"):
        stokes.boundary_normal_traction("Left")
