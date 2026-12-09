"""A 3-D boundary-flux recovery refusal is raised on every rank (#1360).

The 3-D boundary-flux recovery behind ``boundary_normal_traction`` refuses a
wall it cannot take (quadrilateral facets, a trace that is not P1 or complete
P2) facet by facet. The refusal was raised there, before the recovery's gather,
so only the ranks holding the wall's facets raised. A rank holding none waited
in the gather, or in the bcast after it, and the job hung: confirmed at np 2
and 3 on development, on the hex box below. The refusal now goes to rank 0 with
the gather, and the bcast raises the lowest rank's on every rank.

The recovery's node list made the same kind of refusal one step earlier: a
face carrying several interpolation nodes (Q3 on hexahedra, P4 on
tetrahedra), which only the ranks holding the wall saw. Whether any rank holds
one is now agreed on the reduction that runs there, and every rank raises.

Both cases need a rank holding none of the Left wall, which np 2 gives (CI
runs the file at np 2).

Run: mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_1364_boundary_flux_refusal_reaches_every_rank_parallel.py
"""
import pytest
import sympy

import underworld3 as uw

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_2, pytest.mark.tier_b,
              pytest.mark.timeout(180)]


def _hex_box_with_a_rank_off_the_left_wall(cells_along_x, length):
    mesh = uw.meshing.StructuredQuadBox(elementRes=(cells_along_x, 2, 2),
                                        minCoords=(0.0, 0.0, 0.0),
                                        maxCoords=(length, 1.0, 1.0))
    label = mesh.dm.getLabel("Left")
    held = sum(label.getStratumSize(int(v)) for v in label.getValueIS().getIndices())
    held = uw.mpi.comm.allgather(held)
    assert 0 in held, f"fixture: every rank holds Left points {held}; the case needs one that holds none"
    return mesh


def test_a_hex_wall_is_refused_on_every_rank_with_a_rank_off_the_wall():
    mesh = _hex_box_with_a_rank_off_the_left_wall(12, 6.0)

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


def test_a_face_with_several_nodes_is_refused_on_every_rank_with_a_rank_off_the_wall():
    mesh = _hex_box_with_a_rank_off_the_left_wall(12, 6.0)
    T = uw.discretisation.MeshVariable("T1364", mesh, 1, degree=3)
    poisson = uw.systems.Poisson(mesh, u_Field=T)
    poisson.constitutive_model = uw.constitutive_models.DiffusionModel
    poisson.constitutive_model.Parameters.diffusivity = 1.0
    poisson.f = 1.0
    poisson.add_dirichlet_bc(0.0, "Left")
    poisson.add_dirichlet_bc(1.0, "Right")
    poisson.solve()

    with pytest.raises(NotImplementedError, match="more than one interpolation node"):
        poisson.boundary_flux("Left")
