"""A collective evaluate is made on every rank, also by a rank with nothing to evaluate.

``uw.function.evaluate`` of an expression that reads a mesh variable is
collective (it synchronises the variables' vectors first). Two library callers
made it only on the ranks that had points:

- ``boundary_normal_traction_integral`` (rotated free-slip) under ``if
  owned_reactions.size:``. A rank owning no node on the wall skipped it and
  waited in the next broadcast while the others waited in the evaluate:
  confirmed at np 2 and 3 on development, a 6 x 1 box, the Left wall.
- ``AdvDiffusion._advective_rate`` (``estimate_dt()``, the "accuracy" basis) under
  ``if n:``, with the Clement gradient, which builds a scratch DM and is
  collective too. A rank holding no cells skipped both.

Both now make the calls on every rank, with an empty point set where a rank has
none, and only the local arithmetic depends on the points. The traction
integral also refused a vector ``fn`` from the evaluated values, on the ranks
holding wall nodes only, so the rank off the wall waited in the reduction; it
now refuses from ``fn`` itself, on every rank.

Run: mpirun -n 3 python -m pytest --with-mpi tests/parallel/test_1362_a_collective_evaluate_is_made_on_every_rank_parallel.py
"""
import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_2, pytest.mark.tier_b,
              pytest.mark.timeout(180)]


def _left_points_per_rank(mesh):
    label = mesh.dm.getLabel("Left")
    held = 0
    if label is not None:
        held = sum(label.getStratumSize(int(v)) for v in label.getValueIS().getIndices())
    return uw.mpi.comm.allgather(held)


def _box_stokes_with_a_rank_off_the_left_wall():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(6.0, 1.0),
                                             cellSize=0.1)
    held = _left_points_per_rank(mesh)
    assert 0 in held, f"fixture: every rank holds Left points {held}; the case needs one that holds none"
    v = uw.discretisation.MeshVariable("V1361", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable("P1361", mesh, 1, degree=1)
    T = uw.discretisation.MeshVariable("T1361", mesh, 1, degree=1)
    T.array[:, 0, 0] = 1.0 + T.coords[:, 1]
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.constitutive_model.Parameters.shear_viscosity_0 = 1.0
    x, y = mesh.X
    stokes.bodyforce = sympy.Matrix([[0.0, sympy.cos(sympy.pi * x)]])
    for wall in ("Left", "Right", "Top"):
        stokes.add_rotated_freeslip_bc(0, wall)
    stokes.add_dirichlet_bc((0.0, 0.0), "Bottom")
    stokes.petsc_options["snes_type"] = "ksponly"
    stokes.solve()
    return mesh, stokes, T


def test_the_traction_integral_of_a_mesh_variable_with_a_rank_off_the_wall():
    mesh, stokes, T = _box_stokes_with_a_rank_off_the_left_wall()
    y = mesh.X[1]
    # the same function, read from the mesh variable and written out: the
    # values agree, and every rank returns the same number
    from_variable = float(stokes.boundary_normal_traction_integral("Left", T.sym[0]))
    from_formula = float(stokes.boundary_normal_traction_integral("Left", 1.0 + y))
    assert from_variable == pytest.approx(from_formula, rel=1e-6)
    assert len(set(uw.mpi.comm.allgather(from_variable))) == 1


def test_a_vector_fn_is_refused_on_every_rank_with_a_rank_off_the_wall():
    # the refusal came from the evaluated values, on the ranks holding wall
    # nodes only, while the rank off the wall waited in the reduction
    mesh, stokes, T = _box_stokes_with_a_rank_off_the_left_wall()
    y = mesh.X[1]
    with pytest.raises(ValueError, match="must be a scalar"):
        stokes.boundary_normal_traction_integral("Left", sympy.Matrix([[y, y]]))


def test_the_accuracy_time_step_on_a_mesh_with_an_empty_rank():
    from empty_rank_fixtures import (cells_along_a_side_leaving_one_rank_empty,
                                     cells_per_rank, right_triangle_of_cells)

    if uw.mpi.size < 3:
        pytest.skip("at np 2 the fixture's cells are redistributed onto both ranks "
                    "(run at np 3 in scripts/test.sh)")
    size = uw.mpi.size
    mesh = uw.discretisation.Mesh(
        right_triangle_of_cells(cells_along_a_side_leaving_one_rank_empty(size), size - 1),
        degree=1, qdegree=3)
    assert 0 in cells_per_rank(mesh)
    u = uw.discretisation.MeshVariable("U1361", mesh, 1, degree=1)
    V = uw.discretisation.MeshVariable("W1361", mesh, 2, degree=1)
    u.array[:, 0, 0] = u.coords[:, 0]                 # grad u = (1, 0)
    V.array[:, 0, 0] = 2.0                            # u . grad u = 2 everywhere
    ad = uw.systems.AdvDiffusion(mesh, u_Field=u, V_fn=V.sym)
    ad.constitutive_model = uw.constitutive_models.DiffusionModel
    ad.constitutive_model.Parameters.diffusivity = 1.0
    # before any solve the "accuracy" basis takes the advective rate
    # max|V . grad u| = 2 and the field range 1: dt = 0.02 * 1 / 2
    assert float(ad.estimate_dt()) == pytest.approx(0.01, rel=1e-6)
