"""Parallel (MPI) test: ``pin_field_at_point`` must be collective.

Charter: no feature is complete if it only works at np = 1. A mesh vertex is
distributed — owned on one rank and ghosted on every rank that shares it — so a
rank-local nearest-vertex search pins one vertex per rank and silently solves a
different problem on each. The pin must instead:

  * select the same vertex on every rank (global minimum, ties broken on
    coordinates so a ghosted vertex cannot make the choice partition-dependent);
  * label it on every rank that holds it, owned or ghost, because residual and
    Jacobian assembly run on the rank owning the adjacent cells.

At np = 4 the centre vertex is the cross-point where all four subdomains meet,
so it is ghosted on every rank. At np = 6 it is held by only two ranks and the
others have no node there at all — which is why the pinned value must be read
from the globally gathered candidates rather than computed per rank.

Run:

    mpirun -n 2 python -m pytest test_1211_parallel_pin.py
    mpirun -n 4 python -m pytest test_1211_parallel_pin.py
    mpirun -n 6 python -m pytest test_1211_parallel_pin.py

Asserts, rank-collectively:
  1. The gathered set of labelled coordinates contains exactly one vertex,
     regardless of how many ranks hold it.
  2. Every rank converges.
  3. Every rank recovers the pinned value at that vertex.
"""

import numpy as np
import pytest
import sympy

import underworld3 as uw


pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_3, pytest.mark.tier_a]

comm = uw.mpi.comm
rank = uw.mpi.rank

PINNED_VALUE = 5.0
PIN_AT = (0.5, 0.5)


def test_parallel_pin_is_collective():
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(8, 8), minCoords=(0, 0), maxCoords=(1, 1), qdegree=4
    )
    u_s = uw.discretisation.MeshVariable("pin_u_s", mesh, 2, degree=2, continuous=True)
    p_t = uw.discretisation.MeshVariable("pin_p_t", mesh, 1, degree=1, continuous=True)
    p_f = uw.discretisation.MeshVariable("pin_p_f", mesh, 1, degree=1, continuous=True)

    # xi_inv = 0 removes the algebraic p_t term, leaving a genuine constant null
    # space that the pin resolves; without the pin the direct solve needed a
    # factorisation shift, which is no longer used (see the note at the solve).
    solver = uw.systems.TwoPhaseStokesDarcy(
        mesh, u_s, p_t, p_f,
        xi_inv=0.0, lambda_inv=0.0, e=0.0, pressure_mode="total",
    )
    solver.solid_model.Parameters.shear_viscosity_0 = 1.0
    solver.fluid_model.Parameters.permeability = 1.0

    solver.add_dirichlet_bc(sympy.Matrix([1.0, 0.0]), "Top", field_id=0)
    for boundary in ("Bottom", "Left", "Right"):
        solver.add_dirichlet_bc(sympy.Matrix([0.0, 0.0]), boundary, field_id=0)
    for boundary in ("Bottom", "Top", "Left", "Right"):
        solver.add_dirichlet_bc(sympy.Matrix([0.0]), boundary, field_id=2)

    label_name = solver.pin_field_at_point(field_id=1, value=PINNED_VALUE, at=PIN_AT)

    # How many local copies were labelled, and what the union looks like globally.
    label = mesh.dm.getLabel(label_name)
    label_value = mesh.boundaries[label_name].value
    section = mesh.dm.getCoordinateSection()
    coordinates = mesh.dm.getCoordinatesLocal()
    local_vertices = []
    for point in range(*section.getChart()):
        if label.getValue(point) != label_value:
            continue
        offset = section.getOffset(point)
        dof = section.getDof(point)
        local_vertices.append(
            tuple(float(v) for v in np.asarray(coordinates.array[offset : offset + dof]))
        )

    local_count = len(local_vertices)
    per_rank = comm.allgather(local_count)
    unique_vertices = sorted({v for chunk in comm.allgather(local_vertices) for v in chunk})

    # A direct factorisation is unreliable above one rank here. On a PETSc whose
    # MUMPS was built without MPI, PETSC_HAVE_MUMPS is still reported and the
    # factorisation corrupts memory: the solve converges and the rank then dies
    # in MatDestroy_MUMPS at SNES destroy. Reproduced with a stock AdvDiffusion
    # solve and with a bare SNES_MixedField, at np = 2, 3 and 4, so it is the
    # factorisation and not this solver. What this test is about is the pin, so
    # it takes the fully iterative preset the solver's docstring names as the
    # safe choice above one rank on such a build: 10/10 at np = 2 and np = 3,
    # against 3/5 with the direct solve on the machine where this was found.
    solver.solver_preset = "phys_mult_a11"
    solver.solve(zero_init_guess=True)

    coords = np.asarray(p_t.coords)
    values = np.asarray(p_t.array)[:, 0, 0]
    nearest = int(np.argmin(np.sum((coords - np.array(PIN_AT)) ** 2, axis=1)))

    # A rank that does not hold the pinned vertex has no node there, so its nearest
    # node is a different point carrying a different pressure. Take each rank''s
    # nearest candidate and keep the one that is actually at the pin.
    candidates = comm.allgather(
        (tuple(float(v) for v in coords[nearest]), float(values[nearest]))
    )
    pinned_coordinate, pinned_value = min(
        candidates,
        key=lambda candidate: sum((a - b) ** 2 for a, b in zip(candidate[0], PIN_AT)),
    )
    distance_to_pin = float(
        np.sqrt(sum((a - b) ** 2 for a, b in zip(pinned_coordinate, PIN_AT)))
    )

    uw.pprint(0, f"labelled points per rank: {per_rank}")
    uw.pprint(0, f"unique labelled vertices: {unique_vertices}")
    uw.pprint(0, f"rank {rank}: converged={int(solver.snes.getConvergedReason()) > 0}")
    uw.pprint(0, f"pinned vertex {pinned_coordinate} carries {pinned_value:.10f}")

    assert len(unique_vertices) == 1, (
        f"expected exactly one pinned vertex, found {len(unique_vertices)}: {unique_vertices}"
    )
    assert sum(per_rank) >= 1, "no rank labelled the vertex"
    assert int(solver.snes.getConvergedReason()) > 0, "solve did not converge"
    assert distance_to_pin < 1.0e-8, (
        f"nearest node {pinned_coordinate} is {distance_to_pin:g} from the pin at {PIN_AT}"
    )
    assert abs(pinned_value - PINNED_VALUE) < 1.0e-8, (
        f"pinned vertex recovered {pinned_value!r}, expected {PINNED_VALUE}"
    )
    uw.pprint(0, "PASS: pin is collective and identical on every rank")


def _faulted_box(cell_size=0.1):
    """A box cut along x = 0.5 between y = 0.1 and 0.9: two copies of each
    vertex on the seam, distinct points with identical coordinates."""
    base = uw.meshing.UnstructuredSimplexBox(
        minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=cell_size,
        regular=False, qdegree=2,
    )
    tips = np.array([[0.5, 0.9], [0.5, 0.1]])
    return base.add_fault(("Flt", tips))


def _vertices_by_owner(mesh):
    """A coordinate that carries more than one distinct vertex, and one that
    carries a single vertex, both agreed on every rank.

    Each rank counts the vertices it OWNS at each coordinate -- a ghost is the
    same vertex as its owner's -- so the summed count is the number of distinct
    vertices there, whichever rank holds which copy.
    """
    section = mesh.dm.getCoordinateSection()
    coordinates = mesh.dm.getCoordinatesLocal()
    frame = mesh.dm.getPointSF().getGraph()
    ghosts = set(int(point) for point in frame[1])
    owned = {}
    for point in range(*section.getChart()):
        if section.getDof(point) != mesh.dim:
            continue
        offset = section.getOffset(point)
        xyz = tuple(
            float(round(value, 10))
            for value in np.asarray(coordinates.array)[offset : offset + mesh.dim]
        )
        owned[xyz] = owned.get(xyz, 0) + (point not in ghosts)

    counts = {}
    for local in comm.allgather(owned):
        for xyz, n in local.items():
            counts[xyz] = counts.get(xyz, 0) + n
    coincident = sorted(xyz for xyz, n in counts.items() if n > 1)
    unique = sorted(xyz for xyz, n in counts.items() if n == 1)
    assert coincident, "the fault mesh has no duplicated vertex"
    assert unique, "the fault mesh has no plain vertex"
    return coincident[0], len(coincident), unique[0]


@pytest.mark.mpi(min_size=2)
def test_pinning_a_seam_vertex_is_refused_on_every_rank():
    """A pin on a split-node seam raises on every rank, and reserves no name.

    The seam leaves two distinct vertices at one coordinate. A rank that sees
    both copies locally counted two and refused; the count is of owned matches,
    summed over ranks, so the refusal does not depend on how the partitioner
    divided the seam. Nothing may be created before the refusal, so no rank is
    left holding a label the others do not have.
    """
    uw.reset_default_model()
    mesh = _faulted_box()
    coincident, n_coincident, plain = _vertices_by_owner(mesh)

    u_s = uw.discretisation.MeshVariable("seam_u_s", mesh, 2, degree=2, continuous=True)
    p_c = uw.discretisation.MeshVariable("seam_p_c", mesh, 1, degree=1, continuous=True)
    p_f = uw.discretisation.MeshVariable("seam_p_f", mesh, 1, degree=1, continuous=True)
    solver = uw.systems.TwoPhaseStokesDarcy(
        mesh, u_s, p_c, p_f, xi_inv=1.0, lambda_inv=1.0, pressure_mode="total"
    )

    name = "pin_on_the_seam"
    refused = 0
    try:
        solver.pin_field_at_point(
            field_id=2, value=1.0, at=coincident, label_name=name
        )
    except ValueError as error:
        refused = int("distinct vertices" in str(error))

    uw.pprint(
        0,
        f"{n_coincident} seam coordinate(s); pinning {coincident} "
        f"refused on {comm.allreduce(refused, op=uw.MPI.SUM)} of {comm.size} ranks",
    )
    assert comm.allreduce(refused, op=uw.MPI.MIN) == 1, "a rank did not refuse"
    assert name not in mesh.boundaries.__members__, "the refused pin left its label"

    # A vertex off the seam is pinned normally: the refusal is about the
    # coincidence, not about the pin.
    label = solver.pin_field_at_point(field_id=2, value=1.0, at=plain)
    assert comm.allreduce(int(bool(label)), op=uw.MPI.MIN) == 1
