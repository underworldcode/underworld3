r"""State at the integration points, on several ranks: what the serial test
cannot gate. Each cell's own points on cells that are not affine, the state
read back on the mesh rebuilt from its file (repartitioned), and a file that
is not there refused on every rank, not on rank 0 alone (it left the other
ranks waiting, 2026-12-11)."""

from pathlib import Path

import numpy as np
import pytest
import sympy

import underworld3 as uw
from underworld3.systems._integration_point_state import (
    IntegrationPointState, integration_points)

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_2, pytest.mark.tier_b,
              pytest.mark.timeout(300)]

ROUNDOFF = 1.0e-12


def _unit_cube_with_moved_vertices():
    mesh = uw.meshing.StructuredQuadBox(elementRes=(5, 5, 5), minCoords=(0.0, 0.0, 0.0),
                                        maxCoords=(1.0, 1.0, 1.0), qdegree=3)
    X = np.asarray(mesh.X.coords).copy()
    interior = np.all((X > 1.0e-9) & (X < 1.0 - 1.0e-9), axis=1)
    pattern = np.sin(37.0 * X[:, :1] + 11.0 * X[:, 1:2] * (1 + np.arange(3)) + 5.0 * X[:, -1:])
    mesh.deform(X + 0.01 * pattern * interior[:, None])
    return mesh


def test_every_point_reads_its_own_cell_on_every_rank():
    mesh = _unit_cube_with_moved_vertices()
    cells = uw.discretisation.MeshVariable("p1_cells", mesh, 1, degree=0, continuous=False)
    start, end = mesh.dm.getHeightStratum(0)
    cells.data[:, 0] = np.arange(end - start, dtype=float)
    A = np.array([[0.3, -1.2, 0.7], [2.0, 0.5, -0.4], [-0.9, 1.1, 0.2]])
    linear = uw.discretisation.MeshVariable("p1_linear", mesh, 3, degree=2)
    linear.data[...] = np.asarray(linear.coords) @ A.T
    state = IntegrationPointState(mesh, {"cell": (uw.VarType.SCALAR, "the owning cell"),
                                         "gradient": (uw.VarType.TENSOR, "a gradient")},
                                  prefix="p1")
    state.update({"cell": cells.sym[0],
                  "gradient": linear.sym.jacobian(mesh.CoordinateSystem.N)})
    Nq = integration_points(mesh).shape[1]
    stored = np.asarray(state["cell"].data).reshape(-1)
    misplaced = np.count_nonzero(stored != np.repeat(np.arange(end - start), Nq))
    assert uw.mpi.comm.allreduce(int(misplaced)) == 0
    G = np.asarray(state["gradient"].data).reshape(-1, 3, 3)
    error = float(np.abs(G - A).max(initial=0.0))
    assert uw.mpi.comm.allreduce(error, op=__import__("mpi4py").MPI.MAX) < ROUNDOFF * 2.0


def test_the_state_reloads_and_a_missing_file_is_refused_on_every_rank(tmp_path):
    directory = Path(uw.mpi.comm.bcast(str(tmp_path), root=0))
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.2, qdegree=3)

    def exact(P):
        return np.stack([P[..., 0] + 2.0 * P[..., 1], np.sin(3.0 * P[..., 0]) * P[..., 1],
                         P[..., 0] * P[..., 1]], axis=-1)

    declarations = {"strain": (uw.VarType.SYM_TENSOR, "a strain")}
    state = IntegrationPointState(mesh, declarations, prefix="p2")
    state["strain"].cell_data[...] = exact(integration_points(mesh))
    mesh.write_timestep("state", 0, outputPath=str(directory), meshVars=state.variables,
                        petsc_reload=True, create_xdmf=False)
    reloaded = uw.discretisation.Mesh(str(directory / "state.mesh.00000.h5"), qdegree=3)
    restored = IntegrationPointState(reloaded, declarations, prefix="p2")
    restored.read_checkpoint("state", 0, outputPath=str(directory))
    error = float(np.abs(restored["strain"].cell_data
                         - exact(integration_points(reloaded))).max(initial=0.0))
    assert uw.mpi.comm.allreduce(error, op=__import__("mpi4py").MPI.MAX) < ROUNDOFF
    with pytest.raises(FileNotFoundError, match="cannot read"):
        restored.read_checkpoint("state", 1, outputPath=str(directory))
