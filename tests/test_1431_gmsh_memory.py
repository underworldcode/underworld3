"""Tetrahedral shells transferred from Gmsh without mesh files."""

import numpy as np
import pytest
import underworld3 as uw

pytestmark = pytest.mark.level_2


@pytest.mark.tier_b
@pytest.mark.parametrize("kind", ["thieulot", "kramer", "regional"])
def test_memory_shell(kind, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    radii = {"Lower": 0.5, "Upper": 1.0}
    if kind == "kramer":
        radii = {"Lower": 1.22, "Internal": 2.0, "Upper": 2.22}
        mesh = uw.meshing.SphericalShellInternalBoundary(
            radiusInner=1.22,
            radiusOuter=2.22,
            radiusInternal=2.0,
            cellSize=0.25,
            refinement=1,
            in_memory=True,
        )
    elif kind == "regional":
        mesh = uw.meshing.RegionalSphericalBox(
            radiusInner=0.5, radiusOuter=1.0, simplex=True, in_memory=True
        )
    else:
        mesh = uw.meshing.SphericalShell(
            radiusInner=0.5, radiusOuter=1.0, cellSize=0.2, refinement=1, in_memory=True
        )
    assert not list(tmp_path.rglob("*.msh*"))
    assert not list(tmp_path.rglob("*.h5"))
    dm = mesh.dm
    first, last = dm.getDepthStratum(0)
    coords = dm.getCoordinatesLocal().array.reshape(-1, 3)
    for name, radius in radii.items():
        label = dm.getLabel(name)
        indices = [v for v in range(first, last) if label.getValue(v) >= 0]
        assert uw.mpi.comm.allreduce(len(indices)) > 0
        np.testing.assert_allclose(
            np.linalg.norm(coords[np.array(indices, dtype=int) - first], axis=1),
            radius,
            rtol=1.0e-12,
        )
    assert all(
        dm.computeCellGeometryFVM(c)[0] > 0 for c in range(*dm.getHeightStratum(0))
    )
    if kind != "regional":
        assert len(mesh.multigrid_levels) == 2


@pytest.mark.tier_b
def test_memory_transfer_rejects_file_and_hex_options():
    with pytest.raises(ValueError, match="filename"):
        uw.meshing.SphericalShell(in_memory=True, filename="unused.msh")
    with pytest.raises(ValueError, match="cannot write mesh files"):
        uw.meshing.SphericalShellInternalBoundary(
            in_memory=True, write_mesh_files_only=True
        )
    with pytest.raises(ValueError, match="simplex=True"):
        uw.meshing.RegionalSphericalBox(in_memory=True, simplex=False)


@pytest.mark.tier_b
def test_generation_failure_reaches_every_rank():
    import gmsh

    error = ValueError if uw.mpi.size == 1 else RuntimeError
    with pytest.raises(error, match="gmsh_threads"):
        uw.meshing.SphericalShell(cellSize=0.3, in_memory=True, gmsh_threads=0)
    assert not gmsh.isInitialized()


@pytest.mark.tier_b
@pytest.mark.parametrize("in_memory", [True, False])
def test_solid_sphere_centre(in_memory):
    from mpi4py import MPI
    from underworld3.cython.petsc_discretisation import (
        petsc_dm_find_labeled_points_local,
    )

    mesh = uw.meshing.SphericalShell(
        radiusInner=0.0,
        radiusOuter=1.0,
        cellSize=0.4,
        refinement=1,
        in_memory=in_memory,
    )
    dm = mesh.dm
    centre = petsc_dm_find_labeled_points_local(dm, "Centre")
    coords = dm.getCoordinatesLocal().array.reshape(-1, 3)
    count = uw.mpi.comm.allreduce(len(centre))
    offset = uw.mpi.comm.allreduce(
        np.max(np.abs(coords[centre]), initial=0.0), op=MPI.MAX
    )
    assert count > 0
    assert offset == 0.0
