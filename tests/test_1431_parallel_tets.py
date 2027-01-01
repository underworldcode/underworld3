"""Check a distributed tetrahedral import against its own Gmsh input."""

import numpy as np
import pytest
from petsc4py import PETSc
import underworld3 as uw
from underworld3.meshing import _parallel_tets as pt
from underworld3.utilities._plex_topology import closure_points

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b]


def _signature(coords):
    # Ignore local vertex/cell numbering but retain all corner coordinates.
    return sorted(tuple(sorted(map(tuple, cell))) for cell in coords)


SHAPES = ["box", "shell", "layers", "patch", "internal", "segment", "geo"]


def _example(shape, method, repair=False):
    kw = dict(in_memory=True, parallel_partition=method)
    if repair:
        kw.update(smooth_refinement=False, min_scaled_jacobian=0.2)
    if shape in ("box", "geo"):
        kw.update(gmsh_threads=1, gmsh_algorithm=1)
    if shape == "geo":
        return uw.meshing.RegionalGeographicBox(numElements=(8, 8, 8), **kw)
    kw["cellSize"] = 0.1 if repair else 0.2
    if shape == "box":
        return uw.meshing.UnstructuredSimplexBox(
            minCoords=(0.0,) * 3, maxCoords=(1.0,) * 3, **kw
        )
    if shape == "layers":
        return uw.meshing.BoxInternalBoundary(simplex=True, zintCoord=0.4, **kw)
    if shape == "patch":
        rim = np.array(
            [[0.2, 0.2, 0.5], [0.8, 0.2, 0.5], [0.8, 0.8, 0.5], [0.2, 0.8, 0.5]]
        )
        return uw.meshing.BoxInternalPatch(patch_name="Ribbon", patch_points=rim, **kw)
    if shape == "internal":
        return uw.meshing.SphericalShellInternalBoundary(**kw)
    if shape == "segment":
        return uw.meshing.SegmentofSphere(centroid=(1.0, 2.0, 3.0), **kw)
    return uw.meshing.SphericalShell(radiusInner=0.5, **kw)


@pytest.mark.parametrize("method", ["contiguous", "morton", "parmetis"])
@pytest.mark.parametrize("shape", SHAPES)
def test_distributed_import(monkeypatch, method, shape):
    if method == "parmetis" and not PETSc.Sys.hasExternalPackage("parmetis"):
        pytest.skip("PETSc without ParMETIS")
    comm = uw.mpi.comm
    expected = {}
    original = pt.extract_tets

    def record(gmsh, mode):
        if shape in ("box", "geo"):
            assert gmsh.option.getNumber("Mesh.Algorithm3D") == 1
            assert gmsh.option.getNumber("Mesh.MaxNumThreads3D") == 1
            if method == "morton":
                assert gmsh.option.getNumber("Mesh.Renumber") == 0
        arrays = original(gmsh, mode)
        cells, xyz, *_ = arrays
        expected["Elements"] = _signature(xyz[cells])
        tags, points, _ = gmsh.model.mesh.getNodes()
        lookup = dict(zip(tags, points.reshape(-1, 3)))
        for d, t in gmsh.model.getPhysicalGroups(2):
            name = gmsh.model.getPhysicalName(d, t)
            faces = []
            for entity in gmsh.model.getEntitiesForPhysicalGroup(d, t):
                _, nodes = gmsh.model.mesh.getElementsByType(2, entity)
                faces.extend(np.array([lookup[i] for i in nodes]).reshape(-1, 3, 3))
            expected[name] = _signature(faces)
        return arrays

    monkeypatch.setattr(pt, "extract_tets", record)
    mesh = _example(shape, method)
    dm = mesh.dm
    owned = dm.createPointNumbering().getIndices().copy() >= 0
    xyz = dm.getCoordinatesLocal().array.reshape(-1, 3)
    first = dm.getDepthStratum(0)[0]
    actual = {}
    for name in comm.bcast(sorted(expected)):
        dim = 3 if name == "Elements" else 2
        tag = 99999 if dim == 3 else mesh.boundaries[name].value
        lo, hi = dm.getDepthStratum(dim)
        label = "Cell Sets" if shape == "layers" and name == "Elements" else name
        index = dm.getStratumIS(label, tag)
        ids = index.getIndices() if index else np.empty(0, PETSc.IntType)
        local = ids[(ids >= lo) & (ids < hi) & owned[ids]]
        coords = xyz[closure_points(dm, local, 0) - first] if len(local) else []
        chunks = comm.gather(_signature(coords))
        if not comm.rank:
            actual[name] = sorted(item for chunk in chunks for item in chunk)
    assert comm.bcast(actual == expected)
    if shape in ("layers", "internal"):
        sets = []
        for r in mesh.regions:
            ix = dm.getStratumIS(r.name, r.value)
            sets.append(set(ix.getIndices()) if ix else set())
        assert not sets[0].intersection(sets[1])
        assert sets[0] | sets[1] == set(range(*dm.getHeightStratum(0)))
    assert (
        comm.allreduce(
            sum(
                dm.computeCellGeometryFVM(i)[0] <= 0
                for i in range(*dm.getHeightStratum(0))
            )
        )
        == 0
    )


def test_partition_validation():
    with pytest.raises(ValueError, match="parallel_partition"):
        uw.meshing.SphericalShell(in_memory=True, parallel_partition="invalid")


@pytest.mark.parametrize("shape", ["box", "shell"])
def test_repair_before_mesh_setup(monkeypatch, shape):
    from underworld3.meshing import _tetrahedral_quality as tq
    from mpi4py import MPI

    original = tq._improve_tetrahedra
    captured = {}

    def record(dm, *args, **kwargs):
        assert isinstance(dm, PETSc.DMPlex)
        captured["cells"] = tq._owned_cells(dm)
        return original(dm, *args, **kwargs)

    monkeypatch.setattr(tq, "_improve_tetrahedra", record)
    kw = dict(
        in_memory=True,
        parallel_partition="morton",
        cellSize=0.1,
        smooth_refinement=False,
        min_scaled_jacobian=0.2,
    )
    if shape == "box":
        mesh = uw.meshing.UnstructuredSimplexBox(
            minCoords=(0.0,) * 3, maxCoords=(1.0,) * 3, **kw
        )
        walls = dict(
            Left=(0, 0),
            Right=(0, 1),
            Front=(1, 0),
            Back=(1, 1),
            Bottom=(2, 0),
            Top=(2, 1),
        )
    else:
        mesh = uw.meshing.SphericalShell(radiusInner=0.5, **kw)
        walls = dict(Upper=1.0, Lower=0.5)
    dm = mesh.dm
    cells = tq._owned_cells(dm)
    coords = dm.getCoordinatesLocal().array.reshape(-1, 3)
    q = tq._signed_quality(coords[cells])
    assert uw.mpi.comm.allreduce(float(q.min(initial=np.inf)), op=MPI.MIN) > 0.2
    np.testing.assert_array_equal(cells, captured["cells"])
    first = dm.getDepthStratum(0)[0]
    lo, hi = dm.getHeightStratum(1)
    for name, wall in walls.items():
        index = dm.getStratumIS(name, mesh.boundaries[name].value)
        if not index:
            continue
        points = index.getIndices()
        faces = points[(points >= lo) & (points < hi)]
        if len(faces):
            x = coords[closure_points(dm, faces, 0).ravel() - first]
            if shape == "box":
                np.testing.assert_allclose(x[:, wall[0]], wall[1], rtol=0, atol=1e-12)
            else:
                np.testing.assert_allclose(
                    np.linalg.norm(x, axis=1), wall, rtol=0, atol=1e-12
                )


@pytest.mark.parametrize("shape", SHAPES[2:])
def test_fitted_morton_repair(shape, monkeypatch):
    from underworld3.meshing import _tetrahedral_quality as tq
    from mpi4py import MPI

    capture = {}
    original = tq._improve_tetrahedra

    def record(dm, *args, **kwargs):
        assert isinstance(dm, PETSc.DMPlex)
        capture["cells"] = tq._owned_cells(dm)
        capture["x"] = dm.getCoordinatesLocal().array.reshape(-1, 3).copy()
        capture.update(kwargs)
        return original(dm, *args, **kwargs)

    monkeypatch.setattr(tq, "_improve_tetrahedra", record)
    m = _example(shape, "morton", repair=True)
    dm = m.dm
    x = dm.getCoordinatesLocal().array.reshape(-1, 3)
    cells = tq._owned_cells(dm)
    q = tq._signed_quality(x[cells])
    assert uw.mpi.comm.allreduce(float(q.min(initial=np.inf)), op=MPI.MIN) > 0.2
    np.testing.assert_array_equal(capture["cells"], cells)
    lo, hi = dm.getHeightStratum(1)
    for b in m.boundaries:
        if b.name in ("Null_Boundary", "All_Boundaries", "Centre"):
            continue
        ix = dm.getStratumIS(b.name, b.value)
        if not ix:
            continue
        pts = ix.getIndices()
        faces = pts[(pts >= lo) & (pts < hi)]
        if not len(faces):
            continue
        tri = closure_points(dm, faces, 0) - dm.getDepthStratum(0)[0]
        if b.name in capture.get("radii", {}):
            radius = np.linalg.norm(x[tri] - capture.get("centre", (0, 0, 0)), axis=-1)
            np.testing.assert_allclose(
                radius, capture["radii"][b.name], rtol=0, atol=1e-12
            )
        elif b.name in capture.get("pinned", ()):
            np.testing.assert_array_equal(capture["x"][tri], x[tri])
        else:
            assert tq._preserves_facets(tri, capture["x"], x)
