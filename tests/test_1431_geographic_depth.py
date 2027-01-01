"""Conservation and topology of geographic boxes assembled from depth intervals."""

import numpy as np
import pytest
from mpi4py import MPI
import underworld3 as uw
from underworld3.meshing import _tetrahedral_quality as quality

pytestmark = pytest.mark.level_2


@pytest.mark.tier_b
@pytest.mark.parametrize(
    "options",
    [
        dict(depth_blocks=0),
        dict(depth_blocks=2.5),
        dict(depth_blocks=True),
        dict(depth_blocks=2, simplex=False),
        dict(depth_blocks=2, in_memory=False),
        dict(depth_blocks=2, parallel_partition="contiguous"),
        dict(depth_blocks=2, gmsh_algorithm=1),
        dict(depth_blocks=2, numElements=(10, 10, 9)),
        dict(depth_blocks=uw.mpi.size + 1),
        dict(depth_blocks=2, gmsh_size_max=-1),
    ],
)
def test_invalid_depth_options(options):
    kw = dict(in_memory=True, parallel_partition="morton")
    kw.update(options)
    with pytest.raises(ValueError, match="depth_blocks|gmsh_size_max"):
        uw.meshing.RegionalGeographicBox(**kw)


@pytest.mark.tier_b
@pytest.mark.parametrize(
    "method,blocks", [("depth_blocks", 2), ("depth_blocks", 8), ("hxt_ranks", 8)]
)
def test_depth_box(method, blocks):
    if uw.mpi.size < blocks:
        pytest.skip("One Gmsh rank per interval")
    comm = uw.mpi.comm
    nx, ny, nz = 12, 14, 17 if method == "hxt_ranks" else 16
    mesh = uw.meshing.RegionalGeographicBox(
        in_memory=True,
        parallel_partition="morton",
        numElements=(nx, ny, nz),
        **{method: blocks},
        smooth_refinement=False,
        min_scaled_jacobian=0.2,
        gmsh_size_max=40.0,
    )
    dm = mesh.dm
    lo, hi = dm.getHeightStratum(1)
    owned = dm.createPointNumbering().getIndices().copy() >= 0

    def count(name, value):
        index = dm.getStratumIS(name, value)
        ids = index.getIndices() if index else np.empty(0, dtype=int)
        return comm.allreduce(int(owned[ids[(ids >= lo) & (ids < hi)]].sum()))

    expected = dict(
        Surface=nx * ny,
        Bottom=nx * ny,
        North=nx * nz,
        South=nx * nz,
        East=ny * nz,
        West=ny * nz,
    )
    for name, rectangles in expected.items():
        assert count(name, mesh.boundaries[name].value) == 2 * rectangles
    assert count("All_Boundaries", 1001) == 2 * sum(expected.values())
    xyz = dm.getCoordinatesLocal().array.reshape(-1, 3)
    tetrahedra = xyz[quality._owned_cells(dm)]
    q = quality._signed_quality(tetrahedra)
    assert comm.allreduce(q.min(initial=np.inf), op=MPI.MIN) > 0.2
    volumes = np.abs(np.linalg.det(tetrahedra[:, 1:] - tetrahedra[:, :1])) / 6
    # Volume of the six planar walls through the default WGS84 corners, in km³.
    assert comm.allreduce(float(volumes.sum())) == pytest.approx(
        97467231.67464745, rel=1e-11
    )


@pytest.mark.tier_b
def test_generation_failure_reaches_all_ranks(monkeypatch):
    if uw.mpi.size < 2:
        pytest.skip("Requires multiple ranks")
    import gmsh

    generate = gmsh.model.mesh.generate

    def fail_worker(dim):
        if uw.mpi.rank == 1:
            raise RuntimeError("worker failure")
        return generate(dim)

    monkeypatch.setattr(gmsh.model.mesh, "generate", fail_worker)
    with pytest.raises(RuntimeError, match="worker failure"):
        uw.meshing.RegionalGeographicBox(
            depth_blocks=2, in_memory=True, parallel_partition="morton"
        )
    assert not gmsh.isInitialized()


@pytest.mark.tier_b
@pytest.mark.parametrize(
    "tag, message", [(1, "interface triangles"), (3, "exterior triangulation")]
)
def test_reject_changed_triangles(monkeypatch, tag, message):
    if uw.mpi.size < 2:
        pytest.skip("Requires multiple ranks")
    from underworld3.meshing import _geo_depth

    generate = _geo_depth._generate

    def damage_triangle(build, rank, count, counts):
        part, reference = generate(build, rank, count, counts)
        if rank == 1:
            triangles = part[2][tag][1]
            triangles[0] = triangles[1]
        return part, reference

    monkeypatch.setattr(_geo_depth, "_generate", damage_triangle)
    with pytest.raises(RuntimeError, match=message):
        uw.meshing.RegionalGeographicBox(
            depth_blocks=2, in_memory=True, parallel_partition="morton"
        )


@pytest.mark.tier_a
def test_planar_geographic_cap():
    from underworld3.meshing._distributed_hxt import _planar_skin_cells

    wall = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 1e-13], [0.0, 1.0, 0.0]]
    )
    face = np.array([[0, 1, 2], [0, 2, 3]])
    cells = np.array([[0, 1, 2, 3], [0, 1, 3, 4], [1, 2, 3, 4]])
    # Only an exterior coplanar cap with two wall facets is removable.
    assert np.array_equal(_planar_skin_cells(cells, wall, [face]), cells[1:])
    assert np.array_equal(_planar_skin_cells(cells, wall, []), cells)
    assert np.array_equal(_planar_skin_cells(cells, wall, [face[:1]]), cells)
    wall[2, 2] = 0.01
    assert np.array_equal(_planar_skin_cells(cells, wall, [face]), cells)
