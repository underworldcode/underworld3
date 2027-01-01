"""Geometry, material interfaces and quality of the eight HXT volumes."""

import numpy as np
import pytest
from mpi4py import MPI

import underworld3 as uw
from underworld3.meshing import _tetrahedral_quality as tq
from underworld3.utilities._plex_topology import closure_points

pytestmark = pytest.mark.level_2
BOX = dict(minCoords=(0.0,) * 3, maxCoords=(1.0,) * 3)
PATCH = np.array(
    [[0.25, 0.25, 0.5], [0.75, 0.25, 0.5], [0.75, 0.75, 0.5], [0.25, 0.75, 0.5]]
)
CENTRE = (1.0, -2.0, 3.0)
CASES = [
    ("UnstructuredSimplexBox", BOX),
    ("BoxInternalBoundary", dict(**BOX, simplex=True, zintCoord=0.4)),
    ("BoxInternalPatch", dict(**BOX, patch_points=PATCH, patch_name="Rim")),
    ("SphericalShell", dict(radiusInner=0.5)),
    ("SphericalShellInternalBoundary", dict(radiusInner=0.547, radiusInternal=0.8)),
    ("SegmentofSphere", dict(centroid=CENTRE)),
]


@pytest.mark.tier_b
@pytest.mark.parametrize("name,options", CASES)
@pytest.mark.parametrize("method", ["gmsh_blocks", "hxt_ranks"])
def test_hxt_conforming_walls(name, options, method):
    comm = uw.mpi.comm
    if comm.size < 8:
        pytest.skip("Eight HXT workers required")
    m = getattr(uw.meshing, name)(
        cellSize=1 / 24,
        **options,
        in_memory=True,
        parallel_partition="morton",
        **{method: 8},
    )
    dm = m.dm
    xyz = dm.getCoordinatesLocal().array.reshape(-1, 3)
    points = xyz[tq._owned_cells(dm)]
    assert (
        comm.allreduce(tq._signed_quality(points).min(initial=np.inf), op=MPI.MIN) > 0.2
    )
    owned = dm.createPointNumbering().getIndices().copy() >= 0
    a, b = dm.getHeightStratum(1)

    def faces(label, value):
        ix = dm.getStratumIS(label, value)
        if not ix:
            return np.empty(0, dtype=int)
        ids = ix.getIndices()
        return ids[(ids >= a) & (ids < b) & owned[ids]]

    outside = faces("All_Boundaries", 1001)
    box = "Box" in name
    if box:
        volume = np.abs(np.linalg.det(points[:, 1:] - points[:, :1])).sum() / 6
        assert comm.allreduce(float(volume)) == pytest.approx(1.0, rel=1e-12)
        planes = dict(
            Left=(0, 0),
            Right=(0, 1),
            Front=(1, 0),
            Back=(1, 1),
            Bottom=(2, 0),
            Top=(2, 1),
        )
        if name == "BoxInternalPatch":
            planes["Rim"] = (2, 0.5)
        if name == "BoxInternalBoundary":
            planes["Internal"] = (2, 0.4)
        names = list(planes)
    else:
        radii = {"Lower": options.get("radiusInner", 0.547), "Upper": 1.0}
        if "radiusInternal" in options:
            radii["Internal"] = 0.8
        sides = dict(East=(0, 1), West=(0, -1), North=(1, 1), South=(1, -1))
        names = list(radii) + (list(sides) if name == "SegmentofSphere" else [])
    exterior = []
    for label in names:
        f = faces(label, m.boundaries[label].value)
        assert comm.allreduce(len(f)) > 0
        if label not in ("Rim", "Internal"):
            exterior.extend(f)
        tri = (
            closure_points(dm, f, 0).reshape(-1, 3) - dm.getDepthStratum(0)[0]
            if len(f)
            else np.empty((0, 3), int)
        )
        x = xyz[tri] - np.asarray(options.get("centroid", (0, 0, 0)))
        if box:
            axis, value = planes[label]
            error = abs(x[:, :, axis] - value)
            u, v, w = x.transpose(1, 0, 2)
            area = 0.5 * np.linalg.norm(np.cross(v - u, w - u), axis=1).sum()
            assert comm.allreduce(float(area)) == pytest.approx(
                0.25 if label == "Rim" else 1.0, rel=1e-11
            )
        elif label in radii:
            error = abs(np.linalg.norm(x, axis=2) - radii[label])
        else:
            axis, sign = sides[label]
            error = abs(x[:, :, axis] - sign * x[:, :, 2])
        assert comm.allreduce(error.max(initial=0.0), op=MPI.MAX) < 1.0e-11
    assert comm.allreduce(sorted(exterior) == sorted(outside), op=MPI.LAND)


@pytest.mark.tier_b
@pytest.mark.parametrize(
    "options",
    [
        dict(gmsh_blocks=3),
        dict(gmsh_blocks=8, in_memory=False),
        dict(gmsh_blocks=8, parallel_partition="contiguous"),
        dict(gmsh_blocks=8, gmsh_algorithm=11),
    ],
)
def test_invalid_hxt_options(options):
    kw = dict(in_memory=True, parallel_partition="morton")
    kw.update(options)
    with pytest.raises(ValueError, match="gmsh_blocks"):
        uw.meshing.UnstructuredSimplexBox(**BOX, **kw)


@pytest.mark.tier_b
def test_hxt_rejects_unattainable_quality():
    if uw.mpi.size < 8:
        pytest.skip("Eight HXT workers required")
    with pytest.raises(RuntimeError, match="minimum scaled Jacobian"):
        uw.meshing.UnstructuredSimplexBox(
            **BOX,
            cellSize=0.125,
            in_memory=True,
            parallel_partition="morton",
            gmsh_blocks=8,
            min_scaled_jacobian=0.99,
        )


@pytest.mark.tier_b
@pytest.mark.parametrize("ranks", [0, 4, 7, 9, 96, 8.0])
def test_invalid_generator_count(ranks):
    with pytest.raises(ValueError, match="hxt_ranks"):
        uw.meshing.SphericalShell(
            in_memory=True, parallel_partition="morton", hxt_ranks=ranks
        )


@pytest.mark.tier_b
def test_distributed_coordinates_and_collective_error(monkeypatch):
    comm = uw.mpi.comm
    if comm.size < 8:
        pytest.skip("Eight HXT workers required")
    from underworld3.meshing import _distributed_hxt as distributed
    from underworld3.meshing import _parallel_tets as pt

    original = pt._build
    calls = []

    def record(comm, cells, xyz, *, total_vertices):
        calls.append((len(xyz), total_vertices))
        return original(comm, cells, xyz, total_vertices=total_vertices)

    monkeypatch.setattr(pt, "_build", record)
    opts = dict(
        in_memory=True, parallel_partition="morton", hxt_ranks=8, cellSize=1 / 20
    )
    uw.meshing.UnstructuredSimplexBox(**BOX, **opts)
    local, total = calls[0]
    assert comm.allreduce(local) == total
    assert local in (total // comm.size, total // comm.size + 1)
    original_faces = distributed._faces

    def fail_worker(*args):
        if comm.rank == 3:
            raise ValueError("surface worker failure")
        return original_faces(*args)

    monkeypatch.setattr(distributed, "_faces", fail_worker)
    with pytest.raises(RuntimeError, match="surface worker failure"):
        uw.meshing.UnstructuredSimplexBox(**BOX, **opts)


@pytest.mark.tier_b
@pytest.mark.parametrize("count", [64, 128])
@pytest.mark.parametrize(
    "geometry", ["box", "fault", "layer", "shell", "segment", "geo"]
)
def test_large_hxt_layout(count, geometry):
    from collections import Counter
    from underworld3.meshing import _hxt_blocks as hb
    from underworld3.meshing._distributed_hxt import _geographic
    import gmsh

    gmsh.initialize()
    try:
        gmsh.model.add("layout")
        w = hb._Walls(gmsh.model.geo, 0.01, count)
        if geometry == "shell":
            hb._shell(w, 0.5, 1.0, 0.8)
        elif geometry == "segment":
            hb._segment(w, 0.5, 1.0, 60.0, 50.0, np.zeros(3))
        elif geometry == "geo":
            corners = np.array(
                [
                    [0, 0, 1],
                    [1, 0, 1],
                    [1, 1, 1],
                    [0, 1, 1],
                    [0, 0, 0],
                    [1, 0, 0],
                    [1, 1, 0],
                    [0, 1, 0],
                ],
                float,
            )
            _geographic(w, corners, (33, 34, 35))
        else:
            patch = np.array(
                [
                    [0.25, 0.25, 0.5],
                    [0.75, 0.25, 0.5],
                    [0.75, 0.75, 0.5],
                    [0.25, 0.75, 0.5],
                ]
            )
            hb._box(
                w,
                (0, 0, 0),
                (1, 1, 1),
                0.5 if geometry == "layer" else None,
                [("Fault", patch, None)] if geometry == "fault" else [],
            )
        assert all(len(block) == 1 for block in w.blocks)
        incidence = Counter(f for block in w.blocks for f in block[0][0])
        exterior = set().union(
            *(faces for name, faces in w.names.items() if name not in w.internal)
        )
        assert set(incidence) == set(w.faces.values())
        assert all(n == (1 if f in exterior else 2) for f, n in incidence.items())
        if geometry == "fault":
            assert len(w.names["Fault"]) == 4
        if geometry == "layer":
            assert len(w.names["Internal"]) == 16
        if geometry == "shell":
            assert len(w.names["Internal"]) == 32
    finally:
        gmsh.finalize()
