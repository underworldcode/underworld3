"""Exercise direct Gmsh transfer for planar, volume and surface meshes."""

import numpy as np
import pytest
from mpi4py import MPI
from petsc4py import PETSc
import underworld3 as uw

pytestmark = pytest.mark.level_2

_PATCH = np.array(
    [[0.25, 0.25, 0.5], [0.75, 0.25, 0.5], [0.75, 0.75, 0.5], [0.25, 0.75, 0.5]]
)
_BOX = dict(minCoords=(0.0, 0.0, 0.0), maxCoords=(1.0, 1.0, 1.0))
_LAYER = dict(
    minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), elementRes=(4, 4), zelementRes=(2, 2)
)
_SEG = dict(cellSize=0.4, numSegments=4)
_CASES = [
    (
        "UnstructuredSimplexBox",
        dict(cellSize=0.25, refinement=1),
        "TRIANGLE",
        "Bottom Left Right Top",
    ),
    (
        "UnstructuredSimplexBox",
        dict(**_BOX, cellSize=0.3),
        "TETRAHEDRON",
        "Bottom Top Front Back",
    ),
    (
        "StructuredQuadBox",
        dict(elementRes=(3, 4), refinement=1),
        "QUADRILATERAL",
        "Bottom Top",
    ),
    (
        "StructuredQuadBox",
        dict(elementRes=(3, 4, 2), refinement=1),
        "HEXAHEDRON",
        "Bottom Front Top",
    ),
    ("BoxInternalBoundary", _LAYER, "QUADRILATERAL", "Bottom Internal Inner Outer"),
    (
        "BoxInternalBoundary",
        dict(**_LAYER, simplex=True, cellSize=0.25),
        "TRIANGLE",
        "Left Internal Inner Outer",
    ),
    (
        "BoxInternalBoundary",
        dict(elementRes=(3, 3, 4), zelementRes=(2, 2)),
        "HEXAHEDRON",
        "Front Internal Inner Outer",
    ),
    (
        "BoxInternalBoundary",
        dict(simplex=True, cellSize=0.3),
        "TETRAHEDRON",
        "Top Internal Inner Outer",
    ),
    (
        "BoxInternalPatch",
        dict(cellSize=0.3, patch_points=_PATCH),
        "TETRAHEDRON",
        "Fault Left Right",
    ),
    ("Annulus", dict(cellSize=0.2), "TRIANGLE", "Lower Upper"),
    (
        "Annulus",
        dict(cellSize=0.2, radiusInner=0.0, centre=True),
        "TRIANGLE",
        "Centre Upper",
    ),
    ("SegmentofAnnulus", dict(cellSize=0.2), "TRIANGLE", "Left Right Lower Upper"),
    (
        "AnnulusWithSpokes",
        dict(cellSizeOuter=0.2),
        "TRIANGLE",
        "Spokes UpperPlus LowerPlus",
    ),
    (
        "AnnulusInternalBoundary",
        dict(cellSize=0.25),
        "TRIANGLE",
        "Internal Inner Outer",
    ),
    (
        "DiscInternalBoundaries",
        dict(cellSize=0.25),
        "TRIANGLE",
        "Lower Internal Centre Upper",
    ),
    ("SphericalManifold", dict(cellSize=0.45, refinement=1), "TRIANGLE", "Surface"),
    ("SegmentofSphere", dict(cellSize=0.3), "TETRAHEDRON", "Upper Lower"),
    ("CubedSphere", dict(numElements=3), "HEXAHEDRON", "Upper Lower"),
    ("CubedSphere", dict(numElements=3, simplex=True), "TETRAHEDRON", "Upper Lower"),
    (
        "RegionalSphericalBox",
        dict(simplex=False),
        "HEXAHEDRON",
        "East West Upper Lower",
    ),
    (
        "RegionalGeographicBox",
        dict(numElements=(3, 3, 3)),
        "TETRAHEDRON",
        "Surface Bottom West",
    ),
    (
        "RegionalGeographicBox",
        dict(numElements=(3, 3, 3), simplex=False),
        "HEXAHEDRON",
        "Surface Bottom West",
    ),
    (
        "SegmentedSphericalShell",
        _SEG,
        "TETRAHEDRON",
        "UpperPlus LowerPlus Slices PoleAxisN",
    ),
    (
        "SegmentedSphericalBall",
        _SEG,
        "TETRAHEDRON",
        "UpperPlus Slices Centre PoleAxisS",
    ),
    (
        "SegmentedSphericalSurface2D",
        dict(**_SEG, radius=1.25),
        "TRIANGLE",
        "NPole SPole Poles",
    ),
]


@pytest.mark.tier_b
@pytest.mark.parametrize("name,options,cell_type,labels", _CASES)
def test_default_memory_constructor(name, options, cell_type, labels, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("UW_MESH_CACHE_DIR", str(tmp_path))
    mesh = getattr(uw.meshing, name)(**options)
    dm = mesh.dm
    comm = uw.mpi.comm
    surface = name in ("SphericalManifold", "SegmentedSphericalSurface2D")
    assert dm.getCoordinateDim() == dm.getDimension() + int(surface)
    expected = getattr(PETSc.DM.PolytopeType, cell_type)
    cells = range(*dm.getHeightStratum(0))
    assert comm.allreduce(len(cells)) > 0
    assert comm.allreduce(
        all(
            dm.getCellType(i) == expected and dm.computeCellGeometryFVM(i)[0] > 0
            for i in cells
        ),
        op=MPI.LAND,
    )
    for label in labels.split():
        assert comm.allreduce(dm.hasLabel(label), op=MPI.LAND), label
        values = dm.getLabel(label).getValueIS()
        count = (
            sum(dm.getStratumSize(label, v) for v in values.getIndices())
            if values
            else 0
        )
        assert comm.allreduce(count) > 0, label
    if surface:
        coords = dm.getCoordinatesLocal().array.reshape(-1, 3)
        np.testing.assert_allclose(
            np.linalg.norm(coords, axis=1), options.get("radius", 1.0), rtol=1e-12
        )
    assert not list(tmp_path.rglob("*.msh*"))
    assert not list(tmp_path.rglob("*.h5"))


@pytest.mark.tier_b
@pytest.mark.skipif(
    uw.mpi.size != 1, reason="Compare complete serial cell and label counts"
)
@pytest.mark.parametrize(
    "name,options,cell_type,labels",
    [case for case in _CASES if case[0] != "SegmentedSphericalSurface2D"],
)
def test_file_transfer_equivalence(
    name, options, cell_type, labels, tmp_path, monkeypatch
):
    monkeypatch.setenv("UW_MESH_CACHE_DIR", str(tmp_path))
    constructor = getattr(uw.meshing, name)
    memory = constructor(in_memory=True, **options)
    disk = constructor(in_memory=False, **options)
    assert list(tmp_path.glob("*.msh"))
    assert memory.dm.getCoordinateDim() == disk.dm.getCoordinateDim()
    for depth in range(memory.dm.getDimension() + 1):
        assert len(range(*memory.dm.getDepthStratum(depth))) == len(
            range(*disk.dm.getDepthStratum(depth))
        )

    def measures(dm):
        return sorted(
            dm.computeCellGeometryFVM(i)[0] for i in range(*dm.getHeightStratum(0))
        )

    np.testing.assert_allclose(measures(memory.dm), measures(disk.dm), rtol=1.0e-8)
    for label in labels.split():
        # The manifold file reader may expose the surface only as a cell set.
        if name == "SphericalManifold":
            for dm in (memory.dm, disk.dm):
                key = (
                    "Surface"
                    if dm.hasLabel("Surface") and dm.getStratumSize("Surface", 12)
                    else "Cell Sets"
                )
                cells = range(*dm.getHeightStratum(0))
                assert all(dm.getLabelValue(key, i) == 12 for i in cells)
            continue
        assert disk.dm.hasLabel(label), label
        for value in memory.dm.getLabel(label).getValueIS().getIndices():
            assert memory.dm.getStratumSize(label, value) == disk.dm.getStratumSize(
                label, value
            ), label


@pytest.mark.tier_b
@pytest.mark.parametrize("name,options,cell_type,labels", _CASES)
def test_explicit_filename(name, options, cell_type, labels, tmp_path):
    constructor = getattr(uw.meshing, name)
    path = tmp_path / "requested.msh"
    if name == "SegmentedSphericalSurface2D":
        with pytest.raises(ValueError, match="filename"):
            constructor(filename=str(path), **options)
        return
    # MPI ranks have independent pytest temporary directories.
    filename = uw.mpi.comm.bcast(str(path), root=0)
    constructor(filename=filename, **options)
    if uw.mpi.rank == 0:
        assert path.stat().st_size > 0


@pytest.mark.tier_b
@pytest.mark.skipif(uw.mpi.size != 1, reason="Compare serial vertex ordering")
def test_planar_refinement_starts_from_the_same_coordinates(tmp_path, monkeypatch):
    """A one-ulp difference on this box changes edge-split choices (#1122)."""
    monkeypatch.setenv("UW_MESH_CACHE_DIR", str(tmp_path))
    options = dict(minCoords=(0, 0), maxCoords=(1, 1), cellSize=0.1, refinement=1)
    memory = uw.meshing.UnstructuredSimplexBox(**options)
    assert not list(tmp_path.glob("*.msh*"))
    disk = uw.meshing.UnstructuredSimplexBox(**options, in_memory=False)
    np.testing.assert_array_equal(memory.X.coords, disk.X.coords)
