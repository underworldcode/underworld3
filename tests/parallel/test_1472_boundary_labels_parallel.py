"""Match the physical labels of PETSc's Gmsh reader across MPI partitions."""

from collections import Counter

import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b, pytest.mark.timeout(300)]


def _label_counts(dm):
    """Count owned points by label, physical tag and topological dimension."""
    numbering = dm.createPointNumbering()
    owned = numbering.indices >= 0
    numbering.destroy()
    counts = Counter()
    names = {dm.getLabelName(i) for i in range(dm.getNumLabels())} - {"depth", "celltype"}
    for name in names:
        values = dm.getLabel(name).getValueIS()
        for value in values.getIndices() if values else ():
            index = dm.getStratumIS(name, value)
            if not index:
                continue
            points = index.getIndices()
            points = points[owned[points]]
            for depth in range(dm.getDimension() + 1):
                start, end = dm.getDepthStratum(depth)
                n = np.count_nonzero((points >= start) & (points < end))
                if n:
                    counts[name, int(value), depth] += int(n)
    parts = uw.mpi.comm.allgather((names, counts))
    return set.union(*(names for names, _ in parts)), sum((c for _, c in parts), Counter())


@pytest.mark.parametrize("constructor, options, required", [
    ("SphericalShell", dict(radiusInner=0.5, cellSize=0.4), ("Lower", 11, 2)),
    ("SphericalShell", dict(radiusInner=0., cellSize=0.4), ("Centre", 1, 0)),
    ("SphericalManifold", dict(cellSize=0.4), ("Cell Sets", 12, 2)),
    ("BoxInternalBoundary", dict(elementRes=(3, 3, 4), zelementRes=(2, 2)), ("Vertex Sets", 17, 0)),
    ("BoxInternalBoundary", dict(simplex=True, cellSize=0.25), ("Vertex Sets", 17, 0)),
    ("BoxInternalBoundary", dict(minCoords=(0., 0.), maxCoords=(1., 1.),
                                 elementRes=(4, 4), zelementRes=(2, 2)), ("Vertex Sets", 15, 0)),
])
@pytest.mark.parametrize("refinement", [None, 1])
def test_boundary_labels(tmp_path, constructor, options, required, refinement):
    directory = uw.mpi.comm.bcast(tmp_path if uw.mpi.rank == 0 else None)
    build = getattr(uw.meshing, constructor)
    disk = build(**options, refinement=refinement, in_memory=False,
                 filename=str(directory / "reference.msh"))
    memory = build(**options, refinement=refinement)
    names, expected = _label_counts(disk.dm)
    actual_names, actual = _label_counts(memory.dm)
    assert expected[required] > 0
    assert actual_names == names
    assert actual == expected


@pytest.mark.parametrize("constructor, options", [
    ("SphericalShell", dict(radiusInner=0.5, cellSize=0.4)),
    ("BoxInternalBoundary", dict(simplex=True, cellSize=0.25)),
])
@pytest.mark.parametrize("refinement", [None, 1])
def test_partitioned_labels(tmp_path, constructor, options, refinement):
    directory = uw.mpi.comm.bcast(tmp_path if uw.mpi.rank == 0 else None)
    build = getattr(uw.meshing, constructor)
    disk = build(**options, refinement=refinement, in_memory=False,
                 filename=str(directory / "reference.msh"))
    distributed = build(**options, refinement=refinement, parallel_partition="morton")
    assert _label_counts(distributed.dm) == _label_counts(disk.dm)
