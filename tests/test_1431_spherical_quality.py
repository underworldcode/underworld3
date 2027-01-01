"""Quality defaults for uniformly refined tetrahedral shells."""

import numpy as np
import pytest
from mpi4py import MPI

import underworld3 as uw

pytestmark = pytest.mark.level_2


@pytest.mark.tier_b
def test_refined_shell_quality():
    from underworld3.meshing._tetrahedral_quality import _owned_cells
    from underworld3.meshing._tetrahedral_quality import _signed_quality

    mesh = uw.meshing.SphericalShell(
        radiusInner=0.5, cellSize=0.2, refinement=2, in_memory=True, smooth_refinement=True
    )
    assert len(mesh.multigrid_levels) == 3
    points = mesh.dm.getCoordinatesLocal().array.reshape(-1, 3)
    quality = _signed_quality(points[_owned_cells(mesh.dm)])
    assert uw.mpi.comm.allreduce(quality.min(initial=np.inf), op=MPI.MIN) > 0.2


@pytest.mark.tier_b
def test_shell_options(monkeypatch):
    from underworld3.meshing import _tetrahedral_quality as quality

    calls = []
    original = quality._smooth

    def record(*args, **kwargs):
        calls.append("smooth")
        return original(*args, **kwargs)

    monkeypatch.setattr(quality, "_smooth", record)
    options = dict(radiusInner=0.5, cellSize=0.25, in_memory=True)
    uw.meshing.SphericalShell(**options)
    uw.meshing.SphericalShell(**options, refinement=1)
    assert calls == []
    uw.meshing.SphericalShell(**options, refinement=1, smooth_refinement=True)
    assert calls == ["smooth"]
    with pytest.raises(ValueError, match="radial_grading"):
        uw.meshing.SphericalShell(**options, radial_grading=True)


@pytest.mark.tier_b
def test_radial_grading():
    from underworld3.meshing._tetrahedral_quality import _grade

    points = np.zeros((5, 3))
    points[:, 0] = [0.5, 0.75, 1.0, 1.5, 2.0]
    _grade(points, [0.5, 1.0, 2.0])
    np.testing.assert_allclose(points[:, 0], [0.5, 0.70625, 1.0, 1.4125, 2.0])


@pytest.mark.tier_b
def test_graded_regional_shell(monkeypatch):
    from underworld3.meshing import _tetrahedral_quality as quality
    from underworld3.cython.petsc_discretisation import (
        petsc_dm_find_labeled_points_local,
    )

    original = quality._improve_tetrahedra
    checked = []

    def check(mesh, minimum, smooth, *, radii, radial_grading, sides):
        assert radial_grading
        dm = mesh.dm
        cells = quality._owned_cells(dm)
        coords = dm.getCoordinatesLocal().array.reshape(-1, 3).copy()
        original(
            mesh,
            minimum,
            smooth,
            radii=radii,
            radial_grading=radial_grading,
            sides=sides,
        )
        new = mesh.dm.getCoordinatesLocal().array.reshape(-1, 3)
        np.testing.assert_array_equal(quality._owned_cells(mesh.dm), cells)
        for name, normal in sides.items():
            side = petsc_dm_find_labeled_points_local(dm, name)
            np.testing.assert_allclose(new[side] @ normal, 0, atol=1.0e-12)
        assert uw.mpi.comm.allreduce(np.count_nonzero(new != coords)) > 0
        minimum_sj = quality._signed_quality(new[cells]).min(initial=np.inf)
        assert uw.mpi.comm.allreduce(minimum_sj, op=MPI.MIN) > minimum
        checked.append(True)

    monkeypatch.setattr(quality, "_improve_tetrahedra", check)
    uw.meshing.RegionalSphericalBox(
        radiusInner=0.5, simplex=True, in_memory=True, refinement=1, smooth_refinement=True, radial_grading=True
    )
    assert checked


@pytest.mark.tier_b
def test_condition_gradient():
    from underworld3.meshing._tetrahedral_quality import _condition

    points = np.array(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.2, 0.8, 0.0], [0.0, 0.2, 1.1]]]
    )
    _, gradient = _condition(points)
    step = np.cbrt(np.finfo(float).eps)
    for direction in np.eye(12).reshape(12, 1, 4, 3):
        plus, _ = _condition(points + step * direction, gradient=False)
        minus, _ = _condition(points - step * direction, gradient=False)
        np.testing.assert_allclose(
            (plus - minus) / (2 * step), (gradient * direction).sum(), atol=1.0e-9
        )
    inverted, _ = _condition(points[:, [1, 0, 2, 3]], gradient=False)
    assert np.isinf(inverted).all()
