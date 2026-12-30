"""A move releases the cell geometry cached for the old coordinates.

PETSc's assembly caches each cell geometry (``DMSNESGetFEGeom``,
``DMPlexGetFEGeom``) on the index set of points it integrates over, the depth
label's stratum of cells, under a key made from the quadrature of the
coordinate field. A move gives the mesh a new coordinate field and so a new
key, and the label's strata are shared by every clone of the DM. Before the fix
nothing removed the entries of earlier fields: after ``n`` moves the stratum
held ``n + 1`` geometries, and memory grew by a fixed amount per move (about
170 KB on a 2-D mesh of 2,592 cells). The solve also integrates a natural
condition on a boundary, whose point set is made afresh at each assembly; the
count covers every stratum of every label, so it would see a boundary stratum
start to hold geometry too.

The baseline is exact: the strata hold the geometry of the current coordinate
field only, so after any number of moves exactly as many as after the first
solve (1 on development 9f86a224 at rest, 5 after four moves).
"""

import numpy as np
import pytest
import sympy
from petsc4py import PETSc

import underworld3 as uw

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b]

_KEYS = ("DMSNESGetFEGeom", "DMPlexGetFEGeom")


def _cached_geometries(dm, first_id):
    """Geometries composed on the strata of ``dm``'s labels under any key made
    since ``first_id``. Keys are ``<name>_<quadrature id>\\n``; object ids only
    grow, so every key made since is below the id of a new object."""
    probe = PETSc.IS().createGeneral([], comm=PETSc.COMM_SELF)
    last_id = probe.getId()
    probe.destroy()
    count = 0
    for i in range(dm.getNumLabels()):
        label = dm.getLabel(dm.getLabelName(i))
        for value in label.getValueIS().getIndices():
            points = label.getStratumIS(value)
            count += sum(points.query(f"{key}_{k}\n") is not None
                         for key in _KEYS for k in range(first_id, last_id))
    return count


def _poisson(refinement):
    """Poisson on a unit box with a natural condition on the top, so the solve
    integrates over cells and over a boundary stratum."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                            cellSize=1 / 4, refinement=refinement)
    x, y = mesh.X
    u = uw.discretisation.MeshVariable("U", mesh, 1, degree=2)
    poisson = uw.systems.Poisson(mesh, u_Field=u)
    poisson.constitutive_model = uw.constitutive_models.DiffusionModel
    poisson.constitutive_model.Parameters.diffusivity = 1
    poisson.f = sympy.sin(sympy.pi * x)
    poisson.add_dirichlet_bc(0.0, "Bottom")
    poisson.add_natural_bc(x, "Top")
    return mesh, poisson


def _moved(coords, i):
    moved = coords.copy()
    moved[:, 1] += 0.01 * (i + 1) * np.sin(np.pi * coords[:, 0]) * np.sin(np.pi * coords[:, 1])
    return moved


@pytest.mark.parametrize("refinement", [None, 1], ids=["unrefined", "refined"])
def test_a_move_keeps_only_the_current_geometry(refinement):
    probe = PETSc.IS().createGeneral([], comm=PETSc.COMM_SELF)
    first_id = probe.getId()
    probe.destroy()

    mesh, poisson = _poisson(refinement)
    poisson.solve()
    held_at_rest = _cached_geometries(poisson.snes.getDM(), first_id)
    assert held_at_rest > 0, "the solve cached no geometry: the count measures nothing"

    coords = np.array(mesh.X.coords)
    for i in range(4):
        mesh.deform(_moved(coords, i))
        poisson.solve()
    held_after_moves = _cached_geometries(poisson.snes.getDM(), first_id)
    assert held_after_moves == held_at_rest, (
        f"{held_after_moves} cached geometries after 4 moves, {held_at_rest} at rest")
