"""Outflow walls at np > 1 (#1446): every rank removes its own leavers once, the count
is summed over the ranks, and a rank holding no part of the open wall takes part."""
import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b, pytest.mark.mpi(min_size=2),
              pytest.mark.timeout(300, method="thread")]


def _total(swarm):
    return uw.mpi.comm.allreduce(swarm.local_size)


def test_the_issues_box_loses_its_leavers_on_every_rank():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.1, qdegree=3)
    swarm = uw.swarm.Swarm(mesh)
    swarm.populate(fill_param=3)
    n0 = _total(swarm)
    y0 = np.asarray(swarm._particle_coordinates.data)[:, 1]
    leaving = uw.mpi.comm.allreduce(int((y0 < 0.25).sum()))
    swarm.outflow_boundaries = ["Bottom"]
    for _ in range(5):
        swarm.advection(sympy.Matrix([[0, -1]]), 0.05)
    assert _total(swarm) == n0 - leaving
    assert swarm.left_through == {"Bottom": leaving}
    y = np.asarray(swarm._particle_coordinates.data)[:, 1]
    assert uw.mpi.comm.allreduce(int((y < 1.0e-12).sum())) == 0


def test_a_closed_annulus_keeps_every_particle_on_every_rank():
    mesh = uw.meshing.Annulus(radiusInner=0.55, radiusOuter=1.0, cellSize=1.0 / 16, qdegree=2)
    swarm = uw.swarm.Swarm(mesh)
    swarm.populate(fill_param=3)
    n0 = _total(swarm)
    x, y = mesh.X
    r = sympy.sqrt(x**2 + y**2)
    for _ in range(5):
        swarm.advection(sympy.Matrix([[x / r, y / r]]), 0.02)
    assert _total(swarm) == n0
