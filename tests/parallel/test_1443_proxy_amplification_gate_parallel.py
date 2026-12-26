"""The order-1 nodal proxy stays bounded where the flow empties a corner, at np > 1 (#1443).

The default proxy fits each rank's nodes from that rank's own particles, so a node at a
rank seam sees particles on one side only, as a node in an emptied corner does. Its
row is gated the same way: every node, on every rank, lies within (A - 1) / 2 times
the particles' spread outside their range, A the amplification limit.
"""
import numpy as np
import pytest

import underworld3 as uw
from underworld3.utilities import rbf_stencil

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b,
              pytest.mark.timeout(300, method="thread"),
              pytest.mark.skipif(uw.mpi.size == 1, reason="the ranks' own particles at a seam")]


def test_every_ranks_nodes_stay_within_the_bound_after_a_step_that_empties_two_corners():
    cell = 0.1
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=cell, qdegree=3)
    v = uw.discretisation.MeshVariable("v", mesh, 2, degree=1)
    v.data[:, :] = [0.7, -0.7]
    swarm = uw.swarm.Swarm(mesh)
    S = uw.swarm.SwarmVariable("S", swarm, 1, proxy_degree=2)
    swarm.populate(fill_param=3)
    xy = np.asarray(swarm._particle_coordinates.data)
    S.data[:, 0] = 1.0 + 0.5 * np.tanh((xy[:, 0] - 0.85) / 0.05)
    swarm.advection(v.sym, cell)

    p = np.asarray(S.data[:, 0])
    pmin = min(uw.mpi.comm.allgather(float(p.min()) if len(p) else np.inf))
    pmax = max(uw.mpi.comm.allgather(float(p.max()) if len(p) else -np.inf))
    nodes = np.asarray(uw.function.evaluate(S.sym[0], np.asarray(S._meshVar.coords_nd))).ravel()
    margin = 0.5 * (rbf_stencil.PROXY_AMPLIFICATION_LIMIT - 1.0) * (pmax - pmin)
    ok = bool(nodes.min() >= pmin - margin and nodes.max() <= pmax + margin) if len(nodes) else True
    assert all(uw.mpi.comm.allgather(ok)), (nodes.min(), nodes.max(), pmin, pmax)
