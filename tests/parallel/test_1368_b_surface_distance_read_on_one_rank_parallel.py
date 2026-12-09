"""A surface's distance field read on one rank does not hang (#1368).

``Surface.distance`` used to compute its field in the getter: creating the
mesh variables and writing them are collective, so a getter read on one rank
alone (an expression printed under ``if rank == 0``) after the geometry moved
hung the job. Every rank here builds its expression first; after a move
every rank makes, rank 0 alone reads the getter, then every rank evaluates
and must see the new distances.

Run: mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_1368_b_surface_distance_read_on_one_rank_parallel.py
"""
import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_2, pytest.mark.tier_b,
              pytest.mark.timeout(180)]

TRACE = np.array([[0.2, 0.3], [0.5, 0.5], [0.8, 0.7]])
MOVED = np.array([[0.1, 0.6], [0.5, 0.4], [0.9, 0.5]])


@pytest.mark.parametrize("getter", ["distance", "abs_distance"])
def test_a_getter_read_on_one_rank_after_a_move(getter):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.1)
    fault = uw.meshing.Surface(f"f1368p_{getter}", mesh, TRACE)
    fault.discretize()                      # every rank: fills the fields
    signed = fault.distance.sym[0]          # every rank, before the move
    nodes = np.asarray(mesh.X.coords)

    fault.set_control_points(MOVED)
    if uw.mpi.rank == 0:
        print(getattr(fault, getter).sym)   # one rank alone reads the getter
    # then every rank reads it once: a getter that did collective work would
    # leave rank 0 one collective ahead here, which cannot pair up
    getattr(fault, getter).sym
    result = np.asarray(uw.function.evaluate(signed, nodes)).reshape(-1)
    assert np.allclose(result, fault.signed_distance(nodes), rtol=0, atol=1e-12)
