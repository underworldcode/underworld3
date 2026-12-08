"""A plain swarm-variable write on one rank, then any reader on every rank.

The write marks the proxy stale on rank 0 only. ``.sym`` used to refresh on
the rank's own flag, and the refresh writes the proxy mesh variable, which is
collective: rank 0 entered it alone and hung, at the next ``.sym`` or inside
``evaluate`` (confirmed at np 2 and 3 on development, UNFILED 171). ``.sym``
now returns the symbol only, and every reader refreshes first, agreed over the
ranks. Each case writes on rank 0 only, reads on every rank, and then checks
that every rank's proxy is fresh. The values themselves are checked serially,
in ``tests/test_0123_*``.

Run: mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_0123_a_swarm_write_on_one_rank_then_any_reader_parallel.py
"""
import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_2, pytest.mark.tier_b,
              pytest.mark.timeout(120)]

POINTS = np.array([[0.3, 0.4], [0.6, 0.5], [0.45, 0.7]])


def _fresh_swarm(proxy_location="nodes"):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    swarm = uw.swarm.Swarm(mesh)
    s = uw.swarm.SwarmVariable("s", swarm, 1, proxy_degree=1,
                               proxy_location=proxy_location)
    swarm.populate(fill_param=2)
    s.array[...] = 0.0
    mesh.update_lvec()                 # every proxy fresh, on every rank
    return mesh, swarm, s


def _write_on_rank_0(s):
    if uw.mpi.rank == 0:
        s.array[...] = 1.0
    stale = uw.mpi.comm.allgather(bool(s._proxy_stale))
    assert stale[0] and not any(stale[1:]), stale


def _every_rank_fresh(s):
    stale = uw.mpi.comm.allgather(bool(s._proxy_stale))
    assert not any(stale), stale


READERS = {
    "sym then evaluate": lambda mesh, swarm, s: (s.sym, uw.function.evaluate(s.sym[0], POINTS)),
    "evaluate": lambda mesh, swarm, s: uw.function.evaluate(s.sym[0], POINTS),
    "evaluate rbf": lambda mesh, swarm, s: uw.function.evaluate(s.sym[0], POINTS, rbf=True),
    "evaluate evalf": lambda mesh, swarm, s: uw.function.evaluate(s.sym[0], POINTS, evalf=True),
    "global_evaluate": lambda mesh, swarm, s: uw.function.global_evaluate(s.sym[0], POINTS),
    "global_evaluate rbf": lambda mesh, swarm, s: uw.function.global_evaluate(
        s.sym[0], POINTS, rbf=True),
    "derivative fast": lambda mesh, swarm, s: uw.function.evaluate(
        s.sym[0].diff(mesh.N.base_scalars()[0]), POINTS, rbf=True),
    "collective refresh": lambda mesh, swarm, s: s._refresh_proxy_collective(),
    "integral": lambda mesh, swarm, s: uw.maths.Integral(mesh, s.sym[0]).evaluate(),
}


@pytest.mark.parametrize("reader", sorted(READERS))
def test_a_write_on_rank_0_then_a_reader_on_every_rank(reader):
    mesh, swarm, s = _fresh_swarm()
    _write_on_rank_0(s)
    READERS[reader](mesh, swarm, s)
    _every_rank_fresh(s)


def test_a_derivative_of_an_integration_point_proxy():
    mesh, swarm, s = _fresh_swarm("integration_points")
    _write_on_rank_0(s)
    uw.function.evaluate(s.sym[0].diff(mesh.N.base_scalars()[0]), POINTS)
    _every_rank_fresh(s)


def test_evaluate_gradient_of_the_proxy():
    from underworld3.function.gradient_evaluation import evaluate_gradient
    mesh, swarm, s = _fresh_swarm()
    _write_on_rank_0(s)
    evaluate_gradient(s._meshVar, POINTS)
    _every_rank_fresh(s)


def test_write_timestep(tmp_path_factory):
    mesh, swarm, s = _fresh_swarm()
    path = uw.mpi.comm.bcast(str(tmp_path_factory.mktemp("w")) if uw.mpi.rank == 0 else None)
    _write_on_rank_0(s)
    mesh.write_timestep("p", index=0, outputPath=path, swarmVars=[s])
    _every_rank_fresh(s)


def test_a_write_on_rank_0_before_migration_disabled_read_inside_it():
    mesh, swarm, s = _fresh_swarm()
    _write_on_rank_0(s)
    with swarm.migration_disabled():
        uw.function.evaluate(s.sym[0], POINTS)
        _every_rank_fresh(s)


def test_a_coordinate_write_on_rank_0_holds_the_refresh_on_every_rank():
    # the coordinate write is pending on rank 0 alone; every rank agrees to
    # leave the refresh to the exit
    mesh, swarm, s = _fresh_swarm()
    _write_on_rank_0(s)
    with swarm.migration_disabled():
        if uw.mpi.rank == 0:
            coords = swarm._particle_coordinates.data
            swarm._particle_coordinates.data[...] = 0.5 + 0.99 * (coords - 0.5)
        uw.function.evaluate(s.sym[0], POINTS)
        stale = uw.mpi.comm.allgather(bool(s._proxy_stale))
        assert stale[0], stale
    uw.function.evaluate(s.sym[0], POINTS)
    _every_rank_fresh(s)
