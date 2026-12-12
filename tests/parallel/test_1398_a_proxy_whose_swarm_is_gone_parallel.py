"""A stale proxy whose swarm is gone is refused in parallel too (#1398), on
every rank together, also where the staleness, or the swarm's absence,
differs by rank.

An evaluate that reads a swarm proxy is collective: before any refresh it
agrees over the ranks which proxies can never be refreshed and are behind,
and every rank refuses together. Before, a rank that refused stopped while
the others waited in the refresh (case E below), and a swarm gone on some
ranks only left the others in a refresh alone (case B).

    python scripts/mpi_supervisor.py --silence 120 -- mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_1398_a_proxy_whose_swarm_is_gone_parallel.py
    python scripts/mpi_supervisor.py --silence 120 -- mpirun -n 3 python -m pytest --with-mpi tests/parallel/test_1398_a_proxy_whose_swarm_is_gone_parallel.py
"""
import gc

import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b,
              pytest.mark.timeout(180, method="thread")]

_POINTS = np.array([[0.5, 0.5], [0.1, 0.9]])
_EVALUATORS = {"evaluate": lambda e: uw.function.evaluate(e, _POINTS),
               "global_evaluate": lambda e: uw.function.global_evaluate(e, _POINTS)}

# (ranks that change the particles after the proxy was read fresh,
#  ranks that drop the swarm)
_CASES = {
    "swarm gone everywhere, stale on rank 0": ({0}, "all"),
    "swarm gone everywhere, stale on the last rank (E)": ({"last"}, "all"),
    "swarm gone on rank 0, stale on the last rank only (B)": ({"last"}, {0}),
    "swarm gone on rank 0, stale everywhere": ("all", {0}),
}


def _ranks(spec):
    if spec == "all":
        return set(range(uw.mpi.size))
    return {uw.mpi.size - 1 if r == "last" else r for r in spec}


def _orphaned_stale(location, stale_on, gone_on):
    uw.reset_default_model()
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=1.0 / 8, regular=False)
    swarm = uw.swarm.Swarm(mesh)
    var = uw.swarm.SwarmVariable("p1398", swarm, 1, proxy_location=location, proxy_degree=1)
    swarm.populate(fill_param=2)
    var.data[:, 0] = 1.0
    expression = var.sym[0]
    uw.function.global_evaluate(expression, _POINTS)                   # fresh everywhere
    if uw.mpi.rank in _ranks(stale_on):
        var.data[:, 0] = 5.0
    kept = [] if uw.mpi.rank in _ranks(gone_on) else [swarm]
    del swarm
    gc.collect()
    return expression, kept


def _refused(evaluate, expression):
    """Whether evaluating is refused as an orphaned stale proxy. Returns
    instead of raising, so a rank that is not refused still reaches the
    agreement below and the test fails rather than hangs there."""
    try:
        evaluate(expression)
    except RuntimeError as error:
        return "outlive" in str(error)
    return False


@pytest.mark.parametrize("case", list(_CASES))
@pytest.mark.parametrize("evaluator", list(_EVALUATORS))
@pytest.mark.parametrize("location", ["cells", "nodes"])
def test_every_rank_refuses_together(location, evaluator, case):
    expression, kept = _orphaned_stale(location, *_CASES[case])
    refused = _refused(_EVALUATORS[evaluator], expression)
    assert all(uw.mpi.comm.allgather(refused))


@pytest.mark.parametrize("evaluator", list(_EVALUATORS))
@pytest.mark.parametrize("location", ["cells", "nodes"])
def test_a_fresh_proxy_whose_variable_is_gone_is_refused_once_the_particles_move(location, evaluator):
    """The swarm lives; the variable went while its proxy was fresh, then the
    particles moved (mirrored in x, so they change ranks)."""
    uw.reset_default_model()
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=1.0 / 8, regular=False)
    swarm = uw.swarm.Swarm(mesh)

    def symbol_only():
        var = uw.swarm.SwarmVariable("w1398", swarm, 1, proxy_location=location, proxy_degree=1)
        swarm.populate(fill_param=2)
        var.data[:, 0] = np.asarray(swarm._particle_coordinates.data)[:, 0]
        expression = var.sym[0]
        uw.function.global_evaluate(expression, _POINTS)
        return expression

    expression = symbol_only()
    gc.collect()
    coords = swarm._particle_coordinates.data
    with swarm.migration_control():
        coords[:, 0] = 1.0 - coords[:, 0]
    refused = _refused(_EVALUATORS[evaluator], expression)
    assert all(uw.mpi.comm.allgather(refused))


@pytest.mark.parametrize("evaluator", list(_EVALUATORS))
def test_a_fresh_proxy_whose_variable_is_gone_is_refused_after_a_coordinate_write(evaluator):
    """As above, through the public setter: the write leaves the migration
    for later, and the swarm's population is not yet moved on."""
    uw.reset_default_model()
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=1.0 / 8, regular=False)
    swarm = uw.swarm.Swarm(mesh)

    def symbol_only():
        var = uw.swarm.SwarmVariable("w1398", swarm, 1, proxy_degree=1)
        swarm.populate(fill_param=2)
        var.data[:, 0] = np.asarray(swarm._particle_coordinates.data)[:, 0]
        expression = var.sym[0]
        uw.function.global_evaluate(expression, _POINTS)
        return expression

    expression = symbol_only()
    gc.collect()
    X = np.asarray(swarm._particle_coordinates.data).copy()
    X[:, 0] = 1.0 - X[:, 0]
    swarm.coords = X
    refused = _refused(_EVALUATORS[evaluator], expression)
    assert all(uw.mpi.comm.allgather(refused))
