"""Index-variable writes in parallel: the collective contract (#1355).

A write to an ``IndexSwarmVariable`` refreshes its mask proxies, and that
refresh is collective (it writes mesh variables). So the write is collective:
every rank makes it, even a rank whose selection is empty. A write under a
rank-dependent ``if`` hangs, inside or outside a context (confirmed at np 2 and
3 on development). This is the rule mesh-variable writes follow
(``docs/developer/subsystems/data-access.md``, "Writes in Parallel").

Inside ``swarm.migration_control()`` the writes are deferred to the exit, which
every rank leaves together, so there the ranks may write unevenly. The exit's
flush used to pack each rank's own pending names, so a write on rank 0 alone
entered the refresh on rank 0 only, against the exit's next collective on the
other ranks, and hung. It now packs the union of the names pending on any rank,
in one order, so every rank enters each refresh.

The fail-first cases are the ``migration_control`` ones. The others pin the
contract and pass on both sides: the rank-uniform form of a write outside a
context and inside ``migration_disabled()``, and a plain ``SwarmVariable``
(whose write only marks the proxy stale, on the writing ranks, while the next
``.sym`` refresh is collective) written on every rank, or unevenly inside
``migration_control()``, then read symbolically on every rank.

Run: mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_0121_flush_pending_set_differs_by_rank_parallel.py
"""
import contextlib

import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_2, pytest.mark.tier_b,
              pytest.mark.timeout(120)]

PROXY_LOCATIONS = ["integration_points", "nodes"]


def _swarm_with_material(proxy_location):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    swarm = uw.swarm.Swarm(mesh)
    material = uw.swarm.IndexSwarmVariable("M", swarm, indices=2, proxy_degree=1,
                                           proxy_location=proxy_location)
    swarm.populate(fill_param=2)
    material.array[...] = 0
    return mesh, swarm, material


def _rank_0_holds_ones(swarm, variable):
    # read back from the DMSwarm, then checked on every rank together
    swarm._invalidate_canonical_data()
    expected = 1 if uw.mpi.rank == 0 else 0
    held = uw.mpi.comm.allgather(bool(np.all(variable.array[...] == expected)))
    assert all(held), held


@pytest.mark.parametrize("proxy_location", PROXY_LOCATIONS)
def test_an_index_write_on_rank_0_only_inside_migration_control(proxy_location):
    _mesh, swarm, material = _swarm_with_material(proxy_location)
    with swarm.migration_control():
        if uw.mpi.rank == 0:
            material.array[...] = 1
    _rank_0_holds_ones(swarm, material)


@pytest.mark.parametrize("proxy_location", PROXY_LOCATIONS)
@pytest.mark.parametrize("context", ["none", "migration_disabled"])
def test_an_index_write_every_rank_makes_with_an_empty_selection(context, proxy_location):
    # the contract's form: every rank writes, and off rank 0 the mask is empty
    _mesh, swarm, material = _swarm_with_material(proxy_location)
    mask = np.full(material.array.shape[0], uw.mpi.rank == 0)
    scope = swarm.migration_disabled() if context != "none" else contextlib.nullcontext()
    with scope:
        material.array[mask] = 1
    _rank_0_holds_ones(swarm, material)


def _plain_swarm_variable():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    swarm = uw.swarm.Swarm(mesh)
    s = uw.swarm.SwarmVariable("s", swarm, 1, proxy_degree=1)
    swarm.populate(fill_param=2)
    s.array[...] = 0.0
    s.sym          # every proxy fresh, on every rank
    return mesh, swarm, s


def test_a_plain_swarm_variable_written_by_every_rank_then_read_symbolically():
    # the contract's form: every rank writes, so every rank's proxy is stale,
    # and the next .sym refreshes on every rank together
    _mesh, swarm, s = _plain_swarm_variable()
    mask = np.full(s.array.shape[0], uw.mpi.rank == 0)
    s.array[mask] = 1.0
    s.sym
    _rank_0_holds_ones(swarm, s)


def test_a_plain_swarm_variable_written_unevenly_inside_migration_control():
    _mesh, swarm, s = _plain_swarm_variable()
    with swarm.migration_control():
        if uw.mpi.rank == 0:
            s.array[...] = 1.0
    s.sym          # stale alike on every rank after the agreed exit
    _rank_0_holds_ones(swarm, s)
