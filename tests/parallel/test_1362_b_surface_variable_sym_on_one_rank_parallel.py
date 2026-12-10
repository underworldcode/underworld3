"""A surface variable's ``.sym`` is local; its proxy refreshes on every rank (#1362).

``SurfaceVariable.sym`` used to create and refresh its proxy mesh variable,
both collective, on the calling rank alone, so reading ``.sym`` on one rank
(an expression built or printed under ``if rank == 0``) hung the job. The
proxy now exists from the moment the variable is added, ``.sym`` returns its
symbol only, and the refresh happens where the numbers are read, agreed over
the ranks.

A dropped surface is freed by the garbage collector at different times on
different ranks; the refresh walks a list the mesh holds strongly, so the
ranks still agree on what to refresh.

Surface data is replicated: every rank holds the whole surface. Data written
differently on different ranks cannot give one proxy, so the agreed refresh
refuses it on every rank, naming the variable.

Run: mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_1362_b_surface_variable_sym_on_one_rank_parallel.py
"""
import gc

import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_2, pytest.mark.tier_b,
              pytest.mark.timeout(180)]

TRACE = np.array([[0.2, 0.3, 0.0], [0.5, 0.5, 0.0], [0.8, 0.7, 0.0]])


def _fault(name):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.1)
    return mesh, uw.meshing.Surface(name, mesh, TRACE)


def test_sym_read_on_one_rank_then_an_evaluate_on_every_rank():
    mesh, fault = _fault("f1362p")
    mu = fault.add_variable("mu", size=1)
    mu.data = np.full(fault.n_vertices, 0.25)
    expression = 3 * mu.sym[0]          # every rank, before the write
    local = np.asarray(mesh.X.coords)
    first = np.asarray(uw.function.evaluate(expression, local)).reshape(-1)
    assert np.allclose(first, 0.75, rtol=0, atol=1e-12)

    # after a write, the only .sym is one rank's (an expression printed under
    # `if rank == 0`); the evaluate on every rank must see the new values
    mu.data = np.full(fault.n_vertices, 0.5)
    if uw.mpi.rank == 0:
        print(mu.sym)
    result = np.asarray(uw.function.evaluate(expression, local)).reshape(-1)
    assert np.allclose(result, 1.5, rtol=0, atol=1e-12)


def test_data_differing_between_ranks_is_refused_on_every_rank():
    mesh, fault = _fault("f1362q")
    mu = fault.add_variable("mu", size=1)
    mu.data = np.full(fault.n_vertices, 0.25 + uw.mpi.rank)
    with pytest.raises(ValueError, match="'mu'.*differ between ranks"):
        uw.function.evaluate(mu.sym[0], np.asarray(mesh.X.coords))


def test_a_surface_dropped_and_collected_on_one_rank_only():
    mesh, fault = _fault("f1362r")
    T = uw.discretisation.MeshVariable("T1362r", mesh, 1)
    T.array[...] = 2.0
    mu = fault.add_variable("mu", size=1)
    mu.data = np.full(fault.n_vertices, 0.25)     # stale on every rank
    del fault, mu
    if uw.mpi.rank == 0:
        gc.collect()
    result = np.asarray(uw.function.evaluate(T.sym[0], np.asarray(mesh.X.coords))).reshape(-1)
    assert np.allclose(result, 2.0, rtol=0, atol=1e-12)
