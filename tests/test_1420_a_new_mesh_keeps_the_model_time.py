"""Building a mesh does not move the model time (#1420).

The model's clock is ``uw.get_default_model().tracker.time``; ``mesh.t`` is the
expression that carries it into kernels, and every solve repacks it from the clock
before solving. A new mesh used to rebuild ``t`` at 0, so between building a second
mesh and the next solve every reader of ``mesh.t`` (``evaluate``, a boundary value
computed in Python, an output time stamp) saw 0 although the model clock had not
moved. A new mesh now takes ``t`` from the model clock, as a solve does, so the
model time is unchanged whichever way a second mesh is made; a new model (after
``reset_default_model``) starts at 0.

The baseline is exact: ``mesh.t`` must equal the model clock.

Serial and under ``mpirun``: the routes below are collective and every rank
checks its own copy of the time.
"""

import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]

CLOCK = 5.0


def _box(**kwargs):
    return uw.meshing.UnstructuredSimplexBox(
        minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=0.25, **kwargs)


def _time_of(mesh):
    return float(uw.unwrap(mesh.t))


def _advance_the_clock():
    uw.reset_default_model()
    first = _box()
    uw.get_default_model().tracker.time = CLOCK
    # the clock reaches mesh.t at the next solve; pack it now as a solve does
    first._sync_time_from_model()
    assert _time_of(first) == CLOCK
    return first


def test_a_second_mesh_keeps_the_model_time():
    first = _advance_the_clock()
    second = _box()
    assert _time_of(first) == CLOCK, f"the first mesh's time became {_time_of(first)}"
    assert _time_of(second) == CLOCK, f"the second mesh's time is {_time_of(second)}"


def test_an_adapted_child_keeps_the_model_time():
    uw.reset_default_model()
    base = uw.meshing.UnstructuredSimplexBox(
        minCoords=(0, 0), maxCoords=(1, 1), cellSize=0.25, regular=True,
        refinement=1, qdegree=3)
    uw.get_default_model().tracker.time = CLOCK
    base._sync_time_from_model()
    metric = uw.discretisation.MeshVariable("M1420", base, 1, degree=1)
    band = sympy.exp(-(((base.N.x - 0.5) / 0.08) ** 2))
    metric.array[:, 0, 0] = np.asarray(
        uw.function.evaluate(1.0 / (0.07 + (0.01 - 0.07) * band) ** 2, metric.coords)
    ).reshape(-1)
    child = base.adapt(metric, max_levels=1)
    assert child is not base
    assert _time_of(base) == CLOCK, f"the base mesh's time became {_time_of(base)}"
    assert _time_of(child) == CLOCK, f"the adapted child's time is {_time_of(child)}"


def test_a_mesh_read_back_from_a_file_keeps_the_model_time(tmp_path):
    first = _advance_the_clock()
    path = uw.mpi.comm.bcast(str(tmp_path) if uw.mpi.rank == 0 else None, root=0)
    first.write_timestep("t1420", meshUpdates=False, outputPath=path, index=0)
    reread = uw.discretisation.Mesh(f"{path}/t1420.mesh.00000.h5")
    assert _time_of(first) == CLOCK, f"the first mesh's time became {_time_of(first)}"
    assert _time_of(reread) == CLOCK, f"the mesh read back has time {_time_of(reread)}"


def test_a_new_model_starts_its_clock_at_zero():
    _advance_the_clock()
    uw.reset_default_model()
    fresh = _box()
    assert _time_of(fresh) == 0.0, f"a mesh of a new model has time {_time_of(fresh)}"
