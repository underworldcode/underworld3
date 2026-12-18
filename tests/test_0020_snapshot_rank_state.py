"""State-bearers whose state differs from rank to rank (``_per_rank = True``).

A disk snapshot keeps rank 0's copy of a state-bearer's state, which is right for
state that every rank holds alike (a clock, a history manager's settings). A
rank's part of a partitioned array, or of an external code, is per rank: the
snapshot keeps every rank's copy in a sidecar per rank, as it does for swarms.
Restoring calls the setters in key order on every rank, so a setter may be
collective. tests/parallel/test_0020_snapshot_rank_state_parallel.py runs the
same checks where the ranks differ.
"""

from dataclasses import dataclass, field, fields
from typing import ClassVar

import numpy as np
import pytest

import underworld3 as uw
from underworld3.checkpoint import SnapshottableState
from underworld3.utilities._api_tools import uw_object

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]

_restored = []


@dataclass
class _SharedState(SnapshottableState):
    values: np.ndarray = field(default_factory=lambda: np.zeros(3))


@dataclass
class _RankState(SnapshottableState):
    _per_rank: ClassVar[bool] = True
    values: np.ndarray = field(default_factory=lambda: np.zeros(3))
    clock: float = 0.0


class _Bearer(uw_object):
    def __init__(self, state):
        super().__init__()
        self._state = state
        uw.get_default_model()._register_state_bearer(self)

    @property
    def state(self):
        return self._state

    @state.setter
    def state(self, value):
        _restored.append(f"{type(self).__name__}_{self.instance_number}")
        self._state = value


def _model():
    uw.reset_default_model()
    model = uw.get_default_model()
    uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=0.5)
    return model


def _rank_values(offset=0.0):
    return np.arange(3, dtype=float) + 10.0 * uw.mpi.rank + offset


def _shared_path(tmp_path):
    return uw.mpi.comm.bcast(str(tmp_path / "state.snap.h5") if uw.mpi.rank == 0 else None, root=0)


def test_the_per_rank_flag_is_not_a_field():
    assert [f.name for f in fields(_RankState())] == [
        "_schema_version", "values", "clock"]
    assert _SharedState._per_rank is False and _RankState._per_rank is True


def test_disk_restore_gives_every_rank_its_own_state(tmp_path):
    model = _model()
    mine = _Bearer(_RankState(values=_rank_values(), clock=2.5))
    shared = _Bearer(_SharedState(values=_rank_values()))
    path = _shared_path(tmp_path)
    model.save_state(file=path)

    mine.state = _RankState(values=np.full(3, -1.0), clock=-1.0)
    shared.state = _SharedState(values=np.full(3, -1.0))
    model.load_state(path)

    verdicts = uw.mpi.comm.allgather((
        bool(np.array_equal(mine.state.values, _rank_values())),
        mine.state.clock == 2.5,
        # a shared state: rank 0's copy, on every rank
        bool(np.array_equal(shared.state.values, np.arange(3, dtype=float))),
    ))
    assert set(verdicts) == {(True, True, True)}, verdicts


def test_a_missing_sidecar_is_refused_on_every_rank(tmp_path):
    import os

    from underworld3.checkpoint.disk_snapshot import _bulk_dir_for

    model = _model()
    bearer = _Bearer(_RankState(values=_rank_values()))
    path = _shared_path(tmp_path)
    model.save_state(file=path)
    uw.mpi.barrier()
    sidecar = os.path.join(_bulk_dir_for(path), f"python_state.rank{uw.mpi.rank:04d}of{uw.mpi.size:04d}.h5")
    # guarded: a rank that raised here would leave the others in the barrier
    if uw.mpi.rank == uw.mpi.size - 1 and os.path.exists(sidecar):
        os.remove(sidecar)
    uw.mpi.barrier()
    bearer.state = _RankState(values=np.full(3, -1.0))
    with pytest.raises(ValueError, match="per-rank state"):
        model.load_state(path)
    assert np.array_equal(bearer.state.values, np.full(3, -1.0))


def test_setters_run_in_key_order_on_every_rank():
    model = _model()
    bearers = [_Bearer(_RankState(values=_rank_values(k))) for k in range(12)]
    token = model.save_state()
    del _restored[:]
    model.load_state(token)
    mine = [key for key in _restored if key.startswith("_Bearer_")]
    assert mine == sorted(mine)
    assert len(mine) == len(bearers)
    assert uw.mpi.comm.allgather(mine) == [mine] * uw.mpi.size
