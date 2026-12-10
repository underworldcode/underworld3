"""A refused in-memory swarm restore leaves the swarm as it was (#1354).

``Swarm.apply_snapshot_payload`` removed every particle and re-added the saved
ones before it checked the payload's variables. A refusal (a variable missing,
an extra live variable, a shape that does not fit) then left the swarm rebuilt
with its variables unrestored, reading zero. The payload is now checked before
the population is touched, so a refusal changes nothing.

Run: pixi run python -m pytest tests/test_0122_a_refused_swarm_restore_leaves_the_swarm_as_it_was.py -v
"""
import numpy as np
import pytest

import underworld3 as uw
from underworld3.checkpoint.snapshot import SnapshotInvalidatedError

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]


@pytest.fixture
def swarm_s_t():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    swarm = uw.swarm.Swarm(mesh)
    s = uw.swarm.SwarmVariable("s", swarm, 1)
    t = uw.swarm.SwarmVariable("t", swarm, 1)
    swarm.populate(fill_param=1)
    s.array[...] = 7.0
    t.array[...] = 3.0
    return mesh, swarm, s, t


def _unchanged(swarm, s, t, coords):
    assert swarm.local_size == coords.shape[0]
    np.testing.assert_array_equal(np.asarray(swarm._particle_coordinates.data), coords)
    assert np.all(s.array[...] == 7.0)
    assert np.all(t.array[...] == 3.0)


def _one_row_too_many(saved):
    return np.zeros((saved.shape[0] + 1, *saved.shape[1:]))


def test_a_shape_mismatch_refuses_before_the_rebuild(swarm_s_t):
    _mesh, swarm, s, t = swarm_s_t
    coords = np.array(swarm._particle_coordinates.data, copy=True)
    payload = swarm.snapshot_payload()
    # the last variable, so the ones before it would be written first
    payload["vars"]["t"] = _one_row_too_many(payload["vars"]["t"])
    with pytest.raises(SnapshotInvalidatedError, match="shape mismatch"):
        swarm.apply_snapshot_payload(payload)
    _unchanged(swarm, s, t, coords)


def test_a_variable_missing_from_the_swarm_refuses_before_the_rebuild(swarm_s_t):
    _mesh, swarm, s, t = swarm_s_t
    coords = np.array(swarm._particle_coordinates.data, copy=True)
    payload = swarm.snapshot_payload()
    # first in the payload, so no variable is written before the refusal
    payload["vars"] = {"u": np.zeros_like(payload["vars"]["s"]), **payload["vars"]}
    with pytest.raises(SnapshotInvalidatedError, match="not present"):
        swarm.apply_snapshot_payload(payload)
    _unchanged(swarm, s, t, coords)


def test_a_live_variable_missing_from_the_payload_refuses_before_the_rebuild(swarm_s_t):
    _mesh, swarm, s, t = swarm_s_t
    coords = np.array(swarm._particle_coordinates.data, copy=True)
    payload = swarm.snapshot_payload()
    del payload["vars"]["t"]
    with pytest.raises(SnapshotInvalidatedError, match="not in the snapshot"):
        swarm.apply_snapshot_payload(payload)
    _unchanged(swarm, s, t, coords)


def test_a_valid_payload_still_restores(swarm_s_t):
    _mesh, swarm, s, t = swarm_s_t
    payload = swarm.snapshot_payload()
    s.array[...] = -1.0
    t.array[...] = -1.0
    swarm.apply_snapshot_payload(payload)
    assert np.all(s.array[...] == 7.0)
    assert np.all(t.array[...] == 3.0)
