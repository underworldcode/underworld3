"""A swarm refusal decided on one rank is raised on every rank.

Several swarm and checkpoint calls checked a rank-local condition and raised on
that rank alone, just before a collective step: a swarm holding particles on
one rank only (``populate``, ``add_variable``, ``SwarmVariable``), a directory
or file missing on one rank (``write_timestep``, ``SwarmVariable.read_timestep``,
``read_snapshot`` on a file system that is not shared), and a snapshot payload
that does not fit on one rank (``apply_snapshot_payload``). The raising rank
left; the others went on into the collective and hung. Each check is now agreed
over the ranks (``uw.mpi.collective_raise``), so every rank raises the first
failing rank's error.

The file-system cases fake the missing path on the last rank only.

Run: mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_0120_swarm_refusals_agreed_parallel.py
"""
import os

import numpy as np
import pytest
from mpi4py import MPI

import underworld3 as uw
from underworld3.checkpoint.snapshot import SnapshotInvalidatedError

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_2, pytest.mark.tier_b,
              pytest.mark.timeout(120)]

LAST = uw.mpi.size - 1


def _mesh():
    return uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)


def _rank_0_points(mesh):
    # a few of rank 0's own cell centroids, computed on every rank
    centroids = np.asarray(mesh._get_cell_radii()[1], dtype=float)[:, :2]
    return centroids[:5] if uw.mpi.rank == 0 else np.zeros((0, 2))


def _held_on_rank_0_only():
    mesh = _mesh()
    swarm = uw.swarm.Swarm(mesh)
    s = uw.swarm.SwarmVariable("s", swarm, 1)
    swarm.add_particles_with_coordinates(_rank_0_points(mesh))
    assert (swarm.local_size > 0) == (uw.mpi.rank == 0)
    return mesh, swarm, s


def _raised_everywhere(call, error, match):
    caught = None
    try:
        call()
    except error as err:
        caught = str(err)
    messages = uw.mpi.comm.allgather(caught)
    assert all(m is not None and match in m for m in messages), messages


def _missing_on_the_last_rank(monkeypatch, name, target):
    # os.path.<name> says the target is absent, on the last rank only
    if uw.mpi.rank == LAST:
        real = getattr(os.path, name)
        target = os.path.abspath(target)
        monkeypatch.setattr(os.path, name,
                            lambda p: False if os.path.abspath(p) == target else real(p))


def test_populate_refused_on_every_rank():
    _mesh_, swarm, _s = _held_on_rank_0_only()
    _raised_everywhere(lambda: swarm.populate(fill_param=1), RuntimeError,
                       "Cannot populate swarm")


def test_a_variable_on_a_populated_swarm_refused_on_every_rank():
    _mesh_, swarm, _s = _held_on_rank_0_only()
    _raised_everywhere(lambda: uw.swarm.SwarmVariable("t", swarm, 1), RuntimeError,
                       "Cannot add variable")


def test_add_variable_on_a_populated_swarm_refused_on_every_rank():
    _mesh_, swarm, _s = _held_on_rank_0_only()
    _raised_everywhere(lambda: swarm.add_variable("u", 1), RuntimeError,
                       "Cannot add variable")


def test_write_timestep_to_a_directory_missing_on_one_rank(tmp_path, monkeypatch):
    out = MPI.COMM_WORLD.bcast(str(tmp_path), root=0)
    mesh = _mesh()
    swarm = uw.swarm.Swarm(mesh)
    s = uw.swarm.SwarmVariable("s", swarm, 1)
    swarm.populate(fill_param=1)
    _missing_on_the_last_rank(monkeypatch, "exists", out)
    _raised_everywhere(lambda: swarm.write_timestep("t0120", "swarm", 0, swarmVars=[s],
                                                    outputPath=out),
                       RuntimeError, "does not exist")


def test_read_timestep_of_a_file_missing_on_one_rank(tmp_path, monkeypatch):
    out = MPI.COMM_WORLD.bcast(str(tmp_path), root=0)
    mesh = _mesh()
    swarm = uw.swarm.Swarm(mesh)
    s = uw.swarm.SwarmVariable("s", swarm, 1)
    swarm.populate(fill_param=1)
    swarm.write_timestep("t0120r", "swarm", 0, swarmVars=[s], outputPath=out)
    swarm_file = os.path.join(out, "t0120r.swarm.00000.h5")
    _missing_on_the_last_rank(monkeypatch, "isfile", swarm_file)
    _raised_everywhere(lambda: s.read_timestep("t0120r", "swarm", "s", 0, outputPath=out),
                       RuntimeError, "does not exist")


def test_read_snapshot_with_its_directory_missing_on_one_rank(tmp_path, monkeypatch):
    from underworld3.checkpoint import disk_snapshot
    path = MPI.COMM_WORLD.bcast(str(tmp_path / "state.h5"), root=0)
    _mesh()
    model = uw.get_default_model()
    model.save_state(file=path)
    bulk = disk_snapshot._bulk_dir_for(path)
    _missing_on_the_last_rank(monkeypatch, "isdir", bulk)
    _raised_everywhere(lambda: model.load_state(path), FileNotFoundError,
                       "bulk directory missing")


def test_a_snapshot_payload_that_does_not_fit_on_one_rank():
    mesh = _mesh()
    src = uw.swarm.Swarm(mesh)
    uw.swarm.SwarmVariable("s", src, 1)
    src.populate(fill_param=1)
    payload = src.snapshot_payload()
    if uw.mpi.rank == LAST:
        # one value too many for this rank's particles
        payload["vars"]["s"] = np.zeros((payload["vars"]["s"].shape[0] + 1,
                                         *payload["vars"]["s"].shape[1:]))
    _raised_everywhere(lambda: src.apply_snapshot_payload(payload),
                       SnapshotInvalidatedError, "shape mismatch")
