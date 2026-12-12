"""A swarm or checkpoint refusal decided on one rank is raised on every rank.

Several swarm and checkpoint calls checked a rank-local condition and raised on
that rank alone, just before a collective step:

- a swarm holding particles on one rank only (``populate``, ``add_variable``,
  ``SwarmVariable``);
- a rank passing a badly shaped coordinate array (``add_particles_with_coordinates``);
- a directory or file missing on one rank, on a file system that is not shared
  (``write_timestep``, both ``read_timestep``, ``load_state`` of a disk snapshot);
- a snapshot payload that does not fit on one rank (swarm and mesh
  ``apply_snapshot_payload``);
- deferred writes that no longer fit the particle layout on one rank (the
  flush at a ``migration_control`` exit).

The raising rank left; the others went on into the collective and hung (or,
with nothing collective after the check, returned without an error). Each check
is now agreed over the ranks (``uw.mpi.collective_raise``), so every rank raises
the first failing rank's error, with the same class and the same text.

The file-system cases fake the missing path on one rank only.

Run: mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_0120_swarm_refusals_agreed_parallel.py
"""
import os

import h5py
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
    # a few of rank 0's own cell centroids; no points on the other ranks
    centroids = np.asarray(mesh._get_cell_radii()[1], dtype=float)[:, :2]
    return centroids[:5] if uw.mpi.rank == 0 else np.zeros((0, 2))


def _populated_swarm():
    mesh = _mesh()
    swarm = uw.swarm.Swarm(mesh)
    s = uw.swarm.SwarmVariable("s", swarm, 1)
    swarm.populate(fill_param=1)
    return mesh, swarm, s


def _held_on_rank_0_only():
    mesh = _mesh()
    swarm = uw.swarm.Swarm(mesh)
    s = uw.swarm.SwarmVariable("s", swarm, 1)
    swarm.add_particles_with_coordinates(_rank_0_points(mesh))
    # checked on every rank together, so a fixture fault fails, not hangs
    held = uw.mpi.comm.allgather(swarm.local_size > 0)
    assert held == [r == 0 for r in range(uw.mpi.size)], held
    return mesh, swarm, s


def _raised_everywhere(call, error, match):
    caught = None
    try:
        call()
    except Exception as err:      # any class: a rank must not leave the gather
        caught = (type(err).__name__, str(err))
    caught = uw.mpi.comm.allgather(caught)
    assert all(c is not None for c in caught), caught
    # one class and one text on every rank: the first failing rank's
    assert len(set(caught)) == 1, caught
    assert caught[0][0] == error.__name__ and match in caught[0][1], caught


def _on_rank(rank, monkeypatch, obj, name, fake):
    if uw.mpi.rank == rank:
        monkeypatch.setattr(obj, name, fake)


def _absent_on(rank, monkeypatch, name, target):
    # os.path.<name> says the target is absent, on one rank only
    real = getattr(os.path, name)
    target = os.path.abspath(target)
    _on_rank(rank, monkeypatch, os.path, name,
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


def test_a_flat_empty_array_on_some_ranks_refused_on_every_rank():
    # the common mistake: np.array([]) has shape (0,), not (0, dim)
    mesh = _mesh()
    swarm = uw.swarm.Swarm(mesh)
    _s = uw.swarm.SwarmVariable("s", swarm, 1)   # held: the swarm keeps weak references
    pts = _rank_0_points(mesh)          # collective (cell sizes): every rank
    if uw.mpi.rank != 0:
        pts = np.array([])
    _raised_everywhere(lambda: swarm.add_particles_with_coordinates(pts), ValueError,
                       "two dimensional")


def test_write_timestep_to_a_directory_missing_on_one_rank(tmp_path, monkeypatch):
    out = MPI.COMM_WORLD.bcast(str(tmp_path), root=0)
    _mesh_, swarm, s = _populated_swarm()
    _absent_on(LAST, monkeypatch, "exists", out)
    _raised_everywhere(lambda: swarm.write_timestep("t0120", "swarm", 0, swarmVars=[s],
                                                    outputPath=out),
                       RuntimeError, "does not exist")


def test_variable_read_timestep_of_a_file_the_reader_cannot_see(tmp_path, monkeypatch):
    # rank 0 alone reads the files, so it alone decides they are missing
    out = MPI.COMM_WORLD.bcast(str(tmp_path), root=0)
    _mesh_, swarm, s = _populated_swarm()
    swarm.write_timestep("t0120r", "swarm", 0, swarmVars=[s], outputPath=out)
    _absent_on(0, monkeypatch, "isfile", os.path.join(out, "t0120r.swarm.00000.h5"))
    _raised_everywhere(lambda: s.read_timestep("t0120r", "swarm", "s", 0, outputPath=out),
                       RuntimeError, "does not exist")


def test_swarm_read_timestep_of_a_file_missing_on_one_rank(tmp_path, monkeypatch):
    # every rank reads the coordinates (migrate=True)
    out = MPI.COMM_WORLD.bcast(str(tmp_path), root=0)
    mesh, swarm, s = _populated_swarm()
    swarm.write_timestep("t0120s", "swarm", 0, swarmVars=[s], outputPath=out)
    target = os.path.abspath(os.path.join(out, "t0120s.swarm.00000.h5"))
    real = h5py.File

    def _file(name, *args, **kwargs):
        if os.path.abspath(str(name)) == target:
            raise FileNotFoundError(f"no such file: {target}")
        return real(name, *args, **kwargs)

    _on_rank(LAST, monkeypatch, h5py, "File", _file)
    fresh = uw.swarm.Swarm(mesh)
    _raised_everywhere(lambda: fresh.read_timestep("t0120s", "swarm", 0, outputPath=out),
                       FileNotFoundError, "no such file")


def test_load_state_of_a_wrapper_unreadable_on_one_rank(tmp_path, monkeypatch):
    from underworld3.checkpoint import disk_snapshot
    path = MPI.COMM_WORLD.bcast(str(tmp_path / "state.h5"), root=0)
    _mesh()
    model = uw.get_default_model()
    model.save_state(file=path)

    def _missing(p):
        raise FileNotFoundError(f"no such file: {p}")

    _on_rank(LAST, monkeypatch, disk_snapshot, "read_snapshot_metadata", _missing)
    _raised_everywhere(lambda: model.load_state(path), FileNotFoundError, "no such file")


def test_load_state_with_its_bulk_directory_missing_on_one_rank(tmp_path, monkeypatch):
    from underworld3.checkpoint import disk_snapshot
    path = MPI.COMM_WORLD.bcast(str(tmp_path / "state.h5"), root=0)
    _mesh()
    model = uw.get_default_model()
    model.save_state(file=path)
    _absent_on(LAST, monkeypatch, "isdir", disk_snapshot._bulk_dir_for(path))
    _raised_everywhere(lambda: model.load_state(path), FileNotFoundError,
                       "bulk directory missing")


def test_a_swarm_payload_that_does_not_fit_on_one_rank():
    _mesh_, swarm, _s = _populated_swarm()
    payload = swarm.snapshot_payload()
    if uw.mpi.rank == LAST:
        # one value too many for this rank's particles
        saved = payload["vars"]["s"]
        payload["vars"]["s"] = np.zeros((saved.shape[0] + 1, *saved.shape[1:]))
    _raised_everywhere(lambda: swarm.apply_snapshot_payload(payload),
                       SnapshotInvalidatedError, "shape mismatch")


def test_a_mesh_payload_that_does_not_fit_on_one_rank():
    mesh = _mesh()
    T = uw.discretisation.MeshVariable("T", mesh, 1)
    payload = mesh.snapshot_payload()
    # the restore reads the version the snapshot captured, as
    # checkpoint.snapshot._build_mesh_payload passes it
    payload["captured_mesh_version"] = payload["mesh_version"]
    if uw.mpi.rank == LAST:
        saved = payload["vars"][T.clean_name]
        payload["vars"][T.clean_name] = np.zeros((saved.shape[0] + 1, *saved.shape[1:]))
    _raised_everywhere(lambda: mesh.apply_snapshot_payload(payload),
                       SnapshotInvalidatedError, "gvec shape changed")


def test_deferred_writes_that_no_longer_fit_on_one_rank():
    _mesh_, swarm, s = _populated_swarm()

    def _call():
        with swarm.migration_control():
            s.array[...] = 1.0              # deferred: packed at the exit
            if uw.mpi.rank == LAST:
                # the layout changes under the cached array on this rank only
                swarm.dm.addNPoints(1)

    _raised_everywhere(_call, RuntimeError, "Cannot flush deferred writes")


def test_variable_read_timestep_needs_the_files_on_the_reader_only(tmp_path, monkeypatch):
    # rank 0 alone reads: a file the other ranks cannot see is no refusal
    out = MPI.COMM_WORLD.bcast(str(tmp_path), root=0)
    _mesh_, swarm, s = _populated_swarm()
    s.array[...] = 2.0
    swarm.write_timestep("t0120n", "swarm", 0, swarmVars=[s], outputPath=out)
    s.array[...] = 0.0
    _absent_on(LAST, monkeypatch, "isfile", os.path.join(out, "t0120n.swarm.00000.h5"))
    raised = None
    try:
        s.read_timestep("t0120n", "swarm", "s", 0, outputPath=out)
    except Exception as err:
        raised = f"{type(err).__name__}: {err}"
    raised = uw.mpi.comm.allgather(raised)
    assert raised == [None] * uw.mpi.size, raised
    restored = uw.mpi.comm.allgather(bool(np.all(s.array[...] == 2.0)))
    assert all(restored), restored


def test_variable_read_timestep_whose_read_fails_on_the_reader(tmp_path, monkeypatch):
    # the files exist, but rank 0's read of them fails
    out = MPI.COMM_WORLD.bcast(str(tmp_path), root=0)
    _mesh_, swarm, s = _populated_swarm()
    swarm.write_timestep("t0120f", "swarm", 0, swarmVars=[s], outputPath=out)
    real = h5py.File

    def _file(name, *args, **kwargs):
        if str(name).endswith("t0120f.swarm.s.00000.h5"):
            raise OSError("unable to open file (truncated)")
        return real(name, *args, **kwargs)

    _on_rank(0, monkeypatch, h5py, "File", _file)
    _raised_everywhere(lambda: s.read_timestep("t0120f", "swarm", "s", 0, outputPath=out),
                       OSError, "truncated")


def test_a_flat_empty_array_in_the_migrating_global_add():
    mesh = _mesh()
    swarm = uw.swarm.Swarm(mesh)
    _s = uw.swarm.SwarmVariable("s", swarm, 1)
    pts = _rank_0_points(mesh)          # collective (cell sizes): every rank
    if uw.mpi.rank != 0:
        pts = np.array([])
    _raised_everywhere(lambda: swarm.add_particles_with_global_coordinates(pts, migrate=True),
                       ValueError, "two dimensional")


def test_mesh_payload_coordinates_that_do_not_fit_on_one_rank():
    mesh = _mesh()
    _T = uw.discretisation.MeshVariable("T", mesh, 1)
    payload = mesh.snapshot_payload()
    payload["captured_mesh_version"] = payload["mesh_version"]
    if uw.mpi.rank == LAST:
        coords = np.asarray(payload["coords"])
        payload["coords"] = np.zeros((coords.shape[0] + 1, *coords.shape[1:]))
    _raised_everywhere(lambda: mesh.apply_snapshot_payload(payload),
                       SnapshotInvalidatedError, "coordinate shape changed")
