"""A PETSc reload read gives the field that was written, or refuses (#1310).

``read_checkpoint`` maps the file's points through the mesh's topology SF,
which maps from the file the mesh was loaded from. That holds when the mesh was
rebuilt from the checkpoint. The mesh that wrote the file was loaded from the
gmsh cache, whose points are numbered differently from np 2 on, and a read into
a second variable on it gave the wrong field, silently (max deviation 1.6 at the
nodes for a field of size about 2). ``load_from_h5_plex_vector`` loaded the
stored vector as it stood: wrong on a rebuilt mesh, and for a discontinuous
field at every np.

For a mesh loaded from disk the file's saved point order is compared with
the order in the mesh's source file. Serial in-memory reads can also verify
geometry and field rows against metadata written with the vector.
- the writing mesh, in the layout it wrote with, reads the vector back directly;
- a rebuilt mesh reads through the point map;
- a fresh parallel mesh without a verified point map is refused on every rank;
- when the source file cannot be read (gone or moved), only the writing mesh's
  own layout is trusted, at any np; a file with no saved order is read as before.
``load_from_h5_plex_vector`` is ``read_checkpoint``. A missing variable file is
an error on every rank, and ``read_timestep`` of a payload-only file reads the
payload (#1310).
"""
import os
import tempfile

import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b, pytest.mark.timeout(300)]


def _box():
    return uw.meshing.UnstructuredSimplexBox(minCoords=(0, 0), maxCoords=(1, 1),
                                             cellSize=1 / 12, qdegree=3)


def _field(c):
    return np.sin(3 * c[:, 0]) * np.cos(2 * c[:, 1]) + c[:, 0] if len(c) else np.empty(0)


def _max_deviation(var):
    c = np.asarray(var.coords)
    local = float(np.abs(np.asarray(var.array[:, 0, 0]) - _field(c)).max()) if len(c) else 0.0
    return uw.mpi.comm.allreduce(local, op=uw.MPI.MAX)


@pytest.fixture
def written():
    mesh = _box()
    T = uw.discretisation.MeshVariable("T", mesh, 1, degree=2)
    T.array[:, 0, 0] = _field(np.asarray(T.coords))
    out = uw.mpi.comm.bcast(tempfile.mkdtemp() if uw.mpi.rank == 0 else None)
    mesh.write_timestep("ck", index=0, outputPath=out, meshVars=[T], petsc_reload=True)
    return mesh, os.path.join(out, "ck.mesh.T.00000.h5"), os.path.join(out, "ck.mesh.00000.h5")


def test_read_checkpoint_on_the_writing_mesh(written):
    mesh, var_file, _ = written
    R = uw.discretisation.MeshVariable("R_writer", mesh, 1, degree=2)
    R.read_checkpoint(var_file, data_name="T")
    assert _max_deviation(R) < 1e-12


def test_read_checkpoint_on_the_rebuilt_mesh(written):
    _, var_file, mesh_file = written
    rebuilt = uw.discretisation.Mesh(mesh_file, qdegree=3)
    R = uw.discretisation.MeshVariable("R_rebuilt", rebuilt, 1, degree=2)
    R.read_checkpoint(var_file, data_name="T")
    assert _max_deviation(R) < 1e-12


def test_read_checkpoint_on_another_mesh_is_refused_in_parallel(written):
    _, var_file, _ = written
    other = _box()
    R = uw.discretisation.MeshVariable("R_other", other, 1, degree=2)
    if uw.mpi.size == 1:
        R.read_checkpoint(var_file, data_name="T")      # one numbering serially
        assert _max_deviation(R) < 1e-12
        return
    message = None
    try:
        R.read_checkpoint(var_file, data_name="T")
    except RuntimeError as err:
        message = str(err)
    messages = uw.mpi.comm.allgather(message)
    assert messages[0] is not None and "point map may not apply" in messages[0], messages
    assert len(set(messages)) == 1


@pytest.mark.parametrize("on", ["writing", "rebuilt"])
def test_load_from_h5_plex_vector(written, on):
    mesh, var_file, mesh_file = written
    target = mesh if on == "writing" else uw.discretisation.Mesh(mesh_file, qdegree=3)
    R = uw.discretisation.MeshVariable(f"L_{on}", target, 1, degree=2)
    R.load_from_h5_plex_vector(var_file, data_name="T")
    assert _max_deviation(R) < 1e-12


# #1310: a file written with create_xdmf=False holds no fields/ group.
# read_timestep's rank 0 raised KeyError there while the other ranks waited in
# a bcast. It now reads the file's PETSc payload through read_checkpoint.

@pytest.mark.parametrize("into", ["T", "U"])
def test_read_timestep_of_a_payload_only_file(into):
    mesh = _box()
    T = uw.discretisation.MeshVariable("T", mesh, 1, degree=2)
    T.array[:, 0, 0] = _field(np.asarray(T.coords))
    out = uw.mpi.comm.bcast(tempfile.mkdtemp() if uw.mpi.rank == 0 else None)
    mesh.write_timestep("ck", index=0, outputPath=out, meshVars=[T],
                        create_xdmf=False, petsc_reload=True)
    R = T if into == "T" else uw.discretisation.MeshVariable(into, mesh, 1, degree=2)
    R.read_timestep("ck", "T", 0, outputPath=out)
    assert _max_deviation(R) < 1e-12


@pytest.mark.parametrize("route", ["read_checkpoint", "load_from_h5_plex_vector"])
def test_a_discontinuous_field_reads_back(route):
    """A DG P1 field, read back on the writing mesh. load_from_h5_plex_vector
    read /fields/<name>, which is not in vector order: wrong by 0.06 at every
    np, the writing mesh included."""
    mesh = _box()
    D = uw.discretisation.MeshVariable("D", mesh, 1, degree=1, continuous=False)
    D.array[:, 0, 0] = _field(np.asarray(D.coords))
    out = uw.mpi.comm.bcast(tempfile.mkdtemp() if uw.mpi.rank == 0 else None)
    mesh.write_timestep("dg", index=0, outputPath=out, meshVars=[D], petsc_reload=True)
    R = uw.discretisation.MeshVariable("R_dg", mesh, 1, degree=1, continuous=False)
    getattr(R, route)(os.path.join(out, "dg.mesh.D.00000.h5"), data_name="D")
    assert _max_deviation(R) < 1e-12


@pytest.mark.parametrize("change", ["geometry", "degree"])
def test_unverified_in_memory_layout_is_refused(written, change):
    """Similar mesh sizes or matching variable names cannot prove field order."""
    _, var_file, _ = written
    other = _box()
    if change == "geometry":
        other.deform(np.asarray(other.X.coords) + np.array([0.125, 0.0]))
    target = uw.discretisation.MeshVariable(
        "R_unverified", other, 1, degree=1 if change == "degree" else 2
    )
    with pytest.raises(RuntimeError, match="point map may not apply"):
        target.read_checkpoint(var_file, data_name="T")


@pytest.mark.skipif(uw.mpi.size != 1, reason="Serial layout metadata")
def test_missing_layout_requires_a_rebuilt_mesh(written):
    """Earlier files without a layout signature still load via a topology map."""
    import h5py

    _, var_file, mesh_file = written
    with h5py.File(var_file, "r+") as handle:
        del handle["restart/petsc/topologies/uw_mesh/dms/T"].attrs["uw_serial_layout"]
    fresh = uw.discretisation.MeshVariable("R_fresh", _box(), 1, degree=2)
    with pytest.raises(RuntimeError, match="point map may not apply"):
        fresh.read_checkpoint(var_file, data_name="T")
    mesh = uw.discretisation.Mesh(mesh_file, qdegree=3)
    restored = uw.discretisation.MeshVariable("R_restored", mesh, 1, degree=2)
    restored.read_checkpoint(var_file, data_name="T")
    assert _max_deviation(restored) < 1e-12


def test_a_rebuilt_mesh_whose_mesh_file_has_moved_is_refused(written):
    """The source the point order is checked against is gone: unverifiable at
    any np, np 1 included (a file written at np 3 and read at np 1 is numbered
    for another layout), so refused."""
    import shutil
    _, var_file, mesh_file = written
    out = uw.mpi.comm.bcast(tempfile.mkdtemp() if uw.mpi.rank == 0 else None)
    moved = os.path.join(out, "moved.mesh.00000.h5")
    if uw.mpi.rank == 0:
        shutil.copy(mesh_file, moved)
    uw.mpi.comm.barrier()
    rebuilt = uw.discretisation.Mesh(moved, qdegree=3)
    uw.mpi.comm.barrier()
    if uw.mpi.rank == 0:
        os.remove(moved)
    uw.mpi.comm.barrier()
    R = uw.discretisation.MeshVariable("R_moved", rebuilt, 1, degree=2)
    message = None
    try:
        R.read_checkpoint(var_file, data_name="T")
    except RuntimeError as err:
        message = str(err)
    messages = uw.mpi.comm.allgather(message)
    assert messages[0] is not None and "has gone" in messages[0], messages
    assert messages[0].count("moved.mesh.00000.h5") == 1, messages[0]   # the path once
    assert len(set(messages)) == 1


def test_a_missing_variable_file_is_an_error_on_every_rank():
    mesh = _box()
    R = uw.discretisation.MeshVariable("R_missing", mesh, 1, degree=2)
    message = None
    try:
        R.read_checkpoint("/nonexistent/uw3_1302.T.00000.h5", data_name="T")
    except FileNotFoundError as err:      # the type a user's except clause expects
        message = str(err)
    messages = uw.mpi.comm.allgather(message)
    assert messages[0] is not None and "cannot open" in messages[0], messages
    assert len(set(messages)) == 1


def _to_the_old_layout(var_file):
    """Reload files written before 2026-09-18 keep their topologies at the file
    root, not under /restart/petsc."""
    import h5py
    if uw.mpi.rank == 0:
        with h5py.File(var_file, "a") as handle:
            handle.move("restart/petsc/topologies", "topologies")
    uw.mpi.comm.barrier()


def test_an_old_layout_file_is_checked_too(written):
    """Its saved order sits at the root: found there, the read is checked. It
    was called legacy and read unchecked, wrong by 1.6 on a fresh mesh at np 2
    and 3 with no error."""
    _, var_file, mesh_file = written
    _to_the_old_layout(var_file)
    rebuilt = uw.discretisation.Mesh(mesh_file, qdegree=3)
    R = uw.discretisation.MeshVariable("R_old_rebuilt", rebuilt, 1, degree=2)
    R.read_checkpoint(var_file, data_name="T")
    assert _max_deviation(R) < 1e-12
    F = uw.discretisation.MeshVariable("R_old_fresh", _box(), 1, degree=2)
    if uw.mpi.size == 1:
        F.read_checkpoint(var_file, data_name="T")
        assert _max_deviation(F) < 1e-12
        return
    message = None
    try:
        F.read_checkpoint(var_file, data_name="T")
    except RuntimeError as err:
        message = str(err)
    messages = uw.mpi.comm.allgather(message)
    assert messages[0] is not None and "point map may not apply" in messages[0], messages
    assert len(set(messages)) == 1
