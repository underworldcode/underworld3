"""#1436: a snapshot of meshes that share a name.

Mesh names are not unique: every mesh built from a DMPlex object is named
"plexmesh" (``add_fault`` leaves two of them), and two boxes built with the same
parameters share their gmsh cache path. Both snapshot routes found meshes by
name, so the file route read every stored mesh of a name into the last
registered mesh of that name, reported success and left the others as they
were; the in-memory route refused any model holding an ``add_fault`` mesh.

A snapshot must restore each mesh's own values, or refuse; it must never load
one mesh's values into another.
"""

import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]


def _faulted(cell_size=1 / 8):
    base = uw.meshing.UnstructuredSimplexBox(
        minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=cell_size, regular=False)
    return base.add_fault(("Flt", np.array([[0.3, 0.45], [0.7, 0.55]])))


def _box():
    return uw.meshing.UnstructuredSimplexBox(
        minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=1 / 8, regular=False)


def _values(var):
    return np.array(var.array)


def _two_meshes_one_name(make, names=("T", "T")):
    uw.reset_default_model()
    ma, mb = make(), make()
    assert ma.name == mb.name
    Ta = uw.discretisation.MeshVariable(names[0], ma, 1, degree=1)
    Tb = uw.discretisation.MeshVariable(names[1], mb, 1, degree=1)
    Ta.array[...] = 1.0
    Tb.array[...] = 2.0
    return uw.get_default_model(), Ta, Tb


def _forget_which_mesh_is_which(path):
    """Take out of a file what tells meshes of one name apart: a file written
    before #1436 holds only the name."""
    import h5py

    with h5py.File(path, "a") as f:
        for g in f["meshes"].values():
            for key in [k for k in g.attrs if k != "name" and k != "mesh_file"]:
                del g.attrs[key]
            for vg in g["variables"].values():
                if "global_size" in vg.attrs:
                    del vg.attrs["global_size"]


@pytest.mark.parametrize("make", [_faulted, _box], ids=["faulted", "box"])
def test_a_file_snapshot_restores_each_of_two_meshes_with_one_name(make, tmp_path):
    model, Ta, Tb = _two_meshes_one_name(make)
    path = str(tmp_path / "snap.h5")
    model.save_state(file=path)
    Ta.array[...] = 10.0
    Tb.array[...] = 20.0
    model.load_state(path)
    assert np.all(_values(Ta) == 1.0)
    assert np.all(_values(Tb) == 2.0)


def test_a_file_that_cannot_tell_two_meshes_apart_is_refused(tmp_path):
    model, Ta, Tb = _two_meshes_one_name(_faulted)
    path = str(tmp_path / "snap.h5")
    model.save_state(file=path)
    _forget_which_mesh_is_which(path)
    Ta.array[...] = 10.0
    Tb.array[...] = 20.0
    with pytest.raises(ValueError, match="plexmesh"):
        model.load_state(path)
    # refused before anything was read
    assert np.all(_values(Ta) == 10.0)
    assert np.all(_values(Tb) == 20.0)


def test_meshes_of_one_name_are_told_apart_by_their_variables(tmp_path):
    model, Ta, Sb = _two_meshes_one_name(_faulted, names=("T", "S"))
    path = str(tmp_path / "snap.h5")
    model.save_state(file=path)
    _forget_which_mesh_is_which(path)
    Ta.array[...] = 10.0
    Sb.array[...] = 20.0
    model.load_state(path)
    assert np.all(_values(Ta) == 1.0)
    assert np.all(_values(Sb) == 2.0)


def test_meshes_of_one_name_are_told_apart_by_their_size(tmp_path):
    uw.reset_default_model()
    ma, mb = _faulted(1 / 8), _faulted(1 / 6)
    assert ma.name == mb.name
    Ta = uw.discretisation.MeshVariable("T", ma, 1, degree=1)
    Tb = uw.discretisation.MeshVariable("T", mb, 1, degree=1)
    assert Ta.array.shape != Tb.array.shape
    Ta.array[...] = 1.0
    Tb.array[...] = 2.0
    model = uw.get_default_model()
    path = str(tmp_path / "snap.h5")
    model.save_state(file=path)
    # sizes are what this file is written with; the instance numbers go
    import h5py
    with h5py.File(path, "a") as f:
        for g in f["meshes"].values():
            if "instance_number" in g.attrs:
                del g.attrs["instance_number"]
    Ta.array[...] = 10.0
    Tb.array[...] = 20.0
    model.load_state(path)
    assert np.all(_values(Ta) == 1.0)
    assert np.all(_values(Tb) == 2.0)


def test_one_faulted_mesh_round_trips_through_a_file_split_nodes_included(tmp_path):
    """The case that already worked: the cut leaves a second mesh of the same
    name, without variables. Each node holds its own index, so the two copies
    of a split node differ and a swap would show."""
    uw.reset_default_model()
    mesh = _faulted()
    T = uw.discretisation.MeshVariable("T", mesh, 1, degree=1)
    T.array[:, 0, 0] = np.arange(T.array.shape[0], dtype=float)
    saved = _values(T)
    model = uw.get_default_model()
    path = str(tmp_path / "snap.h5")
    model.save_state(file=path)
    T.array[...] = 0.0
    model.load_state(path)
    assert np.array_equal(_values(T), saved)


def test_one_faulted_mesh_round_trips_in_memory():
    uw.reset_default_model()
    mesh = _faulted()
    T = uw.discretisation.MeshVariable("T", mesh, 1, degree=1)
    T.array[:, 0, 0] = np.arange(T.array.shape[0], dtype=float)
    saved = _values(T)
    model = uw.get_default_model()
    snap = model.save_state()
    T.array[...] = 0.0
    model.load_state(snap)
    assert np.array_equal(_values(T), saved)


@pytest.mark.parametrize("make", [_faulted, _box], ids=["faulted", "box"])
def test_an_in_memory_snapshot_restores_each_of_two_meshes_with_one_name(make):
    model, Ta, Tb = _two_meshes_one_name(make)
    snap = model.save_state()
    Ta.array[...] = 10.0
    Tb.array[...] = 20.0
    model.load_state(snap)
    assert np.all(_values(Ta) == 1.0)
    assert np.all(_values(Tb) == 2.0)
