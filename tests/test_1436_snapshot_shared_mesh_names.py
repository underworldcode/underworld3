"""#1436: a snapshot of meshes that share a name.

Mesh names are not unique: every mesh built from a DMPlex object is named
"plexmesh" (``add_fault`` leaves two of them), and two boxes built with the same
parameters share their gmsh cache path. Both snapshot routes found meshes by
name, so the file route read every stored mesh of a name into the last
registered mesh of that name, reported success and left the others as they
were; the in-memory route refused any model holding an ``add_fault`` mesh.

A snapshot must restore each mesh's own values, or refuse; it must never load
one mesh's values into another. A file is matched on what it records: the
name and each variable's name, components, degree and size. Two meshes that
agree on all of them are refused, since the order they are built in (and so
their instance numbers) can differ in a restarted run.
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


def _as_written_before_1436(path):
    """A file written before #1436: no variable sizes."""
    import h5py

    with h5py.File(path, "a") as f:
        for g in f["meshes"].values():
            for vg in g["variables"].values():
                del vg.attrs["global_size"]


@pytest.mark.parametrize("before_1436", [False, True], ids=["file", "older_file"])
@pytest.mark.parametrize("make", [_faulted, _box], ids=["faulted", "box"])
def test_a_file_of_two_meshes_it_cannot_tell_apart_is_refused(make, before_1436, tmp_path):
    model, Ta, Tb = _two_meshes_one_name(make)
    path = str(tmp_path / "snap.h5")
    model.save_state(file=path)
    if before_1436:
        _as_written_before_1436(path)
    Ta.array[...] = 10.0
    Tb.array[...] = 20.0
    with pytest.raises(ValueError, match="fit 2 of them"):
        model.load_state(path)
    # refused before anything was read
    assert np.all(_values(Ta) == 10.0)
    assert np.all(_values(Tb) == 20.0)


# A load is refused when nothing in the file tells two meshes apart, and by then
# the stored name cannot be changed; so the save says so, while mesh.name still can.

def _save_warnings(model, path):
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.save_state(file=path)
    return [w for w in caught if "share a name" in str(w.message)]


def test_saving_two_meshes_a_load_cannot_tell_apart_warns(tmp_path):
    model, Ta, Tb = _two_meshes_one_name(_faulted)
    warned = _save_warnings(model, str(tmp_path / "snap.h5"))
    assert len(warned) == 1 and "'plexmesh'" in str(warned[0].message)
    # still written: the load refuses it, it does not fail to find it
    with pytest.raises(ValueError, match="fit 2 of them"):
        model.load_state(str(tmp_path / "snap.h5"))


def test_saving_one_faulted_mesh_does_not_warn(tmp_path):
    uw.reset_default_model()
    mesh = _faulted()
    T = uw.discretisation.MeshVariable("T", mesh, 1, degree=1)
    T.array[...] = 1.0
    assert not _save_warnings(uw.get_default_model(), str(tmp_path / "snap.h5"))


def test_saving_two_meshes_a_load_can_tell_apart_does_not_warn(tmp_path):
    model, Ta, Sb = _two_meshes_one_name(_faulted, names=("T", "S"))
    assert not _save_warnings(model, str(tmp_path / "snap.h5"))


def test_a_restart_that_builds_the_meshes_in_the_other_order_is_refused(tmp_path):
    """The restart's meshes are the saved ones in the other order (instance
    numbers swapped, as a rebuilt script gives them). Matching by build order
    loaded each mesh's values into the other."""
    model, Ta, Tb = _two_meshes_one_name(_faulted)
    path = str(tmp_path / "snap.h5")
    model.save_state(file=path)
    ma, mb = Ta.mesh, Tb.mesh
    ma._uw_id, mb._uw_id = mb._uw_id, ma._uw_id
    Ta.array[...] = 10.0
    Tb.array[...] = 20.0
    with pytest.raises(ValueError, match="fit 2 of them"):
        model.load_state(path)
    assert np.all(_values(Ta) == 10.0)
    assert np.all(_values(Tb) == 20.0)


def test_two_stored_meshes_are_not_read_into_one(tmp_path):
    """Two boxes of one name saved, one of them dropped before the load: both
    stored meshes fit the one left."""
    import gc

    model, Ta, Tb = _two_meshes_one_name(_box)
    path = str(tmp_path / "snap.h5")
    model.save_state(file=path)
    mb = Tb.mesh
    del Tb, mb
    gc.collect()
    Ta.array[...] = 10.0
    with pytest.raises(ValueError, match="both fit one"):
        model.load_state(path)
    assert np.all(_values(Ta) == 10.0)


def test_meshes_of_one_name_are_told_apart_by_their_variables(tmp_path):
    model, Ta, Sb = _two_meshes_one_name(_faulted, names=("T", "S"))
    path = str(tmp_path / "snap.h5")
    model.save_state(file=path)
    _as_written_before_1436(path)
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
    Ta.array[...] = 10.0
    Tb.array[...] = 20.0
    model.load_state(path)
    assert np.all(_values(Ta) == 1.0)
    assert np.all(_values(Tb) == 2.0)


@pytest.mark.parametrize(
    "second",
    [dict(num_components=1, degree=2), dict(num_components=2, degree=1),
     dict(num_components=1, degree=1, continuous=False)],
    ids=["degree", "components", "continuity"])
def test_meshes_of_one_name_are_told_apart_by_how_their_variables_are_built(second, tmp_path):
    """In a file without sizes, only the variable's components, degree and
    continuity tell the meshes apart."""
    uw.reset_default_model()
    ma, mb = _faulted(), _faulted()
    Ta = uw.discretisation.MeshVariable("T", ma, 1, degree=1)
    Tb = uw.discretisation.MeshVariable("T", mb, **second)
    Ta.array[...] = 1.0
    Tb.array[...] = 2.0
    model = uw.get_default_model()
    path = str(tmp_path / "snap.h5")
    model.save_state(file=path)
    _as_written_before_1436(path)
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
