"""A checkpoint read onto a mesh numbered differently is refused (#1477).

``read_checkpoint`` maps the file's points onto the mesh through the topology
SF of the file the mesh was loaded from. A mesh with the same point counts but
another numbering passed the check on the saved point order (the identity for
any serial mesh that was never distributed), and values on edges and faces
landed on the wrong ones, with no error. DMPlex numbers edges and faces from the
order of the cells and of their vertices, so the same ``.msh`` file with its
cells listed in another order, or each cell's vertices in another order, is such
a mesh. P1 fields escape when only the vertex order changes; P2 does not.

The rows of the issue: a box with a P2 field ``T = x + 2y (+ 3z)`` is written
with ``write_checkpoint`` and read with ``Mesh(file)`` and ``read_checkpoint``
onto the same mesh file, unchanged, with each cell's vertices permuted (an even
permutation, so the orientation is kept), and with the cells in reverse order.
On development the two changed files read without an error, with largest errors
of 1.48 and 4.46 in 3-D (0.33 and 2.35 in 2-D).

A file now carries a digest of the writing mesh's numbering (each point's cone
and cone orientations, in the file's point numbers), compared on read with the
reading mesh's numbering in the same point numbers. A file written before has
no digest: it is checked against the mesh file saved beside it where there is
one, and read with a warning where there is not. The direct read
(``same_layout=True``, which disk snapshots use) is checked the same way.
"""

import os
import shutil

import h5py
import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a, pytest.mark.timeout(300)]


def _field(coords, dim):
    return np.asarray(coords) @ np.arange(1.0, dim + 1.0)


def _variant(source, path, dim, how):
    """``source`` rewritten to ``path`` with each cell's vertices permuted
    (``perm``, an even permutation) or the cells listed in reverse (``rev``)."""
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Verbosity", 0)
        gmsh.open(source)
        for edim, tag in gmsh.model.getEntities(dim):
            types, tags, nodes = gmsh.model.mesh.getElements(edim, tag)
            cells = np.asarray(nodes[0]).reshape(len(tags[0]), -1)
            if how == "perm":
                cells = cells[:, [1, 0, 3, 2]] if dim == 3 else cells[:, [1, 2, 0]]
            else:
                cells = cells[::-1]
            gmsh.model.mesh.removeElements(edim, tag)
            gmsh.model.mesh.addElements(edim, tag, [int(types[0])],
                                        [np.asarray(tags[0])], [cells.ravel()])
        gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
        gmsh.write(path)
    finally:
        gmsh.finalize()


@pytest.fixture(scope="module", params=[2, 3], ids=["2d", "3d"])
def written(request, tmp_path_factory):
    """A gmsh box with a P2 field written by ``write_checkpoint``, and the two
    renumbered copies of its mesh file."""
    dim = request.param
    d = tmp_path_factory.mktemp(f"ck{dim}d")
    source = str(d / "box.msh")
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0,) * dim, maxCoords=(1.0,) * dim,
                                             cellSize=0.25, filename=source)
    T = uw.discretisation.MeshVariable("T", mesh, 1, degree=2)
    T.data[:, 0] = _field(T.coords, dim)
    mesh.write_checkpoint("ck", outputPath=str(d), meshVars=[T])
    files = {"control": source, "rebuilt": str(d / "ck.mesh.00000.h5")}
    for how in ("perm", "rev"):
        files[how] = str(d / f"box_{how}.msh")
        _variant(source, files[how], dim, how)
    return dict(dim=dim, dir=d, files=files, var_file=str(d / "ck.T.00000.h5"),
                mesh_file=str(d / "ck.mesh.00000.h5"), writer=mesh, T=T)


def _read(written, which, var_file=None, **kwargs):
    m = uw.discretisation.Mesh(written["files"][which])
    T2 = uw.discretisation.MeshVariable("T", m, 1, degree=2)
    T2.read_checkpoint(var_file or written["var_file"], data_name="T", **kwargs)
    return float(np.abs(np.asarray(T2.data[:, 0]) - _field(T2.coords, written["dim"])).max())


def _legacy_copy(written, name, keep_mesh_file):
    """A copy of the variable file with no numbering digest, as files written
    before #1477 are, with or without the mesh file beside it."""
    d = written["dir"] / name
    d.mkdir(exist_ok=True)
    var_file = str(d / "ck.T.00000.h5")
    shutil.copy(written["var_file"], var_file)
    if keep_mesh_file:
        shutil.copy(written["mesh_file"], str(d / "ck.mesh.00000.h5"))
    with h5py.File(var_file, "r+") as h5:
        groups = [h5]
        h5.visititems(lambda n, o: groups.append(o) if isinstance(o, h5py.Group) else None)
        for g in groups:
            for key in [k for k in g.attrs if k.startswith("uw_numbering")]:
                del g.attrs[key]
    return var_file


@pytest.mark.parametrize("which", ["perm", "rev"])
def test_a_renumbered_mesh_is_refused_with_the_remedy(written, which):
    with pytest.raises(RuntimeError, match=r"(?s)numbered.*ck\.mesh\.00000\.h5"):
        _read(written, which)


@pytest.mark.parametrize("which", ["control", "rebuilt"])
def test_the_same_numbering_reads_exactly(written, which):
    assert _read(written, which) < 1e-12


def test_the_digest_is_saved_in_the_file(written):
    with h5py.File(written["var_file"], "r") as h5:
        found = list(h5.attrs)
        h5.visititems(lambda n, o: found.extend(k for k in o.attrs if k.startswith("uw_numbering"))
                      if isinstance(o, h5py.Group) else None)
    assert "uw_numbering_digest" in found


def test_a_file_without_a_digest_is_checked_against_its_mesh_file(written):
    var_file = _legacy_copy(written, "legacy_with_mesh", keep_mesh_file=True)
    with pytest.raises(RuntimeError, match="numbered"):
        _read(written, "perm", var_file=var_file)
    assert _read(written, "control", var_file=var_file) < 1e-12


def test_a_file_without_a_digest_or_mesh_file_is_read_with_a_warning(written):
    var_file = _legacy_copy(written, "legacy_alone", keep_mesh_file=False)
    with pytest.warns(UserWarning, match="cannot be checked"):
        err = _read(written, "control", var_file=var_file)
    assert err < 1e-12


def test_the_direct_read_refuses_a_renumbered_mesh(written):
    """``same_layout=True`` (the disk-snapshot read) loads the vector as it
    lies; on a mesh numbered differently that is the wrong field."""
    with pytest.raises(RuntimeError, match="numbered"):
        _read(written, "rev", same_layout=True)


def test_the_writing_mesh_still_reads_its_own_file_directly(written):
    mesh, T = written["writer"], written["T"]
    T3 = uw.discretisation.MeshVariable("T3", mesh, 1, degree=2)
    T3.read_checkpoint(written["var_file"], data_name="T", same_layout=True)
    assert np.array_equal(np.asarray(T3.data), np.asarray(T.data))
