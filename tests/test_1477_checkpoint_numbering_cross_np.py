"""The numbering check of #1477 across rank counts, the same on every rank.

A 3-D box with a P2 field is written by ``write_checkpoint`` on one rank count
and read on another onto: the gmsh file it was built from, the mesh file saved
with the checkpoint, and two renumbered copies of the gmsh file (each cell's
vertices permuted; the cells in reverse order; see test_1477_checkpoint_numbering).

The saved point order of a file written in serial is the identity, and so is
the order of any gmsh file, so on development a serial file read on two ranks
onto a renumbered copy passed the order check and gave the wrong field. Read
directly (``same_layout=True``) on the rank count it was written on, it did
the same. Every rank must reach the same outcome, or the job hangs.

Both phases run as subprocesses of a serial pytest, through the MPI supervisor;
this file is also the worker (``python -m mpi4py <this file> write|read <dir>``).
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

CASES = ("control", "rebuilt", "perm", "rev")


def _field(coords):
    return np.asarray(coords) @ np.array([1.0, 2.0, 3.0])


def _write(out):
    import underworld3 as uw
    from test_1477_checkpoint_numbering import _variant

    source = os.path.join(out, "box.msh")
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0,) * 3, maxCoords=(1.0,) * 3,
                                             cellSize=0.25, filename=source)
    T = uw.discretisation.MeshVariable("T", mesh, 1, degree=2)
    T.data[:, 0] = _field(T.coords)
    mesh.write_checkpoint("ck", outputPath=out, meshVars=[T])
    if uw.mpi.rank == 0:
        for how in ("perm", "rev"):
            _variant(source, os.path.join(out, f"box_{how}.msh"), 3, how)
        Path(out, "written.json").write_text(json.dumps({"np": uw.mpi.size}))
    uw.mpi.barrier()


_REFUSALS = []


def _outcome(path, out, var_file="ck.T.00000.h5", **kwargs):
    import underworld3 as uw

    m = uw.discretisation.Mesh(path)
    T2 = uw.discretisation.MeshVariable("T", m, 1, degree=2)
    try:
        T2.read_checkpoint(os.path.join(out, var_file), data_name="T", **kwargs)
    except RuntimeError as err:
        _REFUSALS.append(str(err))
        return "refused, numbered" if "numbered" in str(err) else f"refused: {err}"
    except UserWarning as err:
        return f"warning raised: {'cannot be checked' in str(err)}"
    c = np.asarray(T2.coords)
    local = float(np.abs(np.asarray(T2.data[:, 0]) - _field(c)).max()) if len(c) else 0.0
    err = uw.mpi.comm.allreduce(local, op=uw.MPI.MAX)
    return "exact" if err < 1e-12 else f"wrong field, max error {err:.3f}"


def _read(out):
    import underworld3 as uw

    paths = {"control": "box.msh", "rebuilt": "ck.mesh.00000.h5",
             "perm": "box_perm.msh", "rev": "box_rev.msh"}
    results = {case: _outcome(os.path.join(out, paths[case]), out) for case in CASES}
    written_np = json.loads(Path(out, "written.json").read_text())["np"]
    if written_np == uw.mpi.size:
        results["rev, direct"] = _outcome(os.path.join(out, paths["rev"]), out,
                                          same_layout=True)
    # every refusal names the mesh file saved with the checkpoint
    results["refusals name ck.mesh.00000.h5"] = all("ck.mesh.00000.h5" in r for r in _REFUSALS)
    every_rank = uw.mpi.comm.gather(results, root=0)
    if uw.mpi.rank == 0:
        Path(out, "read.json").write_text(json.dumps(every_rank))


def _legacy(out):
    """A file without the numbering digest and without its mesh file (as written
    before #1477), read with warnings as errors: the warning is given on one
    rank, so it must be raised on every rank, or the others wait in the read."""
    import warnings

    import h5py
    import underworld3 as uw

    d = Path(out, "legacy")
    if uw.mpi.rank == 0:
        d.mkdir(exist_ok=True)
        var_file = d / "ck.T.00000.h5"
        var_file.write_bytes(Path(out, "ck.T.00000.h5").read_bytes())
        with h5py.File(var_file, "r+") as h5:
            groups = [h5]
            h5.visititems(lambda n, o: groups.append(o) if isinstance(o, h5py.Group) else None)
            for g in groups:
                for key in [k for k in g.attrs if k.startswith("uw_numbering")]:
                    del g.attrs[key]
    uw.mpi.barrier()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        got = _outcome(os.path.join(out, "box.msh"), out, var_file="legacy/ck.T.00000.h5")
    every_rank = uw.mpi.comm.gather(got, root=0)
    if uw.mpi.rank == 0:
        Path(out, "legacy.json").write_text(json.dumps(every_rank))


def _run(ranks, phase, out):
    root = Path(__file__).resolve().parents[1]
    launcher = [] if ranks == 1 else [str(Path(sys.executable).with_name("mpirun")), "-np", str(ranks)]
    command = [sys.executable, str(root / "scripts/mpi_supervisor.py"), "--silence", "120", "--",
               *launcher, sys.executable, "-m", "mpi4py", str(Path(__file__).resolve()), phase, str(out)]
    log = Path(out, f"{phase}_np{ranks}.log")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [str(Path(__file__).resolve().parent), os.environ.get("PYTHONPATH", "")]))
    with log.open("w") as fh:
        result = subprocess.run(command, cwd=out, stdout=fh, stderr=subprocess.STDOUT,
                                timeout=600, env=env)
    assert result.returncode == 0, log.read_text()[-4000:]


pytestmark = [pytest.mark.level_2, pytest.mark.timeout(900)]


@pytest.mark.tier_b
@pytest.mark.skipif(not Path(sys.executable).with_name("mpirun").exists(),
                    reason="needs mpirun beside the Python interpreter")
@pytest.mark.parametrize("write_np, read_np", [(1, 2), (2, 1), (2, 2)])
def test_the_numbering_check_across_rank_counts(tmp_path, write_np, read_np):
    import underworld3 as uw

    if uw.mpi.size != 1:
        pytest.skip("Run in serial; it launches its own MPI writer and reader.")
    _run(write_np, "write", tmp_path)
    _run(read_np, "read", tmp_path)
    every_rank = json.loads((tmp_path / "read.json").read_text())
    assert all(r == every_rank[0] for r in every_rank), every_rank
    got = every_rank[0]
    # a serial file is in the gmsh file's numbering; a parallel one is not
    assert got["control"] == ("exact" if write_np == 1 else "refused, numbered"), got
    assert got["rebuilt"] == "exact", got
    assert got["perm"] == got["rev"] == "refused, numbered", got
    if write_np == read_np:
        assert got["rev, direct"] == "refused, numbered", got
    assert got["refusals name ck.mesh.00000.h5"], got


@pytest.mark.tier_b
@pytest.mark.skipif(not Path(sys.executable).with_name("mpirun").exists(),
                    reason="needs mpirun beside the Python interpreter")
def test_a_warning_made_an_error_is_raised_on_every_rank(tmp_path):
    """The legacy-file warning, with warnings as errors, at np 2: given on rank 0
    alone, it left rank 1 waiting in the read's next collective (a hang, which
    the supervisor ends)."""
    import underworld3 as uw

    if uw.mpi.size != 1:
        pytest.skip("Run in serial; it launches its own MPI writer and reader.")
    _run(1, "write", tmp_path)
    _run(2, "legacy", tmp_path)
    every_rank = json.loads((tmp_path / "legacy.json").read_text())
    assert every_rank == ["warning raised: True"] * 2, every_rank


if __name__ == "__main__":
    {"write": _write, "read": _read, "legacy": _legacy}[sys.argv[1]](sys.argv[2])
