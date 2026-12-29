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


def _outcome(path, out, **kwargs):
    import underworld3 as uw

    m = uw.discretisation.Mesh(path)
    T2 = uw.discretisation.MeshVariable("T", m, 1, degree=2)
    try:
        T2.read_checkpoint(os.path.join(out, "ck.T.00000.h5"), data_name="T", **kwargs)
    except RuntimeError as err:
        return "refused, numbered" if "numbered" in str(err) else f"refused: {err}"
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
    every_rank = uw.mpi.comm.gather(results, root=0)
    if uw.mpi.rank == 0:
        Path(out, "read.json").write_text(json.dumps(every_rank))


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


if __name__ == "__main__":
    {"write": _write, "read": _read}[sys.argv[1]](sys.argv[2])
