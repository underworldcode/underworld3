"""Check nodal values across Gmsh transfer routes and MPI partitions."""

import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b, pytest.mark.timeout(300)]


def _mesh(directory, geometry, level, memory):
    options = dict(refinement=level or None, qdegree=3)
    if not memory:
        options.update(in_memory=False, filename=str(directory / "source.msh"))
    if geometry == "shell":
        return uw.meshing.SphericalShell(radiusInner=0.5, cellSize=0.55, **options)
    return uw.meshing.UnstructuredSimplexBox(
        minCoords=(0, 0, 0), maxCoords=(1, 1, 1), cellSize=0.4, **options
    )


def _fields(mesh):
    return [
        uw.discretisation.MeshVariable(name, mesh, components, degree=degree)
        for name, components, degree in (
            ("A", 1, 1), ("B", 1, 2), ("C", 1, 3),
            ("U", 3, 1), ("V", 3, 2), ("W", 3, 3),
        )
    ]


def _values(field):
    x, y, z = np.asarray(field.coords).T
    scalar = x + 2*y + 3*z + np.sin(3*x)*np.cos(2*y) + 0.7*x*z
    return np.column_stack((scalar, y - x*z, z + x*y))[:, :field.num_components]


def _write(directory, geometry, level, memory):
    mesh = _mesh(directory, geometry, level, memory)
    fields = _fields(mesh)
    for field in fields:
        field.array[:, 0, :] = _values(field)
    mesh.write_timestep("ck", index=0, outputPath=str(directory), meshVars=fields,
                        petsc_reload=True, create_xdmf=False)


def _read(directory, geometry, level, memory):
    mesh = _mesh(directory, geometry, level, memory)
    for field in _fields(mesh):
        field.read_checkpoint(str(directory / f"ck.mesh.{field.clean_name}.00000.h5"))
        error = np.abs(np.asarray(field.array[:, 0, :]) - _values(field))
        maximum = uw.mpi.comm.allreduce(float(error.max(initial=0)), op=uw.MPI.MAX)
        uw.pprint(f"{directory.name} {field.clean_name} max error {maximum:.3e}")
        assert maximum < 1.e-11, (field.clean_name, maximum)


@pytest.mark.parametrize("geometry", ["box", "shell"])
@pytest.mark.parametrize("level", [0, 1])
@pytest.mark.parametrize("memory", [True, False])
def test_checkpoint_transfer(tmp_path, geometry, level, memory):
    directory = uw.mpi.comm.bcast(tmp_path if uw.mpi.rank == 0 else None)
    _write(directory, geometry, level, memory)
    _read(directory, geometry, level, not memory)


@pytest.mark.parametrize("change", ["geometry", "degree"])
def test_incompatible_checkpoint_is_refused(tmp_path, change):
    directory = uw.mpi.comm.bcast(tmp_path if uw.mpi.rank == 0 else None)
    _write(directory, "box", 0, False)
    mesh = _mesh(directory, "box", 0, True)
    if change == "geometry":
        mesh.deform(np.asarray(mesh.X.coords) + np.array([0.125, 0., 0.]))
    degree = 1 if change == "degree" else 2
    field = uw.discretisation.MeshVariable("B", mesh, 1, degree=degree)
    with pytest.raises(RuntimeError, match="Checkpoint (vertices|field layout)"):
        field.read_checkpoint(str(directory / "ck.mesh.B.00000.h5"))


@pytest.mark.parametrize("memory", [False, True])
def test_legacy_checkpoint_transfer(tmp_path, memory):
    directory = uw.mpi.comm.bcast(tmp_path if uw.mpi.rank == 0 else None)
    source = _mesh(directory, "box", 1, memory)
    field = uw.discretisation.MeshVariable("C", source, 1, degree=3)
    field.array[:, 0, :] = _values(field)
    with pytest.warns(FutureWarning, match="write_checkpoint"):
        source.write_checkpoint("legacy", index=0, outputPath=str(directory), meshVars=[field])
    target = _mesh(directory, "box", 1, not memory)
    restored = uw.discretisation.MeshVariable("R", target, 1, degree=3)
    restored.read_checkpoint(str(directory / "legacy.C.00000.h5"), data_name="C")
    np.testing.assert_allclose(restored.array[:, 0, :], _values(restored), atol=1.e-11, rtol=0)


if __name__ == "__main__":
    # Separate launches exercise all writer/reader MPI sizes, including 4 -> 1.
    import argparse
    from itertools import product
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["write", "read"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--writers", type=int, nargs="+", default=[1, 2, 4])
    args = parser.parse_args()
    writers = [uw.mpi.size] if args.phase == "write" else args.writers
    for geometry, level, memory, writer in product(["box", "shell"], [0, 1], [True, False], writers):
        directory = args.root.resolve() / f"{geometry}-{level}-{memory}-{writer}"
        if args.phase == "write":
            directory.mkdir(parents=True, exist_ok=True)
            _write(directory, geometry, level, memory)
        else:
            _read(directory, geometry, level, not memory)
