# %% Choose the mesh and resolution. No fields or solver are created.
import argparse
import json
import resource
import sys
from time import perf_counter

parser = argparse.ArgumentParser()
parser.add_argument("--case", choices=["thieulot", "kramer"], default="thieulot")
parser.add_argument("--base", type=int, default=8)
parser.add_argument("--levels", type=int, default=1)
parser.add_argument("--ranks", type=int)
parser.add_argument("--file", action="store_true", help="Use the legacy disk transfer")
parser.add_argument("--algorithm", type=int, choices=[1, 10, 11])
parser.add_argument("--threads", type=int, default=1)
args, rest = parser.parse_known_args()
sys.argv[1:] = rest
if args.base < 1 or args.levels < 0:
    parser.error("Use a positive base and non-negative refinement count")

# %% Load the same MPI and PETSc installation as UW3.
import gmsh
import numpy as np
import underworld3 as uw
from mpi4py import MPI
from petsc4py import PETSc
from underworld3.utilities._plex_topology import closure_points
from underworld3.meshing._spherical_quality import _signed_quality

comm = uw.mpi.comm
if args.ranks and args.ranks != comm.size:
    raise RuntimeError(f"Expected {args.ranks} ranks, found {comm.size}")
radii = (
    {"Lower": 0.5, "Upper": 1.0}
    if args.case == "thieulot"
    else {"Lower": 1.22, "Upper": 2.22}
)
constructor = uw.meshing.SphericalShell
options = {}
if args.case == "kramer":
    constructor = uw.meshing.SphericalShellInternalBoundary
    radii["Internal"] = options["radiusInternal"] = 2.0

# %% Only the coarse shell is generated on rank zero. PETSc refines it after distribution.
PETSc.Log.begin()
comm.Barrier()
start = perf_counter()
mesh = constructor(
    radiusInner=radii["Lower"],
    radiusOuter=radii["Upper"],
    cellSize=1 / args.base,
    refinement=args.levels or None,
    in_memory=not args.file,
    gmsh_threads=args.threads,
    gmsh_algorithm=args.algorithm,
    **options,
)
elapsed = comm.allreduce(perf_counter() - start, op=MPI.MAX)
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
    2**20 if sys.platform == "darwin" else 1024
)
peaks = comm.gather(round(rss, 1))
events = {}
for key in (
    "GmshGenerate",
    "GmshExtract",
    "GmshWrite",
    "GmshPlex",
    "Distribute",
    "Hierarchy",
):
    seconds = PETSc.Log.Event("UW_" + key).getPerfInfo()["time"]
    events[key] = comm.allreduce(seconds, op=MPI.MAX)

# %% Check surface radii at every level. Exclude validation from creation time and RSS.
levels = mesh.multigrid_levels
assert len(levels) == args.levels + 1
errors = []
for level in levels:
    dm = level.dm
    lo, hi = dm.getDepthStratum(0)
    xyz = dm.getCoordinatesLocal().array.reshape(-1, 3)
    offsets = {}
    for name, radius in radii.items():
        label = dm.getLabel(name)
        vertices = np.array(
            [v - lo for v in range(lo, hi) if label.getValue(v) >= 0], dtype=int
        )
        assert comm.allreduce(vertices.size) > 0
        error = np.max(abs(np.linalg.norm(xyz[vertices], axis=1) - radius), initial=0.0)
        offsets[name] = float(comm.allreduce(error, op=MPI.MAX))
    errors.append(offsets)

# %% Measure owned tetrahedra in batches, without gathering the mesh.
first, last = dm.getHeightStratum(0)
numbers = dm.getCellNumbering().getIndices()
count = 0
volume = max_edge = 0.0
min_edge = min_quality = float("inf")
for begin in range(first, last, 32768):
    ids = np.arange(begin, min(begin + 32768, last), dtype=PETSc.IntType)
    ids = ids[numbers[ids - first] >= 0]
    if not len(ids):
        continue
    cells = closure_points(dm, ids, 0).reshape(-1, 4) - lo
    points = xyz[cells[:, [1, 0, 2, 3]]]
    quality = _signed_quality(points)
    a, b, c = (points[:, 1:] - points[:, :1]).transpose(1, 0, 2)
    six_volume = np.sum(a * np.cross(b, c), axis=1)
    count += len(ids)
    volume += float(six_volume.sum()) / 6
    min_quality = min(min_quality, float(quality.min()))
    for i in range(4):
        for j in range(i):
            edges = np.linalg.norm(points[:, i] - points[:, j], axis=1)
            min_edge = min(min_edge, float(edges.min()))
            max_edge = max(max_edge, float(edges.max()))

result = dict(
    vars(args),
    ranks=comm.size,
    gmsh=gmsh.__version__,
    petsc_bits=8 * np.dtype(PETSc.IntType).itemsize,
    nominal=1 / (args.base * 2**args.levels),
    seconds=elapsed,
    peak_mib_by_rank=peaks,
    stages_s=events,
    radius_errors=errors,
    cells=comm.allreduce(count),
    volume=comm.allreduce(volume),
    min_scaled_jacobian=comm.allreduce(min_quality, op=MPI.MIN),
    edge_min=comm.allreduce(min_edge, op=MPI.MIN),
    edge_max=comm.allreduce(max_edge, op=MPI.MAX),
)
if comm.rank == 0:
    print("MESH_RESULT", json.dumps(result, allow_nan=False), flush=True)
assert result["cells"] > 0 and result["min_scaled_jacobian"] > 0
assert max(max(v.values()) for v in errors) < 1.0e-9
