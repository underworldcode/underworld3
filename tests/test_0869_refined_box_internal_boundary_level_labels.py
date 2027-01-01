"""A refined BoxInternalBoundary labels every level of its hierarchy (#1490).

The constructor reads its walls from gmsh's ``Face Sets`` and its regions from the
cell centroids. It used to do so on ``mesh.dm`` only, after the refinement
hierarchy was built, so the coarse levels had no wall labels: a Stokes solve with
geometric multigrid met the walls' constrained rows on the finest level only, and
PETSc's injection between levels failed (error 63).

Each level is checked against its own geometry, as a fresh labelling of that level
would mark it (a gmsh mesh at half the cell size is a different mesh, so cell
counts cannot be compared with one):

* a wall or ``Internal`` holds the facets whose vertices all lie on that plane
  and the vertices and edges of those facets, and no point off the plane (in
  parallel a rank also holds plane points whose facet is another rank's: the
  label is completed across ranks);
* ``All_Boundaries`` holds exactly the facets on the outer walls and nothing else,
  as ``markBoundaryFaces`` gives on a fresh build (64 on the 2-D refined mesh
  below, not the 96 that refining the coarse label gave: refinement carries the
  coarse facets' new midpoint vertices into the label);
* ``Inner`` and ``Outer`` split the cells by which side of the interface their
  centroid lies.

Then a Stokes solve with geometric multigrid converges with the walls held.
"""

import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b]

ZINT = 0.5


def box(kind, refinement):
    if kind in ("3d", "3d-morton", "3d-file"):
        options = {
            "3d": {},
            "3d-morton": {"parallel_partition": "morton"},
            "3d-file": {"in_memory": False},
        }[kind]
        return uw.meshing.BoxInternalBoundary(
            elementRes=(2, 2, 2), zelementRes=(1, 1), cellSize=1 / 2,
            minCoords=(0.0, 0.0, 0.0), maxCoords=(1.0, 1.0, 1.0), zintCoord=ZINT,
            simplex=True, refinement=refinement, **options)
    return uw.meshing.BoxInternalBoundary(
        elementRes=(4, 4), zelementRes=(2, 2), cellSize=1 / 4,
        minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), zintCoord=ZINT,
        simplex=(kind == "simplex"), refinement=refinement)


def _planes(dim):
    """Each named facet set: (axis, value). Outer walls first."""
    if dim == 2:
        walls = {"Bottom": (1, 0.0), "Top": (1, 1.0), "Left": (0, 0.0), "Right": (0, 1.0)}
    else:
        walls = {"Bottom": (2, 0.0), "Top": (2, 1.0), "Left": (0, 0.0), "Right": (0, 1.0),
                 "Front": (1, 0.0), "Back": (1, 1.0)}
    return walls, {"Internal": (dim - 1, ZINT)}


def level_label_faults(dm, mesh):
    """Every way ``dm``'s labels differ from a labelling of ``dm`` itself, on this
    rank's points (an empty list when they agree). Not collective."""
    dim = dm.getDimension()
    vS, vE = dm.getDepthStratum(0)
    fS, fE = dm.getHeightStratum(1)
    cS, cE = dm.getHeightStratum(0)
    csec = dm.getCoordinateSection()
    cvec = dm.getCoordinatesLocal().array
    xyz = {v: cvec[csec.getOffset(v):csec.getOffset(v) + dim] for v in range(vS, vE)}

    def verts(p):
        return [q for q in dm.getTransitiveClosure(p)[0] if vS <= q < vE]

    def closure(points):
        out = set()
        for p in points:
            out.update(int(q) for q in dm.getTransitiveClosure(p)[0])
        return out

    def held(name, value):
        if not dm.hasLabel(name):
            return None
        label = dm.getLabel(name)
        # a value this rank does not hold has no stratum (asking for it gives a
        # null index set, which must not be read)
        if value not in set(int(q) for q in label.getValueIS().getIndices()):
            return set()
        return set(int(q) for q in label.getStratumIS(value).getIndices())

    walls, internal = _planes(dim)
    on = {name: {f for f in range(fS, fE)
                 if all(abs(xyz[v][ax] - val) < 1e-9 for v in verts(f))}
          for name, (ax, val) in {**walls, **internal}.items()}
    pS, pE = dm.getChart()
    faults = []
    for b in mesh.boundaries:
        if b.name in on:
            got = held(b.name, b.value)
            # at least the closure of this rank's facets on the plane; in parallel
            # also the points on the plane whose facet is another rank's (the
            # label is completed across ranks), and never a point off the plane
            least = closure(on[b.name])
            ax, val = {**walls, **internal}[b.name]
            most = {q for q in range(pS, pE) if not cS <= q < cE
                    and all(abs(xyz[v][ax] - val) < 1e-9 for v in (verts(q) if q not in xyz else [q]))}
            if got is None or not least <= got <= most:
                faults.append(f"{b.name}: {None if got is None else len(got)} points, "
                              f"want {len(least)} to {len(most)}")
    outer = set().union(*(on[n] for n in walls))
    got = held("All_Boundaries", 1001)
    if got != outer:
        faults.append(f"All_Boundaries: {None if got is None else len(got)} points, "
                      f"want the {len(outer)} outer facets")
    centroid = {c: np.mean([xyz[v][dim - 1] for v in verts(c)]) for c in range(cS, cE)}
    for r, side in (("Inner", lambda z: z < ZINT), ("Outer", lambda z: z >= ZINT)):
        region = getattr(mesh.regions, r)
        got = held(r, region.value)
        want = {c for c, z in centroid.items() if side(z)}
        if got != want:
            faults.append(f"{r}: {None if got is None else len(got)} cells, want {len(want)}")
    return faults


def every_level_faults(mesh):
    """Faults on each level of the hierarchy and on ``mesh.dm``, gathered from every
    rank. Collective."""
    dms = list(mesh.dm_hierarchy) + [mesh.dm]
    local = []
    for k, dm in enumerate(dms):
        tag = "mesh.dm" if k == len(dms) - 1 else f"level {k}"
        local += [f"{tag}: {f}" for f in level_label_faults(dm, mesh)]
    return sorted(set().union(*uw.mpi.comm.allgather(set(local))))


def fmg_stokes(mesh):
    """Stokes with the walls held, geometric multigrid; returns the converged reason
    and the largest wall velocity. Collective."""
    x = mesh.X[0]
    v = uw.discretisation.MeshVariable("V", mesh, mesh.dim, degree=2)
    p = uw.discretisation.MeshVariable("P", mesh, 1, degree=1)
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.constitutive_model.Parameters.shear_viscosity_0 = 1
    force = [0] * mesh.dim
    force[-1] = sympy.sin(sympy.pi * x)
    stokes.bodyforce = sympy.Matrix(force)
    walls, _ = _planes(mesh.dim)
    for wall in walls:
        stokes.add_dirichlet_bc((0.0,) * mesh.dim, wall)
    stokes.petsc_use_pressure_nullspace = True
    stokes.tolerance = 1.0e-8
    stokes.solve()
    coords = np.asarray(v.coords)
    on_wall = np.zeros(len(coords), dtype=bool)
    for ax, val in walls.values():
        on_wall |= np.abs(coords[:, ax] - val) < 1e-9
    wall_v = float(np.abs(np.asarray(v.data)[on_wall]).max(initial=0.0))
    from mpi4py import MPI
    return (stokes.snes.getConvergedReason(),
            uw.mpi.comm.allreduce(wall_v, op=MPI.MAX),
            uw.mpi.comm.allreduce(float(np.abs(np.asarray(v.data)).max(initial=0.0)), op=MPI.MAX))


@pytest.mark.parametrize("kind, refinement", [("simplex", 1), ("simplex", 2), ("quad", 1),
                                               ("3d", 1), ("3d-morton", 2), ("3d-file", 1)])
def test_every_level_carries_the_labels(kind, refinement):
    mesh = box(kind, refinement)
    assert len(mesh.dm_hierarchy) == refinement + 1
    assert every_level_faults(mesh) == []


@pytest.mark.parametrize("kind", ["simplex", "quad", "3d", "3d-morton", "3d-file"])
def test_a_refined_box_solves_stokes_with_geometric_multigrid(kind):
    reason, wall_v, v_max = fmg_stokes(box(kind, 1))
    assert reason > 0, f"Stokes did not converge (reason {reason})"
    assert v_max > 1e-6, "the solve moved nothing: the check measures nothing"
    assert wall_v == 0.0, f"the walls moved by {wall_v}"

