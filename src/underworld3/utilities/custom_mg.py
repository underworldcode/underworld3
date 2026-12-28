"""
Custom geometric-multigrid prolongation injection.

Build the multigrid prolongation ``P`` **ourselves** (barycentric or RBF) from a
sequence of independent — possibly *non-nested* — coarse meshes, and install it
into a solver's PETSc ``PCMG`` via ``PC.setMGInterpolation``. The coarse
operators are then formed by Galerkin RAP (``Pᵀ A P``), exactly as UW3's FMG
already does.

Why
---
UW3's geometric FMG requires a nested ``refine()`` hierarchy with PETSc's exact
nested interpolation. That couples multigrid to uniform refinement and rules out
local adaptation / a dynamic node budget. PETSc's ``PCMG`` does **not** require
its transfer operator to come from the DM hierarchy, however: any prolongation
supplied with ``setMGInterpolation`` is used, and ``pc_mg_galerkin=both`` builds
consistent coarse operators from it. The prolongation "evaluate the coarse FE
function at the fine DOF coordinates" is exactly what the nested path computes —
so we can build it ourselves by barycentric (FE-exact) or RBF interpolation for
*any* coarse/fine pair. This decouples *how the mesh refines* from *what transfer
multigrid uses*.

Validated (scalar Poisson, refinement=2 box): custom barycentric ``P`` from
independent coarse meshes reaches FMG iteration counts (1–3 vs FMG 2). On a mesh
with **no** refine hierarchy (FMG unavailable → GAMG, 13 iters) custom-P
geometric MG converges in ~9 iters.

Notes
-----
* The finest level is the solver's real (BC-eliminated) operator space; its
  ``P`` rows are reduced to the global/MG ordering. Coarse levels use the full
  DOF coordinates of each coarse mesh (no BC reduction needed — Galerkin RAP and
  the finest reduction keep the coarse correction consistent).
* Injection happens at solver build time, *before* the first ``PCSetUp``: the
  first Galerkin assembly is built from our ``P`` directly, avoiding PETSc's
  ``MatProductReplaceMats`` shape error that a live matrix swap triggers.
* ``KSPSetDMActive(OPERATOR, False)`` stops PETSc re-deriving interpolation /
  operators from the DM hierarchy, so our explicit ``P`` is used.
"""

import os
from mpi4py import MPI
from typing import NamedTuple

import numpy as np
from petsc4py import PETSc

from underworld3.utilities import multigrid_options
from underworld3.utilities._petsc_tools import _fieldsplit_sub_ksps

__all__ = ["barycentric_prolongation", "rbf_prolongation", "inject_custom_mg",
           "CustomMGHierarchy", "set_custom_fmg", "sbr_refine", "sbr_refine_where",
           "nvb_refine"]


# --------------------------------------------------------------------------- #
#  Prolongation builders (return scipy CSR matrices)
# --------------------------------------------------------------------------- #
def _record(stats, outside, orphans_repaired=0):
    """Fill a caller's ``stats`` dict, if it passed one, with what a build saw:
    ``outside_hull``, the number of fine nodes outside the coarse hull (snapped to
    the nearest coarse node: a wrong row, not an empty one), ``outside``, their
    indices, and ``orphans_repaired``, the orphan columns repaired. The statistics
    belong to the call; a module-level record was read after an RBF build that
    never wrote it (#885)."""
    if stats is not None:
        outside = np.asarray(outside, dtype=np.int64)
        stats["outside_hull"] = int(outside.size)
        stats["outside"] = outside
        stats["orphans_repaired"] = int(orphans_repaired)


def barycentric_prolongation(coarse_coords, fine_coords, repair_orphans=True,
                             stats=None):
    """Prolongation by linear interpolation over a Delaunay triangulation of the
    coarse DOF cloud. Partition of unity (row sums = 1) and linear fields are
    reproduced exactly; fine points outside the coarse hull fall back to the
    nearest coarse DOF, and orphaned coarse DOFs are repaired below.

    .. note::

       This is **not** the coarse FE space's embedding, despite what this
       docstring claimed until 2026-07. It triangulates the coarse DOF *point
       cloud* from scratch and never consults the coarse mesh's cells, so
       "the coarse element containing the fine DOF" is only what gets used when
       the Delaunay triangulation happens to coincide with the mesh. Measured
       agreement between the two:

       ===========================  ==========  ==========  ==========
       case                         mesh cells  Delaunay    agreement
       ===========================  ==========  ==========  ==========
       2D uniform base, P1                 168         168       100 %
       2D adapt child, P1                  238         238      90.8 %
       3D uniform base, P1                 800         812      58.8 %
       3D adapt child, P1                 4685        5201      17.1 %
       3D adapt child, P2                 4685       39597         --
       ===========================  ==========  ==========  ==========

       Reproducing linears is enough for multigrid to converge well, which is
       why this works. But two limits follow. For P2 and above the coarse
       space is not represented exactly. And because Delaunay simplices do not
       respect mesh topology, on a non-convex domain or one with an internal
       interface (a fault) a simplex can bridge across the discontinuity and
       smear the coarse correction over it — predicted from the algorithm,
       not yet measured.

       Where a parent/child relation exists, prefer the exact nested transfer
       (#425), which is the true FE embedding, cannot bridge across features,
       and cannot orphan a coarse DOF.
    """
    import scipy.sparse as sp
    from scipy.spatial import Delaunay, cKDTree

    tri = Delaunay(coarse_coords)
    simp = tri.find_simplex(fine_coords)
    tree = cKDTree(coarse_coords)
    dim = coarse_coords.shape[1]
    rows, cols, vals = [], [], []
    for i in range(fine_coords.shape[0]):
        s = simp[i]
        if s < 0:  # outside coarse hull → nearest coarse DOF
            rows.append(i)
            cols.append(int(tree.query(fine_coords[i])[1]))
            vals.append(1.0)
            continue
        verts = tri.simplices[s]
        T = tri.transform[s]
        bary = T[:dim].dot(fine_coords[i] - T[dim])
        w = np.append(bary, 1.0 - bary.sum())
        for k in range(dim + 1):
            rows.append(i)
            cols.append(int(verts[k]))
            vals.append(float(w[k]))
    P = sp.csr_matrix((vals, (rows, cols)),
                      shape=(fine_coords.shape[0], coarse_coords.shape[0]))

    # Repair orphaned coarse DOFs (columns with no fine image). Point location
    # has LOCAL support, so a coarse DOF is reached only if some fine DOF lands
    # in a simplex touching it; move the fine coordinates (mesh.relax, boundary
    # snapping, free-surface deformation) and a coarse DOF can lose every fine
    # image. Its column goes to zero and the Galerkin coarse operator PᵀAP is
    # singular (#424).
    #
    # Give each orphan its nearest fine DOF as a pure injection (weight 1) —
    # exactly the fallback already used above for fine points outside the
    # coarse hull. Partition of unity is preserved (the row still sums to 1),
    # sparsity is preserved (~d+1 nnz/row), and the column is no longer empty.
    # Distinct rows are used so two orphans cannot claim the same fine DOF.
    # The alternative — switching to the global-support RBF builder — removes
    # the singularity but returns a DENSE transfer (nnz/row == n_coarse), which
    # makes PᵀAP dense and is unusable at production sizes.
    # In PARALLEL the repair is wrong by construction and is switched off by
    # the parallel builders: a rank sees only its own fine nodes, so a coarse
    # column reached from another rank (a ghost at a partition boundary, or
    # most of an all-gathered coarse cloud) looks orphaned here and the repair
    # overwrote a local fine row with a weight-one injection onto a coarse node
    # far away (measured: thousands of rows at distance 0.6-0.9 on a box of
    # length 3, and a velocity multigrid that needed 55 iterations on 8 ranks
    # against 4 in serial). Genuine orphans are dropped at install instead.
    orphans = (np.nonzero(np.asarray((P != 0).sum(axis=0)).ravel() == 0)[0]
               if repair_orphans else np.zeros(0, dtype=np.int64))
    _record(stats, np.nonzero(simp < 0)[0], orphans.size)
    if orphans.size:
        k = int(min(orphans.size + 8, fine_coords.shape[0]))
        _, cand = cKDTree(fine_coords).query(coarse_coords[orphans], k=k)
        cand = np.atleast_2d(cand)
        claimed, fixes = set(), {}
        for i, c in enumerate(orphans):
            for f in cand[i]:
                f = int(f)
                if f not in claimed:
                    claimed.add(f)
                    fixes[f] = int(c)
                    break
        if fixes:
            keep = ~np.isin(np.asarray(rows), list(fixes))
            rows = list(np.asarray(rows)[keep]) + list(fixes.keys())
            cols = list(np.asarray(cols)[keep]) + list(fixes.values())
            vals = list(np.asarray(vals)[keep]) + [1.0] * len(fixes)
            P = sp.csr_matrix((vals, (rows, cols)),
                              shape=(fine_coords.shape[0],
                                     coarse_coords.shape[0]))
    return P


def rbf_prolongation(coarse_coords, fine_coords, smooth=0.0):
    """RBF prolongation via the STANDARD local interpolator (#429).

    The sparse, linear-exact, kd-tree-based local RBF the rest of the code
    uses (``kdtree.interpolation_matrix``, ``order=1``: polyharmonic
    r² log r kernel + affine tail solved per target over its nearest
    neighbours — see ``docs/developer/subsystems/interpolation.md``).
    Replaces the original GLOBAL builder, which assembled and solved the
    dense coarse-cloud kernel matrix and returned a transfer with
    ``nnz/row == n_coarse`` — a rescue whose Galerkin coarse operators
    were dense too, and which had no conditioning path on large clouds
    (#429). Same kernel, same reproduction guarantees (constants and
    linears to machine precision), sparse support.

    A row-wise kNN builder guarantees nonzeros per ROW, never per COLUMN
    (#424): a coarse DOF outside every fine stencil still yields an empty
    column and a singular PᵀAP. The build loop's zero-column repair
    (nearest-fine-DOF injection) is the counterpart, for this builder and
    the barycentric one alike. ``smooth`` is accepted for signature
    compatibility and unused — locality is the conditioning here.
    """
    from underworld3 import kdtree

    kdt = kdtree.KDTree(np.ascontiguousarray(coarse_coords, dtype=float))
    return kdt.interpolation_matrix(
        np.ascontiguousarray(fine_coords, dtype=float), order=1)


def _drop_structural_zeros(P_csr, tol=1e-12):
    """Remove numerically-zero transfer weights that are STRUCTURALLY nonzero.

    A fine node coincident with a coarse node gets barycentric weights
    ``[1, ~1e-16, ~1e-16, ~1e-16]`` — an identity row in VALUE but a 4-entry
    row in STRUCTURE, and Galerkin RAP fills by structure. On a composite
    (placed/overlay) hierarchy the background is all such rows, so the junk
    entries fatten every coarse operator's background block level over level
    (measured 90 -> 265 -> 481 nnz/row down a 4-level tail, #629). Weights
    are O(1) partition-of-unity values, so ``tol`` cuts only float noise; a
    row cannot empty (its weights sum to 1)."""
    P = P_csr.tocsr()
    P.data[np.abs(P.data) < tol] = 0.0
    P.eliminate_zeros()
    return P


_BUILDERS = {"barycentric": barycentric_prolongation, "rbf": rbf_prolongation}


class CollectiveBuildError(RuntimeError):
    """A hierarchy-build failure raised on every rank together, from a verdict
    every rank holds (a builder that failed on any rank, a check on allreduced
    sizes), so the ranks can retry or degrade together (#886).
    ``builder_failure`` says the transfer builder itself failed, the one case
    a different builder can change; any other check failing again under
    another builder, the build degrades at once."""

    def __init__(self, message, builder_failure=False):
        super().__init__(message)
        self.builder_failure = builder_failure


def _require_serial(where):
    """Custom-P transfers are serial-only (experimental). The reduced maps use
    rank-local DOF indices and the prolongations assemble as serial AIJ; at np>1
    they would silently build wrong P / mis-numbered transfers. Parallel support
    (nested co-partitioned, rank-local P + MPIAIJ, global-section reduction) is a
    designed fast-follow — until then, fail loudly rather than wrong."""
    from underworld3 import mpi
    if mpi.size > 1:
        raise NotImplementedError(
            f"custom_mg ({where}): custom-P geometric MG is serial-only "
            f"(running on {mpi.size} ranks). Parallel (np>1) support is not yet "
            f"implemented; use preconditioner='fmg' (nested) or 'gamg' in parallel.")


# --------------------------------------------------------------------------- #
#  Local Skeleton-Based Refinement (no MMG; on-rank; conforming)
# --------------------------------------------------------------------------- #
_DM_ADAPT_REFINE = 1   # PETSc DM_ADAPT_REFINE


def _sbr_apply(dm, mark):
    """Clone ``dm``, let ``mark(clone, adapt_label)`` flag cells, and SBR-refine.
    Conforming (edge bisection + propagation, no hanging nodes), on-rank (no
    redistribution), no external mesh libraries. Cell geometry / marking is done
    on the CLONE (the un-cloned mesh DM raises err73 from computeCellGeometryFVM).

    IMPORTANT: ``dm_plex_transform_type`` is a *global* PETSc option; leaving it as
    ``refine_sbr`` breaks UW3's uniform ``dm.refine()`` (FMG hierarchy build) with
    PETSc error 73. It is set only for the duration of the call and restored."""
    opts = PETSc.Options()
    had = opts.hasName("dm_plex_transform_type")
    prev = opts.getString("dm_plex_transform_type") if had else None
    opts.setValue("dm_plex_transform_type", "refine_sbr")
    try:
        d = dm.clone()
        d.createLabel("adapt")
        lab = d.getLabel("adapt")
        lab.setDefaultValue(0)
        mark(d, lab)
        return d.adaptLabel("adapt")
    finally:
        if had:
            opts.setValue("dm_plex_transform_type", prev)
        else:
            opts.delValue("dm_plex_transform_type")


def sbr_refine(dm, cells):
    """SBR-refine an explicit list of ``cells``."""
    def mark(d, lab):
        for c in cells:
            lab.setValue(int(c), _DM_ADAPT_REFINE)
    return _sbr_apply(dm, mark)


def sbr_refine_where(dm, predicate):
    """SBR-refine cells whose centroid satisfies ``predicate(centroid)``."""
    def mark(d, lab):
        cs, ce = d.getHeightStratum(0)
        for c in range(cs, ce):
            if predicate(d.computeCellGeometryFVM(c)[1]):
                lab.setValue(c, _DM_ADAPT_REFINE)
    return _sbr_apply(dm, mark)


# --------------------------------------------------------------------------- #
#  Newest-vertex bisection (NVB) — GRADED refinement (serial Route A)
# --------------------------------------------------------------------------- #
def nvb_refine(dm, cells, boundaries=(), regions=()):
    """NVB-refine an explicit list of ``cells`` (serial, single level), returning a
    fresh interpolated ``DMPlex`` with boundary/region labels transferred.

    Counterpart to :func:`sbr_refine` but with a **bounded conforming closure**, so
    a marked cell deep in a uniform patch adds O(1) cells locally instead of
    draining the longest-edge path to the patch edge — the property that lets
    successive levels *grade* (see :mod:`underworld3.utilities.nvb`).

    Single-shot: builds an :class:`~underworld3.utilities.nvb.NVBMesh` from ``dm``
    (longest-edge seed), refines, and emits the DM. For a **multi-level** graded
    adapt, drive a *persistent* ``NVBMesh`` across levels instead (so the
    refinement-edge labelling — hence the similarity-class / shape-regularity bound
    — propagates parent→child); ``Mesh._adapt_nested(engine="nvb")`` does this.

    ``boundaries`` / ``regions`` are ``(name, value)`` iterables of labels to carry.
    """
    from underworld3.utilities.nvb import NVBMesh
    nvb = NVBMesh.from_dm(dm, boundaries=boundaries, regions=regions)
    nvb.refine(set(int(c) for c in cells))
    return nvb.to_dm(boundaries=boundaries, regions=regions, comm=dm.comm)


# --------------------------------------------------------------------------- #
#  Coordinate helpers
# --------------------------------------------------------------------------- #
def _to_petsc_aij(csr):
    csr = csr.tocsr()
    # Match the PETSc build's integer width for the CSR index arrays: a hard int32 cast
    # can overflow / mis-address entries on a 64-bit PetscInt build with large meshes.
    M = PETSc.Mat().createAIJ(
        size=csr.shape,
        csr=(csr.indptr.astype(PETSc.IntType),
             csr.indices.astype(PETSc.IntType), csr.data),
    )
    M.assemble()
    return M


def _reduce_to_global(dm, full_coords):
    """Reduce full local DOF coordinates to the solver's global (BC-eliminated,
    MG-ordered) layout by scattering each component through ``localToGlobal``
    (which drops constrained boundary DOFs and reorders to global indices)."""
    lvec = dm.getLocalVec()
    gvec = dm.getGlobalVec()
    cdim = full_coords.shape[1]
    if lvec.getLocalSize() != full_coords.shape[0]:
        dm.restoreLocalVec(lvec)
        dm.restoreGlobalVec(gvec)
        raise RuntimeError(
            f"custom_mg: local DOF count {lvec.getLocalSize()} != coord count "
            f"{full_coords.shape[0]} — degree/continuity mismatch")
    out = np.zeros((gvec.getSize(), cdim))
    for c in range(cdim):
        lvec.array[:] = full_coords[:, c]
        dm.localToGlobal(lvec, gvec, addv=False)
        out[:, c] = gvec.array
    dm.restoreLocalVec(lvec)
    dm.restoreGlobalVec(gvec)
    return out


# --------------------------------------------------------------------------- #
#  Layer 1 — generalized FMG hierarchy (BC-reduced, adapter-agnostic)
#
#  INVARIANT (load-bearing): essential BCs are applied at EVERY level, so every
#  transfer maps reduced->reduced. PETSc native FMG does this automatically via
#  each level's constrained PetscSection; custom-P built from raw coordinates must
#  replicate it. Omitting it is fatal on an EXACTLY-nested hierarchy: a coarse
#  boundary DOF coincides with a BC-removed fine DOF -> zero column -> singular
#  Galerkin coarse operator. (See docs/developer/design/
#  GENERALIZED_FMG_HIERARCHY_AND_ADAPT.md.)
# --------------------------------------------------------------------------- #
def _field_subdm(dm, field_id):
    """Return the sub-DM for ``field_id`` (whole dm if single-field / None)."""
    if field_id is None:
        return dm
    try:
        if dm.getNumFields() <= 1:
            return dm
    except PETSc.Error:
        # Sanctioned: a DM whose DS is not created yet cannot report its
        # field count; treat it as single-field rather than mask a real
        # multi-field mistake with a broad swallow.
        return dm
    _iset, sub = dm.createSubDM(field_id)
    return sub


def _reduced_map(dm, field_id=None):
    """Reduced->full DOF map for a field on a BUILT DM (serial). Index ``k`` of
    the returned array is the local DOF that maps to global/MG index ``k`` —
    i.e. the BC-eliminated, MG-ordered layout the operator lives on.

    NOTE: serial-correct (uses local indices). Parallel correctness — mapping to
    *global* numbering across ranks — is a Phase-3 item (the supported parallel
    path keeps levels co-partitioned so this stays rank-local)."""
    sub = _field_subdm(dm, field_id)
    lv = sub.getLocalVec()
    n_full = lv.getLocalSize()
    lv.array[:] = np.arange(n_full)
    gv = sub.getGlobalVec()
    sub.localToGlobal(lv, gv, addv=False)
    r2f = gv.array.astype(int).copy()
    sub.restoreLocalVec(lv)
    sub.restoreGlobalVec(gv)
    return r2f, n_full


def _split_index_maps(dm, fields):
    """Index maps from each field's own global numbering into the global numbering
    of the split ``fields`` (as PCFieldSplit builds it with DMCreateSubDM).

    Returns ``{f: int64 array over field f's GLOBAL indices (complete, on every
    rank) -> split global index, "nloc": owned split size, "nglobal": split
    size}``. Both sub-DMs list OWNED parent-global indices, so the match is
    rank-local; the per-field maps are then all-gathered (they are needed for
    the coarse-side columns, which may be off-rank)."""
    m4 = dm.comm.tompi4py()
    is_s, sdm = dm.createSubDM(list(fields))
    ps = np.asarray(is_s.getIndices(), dtype=np.int64)
    gs = sdm.getGlobalVec()
    s0, s1 = gs.getOwnershipRange()
    nglobal = gs.getSize()
    sdm.restoreGlobalVec(gs)
    # The consistency checks below are decided per rank and followed by
    # collectives: each is reduced first, so a failure raises on every rank
    # instead of leaving the others waiting in the allgather.
    if m4.allreduce(int(s1 - s0 != ps.size), op=MPI.MAX):
        raise RuntimeError("custom_mg: split IS and split sub-DM disagree in size")
    order = np.argsort(ps, kind="stable")
    out = {"nloc": int(s1 - s0), "nglobal": int(nglobal), "s0": int(s0)}
    for f in fields:
        is_f, fdm = dm.createSubDM(f)
        pf = np.asarray(is_f.getIndices(), dtype=np.int64)
        gf = fdm.getGlobalVec()
        f0, f1 = gf.getOwnershipRange()
        fdm.restoreGlobalVec(gf)
        if m4.allreduce(int(f1 - f0 != pf.size), op=MPI.MAX):
            raise RuntimeError(f"custom_mg: field {f} IS and sub-DM disagree in size")
        k = np.searchsorted(ps[order], pf)
        outside = bool(pf.size) and bool(
            np.any(k >= ps.size) or np.any(ps[order][np.minimum(k, ps.size - 1)] != pf))
        if m4.allreduce(int(outside), op=MPI.MAX):
            raise RuntimeError(f"custom_mg: field {f}'s DOFs are not all in the split "
                               f"(owned on another rank?)")
        local = (s0 + order[k]).astype(np.int64)
        out[f] = np.concatenate(m4.allgather(local))
    return out


def _clone_dm_with_solver_discretisation(solver, coarse_mesh):
    """Clone a coarse mesh DM carrying the finest ``solver``'s discretisation.

    Copy the (built) solver's fields + DS onto the clone. The DS carries UW's
    exact essential-BC definitions (the custom essential-field boundaries), and
    is a topology-independent discretisation spec, so ``createDS`` constrains
    the matching boundary DOFs on ANY coarse mesh that carries the same
    boundary labels (nested or not). The resulting global section gives the
    same reduced map a full same-discretisation solver would — validated
    identical to the old ``level_solver_factory`` path. Leak-free: DM ops
    only, no SNES / JIT."""
    cdm = coarse_mesh.dm.clone()
    solver.dm.copyFields(cdm)
    solver.dm.copyDS(cdm)
    cdm.createDS()
    return cdm


def _coarse_reduced_map(solver, coarse_mesh, field_id=None):
    """A COARSE level's BC-constrained reduced map, with NO throwaway solver
    (see :func:`_clone_dm_with_solver_discretisation` for the copyDS trick).

    NOTE: serial, like ``_reduced_map`` (uses local indices); parallel correctness
    is a Phase-3 item."""
    cdm = _clone_dm_with_solver_discretisation(solver, coarse_mesh)
    return _reduced_map(cdm, field_id)


def _reduced_from_node_transfer(Pn, r2f_c, r2f_f, ncomp):
    """Interleave ``ncomp`` components of a node-level scalar ``Pn`` and drop the
    BC rows/columns — the half of :func:`_reduced_transfer` that does not care
    where the node weights came from."""
    import scipy.sparse as sp
    Pv = sp.kron(Pn, sp.eye(ncomp), format="csr")          # interleaved full vector
    return Pv.tocsr()[r2f_f, :][:, r2f_c]                  # reduced -> reduced


def _reduced_transfer(coarse_coords, fine_coords, r2f_c, r2f_f, ncomp, builder):
    """Build one prolongation reduced(coarse) -> reduced(fine):
    node-level scalar P -> interleave ``ncomp`` components -> drop BC rows/cols."""
    Pn = builder(coarse_coords, fine_coords)               # (n_f_nodes, n_c_nodes)
    return _reduced_from_node_transfer(_drop_structural_zeros(Pn),
                                       r2f_c, r2f_f, ncomp)


def _is_native_refine_pair(coarse_mesh, fine_mesh):
    """Are these two levels consecutive members of one native ``refine()``
    hierarchy? Decided by the ``_refine_slot`` tags ``_coarse_level_meshes``
    (and the requested-native arm of :func:`build_transfers`) stamp on the
    family — token identity plus consecutive level indices. Untagged levels
    (placed meshes, adapt generations, moved bases) answer False and keep
    their existing transfer routes."""
    sa = getattr(coarse_mesh, "_refine_slot", None)
    sb = getattr(fine_mesh, "_refine_slot", None)
    return (sa is not None and sb is not None
            and sa[0] is sb[0] and sb[1] == sa[1] + 1)


def nested_refine_pair_prolongation(coarse_mesh, fine_mesh, degree, continuous,
                                    coarse_coords=None, fine_coords=None,
                                    fine_vertices=None, coarse_vertices=None):
    """EXACT node-level prolongation for a native ``refine()`` pair, at ANY
    polynomial degree — the FE embedding of the coarse Lagrange space in the
    fine one. Returns a scipy CSR ``(n_fine_nodes, n_coarse_nodes)`` matrix,
    or ``None`` to decline (the caller falls back to the geometric builder).

    Why: the DOF clouds of degree >= 2 spaces do NOT nest even where the
    meshes do (an L1 edge node is no L0 node), so the point-located builders
    return scattered transfers whose Galerkin product runs 3-5x fatter per row
    than a native coarse operator (481 vs ~90-150 nnz/row measured, #629).
    PETSc's own ``DMCreateInterpolation`` general path is NOT the embedding
    either (measured: row sums to 1.375, quadratic reproduction error 1e-2).

    Construction (#425, the dual-basis identity): a Lagrange basis is dual to
    its nodal points, so with ``M[i,m] = mu_m(x_i)`` over a parent cell's own
    ``n`` nodes and ``B[t,m] = mu_m(x_t)`` at the fine nodes inside it, the
    weight block is ``W = B M^-1`` — no reference element, no per-degree
    formulae, no point location. Coordinates are pulled back through the
    parent's affine map first: raw monomials on a cell of size ``h`` give
    ``cond(M) ~ h^-k``, while under the pullback conditioning depends only on
    (degree, dim) — and the pulled-back coordinate is the barycentric vector,
    so the "is this fine node inside its parent?" guard is free.

    The parent relation itself is recovered from the two DMs: every fine
    vertex of a uniform refinement is an inherited coarse vertex or an exact
    edge midpoint (identified by bit equality, so a snapped/relaxed hierarchy
    declines rather than guesses), and the parent cell follows topologically
    (:func:`~underworld3.utilities.nvb.nested_cell_parents`). Structurally
    full rank: every coarse node is inherited into the fine level with weight
    1, so the zero-column failure (#424) cannot arise here.

    A fine level that has moved since it was refined is still its parent's
    child. ``fine_vertices`` and ``fine_coords`` are then its vertices and
    nodes on the geometry it was made in (``Mesh._transfer_vertices``,
    ``fault_mg.as_built_nodes``), and the embedding is the one the pair had
    before the move.
    """
    import itertools

    import scipy.sparse as sp
    from underworld3.utilities.nvb import (nested_cell_parents,
                                           nested_prolongation_from_dms)

    cdm, fdm = coarse_mesh.dm, fine_mesh.dm
    dim = cdm.getDimension()
    if cdm.getCoordinateDim() != dim:      # embedded surface: no affine pullback
        return None
    vP = nested_prolongation_from_dms(cdm, fdm, fine_vertices, coarse_vertices)
    if vP is None:
        return None
    parents = nested_cell_parents(cdm, fdm, vP)
    if parents is None:
        return None
    try:
        cn = coarse_mesh._cell_node_indices(degree, continuous)
        fn = fine_mesh._cell_node_indices(degree, continuous)
    except (NotImplementedError, AttributeError):
        return None

    Xc = (np.asarray(coarse_coords) if coarse_coords is not None
          else np.asarray(coarse_mesh._get_coords_for_basis(degree, continuous)))
    Xf = (np.asarray(fine_coords) if fine_coords is not None
          else np.asarray(fine_mesh._get_coords_for_basis(degree, continuous)))
    n_c, n_f = Xc.shape[0], Xf.shape[0]

    # One containing fine cell per fine node — any one: the parent interpolant
    # is continuous across parent faces, so the weights agree either way.
    owner = np.full(n_f, -1, dtype=np.int64)
    for k in range(fn.shape[0]):
        owner[fn[k]] = k
    if (owner < 0).any():
        return None

    ccS, ccE = cdm.getHeightStratum(0)
    cvS, cvE = cdm.getDepthStratum(0)
    vxy = np.ascontiguousarray(
        cdm.getCoordinatesLocal().array.reshape(-1, dim)
        if coarse_vertices is None else coarse_vertices)
    cell_verts = np.empty((ccE - ccS, dim + 1), dtype=np.int64)
    for c in range(ccS, ccE):
        vv = [q - cvS for q in cdm.getTransitiveClosure(c)[0]
              if cvS <= q < cvE]
        if len(vv) != dim + 1:
            return None
        cell_verts[c - ccS] = vv

    # Monomials of total degree <= degree: exactly nodes-per-cell many on a
    # simplex, so M is square (guaranteed by _cell_node_indices' own check).
    E = np.asarray([e for e in itertools.product(range(degree + 1), repeat=dim)
                    if sum(e) <= degree])
    if E.shape[0] != cn.shape[1]:
        return None

    def vander(L):
        return np.prod(L[:, None, :] ** E[None, :, :], axis=2)

    parent_of = parents[owner] - ccS           # coarse cell index per fine node
    order = np.argsort(parent_of, kind="stable")
    runs = np.flatnonzero(np.diff(parent_of[order])) + 1
    rows, cols, vals = [], [], []
    for grp in np.split(order, runs):
        c = int(parent_of[grp[0]])
        verts = vxy[cell_verts[c]]
        A = (verts[1:] - verts[0]).T
        try:
            Ainv = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            return None
        Lc = (Xc[cn[c]] - verts[0]) @ Ainv.T
        Lf = (Xf[grp] - verts[0]) @ Ainv.T
        # The pullback is the barycentric vector: outside the parent means the
        # attribution (or the geometry) is off — decline, never extrapolate.
        if Lf.min() < -1e-8 or (1.0 - Lf.sum(axis=1)).min() < -1e-8:
            return None
        try:
            W = np.linalg.solve(vander(Lc).T, vander(Lf).T).T   # B M^-1
        except np.linalg.LinAlgError:
            return None
        nodes_c = cn[c]
        for t_i, t in enumerate(grp):
            keep = np.flatnonzero(np.abs(W[t_i]) > 1e-12)
            rows.extend([int(t)] * keep.size)
            cols.extend(int(nodes_c[j]) for j in keep)
            vals.extend(float(W[t_i, j]) for j in keep)

    P = sp.csr_matrix((vals, (rows, cols)), shape=(n_f, n_c))
    # Lagrange partition of unity: every row must sum to 1 exactly.
    if np.abs(np.asarray(P.sum(axis=1)).ravel() - 1.0).max() > 1e-8:
        return None
    return P

# The FAC cover gate (#918): patch plus halo above this fraction of a level's
# rows keeps whole-level smoothing; a uniform pair's halo reaches every row.
# Without a split the gate is 0.75: a wide adapt child's patch and halo reach
# 95-98 % of its rows, an LU over nearly the whole level. A placed fault
# level keeps a background outside its patch and halo (38, 24 and 14 % at
# h_b/S = 24, 48 and 97 on UWTN 2026-022's fixture), and whole-level SOR
# converges its band slowly (909 and 1487 velocity iterations over 17
# applications against 66 when the 0.75 gate declined it), so a split level
# declines only when under 2 % of its rows lie outside: a cut uniform pair,
# whose patch and halo are the whole level and which SOR converges. That is
# 2-D only: a 3-D split level keeps 0.75. On test_1097's sheet its patch and
# halo are 94 % of the level, and taking them was one 3-D LU over 84 435 rows,
# 463 s and 6.3 GB serially against 35 s and 1.6 GB declined.
_FAC_COVER_MAX = 0.75
_FAC_COVER_MAX_SPLIT = 0.98


def _fac_patch_summary(patch_rows, comm):
    """The FAC patch on each PCMG level, summed over the ranks.

    Collective: one allgather, and every rank returns the same list. Read it
    in place of ``CustomMGHierarchy.level_patch_rows``, which is rank-local and
    whose form differs between ranks. A level is None, one ``(owned,
    subdomain)`` pair of reduced-row arrays, or a list of pairs (one per ASM
    block), and a rank holding no part of a zone carries an empty pair. A
    caller that sums it itself must make the same collectives on every rank
    whatever its own entry is. One that loops a reduction over its own blocks
    hangs, as the driver of the add-on matrix's TI-band case (a TI band keyed beside a split fault) did at np 4.

    Parameters
    ----------
    patch_rows : list or None
        The per-level patch rows handed to the installer (:func:`_configure_pcmg`).
    comm : PETSc.Comm
        The solver's communicator.

    Returns
    -------
    list
        One entry per level: None where no rank has a patch, else a dict with
        ``blocks`` (ASM subdomains over all ranks, empty ones included),
        ``owned_rows`` (the patch rows; each block is held by one rank, so
        the total does not depend on the partition, #925),
        ``subdomain_rows`` (the patch plus its halo, summed over the ranks),
        ``block_rows_max``, and ``block_rows_per_rank`` (each rank's block
        sizes, in rank order: a block goes whole to the rank that owns most
        of its rows, so the structural LU sits on one rank).
    """
    mine = []
    for entry in (patch_rows or []):
        if entry is None:
            mine.append(None)
            continue
        blocks = entry if isinstance(entry, list) else [entry]
        mine.append(([int(len(sub)) for _own, sub in blocks],
                     int(sum(len(own) for own, _sub in blocks))))
    every = comm.tompi4py().allgather(mine)
    out = []
    for level in range(max((len(m) for m in every), default=0)):
        parts = [m[level] if level < len(m) else None for m in every]
        if all(part is None for part in parts):
            out.append(None)
            continue
        sizes = [part[0] if part is not None else [] for part in parts]
        out.append({"blocks": sum(len(rank) for rank in sizes),
                    "owned_rows": sum(part[1] for part in parts if part is not None),
                    "subdomain_rows": sum(sum(rank) for rank in sizes),
                    "block_rows_max": max((max(rank) for rank in sizes if rank),
                                          default=0),
                    "block_rows_per_rank": sizes})
    return out


def _fac_patch_split(P_csr, coords_c, coords_f, map_c, map_f, nc,
                     w_tol=1e-8, x_tol=1e-9, cover_max=_FAC_COVER_MAX, gate=None):
    """FAC patch/background split of one level's reduced fine DOFs (#629).

    A locally-refined hierarchy is a COMPOSITE grid: levels differ only in
    the refined patch, and the background falls through unchanged. Smoothing
    the whole level is the measured pathology (a V-cycle smooths ~175% of the
    fine level's nonzeros); the FAC/MLAT answer is to smooth each level only
    on its patch plus an interface halo, with the background smoothed once at
    the level that owns it. This function finds that patch algebraically from
    the level's own transfer — builder-agnostic, so placed levels work too.
    The smoother that ships applies the patch's blocks on top of whole-level
    SOR (:func:`_configure_pcmg`): the patch alone starved what it left out.

    A fine reduced DOF is BACKGROUND when its transfer row is an identity row
    (one effective weight-1 entry) AND its node coincides with the referenced
    coarse node (within ``x_tol``): the node falls through the pair. Anything
    else is PATCH. Split-duplicated nodes — two fine nodes onto one coarse
    node, a fault slit — count as patch even though each row is identity: the
    pair changes topology there. The HALO is the one-coarse-cell layer of
    background whose coarse node is referenced by some patch row. Membership
    is decided per NODE (all components together), so the split is invariant
    under the rotated path's per-node Q rotation.

    Returns ``(owned_rows, subdomain_rows)`` — reduced fine row indices of
    the patch and of patch+halo — or ``None`` when patch+halo covers more
    than ``cover_max`` of the level: a uniform pair refines everywhere, and
    whole-level smoothing is then the right configuration. The hierarchy
    passes 0.75, or 0.98 on a 2-D level that carries a split fault
    (``_FAC_COVER_MAX``, ``_FAC_COVER_MAX_SPLIT``). A dict passed as
    ``gate`` receives the verdict: ``rows``, ``subdomain_rows`` and ``taken``.
    """
    P = P_csr.tocsr()
    n = P.shape[0]
    if n == 0:
        return None
    map_f = np.asarray(map_f, dtype=np.int64)
    map_c = np.asarray(map_c, dtype=np.int64)
    node_f = map_f // nc
    indptr, cols, data = P.indptr, P.indices, P.data

    bg_col = np.full(n, -1, dtype=np.int64)     # coarse NODE of background rows
    patch_row = np.zeros(n, dtype=bool)
    for r in range(n):
        sl = slice(indptr[r], indptr[r + 1])
        w = data[sl]
        if w.size == 0:
            patch_row[r] = True
            continue
        aw = np.abs(w)
        j = int(np.argmax(aw))
        if abs(w[j] - 1.0) > w_tol or (aw.sum() - aw[j]) > w_tol:
            patch_row[r] = True
            continue
        cnode = int(map_c[cols[sl][j]] // nc)
        if np.max(np.abs(coords_f[int(node_f[r])] - coords_c[cnode])) > x_tol:
            patch_row[r] = True
            continue
        bg_col[r] = cnode

    nn = int(node_f.max()) + 1
    node_is_patch = np.zeros(nn, dtype=bool)
    node_is_patch[node_f[patch_row]] = True
    # split duplicates: >1 distinct background fine node onto one coarse node
    dup_nodes = np.zeros(nn, dtype=bool)
    bgr = np.flatnonzero(bg_col >= 0)
    if bgr.size:
        pairs = np.unique(np.stack([bg_col[bgr], node_f[bgr]], axis=1), axis=0)
        counts = np.bincount(pairs[:, 0])
        dup = np.flatnonzero(counts > 1)
        if dup.size:
            dup_nodes[pairs[np.isin(pairs[:, 0], dup), 1]] = True
            node_is_patch |= dup_nodes

    # TODO(MEASURE): #629 campaign knob — "slit" keys the strong patch on the
    # PHYSICS (the split-duplicated fault nodes), not the refinement
    # structure: the smooth refined bulk stays on whole-level smoothing (it
    # is well served by ordinary multigrid), and only the fault trace gets
    # the subdomain solve. The halo comes from ASM overlap through the
    # operator sparsity (one layer). Remove when settled.
    if os.environ.get("UW_FAC_PATCH") == "slit":
        # The fault trace = COINCIDENT FINE PAIRS — the split's plus/minus
        # nodes at bit-identical coordinates. Detected in the fine cloud
        # itself, not through the transfer: a cut inserts NEW vertices at
        # edge crossings, so slit nodes need not coincide with any coarse
        # node and the transfer-dup rule (above) can be empty.
        slit_nodes = np.zeros(nn, dtype=bool)
        cf = np.ascontiguousarray(np.asarray(coords_f, dtype=float))
        _, first, counts = np.unique(
            cf.round(decimals=9)[:nn], axis=0,
            return_index=True, return_counts=True)
        if (counts > 1).any():
            keys = {cf.round(decimals=9)[i].tobytes()
                    for i in first[counts > 1]}
            for i in range(nn):
                if cf.round(decimals=9)[i].tobytes() in keys:
                    slit_nodes[i] = True
        slit_nodes |= dup_nodes
        rows = np.flatnonzero(slit_nodes[node_f])
        if rows.size == 0:
            return None                    # unsplit level: whole-level smoothing
        rows = rows.astype(np.int64)
        # TODO(MEASURE): #629 segmentation experiment — split the fault
        # subdomain into k along-strike blocks (contiguous chunks of the
        # coordinate along the trace's principal direction) to measure the
        # iteration cost of block-wise solving vs one trace-wide solve; the
        # discriminator for the fault-network coarse-space question.
        k = int(os.environ.get("UW_FAC_SEGMENTS", "1"))
        if k <= 1:
            return rows, rows
        pts = coords_f[node_f[rows]]
        c0 = pts - pts.mean(axis=0)
        # leading principal component = the strike direction
        _, _, Vt = np.linalg.svd(c0, full_matrices=False)
        s = c0 @ Vt[0]
        order = np.argsort(s, kind="stable")
        return [(chunk, chunk) for chunk in
                (rows[idx] for idx in np.array_split(order, k))
                if chunk.size]

    row_is_patch = node_is_patch[node_f]
    # halo: background rows whose coarse node is referenced by a patch row
    entry_rows = np.repeat(np.arange(n), np.diff(indptr))
    csel = np.zeros(coords_c.shape[0], dtype=bool)
    csel[map_c[cols[row_is_patch[entry_rows]]] // nc] = True
    halo_rows = (~row_is_patch) & (bg_col >= 0) & csel[np.clip(bg_col, 0, None)]
    node_in_sub = node_is_patch.copy()
    node_in_sub[node_f[halo_rows]] = True

    sub = np.flatnonzero(node_in_sub[node_f])
    taken = sub.size <= cover_max * n
    if gate is not None:
        gate.update(rows=int(n), subdomain_rows=int(sub.size), taken=bool(taken))
    if not taken:
        return None
    owned = np.flatnonzero(row_is_patch)
    return owned.astype(np.int64), sub.astype(np.int64)


# --------------------------------------------------------------------------- #
#  Parallel (np>1) — nested co-partitioned, rank-local P + MPIAIJ
#
#  Supported path: the levels are co-partitioned (uniform refine() / on-rank SBR
#  keep a fine cell's parent coarse cell on the same rank), so each rank builds
#  its block of P from its LOCAL (ghost-inclusive) coarse coords — point-location
#  is rank-local. The reduced global numbering rides the DM global section.
# --------------------------------------------------------------------------- #
def _segment_block(rows, node_of_row, coords, max_rows):
    """Split one patch block into contiguous pieces along its strike.

    ``rows`` are the block's rows, ``node_of_row`` their nodes, ``coords``
    the level's node coordinates. The nodes are ordered along the block's
    leading principal direction (the strike of a fault band) and cut into
    the fewest pieces of at most ``max_rows`` rows, whole nodes kept
    together. An exact sub-solve costs superlinearly in the block, so the
    cap bounds the factorisation as the band grows; the overlap layer
    joins the pieces. ``max_rows`` None or non-positive keeps one block.
    """
    rows = np.asarray(rows, dtype=np.int64)
    if not max_rows or max_rows <= 0 or rows.size <= max_rows:
        return [rows]
    nodes = np.asarray(node_of_row, dtype=np.int64)
    uniq, inv = np.unique(nodes, return_inverse=True)
    P = np.asarray(coords)[uniq]
    c0 = P - P.mean(axis=0)
    _u, _s, Vt = np.linalg.svd(c0, full_matrices=False)
    along = c0 @ Vt[0]
    order = np.argsort(along, kind="stable")
    k = int(np.ceil(rows.size / max_rows))
    pieces = []
    for chunk in np.array_split(order, k):
        sel = np.isin(inv, chunk)
        if sel.any():
            pieces.append(rows[sel])
    return pieces


def _connected_pieces(rows, link_rows, link_keys):
    """``rows`` cut into the pieces that ``(link_rows, link_keys)`` join, each
    sorted, in order of their first row. A key is shared by the rows it names
    (see :func:`_patch_links`); a link from a row outside ``rows`` is ignored."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    rows = np.asarray(rows, dtype=np.int64)
    keep = np.isin(link_rows, rows)
    link_rows, link_keys = link_rows[keep], link_keys[keep]
    keys = np.unique(link_keys)
    m = rows.size
    a = np.searchsorted(rows, link_rows)
    b = m + np.searchsorted(keys, link_keys)
    g = sp.coo_matrix((np.ones(a.size), (a, b)), shape=(m + keys.size,) * 2)
    _n, label = connected_components(g, directed=False)
    label = label[:m]
    # rows are sorted, so a piece's first row orders the pieces
    _u, first = np.unique(label, return_index=True)
    return [rows[label == label[i]] for i in np.sort(first)]


def _gathered_patch_blocks(zones, structural, max_rows, rstart, comm):
    """The finest level's FAC blocks in parallel, built from every rank's rows.

    COLLECTIVE. Rank 0 gathers every rank's rows and cuts them into the serial
    branch's blocks: each mask is one band, segmented along its strike by
    :func:`_segment_block`, and the structural rows outside every mask are one
    more block. With no zone keyed, the structural patch is cut into connected
    pieces (:func:`_patch_links`), faults that meet or share a coarse DOF
    being one piece, and each piece goes to the rank that owns most of its
    rows; the pieces one rank receives are one block. A fault the add-on
    partition gave to one rank is then factorised on that rank, and two faults
    on two ranks side by side: one block for both put them on one rank, and
    that rank's factorisation and triangular solves did twice the work (#895).
    Pieces on one rank stay one block, as in serial, because pieces a coarse
    cell or two apart are still coupled in the operator. Pieces on two ranks
    lose any coupling between them, as two ASM blocks do; in #895's stage 1
    and its review, pieces that reached two ranks were never coupled, and the
    slip agreed to 5e-14 in the same iterations. Otherwise the blocks are the same at any
    rank count, except that the structural halo is
    :func:`_fac_patch_split_parallel`'s, which can differ by a few rows where a
    partition boundary runs along the band. A segmented piece's cut can fall
    a node away from the serial one: the serial branch orders a split pair's
    two nodes separately, this one keeps them as one site.

    Cut rank by rank, a rank's blocks held the seam rows its neighbour's blocks
    also held, and rank boundaries cut the band and the structural block (#925).

    Parameters
    ----------
    zones : list of (ndarray, ndarray)
        Per ``fac_zone`` mask, this rank's rows of the mask's cells (global,
        ghost rows resolved to their owners') and each row's node coordinates.
        An empty list where no zone is keyed; the same length on every rank.
    structural : (ndarray, ndarray, (ndarray, ndarray)) or None
        This rank's structural patch and subdomain rows (global, owned) and
        their links (:func:`_patch_links`), or None where the split level's
        gate declined them or the level has no split.
    max_rows : int
        The cap on a zone piece's rows (``fac_block_rows``).
    rstart : int
        The first global row this rank owns.
    comm : mpi4py communicator

    Returns
    -------
    list of (ndarray, ndarray)
        This rank's blocks as ``(owned, subdomain)`` pairs: ``(rows, rows)``
        for a zone piece and for the structural rows beside a zone, a piece's
        patch and halo for the structural patch alone. A row is in one block of
        each mask; masks that overlap share their common rows by design.
    """
    everyone = comm.gather((rstart, zones, structural), root=0)
    per_rank = None
    if comm.rank == 0:
        starts = np.array([e[0] for e in everyone])
        blocks, covered = [], []
        for k in range(len(zones)):
            rows = np.concatenate([e[1][k][0] for e in everyone]).astype(np.int64)
            xy = np.concatenate([e[1][k][1] for e in everyone])
            rows, first = np.unique(rows, return_index=True)
            # nodes by coordinate: the segmentation sees the same points in the
            # same order at any rank count, and the two nodes of a split pair
            # stay in one piece
            site_xy, site = np.unique(xy[first], axis=0, return_inverse=True)
            for piece in _segment_block(rows, site.ravel(), site_xy, max_rows):
                if piece.size:
                    piece = np.unique(piece)
                    blocks.append((piece, piece))
            covered.append(rows)
        held = [e[2] for e in everyone if e[2] is not None]
        if held:
            sub = np.unique(np.concatenate([h[1] for h in held]).astype(np.int64))
            if zones:
                extra = np.setdiff1d(sub, np.concatenate(covered))
                if extra.size:
                    blocks.append((extra, extra))
            elif sub.size:
                owned = np.unique(np.concatenate([h[0] for h in held]).astype(np.int64))
                links = (np.concatenate([h[2][0] for h in held]),
                         np.concatenate([h[2][1] for h in held]))
                # The pieces one rank receives are one block. Apart on one rank
                # they gain nothing, and faults a coarse cell or two apart are
                # coupled in the operator, which separate blocks would drop:
                # parallel faults 0.12 apart took 4 velocity iterations against
                # 3, and their two pieces always landed on one rank (a review).
                on_rank = {}
                for piece in _connected_pieces(sub, *links):
                    on_rank.setdefault(_majority_rank(piece, starts), []).append(piece)
                for rank in sorted(on_rank):
                    rows = np.sort(np.concatenate(on_rank[rank]))
                    mine = rows[np.isin(rows, owned)]
                    # every patch row is in a piece with itself, so a block
                    # without one holds halo rows only
                    if mine.size:
                        blocks.append((mine, rows))
        per_rank = [[] for _ in everyone]
        for owned, sub in blocks:
            per_rank[_majority_rank(sub, starts)].append((owned, sub))
    return comm.scatter(per_rank, root=0)


def _majority_rank(rows, starts):
    """The rank owning most of the global ``rows``, given every rank's first row."""
    owner = np.searchsorted(starts, rows, side="right") - 1
    return int(np.bincount(owner, minlength=len(starts)).argmax())


def _append_remote_coarse_nodes(remote, coords_c, l2g_c, lay_c, nc, comm):
    """Append the coarse nodes of the global rows ``remote``, held on other
    ranks, to this rank's node table. COLLECTIVE: one scatter from the rows'
    owners, each row carrying its node's coordinates, its component and a key
    unique to its node (owner rank and local node), so the two nodes of a split
    pair stay two nodes. Returns the extended coordinates and
    ``{global row: local DOF index}`` for ``remote``, the appended nodes
    numbered after the held ones and their DOFs as ``node * nc + component``."""
    from underworld3.utilities.agreed_build import agree

    cdim = coords_c.shape[1]
    k = cdim + 2
    rstart, rend = lay_c.rstart, lay_c.rend
    own = np.flatnonzero((l2g_c >= rstart) & (l2g_c < rend))
    node = own // nc
    vals = np.zeros((rend - rstart, k))
    vals[l2g_c[own] - rstart, :cdim] = coords_c[node]
    vals[l2g_c[own] - rstart, cdim] = own % nc
    vals[l2g_c[own] - rstart, cdim + 1] = comm.getRank() * 2.0 ** 32 + node
    agree()                                   # before the collective Vec
    src = PETSc.Vec().createMPI((k * (rend - rstart), PETSc.DECIDE), comm=comm)
    src.getArray()[:] = vals.ravel()
    idx = (np.asarray(remote, dtype=np.int64)[:, None] * k + np.arange(k)).ravel()
    dst = PETSc.Vec().createSeq(idx.size, comm=PETSc.COMM_SELF)
    from_is = PETSc.IS().createGeneral(idx.astype(PETSc.IntType), comm=PETSc.COMM_SELF)
    agree()                                   # before the collective scatter
    scatter = PETSc.Scatter().create(src, from_is, dst, None)
    scatter.scatter(src, dst, PETSc.InsertMode.INSERT_VALUES, PETSc.ScatterMode.FORWARD)
    got = dst.getArray().reshape(-1, k).copy()
    for obj in (scatter, from_is, dst, src):
        obj.destroy()
    if not len(remote):
        return coords_c, {}
    _keys, first, slot = np.unique(got[:, cdim + 1], return_index=True,
                                   return_inverse=True)
    local = (coords_c.shape[0] + slot) * nc + np.rint(got[:, cdim]).astype(np.int64)
    return (np.vstack([coords_c, got[first, :cdim]]),
            dict(zip(np.asarray(remote).tolist(), local.tolist())))


def _fac_patch_split_parallel(P, coords_c, coords_f, lay_c, lay_f, nc, comm,
                              w_tol=1e-8, x_tol=1e-9, cover_max=_FAC_COVER_MAX,
                              gate=None):
    """:func:`_fac_patch_split` for a distributed transfer, in GLOBAL rows.

    This rank's owned rows of ``P`` are classified as in the serial split
    (an identity row onto a coincident coarse node is background, anything
    else is patch, split duplicates are patch); a coarse node this rank does
    not hold is fetched from its owner first, so the patch is the same rows
    at any rank count (#896). The duplicate test is rank-local: both copies
    of a split pair are owned by one rank (ptest_0865 pins that for a split
    through a seam). The halo is the background rows whose coarse node some
    patch row of THIS rank references, so it can differ from the serial halo
    where a partition boundary runs along the band. The cover
    gate is decided on the global counts, so every rank returns the same
    verdict, and ``gate`` receives the same record on every rank. Returns
    ``(owned_global_rows, subdomain_global_rows, links)``, ``links`` from
    :func:`_patch_links`, or ``None``.
    """
    # One agreement context over the whole split (#874): a rank-local
    # exception anywhere in it is raised on every rank as the same
    # CollectiveBuildError, at the next agreement point (before each
    # collective) or at the context's exit. No per-statement guard.
    from underworld3.utilities.agreed_build import (agree, agreed_build,
                                                    allreduce as agreed_allreduce)
    with agreed_build("custom_mg: the FAC patch split"):
        fstart, fend = lay_f.rstart, lay_f.rend
        n = fend - fstart
        indptr, cols, data = P.getValuesCSR()
        # owned global row -> local full DOF (for its node and coordinates)
        l2g_f = np.asarray(lay_f.l2g)
        owned_local = np.flatnonzero((l2g_f >= fstart) & (l2g_f < fend))
        local_of_row = np.full(n, -1, dtype=np.int64)
        local_of_row[l2g_f[owned_local] - fstart] = owned_local
        l2g_c = np.asarray(lay_c.l2g)
        held_c = np.flatnonzero(l2g_c >= 0)
        c_local_of_global = dict(zip(l2g_c[held_c].tolist(), held_c.tolist()))
        # The fine and coarse levels need not share a partition (a placed fault
        # level takes the add-on partition, the coarse levels the base's), so a
        # row's coarse node may be held elsewhere. Every column is classified
        # against its node all the same: those nodes are fetched from their owners.
        remote = np.unique(cols[~np.isin(cols, l2g_c[held_c])])
        agree()
        coords_c, fetched = _append_remote_coarse_nodes(remote, coords_c, l2g_c, lay_c, nc,
                                                        P.getComm())
        c_local_of_global.update(fetched)

        bg_cnode = np.full(n, -1, dtype=np.int64)
        bg_col = np.full(n, -1, dtype=np.int64)
        patch_row = np.zeros(n, dtype=bool)
        ref_cnodes = []                      # coarse nodes patch rows reference
        ref_links = []                       # (row, coarse column) of those references
        for r in range(n):
            sl = slice(indptr[r], indptr[r + 1])
            w = data[sl]
            li = local_of_row[r]
            if w.size == 0 or li < 0:
                patch_row[r] = True
                continue
            aw = np.abs(w)
            j = int(np.argmax(aw))
            if abs(w[j] - 1.0) > w_tol or (aw.sum() - aw[j]) > w_tol:
                patch_row[r] = True
                ref_cnodes += [c_local_of_global[int(g)] // nc for g in cols[sl]]
                ref_links += [(r, int(g)) for g in cols[sl]]
                continue
            cnode = c_local_of_global[int(cols[sl][j])] // nc
            if np.max(np.abs(coords_f[li // nc] - coords_c[cnode])) > x_tol:
                patch_row[r] = True
                ref_cnodes.append(cnode)
                ref_links.append((r, int(cols[sl][j])))
                continue
            bg_cnode[r] = cnode
            bg_col[r] = int(cols[sl][j])
        node_of_row = local_of_row // nc
        nn = int(node_of_row.max()) + 1 if n else 0
        node_is_patch = np.zeros(max(nn, 1), dtype=bool)
        node_is_patch[node_of_row[patch_row]] = True
        bgr = np.flatnonzero(bg_cnode >= 0)
        if bgr.size:
            pairs = np.unique(np.stack([bg_cnode[bgr], node_of_row[bgr]], axis=1),
                              axis=0)
            counts = np.bincount(pairs[:, 0])
            dup = np.flatnonzero(counts > 1)
            if dup.size:
                node_is_patch[pairs[np.isin(pairs[:, 0], dup), 1]] = True
        row_is_patch = node_is_patch[node_of_row] if n else np.zeros(0, dtype=bool)
        csel = np.zeros(coords_c.shape[0], dtype=bool)
        ref = np.asarray(ref_cnodes, dtype=np.int64)
        if ref.size:
            csel[ref] = True
        # Index csel only where a row has a background coarse node: a rank can
        # hold fine rows and no coarse node at all, and then csel is empty.
        halo_rows = np.zeros(n, dtype=bool)
        with_bg = (~row_is_patch) & (bg_cnode >= 0)
        halo_rows[with_bg] = csel[bg_cnode[with_bg]]
        node_in_sub = node_is_patch.copy()
        if n:
            node_in_sub[node_of_row[halo_rows]] = True
        sub_local = np.flatnonzero(node_in_sub[node_of_row]) if n else np.zeros(0, dtype=np.int64)
        n_sub = agreed_allreduce(comm, int(sub_local.size), op=MPI.SUM)
        n_all = agreed_allreduce(comm, int(n), op=MPI.SUM)
        taken = n_sub <= cover_max * n_all
        if gate is not None:
            gate.update(rows=int(n_all), subdomain_rows=int(n_sub), taken=bool(taken))
        if not taken:
            return None
        owned = (np.flatnonzero(row_is_patch) + fstart).astype(np.int64)
        sub = (sub_local + fstart).astype(np.int64)
        return owned, sub, _patch_links(sub_local, ref_links, bg_col, node_of_row, fstart)


def _patch_links(sub_local, ref_links, bg_col, node_of_row, fstart):
    """What joins the subdomain rows of a structural patch into blocks.

    Two rows belong together when they reference one coarse DOF (a patch row
    through its interpolation stencil, a background row through its coincident
    coarse node) or are DOFs of one fine node. The patches of two faults apart
    share no coarse DOF, so they are separate pieces of this graph, and
    :func:`_gathered_patch_blocks` gives each piece its own block. Returns
    ``(rows, keys)``: global rows, each paired with a key, ``-1 - c`` for coarse
    column ``c`` and a global fine row otherwise.
    """
    in_sub = np.zeros(node_of_row.size, dtype=bool)
    in_sub[sub_local] = True
    ref = np.asarray(ref_links, dtype=np.int64).reshape(-1, 2)
    ref = ref[in_sub[ref[:, 0]]]
    bg = sub_local[bg_col[sub_local] >= 0]
    # the DOFs of one node join through the node's first row
    nodes, first = np.unique(node_of_row[sub_local], return_index=True)
    lead = np.full(int(nodes.max()) + 1 if nodes.size else 0, -1, dtype=np.int64)
    lead[nodes] = sub_local[first]
    rows = np.concatenate([ref[:, 0], bg, sub_local])
    keys = np.concatenate([-1 - ref[:, 1], -1 - bg_col[bg],
                           lead[node_of_row[sub_local]] + fstart])
    return (rows + fstart).astype(np.int64), keys.astype(np.int64)


class LevelLayout(NamedTuple):
    """Parallel DOF layout of one MG level.

    ``l2g[i]`` is the GLOBAL reduced index of local DOF ``i`` — ghost-resolved
    to the owner's global index, and ``-1`` for a BC-constrained DOF.
    ``[rstart, rend)`` is this rank's owned global range; ``n_full`` is the
    local (ghost-inclusive) full DOF count."""

    l2g: np.ndarray
    rstart: int
    rend: int
    n_full: int


def _level_dof_layout(dm, field_id=None):
    """Parallel DOF layout for one level (a :class:`LevelLayout`).

    ``l2g`` is built by scattering each owned global index out to the local
    (incl. ghost) layout via ``globalToLocal`` (constrained local DOFs have no
    global source, so they keep the pre-set ``-1``)."""
    sub = _field_subdm(dm, field_id)
    gv = sub.getGlobalVec()
    lv = sub.getLocalVec()
    rstart, rend = gv.getOwnershipRange()
    gv.array[:] = np.arange(rstart, rend, dtype=float)
    lv.set(-1.0)
    sub.globalToLocal(gv, lv, addv=PETSc.InsertMode.INSERT_VALUES)
    l2g = np.rint(lv.array).astype(np.int64).copy()
    n_full = lv.getLocalSize()
    sub.restoreGlobalVec(gv)
    sub.restoreLocalVec(lv)
    return LevelLayout(l2g, rstart, rend, n_full)


def _coarse_dof_layout(solver, coarse_mesh, field_id=None):
    """Parallel coarse-level DOF layout, no throwaway solver — same copyDS trick
    as :func:`_coarse_reduced_map` but returning the parallel layout."""
    cdm = _clone_dm_with_solver_discretisation(solver, coarse_mesh)
    return _level_dof_layout(cdm, field_id)


def _node_transfer_no_repair(builder, coarse_coords, fine_coords, stats=None):
    """The node-level transfer for a parallel build: the barycentric builder
    with its serial orphan repair switched off (see the note in
    :func:`barycentric_prolongation`); any other builder as it is.

    A rank can hold none of a small level. With no fine node it has no rows.
    With too few coarse nodes to span a simplex it cannot place its fine nodes
    locally: they count as outside the local hull, which is what sends the
    "auto" build across partitions, where the coarse cloud is the whole level.
    ``stats``, if given, is filled as :func:`_record` says; a builder other than
    the barycentric one places every node, so it reports none outside."""
    import scipy.sparse as sp
    n_fine, n_coarse = fine_coords.shape[0], coarse_coords.shape[0]
    if n_fine == 0 or n_coarse <= coarse_coords.shape[1]:
        _record(stats, np.arange(n_fine))
        return sp.csr_matrix((n_fine, n_coarse))
    if builder is barycentric_prolongation:
        return builder(coarse_coords, fine_coords, repair_orphans=False, stats=stats)
    _record(stats, np.zeros(0, dtype=np.int64))
    return builder(coarse_coords, fine_coords)


def _agreed_node_transfer(builder, coarse_coords, fine_coords, comm, stats=None):
    """The rank-local node transfer of a parallel build, with one verdict for
    every rank: if the builder raised on any rank, :class:`CollectiveBuildError`
    is raised on all of them. The builders do no communication, so every rank
    reaches the verdict; a rank that kept its own error would go on to retry
    while the others assemble the transfer, and the two would meet in different
    collectives (#886).

    The verdict is an agreement point (``fault_contact._collective_raise``, the
    library's one verdict protocol, #874): it pairs with an ``agreed_build``
    exit or ``agree()`` on another rank, which an allgather of its own on the
    solver's communicator could not. The error carries the first failing
    rank's message, prefixed with its rank."""
    from underworld3.utilities.fault_contact import _collective_raise

    problem = None
    try:
        Pn = _drop_structural_zeros(
            _node_transfer_no_repair(builder, coarse_coords, fine_coords,
                                     stats=stats))
    except Exception as exc:    # sanctioned: the verdict below raises it on every rank
        Pn, problem = None, f"rank {comm.getRank()}: {exc}"
    _collective_raise(problem, error=CollectiveBuildError, builder_failure=True)
    return Pn


def _assemble_node_transfer(Pn, coarse_cols, fine_layout, coarse_layout, ncomp,
                            comm):
    """A node-level transfer ``Pn`` (scipy CSR, fine local nodes by coarse
    nodes) as the reduced->reduced MPIAIJ prolongation, assembled in one call.

    Component ``c`` of fine node ``i`` is row ``fine_layout.l2g[i*ncomp + c]``
    and takes, for each weight ``w`` on coarse node ``j``, the column
    ``coarse_cols[j, c]``. Only this rank's OWNED rows are set (ghost nodes
    are another rank's); constrained coarse DOFs (column ``-1``) drop out, so
    the map is reduced->reduced."""
    import scipy.sparse as sp
    from underworld3.utilities.agreed_build import (agree,
                                                    allreduce as agreed_allreduce)
    l2g_f = np.asarray(fine_layout.l2g, dtype=np.int64)
    fstart, fend = fine_layout.rstart, fine_layout.rend
    nloc_f = fend - fstart
    nloc_c = coarse_layout.rend - coarse_layout.rstart
    Pn = Pn.tocsr()
    node = np.repeat(np.arange(Pn.shape[0]), np.diff(Pn.indptr))
    rows, cols, vals = [], [], []
    for c in range(ncomp):
        grow = l2g_f[node * ncomp + c]
        gcol = coarse_cols[Pn.indices, c]
        keep = (grow >= fstart) & (grow < fend) & (gcol >= 0)
        rows.append(grow[keep] - fstart)
        cols.append(gcol[keep])
        vals.append(Pn.data[keep])
    rows, cols, vals = (np.concatenate(rows), np.concatenate(cols),
                        np.concatenate(vals))
    # agreement points before the two collectives (#874): inside an
    # agreed_build a failure in the rank-local rows above, or in the CSR
    # below, is raised on every rank there
    n_cols = int(agreed_allreduce(comm.tompi4py(), nloc_c))
    loc = sp.csr_matrix((vals, (rows, cols)), shape=(nloc_f, n_cols))
    loc.sum_duplicates()
    loc.sort_indices()
    agree()
    P = PETSc.Mat().createAIJ(
        size=((nloc_f, None), (nloc_c, None)),
        csr=(loc.indptr.astype(PETSc.IntType), loc.indices.astype(PETSc.IntType),
             loc.data), comm=comm)
    P.assemble()
    return P


def _misplaced_outside_global_hull(coarse_coords, fine_coords, stats, comm):
    """How many fine nodes, over all ranks, lie outside their rank's local coarse
    hull but inside the hull of the whole coarse level: the nodes a
    cross-partition build would place, and a co-partitioned one placed wrongly.
    Collective (agreed reductions and one agreed gather).

    The global hull is the convex hull of every rank's local hull vertices, so
    each rank sends only its hull's vertices, not its node cloud. Nothing is
    gathered when no rank has a node outside its local hull."""
    from scipy.spatial import Delaunay
    from underworld3.utilities.agreed_build import (allgather as agreed_allgather,
                                                    allreduce as agreed_allreduce)
    m4 = comm.tompi4py()
    outside = np.asarray((stats or {}).get("outside", np.zeros(0, dtype=np.int64)),
                         dtype=np.int64)
    if agreed_allreduce(m4, int(outside.size)) == 0:
        return 0
    dim = fine_coords.shape[1]
    vertices = np.zeros((0, dim))
    if coarse_coords.shape[0] > dim:
        try:
            vertices = coarse_coords[np.unique(Delaunay(coarse_coords).convex_hull)]
        except Exception:      # a degenerate local cloud: send it whole
            vertices = np.asarray(coarse_coords, dtype=float)
    else:
        vertices = np.asarray(coarse_coords, dtype=float)
    cloud = np.vstack(agreed_allgather(m4, np.ascontiguousarray(vertices, dtype=float)))
    inside = 0
    if outside.size:
        inside = int((Delaunay(cloud).find_simplex(fine_coords[outside]) >= 0).sum())
    return int(agreed_allreduce(m4, inside))


def _build_parallel_transfer(coarse_coords, fine_coords, coarse_layout,
                             fine_layout, ncomp, builder, comm, stats=None):
    """One reduced->reduced prolongation as an MPIAIJ matrix.

    Node-level barycentric/RBF weights are built rank-locally (coarse LOCAL coords
    incl. ghosts -> every owned fine node lands in a local coarse simplex). Each
    fine OWNED DOF becomes a global row; its coarse contributions map through the
    coarse ``l2g`` to global columns (off-rank columns are fine for MPIAIJ).
    Constrained coarse DOFs (``l2g == -1``) drop out -> reduced->reduced."""
    l2g_c = coarse_layout.l2g
    Pn = _agreed_node_transfer(builder, coarse_coords, fine_coords, comm,
                               stats=stats)  # (n_f_nodes, n_c_nodes), local
    return _assemble_node_transfer(
        Pn, np.asarray(l2g_c, dtype=np.int64).reshape(-1, ncomp), fine_layout,
        coarse_layout, ncomp, comm)


def _gather_coarse_cloud(coarse_coords, coarse_layout, ncomp, comm):
    """All-gather the (small) coarse node cloud across ranks and deduplicate.

    Returns ``(coords_u, cols_u)``: ``coords_u`` is the FULL coarse node cloud
    (Nu, dim) — every coarse node in the mesh, on every rank — and ``cols_u`` is
    (Nu, ncomp) the GLOBAL reduced column index of each node/component (``-1`` for a
    BC-constrained DOF). Ghost copies are bit-identical and dedup by rounded
    coordinate; constrained nodes stay in the cloud as barycentric vertices but
    carry ``-1`` so they are dropped from the transfer columns."""
    from underworld3.utilities.agreed_build import allgather as agreed_allgather

    m4 = comm.tompi4py()
    ncn = coarse_coords.shape[0]
    cols_local = np.asarray(coarse_layout.l2g, dtype=np.int64).reshape(ncn, ncomp)
    # agreed gathers (#874): a failure in the reads above is raised on every
    # rank here
    cc_all = np.vstack(agreed_allgather(
        m4, np.ascontiguousarray(coarse_coords, dtype=float)))
    cols_all = np.vstack(agreed_allgather(m4, np.ascontiguousarray(cols_local)))
    _key, uidx = np.unique(np.round(cc_all, 9), axis=0, return_index=True)
    uidx = np.sort(uidx)
    return cc_all[uidx], cols_all[uidx]


def _build_crosspart_transfer(coarse_coords, fine_coords, coarse_layout,
                              fine_layout, ncomp, builder, comm):
    """One reduced->reduced prolongation for a NON-NESTED (independently
    partitioned) coarse level.

    The co-partitioned builder locates each rank's fine nodes only in that rank's
    LOCAL coarse coords; when the coarse and fine partitions differ a fine leaf on
    rank ``r`` can sit in a coarse cell owned by rank ``s`` -> missed (nearest-DOF
    fallback, wrong) or a coarse DOF with no fine image (zero column). Here every
    rank locates its OWNED fine nodes against the FULL coarse cloud (all-gathered,
    small — that is what makes a coarse MG level coarse), so point location spans
    partitions. Columns are the coarse GLOBAL reduced indices (off-rank columns are
    fine for MPIAIJ); constrained coarse DOFs (col < 0) drop out."""
    coords_u, cols_u = _gather_coarse_cloud(coarse_coords, coarse_layout,
                                            ncomp, comm)

    Pn = _agreed_node_transfer(builder, coords_u, fine_coords, comm)   # (n_f_local, Nu)
    return _assemble_node_transfer(Pn, np.asarray(cols_u, dtype=np.int64),
                                   fine_layout, coarse_layout, ncomp, comm)


def _count_zero_columns_parallel(P, comm):
    """Number of empty columns of ``P`` across all ranks (coarse DOFs with no fine
    image). Column sums via P^T·1 (barycentric/RBF weights are positive, so a zero
    sum is an empty column). Used to auto-detect a cross-partition point-location
    miss (non-nested coarse level) and, separately, as the hard guard below."""
    ones_f = P.createVecLeft()
    ones_f.set(1.0)
    colsum = P.createVecRight()
    P.multTranspose(ones_f, colsum)
    nzero_local = int((colsum.array == 0.0).sum())
    from underworld3.utilities.agreed_build import allreduce as agreed_allreduce
    nzero = agreed_allreduce(comm.tompi4py(), nzero_local)
    ones_f.destroy()
    colsum.destroy()
    return nzero


def _restrict_null_modes(mg_pc, modes):
    """The finest operator's null vectors ``modes`` carried to the coarsest
    level of ``mg_pc`` by least squares, level by level: (P^T P) m_c = P^T m_f.
    A geometric P reproduces a rigid-body mode closely, so a rotation that is a
    null vector of the finest operator is a near null vector of each Galerkin
    operator. Orthonormalised. Collective."""
    def orthonormal(vs):
        out = []
        for v in vs:
            q = v.copy()
            for r in out:
                q.axpy(-q.dot(r), r)
            q.normalize()
            out.append(q)
        return out

    level = orthonormal(modes)             # copies: the caller keeps ``modes``
    for lev in range(mg_pc.getMGLevels() - 1, 0, -1):
        P = mg_pc.getMGInterpolation(lev)
        PtP = P.transposeMatMult(P)
        ksp = PETSc.KSP().create(comm=P.getComm())
        ksp.setOperators(PtP)
        ksp.setType("cg")
        ksp.getPC().setType("jacobi")
        ksp.setTolerances(rtol=1.0e-13, max_it=5000)
        coarser = []
        for m in level:
            rhs = P.createVecRight()
            P.multTranspose(m, rhs)
            x = rhs.duplicate()
            ksp.solve(rhs, x)
            rhs.destroy()
            coarser.append(x)
        ksp.destroy()
        PtP.destroy()
        for m in level:
            m.destroy()
        level = orthonormal(coarser)
        for x in coarser:
            x.destroy()
    return level


class GamgCoarseSolve:
    """GAMG as the coarse-level solve of the geometric multigrid (#901).

    For one case only: the coarsest mesh that can be built is too large for an
    efficient gathered (redundant) LU, which every rank factors in full. It is
    never a default and never automatic: ``set_custom_fmg(..., coarse_solve=
    "gamg")`` asks for it, on the rotated and the standard route alike. A
    python PC for the coarsest level, it runs FGMRES to ``rtol`` (1e-2) with
    GAMG on the Galerkin coarse operator, and a redundant LU at GAMG's own
    base (with a nonzero shift, which acts only on a pivot below PETSc's
    zero-pivot tolerance). The
    coarse solve stays distributed, with no gather of the geometric bottom
    level.

    ``near_null`` are vectors of the finest operator: the rigid-body modes,
    rotated into the wall frame on the rotated route. They are restricted to
    this level (:func:`_restrict_null_modes`) and attached as the coarse
    operator's near-null space, which GAMG builds its aggregates from.
    ``null`` (optional) are the admitted rotations, exact, or near-null where a
    declared rotation meets a faceted wall: they are attached as the null space
    and projected out of the right-hand side and the solution.

    Measured at np 4 on a 614-cell shell bottom level (2900 rows) and a 600-cell
    annulus one (2400 rows): the answer and the outer iterations are a gathered
    LU's. At this rtol the coarse work is 4x a gathered LU's on the shell (14.6
    GAMG cycles per coarse solve) and 1.7x on the annulus (3.9); at rtol 1e-6,
    10x and 38 cycles. GAMG's base is at most 6% of it.
    """

    def __init__(self, mg_pc, near_null, null=None, rtol=1.0e-2, max_it=50):
        self._mg_pc = mg_pc
        self._fine_near = [m.copy() for m in (near_null or [])]
        self._fine_null = [m.copy() for m in (null or [])]
        self.rtol, self.max_it = rtol, max_it
        self.near = self.q = None
        self.inner = None

    def setUp(self, pc):
        A = pc.getOperators()[0]
        comm = A.getComm()
        if self.near is None:
            fine = self._fine_near + self._fine_null
            self.near = _restrict_null_modes(self._mg_pc, self._fine_near) if self._fine_near else []
            self.q = _restrict_null_modes(self._mg_pc, self._fine_null) if self._fine_null else []
            self._mg_pc = None                     # no reference cycle through the PC
            for m in fine:
                m.destroy()
            self._fine_near = self._fine_null = []
        if self.near:
            A.setNearNullSpace(PETSc.NullSpace().create(vectors=self.near, comm=comm))
        if self.q:
            A.setNullSpace(PETSc.NullSpace().create(vectors=self.q, comm=comm))
        if self.inner is None:
            prefix = (pc.getOptionsPrefix() or "") + "gamg_"
            self.inner = PETSc.KSP().create(comm=comm)
            self.inner.setOptionsPrefix(prefix)
            self.inner.setType("fgmres")
            self.inner.setTolerances(rtol=self.rtol, max_it=self.max_it)
            self.inner.getPC().setType("gamg")
            # GAMG's base is read from the options when GAMG builds its levels
            opts = PETSc.Options()
            base = {"mg_coarse_pc_type": "redundant",
                    "mg_coarse_redundant_pc_factor_shift_type": "nonzero"}
            for k, v in base.items():
                opts[prefix + k] = v
            try:
                self.inner.setFromOptions()
                self.inner.setOperators(A)
                self.inner.setUp()
            finally:
                for k in base:
                    opts.delValue(prefix + k)
        else:
            self.inner.setOperators(A)
            self.inner.setUp()

    def apply(self, pc, b, x):
        rhs = b.copy()
        for q in self.q:
            rhs.axpy(-q.dot(rhs), q)
        self.inner.solve(rhs, x)
        for q in self.q:
            x.axpy(-q.dot(x), q)
        rhs.destroy()

    def destroy(self, pc):
        for obj in [self.inner] + list(self.near or []) + list(self.q or []):
            if obj is not None:
                obj.destroy()
        self.inner = None
        self.near = self.q = None


def _configure_pcmg(pc, Ps, coarse="redundant", smoother="robust", owned=None,
                    ksp=None, patch_rows=None, null_modes=None, near_null=None):
    """Reconfigure ``pc`` as a fresh PCMG (FMG F-cycle) driven by the supplied
    reduced->reduced prolongations ``Ps``, Galerkin RAP for coarse operators.

    The option VALUES come from :func:`multigrid_options.geometric_mg_bundle` —
    the same bundle the native (DMPlex-refinement) route applies — so custom-P
    and native multigrid cannot be configured differently (#468). ``coarse``
    selects the coarse-solve variant: ``"redundant"`` (gathered LU, the
    default, with a zero-pivot shift), or ``"gamg"`` only
    when asked for (``set_custom_fmg(..., coarse_solve="gamg")``), which
    installs :class:`GamgCoarseSolve` with ``near_null`` and ``null_modes``
    (vectors of the finest operator: the near-null space and the exact null
    space). ``smoother``
    is the variant ``solver.strategy`` asks for — pass
    ``solver._mg_smoother_variant``, or the strategy is honoured on the native route
    and silently ignored here, which is the drift this module exists to prevent.
    ``owned``
    is the solver's record of the option values UW3 has written, so a key the USER
    set is left alone (see :meth:`multigrid_options.MGSettings.apply`); ``None`` writes
    unconditionally, which is right for the rotated path's per-solve prefix.

    The bundle is written into the options DB under the PC's OWN options prefix
    (``pc.getOptionsPrefix()`` — e.g. ``Solver_N_`` for the scalar top-level PC,
    ``Solver_N_fieldsplit_velocity_`` for the Stokes velocity sub-PC) BEFORE
    ``setFromOptions``, and it clears the gamg keys — otherwise ``setFromOptions``
    re-reads a lingering ``pc_type=gamg`` and reverts ``setType("mg")``.
    ``setMGInterpolation`` persists through ``setFromOptions``; the first
    ``PCSetUp`` builds the coarse operators from our P (no
    ``MatProductReplaceMats`` shape bug, since the PCMG is fresh and P's size is
    fixed).

    ``patch_rows`` is the FAC configuration (#629): per PCMG level, ``None``
    (whole-level smoothing, the classical setup) or ``(owned, subdomain)``
    reduced-row index arrays from :func:`_fac_patch_split`, or a list of such
    pairs, one per block. A level with a patch gets a multiplicative composite
    smoother PC: the level's SOR, then a basic ASM over the blocks (patch plus
    halo, one operator-sparsity overlap layer), each block solved by LU with a
    nonzero shift and quotient minimum degree ordering. The SOR smooths the whole
    level; the blocks correct the rows the coarse level cannot represent. The keys
    written here (each FAC level's ``pc_type`` and its blocks' ``pc_type``, factor
    shift and factor ordering) are returned so a
    per-solve caller (the rotated path) can drop them from the DB, once
    :func:`_set_up_fac_smoothers` has set the FAC levels up from them."""
    nlev = len(Ps) + 1
    prefix = pc.getOptionsPrefix() or ""
    opts = PETSc.Options()
    multigrid_options.geometric_mg_bundle(coarse=coarse, smoother=smoother).apply(
        opts, prefix, owned=owned)
    # TODO(MEASURE): #629 contrast-campaign knob — smoother iteration count
    # override (the bundle's gmres/4 vs /8 discriminator); remove when settled.
    _sm_its = os.environ.get("UW_MG_SMOOTH_ITS")
    if _sm_its:
        opts[prefix + "mg_levels_ksp_max_it"] = _sm_its
    # Per-level override BEFORE setFromOptions: the numbered key beats the
    # generic mg_levels_pc_type from the bundle, and having it in the DB keeps
    # any later setFromOptions from reverting the live setType below.
    fac_keys = []
    if patch_rows:
        for l in range(1, nlev):
            if l < len(patch_rows) and patch_rows[l] is not None:
                # The whole-level smoother stays and the fault blocks apply ON
                # TOP of it (a multiplicative composite): replacing it starves
                # whatever the blocks leave out (#670).
                key = f"mg_levels_{l}_pc_type"
                opts[prefix + key] = "composite"
                fac_keys.append(key)
    # ``ksp_type`` is in the bundle (#514: a Krylov smoother makes this PC vary
    # between applications, so its KSP must judge convergence flexibly), but on
    # the top-level path the KSP consumed its options long before this
    # injection runs, so a database write alone never takes effect. Apply the
    # RESOLVED value — the bundle's, or the user's own where the ownership
    # latch left it alone — to the live object. The fieldsplit velocity
    # sub-KSP does not need this: its ``setFromOptions`` runs at the parent's
    # ``PCSetUp``, after the write.
    if ksp is not None:
        ksp.setType(opts.getString(prefix + "ksp_type", ksp.getType()))
        # KSPSetType re-creates the Krylov context with ITS defaults, so a restart the
        # options database carries (the solvers' default 100, or the user's own) is
        # lost here: re-apply it to the live object (measured: a single-field FMG
        # solve ran FGMRES(30) while its report said 100).
        if ksp.getType() in ("gmres", "fgmres", "lgmres", "dgmres", "pgmres", "pipefgmres") \
                and opts.hasName(prefix + "ksp_gmres_restart"):
            ksp.setGMRESRestart(opts.getInt(prefix + "ksp_gmres_restart"))
    # A FAC level's smoother keys (below) can still be in the database at a
    # re-install: the top-level path keeps them until a solve has set the levels
    # up (_release_fac_keys). A re-install whose level has no patch this time read the
    # level's "composite" back with no member PCs, which PETSc refuses (error 73
    # after mesh.deform, #1015), so a level without a patch now loses the FAC
    # configuration a previous install left: its pc_type when that is "composite"
    # with no member list of its own (a composite the user built names its members
    # in pc_composite_pcs), and that composite's block keys. Any other smoother key
    # on the level is the user's, and stays.
    for l in range(1, nlev):
        if patch_rows and l < len(patch_rows) and patch_rows[l] is not None:
            continue
        level = prefix + f"mg_levels_{l}_"
        if not (opts.hasName(level + "pc_type")
                and opts.getString(level + "pc_type") == "composite"
                and not opts.hasName(level + "pc_composite_pcs")):
            continue
        for stem in ("pc_type", "sub_1_sub_pc_type", "sub_1_sub_pc_factor_shift_type",
                     "sub_1_sub_pc_factor_mat_ordering_type"):
            if opts.hasName(level + stem):
                opts.delValue(level + stem)
    pc.setType("mg")
    pc.setMGLevels(nlev)
    pc.setMGType(PETSc.PC.MGType.FULL)
    for l in range(1, nlev):
        pc.setMGInterpolation(l, Ps[l - 1])
    pc.setFromOptions()
    if coarse == "gamg":
        # before any setup; the bundle's mg_coarse_pc_type=python keeps a later
        # setFromOptions on this type, and a python PC keeps its context when
        # no python type is given
        coarse_pc = pc.getMGCoarseSolve().getPC()
        coarse_pc.setType("python")
        coarse_pc.setPythonContext(GamgCoarseSolve(pc, near_null, null=null_modes))
    # FAC subdomains go on the LIVE smoother PCs — an IS cannot ride the
    # options DB. setFromOptions above has already pushed the bundle (and the
    # per-level asm keys) into the level KSPs, so the objects are stable now.
    if patch_rows:
        # The configuration, measured on the fine S-fault rig (TI 1e-3,
        # 4 September): whole-level SOR, then the fault blocks with an exact
        # LU sub-solve and one overlap layer — 10 velocity iterations against
        # 44 with no patch and 60 with blocks replacing the SOR; 11 against 57
        # at np=2. LU over an inexact block solve: on the add-on matrix's box
        # (experiment 1, 2026-11) the fastest inexact block solve, ILU(2) at
        # five steps, took 1.48 to 3.2 times LU's solve time for the same
        # Newton counts and slip.
        for l in range(1, nlev):
            entry = patch_rows[l] if l < len(patch_rows) else None
            if entry is None:
                continue
            # An entry is one (owned, subdomain) pair, or a LIST of them —
            # one ASM subdomain per block (the segmented-fault shape).
            blocks = entry if isinstance(entry, list) else [entry]
            # whole-level SOR first, then the fault blocks: the blocks correct
            # the band the level smoother cannot, and the level smoother keeps
            # everything the blocks leave out
            # TODO(BUG): the composite's first member is SOR whatever the
            # smoother variant; smoother="bulletproof" (mg_levels_pc_type asm,
            # multigrid_options) is not applied on FAC levels.
            spc = pc.getMGSmoother(l).getPC()
            spc.setType("composite")
            spc.setCompositeType(PETSc.PC.CompositeType.MULTIPLICATIVE)
            spc.addCompositePCType("sor")
            spc.addCompositePCType("asm")
            spc = spc.getCompositePC(1)
            spc.setType("asm")
            is_subs = [PETSc.IS().createGeneral(
                np.asarray(sub_rows, dtype=PETSc.IntType),
                comm=PETSc.COMM_SELF) for _own, sub_rows in blocks]
            # Subdomain = patch + halo. BASIC, not restricted, ASM: the
            # correction must land on the halo too. Measured (banded Poisson,
            # 4-level tail): restrict stalls the outer KSP at 80-375
            # iterations where basic runs 6 against a whole-level baseline
            # of 4 — discarding the halo correction breaks the interface
            # error systematically.
            spc.setASMType(PETSc.PC.ASMType.BASIC)
            spc.setASMLocalSubdomains(len(blocks), is_subs)
            # one operator-sparsity overlap layer on top of the transfer halo
            # (PCASM extends it via MatIncreaseOverlap at PCSetUp)
            spc.setASMOverlap(1)
            # Subdomain solver: FAC blocks are LU (with the nonzero shift
            # below); ILU there is a regression (#892). PCASM's default
            # sub-solve is unshifted ILU(0): it takes a NUMERIC_ZEROPIVOT on
            # the rotated Galerkin patch block (measured: min |diag| 8e-5 near
            # the constraint; PC_FAILED -11 before the first iteration), and
            # where it survives it is no band solve (UWTN 2026-022's linear
            # fault fixture at band ratio 24: 344 velocity iterations
            # against 67).
            # The block KSPs read these keys when the ASM sets up, which as
            # the composite's second member is its first application: a
            # caller that drops the keys after set-up calls
            # _set_up_fac_smoothers first.
            _sub_key = f"mg_levels_{l}_sub_1_sub_pc_type"
            opts[prefix + _sub_key] = "lu"
            fac_keys.append(_sub_key)
            # The rotated Galerkin patch block carries near-zero pivots
            # (constraint-zeroed transfer rows leave weakly-attached coarse
            # DOFs, min diag ~1e-5); an unshifted factorization takes
            # NUMERIC_ZEROPIVOT even as exact LU.
            key = _sub_key.replace("sub_pc_type", "sub_pc_factor_shift_type")
            opts[prefix + key] = "nonzero"
            fac_keys.append(key)
            # A fault band's block is long and narrow, and under PETSc's default
            # ordering (nd) its fill followed the subdomain's row numbering: the
            # add-on matrix's fault pair took 8.1e9 flops to factor at np 4 and
            # 2.35e10 at np 8 and 16, on the same rows. Quotient minimum degree
            # cuts it 25-58 times and makes it nearly the same at any rank count
            # (4.1e8 at np 8 and 16); the block's triangular solves, which every
            # smoother application pays, ran 3.5-6 times faster and the solve
            # 2.3-4 times, with the same iterations and slip (an HPC cluster, #895; rcm was
            # worse than nd). On blocks that are not bands it cost nothing: 1.2 to
            # 3 times less fill on every block measured (a review).
            # An ordering already in the database (the user's) is left in place,
            # and is not one of the keys a caller drops.
            key = _sub_key.replace("sub_pc_type", "sub_pc_factor_mat_ordering_type")
            if not opts.hasName(prefix + key):
                opts[prefix + key] = "qmd"
                fac_keys.append(key)
            for _is in is_subs:   # the PC holds its own references
                _is.destroy()
    return fac_keys


def _set_up_fac_smoothers(pc, fac_keys):
    """Set up every FAC level's smoother of the PCMG ``pc`` now, its ASM blocks
    included, and put the configured block solver on the live block KSPs.

    Call it after ``pc.setUp()``, with ``fac_keys`` as :func:`_configure_pcmg`
    returned them and before anything drops those keys from the options
    database. PCASM creates its block KSPs at its own set-up, and they read
    ``..._sub_pc_type`` and the factor shift from the database then. The ASM
    is the composite's second member, and the composite's set-up only hands its
    members their operators, so the ASM sets up at its first application. The rotated path drops its per-solve keys straight after
    set-up, so its blocks ran PCASM's default, unshifted ILU(0) where LU was
    configured (#892).

    The block solver is also set on each block's PC from the database, so the
    blocks run it even where the ASM had already set up before this call; the
    keys must still be in the database when it runs. FAC blocks are LU: ILU
    there is a regression. Their ordering (quotient minimum degree) comes from the
    database alone, read when the ASM sets up."""
    if not fac_keys:
        return
    opts = PETSc.Options()
    for l in range(1, pc.getMGLevels()):
        if not any(k.startswith(f"mg_levels_{l}_") for k in fac_keys):
            continue
        smoother = pc.getMGSmoother(l)
        smoother.setUp()
        asm = smoother.getPC().getCompositePC(1)
        asm.setUp()
        for block in asm.getASMSubKSP():
            prefix = block.getOptionsPrefix() or ""
            block_pc = block.getPC()
            block_pc.setType(opts.getString(prefix + "pc_type"))
            block_pc.setFactorShift(
                shift_type=opts.getString(prefix + "pc_factor_shift_type"))
            # The ordering is not set here: the blocks read it from the database at
            # the ASM's set-up above, and the key is there then on every path. Set
            # on a block that has already factored, it raises PETSc error 73, so it
            # cannot serve as insurance the way the type and the shift do.


def _topology_signature(mesh):
    """This rank's cell-node table of ``mesh``, as (shape, checksum): what a node move
    leaves alone and a repartition or a topology change does not. Not collective."""
    import zlib
    cn = np.ascontiguousarray(mesh._cell_node_indices(1, True))
    return cn.shape, zlib.crc32(cn.tobytes())


def _drop_options(prefix, keys):
    """Remove ``prefix + key`` from the options database for each of ``keys``.
    Not collective."""
    opts = PETSc.Options()
    for key in keys or ():
        if opts.hasName(prefix + key):
            opts.delValue(prefix + key)


def _release_fac_keys(solver, force=False):
    """Drop the FAC keys a top-level install left in the options database, once the
    solve has set the FAC levels up from them (#1019).

    The top-level PC sets its levels up inside the solve, so the keys must be in the
    database until then. A solve that ran a linear iteration applied every level's
    smoother, and the ASM blocks have read their LU, shift and ordering; a later
    set-up of an existing PC keeps what it has where the database says nothing, so
    the warm solves keep the blocks. A solve that ran none (a warm start already
    converged) keeps the keys for the next one. Called at the end of every solve, and
    when the preconditioner choice changes (``force``), when the keys can only
    mislead the route that replaces them: GAMG read the level's composite back with
    no members (PETSc error 73). Not collective.

    After the drop, a ``setFromOptions`` on the FAC level's own smoother KSP takes it
    back to the default smoother: the composite is gone from the database (measured on a
    Linux workstation: 3 to 5 iterations). No library path makes that call."""
    names = getattr(solver, "_custom_mg_fac_keys", None)
    if not names:
        return
    if not force:
        try:
            if solver.snes.getLinearSolveIterations() == 0:
                return
        except PETSc.Error:
            return                  # an unreadable SNES: the next solve decides
    _drop_options("", names)
    solver._custom_mg_fac_keys = None


def _free_after_install(solver):
    """After a solve whose hierarchy was (re)installed, destroy what the previous
    install dropped (#1020).

    In parallel petsc4py defers each destroy to a collective
    ``PETSc.garbage_cleanup``, which only a new mesh ran: every reinstall on the
    standard paths kept its predecessor's transfers and level objects (+28 entries
    and 8 MB per reinstall on the Stokes velocity block at np 2). The rotated path
    does the same at the end of a solve that rebuilt its workspace (#1007).
    Collective: an install runs on every rank or on none, so the flag agrees."""
    if not getattr(solver, "_custom_mg_installed", False):
        return
    solver._custom_mg_installed = False
    if solver.dm.comm.getSize() > 1:
        from underworld3 import mpi
        mpi._free_petsc_garbage(solver.dm.comm)


def _install_transfers(solver, Ps, verbose=False, patch_rows=None):
    """Configure the managed PCMG block to use the supplied prolongations.

    Two paths, keyed by ``solver._pc_option_prefix``:

    * **scalar / single-field vector** (top-level PC, prefix ``""``): build-time
      injection *before* the first ``PCSetUp`` — the first Galerkin assembly is
      built from our P directly.
    * **Stokes velocity block** (prefix ``"fieldsplit_velocity_"``): the velocity
      sub-PC is unreachable until the monolithic Jacobian is assembled
      (``PCFieldSplit`` forms ``A_vv`` via ``MatCreateSubMatrix``; ``snes.setUp``
      builds structure only -> err73). So force a Jacobian assembly, reach the
      velocity sub-PC, ``reset`` it and rebuild a fresh PCMG from our P, then
      re-attach the coupled Stokes nullspace.

    Either way ``KSPSetDMActive(OPERATOR, False)`` stops PETSc re-deriving the
    interpolation from the DM hierarchy."""
    nlev = len(Ps) + 1
    pfx = solver._pc_option_prefix or ""
    coarse = _registered_coarse_solve(solver) or "redundant"

    if pfx == "":
        ksp = solver.snes.getKSP()
        solver.snes.setUp()
        ksp.setDMActive(PETSc.KSP.DMActive.OPERATOR, False)
        # a single field: GAMG's own near-null space (the constant, or the
        # block's components) serves
        fac_keys = _configure_pcmg(ksp.getPC(), Ps, coarse=coarse,
                                   smoother=solver._mg_smoother_variant,
                                   owned=solver._managed_pc_options, ksp=ksp,
                                   patch_rows=patch_rows)
        # This PC sets its levels up inside the solve, from the FAC keys: they
        # leave the database after it (_release_fac_keys, #1019).
        prefix = ksp.getPC().getOptionsPrefix() or ""
        solver._custom_mg_fac_keys = [prefix + k for k in fac_keys] or None
        solver._custom_mg_installed = True
        if verbose:
            from underworld3 import mpi
            mpi.pprint(f"[{solver.name}] custom FMG installed: {nlev} levels, "
                       f"P sizes {[tuple(P.getSize()) for P in Ps]}")
        return

    if pfx != "fieldsplit_velocity_":
        raise NotImplementedError(
            f"custom_mg install: unsupported PC prefix '{pfx}'.")

    _install_velocity_block_transfers(solver, Ps, verbose=verbose,
                                      patch_rows=patch_rows)


def _install_velocity_block_transfers(solver, Ps, verbose=False,
                                      patch_rows=None):
    """Stokes velocity-block install (mechanism A: reset + fresh PCMG).

    Preconditions: ``solver._build`` + ``setFromOptions`` + ``_attach_stokes_nullspace``
    have run (the call site in ``SNES_Stokes_SaddlePt.solve`` guarantees this), so
    the SNES / DM exist but the Jacobian VALUES are not yet assembled."""
    snes = solver.snes
    snes.setUp()
    coarse = _registered_coarse_solve(solver) or "redundant"

    # 1. force monolithic Jacobian assembly so the fieldsplit can form A_vv
    x0 = solver.dm.getGlobalVec()
    x0.set(0.0)
    J = snes.getJacobian()[0]
    Pmat = snes.getJacobian()[1]
    try:
        f = J.createVecLeft()
        snes.computeFunction(x0, f)
        snes.computeJacobian(x0, J, Pmat)
    except PETSc.Error:
        # fallback: throwaway max_it=0 solve assembles + splits the operator
        solver._record_pc_fallback(
            "custom_mg.velocity_block_assembly",
            requested="direct Jacobian assembly (computeFunction/computeJacobian)",
            installed="throwaway max_it=0 assembly route; same PC installed",
            reason="build_failed",
            detail="snes.computeJacobian raised; the operator is assembled by "
                   "a zero-iteration solve instead")
        saved = (solver.petsc_options.getString("snes_max_it")
                 if solver.petsc_options.hasName("snes_max_it") else None)
        solver.petsc_options["snes_max_it"] = 0
        snes.setFromOptions()
        snes.solve(None, x0)
        if saved is not None:
            solver.petsc_options["snes_max_it"] = saved
        snes.setFromOptions()
    solver.dm.restoreGlobalVec(x0)

    # Wire the freshly-assembled Jacobian into the KSP/outer-PC. SNESSolve does
    # this lazily, but we reach the fieldsplit BEFORE the solve — without it the
    # outer PC can carry an unassembled operator and PCSetUp fails with
    # "Matrix must be set first" (err73) for some configurations.
    snes.getKSP().setOperators(J, Pmat)

    # 2. split -> reach the velocity sub-KSP / sub-PC (field 0)
    outer_pc = snes.getKSP().getPC()
    outer_pc.setUp()
    vel_ksp = outer_pc.getFieldSplitSubKSP()[0]
    vel_pc = vel_ksp.getPC()
    A_vv, P_vv = vel_pc.getOperators()        # capture before reset (reset drops them)

    # 3. fresh PCMG on the velocity sub-block from our Ps
    vel_ksp.setDMActive(PETSc.KSP.DMActive.OPERATOR, False)
    vel_pc.reset()
    vel_pc.setOperators(A_vv, P_vv)
    near = _velocity_rigid_body_modes(solver) if coarse == "gamg" else []
    fac_keys = _configure_pcmg(vel_pc, Ps, coarse=coarse,
                               smoother=solver._mg_smoother_variant,
                               owned=solver._managed_pc_options,
                               patch_rows=patch_rows, near_null=near)
    for m in near:
        m.destroy()
    vel_pc.setUp()
    _set_up_fac_smoothers(vel_pc, fac_keys)
    # The FAC levels are set up and hold their block solver: the keys leave the
    # database now, as on the rotated path. Left there, a later route that reads
    # this prefix (a GAMG level, an install without the patch) built a composite
    # with no members: PETSc error 73 (#1015, #1019).
    _drop_options(vel_pc.getOptionsPrefix() or "", fac_keys)
    solver._custom_mg_installed = True

    # 4. re-attach the coupled Stokes nullspace (operator state was touched)
    solver._attach_stokes_nullspace()

    if verbose:
        from underworld3 import mpi
        vel_prefix = vel_pc.getOptionsPrefix() or "fieldsplit_velocity_"
        mpi.pprint(f"[{solver.name}] custom FMG installed on velocity block: "
                   f"{len(Ps) + 1} levels, sub-prefix {vel_prefix!r}, "
                   f"P sizes {[tuple(P.getSize()) for P in Ps]}")


class CustomMGHierarchy:
    """A generalized FMG hierarchy: a sequence of level meshes (coarsest..finest)
    whose transfers are built by a pluggable builder, with BCs applied at every
    level. Adapter-agnostic — it consumes meshes + a way to get each level's
    BC-reduced DOF map; it does not know how the levels were produced.

    Parameters
    ----------
    level_meshes : list of Mesh
        Coarsest-first; the LAST entry must be the solver's own mesh.
    builder : {"barycentric", "rbf"}
        Per-level node prolongation builder.
    field_id : int or None
        Field index for multi-field solvers (e.g. 0 = velocity); None = single field.
    cross_partition : {"auto", True, False}
        Parallel (np>1) transfer strategy. ``False`` = rank-local point location
        (the co-partitioned nested / adapt-child fast path; each rank uses only its
        LOCAL coarse coords). ``True`` = all-gather the coarse cloud so every rank
        locates its fine nodes against the FULL coarse mesh (required when coarse
        and fine are partitioned independently — non-nested coarse tails). ``"auto"``
        (default) uses the fast path and, if it produces a zero-column transfer
        (the signature of a cross-partition point-location miss), rebuilds that
        level cross-partition. Serial builds ignore this.
    fac_zone : array_like of bool, or list of such, or None
        The fault-zone patch key for the FINEST level's strong (ASM) patch
        smoother (#629): a boolean mask over the finest mesh's cells — the
        painted / placed band the modeler authored — or a LIST of masks for
        one ASM block per fault segment (masks may overlap; a junction cell
        in two masks sits inside both blocks). When the finest level carries
        a split fault, its structural patch (the rows the transfer cannot
        represent) is added as one more block, unless the split level's cover
        gate declines it; a level without a split keys the patch on the masks
        alone (#921). ``None`` keys the patch on the structural rows alone.
        Pass a mask on every rank, all-False where a rank holds no zone cell,
        or None on every rank.
    """

    def __init__(self, level_meshes, builder="barycentric", field_id=None,
                 cross_partition="auto", fac_zone=None, fac_block_rows=2000):
        if builder not in _BUILDERS:
            raise ValueError("builder must be 'barycentric' or 'rbf'")
        if len(level_meshes) < 2:
            raise ValueError("need at least 2 levels (>=1 coarse + finest)")
        if cross_partition not in ("auto", True, False):
            raise ValueError("cross_partition must be 'auto', True or False")
        self.level_meshes = list(level_meshes)
        self.builder = _BUILDERS[builder]
        self.builder_name = builder
        self.field_id = field_id
        self.cross_partition = cross_partition
        self.fac_zone = self._validated_fac_zone(fac_zone)
        # rows per band block before its overlap layer. Measured on the
        # fine S-fault rig (TI 1e-3, 4 September): one block of 15736 rows
        # takes 10 velocity iterations, blocks of ~2000 rows 12, of ~600
        # rows 15 in serial and 30 at np=2 — and the exact sub-solve's
        # cost is bounded by the cap however long the band grows.
        self.fac_block_rows = int(fac_block_rows)
        self.transfers = None
        # the FAC patch per level as installed, summed over the ranks
        # (_fac_patch_summary); set where the patch goes onto the smoothers
        self.patch_summary = None
        # Split-level multigrid (utilities.fault_mg): a COARSE level carrying a
        # split-node fault takes the side-aware cell-located transfer, and its
        # unreached unknowns are dropped at install rather than repaired.
        from underworld3.utilities.fault_mg import is_split_level
        self.has_split_levels = any(is_split_level(m) for m in self.level_meshes[:-1])
        # A coarse unknown no fine unknown reaches (a non-nested level: a
        # cut, a placed band, a relaxed child) is DROPPED at install, never
        # repaired by nearest-node injection. The injection put a weight-1
        # entry on a fine row that already carried one, two identical
        # columns, a singular Galerkin coarse operator: NaN on a two-mid
        # ladder chain (serial, 4 orphans, split and unsplit finest alike)
        # and 512 duplicated columns at np = 2. Kept as an attribute so the
        # install paths read one rule.
        self.drop_orphans = True

    def _validated_fac_zone(self, fac_zone):
        """Normalise ``fac_zone`` to None or a list of boolean cell masks.

        Validated against the FINEST level's cell count at construction —
        a mask of the wrong length would otherwise surface as a silently
        empty (or wrong) patch, which is exactly the declining-quietly
        failure mode the ASM probe discipline exists to catch.

        Collective: the keying must be the same on every rank, a mask on
        every rank (all-False where the rank holds no zone cell) or None on
        every rank. The parallel finest level gathers the masks' rows, so a
        rank keyed differently would wait in another collective (#925)."""
        masks = None
        if fac_zone is not None:
            masks = (list(fac_zone) if isinstance(fac_zone, (list, tuple))
                     else [fac_zone])
        finest = self.level_meshes[-1]
        counts = finest.dm.comm.tompi4py().allgather(
            -1 if masks is None else len(masks))
        if len(set(counts)) > 1:
            raise ValueError(
                f"fac_zone: the ranks pass {counts} masks (-1 for None); pass "
                f"a mask on every rank, all-False where a rank holds no zone "
                f"cell, or None on every rank.")
        if masks is None:
            return None
        if not masks:
            raise ValueError("fac_zone holds no mask; pass None for no zone.")
        cS, cE = finest.dm.getHeightStratum(0)
        out = []
        for k, mk in enumerate(masks):
            arr = np.asarray(mk, dtype=bool)
            if arr.ndim != 1 or arr.shape[0] != cE - cS:
                raise ValueError(
                    f"fac_zone mask {k}: expected a 1-D boolean mask over the "
                    f"finest mesh's {cE - cS} cells (plex cell order), got "
                    f"shape {arr.shape}.")
            out.append(arr)
        return out

    def _recorded_node_transfer(self, level, nlev, degree, n_coarse, n_fine):
        """The EXACT nested prolongation recorded by ``mesh.adapt`` for this
        transfer, or ``None`` to fall back to point location.

        ``adapt`` maintains the parent/child relation, so for a bisection
        hierarchy the coarse-to-fine embedding is known exactly — every fine
        vertex is an inherited coarse vertex (weight 1) or an edge midpoint
        (1/2, 1/2). Using it avoids re-deriving an approximation by Delaunay
        point location, and it is **structurally full rank**: no coarse DOF can
        be left without a fine image, so the zero-column failure (#424) cannot
        arise on this path.

        Restricted to ``degree == 1``: the recorded relation is vertex-level,
        and a higher-degree field also has edge/face DOFs that it says nothing
        about. Those still go through the geometric builder — see #425 for the
        any-degree extension (record the parent CELL, then evaluate the coarse
        basis at the fine DOF reference coordinates).

        The recorded list covers the ADAPT generations only; the uniform coarse
        tail beneath them is not a bisection hierarchy, so its transfers keep
        using the builder. Shapes are checked rather than assumed — a mismatch
        means the levels do not line up as expected and it is safer to fall
        back than to install a silently wrong transfer.
        """
        import scipy.sparse as sp
        if degree != 1:
            return None
        recorded = getattr(self.level_meshes[-1], "_adapt_prolongation", None)
        if not recorded:
            return None
        idx = level - (nlev - len(recorded))
        if idx < 0 or idx >= len(recorded) or recorded[idx] is None:
            return None
        rows, cols, vals = recorded[idx]
        if (rows.size == 0 or int(rows.max()) >= n_fine
                or int(cols.max()) >= n_coarse):
            return None
        return sp.csr_matrix((vals, (rows, cols)), shape=(n_fine, n_coarse))

    def _split_fields(self, solver):
        """The fields of the target split. ``field_id=0`` on a solver with coupled
        fields means the whole velocity split, which always groups the coupled
        fields with velocity (``pc_fieldsplit_0_fields = 0,<coupled ids>``): a
        velocity-only transfer would not match that operator."""
        fid = self.field_id
        if isinstance(fid, (list, tuple)):
            return [int(f) for f in fid]
        coupled = getattr(solver, "_coupled_fields", None) or []
        if fid == 0 and coupled:
            return [0] + [int(c.field._solver_field_id) for c in coupled]
        return None

    @staticmethod
    def _field_variable(solver, f):
        """The MeshVariable that owns solver field ``f`` (its degree / continuity
        set the node cloud of that field's transfer)."""
        if f == 0:
            return solver.Unknowns.u
        for c in getattr(solver, "_coupled_fields", None) or []:
            if int(c.field._solver_field_id) == f:
                return c.field
        raise ValueError(f"custom_mg: no velocity-split field with id {f}")

    def build(self, solver, _var=None):
        """Build the BC-reduced prolongations. ``solver`` is the (built) finest
        solver. Each COARSE level's BC-constrained reduced map is derived directly
        from the coarse mesh DM by copying the finest solver's fields + DS onto it
        (no throwaway solver); the finest level reads its map from ``solver.dm``.

        Serial: scipy reduced->reduced CSR. Parallel (np>1): rank-local node-level
        weights assembled into MPIAIJ transfers with global-section reduced
        numbering (nested co-partitioned path).

        COLLECTIVE, and agreed on failure (#874): the build runs inside one
        ``agreed_build`` context, so a rank-local exception on one rank is
        raised on every rank as the same ``CollectiveBuildError`` (a builder
        failure, which the mesh-owned path retries with the next builder), at
        the next agreement point or at the build's end. The set-up phase has an
        agreement point before each of its collectives, and so does the
        per-level loop's own body (each level starts at one); the transfer
        builders it calls keep their own guards until they are converted."""
        from underworld3.utilities.agreed_build import agreed_build

        # A split holding coupled fields with the velocity: one transfer per field,
        # each built (and agreed) as a single-field one, then scattered into the
        # split's numbering. Decided from solver state that is the same on every rank.
        if _var is None:
            fields = self._split_fields(solver)
            if fields is not None and len(fields) > 1:
                return self._build_multifield(solver, fields)

        with agreed_build("custom_mg.build"):
            return self._build_body(solver, _var)

    def _build_body(self, solver, _var=None):
        """The body of :meth:`build`, inside its agreement context. ``_var`` is the
        field variable of a single-field transfer inside a multi-field split
        (:meth:`_build_multifield`); None means the velocity."""
        from underworld3 import mpi
        from underworld3.utilities.agreed_build import (agree,
                                                        allreduce as agreed_allreduce)
        var = solver.Unknowns.u if _var is None else _var
        degree = var.degree
        continuous = getattr(var, "continuous", True)
        nlev = len(self.level_meshes)
        parallel = mpi.size > 1

        # Operator-faithful finest level: finalize the DM section and assemble the
        # operator BEFORE reading the finest reduced map. The finest transfer's row
        # space must be the space the operator's PCMG will Galerkin against; the DM
        # global section is that space only once the SNES is set up (an adapt()
        # child can otherwise carry a not-yet-finalized / auxiliary section that
        # disagrees with the assembled operator -> rectangular finest transfer ->
        # cryptic PETSc error 60 in the PtAP). setUp is idempotent (the install
        # paths call it again).
        try:
            solver.snes.setUp()
        except Exception as err:
            # an error every rank raised together is not swallowed (#874)
            from underworld3.utilities.agreed_build import reraise_agreed
            reraise_agreed(err)
            # Sanctioned swallow: setUp can fail on a not-yet-fully-configured
            # SNES (pre-solve injection). The install paths call setUp again;
            # the finest map then reads the DM's current global section. The
            # skip is recorded so "the section was finalized" is checkable.
            solver._record_pc_fallback(
                "custom_mg.presolve_setup",
                requested="pre-build snes.setUp() (finalize the DM section)",
                installed="deferred to install-time setUp",
                reason="check_skipped",
                detail="setUp raised on the not-yet-fully-configured SNES")

        coords, maps, ncomp = [], [], []
        for k, mesh in enumerate(self.level_meshes):
            # an agreement point before each collective of the set-up phase
            # (#874): the node coordinates build a basis DM, the layouts clone
            # the level's DM
            agree()
            c = np.asarray(mesh._get_coords_for_basis(degree, continuous))
            finest = (k == nlev - 1)
            if parallel:
                # ``maps`` holds a LevelLayout per level in parallel, and a
                # bare reduced->full index array per level in serial.
                agree()
                lay = (_level_dof_layout(solver.dm, self.field_id) if finest
                       else _coarse_dof_layout(solver, mesh, self.field_id))
                nfull = lay.n_full
                maps.append(lay)
            else:
                rmap, nfull = (_reduced_map(solver.dm, self.field_id) if finest
                               else _coarse_reduced_map(solver, mesh, self.field_id))
                maps.append(rmap)
            # The component count is the field's: take it over the whole level,
            # since a rank can hold no node of a small one.
            nodes, dofs = c.shape[0], nfull
            if parallel:
                level_comm = solver.dm.comm.tompi4py()
                nodes = agreed_allreduce(level_comm, nodes)
                dofs = agreed_allreduce(level_comm, dofs)
            nc = dofs // nodes
            if dofs % nodes != 0:      # allreduced: every rank raises
                raise CollectiveBuildError(
                    f"level {k}: full DOFs {dofs} not divisible by nodes {nodes}")
            coords.append(c)
            ncomp.append(nc)

        if len(set(ncomp)) != 1:       # from allreduced counts: every rank raises
            raise CollectiveBuildError(
                f"inconsistent component counts across levels: {ncomp}")
        nc = ncomp[0]

        # A level that has moved since it was made (mesh.deform, a mover) is
        # read where it was made. A move keeps the cells and every node's
        # parent below, so the pair's transfer is the one the pair had before
        # the move; built from the moved coordinates the transfer follows the
        # displacement instead. An unmoved level is read on its own
        # coordinates, and so is one made on a moved mesh (an adapt child, a
        # cut, a placement): a change of topology makes a new mesh, whose
        # as-built geometry is its own. Simplex levels only.
        from underworld3.utilities import fault_mg
        built_vertices, built_nodes = [None], [coords[0]]
        for l in range(1, nlev):
            level = self.level_meshes[l]
            agree()                    # the move check is collective
            moved = fault_mg.as_built_nodes(level, degree, continuous)
            built_nodes.append(coords[l] if moved is None else moved)
            built_vertices.append(None if moved is None
                                  else level._transfer_vertices)
        # The coarse side of each pair. A coarse level that moved with the
        # finest (Mesh._move_coarse_levels_with_the_finest) is read where it was
        # made when the fine level is, so the pair stands on one geometry and
        # its transfer is the one it had before the move. Any other coarse level
        # is read where it stands: unmoved, that is where it was made, and a
        # level a mesh was made on after it moved (an adapt child's parent) is
        # the geometry the fine level was built on.
        coarse_nodes, coarse_vertices = [None], [None]
        for l in range(1, nlev):
            below = self.level_meshes[l - 1]
            agree()                    # the move check is collective
            followed = (built_vertices[l] is not None
                        and getattr(below, "_moves_with_the_finest", False))
            moved = (fault_mg.as_built_nodes(below, degree, continuous)
                     if followed else None)
            coarse_nodes.append(coords[l - 1] if moved is None else moved)
            coarse_vertices.append(None if moved is None else below._transfer_vertices)

        # Operator-faithful check: the finest reduced map must span exactly the
        # assembled operator's rows. Checkable directly for the monolithic
        # single-field operator (field_id is None — scalar / single-field vector,
        # e.g. Poisson, Projection, semi-Lagrangian AdvDiffusion on an adapt child).
        # Fail here with an actionable message rather than deep inside PETSc's PtAP.
        if self.field_id is None:
            agree()
            self._assert_finest_matches_operator(solver, maps[-1], parallel)

        Ps = []
        # FAC patch smoothing (#629): one entry per PCMG level; level ``l``'s
        # patch is read off its own transfer ``Ps[l-1]``, in the level
        # operator's row numbering (global rows in parallel, #670).
        self.level_patch_rows = [None] * nlev
        # per level, the cover gate's verdict where it ran (#918): rows,
        # patch+halo rows and taken, global counts, the same on every rank.
        # It is the gate's verdict: install can still drop a renumbered
        # coarse level's patch afterwards.
        self.fac_gate = [None] * nlev
        # the record of the previous install no longer describes these rows
        self.patch_summary = None
        # per level, the parallel cell-located transfer's hit-rate record
        self.level_transfer_stats = [None] * nlev
        # per level, what the split-level transfer's fault-copy repair did
        # (fault_mg.last_parent_rows, #1120); None where it did not run
        self.level_parent_rows = [None] * nlev
        comm = solver.dm.comm
        # TODO(MEASURE): the env flag is an A/B affordance for the #629 campaign;
        # remove when settled. A move since the patch was built kills it, or on a
        # zone-keyed level only the rows the coincidence test found (#1017). That
        # test and the cut of a zone into blocks still read the current
        # coordinates, so the ruling stands as it is.
        agree()
        killed = self._fac_patch_killed(solver)
        fac_on = (not os.environ.get("UW_CUSTOM_MG_DISABLE_FAC")
                  and killed != "all")
        structural_on = killed is None
        # the end of the set-up phase: an agreement point before the per-level
        # transfer loop's collectives (#874)
        agree()
        for l in range(1, nlev):
            # A pair the add-on partition recorded (the base's finest static
            # level against the first add-on level, which the partition moved
            # apart, and any unsplit pair of moved add-on levels) carries the
            # exact parent relation: each fine cell's parent is fetched from
            # its rank through a star forest, and nothing is located across
            # partitions. Split coarse levels are never recorded against, so
            # their pairs keep the side-aware cell-located transfer. The
            # recorded route takes a moved level back to its reference geometry
            # itself, so it is handed the current coordinates.
            # each level starts at an agreement point (#874): a failure in the
            # previous level's rank-local tail is raised here on every rank
            agree()
            pre = (fault_mg.provenance_source(self.level_meshes[l - 1],
                                              self.level_meshes[l])
                   if parallel else None)

            def provenance_transfer():
                agree()
                P = fault_mg.provenance_transfer_parallel(
                    self.level_meshes[l - 1], self.level_meshes[l], pre, degree,
                    continuous, coords[l - 1], coords[l], maps[l - 1], maps[l],
                    nc, comm)
                self.level_transfer_stats[l] = fault_mg.last_transfer_stats
                return P
            # Split-level multigrid: every pair touching a split level takes
            # the cell-located transfer. A split COARSE level defeats the
            # node-cloud builders (they triangulate the coarse nodes, and
            # coincident slit nodes make that degenerate); the transfer reads
            # the coarse CELLS instead and keeps each side's nodes on their
            # own side. Its unreached coarse unknowns (a few near the tips)
            # are dropped at install time — never repaired by injection, which
            # duplicated columns and made the Galerkin operators singular in
            # parallel. A hierarchy whose ONLY split level is the finest (a
            # welded tail under a split fault, the placed ribbon of #670)
            # keeps the builders, the orphan repair and the FAC patch it
            # always had.
            if self.has_split_levels and (
                    fault_mg.is_split_level(self.level_meshes[l - 1])
                    or fault_mg.is_split_level(self.level_meshes[l])):
                fault_mg.last_parent_rows = None
                if pre is not None:
                    P = provenance_transfer()
                elif parallel:
                    agree()
                    P = fault_mg.cell_located_transfer_parallel(
                        self.level_meshes[l - 1], self.level_meshes[l], degree,
                        continuous, coarse_nodes[l], built_nodes[l], maps[l - 1],
                        maps[l], nc, comm, fine_vertices=built_vertices[l])
                    self.level_transfer_stats[l] = fault_mg.last_transfer_stats
                else:
                    Pn = fault_mg.cell_located_prolongation(
                        self.level_meshes[l - 1], self.level_meshes[l], degree,
                        continuous, coarse_coords=coarse_nodes[l],
                        fine_coords=built_nodes[l],
                        fine_vertices=built_vertices[l])
                    P = _to_petsc_aij(
                        _reduced_from_node_transfer(Pn, maps[l - 1], maps[l], nc))
                self.level_parent_rows[l] = fault_mg.last_parent_rows
                Ps.append(P)
                continue
            if parallel:
                args = (coarse_nodes[l], built_nodes[l], maps[l - 1], maps[l], nc,
                        self.builder, comm)
                if pre is not None:
                    P = provenance_transfer()
                elif self.cross_partition is True:
                    agree()
                    P = _build_crosspart_transfer(*args)
                else:
                    agree()
                    built = {}
                    P = _build_parallel_transfer(*args, stats=built)
                    # "auto": a zero-column transfer means the coarse level is NOT
                    # co-partitioned with the fine level (a fine leaf sits in an
                    # off-rank coarse cell). Rebuild it spanning partitions —
                    # and keep the rebuild only where it does better. On a
                    # placed band distributed over two ranks (#671) the
                    # co-partitioned build left 3 orphan columns and the
                    # cross-partition build 16,791 of 96,009; the repair then
                    # injected all of them and the coarse operator was
                    # nonsense (KSP reason -11 at the first iteration). The
                    # few genuine orphans are the repair's job below.
                    agree()
                    n_zero = _count_zero_columns_parallel(P, comm)
                    # A fine node outside its rank's LOCAL coarse hull is snapped
                    # to the nearest local coarse node: a WRONG row, which no
                    # zero-column count can see. It happens whenever the fine
                    # partition is not the coarse one — a split finest whose
                    # fault star was moved to one rank (measured: 3026 of 7500
                    # nodes on that rank, 2192 wrong rows). Such a level is
                    # rebuilt across partitions whatever its column count.
                    #
                    # Only a node inside the GLOBAL coarse hull can be placed by
                    # the rebuild. A curved boundary's snapping puts refined
                    # boundary nodes outside the coarse chords, and so outside the
                    # global hull as well: counting them rebuilt every level of an
                    # annulus for nothing (#885). Where the global hull still
                    # holds some of a rank's outside nodes (a 3-D shell at np 4
                    # rebuilds one level), the rebuild runs and does no harm.
                    # The check is collective and only "auto" reads it; the
                    # setting is the same on every rank.
                    n_out = (_misplaced_outside_global_hull(
                        coarse_nodes[l], built_nodes[l], built, comm)
                        if self.cross_partition == "auto" else 0)
                    if self.cross_partition == "auto" and (n_zero > 0 or n_out > 0):
                        agree()
                        P_x = _build_crosspart_transfer(*args)
                        agree()
                        n_x = _count_zero_columns_parallel(P_x, comm)
                        if n_out > 0 or n_x < n_zero:
                            P.destroy()
                            P = P_x
                        else:
                            P_x.destroy()
                            if n_x > n_zero:
                                import warnings
                                warnings.warn(
                                    f"custom_mg: the cross-partition transfer "
                                    f"{l - 1}->{l} left {n_x} coarse DOF(s) "
                                    f"without a fine image where the "
                                    f"co-partitioned one left {n_zero}; kept "
                                    f"the co-partitioned transfer (#671).")
                # an orphan coarse DOF (no fine image) is dropped at install
                # (restrict_unreached), never injected — see drop_orphans
                # FAC in parallel (#670): the serial branch's blocks, in GLOBAL
                # row numbering. The structural split reads this rank's owned
                # rows of the distributed transfer, under one collective cover
                # verdict. A zone's rows are gathered from every rank (the
                # layout's ghost-resolved l2g names a masked cell's off-rank
                # nodes by their owner's rows), and the zone and the structural
                # rows are cut into blocks from what every rank holds, so the
                # blocks do not depend on the partition (#925).
                if fac_on and l == nlev - 1:
                    lay = maps[l]
                    blocks = []
                    zones = []
                    if self.fac_zone is not None:
                        agree()            # the node table builds a basis DM
                        cn = self.level_meshes[l]._cell_node_indices(
                            degree, continuous)
                        for mk in self.fac_zone:
                            nodes = np.unique(cn[np.asarray(mk, dtype=bool)])
                            rows = lay.l2g[nodes[:, None] * nc
                                           + np.arange(nc)[None, :]]
                            n, c = np.nonzero(rows >= 0)
                            zones.append((rows[n, c], coords[l][nodes[n]]))
                    # A placed split fault's structural rows (its band, the
                    # split duplicates and the fill around them) are rows the
                    # coarse level cannot represent, and whole-level SOR
                    # converges them slowly: with a TI zone keyed beside a
                    # split fault at h_b/S = 24, leaving them out took 820
                    # velocity iterations over 17 applications against 94
                    # (#921). They join the zone's blocks whatever the zone
                    # covers, under the split level's gate (#918). A level
                    # without a split keeps the zone's blocks alone, the
                    # default #670 measured on a placed weak plane. The split
                    # marker is the same on every rank.
                    # A keyed zone beats detection, as in the serial branch,
                    # even where its masks hold no cell on any rank. The
                    # split marker and the keying are the same on every rank,
                    # so the cover gate's collectives run on all or none.
                    split = None
                    split_level = fault_mg.is_split_level(self.level_meshes[l])
                    keyed = self.fac_zone is not None
                    mpi_comm = comm.tompi4py()
                    if (split_level or not keyed) and structural_on:
                        gate = {}
                        agree()
                        split = _fac_patch_split_parallel(
                            P, coords[l - 1], coords[l], maps[l - 1], lay, nc,
                            mpi_comm,
                            cover_max=self._fac_cover_max(l),
                            gate=gate)
                        self.fac_gate[l] = gate or None
                    # split is None on every rank or on none: the gate's
                    # verdict is collective
                    if keyed or split is not None:
                        # TODO(MEASURE): #670 knob — rows per block; the
                        # default comes from the size sweep.
                        cap = int(os.environ.get("UW_FAC_BLOCK_ROWS",
                                                 self.fac_block_rows))
                        agree()
                        blocks = _gathered_patch_blocks(
                            zones, split, cap, lay.rstart, mpi_comm)
                    # every rank installs the patch, or none does: a rank with
                    # no rows of its own still sets the smoother type
                    n_any = agreed_allreduce(comm.tompi4py(), len(blocks), op=MPI.MAX)
                    if n_any:
                        self.level_patch_rows[l] = (
                            blocks if len(blocks) != 1 else blocks[0]) \
                            if blocks else (np.zeros(0, dtype=np.int64),
                                            np.zeros(0, dtype=np.int64))
                Ps.append(P)
            else:
                # A native refine() pair gets the EXACT nested embedding at the
                # field's own degree (#629 item 1): the point-located builders
                # scatter across the non-nested >P1 node clouds and fatten the
                # Galerkin product 3-5x. Declines (None) fall through to the
                # recorded/geometric routes unchanged.
                Pn = None
                # TODO(MEASURE): the env flag is an A/B affordance for the #629
                # benchmark campaign (nested-native vs geometric on the base
                # ladder); remove once the comparison is settled.
                if (not os.environ.get("UW_CUSTOM_MG_DISABLE_NESTED_NATIVE")
                        and _is_native_refine_pair(self.level_meshes[l - 1],
                                                   self.level_meshes[l])):
                    Pn = nested_refine_pair_prolongation(
                        self.level_meshes[l - 1], self.level_meshes[l],
                        degree, continuous,
                        coarse_coords=coarse_nodes[l], fine_coords=built_nodes[l],
                        fine_vertices=built_vertices[l],
                        coarse_vertices=coarse_vertices[l])
                if Pn is None:
                    Pn = self._recorded_node_transfer(
                        l, nlev, degree, coords[l - 1].shape[0],
                        coords[l].shape[0])
                if Pn is not None:
                    Pr = _reduced_from_node_transfer(Pn, maps[l - 1], maps[l], nc)
                else:
                    Pr = _reduced_transfer(coarse_nodes[l], built_nodes[l],
                                           maps[l - 1], maps[l], nc, self.builder)
                # an orphan coarse DOF (no fine image) is dropped at install
                # (restrict_unreached), never injected — see drop_orphans
                if fac_on:
                    # An EXPLICIT zone beats detection: a painted weak/TI
                    # band has no split topology to detect, but the modeler
                    # knows exactly which cells were painted. The fac_zone
                    # masks key the finest level's strong patch to those
                    # cells' DOFs (#629 — the patch solve is rheology-
                    # agnostic; only detection was split-specific).
                    if getattr(solver, "_fac_zone_cells", None) is not None:
                        raise RuntimeError(
                            "solver._fac_zone_cells is retired; pass the "
                            "mask(s) as set_custom_fmg(..., fac_zone=...). "
                            "(A silently ignored zone would leave the patch "
                            "structural-only — the declining-quietly failure "
                            "the #629 campaign was bitten by.)")
                    masks = self.fac_zone
                    if masks is not None and l == nlev - 1:
                        # one mask -> one block; a LIST of masks -> one ASM
                        # block per mask. Masks may overlap (a junction cell
                        # in two masks sits inside both blocks — the
                        # junction-coupling design).
                        cn = self.level_meshes[l]._cell_node_indices(
                            degree, continuous)
                        node_of_row = np.asarray(maps[l]) // nc
                        blocks = []
                        covered = np.zeros(len(node_of_row), dtype=bool)
                        cap = int(os.environ.get("UW_FAC_BLOCK_ROWS",
                                                 self.fac_block_rows))
                        for mk in masks:
                            node_in = np.zeros(coords[l].shape[0], dtype=bool)
                            node_in[np.unique(
                                cn[np.asarray(mk, dtype=bool)])] = True
                            rows = np.flatnonzero(
                                node_in[node_of_row]).astype(np.int64)
                            for piece in _segment_block(
                                    rows, node_of_row[rows], coords[l], cap):
                                if piece.size:
                                    blocks.append((piece, piece))
                                    covered[piece] = True
                        # A split level's structural rows join the zone's
                        # blocks as one more block under the split level's
                        # gate, as in the parallel branch (#921, #918); a
                        # level without a split keeps the zone's blocks alone
                        # (#670).
                        split = None
                        if fault_mg.is_split_level(self.level_meshes[l]) and structural_on:
                            gate = {}
                            split = _fac_patch_split(
                                Pr, coords[l - 1], coords[l], maps[l - 1],
                                maps[l], nc, cover_max=self._fac_cover_max(l),
                                gate=gate)
                            self.fac_gate[l] = gate or None
                        if split is not None:
                            _own, sub = split
                            extra = sub[~covered[sub]].astype(np.int64)
                            if extra.size:
                                blocks.append((extra, extra))
                        self.level_patch_rows[l] = (
                            None if not blocks
                            else blocks[0] if len(blocks) == 1 else blocks)
                    else:
                        gate = {}
                        self.level_patch_rows[l] = _fac_patch_split(
                            Pr, coords[l - 1], coords[l], maps[l - 1],
                            maps[l], nc, cover_max=self._fac_cover_max(l),
                            gate=gate)
                        self.fac_gate[l] = gate or None
                Ps.append(_to_petsc_aij(Pr))
        self.transfers = Ps
        if (solver._custom_mg or {}).get("verbose"):
            verdicts = [f"level {l} {'taken' if g['taken'] else 'declined'} "
                        f"({g['subdomain_rows']} of {g['rows']} rows in patch+halo)"
                        for l, g in enumerate(self.fac_gate) if g]
            mpi.pprint(f"[{solver.name}] FAC cover gate: "
                       + ("; ".join(verdicts) or "not run"))
        return Ps

    def _build_multifield(self, solver, fields):
        """Transfers for a split holding several fields (velocity + coupled).

        Each field's transfer is built exactly as a single-field one (its own
        degree, continuity and component count; BC-reduced on every level), in
        that field's own global numbering. They are then scattered into the
        split's global numbering, which interleaves the fields point by point
        (DMCreateSubDM over ``fields``): P = sum_f E_f(fine) P_f E_f(coarse)^T.
        Fields do not couple in the transfer. Serial and parallel alike (the
        per-field transfers are PETSc matrices either way). FAC patch smoothing
        is per-field row-numbered, so it is left off (whole-level smoothing)."""
        nlev = len(self.level_meshes)
        per_field = {}
        for f in fields:
            sub = CustomMGHierarchy(self.level_meshes, builder=self.builder_name,
                                    field_id=f, cross_partition=self.cross_partition)
            per_field[f] = sub.build(solver, _var=self._field_variable(solver, f))
        dms = [(_clone_dm_with_solver_discretisation(solver, m) if k < nlev - 1
                else solver.dm) for k, m in enumerate(self.level_meshes)]
        maps = [_split_index_maps(dm, fields) for dm in dms]
        comm = solver.dm.comm
        Ps = []
        for l in range(1, nlev):
            nloc_f, nloc_c = maps[l]["nloc"], maps[l - 1]["nloc"]
            s0 = maps[l]["s0"]
            # every owned split row is exactly one field's owned row: gather the
            # fields' local CSR blocks, renumber rows/columns into the split, and
            # assemble one CSR (vectorised; a per-row setValues loop cost minutes)
            rows, cols, vals = [], [], []
            for f in fields:
                Pf = per_field[f][l - 1]
                r0, _r1 = Pf.getOwnershipRange()
                ip, jj, vv = Pf.getValuesCSR()
                nr = len(ip) - 1
                local_rows = np.repeat(np.arange(nr), np.diff(ip))
                rows.append(maps[l][f][r0 + local_rows] - s0)
                cols.append(maps[l - 1][f][np.asarray(jj, dtype=np.int64)])
                vals.append(np.asarray(vv))
            rows = np.concatenate(rows)
            cols = np.concatenate(cols)
            vals = np.concatenate(vals)
            order = np.lexsort((cols, rows))
            rows, cols, vals = rows[order], cols[order], vals[order]
            indptr = np.zeros(nloc_f + 1, dtype=np.int64)
            np.add.at(indptr, rows + 1, 1)
            indptr = np.cumsum(indptr)
            P = PETSc.Mat().createAIJ(
                size=((nloc_f, None), (nloc_c, None)),
                csr=(indptr.astype(PETSc.IntType), cols.astype(PETSc.IntType), vals),
                comm=comm)
            P.assemble()
            Ps.append(P)
        n_split = maps[-1]["nglobal"]
        # the per-level records a single-field build leaves (_build_body), none
        # of which a multi-field split has: no FAC patch, no fault-level rows
        self.level_patch_rows = [None] * nlev
        self.fac_gate = [None] * nlev
        self.patch_summary = None
        self.level_transfer_stats = [None] * nlev
        self.level_parent_rows = [None] * nlev
        self.split_fields = list(fields)
        self.split_size = n_split
        self.transfers = Ps
        return Ps
    def _fac_patch_killed(self, solver):
        """What a move of the solver's mesh has killed of its FAC patch: ``"all"``,
        ``"structural"``, or None for nothing.

        Louis's ruling on #1017 (2026-11-08): moving the mesh kills the patch, and the
        fault is then absent from the preconditioner until the patch is rebuilt, which
        is one step of the fault-move cycle: move the fault, re-refine the base from
        it, and register the hierarchy with the cut fault again (``set_custom_fmg``).
        The registered coarse levels of a faulted mesh do not move with it (only a
        refined hierarchy's own levels do, Mesh._move_coarse_levels_with_the_finest),
        so the patch
        test, which reads a fine row as background only where it lands on a
        coincident coarse node, would take every moved row as patch and the cover gate
        would decline it without saying why.

        A ``fac_zone`` patch survives a move (Louis, 2026-11-10: "this is mostly about
        efficiency and I am good with what works but I don't want to compromise
        accuracy"). Its blocks are the masked cells' rows, which a node move leaves in
        place: a mover changes coordinates, not the cells, their DOF numbering or the
        partition, and the patch is only a preconditioner, so a stale one could cost
        iterations but not change the solution. Measured on a Linux workstation: 2-3 velocity
        iterations at every one of 6 MMPDE moves at np 1, 2 and 4 with the patch kept,
        the same as a fresh registration with the zone recomputed, and 14-28 with it
        killed. What a move still kills on a zone-keyed level is what the coincidence
        test found there, the split fault's structural rows (``"structural"``). A
        change of the finest mesh's cells (a repartition, a topology change in place),
        read from a checksum of this rank's cell-node table, kills the whole patch,
        keyed or not.

        The kill is recorded in ``pc_fallbacks`` on every build until the hierarchy is
        registered again, and warned once. A move is read from the finest mesh's
        ``_move_version``, which every committed move bumps (``mesh.deform`` and every
        mover) and a trial move inside ``ephemeral_coords`` does not. Nor does a
        snapshot restore: it puts the coarse levels back with the fine mesh, and the
        patch built before the move applies again (measured on a Linux workstation: 3 iterations kept
        against 6 killed on the fault fixture, 2 against 15 on a zone patch, with the
        same solution). Collective: a mover's no-move test is rank-local, so a version
        could move on some ranks only, and the verdict is taken over all of them."""
        from underworld3.utilities.fault_mg import is_split_level
        finest = self.level_meshes[-1]
        at = getattr(solver, "_fac_patch_move_version", None)
        moved = int(at is not None
                    and at != getattr(finest, "_move_version", None))
        rebuilt = int(at is not None
                      and getattr(solver, "_fac_patch_topology", None)
                      != _topology_signature(finest))
        if solver.dm.comm.getSize() > 1:
            from mpi4py import MPI
            flags = solver.dm.comm.tompi4py().allreduce(moved | rebuilt << 1, op=MPI.BOR)
            moved, rebuilt = flags & 1, flags >> 1
        if moved or rebuilt:
            solver._fac_patch_move_version = None
            if self.fac_zone is not None and not rebuilt:
                kill = "structural" if is_split_level(finest) else None
            else:
                kill = "all"
            previous = getattr(solver, "_fac_patch_killed", False)
            if kill is not None and previous != kill and previous != "all":
                solver._fac_patch_killed = kill
                # attributed to the user's solve(), not to this frame
                from underworld3.cython.generic_solvers import _warn_from_caller
                if kill == "all":
                    _warn_from_caller(
                        f"custom_mg: the mesh of solver {solver.name!r} was deformed "
                        f"after its FAC patch was built, so the patch is gone and the "
                        f"fault is absent from the preconditioner. Rebuild it with the "
                        f"moved fault: re-refine the base from it and register the new "
                        f"levels (set_custom_fmg). Registering the old coarse levels "
                        f"again does not bring it back: they did not move with the "
                        f"mesh, and the patch is declined at the cover gate (#1017).",
                        UserWarning)
                else:
                    _warn_from_caller(
                        f"custom_mg: the mesh of solver {solver.name!r} was deformed "
                        f"after its FAC patch was built. The fac_zone blocks are kept; "
                        f"the split fault's structural rows outside the zone are gone "
                        f"from the patch. Register the new levels (set_custom_fmg) to "
                        f"rebuild them (#1017).", UserWarning)
        killed = getattr(solver, "_fac_patch_killed", False)
        if not killed:
            return None
        if killed == "all":
            installed = "whole-level smoothing; the fault is absent from the preconditioner"
        else:
            installed = ("the fac_zone blocks; the split fault's structural rows outside "
                         "the zone are absent from the finest level's patch")
        solver._record_pc_fallback(
            "custom_mg.fac_patch",
            requested="the FAC patch on the fault",
            installed=installed,
            reason="unavailable",
            detail="the mesh was deformed after the patch was built, and a deform kills "
                   "the patch (#1017); re-refine the base from the moved fault and "
                   "register the new levels to rebuild it")
        return killed

    def _fac_cover_max(self, l):
        """The FAC cover gate's threshold on level ``l`` (#918): 0.98 on a 2-D
        level that carries a split fault, 0.75 on any other. A 3-D split level
        keeps 0.75: the 0.98 evidence is 2-D, and in 3-D a 94 % patch taken was
        one LU at 4x the memory and 13x the time of whole-level SOR (test_1097's
        sheet)."""
        from underworld3.utilities.fault_mg import is_split_level
        mesh = self.level_meshes[l]
        return (_FAC_COVER_MAX_SPLIT if mesh.dim == 2 and is_split_level(mesh)
                else _FAC_COVER_MAX)

    @staticmethod
    def _assert_finest_matches_operator(solver, finest_map, parallel):
        """Guarantee the finest reduced map spans the assembled operator's rows.

        The finest transfer is Galerkin-multiplied against the solver's real
        operator (``PtAP``); if the row space disagrees the product is rectangular
        and PETSc aborts with a bare error 60. On a plain mesh the DM global section
        and the operator always agree; the guard matters for adapt() children whose
        DM section could be stale relative to the freshly assembled operator."""
        try:
            op_n = int(solver.snes.getJacobian()[0].getSize()[0])
        except Exception as err:
            from underworld3.utilities.agreed_build import reraise_agreed
            reraise_agreed(err)        # an agreed error is not swallowed (#874)
            # Sanctioned: no readable operator to check against — record the
            # skipped guard rather than silently waiving it (#484).
            solver._record_pc_fallback(
                "custom_mg.finest_operator_check",
                requested="finest reduced-map vs operator span check",
                installed="unchecked",
                reason="check_skipped",
                detail="could not read the assembled operator")
            return
        if op_n <= 0:
            return
        if parallel:
            red_n = int(solver.dm.comm.tompi4py().allreduce(
                int(finest_map.rend - finest_map.rstart)))
        else:
            red_n = int(len(finest_map))             # r2f length = reduced global size
        if red_n != op_n:               # allreduced: every rank raises
            raise CollectiveBuildError(
                f"custom_mg: finest reduced-map size {red_n} != assembled operator "
                f"size {op_n}. The DM global section disagrees with the operator "
                f"(an adapt-child section inconsistency); the finest transfer would "
                f"be rectangular and the Galerkin PtAP would abort (PETSc error 60). "
                f"Rebuild the solver so its DM section matches the operator before "
                f"installing custom-P.")

    def _record_patch_summary(self, patch_rows, comm):
        """Set :attr:`patch_summary` from the patch rows handed to the installer.

        Collective (see :func:`_fac_patch_summary`). Each install route calls
        it with the rows it installed, once the PC is configured (and set up,
        on the velocity-block routes), after the orphan restriction has
        dropped the rows of every coarse level it renumbered; ``build``
        clears the previous record. Each block is
        recorded as handed over, before PCASM adds its overlap layer at
        set-up. Reading :attr:`patch_summary` afterwards makes no collective
        call, so any rank can read it alone."""
        self.patch_summary = _fac_patch_summary(patch_rows, comm)
        return self.patch_summary

    def _record_installed_patch(self, solver, patch_rows):
        """Record the patch an install route handed over: its summary, and the
        geometry it was built on, which a move of the mesh kills (#1017).

        Collective. Every route that installs this hierarchy's transfers calls it,
        the standard one (:meth:`install`) and the two rotated ones in
        ``utilities.rotated_bc``, which configure the PC themselves; a route that
        left the version out declined a moved patch without saying so. Whether
        there is a patch is decided over all ranks: a rank may own no patch row."""
        summary = self._record_patch_summary(patch_rows, solver.dm.comm)
        local = int(bool(patch_rows) and any(rows is not None for rows in patch_rows))
        if solver.dm.comm.getSize() > 1:
            from mpi4py import MPI
            local = solver.dm.comm.tompi4py().allreduce(local, op=MPI.MAX)
        if local:
            solver._fac_patch_move_version = getattr(self.level_meshes[-1],
                                                     "_move_version", None)
            solver._fac_patch_topology = _topology_signature(self.level_meshes[-1])
        return summary

    def install(self, solver, verbose=False):
        if self.transfers is None:
            raise RuntimeError("call build() before install()")
        Ps = self.transfers
        patch_rows = getattr(self, "level_patch_rows", None)
        if self.drop_orphans:
            # a coarse level the restriction renumbered (it dropped unreached
            # columns) loses its recorded FAC patch rows; a level it left whole,
            # and the finest, keep theirs
            from underworld3.utilities.fault_mg import record_repairs, restrict_unreached
            repairs = []
            restricted = restrict_unreached(Ps, solver.dm.comm, repairs)
            record_repairs(solver, repairs, self)
            if patch_rows is not None:
                patch_rows = [
                    None if level < len(Ps)
                    and restricted[level].getSize()[1] != Ps[level].getSize()[1]
                    else rows
                    for level, rows in enumerate(patch_rows)]
            Ps = restricted
        _install_transfers(solver, Ps, verbose=verbose, patch_rows=patch_rows)
        self._record_installed_patch(solver, patch_rows)
        # Record what is live on this solver's PC, so a repeat solve can
        # skip the re-install (see _pcmg_still_installed): the level count and
        # the finest interpolation the PC now holds, kept as the Mat itself.
        nlev = len(self.transfers) + 1
        finest = None
        try:
            pc = _managed_pc(solver)
            if pc is not None and pc.getType() == "mg" and pc.getMGLevels() == nlev:
                finest = pc.getMGInterpolation(nlev - 1)
        except PETSc.Error:
            finest = None                    # an unreadable PC: the next solve re-installs
        solver._custom_mg_live = {"h": id(self), "nlev": nlev, "finest": finest}


class _DMLevelView:
    """A mesh-shaped view over one DM of a native ``refine()`` hierarchy.

    ``CustomMGHierarchy`` consumes *meshes*, but the requested-native source in
    :func:`build_transfers` (#478) has only the raw ``mesh.dm_hierarchy`` DMs.
    This adapter provides exactly what a coarse level is asked for: ``.dm``
    (used by ``_clone_dm_with_solver_discretisation`` — the hierarchy DMs carry
    the boundary labels ``refine()`` propagates, which is all copyDS needs)
    plus ``_get_coords_for_basis``, delegated UNBOUND to
    ``discretisation.Mesh`` so there is one implementation. That method reads
    only ``self.dm`` and the four scalars copied here (``dim``, ``cdim``,
    ``isSimplex``, ``qdegree`` — shared by every level of a uniform
    refinement), which is what makes the unbound call safe. No full ``Mesh``
    is built: a coarse MG level needs no variables, caches, or registries.
    """

    def __init__(self, dm, fine_mesh, built_vertices=None):
        # A CLONE, never the hierarchy DM itself: the base (gmsh-imported)
        # level may need its coordinate field repaired below, and the shared
        # hierarchy DMs also feed the native Stokes FMG route.
        self.dm = dm.clone()
        self.dim = fine_mesh.dim
        self.cdim = fine_mesh.cdim
        self.isSimplex = fine_mesh.isSimplex
        self.qdegree = fine_mesh.qdegree
        # The boundary enum, which every level of a refine() hierarchy shares:
        # the rotated and fault walls read their labels by it
        # (fault_mg.level_wall_rotation), and a P3 velocity on a refined mesh
        # reaches them through this view (#821).
        self.boundaries = fine_mesh.boundaries
        # A level under the finest moves with it
        # (Mesh._move_coarse_levels_with_the_finest), and ``built_vertices`` is
        # then where it was made: the view answers fault_mg.as_built_nodes as
        # the level's own wrap does. Without the record, the level has not
        # moved, and the view answers as an unmoved mesh.
        self._transfer_vertices = built_vertices
        self._moved_since_built = built_vertices is not None
        self._moves_with_the_finest = built_vertices is not None

        # The gmsh-imported BASE level carries section-only coordinates (its
        # coordinate field is a PetscContainer, no PetscFE). PETSc's
        # DMCreateInterpolation from such a source silently returned a ZERO
        # matrix (measured), and UW3's copy, which _get_coords_for_basis now
        # uses (#902), refuses a field that is not a PetscFE. refine() gives
        # the child levels an FE coordinate space; give the clone's base the
        # same: P1 Lagrange on the identical vertex layout.
        cdm = self.dm.getCoordinateDM()
        field = cdm.getField(0)
        fobj = field[0] if isinstance(field, tuple) else field
        if not isinstance(fobj, PETSc.FE):
            fe = PETSc.FE().createLagrange(self.dim, self.cdim, self.isSimplex,
                                           1, self.qdegree, comm=PETSc.COMM_SELF)
            cdm.setField(0, fe)
            cdm.createDS()

    def _get_coords_for_basis(self, degree, continuous, **kwargs):
        from underworld3.discretisation import Mesh
        return Mesh._get_coords_for_basis(self, degree, continuous, **kwargs)

    def _moved_off_transfer_geometry(self):
        from underworld3.discretisation import Mesh
        return Mesh._moved_off_transfer_geometry(self)

    def _coordinate_vector_of(self, *args, **kwargs):
        from underworld3.discretisation import Mesh
        return Mesh._coordinate_vector_of(self, *args, **kwargs)

    def _basis_coordinate_dm(self, degree, continuous):
        from underworld3.discretisation import Mesh
        return Mesh._basis_coordinate_dm(self, degree, continuous)

    def _cell_node_indices(self, degree, continuous):
        # Same unbound-delegation pattern as _get_coords_for_basis; the cache
        # dict a full Mesh initialises in _setup_ds is created on demand here.
        from underworld3.discretisation import Mesh
        if not hasattr(self, "_cell_node_array"):
            self._cell_node_array = {}
        return Mesh._cell_node_indices(self, degree, continuous)


# --------------------------------------------------------------------------- #
#  Entry points
# --------------------------------------------------------------------------- #
def _registered_coarse_solve(solver):
    """The coarse solve asked for with ``set_custom_fmg(..., coarse_solve=)``:
    ``"gamg"``, or ``None`` for the automatic choice."""
    reg = getattr(solver, "_custom_mg", None)
    return reg.get("coarse_solve") if isinstance(reg, dict) else None


def _velocity_rigid_body_modes(solver):
    """Copies of the velocity parts of the Cartesian rigid-body modes, in the
    velocity block's numbering: the near-null space for a GAMG coarse solve on
    the standard Stokes route. Collective."""
    from underworld3.utilities import rotated_bc
    vis = solver._subdict["velocity"][0]
    out = []
    for g in rotated_bc._rigid_body_modes(solver):
        sub = g.getSubVector(vis)
        out.append(sub.copy())
        g.restoreSubVector(vis, sub)
        solver.dm.restoreGlobalVec(g)
    return out


def set_custom_fmg(solver, coarse_meshes, *, builder="barycentric",
                   field_id=None, cross_partition="auto", fac_zone=None,
                   fac_block_rows=2000, coarse_solve=None,
                   verbose=False):
    """Generalized custom-P FMG with BC-per-level reduction (the correct path).

    Registers a :class:`CustomMGHierarchy` on the solver so that the next
    ``solve()`` builds and installs it (build-time injection). The hierarchy is
    ``[*coarse_meshes, solver.mesh]``; each coarse level's BC-constrained reduced
    map is derived directly from its DM by copying the solver's fields + DS
    (``_coarse_reduced_map``), so ``coarse_meshes`` need only carry the same
    boundary labels as the solver's mesh. For a saddle-point (Stokes) solver pass
    ``field_id=0`` to target the velocity sub-block.

    ``cross_partition`` selects the parallel (np>1) transfer strategy (see
    :class:`CustomMGHierarchy`); the default ``"auto"`` handles both nested and
    non-nested coarse tails.

    ``fac_block_rows`` caps the rows of each band block (before its overlap
    layer); a longer band is cut into more blocks along its strike, so the
    exact sub-solve stays bounded. ``fac_zone`` keys the finest level's strong patch smoother on the fault
    zone (#629): a boolean mask over the solver mesh's cells — e.g.
    ``mesh.cells_labelled("Band")`` for a placed ribbon, or
    ``mesh.cells_supporting("Fault")`` for a split surface's support — or a
    list of masks for per-segment ASM blocks. On a split finest level the
    structural rows are added as one more block, unless its gate declines
    them; without a split the masks alone key the patch (#921). The patch is
    solved strongly once per smoother application (basic ASM, shifted
    factorization). In parallel pass a mask on every rank, all-False where a
    rank holds no zone cell, or None on every rank.

    ``coarse_solve="gamg"`` makes the coarse level a GAMG solve
    (:class:`GamgCoarseSolve`) instead of the gathered direct solve. Use it
    only when the coarsest mesh that can be built is too large for every rank
    to factor: where both fit it costs 1.7-4x a gathered LU's coarse work
    (measured at np 4 on 600-cell bottom levels), at the same answer. ``None``
    (the default) keeps the gathered LU.

    ``verbose`` prints the installed transfer sizes and the FAC cover gate's
    verdict per level (``hierarchy.fac_gate``, #918)."""
    if coarse_solve not in (None, "gamg"):
        raise ValueError(f"coarse_solve must be None or 'gamg' (got {coarse_solve!r})")
    solver._custom_mg = {
        "mode": "hierarchy",
        "hierarchy": CustomMGHierarchy(list(coarse_meshes) + [solver.mesh],
                                       builder=builder, field_id=field_id,
                                       cross_partition=cross_partition,
                                       fac_zone=fac_zone,
                                       fac_block_rows=fac_block_rows),
        "verbose": verbose,
        "coarse_solve": coarse_solve,
    }
    # a new registration rebuilds a patch a deform killed (#1017)
    solver._fac_patch_killed = False
    solver._fac_patch_move_version = None
    solver._fac_patch_topology = None
    solver.is_setup = False


def build_transfers(solver, field_id=None, prefer_mesh_levels=False):
    """The custom-P prolongations this solver should drive, built and ready to
    install — from a solver-set hierarchy (``set_custom_fmg``), a **mesh-owned**
    one (a ``mesh.adapt`` refinement child), or a **requested-native** one
    (explicit ``preconditioner="fmg"`` on a single-field solver, #478).

    This is the shared resolution rule for every route that can drive custom-P
    multigrid: the standard solve path via :func:`auto_inject_custom_mg`, and the
    rotated free-slip path, which builds its own IS-based fieldsplit inside
    ``utilities.rotated_bc`` and so never reaches the standard injection hook
    (#467). Both must answer "which hierarchy does this solver get?" the same way.

    Resolution order: **solver-set > mesh-owned > requested-native.** The first
    is a DEMAND (build errors raise — the user registered it explicitly); the
    other two are PREFERENCES, built through the same opportunistic arm
    (barycentric, RBF retry, degrade to the solver's default preconditioner —
    every step recorded in ``solver.pc_fallbacks``). In parallel only a builder
    failure every rank raises together (:class:`CollectiveBuildError`) is
    retried or degraded; any other failure is raised where it happens (#886).

    A refinement child carries ``mesh._custom_mg_coarse_meshes`` (the static
    coarse tail), so a :class:`CustomMGHierarchy` ``[*coarse, solver.mesh]``
    targeting ``field_id`` (0 for the Stokes velocity block, None for
    scalar/vector) is built lazily on first solve — every solver on an adapted
    mesh drives geometric MG with no per-solver call. The requested-native
    source instead wraps the mesh's own ``dm_hierarchy`` tail in
    :class:`_DMLevelView` adapters — the same coarse levels native FMG would
    use, driven through injection-free custom-P transfers.

    Parameters
    ----------
    solver : SolverBaseClass
        Built solver (``_build`` has run) whose hierarchy is wanted.
    field_id : int or None
        Field index for multi-field solvers (0 = Stokes velocity), None = single
        field.
    prefer_mesh_levels : bool
        Take the mesh's own ``dm_hierarchy`` tail (the requested-native source)
        when neither of the first two sources applies, without the solver having
        asked for it. The rotated free-slip route passes it for a Stokes velocity
        block it has judged eligible (``rotated_bc._rotated_mesh_levels_wanted``).
        This automatic choice is a preference that degrades straight to the
        default preconditioner: no RBF retry, whose wider stencils are a poorer
        transfer than GAMG is a preconditioner.

    Returns
    -------
    (CustomMGHierarchy, list of Mat) or (None, None)
        ``(None, None)`` means "no hierarchy here" — either none is registered or
        an OPPORTUNISTIC mesh-owned build failed and the caller should keep its
        default preconditioner. A build failure on a solver-set hierarchy raises
        instead: the user asked for it explicitly.
    """
    automatic = False                       # set by the prefer_mesh_levels arm
    cfg = getattr(solver, "_custom_mg", None)
    if cfg is not None:
        if not (isinstance(cfg, dict) and cfg.get("mode") == "hierarchy"):
            raise NotImplementedError(
                "the legacy set_custom_mg registration has no hierarchy to "
                "resolve; use set_custom_fmg().")
        h = cfg["hierarchy"]
        return h, h.build(solver)           # explicit request: errors surface

    # Mesh-owned hierarchy (adapt() child): OPPORTUNISTIC auto-pickup. It must never
    # crash a solve, so build the transfers (which validate the finest reduced
    # map against the assembled operator — see CustomMGHierarchy.build) inside a
    # try/except and fall back to the solver's default preconditioner on any failure.
    # The finest map is derived from the DM section AFTER snes.setUp() finalizes it,
    # so it is faithful to the operator on adapt children too — including scalar
    # semi-Lagrangian advection-diffusion (which earlier had to be skipped).
    coarse = getattr(solver.mesh, "_custom_mg_coarse_meshes", None)
    if coarse is not None:
        # An EXPLICIT preconditioner choice beats the opportunistic pickup. Before
        # this guard, `solver.preconditioner = "gamg"` on an adapt child was
        # silently clobbered back to the custom-P PCMG at solve time (measured:
        # both arms of test_0842's fmg-vs-gamg comparison ran pc_type=mg), so a
        # user could not opt out and any FMG-vs-GAMG comparison was vacuous.
        # `_pc_user_override` is the same statement in the other spelling: the
        # solver's option manager has latched "the user owns this block's pc_type"
        # (they wrote a pc_type of their own into petsc_options), and an
        # opportunistic pickup must stand down for exactly the same reason.
        # "auto" (the default) still picks up the mesh-owned hierarchy.
        # NOTE the arity: this function returns a 2-tuple, never bare None — a bare
        # `return` here is what turned the gate into a TypeError at the call site
        # when this hunk migrated from auto_inject_custom_mg (which returns nothing)
        # during the #488 x #471 merge.
        # A solver with no managed option block (`_pc_option_prefix is None`)
        # owns its PC outright, so the pickup would install a PCMG hierarchy
        # on a PC of another type (measured: SEGV in _configure_pcmg with an
        # additive-Schwarz PC on an adapt child).
        if (getattr(solver, "_preconditioner", "auto") == "gamg"
                or getattr(solver, "_pc_user_override", False)
                or getattr(solver, "_pc_option_prefix", "") is None):
            return None, None
        level_tail = list(coarse)
        builder = getattr(solver.mesh, "_custom_mg_builder", "barycentric")
    elif (getattr(solver, "_pc_single_field_geo_requested", False)
          or (prefer_mesh_levels
              and len(getattr(solver.mesh, "dm_hierarchy", None) or ()) > 1)):
        # The automatic rotated pickup takes the same levels as the request; the
        # caller has already decided, on settings every rank holds, that it may.
        automatic = not getattr(solver, "_pc_single_field_geo_requested", False)
        # Requested-native source (#478): an explicit `preconditioner="fmg"`
        # on a single-field solver. The gate in _apply_preconditioner_options
        # set the flag only when the mesh reported a hierarchy, but re-check
        # here — a remesh between build and solve can collapse it, and this
        # arm must degrade readably, never crash a solve.
        hierarchy_dms = list(getattr(solver.mesh, "dm_hierarchy", []) or [])
        if len(hierarchy_dms) < 2:
            solver._record_pc_fallback(
                "custom_mg.requested_native",
                requested="custom-P geometric MG over mesh.dm_hierarchy",
                installed="default preconditioner",
                reason="unavailable",
                detail="the refinement hierarchy is gone (collapsed by a "
                       "remesh between build and solve)")
            return None, None
        solver.mesh._move_coarse_levels_with_the_finest()
        built = getattr(solver.mesh, "_coarse_built_vertices", None)
        level_tail = [_DMLevelView(dm, solver.mesh,
                                   built_vertices=None if built is None else built[k])
                      for k, dm in enumerate(hierarchy_dms[:-1])]
        # Stamp the refine-family slots so consecutive pairs (including the
        # finest pair, whose fine level is the solver's own mesh) take the
        # exact nested transfer. Reuse the mesh's token if _coarse_level_meshes
        # already stamped one — the level indices coincide by construction.
        _slot = getattr(solver.mesh, "_refine_slot", None)
        _token = _slot[0] if _slot is not None else object()
        for _k, _v in enumerate(level_tail):
            _v._refine_slot = (_token, _k)
        if _slot is None:
            solver.mesh._refine_slot = (_token, len(hierarchy_dms) - 1)
        builder = "barycentric"
    else:
        return None, None                   # nothing to inject
    # Retry with the RBF builder before abandoning geometric MG. The
    # barycentric builder has LOCAL support: it re-triangulates the coarse
    # DOF cloud and locates each fine DOF in one simplex, so a coarse DOF
    # is only reached if some fine DOF lands in a simplex touching it. Move
    # the fine coordinates — which is exactly what mesh.relax() does — and a
    # coarse DOF can lose every fine image, giving a zero column and a
    # singular Galerkin coarse operator. The RBF builder has GLOBAL support
    # (every coarse DOF is reached through the RBF solve), so it does not
    # have that failure mode: measured on a relaxed 3D adapt child,
    # barycentric fell back to GAMG at 23 its while RBF kept pc=mg at 2.
    # Falling back to GAMG loses the hierarchy entirely, so try the cheaper
    # degradation first. See #424.
    # In parallel the retry and the degrade are collective decisions, so they
    # are taken only on a verdict every rank holds (CollectiveBuildError: a
    # builder failure, a check on allreduced sizes). Any other exception is
    # one rank's: the others are inside the build's collectives, and a rank
    # that caught it and retried would meet them in different ones (#886).
    # It is raised.
    _retryable = CollectiveBuildError if solver.dm.comm.getSize() > 1 else Exception
    _attempts = [builder] + (["rbf"] if builder != "rbf" and not automatic else [])
    h = Ps = None
    for _i, _b in enumerate(_attempts):
        h = CustomMGHierarchy(
            level_tail + [solver.mesh], builder=_b, field_id=field_id,
            # a MESH-OWNED FAC zone (set by the placement that built the
            # mesh — the fault band): the finest level's strong patch
            # smoother keys on it with no per-solver set_custom_fmg call
            fac_zone=getattr(solver.mesh, "_custom_mg_fac_zone", None))
        try:
            Ps = h.build(solver)
            break
        except _retryable as exc:   # sanctioned: retried or degraded, and recorded
            import warnings
            # another builder can only rescue a failure of the builder: an
            # agreed check elsewhere (the provenance transfer, the operator
            # sizes) would fail again after a full rebuild
            retry = (exc.builder_failure if isinstance(exc, CollectiveBuildError)
                     else True)
            if retry and _i + 1 < len(_attempts):
                solver._record_pc_fallback(
                    "custom_mg.transfer_builder",
                    requested=_b,
                    installed=f"{_attempts[_i + 1]} (local kd-tree RBF)",
                    reason="build_failed",
                    detail=f"{exc}; the local RBF stencils are wider than the "
                           f"barycentric ones, so the Galerkin coarse "
                           f"operators fatten (#429)")
                warnings.warn(
                    f"custom_mg: {_b} transfer build failed ({exc}); "
                    f"retrying with the '{_attempts[_i + 1]}' builder — the "
                    f"sparse, linear-exact local kd-tree RBF (#429), whose "
                    f"kNN stencils reach coarse DOFs the barycentric simplex "
                    f"does not. Its wider stencils fatten the Galerkin coarse "
                    f"operators; if this fires routinely, fix the level "
                    f"geometry rather than live with the fallback.")
                continue
            solver._record_pc_fallback(
                "custom_mg.build",
                requested=f"custom-P geometric MG ({' -> '.join(_attempts[:_i + 1])})",
                installed="default preconditioner",
                reason="build_failed",
                detail=str(exc))
            if automatic:
                # The verdict is agreed (CollectiveBuildError in parallel), so
                # every rank records it; rank 0 says it once per solver and mesh
                # position, and the build is not tried again until the mesh
                # moves. A moved mesh that still fails is told again: a
                # fallback is never silent.
                position = getattr(solver.mesh, "_move_version", None)
                solver._auto_mesh_levels_failed_at = position
                if getattr(solver, "_auto_mesh_levels_failure_told",
                           "never") != position:
                    from underworld3 import mpi
                    mpi.pprint(
                        f"[custom_mg] NOTICE: the mesh's refinement levels could "
                        f"not be used for geometric multigrid ({exc}); the "
                        f"velocity block uses GAMG. Register levels with "
                        f"custom_mg.set_custom_fmg to insist, or set "
                        f"preconditioner='gamg' to choose GAMG.")
                    solver._auto_mesh_levels_failure_told = position
                return None, None
            warnings.warn(
                f"custom_mg: opportunistic custom-P FMG build failed ({exc}); "
                "using the solver's default preconditioner.")
            return None, None

    # the rotated route keeps an automatic pickup as a resolution product, not a
    # registration: a later explicit choice or a move of the mesh drops it
    h._automatic_source = automatic
    return h, Ps


def auto_inject_custom_mg(solver, field_id=None):
    """Solve-hook entry on the STANDARD path: resolve this solver's custom-P
    hierarchy (:func:`build_transfers`) and install it on the managed PC.

    The rotated free-slip path does not come through here — it builds its own
    IS-based fieldsplit and calls :func:`build_transfers` directly.
    """
    # Solver-set hierarchy (set_custom_fmg, or the deprecated set_custom_mg):
    # the user asked for it explicitly — build + install directly and let any
    # error surface. inject_custom_mg is the one place that still understands the
    # legacy registration.
    if solver._custom_mg is not None:
        inject_custom_mg(solver)
        return

    # build_transfers' contract is a 2-tuple, but a "no hierarchy" answer has
    # been written as a bare `return` before (the #488 x #471 merge shipped
    # exactly that inside the explicit-gamg gate): a None here must mean
    # "nothing to inject", never a TypeError mid-solve.
    resolved = build_transfers(solver, field_id=field_id)
    h, Ps = resolved if resolved is not None else (None, None)
    if h is None or Ps is None:
        return

    # Dimensional guard (checkable for the monolithic operator, field_id is None):
    # the finest transfer must chain to the operator PCMG will Galerkin against.
    if field_id is None and len(Ps):
        try:
            solver.snes.setUp()
            op_n = int(solver.snes.getJacobian()[0].getSize()[0])
            pr, pc = (int(v) for v in Ps[-1].getSize())
            # Only a genuine size mismatch disqualifies the transfer. A
            # SQUARE finest transfer (pc == pr) is legitimate and common on
            # boundary-focused refinement: a generation whose new vertices
            # all land on a Dirichlet boundary adds only CONSTRAINED dofs,
            # so the free-dof counts of the last two levels coincide — the
            # level is redundant but correct, and rejecting it silently
            # downgraded every curved-domain boundary-layer adapt to the
            # default preconditioner (round-3b annulus finding, 2026-07).
            if op_n > 0 and pr != op_n:
                import warnings
                solver._record_pc_fallback(
                    "custom_mg.dimensional_guard",
                    requested="custom-P geometric MG hierarchy",
                    installed="default preconditioner",
                    reason="unavailable",
                    detail=f"finest transfer {pr}x{pc} is incompatible with the "
                           f"operator (size {op_n}); set_custom_fmg() an explicit "
                           f"hierarchy to override")
                warnings.warn(
                    "custom_mg: mesh-owned adapt-mesh FMG transfer is incompatible "
                    f"with this solver's operator (transfer {pr}x{pc}, operator {op_n}); "
                    "skipping the auto-pickup (using the default preconditioner). "
                    "set_custom_fmg() an explicit hierarchy to override.")
                return
        except Exception as err:
            from underworld3.utilities.agreed_build import reraise_agreed
            reraise_agreed(err)        # an agreed error is not swallowed (#874)
            # Sanctioned: an unreadable operator must not block working cases —
            # but the skipped guard is on the record.
            solver._record_pc_fallback(
                "custom_mg.dimensional_guard",
                requested="finest-transfer vs operator size check",
                installed="unchecked (hierarchy installed anyway)",
                reason="check_skipped",
                detail="could not read the assembled operator to check the "
                       "finest transfer against it")

    h.install(solver, verbose=False)
    # auto_cached marks this as a RESOLUTION product (auto/fmg install), not a
    # user registration: the preconditioner setter drops it so a later explicit
    # choice re-resolves instead of re-injecting this hierarchy unconditionally.
    solver._custom_mg = {"mode": "hierarchy", "hierarchy": h, "verbose": False,
                         "auto_cached": True}


def _managed_pc(solver):
    """The PC block the custom hierarchy is installed on: the solver's own PC for a
    scalar or single-field solve, the velocity split's for the saddle point. None
    where it cannot be reached (an un-set-up fieldsplit, an unknown prefix)."""
    pfx = solver._pc_option_prefix or ""
    if pfx == "":
        return solver.snes.getKSP().getPC()
    if pfx == "fieldsplit_velocity_":
        # quietly: an un-set-up split has no blocks, and asking prints a
        # PETSc banner even when caught (#827)
        blocks = _fieldsplit_sub_ksps(solver.snes.getKSP().getPC())
        return blocks[0].getPC() if blocks else None
    return None


def _pcmg_still_installed(solver, h):
    """Is THIS hierarchy still live on the solver's managed PC block?

    The marker written by :meth:`CustomMGHierarchy.install` says an install
    happened; it cannot say the PC still carries it — a rebuilt SNES, an
    explicit ``preconditioner=`` change, or anything that reset the PC leaves
    the marker stale. So the marker is only the cheap first test, and the
    verdict comes from the LIVE object: the managed block must exist, be a
    PCMG with the hierarchy's level count, and carry at its finest level the very
    interpolation the install set. The level count alone passes a PC reset in
    place (``pc.reset()``), which keeps the levels and drops the transfers: the
    hierarchy was not installed again and the solve stopped with PETSc error 63.
    The marker holds the installed Mat itself, so a rebuilt PC cannot pass by
    reusing its address; a PCMG rebuilt by hand from those same Mats would pass,
    and nothing in the library builds one. (After ``mesh.deform`` the check
    already answered False; the re-solve's error 73 was the FAC keys left in the
    database, which :func:`_configure_pcmg` now drops, #1015.) Any doubt
    (unreachable PC, un-set-up fieldsplit) answers False — the cost of a wrong
    False is one redundant install, the cost of a wrong True is a solve on a stale
    PC.
    """
    mark = getattr(solver, "_custom_mg_live", None)
    if not mark or mark.get("h") != id(h):
        return False
    try:
        pc = _managed_pc(solver)
        if pc is None or pc.getType() != "mg" or pc.getMGLevels() != mark.get("nlev"):
            return False
        installed = mark.get("finest")
        if installed is None:
            return False
        return pc.getMGInterpolation(mark["nlev"] - 1).handle == installed.handle
    except PETSc.Error:
        return False


def inject_custom_mg(solver):
    """Build + install the custom-P FMG. Called from ``solve()`` (after ``_build``,
    before the SNES solve) when ``solver._custom_mg`` is set. Dispatches:
    - ``mode == "hierarchy"`` -> BC-per-level reduced path (correct, general);
    - legacy dict ``{coarse_meshes, kind}`` -> finest-only reduction (kept for
      back-compat; valid only when coarse levels are non-nested / unconstrained)."""
    cfg = solver._custom_mg

    if isinstance(cfg, dict) and cfg.get("mode") == "hierarchy":
        h = cfg["hierarchy"]
        if _pcmg_still_installed(solver, h):
            # The hierarchy is already live on this solver's PC. PETSc
            # re-Galerkins the coarse operators when the fine operator's
            # values change at the next PCSetUp, so a repeat solve needs
            # NO re-install — and the install is expensive: measured
            # (#622) at 55 s of a 61 s warm Stokes solve on an 85k-cell
            # cut child, 49.5 s of it a DUPLICATE Jacobian assembly done
            # only to make the fieldsplit reachable, 5.8 s rebuilding
            # transfers that depend only on the meshes.
            return
        h.build(solver)              # parallel-capable (nested co-partitioned)
        h.install(solver, verbose=cfg.get("verbose", False))
        return

    # ---- legacy finest-only path (back-compat, serial only) -----------------
    # TODO(deprecate): remove together with SolverBaseClass.set_custom_mg and
    # test_1015's legacy cases. The one behavioural difference from the
    # hierarchy path: NO BC-per-level reduction — transfers are built on the
    # full node cloud, which is only valid when the coarse levels are
    # non-nested / unconstrained (a nested coarse boundary DOF coinciding with
    # a BC-removed fine DOF would give a zero column -> singular coarse op).
    _require_serial("legacy custom_mg (set_custom_mg)")
    coarse_meshes = cfg["coarse_meshes"]
    builder = _BUILDERS[cfg["kind"]]
    var = solver.Unknowns.u
    degree = var.degree
    continuous = getattr(var, "continuous", True)
    if solver._pc_option_prefix not in ("", None):
        raise NotImplementedError("legacy custom_mg path is scalar/single-field only")
    fine = _reduce_to_global(solver.dm,
                             solver.mesh._get_coords_for_basis(degree, continuous))
    levels = [m._get_coords_for_basis(degree, continuous) for m in coarse_meshes]
    levels.append(fine)
    Ps = [_to_petsc_aij(builder(levels[l - 1], levels[l])) for l in range(1, len(levels))]
    _install_transfers(solver, Ps, verbose=cfg.get("verbose", False))


def _colocate_level(coarse_mesh, fine_mesh):
    """Redistribute one coarse level so each coarse cell lives on the rank
    that holds the fine cells over it (nearest owned fine centroid, by a
    global minimum). A placed fine mesh is gathered onto its surgery rank
    while the tail stays load-balanced; the transfer then pairs a fine
    node with a coarse cell on another rank and coarse DOFs lose every
    fine image (measured: 488 of 5614 on the S-fault rig at np=2, and the
    repaired transfer does not precondition). Co-resident levels are the
    same construction ptest_0004 uses for a reloaded hierarchy. Returns a
    new Mesh, or ``coarse_mesh`` itself when nothing moves."""
    import underworld3 as uw
    from scipy.spatial import cKDTree

    dm = coarse_mesh.dm
    comm = dm.getComm().tompi4py()
    if comm.size == 1:
        return coarse_mesh
    cS, cE = dm.getHeightStratum(0)
    # Shaped from the coordinate dimension, not from the cells found: a coarse
    # level is small, and on a large run most ranks own none of it.
    cdim = dm.getCoordinateDim()
    cen_c = np.array([dm.computeCellGeometryFVM(c)[1] for c in range(cS, cE)],
                     dtype=float).reshape(-1, cdim)
    fdm = fine_mesh.dm
    fS, fE = fdm.getHeightStratum(0)
    # OWNED fine cells only: a ghost cell belongs to another rank
    fsf = fdm.getPointSF()
    try:
        _n, ileaf, _r = fsf.getGraph()
        ghost = set(int(q) for q in ileaf)
    except (ValueError, TypeError):
        ghost = set()
    owned_f = [c for c in range(fS, fE) if c not in ghost]
    cen_f = np.array([fdm.computeCellGeometryFVM(c)[1] for c in owned_f],
                     dtype=float).reshape(-1, cdim)
    # every rank offers its nearest owned fine cell to EVERY coarse centroid
    # in the mesh (all-gathered: the coarse levels are small)
    cen_all = np.vstack(comm.allgather(cen_c))
    if cen_f.shape[0]:
        d_local = cKDTree(cen_f).query(cen_all)[0]
    else:
        d_local = np.full(len(cen_all), np.inf)
    d_all = np.vstack(comm.allgather(d_local))
    owner_all = np.argmin(d_all, axis=0).astype(np.int32)
    off = np.cumsum([0] + comm.allgather(len(cen_c)))
    assign = owner_all[off[comm.rank]:off[comm.rank + 1]]
    if not comm.allreduce(int((assign != comm.rank).sum())):
        return coarse_mesh
    work = dm.clone()
    part = work.getPartitioner()
    part.setType(PETSc.Partitioner.Type.SHELL)
    order = np.argsort(assign, kind="stable").astype(np.int32)
    sizes = np.bincount(assign, minlength=comm.size).astype(np.int32)
    part.setShellPartition(comm.size, sizes=sizes, points=order)
    work.distribute()
    moved = uw.discretisation.Mesh(
        work, simplex=coarse_mesh.dm.isSimplex(), qdegree=coarse_mesh.qdegree,
        coordinate_system_type=coarse_mesh.CoordinateSystem.coordinate_type,
        boundaries=coarse_mesh.boundaries, verbose=False)
    moved._mg_static = getattr(coarse_mesh, "_mg_static", False)
    return moved


def adopt_hierarchy(mesh, base_mesh, fac_zone=None, builder=None):
    """Make ``mesh`` OWN the multigrid hierarchy of ``base_mesh`` — the
    static coarse tail every solver built on ``mesh`` then drives
    automatically (standard and rotated paths alike, through
    :func:`build_transfers`'s mesh-owned route), with ``fac_zone`` as the
    finest level's FAC patch key. For a mesh produced by SURGERY on a
    refined base (a placed fault band, a network of ribbons): the coarse
    levels do not need the fault — the finest level inherits the tail
    (#620/#629). Without this, a fresh Mesh from a surgery DM owns no
    hierarchy and every solver on it silently falls back to GAMG (whose
    Chebyshev smoother is the configuration a nonlinear solve should not
    be handed by default). A later ``mesh.add_fault`` child inherits the
    tail itself; the FAC zone is NOT inherited by the cut child (a split
    fault needs no patch — the keying ruling).
    """
    # a base that is itself an adapt()/cut child owns its tail: extend it
    # with the base (the child's finest level) — the same rule
    # Mesh._adopt_cut_child applies; a plain refined base contributes its
    # static level wraps (coarsest .. base-finest)
    own = getattr(base_mesh, "_custom_mg_coarse_meshes", None)
    tail = (list(own) + [base_mesh] if own is not None
            else list(base_mesh._coarse_level_meshes()))
    # A base the add-on partition produced (addon_partition.partition_addon,
    # called by the placement routes before they place) is aligned with its
    # tail already: the placement moved nothing, the pair it separated is
    # read from the recorded provenance, and nothing is co-located.
    # Otherwise the placed mesh was gathered onto its surgery rank while the
    # tail is load-balanced: co-locate every level with the finest so the
    # transfers pair rank-locally (the coarse levels are small; the fine
    # mesh and its FAC patch never move).
    if (mesh.dm.getComm().getSize() > 1
            and getattr(base_mesh, "_addon_partition", None) is None):
        tail = [_colocate_level(level, mesh) for level in tail]
    mesh._custom_mg_coarse_meshes = tail
    mesh._custom_mg_builder = (builder if builder is not None
                               else getattr(base_mesh, "_custom_mg_builder",
                                            "barycentric"))
    mesh._custom_mg_fac_zone = (None if fac_zone is None
                                else np.asarray(fac_zone, dtype=bool))
    return mesh
