# cython: language_level=3
"""
Cython wrapper for PETSc DMField — FE-exact field/gradient/Hessian evaluation.

Uses Cython extern declarations (via ``petsc_extras.pxi``) — no ctypes,
no hardcoded ``.dylib`` paths. Portable across macOS, Linux, and CI.

Parallel contract
-----------------
``DMFieldEvaluate`` internally calls ``DMLocatePoints``, which is
**COLLECTIVE on the mesh DM's communicator**.  All ranks must call,
even with zero local points.  Results are rank-local; each rank
evaluates its own coordinate set and receives its own output arrays.

Unlocated points
----------------
Unlocatable points may raise ``PETSc error 62`` or return ``NaN``,
depending on batching, partition ownership, and the internal
``DMLocatePoints`` path.  Points that fail the cell-interior test
(error path: ``dmfieldds.c:261``) propagate as a loud error; points
absent from the point-location SF graph return ``NaN``.

Outputs are initialised to ``NaN``, so slots that DMFieldEvaluate
leaves unwritten (the NaN path above) are detectable with ``np.isnan()``.
"""

import numpy as np
cimport numpy as np

from petsc4py import PETSc as PyPETSc
from petsc4py.PETSc cimport DM, PetscDM
from petsc4py.PETSc cimport Vec, PetscVec

include "../cython/petsc_extras.pxi"

from petsc4py.PETSc cimport Quad

# Cell-wise evaluation at a reference rule: declared here, used only here.
cdef extern from "petscdmfield.h" nogil:
    PetscErrorCode DMFieldEvaluateFE(_p_DMField *dmf, PetscIS cellIS, PetscQuadrature points,
                                     PetscInt dt, void *B, void *D, void *H)

cdef extern from "petsc.h" nogil:
    PetscErrorCode DMPlexGetHeightStratum(PetscDM, PetscInt, PetscInt *, PetscInt *)
    PetscErrorCode DMPlexComputeCellGeometryFEM(PetscDM, PetscInt, PetscQuadrature, PetscReal *,
                                                PetscReal *, PetscReal *, PetscReal *)
    PetscErrorCode PetscQuadratureGetData(PetscQuadrature, PetscInt *, PetscInt *, PetscInt *,
                                          const PetscReal **, const PetscReal **)


cdef class DMFieldEvaluator:
    """Thin wrapper for a PETSc DMField — create, evaluate, destroy.

    No persistent state beyond a single ``evaluate()`` call.  Create a
    fresh instance per evaluation; the overhead (~0.5 us) is negligible
    compared to the evaluate cost (~50-200 us).
    """

    cdef _p_DMField* _dmf

    def __cinit__(self):
        self._dmf = NULL

    def create(self, mesh, source_var):
        """Create DMField from a MeshVariable via ``DMFieldCreateDS``.

        ``mesh.update_lvec()`` must be called (collectively) before this.
        """
        cdef _p_DMField* dmf = NULL
        cdef PetscDM c_dm = (<DM>mesh.dm).dm
        cdef PetscVec c_lvec = (<Vec>mesh.lvec).vec
        cdef PetscErrorCode ierr

        ierr = DMFieldCreateDS(c_dm, source_var.field_id, c_lvec, &dmf)
        CHKERRQ(ierr)
        self._dmf = dmf

    def evaluate(self, coords_array, mesh, source_var,
                 gradient=True, hessian=False):
        """Evaluate at *coords_array*, return ``(B, D, H)``.

        Parameters
        ----------
        coords_array : ndarray (n_points, dim)
            Non-dimensional [0-1] coordinates.
        mesh : Mesh
            The mesh (needed for DM/lvec access).
        source_var : MeshVariable
            The source variable (metadata only — used for nc/dim).
        gradient : bool
            Return first derivatives D (default True).
        hessian : bool
            Return second derivatives H (default False).

        Returns
        -------
        B : ndarray (n_points, nc) or None
            Field values.  Unlocated points are ``NaN``.
        D : ndarray (n_points, nc, dim) or None
            First derivatives.  ``D[k, j, i]`` = partial(component *j*) /
            partial x_i.  ``None`` when ``gradient=False``.
        H : ndarray (n_points, nc, dim, dim) or None
            Second derivatives.  ``H[k, j, i, l]`` = partial^2(component *j*) /
            partial x_i partial x_l.  ``None`` when ``hessian=False``.
        """
        cdef int n_points = coords_array.shape[0]
        cdef int dim = mesh.dim
        cdef int nc = source_var.num_components

        # DMLocatePoints is collective on the mesh DM — all ranks must
        # participate, even those with zero local points.
        mesh.dm.localizeCoordinates()

        # Build points Vec on COMM_SELF — each rank owns its own local
        # coordinates.  DMFieldEvaluate (which calls DMLocatePoints
        # internally) is collective on the DM; the Vec data is rank-local.
        pts_np = np.ascontiguousarray(coords_array.ravel(), dtype=np.float64)
        pts_py = PyPETSc.Vec().createWithArray(pts_np, comm=PyPETSc.COMM_SELF)
        pts_py.setBlockSize(dim)
        cdef PetscVec c_pts = (<Vec>pts_py).vec

        # Allocate outputs — initialised to NaN.
        # If PETSc's evaluator skips unlocated slots (the standard
        # behaviour of DMFieldEvaluate_DS), the NaN survives and
        # callers can detect unlocated points with np.isnan().
        B_arr = (np.full(n_points * nc, np.nan, dtype=np.float64)
                 if nc > 0 else None)
        D_arr = (np.full(n_points * nc * dim, np.nan, dtype=np.float64)
                 if gradient and nc > 0 else None)
        H_arr = (np.full(n_points * nc * dim * dim, np.nan, dtype=np.float64)
                 if hessian and nc > 0 else None)

        cdef PetscScalar* B_cptr = \
            <PetscScalar*>np.PyArray_DATA(B_arr) if B_arr is not None and B_arr.size > 0 else NULL
        cdef PetscScalar* D_cptr = \
            <PetscScalar*>np.PyArray_DATA(D_arr) if D_arr is not None and D_arr.size > 0 else NULL
        cdef PetscScalar* H_cptr = \
            <PetscScalar*>np.PyArray_DATA(H_arr) if H_arr is not None and H_arr.size > 0 else NULL

        cdef PetscErrorCode ierr
        ierr = DMFieldEvaluate(
            self._dmf, c_pts, PETSC_REAL, B_cptr, D_cptr, H_cptr,
        )
        pts_py.destroy()
        CHKERRQ(ierr)

        # ── Reshape to corrected layout ────────────────────────────────
        # PETSc stores point-major, then component, then direction:
        #   rD[(i * nc + j) * dimC + l]
        # So C-order reshape: (n_points, nc, dim) gives D[k, j, i].
        B_out = B_arr.reshape(n_points, nc) if B_arr is not None else None
        D_out = (D_arr.reshape(n_points, nc, dim)
                 if D_arr is not None else None)
        H_out = (H_arr.reshape(n_points, nc, dim, dim)
                 if H_arr is not None else None)

        return B_out, D_out, H_out

    def evaluate_on_cells(self, mesh, source_var, Quad quad, inverse_jacobian):
        """Evaluate at the points of ``quad`` in every local cell, return ``(B, D)``.

        ``DMFieldEvaluateFE`` on all local cells: each cell's own basis at the
        rule's reference points, no point location. It returns derivatives in
        the reference coordinates; each point's are mapped to physical ones with
        that point's inverse Jacobian, ``inverse_jacobian`` from
        :func:`cell_geometry` on the same rule (a cell that is not affine uses
        its own map at each point). Not collective: no rank waits on another,
        and a rank with no cells returns empty arrays.

        Returns
        -------
        B : ndarray (ncells, Nq, nc)
        D : ndarray (ncells, Nq, nc, dim)
            ``D[c, q, j, i]`` = partial(component *j*) / partial x_i, as
            :meth:`evaluate` returns it.
        """
        cdef PetscInt cStart = 0, cEnd = 0, qdim = 0, qNc = 0, Nq = 0
        cdef const PetscReal *qpoints = NULL
        cdef const PetscReal *qweights = NULL
        cdef int dim = mesh.dim
        cdef int nc = source_var.num_components
        CHKERRQ(DMPlexGetHeightStratum((<DM>mesh.dm).dm, 0, &cStart, &cEnd))
        CHKERRQ(PetscQuadratureGetData(quad.quad, &qdim, &qNc, &Nq, &qpoints, &qweights))
        cdef PetscInt ncells = cEnd - cStart
        if ncells == 0:
            return np.empty((0, Nq, nc)), np.empty((0, Nq, nc, dim))
        B_arr = np.full(ncells * Nq * nc, np.nan, dtype=np.float64)
        D_arr = np.full(ncells * Nq * nc * dim, np.nan, dtype=np.float64)
        cells = PyPETSc.IS().createStride(ncells, first=cStart, step=1, comm=PyPETSc.COMM_SELF)
        cdef PetscScalar* B_cptr = <PetscScalar*>np.PyArray_DATA(B_arr)
        cdef PetscScalar* D_cptr = <PetscScalar*>np.PyArray_DATA(D_arr)
        cdef PetscErrorCode ierr
        ierr = DMFieldEvaluateFE(self._dmf, (<IS>cells).iset, quad.quad, PETSC_REAL,
                                 B_cptr, D_cptr, NULL)
        cells.destroy()
        CHKERRQ(ierr)
        reference = D_arr.reshape(ncells, Nq, nc, dim)
        # physical = reference @ invJ, invJ[c, q, d, e] = d xi_d / d x_e
        return (B_arr.reshape(ncells, Nq, nc),
                np.einsum("cqjd,cqde->cqje", reference, inverse_jacobian))

    def destroy(self):
        """Release the DMField.  Idempotent — safe to call multiple times."""
        cdef PetscErrorCode ierr
        if self._dmf == NULL:
            return
        try:
            ierr = DMFieldDestroy(&self._dmf)
            CHKERRQ(ierr)
        except Exception:
            # Sanctioned failure: during interpreter shutdown PETSc may
            # have already been finalised; the OS reclaims memory.
            pass
        finally:
            self._dmf = NULL

    def __dealloc__(self):
        self.destroy()

    def __repr__(self):
        status = "valid" if self._dmf != NULL else "destroyed"
        return f"DMFieldEvaluator({status})"


def cell_geometry(mesh, Quad quad):
    """The physical points of ``quad`` in every local cell and the inverse
    Jacobian at each, ``(ncells, Nq, dim)`` and ``(ncells, Nq, dim, dim)``
    (``invJ[c, q, d, e]`` = d xi_d / d x_e), from ``DMPlexComputeCellGeometryFEM``
    on the rule: local cell order, point-minor, the order of an
    integration-point variable's data. Not collective."""
    cdef PetscInt cStart = 0, cEnd = 0, qdim = 0, qNc = 0, Nq = 0, c
    cdef const PetscReal *qpoints = NULL
    cdef const PetscReal *qweights = NULL
    cdef int dim = mesh.dim
    CHKERRQ(DMPlexGetHeightStratum((<DM>mesh.dm).dm, 0, &cStart, &cEnd))
    CHKERRQ(PetscQuadratureGetData(quad.quad, &qdim, &qNc, &Nq, &qpoints, &qweights))
    ncells = cEnd - cStart
    points = np.empty((ncells, Nq, dim), dtype=np.float64)
    inverse = np.empty((ncells, Nq, dim, dim), dtype=np.float64)
    if ncells == 0:
        return points, inverse
    vbuf = np.empty(Nq * dim, dtype=np.float64)
    Jbuf = np.empty(Nq * dim * dim, dtype=np.float64)
    iJbuf = np.empty(Nq * dim * dim, dtype=np.float64)
    dJbuf = np.empty(Nq, dtype=np.float64)
    cdef double[::1] vv = vbuf
    cdef double[::1] Jv = Jbuf
    cdef double[::1] iJv = iJbuf
    cdef double[::1] dJv = dJbuf
    for c in range(cStart, cEnd):
        CHKERRQ(DMPlexComputeCellGeometryFEM((<DM>mesh.dm).dm, c, quad.quad, &vv[0],
                                             &Jv[0], &iJv[0], &dJv[0]))
        points[c - cStart] = vbuf.reshape(Nq, dim)
        inverse[c - cStart] = iJbuf.reshape(Nq, dim, dim)
    return points, inverse
