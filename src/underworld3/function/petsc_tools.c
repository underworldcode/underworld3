#include "petsc_tools.h"
#include <math.h>

/*@C
  DMInterpolationSetUp - Compute spatial indices for point location during interpolation

  Collective on ctx

  Input Parameters:
+ ctx - the context
. dm  - the DM for the function space used for interpolation
. redundantPoints - If PETSC_TRUE, all processes are passing in the same array of points. Otherwise, points need to be communicated among processes.
- ignoreOutsideDomain - If PETSC_TRUE, ignore points outside the domain, otherwise return an error

  Level: intermediate

.seealso: DMInterpolationEvaluate(), DMInterpolationAddPoints(), DMInterpolationCreate()
@*/

PetscErrorCode DMInterpolationSetUp_UW(DMInterpolationInfo ctx, DM dm, PetscBool redundantPoints, PetscBool ignoreOutsideDomain, size_t *owning_cell, PetscBool hintAuthoritative)
{
  MPI_Comm           comm = ctx->comm;
  PetscScalar       *a;
  PetscInt           p, q, i;
  PetscMPIInt        rank, size;
  Vec                pointVec = NULL;
  PetscSF            cellSF;
  PetscLayout        layout;
  PetscReal         *globalPoints;
  PetscScalar       *globalPointsScalar = NULL;
  const PetscInt    *ranges;
  PetscMPIInt       *counts, *displs;
  const PetscSFNode *foundCells;
  const PetscInt    *foundPoints;
  PetscMPIInt       *foundProcs, *globalProcs;
  PetscInt           n, N, numFound;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(dm, DM_CLASSID, 2);
  PetscCallMPI(MPI_Comm_size(comm, &size));
  PetscCallMPI(MPI_Comm_rank(comm, &rank));
  PetscCheck(ctx->dim >= 0, comm, PETSC_ERR_ARG_WRONGSTATE, "The spatial dimension has not been set");
  /* Locate points */
  n = ctx->nInput;
  if (!redundantPoints) {
    PetscCall(PetscLayoutCreate(comm, &layout));
    PetscCall(PetscLayoutSetBlockSize(layout, 1));
    PetscCall(PetscLayoutSetLocalSize(layout, n));
    PetscCall(PetscLayoutSetUp(layout));
    PetscCall(PetscLayoutGetSize(layout, &N));
    /* Communicate all points to all processes */
    PetscCall(PetscMalloc3(N * ctx->dim, &globalPoints, size, &counts, size, &displs));
    PetscCall(PetscLayoutGetRanges(layout, &ranges));
    for (p = 0; p < size; ++p) {
      counts[p] = (ranges[p + 1] - ranges[p]) * ctx->dim;
      displs[p] = ranges[p] * ctx->dim;
    }
    PetscCallMPI(MPI_Allgatherv(ctx->points, n * ctx->dim, MPIU_REAL, globalPoints, counts, displs, MPIU_REAL, comm));
  } else {
    N            = n;
    globalPoints = ctx->points;
    counts = displs = NULL;
    layout          = NULL;
  }
#if 0
  PetscCall(PetscMalloc3(N,&foundCells,N,&foundProcs,N,&globalProcs));
  /* foundCells[p] = m->locatePoint(&globalPoints[p*ctx->dim]); */
#else
  PetscCall(PetscMalloc2(N, &foundProcs, N, &globalProcs));
  for (p = 0; p < N; ++p) foundProcs[p] = size;
  cellSF = NULL;
  /* N == 0 is included deliberately. An empty hint array reaches C as a NULL
     `owning_cell`, which flipped this test and sent a rank with no local points
     down the DMLocatePoints branch ALONE -- and DMLocatePoints is collective on
     the mesh DM communicator (the comment below is right that the
     Allreduce(foundProcs) is a COMM_SELF no-op, but DMLocatePoints itself is
     not). Three ranks bypassed while the empty one blocked inside
     DMGetBoundingBox -> MPI_Allreduce, deadlocking the job (#611). With no
     points there is nothing to locate, so bypassing is trivially correct and
     the branch now depends only on `hintAuthoritative`, which is a mesh
     capability and agrees across ranks. */
  if ((owning_cell || N == 0) && hintAuthoritative) {
    /*
      Bypass DMLocatePoints when the caller supplies an AUTHORITATIVE hint
      (ported from feature/dminterp-bypass-element-check, 17a5a8d).

      The caller is expected to call this path only on meshes where the
      hint is authoritative for cell containment — simplex cells (planar
      faces, affine reference map) and 2-manifold meshes (where PETSc's
      DMPlexLocatePoint_Simplex_2D_Internal pseudo-inverse projection is
      itself unreliable near triangle edges in 3-D). On those meshes the
      UW3 barycentric hint (Mesh._robust_owning_cells / get_closest_cells)
      correctly contains every query coord, so PETSc's re-verification adds
      no information and only introduces wrong-cell fallback opportunities
      (the parallel mesh-adapt remap excursions and the SphericalManifold
      trace-back failures).

      Each rank claims every point whose hint is a valid cell id (we treat
      (size_t)-1 as a non-claim sentinel for genuine-exterior points). The
      MPI_Allreduce(MIN, foundProcs) below assigns each point to the lowest
      claimant; with the MPI_COMM_SELF ctx used by the evaluator this is a
      per-rank no-op (each rank keeps its own points).
    */
    numFound    = 0;
    foundPoints = NULL;
    foundCells  = NULL;
    for (p = 0; p < N; ++p) {
      if (owning_cell[p] != (size_t)-1) foundProcs[p] = rank;
    }
  } else {
    /*
      DMLocatePoints is authoritative. A non-authoritative `owning_cell`
      hint (if supplied) is NOT used to bypass the search — it only
      prefills `recovery_cells` below, rescuing points that PETSc's
      _REMOVE flag silently drops (e.g. query points sitting exactly on
      the domain's closed upper faces, where the grid-hash / in-cell
      convention is half-open). Without that rescue such points fall
      through to the explicit zero-fill in DMInterpolationEvaluate_UW —
      the silent ψ*-corruption behind the VEP stability blow-up (#390).

      Build pointVec lazily — only this DMLocatePoints path needs it.
    */
    #if defined(PETSC_USE_COMPLEX)
    PetscCall(PetscMalloc1(N * ctx->dim, &globalPointsScalar));
    for (i = 0; i < N * ctx->dim; i++) globalPointsScalar[i] = globalPoints[i];
    #else
    globalPointsScalar = globalPoints;
    #endif
    PetscCall(VecCreateSeqWithArray(PETSC_COMM_SELF, ctx->dim, N * ctx->dim, globalPointsScalar, &pointVec));
    PetscCall(DMLocatePoints(dm, pointVec, DM_POINTLOCATION_REMOVE, &cellSF));
    PetscCall(PetscSFGetGraph(cellSF, NULL, &numFound, &foundPoints, &foundCells));
  }
#endif

  /*
    Build a per-point cell map combining DMLocatePoints results with
    the upstream `owning_cell` hint. PETSc's _REMOVE flag silently
    drops points sitting exactly on inter-cell boundaries (e.g. the
    degree-2 cell-interior nodes of a Q2 vector field that happen to
    floating-point-coincide with a face). The upstream caller already
    filters out genuinely-out-of-domain points via
    `mesh.points_in_domain`, so any unlocated point here is in the
    mesh; the hint from `mesh.get_closest_cells` gives a valid
    adjacent cell. Using the hint to recover those points avoids
    silent data loss in the interpolant — the symptom in Phase H was
    `uw.function.evaluate(u.sym, u.coords)` returning ~1e+246 at five
    isolated cell-midpoint nodes (uninitialised PETSc memory in the
    output buffer).
  */
  PetscInt *recovery_cells = NULL;
  PetscCall(PetscMalloc1(N, &recovery_cells));
  for (PetscInt k = 0; k < N; ++k)
    recovery_cells[k] = owning_cell ? (PetscInt)owning_cell[k] : -1;
  for (p = 0; p < numFound; ++p) {
    if (foundCells[p].index >= 0) {
      PetscInt orig_p = foundPoints ? foundPoints[p] : p;
      recovery_cells[orig_p] = foundCells[p].index;
      foundProcs[orig_p] = rank;
    }
  }
  /* Recover unlocated points on rank 0 using the hint. */
  if (owning_cell && rank == 0) {
    for (PetscInt k = 0; k < N; ++k) {
      if (foundProcs[k] == size && recovery_cells[k] >= 0)
        foundProcs[k] = rank;
    }
  }
  /* Let the lowest rank process own each point */
  PetscCall(MPIU_Allreduce(foundProcs, globalProcs, N, MPI_INT, MPI_MIN, comm));
  ctx->n = 0;
  for (p = 0; p < N; ++p) {
    if (globalProcs[p] == size) {
      PetscCheck(ignoreOutsideDomain, comm, PETSC_ERR_PLIB, "Point %" PetscInt_FMT ": %g %g %g not located in mesh", p, (double)globalPoints[p * ctx->dim + 0], (double)(ctx->dim > 1 ? globalPoints[p * ctx->dim + 1] : 0.0),
                 (double)(ctx->dim > 2 ? globalPoints[p * ctx->dim + 2] : 0.0));
      if (rank == 0) ++ctx->n;
    } else if (globalProcs[p] == rank) ++ctx->n;
  }
  /* Create coordinates vector and array of owned cells */
  PetscCall(PetscMalloc1(ctx->n, &ctx->cells));
  PetscCall(VecCreate(comm, &ctx->coords));
  PetscCall(VecSetSizes(ctx->coords, ctx->n * ctx->dim, PETSC_DECIDE));
  PetscCall(VecSetBlockSize(ctx->coords, ctx->dim));
  PetscCall(VecSetType(ctx->coords, VECSTANDARD));
  PetscCall(VecGetArray(ctx->coords, &a));
  for (p = 0, q = 0, i = 0; p < N; ++p) {
    if (globalProcs[p] == rank) {
      PetscInt d;

      for (d = 0; d < ctx->dim; ++d, ++i) a[i] = globalPoints[p * ctx->dim + d];
      ctx->cells[q] = recovery_cells[p];
      ++q;
    }
    if (globalProcs[p] == size && rank == 0) {
      PetscInt d;

      for (d = 0; d < ctx->dim; ++d, ++i) a[i] = 0.;
      ctx->cells[q] = -1;
      ++q;
    }
  }
  PetscCall(PetscFree(recovery_cells));
  PetscCall(VecRestoreArray(ctx->coords, &a));
#if 0
  PetscCall(PetscFree3(foundCells,foundProcs,globalProcs));
#else
  PetscCall(PetscFree2(foundProcs, globalProcs));
  PetscCall(PetscSFDestroy(&cellSF));
  /* pointVec / globalPointsScalar are only constructed on the
     DMLocatePoints branch above (pointVec stays NULL on the bypass). */
  if (pointVec) {
    PetscCall(VecDestroy(&pointVec));
    if ((void *)globalPointsScalar != (void *)globalPoints) PetscCall(PetscFree(globalPointsScalar));
  }
#endif
  if (!redundantPoints) PetscCall(PetscFree3(globalPoints, counts, displs));
  PetscCall(PetscLayoutDestroy(&layout));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*
  Reference coordinates of a point in the cell's LOCALIZED coordinate chart.

  A periodic DM keeps, in its cell-coordinate DM, a per-cell copy of the
  coordinates of the cells that straddle the seam, unwrapped so that each cell
  is contiguous (DMLocalizeCoordinates, reported by
  DMGetCoordinatesLocalized). DMPlexGetCellCoordinates returns that chart, and
  PETSc's own geometry readers use it: DMLocatePoints locates in it and
  DMPlexComputeCellGeometryFEM integrates in it.

  DMPlexCoordinatesToReference does not. For a tensor cell it solves against
  DMGetCoordinatesLocal, the raw vertex chart, in which a seam cell spans the
  whole domain; a query inside the seam element then maps outside the
  reference cell and the caller's clamp collapses it onto one vertex. This
  solves the same multilinear map the tensor path solves, against the
  localized coordinates. Corner k of that chart is reference corner k, with
  bit l of k the direction l (x fastest) — the permutation
  DMPlexCoordinatesToReference_Tensor applies.

  Falls back to DMPlexCoordinatesToReference when the cell carries no
  cell-wise coordinates (every cell of a non-periodic mesh), and for layouts
  other than a 2-D or 3-D tensor cell, so those paths are unchanged.
*/
/*
  Tolerances for DMInterpolationCoordinatesToReference.

  All three are relative to the CELL's extent, never to the coordinate origin:
  a 0.05-wide cell at y ~ 1e9 must have the same tolerances as one at the
  origin. The chart tolerance is shared with
  Mesh._localized_cell_vertices (_CHART_SHIFT_REL_TOL in
  discretisation_mesh.py); the two readers must agree on when the chart has
  gone stale, or the locator and the interpolator disagree about which
  geometry they are answering from.
*/
#define DMINTERP_CHART_SHIFT_RTOL 1e-9
#define DMINTERP_NEWTON_RTOL      1e-10
#define DMINTERP_PIVOT_RTOL       1e-12
#define DMINTERP_NEWTON_MAX_ITS   12

/*
  Reference coordinates of a point in the cell's LOCALIZED coordinate chart.

  A periodic DM keeps, in its cell-coordinate DM, a per-cell copy of the
  coordinates of the cells that straddle the seam, unwrapped so that each cell
  is contiguous (DMLocalizeCoordinates, reported by
  DMGetCoordinatesLocalized). DMPlexGetCellCoordinates returns that chart, and
  PETSc's own geometry readers use it: DMLocatePoints locates in it and
  DMPlexComputeCellGeometryFEM integrates in it.

  DMPlexCoordinatesToReference does not. For a tensor cell it solves against
  DMGetCoordinatesLocal, the raw vertex chart, in which a seam cell spans the
  whole domain; a query inside the seam element then maps outside the
  reference cell and the caller's clamp collapses it onto one vertex. This
  solves the same multilinear map the tensor path solves, against the
  localized coordinates. Corner k of that chart is reference corner k, with
  bit l of k the direction l (x fastest) — the permutation
  DMPlexCoordinatesToReference_Tensor applies.

  Falls back to DMPlexCoordinatesToReference when the cell carries no
  cell-wise coordinates (every cell of a non-periodic mesh), when the chart no
  longer matches the mesh (see the freshness test below), when the layout is
  not a 2-D or 3-D tensor cell, and when the Newton solve does not converge.
  The fallback is a documented answer — PETSc's own solve, which is what every
  non-periodic cell gets — not a silent guess.
*/
static PetscErrorCode DMInterpolationCoordinatesToReference(DM dm, PetscInt cell, const PetscReal point[], PetscReal xi[])
{
  const PetscInt     zToPlex2[4] = {0, 1, 3, 2};
  const PetscInt     zToPlex3[8] = {0, 3, 1, 2, 4, 5, 7, 6};
  const PetscInt    *zToPlex = NULL;
  const PetscReal   *maxCell, *Lstart, *L = NULL;
  PetscBool          isDG, converged = PETSC_FALSE, genuine = PETSC_TRUE;
  PetscBool          simplicial;
  PetscInt           dimR, dimC, numV, numCoords, rawSize, k, l, m, n, its, ncorner;
  const PetscScalar *readHandle = NULL;
  PetscScalar       *cellCoords = NULL, *rawHandle = NULL;
  PetscReal          loc[8][3], P[8][3], J[3][3], res[3], step[3], origin[3], q[3];
  PetscReal          Js[3][3], invJ[3][3], rhs[3], piv;
  PetscReal          extent = 0.0, tol;
  DM                 cdm;
  PetscSection       cs;
  Vec                rawCoords = NULL;

  PetscFunctionBegin;
  PetscCall(DMGetDimension(dm, &dimR));
  PetscCall(DMGetCoordinateDim(dm, &dimC));
  PetscCall(DMPlexGetCellCoordinates(dm, cell, &isDG, &numCoords, &readHandle, &cellCoords));
  numV = 1 << dimR;
  switch (dimR) {
  case 2:
    zToPlex = zToPlex2;
    break;
  case 3:
    zToPlex = zToPlex3;
    break;
  default:
    break;
  }
  /* The cell kinds whose localized chart this solve understands: a 2-D or
   * 3-D tensor cell (2^dim corners) and a simplex (dim+1 corners). The
   * simplex branch below is affine and direct; without it PETSc's own solve
   * runs through the coordinate FE, which reads the RAW vertex chart and so
   * misplaces the seam cell's far vertex. */
  simplicial = (PetscBool)(dimR >= 1 && dimR <= 3 && dimC == dimR && numCoords == (dimR + 1) * dimC);
  if (!isDG || dimC != dimR || (!simplicial && (!zToPlex || numCoords != numV * dimC))) {
    PetscCall(DMPlexRestoreCellCoordinates(dm, cell, &isDG, &numCoords, &readHandle, &cellCoords));
    PetscCall(DMPlexCoordinatesToReference(dm, cell, 1, point, xi));
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  ncorner = simplicial ? dimR + 1 : numV;
  for (k = 0; k < ncorner; ++k)
    for (l = 0; l < dimC; ++l) loc[k][l] = PetscRealPart(cellCoords[dimC * k + l]);
  PetscCall(DMPlexRestoreCellCoordinates(dm, cell, &isDG, &numCoords, &readHandle, &cellCoords));

  /* The cell's own size: the scale every tolerance below is measured against. */
  for (k = 1; k < ncorner; ++k)
    for (l = 0; l < dimC; ++l) extent = PetscMax(extent, PetscAbsReal(loc[k][l] - loc[0][l]));

  /* Freshness. A chart fresh from DMLocalizeCoordinates displaces a vertex by
   * zero or by one whole period, and nothing else. Any other displacement
   * means the vertex coordinates moved after PETSc built the chart — it does
   * not refresh it on DMSetCoordinates — and the raw chart is the honest
   * answer. Same rule and same relative tolerance as
   * Mesh._localized_cell_vertices, so both readers make the same choice. */
  PetscCall(DMGetPeriodicity(dm, &maxCell, &Lstart, &L));
  PetscCall(DMGetCoordinatesLocal(dm, &rawCoords));
  PetscCall(DMGetCoordinateDM(dm, &cdm));
  PetscCall(DMGetCoordinateSection(dm, &cs));
  PetscCall(DMPlexVecGetClosure(cdm, cs, rawCoords, cell, &rawSize, &rawHandle));
  if (!L || extent <= 0.0 || rawSize != numCoords) {
    genuine = PETSC_FALSE;
  } else {
    const PetscReal shiftTol = DMINTERP_CHART_SHIFT_RTOL * extent;

    for (k = 0; k < ncorner && genuine; ++k) {
      for (l = 0; l < dimC; ++l) {
        const PetscReal shift = PetscAbsReal(loc[k][l] - PetscRealPart(rawHandle[dimC * k + l]));

        if (L[l] > 0.0) {
          if (shift > shiftTol && PetscAbsReal(shift - L[l]) > shiftTol) genuine = PETSC_FALSE;
        } else if (shift > shiftTol) genuine = PETSC_FALSE;
      }
    }
  }
  PetscCall(DMPlexVecRestoreClosure(cdm, cs, rawCoords, cell, &rawSize, &rawHandle));
  if (!genuine) {
    PetscCall(DMPlexCoordinatesToReference(dm, cell, 1, point, xi));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  if (simplicial) {
    /* Direct affine solve against the localized chart, in the cell's own
     * frame. PETSc's simplex reference solve (DMPlexCoordinatesToReference ->
     * DMPlexComputeCellGeometryAffineFEM -> DMPlexCoordinatesToReference_FE)
     * runs through the coordinate FE and reads the raw vertex chart, so in a
     * seam cell it maps a query in the strip outside the reference simplex and
     * the caller's clamp collapses it onto the far vertex. Reference corners
     * are -1 and +1 along each axis (PETSc's convention), so
     * x = loc[0] + J (xi + 1) with J[:, c] = (loc[c+1] - loc[0]) / 2. */
    for (l = 0; l < dimR; ++l) {
      for (k = 0; k < dimR; ++k) Js[l][k] = 0.5 * (loc[k + 1][l] - loc[0][l]);
      rhs[l] = point[l] - loc[0][l];
      for (k = 0; k < dimR; ++k) invJ[l][k] = (l == k) ? 1.0 : 0.0;
    }
    for (k = 0; k < dimR; ++k) { /* Gauss-Jordan inverse, dimR <= 3 */
      PetscInt p = k;

      for (l = k + 1; l < dimR; ++l)
        if (PetscAbsReal(Js[l][k]) > PetscAbsReal(Js[p][k])) p = l;
      if (PetscAbsReal(Js[p][k]) < DMINTERP_PIVOT_RTOL * extent) {
        PetscCall(DMPlexCoordinatesToReference(dm, cell, 1, point, xi));
        PetscFunctionReturn(PETSC_SUCCESS);
      }
      if (p != k) {
        for (l = 0; l < dimR; ++l) {
          PetscReal swap = Js[k][l];

          Js[k][l] = Js[p][l];
          Js[p][l] = swap;
          swap     = invJ[k][l];
          invJ[k][l] = invJ[p][l];
          invJ[p][l] = swap;
        }
      }
      piv = Js[k][k];
      for (l = 0; l < dimR; ++l) {
        Js[k][l] /= piv;
        invJ[k][l] /= piv;
      }
      for (l = 0; l < dimR; ++l) {
        const PetscReal factor = (l == k) ? 0.0 : Js[l][k];

        if (l == k) continue;
        for (m = 0; m < dimR; ++m) {
          Js[l][m] -= factor * Js[k][m];
          invJ[l][m] -= factor * invJ[k][m];
        }
      }
    }
    for (l = 0; l < dimR; ++l) {
      xi[l] = -1.0;
      for (k = 0; k < dimR; ++k) xi[l] += invJ[l][k] * rhs[k];
      /* The query must be inside this cell's chart. A point on a shared seam
       * edge is contained in two cells whose charts place it at opposite ends
       * of the period; the locator's star tie-break can hand it to the one
       * whose chart does not hold the given coordinate (x = 0 given, seam cell
       * at x = L expected). PETSc's solve, which reads the raw chart, gives the
       * pre-existing answer for those; take it. */
      if (xi[l] < -1.0 - DMINTERP_NEWTON_RTOL || xi[l] > 1.0 + DMINTERP_NEWTON_RTOL) {
        PetscCall(DMPlexCoordinatesToReference(dm, cell, 1, point, xi));
        PetscFunctionReturn(PETSC_SUCCESS);
      }
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  /* Newton on the reference cell, in the cell's own frame: corners and query
   * are taken relative to corner 0, so every quantity is O(extent) and the
   * tolerances mean the same at the origin and at 1e9. Without this the
   * residual of a query on a translated mesh is O(|x|), the convergence test
   * is satisfied by the initial guess, and the answer is the cell centre. */
  for (l = 0; l < dimC; ++l) origin[l] = loc[0][l];
  for (k = 0; k < numV; ++k)
    for (l = 0; l < dimC; ++l) P[k][l] = loc[zToPlex[k]][l] - origin[l];
  for (l = 0; l < dimC; ++l) q[l] = point[l] - origin[l];
  tol = DMINTERP_NEWTON_RTOL * extent;
  for (l = 0; l < dimR; ++l) xi[l] = 0.5; /* reference centre */
  for (its = 0; its < DMINTERP_NEWTON_MAX_ITS && !converged; ++its) {
    PetscReal maxres = 0.0;

    for (l = 0; l < dimC; ++l) res[l] = -q[l];
    for (l = 0; l < dimR; ++l)
      for (m = 0; m < dimR; ++m) J[l][m] = 0.0;
    for (k = 0; k < numV; ++k) {
      PetscReal ext = 1.0, dExt[3];

      /* Multilinear LAGRANGE basis on the reference cell, corner k the corner
       * whose bit l is direction l. (PETSc's tensor path expands the same map
       * in the monomial basis, having shuffled the corner values into
       * coefficients first; the Lagrange form needs no shuffle.) */
      for (l = 0; l < dimR; ++l) {
        const PetscInt dep = (k >> l) & 1;

        ext *= dep ? xi[l] : 1.0 - xi[l];
        dExt[l] = dep ? 1.0 : -1.0;
        for (m = 0; m < dimR; ++m) {
          if (m != l) dExt[l] *= ((k >> m) & 1) ? xi[m] : 1.0 - xi[m];
        }
      }
      for (l = 0; l < dimC; ++l) {
        res[l] += P[k][l] * ext;
        for (m = 0; m < dimR; ++m) J[l][m] += P[k][l] * dExt[m];
      }
    }
    for (l = 0; l < dimC; ++l) maxres = PetscMax(maxres, PetscAbsReal(res[l]));
    if (maxres <= tol) {
      converged = PETSC_TRUE;
      break;
    }
    /* Gaussian elimination with partial pivoting; dimR is at most 3 */
    for (l = 0; l < dimR; ++l) {
      PetscInt p = l;

      for (m = l + 1; m < dimR; ++m)
        if (PetscAbsReal(J[m][l]) > PetscAbsReal(J[p][l])) p = m;
      if (PetscAbsReal(J[p][l]) < DMINTERP_PIVOT_RTOL * extent) break;
      if (p != l) {
        PetscReal swap;

        for (m = 0; m < dimR; ++m) {
          swap    = J[l][m];
          J[l][m] = J[p][m];
          J[p][m] = swap;
        }
        swap   = res[l];
        res[l] = res[p];
        res[p] = swap;
      }
      for (m = l + 1; m < dimR; ++m) {
        const PetscReal factor = J[m][l] / J[l][l];

        for (n = l; n < dimR; ++n) J[m][n] -= factor * J[l][n];
        res[m] -= factor * res[l];
      }
    }
    if (l < dimR) break; /* singular Jacobian */
    for (l = dimR - 1; l >= 0; --l) {
      PetscReal sum = res[l];

      for (m = l + 1; m < dimR; ++m) sum -= J[l][m] * step[m];
      step[l] = sum / J[l][l];
    }
    for (l = 0; l < dimR; ++l) xi[l] -= step[l];
  }
  if (!converged) {
    PetscCall(DMPlexCoordinatesToReference(dm, cell, 1, point, xi));
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  for (l = 0; l < dimR; ++l) xi[l] = 2.0 * xi[l] - 1.0; /* [0,1]^d -> [-1,1]^d */
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@C
  DMInterpolationEvaluate - Using the input from dm and x, calculates interpolated field values at the interpolation points.

  Input Parameters:
+ ctx - The DMInterpolationInfo context
. dm  - The DM
- x   - The local vector containing the field to be interpolated

  Output Parameters:
. v   - The vector containing the interpolated values

  Note: A suitable v can be obtained using DMInterpolationGetVector().

  Level: beginner

.seealso: DMInterpolationGetVector(), DMInterpolationAddPoints(), DMInterpolationCreate()
@*/
PetscErrorCode DMInterpolationEvaluate_UW(DMInterpolationInfo ctx, DM dm, Vec x, Vec v)
{
  PetscDS   ds;
  PetscInt  n, p, Nf, field;
  PetscBool useDS = PETSC_FALSE;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(dm, DM_CLASSID, 2);
  PetscValidHeaderSpecific(x, VEC_CLASSID, 3);
  PetscValidHeaderSpecific(v, VEC_CLASSID, 4);
  PetscCall(VecGetLocalSize(v, &n));
  PetscCheck(n == ctx->n * ctx->dof, ctx->comm, PETSC_ERR_ARG_SIZ, "Invalid input vector size %" PetscInt_FMT " should be %" PetscInt_FMT, n, ctx->n * ctx->dof);
  if (!n) PetscFunctionReturn(PETSC_SUCCESS);
  PetscCall(DMGetDS(dm, &ds));
  if (ds) {
    useDS = PETSC_TRUE;
    PetscCall(PetscDSGetNumFields(ds, &Nf));
    for (field = 0; field < Nf; ++field) {
      PetscObject  obj;
      PetscClassId id;

      PetscCall(PetscDSGetDiscretization(ds, field, &obj));
      PetscCall(PetscObjectGetClassId(obj, &id));
      if (id != PETSCFE_CLASSID && id != PETSCFV_CLASSID) {
        useDS = PETSC_FALSE;
        break;
      }
    }
  }
  if (useDS) {
    const PetscScalar *coords;
    PetscScalar       *interpolant;
    PetscInt           cdim, d;

    PetscCall(DMGetCoordinateDim(dm, &cdim));
    PetscCall(VecGetArrayRead(ctx->coords, &coords));
    PetscCall(VecGetArrayWrite(v, &interpolant));
    for (p = 0; p < ctx->n; ++p) {
      PetscReal    pcoords[3], xi[3];
      PetscScalar *xa   = NULL;
      PetscInt     coff = 0, foff = 0, clSize;

      if (ctx->cells[p] < 0) {
        // Point couldn't be located in any cell (DMLocatePoints
        // returned -1 and no hint recovered it). Fill with NaN, not
        // zero: a zero here is a plausible-looking field value that
        // propagates silently (the psi* corruption behind the VEP
        // blow-up, #390), while NaN is loud. The caller retrieves the
        // unlocated mask (DMInterpolationGetUnlocated_UW) and fills
        // these slots via the RBF fallback; NaN survives only if that
        // plumbing is bypassed — which is exactly when it should be
        // visible.
        for (PetscInt fc = 0; fc < ctx->dof; ++fc)
          interpolant[p * ctx->dof + fc] = (PetscScalar)NAN;
        continue;
      }
      for (d = 0; d < cdim; ++d) pcoords[d] = PetscRealPart(coords[p * cdim + d]);
      PetscCall(DMInterpolationCoordinatesToReference(dm, ctx->cells[p], pcoords, xi));
      // Clamp reference coords to the cell's valid range. When a
      // hint cell was used (via SetUp's owning_cell fallback) for a
      // point sitting on a shared face, the physical-to-reference
      // map can return ξ slightly outside [-1, 1] (e.g. 1+1e-16) —
      // and the Q2 / higher-order basis polynomial evaluates to
      // large numbers when extrapolated. For shared-boundary points
      // the correct answer is the cell-boundary value, which the
      // basis returns when ξ is clamped to the cell's valid range.
      // [-1, 1] covers quad / hex elements; triangle / tet maps
      // already return ξ inside their reference simplex so this
      // clamp is a no-op for them at well-behaved coordinates.
      for (d = 0; d < cdim; ++d) {
        if (xi[d] < -1.0) xi[d] = -1.0;
        else if (xi[d] > 1.0) xi[d] = 1.0;
      }
      PetscCall(DMPlexVecGetClosure(dm, NULL, x, ctx->cells[p], &clSize, &xa));
      for (field = 0; field < Nf; ++field) {
        PetscTabulation T;
        PetscObject     obj;
        PetscClassId    id;

        PetscCall(PetscDSGetDiscretization(ds, field, &obj));
        PetscCall(PetscObjectGetClassId(obj, &id));
        if (id == PETSCFE_CLASSID) {
          PetscFE fe = (PetscFE)obj;

          PetscCall(PetscFECreateTabulation(fe, 1, 1, xi, 0, &T));
          {
            const PetscReal *basis = T->T[0];
            const PetscInt   Nb    = T->Nb;
            const PetscInt   Nc    = T->Nc;

            for (PetscInt fc = 0; fc < Nc; ++fc) {
              interpolant[p * ctx->dof + coff + fc] = 0.0;
              for (PetscInt f = 0; f < Nb; ++f) interpolant[p * ctx->dof + coff + fc] += xa[foff + f] * basis[(0 * Nb + f) * Nc + fc];
            }
            coff += Nc;
            foff += Nb;
          }
          PetscCall(PetscTabulationDestroy(&T));
        } else if (id == PETSCFV_CLASSID) {
          PetscFV  fv = (PetscFV)obj;
          PetscInt Nc;

          // TODO Could use reconstruction if available
          PetscCall(PetscFVGetNumComponents(fv, &Nc));
          for (PetscInt fc = 0; fc < Nc; ++fc) interpolant[p * ctx->dof + coff + fc] = xa[foff + fc];
          coff += Nc;
          foff += Nc;
        }
      }
      PetscCall(DMPlexVecRestoreClosure(dm, NULL, x, ctx->cells[p], &clSize, &xa));
      PetscCheck(coff == ctx->dof, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Total components %" PetscInt_FMT " != %" PetscInt_FMT " dof specified for interpolation", coff, ctx->dof);
      PetscCheck(foff == clSize, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Total FE/FV space size %" PetscInt_FMT " != %" PetscInt_FMT " closure size", foff, clSize);
    }
    PetscCall(VecRestoreArrayRead(ctx->coords, &coords));
    PetscCall(VecRestoreArrayWrite(v, &interpolant));
  } else {
    PetscAssert(0,PETSC_COMM_WORLD, 1, "Underworld3 interpolation code shouldn't reach here");
    // for (PetscInt p = 0; p < ctx->n; ++p) {
    //   const PetscInt cell = ctx->cells[p];
    //   DMPolytopeType ct;

    //   PetscCall(DMPlexGetCellType(dm, cell, &ct));
    //   switch (ct) {
    //   case DM_POLYTOPE_SEGMENT:
    //     PetscCall(DMInterpolate_Segment_Private(ctx, dm, p, x, v));
    //     break;
    //   case DM_POLYTOPE_TRIANGLE:
    //     PetscCall(DMInterpolate_Triangle_Private(ctx, dm, p, x, v));
    //     break;
    //   case DM_POLYTOPE_QUADRILATERAL:
    //     PetscCall(DMInterpolate_Quad_Private(ctx, dm, p, x, v));
    //     break;
    //   case DM_POLYTOPE_TETRAHEDRON:
    //     PetscCall(DMInterpolate_Tetrahedron_Private(ctx, dm, p, x, v));
    //     break;
    //   case DM_POLYTOPE_HEXAHEDRON:
    //     PetscCall(DMInterpolate_Hex_Private(ctx, dm, cell, x, v));
    //     break;
    //   default:
    //     SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "No support for cell type %s", DMPolytopeTypes[PetscMax(0, PetscMin(ct, DM_NUM_POLYTOPES))]);
    //   }
    // }
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*
  DMInterpolationGetUnlocated_UW - report which of the context's owned points
  have no owning cell (ctx->cells[p] < 0). These are the points DMLocatePoints
  dropped and no hint recovered; their interpolant slots hold NaN. The caller
  uses this mask to fill those slots via the RBF fallback.

  mask must have length n == ctx->n (the number of locally owned points, which
  on the evaluator's COMM_SELF context equals the number of input points, in
  input order).
*/
PetscErrorCode DMInterpolationGetUnlocated_UW(DMInterpolationInfo ctx, PetscInt n, signed char *mask)
{
  PetscFunctionBegin;
  PetscCheck(n == ctx->n, PETSC_COMM_SELF, PETSC_ERR_ARG_SIZ,
             "Mask length %" PetscInt_FMT " != %" PetscInt_FMT " owned points", n, ctx->n);
  for (PetscInt p = 0; p < ctx->n; ++p) mask[p] = (ctx->cells[p] < 0) ? 1 : 0;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*
  DMInterpolationGetCells_UW - copy out the cell each owned point is evaluated
  in (ctx->cells[p], -1 for a point with no owning cell). These are the cells
  DMInterpolationEvaluate_UW takes the closure of, so a caller bounding the
  interpolant by its cell's nodal values uses the evaluator's own answer and
  does not locate the point again.

  cells must have length n == ctx->n (input order on the evaluator's
  COMM_SELF context, as for DMInterpolationGetUnlocated_UW).
*/
PetscErrorCode DMInterpolationGetCells_UW(DMInterpolationInfo ctx, PetscInt n, PetscInt64 *cells)
{
  PetscFunctionBegin;
  PetscCheck(n == ctx->n, PETSC_COMM_SELF, PETSC_ERR_ARG_SIZ,
             "Cell array length %" PetscInt_FMT " != %" PetscInt_FMT " owned points", n, ctx->n);
  for (PetscInt p = 0; p < ctx->n; ++p) cells[p] = (PetscInt64)ctx->cells[p];
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*
  DMPeriodicityIsSet_UW - whether DMGetPeriodicity has anything to report.

  DMGetPeriodicity copies dm->maxCell/Lstart/L out as pointers and does not
  dereference them; unless DMSetPeriodicity ran, all three are NULL. petsc4py's
  wrapper turns the returned pointer into an array and segfaults on NULL, so a
  caller that needs the periods must ask this first. A gmsh-imported DM is the
  motivating case: the reader acts on a $Periodic section (merging the
  identified nodes and localizing the chart) but never calls DMSetPeriodicity,
  so DMGetCoordinatesLocalized is true while DMGetPeriodicity returns NULL.
*/
PetscErrorCode DMPeriodicityIsSet_UW(DM dm, int *isSet)
{
  const PetscReal *maxCell, *Lstart, *L;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(dm, DM_CLASSID, 1);
  PetscAssertPointer(isSet, 2);
  PetscCall(DMGetPeriodicity(dm, &maxCell, &Lstart, &L));
  *isSet = (int)(L != NULL);
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*
  DMPlexCellClosureFieldRange_UW - per-component min and max of one field's
  values over the closure of each given cell, read from the local vector x of
  dm (the vector the evaluator interpolates from). Every point of the closure
  that carries the field's DOFs contributes: vertices, and for P2 and higher
  the edge, face and cell DOFs too. Component k of node j sits at
  offset + j*nc + k.

  lo and hi have length n*nc. A cell index < 0 gives (-inf, +inf): no bound.
  Rank-local, no communication.
*/
PetscErrorCode DMPlexCellClosureFieldRange_UW(DM dm, Vec x, PetscInt field, PetscInt nc, PetscInt n, const PetscInt64 *cells, PetscReal *lo, PetscReal *hi)
{
  PetscSection       section;
  const PetscScalar *a;

  PetscFunctionBegin;
  PetscCall(DMGetLocalSection(dm, &section));
  PetscCall(VecGetArrayRead(x, &a));
  for (PetscInt i = 0; i < n; ++i) {
    PetscReal *l = &lo[i * nc], *h = &hi[i * nc];
    for (PetscInt k = 0; k < nc; ++k) { l[k] = PETSC_INFINITY; h[k] = PETSC_NINFINITY; }
    if (cells[i] >= 0) {
      PetscInt *closure = NULL, nclosure;

      PetscCall(DMPlexGetTransitiveClosure(dm, (PetscInt)cells[i], PETSC_TRUE, &nclosure, &closure));
      for (PetscInt q = 0; q < nclosure; ++q) {
        const PetscInt pt = closure[2 * q];
        PetscInt       dof, off;

        PetscCall(PetscSectionGetFieldDof(section, pt, field, &dof));
        if (dof <= 0) continue;
        PetscCall(PetscSectionGetFieldOffset(section, pt, field, &off));
        for (PetscInt d = 0; d < dof; ++d) {
          const PetscReal v = PetscRealPart(a[off + d]);
          const PetscInt  k = d % nc;
          if (v < l[k]) l[k] = v;
          if (v > h[k]) h[k] = v;
        }
      }
      PetscCall(DMPlexRestoreTransitiveClosure(dm, (PetscInt)cells[i], PETSC_TRUE, &nclosure, &closure));
    }
    /* No cell, or a closure without this field's DOFs: leave the value alone. */
    for (PetscInt k = 0; k < nc; ++k)
      if (l[k] > h[k]) { l[k] = PETSC_NINFINITY; h[k] = PETSC_INFINITY; }
  }
  PetscCall(VecRestoreArrayRead(x, &a));
  PetscFunctionReturn(PETSC_SUCCESS);
}
