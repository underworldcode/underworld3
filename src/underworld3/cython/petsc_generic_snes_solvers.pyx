import collections
import weakref

import numpy as np
import sympy

from typing import Optional, Union
from petsc4py import PETSc

import underworld3
import underworld3 as uw
from   underworld3.utilities._jitextension import getext, JITCallbackSet
import underworld3.timing as timing

from underworld3.utilities._api_tools import uw_object
from underworld3.utilities import multigrid_options


class _StrategyName(str):
    """A strategy name that also reports what it resolved to.

    Subclasses ``str`` deliberately: ``solver.strategy == "fast"``, string
    formatting and serialisation all behave exactly as before, but displaying it —
    in a REPL, a notebook, or a log line — shows the preconditioner it actually
    configured. Asking "what am I running?" should not require knowing which nine
    PETSc option keys to look up.

    Use :attr:`SolverBaseClass.preconditioner_settings` for the machine-readable
    form.
    """

    def __new__(cls, name, summary=""):
        obj = super().__new__(cls, name)
        obj._summary = summary
        return obj

    def __reduce__(self):
        # `str.__reduce_ex__` reconstructs via `cls(value)` with ONE argument, which
        # a two-argument `__new__` cannot accept — so without this, pickling, copy
        # and deepcopy of a strategy value all raise TypeError. The summary is
        # derived state and is carried along rather than recomputed, because the
        # solver it came from is not part of the pickle.
        return (self.__class__, (str(self), self._summary))

    def __repr__(self):
        return f"{str.__repr__(self)} — {self._summary}"

    def _repr_markdown_(self):
        return f"**`{str(self)}`** — {self._summary}"

from underworld3.function import expression as public_expression
expression = lambda *x, **X: public_expression(*x, _unique_name_generation=True, **X)

from underworld3.function._function import diff_wrt_field, derive_by_array_wrt_field
from underworld3.function.expressions import unwrap_expression as _unwrap_expression


_DEFAULT_KRYLOV_RESTART = 100

# One extra volume field of a coupled Stokes system (SNES_Stokes_SaddlePt.
# add_coupled_field): its weak-form residual (F0, F1) and the flux it adds to
# the momentum equation.
_CoupledField = collections.namedtuple(
    "_CoupledField", ["field", "F0", "F1", "momentum_flux"])


def _transpose_kernels(G0, G1, G2, G3, nc_test, nc_trial, dim):
    """The pointwise Jacobian kernels of the TRANSPOSED bilinear form.

    PETSc reads a Jacobian block (test field with ``nc_test`` components,
    trial field with ``nc_trial``) from four flat buffers laid out
    ``g0[fc, gc]``, ``g1[fc, gc, d]``, ``g2[fc, gc, d]``, ``g3[fc, gc, d, e]``
    — ``fc`` the test component, ``gc`` the trial component, ``d`` the
    test-side derivative direction in g2/g3 and the trial-side one in g1,
    ``e`` the trial-side direction in g3. The form is

        phi_fc g0 u_gc + phi_fc g1 d_d u_gc + d_d phi_fc g2 u_gc + d_d phi_fc g3 d_e u_gc.

    Swapping trial and test gives the block of K^T with the roles of the
    two fields exchanged: h0 is g0 transposed, h1 and h2 are g2 and g1 with
    the components exchanged, and h3 is g3 with both index pairs exchanged.
    Nothing is differentiated again; the derivatives are the forward ones,
    evaluated at the same state. Matrices are returned whose row-major
    flattening is PETSc's layout for the transposed block. A ``None``
    kernel is an absent (zero) one.
    """
    import sympy

    def flat(G, n):
        if G is None:
            return [sympy.Integer(0)] * n
        values = list(G)
        if len(values) != n:
            raise ValueError(f"kernel has {len(values)} entries, expected {n}")
        return values

    nt, nu = nc_test, nc_trial
    g0 = flat(G0, nt * nu)
    g1 = flat(G1, nt * nu * dim)
    g2 = flat(G2, nt * nu * dim)
    g3 = flat(G3, nt * nu * dim * dim)
    H0 = sympy.zeros(nu, nt)
    H1 = sympy.zeros(nu * nt, dim)
    H2 = sympy.zeros(nu * nt, dim)
    H3 = sympy.zeros(nu * nt, dim * dim)
    for fc in range(nt):
        for gc in range(nu):
            H0[gc, fc] = g0[fc * nu + gc]
            for d in range(dim):
                H1[gc * nt + fc, d] = g2[(fc * nu + gc) * dim + d]
                H2[gc * nt + fc, d] = g1[(fc * nu + gc) * dim + d]
                for e in range(dim):
                    H3[gc * nt + fc, e * dim + d] = g3[((fc * nu + gc) * dim + d) * dim + e]
    return (sympy.ImmutableMatrix(H0), sympy.ImmutableMatrix(H1),
            sympy.ImmutableMatrix(H2), sympy.ImmutableMatrix(H3))


def _solve_transposed(ksp, J, P, b, x):
    """Solve :math:`J^T x = b` with the solver's OWN KSP and preconditioner.

    ``KSP.solveTranspose`` applies the transpose of the preconditioner, which
    PETSc refuses for a multigrid whose smoother is a one-sided SOR sweep —
    the velocity block of every Stokes solve with a mesh hierarchy. So the
    matrices are transposed explicitly and the same KSP solves the
    transposed system forwards: every preconditioner the forward solve can
    use, the adjoint can use, set up on :math:`J^T` exactly as it was on
    :math:`J`. The forward values are put back afterwards. A null space
    attached to ``J`` (the pressure constant on an enclosed domain) is the
    transpose null space of ``J^T``, and is carried across.

    Where the pattern is symmetric, as an assembled finite-element operator's is,
    the transposed VALUES are copied into J's (and P's) own storage, so the
    preconditioner chain keeps its own matrices and refreshes from the new
    values, as at a Newton step. Handed new matrices instead, the outer KSP took
    them but the fieldsplit's velocity block kept its last set-up: J's
    velocity block, 9 velocity iterations against 5 on J^T (#1021), and after a
    Picard forward the injection's assembly at u = 0, which ran the velocity
    solve to its cap. A non-symmetric pattern takes the new matrices still.
    """
    SAME = PETSc.Mat.Structure.SAME_NONZERO_PATTERN
    mats = [J] if P.handle == J.handle else [J, P]
    transposes = []
    for M in mats:
        Mt = PETSc.Mat()          # Mat.transpose() with no target is IN PLACE
        M.transpose(Mt)
        transposes.append(Mt)

    def _same_pattern(A, B):
        # local rows with global columns, sorted within a row; the verdict is the
        # same on every rank (COLLECTIVE)
        ia, ja, _ = A.getValuesCSR()
        ib, jb, _ = B.getValuesCSR()
        local = bool(np.array_equal(ia, ib) and np.array_equal(ja, jb))
        return A.getComm().tompi4py().allreduce(local, op=uw.MPI.LAND)

    in_place = all(_same_pattern(M, Mt) for M, Mt in zip(mats, transposes))
    nsp, tnsp = J.getNullSpace(), J.getTransposeNullSpace()
    if in_place:
        saved = []
        for M, Mt in zip(mats, transposes):
            saved.append((M, M.copy()))
            Mt.copy(M, structure=SAME)
            Mt.destroy()
        if nsp is not None and nsp.handle != 0:
            J.setTransposeNullSpace(nsp)
        if tnsp is not None and tnsp.handle != 0:
            J.setNullSpace(tnsp)
        ksp.setOperators(J, P)
        try:
            ksp.solve(b, x)
            reason = int(ksp.getConvergedReason())
        finally:
            for M, keep in saved:
                keep.copy(M, structure=SAME)
                keep.destroy()
            if nsp is not None and nsp.handle != 0:
                J.setNullSpace(nsp)
            if tnsp is not None and tnsp.handle != 0:
                J.setTransposeNullSpace(tnsp)
            ksp.setOperators(J, P)
        return reason

    Jt = transposes[0]
    Pt = Jt if len(transposes) == 1 else transposes[1]
    for source, put in ((nsp, Jt.setTransposeNullSpace),
                        (tnsp, Jt.setNullSpace),
                        (J.getNearNullSpace(), Jt.setNearNullSpace)):
        if source is not None and source.handle != 0:
            put(source)
    ksp.setOperators(Jt, Pt)
    try:
        ksp.solve(b, x)
        reason = int(ksp.getConvergedReason())
    finally:
        ksp.setOperators(J, P)
        if Pt is not Jt:
            Pt.destroy()
        Jt.destroy()
    return reason


def _warn_from_caller(message, category=RuntimeWarning):
    """Warn, attributed to the first frame outside the underworld3 package, so the
    warning names the user's ``solve()`` call rather than an internal frame."""
    import os
    import sys
    import warnings
    if sys.version_info >= (3, 12):
        warnings.warn(message, category,
                      skip_file_prefixes=(os.path.dirname(uw.__file__),))
    else:
        warnings.warn(message, category, stacklevel=3)


def _reaches(expr, targets):
    """True when ``expr`` reaches any of ``targets``, following each UWexpression into
    its contents. Every node is visited once.

    Unwrapping an expression and then searching it rebuilds the shared expression
    graph as a tree, which is exponential in the nesting. Measured on the Spiegelman
    notch (Drucker-Prager yield, residual strength, viscosity floor, smooth yield law):
    the unwrap-and-differentiate linearity test ran for hours, and the unwrap-and-search
    pressure test for minutes. This walk is linear in the size of the graph.
    """
    from underworld3.function.expressions import UWexpression
    targets = set(targets)
    if not targets:
        return False
    seen = set()
    stack = [expr]
    while stack:
        e = stack.pop()
        key = id(e)
        if key in seen:
            continue
        seen.add(key)
        if isinstance(e, (sympy.MatrixBase, sympy.NDimArray)):
            stack.extend(e)
            continue
        if not isinstance(e, sympy.Basic):
            continue
        if e in targets:
            return True
        if isinstance(e, UWexpression):
            inner = getattr(e, "_sym", None)
            if isinstance(inner, sympy.Basic) or isinstance(inner, (sympy.MatrixBase, sympy.NDimArray)):
                stack.append(inner)
            continue
        stack.extend(e.args)
    return False


def _check_homotopy_value(homotopy):
    """``solve(homotopy=...)`` takes False, True or "rate_strengthening"; anything else
    (a misspelt string is truthy) would silently run the δ march."""
    if homotopy is False or homotopy is None or homotopy is True or homotopy == "rate_strengthening":
        return
    raise ValueError(
        f"homotopy must be False, True (the yield-softness march) or "
        f"'rate_strengthening' (the declared regularisation ladder), got {homotopy!r}")


def _public_names(cls):
    """The names ``uw.systems`` exports a solver class under."""
    try:
        systems = uw.systems
    except AttributeError:
        return []
    return sorted(name for name, obj in vars(systems).items()
                  if obj is cls and not name.startswith("SNES_"))


_GUARD_EPS2 = sympy.Float(1.0e-36)


def _guard_sqrts(e):
    """``e`` with every fractional power of a non-constant base ``g`` replaced by the
    same power of ``g + 1e-36``: differentiation-safe at a zero-argument state (a
    strain-rate invariant at rest), and within one part in 1e24 of ``e`` at any
    resolvable value. The predicate is ``_jit_graph.is_fractional_power`` (#841):
    SymPy merges a power of the bare invariant into one that is not a half-integer
    (``sqrt(g)**(1/3)`` is ``g**(1/6)``), so every non-integer exponent is guarded.
    Used by :func:`_jacobian_unwrap` on the expanded route, and for the frozen
    (Picard) source of the coupled-field rows."""
    from underworld3.utilities._jit_graph import is_fractional_power

    eps2 = _GUARD_EPS2
    # every FRACTIONAL power (is_fractional_power): +1/2 (the invariant
    # itself), -1/2 (its reciprocal in eta_pl = tau_y/(2 edot_II)), -3/2
    # (their derivatives), and the powers SymPy merges them into — all
    # singular in value or derivative at a zero-argument state.
    # The same bottom-up rebuild as `e.replace(query, value)`, memoised on node
    # identity: the unwrapped flux repeats its shared sub-expressions as the same
    # object, and `replace` walked every occurrence (measured 16 s of a 108 s
    # notch compile, #823).
    memo = {}

    def guard(n):
        hit = memo.get(id(n))
        if hit is not None:
            return hit[1]
        out = n
        args = getattr(n, "args", None)
        if args:
            new_args = tuple(guard(a) for a in args)
            if any(a is not b for a, b in zip(args, new_args)) and args != new_args:
                out = n.func(*new_args)
                # replace(simultaneous=True): a rebuild that collapses to one of
                # the changed arguments is not matched again
                if any(out == a and a != b for a, b in zip(args, new_args)):
                    memo[id(n)] = (n, out)
                    return out
            if is_fractional_power(out):
                out = sympy.Pow(out.args[0] + eps2, out.exp)
        memo[id(n)] = (n, out)
        return out

    return guard(e)


def _jacobian_unwrap(expr, route=None):
    r"""The Newton source of a residual flux. On the graph route (the default) each
    non-constant UWexpression is replaced by its GUARDED node
    (``underworld3.utilities._jit_graph``), so that the Jacobian derivative passes
    through it by the chain rule. On the expanded route (``route="expanded"``, the
    JIT before #823 tier 2) every non-constant UWexpression is expanded down to the
    constant atoms and the guard is applied to the expanded tree.

    Applied element-wise over a sympy ``Matrix``/``Array``. A node is an applied
    function of the leaves its value depends on (field values and gradients,
    coordinates, constant atoms), and its ``fdiff`` is the partial derivative of its
    body with respect to that argument: the derivative of the effective viscosity
    ``Min(eta0, tau_y/2/eps_II)`` with respect to grad v reaches the yield switch
    (full Newton), where an opaque atom would freeze it (a Picard / defect-correction
    tangent). Truly-constant atoms (``eta0``, ``tau_y``, ...) stay the same symbol
    objects, so they keep their ``constants[]`` slots.

    No-op for constant-viscosity problems (eta has no grad-v dependence).

    The source is DIFFERENTIATION-SAFE: in every node body and at the top level,
    each fractional power whose base has free symbols gets ``+1e-36`` in its base.
    Differentiating a bare invariant
    :math:`\dot\varepsilon_{II} = \sqrt{g}` produces
    :math:`\partial\sqrt{g}/\partial L = \dot\varepsilon/(2\dot\varepsilon_{II})`
    — the DIRECTION of the strain rate, which is 0/0 at a state of rest —
    so every consistent-tangent assembly at a cold (v = 0) start filled
    the operator with NaN (measured: J(0) norm = nan for a ViscoPlastic
    model at ANY yield stress, surfacing as GAMG's "Computed maximum
    singular value as zero", error 77; the alpha-blended continuation
    kernel inherits it even at alpha = 0 because IEEE 0*NaN = NaN). The
    guard makes the derivative exactly zero at the singular point and
    perturbs it by under one part in 1e24 at any resolvable strain rate.
    SymPy merges a power of the bare invariant into one that is not a
    half-integer (``sqrt(g)**(1/3)`` is ``g**(1/6)``), so the guard covers
    every non-integer exponent (#841).
    The RESIDUAL is never routed through here, and the frozen (Picard)
    tangent of the Stokes rows never calls this function. (The frozen source of a
    coupled-field row is guarded by :func:`_guard_sqrts` directly: see
    ``_setup_pointwise_functions``.)

    See ``docs/developer/design/jit-shared-graph-codegen.md`` and
    ``docs/developer/design/jacobian-consistent-tangent.md``.
    """
    from underworld3.utilities._jitextension import resolve_jit_route

    if resolve_jit_route(route) == "graph":
        from underworld3.utilities import _jit_graph

        graph = _jit_graph.KernelGraph()
        f = lambda e: _jit_graph.guard_fractional_powers(graph.lower(e, guarded=True))
        if isinstance(expr, sympy.MatrixBase):
            return expr.applyfunc(f)
        if isinstance(expr, sympy.NDimArray):
            return sympy.Array([f(e) for e in expr], expr.shape)
        return f(expr)  # scalar expression

    # the expanded route: the JIT before #823 tier 2, with the guard of #841
    f = lambda e: _guard_sqrts(
        _unwrap_expression(e, mode="symbolic_keep_constants"))
    if isinstance(expr, sympy.MatrixBase):
        return expr.applyfunc(f)
    if isinstance(expr, sympy.NDimArray):
        return sympy.Array([f(e) for e in expr], expr.shape)
    return f(expr)  # scalar expression


include "petsc_extras.pxi"


cdef PetscInt _add_boundary(DM cdm, DMBoundaryConditionType bc_type, bytes name, bytes label_name,
                            PetscInt field, PetscInt n_components, const PetscInt *components,
                            void (*bc_fn)() noexcept, void (*bc_fn_t)() noexcept,
                            PetscInt n_ids, const PetscInt *ids) except? -1:
    """Add one boundary condition to ``cdm`` and return its PETSc index.

    One rule for every condition, essential or natural, whatever label it is
    keyed on: it is refused here, naming what is wrong, when

    - no rank holds its label (#1138: it would go in on a null label, which
      ends the process at the solve);
    - its label values mark no point on any rank (a boundary the mesh lists
      but has no faces for: the condition would go in on nothing and the solve
      would run without it, silently);
    - its field is not one of the solver's DM fields (found in the review of
      PR #1170: DMAddBoundary refused it and the refusal was discarded).

    Each test is decided over every rank before any rank refuses. A label made
    after distribution exists only on the ranks that hold its points; the C
    wrapper gives the other ranks an empty one, so every rank adds the
    condition.
    """
    cdef PetscInt bd = -1
    cdef PetscInt i
    comm = cdm.getComm().tompi4py()
    label = label_name.decode()
    condition = name.decode()
    here = cdm.getLabel(label) if cdm.hasLabel(label) else None
    if not comm.allreduce(here is not None, op=uw.MPI.LOR):
        # Each rank holds its own labels; the message names all of them, so it
        # is the same text on every rank.
        held = {cdm.getLabelName(k) for k in range(cdm.getNumLabels())}
        labels = sorted(set().union(*comm.allgather(held)))
        raise ValueError(
            f"The boundary condition '{condition}' names the label '{label}', which "
            f"this mesh's DM does not hold. Its labels are: {', '.join(labels)}.")
    values = [ids[i] for i in range(n_ids)]
    marked = sum(here.getStratumSize(v) for v in values) if here is not None else 0
    if comm.allreduce(int(marked), op=uw.MPI.SUM) == 0:
        raise ValueError(
            f"The boundary condition '{condition}' is on label '{label}' with value(s) "
            f"{values}, which mark no point of this mesh: the mesh lists the boundary "
            f"but has no faces for it, and the condition would act on nothing.")
    n_fields = cdm.getNumFields()
    if not 0 <= field < n_fields:
        raise ValueError(
            f"The boundary condition '{condition}' is on field {field}, and the solver's "
            f"DM has fields 0 to {n_fields - 1}. A solver's field numbers are its own "
            f"(velocity 0, pressure 1, multipliers from 2), not a variable's field_id.")
    CHKERRQ(PetscDSAddBoundary_UW(cdm.dm, bc_type, name, label_name, field, n_components,
                                  <PetscInt *> components, bc_fn, bc_fn_t, n_ids, ids, NULL, &bd))
    return bd


cdef PetscDSResidualFn _residual_fn(PtrContainer ext, index, fn):
    """The compiled residual for ``fn``, or NULL for a term that is absent."""
    if fn is None:
        return NULL
    return ext.fns_residual[index[fn]]


cdef PetscDSJacobianFn _jacobian_fn(PtrContainer ext, index, fn):
    """The compiled Jacobian for ``fn``, or NULL for a block that is zero."""
    if fn is None:
        return NULL
    return ext.fns_jacobian[index[fn]]

cdef _add_essential_boundary(DM cdm, PtrContainer ext, ext_dict, bc, PetscInt field_id,
                             PetscInt label_value):
    """Register one essential (Dirichlet) condition on DM field ``field_id``
    through :func:`_add_boundary` (so it is refused, naming why, where the
    Stokes velocity conditions are); returns PETSc's id for it."""
    cdef PetscInt [::1] comps_view = bc.components
    cdef PetscInt ind = label_value
    fn_index = ext_dict.ebc[sympy.Matrix([[bc.fn]]).as_immutable()]
    return _add_boundary(cdm,
                        5,   # DM_BC_ESSENTIAL_FIELD
                        str(bc.boundary+f"{bc.components}").encode('utf8'),
                        str(bc.boundary).encode('utf8'),
                        field_id,
                        bc.components.shape[0],
                        <const PetscInt *> &comps_view[0],
                        <void (*)() noexcept>ext.fns_bcs[fn_index],
                        NULL,
                        1,
                        <const PetscInt *> &ind)


def _discard_preconditioner_setup(pc):
    """Make ``pc`` build itself afresh on its next setup, as it would in a new run.

    A field split passes the request to each block. An algebraic multigrid
    keeps state through ``PCReset`` (it reuses its hierarchy and the
    eigenvalue estimates that go with it), so it is replaced by a new instance
    of the same type, configured from the same options. Every other
    preconditioner in use rebuilds what it needs from the operator on its next
    setup and is left alone: a geometric multigrid in particular holds
    transfers set in code, which a reset would drop.
    """
    kind = pc.getType()
    if kind == "fieldsplit":
        # A split that was never set up has no blocks, and asking for them
        # is a PETSc error; it is printed even when caught, so silence it.
        PETSc.Sys.pushErrorHandler("return")
        try:
            blocks = pc.getFieldSplitSubKSP()
        except PETSc.Error:
            # never set up: there is no setup to discard
            blocks = []
        finally:
            PETSc.Sys.popErrorHandler()
        for ksp in blocks:
            _discard_preconditioner_setup(ksp.getPC())
        return
    if kind == "gamg":
        pc.setType("none")
        pc.setType(kind)
        pc.setFromOptions()


# A linear solve inside Newton stops once its residual is this fraction of the Newton
# target (inexact Newton): the next nonlinear residual is then inside the target, and no
# linear solve chases a relative reduction of an already small residual (#911).
_LINEAR_TARGET_FRACTION = 0.1


# The solver that owns each options prefix, by a token. Instance numbers restart
# after uw_object._reset(), so a later solver can take a prefix a dropped one had.
_SOLVER_OPTIONS_OWNER = {}


def _drop_solver_options(prefix, token):
    """Remove every option a dropped solver left in the global database: those
    under its prefix, and the ``private_`` copies PETSc makes for its sub-objects.
    Only while that solver still owns the prefix, and only before PETSc is
    finalised: the mesh and its solvers form a reference cycle, which the
    collector can reach after PetscFinalize, where touching the options database
    segfaults. Not collective."""
    if _SOLVER_OPTIONS_OWNER.get(prefix) is not token:
        return
    del _SOLVER_OPTIONS_OWNER[prefix]
    try:
        if PETSc.Sys.isFinalized():
            return
        opts = PETSc.Options()
        for name in list(opts.getAll()):
            if name.startswith(prefix) or name.startswith("private_" + prefix):
                opts.delValue(name)
    except Exception:
        pass


class SolverReset:
    """Scoped resets of a solver (``solver.reset``).

    Each scope clears exactly what it names, is idempotent, and changes only
    Python state that is the same on every rank, so it is safe to call on every
    rank (a rank without cells included) and takes no collective. The solver's
    CONFIGURATION is never reset by any scope: its constitutive model and
    parameters, tolerances, PETSc options, preconditioner choice and nullspace
    settings stay. Fields keep their values.

    Scopes (``scopes`` lists the ones this solver has):

    ``conditions``
        Every registered boundary condition: essential, natural (Nitsche
        included), rotated free slip and, on the Stokes family, the constraint
        conditions with their multipliers. The discretisation is rebuilt on the
        next solve, since the conditions are compiled into it.
    ``nullspace`` (Stokes family)
        The nullspace objects built on the current discretisation's numbering;
        they are rebuilt from the nullspace settings on the next solve.
    ``discretisation``
        The DM, its hierarchy and the SNES; rebuilt on the next solve. The
        nullspace objects are numbered on the DM, so they go with it (and
        with ``conditions``, which drops the DM too). The registered
        conditions are kept.
    ``all``
        All of the above: a new boundary-value problem on the same solver and
        fields.
    """

    def __init__(self, solver):
        self._solver = solver

    @property
    def scopes(self):
        """The names of the scopes this solver has, ``all`` last."""
        names = ["conditions", "discretisation"]
        if hasattr(self._solver, "_reset_stokes_nullspace"):
            names.insert(1, "nullspace")
        return tuple(names + ["all"])

    def conditions(self):
        """Forget every registered boundary condition (see the class docstring)."""
        s = self._solver
        s.essential_bcs = []
        s.natural_bcs = []
        if getattr(s, "_rotated_freeslip_bcs", None):
            s._rotated_freeslip_bcs = []
        if getattr(s, "_block_constraint_bcs", None):
            for h in s._multipliers:
                s.fields.pop(getattr(h, "_solver_field_name", None), None)
            s._multipliers = []
            s._multiplier_screening = []
            s._block_constraint_bcs = []
            s._needs_function_rewire = True
        # the conditions are compiled into the discretisation
        s._reset_discretisation()

    def nullspace(self):
        """Forget the built nullspace objects (Stokes family; no-op elsewhere)."""
        s = self._solver
        if hasattr(s, "_reset_stokes_nullspace"):
            s._reset_stokes_nullspace()
            s.is_setup = False

    def discretisation(self):
        """Drop the DM, its hierarchy and the SNES; keep the conditions."""
        self._solver._reset_discretisation()

    def all(self):
        """A new boundary-value problem: conditions, nullspace and discretisation."""
        self.conditions()
        self.nullspace()
        self.discretisation()


#: PETSc's default zero-pivot tolerance for LU and ILU in double precision: a
#: pivot below it is treated as zero (#1059).
_PETSC_ZERO_PIVOT = 2.22045e-14

#: How far above that tolerance a pressure block's smallest diagonal entry may
#: lie and still be blamed for a failed factorisation (#1059). ILU pivots can fall
#: a little below the diagonal they start from; a hundredfold is a wide margin.
_PIVOT_SUSPECT = 100.0

#: The widest span of a pressure block's diagonal that one rescaling of the
#: viscosity brings into range (#1059). Measured on a unit box (cell size 0.1, P2/P1)
#: with the viscosity centred on one: a viscosity contrast of 1e8 (diagonal span
#: 4.4e8) solves by default, 1e9 does not. Within it a model whose pivots fail is too
#: viscous as a whole (reference quantities fix it); beyond it, the contrast is the
#: problem.
_RESCALABLE_SPAN = 1.0e8


def _not_real(val):
    """Why a boundary value is not a usable real number, or None (#1350).

    nan (a float's, numpy's or sympy's), zoo, and a complex constant (sympy's,
    Python's or numpy's, with a nonzero imaginary part) are not real. A sympy
    constant whose realness sympy cannot decide (exp(I/7) + exp(-I/7), an
    unevaluated Integral) is not known to be real. A symbolic value (a field, a
    coordinate) is not judged here."""
    if isinstance(val, np.ndarray) and val.ndim == 0:
        val = val.item()
    if isinstance(val, sympy.Basic) and not val.is_number:
        # a named expression is judged by what it holds; a value with fields or
        # coordinates in it, by its form with them as nonzero real symbols
        # (I*x is not real wherever x is not 0)
        from underworld3.function.expressions import unwrap
        try:
            val = sympy.sympify(unwrap(val, keep_constants=False))
        except (TypeError, ValueError, AttributeError, sympy.SympifyError):
            return None                      # not reduced here: not judged
        if val in (sympy.oo, -sympy.oo):         # zoo is refused below, as not real
            return ("holds an infinity, which is not a value; use sympy.oo or None "
                    "directly as the free marker")
        if not val.is_number:
            leaves = {a: sympy.Dummy(real=True, nonzero=True)
                      for a in val.atoms(sympy.core.function.AppliedUndef)}
            leaves.update({x: sympy.Dummy(real=True, nonzero=True) for x in val.free_symbols})
            return ("is not a real number"
                    if val.xreplace(leaves).is_extended_real is False else None)
    if isinstance(val, (complex, np.complexfloating)):
        if val.imag != 0:
            return "is not a real number"
        val = val.real
    if isinstance(val, (float, np.floating)):
        return "is not a real number" if val != val else None
    if isinstance(val, sympy.Basic) and val.is_number:
        real = val.is_extended_real
        if real is False or val is sympy.nan:
            return "is not a real number"
        if real is None:
            return ("is not known to be real. If it is, give its value: "
                    "value.evalf(chop=True)")
    return None


def _refuse_on_every_rank(error):
    """Raise on every rank if any rank has a refusal (#1350).

    ``error`` is this rank's refusal: an exception, a message (a ValueError), or
    None. A boundary value can differ by rank (computed from rank-local data); a
    refusal on one rank alone left the others in the solve's collectives, and
    the run hung. Every rank raises the first refusing rank's error, with the
    refusing ranks named on its first line. It keeps its type if that is a
    ValueError or TypeError (or a subclass), or one of underworld3's own;
    anything else (an OverflowError from float()) is a ValueError that names
    the original type. Collective: every rank calls it, refused or not."""
    if isinstance(error, str):
        error = ValueError(error)
    mine = None
    if error is not None:
        cls = type(error)
        mine = (cls.__module__, cls.__qualname__, str(error))
    comm = uw.mpi.comm
    refusals = comm.allgather(mine) if comm.size > 1 else [mine]
    ranks = [r for r, m in enumerate(refusals) if m is not None]
    if not ranks:
        return
    module, qualname, text = refusals[ranks[0]]
    if len(ranks) < len(refusals):
        first, _, rest = text.partition("\n")
        suffix = f" (on rank{'s' if len(ranks) > 1 else ''} {', '.join(map(str, ranks))})"
        text = first + suffix + ("\n" + rest if rest else "")
    raise _rebuilt_refusal(module, qualname, text) from error


def _rebuilt_refusal(module, qualname, text):
    """The exception to raise for a refusal of type ``module.qualname``.

    The type is looked up, never imported (an import on another rank could fail
    or have effects, and break the error path itself): a builtin exception, or
    one of underworld3's own from a module already loaded. It is kept if it is a
    ValueError or TypeError (or a subclass) or underworld3's own, and can be made
    from the message alone. Anything else is a ValueError with the original
    type's name as its prefix."""
    import builtins
    import sys
    if module == "builtins":
        owner = builtins
    elif module.split(".")[0] == "underworld3":
        owner = sys.modules.get(module)
    else:
        owner = None
    cls = owner
    for part in qualname.split(".") if owner is not None else ():
        cls = getattr(cls, part, None)
    if isinstance(cls, type) and issubclass(cls, Exception) and (
            issubclass(cls, (ValueError, TypeError)) or module.split(".")[0] == "underworld3"):
        try:
            return cls(text)
        except TypeError:                   # its constructor wants more than a message
            pass
    return ValueError(f"{qualname}: {text}")



class SolverBaseClass(uw_object):
    r"""
    The Generic `Solver` is used to build the `SNES Solvers`
        - `SNES_Scalar`
        - `SNES_Vector`
        - `SNES_Stokes`

    This class is not intended to be used directly
    """

    # whether adjoint_solve takes the transpose of a rotated operator
    _adjoint_routes_rotated_constraints = False


    def __init__(self, mesh):

        super().__init__()

        self.mesh = mesh
        self.mesh_dm_coordinate_hash = None
        self.compiled_extensions = None
        self.constants_manifest = []

        # Jacobian tangent selection — validated property, see the
        # consistent_jacobian docstring below for the mode semantics.
        # DEFAULT = the consistent (Newton) tangent (since 2026-10-05): every Jacobian is
        # assembled anyway; Picard is only the ONE automatic frozen-tangent step a cold
        # start takes before Newton (see solve()). False (Picard throughout) and
        # "continuation" (the residual-keyed blend) remain explicit choices.
        self.consistent_jacobian = True
        # Picard->Newton continuation parameter (constants[]-routed so it can be
        # ramped at solve time without a JIT recompile). 0 = Picard, 1 = Newton.
        # Created LAZILY (see _get_newton_alpha) only when continuation is used,
        # so the default path constructs no extra UWexpression and therefore
        # cannot perturb global symbol-naming / JIT-cache state.
        self._newton_alpha = None
        # True once a Picard warm-up has been requested under the consistent tangent:
        # the Jacobian is then compiled in the blended form J_p + alpha (J_n - J_p),
        # alpha = 0 for the Picard steps, alpha = 1 for Newton. Sticky, so a solver
        # that has warmed up once does not recompile back and forth (#791).
        self._picard_blend = False
        # Per-solve warm-up records (reset by _plan_picard_warmup); initialised here so
        # a solver whose path never plans one (rotated free-slip) still has them.
        self._picard_stages = None
        self._picard_warmup_record = None
        self._pending_picard = 0
        # Switch threshold of the rotated-free-slip two-phase path (rotated_bc.py):
        # Picard until the relative residual falls below this, then Newton.
        self.newton_switch_rtol = 1.0e-2
        # The rotated-free-slip path (rotated_bc.py): a hard failure of the first
        # linear solve of a cold start raises, because it leaves no solution
        # (#907). True warns and continues instead, as before. The standard SNES
        # path only warns on divergence.
        self.tolerate_linear_failure = False
        # consistent_jacobian = "continuation" (#791): alpha is keyed on the residual,
        #     alpha = clip(log10(F_ref / F) - log10(1 / start)) / (log10(1 / newton_at)
        #             - log10(1 / start)), never decreasing,
        # with F_ref = ||F(u = 0)||, the problem's own residual scale (so a warm start
        # enters the ramp where its residual puts it, not at alpha = 0). alpha leaves 0
        # at F = start * F_ref and reaches 1 (Newton) at F = newton_at * F_ref: the
        # consistent tangent's linear solve fails from partly-yielded states above
        # ~1e-3 F_ref on the Spiegelman notch. `l2` rather than `bt`: backtracking on
        # ||F|| stops the frozen-tangent end, whose direction need not descend ||F||.
        self.continuation_alpha_start = 1.0e-1
        self.continuation_newton_at = 5.0e-4
        self.continuation_linesearch = "l2"
        # Back-off: when F climbs above `continuation_backoff` x the lowest F of the solve,
        # alpha falls to the value F calls for (and the minimum resets). Without it, alpha
        # cannot leave a high value once reached: measured on a power law n = 5, alpha
        # reached 0.95, F then grew 40x and the solve ran out of iterations. None disables.
        self.continuation_backoff = 10.0
        # Optional: switch the line search to `bt` (monotone ||F||) once alpha reaches this
        # value; below it the frozen-tangent direction need not descend ||F||, so `bt`
        # would stop it. None keeps `continuation_linesearch` throughout. (Experimental.)
        self.continuation_bt_from = None
        # When a continuation solve diverges after leaving alpha = 0 (Newton's linear
        # solve failing, or a line-search failure), re-enter it warm up to
        # `continuation_restarts` times, holding alpha = 0 (Picard) for the first
        # `continuation_fallback_picard` iterations of each re-entry.
        self.continuation_restarts = 3
        self.continuation_fallback_picard = 10
        # Whether the consistent (Newton) tangent differentiates the viscosity with respect
        # to PRESSURE. With a pressure-dependent yield stress (Drucker-Prager, sigma_y =
        # C + sin(phi) p) that derivative puts a d(2 eta eps)/dp term in the velocity-
        # pressure block, so J_vp is no longer -B^T and the Schur complement is no longer
        # negative definite: measured on the Spiegelman notch at eta_bg 5e24 the Newton
        # J_vp was 41% away from -B^T, 40 of 1968 Schur eigenvalues changed sign, and the
        # fieldsplit Schur preconditioner diverged at 0.99 per iteration with the velocity
        # block solved EXACTLY, while the same operator with J_vp := -B^T converged.
        # False keeps the Newton velocity block and takes the pressure column from the
        # exact (frozen-viscosity) flux: a partial Newton tangent with the standard
        # saddle-point structure. The residual is untouched either way.
        self._newton_pressure_coupling = True

        # Fine-grained rebuild flags backing the is_setup property. See the
        # is_setup docstring and _build() for how these are consumed.
        self._needs_dm_rebuild = True
        self._needs_bc_reregister = True
        self._needs_function_rewire = True

        # Warm-start status, public (read-only) via `has_solution`. Set True only
        # after a converged solve; reset on a structural rebuild (is_setup=False)
        # so a remesh / adapt / mesh-mover never warm-starts off stale field
        # data. Kept through coefficient changes (viscosity, yield softness δ, BC
        # values, time step). See has_solution / _record_convergence_status and
        # docs/developer/design/nonlinear-solver-homotopy-warmstart.md (Layer 1).
        self._has_solution = False

        self.Unknowns = self._Unknowns(self)

        self._order = 0
        self._constitutive_model = None
        self._materials = None
        self._rebuild_after_mesh_update = self._build

        self.name = "Solver_{}_".format(self.instance_number)
        self.petsc_options_prefix = self.name
        self.petsc_options = PETSc.Options(self.petsc_options_prefix)
        # Nothing removed a solver's options when it was dropped, so the global
        # database grew by about 25 keys per solver (49 for a Stokes and a Poisson
        # solve, #950). They go when the solver is collected; not at interpreter
        # exit, by which time PETSc may be finalised.
        _token = object()
        _SOLVER_OPTIONS_OWNER[self.petsc_options_prefix] = _token
        weakref.finalize(self, _drop_solver_options,
                         self.petsc_options_prefix, _token).atexit = False

        self.dm = None
        self.dm_hierarchy = []
        self.snes = None
        self.petsc_fe_u = None
        self.petsc_fe_p = None

        # Solution decomposition caches (IS sets)
        self._velocity_is = None
        self._pressure_is = None
        self._subdict = {}
        # Rotated strong free-slip BCs: [(boundary, normal), ...]. Registered via
        # add_rotated_freeslip_bc; when non-empty, solve() delegates to
        # underworld3.utilities.rotated_bc (per-node DOF rotation + strong v_n = u_n
        # + reaction = sigma_nn). Empty by default → the solve path is unchanged.
        # _rotated_freeslip_datum maps boundary → prescribed wall-normal datum
        # (the non-zero `conds` of add_rotated_freeslip_bc; absent ⇒ u.n = 0).
        self._rotated_freeslip_bcs = []
        self._rotated_freeslip_datum = {}
        self._rotated_freeslip_info = None
        # Cross-solve rotated workspace (rotated_bc cache, issue #417):
        # populated/keyed/invalidated entirely inside solve_rotated_freeslip;
        # torn down here by _reset_rotated_solver_cache on any DM rebuild.
        self._rotated_linear_cache = None
        # Split-fault interface conditions (add_fault_bc): fault names whose
        # coincident DOF pairs carry a contact (the laws themselves live in
        # _fault_interface_laws, set lazily by utilities/fault_contact.py).
        # Non-empty => solve() takes the rotated path, where fault_contact
        # supplies the pair blocks and the interface operator.
        self._fault_contact_faults = []

        # Per-Newton-iteration callbacks (PETSc SNESSetUpdate). Empty by default
        # -> no hook is installed and the solve path is unchanged. See
        # add_update_callback().
        self._snes_update_callbacks = []

        # Solver difficulty / convergence reporting (default-on; see the
        # solve_report / solve_history properties and _capture_solve_report).
        # A SolveReport is recorded after every solve; solve_history keeps a
        # short bounded trail so continuation / time-stepping loops can read
        # trends without logging each step themselves.
        self._solve_report = None
        self._solve_history = collections.deque(maxlen=32)
        # Bounded/resumable difficulty probe state (see estimate_difficulty).
        # _difficulty_probe gates probe-only behaviour (iteration-cap solves,
        # suppressed divergence warnings, restart anchoring); _difficulty_max_it
        # is the active cap; _resume_abs_target anchors a chunked start/stop/restart
        # chain to the ORIGINAL ||F0|| so it terminates at the same point an
        # uninterrupted solve would. None = not in a resumable chain.
        self._difficulty_probe = False
        self._difficulty_max_it = None
        self._resume_abs_target = None
        # PETSc-level instrumentation: the sub-solve work gauge, and the
        # wall-clock deadline once guard() arms it. Created on the first solve
        # (systems/solver_health.py) because it needs a live SNES to attach to.
        self._instrumentation = None

        # Preconditioner selection — see the `preconditioner` property.
        # `_pc_option_prefix` is set by subclasses that participate in the easy
        # FMG/GAMG switch ("" for scalar/vector, "fieldsplit_velocity_" for
        # Stokes); None means "this solver manages its own PC options" and the
        # helper below is a no-op.
        self._preconditioner = "auto"
        self._pc_option_prefix = None
        # An explicit `preconditioner="fmg"` on a single-field solver cannot
        # take the native route (#276), so it is honoured via custom-P
        # transfers over the mesh's own dm_hierarchy instead (#478). This flag
        # carries the request from _apply_preconditioner_options (build time)
        # to custom_mg.build_transfers (first solve); it is re-derived on
        # every resolution, same staleness rule as _pc_resolved.
        self._pc_single_field_geo_requested = False
        # The pc_type value this helper last managed. Subclasses that opt in set
        # their __init__ default ("gamg"); used in "auto" mode to tell an
        # untouched framework default (eligible for FMG upgrade) apart from an
        # explicit user override of pc_type, which must be respected.
        self._pc_managed_value = "gamg"
        # Components per node in the field the managed block solves. Subclasses
        # whose unknown is a vector set mesh.dim; 1 is right for a scalar. The
        # GAMG bundle turns this into `mat_block_size` so that algebraic
        # coarsening aggregates nodes rather than scalars — worth a factor of
        # two to nine (#579). It has to live here rather than only at the
        # __init__ call sites because _apply_preconditioner_options re-applies
        # the bundle on EVERY build, and a bundle built without it would list
        # `mat_block_size` as a stale key and delete what __init__ had set.
        self._pc_block_size = 1
        # Latches once the user (or harness) is seen to have set the PC options
        # themselves. _apply_preconditioner_options() runs on EVERY _build (so
        # "auto" can re-resolve after a remesh), and without this latch the
        # override detection only holds on the first build: once we adopted the
        # user's pc_type as our managed value, a later rebuild could no longer
        # tell "user set mg" from "we set mg" and would clobber their tuned
        # smoother / coarse-solver options with the framework FMG bundle.
        self._pc_user_override = False
        # Every multigrid option value UW3 itself has written on the managed block,
        # keyed by full option name. This is what lets the bundle honour a
        # user-set smoother while still managing the keys the user left alone: a
        # present key whose value is not the one we recorded writing is theirs.
        # Ownership is RECORDED, never inferred from the value — inference fails
        # the moment a second internal writer touches the same key, which is how
        # the `tolerance` and `strategy` setters defeated an earlier attempt (#477).
        # Internal writers therefore go through _push_managed_option().
        self._managed_pc_options = {}
        # Krylov restart 100, not PETSc's 30, for every solver's outer KSP (Stokes adds
        # its velocity split). The cost is memory (two vectors per iteration for FGMRES)
        # and a general problem rarely runs past 30 anyway; the gain is that a near-null
        # mode of the operator — a yielded layer's mechanism mode on the Spiegelman notch
        # — stalls FGMRES(30) completely (rate 1.000) and is resolved by FGMRES(100)
        # (188 its). Set once here, as a managed option, so a later `tolerance` or
        # `strategy` assignment does not overwrite a user's own value. Recorded in
        # solve_report.config["ksp"]["restart"].
        self._push_managed_option("ksp_gmres_restart", _DEFAULT_KRYLOV_RESTART)
        # Has _apply_preconditioner_options actually made the resolution decision
        # yet? Until it has, the options database holds only this solver's __init__
        # defaults, which is NOT what the next solve will run — reporting them as
        # resolved would be exactly the stale-but-authoritative-looking summary this
        # reporting exists to prevent.
        self._pc_resolved = False
        # Readable record of every preconditioner fallback / degrade / guard-skip
        # decision taken for this solver, keyed by site name — see the public
        # `pc_fallbacks` property. Written ONLY through _record_pc_fallback (the
        # record is WRITTEN, never inferred — same doctrine as
        # _push_managed_option). Reset rule: cleared each time
        # _apply_preconditioner_options re-resolves (the same staleness rule as
        # _pc_resolved); solve-time sites (custom_mg, rotated_bc) record after
        # that, so the record always describes the CURRENT resolution.
        # Reason vocabulary (fixed; tests assert on it):
        #   "unavailable"   — the requested configuration could not be built here
        #   "declined"      — available in principle, but a policy chose otherwise
        #   "build_failed"  — an attempted build raised and a fallback was used
        #   "check_skipped" — a correctness guard did not run (its failure mode
        #                     is sanctioned, but the skip is now on the record)
        #   "forced"        — a required key overrode a user/unset value
        self._pc_fallbacks = {}

        # Custom multigrid prolongation hierarchy (see set_custom_mg /
        # utilities.custom_mg). None => standard FMG/GAMG path, unchanged.
        self._custom_mg = None

    @property
    def preconditioner_settings(self):
        """The option values the managed preconditioner block is configured with.

        A read-only dict of the multigrid keys UW3 currently has in the options
        database for this solver's managed block, so what actually got applied can
        be asserted on instead of inferred from timings. Empty for a solver with no
        managed block (``_pc_option_prefix is None``), or before the first build
        resolves one.

        The values are what the strategy resolved to, *including* any key you set
        yourself — those are respected (see :attr:`petsc_options`). Use
        :attr:`strategy` for a readable summary of the same thing.
        """
        prefix = self._pc_option_prefix
        if prefix is None:
            return {}
        keys = set(multigrid_options.gamg_bundle().settings)
        for coarse in multigrid_options.GEOMETRIC_MG_COARSE_SOLVERS:
            keys |= set(multigrid_options.geometric_mg_bundle(coarse=coarse).settings)
        out = {}
        for key in sorted(keys):
            name = prefix + key
            if self.petsc_options.hasName(name):
                out[key] = self.petsc_options.getString(name)
        return out

    def _record_pc_fallback(self, site, *, requested, installed, reason, detail=""):
        """Record one preconditioner fallback / degrade / guard-skip decision.

        The single write path into ``pc_fallbacks`` (records are WRITTEN, never
        inferred). ``reason`` must come from the fixed vocabulary documented at
        ``_pc_fallbacks`` in ``__init__``. Runs on every rank — the record is
        state, not output, so it must not be rank-gated the way warnings are.
        """
        self._pc_fallbacks[site] = dict(requested=requested, installed=installed,
                                        reason=reason, detail=detail)

    @property
    def pc_fallbacks(self):
        """Every preconditioner fallback the current resolution took, by site.

        A dict keyed by site name (e.g. ``"single_field_gate"``,
        ``"no_hierarchy"``, ``"custom_mg.build"``); each value is a dict with
        ``requested`` (what was asked for), ``installed`` (what actually runs),
        ``reason`` (one of ``"unavailable"``, ``"declined"``, ``"build_failed"``,
        ``"check_skipped"``, ``"forced"``) and ``detail``. Empty means the
        resolved preconditioner is exactly what was requested and every guard
        ran — the clean-solve state a test can assert on.

        The record is reset whenever the preconditioner options re-resolve (a
        rebuild/remesh), and solve-time sites (``utilities.custom_mg``,
        ``utilities.rotated_bc``) re-record each solve, so it always describes
        the current resolution. Solvers that manage their own PC options
        (``_pc_option_prefix is None``) never clear at rebuild; their sites are
        custom_mg-only, which re-record per solve.

        Returns
        -------
        dict
            A copy — mutating it does not affect the solver.

        See Also
        --------
        preconditioner_settings : the option values the managed block resolved to.
        strategy : a readable summary of the same resolution.
        """
        return {site: dict(rec) for site, rec in self._pc_fallbacks.items()}

    @property
    def _user_overridden_pc_options(self):
        """The managed-block keys the USER set, as (key, value) pairs.

        A key present in the options database whose value is not the one UW3
        recorded writing is theirs — the same test the bundle writer uses to decide
        what to leave alone."""
        prefix = self._pc_option_prefix
        if prefix is None:
            return ()
        qualified = self.petsc_options_prefix
        return tuple(
            (key, value) for key, value in self.preconditioner_settings.items()
            if self._managed_pc_options.get(qualified + prefix + key) != value)

    @property
    def _mg_smoother_variant(self):
        """Which measured smoother regime this solver's strategy asks for.

        ``solver.strategy`` is the named intent ("I want speed" / "I want this to
        converge" / "I need the solver off the list of suspects"); the values live in
        ``utilities.multigrid_options``. Solvers with no strategy axis get the robust
        default. See :func:`multigrid_options.geometric_mg_bundle` for the
        measurements."""
        strategy = getattr(self, "_strategy", "default")
        if strategy in ("fast", "bulletproof"):
            return strategy
        return "robust"

    def _push_managed_option(self, key, value):
        """Write a PETSc option UW3 owns, recording that we wrote it.

        Use this for any option a solver sets on its own behalf that the multigrid
        bundles also write (``utilities.multigrid_options``). A plain
        ``self.petsc_options[key] = value`` is indistinguishable from a user's own
        write, and the bundle would then back off from a key nobody asked for.
        """
        self.petsc_options[key] = value
        # Key the record by the GLOBAL option name. `self.petsc_options` is a
        # prefixed view (`Solver_N_`), but custom_mg._configure_pcmg reads the
        # global database using the live PC's own full prefix — so an unqualified
        # record makes every key look user-owned over there and the bundle
        # silently stops applying.
        self._managed_pc_options[self.petsc_options_prefix + key] = \
            multigrid_options.option_string(value)

    @property
    def consistent_jacobian(self):
        r"""Jacobian tangent selection: ``False`` | ``True`` | ``"continuation"``.

        Selects the tangent used by :meth:`_jacobian_source` and the solve
        dispatch; the residual is never affected, so the converged solution
        always satisfies the exact constitutive law.

        ``False``
            Differentiate the residual flux *as wrapped* — the effective
            viscosity is frozen, giving a Picard / defect-correction tangent at
            every iteration. The default until 2026-10-05; now an explicit choice.
        ``True`` (default)
            Differentiate through the named quantities of the flux, so the
            tangent captures :math:`\partial\eta/\partial(\nabla v)` (full
            Newton). A COLD start takes one automatic Picard step first
            (``solve(picard=...)`` adjusts it); a warm start takes none. With the
            smooth yield law that is now the model default the yield kink is gone;
            far from the solution a pressure-dependent yield still needs
            ``newton_pressure_coupling`` / ``"continuation"`` (see the
            ``nonlinear-solver`` guide).
        ``"continuation"``
            Picard :math:`\rightarrow` Newton. Blend
            :math:`J(\alpha) = J_{\mathrm{picard}} + \alpha\,(J_{\mathrm{newton}}
            - J_{\mathrm{picard}})` with :math:`\alpha` a ``constants[]``
            parameter set at the start of every iteration from the residual:
            :math:`\alpha` leaves 0 at :math:`F = s\,F_{\mathrm{ref}}` and reaches 1
            at :math:`F = n\,F_{\mathrm{ref}}`, linear in :math:`\log F`, never
            decreasing, with :math:`F_{\mathrm{ref}} = \lVert F(u=0)\rVert`,
            :math:`s` = ``continuation_alpha_start`` (0.1) and :math:`n` =
            ``continuation_newton_at`` (5e-4). One SNES solve, ``l2`` line search
            (``continuation_linesearch``), stopping at ``tolerance`` times
            :math:`F_{\mathrm{ref}}`; a warm start enters the ramp at the
            :math:`\alpha` its residual calls for. Picard locates the basin, Newton
            converges inside it (cf. Spiegelman et al. 2016). :math:`\alpha = 0` is
            bit-identical to Picard while the Newton blocks are finite (the guard of
            :func:`_jacobian_unwrap` keeps them finite at rest), so no recompile is
            needed to switch.

        The Newton flux for a model whose flux has a non-smooth yield kink is
        the model's own smooth law (``constitutive_model.flux_jacobian``) when
        it provides one; otherwise the exact flux with its named quantities as
        graph nodes (``_jacobian_unwrap``). See
        ``docs/developer/design/jacobian-consistent-tangent.md``.

        The consistent tangent is also the matrix the discrete adjoint
        transposes, so an adjoint solve inherits whichever choice is made
        here (see :meth:`adjoint_solve`).

        Raises
        ------
        ValueError
            On assignment of anything other than ``False``, ``True`` or
            ``"continuation"``. Falsy values (``None``, ``0``, ``""``)
            normalize to ``False`` (they already selected the Picard tangent).
            Before validation, any other truthy value (``1``, ``"picard"``,
            ``"Continuation"``) silently selected the full-Newton tangent.
        """
        return self._consistent_jacobian

    @consistent_jacobian.setter
    def consistent_jacobian(self, mode):
        if not mode:
            mode = False
        elif not (mode is True or mode == "continuation"):
            raise ValueError(
                f"consistent_jacobian must be False, True or 'continuation'; "
                f"got {mode!r}")
        previous = getattr(self, "_consistent_jacobian", None)
        self._consistent_jacobian = mode
        if previous is not None and previous != mode:
            # The tangent is compiled into the Jacobian kernel: a change after the
            # first build must recompile it, or the next solve runs the old tangent
            # while the solve report records the new one.
            self._needs_function_rewire = True

    @property
    def newton_pressure_coupling(self):
        """Whether the consistent tangent differentiates the viscosity with respect to
        the pressure (see the constructor comment). A change recompiles the Jacobian."""
        return getattr(self, "_newton_pressure_coupling", True)

    @newton_pressure_coupling.setter
    def newton_pressure_coupling(self, value):
        value = bool(value)
        previous = getattr(self, "_newton_pressure_coupling", None)
        self._newton_pressure_coupling = value
        if previous is not None and previous != value:
            self._needs_function_rewire = True

    @property
    def jit_route(self):
        r"""The JIT route this solver compiles its kernels with: ``"graph"``,
        ``"expanded"``, or ``None`` (default) for the process default
        (``uw.use_jit_route``, else the ``UW_JIT_ROUTE`` environment variable, else
        ``"graph"``).

        ``"graph"`` compiles each named quantity once, as one C temporary, and forms
        the Newton tangent through it by the chain rule. ``"expanded"`` is the JIT
        before #823 tier 2: every named quantity is expanded into one expression,
        differentiated and printed whole. Use it as a fallback and as a reference: if
        a model misbehaves on one route and not the other, the JIT is at fault; if on
        both, look at the model.

        Setting it rebuilds this solver's kernels at the next solve; the solution and
        the warm start are kept.

        Raises
        ------
        ValueError
            On assignment of anything other than ``None``, ``"graph"`` or
            ``"expanded"``.
        """
        return getattr(self, "_jit_route", None)

    @jit_route.setter
    def jit_route(self, route):
        from underworld3.utilities._jitextension import resolve_jit_route

        if route is not None:
            route = resolve_jit_route(route)
        if route != self.jit_route:
            self._jit_route = route
            self._needs_function_rewire = True

    def _jit_route_in_use(self):
        """The route this solver's next build compiles with."""
        from underworld3.utilities._jitextension import resolve_jit_route

        return resolve_jit_route(self.jit_route)

    def _jacobian_source(self, expr, newton_expr=None):
        """Prepare a residual flux for Jacobian differentiation.

        ``expr`` is the exact (Picard) flux; ``newton_expr`` is the consistent
        (Newton) flux to use — when None it is ``_jacobian_unwrap(expr)`` on the
        solver's JIT route (the derivative then captures d(eta)/d(grad v)). The residual itself is never
        passed through here, so the converged solution always satisfies the
        exact constitutive law.

        Returns, by ``consistent_jacobian`` mode:
          * False  -> ``expr``  (frozen viscosity; bit-identical Picard tangent)
          * True   -> ``newton_expr``  (full consistent Newton tangent); once a
            cold start has planned its Picard step (``_picard_blend``), the
            blend below, held at alpha = 1 except during that step
          * "continuation" -> ``expr + alpha*(newton_expr - expr)`` with alpha a
            constants[] parameter ramped 0->1 at solve time. Differentiating
            this gives ``G_picard + alpha*(G_newton - G_picard)`` because alpha
            is constant w.r.t. the unknowns. alpha=0 is bit-identical to Picard
            while ``newton_expr``'s blocks are finite (0 * NaN is NaN).

        No-op for constant viscosity (``newton_expr`` == ``expr``).
        """
        mode = self.consistent_jacobian
        if not mode:
            return expr
        if newton_expr is None:
            # Atoms the constitutive model freezes because they are too costly to
            # differentiate are swapped for its differentiable stand-ins first
            # (its private _tangent_surrogates); applied to the solver's own
            # flux, so the solver's closure terms stay in the tangent.
            surrogates = getattr(getattr(self, "_constitutive_model", None),
                                 "_tangent_surrogates", None) or {}
            source = expr.xreplace(surrogates) if surrogates else expr
            newton_expr = _jacobian_unwrap(source, route=self._jit_route_in_use())
        if mode == "continuation" or (mode is True and getattr(self, "_picard_blend", False)):
            a = self._get_newton_alpha()
            if isinstance(expr, sympy.MatrixBase):
                ne = newton_expr if isinstance(newton_expr, sympy.MatrixBase) \
                    else sympy.Matrix(newton_expr)
                return expr + a * (ne - expr)
            if isinstance(expr, sympy.NDimArray):
                # flatten to scalars first — iterating an N-d Array yields
                # sub-arrays, not elements
                ex = expr.reshape(expr._loop_size)
                ne = sympy.Array(newton_expr).reshape(expr._loop_size)
                return sympy.Array(
                    [e + a * (n - e) for e, n in zip(ex, ne)], expr.shape
                )
            return expr + a * (newton_expr - expr)  # scalar
        return newton_expr

    def _newton_flux(self, exact_F1):
        """Newton (consistent) flux for the bulk ``F1`` Jacobian source.

        When the constitutive model supplies a tangent flux
        (``constitutive_model.flux_jacobian``), it is a DEVIATORIC stress, like
        the model's ``flux``: the solver applies its own closure to it
        (``_flux_closure`` — Stokes: less the mechanical pressure with the
        penalty, plus DEVSS; the thin sheet: the plane-stress trace term times
        the thickness), so the tangent differentiates the same momentum flux as
        the residual with only the model's part exchanged. A solver without a
        closure uses the model flux as its F1, and the tangent flux stands in for
        it directly. Returns ``None`` when there is no tangent flux, so that
        :meth:`_jacobian_source` differentiates the exact flux.

        Before 2026-10-12 the tangent flux replaced the WHOLE F1 (Stokes lost the
        pressure, penalty and DEVSS terms from its tangent), and on vector and
        scalar solvers it was silently ignored: a 2-D Array was flattened with
        ``list()`` (which yields rows) and the error swallowed. See
        ``tests/test_1082_flux_jacobian_closure.py``.
        """
        # The frozen (Picard) path never needs the Newton flux — short-circuit so
        # the (potentially expensive) model.flux_jacobian is not even evaluated,
        # keeping the default assembly allocation-free and bit-identical.
        if not self.consistent_jacobian:
            return None
        cm = getattr(self, "constitutive_model", None)
        smooth = getattr(cm, "flux_jacobian", None) if cm is not None else None
        if smooth is None:
            return None
        closure = getattr(self, "_flux_closure", None)
        if closure is not None:
            smooth = closure(sympy.Matrix(smooth))
        n_exact = int(np.prod(sympy.Array(exact_F1).shape))
        flat = list(sympy.Array(smooth).reshape(n_exact)) \
            if int(np.prod(sympy.Array(smooth).shape)) == n_exact else None
        if flat is None:
            raise ValueError(
                f"constitutive_model.flux_jacobian has shape "
                f"{sympy.Array(smooth).shape}; this solver's flux has shape "
                f"{sympy.Array(exact_F1).shape}")
        shape = sympy.Array(exact_F1).shape
        if isinstance(exact_F1, sympy.MatrixBase):
            composed = sympy.Matrix(shape[0], shape[1], flat)
        else:
            composed = sympy.Array(flat, shape)
        surrogates = getattr(cm, "_tangent_surrogates", None) or {}
        if surrogates:
            composed = composed.xreplace(surrogates)
        # differentiated as the exact flux would be: named quantities unwrapped
        return _jacobian_unwrap(composed, route=self._jit_route_in_use())

    def _get_newton_alpha(self):
        """Lazily construct the Picard->Newton continuation parameter.

        Built on first use (blended Jacobian only) so the plain Picard path
        creates no extra UWexpression. One per solver: expressions are persistent
        containers keyed by NAME, so a shared ``\alpha_{N}`` let one solver's
        warm-up or ramp move another solver's tangent (measured: a second solver's
        lazy creation reset the first one's alpha from 0.7 to 0.0).
        """
        if self._newton_alpha is None:
            self._newton_alpha = expression(
                r"\alpha_{N}", sympy.Float(0.0),
                "Picard->Newton continuation fraction (0=Picard, 1=Newton)",
            )
        return self._newton_alpha

    def _set_newton_alpha(self, value):
        """Set the Picard->Newton continuation fraction and push it to the DS.

        alpha is routed through ``constants[]`` (it appears as a constant atom
        in the blended Jacobian), so this updates the live tangent WITHOUT a JIT
        recompile. Without a blended Jacobian (pure Newton never warmed up, or the
        frozen tangent) alpha is absent from the constants manifest and has no effect.
        """
        self._get_newton_alpha().sym = sympy.Float(value)
        try:
            self._update_constants()
        except Exception:
            # Sanctioned: before the first build there is no DS to push constants to;
            # the value is read when the constants are first packed.
            pass

    def set_custom_mg(self, coarse_meshes, kind="barycentric", verbose=False):
        r"""Drive geometric multigrid with a prolongation we build ourselves.

        Supplies a sequence of (possibly **non-nested**) coarse meshes from which
        a barycentric or RBF prolongation ``P`` is assembled and installed into
        the PCMG via ``PC.setMGInterpolation``; coarse operators are formed by
        Galerkin RAP. This decouples geometric multigrid from a nested
        ``refine()`` hierarchy — it works even when the solver mesh has no
        refinement hierarchy at all.

        Parameters
        ----------
        coarse_meshes : list of Mesh
            Coarsest-first list of coarse meshes (the finest level is the
            solver's own mesh). Need not be nested with the solver mesh.
        kind : {"barycentric", "rbf"}
            Prolongation builder. ``barycentric`` is FE-exact; ``rbf`` is a
            polyharmonic RBF (Shepard-normalised). Default ``barycentric``.
        verbose : bool
            Print the per-level DOF counts at injection.

        Notes
        -----
        Supported both on single-field (scalar / vector) solvers — where the
        prolongation is installed directly on the solver's ``PCMG`` — and on the
        **Stokes velocity block** (the ``fieldsplit_velocity_`` sub-PC), where the
        velocity sub-PC is only reachable once the monolithic Jacobian has been
        assembled; the install there assembles the Jacobian, descends the
        fieldsplit to the velocity sub-PC, and rebuilds it as a fresh ``PCMG``
        driven by our ``P``. Injection happens at solve time (after
        ``setFromOptions`` / nullspace attach) via
        :func:`underworld3.utilities.custom_mg.inject_custom_mg`. See
        :mod:`underworld3.utilities.custom_mg`.

        .. deprecated:: 2026-07
            This is the legacy **serial-only, finest-only-reduction,
            single-field** path; the Stokes velocity-block support described
            above is delivered by :meth:`set_custom_fmg`, which is the
            canonical entry point (parallel-capable, BC-per-level reduction).
        """
        import warnings
        warnings.warn(
            "set_custom_mg is deprecated (legacy serial-only, single-field "
            "custom-MG path); use set_custom_fmg(coarse_meshes, "
            "builder=..., field_id=...) instead",
            DeprecationWarning, stacklevel=2)
        if kind not in ("barycentric", "rbf"):
            raise ValueError("kind must be 'barycentric' or 'rbf'")
        if not coarse_meshes:
            raise ValueError("coarse_meshes must be a non-empty coarsest-first list")
        self._custom_mg = {"coarse_meshes": list(coarse_meshes),
                           "kind": kind, "verbose": verbose}
        self.is_setup = False

    def set_custom_fmg(self, coarse_meshes, *, builder="barycentric",
                       field_id=None, coarse_solve=None, verbose=False):
        r"""Drive geometric multigrid with a prolongation built from
        ``coarse_meshes`` — the canonical custom-MG entry point.

        Registers a BC-per-level reduced hierarchy on the solver so the next
        :meth:`solve` builds and installs it (build-time injection). Works in
        parallel and on the **Stokes velocity block** (pass ``field_id=0`` on a
        saddle-point solver). This supersedes the legacy
        :meth:`set_custom_mg` path (serial-only, finest-only reduction,
        single-field).

        Parameters
        ----------
        coarse_meshes : list of Mesh
            Coarsest-first list of coarse meshes (the finest level is the
            solver's own mesh). They need only carry the same boundary labels
            as the solver's mesh.
        builder : {"barycentric", "rbf"}, default "barycentric"
            Prolongation builder. ``barycentric`` is FE-exact; ``rbf`` is a
            polyharmonic RBF (Shepard-normalised).
        field_id : int, optional
            Target field for a multi-field (saddle-point) solver; ``0`` is the
            Stokes velocity block. ``None`` (default) for single-field solvers.
        coarse_solve : {None, "gamg"}, default None
            The coarse-level solve. ``None`` keeps the gathered LU; ``"gamg"``
            solves the coarse level with GAMG instead, for a coarsest mesh too
            large for every rank to factor (it costs more where both fit).
        verbose : bool, default False
            Print the per-level DOF counts at injection.

        See Also
        --------
        underworld3.utilities.custom_mg.set_custom_fmg : the implementation.
        """
        from underworld3.utilities.custom_mg import set_custom_fmg as _set_custom_fmg
        _set_custom_fmg(self, coarse_meshes, builder=builder,
                        field_id=field_id, coarse_solve=coarse_solve,
                        verbose=verbose)

    def add_update_callback(self, callback):
        r"""Register a callback fired at the start of every nonlinear (SNES) iteration.

        The callback is invoked as ``callback(solver, iteration)``. Immediately
        before the call the current Newton iterate is scattered into the solver's
        field MeshVariables (so the callback can read ``v``, ``p``, ... at the
        current iterate); immediately afterwards the (possibly modified) fields
        are gathered back into the iterate. Typical uses:

        - re-fire an auxiliary solve each iteration — e.g. a Helmholtz/Projection
          smoother that supplies a regularised field the residual depends on
          (gradient-plasticity / shear-band stabilisation);
        - impose a gauge consistently inside the nonlinear solve — e.g. remove the
          mean pressure on a surface so the pressure null space is pinned
          (see :meth:`set_pressure_gauge` on the Stokes solver).

        Callbacks run in registration order. Registering one forces a re-setup so
        the PETSc ``SNESSetUpdate`` hook is attached. With no callbacks registered
        no hook is installed and the solve path is byte-for-byte unchanged.
        """
        self._snes_update_callbacks.append(callback)
        self._needs_function_rewire = True
        return callback

    def _attach_snes_update_hook(self):
        """Attach the SNESSetUpdate dispatcher iff callbacks are registered."""
        if self.snes is not None and self._snes_update_callbacks:
            self.snes.setUpdate(self._dispatch_snes_update)

    def _nondimensional_time(self, time):
        """Return ``time`` as a plain float in solver (non-dimensional) units.

        Pint quantities and UWQuantity values are non-dimensionalised through
        the scaling system; bare numbers pass through unchanged.
        """
        if hasattr(time, 'magnitude') or hasattr(time, '_pint_qty'):
            return float(uw.non_dimensionalise(time))
        return float(time)

    def _scatter_global_to_fields(self, gvec):
        """Scatter the global iterate into the solver's field MeshVariable,
        correct on driven (non-zero Dirichlet) boundaries.

        Single-field solvers (scalar / vector / multi-component) store the whole
        solution in ``self.u`` on ``self.dm``. A plain ``globalToLocal`` leaves a
        field's non-zero Dirichlet (driven) boundary DOFs stale — those are not in
        the global vector; they are imposed on the LOCAL vector by
        ``DMPlexSNESComputeBoundaryFEM``. So a callback reading the field on a
        driven boundary would otherwise see a wrong value. This mirrors the
        post-solve copy-back: globalToLocal -> boundary FEM -> copy into the field.

        Stokes overrides this to split its multi-field DM (see
        ``SNES_Stokes_SaddlePt._scatter_global_to_fields``), as does
        ``SNES_MixedField``, whose fields are separate ``MeshVariable``s.
        """
        cdef DM dm = self.dm
        cdef Vec clvec = self.dm.getLocalVec()
        self.dm.globalToLocal(gvec, clvec)
        ierr = DMPlexSNESComputeBoundaryFEM(dm.dm, <void*>clvec.vec, NULL); CHKERRQ(ierr)
        self.u.vec.array[:] = clvec.array[:]
        self.dm.restoreLocalVec(clvec)

        self.mesh._stale_lvec = True
        base = getattr(self.u, "_base_var", self.u)
        if hasattr(base, "_sync_lvec_to_gvec"):
            base._sync_lvec_to_gvec()
        if hasattr(base, "_canonical_data"):
            base._canonical_data = None

    def _gather_fields_to_global(self, gvec):
        """Gather the solver's field MeshVariable back into the global iterate.

        Single-field default (``localToGlobal`` drops the boundary DOFs, which are
        re-imposed next iteration). Stokes overrides for its multi-field DM.
        """
        self.dm.localToGlobal(self.u.vec, gvec)

    def _refresh_auxiliary_vec(self):
        """Rebuild the mesh auxiliary vector so the residual / nested solves see the
        current field values (callbacks may have changed v, p, or auxiliary fields)."""
        self.mesh.update_lvec()
        self.dm.setAuxiliaryVec(self.mesh.lvec, None)
        self.mesh._verify_integration_rule(getattr(self, "petsc_fe_u", None))

    def _dispatch_snes_update(self, snes, iteration):
        """PETSc SNESSetUpdate hook: sync iterate->fields, run callbacks, sync back.

        The mesh auxiliary vector is refreshed (a) before callbacks, so a callback
        reading v/p (e.g. a Helmholtz/Projection smoother) sees the current iterate,
        and (b) after, so the outer residual sees any fields the callbacks updated.
        """
        gvec = snes.getSolution()
        self._scatter_global_to_fields(gvec)
        self._refresh_auxiliary_vec()
        for callback in self._snes_update_callbacks:
            callback(self, iteration)
        self._gather_fields_to_global(gvec)
        self._refresh_auxiliary_vec()

    @property
    def preconditioner(self):
        """Preconditioner selection for the (velocity) block.

        One of:

        - ``"auto"`` (default) — use geometric Full Multigrid (FMG) when the
          mesh carries a genuine refinement hierarchy
          (``len(mesh.dm_hierarchy) > 1``, i.e. built with ``refinement >= 1``),
          otherwise fall back to algebraic multigrid (GAMG). On a single-field
          (scalar/vector) solver ``"auto"`` keeps GAMG even with a hierarchy —
          the decline is recorded in :attr:`pc_fallbacks`.
        - ``"fmg"`` (alias ``"mg"``) — geometric multigrid. Requires a
          refinement hierarchy; warns and falls back to GAMG if none exists.
          On a single-field solver the native FMG path is unreliable (#276),
          so the request is honoured via custom-P transfers built over the
          same hierarchy (``utilities.custom_mg``) — installed on the live PC
          at the first solve. If that build fails (e.g. a deformed mesh whose
          coarse levels kept reference coordinates), the solve degrades to
          GAMG with a readable :attr:`pc_fallbacks` record. This is a
          *preference*; ``custom_mg.set_custom_fmg`` is the *demand* form and
          raises on failure instead.
        - ``"gamg"`` — force algebraic multigrid (the historical default).

        Geometric multigrid is inherently robust to mesh anisotropy (it is built
        from the geometric refinement hierarchy, not the operator connection
        graph), which makes it the preferred choice on adapted/deformed meshes.
        The hierarchy survives the coordinate-deforming adaptation movers and
        only collapses under a true remesh — in which case ``"auto"``
        transparently reverts to GAMG.

        For Stokes this governs the velocity fieldsplit block; for scalar/vector
        solvers it governs the top-level preconditioner. Other solvers ignore it.
        """
        return self._preconditioner

    @preconditioner.setter
    def preconditioner(self, value):
        choice = str(value).lower()
        if choice == "mg":
            choice = "fmg"
        if choice not in ("auto", "fmg", "gamg"):
            raise ValueError(
                f"preconditioner must be 'auto', 'fmg', or 'gamg' (got {value!r})"
            )
        self._preconditioner = choice
        # A hierarchy cached by an earlier RESOLUTION (the auto/"fmg" install)
        # must not outlive a new explicit choice: auto_inject_custom_mg
        # re-installs solver._custom_mg unconditionally, which would leave a
        # later preconditioner="gamg" unreachable with a clean pc_fallbacks
        # record. A user registration (set_custom_fmg) is a demand and is kept.
        if isinstance(self._custom_mg, dict) and self._custom_mg.get("auto_cached"):
            self._custom_mg = None
        # FAC keys an install left for a solve that never set them up would be read
        # by the route that replaces it: a GAMG level built a composite with no
        # members (PETSc error 73, #1019).
        from underworld3.utilities.custom_mg import _release_fac_keys
        _release_fac_keys(self, force=True)
        # Force a full rebuild so the new option bundle is pushed to PETSc.
        self.is_setup = False

    def _withdraw_block_size_if_not_node_blocked(self, field_name=None, prefix=""):
        """Remove ``mat_block_size`` when the block it describes is not node-blocked.

        The GAMG bundle declares ``mat_block_size`` so that coarsening aggregates
        nodes rather than scalars (#579). ``MatSetFromOptions`` hands that to
        ``PetscLayoutSetBlockSize``, which is a HARD ERROR when a rank's local row
        count is not divisible by it — PETSc does not treat it as a hint it may
        decline:

            Arguments are incompatible
            Local size 67 not compatible with block size 2

        Whether it divides is a property of the particular COMBINATION of
        boundary conditions, not of their kind. Constrained degrees of freedom
        are absent from the field's global section, so on a 3x3 P2 velocity
        field: no velocity BCs gives 98, full vector Dirichlet on every wall
        gives 50, and component-wise free slip gives 70 — all even, all fine —
        while ``(0, 0)`` on one wall with ``(0, None)`` on the other three gives
        67. There is then no node blocking to declare, and asking for one is not
        a lost optimisation but an error.

        The decision is COLLECTIVE. PETSc requires divisibility on every rank,
        and a rank-local decision would leave ranks disagreeing about the
        contents of the options DB.

        Called immediately before ``setFromOptions`` because that is the first
        point at which the field decomposition exists;
        ``_apply_preconditioner_options`` re-pushes the bundle on every build, so
        this has to run on every build too.
        """

        block_size = getattr(self, "_pc_block_size", 1)
        if block_size <= 1:
            return

        names, isets, _ = self.dm.createFieldDecomposition()
        names = list(names)
        if field_name is None:
            if len(names) != 1:
                return
            field_name = names[0]
        elif field_name not in names:
            return

        local = isets[names.index(field_name)].getLocalSize()

        from mpi4py import MPI

        divides = self.dm.comm.tompi4py().allreduce(
            local % block_size == 0, op=MPI.LAND
        )
        if divides:
            return

        key = f"{self.petsc_options_prefix}{prefix}mat_block_size"
        options = PETSc.Options()
        if key in options:
            options.delValue(key)

        self._pc_block_size_withdrawn = (field_name, block_size, local)

    def _apply_preconditioner_options(self):
        """Push the PETSc option bundle implied by ``self.preconditioner``.

        Called from ``_build`` so that ``"auto"`` re-resolves against the
        *current* mesh — e.g. after a remesh that collapses the refinement
        hierarchy. Solvers opt in by setting ``self._pc_option_prefix`` (``""``
        or ``"fieldsplit_velocity_"``); the default (None) makes this a no-op.
        """
        prefix = self._pc_option_prefix
        if prefix is None:
            return
        # Every path from here is a resolution decision, including "the user owns
        # these options, leave them alone".
        self._pc_resolved = True
        # Fresh resolution => fresh fallback record (same staleness rule as
        # _pc_resolved). Solve-time sites re-record after this. The custom-P
        # reroute request is re-derived below for the same reason (a remesh
        # can collapse the hierarchy it depends on).
        self._pc_fallbacks.clear()
        self._pc_single_field_geo_requested = False

        opts = self.petsc_options

        # The mesh is the source of truth for hierarchy depth: the solver's own
        # dm_hierarchy is a clone of it and may not be populated this early.
        n_levels = len(getattr(self.mesh, "dm_hierarchy", []) or [])

        if self._preconditioner == "auto":
            # Auto mode is deliberately conservative: it only ever *adds*
            # geometric multigrid, never rewrites an existing GAMG/other
            # configuration (internal utility solvers — mesh smoothing, OT,
            # projections — set their own carefully tuned pc options that must
            # be left intact).
            if self._pc_user_override:
                # User/harness owns the PC options — never re-apply our bundle,
                # even across remesh rebuilds (see _pc_user_override init note).
                return
            current = opts.getString(f"{prefix}pc_type")
            if current and current != self._pc_managed_value:
                # Preconditioner was set explicitly elsewhere — respect it, and
                # latch so later rebuilds keep respecting it.
                self._pc_user_override = True
                self._pc_managed_value = current
                return
            if n_levels > 1:
                want_fmg = True
            else:
                # No hierarchy. Only act to revert a previous FMG upgrade of
                # ours (e.g. after a remesh collapsed the hierarchy); otherwise
                # leave the existing default/tuned options untouched.
                if self._pc_managed_value != "mg":
                    return
                want_fmg = False
        elif self._preconditioner == "fmg":
            want_fmg = n_levels > 1
        else:  # "gamg" — explicit, always applied
            want_fmg = False

        # Native geometric FMG relies on DMCreateInjection between the refined
        # DMPlex levels. For a **single-field** (scalar / vector) discretisation
        # this is fragile: whether PETSc can build the injection depends on the
        # geometry×element-degree×refinement combination, and it fails at solve
        # time with err62 "Could not locate matching functional for injection"
        # on the common curved-shell cases (issue #276) as well as some flat
        # high-degree ones. The Stokes velocity sub-block (prefix
        # "fieldsplit_velocity_") is the validated, robust native-FMG path for a
        # P2 velocity; a velocity of degree 3 or more cannot take it either, and
        # is gated below (#821). So a single-field solver never routes to NATIVE
        # FMG. Two routes instead (#478):
        #  * explicit `preconditioner="fmg"` is honoured via custom-P transfers
        #    over the mesh's own dm_hierarchy (no DMCreateInjection anywhere, so
        #    the err62 failure mode cannot arise). The options DB deliberately
        #    keeps GAMG as the safe base configuration — the custom-P PCMG is
        #    installed on the LIVE PC at the first solve (auto_inject_custom_mg
        #    -> custom_mg.build_transfers, requested-native source), the same
        #    shape the adapt-child pickup uses. If the transfer build fails, the
        #    solve degrades to that GAMG base, recorded in `pc_fallbacks`.
        #  * "auto" keeps GAMG (a default change needs its own validation
        #    campaign, per #478) — the decline is recorded, never warned.
        # `set_custom_fmg` remains the DEMAND form (raises on failure);
        # `preconditioner="fmg"` is a PREFERENCE (degrades, loudly and readably).
        if want_fmg and prefix == "":
            if self._preconditioner == "fmg":
                self._pc_single_field_geo_requested = True
                self._record_pc_fallback(
                    "single_field_gate",
                    requested="native geometric FMG (preconditioner='fmg')",
                    installed="custom-P geometric MG (resolved at first solve)",
                    reason="declined",
                    detail="native single-field FMG needs DMCreateInjection, "
                           "which PETSc cannot reliably build on a refined "
                           "DMPlex (#276); the request is honoured via custom-P "
                           "transfers over the mesh hierarchy instead, degrading "
                           "to GAMG (recorded) if the transfer build fails")
            else:
                # "auto" declines silently by design (never a new warning) —
                # but the decline is the direction that matters (#484), so it
                # is on the record.
                self._record_pc_fallback(
                    "single_field_gate",
                    requested="geometric FMG (preconditioner='auto', hierarchy present)",
                    installed="gamg",
                    reason="declined",
                    detail="single-field native FMG is fragile (#276); "
                           "auto never routes there")
            want_fmg = False

        # PETSc cannot inject a Lagrange space of degree 3 or more between the
        # levels of a refined DMPlex: DMCreateInjection fails with error 62 ("Could
        # not locate matching functional for injection") on simplices and quads,
        # whatever the node placement, so a P3 velocity on the native route failed
        # at its first solve (#821). The custom-P transfers need no injection and
        # converge on the same hierarchy, so a P3+ velocity takes them, as an
        # explicit single-field "fmg" does: GAMG stays the base configuration, the
        # custom-P PCMG is installed at the first solve, and a failed transfer
        # build degrades to GAMG, recorded. This is not a new default for any
        # discretisation that worked: the native route raised for these.
        velocity_degree = getattr(getattr(self, "u", None), "degree", 0) or 0
        if want_fmg and prefix == "fieldsplit_velocity_" and velocity_degree >= 3:
            self._pc_single_field_geo_requested = True
            # an explicit set_custom_fmg already owns the block: nothing was declined
            if getattr(self, "_custom_mg", None) is None:
                self._record_pc_fallback(
                  "high_degree_velocity_gate",
                  requested=f"native geometric FMG (preconditioner={self._preconditioner!r})",
                  installed="custom-P geometric MG (resolved at first solve)",
                  reason="declined",
                  detail=f"native FMG needs DMCreateInjection, which PETSc cannot build "
                         f"for a degree-{velocity_degree} velocity on a refined DMPlex "
                         f"(#821); the velocity block takes custom-P transfers over the "
                         f"mesh hierarchy instead, degrading to GAMG (recorded) if the "
                         f"transfer build fails")
            want_fmg = False

        # The option VALUES live in utilities.multigrid_options, which is the
        # single owner shared with the custom-P routes (custom_mg, rotated_bc) —
        # the routes are the same preconditioner reached three ways and must not
        # be configured from three places (#468). Coarse solve: the native
        # hierarchy is not rotated, so its coarse operator carries no inherited
        # null space and redundant+LU is right here.
        # `_managed_pc_options` makes the bundle respect a key the USER set while
        # still managing the ones they left alone. Before this, the bundle was
        # applied wholesale on every rebuild and the only escape was the
        # `_pc_user_override` latch above — which keys on `pc_type` ALONE, so a user
        # who set (say) `mg_levels_ksp_max_it` had it silently discarded unless they
        # also set `pc_type` to the value it already had. Explicit
        # `preconditioner="fmg"` was worse: it skips the latch entirely, so the
        # clearer the request the less control it carried.
        if want_fmg:
            multigrid_options.geometric_mg_bundle(
                smoother=self._mg_smoother_variant).apply(
                    PETSc.Options(), self.petsc_options_prefix + prefix,
                    owned=self._managed_pc_options)
            self._pc_managed_value = "mg"
        else:
            if self._preconditioner == "fmg" and n_levels <= 1:
                self._record_pc_fallback(
                    "no_hierarchy",
                    requested="geometric FMG (preconditioner='fmg')",
                    installed="gamg",
                    reason="unavailable",
                    detail="the mesh has no refinement hierarchy; build it with "
                           "refinement >= 1 to enable geometric multigrid")
                if uw.mpi.rank == 0:
                    import warnings
                    warnings.warn(
                        f"[{self.name}] preconditioner='fmg' requested but the mesh "
                        f"has no refinement hierarchy; falling back to GAMG. Build the "
                        f"mesh with refinement >= 1 to enable geometric multigrid.",
                        stacklevel=2,
                    )
            multigrid_options.gamg_bundle(
                block_size=self._pc_block_size).apply(
                    PETSc.Options(), self.petsc_options_prefix + prefix,
                    owned=self._managed_pc_options)
            self._pc_managed_value = "gamg"

    def _enforce_galerkin_for_geometric_mg(self):
        """Geometric multigrid in UW3 REQUIRES Galerkin (RAP) coarse operators.

        UW3 installs no residual/Jacobian callbacks on the coarse DMs of the
        refinement hierarchy, so PETSc cannot re-discretise the operator there.
        With Galerkin RAP the coarse operators are assembled as R*A*P from the
        fine operator and the coarse DMs are used only for interpolation — which
        is the only mode that works. If ``pc_type=mg`` is selected on a block we
        manage but Galerkin is unset (or explicitly ``none``), PETSc instead
        tries to build coarse operators itself and fails cryptically: PETSc
        error 73 ("KSPSetDM without ComputeOperators") in serial, or
        ``DMCoarsen -> DMAdaptMetric -> ParMmg`` (which is 3D-only) in parallel.

        So rather than let users trip those, force ``pc_mg_galerkin=both``
        whenever a managed block uses geometric MG, regardless of who selected
        it (user, harness, or our own auto/fmg bundle). A bare ``=None`` flag
        already engages RAP (reads back as ``''`` but is *present*); only a
        genuinely-unset or ``none`` value is overridden.
        """
        prefix = self._pc_option_prefix
        if prefix is None:
            return
        opts = self.petsc_options
        if opts.getString(f"{prefix}pc_type") != "mg":
            return
        gkey = f"{prefix}pc_mg_galerkin"
        if (not opts.hasName(gkey)) or opts.getString(gkey) == "none":
            self._record_pc_fallback(
                "galerkin_forced",
                requested=f"{gkey} unset (or 'none')",
                installed="both",
                reason="forced",
                detail="UW3 installs no coarse-DM operator callbacks, so "
                       "geometric MG requires Galerkin RAP coarse operators")
            if uw.mpi.rank == 0:
                import warnings
                warnings.warn(
                    f"[{self.name}] geometric multigrid (pc_type=mg) requires "
                    f"Galerkin coarse operators in UW3 — forcing {gkey}=both. "
                    f"(UW3 installs no coarse-DM operator callbacks, so coarse "
                    f"re-discretisation is unsupported and fails as PETSc error "
                    f"73 / ParMmg.)",
                    stacklevel=2,
                )
            opts[gkey] = "both"

    def _refresh_nitsche_terms(self):
        """Rebuild each Nitsche condition's boundary terms from the model as it is now.

        ``add_nitsche_bc`` builds the terms when it is called and keeps the
        builder; the solver calls this when it builds its pointwise functions,
        so the boundary traction and penalty read the flux and ``K`` the volume
        reads. A viscoelastic model is elastic only once its step is set, which
        a solve does after the condition was added (#1391). A model whose flux
        has not changed gives the same expressions, so the same kernels. The
        traction is the model's flux only: a grad-div penalty or a DEVSS term
        in the volume flux is not in it.
        """
        for index, bc in enumerate(self.natural_bcs):
            if bc.type != "nitsche":
                continue
            fn_f, fn_F, fn_p = bc.fns["nitsche_terms"]()
            self.natural_bcs[index] = bc._replace(fn_f=fn_f, fn_F=fn_F, fn_p=fn_p)

    def _boundary_jacobian_block(self, boundary_residual, row, column):
        """G0/G1 derivatives of a boundary residual row w.r.t. one column field.

        Only the value (G0) and gradient (G1) derivatives are needed: a natural
        condition contributes a surface term to the residual, and PETSc builds the
        boundary weak form from those two blocks.
        """
        row_components = self._field_components[row]
        column_components = self._field_components[column]
        dim = self.mesh.dim
        f0_jac = sympy.Array(
            self._jacobian_source(sympy.Array(boundary_residual))
        ).reshape(row_components)
        variable = self.mixed_fields[column]
        if column_components == 1:
            values = [variable.sym[0]]
        else:
            values = [variable.sym[0, component] for component in range(column_components)]
        coordinates = list(self.mesh.CoordinateSystem.N)
        gradients = [
            [diff_wrt_field(values[component], coordinates[direction]) for direction in range(dim)]
            for component in range(column_components)
        ]
        G0 = sympy.zeros(row_components, column_components)
        G1 = sympy.zeros(row_components * column_components, dim)
        for gc in range(column_components):
            dF0_dU = diff_wrt_field(
                sympy.Array([f0_jac[fc] for fc in range(row_components)]), values[gc]
            )
            for fc in range(row_components):
                G0[fc, gc] = dF0_dU[fc]
                for dg in range(dim):
                    dF0_dL = diff_wrt_field(sympy.Array([f0_jac[fc]]), gradients[gc][dg])
                    G1[fc * column_components + gc, dg] = dF0_dL[0]
        return (sympy.ImmutableDenseMatrix(G0), sympy.ImmutableDenseMatrix(G1))

    def _input_expressions(self):
        """The solver's own inputs as sympy expressions: the body force, the
        natural boundary values and the constitutive parameters."""
        exprs = []

        if hasattr(self, 'bodyforce') and self.bodyforce is not None:
            if hasattr(self.bodyforce, 'atoms'):
                exprs.append(self.bodyforce)

        for bc in getattr(self, 'natural_bcs', []):
            for attr in ('fn_f', 'fn_F', 'fn_p'):
                fn = getattr(bc, attr, None)
                if fn is not None and hasattr(fn, 'atoms'):
                    exprs.append(fn)

        if hasattr(self, '_constitutive_model') and self._constitutive_model is not None:
            cm = self._constitutive_model
            # Check parameter expressions rather than cm.flux — the flux
            # property triggers tensor contraction which can fail for
            # some model/solver combinations before setup is complete.
            if hasattr(cm, 'Parameters'):
                for attr_name in dir(cm.Parameters):
                    if attr_name.startswith('_'):
                        continue
                    try:
                        val = getattr(cm.Parameters, attr_name)
                        if hasattr(val, 'atoms'):
                            exprs.append(val)
                    except (AttributeError, TypeError):
                        pass
        return exprs

    def _refuse_dimensional_function_arguments(self):
        """In a model with reference quantities, refuse a function of a
        dimensional argument (``sin(pi*x)``, ``exp(eta1)``) anywhere in the
        solver's inputs: the body force, the source term, the boundary values
        and the constitutive parameters. Run at every solve, so a named
        expression reassigned after it was set is checked too. The same on
        every rank: the inputs are."""
        from underworld3.function import functions_unit_system as _fus

        if _fus._internal_resampling_depth or not uw.get_default_model().has_units():
            return
        exprs = self._input_expressions()
        f = getattr(self, "f", None) if hasattr(type(self), "f") else None
        if hasattr(f, "atoms"):
            exprs.append(f)
        for bc in getattr(self, "essential_bcs", []):
            fn = getattr(bc, "fn", None)
            if hasattr(fn, "atoms"):
                exprs.append(fn)
        for expr in exprs:
            _fus._refuse_dimensional_function_argument(expr, where=f"{type(self).__name__}.solve")

    def _check_expression_meshes(self):
        """Check that all MeshVariable symbols in solver expressions
        belong to this solver's mesh.

        Raises a clear error if variables from a different mesh are
        found, rather than letting the JIT fail with a cryptic message.
        Runs on every solve, collectively; it also refuses a swarm proxy that
        can never be refreshed and is behind its particles (#1398).
        """
        from underworld3.function.expressions import extract_meshes

        solver_mesh = self.mesh
        exprs = self._input_expressions()

        # Extract all meshes from all expressions
        foreign_meshes = set()
        for expr in exprs:
            meshes = extract_meshes(expr)
            for m in meshes:
                if m is not solver_mesh:
                    foreign_meshes.add(m)

        if foreign_meshes:
            raise ValueError(
                f"Solver expressions contain MeshVariable symbols from "
                f"{len(foreign_meshes)} foreign mesh(es). All variables in "
                f"a solver expression must belong to the solver's mesh. "
                f"Use var.copy_into() to transfer data before building expressions."
            )

        # A swarm proxy these expressions read that can never be refreshed
        # and is behind its particles (its swarm or variable gone) would be
        # solved with silently; refused on every rank together (#1398).
        from underworld3.swarm import _meshvars_read_by, _refuse_proxies_never_refreshed
        _refuse_proxies_never_refreshed(_meshvars_read_by(exprs))


        return

    @property
    def is_setup(self):
        """True when the solver's PETSc DM/DS/SNES state is consistent with
        the current settings.

        Backed by three fine-grained flags:

        - ``_needs_dm_rebuild``       — mesh or field layout changed
        - ``_needs_bc_reregister``    — boundary conditions changed
        - ``_needs_function_rewire``  — only pointwise functions changed

        Assigning ``self.is_setup = False`` pessimistically raises all three
        (safe default — forces full DM teardown on next _build). Assigning
        ``True`` clears all three.

        Narrower opt-in: directly assign ``_needs_function_rewire = True`` when
        only F0/F1/Jacobian pointwise functions changed (constitutive model or
        time-derivative manager swap). _build() uses the in-place
        PetscDSSetResidual/SetJacobian path for that case, skipping DM/SNES
        teardown entirely.
        """
        return not (
            self._needs_dm_rebuild
            or self._needs_bc_reregister
            or self._needs_function_rewire
        )

    @is_setup.setter
    def is_setup(self, value):
        if value:
            self._needs_dm_rebuild = False
            self._needs_bc_reregister = False
            self._needs_function_rewire = False
            self._adjoint_kernel_installed = False
            self._form_facts = None     # forms (re)built: cached symbolic facts are stale
        else:
            self._needs_dm_rebuild = True
            self._needs_bc_reregister = True
            self._needs_function_rewire = True
            # A structural invalidation (mesh change / adaptivity / mesh-mover /
            # explicit _force_setup) means any stored solution no longer matches
            # the operators — drop the warm-start claim so the next solve()
            # cold-starts rather than warming off a stale iterate. Coefficient-only
            # updates (new viscosity, δ, BC values, time step) route through
            # _update_constants / a direct _needs_function_rewire and keep
            # has_solution, so continuation and time-stepping warm-start correctly.
            self._has_solution = False

    @property
    def state(self):
        """What the last solve left on this solver that steers the next one,
        as a :class:`~underworld3.checkpoint.state.SolverStepState`."""
        from underworld3.checkpoint.state import SolverStepState
        return SolverStepState(has_solution=bool(self._has_solution))

    @state.setter
    def state(self, s):
        """Put the solver back as a snapshot captured it. The preconditioner's
        setup (and the rotated free-slip workspace) is discarded too, so the
        next solve runs as it would in a run started cold from the restored
        fields."""
        self._has_solution = bool(s.has_solution)
        # The adjoint's verdict follows the restored state, not whatever ran
        # before the restore: a snapshot without a solution admits no adjoint
        # until a solve converges (TranscriptAdjoint replays, so it re-records).
        self._last_solve_converged = bool(s.has_solution)
        self._reset_preconditioner()
        # the rotated free-slip path solves with its own cached operator and
        # preconditioner, and a hint that licenses a shortcut on the next solve
        self._reset_rotated_solver_cache()

    def _reset_preconditioner(self):
        """Discard the preconditioner's setup so the next solve builds it afresh.

        A preconditioner can carry history of its own between solves: an
        algebraic multigrid keeps the hierarchy and smoother eigenvalue
        estimates it built on earlier operators. None of it is model state,
        so a snapshot cannot hold it; discarding it on restore makes the
        solves that follow a restore the same as those of a run started cold
        from the same state, whatever was solved in between.
        """
        if self.snes is None:
            return
        _discard_preconditioner_setup(self.snes.getKSP().getPC())

    @property
    def has_solution(self):
        """``True`` when the solver holds a converged solution usable as a warm start.

        Set ``True`` only after a solve whose SNES reported a converged reason
        (``> 0``); ``False`` initially, after a diverged solve, and after any
        structural rebuild (mesh change / adaptivity / mesh-mover / explicit
        ``_force_setup`` — the ``is_setup = False`` invalidation hook). It
        survives coefficient changes (viscosity, yield softness :math:`\\delta`,
        boundary-condition *values*, time step) so parameter continuation and
        time-stepping warm-start correctly.

        Read-only status flag. Because a diverged solve leaves
        ``has_solution == False``, the next :meth:`solve` automatically
        cold-starts (Picard warm-up) rather than warming off a corrupted iterate.

        See :doc:`nonlinear-solver-homotopy-warmstart` (Layer 1).
        """
        return self._has_solution

    def _plan_picard_warmup(self, picard, zero_init_guess, own_loop=False, staged_loop=False,
                            own_loop_cold_step=False):
        """Decide this solve's Picard warm-up (Layer 1). Every solver class calls this
        from ``solve()`` before ``_build``.

        Arms ``self._pending_picard``, the number of frozen-tangent steps
        :meth:`_snes_solve_with_retries` takes before Newton (inside the solve's
        update hooks, wall-clock guard, iteration cap and report), and resets the
        per-solve records. By :attr:`consistent_jacobian`:

        * ``True``: ``picard`` Picard steps, then Newton. A cold start takes ONE
          automatically, except for a ``ksponly`` solve and a flux whose coefficient
          does not depend on the unknowns. ``picard < 0`` forbids it. The first
          warm-up compiles the Jacobian in the blended form
          ``J_p + alpha (J_n - J_p)`` (one rewire; sticky). A solver that runs its
          own loop (``own_loop``: rotated free-slip, fault contact) gets the count
          in ``self._own_loop_picard`` and stages it itself; the cold start's
          automatic step is in that count only with ``own_loop_cold_step`` (the
          Stokes saddle point), otherwise only an explicit ``picard`` is.
        * ``"continuation"``: ``picard`` holds alpha = 0 for the first ``picard``
          iterations of the ramp.
        * ``False``: every iteration already is a Picard step.

        ``staged_loop``: the solver's own loop stages Picard then Newton itself
        (rotated free-slip, fault contact: ``rotated_bc.solve_rotated_freeslip``); a
        warm-up under ``True`` then only compiles the blended Jacobian for it to
        stage with.
        """
        picard = int(picard or 0)
        # A solve is starting: until it records its own verdict, there is no
        # converged state to take an adjoint about. Without this a solve that
        # raises left the previous solve's True standing (measured: a gradient
        # 15.5x off FD accepted). Every solver family calls this before _build.
        self._last_solve_converged = False
        self._picard_stages = None
        self._picard_warmup_record = None
        self._pending_picard = 0
        self._warned_this_solve = set()
        self._continuation_min_picard = 0
        self._continuation_stages = None      # never report a previous solve's stages
        self._own_loop_picard = max(picard, 0)
        mode = self.consistent_jacobian
        if mode == "continuation":
            self._continuation_min_picard = max(picard, 0)
            return
        if mode is not True:
            return
        if own_loop and not own_loop_cold_step:
            # A loop that takes only an explicit count (the vector solvers' rotated
            # path): no cold-start rule, and so no linearity test, whose probe reads
            # attributes such as a sheet's lazily built diagnostic pressure
            self._own_loop_picard = max(picard, 0)
            if staged_loop and picard > 0 and not self._picard_blend:
                self._picard_blend = True
                self._needs_function_rewire = True
            return
        # Cheapest test first: warm solves (every time step after the first) stop at
        # zero_init_guess / the norm and never reach the symbolic linearity test.
        if (picard == 0 and (zero_init_guess or self._solution_is_trivially_zero())
                and not self._snes_is_linear() and not self._flux_is_linear_in_unknowns()):
            picard = 1
        if own_loop:
            # The Stokes loop takes the cold-start rule's count and stages it itself
            self._own_loop_picard = max(picard, 0)
            if staged_loop and picard > 0 and not self._picard_blend:
                self._picard_blend = True
                self._needs_function_rewire = True
            return
        if picard <= 0:
            return
        self._pending_picard = picard
        if not self._picard_blend:
            self._picard_blend = True
            self._needs_function_rewire = True     # recompile J in the blended form

    def _form_fact(self, key, compute):
        """A symbolic fact about the solver's forms, cached until they can have changed.

        Recomputed whenever a rewire is pending or the solver is not set up (a
        constitutive-parameter change sets ``_needs_function_rewire``; a new model or
        new terms clear ``is_setup``), and dropped wherever ``_build`` consumes a
        rewire or completes a setup — a warm solve's plan never reads the cache, so
        without the drop the read after the build saw the facts from before the change
        (measured: a viscous model switched to Drucker-Prager recorded
        ``pressure_in_rheology=False`` and fired no warning). The facts cached here (flux linearity, pressure in the rheology) cost a
        symbolic unwrap-and-differentiate — measured 3.7 s per call on a 16x8 VEP box —
        which a time step must not pay on every warm solve.
        """
        facts = getattr(self, "_form_facts", None)
        if (facts is None or getattr(self, "_needs_function_rewire", False)
                or not getattr(self, "is_setup", False)):
            facts = self._form_facts = {}
        if key not in facts:
            facts[key] = compute()
        return facts[key]

    def _flux_is_linear_in_unknowns(self):
        """True when the residual flux's coefficient does not depend on the unknowns
        (cached: see :meth:`_form_fact`).

        The frozen and consistent tangents then coincide, so the automatic cold-start
        Picard step would be a second linear solve of the same operator for nothing
        (and, through the blended kernel it compiles, a different code path — measured:
        it diverged a linear constrained Stokes solve that Newton and Picard each solve
        in one iteration). Test, on the WRAPPED flux: the coefficient is
        unknown-dependent if any named sub-expression in it (the viscosity, the yield
        stress) reaches an unknown — velocity, gradient or pressure symbol — searched
        by :func:`_reaches` rather than unwrapped (see there for why), or if the flux
        differentiated by a gradient symbol still carries an unknown at top level. A
        spatially varying coefficient passes as linear, as it should. Scope: the flux F1 by the
        gradient only — a nonlinear F0 (source) term, or F1 = grad u + b(u), reads as
        linear here; that is what the guard needs (the warm-up changes the TANGENT of
        the flux) but not a general linearity test.
        """
        return self._form_fact("flux_linear", self._compute_flux_linearity)

    def _compute_flux_linearity(self):
        try:
            F1 = getattr(self, "F1", None)
            if F1 is None:
                return False
            unknowns = set()
            u = getattr(self, "u", None)
            if u is not None:
                unknowns.update(sympy.Matrix(u.sym))
            L = getattr(getattr(self, "Unknowns", None), "L", None)
            if L is not None:
                unknowns.update(sympy.Matrix(L))
            p = getattr(self, "p", None)
            if p is not None:
                unknowns.update(sympy.Matrix(p.sym))
            grads = list(sympy.Matrix(L)) if L is not None else []
            if not unknowns or not grads:
                return False
            # The WRAPPED flux: its named sub-expressions (the viscosity, the yield
            # stress) are atoms here, so this is small. (1) Any named sub-expression that
            # reaches an unknown makes the coefficient unknown-dependent; (2) the top
            # level, differentiated by each gradient symbol, must carry no unknown.
            from underworld3.function.expressions import UWexpression
            flux = sympy.Array(F1.sym)
            named = [a for a in flux.atoms(sympy.Symbol) if isinstance(a, UWexpression)]
            if any(_reaches(a, unknowns) for a in named):
                return False
            for g in grads:
                d = sympy.Array(diff_wrt_field(flux, g))
                if any(sympy.sympify(e).has(*unknowns) for e in sympy.flatten(d.tolist())):
                    return False
            return True
        except Exception:
            # Sanctioned: a flux we cannot analyse is treated as nonlinear, so the cold
            # start keeps the documented Layer-1 Picard step.
            return False

    def _snes_is_linear(self):
        """True when the configured SNES type is ``ksponly`` (a linear solve).

        A linear solve takes no automatic Picard step: the frozen and consistent
        tangents coincide, and under Eisenstat-Walker the extra step only loosens the
        first linear tolerance (measured on the spherical-shell Nitsche response: 12%
        error with the step, 2% without — PR #716's finding, re-applied here).
        """
        try:
            opts = self.petsc_options
            return opts.hasName("snes_type") and opts.getString("snes_type") == "ksponly"
        except Exception:
            # Sanctioned: an options database we cannot read means "not ksponly" — the
            # nonlinear default, under which the automatic Picard step is the rule
            return False

    def _solution_is_trivially_zero(self):
        """True when the solution field is still identically zero.

        The design's *secondary* cold signal: a solver may be told to warm-start
        (``zero_init_guess=False``) while its solution variable has never been
        written, which is a cold start in everything but name. It matters because a
        viscoplastic tangent is undefined there — the plastic viscosity is
        :math:`\\tau_y / (2\\dot\\varepsilon_{II})`, so at :math:`v = 0` the
        *residual* is finite (the soft-min carries the infinite plastic branch to
        the viscous one) but its derivative is not, and assembling the consistent
        tangent produces NaN.

        Collective and rank-uniform: ``u.vec`` is the variable's LOCAL (sequential)
        vector, so its norm differs between ranks, and the verdict decides a rewire and
        an extra ``snes.solve`` — a rank-dependent answer hangs the job (measured at
        np=2: one rank took the warm-up, the other did not). Each rank tests its own
        entries and the answer is reduced over all of them.
        """
        u = getattr(self, "u", None)
        if u is None:
            return False
        from mpi4py import MPI
        local_nonzero = int(bool(np.any(np.asarray(u.vec.array) != 0.0)))
        return not bool(uw.mpi.comm.allreduce(local_nonzero, op=MPI.MAX))

    def _resolve_zero_init_guess(self, zero_init_guess):
        """Resolve the tri-state ``zero_init_guess`` argument of ``solve()``.

        ``None`` (the default) auto-detects: cold when the solver holds no converged
        solution, warm when it does. Detection is safe by construction — guessing
        *cold* when a solution was in fact available costs one extra iteration from a
        good starting point, while the harmful direction (warming off stale field data
        after a remesh or a diverged solve) cannot happen, because
        :attr:`has_solution` is cleared by both.

        ``True`` forces a fresh start (discard any solution); ``False`` insists on
        warming from the current field values.
        """
        if zero_init_guess is None:
            return not self.has_solution
        return bool(zero_init_guess)

    def _solve_yield_homotopy(self, homotopy_options=None, verbose=False,
                              solve_kwargs=None):
        """Run ``solve(homotopy=True)``: a multi-solve δ-continuation on the yield law.

        The constitutive model advertises the homotopy (``supports_yield_homotopy``)
        and describes it (``_yield_homotopy_control()``: how to set δ, and which
        tangent to pair with it); the continuation driver marches δ from a large,
        benign value down to the sharp yield surface, warm-starting each step from the
        previous converged solution. See
        :func:`~underworld3.systems.yield_continuation.yield_continuation` and
        :doc:`nonlinear-solver-homotopy-warmstart` (Layer 2).
        """
        cm = self.constitutive_model
        if cm is None or not getattr(cm, "supports_yield_homotopy", False):
            raise TypeError(
                f"solve(homotopy=True) needs a constitutive model with a yield law to "
                f"sharpen, but {type(cm).__name__ if cm is not None else None} does not "
                f"advertise supports_yield_homotopy. Use a viscoplastic (or VEP) model, "
                f"or solve without homotopy."
            )
        from underworld3.systems.yield_continuation import yield_continuation
        # The march's own options win: an explicit homotopy_options["verbose"] is a
        # deliberate choice about the march, distinct from the solve's verbosity.
        options = dict(homotopy_options or {})
        options.setdefault("verbose", verbose)
        return yield_continuation(self, solve_kwargs=solve_kwargs, **options)

    def _record_convergence_status(self, converged=None):
        """Refresh :attr:`has_solution` from the just-completed solve.

        Called at the end of every ``solve()``. With ``converged`` unset the
        status is read from the SNES converged reason (``> 0`` ⇒ converged);
        the rotated free-slip path, which runs its own KSP loop rather than
        driving ``self.snes``, passes the flag from its result dict.
        """
        if converged is None:
            converged = self.snes is not None and self.snes.getConvergedReason() > 0
        self._has_solution = bool(converged)
        # The verdict of the last solve itself, kept apart from has_solution: a
        # rebuild clears has_solution (the warm-start claim) but does not make
        # the solve that ran converge or not. adjoint_solve reads this (#804).
        self._last_solve_converged = bool(converged)

    class _Unknowns:
        """
        Manager for solver unknown variables and derived quantities.

        This class manages the primary unknown variable (e.g., velocity, temperature)
        and provides automatic computation of derived quantities like velocity gradients,
        strain rates, and vorticity.

        Attributes
        ----------
        u : MeshVariable
            The primary unknown variable being solved for.
        DuDt : SemiLagrangian_DDt, optional
            Time derivative manager for advection-diffusion problems.
        DFDt : SemiLagrangian_DDt, optional
            Flux time derivative manager for viscoelastic problems.
        L : sympy.Matrix
            Velocity gradient tensor :math:`L_{ij} = \\partial u_i / \\partial x_j`.
        E : sympy.Matrix
            Strain rate tensor :math:`E = (L + L^T) / 2` (symmetric part of L).
        W : sympy.Matrix
            Vorticity tensor :math:`W = (L - L^T) / 2` (antisymmetric part of L).
        Einv2 : sympy.Expr
            Second invariant of strain rate :math:`\\sqrt{E_{ij} E_{ij} / 2}`.
        """

        def __init__(inner_self, _owning_solver):
            inner_self._owning_solver = _owning_solver
            inner_self._u = None
            inner_self._DuDt = None
            inner_self._DFDt = None

            inner_self._L = None
            inner_self._E = None
            inner_self._W = None
            inner_self._Einv2 = None

            return

        ## properties

        @property
        def u(inner_self):
            """Primary unknown variable (MeshVariable) being solved for."""
            return inner_self._u

        @u.setter
        def u(inner_self, new_u):

            if new_u is not None:
                inner_self._u = new_u
                inner_self._L = new_u.sym.jacobian(new_u.mesh.CoordinateSystem.N)

                # can build suitable E and W operators of the unknowns
                if inner_self._L.is_square:
                    inner_self._E = (inner_self._L + inner_self._L.T) / 2
                    inner_self._W = (inner_self._L - inner_self._L.T) / 2

                    inner_self._Einv2 = sympy.sqrt((sympy.Matrix(inner_self._E) ** 2).trace() / 2)

                inner_self._owning_solver.is_setup = False
            return

        @property
        def DuDt(inner_self):
            """Time derivative manager for the unknown variable (advection-diffusion)."""
            return inner_self._DuDt

        @DuDt.setter
        def DuDt(inner_self, new_DuDt):
            inner_self._DuDt = new_DuDt
            # Time-derivative manager affects F0/F1 pointwise functions only;
            # DM, fields, and BCs are unchanged. Use the in-place rewire path.
            inner_self._owning_solver._needs_function_rewire = True
            return

        @property
        def DFDt(inner_self):
            """Flux time derivative manager (viscoelastic problems)."""
            return inner_self._DFDt

        @DFDt.setter
        def DFDt(inner_self, new_DFDt):
            inner_self._DFDt = new_DFDt
            inner_self._owning_solver._needs_function_rewire = True
            return

        @property
        def E(inner_self):
            """Strain rate tensor: symmetric part of velocity gradient L."""
            return inner_self._E

        @property
        def L(inner_self):
            """Velocity gradient tensor: :math:`L_{ij} = \\partial u_i / \\partial x_j`."""
            return inner_self._L

        @property
        def W(inner_self):
            """Vorticity tensor: antisymmetric part of velocity gradient L."""
            return inner_self._W

        @property
        def Einv2(inner_self):
            """Second invariant of strain rate tensor."""
            return inner_self._Einv2

        def second_invariant(inner_self, M):
            r"""Second invariant :math:`\sqrt{M_{ij} M_{ij} / 2}` of a deviatoric
            tensor built on these kinematics (a strain rate, a stress).

            Constitutive models take every invariant through here, so a solver
            whose tensors are a reduced representation of the 3-D ones supplies
            the missing components: the thin sheet adds the out-of-plane
            component :math:`M_{nn} = -\operatorname{tr} M` that incompressibility
            implies. The default is the plain contraction."""
            return sympy.sqrt((M**2).trace() / 2)

        @property
        def CoordinateSystem(inner_self):
            """Coordinate system of the underlying mesh."""
            return inner_self._owning_solver.mesh.CoordinateSystem

    def _transcript_identity(self):
        """``(part, label)`` for this solver in a run transcript.

        Name it by what it SOLVES, not by its auto-generated instance id: a
        transcript reading ``Stokes(V) -> AdvDiffusion(T)`` is auditable, one
        reading ``Solver_8_ -> Solver_14_`` is not.

        ``label`` is what gets printed; ``part`` is what a column keys on. A
        rendered label is not an identity — two solvers that happen to render
        the same would collapse into one part, and changing how the label is
        built would silently re-partition every transcript ever written.
        """
        try:
            unknown = self.u.name
        except Exception:
            unknown = "?"
        return (f"{type(self).__name__}#{self.instance_number}",
                f"{type(self).__name__}({unknown})")

    def _record_solve_outcome(self, report):
        """Write the outcome of the solve just finished onto its transcript event.

        The ``solve`` event is recorded BEFORE the solve, because the order
        operators ran in is the thing the transcript exists to preserve. The
        outcome is only known afterwards, so it is attached to that same event
        rather than appended as a second one: one solve, one row, carrying both
        where it came in the sequence and how it went.

        Without this a transcript says a run solved 300 times and nothing about
        the fifty that diverged — which is the difference between a record of a
        run and an account of it.
        """
        if report is None:
            return
        try:
            model = uw.get_default_model()
            part, _ = self._transcript_identity()
            model._record_solve_outcome(part, report)
        except Exception:
            pass

    def _adjoint_support(self):
        """Whether this solve, as configured, admits a discrete adjoint.

        ``(supported, reason)``. The verdict is STRUCTURAL — about the
        operator, not about whether a driver exists yet — and it is written
        into the transcript when the solve is recorded, so a run says where
        its adjoint breaks while it runs, not three hours into an inversion.

        An implicit step is a residual, so its adjoint is the Jacobian
        transpose for the state and the symbolic derivative of the residual
        for a parameter. What removes that:

        * a fault contact, whose rotated operator carries an additive
          interface tangent reassembled at every iterate — the transpose of
          that term is not routed into the adjoint;
        * an unconverged solve, which is caught after the fact by
          :meth:`_record_solve_outcome`: a linearisation about a state the
          solve never reached is not the adjoint of anything.

        A subclass whose operator is not a residual overrides this and says
        why. The contract is enforced by
        ``tests/test_0018_adjoint_support_record.py``.
        """
        mechanisms = self._constraint_mechanisms()
        contact = mechanisms["fault_contact"]
        if contact:
            return (False,
                    f"{len(contact)} fault contact(s): the rotated operator "
                    f"carries an additive interface tangent, reassembled at every "
                    f"iterate, whose transpose is not routed into the adjoint")
        # Rotated FREE-SLIP admits one — the transpose of the rotated operator,
        # taken in the boundary frame — where the solver routes its adjoint
        # through it (the Stokes saddle point, rotated_bc.solve_rotated_adjoint).
        # Elsewhere adjoint_solve would transpose the unrotated operator.
        rotated = mechanisms["rotated_freeslip"]
        if rotated and not self._adjoint_routes_rotated_constraints:
            return (False,
                    f"{len(rotated)} rotated constraint(s): this solver's "
                    f"adjoint_solve transposes the unrotated operator, and the "
                    f"rotated transpose is routed only for the Stokes saddle point")
        # TODO(BUG): unfinished work. The rotated adjoint solves through the same
        # split as the forward (rotated_bc._velocity_split_is takes the coupled fields
        # into split 0), but no adjoint-against-finite-difference test covers it yet.
        coupled = getattr(self, "_coupled_fields", None) or []
        if rotated and coupled:
            return (False,
                    f"{len(rotated)} rotated constraint(s) with {len(coupled)} coupled "
                    f"field(s): the rotated adjoint is not yet verified with coupled "
                    f"fields in its split")
        if not self.consistent_jacobian and not self._residual_is_linear_in_unknown():
            return (True,
                    "implicit residual: Jacobian transpose for the state, symbolic "
                    "derivative of the residual for a parameter. The forward solve "
                    "used the Picard tangent, so the consistent tangent is assembled "
                    "for the adjoint (a rebuild of the Jacobian kernel)")
        return (True,
                "implicit residual: Jacobian transpose for the state, symbolic "
                "derivative of the residual for a parameter")

    # ------------------------------------------------------------------
    # The discrete adjoint of one solve
    # ------------------------------------------------------------------

    def adjoint_support(self):
        """``(supported, reason)``: whether this solve admits a discrete adjoint.

        The same verdict the transcript records on the solve event. See
        :meth:`_adjoint_support` for what refuses and why.
        """
        return self._adjoint_support()

    #: Relative tolerance of the adjoint's linear solve. ``None`` derives it from
    #: the solver: ``0.1 * tolerance``, the margin the solvers' own ``tolerance``
    #: setters give a linear solve (#769). It only ever TIGHTENS: the KSP runs at
    #: ``min(its own rtol, this)``. The rotated route solves its own (direct)
    #: adjoint and does not read it.
    adjoint_ksp_rtol = None

    def _refuse_adjoint_of_unconverged_solve(self):
        """An adjoint about a state the forward solve never reached is not the
        adjoint of anything: its multiplier is undefined off the constraint
        manifold, and the number it gives is simply wrong (#804: 35% off, no
        warning). Refused here, on the solver that did the solving, so every
        route (``gradient``, a transcript walk, a direct call) is covered."""
        if getattr(self, "_last_solve_converged", None) is False:
            report = getattr(self, "_solve_report", None)
            if report is not None and not getattr(report, "converged", True):
                why = getattr(report, "reason_str", None) or "it did not converge"
            else:
                # the report is from an earlier solve: this one raised, or the
                # solver was restored to a state without a solution
                why = "no converged solve since it raised or the solver was restored"
            raise RuntimeError(
                f"adjoint_solve: the last solve of {type(self).__name__}({self.u.name}) "
                f"did not converge ({why}). The adjoint is taken about the state "
                f"the solve ended in, and that state is not a solution, so its "
                f"adjoint is not the adjoint of the problem. Converge the forward "
                f"solve first.")

    @staticmethod
    def _check_adjoint_target(target, forward, what):
        """``target`` must be on the forward field's space: it receives that
        space's coefficients. Checked before the transposed solve, so a wrong
        space fails at once rather than as a bare broadcast error after the
        solve has run (#781)."""
        if target is None:
            return

        def space(v):
            return (int(getattr(v, "degree", -1)), bool(getattr(v, "continuous", True)),
                    int(getattr(v, "num_components", 1)))

        if target.mesh is not forward.mesh or space(target) != space(forward):
            raise ValueError(
                f"adjoint_solve: target {what} variable '{target.name}' is on "
                f"(degree, continuous, components) = {space(target)}, but the forward "
                f"{what} field '{forward.name}' is on {space(forward)}"
                + ("" if target.mesh is forward.mesh else ", and on another mesh")
                + ". The adjoint target must mirror the forward space: build it from "
                f"the forward variable's own degree and continuity, not the defaults.")

    def _adjoint_linear_tolerance(self, ksp):
        """Context for the adjoint's linear solve on the solver's own KSP.

        A Newton solve's linear solves are deliberately inexact: with
        Eisenstat-Walker on, the SNES re-picks the KSP's ``rtol`` before each
        linear solve, from 0.3 on the first. That is right for a forward step,
        whose Newton iteration corrects the error. The adjoint has no outer
        iteration: its error goes straight into every sensitivity (measured,
        #769: 10% short at rtol 0.3, and the KSP reports converged). So for the
        transposed solve EW is switched off and the KSP is held to
        :attr:`adjoint_ksp_rtol` (never looser than it already was); both are
        put back after it."""
        import contextlib

        @contextlib.contextmanager
        def held():
            snes = self.snes
            use_ew = bool(snes.getUseEW())
            rtol, atol, dtol, max_it = ksp.getTolerances()
            want = self.adjoint_ksp_rtol
            if want is None:
                tol = getattr(self, "_tolerance", None)
                want = 0.1 * float(tol) if tol else rtol
            snes.setUseEW(False)
            ksp.setTolerances(rtol=min(float(rtol), float(want)), atol=atol,
                              divtol=dtol, max_it=max_it)
            try:
                yield
            finally:
                ksp.setTolerances(rtol=rtol, atol=atol, divtol=dtol, max_it=max_it)
                snes.setUseEW(use_ew)

        return held()

    def adjoint_solve(self, rhs, target=None):
        r"""Solve the adjoint of the LAST solve: :math:`K^T \mu = b`.

        An implicit step is a residual :math:`R(u; m) = 0`, and the SNES
        already assembles its Jacobian :math:`K = \partial R / \partial u`.
        The adjoint state is the transpose solve against that same matrix,
        taken at the state the forward solve ended in — so call this after
        ``solve()``, on the solver that did the solving, before anything
        moves the fields.

        The essential boundary conditions come out homogenised for free:
        PETSc's global vector holds only the unconstrained degrees of freedom,
        so :math:`K` is the operator on those, and the multiplier written back
        to ``target`` is zero on every Dirichlet node.

        **The state matters, and ``solve()`` moves it.** A time step's
        residual is :math:`F(u_{n+1}; u_n, v, \\Delta t)`: the step's OUTPUT in
        the unknown and its INPUT in the history slot. The history manager
        shifts that slot forward in its post-solve hook, so straight after
        ``solve()`` the slot holds :math:`u_{n+1}`, and a sensitivity read
        there is 5% wrong on a SUPG step (measured, ``test_0019``). Put the
        step's input back — ``solver.DuDt.psi_star[0].array[...] = u_n`` —
        before calling this and :meth:`sensitivity`. A driver that walks the
        transcript restores the step's snapshot, replays the solve, and does
        exactly that; see ``docs/examples/adjoint``.

        Parameters
        ----------
        rhs : numpy.ndarray or petsc4py.PETSc.Vec
            The right-hand side :math:`b`, in the global ordering of this
            solver's DM — a DUAL vector, an integral against the basis, not a
            field. :meth:`dual_of` builds one from an expression.
        target : MeshVariable, optional
            A variable on the same space as the unknown to receive
            :math:`\mu` as a field. Constrained nodes are set to zero.

        Returns
        -------
        (numpy.ndarray, int)
            :math:`\mu` in the global ordering, and the KSP converged reason
            (positive means converged).

        Raises
        ------
        RuntimeError
            If this solve refuses an adjoint (:meth:`adjoint_support` says
            why), no solve has run, or the last solve did not converge.
        ValueError
            If ``target`` is not on the unknown's space.

        The linear solve is held to :attr:`adjoint_ksp_rtol` with
        Eisenstat-Walker off: the forward Newton's inexact linear tolerance
        would go straight into the sensitivities (#769).
        """
        supported, why = self._adjoint_support()
        if not supported:
            raise RuntimeError(f"adjoint_solve: this solve refuses an adjoint — {why}")
        if self.snes is None or (not self.is_setup
                                 and not getattr(self, "_adjoint_kernel_installed", False)):
            raise RuntimeError(
                "adjoint_solve: no forward solve to take the adjoint of. Call "
                "solve() first; the adjoint is taken about the state it ended in.")
        self._refuse_adjoint_of_unconverged_solve()
        self._check_adjoint_target(target, self.u, "unknown")
        import numpy as np

        cdef DM dm
        cdef Vec cmesh_lvec

        # The kernel first: if the forward ran Picard, the rebuild below may
        # replace the DS the SNES assembles with, so every handle taken from
        # the DM must be taken AFTER it.
        by_kernels = self._adjoint_by_kernels()
        tangent = (self._install_adjoint_kernels() if by_kernels
                   else self._consistent_tangent_for_adjoint())
        dm = self.dm

        # The Jacobian at the state the forward solve ended in.
        gvec = self.dm.getGlobalVec()
        self.dm.localToGlobal(self.u.vec, gvec)
        self.mesh.update_lvec()
        cmesh_lvec = self.mesh.lvec
        ierr = DMSetAuxiliaryVec_UW(dm.dm, NULL, 0, 0, cmesh_lvec.vec); CHKERRQ(ierr)
        jacobian = self.snes.getJacobian()        # (J, P, callback, args)
        J, P = jacobian[0], jacobian[1]
        alpha_before = self._newton_alpha_for_adjoint()
        self.snes.computeJacobian(gvec, J, P)
        self._restore_newton_alpha(alpha_before)

        b = gvec.duplicate()
        if isinstance(rhs, PETSc.Vec):
            rhs.copy(b)
        elif hasattr(rhs, "vec") and hasattr(rhs, "array"):
            # A dual held as a FIELD on the unknown's space: one coefficient
            # per node. localToGlobal keeps the unconstrained ones, which is
            # the restriction to this solver's rows.
            self.dm.localToGlobal(rhs.vec, b)
        else:
            values = np.asarray(rhs, dtype=float).ravel()
            bad = uw.mpi.comm.allreduce(int(values.size != b.getLocalSize()), op=uw.MPI.MAX)
            if bad:
                raise ValueError(
                    f"adjoint_solve: rhs has {values.size} entries; this solver's "
                    f"global vector has {b.getLocalSize()} on rank {uw.mpi.rank}")
            b.array[:] = values
        x = gvec.duplicate()
        x.set(0.0)

        ksp = self.snes.getKSP()
        try:
            if by_kernels:
                # J IS K^T: assembled from the transposed kernels. Solve forwards.
                ksp.setOperators(J, P)
                with self._adjoint_linear_tolerance(ksp):
                    ksp.solve(b, x)
                reason = int(ksp.getConvergedReason())
            else:
                with self._adjoint_linear_tolerance(ksp):
                    reason = _solve_transposed(ksp, J, P, b, x)
        finally:
            # In a finally, as on the Stokes route: a raise inside the adjoint
            # KSP left the transposed kernels installed, and the next forward
            # solve ran Newton on K^T (measured: 12 Newton its against 3).
            if by_kernels:
                self._uninstall_adjoint_kernels(tangent)
            else:
                self._restore_tangent(tangent)

        if target is not None:
            # Homogeneous constraints: the local vector is zeroed before the
            # scatter, so every constrained node reads zero rather than the
            # forward Dirichlet value that ComputeBoundaryFEM would insert.
            lvec = self.dm.getLocalVec()
            lvec.set(0.0)
            self.dm.globalToLocal(x, lvec)
            target.vec.array[:] = lvec.array[:]
            self.mesh._stale_lvec = True
            try:
                target._sync_lvec_to_gvec()
            except AttributeError:
                pass
            self.dm.restoreLocalVec(lvec)

        out = np.array(x.array, copy=True)
        self.dm.restoreGlobalVec(gvec)
        b.destroy(); x.destroy()

        try:
            model = uw.get_default_model()
            part, label = self._transcript_identity()
            model._record_step_event(
                "adjoint_solve", label, part=part,
                converged=reason > 0, ksp_reason=reason)
        except Exception:
            pass
        return out, reason

    def dual_of(self, expression):
        r"""The dual of an expression on this solver's unknown space.

        :math:`b_j = \int e \, \phi_j` for every basis function of the
        unknown — the form :meth:`adjoint_solve` wants its right-hand side in.
        A misfit :math:`J = \tfrac12 \int (u - u^*)^2` has
        :math:`\partial J/\partial u` dual ``dual_of(u - u_target)``.

        Assembled as the residual of a projection at zero: the projection's
        residual is :math:`\int (0 - e)\phi_j`, so no linear solve is taken.
        """
        import numpy as np

        proj = self._dual_projection()
        proj.uw_function = expression
        proj._build(False, False, None)
        gvec = proj.dm.getGlobalVec()
        gvec.set(0.0)
        proj.mesh.update_lvec()
        cdef DM dm = proj.dm
        cdef Vec cmesh_lvec = proj.mesh.lvec
        ierr = DMSetAuxiliaryVec_UW(dm.dm, NULL, 0, 0, cmesh_lvec.vec); CHKERRQ(ierr)
        F = gvec.duplicate()
        proj.snes.computeFunction(gvec, F)
        out = -np.array(F.array, copy=True)
        expected = self.dm.getGlobalVec()
        n_solver = expected.getLocalSize()
        self.dm.restoreGlobalVec(expected)
        bad = uw.mpi.comm.allreduce(int(out.size != n_solver), op=uw.MPI.MAX)
        if bad:
            raise RuntimeError(
                f"dual_of: the dual has {out.size} entries and the solver's "
                f"global vector {n_solver} on rank {uw.mpi.rank}; the two spaces "
                f"constrain different nodes. Essential conditions added through "
                f"a route other than add_dirichlet_bc are not mirrored onto the "
                f"dual space.")
        F.destroy()
        proj.dm.restoreGlobalVec(gvec)
        return out

    def _dual_projection(self):
        """One projection onto the unknown's space, built on first use.

        It carries the solver's essential conditions, homogenised: PETSc's
        global vector holds only unconstrained degrees of freedom, so the
        projection's global ordering agrees with the solver's only if the two
        constrain the same nodes. Rebuilt if the solver's conditions change.
        """
        import sympy

        u = self.u
        n = getattr(u, "num_components", 1)
        signature = tuple(
            (str(bc.boundary), tuple(int(c) for c in bc.components))
            for bc in self.essential_bcs)
        proj = getattr(self, "_dual_projection_solver", None)
        if proj is None or getattr(self, "_dual_projection_signature", None) != signature:
            scratch = uw.discretisation.MeshVariable(
                f"_dual_{type(self).__name__}_{self.instance_number}_"
                f"{abs(hash(signature)) % 100000}",
                self.mesh, num_components=n, vtype=u.vtype, degree=u.degree,
                continuous=getattr(u, "continuous", True))
            if n == 1:
                proj = uw.systems.Projection(self.mesh, scratch)
            else:
                proj = uw.systems.Vector_Projection(self.mesh, scratch)
            proj.smoothing = 0.0
            proj.petsc_options.delValue("ksp_monitor")
            for boundary, components in signature:
                if n == 1:
                    proj.add_dirichlet_bc(0.0, boundary)
                else:
                    conds = [0.0 if i in components else sympy.oo for i in range(n)]
                    proj.add_dirichlet_bc(tuple(conds), boundary)
            self._dual_projection_solver = proj
            self._dual_projection_signature = signature
        return proj

    def adjoint_integrand(self, mu, wrt):
        r"""The integrand whose integral is :math:`\mu^T \partial R/\partial m`.

        :math:`(\partial F_0/\partial m)\,\mu + (\partial F_1/\partial m)\cdot\nabla\mu`,
        with :math:`F_0`, :math:`F_1` the residual templates AS IMPLEMENTED —
        read after the solve, because they are live — and the derivatives
        taken symbolically. For a scalar parameter its integral is the
        sensitivity; for a field, project it to get the dual on that field.
        """
        F0 = self._peel_except(self.F0.sym, wrt)
        F1 = self._peel_except(self.F1.sym, wrt)
        import sympy

        d0 = diff_wrt_field(F0, wrt)
        d1 = diff_wrt_field(F1, wrt)
        mu_sym = mu.sym
        if getattr(mu, "num_components", 1) == 1:
            grad_mu = self.mesh.vector.gradient(mu_sym[0])
            out = d0[0] * mu_sym[0] if hasattr(d0, "shape") else d0 * mu_sym[0]
            for i in range(self.mesh.dim):
                out = out + d1[i] * grad_mu[i]
            return out
        grad_mu = self.mesh.vector.jacobian(mu_sym)
        out = 0
        for i in range(self.mesh.dim):
            out = out + d0[i] * mu_sym[i]
        return out + uw.maths.tensor.rank2_inner_product(d1, grad_mu)

    def gradient(self, misfit, parameters=(), fields=(), boundary=None):
        r"""``dJ/dm`` for each parameter, and the dual on each field, by the
        adjoint of this solve.

        ``misfit`` is :math:`J` as an integrand over the mesh in the state
        the solve ended in. The three steps — the dual of :math:`J` on the
        unknown, the transposed solve, the sensitivities — are
        :func:`underworld3.adjoint.gradient`; this is the method form of it.
        Returns ``{"J", "parameters": {expr: dJ/dm}, "fields": {var: dual}}``.
        """
        from underworld3.adjoint import gradient as _gradient
        return _gradient(self, misfit, parameters=parameters, fields=fields,
                         boundary=boundary)

    def adjoint_kernels(self):
        """The pointwise kernels of the adjoint operator, as SymPy matrices.

        ``{"F0_u", "F0_grad_u", "F1_u", "F1_grad_u"}`` per block, in
        PETSc's flat layout: the forward Jacobian kernels with trial and
        test exchanged (:func:`_transpose_kernels`), which is what
        :meth:`adjoint_solve` assembles. Read-only; the solver must have
        been built.
        """
        if getattr(self, "_forward_kernels", None) is None:
            self._build(False, False, None)
        dim = self.mesh.cdim
        # The forward derivatives, kept at build time: after an adjoint solve
        # the installed set IS the transposed one, and transposing it again
        # would hand back the forward operator.
        forward = self._forward_kernels
        names = ("F0_u", "F0_grad_u", "F1_u", "F1_grad_u")
        if len(forward) == 10:
            uu0, uu1, uu2, uu3, up0, up1, up2, up3, pu0, pu1 = forward
            uu = _transpose_kernels(uu0, uu1, uu2, uu3, dim, dim, dim)
            up = _transpose_kernels(pu0, pu1, None, None, 1, dim, dim)
            pu = _transpose_kernels(up0, up1, up2, up3, dim, 1, dim)
            return {"uu": dict(zip(names, uu)), "up": dict(zip(names, up)), "pu": dict(zip(names, pu))}
        G0, G1, G2, G3 = forward
        nc = int(G0.shape[0])
        H = _transpose_kernels(G0, G1, G2, G3, nc, nc, dim)
        return dict(zip(names, H))

    def adjoint_templates(self):
        r"""The adjoint problem in the residual template form.

        :math:`K^T\mu = b` is linear in :math:`\mu`, so it is a solver in
        the same language as the forward one:

        .. math::

            f_0^{\rm adj} = g_0^T\mu + g_2^T\!:\!\nabla\mu, \qquad
            \mathbf f_1^{\rm adj} = g_1^T\mu + g_3^T\nabla\mu,

        the forward Jacobian kernels with trial and test exchanged, applied
        to the adjoint variable. Returns ``(F0_adj, F1_adj)`` as SymPy
        expressions in :math:`\mu` (a scalar or a row vector of the
        unknown's size) for a single-field solver, and the same per block
        for a saddle point, which :meth:`adjoint_view` typesets.
        """
        import sympy
        kernels = self.adjoint_kernels()
        dim = self.mesh.cdim

        def apply(block, nc, mu, grad_mu):
            H0, H1, H2, H3 = (block["F0_u"], block["F0_grad_u"], block["F1_u"], block["F1_grad_u"])
            nt = int(H0.shape[0])            # test components of the adjoint block
            f0 = sympy.zeros(nt, 1)
            f1 = sympy.zeros(nt, dim)
            for a in range(nt):
                for c in range(nc):
                    f0[a] += H0[a, c] * mu[c]
                    for d in range(dim):
                        f0[a] += H1[a * nc + c, d] * grad_mu[c, d]
                        f1[a, d] += H2[a * nc + c, d] * mu[c]
                        for e in range(dim):
                            f1[a, d] += H3[a * nc + c, d * dim + e] * grad_mu[c, e]
            return f0, f1

        if "uu" in kernels:
            mu = sympy.Matrix([sympy.Symbol(f"\\mu_{{{i}}}") for i in range(dim)])
            gmu = sympy.Matrix(dim, dim, lambda i, j: sympy.Symbol(f"\\mu_{{{i},{j}}}"))
            lam = sympy.Matrix([sympy.Symbol(r"\lambda")])
            glam = sympy.Matrix(1, dim, lambda i, j: sympy.Symbol(f"\\lambda_{{,{j}}}"))
            f0_uu, f1_uu = apply(kernels["uu"], dim, mu, gmu)
            f0_up, f1_up = apply(kernels["up"], 1, lam, glam)
            f0_pu, f1_pu = apply(kernels["pu"], dim, mu, gmu)
            return {"u": (f0_uu + f0_up, f1_uu + f1_up), "p": (f0_pu, f1_pu)}
        nc = int(kernels["F0_u"].shape[0])
        if nc == 1:
            mu = sympy.Matrix([sympy.Symbol(r"\mu")])
            gmu = sympy.Matrix(1, dim, lambda i, j: sympy.Symbol(f"\\mu_{{,{j}}}"))
        else:
            mu = sympy.Matrix([sympy.Symbol(f"\\mu_{{{i}}}") for i in range(nc)])
            gmu = sympy.Matrix(nc, dim, lambda i, j: sympy.Symbol(f"\\mu_{{{i},{j}}}"))
        return apply(kernels, nc, mu, gmu)

    def _adjoint_forms(self, mu, lam=None):
        r"""``(f0, f1)`` of the adjoint operator applied to the fields ``mu``
        (and ``lam``, the pressure adjoint of a saddle point), on the
        unknown's rows: :meth:`adjoint_templates` with the fields in place of
        the symbols. ``f0`` is a row of the unknown's size, ``f1`` that row
        by the coordinate dimension."""
        import sympy
        kernels = self.adjoint_kernels()
        dim = self.mesh.cdim

        def apply(block, nc, mu_vec, grad_mu):
            H0, H1, H2, H3 = (block["F0_u"], block["F0_grad_u"], block["F1_u"], block["F1_grad_u"])
            nt = int(H0.shape[0])
            f0 = sympy.zeros(1, nt)
            f1 = sympy.zeros(nt, dim)
            for a in range(nt):
                for c in range(nc):
                    f0[a] += H0[a, c] * mu_vec[c]
                    for d in range(dim):
                        f0[a] += H1[a * nc + c, d] * grad_mu[c, d]
                        f1[a, d] += H2[a * nc + c, d] * mu_vec[c]
                        for e in range(dim):
                            f1[a, d] += H3[a * nc + c, d * dim + e] * grad_mu[c, e]
            return f0, f1

        n = getattr(mu, "num_components", 1)
        mu_vec = sympy.Matrix([mu.sym[i] for i in range(n)])
        grad_mu = (sympy.Matrix(self.mesh.vector.gradient(mu.sym[0])).reshape(1, dim) if n == 1
                   else sympy.Matrix(self.mesh.vector.jacobian(mu.sym)))
        if "uu" in kernels:
            if lam is None:
                raise ValueError("_adjoint_forms: a saddle-point adjoint needs the pressure adjoint too")
            lam_vec = sympy.Matrix([lam.sym[0]])
            grad_lam = sympy.Matrix(self.mesh.vector.gradient(lam.sym[0])).reshape(1, dim)
            f0_uu, f1_uu = apply(kernels["uu"], dim, mu_vec, grad_mu)
            f0_up, f1_up = apply(kernels["up"], 1, lam_vec, grad_lam)
            return f0_uu + f0_up, f1_uu + f1_up
        return apply(kernels, n, mu_vec, grad_mu)

    def _essential_reaction(self, mu, lam=None):
        r"""``K^T \mu`` on every node of the unknown's space, the constrained
        ones included.

        The global vector holds only the unconstrained degrees of freedom and
        the local residual assembly skips the constrained rows, so neither
        the assembled operator nor a residual evaluation carries the rows on
        a Dirichlet boundary. They are assembled here as the load
        :math:`\int \phi\, f_0^{\rm adj} + \nabla\phi \cdot \mathbf f_1^{\rm adj}`
        of the adjoint templates on an unconstrained copy of the space. On
        the constrained rows that is the reaction of the adjoint constraint,
        which multiplies the derivative of the datum in the sensitivity.
        Returns a scratch field; give it back to ``uw.adjoint._shared_scratch``.
        """
        import sympy
        from underworld3.adjoint import dual_on
        f0, f1 = self._adjoint_forms(mu, lam)
        n = getattr(self.u, "num_components", 1)
        if n == 1:
            return dual_on(self.u, f0[0], sympy.Matrix(f1).reshape(1, self.mesh.cdim))
        return dual_on(self.u, sympy.Matrix(f0).reshape(1, n), sympy.Matrix(f1))

    def _unknown_dm(self):
        """The DM whose local section lays out the unknown's own vector: the
        velocity sub-DM of a saddle point, the solver's DM otherwise."""
        sub = getattr(self, "_subdict", None)
        if sub:
            return list(sub.values())[0][1]
        return self.dm

    def _essential_datum_owner(self):
        """``{(node, component): index into essential_bcs}`` for every
        constrained degree of freedom of the unknown, on this rank's owned
        points.

        PETSc constrains the closure of each boundary's labelled points, the
        corner vertices included, and inserts the data boundary by boundary
        in the order they were registered, so where two boundaries meet the
        later one's datum is the one applied. The map is built the same way.
        """
        dm = self._unknown_dm()
        section = dm.getLocalSection()
        label = dm.getLabel("UW_Boundaries")
        n = getattr(self.u, "num_components", 1)
        ghost = set()
        try:
            graph = dm.getPointSF().getGraph()
            if graph[1] is not None:
                ghost = set(int(q) for q in graph[1])
        except Exception:
            ghost = set()
        # A boundary can have no point on this rank. getStratumIS then hard-aborts
        # for a value missing from the rank's own value set, and otherwise returns
        # an IS wrapping a NULL handle (not None) whose first use segfaults; that
        # took every datum sensitivity down at np >= 2. Ask the rank's values
        # first, and test the IS itself.
        values_is = label.getValueIS()
        local_values = set(int(v) for v in values_is.getIndices()) if values_is else set()
        owner = {}
        for index, bc in enumerate(self.essential_bcs):
            if int(bc.f_id) != 0:
                continue
            if int(bc.boundary_label_val) not in local_values:
                continue
            stratum = label.getStratumIS(int(bc.boundary_label_val))
            if not stratum:
                continue
            points = set()
            for q in stratum.getIndices():
                closure = dm.getTransitiveClosure(int(q))[0]
                points.update(int(r) for r in closure)
            for q in points:
                if q in ghost or section.getFieldDof(q, 0) == 0:
                    continue
                node = section.getFieldOffset(q, 0) // n
                for c in section.getFieldConstraintIndices(q, 0):
                    if int(c) in [int(k) for k in bc.components]:
                        owner[(int(node), int(c))] = index
        return owner

    def _essential_datum_sensitivity(self, mu, wrt, lam=None, misfit_dual=None):
        r"""The part of ``dJ/dm`` through the essential data:
        :math:`\big[(K^T\mu)_\Gamma + (\partial J/\partial u)_\Gamma\big]
        \cdot \partial g/\partial m` over the constrained degrees of freedom.
        The second term is the misfit reading the prescribed values
        directly; ``misfit_dual`` is :math:`\partial J/\partial u` on every
        node of the unknown's space, the rows the adjoint solve leaves out.
        Zero, at no cost, when no datum reads ``wrt``."""
        import numpy as np
        import sympy
        from underworld3.adjoint import _shared_scratch, _value_at
        derivatives = {}
        for index, bc in enumerate(self.essential_bcs):
            d = diff_wrt_field(self._peel_except(sympy.Matrix(bc.fn), wrt), wrt)
            if d.is_zero_matrix:
                continue
            if int(bc.f_id) != 0:
                raise NotImplementedError(
                    f"sensitivity: {wrt} enters an essential datum on field {bc.f_id} "
                    f"of this solver; only data on the unknown carry a reaction term yet")
            derivatives[index] = d
        if not derivatives:
            return 0.0
        self._refuse_essential_datum_parameter(wrt)
        reaction = self._essential_reaction(mu, lam)
        try:
            n = getattr(self.u, "num_components", 1)
            rows = np.array(np.asarray(reaction.array), dtype=float).reshape(-1, n)
            if misfit_dual is not None:
                rows = rows + np.asarray(misfit_dual, dtype=float).reshape(-1, n)
            X = np.asarray(self.u.coords_nd)
            nodes = {}
            for (node, comp), index in self._essential_datum_owner().items():
                nodes.setdefault((index, comp), []).append(node)
            total = 0.0
            # One evaluation per condition and component, on every rank and in the
            # same order, whether or not this rank owns any of its nodes: a datum
            # that reads a mesh variable is evaluated collectively, and one call
            # per owned node hung once ranks owned different numbers of them.
            for index in sorted(derivatives):
                d = derivatives[index]
                for comp in range(len(d)):
                    if d[comp] == 0:
                        continue
                    here = np.array(nodes.get((index, comp), []), dtype=int)
                    expr = sympy.sympify(d[comp])
                    if expr.is_Number:
                        values = np.full(len(here), float(expr))
                    else:
                        values = _value_at(expr, X[here].reshape(-1, X.shape[1])).ravel()
                    total += float(np.dot(rows[here, comp], values)) if len(here) else 0.0
        finally:
            _shared_scratch.give(reaction)
        return float(uw.mpi.comm.allreduce(total, op=uw.MPI.SUM))

    def _essential_datum_field_dual(self, mu, field, lam=None, misfit_dual=None):
        r"""The dual on ``field`` through the essential data, on its own nodes:
        :math:`\big[(K^T\mu)_\Gamma + (\partial J/\partial u)_\Gamma\big]
        \cdot \partial g/\partial f` at each constrained degree of freedom
        (#787). The same reaction a parameter in a datum carries
        (:meth:`_essential_datum_sensitivity`), with the derivative taken with
        respect to the field's value at the node. Where ``field`` lives on the
        unknown's own space its nodes are the constrained nodes, so the datum
        at a node reads the field's value there and the map is exact; another
        space needs a projection, and is refused.

        Returns an array shaped ``(nodes, components)`` of ``field``'s local
        array, nonzero on this rank's owned constrained nodes, or ``None`` when
        no datum reads ``field``."""
        import numpy as np
        import sympy
        from underworld3.adjoint import _shared_scratch, _value_at
        nf = getattr(field, "num_components", 1)
        derivatives = {}
        for index, bc in enumerate(self.essential_bcs):
            g = self._peel_except(sympy.Matrix(bc.fn), None)
            ds = [sympy.Matrix(diff_wrt_field(g, field.sym[k])) for k in range(nf)]
            if all(d.is_zero_matrix for d in ds):
                continue
            if int(bc.f_id) != 0:
                raise NotImplementedError(
                    f"gradient: field '{field.name}' enters an essential datum on field "
                    f"{bc.f_id} of this solver; only data on the unknown carry a reaction term yet")
            derivatives[index] = ds
        if not derivatives:
            return None
        self._refuse_essential_datum_parameter(f"field '{field.name}'")
        def space(v):
            return (int(getattr(v, "degree", -1)), bool(getattr(v, "continuous", True)))
        if field.mesh is not self.mesh or space(field) != space(self.u):
            raise NotImplementedError(
                f"gradient: field '{field.name}' enters an essential datum of "
                f"{type(self).__name__}({self.u.name}) but lives on another space "
                f"({space(field)} against {space(self.u)}): its dual through the datum "
                f"needs a projection onto its nodes, which is not built yet (#787)")
        reaction = self._essential_reaction(mu, lam)
        try:
            n = getattr(self.u, "num_components", 1)
            rows = np.array(np.asarray(reaction.array), dtype=float).reshape(-1, n)
            if misfit_dual is not None:
                rows = rows + np.asarray(misfit_dual, dtype=float).reshape(-1, n)
            X = np.asarray(self.u.coords_nd)
            nodes = {}
            for (node, comp), index in self._essential_datum_owner().items():
                nodes.setdefault((index, comp), []).append(node)
            dual = np.zeros((X.shape[0], nf))
            # One evaluation per condition, field component and unknown
            # component, on every rank and in the same order: a derivative that
            # reads a mesh variable is evaluated collectively.
            for index in sorted(derivatives):
                for k in range(nf):
                    d = derivatives[index][k]
                    for comp in range(len(d)):
                        if d[comp] == 0:
                            continue
                        here = np.array(nodes.get((index, comp), []), dtype=int)
                        expr = sympy.sympify(d[comp])
                        if expr.is_Number:
                            values = np.full(len(here), float(expr))
                        else:
                            values = _value_at(expr, X[here].reshape(-1, X.shape[1])).ravel()
                        if len(here):
                            dual[here, k] += rows[here, comp] * values
        finally:
            _shared_scratch.give(reaction)
        return dual

    def _refuse_essential_datum_parameter(self, wrt):
        """A datum that reads a parameter is handled through the reaction of
        the adjoint operator assembled from the volume kernels. That leaves
        out a boundary tangent — a natural condition that reads the unknown,
        a rotated constraint, a fault contact, a multiplier — so those refuse
        rather than return a term that is missing a piece."""
        mechanisms = self._constraint_mechanisms()
        for kind in ("rotated_freeslip", "fault_contact", "multipliers"):
            if mechanisms.get(kind):
                raise NotImplementedError(
                    f"sensitivity: {wrt} enters an essential datum, and this solver "
                    f"also carries a {kind} constraint whose tangent the reaction "
                    f"term does not include yet")
        for bc in (getattr(self, "natural_bcs", None) or []):
            for fn in (getattr(bc, "fn_f", None), getattr(bc, "fn_F", None),
                       getattr(bc, "fn_p", None)):
                if fn is None:
                    continue
                import sympy
                if sympy.Matrix(self._peel_except(sympy.Matrix(fn), wrt)).has(*list(self.u.sym)):
                    raise NotImplementedError(
                        f"sensitivity: {wrt} enters an essential datum, and the natural "
                        f"condition on {bc.boundary} reads the unknown; its boundary "
                        f"tangent is not in the reaction term yet")

    def adjoint_view(self):
        """Typeset the adjoint problem this solver assembles, in a notebook."""
        from IPython.display import Latex, Markdown, display
        import sympy
        templates = self.adjoint_templates()
        display(Markdown("### Adjoint problem, as assembled"))
        display(Markdown(r"$\int \phi\, f_0^{\rm adj}(\mu,\nabla\mu) + \nabla\phi\cdot\mathbf f_1^{\rm adj}(\mu,\nabla\mu) = b(\phi)$ with"))
        if isinstance(templates, dict):
            for block, (f0, f1) in templates.items():
                display(Latex(f"$f_0^{{\\rm adj}}[{block}] = {sympy.latex(f0)}$"))
                display(Latex(f"$\\mathbf f_1^{{\\rm adj}}[{block}] = {sympy.latex(f1)}$"))
        else:
            f0, f1 = templates
            display(Latex(f"$f_0^{{\\rm adj}} = {sympy.latex(f0)}$"))
            display(Latex(f"$\\mathbf f_1^{{\\rm adj}} = {sympy.latex(f1)}$"))

    def _adjoint_by_kernels(self):
        """Whether the adjoint operator is ASSEMBLED from the transposed
        kernels rather than obtained by transposing the assembled matrix.
        The kernel route transposes the solver's own volume kernels only. A
        boundary Jacobian (a natural or Nitsche condition with a tangent, a
        multiplier constraint's boundary pair) and the blocks of a coupled
        volume field are not swapped by it, so such a solver takes the matrix
        route, which transposes the whole assembled operator. So does a rotated
        constraint: its adjoint is the transpose of the ROTATED operator Q K Qᵀ,
        which rotated_bc builds from the assembled FORWARD Jacobian — handing it
        K^T would rotate the wrong matrix."""
        if getattr(self, "_rotated_freeslip_bcs", None):
            return False
        if getattr(self, "natural_bcs", None):
            return False
        if getattr(self, "_coupled_fields", None):
            return False
        if getattr(self, "_block_constraint_bcs", None):
            return False
        return True

    def _install_adjoint_kernels(self):
        """Rewire the solver to the kernels of the transposed form.

        The Jacobian the SNES then assembles IS K^T at the state the forward
        solve ended in: the consistent tangent's derivatives with trial and
        test exchanged (:func:`_transpose_kernels`), compiled and cached like
        any other kernel set. Returns what to hand back to
        :meth:`_uninstall_adjoint_kernels`.
        """
        previous = self._consistent_jacobian
        if self.consistent_jacobian is False and not self._residual_is_linear_in_unknown():
            self._consistent_jacobian = True          # transpose dR/du, not the Picard kernel
        self._adjoint_kernels = True
        self._needs_function_rewire = True
        self._build(False, False, None)
        self.snes.setUp()                             # a direct computeJacobian needs it
        return previous

    def _uninstall_adjoint_kernels(self, previous):
        """Mark the forward kernels as wanted again. The next forward solve's
        own build rewires; nothing is torn down here, so a second adjoint on
        the same forward state reuses the installed set."""
        self._consistent_jacobian = previous
        self._adjoint_kernels = False
        self._adjoint_kernel_installed = True
        self._needs_function_rewire = True

    def _consistent_tangent_for_adjoint(self):
        """Make sure the Jacobian kernel the adjoint assembles is dR/du.

        The converged state is the same whichever tangent the forward
        iteration used, and dR/du is a function of that state alone — so
        Picard iterations spoil nothing. What they leave behind is a SNES
        whose Jacobian KERNEL is the frozen-coefficient one, and assembling
        that at the converged state gives the wrong matrix to transpose. If
        the forward ran Picard on a nonlinear residual, switch the kernel to
        the consistent tangent here (a JIT rebuild of the pointwise
        functions; the DM, SNES and KSP are kept) and return a token so
        :meth:`_restore_tangent` can put the Picard kernel back for the next
        forward solve. Returns None when nothing had to change.
        """
        if self.consistent_jacobian is not False:
            return None
        if self._residual_is_linear_in_unknown():
            return None                       # the two tangents coincide
        if getattr(self, "_adjoint_kernel_installed", False):
            return "picard"                   # still there from the last adjoint
        self._consistent_jacobian = True
        self._needs_function_rewire = True
        self._build(False, False, None)
        # The rewire hands back a new DM and SNES on the saddle-point class.
        # snes.solve() would set them up itself; a direct computeJacobian
        # will not, and segfaults on the unset-up SNES (measured).
        self.snes.setUp()
        return "picard"

    def _restore_tangent(self, token):
        """Put the Picard setting back, but LEAVE the consistent kernel
        installed: a second adjoint (a second misfit on the same forward)
        reuses it, and the next forward solve's own build rewires to Picard.
        Tearing it down here made a second adjoint_solve refuse with "no
        forward solve" (found in review)."""
        if token is None:
            return
        self._consistent_jacobian = False
        self._adjoint_kernel_installed = True
        self._needs_function_rewire = True    # the next forward solve rewires

    def _newton_alpha_for_adjoint(self):
        """Wherever the Jacobian is compiled in the blended form, put the tangent at
        full Newton for the adjoint's Jacobian assembly; return what alpha was so it
        can be put back.

        Under ``"continuation"`` the forward solve ramps alpha from 0 towards 1 and
        may converge before it arrives. Under ``True`` a Picard warm-up compiles the
        blend, and the rotated loop resets alpha to 0 when it ends (ready for the
        next solve's Picard phase). Either way the SNES can be left holding a
        frozen or blended tangent: a fine one to converge on, and the wrong matrix
        to transpose, since the adjoint wants dR/du, which is alpha = 1. Returns None
        when no blend is compiled, and nothing is touched.
        """
        blended = (self.consistent_jacobian == "continuation"
                   or (self.consistent_jacobian is True
                       and getattr(self, "_picard_blend", False)))
        if not blended:
            return None
        import sympy

        before = self._get_newton_alpha().sym
        self._set_newton_alpha(1.0)
        return before

    def _restore_newton_alpha(self, before):
        if before is None:
            return
        self._get_newton_alpha().sym = before
        try:
            self._update_constants(record=False)
        except Exception:
            pass

    def _residual_is_linear_in_unknown(self):
        """Whether the residual templates are linear in the unknown.

        Scale every occurrence of the unknown (and its derivatives) by ``s``
        and ask whether the second derivative in ``s`` vanishes. A viscosity
        that depends on the strain rate fails this; a constant one passes. The
        adjoint cares because a nonlinear residual solved with the Picard
        tangent leaves the SNES holding a Jacobian that is NOT
        :math:`\\partial R/\\partial u`.
        """
        import sympy

        try:
            name = self.u.name
            s = sympy.Symbol("s_scale_adjoint")
            for template in ("F0", "F1", "PF0"):
                form = getattr(self, template, None)
                if form is None:
                    continue
                expression = self._peel_except(form.sym, None)
                atoms = [a for a in expression.atoms(sympy.Function)
                         if str(a).startswith("{" + name)]
                if not atoms:
                    continue
                scaled = expression.subs({a: s * a for a in atoms})
                # s is a Symbol this method makes, so diff_wrt_field delegates
                # straight to sympy.diff; it is used anyway so that every
                # derivative in the solvers reads the same and the census in
                # test_0023 stays a blunt textual one with nothing to audit.
                second = diff_wrt_field(diff_wrt_field(scaled, s), s)
                if isinstance(second, sympy.MatrixBase):
                    if any(x != 0 for x in second):
                        return False
                elif second != 0:
                    return False
            return True
        except Exception:
            return False

    @staticmethod
    def _peel_except(expression, wrt, depth=64):
        """Expand every named expression in ``expression`` except ``wrt``:
        :func:`underworld3.adjoint._peel_except`."""
        from underworld3.adjoint import _peel_except
        return _peel_except(expression, wrt, depth)

    def sensitivity(self, mu, wrt, lam=None, misfit_dual=None):
        r"""``d J / d m`` for a scalar parameter ``wrt``, given the adjoint state.

        :math:`\int` of :meth:`adjoint_integrand` — with :math:`\mu` the
        solution of :math:`K^T \mu = -\partial J/\partial u`, this is the
        implicit part of the gradient; add :math:`\partial J/\partial m` if
        the misfit depends on the parameter directly. A parameter in a
        natural condition adds a facet part; one in an essential datum adds
        the reaction part :math:`(K^T\mu)_\Gamma \cdot \partial g/\partial m`
        (:meth:`_essential_datum_sensitivity`), which for a saddle point
        needs the pressure adjoint ``lam`` as well, and the misfit's own
        dual on every node, ``misfit_dual``, where the misfit reads the
        prescribed values. A parameter in a Stokes Nitsche datum needs
        ``lam`` too: it enters the condition's continuity-row term, which is
        tested against the pressure adjoint, and ``sensitivity`` refuses
        without it.
        """
        from underworld3.adjoint import integral
        total = integral(self.mesh, self.adjoint_integrand(mu, wrt))
        total += self._essential_datum_sensitivity(mu, wrt, lam, misfit_dual)
        # A parameter that enters through a natural or Nitsche condition has a
        # facet part, from every boundary term the condition assembles: the
        # value term fn_f tested against mu, and the flux term fn_F tested
        # against grad(mu). Reading fn_f alone missed a Nitsche condition's
        # symmetric term: a datum imposed by Nitsche then had the wrong sign
        # (#1143). A Stokes Nitsche condition's continuity-row term fn_p
        # (assembled on the pressure field, #1072) is tested against the
        # pressure adjoint lam.
        import sympy
        mu_sym = mu.sym
        comps = getattr(mu, "num_components", 1)
        cdim = self.mesh.cdim
        grad_mu = None
        for bc in (getattr(self, "natural_bcs", None) or []):
            fn = getattr(bc, "fn_f", None)
            if fn is not None:
                d = diff_wrt_field(self._peel_except(sympy.Matrix(fn), wrt), wrt)
                if not d.is_zero_matrix:
                    values = list(d)
                    integrand = sum(values[i] * mu_sym[i] for i in range(min(len(values), comps)))
                    total += integral(self.mesh, integrand, bc.boundary)
            flux = getattr(bc, "fn_F", None)
            if flux is not None:
                dF = sympy.Matrix(diff_wrt_field(self._peel_except(sympy.Matrix(flux), wrt), wrt))
                if not dF.is_zero_matrix:
                    if grad_mu is None:
                        grad_mu = (sympy.Matrix(self.mesh.vector.gradient(mu_sym[0])).reshape(1, cdim)
                                   if comps == 1 else sympy.Matrix(self.mesh.vector.jacobian(mu_sym)))
                    dF = dF.reshape(grad_mu.shape[0], grad_mu.shape[1])
                    integrand = sum(dF[c, k] * grad_mu[c, k]
                                    for c in range(grad_mu.shape[0]) for k in range(grad_mu.shape[1]))
                    total += integral(self.mesh, integrand, bc.boundary)
            cont = getattr(bc, "fn_p", None)
            if cont is not None:
                dp = diff_wrt_field(self._peel_except(sympy.Matrix(cont), wrt), wrt)
                if not dp.is_zero_matrix:
                    # Decided from the condition and the arguments alone, the
                    # same on every rank.
                    # A tangential datum with the default (field) normal reaches
                    # this too: n.d is zero in value but not symbolically, so the
                    # derivative cannot be shown zero here. Passing lam gives the
                    # right answer in every case.
                    if lam is None:
                        name = getattr(wrt, "name", None) or str(wrt)
                        raise ValueError(
                            f"sensitivity: {name} enters the continuity-row term of the "
                            f"Nitsche condition on {bc.boundary!r}, which is tested against "
                            "the pressure adjoint: pass lam=, the pressure part of the "
                            "adjoint_solve target. (A tangential datum with the default "
                            "normal also needs it: its continuity-row derivative is zero in "
                            "value but not symbolically.)")
                    total += integral(self.mesh, list(dp)[0] * lam.sym[0], bc.boundary)
        # The volume continuity term (a saddle point's PF0, e.g. Stokes
        # ``constraints``) is tested against the pressure adjoint lam (#1161).
        pf0 = getattr(self, "PF0", None)
        if pf0 is not None:
            dpf = diff_wrt_field(self._peel_except(sympy.Matrix(pf0.sym), wrt), wrt)
            if not sympy.Matrix(dpf).is_zero_matrix:
                if lam is None:
                    name = getattr(wrt, "name", None) or str(wrt)
                    raise ValueError(
                        f"sensitivity: {name} enters the continuity term of this solver, "
                        "which is tested against the pressure adjoint: pass lam=, the "
                        "pressure part of the adjoint_solve target.")
                total += integral(self.mesh, list(sympy.Matrix(dpf))[0] * lam.sym[0])
        # The datum of an add_constraint_bc multiplier condition is tested
        # against the multiplier's adjoint, which sensitivity is not given:
        # refused by name rather than dropped (#1161).
        for cbc in (getattr(self, "_block_constraint_bcs", None) or []):
            datum = sympy.Matrix([cbc.g]) if not isinstance(cbc.g, sympy.MatrixBase) else cbc.g
            if not sympy.Matrix(diff_wrt_field(self._peel_except(datum, wrt), wrt)).is_zero_matrix:
                name = getattr(wrt, "name", None) or str(wrt)
                raise NotImplementedError(
                    f"sensitivity: {name} enters the datum {cbc.g} of the add_constraint_bc "
                    f"condition on {cbc.boundary!r}. Its part of the gradient is tested "
                    "against the constraint multiplier's adjoint, which is not computed "
                    "yet, so it is refused rather than left out (#1161).")
        return total

    def _constraint_mechanisms(self):
        """Every way a constraint can have been put on this solver.

        ONE enumeration, used by the mixed-mechanism guard and by
        :meth:`describe`. A mechanism added later and not registered here
        breaks the guard first, which is a loud failure — where a second list
        kept for reporting would simply omit it from the description and say
        nothing.
        """
        return {
            "essential": list(getattr(self, "essential_bcs", None) or []),
            "natural": list(getattr(self, "natural_bcs", None) or []),
            "rotated_freeslip": list(getattr(self, "_rotated_freeslip_bcs", None) or []),
            "fault_contact": list(getattr(self, "_fault_contact_faults", None) or []),
            "multipliers": list(getattr(self, "_multipliers", None) or []),
            "coupled_essential": list(getattr(self, "_coupled_essential_bcs", None) or []),
        }

    #: The terms this solver is given, as ``(attribute, description)`` pairs,
    #: in the order a reader should meet them. A subclass that sets this gets
    #: :meth:`_declared_terms` for free; ``None`` means the solver has not
    #: adopted the contract, which :meth:`describe` reports as such rather
    #: than passing it off as "no terms". Inherited, so a derived solver
    #: extends its parent's roster rather than restating it:
    #: ``_solver_terms = SNES_Stokes._solver_terms + (("rho", "..."),)``.
    #: Enforced by ``tests/test_0016_solver_description_contract.py``.
    _solver_terms = None

    def _declared_terms(self):
        """The terms this solver was GIVEN, by the name they were given under.

        The contract a solver satisfies so its description can say where a
        residual came from. ``F0`` for Stokes is ``-bodyforce``; without this,
        a description can show the assembled product and not that the user
        wrote ``-rho0 * alpha * g * T * rhat``, nor which name to change.

        Returns a list of ``{"name", "value", "description"}`` built from
        :attr:`_solver_terms`, with the constitutive model's own terms
        appended — the model is where most of the named physics lives, and a
        solver that reported only its own attributes would stop at
        ``constitutive_model`` as an opaque object.

        Override only where the roster cannot express what was given; the
        declaration is the intended path, so that adopting the contract is a
        line of data rather than a method to keep in step with :meth:`describe`.
        """
        roster = type(self)._solver_terms
        if roster is None:
            return None

        terms = []
        for attribute, description in roster:
            # A term can be a property that is not answerable yet — a solver
            # described before it is configured, at collection time or in a
            # notebook. Report that in place of the value; raising here would
            # take out view() and the transcript for a solver that is merely
            # incomplete.
            try:
                value = getattr(self, attribute, None)
                value = getattr(value, "sym", value)
            except Exception as exc:
                value, description = None, f"{description} (unavailable: {exc})"
            terms.append({
                "name": attribute,
                "value": value,
                "description": description,
            })

        model = getattr(self, "constitutive_model", None)
        if model is not None:
            declared = getattr(model, "_declared_terms", None)
            if callable(declared):
                terms.extend(declared() or [])
            else:
                terms.append({
                    "name": "constitutive_model",
                    "value": None,
                    "description": f"{type(model).__name__} "
                                   f"(does not declare its terms)",
                })
        return terms

    @classmethod
    def describe_class(cls, depth=4):
        """The family: the equation it solves as the residual templates
        declared on the class, the terms it is given, the conditions it
        accepts, and its documentation — with no instance and no mesh."""
        import inspect
        from underworld3.utilities.describe import record
        from underworld3.utilities._api_tools import Template

        doc = (cls.__doc__ or "").strip()
        facts = {}
        public = _public_names(cls)
        if public:
            facts["public name"] = public[0] if len(public) == 1 else public
        for base, what in (("SNES_Stokes_SaddlePt", "velocity and pressure, a saddle point"),
                           ("SNES_MultiComponent", "several components"),
                           ("SNES_Vector", "a vector field"), ("SNES_Scalar", "a scalar field")):
            if any(b.__name__ == base for b in cls.__mro__):
                facts["unknown"] = what
                break
        forms = {}
        for name in ("F0", "F1", "PF0"):
            declared = None
            for base in cls.__mro__:
                if name in base.__dict__:
                    declared = base.__dict__[name]
                    break
            if declared is None:
                continue
            if isinstance(declared, Template):
                forms[name] = {"symbol": declared.name, "latex": None, "text": None,
                               "description": (declared.description or "").strip().split("\n")[0], "where": []}
            elif isinstance(declared, property):
                forms[name] = {"symbol": name, "latex": None, "text": None,
                               "description": (declared.__doc__ or "").strip().split("\n")[0], "where": []}
        terms = [{"name": attr, "symbol": None, "latex": None, "text": None, "units": None,
                  "description": what, "where": []}
                 for attr, what in (getattr(cls, "_solver_terms", None) or ())]
        conditions = []
        for method in sorted(m for m in dir(cls) if m.startswith("add_") and m.endswith("_bc")):
            fn = getattr(cls, method, None)
            conditions.append({"mechanism": method, "type": method[4:-3].replace("_", " "),
                               "boundary": "any", "latex": None,
                               "text": (getattr(fn, "__doc__", "") or "").strip().split("\n")[0] or None})
        try:
            from underworld3.utilities.capabilities import guides_for
            linked = guides_for(cls.__name__, *public)
            if linked:
                facts["guides"] = linked
        except Exception:
            pass
        return record("solver_family", cls.__name__, doc.split("\n")[0], documentation=doc or None,
                      facts=facts, forms=forms or None, terms=terms or None,
                      conditions=conditions or None, terms_declared=bool(terms))

    def _unpack_named_expressions(self, expression, level, depth, seen):
        """Named expressions inside ``expression``, and inside those.

        ``seen`` is shared across one description's expressions so a name met
        more than once is listed once.
        """
        import sympy

        out = []
        if level > depth:
            return out
        try:
            found = list(uw.function.fn_extract_expressions(expression))
        except Exception:
            # A value that is not an expression (a record, a number) has no
            # named sub-expressions to follow.
            return out
        # A value that IS a named expression — Parameters.diffusivity set
        # to the user's own uw.expression — contains no sub-expressions,
        # so extraction returns nothing and the user's name, units and
        # description would never appear. It is the child.
        if (hasattr(expression, "symbol") and hasattr(expression, "sym")
                and not any(e is expression for e in found)):
            found.append(expression)
        for named in sorted(found, key=lambda e: str(getattr(e, "symbol", e))):
            symbol = str(getattr(named, "symbol", named))
            if symbol in seen:
                continue
            seen.add(symbol)
            value = getattr(named, "sym", None)
            description = str(getattr(named, "description", "") or "")
            out.append({
                "symbol": symbol,
                "latex": sympy.latex(value) if value is not None else None,
                "value": str(value) if value is not None else None,
                "units": (str(named.units)
                          if getattr(named, "units", None) else None),
                "description": ("" if description == "No description provided"
                                else description),
                "where": (self._unpack_named_expressions(value, level + 1, depth, seen)
                          if value is not None else []),
            })
        return out

    def _describe_forms(self, depth=4):
        """The residual forms this solver assembles, as ``{name: record}``.

        ``SolverBaseClass``'s ``F0``/``F1`` are guards that raise; a solver
        whose rows are not templates overrides this method to report them.
        """
        import sympy

        forms, seen = {}, set()
        # SolverBaseClass's F0/F1 are guards that raise. A solver that declares
        # its terms but has replaced none of the template properties takes its
        # rows some other way -- SNES_MixedField takes (F0, F1) pairs -- so
        # having no templates is not an error to describe. It is only that
        # case: a solver which declares terms and overrides some templates but
        # not others still meets the guard below, which is the developer error
        # it exists to report.
        declares_terms = getattr(type(self), "_solver_terms", None) is not None
        inherits_every_template = all(
            getattr(type(self), guard, None) is getattr(SolverBaseClass, guard, None)
            for guard in ("F0", "F1", "PF0")
        )
        for name in ("F0", "F1", "PF0"):
            if declares_terms and inherits_every_template:
                continue
            template = getattr(self, name, None)
            if template is None:
                continue
            expression = getattr(template, "sym", None)
            if expression is None:
                continue
            # The template's own symbol and docstring are the equation's
            # published names; they belong beside its value.
            declared = getattr(type(self), name, None)
            forms[name] = {
                "symbol": getattr(declared, "name", None),
                "description": (getattr(declared, "__doc__", "") or "").strip().split("\n")[0],
                "latex": sympy.latex(expression),
                "text": str(expression),
            }
            forms[name]["where"] = self._unpack_named_expressions(expression, 1, depth, seen)
        # A coupled volume field's own equation (add_coupled_field), solved with
        # these: part of what the solver solves.
        for coupled in getattr(self, "_coupled_fields", None) or []:
            fname = getattr(coupled.field, "clean_name", coupled.field.name)
            for part, expression in (("F0", coupled.F0), ("F1", coupled.F1),
                                     ("momentum flux", coupled.momentum_flux)):
                if expression is None:
                    continue
                key = f"{fname}: {part}"
                forms[key] = {
                    "symbol": f"{part}[{fname}]",
                    "description": f"coupled field {fname}, solved with the flow",
                    "latex": sympy.latex(expression),
                    "text": str(expression),
                }
                forms[key]["where"] = self._unpack_named_expressions(
                    expression, 1, depth, seen
                )
        return forms

    def describe(self, depth=4):
        """What this solver solves, as data.

        The residual templates with their symbols and descriptions, the named
        expressions they contain — expanded RECURSIVELY, so a constitutive
        model written in terms of further named quantities is followed rather
        than printed as one opaque value — and the boundary conditions.

        One description, two consumers. :meth:`view` renders it for a reader
        and the run transcript serialises it, so the equation a note quotes and
        the equation the run recorded cannot drift apart.

        Parameters
        ----------
        depth : int, default 4
            How far to follow named expressions into each other. A cycle stops
            at the symbol that repeats, whatever the depth.

        Returns
        -------
        dict
        """
        import sympy

        forms = self._describe_forms(depth)

        mechanisms = self._constraint_mechanisms()
        conditions = []
        for kind in ("essential", "natural"):
            for bc in mechanisms[kind]:
                function = getattr(bc, "fn", None)
                if function is None:
                    function = getattr(bc, "fn_f", None)
                conditions.append({
                    "mechanism": kind,
                    "type": str(getattr(bc, "type", kind)),
                    "boundary": str(getattr(bc, "boundary", "?")),
                    "latex": sympy.latex(function) if function is not None else None,
                    "text": str(function) if function is not None else None,
                })
        # Rotated free-slip is applied by machinery outside the solver, but the
        # solver holds what was asked for — so a description that skipped it
        # would report "no boundary conditions" for a model whose entire
        # boundary treatment is rotated.
        datum = getattr(self, "_rotated_freeslip_datum", None) or {}
        for boundary, normal in mechanisms["rotated_freeslip"]:
            value = datum.get(boundary)
            conditions.append({
                "mechanism": "rotated_freeslip",
                "type": "rotated free-slip" if value is None
                        else "rotated normal datum",
                "boundary": str(boundary),
                "latex": sympy.latex(value) if value is not None else r"\mathbf{u}\cdot\hat{\mathbf{n}} = 0",
                "text": str(value) if value is not None else "u . n = 0",
                "normal": "mesh" if normal is None else str(normal),
            })
        for field, bc in mechanisms["coupled_essential"]:
            function = getattr(bc, "fn", None)
            conditions.append({
                "mechanism": "coupled_essential",
                "type": f"dirichlet on {getattr(field, 'clean_name', field.name)}",
                "boundary": str(getattr(bc, "boundary", "?")),
                "latex": sympy.latex(function) if function is not None else None,
                "text": str(function) if function is not None else None,
            })
        for fault in mechanisms["fault_contact"]:
            conditions.append({
                "mechanism": "fault_contact",
                "type": "fault contact",
                "boundary": str(getattr(fault, "name", fault)),
                "latex": None, "text": None,
            })

        terms = self._declared_terms()
        described_terms = None
        if terms is not None:
            described_terms = []
            for term in terms:
                value = term.get("value")
                # Not every declared term is a mathematical expression: a
                # natural condition is a record of what was given (a label, a
                # component array, a matrix of values, PETSc ids), and sympy
                # renders such a record as the repr of a Python tuple -- which
                # is neither LaTeX nor the equation. A term that is not a
                # symbolic expression is reported as text alone.
                symbolic = isinstance(value, (sympy.Basic, sympy.MatrixBase))
                described_terms.append({
                    "name": term.get("name"),
                    "description": term.get("description", ""),
                    "latex": sympy.latex(value) if symbolic else None,
                    "text": str(value) if value is not None else None,
                    "where": (self._unpack_named_expressions(value, 1, depth, set())
                              if value is not None else []),
                })

        unknown = getattr(getattr(self, "u", None), "name", None)
        dim = getattr(self.mesh, "dim", None)
        summary = f"{type(self).__name__}" + (f" for {unknown}" if unknown else "") + (f", {dim}-D" if dim else "")
        # what the solver contains: its constitutive model and its histories,
        # each describing itself one level down
        children = []
        for child in (getattr(self, "constitutive_model", None),
                      getattr(self, "DuDt", None), getattr(self, "DFDt", None)):
            if child is None or not hasattr(child, "describe"):
                continue
            try:
                children.append(child.describe(depth=max(depth - 1, 0)))
            except Exception:
                continue
        return {
            "kind": "solver",
            "name": type(self).__name__,
            "summary": summary,
            "solver": type(self).__name__,
            "unknown": unknown,
            "dim": dim,
            "cdim": getattr(self.mesh, "cdim", None),
            "forms": forms,
            "boundary_conditions": conditions,
            "terms": described_terms,
            "terms_declared": terms is not None,
            "children": children,
        }



    def _reset_rotated_solver_cache(self):
        """Release the rotated-free-slip cross-solve workspace (rotated_bc
        cache: Q/Qt, the PtAP'd operator, the fieldsplit KSP/PC) before any
        solver/DM teardown — those PETSc objects reference the current DM row
        layout and must not survive it. No-op for solvers without the cache
        (getattr guard: only SNES_Stokes_SaddlePt ever populates it). The
        last solve's result dict (``_rotated_freeslip_info``) is NOT dropped:
        its reaction vector is independent of the cache and the σ_nn /
        dynamic-topography recoveries may still need it."""
        cache = getattr(self, "_rotated_linear_cache", None)
        # Null BEFORE destroying: an exception mid-destroy must leave objects
        # unreachable (leaked-but-safe), never a half-destroyed cache a later
        # reset would double-destroy (#543 review, m4).
        self._rotated_linear_cache = None
        if cache is not None:
            from underworld3.utilities.rotated_bc import _destroy_rotated_linear_cache
            _destroy_rotated_linear_cache(cache)

    @property
    def reset(self):
        """Scoped resets of this solver: ``solver.reset.conditions()``,
        ``.nullspace()`` (Stokes family), ``.discretisation()`` and ``.all()``.
        ``solver.reset.scopes`` lists them. See :class:`SolverReset`."""
        return SolverReset(self)

    def _reset(self):
        """Deprecated: use ``solver.reset.all()`` (or a narrower scope).

        Kept as an alias of ``reset.all()``: what its callers mean, a new
        boundary-value problem on the same solver and fields. It used to clear
        only the essential and natural conditions and the discretisation, and
        kept the rotated and constraint conditions and the Stokes nullspace
        objects of the problem it tore down (#1169)."""
        import warnings
        warnings.warn(
            "solver._reset() is deprecated: use solver.reset.all() to pose a new "
            "problem, or a narrower scope (solver.reset.scopes lists them)",
            FutureWarning, stacklevel=2)
        self.reset.all()

    def _reset_discretisation(self):
        """Drop the DM, its hierarchy and the SNES; the next solve rebuilds them."""
        self._reset_rotated_solver_cache()
        # A teardown means the next solve is a different discrete problem: a resume
        # anchor from the old problem's ||F0|| must not survive into it.
        self._resume_abs_target = None

        if self.snes is not None:
            # Drop the instrumentation's references to this SNES's KSP hierarchy first,
            # or destroy() only decrements and the old hierarchy stays resident.
            if getattr(self, "_instrumentation", None) is not None:
                self._instrumentation.release()
            self.snes.destroy()
            self.snes = None

        if self.dm is not None:
            # The field split's index sets and sub-DMs are the old DM's.
            for is_set, subdm in (getattr(self, "_subdict", None) or {}).values():
                is_set.destroy()
                subdm.destroy()
            self._subdict = {}

            for coarse_dm in self.dm_hierarchy:
                coarse_dm.destroy()

            self.dm = None
            self.dm_hierarchy = [None]

        # The nullspace objects are numbered on the DM just dropped. _build forgets
        # them only when it finds a DM to tear down, which after this it does not,
        # so a solve through conditions() or discretisation() used them on the new
        # numbering: #1169 again (reason -6, PETSc error 75, a hang at np 3).
        if hasattr(self, "_reset_stokes_nullspace"):
            self._reset_stokes_nullspace()
        if hasattr(self, "_constant_nullspace_obj"):
            self._constant_nullspace_obj = None

        self.is_setup = False

    @property
    def solve_report(self):
        """Difficulty / convergence record of the most recent solve (read-only).

        A :class:`~underworld3.systems.solve_report.SolveReport` populated by default after
        every ``solve()`` — no opt-in. ``None`` before the first solve. Exposes the converged
        reason, nonlinear/linear iteration counts, final and initial ‖F‖, the residual
        reduction and contraction ρ, and the residual ladder. See also ``solve_history`` and
        ``estimate_difficulty``.
        """
        return self._solve_report

    @solve_report.setter
    def solve_report(self, value):
        raise AttributeError("solve_report is read-only (set by solve()).")

    @property
    def solve_history(self):
        """Bounded trail of recent :class:`SolveReport`s (read-only, most recent last).

        A ``collections.deque`` (``maxlen=32``) so continuation / time-stepping loops can read
        difficulty trends without logging each solve themselves.
        """
        return self._solve_history

    @solve_history.setter
    def solve_history(self, value):
        raise AttributeError("solve_history is read-only (set by solve()).")

    def _snapshot_numerics(self):
        """Record the numerical configuration in force for the NEXT ``snes.solve`` (#806).

        Read from the live PETSc objects, not from ``petsc_options``: a path that switches
        a setting for the duration of one solve (the continuation ramp's line search and
        atol, the difficulty probe's max_it) restores it before the report is captured,
        so only a snapshot taken here, at the call, shows what actually ran. Stored for
        :meth:`_capture_solve_report`. Read-only: nothing is set up or changed.
        """
        snes = self.snes
        cfg = {}

        def _safe(fn, default=None):
            # Sanctioned swallow: a getter PETSc refuses on this object/state (e.g. a PC
            # not yet set up) leaves the field at its honest "unavailable" value.
            try:
                return fn()
            except Exception:
                return default

        rtol, atol, stol, max_it = snes.getTolerances()
        cfg["snes"] = dict(type=snes.getType(), rtol=rtol, atol=atol, stol=stol,
                           max_it=max_it,
                           max_funcs=_safe(snes.getMaxFunctionEvaluations),
                           ew=bool(_safe(snes.getUseEW, False)))
        if cfg["snes"]["ew"]:
            cfg["snes"]["ew_params"] = _safe(snes.getParamsEW)
        # ⚠️ SNESGetNPC CREATES a nonlinear preconditioner when there is none, and the solve
        # then runs it (measured: DIVERGED_INNER at iteration 0). Ask first.
        if _safe(snes.hasNPC, False):
            cfg["snes"]["npc"] = _safe(lambda: snes.getNPC().getType())
        # SNESGetLineSearch also creates one when absent; only line-search SNES types
        # own one to report.
        ls = (_safe(snes.getLineSearch)
              if cfg["snes"]["type"] in ("newtonls", "nrichardson", "ncg", "qn",
                                         "ngmres", "anderson", "ms")
              else None)
        if ls is not None:
            cfg["linesearch"] = dict(type=_safe(ls.getType), order=_safe(ls.getOrder),
                                     tolerances=_safe(ls.getTolerances))

        def _ksp(k):
            kr, ka, kd, km = k.getTolerances()
            pc = k.getPC()
            d = dict(prefix=_safe(k.getOptionsPrefix), type=_safe(k.getType), rtol=kr,
                     atol=ka, divtol=kd, max_it=km, pc=_safe(pc.getType))
            # The Krylov restart decides whether a near-null mode of the operator can be
            # resolved at all (measured on the Spiegelman notch: a yielded layer gives the
            # Newton velocity block a mechanism mode; FGMRES(30) stalls on it with NO
            # progress, FGMRES(100) converges). petsc4py has no getter; read the option
            # PETSc read, with PETSc's default.
            if d["type"] in ("gmres", "fgmres", "lgmres", "dgmres", "pgmres", "pipefgmres"):
                pfx = d["prefix"] or ""
                d["restart"] = _safe(lambda: PETSc.Options().getInt(pfx + "ksp_gmres_restart", 30), 30)
            return d, pc

        ksp = _safe(snes.getKSP)
        if ksp is not None:
            cfg["ksp"], pc = _ksp(ksp)
        # The fieldsplit sub-solvers are read AFTER the solve (_capture_solve_report):
        # before the first solve the PC is not set up, and PCFieldSplitGetSubKSP then
        # errors (and prints, even when caught). Nothing switches them per solve, so the
        # post-solve read is what ran.

        tangent = dict(consistent_jacobian=self.consistent_jacobian,
                       newton_pressure_coupling=getattr(self, "newton_pressure_coupling", True))
        # alpha only where it is live: the blended Jacobian (a warm-up compiled it, or
        # the continuation ramp). Its value before the solve is the one the solve
        # starts from; the ramp's end value is added by _capture_solve_report.
        a = getattr(self, "_newton_alpha", None)
        if a is not None and (self.consistent_jacobian == "continuation"
                              or (self.consistent_jacobian is True and self._picard_blend)):
            tangent["alpha"] = _safe(lambda: float(a.sym))
        if self.consistent_jacobian == "continuation":
            tangent["continuation_alpha_start"] = self.continuation_alpha_start
            tangent["continuation_newton_at"] = self.continuation_newton_at
            tangent["continuation_linesearch"] = self.continuation_linesearch
            tangent["continuation_backoff"] = self.continuation_backoff
            tangent["continuation_bt_from"] = self.continuation_bt_from
        cfg["tangent"] = tangent
        # Model-level facts a solver class knows about its own formulation (the pressure
        # gauge for Stokes). Recorded WITH the numerics so a transcript can say what
        # convention a solve ran under without introspecting a live process.
        try:
            self._snapshot_model_facts(cfg)
        except Exception:
            # Sanctioned: formulation facts are a record, never a reason to stop a
            # solve; a class whose facts cannot be read records none.
            pass
        notes = cfg.pop("_warnings", ())
        self._numerics_at_solve = cfg
        self._emit_solve_notes(notes)
        return cfg

    def _emit_solve_notes(self, notes):
        """Emit formulation warnings noted by :meth:`_snapshot_model_facts`, once per
        solve (retries and re-entries snapshot again), attributed to the caller."""
        warned = getattr(self, "_warned_this_solve", None)
        if warned is None:
            warned = self._warned_this_solve = set()
        for msg in notes:
            if msg not in warned:
                warned.add(msg)
                _warn_from_caller(msg)

    def _snapshot_model_facts(self, cfg):
        """Add formulation facts to the solve configuration snapshot (``solve_report.config``).

        Base: nothing. Stokes adds ``cfg["gauge"]``: whether a pressure nullspace was
        requested and is attached, whether the rheology reads the pressure, pressure
        Dirichlet BCs and natural (open) boundaries — the facts that decide whether the
        pressure level a pressure-dependent yield law sees is physical or a gauge choice.
        """
        return

    def _capture_solve_report(self, *, bounded=False):
        """Record a SolveReport for the just-completed solve into ``self._solve_report`` and
        append it to ``self._solve_history``. Reads SNES state only (side-effect free).

        INVARIANT: every physical ``self.snes.solve(...)`` site must be followed by a call to
        this method, so that reporting covers every solve path — including any that returns
        early and bypasses ``_snes_solve_with_retries`` / ``_warn_on_divergence`` (e.g. the
        rotated-free-slip handoff in ``utilities/rotated_bc.py``). Do NOT anchor capture on
        ``_warn_on_divergence`` (some paths skip it).
        """
        from underworld3.systems.solve_report import (
            SolveReport, reason_string, contraction,
        )

        if getattr(self, "snes", None) is None:
            self._solve_report = None
            return None

        reason = int(self.snes.getConvergedReason())
        nl_its = int(self.snes.getIterationNumber())
        ksp_its = int(self.snes.getLinearSolveIterations())
        # Sanctioned swallows (each optional-field read below): PETSc raises from these
        # getters on SNES types/states that never computed the quantity (e.g. ksponly
        # before a function evaluation, builds without the counter). The report field
        # degrades to its honest "unavailable" value; nothing else is masked.
        try:
            fnorm = float(self.snes.getFunctionNorm())
        except Exception:
            fnorm = float("nan")
        try:
            fev = int(self.snes.getFunctionEvaluations())
        except Exception:
            fev = None
        try:
            hist = tuple(float(h) for h in self.snes.getConvergenceHistory()[0])
        except Exception:
            hist = ()
        # A Picard warm-up ran as its own snes.solve just before this one: count it, and
        # start the history (so fnorm0 and the reduction) at the cold residual.
        warm = getattr(self, "_picard_warmup_record", None)
        self._picard_warmup_record = None
        if warm:
            nl_its += warm["nl_its"]
            ksp_its += warm["ksp_its"]
            if warm["history"]:
                hist = warm["history"] + hist[1:]
        fnorm0 = hist[0] if hist else None
        reduction = (fnorm / fnorm0) if (fnorm0 not in (None, 0.0)) else None
        rho = contraction(hist)

        # Sub-solve work, and whether a wall-clock guard cut this solve short. Absent
        # for a solver whose instrumentation has never attached (no solve yet).
        instrumentation = self._instrumentation
        sub = instrumentation.sub_reports() if instrumentation is not None else {}
        deadline_expired = (instrumentation is not None
                            and instrumentation.deadline_expired)

        config = getattr(self, "_numerics_at_solve", None) or {}
        if warm and "tangent" in config:
            config["tangent"]["picard_warmup_its"] = warm["nl_its"]
        if "alpha" in config.get("tangent", {}):
            try:
                config["tangent"]["alpha_end"] = float(self._newton_alpha.sym)
            except (AttributeError, TypeError):
                # Sanctioned: no alpha container (never built); the start value stands
                pass
        # A continuation solve resets alpha to 0 after it ends (a clean Picard
        # tangent for the next step), so the live alpha read above is not where
        # this solve finished. Its own record is, and the iterations by tangent
        # are the breakdown the report otherwise loses: whether the frozen stage
        # found the basin or ran out (#778). Reset per solve in
        # _plan_picard_warmup, so a previous solve's stages are never reported.
        stages = getattr(self, "_continuation_stages", None)
        if stages and "tangent" in config:
            config["tangent"]["alpha_end"] = float(stages["final_alpha"])
            config["tangent"]["stages"] = dict(stages)
        self._note_hierarchy_build(config)
        _kcfg = config.get("ksp")
        # Only once a linear solve has run: before that the PC is not set up, and
        # PCFieldSplitGetSubKSP errors — printing to stderr even when caught (measured on
        # a zero-iteration build solve).
        if (_kcfg is not None and _kcfg.get("pc") == "fieldsplit" and "splits" not in _kcfg
                and ksp_its > 0):
            try:
                _splits = []
                for _sk in self.snes.getKSP().getPC().getFieldSplitSubKSP():
                    _r, _a, _d, _m = _sk.getTolerances()
                    _splits.append(dict(prefix=_sk.getOptionsPrefix(), type=_sk.getType(),
                                        rtol=_r, atol=_a, divtol=_d, max_it=_m,
                                        pc=_sk.getPC().getType()))
                _kcfg["splits"] = _splits
            except Exception:
                # Sanctioned swallow: a solve that failed before PC set-up has no
                # sub-solvers to report; the field stays absent.
                pass

        report = SolveReport(
            reason=reason,
            reason_str=reason_string(reason),
            converged=reason > 0,
            nl_its=nl_its,
            ksp_its=ksp_its,
            fnorm=fnorm,
            fnorm0=fnorm0,
            reduction=reduction,
            rho=rho,
            fev=fev,
            history=hist,
            bounded=bool(bounded),
            sub=sub,
            deadline_expired=deadline_expired,
            config=config,
        )
        self._numerics_at_solve = None       # never report a previous solve's config
        self._solve_report = report
        self._solve_history.append(report)
        self._record_solve_outcome(report)
        return report

    def _note_hierarchy_build(self, config):
        """Add to a report's ``config`` what the custom multigrid hierarchy's
        install did to its coarse levels: coarse unknowns sharing their fine
        images with others, merged exactly where a coarse level is not nested
        in the level above (#1101). A note of the build, not a preconditioner
        fallback: the hierarchy requested is the one installed."""
        merged = getattr(self, "_mg_merged_coarse_unknowns", None)
        if merged and merged["levels"]:
            config["multigrid_hierarchy"] = {
                "merged_coarse_unknowns": dict(merged["levels"]),
                "installs_with_merges": merged["installs_with_merges"]}
        # coarse fault copies the split-level transfer's repair left weak
        # (#1120): a coarse level that does not follow the fine one's move
        unrepaired = getattr(self, "_mg_unrepaired_fault_copies", None)
        if unrepaired:
            config.setdefault("multigrid_hierarchy", {})[
                "unrepaired_fault_copies"] = dict(unrepaired)

    def _capture_rotated_report(self, info):
        """Record a SolveReport for a rotated-free-slip solve, which runs its own
        ``ksp.solve()`` on the rotated operator (``utilities/rotated_bc.py``) and never
        touches ``self.snes`` — so the generic reader would see stale SNES state.

        The rotated result dict is the manual Newton loop's (``nonlinear_iterations``,
        ``ksp_its`` a per-increment LIST, an outer ``converged`` flag from the
        residual/step-norm tests, and ``ksp_reason`` the LAST increment's KSP code) —
        rendered with the KSP reason table, since the SNES table shares the integers
        but names different outcomes. A malformed dict raises: this reader and the
        dict in ``rotated_bc.py`` are a contract, and a silent fallback here
        previously masked a broken one."""
        from underworld3.systems.solve_report import SolveReport, ksp_reason_string

        info = info or {}
        reason = int(info.get("ksp_reason", 0))
        raw_its = info.get("ksp_its", 0)
        if isinstance(raw_its, (list, tuple)):
            ksp_its = int(sum(raw_its))                 # nonlinear: one count per Newton step
        else:
            ksp_its = int(raw_its)
        nl_its = int(info.get("nonlinear_iterations", 1))   # linear path = one outer solve
        if "converged" in info:
            # The nonlinear loop's own verdict. The last KSP reason alone would mislabel
            # a stalled Newton chain whose final linear solve happened to converge.
            converged = bool(info["converged"])
        else:
            converged = reason > 0
        rnorm = info.get("rnorm")
        fnorm = float(rnorm) if rnorm is not None else float("nan")
        rnorm0 = info.get("rnorm0")
        fnorm0 = float(rnorm0) if rnorm0 else None
        reduction = (fnorm / fnorm0) if (fnorm0 and fnorm == fnorm) else None
        # The rotated loop runs its own Krylov solves, so there is no SNES snapshot to
        # read; record the formulation facts the transcript needs (tangent, gauge,
        # regularisation) from the solver itself.
        config = dict(tangent=dict(consistent_jacobian=self.consistent_jacobian,
                                   newton_pressure_coupling=self.newton_pressure_coupling,
                                   path="rotated_freeslip"))
        # the Picard warm-up the loop took, under the key the standard path uses
        picard_steps = int((info or {}).get("picard_steps") or 0)
        if picard_steps:
            config["tangent"]["picard_warmup_its"] = picard_steps
        try:
            self._snapshot_model_facts(config)
        except Exception:
            # Sanctioned: formulation facts are a record; none is recorded on failure
            pass
        self._note_hierarchy_build(config)
        self._emit_solve_notes(config.pop("_warnings", ()))
        report = SolveReport(
            reason=reason, reason_str=ksp_reason_string(reason), converged=converged,
            nl_its=nl_its, ksp_its=ksp_its, fnorm=fnorm,
            fnorm0=fnorm0, reduction=reduction, rho=None, fev=None, history=(),
            bounded=False, config=config,
        )
        self._solve_report = report
        self._solve_history.append(report)
        self._record_solve_outcome(report)
        return report

    def guard(self, *, wall_per_step):
        r"""Bound the wall-clock time of each Newton step. Opt-in; changes termination.

        A hard nonlinear solve can grind for hours *inside a single Newton step*, and no
        iteration cap can stop it: the grind happens within one outer Krylov iteration,
        so the counter the cap watches never advances. Nor can a Python timer stop it —
        Python runs signal handlers only between bytecodes, and control is inside PETSc
        the whole time. The deadline therefore lives in PETSc's own convergence tests,
        where it is checked between the *inner* iterations of the fieldsplit blocks.

        When the budget runs out the solve stops with ``DIVERGED_LINEAR_SOLVE`` and
        ``solve_report.deadline_expired`` set, leaving the current iterate in the fields.
        It is a report, not an error: a continuation driver reads it and steps back.

        Parameters
        ----------
        wall_per_step : float
            Seconds of wall clock allowed per Newton step. The clock restarts at the
            beginning of every step, so a solve taking ``n`` steps may run for up to
            roughly ``n * wall_per_step`` seconds. Once the deadline fires it stays
            fired for the rest of that ``solve()`` call, so a Picard-to-Newton
            continuation or a warm-start retry cannot quietly buy itself a fresh
            budget.

        Notes
        -----
        The budget is enforced at inner-iteration granularity, so the overrun beyond it
        is at most the cost of one multigrid cycle. In parallel the expiry decision is
        reduced over the solver's communicator, because PETSc deadlocks if convergence
        tests return different verdicts on different ranks.

        Not available with rotated free-slip BCs: that path runs its own Krylov loop
        outside ``self.snes`` (``utilities/rotated_bc.py``), which the deadline cannot
        reach — so arming a guard there would look like protection and provide none.

        On a solver's FIRST solve the fieldsplit blocks do not exist until PETSc has set
        up the preconditioner, part-way through that solve, so the first preconditioner
        application runs unguarded. Every solve after that is fully covered. A driver
        that needs the first one covered should do one cheap solve before arming.

        Examples
        --------
        >>> stokes.guard(wall_per_step=150.0)
        >>> stokes.solve()
        >>> if stokes.solve_report.deadline_expired:
        ...     ...                      # too hard at these parameters; back off
        >>> stokes.unguard()

        See Also
        --------
        unguard : remove the deadline.
        estimate_difficulty : bound the *work* (an iteration count) instead.
        """
        if getattr(self, "_rotated_freeslip_bcs", None) \
                or getattr(self, "_fault_contact_faults", None):
            raise NotImplementedError(
                "guard() is not available with rotated free-slip / fault-contact "
                "BCs: that path runs "
                "its own Krylov loop outside self.snes (utilities/rotated_bc.py), so "
                "the deadline cannot reach it and the guard would be silently inert."
            )
        self._solver_instrumentation().arm(wall_per_step)

    def unguard(self):
        """Remove the wall-clock deadline set by :meth:`guard`, restoring PETSc defaults."""
        if self._instrumentation is not None:
            self._instrumentation.disarm()

    def _solver_instrumentation(self):
        """The solver's PETSc instrumentation, created on first use."""
        if self._instrumentation is None:
            from underworld3.systems.solver_health import SolverInstrumentation
            self._instrumentation = SolverInstrumentation()
            # Its callbacks on the KSPs hold it, and it holds the KSPs: a cycle
            # through PETSc that Python's collector cannot see. _reset breaks it
            # when the SNES is torn down; a solver that is simply dropped needs
            # it broken when it is collected, or its KSP tree stays (#1041).
            weakref.finalize(self, self._instrumentation.release).atexit = False
        return self._instrumentation

    def estimate_difficulty(self, max_nl_its, *, warm=True, **solve_kwargs):
        """Run a bounded, resumable solve to *estimate solver difficulty* and return its report.

        Caps the solve at ``max_nl_its`` nonlinear iterations (for THIS call only), runs the
        normal ``solve()`` — which leaves the partial iterate in the fields — and returns the
        :class:`SolveReport` (``bounded=True``). The reported effort (iterations, residual
        reduction, contraction ρ) IS the difficulty estimate. Continue losslessly with another
        ``estimate_difficulty(warm=True)`` (a large cap runs it to completion); a chunked
        start/stop/restart chain terminates at the same point an uninterrupted solve would,
        because the chain anchors convergence to the original ‖F0‖.

        This bounds *solver work predictably* (an iteration count) — it is NOT a wall-time limit.

        Parameters
        ----------
        max_nl_its : int
            Cap on nonlinear (SNES) iterations for this call.
        warm : bool, default True
            ``True`` continues from the current fields (a restart within a chain);
            ``False`` starts a fresh chain from a zero initial guess.
        **solve_kwargs
            Forwarded to ``solve()`` (e.g. ``timestep``, ``picard`` for Stokes/VE).
            ``zero_init_guess`` is owned by ``warm`` and ``divergence_retries`` by the
            probe (always 0) — passing either raises.

        Returns
        -------
        SolveReport
            The (``bounded=True``) report for this capped solve; also available as
            ``self.solve_report``.

        Notes
        -----
        Not available with rotated free-slip BCs: that path solves outside
        ``self.snes``, so the cap and anchor cannot reach it. Under
        ``consistent_jacobian="continuation"`` the cap applies to the one ramped
        solve (Picard and Newton iterations together).
        """
        if getattr(self, "_rotated_freeslip_bcs", None) \
                or getattr(self, "_fault_contact_faults", None):
            raise NotImplementedError(
                "estimate_difficulty() is not available with rotated free-slip / "
                "fault-contact BCs: "
                "that path solves outside self.snes (utilities/rotated_bc.py), so the "
                "iteration cap and resume anchor cannot be applied to it."
            )
        if "zero_init_guess" in solve_kwargs:
            raise TypeError(
                "estimate_difficulty() sets the initial guess from warm= "
                "(warm=False starts a fresh chain from zero); do not pass zero_init_guess."
            )
        if solve_kwargs.get("divergence_retries"):
            raise TypeError(
                "estimate_difficulty() does not accept divergence_retries: a capped probe "
                "ends DIVERGED_MAX_IT by design, and retrying on it would run multiples of "
                "the advertised cap."
            )
        if not warm:
            self._resume_abs_target = None      # fresh chain: forget any prior anchor
        self._difficulty_probe = True
        self._difficulty_max_it = int(max_nl_its)
        try:
            self.solve(zero_init_guess=(not warm), **solve_kwargs)
        finally:
            self._difficulty_probe = False
            self._difficulty_max_it = None

        # Anchor lifecycle. A CONVERGED probe ends the chain: clear the anchor so it
        # cannot leak into a later chain on different physics. This also covers the
        # warm first call on an already-converged state — its ||F0|| is the *converged*
        # residual, and anchoring to tolerance*||F_converged|| would set an unreachable
        # target that silently degrades the chain to restart-relative semantics.
        # An UNCONVERGED (capped) probe with no anchor yet establishes the chain,
        # anchored to the original ||F0||: subsequent warm restarts — including a
        # large-cap call to run to completion — terminate at tolerance*||F0||, the same
        # point an uninterrupted solve would, regardless of where the caps fell. The
        # anchor is consulted ONLY under _difficulty_probe (see
        # _snes_solve_with_retries), so plain solves are unaffected.
        report = self._solve_report
        if report is not None and report.converged:
            self._resume_abs_target = None
        elif self._resume_abs_target is None and report is not None:
            f0 = report.fnorm0
            if f0:
                self._resume_abs_target = self.tolerance * float(f0)
        return report

    def get_snes_diagnostics(self):
        """
        Extract comprehensive SNES convergence diagnostics with string representations.

        Returns:
        --------
        dict
            Comprehensive convergence diagnostics including:
            - converged: bool - Whether solver converged
            - diverged: bool - Whether solver diverged
            - convergence_reason: int - Numerical convergence reason
            - convergence_reason_string: str - Human-readable convergence reason
            - snes_iterations: int - Number of SNES iterations
            - linear_iterations: int - Total number of linear iterations
            - zero_iterations: bool - Whether SNES took zero iterations
            - tolerances: dict - SNES tolerance settings
        """

        if not hasattr(self, 'snes') or self.snes is None:
            return {
                'error': 'SNES not initialized - call solve() first',
                'snes_available': False
            }

        # Get basic convergence info
        converged_reason = self.snes.getConvergedReason()
        snes_iterations = self.snes.getIterationNumber()
        linear_iterations = self.snes.getLinearSolveIterations()
        rtol, atol, stol, maxit = self.snes.getTolerances()

        # Determine convergence status
        converged = converged_reason > 0
        diverged = converged_reason < 0

        # Format "NAME - explanation" from the class-level table shared with
        # _warn_on_divergence.
        if converged_reason in self._convergence_reasons:
            _name, _explanation = self._convergence_reasons[converged_reason]
            convergence_reason_string = f"{_name} - {_explanation}"
        else:
            convergence_reason_string = f"UNKNOWN_CONVERGENCE_REASON_{converged_reason}"

        return {
            'snes_available': True,
            'converged': converged,
            'diverged': diverged,
            'convergence_reason': converged_reason,
            'convergence_reason_string': convergence_reason_string,
            'snes_iterations': snes_iterations,
            'linear_iterations': linear_iterations,
            'zero_iterations': snes_iterations == 0,
            'linear_solver_failed': converged_reason == -3,
            'nan_residual': converged_reason == -4,
            'tolerances': {
                'relative_tolerance': rtol,
                'absolute_tolerance': atol,
                'step_tolerance': stol,
                'max_iterations': maxit
            }
        }

    def check_snes_convergence(self, raise_on_divergence=True, print_diagnostics=False):
        """
        Check SNES convergence and optionally raise exceptions or print diagnostics.

        Parameters:
        -----------
        raise_on_divergence : bool
            Whether to raise an exception if solver diverged
        print_diagnostics : bool
            Whether to print diagnostic information

        Returns:
        --------
        dict
            SNES diagnostics

        Raises:
        -------
        RuntimeError
            If solver diverged and raise_on_divergence=True
        """

        diagnostics = self.get_snes_diagnostics()

        if not diagnostics.get('snes_available', False):
            if raise_on_divergence:
                raise RuntimeError(diagnostics.get('error', 'SNES diagnostics not available'))
            return diagnostics

        if print_diagnostics:
            print(f"\n=== SNES DIAGNOSTICS ===")
            print(f"Status: {'✓ CONVERGED' if diagnostics['converged'] else '✗ DIVERGED'}")
            print(f"Reason: {diagnostics['convergence_reason_string']}")
            print(f"Iterations: {diagnostics['snes_iterations']} SNES, {diagnostics['linear_iterations']} linear")

            tol = diagnostics['tolerances']
            print(f"Tolerances: rtol={tol['relative_tolerance']:.1e}, "
                  f"atol={tol['absolute_tolerance']:.1e}")

            # Issue-specific warnings
            if diagnostics['zero_iterations']:
                print(f"⚠️  WARNING: Zero SNES iterations!")
                print(f"   Possible scaling issues - consider geological scaling")

            if diagnostics['linear_solver_failed']:
                print(f"⚠️  LINEAR SOLVER FAILURE!")
                print(f"   Often caused by poor matrix conditioning")

        # Raise exception if requested and solver diverged
        if diagnostics['diverged'] and raise_on_divergence:
            error_msg = f"SNES solver diverged: {diagnostics['convergence_reason_string']}\n"
            error_msg += f"Iterations: {diagnostics['snes_iterations']} SNES, {diagnostics['linear_iterations']} linear"

            if diagnostics['zero_iterations']:
                error_msg += "\nZERO ITERATIONS: Scaling or tolerance issues likely"
                error_msg += "\nSUGGESTION: Try geological scaling"

            if diagnostics['linear_solver_failed']:
                error_msg += "\nLINEAR SOLVER FAILURE: Matrix conditioning problems"
                error_msg += "\nSUGGESTION: Check scaling or solver options"

            raise RuntimeError(error_msg)

        return diagnostics

    def solve_with_diagnostics(self,
                              check_convergence=True,
                              raise_on_divergence=False,
                              print_diagnostics=False,
                              **solve_kwargs):
        """
        Solve with automatic SNES convergence checking and diagnostics.

        Parameters:
        -----------
        check_convergence : bool
            Whether to check convergence after solving
        raise_on_divergence : bool
            Whether to raise exception on divergence
        print_diagnostics : bool
            Whether to print diagnostic information
        **solve_kwargs
            Additional arguments passed to solve()

        Returns:
        --------
        dict or None
            SNES diagnostics if check_convergence=True, None otherwise

        Raises:
        -------
        RuntimeError
            If solver diverged and raise_on_divergence=True
        """

        # Call the original solve method
        self.solve(**solve_kwargs)

        # Check convergence if requested
        if check_convergence:
            return self.check_snes_convergence(
                raise_on_divergence=raise_on_divergence,
                print_diagnostics=print_diagnostics
            )

        return None

    # SNES convergence reasons: code -> (NAME, explanation). The NAMES are the same
    # table as solve_report.REASON_STRINGS, kept here with an explanation string for
    # get_convergence_diagnostics (formats "NAME - explanation") and _warn_on_divergence
    # (uses NAME only). Both copies are pinned to petsc4py's enum by test_1055 — the
    # positive codes here were shifted by one until 2026-07 (there is no code 1, and a
    # step-norm stop was reported as CONVERGED_ITS).
    _convergence_reasons = {
        # Positive reasons = converged
        2: ("CONVERGED_FNORM_ABS", "||F|| < atol"),
        3: ("CONVERGED_FNORM_RELATIVE", "||F|| < rtol*||F_initial||"),
        4: ("CONVERGED_SNORM_RELATIVE", "||x|| < stol"),
        5: ("CONVERGED_ITS", "Maximum iterations reached"),
        # Zero = still iterating (shouldn't see after solve)
        0: ("CONVERGED_ITERATING", "Still iterating (unexpected after solve)"),
        # Negative reasons = diverged
        -1: ("DIVERGED_FUNCTION_DOMAIN", "Function domain error"),
        -2: ("DIVERGED_FUNCTION_COUNT", "Too many function evaluations"),
        -3: ("DIVERGED_LINEAR_SOLVE", "Linear solver failed"),
        -4: ("DIVERGED_FUNCTION_NANORINF", "||F|| is Not-a-Number or infinite"),
        -5: ("DIVERGED_MAX_IT", "Maximum iterations exceeded"),
        -6: ("DIVERGED_LINE_SEARCH", "Line search failed"),
        -7: ("DIVERGED_INNER", "Inner solve failed"),
        -8: ("DIVERGED_LOCAL_MIN", "Local minimum reached"),
        -9: ("DIVERGED_DTOL", "||F|| increased by divtol"),
        -10: ("DIVERGED_JACOBIAN_DOMAIN", "Jacobian calculation failed"),
        -11: ("DIVERGED_TR_DELTA", "Trust region delta too small"),
        -13: ("DIVERGED_OBJECTIVE_DOMAIN", "Objective function domain error"),
        -14: ("DIVERGED_OBJECTIVE_NANORINF", "Objective is Not-a-Number or infinite"),
    }

    def _warn_on_capped_sub_solves(self):
        """Warn when a fieldsplit sub-solve of this solve stopped at its iteration cap
        (#585, #625).

        PETSc does not count a sub-KSP that stops at its cap (``DIVERGED_ITS``) as a
        failure, so the outer solve can converge while the block never solved: the
        Schur operator is applied through the velocity solve, and a capped velocity
        block hands the pressure Krylov an operator that moves between applications.
        The count is in ``solve_report.sub[name].capped``; this says so at solve time,
        one warning per capped block. The message names the block and its cap only,
        and is attributed to the user's ``solve()`` line, so Python's warning filter
        shows it once per block and call site in a time loop; the counts stay in the
        report. Not during a bounded difficulty probe, whose caps are the point. Rank 0
        warns, after the solve has recorded its status on every rank; nothing
        collective. The native path only: the rotated loop reports its sub-solves in
        its own diagnostics (#625)."""
        report = getattr(self, "_solve_report", None)
        if report is None or self._difficulty_probe:
            return
        for name, sub in (getattr(report, "sub", None) or {}).items():
            if not getattr(sub, "capped", 0):
                continue
            cap = None
            try:
                for _sk in self.snes.getKSP().getPC().getFieldSplitSubKSP():
                    if (_sk.getOptionsPrefix() or "").endswith(f"fieldsplit_{name}_"):
                        cap = _sk.getTolerances()[3]
            except Exception:
                pass
            block = self._sub_solve_block_label(name)
            with uw.selective_ranks(0) as selected:
                if selected:
                    _warn_from_caller(
                        f"{type(self).__name__}: the {block} sub-solve stopped at its "
                        f"iteration cap{f' ({cap})' if cap is not None else ''} without "
                        f"converging, so the solve's convergence does not mean that block "
                        f"solved. Counts in solve_report.sub[{name!r}].capped. A higher "
                        f"fieldsplit_{name}_ksp_max_it helps only a block that converges "
                        f"slowly; one that stagnates needs a better preconditioner "
                        f"(#585, #625).", RuntimeWarning)

    def _warn_on_capped_rotated_sub_solves(self, info):
        """The rotated free-slip loop's counterpart of
        :meth:`_warn_on_capped_sub_solves` (#625). The loop solves its own
        fieldsplit-Schur KSP, and counts the applications of each sub-solve that
        stopped at its cap over the whole solve (``info["sub_capped"]``). One
        warning per capped block, attributed to the user's ``solve()`` line. Rank 0
        warns; the counts are the same on every rank, and nothing is collective."""
        capped = (info or {}).get("sub_capped") or {}
        for block, count in capped.items():
            if not count:
                continue
            with uw.selective_ranks(0) as selected:
                if selected:
                    _warn_from_caller(
                        f"{type(self).__name__}: the rotated free-slip {block} sub-solve "
                        f"stopped at its iteration cap without converging, in {count} "
                        f"application(s), so the solve's convergence does not mean that "
                        f"block solved. Counts in _rotated_freeslip_info['sub_capped'] "
                        f"(#625).", RuntimeWarning)

    def _refuse_unfactorable_pressure_preconditioner(self):
        """Raise on every rank when the solve failed because the pressure block's
        preconditioner hit a zero pivot (#1059); and make the next solve rebuild a
        preconditioner that failed.

        The pressure block's preconditioner matrix is the pressure mass matrix
        divided by the viscosity, so its entries scale as element size over
        viscosity. PETSc's LU and ILU treat a pivot below an ABSOLUTE tolerance
        (``_PETSC_ZERO_PIVOT``) as zero: with the viscosity large everywhere (a model
        in raw SI units) or across a large contrast, the factorisation fails, the
        solve stops, and the fields look like a solution. A warning is not enough.

        Only a failure the matrix explains is refused: the pressure PC failed with a
        zero pivot, or with a sub-preconditioner error (GASM reports its ILU blocks'
        zero pivots that way) while its smallest diagonal entry is within
        ``_PIVOT_SUSPECT`` of the tolerance. Any other failure keeps the diverged-solve
        warning. Collective: reached on every rank, since the SNES reason is global;
        the flags are reduced and the diagonal extremes are global reductions."""
        if self.snes.getConvergedReason() >= 0:
            return
        from petsc4py import PETSc
        ksp = self.snes.getKSP()
        # A PC that failed keeps its failed state: the next solve on this solver
        # failed again at iteration 0 with a healthy matrix, until a setup was
        # forced. The KSP reason is global, so every rank sets the flag alike.
        if ksp.getConvergedReason() == PETSc.KSP.ConvergedReason.DIVERGED_PCSETUP_FAILED:
            self._rebuild_after_pc_failure = True
        zero_pivot = (PETSc.PC.FailedReason.FACTOR_STRUCT_ZEROPIVOT,
                      PETSc.PC.FailedReason.FACTOR_NUMERIC_ZEROPIVOT,
                      PETSc.PC.FailedReason.SUBPC_ERROR)
        pressure = None
        try:
            for sub in ksp.getPC().getFieldSplitSubKSP():
                if (sub.getOptionsPrefix() or "").endswith("fieldsplit_pressure_"):
                    pressure = sub
        except Exception:
            pressure = None
        failed = int(pressure is not None
                     and pressure.getPC().getFailedReason() in zero_pivot)
        if not uw.mpi.comm.allreduce(failed, op=uw.MPI.MAX):
            return
        # Every rank has the same split, so either every rank found the pressure
        # block or none did; then the reductions below are skipped everywhere.
        if not uw.mpi.comm.allreduce(int(pressure is not None), op=uw.MPI.MIN):
            return
        diagonal = pressure.getOperators()[1].getDiagonal()
        diagonal.abs()
        smallest = diagonal.min()[1]
        largest = diagonal.max()[1]
        if smallest > _PIVOT_SUSPECT * _PETSC_ZERO_PIVOT:
            return                  # not the matrix's scale: the warning stands
        iterations = self.snes.getIterationNumber()
        held = "the initial guess" if iterations == 0 else "the last iterate"
        head = (
            f"{type(self).__name__}: the pressure block's preconditioner could not be "
            f"factored (a zero pivot), so the solve stopped at iteration {iterations} "
            f"and the fields hold {held}. That matrix is the pressure mass matrix "
            f"divided by the viscosity, and PETSc's factorisation treats pivots below "
            f"{_PETSC_ZERO_PIVOT:.2g} as zero; its diagonal runs from {smallest:.3g} to "
            f"{largest:.3g}. Where the limit falls depends on the element size as well "
            f"as the viscosity. ")
        if largest <= _RESCALABLE_SPAN * smallest:
            remedy = (
                f"The entries span a factor of {largest / smallest:.2g}, which one "
                f"rescaling brings into range: the viscosity is too large as a whole, "
                f"as in a model in raw SI units. Give the model reference quantities "
                f"(uw.get_default_model().set_reference_quantities(...), see the "
                f"units-system guide), so the viscosity it solves with is of order one.")
        else:
            remedy = (
                f"The entries span a factor of {largest / smallest:.2g}: a viscosity "
                f"contrast wider than one rescaling brings into range, which reference "
                f"quantities cannot remove, since they rescale every viscosity together. Setting solver.petsc_options["
                f"'fieldsplit_pressure_sub_pc_factor_zeropivot'] = 0 lets this "
                f"factorisation through, but a contrast this large can then defeat the "
                f"velocity multigrid as well (1e12 on a unit box needed a direct "
                f"velocity solve, fieldsplit_velocity_pc_type = 'lu'); a smaller "
                f"contrast is the robust remedy. Whether these should be defaults is "
                f"open.")
        raise RuntimeError(head + remedy + " (#1059)")

    def _warn_on_diverged_solve(self):
        """Warn when the solve diverged (#1059). The printed notice of
        ``_warn_on_divergence`` is easy to miss in a run's output, and a script carries
        on with whatever the fields hold, which after a failure at iteration 0 is the
        initial guess (u = 0 for a cold start). The message names the solver and the
        reason only, so the warning filter shows it once per reason and call site.
        Not for the stop a bounded difficulty probe asks for (DIVERGED_MAX_IT). Rank 0
        warns; nothing collective."""
        reason = self.snes.getConvergedReason()
        if reason >= 0 or (self._difficulty_probe and reason == -5):
            return
        _entry = self._convergence_reasons.get(reason)
        reason_str = _entry[0] if _entry is not None else f"UNKNOWN({reason})"
        held = ("the initial guess" if self.snes.getIterationNumber() == 0
                else "the last iterate")
        with uw.selective_ranks(0) as selected:
            if selected:
                _warn_from_caller(
                    f"{type(self).__name__}: the solve diverged ({reason_str}) and its "
                    f"fields hold {held}. solver.solve_report records the solve "
                    f"(#1059).", RuntimeWarning)

    def _sub_solve_block_label(self, name):
        """The block a fieldsplit sub-solve ``name`` solves, in words. A solver that
        splits by DM field index names its blocks "0", "1", ...; the label then lists
        the fields grouped in it (a constrained solve's block 1 is the pressure and
        its multipliers, solved as one Schur block)."""
        if not str(name).isdigit():
            return f"{name}"
        try:
            ids = [int(i) for i in str(self.petsc_options[f"pc_fieldsplit_{name}_fields"]).split(",")]
            fields = [self.dm.getField(i)[0].getName() for i in ids]
        except Exception:
            return f"field-{name}"
        return f"field-{name} ({' + '.join(fields)})"

    def _warn_on_divergence(self, phase="solve"):
        """Check SNES convergence and warn on genuine divergence.

        Parameters
        ----------
        phase : str
            Label for the report. (A ``"picard"`` phase that ignored
            ``DIVERGED_MAX_IT`` served the nrichardson warm-up removed in #791.)
        """

        reason = self.snes.getConvergedReason()

        if reason >= 0:
            return                          # converged -- nothing to report

        # Bounded difficulty probe: hitting the iteration cap (DIVERGED_MAX_IT) is
        # the intended stop, not a failure — the effort is reported, not warned.
        if self._difficulty_probe and reason == -5:
            return

        its = self.snes.getIterationNumber()
        _entry = self._convergence_reasons.get(reason)
        reason_str = _entry[0] if _entry is not None else f"UNKNOWN({reason})"

        uw.pprint(
            f"\nSNES {phase} diverged after {its} iterations: {reason_str}\n"
            f"  The solution vector may not have been updated.\n"
            f"  Use  <solver>.petsc_options.setValue('snes_converged_reason', None)\n"
            f"  and  <solver>.petsc_options.setValue('snes_monitor', None)\n"
            f"  to investigate.\n"
        )

    # Which reference a solve measures (#911). None follows the equation: a solve with
    # memory takes "increment", any other "stationary". Set on a solver to measure one
    # rule against the other on the same model.
    _convergence_reference_rule = None
    # The linear floor of the solve in progress, in ||F|| units; None outside one.
    _linear_floor = None

    def _carries_memory(self):
        """Whether this equation's residual carries the last step's answer forward,
        through a history of the unknown (``DuDt``) or of the flux (``DFDt``). The
        guess is then the last step's answer, and a step is measured against the
        change it makes."""
        unknowns = getattr(self, "Unknowns", None)
        return unknowns is not None and (getattr(unknowns, "DuDt", None) is not None
                                         or getattr(unknowns, "DFDt", None) is not None)

    def _weak_datum(self):
        """Whether a boundary term imposes a datum weakly: it depends on the unknowns
        and is nonzero at rest, as a Nitsche or penalty condition with a nonzero value
        does. Its term in F(0) is the penalty times the datum, with the coefficient at
        rest (for a shear-thinning law the viscosity at zero strain rate), so ||F(0)||
        measures the penalty rather than the forcing: on a Nitsche-driven power-law
        lid, a warm re-solve held to it was 70 to 1300 times less accurate than under
        PETSc's own test.

        A datum is read by its symbols, not its value: every UW expression whose value
        is a number is held as a symbol of its own before the term is unwrapped, so a
        lid ramped up from zero, or a Robin ambient set later, counts from the start
        (the value can change without a rebuild; read by value, a datum that was zero
        when first read stayed "no datum"). An expression whose
        value at rest cannot be decided counts too. Read once per set of boundary
        terms, keyed on the terms' hashes: an expression re-pointed in place between
        the unknown and a constant (``E.sym = ...``) keeps its hash, so the verdict is
        not read again until the boundary conditions change; such a model states its
        rule with ``_convergence_reference_rule``. The same on every rank."""
        bcs = tuple(getattr(self, "natural_bcs", None) or ())

        def _term_key(term):
            try:
                return hash(term)
            except TypeError:
                return id(term)

        key = tuple((id(bc),) + tuple(_term_key(getattr(bc, name, None))
                                      for name in ("fn_f", "fn_F", "fn_p")) for bc in bcs)
        if getattr(self, "_weak_datum_key", None) == key:
            return self._weak_datum_value
        from underworld3.function.expressions import (UWexpression, unwrap_expression,
                                                      _unwrap_for_compilation)

        def _held(expr):
            expr = sympy.sympify(expr)
            for _depth in range(64):
                found = expr.atoms(UWexpression)
                if not found:
                    break
                swap = {}
                for a in found:
                    value = sympy.sympify(unwrap_expression(a, mode="nondimensional"))
                    if not value.free_symbols and not value.atoms(sympy.Function):
                        swap[a] = sympy.Dummy(str(a))     # a constant: held as a symbol
                    else:
                        swap[a] = a.sym                   # open one level
                expr = expr.xreplace(swap)
            return expr

        X = sympy.Matrix(list(self.mesh.X))
        at_rest = {}
        unknowns = getattr(self, "Unknowns", None)
        for name in ("u", "p"):
            var = getattr(unknowns, name, None) if unknowns is not None else None
            if var is None:
                continue
            field = sympy.Matrix(var.sym)
            # the unknown and its gradient, which UW3 carries as functions of its own
            for f in field.atoms(sympy.Function) | field.jacobian(X).atoms(sympy.Function):
                at_rest[f] = 0
        found = False
        for bc in bcs:
            for term in (getattr(bc, "fn_f", None), getattr(bc, "fn_F", None),
                         getattr(bc, "fn_p", None)):
                if term is None:
                    continue
                t = sympy.Matrix(_unwrap_for_compilation(
                    sympy.Matrix(term).applyfunc(_held), return_self=False))
                if not (t.atoms(sympy.Function) & set(at_rest)):
                    continue                       # forcing: a traction, not a constraint
                if t.subs(at_rest).doit().is_zero_matrix is not True:
                    found = True
                    break
            if found:
                break
        self._weak_datum_key, self._weak_datum_value = key, found
        return found

    def _resolved_reference_rule(self):
        """``"increment"`` or ``"stationary"``: the reference this solve measures, from
        ``_convergence_reference_rule`` when set, else from the equation: a solve with
        memory (:meth:`_carries_memory`) or a weakly imposed datum (:meth:`_weak_datum`)
        measures its increment, where ``||F(0)||`` measures the whole field or the
        penalty. The rotated Newton loop reads it too. The same on every rank."""
        rule = self._convergence_reference_rule
        if rule is None:
            rule = ("increment" if self._carries_memory() or self._weak_datum()
                    else "stationary")
        if rule not in ("increment", "stationary"):
            raise ValueError(f"_convergence_reference_rule must be 'increment', "
                             f"'stationary' or None, not {rule!r}")
        return rule

    def _reference_residual(self, gvec):
        """The norm of the residual this equation measures its convergence against.

        A stationary equation measures the residual a cold start would see,
        ``||F(0)||`` with the boundary data in place. It depends on the forcing and the
        boundary data, not on the guess ``gvec``. An equation with memory
        (:meth:`_carries_memory`) returns 0, so a step is measured against its own
        first residual, PETSc's default: ``||F(0)||`` there measures the whole field,
        and rtol of it is 20 to 70 times looser than rtol of the step's change.

        The equation owns this declaration. An equation whose ``F(0)`` carries
        something no iterate measures overrides it: a nonzero velocity imposed weakly
        (its term scales with the viscosity at rest), a prescribed datum lift, a
        projected null space. COLLECTIVE when it evaluates ``F(0)``; the rule is the
        same on every rank."""
        if self._resolved_reference_rule() == "increment":
            return 0.0
        zero = gvec.duplicate()
        zero.set(0.0)
        F = gvec.duplicate()
        self.snes.computeFunction(zero, F)
        norm = F.norm()
        zero.destroy()
        F.destroy()
        return norm

    def _user_sets_outer_ksp_rtol(self):
        """Whether the outer KSP's rtol is one this solver's ``tolerance`` did not derive:
        set by the user, or by the library for a solve it wants tight (a projection).
        Each class's ``_TOLERANCE_DERIVED_KEYS`` says what ``tolerance`` writes; a class
        without the table derives ``ksp_rtol = 0.1 * tolerance``, and a table without
        the key (the saddle point, where Eisenstat-Walker owns it) derives none."""
        if not self.petsc_options.hasName("ksp_rtol"):
            return False
        table = getattr(self, "_TOLERANCE_DERIVED_KEYS", None)
        factor = 1.0e-1 if table is None else table.get("ksp_rtol")
        if factor is None:
            return True
        return self.petsc_options.getReal("ksp_rtol") != float(self._tolerance) * factor

    def _install_linear_floor_test(self, ksp):
        """Compose the linear floor with the outer KSP's own convergence test, once per
        KSP. The test is inactive outside a solve that sets ``self._linear_floor``.

        The floor is in ||F|| units, and the KSP may measure a preconditioned norm:
        GMRES with left preconditioning does, about 40 times under ||F|| on the scalar
        route, where the floor as an absolute tolerance stopped a Newton step's linear
        solve at its first residual. The test scales the floor into the KSP's own norm
        by the ratio of its first residual to ||b|| = ||F(x_k)||, so it is right in
        either norm. It runs in the KSP's convergence test rather than as a
        pre-solve, because Eisenstat-Walker is PETSc's pre-solve on the saddle-point
        route: EW sets the rtol, and the floor bounds it from below. It shares that
        test with the wall-clock guard through ``utilities/ksp_convergence_tests``,
        since petsc4py allows one Python test per KSP. While the SNES has not
        converged ||F(x_k)|| > T, so the floor asks for a reduction of at least
        ``1 / _LINEAR_TARGET_FRACTION``; the cap guards a route that stops elsewhere.
        The solver is held weakly: the KSP keeps the callback in a C-held context the
        garbage collector cannot see, and a strong reference would pin the solver.
        COLLECTIVE at its 0 (one norm)."""
        from underworld3.utilities import ksp_convergence_tests
        if ksp_convergence_tests.registered(ksp, "linear_floor"):
            return True
        import weakref
        solver_ref = weakref.ref(self)
        threshold = [0.0, 0.0]        # in the KSP's norm, and in ||F|| units

        def _below_the_floor(ksp, its, rnorm):
            solver = solver_ref()
            floor = None if solver is None else solver._linear_floor
            norm_type = ksp.getNormType()
            if floor is None or norm_type == PETSc.KSP.NormType.NONE:
                # no norm to test (PETSc passes 0): the floor would stop every
                # application at its first iteration
                return PETSc.KSP.ConvergedReason.ITERATING
            if its == 0:
                bnorm = ksp.getRhs().norm()
                cap = min(floor / bnorm, _LINEAR_TARGET_FRACTION) if bnorm > 0.0 else 0.0
                threshold[0] = cap * rnorm
                threshold[1] = cap * bnorm          # the floor in ||F|| units, capped
                return PETSc.KSP.ConvergedReason.ITERATING
            if rnorm > threshold[0]:
                return PETSc.KSP.ConvergedReason.ITERATING
            if norm_type == PETSc.KSP.NormType.UNPRECONDITIONED:
                return PETSc.KSP.ConvergedReason.CONVERGED_ATOL
            # A preconditioned norm is scaled by its first ratio to ||b||, which need
            # not hold as the iteration goes; the true residual decides. Stopping on
            # the estimate alone left the true residual above the floor and cost
            # Newton a step (test_0009, a warm nonlinear
            # Poisson). Every rank reaches this test with the same rnorm. COLLECTIVE.
            r = ksp.buildResidual()
            true = r.norm()
            r.destroy()
            if true <= threshold[1]:
                return PETSc.KSP.ConvergedReason.CONVERGED_ATOL
            threshold[0] *= threshold[1] / true     # rescale the estimate and go on
            return PETSc.KSP.ConvergedReason.ITERATING

        # False when a convergence test the library did not set owns the KSP
        return ksp_convergence_tests.register(ksp, "linear_floor", _below_the_floor)

    def _apply_convergence_reference(self, gvec):
        """Set this solve's absolute targets from one reference residual.

        ``F_ref = max(||F(x0)||, R)``: ``x0`` is the guess the solve starts from, and
        ``R`` is the equation's declared reference, :meth:`_reference_residual`. A warm
        start is therefore held to the same target as a cold start of the same
        problem. The SNES stops at ``T = max(rtol * F_ref, atol)``, and its linear
        solves at the floor ``_LINEAR_TARGET_FRACTION * T`` (inexact Newton,
        :meth:`_install_linear_floor_test`). The floor never loosens a linear rtol
        the solver's ``tolerance`` did not derive (:meth:`_user_sets_outer_ksp_rtol`).
        The rules are applied the same way on every route; the tolerances in force are
        returned for the caller to restore, and the caller clears ``_linear_floor``.
        Design: docs/developer/design/CONVERGENCE_REFERENCE_POLICY_2026-11.md.
        COLLECTIVE.
        """
        ksp = self.snes.getKSP()
        saved = (self.snes.getTolerances(), ksp.getTolerances())
        rtol, atol, _stol, _max_it = saved[0]
        F = gvec.duplicate()
        self.snes.computeFunction(gvec, F)
        F_x0 = F.norm()
        F.destroy()
        F_0 = self._reference_residual(gvec)
        F_ref = max(F_x0, F_0)
        target = max(rtol * F_ref, atol)
        if F_ref == 0.0 and target == 0.0:
            # An exactly zero initial residual (a body at rest) is converged.
            # PETSc's absolute test is strict, ||F|| < atol, so a zero target
            # left it unconverged and the line search then rejected a step of
            # zero length; the smallest positive target lets it report converged
            # before any iteration. A residual that is not exactly zero, or a
            # positive atol, is not touched (test_1407).
            target = np.finfo(float).tiny
        floor = None
        if not np.isfinite(target):
            # A NaN or infinite residual: PETSc refuses the tolerance (error 63), and
            # the solve must fail on the residual itself, with its own reason.
            target = atol
        else:
            self.snes.setTolerances(atol=target)
            if not self._user_sets_outer_ksp_rtol() and self._install_linear_floor_test(ksp):
                floor = _LINEAR_TARGET_FRACTION * target
        self._linear_floor = floor
        self._convergence_reference = {"F_x0": F_x0, "F_0": F_0, "F_ref": F_ref,
                                       "target": target, "linear_floor": floor}
        return saved

    def _refuse_a_separate_preconditioner_matrix(self):
        """Raise if the SNES has a preconditioner matrix apart from its Jacobian
        while natural BCs are registered (#1070).

        The scalar, vector and multi-component solvers register a natural BC's
        boundary Jacobian on the Jacobian only, because their Jacobian and
        preconditioner are one matrix (#1065). A separate preconditioner matrix
        would get no boundary term, and under ``-snes_mf_operator`` the boundary
        assembly writes into the matrix-free operator and fails with PETSc error 56.
        """
        if not self.natural_bcs:
            return
        self.snes.setUp()
        jacobian = self.snes.getJacobian()
        J, P = jacobian[0], jacobian[1]
        if J is None or P is None or J.handle == P.handle:
            return
        raise RuntimeError(
            f"{type(self).__name__}: the SNES assembles its Jacobian and its "
            f"preconditioner into two matrices (Jacobian type {J.getType()!r}, "
            f"for example under -snes_mf_operator), but this solver puts the "
            f"natural-BC terms into the Jacobian only, so the preconditioner would "
            f"miss them (#1070). Remove the option or the separate matrix.")

    def _snes_solve_with_retries(self, gvec, divergence_retries=0, verbose=False):
        """Call self.snes.solve(None, gvec) with warm-start retries on divergence.

        Useful for nonlinear problems whose residual has kinks (e.g. VEP at
        the yield surface Min/softmin cutoff) where Newton can land on a
        bad iterate that trips DIVERGED_MAX_IT or DIVERGED_LINE_SEARCH. A
        single warm-start re-solve from the just-computed iterate commonly
        steps off the kink.

        The first solve is always performed. If the SNES converged reason is
        negative, up to ``divergence_retries`` additional calls to
        ``snes.solve(None, gvec)`` are made; ``gvec`` is retained between
        calls so each retry is a warm start. Returns once the SNES reports
        converged or the retry budget is exhausted.

        Parameters
        ----------
        gvec : PETSc.Vec
            Global solution vector (modified in place by snes.solve).
        divergence_retries : int, default=0
            Maximum retries on DIVERGED. 0 preserves legacy behaviour.
            Typically 1 is enough for VEP kink-related divergence.
        verbose : bool, default=False
            Log each retry on rank 0.
        """
        # Attach the per-iteration callback dispatcher here (after all
        # setFromOptions in the solve path). No-op when no callbacks registered.
        self._attach_snes_update_hook()
        # Arm the residual-history buffer for THIS solve (reset clears stale data so the
        # reported contraction is computed on the current ladder only). Done here — every
        # solve funnels through this method and reads self.snes freshly — so a recreated
        # SNES (new object after a setup-dirtying _build) is armed automatically. Guarded:
        # not all PETSc builds expose it identically.
        try:
            self.snes.setConvergenceHistory(reset=True)
        except Exception:
            pass

        # Attach the sub-solve gauge (and the wall-clock deadline, if guard() armed
        # one) to the CURRENT SNES and clear its per-solve counters. Here rather than
        # in _build because a rebuilt solver gets a new SNES and everything attached to
        # the old one is dropped; every solve funnels through this method.
        self._solver_instrumentation().begin_solve(self.snes)

        # Single control point for the bounded/resumable difficulty solve. Runs AFTER
        # every per-solve setFromOptions (base and Stokes), so overrides here win. Gated
        # on _difficulty_probe so it is active ONLY inside estimate_difficulty — a plain
        # solve() is byte-for-byte unchanged and can never pick up a stale chain anchor.
        #   - iteration cap: cap nonlinear iterations for this probe;
        #   - resume anchor: once a chain is established (_resume_abs_target set from the
        #     first solve's ||F0||), terminate at the ORIGINAL ||F0|| via an absolute tol
        #     = tolerance*||F0||. This abs tol is LOOSER than the restart-relative
        #     rtol*||F_restart||, so it fires first — no need to zero rtol. So a chunked
        #     start/stop/restart terminates at the same point an uninterrupted solve would.
        # Tolerances are saved and restored so nothing leaks into later solves.
        from underworld3.utilities import custom_mg
        _probe = bool(self._difficulty_probe)
        _warm = int(getattr(self, "_pending_picard", 0) or 0)
        self._pending_picard = 0
        # One reference residual for this solve, and the targets it sets (the SNES
        # atol and the linear floor); everything below starts from them, and the
        # tolerances in force before are restored in the finally.
        _saved_tol, _saved_ksp_tol = self._apply_convergence_reference(gvec)
        if _probe:
            if self._difficulty_max_it is not None:
                self.snes.setTolerances(max_it=int(self._difficulty_max_it))
            if self._resume_abs_target is not None:
                self.snes.setTolerances(atol=max(float(self._resume_abs_target),
                                                 self._convergence_reference["target"]))

        try:
            if _warm:
                # The planned Picard warm-up (_plan_picard_warmup), inside this solve's
                # hooks, guard, cap and report rather than before them.
                self._picard_warmup(gvec, _warm, count_against_cap=_probe, verbose=verbose)
            if self.consistent_jacobian == "continuation":
                self._continuation_solve(gvec, verbose=verbose)
            else:
                self._snapshot_numerics()
                self.snes.solve(None, gvec)
            if divergence_retries > 0:
                for _r in range(divergence_retries):
                    reason = self.snes.getConvergedReason()
                    if reason >= 0:
                        break
                    if verbose and uw.mpi.rank == 0:
                        print(
                            f"SNES DIVERGED (reason={reason}); "
                            f"warm-start retry {_r + 1}/{divergence_retries}",
                            flush=True,
                        )
                    if self.consistent_jacobian == "continuation":
                        # a warm re-entry: the residual-keyed ramp resumes at the alpha
                        # the current residual calls for
                        self._continuation_solve(gvec, verbose=verbose)
                    else:
                        self._snapshot_numerics()
                        self.snes.solve(None, gvec)
        finally:
            self.snes.setTolerances(rtol=_saved_tol[0], atol=_saved_tol[1],
                                    stol=_saved_tol[2], max_it=_saved_tol[3])
            self.snes.getKSP().setTolerances(rtol=_saved_ksp_tol[0], atol=_saved_ksp_tol[1],
                                             divtol=_saved_ksp_tol[2],
                                             max_it=_saved_ksp_tol[3])
            self._linear_floor = None
            # Default-on difficulty report — single tail so every path is covered,
            # INCLUDING a solve that raises: the report then reflects the failed
            # attempt's SNES state rather than leaving the previous solve's converged
            # report behind for recovery logic to misread. bounded=True marks a report
            # produced under an estimate_difficulty cap.
            self._capture_solve_report(bounded=_probe)
            # A custom-P install's FAC keys leave the options database once this
            # solve has set the levels up from them (#1019). Not collective.
            custom_mg._release_fac_keys(self)
        # What a reinstall dropped is destroyed here, collectively, after a solve
        # that returned on every rank (#1020).
        custom_mg._free_after_install(self)

    def _picard_warmup(self, gvec, n, count_against_cap=False, verbose=False):
        """Take ``n`` Picard steps — Newton iterations with the FROZEN tangent — in place,
        and set the tolerances of the Newton solve that follows.

        Called by :meth:`_snes_solve_with_retries` (which saves and restores the SNES
        tolerances around the whole solve). Requires the blended Jacobian
        (``_picard_blend``): alpha = 0 is the frozen (Picard) operator, i.e. a linear
        solve with the coefficient held at the current state; alpha is a
        ``constants[]`` atom, so switching costs no recompile. Runs exactly ``n`` steps
        (no relative stop; an absolute stop at the solve's ``atol`` is honoured), then
        restores alpha = 1. The Newton solve is then anchored to the COLD residual:
        ``atol >= rtol * ||F(u_cold)||``, so the solve stops where one uninterrupted
        solve would. Without the anchor PETSc measures ``rtol`` from the post-warm-up
        residual and asks Newton for a further ``rtol`` below an already-converged
        state (measured: SNORM stagnation on a near-linear viscoplastic box that
        converges in 2 iterations without the warm-up). With ``count_against_cap``
        (an ``estimate_difficulty`` probe) the steps come out of the probe's
        iteration cap. Recorded in ``_picard_stages`` and, for the solve report,
        ``_picard_warmup_record``.
        """
        rtol, atol, stol, max_it = self.snes.getTolerances()
        n = int(n)
        if count_against_cap and max_it:
            n = min(n, int(max_it))
        its = 0
        hist = ()
        try:
            self._set_newton_alpha(0.0)
            self.snes.setTolerances(rtol=0.0, atol=atol, stol=stol, max_it=n)
            self.snes.solve(None, gvec)
            its = int(self.snes.getIterationNumber())
            reason = int(self.snes.getConvergedReason())
            try:
                hist = tuple(float(h) for h in self.snes.getConvergenceHistory()[0])
            except Exception:
                # Sanctioned: no history recorded; the report keeps the Newton one
                hist = ()
            # Kept for the solve report, which reads only the SNES state of the Newton
            # solve that follows: without this the warm-up's iterations, linear solves
            # and initial residual vanish from it (measured: a two-step solve reported
            # nl_its = 1 and a reduction relative to the post-warm-up residual).
            self._picard_warmup_record = dict(
                nl_its=its, ksp_its=int(self.snes.getLinearSolveIterations()), history=hist)
            if reason < 0 and reason != int(PETSc.SNES.ConvergedReason.DIVERGED_MAX_IT):
                from underworld3.systems.solve_report import reason_string
                inst = getattr(self, "_instrumentation", None)
                if inst is not None and getattr(inst, "deadline_expired", False):
                    _warn_from_caller(
                        f"[{self.name}] the wall-clock deadline expired during the Picard "
                        f"warm-up ({reason_string(reason)}); the solve stops there.")
                else:
                    _warn_from_caller(
                        f"[{self.name}] the Picard warm-up step ended {reason_string(reason)} "
                        f"({reason}); Newton continues from its iterate.")
            if verbose:
                uw.pprint(f"Picard warm-up: {its} frozen-tangent step(s), reason={reason}")
        finally:
            self._set_newton_alpha(1.0)
            new_atol = atol
            if hist and rtol > 0.0:
                new_atol = max(atol, rtol * hist[0])
            new_max_it = max(int(max_it) - its, 0) if (count_against_cap and max_it) else max_it
            self.snes.setTolerances(rtol=rtol, atol=new_atol, stol=stol, max_it=new_max_it)
        self._picard_stages = dict(picard_iterations=its)

    def _continuation_alpha(self, F, F_ref):
        """alpha for residual norm ``F`` on the continuation ramp (before monotonicity)."""
        if F <= 0.0:
            return 1.0
        L = np.log10(F_ref / F)
        L0 = np.log10(1.0 / self.continuation_alpha_start)
        L1 = np.log10(1.0 / self.continuation_newton_at)
        if L1 <= L0:
            # start == newton_at: a SWITCH, Picard above the gate and Newton below it,
            # no blended tangent in between
            return 1.0 if L >= L1 else 0.0
        return float(min(1.0, max(0.0, (L - L0) / (L1 - L0))))

    def _continuation_solve(self, gvec, verbose=False):
        """Picard -> Newton continuation in ONE SNES solve, alpha keyed on the residual.

        The Jacobian is the blended form J_p + alpha (J_n - J_p) (alpha a
        ``constants[]`` atom, so no recompile). At the start of every iteration alpha
        is set from the current residual F relative to F_ref = ||F(u = 0)||
        (:meth:`_continuation_alpha`, never decreasing within a solve); an explicit
        ``solve(picard=N)`` holds alpha = 0 for the first N iterations. The solve
        stops on the ABSOLUTE target ``tolerance * F_ref`` (or tighter, if already
        set), the point a cold solve stops at, so a warm start is not asked for a
        further ``tolerance`` reduction of an already small residual. The line search
        is ``continuation_linesearch`` for this solve (None leaves it alone).

        Measured (Spiegelman notch, power-law and DP cases; #791): converges cases
        where both pure Newton and the old two-stage continuation fail, and makes
        warm starts cheaper than cold ones. Known limitation: at intermediate alpha
        the iteration can oscillate and stall (notch at refinement 2; power law n=3
        with yield).
        """
        rtol, atol, stol, max_it = self.snes.getTolerances()
        ls = self.snes.getLineSearch()
        ls_type = ls.getType()

        # F_ref: the residual at u = 0 — one residual evaluation, whatever the start.
        _x = gvec.duplicate()
        _x.zeroEntries()
        _f = gvec.duplicate()
        self.snes.computeFunction(_x, _f)
        F_ref = _f.norm()
        _x.destroy()
        _f.destroy()
        _fs = gvec.duplicate()
        self.snes.computeFunction(gvec, _fs)
        F_start = _fs.norm()
        _fs.destroy()
        # u = 0 can be (near) the solution, e.g. a problem driven only by a weak body
        # force from a good guess: never key on a scale below the starting residual.
        F_ref = max(F_ref, F_start)

        hold = dict(n=int(getattr(self, "_continuation_min_picard", 0) or 0))
        backoff = self.continuation_backoff
        state = dict(alpha=0.0, frozen=0, blended=0, newton=0, backoffs=0, F_min=None,
                     restarts=0, nl=0, ksp=0)
        user_hook = bool(self._snes_update_callbacks)

        def _ramp(snes, k):
            F = snes.getFunctionNorm()
            a_key = self._continuation_alpha(F, F_ref)
            if state["F_min"] is None or F < state["F_min"]:
                state["F_min"] = F
            if k < hold["n"]:
                a = 0.0
            elif backoff and F > backoff * state["F_min"] and a_key < state["alpha"]:
                # the iteration is moving away from the solution: follow F back down
                a = a_key
                state["F_min"] = F
                state["backoffs"] += 1
            else:
                a = max(state["alpha"], a_key)
            state["alpha"] = a
            self._set_newton_alpha(a)
            bt_from = self.continuation_bt_from
            if bt_from is not None:
                want = "bt" if a >= bt_from else (self.continuation_linesearch or ls_type)
                if ls.getType() != want:
                    ls.setType(want)
            if a <= 0.0:
                state["frozen"] += 1
            elif a >= 1.0:
                state["newton"] += 1
            else:
                state["blended"] += 1
            if user_hook:
                self._dispatch_snes_update(snes, k)

        try:
            if self.continuation_linesearch:
                ls.setType(str(self.continuation_linesearch))
            self.snes.setTolerances(rtol=rtol, atol=max(atol, self.tolerance * F_ref),
                                    stol=stol, max_it=max_it)
            self.snes.setUpdate(_ramp)
            self._snapshot_numerics()
            self.snes.solve(None, gvec)
            state["nl"] += int(self.snes.getIterationNumber())
            state["ksp"] += int(self.snes.getLinearSolveIterations())
            # Fall back to Picard when the solve diverged after leaving alpha = 0.
            # Only failures a Picard block can repair: Newton's linear solve failing, the
            # line search finding no step, a non-finite residual. NOT DIVERGED_MAX_IT —
            # restarting an exhausted budget just spends it again (measured: 4 x 800).
            _R = PETSc.SNES.ConvergedReason
            _recoverable = (_R.DIVERGED_LINEAR_SOLVE, _R.DIVERGED_LINE_SEARCH,
                            _R.DIVERGED_FUNCTION_NANORINF, _R.DIVERGED_INNER)
            while (self.snes.getConvergedReason() in _recoverable and state["alpha"] > 0.0
                   and state["restarts"] < int(self.continuation_restarts or 0)):
                state["restarts"] += 1
                if verbose:
                    uw.pprint(f"continuation: {self.snes.getConvergedReason()} at alpha="
                              f"{state['alpha']:.3f}; Picard fallback "
                              f"{state['restarts']}/{self.continuation_restarts}")
                hold["n"] = int(self.continuation_fallback_picard or 0)
                state["alpha"] = 0.0
                state["F_min"] = None
                self.snes.solve(None, gvec)
                state["nl"] += int(self.snes.getIterationNumber())
                state["ksp"] += int(self.snes.getLinearSolveIterations())
        finally:
            self.snes.setUpdate(None)
            self._attach_snes_update_hook()
            ls.setType(ls_type)
            self.snes.setTolerances(rtol=rtol, atol=atol, stol=stol, max_it=max_it)

        # Iterations by tangent (the hook fires once at the start of each iteration).
        self._continuation_stages = dict(
            frozen_iterations=state["frozen"], blended_iterations=state["blended"],
            newton_iterations=state["newton"], final_alpha=state["alpha"],
            backoffs=state["backoffs"], restarts=state["restarts"],
            total_nl_iterations=state["nl"], total_ksp_iterations=state["ksp"], F_ref=F_ref)
        if verbose:
            uw.pprint(f"continuation: reason={self.snes.getConvergedReason()} "
                      f"it={self.snes.getIterationNumber()} {self._continuation_stages}")

        # Restore a clean Picard tangent for any subsequent solve (next step).
        self._set_newton_alpha(0.0)

    @timing.routine_timer_decorator
    def _build(self,
                    verbose: bool = False,
                    debug: bool = False,
                    debug_name: str = None,
                    ):

        self._check_expression_meshes()
        self._refuse_dimensional_function_arguments()
        if self._materials is not None:
            self._materials.check()

        if self.is_setup:
            return

        # Resolve the preconditioner choice (auto/fmg/gamg) against the current
        # mesh hierarchy and push the option bundle before the per-class
        # _setup_solver runs snes.setFromOptions(). No-op unless the solver
        # opted in via _pc_option_prefix (Stokes / scalar / vector).
        self._apply_preconditioner_options()
        self._enforce_galerkin_for_geometric_mg()

        # === Fast path 1: constants-only change ===
        # If JIT cache key matches, the compiled code is identical — only
        # constant values (dt_elastic, scalar viscosity, BDF coeffs) differ.
        # Refresh PetscDS constants and skip all rebuilding.
        #
        # BUGFIX(#122): must also respect _needs_dm_rebuild. A mesh deform
        # leaves equations (and therefore the JIT cache key) unchanged, but
        # the cached DM still carries the pre-deform coordinate layout.
        # Without this guard, Fast Path 1 fires and the solver solves on
        # stale coords, computing F(v_prev) ≈ 0 and "converging" in zero
        # iterations without updating the solution. Fast Path 2 already
        # checks this flag; Fast Path 1 was missing the same guard.
        if self.dm is not None and hasattr(self, '_last_jit_cache_key') \
                and not self._needs_dm_rebuild:
            self._setup_pointwise_functions(verbose, debug=debug, debug_name=debug_name)

            if hasattr(self, '_current_jit_cache_key') and \
               self._current_jit_cache_key == self._last_jit_cache_key:
                self._update_constants()
                self.is_setup = True
                self._form_facts = None     # forms (re)built: cached symbolic facts are stale
                if hasattr(self, "constitutive_model") and \
                   self.constitutive_model is not None and \
                   hasattr(self.constitutive_model, "_solver_is_setup"):
                    self.constitutive_model._solver_is_setup = True
                return

        # === Fast path 2: function rewire in place ===
        # Pointwise functions changed but DM structure is unchanged.
        # Re-JIT and call PetscDSSet* on the existing DS.
        if (self.dm is not None
                and not self._needs_dm_rebuild
                and not self._needs_bc_reregister
                and self._needs_function_rewire):
            if verbose and uw.mpi.rank == 0:
                print(f"Rewire solver pointwise functions in place", flush=True)

            self._setup_pointwise_functions(verbose, debug=debug, debug_name=debug_name)
            self._setup_solver(verbose, _rewire_only=True)

            self.is_setup = True
            self._form_facts = None     # forms (re)built: cached symbolic facts are stale

            # _last_jit_cache_key must track "which bundle the solver is
            # currently wired for", not "what the last full-build was".
            # Otherwise a C → S → C transition can make fast path 1 trigger
            # on a subsequent _build() call while the solver is still wired
            # for S — returning S's result for a C solve.
            if hasattr(self, '_current_jit_cache_key'):
                self._last_jit_cache_key = self._current_jit_cache_key
            return

        # === Full rebuild path — teardown DM/SNES and reconstruct ===
        # BUGFIX(#157): two PETSc objects were leaking on every is_setup=False
        # rebuild:
        #   (1) self.snes — _setup_solver() does
        #         self.snes = PETSc.SNES().create(...)
        #       unconditionally; the previous SNES (with its KSP, PC, and
        #       full GAMG hierarchy of coarse operator matrices) was just
        #       overwritten.
        #   (2) self.dm_hierarchy[:-1] — only self.dm == dm_hierarchy[-1]
        #       was destroyed here; coarse DMs from the previous build
        #       leaked.
        # Tight is_setup=False loops (notably SNES_Tensor_Projection.solve()
        # cycling 6 symmetric tensor components in 3D) accumulate one SNES
        # plus one full coarse-DM hierarchy per iteration — large enough at
        # Gadi scale to push past memory limits during stress recovery
        # postprocessing. _reset() already had the correct destroy
        # sequence; this brings _build() into line with it.
        # NB self.snes / self.dm_hierarchy may not exist yet on the first
        # build, so use getattr/hasattr-style guards rather than `is not None`.

        # The rotated free-slip cross-solve workspace (rotation Q, PtAP'd
        # operator, fieldsplit KSP/PC) was built against the SNES/DM we are
        # about to destroy — release it first. Fast paths 1 and 2 above keep
        # the DM/SNES, so the workspace legitimately survives them (a rewire's
        # new kernels are caught by the workspace's own JIT-key/constants
        # invalidation signature).
        self._reset_rotated_solver_cache()

        if getattr(self, "snes", None) is not None:
            if verbose and uw.mpi.rank == 0:
                print(f"Destroy solver SNES", flush=True)
            # Instrumentation holds petsc4py references to this SNES's KSP and its
            # fieldsplit blocks, which reference-count the PC and the whole multigrid
            # hierarchy. Drop them BEFORE the destroy or the old hierarchy survives
            # alongside the new one -- the leak BUGFIX(#157) above exists to prevent.
            if getattr(self, "_instrumentation", None) is not None:
                self._instrumentation.release()
            self.snes.destroy()
            self.snes = None

        # The cached field index sets (Stokes specific but safe to check here)
        # describe the section of the DM being replaced. They go whether or not
        # that DM is still here: ``_reset()`` drops the DM and leaves them.
        if hasattr(self, "_pressure_is") and self._pressure_is is not None:
            self._pressure_is.destroy()
            self._pressure_is = None
        if hasattr(self, "_velocity_is") and self._velocity_is is not None:
            self._velocity_is.destroy()
            self._velocity_is = None

        if getattr(self, "_multiplier_is", None):
            for mis in self._multiplier_is.values():
                mis.destroy()
            self._multiplier_is = {}

        if self.dm is not None:
            if verbose and uw.mpi.rank == 0:
                print(f"Destroy solver DM hierarchy", flush=True)

            if hasattr(self, "_subdict") and self._subdict:
                for name, (is_set, subdm) in self._subdict.items():
                    is_set.destroy()
                    subdm.destroy()
                self._subdict = {}

            if hasattr(self, "dm_hierarchy") and self.dm_hierarchy:
                # Destroys each level — including dm_hierarchy[-1] which
                # is self.dm — so no separate self.dm.destroy() needed.
                for coarse_dm in self.dm_hierarchy:
                    if coarse_dm is not None:
                        coarse_dm.destroy()
                self.dm_hierarchy = [None]
            else:
                self.dm.destroy()
            self.dm = None
            if hasattr(self, "_stokes_nullspace"):
                self._stokes_nullspace = None
            if hasattr(self, "_stokes_nullspace_basis"):
                self._stokes_nullspace_basis = ()
            if hasattr(self, "_velocity_rotation_nullspace"):
                self._velocity_rotation_nullspace = None
            if hasattr(self, "_constant_nullspace_obj"):
                self._constant_nullspace_obj = None

        if verbose:
            uw.pprint("Build pointwise functions")
        self._setup_pointwise_functions(verbose, debug=debug, debug_name=debug_name)
        if verbose:
            uw.pprint("Set up spatial discretisation")
        self._setup_discretisation(verbose)
        if verbose:
            uw.pprint("Setup solver")
        self._setup_solver(verbose)

        self.is_setup = True
        self._form_facts = None     # forms (re)built: cached symbolic facts are stale

        # Record cache key after full build — used by the fast path
        # on subsequent _build() calls to detect constants-only changes.
        if hasattr(self, '_current_jit_cache_key'):
            self._last_jit_cache_key = self._current_jit_cache_key

        return


    def _set_constants_on_ds(self, ds):
        """Pack current constant values and call PetscDSSetConstants.

        Parameters
        ----------
        ds : PETSc DS object
            The PetscDS to set constants on.
        """
        if not self.constants_manifest:
            return

        from underworld3.utilities._jitextension import _pack_constants
        import numpy as np

        values = _pack_constants(self.constants_manifest)

        cdef DS cds = ds
        cdef int n_constants = len(values)
        cdef double[::1] vals_view = np.ascontiguousarray(values, dtype=np.float64)
        CHKERRQ(PetscDSSetConstants(cds.ds, n_constants, <const PetscScalar*>&vals_view[0]))

    def _update_constants(self, record=False):
        """Re-pack current UWexpression values and call PetscDSSetConstants.

        Called before each solve() to ensure constants are current without
        requiring JIT recompilation.

        ``record=False`` suppresses the step-transcript entry. Pass it from any
        site that pushes constants for its OWN assembly rather than to
        dispatch a solve — otherwise the transcript reports one operator as two.
        The rotated free-slip loop is such a site: it re-attaches the
        auxiliary vector and re-packs before running its own manual Krylov
        loop, after the public ``solve()`` has already announced itself.
        """
        # Refresh mesh.t from the model clock first, so a time-dependent
        # expression is repacked with the rest of the constants rather than
        # needing its own hook (or a recompile) per timestep.
        try:
            self.mesh._sync_time_from_model()
        except AttributeError:
            pass

        # Note the solve in the model's step transcript, if a step is open. This
        # is the one place every solver passes through before solving, so one
        # hook records them all, in order — but it is ALSO called by a
        # Parameter change, the continuation alpha toggle, reaction assembly
        # and residual-field evaluation, none of which is a solve. Only the
        # solve() bodies pass record=True; a call from anywhere else must not
        # write a solve event, or one solve reads as several in the record
        # (found in review: 2-4 events per solve under continuation).
        if record:
            try:
                part, label = self._transcript_identity()
                model = uw.get_default_model()
                # What it solves, not only that it solved: the residual is
                # SymPy, so the weak form can be written into the transcript
                # exactly as implemented. The run-time constants go with it:
                # a parameter changed between solves does not rebuild the
                # kernel, so its new value is what tells the record the
                # equation is not the one it holds. The clock and the
                # timesteps (the solver's and each history's \Delta t) are
                # left out, or a time-dependent run with an adaptive step
                # would re-record the whole description every step.
                constants = None
                try:
                    from underworld3.utilities._jitextension import _pack_constants
                    clock = getattr(self.mesh, "_t", None)
                    packed = _pack_constants(self.constants_manifest)
                    constants = {str(getattr(expr, "name", index)): float(packed[index])
                                 for index, expr in self.constants_manifest
                                 if expr is not clock
                                 and not str(getattr(expr, "name", "")).startswith("\\Delta t")}
                except Exception:
                    constants = None
                supported, why = self._adjoint_support()
                model._describe_part(self, part, label, constants=constants)
                model._record_step_event(
                    "solve", label, part=part,
                    adjoint={"supported": bool(supported), "reason": why})
            except Exception:
                pass

        if not self.constants_manifest or self.dm is None:
            return

        ds = self.dm.getDS()
        self._set_constants_on_ds(ds)

        # Also propagate to coarse DMs in multigrid hierarchy
        if hasattr(self, 'dm_hierarchy') and self.dm_hierarchy:
            for coarse_dm in self.dm_hierarchy[:-1]:
                try:
                    coarse_ds = coarse_dm.getDS()
                    self._set_constants_on_ds(coarse_ds)
                except Exception:
                    pass

    # Deprecate in favour of properties for solver.F0, solver.F1
    @timing.routine_timer_decorator
    def _setup_problem_description(self):
        raise RuntimeError("Contact Developers - shouldn't be calling SolverBaseClass _setup_problem_description")

    @timing.routine_timer_decorator
    def add_condition(self, f_id, c_type, conds, label, components=None):
        """
        Add a dirichlet or neumann condition to the mesh.

        This function prepares UW data to use PetscDSAddBoundary().

        Parameters
        ----------
        f_id: int
            Index of the solver's field (equation) to apply the condition.
            Note: The solvers field id is usually different to the mesh's field ids.
        c_type: string
            BC type. Either dirichlet (essential) or neumann (natural) conditions.
        conds: array_like of floats or a sympy.Matrix
            eg. For a 3D model with an unconstraint x component: (None, 5, 1.2) or sympy.Matrix([sympy.oo, 5, 1.2])
        label: string
            The label name to apply the BC. To find a label/boundary name run something like
            mesh.view()
        A quantity in an essential condition on a field with units must have the
        field's dimension, or it is refused; on a field without units it is not
        checked, and is converted to model units.
        components: array_like, single int value or None.
            (optional) tuple, or int of active conds components to use. Use 'None' for all conds to be used.
            If 'None' and components in 'cond' equal sympy.oo or -sympy.oo those components won't be used.
            eg. For the 3D example cond = (2, 5, 1.2), components = (1,2) the x components is ignored and uncontrainted.

        A value that is refused on any rank is refused on every rank, with the
        same message, before anything is recorded: a value computed from
        rank-local data can differ by rank, and a refusal on one rank alone left
        the others in the solve's collectives (#1350).
        """
        try:
            record, error = self._condition_on_this_rank(f_id, c_type, conds, label,
                                                         components), None
        except Exception as refused:        # agreed below and raised on every rank
            record, error = None, refused
        _refuse_on_every_rank(error)
        bcs, bc = record
        bcs.append(bc)
        # a condition was added: the solver rebuilds (a refused call above
        # leaves it as it was)
        self.is_setup = False

    def _condition_field(self, f_id):
        """The MeshVariable a boundary condition on field ``f_id`` applies to, or None."""
        if f_id == 0:
            return self.Unknowns.u
        if f_id == 1:
            return getattr(self.Unknowns, "p", None)
        return None

    def _condition_on_this_rank(self, f_id, c_type, conds, label, components=None):
        """``add_condition`` on this rank: the list to record in, and the condition,
        or the refusal. Not collective."""
        if not isinstance(f_id, int):
            raise TypeError("Error: f_id argument must be of type 'int' representing the solver's fields")

        if c_type not in ['dirichlet', 'neumann']:
            raise ValueError("'c_type' unknown. Value must be either 'dirichlet' or 'neumann'")

        written = conds                 # as the caller wrote it, for the messages
        import numpy as np
        import underworld3 as uw

        # process conds and error check
        #
        # A quantity (uw.quantity, or a pint Quantity) is a number with units.
        # In a model with reference quantities the condition is applied in
        # model units, so the quantity is non-dimensionalised, as the body force
        # is: 5 mm/yr against a 10 mm/yr reference is 0.5. Its SI magnitude
        # (1.6e-10 m/s) read as a model value was 3e9 off (#1238). Without
        # reference quantities, or in a dimension the model has no reference
        # for, the model works in SI, and the SI magnitude is the value.
        units_model = uw.get_default_model().has_units()
        components_given = components is not None   # the deprecated components= form
        from_quantity = set()       # entries given as quantities: not plain numbers
        n_values = len(conds) if isinstance(conds, (tuple, list)) else 1

        def quantity_value(q, index):
            import pint
            if isinstance(q, pint.Quantity):
                q = uw.quantity(q.magnitude, str(q.units))
            si = q._pint_qty.to_base_units()
            if np.ndim(si.magnitude) == 0 and np.isinf(si.magnitude):
                # uw.quantity(inf, "m/s") is not finite; it was a free marker
                where = f" component {index}" if n_values > 1 else ""
                raise ValueError(
                    f"{'essential (Dirichlet)' if c_type == 'dirichlet' else 'natural (Neumann)'} "
                    f"condition on '{label}'{where}: the value {q} is not finite. Mark a "
                    f"free component with None (or sympy.oo).")
            if np.ndim(si.magnitude) == 0 and si.magnitude != si.magnitude:
                # uw.quantity(nan, "K") (#1350); add_condition agrees it
                where = f" component {index}" if n_values > 1 else ""
                raise ValueError(
                    f"{'essential (Dirichlet)' if c_type == 'dirichlet' else 'natural (Neumann)'} "
                    f"condition on '{label}'{where}: the value {q} is not a real number.")
            from_quantity.add(index)
            if c_type == 'dirichlet':
                # The value of an essential condition is a value of the field: on
                # a field with units its dimension must be the field's. 1 MPa on
                # a velocity wall is refused, not converted to a believable
                # number (0.0316) in the wrong units.
                field = self._condition_field(f_id)
                field_units = getattr(field, "units", None)
                if field_units is not None:
                    # the unit itself, not 1 * unit: an offset unit (degC)
                    # cannot be multiplied
                    field_dim = uw.units(str(field_units)).dimensionality
                    if si.dimensionality != field_dim:
                        where = (f" component {index}" if n_values > 1 else "")
                        # the field's dimension after its units, unless they read
                        # alike ("dimensionless, dimensionless")
                        field_is = (f"{field_units}" if str(field_dim) == str(field_units)
                                    else f"{field_units}, {field_dim}")
                        raise ValueError(
                            f"essential (Dirichlet) condition on '{label}'{where}: the "
                            f"value {q} has the dimension {si.dimensionality}, and the "
                            f"field '{getattr(field, 'name', field)}' is in {field_is}. "
                            f"Give the value in the field's units.")
            if not units_model or not uw.is_nondimensional_scaling_active():
                # without reference quantities, or with the model's scaling
                # switched off (uw.use_nondimensional_scaling(False)), fields run
                # unscaled, in SI, and the SI magnitude is the model value
                return si.magnitude
            try:
                uw.get_default_model().get_scale_for_dimensionality(si.dimensionality)
            except ValueError:
                # The model has no reference for this dimension (a temperature
                # with only length, mass and time given): a field in it runs at
                # scaling coefficient 1, in SI (it warns when made), so the SI
                # magnitude is the model value, as before.
                return si.magnitude
            nd = uw.non_dimensionalise(q)
            return float(nd.magnitude if hasattr(nd, "magnitude") else nd)

        def is_quantity(x):
            # a quantity with units (uw.quantity(0.5) has none: it is its number)
            import pint
            return (isinstance(x, pint.Quantity)
                    or (isinstance(x, uw.function.quantities.UWQuantity)
                        and getattr(x, "_pint_qty", None) is not None))

        def not_a_number(x, where):
            """True (np.bool_) and a string are not numbers; True was taken as 1,
            and a string failed only when the JIT compiled. A float or numpy
            infinity is not finite: it was read as a free component, silently
            ((0, float('inf'))). The free markers are None and sympy.oo."""
            if isinstance(x, np.ndarray) and x.ndim == 0:
                x = x.item()
            if isinstance(x, (float, np.floating)) and np.isinf(x):
                raise ValueError(
                    f"{'essential (Dirichlet)' if c_type == 'dirichlet' else 'natural (Neumann)'} "
                    f"condition on '{label}'{where}: the value {x} is not finite. Mark a free "
                    f"component with None (or sympy.oo).")
            if isinstance(x, (bool, np.bool_)) or isinstance(x, str):
                kind = "a boolean" if not isinstance(x, str) else "a str"
                raise ValueError(
                    f"{'essential (Dirichlet)' if c_type == 'dirichlet' else 'natural (Neumann)'} "
                    f"condition on '{label}'{where}: the value {x!r} is {kind}, not a number.")

        if not isinstance(conds, (tuple, list, str)):
            not_a_number(conds, "")         # a lone string meets "Unsupported BC conds"
        if isinstance(conds, (tuple, list)):
            # None is a free component (sympy.oo); a quantity becomes its value
            processed_conds = []
            for index, x in enumerate(conds):
                not_a_number(x, f" component {index}" if n_values > 1 else "")
                if isinstance(x, (complex, np.complexfloating)) and x.imag == 0:
                    x = float(x.real)                # 1+0j is 1: it meets the checks below
                if x is None:
                    processed_conds.append(sympy.oo)
                elif is_quantity(x):
                    processed_conds.append(quantity_value(x, index))
                elif isinstance(x, uw.function.quantities.UWQuantity):
                    processed_conds.append(x.value)
                else:
                    processed_conds.append(x)
            conds = processed_conds
        elif isinstance(conds, (float, int, np.floating, np.integer)):
            conds = (conds,)
        elif isinstance(conds, np.ndarray) and conds.ndim == 0:
            conds = (conds.item(),)         # a 0-d array is its number
        elif isinstance(conds, (complex, np.complexfloating)) and conds.imag == 0:
            conds = (float(conds.real),)    # 1+0j is 1, as in a tuple
        elif is_quantity(conds):
            conds = (quantity_value(conds, 0),)
        elif isinstance(conds, uw.function.quantities.UWQuantity):
            conds = (conds.value,)
        elif isinstance(conds, sympy.Basic) and not isinstance(conds, sympy.MatrixBase):
            # a lone value given as an expression (a uw.expression, or sin(x)):
            # one entry, as a lone number is (#1312)
            conds = (conds,)
        elif hasattr(conds, 'magnitude') and hasattr(conds, 'units'):
            raise ValueError(f"Unknown quantity type: {type(conds)}")
        elif isinstance(conds, sympy.Matrix):
            conds = conds.T
        else:
            raise ValueError(f"Unsupported BC conds {conds!r} (a {type(conds).__name__}). Give one of:\n" +
                  "array_like,   i.e. conds = [None, 5, 1.2]\n" +
                  "UWQuantity,   i.e. conds = uw.quantity(10, 'metre')\n" +
                  "Pint Quantity, i.e. conds = 10*uw.units('metre')\n" +
                  "sympy.Matrix, i.e. conds = sympy.Matrix([sympy.oo, 5, 1.2])\n")

        if isinstance(components, (tuple, list, int)):
            import warnings
            warnings.warn(
                "The 'components' argument is deprecated; select components "
                "with None / sympy.oo entries in 'conds' instead, e.g. "
                "conds=(None, 5, 1.2)",
                DeprecationWarning, stacklevel=3)
            components = np.array(components, dtype=PETSc.IntType, ndmin=1)

        elif components is None:
            cpts_list = []
            for i, fn in enumerate(conds):
                if fn != sympy.oo and fn != -sympy.oo:
                    cpts_list.append(i)

            # none left: refused below, as an all-free condition (#1309)
            components = np.array(cpts_list, dtype=PETSc.IntType, ndmin=1)
        else:
            raise TypeError("Unsupported BC 'components' argument")

        # A natural condition is a traction (a flux) on every component: it has
        # no free component. (None, 1.0) on a natural condition solved to NaN
        # (SNES reason -4); (0.0, 1.0) is what it means. Every free entry of a
        # natural condition is refused, the all-free one included.
        def _is_free(value):
            return value is sympy.oo or value is -sympy.oo or value == sympy.oo \
                or value == -sympy.oo

        n_given = len(conds) if hasattr(conds, "__len__") else 1
        # an example for this field's component count: 0.0, (0.0, 1.0), ...
        example = ("0.0" if n_given == 1 else
                   "(" + ", ".join(["0.0"] * (n_given - 1) + ["1.0"]) + ")")
        if c_type == 'neumann' and any(_is_free(conds[i]) for i in range(n_given)):
            raise ValueError(
                f"the natural condition on {label!r} has a free (None) component "
                f"({written!r}). A natural condition sets a traction (a flux) on "
                f"every component, so none is free: give 0.0 for no traction on "
                f"a component, e.g. {example}; or drop the condition to leave "
                f"{label!r} traction-free.")

        # An essential condition with every component free constrains nothing.
        # It failed later, inside the discretisation set-up, with an IndexError
        # (#1309): it is refused here, where the call is named.
        if components.size == 0:
            if c_type == 'neumann':
                raise ValueError(
                    f"the natural condition on {label!r} sets no component "
                    f"({written!r}, components=[]). A natural condition sets every "
                    f"component: drop components= (deprecated), e.g. {example}; or "
                    f"drop the condition to leave {label!r} traction-free.")
            raise ValueError(
                f"the essential condition on {label!r} leaves every component "
                f"free ({written!r}), so it constrains nothing. It must fix at "
                f"least one component: give that component a value, e.g. "
                f"(None, 0.0) to fix only the second; or drop the condition to "
                f"leave {label!r} free.")

        # A component named by components= must have a value: one whose value
        # is None (oo) was accepted and solved to NaN (SNES reason -4).
        named_free = [int(c) for c in components
                      if int(c) < n_given and _is_free(conds[int(c)])]
        if named_free:
            raise ValueError(
                f"the condition on {label!r} names component(s) {named_free} in "
                f"components=, but gives them no value ({written!r}). Give each "
                f"named component a value, or leave it out of components= (or, "
                f"better, drop components= and write None for the free ones).")

        # The value holds one entry per field component, the free ones None:
        # a component named by `components` must have its entry. A shorter
        # value (the deprecated `components=` form with only the named values,
        # e.g. add_dirichlet_bc(0.05, "Left", 1)) prescribed garbage on the
        # wall: the generated function writes slot 0 only and PETSc reads the
        # constrained slot, never written (#1129). Refused here, for essential
        # and natural conditions alike, before anything is recorded.
        n_entries = len(conds)
        missing = sorted({int(c) for c in components if int(c) >= n_entries})
        if missing:
            # An example only where it follows from the call as written: one
            # entry per named component, each put at its own component of the
            # field. Anything else (more names than entries, a name repeated, a
            # component the field does not have) has no single meaning, and a
            # guessed example could free a constrained component, move a value
            # to another, or name nothing at all and be accepted.
            named = [int(c) for c in components]
            field_var = self._condition_field(f_id)
            n_field = getattr(field_var, "num_components", None)
            example = ""
            if (n_field is not None and n_entries == len(named)
                    and len(set(named)) == len(named)
                    and min(named) >= 0 and max(named) < n_field):
                full = ["None"] * (max(named) + 1)
                for c, value in zip(named, list(conds)):
                    full[c] = repr(value)
                example = f" (e.g. ({', '.join(full)}))"
            raise ValueError(
                f"add_condition: the value has {n_entries} entr"
                f"{'y' if n_entries == 1 else 'ies'} but names component "
                f"{', '.join(str(c) for c in missing)}, which has none. Give one "
                f"entry per field component, None for the free ones{example}, "
                f"rather than a short value with components=.")

        # A value that is not a real number (nan, zoo, a complex constant) is
        # refused in every model, with or without units (a value that frees every
        # component is refused above). add_condition agrees the refusal on every
        # rank (#1350).
        kind_nr = "essential (Dirichlet)" if c_type == 'dirichlet' else "natural (Neumann)"
        refusal = None
        for index, val in enumerate(list(conds)):
            if refusal is not None:
                break
            if isinstance(val, sympy.Basic) and val in (sympy.oo, -sympy.oo):
                continue
            why = _not_real(val)
            if why is not None:
                where = f" component {index}" if len(conds) > 1 else ""
                refusal = f"{kind_nr} condition on '{label}'{where}: the value {val} {why}."
        if refusal is not None:
            raise ValueError(refusal)

        # A nonzero plain number on a field with units, in a model with
        # reference quantities, is ambiguous (metres or model lengths?) and is
        # refused, as a bare number for a dimensional parameter is (ruling,
        # 2026-11-14, extended to boundary values). Zero means the same in any
        # units, and a field without units keeps its plain numbers. The older
        # path that divided plain numbers by the field's scaling coefficient is
        # gone with it: on a field with units it no longer receives one, and on
        # a field without units its coefficient is 1.
        from underworld3.function import functions_unit_system as _fus
        field = self._condition_field(f_id)
        field_units = getattr(field, "units", None)
        n_field = getattr(field, "num_components", 1) or 1
        kind = "essential (Dirichlet)" if c_type == 'dirichlet' else "natural (Neumann)"
        if (not components_given and n_field > 1 and len(conds) < n_field
                and not _fus._internal_resampling_depth):
            # Fewer values than the field has components set only the first ones,
            # silently (a lone 0.0, or (0.0,), on a velocity fixed x only). This
            # holds in every model, with or without units.
            raise ValueError(
                f"{kind} condition on '{label}': {len(conds)} value(s) for the field "
                f"'{getattr(field, 'name', field)}', which has {n_field} components. "
                f"Give one entry per component, None for a free one, e.g. "
                f"({', '.join(['value'] + ['None'] * (n_field - 1))}).")
        if (not components_given and field is not None and len(conds) > n_field
                and not _fus._internal_resampling_depth):
            # More values than components: the extra ones were dropped, silently.
            raise ValueError(
                f"{kind} condition on '{label}': {len(conds)} values for the field "
                f"'{getattr(field, 'name', field)}', which has {n_field} "
                f"component{'s' if n_field > 1 else ''}. Give one entry per component.")
        # A plain zero means the same in any units, except as a value of a field
        # in an offset unit (degC, degF), where 0 is not 0 K; a zero flux is zero
        # in any units.
        offset_unit = False
        if c_type == 'dirichlet' and field_units is not None:
            try:
                1 * uw.units(str(field_units))
            except Exception:
                offset_unit = True      # degC, degF
        if (units_model and field_units is not None
                and not _fus._internal_resampling_depth):
            # The symbolic check below holds on any field with units, a
            # dimensionless one included (an expression in K is refused there, as
            # a bare quantity in K is); the plain-number refusal only on a field
            # whose units have a dimension.
            field_dim = uw.units(str(field_units)).dimensionality
            field_dimensional = bool(dict(field_dim))
            entries = list(conds)
            for index, val in enumerate(entries):
                if index in from_quantity or val in (sympy.oo, -sympy.oo):
                    continue
                where = f" component {index}" if len(entries) > 1 else ""
                if isinstance(val, np.ndarray) and val.ndim == 0:
                    val = val.item()        # a 0-d array is its number
                if (isinstance(val, sympy.Basic) and not val.is_number
                        and uw.get_units(val) is None):
                    # a named expression holding a plain number, without units,
                    # is that number: reduced, it meets the plain-number rule
                    reduced = sympy.sympify(uw.unwrap(val, keep_constants=False))
                    if reduced.is_number:
                        val = reduced
                if ((isinstance(val, sympy.Basic) and val.is_number and not val.is_extended_real)
                        or (isinstance(val, (float, np.floating)) and val != val)):
                    # a complex value, zoo, or nan (sympy's or a float's)
                    raise ValueError(f"{kind} condition on '{label}'{where}: the value "
                                     f"{val} is not a real number.")
                # A symbolic value (a field, a coordinate, an expression) is checked
                # for dimension when it has one, in a lone value and in a tuple alike:
                # an essential value of another dimension than the field's is refused
                # (1 - y on a K field). One with no units, or dimensionless, is taken.
                if (c_type == 'dirichlet' and isinstance(val, sympy.Basic)
                        and not val.is_number):
                    given = uw.get_units(val)
                    if given is not None and bool(dict(uw.units(str(given)).dimensionality)) \
                            and uw.units(str(given)).dimensionality != field_dim:
                        raise ValueError(
                            f"{kind} condition on '{label}'{where}: the value {val} is in "
                            f"{given}, and the field '{getattr(field, 'name', field)}' is in "
                            f"{field_units}. Give the value in the field's units.")
                    continue
                # any constant: a number, or pi, sqrt(2), 2*E (is_number, not is_Number)
                plain = isinstance(val, (int, float, np.integer, np.floating)) or (
                    isinstance(val, sympy.Basic) and val.is_number)
                if plain and field_dimensional and (float(val) != 0.0 or offset_unit):
                    shown = (f"uw.quantity({float(val):g}, \"{field_units}\")"
                             if c_type == 'dirichlet'
                             else f"uw.quantity({float(val):g}, <the flux's units>)")
                    raise ValueError(
                        f"{kind} condition on '{label}'{where}: the plain number "
                        f"{float(val):g} on the field '{getattr(field, 'name', field)}', "
                        f"which is in {field_units}, in a model with reference quantities, "
                        f"is ambiguous: {float(val):g} of what? Give it units, e.g. "
                        f"{shown}. Zero needs none, except as a value of a field in an "
                        "offset unit such as degC, where 0 is not 0 K.")

        sympy_fn = sympy.Matrix(conds).as_immutable()

        from collections import namedtuple
        if c_type == 'neumann':
            # mesh.Gamma in a natural-BC expression resolves per boundary:
            # external boundaries keep the exact per-quadrature petsc_n[];
            # internal boundaries substitute the declared analytic normal
            # (petsc_n is orientation-ambiguous there — issue #327).
            sympy_fn = sympy.Matrix(
                self.mesh._resolve_boundary_normals(sympy_fn, label)
            ).as_immutable()
            BC = namedtuple('NaturalBC', ['f_id', 'components', 'fn_f', 'fn_F', 'fn_p', 'boundary', 'boundary_label_val', 'type', 'PETScID', 'fns'])
            return self.natural_bcs, BC(f_id, components, sympy_fn, None, None, label, -1, "natural", -1, {})
        elif c_type == 'dirichlet':
            BC = namedtuple('EssentialBC', ['f_id', 'components', 'fn', 'boundary', 'boundary_label_val', 'type', 'PETScID'])
            return self.essential_bcs, BC(f_id, components,sympy_fn, label, -1,  'essential', -1)


    def _wall_datum_in_model_units(self, value):
        """A scalar wall datum given as a quantity, as the number the solver
        uses: non-dimensionalised in a model with reference quantities, its SI
        magnitude without them. The rotated free-slip datum is stored and
        sympified as it is, so a quantity there raised a bare SympifyError,
        although the plain-number refusal hints uw.quantity(v, "<units>").
        Anything else is returned unchanged."""
        if not (isinstance(value, uw.function.quantities.UWQuantity)
                and getattr(value, "_pint_qty", None) is not None):
            return value
        if not uw.get_default_model().has_units() or not uw.is_nondimensional_scaling_active():
            return float(value._pint_qty.to_base_units().magnitude)
        nd = uw.non_dimensionalise(value)
        return float(nd.magnitude if hasattr(nd, "magnitude") else nd)

    def _check_a_scalar_wall_datum(self, value, label, method):
        """The plain-number rule, and a dimension check, for the scalar wall
        datum of a rotated free-slip wall (u.n) or a Nitsche condition (u.d):
        in a model with reference quantities, on a velocity with units, a
        plain nonzero number is ambiguous and is refused (zero is taken), and a
        value with units of another dimension than the field's is refused (a
        length on a velocity). A value of the field's dimension, or a symbolic
        one without units, is taken as before. Library-internal work is not
        checked. In every model, a value that is not a real number (nan, zoo, a
        complex) is refused, on every rank alike (#1350)."""
        from underworld3.function import functions_unit_system as _fus
        if value is None or _fus._internal_resampling_depth:
            return
        number = value
        if isinstance(number, uw.function.quantities.UWQuantity):
            number = getattr(number, "value", number)
        why = _not_real(number)
        _refuse_on_every_rank(
            None if why is None else f"{method} on '{label}': the value {value} {why}.")
        if not uw.get_default_model().has_units():
            return
        field = getattr(getattr(self, "Unknowns", None), "u", None)
        field_units = getattr(field, "units", None)
        if field_units is None:
            return
        field_dim = uw.units(str(field_units)).dimensionality
        if not bool(dict(field_dim)):
            return
        val = value
        if isinstance(val, np.ndarray) and val.ndim == 0:
            val = val.item()
        given = uw.get_units(val)
        if given is not None and bool(dict(uw.units(str(given)).dimensionality)):
            if uw.units(str(given)).dimensionality != field_dim:
                raise ValueError(
                    f"{method} on '{label}': the value {val} is in {given}, and the "
                    f"field '{getattr(field, 'name', field)}' is in {field_units}. "
                    f"Give the value in the field's units.")
            return
        if isinstance(val, sympy.Basic) and not val.is_number:
            val = sympy.sympify(uw.unwrap(val, keep_constants=False))
            if not val.is_number:
                return                  # symbolic, without units: taken
        plain = isinstance(val, (int, float, np.integer, np.floating)) or (
            isinstance(val, sympy.Basic) and val.is_number)
        if plain and float(val) != 0.0:
            raise ValueError(
                f"{method} on '{label}': the plain number {float(val):g} on the "
                f"field '{getattr(field, 'name', field)}', which is in {field_units}, "
                f"in a model with reference quantities, is ambiguous: {float(val):g} "
                f"of what? Give it units, e.g. uw.quantity({float(val):g}, "
                f"\"{field_units}\"). Zero needs none.")

    def _value_first_bc_args(self, method, conds, boundary, alias=None,
                             alias_name="g"):
        """Normalize BC arguments to the canonical value-first order.

        The canonical BC signature is ``method(conds, boundary, ...)`` with the
        prescribed datum named ``conds`` (Style Charter, API conventions;
        maintainer decisions D2/D3, 2026-07). Two legacy spellings are shimmed
        here, each with exactly one DeprecationWarning:

        * **boundary-first order** — detected conservatively: the first
          positional argument is a string (a boundary label; a BC datum is
          never a string — see :meth:`add_condition`) while the second is not.
          The two arguments are swapped.
        * **the** ``g=`` **keyword alias** for the datum — forwarded to
          ``conds``. Supplying both ``conds`` and ``g`` is an error.

        Returns the normalized ``(conds, boundary)`` pair; ``boundary`` is
        required to be a string on exit.
        """
        legacy_order = False
        legacy_alias = False
        if isinstance(conds, str) and not isinstance(boundary, str):
            conds, boundary = boundary, conds
            legacy_order = True
        if alias is not None:
            if conds is not None:
                raise TypeError(
                    f"{method}() received the boundary datum twice "
                    f"(as 'conds' and as '{alias_name}='); pass it once, "
                    f"as 'conds'")
            conds = alias
            legacy_alias = True
        if legacy_order or legacy_alias:
            # Name the legacy form the caller actually used (Copilot review
            # of #334: a one-size message misdescribed keyword-only calls).
            if legacy_order and legacy_alias:
                legacy_form = f"{method}(boundary, {alias_name}=...)"
            elif legacy_order:
                legacy_form = f"{method}(boundary, conds, ...) positional order"
            else:
                legacy_form = f"the '{alias_name}=' keyword of {method}()"
            import warnings
            warnings.warn(
                f"{legacy_form} is deprecated; "
                f"use {method}(conds, boundary, ...)",
                DeprecationWarning, stacklevel=3)
        if not isinstance(boundary, str):
            raise TypeError(
                f"{method}() requires a boundary label string; "
                f"got {type(boundary).__name__}")
        return conds, boundary

    # Use FE terminology note f_id is 0.
    @timing.routine_timer_decorator
    def add_essential_bc(self, conds, boundary, components=None):
        """
        Add an essential (Dirichlet) boundary condition.

        Alias for :meth:`add_dirichlet_bc`. Essential BCs constrain the
        solution to specified values at boundary nodes.

        Parameters
        ----------
        conds : array-like, float, or sympy.Matrix
            Boundary condition values. Use ``None`` or ``sympy.oo`` for
            unconstrained components.
            In a model with reference quantities, a value on a field with
            units is given with units (``uw.quantity(5, "mm/yr")``) and must
            have the field's dimension; a plain number other than zero is
            refused as ambiguous. On a field without units the values are
            plain model numbers and are not checked.
        boundary : str
            Name of the boundary label (e.g., ``"Top"``, ``"Bottom"``).
            **Case-sensitive**: must match mesh boundary names exactly.
        components : array-like or None, optional
            Deprecated. Use ``None`` in ``conds`` for unconstrained components.

        Examples
        --------
        >>> # Scalar field: fix temperature at boundary
        >>> diffusion.add_essential_bc(300.0, "Top")

        >>> # Vector field: fix both velocity components
        >>> stokes.add_essential_bc([0.0, 0.0], "Bottom")

        >>> # Vector field: fix x-component only, leave y free
        >>> stokes.add_essential_bc([0.0, None], "Left")

        >>> # Symbolic expression as boundary condition
        >>> import sympy
        >>> x, y = stokes.mesh.X
        >>> stokes.add_essential_bc([sympy.sin(x), 0.0], "Top")

        See Also
        --------
        add_dirichlet_bc : Equivalent method (preferred name).
        add_natural_bc : For flux/traction boundary conditions.
        """
        self.add_condition(0, 'dirichlet', conds, boundary, components)
        return

    @timing.routine_timer_decorator
    def add_natural_bc(self, conds, boundary, components=None):
        """
        Add a natural (Neumann) boundary condition.

        Natural BCs specify flux or traction at boundaries. These are
        incorporated as surface integrals in the weak form rather than
        direct constraints on the solution.

        Parameters
        ----------
        conds : array-like, float, or sympy.Matrix
            Boundary condition values: the boundary term of the residual,
            :math:`-F_1\cdot\hat{\mathbf n}` with :math:`\hat{\mathbf n}` the
            outward normal. For a scalar problem a flux; for a vector problem
            whose flux is the stress (Stokes, Elasticity), minus the traction,
            so a pressure :math:`p` on the boundary is :math:`p\hat{\mathbf n}`.
            One value per component, every component set. A natural condition
            has no free component: give ``0.0`` for a component with no load;
            ``None`` is refused.
        boundary : str
            Name of the boundary label (e.g., ``"Top"``, ``"Bottom"``).
            **Case-sensitive**: must match mesh boundary names exactly.
        components : array-like or None, optional
            Deprecated. A natural condition sets every component; leave it out.

        Examples
        --------
        >>> # Scalar: specify heat flux at boundary (insulated if 0)
        >>> diffusion.add_natural_bc(0.0, "Left")  # Insulated boundary

        >>> # Scalar: specify inward heat flux
        >>> diffusion.add_natural_bc(100.0, "Bottom")

        >>> # Vector: a pressure on the Right boundary, outward normal +x
        >>> normal = stokes.mesh.CoordinateSystem.unit_e_0
        >>> stokes.add_natural_bc(pressure * normal, "Right")

        >>> # Free-slip on arbitrary curved surface (spherical models)
        >>> # Uses penalty method with surface normal from mesh.Gamma
        >>> import sympy
        >>> penalty = 1e5
        >>> Gamma = mesh.Gamma  # Surface normal vector field
        >>> Gamma_N = Gamma / sympy.sqrt(Gamma.dot(Gamma))  # Normalize
        >>> # Penalize normal velocity component, allow tangential slip
        >>> stokes.add_natural_bc(penalty * Gamma_N.dot(v.sym) * Gamma_N, "Upper")

        Notes
        -----
        For Stokes problems, natural BCs represent tractions
        :math:`\\mathbf{t} = \\boldsymbol{\\sigma} \\cdot \\mathbf{n}`.

        For free-slip boundary conditions, consider using
        :meth:`add_nitsche_bc` instead of the penalty approach shown
        above. Nitsche provides variationally consistent enforcement
        without penalty tuning and is more robust on spherical shells.

        See Also
        --------
        add_nitsche_bc : Nitsche free-slip (recommended for curved boundaries).
        add_dirichlet_bc : For fixed-value boundary conditions.
        """
        self.add_condition(0, 'neumann', conds, boundary, components)

    @timing.routine_timer_decorator
    def add_dirichlet_bc(self, conds, boundary, components=None):
        """
        Add a Dirichlet (essential) boundary condition.

        Dirichlet BCs fix the solution value at boundary nodes. This is
        the most common type of boundary condition for prescribing known
        values (e.g., fixed temperature, no-slip walls).

        Parameters
        ----------
        conds : array-like, float, or sympy.Matrix
            Boundary condition values. Use ``None`` or ``sympy.oo`` for
            unconstrained components (partial Dirichlet conditions).
            In a model with reference quantities, a value on a field with
            units is given with units (``uw.quantity(5, "mm/yr")``) and must
            have the field's dimension; a plain number other than zero is
            refused as ambiguous. On a field without units the values are
            plain model numbers and are not checked.
        boundary : str
            Name of the boundary label (e.g., ``"Top"``, ``"Bottom"``).
            **Case-sensitive**: must match mesh boundary names exactly.
        components : array-like or None, optional
            Deprecated. Use ``None`` in ``conds`` for unconstrained components.

        Examples
        --------
        >>> # Scalar problem: fix temperature at boundaries
        >>> diffusion.add_dirichlet_bc(300.0, "Top")
        >>> diffusion.add_dirichlet_bc(500.0, "Bottom")

        >>> # Vector problem: no-slip walls (zero velocity)
        >>> stokes.add_dirichlet_bc([0.0, 0.0], "Top")
        >>> stokes.add_dirichlet_bc([0.0, 0.0], "Bottom")

        >>> # Free-slip: fix normal component, leave tangential free
        >>> stokes.add_dirichlet_bc([0.0, None], "Left")   # x=0 at left
        >>> stokes.add_dirichlet_bc([None, 0.0], "Bottom") # y=0 at bottom

        >>> # Lid-driven cavity: moving top boundary
        >>> stokes.add_dirichlet_bc([1.0, 0.0], "Top")

        >>> # Symbolic boundary condition
        >>> x, y = mesh.X
        >>> T_boundary = 300 + 100 * sympy.sin(x * sympy.pi)
        >>> diffusion.add_dirichlet_bc(T_boundary, "Top")

        Raises
        ------
        KeyError
            If ``boundary`` name doesn't match any mesh boundary label.
            Check ``mesh.boundaries.keys()`` for available boundary names.

        See Also
        --------
        add_essential_bc : Alias for this method.
        add_natural_bc : For flux/traction boundary conditions.
        """
        self.add_condition(0, 'dirichlet', conds, boundary, components)

    @property
    def F0(self):
        raise RuntimeError("Contact Developers - SolverBaseClass F0 is being used")

    @property
    def F1(self):
        raise RuntimeError("Contact Developers - SolverBaseClass F1 is being used")

    @property
    def u(self):
        """
        Primary unknown variable (MeshVariable) being solved for.

        For scalar problems (Poisson, advection-diffusion), this is typically a
        scalar field like temperature. For vector problems (Stokes), this is
        typically velocity.
        """
        return self.Unknowns.u

    @u.setter
    def u(self, new_u):
        self.Unknowns.u = new_u
        return

    @property
    def DuDt(self):
        """
        Time derivative manager for advection-diffusion problems.

        This is a :class:`~underworld3.systems.ddt.SemiLagrangian_DDt` object
        that handles material derivatives using semi-Lagrangian advection.
        """
        return self.Unknowns.DuDt

    @DuDt.setter
    def DuDt(self, new_du):
        self.Unknowns.DuDt = new_du
        return

    @property
    def DFDt(self):
        """
        Flux time derivative manager for viscoelastic problems.

        This is a :class:`~underworld3.systems.ddt.SemiLagrangian_DDt` object
        that handles time evolution of stress/flux fields.
        """
        return self.Unknowns.DFDt

    @DFDt.setter
    def DFDt(self, new_dF):
        self.Unknowns.DFDt = new_dF
        return


    @property
    def materials(self):
        """The materials this solver's coefficients come from.

        Assigning a :class:`~underworld3.swarm.MaterialSwarm` sets every
        constitutive-model parameter the materials declare *and* the model
        recognises, by name — so a model script names its materials and their
        properties, and never writes a level set or a mask::

            materials = uw.swarm.MaterialSwarm(mesh, fill_param=3)
            materials.add("mantle", shear_viscosity_0=1.0)
            materials.add("slab",   shear_viscosity_0=1.0e3, density=3400)
            materials["slab"] = mesh.X[1] > 0.53

            stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
            stokes.materials = materials          # sets shear_viscosity_0

        A declared property the model does not recognise (``density`` here) is
        not pushed anywhere; it is available as a blended symbol,
        ``materials.density``, for the model script to use where it belongs.
        One that is neither recognised nor read is reported at solve time,
        because a misspelled viscosity is silently the default one.

        Properties may be changed, and materials repainted, after assignment:
        the blend is symbolic and the push repeats on every change.
        """
        return self._materials

    @materials.setter
    def materials(self, material_swarm):
        if material_swarm is None:
            previous = self._materials
            self._materials = None
            if previous is not None:
                previous._detach(self)     # or it keeps pushing to this solver
            return
        if not hasattr(material_swarm, "_attach"):
            raise TypeError(
                "solver.materials expects a MaterialSwarm (uw.swarm.MaterialSwarm), "
                f"not {type(material_swarm).__name__}"
            )
        self._materials = material_swarm
        material_swarm._attach(self)

    @property
    def constitutive_model(self):
        """
        Constitutive model defining the material behavior.

        The constitutive model provides the stress-strain relationship
        (for Stokes) or diffusivity (for advection-diffusion). Can be set
        as either a class or an instance.

        See Also
        --------
        underworld3.constitutive_models : Available constitutive models.
        """
        return self._constitutive_model

    @constitutive_model.setter
    def constitutive_model(self, model_or_class):

        # A stress history supplied by the user fixes the viscoelastic order
        # (the solver's own _order is set only when it builds the history).
        if self.Unknowns.DFDt is not None and self._order == 0:
            self._order = getattr(self.Unknowns.DFDt, "order", 0) or 0

        ### checking if it's an instance - it will need to be reset
        if isinstance(model_or_class, uw.constitutive_models.Constitutive_Model):
            # A model that cannot read these unknowns (a solid law on a flow
            # solver) is refused before anything is set on it. Interim: the check
            # behind it is a per-family override, to be replaced by declarations
            # of what the unknowns supply and the model reads, compared in one
            # place (docs/developer/design/KINEMATIC_DECLARATIONS_2026-12.md).
            model_or_class._refuse_unknowns(self.Unknowns)
            # Only override the constitutive model's order if the solver has
            # an explicit VE order (> 0). Otherwise preserve the model's default.
            # Done first: a model that refuses the order is never assigned.
            if self._order > 0:
                model_or_class.order = self._order
            # Bound before it is stored: a model that refuses these unknowns
            # (a solid law on a flow solver) is then never assigned.
            model_or_class.Unknowns = self.Unknowns
            self._constitutive_model = model_or_class
            self._constitutive_model._solver_is_setup = False
            # Establish bidirectional reference so parameter changes can propagate to solver
            self._constitutive_model.Parameters._solver = self


        ### checking if it's a class
        elif type(model_or_class) == type(uw.constitutive_models.Constitutive_Model):
            self._constitutive_model = model_or_class(self.Unknowns)
            if self._order > 0:
                self._constitutive_model.order = self._order
            # Establish bidirectional reference so parameter changes can propagate to solver
            self._constitutive_model.Parameters._solver = self



        ### Raise an error if it's neither
        else:
            raise RuntimeError(
                "constitutive_model must be a valid class or instance of a valid class"
            )

        # If the constitutive model requires stress history (e.g. VEP), create the
        # DFDt infrastructure lazily. This means users don't need to choose between
        # Stokes and VE_Stokes — the solver adapts to the constitutive model.
        if self._constitutive_model.requires_stress_history and self.Unknowns.DFDt is None:
            self._create_stress_history_ddt(order=self._constitutive_model.order)

        # Materials assigned before the constitutive model still have to
        # reach it: the push is a no-op while there is no model to push to.
        if getattr(self, "_materials", None) is not None:
            self._materials._push_to(self)

        # May not work due to flux being incomplete
        if self.Unknowns.DFDt is not None:
            self.Unknowns.DFDt.psi_fn = self._constitutive_model.flux.T



    @property
    def tau(self):
        r"""Computed flux from the constitutive model, projected onto the mesh.

        Returns a :class:`~underworld3.discretisation.MeshVariable` containing
        the flux that the solver actually computed. The variable is created
        lazily on first access and updated by solving a projection each time
        the property is read.

        For Stokes-family solvers, this is the deviatoric stress tensor
        :math:`\boldsymbol{\tau}`. For Poisson/diffusion, it is the
        diffusive flux :math:`\kappa \nabla u`. The projection handles
        derivative evaluation internally — users should use this property
        rather than manually reconstructing the flux from the constitutive
        formula.

        Subclasses may override this to return pre-computed values (e.g.
        VE_Stokes returns the stress stored during the solve).

        Returns
        -------
        MeshVariable
            Mesh variable containing the projected flux values.
            Access numerical data via ``.data`` or ``.array``, symbolic
            expression via ``.sym``.
        """

        if self._constitutive_model is None:
            raise RuntimeError(
                "No constitutive model set. Assign solver.constitutive_model first."
            )

        # Lazy initialization of projection infrastructure
        if not hasattr(self, '_tau_var') or self._tau_var is None:
            self._setup_tau_projection()

        # Project the constitutive flux onto the mesh variable
        # Transpose if needed: flux may be (dim,1) column but projector expects row
        flux = self._constitutive_model.flux
        if hasattr(flux, 'shape') and flux.shape[1] == 1 and flux.shape[0] > 1:
            flux = flux.T

        if getattr(self, '_tau_use_multicomponent', False):
            # Symmetric tensor: flatten flux to a row of independent components,
            # solve one multi-component projection, fan result back to SYM_TENSOR.
            # Only set uw_function on first call — the expression structure is
            # stable across timesteps, and constant values (dt_elastic, BDF coeffs)
            # flow through PetscDS constants[] without recompilation.
            if not getattr(self, '_tau_projector_initialised', False) or not self.constitutive_model._solver_is_setup:
                import sympy
                indep = self._tau_indep_indices
                row = sympy.Matrix([[flux[i, j] for (i, j) in indep]])
                self._tau_projector.uw_function = row
                self._tau_projector.smoothing = 0.0
                self._tau_projector_initialised = True
            self._tau_projector.solve()
            for k, (i, j) in enumerate(indep):
                vals = self._tau_projector.u.array[:, 0, k]
                self._tau_var.array[:, i, j] = vals
                if i != j:
                    self._tau_var.array[:, j, i] = vals
        else:
            self._tau_projector.uw_function = flux
            self._tau_projector.smoothing = 0.0
            self._tau_projector.solve()

        return self._tau_var

    def _setup_tau_projection(self):
        """Create the mesh variable and projector for tau (lazy init)."""

        import math
        flux = self._constitutive_model.flux
        dim = self.mesh.dim
        rows, cols = flux.shape

        # Determine variable type and create appropriate projection solver
        if rows == cols and rows == dim:
            # Symmetric tensor flux (Stokes / VE_Stokes stress).
            # User-facing: SYM_TENSOR so downstream .array[:, i, j] reads are unchanged.
            # Internal:    (1, Nc) MATRIX variable driven by SNES_MultiComponent_Projection,
            #              eliminating the per-component DM cycling of SNES_Tensor_Projection.
            self._tau_var = uw.discretisation.MeshVariable(
                f"tau_{self.instance_number}",
                self.mesh,
                (dim, dim),
                vtype=uw.VarType.SYM_TENSOR,
                degree=self.u.degree,
                continuous=True,
                varsymbol=r"{\tau}",
            )
            Nc = math.comb(dim + 1, 2)
            self._tau_indep_indices = [
                (i, j) for i in range(dim) for j in range(i, dim)
            ]
            self._tau_flat_var = uw.discretisation.MeshVariable(
                f"tau_flat_{self.instance_number}",
                self.mesh,
                (1, Nc),
                vtype=uw.VarType.MATRIX,
                degree=self.u.degree,
                continuous=True,
                varsymbol=r"{\tau_{\mathrm{flat}}}",
            )
            from underworld3.systems.solvers import SNES_MultiComponent_Projection
            self._tau_projector = SNES_MultiComponent_Projection(
                self.mesh,
                u_Field=self._tau_flat_var,
                n_components=Nc,
                degree=self.u.degree,
                verbose=False,
            )
            self._tau_use_multicomponent = True

        elif rows == dim and cols == 1:
            # Vector flux (Poisson heat flux)
            self._tau_var = uw.discretisation.MeshVariable(
                f"tau_{self.instance_number}",
                self.mesh,
                dim,
                vtype=uw.VarType.VECTOR,
                degree=self.u.degree,
                continuous=True,
                varsymbol=r"{\mathbf{q}}",
            )
            from underworld3.systems.solvers import SNES_Vector_Projection
            self._tau_projector = SNES_Vector_Projection(
                self.mesh, self._tau_var, verbose=False
            )

        elif cols == dim and rows == 1:
            # Transposed vector flux
            self._tau_var = uw.discretisation.MeshVariable(
                f"tau_{self.instance_number}",
                self.mesh,
                dim,
                vtype=uw.VarType.VECTOR,
                degree=self.u.degree,
                continuous=True,
                varsymbol=r"{\mathbf{q}}",
            )
            from underworld3.systems.solvers import SNES_Vector_Projection
            self._tau_projector = SNES_Vector_Projection(
                self.mesh, self._tau_var, verbose=False
            )

        else:
            raise RuntimeError(
                f"Cannot create tau projection for flux shape {flux.shape}. "
                f"Expected ({dim},{dim}) tensor, ({dim},1) or (1,{dim}) vector."
            )

    def validate_solver(self):
        """
        Checks to see if the required properties have been set.
        Over-ride this one if you want to check specifics for your solver"""

        name = self.__class__.__name__

        if not isinstance(self.u, uw.discretisation._MeshVariable):
            print(f"Vector of unknowns required")
            print(f"{name}.u = uw.discretisation.MeshVariable(...)")

        if not isinstance(self.constitutive_model, uw.constitutive_models.Constitutive_Model):
            print(f"Constitutive model required")
            print(f"{name}.constitutive_model = uw.constitutive_models...")

        return

    def get_dof_partition(self,
                          section_type: str,
                          filename: Optional[str | None] = None,
                          outputPath: Optional[str] = ""):
        """
        Obtains how the degrees of freedom (DOF) are distributed/divided among the processors and saves them in an h5 file.
        Parameters
        ----------
        section_type:
            Can be: "local" which includes DOFs from ghost points or "global" which differentiates DOFs from ghost points by having negative values.
        filename:
            Output file name. If None, will print out results; if set to a string, the final output file will be <filename>_<section_type>.u.h5.
        outputPath:
            Path of directory where data is saved. If left empty it will save the data in the current working directory.
        """

        self.validate_solver()  # mainly check if self.u is properly set

        u_id = self.Unknowns.u.field_id
        fname = None if filename is None else f"{filename}_{section_type}.u.h5"

        self._get_dof_partition_by_field_id(section_type    = section_type,
                                            field_id        = u_id,
                                            filename        = fname,
                                            outputPath      = outputPath)

        return


    def _get_dof_partition_by_field_id(self,
                                       section_type: str,
                                       field_id: int,
                                       filename: Optional[str | None] = None,
                                       outputPath: Optional[str] = ""):
        """
        Private version of get_dof_partition with field_id as an additional parameter.
        Parameters
        ----------
        section_type:
            Can be: "local" which includes DOFs from ghost points or "global" which differentiates DOFs from ghost points by having negative values.
        field_id:
            The field id
        filename:
            Output file name. If None, will print out results; if set to a string, resulting h5 file has the following keys: field_id, rank, dof.
        outputPath:
            Path of directory where data is saved. If left empty it will save the data in the current working directory.
        """

        import os
        import h5py
        import numpy as np

        # check if section type is valid
        if section_type not in ['local', 'global']:
            raise ValueError("'section_type' unknown. Value must be either 'local' or 'global'")

        # check if path exists
        if os.path.exists(os.path.abspath(outputPath)):  # easier to debug abs
            pass
        else:
            raise RuntimeError(f"{os.path.abspath(outputPath)} does not exist")

        # check if we have write access
        if os.access(os.path.abspath(outputPath), os.W_OK):
            pass
        else:
            raise RuntimeError(f"No write access to {os.path.abspath(outputPath)}")


        # get all points in the DAG of this partition
        if section_type == "local":
            section = self.mesh.dm.getLocalSection()
        elif section_type == "global":
            section = self.mesh.dm.getGlobalSection()

        # NOTE: negative DOFs mean that these are ghost ones and owned by a different process

        ptStart, ptEnd = section.getChart() # will give all DOFs including ghosts

        fdofs = [section.getFieldDof(pt, field_id) for pt in range(ptStart, ptEnd)]
        fdofs = np.array(fdofs)
        pos_dof_data = np.array([field_id, uw.mpi.rank, fdofs[fdofs > 0].sum()])

        if section_type == "global":
            neg_dof_data = np.array([field_id, uw.mpi.rank, fdofs[fdofs < 0].sum()])

        comm = uw.mpi.comm

        # Gather the arrays on rank 0
        gath_pos_dof_data = comm.gather(pos_dof_data, root = 0)
        if section_type == "global":
            gath_neg_dof_data = comm.gather(neg_dof_data, root = 0)

        # pack data and save to a dataframe for formatted opening
        if uw.mpi.rank == 0:
            gath_dof_data = np.vstack(gath_pos_dof_data)
            if section_type == "global":
                gath_dof_data = np.vstack([gath_pos_dof_data, gath_neg_dof_data])

            if filename is None: # print out
                print(f"Section type: {section_type}")
                print(f"| Field ID      | Rank           | # DOFs        |")
                print(f"| ---------------------------------------------- |")
                for i in range(gath_dof_data.shape[0]):
                    print(
                        f"| {gath_dof_data[i, 0]:<15}|{gath_dof_data[i, 1]:<15}|{gath_dof_data[i, 2]:<15}|"
                    )
                print(f"| ---------------------------------------------- |")
                print("\n", flush = True)

            else: # save
                with h5py.File(f"{outputPath}/{filename}", "w") as f:
                    f.create_dataset("field_id", data = gath_dof_data[:, 0])
                    f.create_dataset("rank", data = gath_dof_data[:, 1])
                    f.create_dataset("dof", data = gath_dof_data[:, 2])

        return

    def _assemble_volume_reaction(self, time=None, verbose=False):
        """RAW per-rank FEM VOLUME residual (no boundary terms) in the DM-local layout,
        as a numpy array.

        At an essential-BC (Dirichlet) node this residual IS the consistent boundary
        reaction — the integrated nodal flux :math:`\\int_\\Gamma (F\\cdot\\hat n)\\phi_i`
        (heat flux for a scalar diffusion solve, traction for Stokes). Interior nodes are
        ~0. General across scalar / vector / Stokes solvers: the current solution is
        gathered from ``self.fields`` when present (Stokes) else the single
        ``Unknowns.u`` field.

        NOTE: the returned array is NOT globally assembled. The DM has overlap=0, so each
        rank computes only its OWNED cells' contribution; a boundary node shared across a
        partition cut therefore holds only this rank's PARTIAL reaction. The complete
        reaction is assembled by the caller (``utilities.boundary_flux._desmear``) by
        SUMMING each rank's partial by coordinate — not by a hand-rolled localToGlobal.
        """
        cdef DM dm
        cdef Vec xvec
        cdef Vec fvec
        cdef DM _time_dm_reaction
        cdef PetscFormKey key
        cdef IS ccell_is
        cdef PetscReal residual_time = 0.0
        cdef PetscReal implicit_form_time = <PetscReal>-1.7976931348623157e308

        self._build(verbose, False, None)

        if time is not None:
            t_nd = self._nondimensional_time(time)
            _time_dm_reaction = self.dm
            UW_DMSetTime(_time_dm_reaction.dm, <PetscReal>t_nd)
            residual_time = <PetscReal>t_nd

        self.mesh.update_lvec()
        self.dm.setAuxiliaryVec(self.mesh.lvec, None)
        self.mesh._verify_integration_rule(getattr(self, "petsc_fe_u", None))
        self._update_constants()

        gvec = self.dm.getGlobalVec()
        xlocal = self.dm.getLocalVec()
        flocal = self.dm.getLocalVec()
        gvec.setArray(0.0)
        xlocal.setArray(0.0)
        flocal.setArray(0.0)

        try:
            # gather the current solution into the global vector (field-structure agnostic)
            if getattr(self, "fields", None):
                for name, var in self.fields.items():
                    sgvec = gvec.getSubVector(self._subdict[name][0])
                    self._subdict[name][1].localToGlobal(var.vec, sgvec)
                    gvec.restoreSubVector(self._subdict[name][0], sgvec)
            else:
                _names, _iss, _subdms = self.dm.createFieldDecomposition()
                try:
                    sgvec = gvec.getSubVector(_iss[0])
                    try:
                        _subdms[0].localToGlobal(self.Unknowns.u.vec, sgvec)
                    finally:
                        gvec.restoreSubVector(_iss[0], sgvec)
                finally:
                    for _is in _iss:
                        _is.destroy()
                    for _subdm in _subdms:
                        _subdm.destroy()

            self.dm.globalToLocal(gvec, xlocal)

            dm = self.dm
            xvec = xlocal
            fvec = flocal
            # Constrained (Dirichlet) DOFs are ABSENT from the global vector,
            # so the localToGlobal/globalToLocal round trip above leaves them
            # ZERO in xlocal. Insert the essential boundary values before
            # integrating: without this the residual is evaluated against a
            # state whose boundary values are wrong wherever g != 0, and the
            # 'reaction' on inhomogeneous Dirichlet boundaries is garbage
            # (issue #407 — g=0 boundaries were accidentally correct).
            CHKERRQ(DMPlexInsertBoundaryValues(dm.dm, PETSC_TRUE, xvec.vec,
                                               residual_time, NULL, NULL, NULL))
            CHKERRQ(DMPlexSNESComputeResidualFEM(dm.dm, xvec.vec, fvec.vec, NULL))

            # Return the RAW local residual: each rank has computed its OWNED cells'
            # contribution to its local nodes (the DM has overlap=0, so a boundary node
            # shared across a partition cut holds only this rank's PARTIAL contribution).
            # The caller assembles the complete reaction by summing these partials across
            # ranks by coordinate (boundary_flux._desmear), consistent with the boundary-
            # mass gather — this reproduces the rock-solid volume integral at cut nodes.
            return np.array(flocal.array, copy=True)
        finally:
            self.dm.restoreLocalVec(flocal)
            self.dm.restoreLocalVec(xlocal)
            self.dm.restoreGlobalVec(gvec)

    def boundary_flux(self, boundary, mass="auto", remove_mean=False, normal=None):
        r"""Consistent boundary flux on ``boundary``, recovered from the essential-BC
        reaction of the last solve (the Consistent Boundary Flux method).

        Returns ``(xs, flux)`` with one entry per boundary node on this rank: for a
        **scalar** solver the outward normal flux :math:`F\cdot\hat n` (e.g. surface heat
        flux :math:`-k\,\partial T/\partial n`, whose boundary mean is the Nusselt
        number); for a **vector** solver the traction :math:`\sigma\cdot\hat n` (pass
        ``normal`` to get the scalar normal component :math:`\hat n\cdot\sigma\cdot\hat n`).

        ``mass`` de-smears the nodal reaction with ``"lumped"``, ``"consistent"``,
        ``"p1"`` or ``"midpoint"`` boundary mass. ``"auto"`` (default) selects lumped
        recovery for 2D P1/P2 traces and 3D P1 triangles, MIDPOINT-RECONSTRUCTED
        recovery for 3D P2 triangles (row-sum lumping is invalid there and the
        consistent solve amplifies at vertices — #633), and the consistent solve for 2D
        traces of degree >= 3 (where lumping is only O(h) pointwise).
        ``remove_mean`` subtracts the boundary mean — leave ``False`` for a physical
        flux (the mean is the Nusselt number); ``True`` gives a gauge-free field.

        Three-dimensional recovery supports triangular P1/P2 traces; quadrilateral
        traces raise explicitly. Reaction and mass assembly are partition-independent.
        For vector fluxes, supply an analytic ``normal`` when strict partition
        independence of the normal projection is required; geometric facet-normal
        averaging at partition seams has a small pre-existing partition sensitivity.

        .. warning::
           On CURVED boundaries, P2 **vertex** values converge only slowly: the P2
           vertex basis has zero surface mean, so vertex reactions carry only the
           O(h) facet-geometry error, which the recovery faithfully reconstructs
           (measured: 93%→55% error under one refinement, while midpoints go
           2.8%→0.7%). Pointwise consumers on curved boundaries should use
           **edge-midpoint values** or integral/fitted quantities, never vertex
           values (issue #414). Flat boundaries are exact up to solver tolerance."""
        from underworld3.utilities.boundary_flux import boundary_flux as _bf
        return _bf(self, boundary, mass=mass, remove_mean=remove_mean, normal=normal)

    def boundary_flux_field(self, boundary, field, mass="auto",
                            remove_mean=False, scale=1.0, normal=None):
        r"""Write the consistent boundary flux (see :meth:`boundary_flux`) onto a scalar
        MeshVariable ``field`` at the boundary nodes (interior untouched), multiplied by
        ``scale``. This is the field hand-off for downstream machinery (surface heat
        flux for coupling, or — with ``remove_mean=True`` and ``scale=-1/(\Delta\rho g)``
        — dynamic topography). Returns ``field``.

        Note that ``scale`` is a generic multiplier, NOT the ``buoyancy_scale``
        taken by :meth:`dynamic_topography` / ``topography``: for topography the
        relationship is ``scale = -1 / buoyancy_scale`` (there the division by
        :math:`\Delta\rho\,g` and the minus sign are internal)."""
        from underworld3.utilities.boundary_flux import boundary_flux_field as _bff
        return _bff(self, boundary, field, mass=mass, remove_mean=remove_mean,
                    scale=scale, normal=normal)

    def boundary_flux_integral(self, boundary):
        r"""Integrated scalar CBF flux through ``boundary``.

        This is the direct integral diagnostic for quantities such as Nusselt
        numbers. It sums the consistent scalar nodal reactions collectively,
        avoiding pointwise de-smearing and a temporary flux MeshVariable. Use
        :meth:`boundary_flux` or :meth:`boundary_flux_field` when nodal values
        are required.
        """
        from underworld3.utilities.boundary_flux import boundary_flux_integral as _bfi
        return _bfi(self, boundary)


## Specific to dimensionality


    def _rotated_max_it(self):
        """The rotated loop's iteration cap (#920): a user-set ``snes_max_it``,
        else 50. ``SNES_Stokes_SaddlePt`` owns the key and overrides this."""
        if not self.petsc_options.hasName("snes_max_it"):
            return 50
        try:
            return int(self.petsc_options.getString("snes_max_it"))
        except Exception:
            # A value that is not an integer (a bare flag holds None): this solve
            # takes the default and leaves the value for PETSc to object to.
            return 50

    def _rotated_tolerance_key(self, key, default):
        """A user-set tolerance ``key`` for the rotated loop, else ``default``. A value
        that is not a number takes the default, as in ``_rotated_max_it``."""
        if not self.petsc_options.hasName(key):
            return default
        try:
            return float(self.petsc_options.getString(key))
        except Exception:
            # A bare flag holds None, and a word will not convert: this solve takes
            # the default and leaves the value for PETSc to object to.
            return default

    def _rotated_tolerances(self):
        """The rotated loop's ``(rtol, atol, stol)`` (#924): a user-set ``snes_rtol``,
        ``snes_atol`` or ``snes_stol``, else ``tolerance``, 1e-11 and 1e-8, the loop's
        own defaults. The ``tolerance`` setter writes ``snes_rtol``, so the key reads
        as the tolerance until the user moves it; nothing in the library writes the
        other two. ``SNES_Stokes_SaddlePt`` owns ``snes_rtol`` and overrides this."""
        return (self._rotated_tolerance_key("snes_rtol", float(self.tolerance)),
                self._rotated_tolerance_key("snes_atol", 1.0e-11),
                self._rotated_tolerance_key("snes_stol", 1.0e-8))

    def _solve_rotated_if_registered(self, zero_init_guess, verbose, picard, time):
        """Run the rotated strong-constraint solve when a rotated free-slip
        boundary or a split-fault contact is registered, and return True; return
        False when neither is, so the caller continues on the standard SNES path.

        Shared by the saddle-point (Stokes) and vector (thin sheet) solvers: the
        rotation, the Newton loop and the reaction recovery live in
        ``utilities/rotated_bc.py`` and address the velocity field by name.
        """
        cdef DM _time_dm
        if not (self._rotated_freeslip_bcs or self._fault_contact_faults):
            return False
        # every solver's rotated path passes here (a vector projection with a
        # law included); the check reads registrations only, the same on every
        # rank (#940)
        from underworld3.utilities.fault_contact import (
            refuse_essential_conditions_on_law_faults)
        refuse_essential_conditions_on_law_faults(self)
        # Rotated strong free-slip: delegate to the rotated_bc module (per-node DOF
        # rotation + strong v_n=0 + reaction=sigma_nn). Handles the whole assemble/
        # solve/rotate-back/gauge-removal; stashes info for boundary_normal_traction.
        # Run the same pre-solve preamble as the standard path so the pointwise
        # functions see the DM time, the auxiliary vector, and updated constants
        # (needed for problems whose coefficients live in auxiliary fields). This
        # must precede the nonlinearity probe below so the trial assemblies see
        # the correct coefficients.
        if time is not None:
            t_nd = self._nondimensional_time(time)
            _time_dm = self.dm
            UW_DMSetTime(_time_dm.dm, t_nd)
        self.mesh.update_lvec()
        self.dm.setAuxiliaryVec(self.mesh.lvec, None)
        self._update_constants(record=True)

        # guard() refuses rotated free-slip, but the BC can be added AFTER arming.
        # Re-check here: this path never reaches the instrumentation, so an armed
        # guard would be silently inert -- the exact state guard() exists to refuse.
        # TODO(BUG): unfinished work. The rotated Krylov loop can carry the same
        # instrumentation (the guard is KSP monitors and convergence tests).
        if (getattr(self, "_instrumentation", None) is not None
                and self._instrumentation.armed):
            raise NotImplementedError(
                "a wall-clock guard is armed but this solve takes the rotated "
                "free-slip path, which runs its own Krylov loop outside self.snes "
                "and cannot be bounded by it. Call unguard() first."
            )
        # ONE path for linear and nonlinear models: the manual outer
        # Newton/Picard loop that rotates F(u), J(u) and the strong
        # v_n = u_n constraint every iteration. It honours zero_init_guess
        # (warm start), the Picard warmup count, and the consistent_jacobian
        # tangent (Picard / Newton / continuation); a linear model converges
        # after its first increment, so no up-front nonlinearity probe is
        # paid (the loop self-terminates; _residual_is_nonlinear survives as
        # a lazy guard inside the picard+pure-Newton corner).
        from underworld3.utilities.rotated_bc import solve_rotated_freeslip
        rtol, atol, stol = self._rotated_tolerances()
        self._rotated_freeslip_info = solve_rotated_freeslip(
            self, self._rotated_freeslip_bcs, verbose=verbose,
            zero_init_guess=zero_init_guess, picard=picard,
            max_it=self._rotated_max_it(), rtol=rtol, atol=atol, stol=stol,
            # An explicit `time=` reaches the kernels through petsc_t on
            # the DM — invisible to every state counter and constant
            # value, so it must veto the cached-operator fast path.
            force_operator_refresh=time is not None)
        # This path solves via ksp.solve on the rotated operator (not self.snes),
        # so give it a report from the rotated result rather than leaving a stale one.
        _rotated_report = self._capture_rotated_report(self._rotated_freeslip_info)
        # The warm-start flag must follow the rotated solve's own verdict — the SNES
        # was never run, so the generic reader would latch a stale reason.
        self._record_convergence_status(converged=_rotated_report.converged)
        self._warn_on_capped_rotated_sub_solves(self._rotated_freeslip_info)
        # raised after the result and the convergence status are recorded, so a
        # caller that catches it reads a failed solve (#907)
        if self._rotated_freeslip_info.get("linear_failure"):
            raise RuntimeError(self._rotated_freeslip_info["linear_failure"])
        return True

    def _reject_mixed_constraint_mechanisms(self, adding):
        """Refuse a rotated constraint and a block constraint on one solver (#464).

        The rotated driver builds its own index-set fieldsplit over exactly two
        fields (``rotated_bc._solve_rotated_iterative``), and ``build_rotation``
        addresses velocity and pressure by field number. A block constraint
        registers a multiplier field of its own, and those DOFs are in neither
        index set — the preconditioner would then be built over a strict subset
        of the operator's rows, with nothing said about it.

        The two are alternative ways to impose the same wall-normal condition,
        so asking for both is a configuration error rather than a case to
        support. Supporting it would need a third split for the multipliers and
        a ``build_rotation`` that knows about them.

        Parameters
        ----------
        adding : str
            Name of the method being called, so the message can say which
            mechanism is already in place and which one was refused.
        """

        # TODO(BUG): unfinished work. The rotated split can take the multipliers into
        # its split 1 the way it takes coupled fields into split 0
        # (rotated_bc._velocity_split_is), with Q the identity on their rows.
        mechanisms = self._constraint_mechanisms()
        rotated = mechanisms["rotated_freeslip"] + mechanisms["fault_contact"]
        multipliers = mechanisms["multipliers"]

        if adding == "solve":
            # The dispatch reads both lists, so it can only report the pair.
            if not (rotated and multipliers):
                return
            raise RuntimeError(
                f"solve(): this solver carries {len(rotated)} rotated "
                f"(free-slip or fault contact) and {len(multipliers)} "
                f"block-constraint boundary condition(s). The rotated solve "
                f"splits velocity and pressure by field number and the "
                f"multiplier fields lie outside that split, so the "
                f"preconditioner would cover only part of the operator. Both "
                f"impose the same wall-normal condition — use one of them "
                f"(issue #464)."
            )

        if adding == "add_constraint_bc":
            if not rotated:
                return
            present, refused = len(rotated), "a block constraint"
            present_kind = "rotated (free-slip or fault contact)"
        else:
            if not multipliers:
                return
            present, refused = len(multipliers), "a rotated constraint"
            present_kind = "block-constraint multiplier"

        raise RuntimeError(
            f"{adding}(): this solver already carries {present} "
            f"{present_kind} boundary condition(s), so it cannot also take "
            f"{refused}. The rotated solve splits velocity and pressure by "
            f"field number and a block constraint adds a multiplier field "
            f"outside that split, so the preconditioner would cover only part "
            f"of the operator. Both impose the same wall-normal condition — "
            f"use one of them (issue #464)."
        )

    def add_rotated_freeslip_bc(self, conds=None, boundary=None, normal=None):
        r"""Add STRONG free-slip (:math:`\mathbf{u}\cdot\hat{\mathbf n}=0`) by rotating
        the boundary velocity DOFs into a per-node (normal, tangential) frame and
        imposing the rotated normal component as an exact Dirichlet constraint.

        Unlike Nitsche/penalty free-slip (weak, leaks :math:`\mathcal O(10^{-3})`),
        this enforces zero wall-normal flow to machine precision, and the constraint
        **reaction** is the consistent boundary normal traction
        :math:`\sigma_{nn}` (see :meth:`boundary_normal_traction`) with no
        augmented-Lagrangian splitting. Correct on deformed / tilted / curved
        boundaries because the normal is taken per node.

        Parameters
        ----------
        conds : float, scalar sympy expression, or None, optional
            Prescribed wall-normal velocity datum :math:`\tilde u_n` (the SCALAR
            component along the outward normal), in the canonical value-first BC
            order (Style Charter, API conventions). Zero (or ``None``) is pure
            free-slip :math:`\mathbf{u}\cdot\hat{\mathbf n}=0`. A non-zero value
            — a number, a sympy expression of ``mesh.X``, or a scalar field read
            such as ``h_dot.sym[0]`` — is imposed strongly (machine precision) as
            :math:`\mathbf{u}\cdot\hat{\mathbf n}=\tilde u_n`, evaluated at the
            boundary nodes at each ``solve()``. On an enclosed boundary the
            datum must be discretely flux-free (:math:`\oint \tilde u_n = 0`)
            for incompressibility. A corner/edge node shared between rotated
            boundaries has no single normal and stays at the free-slip pinning
            (datum ignored there). Vector/matrix values are rejected.
        boundary : str
            Boundary label to constrain.
        normal : None or sympy 1×dim Matrix or array, optional
            Per-node outward normal source. ``None`` (the default, and normally
            the right choice) uses the geometric facet normal, measure-weighted
            so that it is consistent with the straight-facet boundary integral
            the assembler evaluates. A sympy ``1×dim`` matrix supplies an
            analytic normal (``X/|X|`` on a spherical cap, a constant on a
            planar face): exact for the TRUE surface, but the assembler still
            integrates over the facets, so it keeps a consistency error that
            grows with facet non-uniformity. Use it when the constraint must
            follow the geometry rather than the mesh. A constant array is also
            accepted. See ``docs/developer/subsystems/rotated-freeslip.md``.

        Notes
        -----
        A node shared by several rotated-free-slip boundaries (a box corner, a 3D
        edge) is constrained on the whole span of its accumulated normals: a 3D
        face frees two tangential directions, a 3D edge frees one (the edge
        tangent), a corner is fully pinned. Registering delegates the solve to
        :mod:`underworld3.utilities.rotated_bc`.

        The legacy boundary-first call ``add_rotated_freeslip_bc(boundary,
        normal)`` is detected conservatively (the first positional argument is
        a string — the datum is never a string) and shimmed with one
        DeprecationWarning: the string becomes ``boundary`` and a second
        positional argument, if present, becomes ``normal``.
        """
        self._reject_mixed_constraint_mechanisms("add_rotated_freeslip_bc")

        if isinstance(conds, str):
            # legacy boundary-first call: (boundary[, normal])
            if boundary is not None:
                if normal is not None:
                    raise TypeError(
                        "add_rotated_freeslip_bc() received 'normal' twice "
                        "(positionally, legacy order, and as a keyword)")
                normal = boundary
            boundary = conds
            conds = None
            import warnings
            warnings.warn(
                "add_rotated_freeslip_bc(boundary, normal) is deprecated; "
                "use add_rotated_freeslip_bc(conds, boundary, normal=...) "
                "with conds=0 (or boundary=... by keyword)",
                DeprecationWarning, stacklevel=2)
        if not isinstance(boundary, str):
            raise TypeError(
                f"add_rotated_freeslip_bc() requires a boundary label string; "
                f"got {type(boundary).__name__}")
        # A wall the mesh holds no label for has no nodes to constrain: a solid
        # disc names "Lower" and has no inner wall (#1163). Whether the label
        # exists is a property of the distributed DM, so every rank refuses.
        if not self.mesh.dm.hasLabel(boundary):
            held = [b.name for b in self.mesh.boundaries
                    if self.mesh.dm.hasLabel(b.name)]
            raise ValueError(
                f"add_rotated_freeslip_bc(): the mesh holds no boundary labelled "
                f"{boundary!r}; the boundaries it holds are {held}")
        if conds is not None:
            if isinstance(conds, np.ndarray) and conds.ndim == 0:
                conds = conds.item()        # a 0-d array is its number
            if isinstance(conds, (sympy.MatrixBase, list, tuple, np.ndarray)):
                raise TypeError(
                    "add_rotated_freeslip_bc(conds=...) takes the SCALAR "
                    "wall-normal datum u.n; got a vector/matrix value")
            # a raw pint quantity is taken as a uw.quantity is (#1306)
            conds = uw.function.quantities.from_raw_pint(conds)
            self._check_a_scalar_wall_datum(conds, boundary, "add_rotated_freeslip_bc")
            conds = self._wall_datum_in_model_units(conds)
            # Value comparison, not sympy's structural ==: Float(0.0) != Integer(0)
            # structurally, but both are zero data (the free-slip member of the
            # family). is_zero is True only when sympy can PROVE zero, so a
            # symbolic datum (field read, expression) is correctly kept.
            if sympy.sympify(conds).is_zero is not True:
                self._rotated_freeslip_datum[boundary] = conds
        from underworld3.utilities.rotated_bc import _refuse_a_field_normal
        _refuse_a_field_normal(normal, boundary)
        self._rotated_freeslip_bcs.append((boundary, normal))
        self.is_setup = False
        return

    def add_fault_bc(self, conds=0, boundary=None, normal=None):
        r"""Interface condition on a split-node fault (value-first).

        ``boundary`` names a fault split by ``Mesh.add_fault`` (or
        ``fault_split.split_fault``); the mesh carries its coincident DOF
        pairing. The no-opening constraint :math:`[\mathbf v]\cdot\hat n = 0`
        is always imposed strongly; ``conds`` sets the tangential law:

        * ``conds = 0`` — frictionless (perfectly slippery): zero shear
          traction, the slip emerges (the stress-driven crack).
        * ``conds`` > 0 — viscous interface :math:`\tau = \eta_f V` with
          ``conds`` = :math:`\eta_f` (viscosity per unit length; the
          zero-thickness limit of a band is :math:`\eta_f = \eta_{band}/w`,
          where :math:`\eta_{band}` is the band's OWN weak-zone viscosity —
          not the background's — and :math:`w` its width). ``conds`` large
          removes the fault (only the JUMP is penalised — nothing becomes
          rigid).

        ``normal`` optionally supplies the fault's smooth unit normal —
        a sympy ``1×dim`` Matrix in ``mesh.X`` (same conventions as
        :meth:`add_rotated_freeslip_bc`), the string ``"trace"`` (2-D: the
        smoothed normal is built from the fault's own stored polyline —
        the right choice for digitized traces with no analytic formula),
        or a constant ``(dim,)`` array. Use it whenever the fault trace is
        a SAMPLED SMOOTH CURVE: the default per-node normal averages the
        adjacent facet normals, which zig-zags at the sampling kinks, and
        the no-opening constraint then forbids smooth slip past each kink —
        slip notches and normal-traction sawteeth that GROW under mesh
        refinement. The smooth normal restores the smooth curve's
        mechanics on the same polyline mesh. On a straight fault the
        default is already exact, and a deliberately KINKED fault should
        NOT be smoothed — there the kink response is the physics.

        The solve then takes the rotated strong-constraint path
        (``utilities/rotated_bc.py`` with the pair blocks of
        ``utilities/fault_contact.py``); ``guard()`` /
        ``estimate_difficulty()`` are unavailable, as for rotated free-slip.
        Slip and leak per coincident pair afterwards:
        ``fault_contact.fault_slip(solver, boundary,
        solver._rotated_freeslip_info)``.
        """
        from underworld3.utilities import fault_contact

        self._reject_mixed_constraint_mechanisms("add_fault_bc")

        if not isinstance(boundary, str):
            raise TypeError(
                f"add_fault_bc() requires the fault's boundary name string; "
                f"got {type(boundary).__name__}")
        eta_f = float(conds)
        if eta_f == 0.0:
            fault_contact.add_frictionless_fault_bc(self, boundary,
                                                    normal=normal)
        else:
            fault_contact.add_viscous_fault_bc(self, eta_f, boundary,
                                               normal=normal)
        self.is_setup = False
        return

    def _residual_is_nonlinear(self, tol=1e-8):
        r"""True if the Stokes residual is nonlinear in the unknowns :math:`(v, p)`
        — i.e. the assembled Jacobian depends on the solution, so Newton / Picard
        iteration is required.

        Detected by a NUMERICAL probe: assemble the Jacobian at two distinct
        velocity states and compare. A symbolic test on ``F1.sym`` cannot see the
        nonlinearity — the effective viscosity's strain-rate (velocity-gradient)
        dependence is carried as a JIT-substituted *placeholder* symbol
        (``\dot\varepsilon_{II}``) in the flux, decoupled from the gradient
        ``L`` in the symbolic form, so it only becomes visible once the operator
        is assembled at a concrete iterate. Constant- or temperature-dependent
        viscosity ⇒ ``J`` independent of ``v`` ⇒ the two assemblies are
        bit-identical ⇒ linear.

        Used as a LAZY guard in the rotated-free-slip loop's picard + pure-Newton
        corner (a Picard warmup is meaningless for a linear residual and impossible
        for pure Newton) — the loop itself needs no up-front probe, it
        self-terminates. The caller must have run the pre-solve preamble
        (auxiliary vector + constants) so the assembly sees the correct
        coefficients.
        """
        snes = self.snes
        dm = self.dm
        snes.setUp()
        J = snes.getJacobian()[0]
        U1 = dm.getGlobalVec(); U2 = dm.getGlobalVec()
        # two distinct smooth, bounded states with non-zero velocity gradients
        # (a linear operator gives the SAME J for both; only a solution-dependent
        # viscosity makes them differ). Ownership-relative index keeps it
        # partition-independent enough for the norm comparison.
        rs, re = U1.getOwnershipRange()
        idx = np.arange(rs, re, dtype=float)
        # write IN PLACE into each vec's PETSc-owned array (getArray returns a writable
        # view). setArray with a fresh numpy temporary on a POOLED getGlobalVec is risky:
        # its storage lifetime/pool reuse is not guaranteed for the later computeJacobian.
        a1 = U1.getArray(); a1[:] = 0.1 * np.sin(0.7 * idx + 0.3)
        a2 = U2.getArray(); a2[:] = 0.1 * np.sin(1.3 * idx + 1.1)
        J1 = J.copy(); J2 = J.copy()
        try:
            snes.computeJacobian(U1, J1)
            snes.computeJacobian(U2, J2)
            J2.axpy(-1.0, J1)                       # J2 <- J(U2) - J(U1)
            rel = J2.norm() / (J1.norm() + 1e-300)
        finally:
            dm.restoreGlobalVec(U1); dm.restoreGlobalVec(U2)
            J1.destroy(); J2.destroy()
        return rel > tol

    def boundary_normal_traction(self, boundary, mass="auto"):
        r"""Return the boundary normal traction :math:`\sigma_{nn}` on a
        rotated-free-slip ``boundary`` as the constraint reaction from the last
        solve — the smooth, bounded quantity used for dynamic topography
        (:math:`h_\infty=-(\sigma_{nn}-\overline{\sigma_{nn}})/\rho g`). Requires a
        prior :meth:`add_rotated_freeslip_bc` on ``boundary`` and a completed
        :meth:`solve`.

        ``mass="auto"`` (default) uses lumped recovery for 2D traces and 3D P1
        triangles, and MIDPOINT-RECONSTRUCTED recovery for 3D P2 triangles (the
        consistent solve, keeping its superconvergent midpoints, with vertices rebuilt
        from them). ``"p1"`` selects the simpler P1-projected recovery; explicit
        ``"lumped"`` and ``"consistent"`` remain available where mathematically valid;
        ``"consistent"`` is pointwise-exact on a P2 trace in exact arithmetic but
        its zero vertex row sums amplify any load perturbation at VERTICES by O(1),
        independently of h (#404, measured in #633). Three-dimensional recovery
        currently supports triangular P1/P2 traces only (#637).

        .. warning::
           On CURVED boundaries, P2 vertex values of :math:`\sigma_{nn}` converge
           only slowly (the vertex basis has zero surface mean, so vertex reactions
           carry only the O(h) facet-geometry error); edge-midpoint values are
           superconvergent. Pointwise consumers on curved boundaries should use
           midpoint or integral/fitted quantities (issue #414)."""
        if self._rotated_freeslip_info is None:
            raise RuntimeError(
                "boundary_normal_traction requires a completed rotated-free-slip solve.")
        from underworld3.utilities.rotated_bc import boundary_normal_traction as _bnt
        return _bnt(self, boundary, self._rotated_freeslip_info, mass=mass)

    def dynamic_topography(self, boundary, field, buoyancy_scale=1.0, mass="auto"):
        r"""Write the dynamic topography
        :math:`h = -(\sigma_{nn}-\overline{\sigma_{nn}})/(\Delta\rho\,g)` on a
        rotated-free-slip ``boundary`` onto a scalar MeshVariable ``field``, from the
        constraint reaction of the last solve. This is the hand-off to the free-surface
        machinery — the 3-number topography integrator drives node motion from a surface
        field, so create a scalar ``field`` (P1 recommended, continuous) up front and
        pass it here after each :meth:`solve`; its boundary nodes are filled and the
        interior left untouched.

        ``buoyancy_scale`` is :math:`\Delta\rho\,g` (traction → length).
        ``mass="auto"`` selects lumped recovery where valid and
        midpoint-reconstructed recovery for 3D P2 triangles. Requires a prior
        :meth:`add_rotated_freeslip_bc` on ``boundary`` and a completed :meth:`solve`.

        .. warning::
           On CURVED boundaries (annulus/spherical free surfaces), the P2 VERTEX
           values written into ``field`` converge only slowly; edge-midpoint values
           are superconvergent. Downstream pointwise use of curved-boundary
           topography should rely on midpoint/fitted quantities (issue #414)."""
        if self._rotated_freeslip_info is None:
            raise RuntimeError(
                "dynamic_topography requires a completed rotated-free-slip solve.")
        from underworld3.utilities.rotated_bc import dynamic_topography_field as _dtf
        return _dtf(self, boundary, self._rotated_freeslip_info, field,
                    buoyancy_scale=buoyancy_scale, mass=mass)

    def boundary_normal_traction_integral(self, boundary, fn, remove_mean=True):
        r"""Return the boundary integral of ``sigma_nn * fn`` directly from the
        rotated-free-slip constraint reaction.

        With ``remove_mean=True`` (default), the constant normal-traction gauge
        is removed before projection. Unlike pointwise
        :meth:`boundary_normal_traction`, this weak projection does not recover
        nodal traction values or gather a global boundary mesh. It is therefore
        suitable for harmonic and integral diagnostics on curved P2 boundaries,
        whose recovered vertex values converge slowly (issue #414).
        """
        if self._rotated_freeslip_info is None:
            raise RuntimeError(
                "boundary_normal_traction_integral requires a completed "
                "rotated-free-slip solve.")
        from underworld3.utilities.rotated_bc import boundary_normal_traction_integral as _bnti
        return _bnti(self, boundary, self._rotated_freeslip_info, fn,
                     remove_mean=remove_mean)


class SNES_Scalar(SolverBaseClass):
    r"""
    General scalar equation solver using PETSc SNES.

    Solves the scalar conservation problem for unknown :math:`u`:

    .. math::

        \nabla \cdot \mathbf{F}(u, \nabla u, \dot{u}, \nabla\dot{u})
        - f(u, \nabla u, \dot{u}, \nabla\dot{u}) = 0

    where :math:`f` is a source term, :math:`\mathbf{F}` is a flux term relating
    :math:`u` to its gradients :math:`\nabla u`, and :math:`\dot{u}` is the
    Lagrangian time derivative.

    The unknown :math:`u` is a scalar mesh variable, and :math:`f`, :math:`\mathbf{F}`
    are arbitrary sympy expressions of mesh coordinate variables.

    This class is the base layer for building solvers that translate physical
    conservation laws into this general mathematical form.

    Parameters
    ----------
    mesh : underworld3.discretisation.Mesh
        The computational mesh.
    u_Field : MeshVariable, optional
        Pre-existing scalar field variable. If None, creates a new variable.
    degree : int, default=2
        Polynomial degree for finite element discretization.
    verbose : bool, default=False
        Enable verbose solver output (monitors convergence).
    DuDt : SemiLagrangian or Lagrangian, optional
        Time derivative handler for the unknown (advection-diffusion problems).
    DFDt : SemiLagrangian or Lagrangian, optional
        Time derivative handler for flux (viscoelastic problems).

    Attributes
    ----------
    u : MeshVariable
        The scalar unknown being solved for.
    F0 : UWexpression
        Source/force term :math:`f`.
    F1 : UWexpression
        Flux term :math:`\mathbf{F}`.
    constitutive_model : Constitutive_Model
        Material model defining flux-gradient relationship.
    tolerance : float
        Solver convergence tolerance.

    Examples
    --------
    >>> import underworld3 as uw
    >>> mesh = uw.meshing.StructuredQuadBox(elementRes=(16, 16))
    >>> poisson = uw.systems.Poisson(mesh)
    >>> poisson.constitutive_model = uw.constitutive_models.DiffusionModel
    >>> poisson.constitutive_model.Parameters.diffusivity = 1.0
    >>> poisson.f = 1.0  # Source term
    >>> poisson.add_dirichlet_bc(0.0, "Bottom")
    >>> poisson.solve()

    See Also
    --------
    SNES_Vector : For vector-valued equations.
    SNES_Stokes_SaddlePt : For coupled velocity-pressure (Stokes) problems.
    """

    @timing.routine_timer_decorator
    def __init__(self,
                 mesh     : uw.discretisation.Mesh,
                 u_Field  : uw.discretisation.MeshVariable = None,
                 degree: int = 2,
                 verbose    = False,
                 DuDt          : Union[uw.systems.ddt.SemiLagrangian, uw.systems.ddt.Lagrangian] = None,
                 DFDt          : Union[uw.systems.ddt.SemiLagrangian, uw.systems.ddt.Lagrangian] = None,
                 ):

        super().__init__(mesh)

        ## Keep track

        ## Todo: some validity checking on the size / type of u_Field supplied
        if u_Field is None:
            # A scalar unknown has one component. (MeshVariable already forced
            # this: vtype=SCALAR overrides num_components, so the old
            # num_components=mesh.dim here was ignored, never over-allocated —
            # issue #367.)
            self.Unknowns.u = uw.discretisation.MeshVariable( mesh=mesh, num_components=1,
                                                      varname="Us{}".format(SNES_Scalar._obj_count),
                                                      vtype=uw.VarType.SCALAR, degree=degree, )
        else:
            self.Unknowns.u = u_Field
        self.Unknowns.DuDt = DuDt
        self.Unknowns.DFDt = DFDt

        self.verbose = verbose
        self._tolerance = 1.0e-4

        # Here we can set some defaults for this set of KSP / SNES solvers

        ## FAST as possible for simple problems:
        ## MG,

        # ROBUST and general GAMG, heavy-duty solvers in the suite

        # Participate in the auto FMG/GAMG switch (see the `preconditioner`
        # property). The pc/mg keys below are the GAMG default;
        # _apply_preconditioner_options() upgrades this block to geometric FMG
        # at build time when the mesh carries a refinement hierarchy, and
        # otherwise leaves these defaults in place.
        self._pc_option_prefix = ""

        self.petsc_options["snes_type"] = "newtonls"
        self._push_managed_option("ksp_type", "gmres")
        for key, value in multigrid_options.gamg_bundle().settings.items():
            self._push_managed_option(key, value)

        self.petsc_options["snes_rtol"] = 1.0e-4

        if self.verbose == True:
            self.petsc_options["ksp_monitor"] = None
            self.petsc_options["snes_converged_reason"] = None
            self.petsc_options["snes_monitor_short"] = None
        else:
            self.petsc_options.delValue("ksp_monitor")
            self.petsc_options.delValue("snes_monitor")
            self.petsc_options.delValue("snes_monitor_short")
            self.petsc_options.delValue("snes_converged_reason")

        self.dm = None


        self.essential_bcs = []
        self.natural_bcs = []
        self.bcs = self.essential_bcs
        self.boundary_conditions = False

        self.verbose = verbose

        self._rebuild_after_mesh_update = self._build  # Maybe just reboot the dm

        # Some other setup

        self.mesh._equation_systems_register.append(self)

        self.is_setup = False

        # Optional constant nullspace for pure-Neumann scalar
        # problems (e.g. an equidistribution / mesh-motion
        # potential). Off by default; see ``constant_nullspace``.
        self._constant_nullspace = False
        # Cached constant PETSc.NullSpace — built lazily in
        # _attach_constant_nullspace and invalidated on DM/SNES rebuild.
        self._constant_nullspace_obj = None

    @property
    def constant_nullspace(self):
        """Attach a constant nullspace to the Jacobian before solve.

        For a scalar problem with only natural (Neumann) boundary
        conditions the operator is singular up to an additive
        constant. Set ``True`` to attach a constant
        ``PETSc.NullSpace`` to the Jacobian (and its transpose /
        the preconditioner), which both projects the constant mode
        out of the Krylov solve and makes PETSc remove the
        (consistent) component of the RHS — the scalar analogue of
        the Stokes pressure-nullspace handling. The RHS must be
        compatible (zero mean) for the Neumann problem to be
        solvable.
        """
        return self._constant_nullspace

    @constant_nullspace.setter
    def constant_nullspace(self, value):
        self._constant_nullspace = bool(value)

    def _attach_constant_nullspace(self):
        """Attach a constant nullspace to the (already set-up) SNES
        Jacobian. Scalar analogue of ``_attach_stokes_nullspace``."""
        if not self._constant_nullspace:
            return

        # A constant nullspace is only valid for a pure-Neumann operator.
        # If essential (Dirichlet) BCs pin the field, the constant mode is
        # NOT in the operator's nullspace and projecting it out would
        # corrupt the solution — guard exactly as the Stokes pressure
        # nullspace guards against pressure Dirichlet BCs.
        if len(self.essential_bcs) > 0:
            boundaries = ", ".join(sorted(
                {str(getattr(bc, "boundary", "?")) for bc in self.essential_bcs}))
            raise ValueError(
                "constant_nullspace=True is only valid for pure-Neumann "
                "scalar problems, but essential (Dirichlet) boundary "
                f"conditions are present on: {boundaries}. Remove them or "
                "set constant_nullspace=False."
            )

        self.snes.setUp()

        jacobian = self.snes.getJacobian()
        operator_matrix = jacobian[0]
        preconditioner_matrix = jacobian[1] if len(jacobian) > 1 else None

        # Cache the constant nullspace on the instance and reuse it across
        # solves (it depends only on the comm); invalidated to None when the
        # DM/SNES is rebuilt (see _build).
        nullspace = self._constant_nullspace_obj
        if nullspace is None:
            nullspace = PETSc.NullSpace().create(
                constant=True, comm=self.dm.comm)
            self._constant_nullspace_obj = nullspace

        operator_matrix.setNullSpace(nullspace)
        operator_matrix.setTransposeNullSpace(nullspace)
        # GAMG (the default PC) builds its coarse hierarchy from the
        # near-nullspace; for a pure-Neumann operator the constant
        # mode MUST be supplied here or the PC setup fails
        # (DIVERGED_LINEAR_SOLVE at 0 iterations on re-solves).
        operator_matrix.setNearNullSpace(nullspace)

        if preconditioner_matrix is not None:
            preconditioner_matrix.setNullSpace(nullspace)
            preconditioner_matrix.setTransposeNullSpace(nullspace)
            preconditioner_matrix.setNearNullSpace(nullspace)

        if self.verbose and uw.mpi.rank == 0:
            print(f"SNES_Scalar ({self.name}): attached constant "
                  f"nullspace", flush=True)

    @property
    def petsc_use_constant_nullspace(self):
        """Backwards-compatible alias for :attr:`constant_nullspace`.

        The manifold-PDE work (PR #202) introduced this name on an
        older base; ``development`` independently landed the same
        capability as :attr:`constant_nullspace` (with an internal
        pure-Neumann guard and a cached nullspace object). Both names
        now refer to that single canonical implementation.
        """
        return self.constant_nullspace

    @petsc_use_constant_nullspace.setter
    def petsc_use_constant_nullspace(self, value):
        self.constant_nullspace = value

    @property
    def tolerance(self):
        """
        Solver convergence tolerance for SNES and KSP.

        Setting this value automatically configures related PETSc tolerances:
        - ``snes_rtol``: Set to ``tolerance``
        - ``ksp_rtol``: Set to ``tolerance * 0.1``
        - ``ksp_atol``: Set to ``tolerance * 1e-6``

        Returns
        -------
        float
            Current solver tolerance.

        Examples
        --------
        >>> solver.tolerance = 1e-6  # Tighter convergence
        >>> solver.solve()
        """
        return self._tolerance

    @tolerance.setter
    def tolerance(self, value):
        self._tolerance = value
        self.petsc_options["snes_rtol"] = self._tolerance
        self.petsc_options["ksp_rtol"] = self._tolerance * 1.0e-1
        self.petsc_options["ksp_atol"]  = self._tolerance * 1.0e-6

    @timing.routine_timer_decorator
    def _setup_discretisation(self, verbose=False):

        # Grab the mesh
        mesh = self.mesh

        import xxhash
        import numpy as np

        xxh = xxhash.xxh64()
        xxh.update(np.ascontiguousarray(mesh.X.coords))
        mesh_dm_coord_hash = xxh.intdigest()

        # if we already set up the dm and the coordinates in the mesh dm have not
        # changed then we do not need to do everything here

        if self.dm is not None and self.mesh_dm_coordinate_hash == mesh_dm_coord_hash:
            if verbose and uw.mpi.rank == 0:
                print("SNES_Scalar: Discretisation does not need to be rebuilt", flush=True)
            return

        # Keep a note of the coordinates that we use for this setup
        self.mesh_dm_coordinate_hash = mesh_dm_coord_hash


        degree = self.u.degree
        mesh = self.mesh

        if self.verbose:
            print(f"{uw.mpi.rank}: Building dm for {self.name}")

        if mesh.qdegree < degree:
            print(f"Caution - the mesh quadrature ({mesh.qdegree})is lower")
            print(f"than {degree} which is required by the {self.name} solver")

        self.dm_hierarchy = mesh.clone_dm_hierarchy()
        self.dm = self.dm_hierarchy[-1]

        if self.verbose:
            print(f"{uw.mpi.rank}: Building FE / quadrature for {self.name}", flush=True)

        # create private variables using standard quadrature order from the mesh

        options = PETSc.Options()
        options.setValue("private_{}_petscspace_degree".format(self.petsc_options_prefix), degree) # for private variables
        options.setValue("private_{}_petscdualspace_lagrange_continuity".format(self.petsc_options_prefix), self.u.continuous)
        options.setValue("private_{}_petscdualspace_lagrange_node_endpoints".format(self.petsc_options_prefix), False)

        # Should del these when finished

        self.petsc_fe_u = PETSc.FE().createDefault(mesh.dim, 1, mesh.isSimplex, mesh.qdegree, "private_{}_".format(self.petsc_options_prefix), PETSc.COMM_SELF,)
        self.petsc_fe_u_id = self.dm.getNumFields()
        self.dm.setField( self.petsc_fe_u_id, self.petsc_fe_u )
        self.petsc_fe_u.setName("_scalar_unknown_")

        self.is_setup = False

        if self.verbose:
            print(f"{uw.mpi.rank}: Building DS for {self.name}")

        ## This part is done once on the solver dm ... not required every time we update the functions ...
        ## the values of the natural bcs can be updated

        self.dm.createDS()
        # boundary terms on 3-D faces that are not at orientation 0 in their cell (#1188)
        CHKERRQ(UW_DMPairFaceQuadratureByOrientation((<DM>self.dm).dm))

        # set functions
        cdef PetscInt ind=1
        cdef PetscInt [::1] comps_view  # for numpy memory view
        cdef DM cdm = self.dm
        cdef DS ds =  self.dm.getDS()
        cdef PtrContainer ext = self.compiled_extensions

        # An interior face's boundary terms are assembled in the frame of its first
        # support cell, which in parallel is whichever cell the partition leaves
        # first. With boundary quadrature paired by face orientation
        # (uw_face_orientation.h, #1188) a term written in the coordinates or the
        # fields is the same from either cell; PETSc's own face normal is not, and
        # mesh.Gamma replaces it on an internal surface (#327).
        for index,bc in enumerate(self.natural_bcs):

            components = bc.components
            if uw.mpi.rank == 0 and self.verbose:
                print("Setting bc {} ({})".format(index, bc.type))
                print(" - field:      {}".format(bc.f_id))
                print(" - components: {}".format(bc.components))
                print(" - boundary:   {}".format(bc.boundary))
                print(" - fn:         {} ".format(bc.fn_f))

            boundary = bc.boundary
            value = mesh.boundaries[bc.boundary].value
            ind = value

            self.natural_bcs[index] = self.natural_bcs[index]._replace(boundary_label_val=value)

            # use type 5 bc for `DM_BC_ESSENTIAL_FIELD` enum
            # use type 6 bc for `DM_BC_NATURAL_FIELD` enum

            bc_type = 6
            num_constrained_components = bc.components.shape[0]
            comps_view = bc.components
            bc = _add_boundary(cdm,
                                bc_type,
                                str(boundary+f"{bc.components}").encode('utf8'),
                                "UW_Boundaries".encode('utf8'),   # consolidated boundary label
                                bc.f_id,  # field ID in the DM
                                num_constrained_components,
                                <const PetscInt *> &comps_view[0],
                                <void (*)() noexcept>NULL,
                                NULL,
                                1,
                                <const PetscInt *> &ind)

            self.natural_bcs[index] = self.natural_bcs[index]._replace(PETScID=bc, boundary_label_val=ind)


        for index,bc in enumerate(self.essential_bcs):

            component = bc.components
            if uw.mpi.rank == 0 and self.verbose:
                print("Setting bc {} ({})".format(index, bc.type))
                print(" - field:      {}".format(bc.f_id))
                print(" - component:  {}".format(bc.components))
                print(" - boundary:   {}".format(bc.boundary))
                print(" - fn:         {} ".format(bc.fn))

            boundary = bc.boundary
            value = mesh.boundaries[bc.boundary].value
            ind = value

            # use type 5 bc for `DM_BC_ESSENTIAL_FIELD` enum
            # use type 6 bc for `DM_BC_NATURAL_FIELD` enum

            bc_type = 5
            fn_index = self.ext_dict.ebc[sympy.Matrix([[bc.fn]]).as_immutable()]
            num_constrained_components = bc.components.shape[0]
            comps_view = bc.components
            bc = _add_boundary(cdm,
                                bc_type,
                                str(boundary+f"{bc.components}").encode('utf8'),
                                str(boundary).encode('utf8'),
                                bc.f_id,  # field ID in the DM
                                num_constrained_components,
                                <const PetscInt *> &comps_view[0],
                                <void (*)() noexcept>ext.fns_bcs[fn_index],
                                NULL,
                                1,
                                <const PetscInt *> &ind)

            self.essential_bcs[index] = self.essential_bcs[index]._replace(PETScID=bc, boundary_label_val=value)

        return

    @timing.routine_timer_decorator
    def _setup_pointwise_functions(self, verbose=False, debug=False, debug_name=None):
        import sympy

        # Any property changes will trigger this
        if self.is_setup:
            if verbose and uw.mpi.rank == 0:
                print(f"SNES_Scalar ({self.name}): Pointwise functions do not need to be rebuilt", flush=True)
            return
        else:
            if verbose and uw.mpi.rank == 0:
                print(f"SNES_Scalar ({self.name}): Pointwise functions need to be built", flush=True)



        mesh = self.mesh
        N = mesh.N
        dim = mesh.dim
        cdim = mesh.cdim

        sympy.core.cache.clear_cache()

        # RESIDUAL: don't unwrap here — getext() lowers it onto the graph of
        # named quantities (constant UWexpressions stay constants[] slots).
        f0  = sympy.Array(self.F0.sym).reshape(1).as_immutable()
        # F1 is the flux vector, which lives in the embedded coordinate
        # space (cdim components). For volume meshes dim==cdim so this
        # is unchanged; for manifold meshes (dim=2, cdim=3) the flux
        # is genuinely 3-component.
        F1  = sympy.Array(self.F1.sym).reshape(cdim).as_immutable()

        self._u_f0 = f0
        self._u_F1 = F1

        U = sympy.Array(self.u.sym).reshape(1).as_immutable() # scalar works better in derive_by_array
        L = sympy.Array(self.Unknowns.L).reshape(cdim).as_immutable() # unpack one index here too

        fns_residual = [self._u_f0, self._u_F1]

        # JACOBIAN: unwrap (keep constants) + smooth Min/Max kinks so the
        # derivative sees the field-dependence of any nonlinear coefficient
        # (full Newton) while the residual keeps the exact form. No-op for
        # constant coefficients -> bit-identical. See _jacobian_source.
        f0_jac = self._jacobian_source(f0)
        F1_jac = self._jacobian_source(F1, self._newton_flux(F1))

        # Explicit-index Jacobian construction. `sympy.derive_by_array` is
        # dx-FIRST (the derivative indices lead), so `derive_by_array(F1, L)`
        # yields [dg][df] = dF1[dg]/dL[df] — the TRANSPOSE of the g3 PETSc
        # wants. For a scalar unknown that is invisible whenever the flux
        # tensor is symmetric (every shipped model: scalar kappa, and
        # AnisotropicDiffusionModel's diagonal kappa), and wrong as soon as it
        # is not. Same defect as issue #457 in the Stokes/vector tangents,
        # fixed there by PR #493; this is the solver that conversion missed
        # (#747). Layout contract:
        # docs/developer/subsystems/petsc-jacobian-layout.md
        #
        # derive_by_array carries a second hazard these loops avoid: handed a
        # flux built from a matrix-valued symbol it returns an array whose
        # .shape disagrees with its backing store, which surfaces later as a
        # bare IndexError from sympy internals naming nothing useful.
        #
        # Shapes are unchanged from the previous form, so the JIT sees the same
        # flat sequences: G0 (1,1), G1 (cdim,1), G2 (1,cdim), G3 (cdim,cdim).
        # Only G3's index order moves.
        Uc = U[0]
        G0 = sympy.zeros(1, 1)
        G0[0, 0] = diff_wrt_field(f0_jac[0], Uc)

        # G1[df, 0] = d f0 / d L[df]
        G1 = sympy.zeros(cdim, 1)
        for df in range(cdim):
            G1[df, 0] = diff_wrt_field(f0_jac[0], L[df])

        # G2[0, df] = d F1[df] / d U
        G2 = sympy.zeros(1, cdim)
        for df in range(cdim):
            G2[0, df] = diff_wrt_field(F1_jac[df], Uc)

        # G3[df, dg] = d F1[df] / d L[dg]
        G3 = sympy.zeros(cdim, cdim)
        for df in range(cdim):
            for dg in range(cdim):
                G3[df, dg] = diff_wrt_field(F1_jac[df], L[dg])

        self._G0 = sympy.ImmutableMatrix(G0)
        self._G1 = sympy.ImmutableMatrix(G1)
        self._G2 = sympy.ImmutableMatrix(G2)
        self._G3 = sympy.ImmutableMatrix(G3)
        self._forward_kernels = (self._G0, self._G1, self._G2, self._G3)
        if getattr(self, "_adjoint_kernels", False):
            # The adjoint's operator: the same derivatives, trial and test
            # exchanged. Compiled as its own kernel set and cached.
            _nc = int(self._G0.shape[0])
            self._G0, self._G1, self._G2, self._G3 = _transpose_kernels(
                self._G0, self._G1, self._G2, self._G3, _nc, _nc, self.mesh.cdim)

        ##################

        fns_jacobian = (self._G0, self._G1, self._G2, self._G3)

        ##################


        # Now natural bcs (compiled into boundary integral terms)
        # Need to loop on them all ...

        fns_bd_residual = []
        fns_bd_jacobian = []

        for index, bc in enumerate(self.natural_bcs):

            boundary = bc.boundary
            value = mesh.boundaries[bc.boundary].value

            if bc.fn_f is not None:
                
                bd_F0  = sympy.Array(bc.fn_f)
                bc.fns["u_f0"] = sympy.ImmutableDenseMatrix(bd_F0)

                # The tangent is taken of the unwrapped term, as for the volume flux: a
                # named expression in fn_f (the viscosity in a Nitsche penalty) was a
                # constant to the derivative, and the tangent missed its dependence on
                # the unknowns (#1162). The residual stays exact.
                bd_F0_jac = self._jacobian_source(bd_F0)
                G0 = derive_by_array_wrt_field(bd_F0_jac, U)
                G1 = derive_by_array_wrt_field(bd_F0_jac, L)

                bc.fns["uu_G0"] = sympy.ImmutableMatrix(G0.reshape(1, 1)) 
                bc.fns["uu_G1"] = sympy.ImmutableMatrix(G1.reshape(dim, 1))

                fns_bd_residual += [bc.fns["u_f0"]]
                fns_bd_jacobian += [bc.fns["uu_G0"], bc.fns["uu_G1"]]

            # Similar to SNES_Vector, will leave these out for now, perhaps a different user-interface altogether is required for flux-like bcs


        self._fns_bd_residual = fns_bd_residual
        self._fns_bd_jacobian = fns_bd_jacobian
        
        # generate JIT code.
        # first, we must specify the primary fields.
        # these are fields for which the corresponding sympy functions
        # should be replaced with the primary (instead of auxiliary) petsc
        # field value arrays. in this instance, we want to switch out
        # `self.u` and `self.p` for their primary field
        # petsc equivalents. without specifying this list,
        # the aux field equivalents will be used instead, which
        # will give incorrect results for non-linear problems.
        # note also that the order here is important.

        if self.verbose and uw.mpi.rank==0:
            print(f"Scalar SNES: Jacobians complete, now compile", flush=True)

        prim_field_list = [self.u]
        _getext_result = getext(
            self.mesh,
            JITCallbackSet(
                residual=tuple(fns_residual),
                bcs=tuple(x.fn for x in self.essential_bcs),
                jacobian=tuple(fns_jacobian),
                bd_residual=tuple(fns_bd_residual),
                bd_jacobian=tuple(fns_bd_jacobian),
            ),
            prim_field_list,
            verbose=verbose,
            debug=debug,
            route=self._jit_route_in_use(),
        )
        self.compiled_extensions = _getext_result.ptrobj
        self.ext_dict = _getext_result.fn_dicts
        self.constants_manifest = _getext_result.constants_manifest
        self._current_jit_cache_key = _getext_result.cache_key

        return


    @timing.routine_timer_decorator
    def _setup_solver(self, verbose=False, _rewire_only=False):

        if self.is_setup == True:
            if verbose and uw.mpi.rank == 0:
                print(f"SNES_Scalar ({self.name}): SNES solver does not need to be rebuilt", flush=True)
            return

        # set functions
        cdef PetscInt ind=1
        cdef PetscInt [::1] comps_view  # for numpy memory view
        cdef DM cdm = self.dm
        cdef DS ds =  self.dm.getDS()
        cdef PtrContainer ext = self.compiled_extensions

        i_res = self.ext_dict.res

        PetscDSSetResidual(ds.ds, 0, ext.fns_residual[i_res[self._u_f0]], ext.fns_residual[i_res[self._u_F1]])
        # TODO: check if there's a significant performance overhead in passing in
        # identically `zero` pointwise functions instead of setting to `NULL`

        i_jac = self.ext_dict.jac
        PetscDSSetJacobian(ds.ds, 0, 0,
                ext.fns_jacobian[i_jac[self._G0]],
                ext.fns_jacobian[i_jac[self._G1]],
                ext.fns_jacobian[i_jac[self._G2]],
                ext.fns_jacobian[i_jac[self._G3]],
                )

        ## Now add the boundary residual / jacobian terms

        cdef DMLabel c_label

        for bc in self.natural_bcs:

            boundary = bc.boundary
            boundary_id = bc.PETScID

            value = self.mesh.boundaries[bc.boundary].value
            bc_label = self.dm.getLabel("UW_Boundaries")

            label_val = value

            i_bd_res = self.ext_dict.bd_res
            i_bd_jac = self.ext_dict.bd_jac

            c_label = bc_label

            if bc.fn_f is not None:

                CHKERRQ(UW_PetscDSSetBdResidual(ds.ds, c_label.dmlabel, label_val, boundary_id,
                                0, 0,
                                ext.fns_bd_residual[i_bd_res[bc.fns["u_f0"]]],
                                NULL,
                                ))

                CHKERRQ(UW_PetscDSSetBdJacobian(ds.ds, c_label.dmlabel, label_val, boundary_id,
                                0, 0, 0,
                                ext.fns_bd_jacobian[i_bd_jac[bc.fns["uu_G0"]]],
                                ext.fns_bd_jacobian[i_bd_jac[bc.fns["uu_G1"]]],
                                NULL,
                                NULL,
                                ))

                # no UW_PetscDSSetBdJacobianPreconditioner: the Jacobian and the
                # preconditioner are one matrix here, and a boundary preconditioner
                # registered beside the Jacobian is assembled into it too, so the term
                # entered twice (#1065)

        # Set constants on DS before copying to coarse levels
        self._set_constants_on_ds(ds)

        # Propagate the updated DS to coarse DMs (needed on both full and rewire
        # paths — DS contains the pointwise function pointers we just changed).
        for coarse_dm in self.dm_hierarchy:
            if not _rewire_only:
                self.dm.copyFields(coarse_dm)
            self.dm.copyDS(coarse_dm)

        if not _rewire_only:
            # DM/SNES construction — only needed on full rebuild. On the rewire
            # path the existing DM/SNES stay attached; only the DS function
            # pointers have been updated above.
            for coarse_dm in self.dm_hierarchy:
                coarse_dm.createClosureIndex(None)

            self.dm.setUp()

            self._withdraw_block_size_if_not_node_blocked()

            self.snes = PETSc.SNES().create(PETSc.COMM_WORLD)
            self.snes.setDM(self.dm)
            self.snes.setOptionsPrefix(self.petsc_options_prefix)
            self.snes.setFromOptions()


            CHKERRQ( UW_DMPlexSetSNESLocalFEM(cdm.dm, PETSC_FALSE, NULL) )

        self.is_setup = True
        self._form_facts = None     # forms (re)built: cached symbolic facts are stale
        self.constitutive_model._solver_is_setup = True

    @timing.routine_timer_decorator
    def solve(self,
              zero_init_guess: bool =None,
              _force_setup:    bool =False,
              verbose:         bool=False,
              debug:           bool=False,
              debug_name:      str=None,
              time=None,
              divergence_retries: int=0,
              picard: int = 0, ):
        """
        Solve the system of equations.

        Assembles and solves the discretized PDE system using PETSc's SNES
        (Scalable Nonlinear Equations Solvers) framework. The solution is
        stored in the solver's unknown variable(s).

        Parameters
        ----------
        zero_init_guess : bool, optional
            Cold or warm start. The default (``None``) **auto-detects**: cold when the
            solver holds no converged solution, warm when it does (see
            :attr:`has_solution`). ``True`` forces a fresh start, discarding any
            existing solution; ``False`` insists on warming from the current field
            values. Warm-starting improves convergence for time-stepping and
            continuation; the auto default gets that without a flag, and cannot warm
            off stale data because a remesh or a diverged solve clears
            ``has_solution``.
        _force_setup : bool, default=False
            Force rebuild of the solver even if already set up. Useful after
            changing boundary conditions or constitutive parameters.
        verbose : bool, default=False
            Print solver progress and timing information.
        debug : bool, default=False
            Enable debug output including intermediate residuals.
        debug_name : str, optional
            Name prefix for debug output files.
        time : float or Quantity, optional
            Physical time for this solve, set as PETSc's time (``petsc_t``) on
            the solver's DM. Non-dimensionalised when scaling is active.
            Default: None (petsc_t unchanged).

            Expressions written with ``mesh.t`` do not follow this value.
            ``mesh.t`` carries the model clock
            (``uw.get_default_model().tracker.time``), in source terms and
            in essential (Dirichlet) conditions alike: with ``time=2`` and
            the clock at 0 they evaluate at 0 (#410). Set the clock.
        divergence_retries : int, default=0
            If SNES reports DIVERGED after the solve, re-call it with warm
            start up to this many times. A single retry rescues most VEP
            yield-surface kink divergences. 0 preserves legacy behaviour.
        picard : int, default=0
            Picard (frozen-tangent) steps before Newton under the default
            ``consistent_jacobian=True``. A cold start of a nonlinear flux takes
            ONE automatically; ``picard=N`` asks for N, ``picard=-1`` for none.
            Keyword only in practice: it follows every other argument.

        Returns
        -------
        None
            Solution is stored in ``self.u`` (and ``self.p`` for Stokes).

        Examples
        --------
        >>> # Basic solve
        >>> solver.solve()
        >>> temperature_values = solver.u.array[:, 0, 0]

        >>> # Time-stepping with previous solution as initial guess
        >>> for step in range(n_steps):
        ...     solver.solve(zero_init_guess=False)

        >>> # Check convergence
        >>> print(f"Converged: {solver.snes.getConvergedReason() > 0}")

        Notes
        -----
        This is a **collective operation** - all MPI ranks must call it.
        The solver automatically handles mesh variable synchronization.

        Every solve reads ``petsc_options`` (and ``tolerance``, which writes
        into them) afresh, so a value set between solves applies to the next
        one. A setting made on ``self.snes`` directly through petsc4py, for a
        key the options also hold, is overwritten at the next solve: set it
        through ``petsc_options`` (#1078).

        See Also
        --------
        snes : Access to underlying PETSc SNES object for advanced control.
        """


        import petsc4py


        if _force_setup:
            self.is_setup = False
        elif not self.constitutive_model._solver_is_setup:
            # Constitutive model swapped: pointwise functions change but the
            # DM/fields/BCs are unchanged. In-place rewire is sufficient.
            self._needs_function_rewire = True

        # Tri-state: None auto-detects cold-vs-warm from has_solution. Resolved HERE,
        # after _force_setup has had its say: that invalidation clears has_solution,
        # and resolving earlier would warm-start off the flag it just cleared.
        zero_init_guess = self._resolve_zero_init_guess(zero_init_guess)

        # Layer 1: the Picard warm-up for this solve, decided before _build (a warm-up
        # under the consistent tangent needs the blended Jacobian compiled in).
        self._plan_picard_warmup(picard, zero_init_guess,
                                 own_loop=bool(getattr(self, "_rotated_freeslip_bcs", None)))
        self._build(verbose, debug, debug_name)
        if self._picard_blend and self.consistent_jacobian is True:
            self._set_newton_alpha(1.0)            # Newton unless the warm-up says otherwise

        # Set time on the DM so petsc_t is available in pointwise functions
        cdef DM _time_dm
        if time is not None:
            t_nd = self._nondimensional_time(time)
            _time_dm = self.dm
            UW_DMSetTime(_time_dm.dm, t_nd)

        gvec = self.dm.getGlobalVec()

        if not zero_init_guess:
            self.dm.localToGlobal(self.u.vec, gvec)
        else:
            gvec.array[:] = 0.0

        ## ----

        cdef DM dm = self.dm
        self.mesh.update_lvec()
        cdef Vec cmesh_lvec = self.mesh.lvec

        # cmesh_lvec = vn2.copy()
        # PETSc == 3.16 introduced an explicit interface
        # for setting the aux-vector which we'll use when available.

        ierr = DMSetAuxiliaryVec_UW(dm.dm, NULL, 0, 0, cmesh_lvec.vec); CHKERRQ(ierr)

        # Update constants (e.g. changed material params) before solve
        self._update_constants(record=True)
        # read the options now, not only at the first build: a tolerance or an option
        # set after a solve applies to the next one, as on Stokes (#1078)
        self.snes.setFromOptions()

        # Pure-Neumann scalar problems: attach a constant nullspace
        # to the (now set-up) Jacobian. No-op unless
        # ``constant_nullspace`` was set.
        self._attach_constant_nullspace()

        # Custom multigrid prolongation: inject our P hierarchy before the
        # first PCSetUp (so the Galerkin coarse operators are built from it).
        # Picks up a solver-set (set_custom_mg) OR a mesh-owned (adapt child)
        # hierarchy. No-op unless one is present.
        from underworld3.utilities.custom_mg import auto_inject_custom_mg
        auto_inject_custom_mg(self, field_id=None)

        # solve
        # one matrix for the Jacobian and the preconditioner, or the natural BCs
        # reach only one of them (#1070)
        self._refuse_a_separate_preconditioner_matrix()
        self._snes_solve_with_retries(gvec, divergence_retries, verbose)

        lvec = self.dm.getLocalVec()
        cdef Vec clvec = lvec
        # Copy solution back into user facing variable
        self.dm.globalToLocal(gvec, lvec)
        # add back boundaries.
        ierr = DMPlexSNESComputeBoundaryFEM(dm.dm, <void*>clvec.vec, NULL); CHKERRQ(ierr)
        self.u.vec.array[:] = lvec.array[:]
        self.mesh._stale_lvec = True

        # Sync _gvec so downstream consumers (write, stats) see the result
        target_var = getattr(self.u, "_base_var", self.u)
        target_var._sync_lvec_to_gvec()

        # Invalidate cached data views - PETSc buffer may have changed
        if hasattr(target_var, "_canonical_data"):
            target_var._canonical_data = None

        self.dm.restoreLocalVec(lvec)
        self.dm.restoreGlobalVec(gvec)

        self._warn_on_divergence()

        self._record_convergence_status()

        # last: under -W error they raise on rank 0 only, after every rank has
        # recorded the solve
        self._warn_on_diverged_solve()
        self._warn_on_capped_sub_solves()

        return






### =================================

# TODO(DESIGN): the PETSc interface may be general enough for one class to
# handle both Vector and Scalar — the multi-solver unification question is
# tracked as worklist rows D-23..D-28 (deferred, maintainer session).

class SNES_Vector(SolverBaseClass):
    r"""
    General vector equation solver using PETSc SNES.

    Solves the vector conservation problem for unknown :math:`\mathbf{u}`:

    .. math::

        \nabla \cdot \mathbf{F}(\mathbf{u}, \nabla \mathbf{u}, \dot{\mathbf{u}},
        \nabla\dot{\mathbf{u}}) - \mathbf{f}(\mathbf{u}, \nabla \mathbf{u},
        \dot{\mathbf{u}}, \nabla\dot{\mathbf{u}}) = 0

    where :math:`\mathbf{f}` is a source term, :math:`\mathbf{F}` is a flux term
    relating :math:`\mathbf{u}` to its gradients :math:`\nabla \mathbf{u}`, and
    :math:`\dot{\mathbf{u}}` is the Lagrangian time derivative.

    The unknown :math:`\mathbf{u}` is a vector mesh variable, and :math:`\mathbf{f}`,
    :math:`\mathbf{F}` are arbitrary sympy expressions that may include mesh
    coordinates and other mesh/swarm variables.

    This class is the base layer for building solvers that translate physical
    conservation laws into this general mathematical form.

    Parameters
    ----------
    mesh : underworld3.discretisation.Mesh
        The computational mesh.
    u_Field : MeshVariable, optional
        Pre-existing vector field variable. If None, creates a new variable.
    degree : int, default=2
        Polynomial degree for finite element discretization.
    verbose : bool, default=False
        Enable verbose solver output (monitors convergence).
    DuDt : SemiLagrangian or Lagrangian, optional
        Time derivative handler for the unknown.
    DFDt : SemiLagrangian or Lagrangian, optional
        Time derivative handler for flux.

    Attributes
    ----------
    u : MeshVariable
        The vector unknown being solved for.
    F0 : UWexpression
        Source/force term :math:`\mathbf{f}`.
    F1 : UWexpression
        Flux term :math:`\mathbf{F}`.
    constitutive_model : Constitutive_Model
        Material model defining flux-gradient relationship.
    tolerance : float
        Solver convergence tolerance.

    Examples
    --------
    >>> import underworld3 as uw
    >>> mesh = uw.meshing.StructuredQuadBox(elementRes=(16, 16))
    >>> # Vector projection solver
    >>> proj = uw.systems.Vector_Projection(mesh)
    >>> proj.uw_function = some_vector_expression
    >>> proj.solve()

    See Also
    --------
    SNES_Scalar : For scalar-valued equations.
    SNES_Stokes_SaddlePt : For coupled velocity-pressure (Stokes) problems.
    """

    @timing.routine_timer_decorator
    def __init__(self,
                 mesh     : uw.discretisation.Mesh,
                 u_Field  : uw.discretisation.MeshVariable = None,
                 degree     = 2,
                 verbose    = False,
                 DuDt          : Union[uw.systems.ddt.SemiLagrangian, uw.systems.ddt.Lagrangian] = None,
                 DFDt          : Union[uw.systems.ddt.SemiLagrangian, uw.systems.ddt.Lagrangian] = None,
                 ):


        super().__init__(mesh)

        self.Unknowns.u = u_Field
        self.Unknowns.DuDt = DuDt
        self.Unknowns.DFDt = DFDt

        ## Keep track

        self.verbose = verbose
        self._tolerance = 1.0e-4

        ## Todo: this is obviously not particularly robust

        # options = PETSc.Options()
        # options["dm_adaptor"]= "pragmatic"

        # Participate in the auto FMG/GAMG switch (see the `preconditioner`
        # property). The pc/mg keys below are the GAMG default;
        # _apply_preconditioner_options() upgrades this block to geometric FMG
        # at build time when the mesh carries a refinement hierarchy, and
        # otherwise leaves these defaults in place.
        self._pc_option_prefix = ""

        # Here we can set some defaults for this set of KSP / SNES solvers
        self.petsc_options["snes_type"] = "newtonls"
        self.petsc_options["ksp_rtol"] = 1.0e-3
        self._push_managed_option("ksp_type", "gmres")
        # A vector unknown: one component per EMBEDDING dimension (cdim) at each
        # node, which GAMG has to be told. On a volume mesh cdim == dim; on a
        # manifold (dim < cdim) the vector lives in the embedding space. See
        # multigrid_options._gamg_settings.
        self._pc_block_size = self.mesh.cdim
        for key, value in multigrid_options.gamg_bundle(
                block_size=self._pc_block_size).settings.items():
            self._push_managed_option(key, value)
        self.petsc_options["snes_rtol"] = 1.0e-3

        if self.verbose == True:
            self.petsc_options["ksp_monitor"] = None
            self.petsc_options["snes_converged_reason"] = None
            self.petsc_options["snes_monitor_short"] = None
        else:
            self.petsc_options.delValue("ksp_monitor")
            self.petsc_options.delValue("snes_monitor")
            self.petsc_options.delValue("snes_monitor_short")
            self.petsc_options.delValue("snes_converged_reason")


        ## Todo: some validity checking on the size / type of u_Field supplied
        # (the supplied u_Field, if any, was assigned to self.Unknowns.u above;
        # here we only auto-create the default unknown when none was supplied)
        if u_Field is None:
            self.Unknowns.u = uw.discretisation.MeshVariable( mesh=mesh,
                        num_components=mesh.cdim, varname="Uv{}".format(SNES_Vector._obj_count),
                        vtype=uw.VarType.VECTOR, degree=degree )


        self.dm = None

        ## sympy.Matrix

        self._U = self.Unknowns.u.sym

        ## sympy.Matrix - gradient tensor

        self.essential_bcs = []
        self.natural_bcs = []
        self.bcs = self.essential_bcs
        self.boundary_conditions = False

        self.is_setup = False
        self.verbose = verbose

        # Build the DM / FE structures (should be done on remeshing)
        self._rebuild_after_mesh_update = self._build

        # Some other setup

        self.mesh._equation_systems_register.append(self)

    @property
    def tolerance(self):
        """
        Solver convergence tolerance for SNES and KSP.

        Setting this value automatically configures related PETSc tolerances:
        - ``snes_rtol``: Set to ``tolerance``
        - ``ksp_rtol``: Set to ``tolerance * 0.1``
        - ``ksp_atol``: Set to ``tolerance * 1e-6``

        Returns
        -------
        float
            Current solver tolerance.
        """
        return self._tolerance

    @tolerance.setter
    def tolerance(self, value):
        self._tolerance = value
        self.petsc_options["snes_rtol"] = self._tolerance
        self.petsc_options["ksp_rtol"] = self._tolerance * 1.0e-1
        self.petsc_options["ksp_atol"]  = self._tolerance * 1.0e-6


    def add_nitsche_bc(self, conds=None, boundary=None, direction=None,
                       normal=None, gamma=12.5, theta=1, mask=None,
                       local_h=True, g=None):
        r"""Add Nitsche weak enforcement of a velocity constraint along a direction.

        For vector solvers (no pressure field), this constrains
        :math:`\mathbf{u} \cdot \mathbf{d} = \mathrm{conds}` on the boundary
        using Nitsche's method with penalty, consistency, and symmetry terms.

        Parameters
        ----------
        conds : sympy expression or float, optional
            Prescribed velocity along the constraint direction. Default zero
            (free-slip when the direction is the surface normal).
        boundary : str
            Boundary label.
        direction : sympy.Matrix or list, optional
            Constraint direction. Default ``None`` uses surface normal.
        normal : sympy.Matrix or list, optional
            Boundary unit normal used in the Nitsche consistency and symmetry
            terms — the same geometric-normal override as on the Stokes
            variant. Default ``None`` uses the per-boundary,
            deformation-tracking ``mesh.boundary_normal(boundary)``.
        gamma : float, default=12.5
            Dimensionless stabilisation parameter. The penalty is
            ``gamma*mu/h``, so this is calibrated against the definition of
            ``h``. It was 10.0 while ``h`` came from a kd-tree of neighbouring
            centroids; ``mesh.cell_size()`` is now PETSc's ``volume**(1/dim)``
            (#694), and 12.5 is calibrated against THAT definition on the Zhong
            spherical shell — the benchmark whose 0.2% response drifted to
            2.4-5.7% when ``h`` was last redefined without recalibrating
            (#734).

            The shift in ``h`` is not one number: it changes sign with the
            dimension. Measured as new/old per cell,

              2-D simplex box (unstructured)   +12.2%
              2-D simplex box (regular)         +6.1%   (closed form: 6.07%)
              2-D annulus                      +10.0%
              3-D simplex box                  -29.8%
              3-D spherical shell              -33.3%

            so ``h`` grows by about a tenth on 2-D triangles and SHRINKS by
            about a third on tetrahedra. Since the penalty is ``gamma*mu/h``, no
            single gamma can reproduce the old enforcement in both. 12.5 is the
            3-D number; **a 2-D sweep against an independent benchmark has not
            been done**, and if one is wanted it belongs with #734 rather than
            in this docstring.
        theta : {-1, 0, 1}, default=1
            Symmetry parameter (1=symmetric, -1=skew-symmetric).
        mask : sympy expression, optional
            Accepted for signature parity with the Stokes variant, but
            one-sided masking is **not implemented** on vector solvers:
            passing a mask raises ``NotImplementedError``.
        local_h : bool, default=True
            Scale the penalty by a local per-cell mesh size
            (:meth:`Mesh.cell_size`) rather than the global minimum
            (:meth:`Mesh.get_min_radius`). See
            ``SNES_Stokes_SaddlePt.add_nitsche_bc`` for details.
        g : sympy expression or float, optional
            Deprecated keyword alias for ``conds`` (one DeprecationWarning).

        Warnings
        --------
        Exterior boundaries only. See ``SNES_Stokes_SaddlePt.add_nitsche_bc``
        for details on why internal boundaries are not supported.

        Notes
        -----
        The legacy boundary-first call ``add_nitsche_bc(boundary, g=...)`` is
        detected conservatively (first positional argument a string while the
        second is not — a BC datum is never a string) and shimmed with one
        DeprecationWarning; see :meth:`_value_first_bc_args`.

        See Also
        --------
        SNES_Stokes_SaddlePt.add_nitsche_bc : Stokes version with pressure coupling.
        """
        import sympy
        from collections import namedtuple

        conds, boundary = self._value_first_bc_args(
            "add_nitsche_bc", conds, boundary, alias=g)
        g = conds
        self._check_a_scalar_wall_datum(g, boundary, "add_nitsche_bc")

        if mask is not None:
            raise NotImplementedError(
                "mask= (one-sided internal-boundary application) is not "
                "implemented on SNES_Vector.add_nitsche_bc; it is supported "
                "on SNES_Stokes_SaddlePt.add_nitsche_bc only")

        self.is_setup = False

        mesh = self.mesh
        # For SNES_Vector, the unknown is a vector field with as many
        # components as the embedding space (cdim). On volume meshes
        # cdim == dim. On manifold meshes (dim < cdim) the vector lives
        # in the embedding space with an implicit tangency constraint.
        cdim = mesh.cdim

        # Surface normal components — use this boundary's own deformation-
        # tracking facet normal (see Mesh.boundary_normal) unless the caller
        # overrides the geometric-normal source; the legacy global
        # mesh.Gamma_P1 stays radial on a deformed surface.
        if normal is not None:
            if isinstance(normal, sympy.MatrixBase):
                n = [normal[i] for i in range(cdim)]
            else:
                n = list(normal)
        else:
            bnorm = mesh.boundary_normal(boundary)
            n = [bnorm[i] for i in range(cdim)]

        # Constraint direction: defaults to surface normal
        if direction is not None:
            if isinstance(direction, sympy.MatrixBase):
                d = [direction[i] for i in range(cdim)]
            else:
                d = list(direction)
        else:
            d = n

        # Velocity symbols
        u = self.u.sym

        # Constraint residual: c = u.d - g
        u_dot_d = sum(u[i] * d[i] for i in range(cdim))
        if g is None:
            g = sympy.Integer(0)
        constraint = u_dot_d - g

        # Mesh size for the penalty term (gamma*mu/h). Default: a LOCAL,
        # per-cell size (mesh.cell_size()) that tracks deformation/adaptation
        # so the stabilisation is scaled correctly on a non-uniform mesh. Set
        # local_h=False for the legacy single global-minimum scalar.
        if local_h:
            h_sym = mesh.cell_size()
        else:
            h_sym = uw.function.expression(
                r"h_{\mathrm{Nitsche}}",
                mesh.get_min_radius(),
                "Nitsche mesh size parameter (global)",
            ).sym

        def _nitsche_terms():
            # Penalty scale from the constitutive model: use K (the stiffness /
            # preconditioner scale) rather than .viscosity — for the transverse-
            # isotropic models .viscosity reports the yield-limited WEAK-PLANE
            # eta_1 (issue #463), which would under-scale the penalty; K is the
            # bulk eta_0 there and identical to .viscosity for isotropic models.
            # Both are read when the terms are built, which the solver repeats
            # when it builds its pointwise functions (_refresh_nitsche_terms):
            # the boundary then reads the model the volume reads, e.g. a
            # viscoelastic one made elastic by the step a solve sets (#1391).
            mu = self.constitutive_model.K
            flux = self._constitutive_model.flux

            # Traction projected onto constraint direction: (σ·n)·d
            t_d = sum(
                flux[i, j] * n[j] * d[i]
                for i in range(cdim) for j in range(cdim)
            )

            # f0_bd: velocity boundary residual (value term)
            f0_components = []
            for c in range(cdim):
                f0_c = (gamma * mu / h_sym) * constraint * d[c]    # penalty
                f0_c -= t_d * d[c]                                   # consistency
                f0_components.append(f0_c)

            fn_f = sympy.Matrix(f0_components).as_immutable()

            # f1_bd: symmetry term
            fn_F = None
            if theta != 0:
                f1_components = sympy.zeros(cdim, cdim)
                for c in range(cdim):
                    for dd in range(cdim):
                        f1_components[c, dd] = -theta * mu * (
                            n[dd] * constraint * d[c] + d[c] * constraint * n[dd]
                        )
                fn_F = sympy.Matrix(f1_components).as_immutable()

            # No pressure field in vector solver
            return fn_f, fn_F, None

        fn_f, fn_F, _ = _nitsche_terms()

        # No pressure field in vector solver
        BC = namedtuple('NaturalBC', [
            'f_id', 'components', 'fn_f', 'fn_F', 'fn_p',
            'boundary', 'boundary_label_val', 'type', 'PETScID', 'fns',
        ])

        import numpy as np
        components = np.arange(cdim, dtype=PETSc.IntType)

        self.natural_bcs.append(BC(
            0, components, fn_f, fn_F, None,
            boundary, -1, "nitsche", -1, {"nitsche_terms": _nitsche_terms},
        ))


    @timing.routine_timer_decorator
    def _setup_discretisation(self, verbose=False):
        """
        Most of what is in the init phase that is not called by _setup_terms()
        """

        # Grab the mesh
        mesh = self.mesh

        import xxhash
        import numpy as np

        xxh = xxhash.xxh64()
        xxh.update(np.ascontiguousarray(mesh.X.coords))
        mesh_dm_coord_hash = xxh.intdigest()

        # if we already set up the dm and the coordinates in the mesh dm have not
        # changed then we do not need to do everything here


        if self.dm is not None and self.mesh_dm_coordinate_hash == mesh_dm_coord_hash:
            if verbose and uw.mpi.rank == 0:
                print(f"SNES_Vector ({self.name}): Discretisation does not need to be rebuilt", flush=True)
            return

        # Keep a note of the coordinates that we use for this setup
        self.mesh_dm_coordinate_hash = mesh_dm_coord_hash

        cdef PtrContainer ext = self.compiled_extensions

        mesh = self.mesh
        u_degree = self.u.degree

        if mesh.qdegree < u_degree:
            print(f"Caution - the mesh quadrature ({mesh.qdegree})is lower")
            print(f"than {u_degree} which is required by the {self.name} solver")

        self.dm_hierarchy = mesh.clone_dm_hierarchy()
        self.dm = self.dm_hierarchy[-1]

        options = PETSc.Options()
        options.setValue("private_{}_u_petscspace_degree".format(self.petsc_options_prefix), u_degree) # for private variables
        options.setValue("private_{}_u_petscdualspace_lagrange_continuity".format(self.petsc_options_prefix), self.u.continuous)
        options.setValue("private_{}_u_petscdualspace_lagrange_node_endpoints".format(self.petsc_options_prefix), False)

        # The FE carries cdim components: the unknown MeshVariable is sized by the
        # embedding dimension, and the residual / Jacobian blocks below are too.
        # (A dim-component FE against a cdim-component variable was the manifold
        # vector-FE gap: a Vec-size mismatch on SphericalManifold.)
        self.petsc_fe_u = PETSc.FE().createDefault(mesh.dim, mesh.cdim, mesh.isSimplex, mesh.qdegree, "private_{}_u_".format(self.petsc_options_prefix), PETSc.COMM_SELF)
        self.petsc_fe_u_id = self.dm.getNumFields()
        self.dm.setField( self.petsc_fe_u_id, self.petsc_fe_u )
        self.petsc_fe_u.setName("_vector_unknown_")

        self.dm.createDS()
        # boundary terms on 3-D faces that are not at orientation 0 in their cell (#1188)
        CHKERRQ(UW_DMPairFaceQuadratureByOrientation((<DM>self.dm).dm))


        ## This part is done once on the solver dm ... not required every time we update the functions ...
        ## the values of the natural bcs can be updated

        cdef PetscInt ind=1
        cdef PetscInt [::1] comps_view  # for numpy memory view
        cdef DM cdm = self.dm

        for index,bc in enumerate(self.natural_bcs):

            component = bc.components
            if uw.mpi.rank == 0 and self.verbose:
                print("Setting bc {} ({})".format(index, bc.type))
                print(" - field:      {}".format(bc.f_id))
                print(" - component:  {}".format(bc.components))
                print(" - boundary:   {}".format(bc.boundary))
                print(" - fn:         {} ".format(bc.fn_f))

            boundary = bc.boundary
            value = mesh.boundaries[bc.boundary].value
            ind = value

            self.natural_bcs[index] = self.natural_bcs[index]._replace(boundary_label_val=value)

            # use type 5 bc for `DM_BC_ESSENTIAL_FIELD` enum
            # use type 6 bc for `DM_BC_NATURAL_FIELD` enum

            bc_type = 6
            num_constrained_components = bc.components.shape[0]
            comps_view = bc.components
            bc = _add_boundary(cdm,
                                bc_type,
                                str(boundary+f"{bc.components}").encode('utf8'),
                                "UW_Boundaries".encode('utf8'),   # was: str(boundary)
                                bc.f_id,  # field ID in the DM
                                num_constrained_components,
                                <const PetscInt *> &comps_view[0],
                                <void (*)() noexcept>NULL,
                                NULL,
                                1,
                                <const PetscInt *> &ind)

            self.natural_bcs[index] = self.natural_bcs[index]._replace(PETScID=bc, boundary_label_val=ind)


        for index,bc in enumerate(self.essential_bcs):
            if uw.mpi.rank == 0 and self.verbose:
                print("Setting bc {} ({})".format(index, bc.type))
                print(" - field:      {}".format(bc.f_id))
                print(" - component:  {}".format(bc.components))
                print(" - boundary:   {}".format(bc.boundary))
                print(" - fn:         {} ".format(bc.fn))

            boundary = bc.boundary
            value = mesh.boundaries[bc.boundary].value
            ind = value

            # use type 5 bc for `DM_BC_ESSENTIAL_FIELD` enum
            # use type 6 bc for `DM_BC_NATURAL_FIELD` enum

            bc_type = 5
            fn_index = self.ext_dict.ebc[sympy.Matrix([[bc.fn]]).as_immutable()]
            num_constrained_components = bc.components.shape[0]
            comps_view = bc.components
            bc = _add_boundary(cdm,
                                bc_type,
                                str(boundary+f"{bc.components}").encode('utf8'),
                                "UW_Boundaries".encode('utf8'),   # was: str(boundary)
                                bc.f_id,  # field ID in the DM
                                num_constrained_components,
                                <const PetscInt *> &comps_view[0],
                                <void (*)() noexcept>ext.fns_bcs[fn_index],
                                NULL,
                                1,
                                <const PetscInt *> &ind)

            self.essential_bcs[index] = self.essential_bcs[index]._replace(PETScID=bc, boundary_label_val=value)

        # The coarse levels take the fields first: the decomposition below builds
        # a sub-DM, which recurses into the coarse DMs (measured: PETSc error 62,
        # "number of requested fields 1 greater than number of DM fields 0", on
        # any mesh with refinement levels).
        for coarse_dm in self.dm_hierarchy:
            self.dm.copyFields(coarse_dm)
            self.dm.copyDS(coarse_dm)

        # The single field, registered AFTER the boundaries are on the DM (the
        # decomposition finalises the DM, and DMAddBoundary refuses afterwards),
        # under the name the rotated solve and the copy-back address it by —
        # the saddle solver names its fields the same way. The index set is the
        # whole vector; the sub-DM carries its local/global scatter.
        names, isets, dms = self.dm.createFieldDecomposition()
        self.fields = {"velocity": self.u}
        self._subdict = {"velocity": (isets[0], dms[0])}

        self.is_setup = False

        return

    # The properties that are used in the problem description
    # F0 is a vector function (can include u, grad_u)
    # F1_i is a vector valued function (can include u, grad_u)

    # We don't add any validation here ... we should check that these
    # can be ingested by the _setup_terms() function


    @timing.routine_timer_decorator
    def _setup_pointwise_functions(self, verbose=False, debug=False, debug_name=None):
        import sympy

        # Any property changes will trigger this
        if self.is_setup:
            if verbose and uw.mpi.rank == 0:
                print(f"SNES_Vector ({self.name}): Pointwise functions do not need to be rebuilt", flush=True)
            return
        else:
            if verbose and uw.mpi.rank == 0:
                print(f"SNES_Vector ({self.name}): Pointwise functions need to be built", flush=True)

        N = self.mesh.N
        # For SNES_Vector, the vector has cdim components in the embedding
        # space — see the boundary-condition setup above. On volume meshes
        # cdim == mesh.dim.
        cdim = self.mesh.cdim

        sympy.core.cache.clear_cache()

        # Nitsche terms read the model as it is now (#1391).
        self._refresh_nitsche_terms()

        ## The jacobians are determined from the above (assuming we
        ## do not concern ourselves with the zeros)
        # Residual piece shapes: f0 is (cdim,) per-component, F1 is (cdim, cdim).
        # RESIDUAL: don't unwrap here — getext() lowers it onto the graph of
        # named quantities (constant UWexpressions stay constants[] slots). The
        # Jacobian sources (f0_jac_list / F1_user_jac) are derived below.
        F0_user = sympy.Matrix(self.F0.sym)
        F1_user = sympy.Matrix(self.F1.sym)

        # Normalise F0 into a list of scalar per-component entries so the
        # explicit-index Jacobian construction below can sympy.diff each one.
        if F0_user.shape == (cdim, 1):
            f0_list = [F0_user[c, 0] for c in range(cdim)]
        elif F0_user.shape == (1, cdim):
            f0_list = [F0_user[0, c] for c in range(cdim)]
        elif F0_user.shape == (cdim,):
            f0_list = [F0_user[c] for c in range(cdim)]
        else:
            raise ValueError(
                f"SNES_Vector F0 shape {F0_user.shape} is not compatible with cdim={cdim}."
            )
        if F1_user.shape != (cdim, cdim):
            raise ValueError(
                f"SNES_Vector F1 shape {F1_user.shape} does not match (cdim, cdim)=({cdim}, {cdim})."
            )

        # Residual arrays kept as matrices for the JIT codegen path.
        # f0 stored as (cdim, 1) column; F1 stored as (cdim, cdim).
        self._u_f0 = sympy.ImmutableDenseMatrix([[e] for e in f0_list])
        self._u_F1 = sympy.ImmutableDenseMatrix(F1_user)
        fns_residual = [self._u_f0, self._u_F1]

        # Unknowns in the form we need for the explicit Jacobian loops.
        #   U_list[c] = u-component c            (u.sym is a (1, cdim) row for VECTOR vtype)
        #   L[c, d]   = ∂u_c / ∂x_d              (shape (cdim, cdim))
        U_list = [self.u.sym[0, c] for c in range(cdim)]
        L = self.Unknowns.L

        # JACOBIAN sources: unwrap (keep constants) + smooth Min/Max kinks so
        # each sympy.diff below sees the field-dependence of any nonlinear
        # coefficient (full Newton) while the residual above stays exact. No-op
        # for constant coefficients -> bit-identical. See _jacobian_source.
        f0_jac_list = [self._jacobian_source(e) for e in f0_list]
        F1_jac = self._jacobian_source(F1_user, self._newton_flux(F1_user))

        # Explicit-index Jacobian construction — writes each entry directly
        # into PETSc's flat [fc, gc, df, dg] layout via row-major 2D matrices.
        # See docs/developer/subsystems/petsc-jacobian-layout.md for the
        # convention and why the older derive_by_array + permutedims form
        # was incorrect for non-symmetric F1. Nc == cdim for SNES_Vector.
        Nc = cdim

        # G0[fc*Nc + gc, 0]              = ∂f0[fc] / ∂U[gc]
        G0 = sympy.zeros(Nc, Nc)
        for fc in range(Nc):
            for gc in range(Nc):
                G0[fc, gc] = diff_wrt_field(f0_jac_list[fc], U_list[gc])

        # G1[fc*Nc + gc, df]             = ∂f0[fc] / ∂L[gc, df]
        G1 = sympy.zeros(Nc * Nc, cdim)
        for fc in range(Nc):
            for gc in range(Nc):
                for df in range(cdim):
                    G1[fc * Nc + gc, df] = diff_wrt_field(f0_jac_list[fc], L[gc, df])

        # G2[fc*Nc + gc, df]             = ∂F1[fc, df] / ∂U[gc]
        G2 = sympy.zeros(Nc * Nc, cdim)
        for fc in range(Nc):
            for gc in range(Nc):
                for df in range(cdim):
                    G2[fc * Nc + gc, df] = diff_wrt_field(F1_jac[fc, df], U_list[gc])

        # G3[fc*Nc + gc, df*cdim + dg]    = ∂F1[fc, df] / ∂L[gc, dg]
        G3 = sympy.zeros(Nc * Nc, cdim * cdim)
        for fc in range(Nc):
            for gc in range(Nc):
                for df in range(cdim):
                    for dg in range(cdim):
                        G3[fc * Nc + gc, df * cdim + dg] = diff_wrt_field(F1_jac[fc, df], L[gc, dg])

        self._G0 = sympy.ImmutableMatrix(G0)
        self._G1 = sympy.ImmutableMatrix(G1)
        self._G2 = sympy.ImmutableMatrix(G2)
        self._G3 = sympy.ImmutableMatrix(G3)
        self._forward_kernels = (self._G0, self._G1, self._G2, self._G3)
        if getattr(self, "_adjoint_kernels", False):
            # The adjoint's operator: the same derivatives, trial and test
            # exchanged. Compiled as its own kernel set and cached.
            _nc = int(self._G0.shape[0])
            self._G0, self._G1, self._G2, self._G3 = _transpose_kernels(
                self._G0, self._G1, self._G2, self._G3, _nc, _nc, self.mesh.cdim)

        ##################

        fns_jacobian = (self._G0, self._G1, self._G2, self._G3)

        # Now natural bcs (compiled into boundary integral terms).
        # Natural BC Jacobians follow the same PETSc layout as the main
        # residual Jacobians — build them with the same explicit-index pattern.

        fns_bd_residual = []
        fns_bd_jacobian = []

        for index, bc in enumerate(self.natural_bcs):

            if bc.fn_f is not None:

                bd_F0_mat = sympy.Matrix(bc.fn_f)
                if bd_F0_mat.shape == (cdim, 1):
                    bd_f0_list = [bd_F0_mat[c, 0] for c in range(cdim)]
                elif bd_F0_mat.shape == (1, cdim):
                    bd_f0_list = [bd_F0_mat[0, c] for c in range(cdim)]
                elif bd_F0_mat.shape == (cdim,):
                    bd_f0_list = [bd_F0_mat[c] for c in range(cdim)]
                else:
                    raise ValueError(
                        f"Natural BC fn_f shape {bd_F0_mat.shape} is not compatible with cdim={cdim}."
                    )

                bd_f0 = sympy.ImmutableDenseMatrix([[e] for e in bd_f0_list])
                bc.fns["u_f0"] = bd_f0

                # BC G0[fc*Nc + gc]           = ∂bd_f0[fc]/∂U[gc]
                # BC G1[fc*Nc + gc, df]       = ∂bd_f0[fc]/∂L[gc, df]
                bd_G0 = sympy.zeros(Nc, Nc)
                bd_G1 = sympy.zeros(Nc * Nc, cdim)
                # The tangent is taken of the unwrapped term, as for the volume flux: a
                # named expression in fn_f (the viscosity in a Nitsche penalty) was a
                # constant to the derivative, and the tangent missed its dependence on
                # the unknowns (#1162). The residual stays exact.
                bd_f0_jac = list(self._jacobian_source(sympy.Array(bd_f0_list)))
                for fc in range(Nc):
                    for gc in range(Nc):
                        bd_G0[fc, gc] = diff_wrt_field(bd_f0_jac[fc], U_list[gc])
                        for df in range(cdim):
                            bd_G1[fc * Nc + gc, df] = diff_wrt_field(bd_f0_jac[fc], L[gc, df])

                bc.fns["uu_G0"] = sympy.ImmutableMatrix(bd_G0)
                bc.fns["uu_G1"] = sympy.ImmutableMatrix(bd_G1)

                fns_bd_residual += [bc.fns["u_f0"]]
                fns_bd_jacobian += [bc.fns["uu_G0"], bc.fns["uu_G1"]]

                # Gradient boundary residual (f1_bd) and its Jacobians (g2, g3)
                # Used by Nitsche-type BCs; None for standard natural BCs.
                if hasattr(bc, 'fn_F') and bc.fn_F is not None:
                    bd_F1 = sympy.Matrix(bc.fn_F)
                    if bd_F1.shape != (cdim, cdim):
                        raise ValueError(
                            f"Natural BC fn_F shape {bd_F1.shape} is not (cdim, cdim)=({cdim}, {cdim})."
                        )
                    bc.fns["u_F1"] = sympy.ImmutableDenseMatrix(bd_F1)
                    fns_bd_residual += [bc.fns["u_F1"]]

                    # Nitsche gradient-traction Jacobian source (unwrap + smooth
                    # kinks); residual u_F1 above stays exact. See _jacobian_source.
                    bd_F1_jac = self._jacobian_source(bd_F1)

                    # BC G2[fc*Nc + gc, df]          = ∂bd_F1[fc, df]/∂U[gc]
                    # BC G3[fc*Nc + gc, df*cdim + dg] = ∂bd_F1[fc, df]/∂L[gc, dg]
                    bd_G2 = sympy.zeros(Nc * Nc, cdim)
                    bd_G3 = sympy.zeros(Nc * Nc, cdim * cdim)
                    for fc in range(Nc):
                        for gc in range(Nc):
                            for df in range(cdim):
                                bd_G2[fc * Nc + gc, df] = diff_wrt_field(bd_F1_jac[fc, df], U_list[gc])
                                for dg in range(cdim):
                                    bd_G3[fc * Nc + gc, df * cdim + dg] = diff_wrt_field(bd_F1_jac[fc, df], L[gc, dg])

                    bc.fns["uu_G2"] = sympy.ImmutableMatrix(bd_G2)
                    bc.fns["uu_G3"] = sympy.ImmutableMatrix(bd_G3)
                    fns_bd_jacobian += [bc.fns["uu_G2"], bc.fns["uu_G3"]]

        self._fns_bd_residual = fns_bd_residual
        self._fns_bd_jacobian = fns_bd_jacobian


        ##################

        # generate JIT code.
        # first, we must specify the primary fields.
        # these are fields for which the corresponding sympy functions
        # should be replaced with the primary (instead of auxiliary) petsc
        # field value arrays. in this instance, we want to switch out
        # `self.u` and `self.p` for their primary field
        # petsc equivalents. without specifying this list,
        # the aux field equivalents will be used instead, which
        # will give incorrect results for non-linear problems.
        # note also that the order here is important.

        prim_field_list = [self.u,]
        _getext_result = getext(
            self.mesh,
            JITCallbackSet(
                residual=tuple(fns_residual),
                bcs=tuple(x.fn for x in self.essential_bcs),
                jacobian=tuple(fns_jacobian),
                bd_residual=tuple(fns_bd_residual),
                bd_jacobian=tuple(fns_bd_jacobian),
            ),
            prim_field_list,
            verbose=verbose,
            debug=debug,
            route=self._jit_route_in_use(),
        )
        self.compiled_extensions = _getext_result.ptrobj
        self.ext_dict = _getext_result.fn_dicts
        self.constants_manifest = _getext_result.constants_manifest
        self._current_jit_cache_key = _getext_result.cache_key

        cdef PtrContainer ext = self.compiled_extensions

        return


    @timing.routine_timer_decorator
    def _setup_solver(self, verbose=False, _rewire_only=False):


        if self.is_setup == True:
            if verbose and uw.mpi.rank == 0:
                print(f"SNES_Vector ({self.name}): SNES solver does not need to be rebuilt", flush=True)
            return

        # set functions
        cdef PetscInt ind=1
        cdef PetscInt [::1] comps_view  # for numpy memory view
        cdef DM cdm = self.dm
        cdef DS ds =  self.dm.getDS()
        cdef PtrContainer ext = self.compiled_extensions


        i_res = self.ext_dict.res

        PetscDSSetResidual(ds.ds, 0, ext.fns_residual[i_res[self._u_f0]], ext.fns_residual[i_res[self._u_F1]])
        # TODO: check if there's a significant performance overhead in passing in
        # identically `zero` pointwise functions instead of setting to `NULL`

        i_jac = self.ext_dict.jac
        PetscDSSetJacobian(ds.ds, 0, 0,
                ext.fns_jacobian[i_jac[self._G0]],
                ext.fns_jacobian[i_jac[self._G1]],
                ext.fns_jacobian[i_jac[self._G2]],
                ext.fns_jacobian[i_jac[self._G3]],
                )

        ## SNES VECTOR ADD Boundary terms

        cdef DMLabel c_label

        for bc in self.natural_bcs:

            boundary = bc.boundary
            boundary_id = bc.PETScID

            value = self.mesh.boundaries[bc.boundary].value
            bc_label = self.dm.getLabel("UW_Boundaries")

            label_val = value

            i_bd_res = self.ext_dict.bd_res
            i_bd_jac = self.ext_dict.bd_jac

            c_label = bc_label

            if bc.fn_f is not None:
                _has_f1 = "u_F1" in bc.fns

                if _has_f1:
                    CHKERRQ(UW_PetscDSSetBdResidual(ds.ds, c_label.dmlabel, label_val, boundary_id,
                                    0, 0,
                                    ext.fns_bd_residual[i_bd_res[bc.fns["u_f0"]]],
                                    ext.fns_bd_residual[i_bd_res[bc.fns["u_F1"]]],
                                    ))
                else:
                    CHKERRQ(UW_PetscDSSetBdResidual(ds.ds, c_label.dmlabel, label_val, boundary_id,
                                    0, 0,
                                    ext.fns_bd_residual[i_bd_res[bc.fns["u_f0"]]],
                                    NULL,
                                    ))

                if _has_f1:
                    CHKERRQ(UW_PetscDSSetBdJacobian(ds.ds, c_label.dmlabel, label_val, boundary_id,
                                    0, 0, 0,
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["uu_G0"]]],
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["uu_G1"]]],
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["uu_G2"]]],
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["uu_G3"]]],
                                    ))
                else:
                    CHKERRQ(UW_PetscDSSetBdJacobian(ds.ds, c_label.dmlabel, label_val, boundary_id,
                                    0, 0, 0,
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["uu_G0"]]],
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["uu_G1"]]],
                                    NULL, NULL,
                                    ))

                # no UW_PetscDSSetBdJacobianPreconditioner: the Jacobian and the
                # preconditioner are one matrix here, and a boundary preconditioner
                # registered beside the Jacobian is assembled into it too, so the term
                # entered twice (#1065)


        if verbose:
            print(f"Weak form (DS)", flush=True)
            UW_PetscDSViewWF(ds.ds)
            print(f"=============", flush=True)

            print(f"Weak form(s) (Natural Boundaries)", flush=True)
            for boundary in self.natural_bcs:
                UW_PetscDSViewBdWF(ds.ds, boundary.PETScID)

        # Set constants on DS before copying to coarse levels
        self._set_constants_on_ds(ds)

        # Propagate updated DS to coarse DMs (both paths need this — the DS
        # holds the pointwise function pointers we just changed).
        for coarse_dm in self.dm_hierarchy:
            if not _rewire_only:
                self.dm.copyFields(coarse_dm)
            self.dm.copyDS(coarse_dm)

        if not _rewire_only:
            for coarse_dm in self.dm_hierarchy:
                coarse_dm.createClosureIndex(None)

            self.dm.setUp()

            self._withdraw_block_size_if_not_node_blocked()

            self.snes = PETSc.SNES().create(PETSc.COMM_WORLD)
            self.snes.setDM(self.dm)
            self.snes.setOptionsPrefix(self.petsc_options_prefix)
            self.snes.setFromOptions()

            CHKERRQ( UW_DMPlexSetSNESLocalFEM(cdm.dm, PETSC_FALSE, NULL) )


        self.is_setup = True
        self._form_facts = None     # forms (re)built: cached symbolic facts are stale
        self.constitutive_model._solver_is_setup = True


    @timing.routine_timer_decorator
    def solve(self,
              zero_init_guess: bool =None,
              _force_setup:    bool =False,
              verbose=False,
              debug=False,
              debug_name=None,
              divergence_retries: int=0,
              picard: int = 0,
               ):
        """
        Solve the vector field system of equations.

        Assembles and solves the discretized PDE system for vector unknowns
        (e.g., velocity in projection problems) using PETSc's SNES framework.

        Parameters
        ----------
        zero_init_guess : bool, optional
            Cold or warm start. The default (``None``) **auto-detects**: cold when the
            solver holds no converged solution, warm when it does (see
            :attr:`has_solution`). ``True`` forces a fresh start, discarding any
            existing solution; ``False`` insists on warming from the current field
            values. Warm-starting improves convergence for time-stepping and
            continuation; the auto default gets that without a flag, and cannot warm
            off stale data because a remesh or a diverged solve clears
            ``has_solution``.
        _force_setup : bool, default=False
            Force rebuild of the solver even if already set up.
        verbose : bool, default=False
            Print solver progress and timing information.
        debug : bool, default=False
            Enable debug output.
        debug_name : str, optional
            Name prefix for debug output files.
        divergence_retries : int, default=0
            If SNES reports DIVERGED after the solve, re-call it with warm
            start up to this many times. 0 preserves legacy behaviour.
        picard : int, default=0
            Picard (frozen-tangent) steps before Newton under the default
            ``consistent_jacobian=True``. A cold start of a nonlinear flux takes
            ONE automatically; ``picard=N`` asks for N, ``picard=-1`` for none.
            Keyword only in practice: it follows every other argument.

        Returns
        -------
        None
            Solution is stored in ``self.u``.

        Notes
        -----
        This is a **collective operation** - all MPI ranks must call it.

        On the standard path every solve reads ``petsc_options`` (and
        ``tolerance``, which writes into them) afresh, so a value set between
        solves applies to the next one; the rotated free-slip and fault-contact
        loop returns before that and reads ``tolerance`` and ``snes_max_it``
        itself. A setting made on ``self.snes`` directly through petsc4py, for a
        key the options also hold, is overwritten at the next solve: set it
        through ``petsc_options`` (#1078).

        See Also
        --------
        u : The solution vector field variable.
        """


        if _force_setup:
            self.is_setup = False
        elif not self.constitutive_model._solver_is_setup:
            # Constitutive model swapped: pointwise functions change but the
            # DM/fields/BCs are unchanged. In-place rewire is sufficient.
            self._needs_function_rewire = True

        # Tri-state: None auto-detects cold-vs-warm from has_solution. Resolved HERE,
        # after _force_setup has had its say: that invalidation clears has_solution,
        # and resolving earlier would warm-start off the flag it just cleared.
        zero_init_guess = self._resolve_zero_init_guess(zero_init_guess)

        # Layer 1: the Picard warm-up for this solve, decided before _build (a warm-up
        # under the consistent tangent needs the blended Jacobian compiled in). The
        # rotated loop stages an explicit picard itself, as for Stokes (#876).
        self._plan_picard_warmup(
            picard, zero_init_guess,
            own_loop=bool(getattr(self, "_rotated_freeslip_bcs", None)
                          or getattr(self, "_fault_contact_faults", None)),
            staged_loop=bool(getattr(self, "_rotated_freeslip_bcs", None)
                             or getattr(self, "_fault_contact_faults", None)))
        picard = max(int(picard or 0), 0)    # picard < 0 = "no warm-up" from here on
        self._build(verbose, debug, debug_name)
        if self._picard_blend and self.consistent_jacobian is True:
            self._set_newton_alpha(1.0)            # Newton unless the warm-up says otherwise
        # the rotated path (a sheet on a manifold) stages the Picard warm-up as
        # Stokes' does (#876)
        if self._solve_rotated_if_registered(zero_init_guess, verbose, picard, None):
            return

        gvec = self.dm.getGlobalVec()

        if not zero_init_guess:
            self.dm.localToGlobal(self.u.vec, gvec)
        else:
            gvec.array[:] = 0.

        # NOTE: do NOT clearDS()/createDS() the aux (mesh) dm here. Those calls
        # are not made by SNES_Scalar (Poisson) or Stokes, and they destroy field
        # registrations — "Invalid field number" errors when variables are created
        # after other solvers have run.

        self.mesh.update_lvec()
        cdef DM dm = self.dm
        cdef Vec cmesh_lvec
        # PETSc == 3.16 introduced an explicit interface
        # for setting the aux-vector which we'll use when available.
        cmesh_lvec = self.mesh.lvec
        ierr = DMSetAuxiliaryVec_UW(dm.dm, NULL, 0, 0, cmesh_lvec.vec); CHKERRQ(ierr)

        # Update constants (e.g. changed material params) before solve
        self._update_constants(record=True)
        # read the options now, not only at the first build: a tolerance or an option
        # set after a solve applies to the next one, as on Stokes (#1078)
        self.snes.setFromOptions()

        # Custom geometric-MG prolongation on the (top-level vector) PC, if
        # registered via set_custom_fmg or owned by an adapt() mesh. Mirrors the
        # SNES_Scalar hook.
        from underworld3.utilities.custom_mg import auto_inject_custom_mg
        auto_inject_custom_mg(self, field_id=None)

        # solve
        # one matrix for the Jacobian and the preconditioner, or the natural BCs
        # reach only one of them (#1070)
        self._refuse_a_separate_preconditioner_matrix()
        self._snes_solve_with_retries(gvec, divergence_retries, verbose)

        lvec = self.dm.getLocalVec()
        cdef Vec clvec = lvec
        # Copy solution back into user facing variable

        self.dm.globalToLocal(gvec, lvec)
        if verbose:
            print(f"{uw.mpi.rank}: Copy solution / bcs to user variables", flush=True)

        # add back boundaries.
        # Note that `DMPlexSNESComputeBoundaryFEM()` seems to need to use an lvec
        # derived from the system-dm (as opposed to the var.vec local vector), else
        # failures can occur.

        ierr = DMPlexSNESComputeBoundaryFEM(dm.dm, <void*>clvec.vec, NULL); CHKERRQ(ierr)
        self.u.vec.array[:] = lvec.array[:]
        self.mesh._stale_lvec = True

        # Sync _gvec so downstream consumers (write, stats) see the result
        target_var = getattr(self.u, "_base_var", self.u)
        target_var._sync_lvec_to_gvec()

        # Invalidate cached data views - PETSc buffer may have changed
        if hasattr(target_var, "_canonical_data"):
            target_var._canonical_data = None

        self.dm.restoreLocalVec(lvec)
        self.dm.restoreGlobalVec(gvec)

        self._warn_on_divergence()

        self._record_convergence_status()

        # last: under -W error they raise on rank 0 only, after every rank has
        # recorded the solve
        self._warn_on_diverged_solve()
        self._warn_on_capped_sub_solves()

        return


### =================================

class SNES_MultiComponent(SolverBaseClass):
    r"""
    General multi-component equation solver using PETSc SNES.

    Generalises :class:`SNES_Vector` to an arbitrary number of DOF
    components per node, decoupled from ``mesh.dim``. Solves for an
    N-component unknown :math:`\mathbf{u}` (stored as a ``(1, Nc)`` row
    matrix variable) with per-component residual and flux terms.

    Unlike :class:`SNES_Vector`, the components of :math:`\mathbf{u}` have
    no inherent physical meaning as a spatial vector — they are N
    independent scalar DOFs sharing one DM. Cross-component coupling is
    allowed through ``F0`` and ``F1`` but not required; the primary use
    case (multi-component projection) is block-diagonal.

    Parameters
    ----------
    mesh : underworld3.discretisation.Mesh
    u_Field : MeshVariable, optional
        Pre-existing ``(1, n_components)`` MATRIX variable. If ``None``,
        one is created.
    n_components : int
        Number of scalar DOF components per node. Required when
        ``u_Field`` is None; otherwise inferred from ``u_Field.shape``.
    degree : int, default=2
    verbose : bool, default=False
    """

    @timing.routine_timer_decorator
    def __init__(self,
                 mesh         : uw.discretisation.Mesh,
                 u_Field      : uw.discretisation.MeshVariable = None,
                 n_components : int = None,
                 degree       = 2,
                 verbose      = False,
                 DuDt         : Union[uw.systems.ddt.SemiLagrangian, uw.systems.ddt.Lagrangian] = None,
                 DFDt         : Union[uw.systems.ddt.SemiLagrangian, uw.systems.ddt.Lagrangian] = None,
                 ):

        super().__init__(mesh)

        if n_components is None:
            if u_Field is None:
                raise ValueError(
                    "SNES_MultiComponent requires n_components or a u_Field with defined shape."
                )
            n_components = int(u_Field.shape[0]) * int(u_Field.shape[1])
        if n_components < 1:
            raise ValueError("n_components must be >= 1")
        # NB: SNES_MultiComponent works on manifold meshes (dim < cdim)
        # because ``n_components`` is decoupled from mesh.dim by design —
        # each component is an independent scalar problem with no
        # cross-coupling. The spatial-derivative iteration inside
        # _setup_pointwise_functions uses mesh.cdim (the gradient lives
        # in the embedded space). Validated on SphericalManifold 2026-05-23.

        self._n_components = int(n_components)

        if u_Field is None:
            self.Unknowns.u = uw.discretisation.MeshVariable(
                mesh=mesh,
                num_components=(1, self._n_components),
                varname="Umc{}".format(SNES_MultiComponent._obj_count),
                vtype=uw.VarType.MATRIX,
                degree=degree,
            )
        else:
            self.Unknowns.u = u_Field

        self.Unknowns.DuDt = DuDt
        self.Unknowns.DFDt = DFDt

        self.verbose = verbose
        self._tolerance = 1.0e-4

        # PETSc options — mirror SNES_Vector defaults
        self.petsc_options["snes_type"] = "newtonls"
        self.petsc_options["ksp_rtol"] = 1.0e-3
        self._push_managed_option("ksp_type", "gmres")
        # Block size left at 1. The unknown here is a general multi-component
        # field whose components-per-node is not mesh.dim in general, and
        # claiming the wrong node size would cost rather than save. Worth
        # revisiting per instantiation — see #579.
        for key, value in multigrid_options.gamg_bundle().settings.items():
            self._push_managed_option(key, value)
        self.petsc_options["snes_rtol"] = 1.0e-3

        if self.verbose == True:
            self.petsc_options["ksp_monitor"] = None
            self.petsc_options["snes_converged_reason"] = None
            self.petsc_options["snes_monitor_short"] = None
        else:
            self.petsc_options.delValue("ksp_monitor")
            self.petsc_options.delValue("snes_monitor")
            self.petsc_options.delValue("snes_monitor_short")
            self.petsc_options.delValue("snes_converged_reason")

        self.dm = None
        self._U = self.Unknowns.u.sym

        self.essential_bcs = []
        self.natural_bcs = []
        self.bcs = self.essential_bcs
        self.boundary_conditions = False

        self.is_setup = False
        self._rebuild_after_mesh_update = self._build
        self.mesh._equation_systems_register.append(self)

        # Counter used by tests to assert single-DM-build behaviour.
        self._dm_build_count = 0

    @property
    def n_components(self):
        """Number of scalar DOF components per node."""
        return self._n_components

    @property
    def tolerance(self):
        return self._tolerance

    @tolerance.setter
    def tolerance(self, value):
        self._tolerance = value
        self.petsc_options["snes_rtol"] = self._tolerance
        self.petsc_options["ksp_rtol"] = self._tolerance * 1.0e-1
        self.petsc_options["ksp_atol"] = self._tolerance * 1.0e-6

    @timing.routine_timer_decorator
    def _setup_discretisation(self, verbose=False):
        mesh = self.mesh

        import xxhash
        import numpy as np

        xxh = xxhash.xxh64()
        xxh.update(np.ascontiguousarray(mesh.X.coords))
        mesh_dm_coord_hash = xxh.intdigest()

        if self.dm is not None and self.mesh_dm_coordinate_hash == mesh_dm_coord_hash:
            if verbose and uw.mpi.rank == 0:
                print(f"SNES_MultiComponent ({self.name}): Discretisation does not need to be rebuilt", flush=True)
            return

        # Keep a note of the coordinates that we use for this setup
        self.mesh_dm_coordinate_hash = mesh_dm_coord_hash

        cdef PtrContainer ext = self.compiled_extensions

        mesh = self.mesh
        u_degree = self.u.degree

        if mesh.qdegree < u_degree:
            print(f"Caution - the mesh quadrature ({mesh.qdegree})is lower")
            print(f"than {u_degree} which is required by the {self.name} solver")

        self.dm_hierarchy = mesh.clone_dm_hierarchy()
        self.dm = self.dm_hierarchy[-1]

        options = PETSc.Options()
        options.setValue("private_{}_u_petscspace_degree".format(self.petsc_options_prefix), u_degree)
        options.setValue("private_{}_u_petscdualspace_lagrange_continuity".format(self.petsc_options_prefix), self.u.continuous)
        options.setValue("private_{}_u_petscdualspace_lagrange_node_endpoints".format(self.petsc_options_prefix), False)

        # KEY DIFFERENCE from SNES_Vector: n_components, not mesh.dim.
        self.petsc_fe_u = PETSc.FE().createDefault(
            mesh.dim, self._n_components, mesh.isSimplex, mesh.qdegree,
            "private_{}_u_".format(self.petsc_options_prefix), PETSc.COMM_SELF,
        )
        self.petsc_fe_u_id = self.dm.getNumFields()
        self.dm.setField(self.petsc_fe_u_id, self.petsc_fe_u)
        self.petsc_fe_u.setName("_multicomponent_unknown_")

        self.dm.createDS()
        # boundary terms on 3-D faces that are not at orientation 0 in their cell (#1188)
        CHKERRQ(UW_DMPairFaceQuadratureByOrientation((<DM>self.dm).dm))

        cdef PetscInt ind=1
        cdef PetscInt [::1] comps_view
        cdef DM cdm = self.dm

        for index, bc in enumerate(self.natural_bcs):

            if uw.mpi.rank == 0 and self.verbose:
                print("Setting bc {} ({})".format(index, bc.type))
                print(" - field:      {}".format(bc.f_id))
                print(" - component:  {}".format(bc.components))
                print(" - boundary:   {}".format(bc.boundary))
                print(" - fn:         {} ".format(bc.fn_f))

            boundary = bc.boundary
            value = mesh.boundaries[bc.boundary].value
            ind = value

            self.natural_bcs[index] = self.natural_bcs[index]._replace(boundary_label_val=value)

            bc_type = 6
            num_constrained_components = bc.components.shape[0]
            comps_view = bc.components
            bc = _add_boundary(cdm,
                                bc_type,
                                str(boundary+f"{bc.components}").encode('utf8'),
                                "UW_Boundaries".encode('utf8'),
                                bc.f_id,
                                num_constrained_components,
                                <const PetscInt *> &comps_view[0],
                                <void (*)() noexcept>NULL,
                                NULL,
                                1,
                                <const PetscInt *> &ind)

            self.natural_bcs[index] = self.natural_bcs[index]._replace(PETScID=bc, boundary_label_val=ind)

        for index, bc in enumerate(self.essential_bcs):
            if uw.mpi.rank == 0 and self.verbose:
                print("Setting bc {} ({})".format(index, bc.type))
                print(" - field:      {}".format(bc.f_id))
                print(" - component:  {}".format(bc.components))
                print(" - boundary:   {}".format(bc.boundary))
                print(" - fn:         {} ".format(bc.fn))

            boundary = bc.boundary
            value = mesh.boundaries[bc.boundary].value
            ind = value

            bc_type = 5
            fn_index = self.ext_dict.ebc[sympy.Matrix([[bc.fn]]).as_immutable()]
            num_constrained_components = bc.components.shape[0]
            comps_view = bc.components
            bc = _add_boundary(cdm,
                                bc_type,
                                str(boundary+f"{bc.components}").encode('utf8'),
                                "UW_Boundaries".encode('utf8'),
                                bc.f_id,
                                num_constrained_components,
                                <const PetscInt *> &comps_view[0],
                                <void (*)() noexcept>ext.fns_bcs[fn_index],
                                NULL,
                                1,
                                <const PetscInt *> &ind)

            self.essential_bcs[index] = self.essential_bcs[index]._replace(PETScID=bc, boundary_label_val=value)

        for coarse_dm in self.dm_hierarchy:
            self.dm.copyFields(coarse_dm)
            self.dm.copyDS(coarse_dm)

        self.is_setup = False
        self._dm_build_count += 1

        return

    @timing.routine_timer_decorator
    def _setup_pointwise_functions(self, verbose=False, debug=False, debug_name=None):
        import sympy

        if self.is_setup:
            if verbose and uw.mpi.rank == 0:
                print(f"SNES_MultiComponent ({self.name}): Pointwise functions do not need to be rebuilt", flush=True)
            return
        else:
            if verbose and uw.mpi.rank == 0:
                print(f"SNES_MultiComponent ({self.name}): Pointwise functions need to be built", flush=True)

        N = self.mesh.N
        # Spatial-derivative iteration uses cdim (the embedded gradient
        # has cdim partial derivatives, one per coordinate of the
        # embedding space). On volume meshes cdim == mesh.dim so the
        # behaviour is unchanged. Distinct from mesh.dim, the topological
        # dimension used for FE element construction in _setup_discretisation.
        cdim = self.mesh.cdim
        Nc = self._n_components

        sympy.core.cache.clear_cache()

        # User-provided expressions.
        #   F0 shape: (1, Nc) row matrix  — per-component residual
        #   F1 shape: (Nc, cdim)          — per-component flux
        F0_user = sympy.Matrix(self.F0.sym)
        F1_user = sympy.Matrix(self.F1.sym)

        # Normalise F0 into an (Nc, 1) column for PETSc layout.
        if F0_user.shape == (1, Nc):
            f0_list = [F0_user[0, c] for c in range(Nc)]
        elif F0_user.shape == (Nc, 1):
            f0_list = [F0_user[c, 0] for c in range(Nc)]
        elif F0_user.shape == (Nc,):
            f0_list = [F0_user[c] for c in range(Nc)]
        else:
            raise ValueError(
                f"F0 shape {F0_user.shape} does not match n_components={Nc}; "
                "expected (1, Nc), (Nc, 1) or (Nc,)."
            )

        if F1_user.shape != (Nc, cdim):
            raise ValueError(
                f"F1 shape {F1_user.shape} does not match (n_components, cdim)=({Nc}, {cdim})."
            )

        # Residuals: f0 as (Nc, 1) column, F1 as (Nc, cdim).
        # The JIT generator reads matrix shape to size the output buffer.
        self._u_f0 = sympy.ImmutableDenseMatrix([[e] for e in f0_list])
        self._u_F1 = sympy.ImmutableDenseMatrix(F1_user)
        fns_residual = [self._u_f0, self._u_F1]

        # Unknowns in PETSc-friendly flat form.
        #   U_list[c] = u-component c
        #   L[c, d]   = ∂u_c / ∂x_d      (already shape (Nc, cdim) from Unknowns.u setter)
        U_list = [self.u.sym[0, c] for c in range(Nc)]
        L = self.Unknowns.L

        # JACOBIAN sources: unwrap (keep constants) + smooth Min/Max kinks so
        # each sympy.diff below sees the field-dependence of any nonlinear
        # coefficient (full Newton) while the residual above stays exact. No-op
        # for constant coefficients -> bit-identical. See _jacobian_source.
        f0_jac_list = [self._jacobian_source(e) for e in f0_list]
        F1_jac = self._jacobian_source(F1_user, self._newton_flux(F1_user))

        # ----- Explicit-differentiation Jacobian construction -----
        # PETSc's element-matrix assembly walks the Jacobian arrays in the
        # order [test_component, trial_component, test_deriv, trial_deriv].
        # From `PetscFEUpdateElementMat_Internal` in fe.c:
        #   g0[fc * Nc + gc]
        #   g1[(fc * Nc + gc) * cdim + df]
        #   g2[(fc * Nc + gc) * cdim + df]
        #   g3[((fc * Nc + gc) * cdim + df) * cdim + dg]
        # i.e. fc and gc are the two outer indices; df/dg are the derivative
        # indices inside. Construct each Jacobian as a 2D sympy matrix with
        # row = fc*Nc + gc and col = (df) or (df*cdim + dg), then row-major
        # flatten naturally matches PETSc's layout.

        #  G0[fc*Nc + gc, 0]           = ∂f0[fc] / ∂U[gc]
        G0 = sympy.zeros(Nc, Nc)
        for fc in range(Nc):
            for gc in range(Nc):
                G0[fc, gc] = diff_wrt_field(f0_jac_list[fc], U_list[gc])

        #  G1[fc*Nc + gc, df]          = ∂f0[fc] / ∂L[gc, df]
        G1 = sympy.zeros(Nc * Nc, cdim)
        for fc in range(Nc):
            for gc in range(Nc):
                for df in range(cdim):
                    G1[fc * Nc + gc, df] = diff_wrt_field(f0_jac_list[fc], L[gc, df])

        #  G2[fc*Nc + gc, df]          = ∂F1[fc, df] / ∂U[gc]
        G2 = sympy.zeros(Nc * Nc, cdim)
        for fc in range(Nc):
            for gc in range(Nc):
                for df in range(cdim):
                    G2[fc * Nc + gc, df] = diff_wrt_field(F1_jac[fc, df], U_list[gc])

        #  G3[fc*Nc + gc, df*cdim + dg] = ∂F1[fc, df] / ∂L[gc, dg]
        G3 = sympy.zeros(Nc * Nc, cdim * cdim)
        for fc in range(Nc):
            for gc in range(Nc):
                for df in range(cdim):
                    for dg in range(cdim):
                        G3[fc * Nc + gc, df * cdim + dg] = diff_wrt_field(F1_jac[fc, df], L[gc, dg])

        self._G0 = sympy.ImmutableMatrix(G0)
        self._G1 = sympy.ImmutableMatrix(G1)
        self._G2 = sympy.ImmutableMatrix(G2)
        self._G3 = sympy.ImmutableMatrix(G3)
        self._forward_kernels = (self._G0, self._G1, self._G2, self._G3)
        if getattr(self, "_adjoint_kernels", False):
            # The adjoint's operator: the same derivatives, trial and test
            # exchanged. Compiled as its own kernel set and cached.
            _nc = int(self._G0.shape[0])
            self._G0, self._G1, self._G2, self._G3 = _transpose_kernels(
                self._G0, self._G1, self._G2, self._G3, _nc, _nc, self.mesh.cdim)

        fns_jacobian = (self._G0, self._G1, self._G2, self._G3)

        fns_bd_residual = []
        fns_bd_jacobian = []

        # Natural BCs. Expected shapes: fn_f is (Nc, 1) or (1, Nc) or (Nc,);
        # fn_F (gradient term) is (Nc, cdim) if provided.
        for index, bc in enumerate(self.natural_bcs):

            if bc.fn_f is not None:
                bd_F0_mat = sympy.Matrix(bc.fn_f)
                if bd_F0_mat.shape == (1, Nc):
                    bd_f0_list = [bd_F0_mat[0, c] for c in range(Nc)]
                elif bd_F0_mat.shape == (Nc, 1):
                    bd_f0_list = [bd_F0_mat[c, 0] for c in range(Nc)]
                elif bd_F0_mat.shape == (Nc,):
                    bd_f0_list = [bd_F0_mat[c] for c in range(Nc)]
                else:
                    raise ValueError(
                        f"Natural BC fn_f shape {bd_F0_mat.shape} != n_components={Nc}."
                    )

                bd_f0 = sympy.ImmutableDenseMatrix([[e] for e in bd_f0_list])
                bc.fns["u_f0"] = bd_f0

                bd_G0 = sympy.zeros(Nc, Nc)
                bd_G1 = sympy.zeros(Nc * Nc, cdim)
                # The tangent is taken of the unwrapped term, as for the volume flux: a
                # named expression in fn_f (the viscosity in a Nitsche penalty) was a
                # constant to the derivative, and the tangent missed its dependence on
                # the unknowns (#1162). The residual stays exact.
                bd_f0_jac = list(self._jacobian_source(sympy.Array(bd_f0_list)))
                for fc in range(Nc):
                    for gc in range(Nc):
                        bd_G0[fc, gc] = diff_wrt_field(bd_f0_jac[fc], U_list[gc])
                        for df in range(cdim):
                            bd_G1[fc * Nc + gc, df] = diff_wrt_field(bd_f0_jac[fc], L[gc, df])

                bc.fns["uu_G0"] = sympy.ImmutableMatrix(bd_G0)
                bc.fns["uu_G1"] = sympy.ImmutableMatrix(bd_G1)

                fns_bd_residual += [bc.fns["u_f0"]]
                fns_bd_jacobian += [bc.fns["uu_G0"], bc.fns["uu_G1"]]

                if hasattr(bc, 'fn_F') and bc.fn_F is not None:
                    bd_F1 = sympy.Matrix(bc.fn_F)
                    if bd_F1.shape != (Nc, cdim):
                        raise ValueError(
                            f"Natural BC fn_F shape {bd_F1.shape} != (n_components, cdim)=({Nc}, {cdim})."
                        )
                    bc.fns["u_F1"] = sympy.ImmutableDenseMatrix(bd_F1)
                    fns_bd_residual += [bc.fns["u_F1"]]

                    # Nitsche gradient-traction Jacobian source (unwrap + smooth
                    # kinks); residual u_F1 above stays exact. See _jacobian_source.
                    bd_F1_jac = self._jacobian_source(bd_F1)

                    bd_G2 = sympy.zeros(Nc * Nc, cdim)
                    bd_G3 = sympy.zeros(Nc * Nc, cdim * cdim)
                    for fc in range(Nc):
                        for gc in range(Nc):
                            for df in range(cdim):
                                bd_G2[fc * Nc + gc, df] = diff_wrt_field(bd_F1_jac[fc, df], U_list[gc])
                                for dg in range(cdim):
                                    bd_G3[fc * Nc + gc, df * cdim + dg] = diff_wrt_field(bd_F1_jac[fc, df], L[gc, dg])

                    bc.fns["uu_G2"] = sympy.ImmutableMatrix(bd_G2)
                    bc.fns["uu_G3"] = sympy.ImmutableMatrix(bd_G3)
                    fns_bd_jacobian += [bc.fns["uu_G2"], bc.fns["uu_G3"]]

        self._fns_bd_residual = fns_bd_residual
        self._fns_bd_jacobian = fns_bd_jacobian

        prim_field_list = [self.u,]
        _getext_result = getext(
            self.mesh,
            JITCallbackSet(
                residual=tuple(fns_residual),
                bcs=tuple(x.fn for x in self.essential_bcs),
                jacobian=tuple(fns_jacobian),
                bd_residual=tuple(fns_bd_residual),
                bd_jacobian=tuple(fns_bd_jacobian),
            ),
            prim_field_list,
            verbose=verbose,
            debug=debug,
            route=self._jit_route_in_use(),
        )
        self.compiled_extensions = _getext_result.ptrobj
        self.ext_dict = _getext_result.fn_dicts
        self.constants_manifest = _getext_result.constants_manifest

        cdef PtrContainer ext = self.compiled_extensions

        return

    @timing.routine_timer_decorator
    def _setup_solver(self, verbose=False, _rewire_only=False):

        if self.is_setup == True:
            if verbose and uw.mpi.rank == 0:
                print(f"SNES_MultiComponent ({self.name}): SNES solver does not need to be rebuilt", flush=True)
            return

        cdef PetscInt ind=1
        cdef PetscInt [::1] comps_view
        cdef DM cdm = self.dm
        cdef DS ds = self.dm.getDS()
        cdef PtrContainer ext = self.compiled_extensions

        i_res = self.ext_dict.res

        PetscDSSetResidual(ds.ds, 0, ext.fns_residual[i_res[self._u_f0]], ext.fns_residual[i_res[self._u_F1]])

        i_jac = self.ext_dict.jac
        PetscDSSetJacobian(ds.ds, 0, 0,
                ext.fns_jacobian[i_jac[self._G0]],
                ext.fns_jacobian[i_jac[self._G1]],
                ext.fns_jacobian[i_jac[self._G2]],
                ext.fns_jacobian[i_jac[self._G3]],
                )

        cdef DMLabel c_label

        for bc in self.natural_bcs:
            boundary = bc.boundary
            boundary_id = bc.PETScID

            value = self.mesh.boundaries[bc.boundary].value
            bc_label = self.dm.getLabel("UW_Boundaries")
            label_val = value

            i_bd_res = self.ext_dict.bd_res
            i_bd_jac = self.ext_dict.bd_jac

            c_label = bc_label

            if bc.fn_f is not None:
                _has_f1 = "u_F1" in bc.fns

                if _has_f1:
                    CHKERRQ(UW_PetscDSSetBdResidual(ds.ds, c_label.dmlabel, label_val, boundary_id,
                                    0, 0,
                                    ext.fns_bd_residual[i_bd_res[bc.fns["u_f0"]]],
                                    ext.fns_bd_residual[i_bd_res[bc.fns["u_F1"]]],
                                    ))
                else:
                    CHKERRQ(UW_PetscDSSetBdResidual(ds.ds, c_label.dmlabel, label_val, boundary_id,
                                    0, 0,
                                    ext.fns_bd_residual[i_bd_res[bc.fns["u_f0"]]],
                                    NULL,
                                    ))

                if _has_f1:
                    CHKERRQ(UW_PetscDSSetBdJacobian(ds.ds, c_label.dmlabel, label_val, boundary_id,
                                    0, 0, 0,
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["uu_G0"]]],
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["uu_G1"]]],
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["uu_G2"]]],
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["uu_G3"]]],
                                    ))
                else:
                    CHKERRQ(UW_PetscDSSetBdJacobian(ds.ds, c_label.dmlabel, label_val, boundary_id,
                                    0, 0, 0,
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["uu_G0"]]],
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["uu_G1"]]],
                                    NULL, NULL,
                                    ))

                # no UW_PetscDSSetBdJacobianPreconditioner: the Jacobian and the
                # preconditioner are one matrix here, and a boundary preconditioner
                # registered beside the Jacobian is assembled into it too, so the term
                # entered twice (#1065)

        if verbose:
            print(f"Weak form (DS)", flush=True)
            UW_PetscDSViewWF(ds.ds)
            print(f"=============", flush=True)

            print(f"Weak form(s) (Natural Boundaries)", flush=True)
            for boundary in self.natural_bcs:
                UW_PetscDSViewBdWF(ds.ds, boundary.PETScID)

        self._set_constants_on_ds(ds)

        for coarse_dm in self.dm_hierarchy:
            if not _rewire_only:
                self.dm.copyFields(coarse_dm)
            self.dm.copyDS(coarse_dm)

        if not _rewire_only:
            for coarse_dm in self.dm_hierarchy:
                coarse_dm.createClosureIndex(None)

            self.dm.setUp()

            self._withdraw_block_size_if_not_node_blocked()

            self.snes = PETSc.SNES().create(PETSc.COMM_WORLD)
            self.snes.setDM(self.dm)
            self.snes.setOptionsPrefix(self.petsc_options_prefix)
            self.snes.setFromOptions()

            CHKERRQ( UW_DMPlexSetSNESLocalFEM(cdm.dm, PETSC_FALSE, NULL) )

        self.is_setup = True
        self._form_facts = None     # forms (re)built: cached symbolic facts are stale
        self.constitutive_model._solver_is_setup = True

    @timing.routine_timer_decorator
    def solve(self,
              zero_init_guess: bool = None,
              _force_setup:    bool = False,
              verbose=False,
              debug=False,
              debug_name=None,
              divergence_retries: int=0,
              picard: int = 0,
               ):
        """Solve the multi-component SNES problem.

        Collective across all MPI ranks. The solution is written back to
        ``self.u.vec`` and made available through ``self.u.array``.

        Parameters
        ----------
        divergence_retries : int, default=0
            If SNES reports DIVERGED after the solve, re-call it with warm
            start up to this many times. 0 preserves legacy behaviour.
        picard : int, default=0
            Picard (frozen-tangent) steps before Newton under the default
            ``consistent_jacobian=True``. A cold start of a nonlinear flux takes
            ONE automatically; ``picard=N`` asks for N, ``picard=-1`` for none.
            Keyword only in practice: it follows every other argument.

        Notes
        -----
        Every solve reads ``petsc_options`` (and ``tolerance``, which writes
        into them) afresh, so a value set between solves applies to the next
        one. A setting made on ``self.snes`` directly through petsc4py, for a
        key the options also hold, is overwritten at the next solve: set it
        through ``petsc_options`` (#1078).
        """


        if _force_setup:
            self.is_setup = False
        elif not self.constitutive_model._solver_is_setup:
            # Constitutive model swapped: pointwise functions change but the
            # DM/fields/BCs are unchanged. In-place rewire is sufficient.
            self._needs_function_rewire = True

        # Tri-state: None auto-detects cold-vs-warm from has_solution. Resolved HERE,
        # after _force_setup has had its say: that invalidation clears has_solution,
        # and resolving earlier would warm-start off the flag it just cleared.
        zero_init_guess = self._resolve_zero_init_guess(zero_init_guess)

        # Layer 1: the Picard warm-up for this solve, decided before _build (a warm-up
        # under the consistent tangent needs the blended Jacobian compiled in).
        self._plan_picard_warmup(picard, zero_init_guess,
                                 own_loop=bool(getattr(self, "_rotated_freeslip_bcs", None)))
        self._build(verbose, debug, debug_name)
        if self._picard_blend and self.consistent_jacobian is True:
            self._set_newton_alpha(1.0)            # Newton unless the warm-up says otherwise

        gvec = self.dm.getGlobalVec()

        if not zero_init_guess:
            self.dm.localToGlobal(self.u.vec, gvec)
        else:
            gvec.array[:] = 0.

        self.mesh.update_lvec()
        cdef DM dm = self.dm
        cdef Vec cmesh_lvec
        cmesh_lvec = self.mesh.lvec
        ierr = DMSetAuxiliaryVec_UW(dm.dm, NULL, 0, 0, cmesh_lvec.vec); CHKERRQ(ierr)

        self._update_constants(record=True)
        # read the options now, not only at the first build: a tolerance or an option
        # set after a solve applies to the next one, as on Stokes (#1078)
        self.snes.setFromOptions()

        # one matrix for the Jacobian and the preconditioner, or the natural BCs
        # reach only one of them (#1070)
        self._refuse_a_separate_preconditioner_matrix()
        self._snes_solve_with_retries(gvec, divergence_retries, verbose)

        lvec = self.dm.getLocalVec()
        cdef Vec clvec = lvec
        self.dm.globalToLocal(gvec, lvec)
        if verbose:
            print(f"{uw.mpi.rank}: Copy solution / bcs to user variables", flush=True)

        ierr = DMPlexSNESComputeBoundaryFEM(dm.dm, <void*>clvec.vec, NULL); CHKERRQ(ierr)
        self.u.vec.array[:] = lvec.array[:]
        self.mesh._stale_lvec = True

        target_var = getattr(self.u, "_base_var", self.u)
        target_var._sync_lvec_to_gvec()
        if hasattr(target_var, "_canonical_data"):
            target_var._canonical_data = None

        self.dm.restoreLocalVec(lvec)
        self.dm.restoreGlobalVec(gvec)

        self._warn_on_divergence()

        self._record_convergence_status()

        # last: under -W error they raise on rank 0 only, after every rank has
        # recorded the solve
        self._warn_on_diverged_solve()
        self._warn_on_capped_sub_solves()

        return


### =================================

def _stokes_default_units():
    """Units for the velocity and pressure a Stokes solver creates for itself:
    ``("m/s", "Pa")`` in a model with reference quantities, ``(None, None)`` in a
    model without units.

    A Stokes solve needs stress, so a units model must give length, time and
    mass scales. A model with length and time only is purely kinematic: it can
    run advection or diffusion, but a dynamic solver in it would get a velocity
    with units and a pressure without, and is refused (ruling, 2026-11-13).
    Called on every construction, whatever fields are passed.
    """
    orchestration_model = uw.get_default_model()
    if not orchestration_model.has_units():
        return None, None
    scales = set(orchestration_model.get_fundamental_scales() or {})
    missing = [s for s in ("length", "time", "mass") if s not in scales]
    if missing:
        raise ValueError(
            "Stokes needs length, time and mass scales in a model with reference "
            f"quantities; this model has no {' or '.join(missing)} scale. Add one "
            "to set_reference_quantities, e.g. viscosity=uw.quantity(1e21, 'Pa*s') "
            "or mass=uw.quantity(1e24, 'kg'). A model with length and time only is "
            "kinematic: it can run advection and diffusion, but not a solver that "
            "needs stress.")
    return "m/s", "Pa"


class SNES_Stokes_SaddlePt(SolverBaseClass):
    r"""
    Saddle point equation solver for constrained problems using PETSc SNES.

    Solves the constrained vector conservation problem for unknown :math:`\mathbf{u}`
    with constraint parameter :math:`p`:

    .. math::

        \nabla \cdot \mathbf{F}(\mathbf{u}, p, \nabla \mathbf{u}, \nabla p,
        \dot{\mathbf{u}}, \nabla\dot{\mathbf{u}}) - \mathbf{f}(\mathbf{u}, p,
        \nabla \mathbf{u}, \nabla p, \dot{\mathbf{u}}, \nabla\dot{\mathbf{u}}) = 0

    .. math::

        f_p(\mathbf{u}, \nabla \mathbf{u}, \dot{\mathbf{u}}, \nabla\dot{\mathbf{u}}) = 0

    where :math:`\mathbf{f}` is a source term, :math:`\mathbf{F}` is a flux term
    relating :math:`\mathbf{u}` to its gradients, :math:`\dot{\mathbf{u}}` is
    the Lagrangian time derivative, and :math:`f_p` expresses the constraints
    on :math:`\mathbf{u}` enforced by parameter :math:`p`.

    The unknown :math:`\mathbf{u}` is a vector mesh variable and :math:`p` is a
    scalar mesh variable. The terms :math:`\mathbf{f}`, :math:`\mathbf{F}`, and
    :math:`f_p` are arbitrary sympy expressions that may include mesh coordinates
    and other mesh/swarm variables.

    This class is the base layer for building solvers that translate physical
    conservation laws into this general mathematical form.

    Parameters
    ----------
    mesh : underworld3.discretisation.Mesh
        The computational mesh.
    velocityField : MeshVariable, optional
        Pre-existing velocity field. If None, creates a new variable.
    pressureField : MeshVariable, optional
        Pre-existing pressure field. If None, creates a new variable.
    degree : int, default=2
        Polynomial degree for velocity (pressure is degree-1).
    p_continuous : bool, default=True
        Whether pressure field is continuous (True) or discontinuous (False).
    verbose : bool, default=False
        Enable verbose solver output.
    DuDt : SemiLagrangian or Lagrangian, optional
        Time derivative handler for velocity (viscoelastic problems).
    DFDt : SemiLagrangian or Lagrangian, optional
        Time derivative handler for stress (viscoelastic problems).

    Attributes
    ----------
    u : MeshVariable
        Velocity field being solved for.
    p : MeshVariable
        Pressure (Lagrange multiplier) field.
    F0 : UWexpression
        Body force term :math:`\mathbf{f}`.
    F1 : UWexpression
        Stress/flux term :math:`\mathbf{F}`.
    PF0 : UWexpression
        Constraint term :math:`f_p` (typically incompressibility).
    constitutive_model : Constitutive_Model
        Viscous/viscoelastic material model.
    tolerance : float
        Solver convergence tolerance.
    bodyforce : sympy.Matrix
        Body force vector (e.g., gravity).
    penalty : float
        Penalty parameter for augmented Lagrangian methods.

    Examples
    --------
    >>> import underworld3 as uw
    >>> mesh = uw.meshing.StructuredQuadBox(elementRes=(32, 32))
    >>> stokes = uw.systems.Stokes(mesh)
    >>> stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    >>> stokes.constitutive_model.Parameters.viscosity = 1.0
    >>> stokes.bodyforce = sympy.Matrix([0, -1])  # Gravity
    >>> stokes.add_dirichlet_bc([0.0, 0.0], "Bottom")
    >>> stokes.add_dirichlet_bc([None, 0.0], "Top")
    >>> stokes.solve()
    >>> velocity = stokes.u.array[:, 0, :]
    >>> pressure = stokes.p.array[:, 0, 0]

    See Also
    --------
    SNES_Scalar : For scalar-valued equations.
    SNES_Vector : For vector-valued equations without constraints.
    """

    # adjoint_solve routes a rotated solve through solve_rotated_adjoint
    _adjoint_routes_rotated_constraints = True


    class _Unknowns(SolverBaseClass._Unknowns):
        '''Extend the unknowns with the constraint parameter'''

        def __init__(inner_self, owning_solver):

            super().__init__(owning_solver)

            inner_self._p = None
            inner_self._DpDt = None
            inner_self._DFpDt = None

            return

        @property
        def p(inner_self):
            return inner_self._p

        @p.setter
        def p(inner_self, new_p):
            inner_self._p = new_p
            inner_self._owning_solver.is_setup = False
            return

    #: True for a solver whose momentum flux ``F1`` adds
    #: :meth:`_coupled_momentum_flux` (``SNES_Stokes``); a solver that builds
    #: its own ``F1`` leaves it False and ``add_coupled_field`` refuses a
    #: ``momentum_flux`` instead of dropping it.
    _F1_carries_coupled_momentum_flux = False

    @timing.routine_timer_decorator
    def __init__(self,
                 mesh          : underworld3.discretisation.Mesh,
                 velocityField : Optional[underworld3.discretisation.MeshVariable] = None,
                 pressureField : Optional[underworld3.discretisation.MeshVariable] = None,
                 degree        : Optional[int] = 2,
                 p_continuous  : Optional[bool] = True,
                 verbose       : Optional[bool]                           =False,
                 DuDt          : Union[uw.systems.ddt.SemiLagrangian, uw.systems.ddt.Lagrangian] = None,
                 DFDt          : Union[uw.systems.ddt.SemiLagrangian, uw.systems.ddt.Lagrangian] = None,
                ):


        super().__init__(mesh)

        self.verbose = verbose
        self.dm = None

        self.Unknowns.u = velocityField
        self.Unknowns.p = pressureField
        self.Unknowns.DuDt = DuDt
        self.Unknowns.DFDt = DFDt

        # Optional saddle-point Lagrange multiplier fields (block-constrained
        # Stokes). Each entry is a full-domain scalar MeshVariable registered
        # as an extra DM field (id 2, 3, ...), grouped with pressure into the
        # Schur split. EMPTY for ordinary Stokes — every multiplier-aware code
        # path below is guarded by `if self._multipliers:` so that with no
        # multiplier the emitted DS is bit-identical to the 2-field solver.
        # _multiplier_screening[k] is the interior screening coefficient
        # (eps M de-singularises the interior h block); see
        # docs/developer/design/CONSTRAINED_FREESLIP_MULTIPLIER.md.
        self._multipliers = []
        self._multiplier_screening = []
        self._block_constraint_bcs = []
        # Extra volume fields solved monolithically with (u, p): the micro-
        # structure of a generalised continuum (a micromorphic plastic-strain
        # field, a Cosserat micro-rotation). Registered by add_coupled_field as DM
        # fields after the multipliers. EMPTY for ordinary Stokes — every path
        # that reads it is guarded by `if self._coupled_fields:` so that the
        # emitted DS and C source are bit-identical to the 2-field solver.
        self._coupled_fields = []
        self._coupled_essential_bcs = []
        # Give the Lagrange-multiplier (lambda) block its own viscosity-scaled
        # Schur preconditioner. The constraint Schur complement S_lambda = C A^-1 C^T
        # scales as 1/mu (since A ~ mu K), exactly like the pressure Schur S_p ~ mu^-1 M_p
        # and independent of the augmentation r. When True, the lambda block's
        # PRECONDITIONER mass (Pmat only) uses 1/mu (= saddle_preconditioner) while the
        # true operator (Amat) (lambda,lambda) block stays = eps (exact Newton). This is
        # the boundary-trace analog of _pp_G0 = 1/mu on pressure, and decouples
        # convergence from r so r can shrink -> cleaner recovered lambda (= topography).
        # When on, the lambda block reuses pressure's already-compiled _pp_G0 = 1/mu
        # for its preconditioner block (same scaling, no extra JIT term). On uniform mu
        # (fieldsplit) it is bit-identical; on moderate contrast it cracks the wall and
        # makes the augmentation optional. Default OFF (opt-in): a monolithic lu solve
        # factorizes the Pmat (pc_use_amat is a no-op here), so this Pmat term is NOT
        # inert for direct solves — flipping the default on regresses the direct-lu
        # constraint enforcement. See the design note
        # docs/developer/design/CONSTRAINED_FREESLIP_MULTIPLIER.md (the warning on the
        # coupled vs sub-block preconditioner placement).
        self._multiplier_schur_pc = False
        # Pin interior (off-boundary) multiplier DOFs to 0 so the solved [p,h]
        # block carries only the boundary trace (~√ndof instead of ~ndof/3 DOFs);
        # the boundary trace is the only physical part. Done by constraining the
        # interior h DOFs directly in the fine local PetscSection
        # (_constrain_interior_multipliers_in_section) — lossless (correct
        # constraint-boundary closure) and refined/FMG-safe (no DMAddBoundary
        # ordering restriction). Default ON: it is both a correctness-neutral DOF
        # reduction AND a conditioning win — leaving the interior h DOFs in place
        # keeps the near-singular ε-screened interior block in the solved system,
        # which an iterative ([p,h] Schur) solve handles poorly. See that method's
        # docstring for why disabling it is ill-conditioned, not "more accurate".
        self._reduce_interior_multiplier = True

        self._degree = degree

        ## Create whichever of U, P was not passed, and keep the one that was (#844).
        ## In a model whose scales cover them, the created fields carry units (m/s,
        ## Pa), so the default path never builds a unitless field in a units model.
        ## A field passed alone must match `degree`: the one created beside it
        ## takes its degree from `degree` (velocity `degree`, pressure
        ## `degree - 1`), and a passed field of another degree is refused rather
        ## than paired with one that does not match it.
        u_units, p_units = _stokes_default_units()   # refuses a kinematic model
        if (velocityField is None) != (pressureField is None):
            if velocityField is not None and velocityField.degree != degree:
                raise ValueError(
                    f"Stokes: velocityField '{velocityField.clean_name}' has degree "
                    f"{velocityField.degree}, but degree={degree}, so the pressure "
                    f"created beside it would have degree {degree - 1}. Pass "
                    f"degree={velocityField.degree}, or pass both fields (#844).")
            if pressureField is not None and pressureField.degree != degree - 1:
                # A P0 pressure would pair with a P1 velocity, which locks; point
                # to the stable P2/P1 pair instead.
                advice = (f"Pass degree={pressureField.degree + 1}"
                          if pressureField.degree >= 1 else
                          "A P0 pressure locks against the P1 velocity degree=1 "
                          "would create; pass a P1 pressure with degree=2 (P2/P1)")
                raise ValueError(
                    f"Stokes: pressureField '{pressureField.clean_name}' has degree "
                    f"{pressureField.degree}, but degree={degree} asks for a pressure "
                    f"of degree {degree - 1} beside the velocity created here. "
                    f"{advice}, or pass both fields (#844).")
        # A P1 velocity on simplices is refused, on either path (ruling,
        # 2026-11-15): it pairs stably with no pressure offered here. Q1 on
        # quads is not refused. The verdict is reduced, so every rank raises.
        u_degree = velocityField.degree if velocityField is not None else degree
        from mpi4py import MPI as _MPI
        p1_on_simplices = bool(uw.mpi.comm.allreduce(
            int(bool(self.mesh.isSimplex) and u_degree == 1), op=_MPI.MAX))
        if p1_on_simplices:
            raise ValueError(
                f"{type(self).__name__}: a velocity of degree 1 on a simplex mesh is "
                f"refused (ruling, 2026-11-15: degree=1 is an incomplete "
                f"specification there). A P1 velocity on triangles or tetrahedra "
                f"pairs stably with no pressure offered here. Use degree=2, the "
                f"P2/P1 Taylor-Hood pair, or a quadrilateral mesh for Q1.")
        if velocityField is None or pressureField is None:

            # Note, ensure names are unique for each solver type
            i = SNES_Stokes_SaddlePt._obj_count
            if velocityField is None:
                self.Unknowns.u = uw.discretisation.MeshVariable(f"V{i}", self.mesh, self.mesh.dim, degree=degree, varsymbol=rf"{{\mathbf{{u}}^{{[{i}]}} }}", units=u_units)
            if pressureField is None:
                self.Unknowns.p = uw.discretisation.MeshVariable(f"P{i}", self.mesh, 1, degree=degree-1, continuous=p_continuous, varsymbol=rf"{{\mathbf{{p}}^{{[{i}]}} }}", units=p_units)

            if self.verbose and uw.mpi.rank == 0:
                print(f"SNES Saddle Point Solver {self.instance_number}: creating new mesh variables for unknowns")

        # I expect the following to break for anyone who wants to name their solver _stokes__ etc etc (LM)

        # options = PETSc.Options()
        # options["dm_adaptor"]= "pragmatic"
        # Here we can set some defaults for this set of KSP / SNES solvers

        if self.verbose == True:
            self.petsc_options["ksp_monitor"] = None
            self.petsc_options["snes_converged_reason"] = None
            self.petsc_options["snes_monitor_short"] = None
        else:
            self.petsc_options.delValue("ksp_monitor")
            self.petsc_options.delValue("snes_monitor")
            self.petsc_options.delValue("snes_monitor_short")
            self.petsc_options.delValue("snes_converged_reason")

        self._tolerance = 1.0e-4
        self._strategy = "default"
        # the velocity split's Krylov restart, beside the outer one set in the base
        # constructor (see there): the yielded layer's mechanism mode lives in this block
        self._push_managed_option("fieldsplit_velocity_ksp_gmres_restart", _DEFAULT_KRYLOV_RESTART)

        # Owned-option latch state (see _resolve_owned_option): the value THIS
        # solver last pushed per key, and any user value latched per key.
        # Ownership is RECORDED, never inferred — the same doctrine as
        # _managed_pc_options.
        self._owned_option_pushes = {}
        self._owned_option_user = {}

        # Participate in the auto FMG/GAMG switch on the velocity fieldsplit
        # block (see the `preconditioner` property). The velocity pc/mg keys
        # set below are the GAMG default; _apply_preconditioner_options()
        # upgrades the velocity block to geometric FMG at build time when the
        # mesh carries a refinement hierarchy, and otherwise leaves them.
        self._pc_option_prefix = "fieldsplit_velocity_"

        self.petsc_options["snes_rtol"] = self._tolerance
        self.petsc_options["snes_ksp_ew"] = None
        self.petsc_options["snes_ksp_ew_version"] = 3

        # The OUTER Krylov must be FLEXIBLE: both sub-blocks below are
        # themselves Krylov solves run to a tolerance, so the operator the
        # outer method applies differs from one outer iteration to the next
        # and plain GMRES's residual recurrence does not hold — the
        # velocity-block FGMRES reasoning (#147), one level up. PETSc's
        # default is `gmres`; invisible on easy problems (isoviscous SolKz
        # converges in two outer iterations), ruinous on hard ones: 14,400
        # inner iterations / ~540 s on an 85k-cell contrast problem for both
        # velocity preconditioners (#624), and on the Spiegelman notch at
        # refinement 3, 983 velocity iterations per step and
        # DIVERGED_LINEAR_SOLVE against 58 for fgmres — raising the velocity
        # cap changes nothing (byte-identical residuals), so the failure is
        # inconsistency, not iteration count (#576). Managed, so an explicit
        # user ksp_type still wins.
        self._push_managed_option("ksp_type", "fgmres")

        self.petsc_options["pc_type"] = "fieldsplit"
        self.petsc_options["pc_fieldsplit_type"] = "schur"
        self.petsc_options["pc_fieldsplit_schur_fact_type"] = "full"     # diag is an alternative (quick/dirty)
        self.petsc_options["pc_fieldsplit_schur_precondition"] = "a11"   # despite what the docs say for saddle points

        self.petsc_options["pc_fieldsplit_diag_use_amat"] = None
        self.petsc_options["pc_fieldsplit_off_diag_use_amat"] = None
        # self.petsc_options["pc_use_amat"] = None                         # Using this puts more pressure on the inner solve

        p_name = "pressure" # pressureField.clean_name
        v_name = "velocity" # velocityField.clean_name

        # Pressure subsolve — flexible GMRES + GASM. (FGMRES is right-
        # preconditioned by construction; no need to set pc_side explicitly.)
        self.petsc_options[f"fieldsplit_{p_name}_ksp_type"] = "fgmres"
        self.petsc_options[f"fieldsplit_{p_name}_ksp_max_it"] = 200
        self.petsc_options[f"fieldsplit_{p_name}_ksp_rtol"]  = self._tolerance
        self.petsc_options[f"fieldsplit_{p_name}_pc_type"] = "gasm"
        # self.petsc_options[f"fieldsplit_{p_name}_pc_gasm_type"] = "basic"

        ## may be more robust but usually slower
        # self.petsc_options[f"fieldsplit_{p_name}_ksp_type"] = "fgmres"
        # self.petsc_options[f"fieldsplit_{p_name}_ksp_rtol"]  = self._tolerance * 0.1
        # self.petsc_options[f"fieldsplit_{p_name}_pc_type"] = "gamg"
        # self.petsc_options[f"fieldsplit_{p_name}_pc_gamg_type"] = "agg"
        # self.petsc_options[f"fieldsplit_{p_name}_pc_gamg_repartition"] = True

        # Velocity subsolve — flexible GMRES + GAMG.
        #
        # FGMRES (not CG/FCG) is the default to remain robust under non-stationary
        # preconditioning and weakly-indefinite coarse operators. The mg_levels
        # KSP is bounded but variable-iteration (mg_levels_ksp_converged_maxits)
        # so the GAMG application is non-linear; CG/FCG's residual recurrence
        # cannot accommodate this, and at scale (large parallel partitions, sharp
        # internal sources, free-slip Nitsche) PETSc reports DIVERGED_PC_FAILED
        # / indefinite matrix or GMRES residual-recursion mismatch. See issue
        # #147 for the spherical-Kramer benchmark on Gadi that drove this change;
        # gthyagi's validated FGMRES configuration completed at np=144,
        # cellsize=1/32 where CG/FCG and standard GMRES both failed.
        self.petsc_options[f"fieldsplit_{v_name}_ksp_type"] = "fgmres"
        self.petsc_options[f"fieldsplit_{v_name}_ksp_max_it"] = 200
        self.petsc_options[f"fieldsplit_{v_name}_ksp_rtol"]  = self._tolerance * 0.1
        # The velocity field carries mesh.dim components per node; say so, or
        # GAMG aggregates scalars. See multigrid_options._gamg_settings.
        self._pc_block_size = self.mesh.dim
        for key, value in multigrid_options.gamg_bundle(
                block_size=self._pc_block_size).settings.items():
            self._push_managed_option(f"fieldsplit_{v_name}_{key}", value)

        # Create this dict
        self.fields = {}
        self.fields[p_name] = self.p
        self.fields[v_name] = self.u

        # Some other setup

        self.mesh._equation_systems_register.append(self)
        self._rebuild_after_mesh_update = self._build

        self.essential_bcs = []

        self.natural_bcs = []
        self.bcs = self.essential_bcs
        self.boundary_conditions = False
        self._saddle_preconditioner = None
        self._petsc_use_pressure_nullspace = False
        self._petsc_velocity_nullspace_basis = ()
        self._stokes_nullspace = None
        self._stokes_nullspace_basis = ()
        self._velocity_rotation_nullspace = None

        # Construct strainrate tensor for future usage.
        # Grab gradients, and let's switch out to sympy.Matrix notation
        # immediately as it is probably cleaner for this.
        N = mesh.N

        ## sympy.Matrix - gradient tensors
        self._G = self.p.sym.jacobian(self.mesh.CoordinateSystem.N)

        # this attrib records if we need to re-setup
        self.is_setup = False

    def add_coupled_field(self, field, F0, F1=None, momentum_flux=None):
        r"""Solve an extra volume field together with velocity and pressure.

        The field :math:`c` (a scalar or vector ``MeshVariable`` on this mesh)
        gets its own weak-form equation, assembled in the same Newton system as
        Stokes,

        .. math::

            \int_\Omega \left( F_0 \, \psi + F_1 \cdot \nabla\psi \right) d\Omega = 0
            \quad \forall \psi ,

        with the PETSc sign convention (a Poisson equation has :math:`F_0 = -f`,
        :math:`F_1 = \kappa\nabla c`). ``F0`` and ``F1`` may depend on ``u``,
        ``p``, :math:`c` and their gradients; every Jacobian block between this
        field and the others is derived from them, and follows
        ``consistent_jacobian`` like the Stokes blocks. Without a boundary
        condition the field carries the natural one, :math:`F_1\cdot n = 0`.

        This is how a generalised continuum enters the momentum balance: a
        micromorphic plastic-strain field that gives a yield law its length
        scale, or a Cosserat micro-rotation whose skew stress
        (``momentum_flux``) is added to the momentum flux :math:`\sigma`.

        Parameters
        ----------
        field : MeshVariable
            The coupled unknown: scalar or vector, any degree and continuity.
        F0 : sympy expression or Matrix
            Pointwise residual, one entry per component of ``field``.
        F1 : sympy Matrix, optional
            Flux residual, shape ``(components, dim)``. ``None`` means zero.
        momentum_flux : sympy Matrix, optional
            A ``(dim, dim)`` stress added to the momentum flux :math:`F_1`.

        Returns
        -------
        MeshVariable
            ``field``.

        Examples
        --------
        A smoothed strain-rate invariant :math:`\chi - l^2 \nabla^2 \chi = \dot\varepsilon_{II}`
        solved in the same system as the flow::

            chi = uw.discretisation.MeshVariable("chi", mesh, 1, degree=1)
            stokes.add_coupled_field(
                chi, F0=chi.sym[0] - stokes.Unknowns.Einv2,
                F1=l**2 * chi.sym.jacobian(mesh.CoordinateSystem.N))
        """
        dim = self.mesh.dim
        if field.mesh is not self.mesh:
            raise ValueError(
                f"add_coupled_field(): {field.name} lives on a different mesh "
                f"from this solver")
        n_components = field.num_components
        if tuple(field.sym.shape) != (1, n_components):
            raise ValueError(
                f"add_coupled_field(): {field.name} must be a scalar or vector "
                f"variable (its symbol has shape {tuple(field.sym.shape)})")

        F0 = sympy.Matrix(sympy.Array(sympy.sympify(F0)).reshape(1, n_components))
        if F1 is not None:
            F1 = sympy.Matrix(sympy.Array(sympy.sympify(F1)).reshape(n_components, dim))
        if momentum_flux is not None:
            if not self._F1_carries_coupled_momentum_flux:
                raise NotImplementedError(
                    f"add_coupled_field(): {type(self).__name__} builds its own "
                    f"momentum flux, which does not include a coupled field's "
                    f"momentum_flux; it would be dropped. Use uw.systems.Stokes.")
            momentum_flux = sympy.Matrix(
                sympy.Array(sympy.sympify(momentum_flux)).reshape(dim, dim))

        if any(c.field is field for c in self._coupled_fields):
            raise ValueError(
                f"add_coupled_field(): {field.name} is already a coupled field "
                f"of this solver")
        field._solver_field_name = f"coupled_{field.clean_name}"
        self._coupled_fields.append(_CoupledField(field, F0, F1, momentum_flux))
        self.fields[field._solver_field_name] = field
        # A new DM field: the discretisation and the solver must be rebuilt.
        self.is_setup = False
        self._needs_function_rewire = True
        return field

    def _set_coupled_equation(self, field, F0, F1=None):
        """Replace a registered coupled field's equation in place (same field, same
        DM): its residual and Jacobian kernels are recompiled at the next solve if
        the expressions changed. Returns whether they did."""
        # the same normal form add_coupled_field stores, so an unchanged equation
        # compares equal and costs no rewire
        n_components = field.num_components
        F0 = sympy.Matrix(sympy.Array(sympy.sympify(F0)).reshape(1, n_components))
        if F1 is not None:
            F1 = sympy.Matrix(sympy.Array(sympy.sympify(F1)).reshape(
                n_components, self.mesh.dim))
        for k, coupled in enumerate(self._coupled_fields):
            if coupled.field is field:
                same_f1 = ((coupled.F1 is None) == (F1 is None)
                           and (F1 is None or coupled.F1 == F1))
                if coupled.F0 == F0 and same_f1:
                    return False
                self._coupled_fields[k] = coupled._replace(F0=F0, F1=F1)
                self._needs_function_rewire = True
                return True
        raise ValueError(f"{field.name} is not a coupled field of this solver")

    def remove_coupled_field(self, field):
        r"""Take a coupled field (and its boundary conditions) off this solver.

        The inverse of :meth:`add_coupled_field`: the field leaves the DM, its
        equation and Jacobian blocks are dropped, and the solver is rebuilt at the
        next solve. The ``MeshVariable`` itself is left as it is.

        Parameters
        ----------
        field : MeshVariable
            A field registered with :meth:`add_coupled_field`.
        """
        if not any(c.field is field for c in self._coupled_fields):
            raise ValueError(
                f"remove_coupled_field(): {field.name} is not a coupled field of "
                f"this solver")
        self._coupled_fields = [c for c in self._coupled_fields if c.field is not field]
        self._coupled_essential_bcs = [(f, bc) for f, bc in self._coupled_essential_bcs
                                       if f is not field]
        self.fields.pop(getattr(field, "_solver_field_name", None), None)
        # One field fewer in the DM: the discretisation and the solver are rebuilt.
        self.is_setup = False
        self._needs_function_rewire = True

    def add_coupled_dirichlet_bc(self, conds, boundary, field):
        r"""Fix the value of a coupled field on a boundary.

        Parameters
        ----------
        conds : float, sympy expression or sequence
            The prescribed value, one entry per component of ``field`` (``None``
            leaves a component free). Numbers are taken as non-dimensional.
        boundary : str
            Name of the boundary label.
        field : MeshVariable
            A field registered with :meth:`add_coupled_field`.

        Examples
        --------
        A Cosserat micro-rotation held at zero on a wall::

            stokes.add_coupled_dirichlet_bc(0.0, "Bottom", omega)
        """
        if not any(c.field is field for c in self._coupled_fields):
            raise ValueError(
                f"add_coupled_dirichlet_bc(): {field.name} is not a coupled field "
                f"of this solver; register it with add_coupled_field first")
        # add_condition parses and stores the condition; its field id is
        # resolved at discretisation, when the coupled field gets its DM id.
        # (-1: no velocity / pressure rescaling of numeric values.)
        self.add_condition(-1, "dirichlet", conds, boundary)
        self._coupled_essential_bcs.append((field, self.essential_bcs.pop()))
        self.is_setup = False

    def _coupled_momentum_flux(self):
        """The coupled fields' contribution to the momentum flux (zero without them)."""
        dim = self.mesh.dim
        flux = sympy.zeros(dim, dim)
        for coupled in self._coupled_fields:
            if coupled.momentum_flux is not None:
                flux = flux + coupled.momentum_flux
        return flux

    @staticmethod
    def _coupled_jacobian_block(f0, f1, values, gradient):
        r"""PETSc pointwise Jacobian of one row field against one column field.

        ``f0`` is the row residual (``Nf`` entries) and ``f1`` its flux
        (``Nf x dim``, or ``None``); the column field has component symbols
        ``values`` (``Ng``) and gradient symbols ``gradient`` (``Ng x dim``).
        Returns ``(G0, G1, G2, G3)`` in PETSc's flat layout

        * ``G0[fc, gc] = d f0[fc] / d c[gc]``
        * ``G1[fc*Ng + gc, dg] = d f0[fc] / d grad_c[gc, dg]``
        * ``G2[fc*Ng + gc, df] = d f1[fc, df] / d c[gc]``
        * ``G3[fc*Ng + gc, df*dim + dg] = d f1[fc, df] / d grad_c[gc, dg]``

        (see ``docs/developer/subsystems/petsc-jacobian-layout.md``), with a
        block that is identically zero returned as ``None`` so that it is
        registered as NULL rather than compiled.
        """
        f0 = sympy.Array(f0)
        f0 = f0.reshape(f0._loop_size)
        Nf = len(f0)
        Ng = len(values)
        dim = gradient.shape[1]

        G0 = sympy.zeros(Nf, Ng)
        G1 = sympy.zeros(Nf * Ng, dim)
        G2 = sympy.zeros(Nf * Ng, dim)
        G3 = sympy.zeros(Nf * Ng, dim * dim)
        for gc in range(Ng):
            d_value = diff_wrt_field(f0, values[gc])
            for fc in range(Nf):
                G0[fc, gc] = d_value[fc]
            for dg in range(dim):
                d_gradient = diff_wrt_field(f0, gradient[gc, dg])
                for fc in range(Nf):
                    G1[fc * Ng + gc, dg] = d_gradient[fc]
        if f1 is not None:
            f1 = sympy.Array(f1).reshape(Nf, dim)
            for gc in range(Ng):
                d_value = diff_wrt_field(f1, values[gc])
                for fc in range(Nf):
                    for df in range(dim):
                        G2[fc * Ng + gc, df] = d_value[fc, df]
                for dg in range(dim):
                    d_gradient = diff_wrt_field(f1, gradient[gc, dg])
                    for fc in range(Nf):
                        for df in range(dim):
                            G3[fc * Ng + gc, df * dim + dg] = d_gradient[fc, df]

        return tuple(None if G.is_zero_matrix else sympy.ImmutableMatrix(G)
                     for G in (G0, G1, G2, G3))

    def pressure_split(self, *, jumps, normals, tolerance=1e-10):
        r"""Lift prescribed pressure jumps on fitted triangle/tetrahedron facets.

        .. note::
           Experimental and opt-in. No convergence theorem is claimed. The
           split is built once from the mesh geometry and must be built again
           after the mesh geometry or topology changes; a solve warns when the
           geometry has changed since the split was built.

        Parameters
        ----------
        jumps : mapping
            Interface name to scalar :math:`[p]=p^+-p^-`. Each value is a
            SymPy expression, continuous scalar MeshVariable on this mesh,
            constant, or callable taking an ``(N, dim)`` coordinate array.
            Values are sampled at interface vertices and interpolated P1.
        normals : mapping
            Matching names to vectors pointing from the minus to plus side.
            Expressions, constant vectors and coordinate callables are accepted.
            These select the side orientation; the extracted sheet is normal
            to the fitted facets, with no tangential sheet-force extraction.
        tolerance : float
            Relative tolerance for jump compatibility around vertex-star cycles.

        Returns
        -------
        named tuple
            ``pressure_jump`` (:math:`p_J`), ``pressure_jump_field`` (DG P1),
            ``regular_force`` (DG P0), ``natural_datum``, ``physical_pressure``,
            ``pressure_jump_integral`` and ``checks``.

        Notes
        -----
        Call collectively, with the same interface names on every rank, before
        solving. Continuous P1 pressure represents :math:`q` in :math:`p=q+p_J`.
        Replace the prescribed normal sheet load :math:`[p]n\delta_\Gamma`
        by ``split.regular_force.sym`` added to any regular body force. Do not
        retain that sheet load. Add ``split.natural_datum`` to the original
        UW3 exterior natural datum on natural components; prescribed velocity
        needs no traction correction. Use ``split.physical_pressure`` for
        total-pressure diagnostics and include its lift integral in the gauge.

        Affine interface-fitted simplices and nondimensional data are required.
        Closed, boundary-to-boundary, finite and intersecting interfaces use
        the same nodal construction. Finite tips/rims and junction cycles must
        have compatible jumps; incompatible data are rejected collectively.
        Geometry cutting through cells and unknown flow-dependent jumps require
        additional interface discretisation/coupling and are not inferred here.
        This lifts a pressure discontinuity with continuous velocity, not slip.
        The lift is defined up to a continuous P1 field absorbed by q; no
        harmonic extension or convergence rate is assumed.

        References
        ----------
        Chang and Kwak (2009), "Extraction method for Stokes Flow with jumps
        in the pressure", https://arxiv.org/abs/0911.4769, Sections 2--3.
        Their extraction principle motivates this API; its vertex-star DG P1
        lift differs from their harmonic extension and CR discretisation.
        """
        from underworld3.utilities._pressure_split import _create_pressure_split
        return _create_pressure_split(self, jumps, normals, tolerance)

    def cylindrical_pressure_lifting(self, *, interface, outer,
                                     wavenumber, amplitude, quadrature_points):
        r"""Construct an exact-circle pressure lift and moment-equivalent force.

        .. note::
           Experimental and opt-in. No stability or convergence theorem is
           claimed for this construction; convergence studies against analytic
           annulus solutions are still to be recorded in this repository.

        Parameters
        ----------
        interface, outer : str
            Boundary names of the fitted circular sheet and the outer wall.
            Their circles are the ones the mesh declares
            (:meth:`~underworld3.discretisation.Mesh.analytic_surface`), centred
            at the origin, with the outer radius larger. A boundary the mesh
            does not declare as such a circle is refused.
        wavenumber : int
            Azimuthal cosine mode of the prescribed radial sheet load.
        amplitude : float
            Sheet amplitude in :math:`f=-A\cos(n\theta)e_r\delta(r-R)`.
        quadrature_points : int
            Points per direction in circular-cut quadrature.

        Returns
        -------
        named tuple
            ``pressure_jump``, ``regular_force`` (DG P2 MeshVariable),
            ``natural_datum``, ``pressure_jump_integral`` and ``checks``.
            Reconstruct physical pressure as :math:`p=q+p_J`. Assign the
            force and register ``natural_datum`` on the natural outer-wall
            components. This term is :math:`-p_J\Gamma` and does not vanish on
            outer chords. Fully prescribed velocity has zero test trace, so
            no outer natural datum is registered for zero-slip walls.

        Notes
        -----
        Only nondimensional mesh coordinates, fields and input scalars are
        supported; active reference-unit scaling is unsupported.

        Explicitly selected correction for affine 2D P2/continuous-P1 annuli,
        constant viscosity and a fitted circular sheet. No analytical Stokes
        solution enters construction. Call collectively on every rank.

        References
        ----------
        K. S. Chang and D. Y. Kwak (2009), "Extraction method for Stokes
        Flow with jumps in the pressure", arXiv:0911.4769,
        https://arxiv.org/abs/0911.4769, Section 2, equations (4)-(6).
        The pressure split motivates this method. The radial lift, circular-cut
        load integration and outer-chord natural datum are UW3 adaptations,
        not the paper's harmonic-extension/CR scheme.
        """
        from underworld3.utilities._cylindrical_pressure import _create_circular_pressure_lift
        from underworld3.utilities._cylindrical_dirichlet import _declared_circle_radius
        if self.u.degree != 2 or not self.u.continuous or self.p.degree != 1 or not self.p.continuous:
            raise ValueError("Circular pressure lifting requires continuous P2/P1 fields.")
        interface_radius = _declared_circle_radius(self.mesh, interface)
        outer_radius = _declared_circle_radius(self.mesh, outer)
        return _create_circular_pressure_lift(self.mesh, interface_radius, outer_radius,
                                             wavenumber, amplitude, quadrature_points)

    def add_cylindrical_wall_transfer(self, *, boundary, sign,
                                      viscosity, pressure_jump, quadrature):
        r"""Register lagged free-slip transfer to a physical circular wall.

        .. note::
           Experimental and opt-in. No stability or convergence theorem is
           claimed for this construction; convergence studies against analytic
           annulus solutions are still to be recorded in this repository.

        Parameters
        ----------
        boundary : str
            Complete exterior circular boundary label. Its circle is the one
            the mesh declares
            (:meth:`~underworld3.discretisation.Mesh.analytic_surface`),
            centred at the origin; a boundary the mesh does not declare as
            such a circle is refused.
        sign : int
            Domain-outward normal orientation: -1 inner, +1 outer.
        viscosity : float
            Positive constant viscosity, matching the constitutive model.
        pressure_jump : scalar expression or scalar P1 MeshVariable
            Known pressure lift in :math:`p=q+p_J`; pass zero without splitting.
            Accepts the coordinate expression from cylindrical_pressure_lifting
            or the DG P1 field from pressure_split. Cell-side values are used
            for discontinuous fields; no analytical Stokes state is required.
        quadrature : int
            Gauss points per boundary edge, at least three.

        Returns
        -------
        object
            Wall handle for :meth:`solve_cylindrical_wall_updates`.

        Notes
        -----
        Requires nondimensional continuous P2 velocity/P1 regular pressure on
        affine triangles. Replaces ordinary free-slip registration on this wall.
        Registers a rotated normal datum and a tangential natural datum, then
        updates them from numerical cell gradients/Hessians: the normal shift
        is :math:`-s(R-r)\partial_r u_r`, the shear shift
        :math:`-(R-r)\partial_r\sigma_{r\theta}`. Polygon-facet loads preserve
        tangential P2 nodal moments, zero net flux and zero rotation torque.
        The method does not recover boundary traction or compute topography.

        References
        ----------
        Atallah, Canuto and Scovazzi (2020), CMAME 372, 113341,
        https://doi.org/10.1016/j.cma.2020.113341, Section 2.2, equations
        (8)--(13), motivates Taylor transfer. This strong, lagged mixed-slip
        adaptation is not their Nitsche method; no convergence theorem is
        claimed. Check physical-circle residuals in the solve history.
        """
        from underworld3.utilities._cylindrical_wall import _add_cylindrical_wall_transfer
        return _add_cylindrical_wall_transfer(self, boundary=boundary,
            sign=sign, viscosity=viscosity, pressure_jump=pressure_jump,
            quadrature=quadrature)

    def solve_cylindrical_wall_updates(self, *, walls, updates):
        """Solve with lagged free-slip conditions on both physical circles.

        .. note::
           Experimental and opt-in. No stability or convergence theorem is
           claimed for this construction; convergence studies against analytic
           annulus solutions are still to be recorded in this repository.

        Parameters
        ----------
        walls : mapping
            Names to this system's inner and outer wall handles.
        updates : int
            Nonnegative update count; performs ``updates + 1`` Stokes solves.

        Returns
        -------
        list of dict
            Solver verdict, pressure gauge, update changes and true-circle
            normal-velocity/shear-stress RMS after every solve. The iteration
            count is explicit, not a convergence guarantee.

        Notes
        -----
        Enable ``petsc_use_pressure_nullspace`` before solving. Existing rotated
        solver settings are retained. No analytical solution enters the updates.

        If the mesh coordinates moved since the walls were registered, each
        wall's geometry is built again from the circle the mesh declares and
        its lagged datum restarts from zero; if the move released the
        declaration (:meth:`~underworld3.discretisation.Mesh.deform`, a direct
        coordinate write), the solve is refused with the reason.
        """
        from underworld3.utilities._cylindrical_wall import _solve_with_wall_updates
        return _solve_with_wall_updates(self, walls, updates)

    def add_cylindrical_zero_slip_transfer(self, *, boundary, sign, quadrature):
        r"""Register a full-vector zero-slip datum shifted to a physical circle.

        .. note::
           Experimental and opt-in. No stability or convergence theorem is
           claimed for this construction; convergence studies against analytic
           annulus solutions are still to be recorded in this repository.

        Parameters
        ----------
        boundary : str
            Complete exterior circular boundary label. Its circle is the one
            the mesh declares
            (:meth:`~underworld3.discretisation.Mesh.analytic_surface`),
            centred at the origin; a boundary the mesh does not declare as
            such a circle is refused.
        sign : int
            Domain-outward orientation: -1 inner, +1 outer.
        quadrature : int
            Gauss points per edge for physical-circle audits, at least three.

        Returns
        -------
        object
            Handle for :meth:`solve_cylindrical_zero_slip_updates`.

        Notes
        -----
        Requires nondimensional affine triangles with continuous P2/P1 fields.
        Replaces ordinary zero-slip registration on this wall. The lagged
        essential datum is the complete P2 continuation
        :math:`u_h(x)-u_h(Rx/|x|)`. Both walls receive one joint zero-flux
        projection; vertex constraints remain zero. Pressure splitting is
        independent and needs no exterior traction datum on zero-slip walls.

        References
        ----------
        Ruas (2019), CAMWA 77(6), 1756--1769,
        https://doi.org/10.1016/j.camwa.2018.05.029, Sections 2/4, equations
        (29)--(30), provides a true-boundary trial-constraint precedent.
        Atallah et al. (2020), https://doi.org/10.1016/j.cma.2020.113341,
        Section 2.2, motivates the Taylor shift. The lagged symmetric-stress
        scheme and joint flux projection are adaptations, not their theorems.
        """
        from underworld3.utilities._cylindrical_dirichlet import _add_cylindrical_zero_slip_transfer
        return _add_cylindrical_zero_slip_transfer(self, boundary=boundary,
            sign=sign, quadrature=quadrature)

    def solve_cylindrical_zero_slip_updates(self, *, walls, updates):
        """Solve with jointly flux-compatible shifted zero-slip data.

        .. note::
           Experimental and opt-in. No stability or convergence theorem is
           claimed for this construction; convergence studies against analytic
           annulus solutions are still to be recorded in this repository.

        Parameters
        ----------
        walls : mapping
            Names to this system's inner and outer zero-slip wall handles.
        updates : int
            Nonnegative update count; performs ``updates + 1`` standard solves.

        Returns
        -------
        list of dict
            Solver verdict, joint flux projection, update changes and true-circle
            full-velocity residuals. Inspect these for fixed-point convergence.

        Notes
        -----
        Enable ``petsc_use_pressure_nullspace`` before solving. No rotated
        constraints, torque correction, pressure or traction recovery is added.

        If the mesh coordinates moved since the walls were registered, each
        wall's geometry is built again from the circle the mesh declares and
        its lagged datum restarts from zero; if the move released the
        declaration (:meth:`~underworld3.discretisation.Mesh.deform`, a direct
        coordinate write), the solve is refused with the reason.
        """
        from underworld3.utilities._cylindrical_dirichlet import _solve_cylindrical_zero_slip_updates
        return _solve_cylindrical_zero_slip_updates(self, walls=walls, updates=updates)

    def add_nitsche_bc(self, conds=None, boundary=None, direction=None, normal=None,
                       gamma=12.5, theta=1, mask=None, local_h=True, g=None):
        r"""Add Nitsche weak enforcement of a velocity constraint along a direction.

        Nitsche's method provides a variationally consistent alternative to
        penalty-based free-slip that is less sensitive to the penalty magnitude
        and gives optimal convergence rates.

        By default, constrains the normal velocity component
        :math:`\mathbf{u} \cdot \mathbf{n} = \mathrm{conds}` (free-slip when
        ``conds`` is zero). When *direction* is provided, constrains
        :math:`\mathbf{u} \cdot \mathbf{d} = \mathrm{conds}` along that
        direction instead.

        The method constructs boundary residuals and Jacobians for:

        - Penalty/stabilisation: :math:`(\gamma \mu / h)(\mathbf{u} \cdot \mathbf{d} - g) \, \mathbf{d}`
        - Consistency: :math:`-(\boldsymbol{\sigma} \cdot \mathbf{n} \cdot \mathbf{d}) \, \mathbf{d}`
          (boundary traction projected onto constraint direction)
        - Symmetry: :math:`-\theta \mu` adjoint consistency term
        - Pressure: :math:`p \, (\mathbf{n} \cdot \mathbf{d}) \, \mathbf{d}` on velocity
          and :math:`-(\mathbf{n} \cdot \mathbf{d})(\mathbf{u} \cdot \mathbf{d} - g)` on pressure.
          The volume terms are :math:`-p \, \nabla \cdot \mathbf{v}` in the momentum
          rows and :math:`+q \, \nabla \cdot \mathbf{u}` in the continuity rows, and
          the two wall terms are in the same relation.

        Parameters
        ----------
        conds : sympy expression or float, optional
            Prescribed velocity along the constraint direction. Default
            ``None`` means zero (:math:`\mathbf{u} \cdot \mathbf{d} = 0`).
        boundary : str
            Boundary label (e.g., ``"Upper"``, ``"Lower"``).
        direction : sympy.Matrix or list, optional
            Constraint direction vector. Default ``None`` uses the boundary
            surface normal (free-slip). Can be spatially varying (e.g.,
            a fault orientation field).
        normal : sympy.Matrix or list, optional
            Boundary unit normal used in the Nitsche consistency, symmetry,
            and pressure-coupling terms. Default ``None`` uses the per-boundary,
            deformation-tracking ``mesh.boundary_normal(boundary)``.
        gamma : float, default=12.5
            Dimensionless stabilisation parameter. Typical values 5--20
            for P2 elements. The penalty is ``gamma*mu/h``, so this is
            calibrated against the definition of ``h``: it was 10.0 while
            ``h`` came from a kd-tree of neighbouring centroids, and moved
            with ``mesh.cell_size()`` becoming PETSc's ``volume**(1/dim)``
            (#694).
        theta : {-1, 0, 1}, default=1
            Symmetry parameter:
             1: symmetric (default — optimal convergence and solver efficiency)
             0: incomplete (no symmetry term)
            -1: skew-symmetric (unconditionally stable but slower convergence)
        mask : sympy expression, optional
            Element-wise mask for one-sided application on internal
            boundaries. Use a DG MeshVariable that is 1 on the active
            side and 0 on the inactive side. The mask multiplies all
            Nitsche terms so that only the active-side cell contributes.
        local_h : bool, default=True
            Scale the penalty term :math:`\gamma\mu/h` by a **local**,
            per-cell mesh size (:meth:`Mesh.cell_size`, deformation- and
            adaptation-tracking) rather than the single **global** minimum
            cell size (:meth:`Mesh.get_min_radius`). On a non-uniform or
            adaptive mesh the local size scales the stabilisation correctly
            on every facet. Set ``False`` to restore the legacy global-h
            behaviour exactly.

            Since #694 both read the same quantity, PETSc's
            :math:`\mathrm{volume}^{1/d}`, so this flag is now a choice between
            the **local** cell and the **global minimum** and nothing else: on a
            uniform mesh the two coincide exactly, for simplices as well as
            tensor cells. They did not before — ``cell_size`` was a vertex-RMS
            about the centroid and differed from ``get_min_radius`` by
            :math:`\sqrt{2}` on simplices — so the flag silently rescaled the
            penalty :math:`\gamma\mu/h` by cell type, which is how #734
            happened. See ``tests/test_0010_cell_size_geometry.py``.
        g : sympy expression or float, optional
            Deprecated keyword alias for ``conds`` (one DeprecationWarning).

        Examples
        --------
        >>> # Free-slip (u.n = 0)
        >>> stokes.add_nitsche_bc(0.0, "Upper", gamma=10)

        >>> # Prescribed normal inflow
        >>> stokes.add_nitsche_bc(1.0, "Left", gamma=10)

        >>> # Constrain along a specific direction (e.g. fault normal)
        >>> fault_normal = sympy.Matrix([0.6, 0.8])
        >>> stokes.add_nitsche_bc(0.0, "Fault", direction=fault_normal, gamma=10)

        Notes
        -----
        The legacy boundary-first call ``add_nitsche_bc(boundary, g=...)`` is
        detected conservatively (first positional argument a string while the
        second is not — a BC datum is never a string) and shimmed with one
        DeprecationWarning; see :meth:`_value_first_bc_args`.

        Warnings
        --------
        This method is for **exterior** boundaries only. On internal
        boundaries (e.g., ``"Internal"`` from ``AnnulusInternalBoundary``),
        the consistency terms cancel between the two adjacent cells,
        producing worse results than no constraint. Use the penalty
        approach (``add_natural_bc``) for internal boundary constraints.

        References
        ----------
        Sime & Wilson (2020), arXiv:2001.10639 — Nitsche free-slip for geodynamics.
        PETSc ``snes/tutorials/ex62.c`` — Nitsche Stokes implementation.
        """
        import sympy
        from collections import namedtuple

        conds, boundary = self._value_first_bc_args(
            "add_nitsche_bc", conds, boundary, alias=g)
        g = conds
        self._check_a_scalar_wall_datum(g, boundary, "add_nitsche_bc")

        self.is_setup = False

        mesh = self.mesh
        dim = mesh.dim

        # Surface normal components. By default use this boundary's OWN
        # deformation-tracking facet normal (assembled from only this
        # boundary's faces, so a corner shared with another boundary is not
        # averaged across the discontinuity, and a deformed surface is
        # followed correctly). The legacy global mesh.Gamma_P1 point-evaluates
        # petsc_n and stays radial on a deformed surface — see
        # Mesh.boundary_normal.
        if normal is not None:
            if isinstance(normal, sympy.MatrixBase):
                n = [normal[i] for i in range(dim)]
            else:
                n = list(normal)
        else:
            bnorm = mesh.boundary_normal(boundary)
            n = [bnorm[i] for i in range(dim)]

        # Constraint direction: defaults to surface normal
        if direction is not None:
            if isinstance(direction, sympy.MatrixBase):
                d = [direction[i] for i in range(dim)]
            else:
                d = list(direction)
        else:
            d = n  # free-slip: constrain along surface normal

        # Velocity and pressure symbols
        u = self.u.sym   # Matrix (dim, 1)
        p_sym = self.p.sym[0]  # scalar

        # Constraint residual: c = u.d - g
        u_dot_d = sum(u[i] * d[i] for i in range(dim))
        if g is None:
            g = sympy.Integer(0)
        constraint = u_dot_d - g

        # n.d — how much of the constraint direction is normal to the surface
        # Controls pressure coupling (vanishes when d is purely tangential)
        # Use Abs to ensure sign-consistent pressure coupling regardless
        # of whether PETSc face normal points inward or outward
        n_dot_d = sum(n[i] * d[i] for i in range(dim))
        # n_dot_d is always positive when n = d (it's |n|²),
        # so sign of PETSc face normal doesn't affect this term

        # Mesh size for the penalty term (gamma*mu/h). Default: a LOCAL,
        # per-cell characteristic size (mesh.cell_size()), so the Nitsche
        # stabilisation is correctly scaled on every facet of a non-uniform
        # or adaptively-refined mesh — the boundary kernel sees the adjacent
        # cell's size. The field tracks mesh deformation/adaptation. Set
        # local_h=False to restore the legacy single global-minimum scalar
        # (mesh.get_min_radius()).
        #
        # Since #694 both read PETSc's volume**(1/dim), so this is a choice
        # between the LOCAL cell and the GLOBAL minimum and nothing else -- on a
        # uniform mesh they coincide exactly, simplices included. Before #694
        # cell_size was a vertex-RMS about the centroid and differed from
        # get_min_radius by sqrt(2) on simplices, so the flag silently rescaled
        # gamma*mu/h by cell type (see #734 and
        # tests/test_0010_cell_size_geometry.py).
        if local_h:
            h_sym = mesh.cell_size()
        else:
            h_sym = uw.function.expression(
                r"h_{\mathrm{Nitsche}}",
                mesh.get_min_radius(),
                "Nitsche mesh size parameter (global)",
            ).sym

        def _nitsche_terms():
            # Penalty scale from the constitutive model: use K (the stiffness /
            # preconditioner scale) rather than .viscosity — for the transverse-
            # isotropic models .viscosity reports the yield-limited WEAK-PLANE
            # eta_1 (issue #463), which would under-scale the penalty; K is the
            # bulk eta_0 there and identical to .viscosity for isotropic models.
            mu = self.constitutive_model.K

            # Constitutive flux (stress tensor), with the VE history when the
            # model is elastic. K and the flux are read when the terms are
            # built, which the solver repeats when it builds its pointwise
            # functions (_refresh_nitsche_terms): the boundary then reads the
            # model the volume reads (not a grad-div penalty or DEVSS term). A
            # viscoelastic model is elastic only once its step is set, which a
            # solve does after this call (#1391).
            flux = self._constitutive_model.flux  # dim x dim Matrix

            # Traction projected onto constraint direction:
            # t_d = (σ·n)·d = sum_{ij} flux[i,j] * n[j] * d[i]
            t_d = sum(
                flux[i, j] * n[j] * d[i]
                for i in range(dim) for j in range(dim)
            )

            # f0_bd: velocity boundary residual (value term)
            # = penalty + consistency + pressure flux
            f0_components = []
            for c in range(dim):
                f0_c = (gamma * mu / h_sym) * constraint * d[c]    # penalty
                f0_c -= t_d * d[c]                                   # consistency
                f0_c += p_sym * n_dot_d * d[c]                       # pressure flux
                f0_components.append(f0_c)

            fn_f = sympy.Matrix(f0_components).as_immutable()

            # f1_bd: velocity boundary residual (gradient term) — symmetry
            fn_F = None
            if theta != 0:
                f1_components = sympy.zeros(dim, dim)
                for c in range(dim):
                    for dd in range(dim):
                        f1_components[c, dd] = -theta * mu * (
                            n[dd] * constraint * d[c] + d[c] * constraint * n[dd]
                        )
                fn_F = sympy.Matrix(f1_components).as_immutable()

            # fn_p: continuity-row boundary residual, -(n.d)(u.d - g).
            # Its sign pairs it with the pressure flux in f0 as the volume terms are
            # paired (-p div(v) in the momentum rows, +q div(u) in the continuity
            # rows). For free slip (d = n, g = 0) the continuity residual summed
            # over the pressure unknowns is then the flux through the other walls,
            # whatever the velocity.
            # Vanishes when constraint direction is purely tangential
            fn_p = sympy.Matrix([-n_dot_d * constraint]).as_immutable()

            # Apply mask for one-sided internal boundary application
            if mask is not None:
                if hasattr(mask, 'sym'):
                    mask_expr = mask.sym[0, 0]
                else:
                    mask_expr = mask
                fn_f = (fn_f * mask_expr).as_immutable()
                if fn_F is not None:
                    fn_F = (fn_F * mask_expr).as_immutable()
                fn_p = (fn_p * mask_expr).as_immutable()

            return fn_f, fn_F, fn_p

        fn_f, fn_F, fn_p = _nitsche_terms()

        # Create the NaturalBC with all terms populated
        BC = namedtuple('NaturalBC', [
            'f_id', 'components', 'fn_f', 'fn_F', 'fn_p',
            'boundary', 'boundary_label_val', 'type', 'PETScID', 'fns',
        ])

        import numpy as np
        components = np.arange(dim, dtype=PETSc.IntType)

        self.natural_bcs.append(BC(
            0, components, fn_f, fn_F, fn_p,
            boundary, -1, "nitsche", -1, {"nitsche_terms": _nitsche_terms},
        ))

    # TODO(DESIGN): _setup_history_terms is solver-specific (vector unknowns,
    # SemiLagrangian machinery), not generic — revisit its placement when the
    # solver-class unification (worklist D-23..D-28) is taken up.
    def _setup_history_terms(self):
        self.Unknowns.DuDt = uw.systems.ddt.SemiLagrangian(
                    self.mesh,
                    self.u.sym,
                    self.u.sym,
                    vtype=uw.VarType.VECTOR,
                    degree=self.u.degree,
                    continuous=self.u.continuous,
                    varsymbol=self.u.symbol,
                    verbose=self.verbose,
                    bcs=self.essential_bcs,
                    order=self._order,
                    smoothing=0.0,
                )

        # we will not have a valid constutituve model
        # at this point, so the flux term is empty and
        # will have to be filled later.

        self.Unknowns.DFDt = uw.systems.ddt.SemiLagrangian(
            self.mesh,
            sympy.Matrix.zeros(self.mesh.dim, self.mesh.dim),
            self.u.sym,
            vtype=uw.VarType.SYM_TENSOR,
            degree=self.u.degree - 1,
            continuous=True,
            varsymbol=rf"{{F[ {self.u.symbol} ] }}",
            verbose=self.verbose,
            bcs=None,
            order=self._order,
            smoothing=0.0,
        )

    @property
    def tolerance(self):
        """
        Solver convergence tolerance for the Stokes saddle-point system.

        Setting it configures the PETSc tolerances of the coupled
        velocity-pressure Schur-fieldsplit solve. The keys fall into two
        ownership classes (#483):

        **OWNED** — re-asserted before every solve, *unless you set the key
        explicitly, after which your value is honoured* (the same latch that
        makes ``snes_max_it`` reachable):

        - ``snes_rtol`` = ``tolerance``
        - ``ksp_atol``  = ``tolerance * 1e-6``

        **DERIVED at set time** — written once when you assign ``tolerance``
        (the class table ``_TOLERANCE_DERIVED_KEYS``), then yours to override:

        - ``fieldsplit_pressure_ksp_rtol`` = ``tolerance * 0.1``
        - ``fieldsplit_velocity_ksp_rtol`` = ``tolerance * 0.033``

        Also enables Eisenstat-Walker adaptive tolerance (``snes_ksp_ew``),
        which re-picks the outer ``ksp_rtol`` every Newton step — so to steer
        the linear solve via ``ksp_rtol`` you must first switch
        ``snes_ksp_ew`` off.

        Returns
        -------
        float
            Current solver tolerance.

        Examples
        --------
        >>> stokes.tolerance = 1e-6  # Tighter convergence
        >>> stokes.solve()
        """
        return self._tolerance

    #: Inner-solve tolerance margins, as a fraction of the outer tolerance. The inner
    #: solves are deliberately inexact (Citcom; Moresi & Solomatov 1995) — which is why
    #: the sub-blocks are flexible Krylov methods — but the inexactness must stay well
    #: BELOW the tolerance demanded of the outer solve. These factors are that margin.
    #: Their existence is principled; their size is inherited convention, so they are
    #: DEFAULTS a user may override rather than values this property owns outright.
    #: Subclasses declare their own table (Stokes_Constrained derives the outer
    #: ksp_rtol and the Eisenstat-Walker pins instead — a real design difference:
    #: EW pinning owns its outer accuracy). `_INNER_RTOL_MARGIN` is the
    #: historical name for this class's table, kept as an alias.
    _TOLERANCE_DERIVED_KEYS = {"fieldsplit_pressure_ksp_rtol": 0.1,
                               "fieldsplit_velocity_ksp_rtol": 0.033}
    _INNER_RTOL_MARGIN = _TOLERANCE_DERIVED_KEYS

    @tolerance.setter
    def tolerance(self, value):
        self._tolerance = value
        self.petsc_options["snes_rtol"] = self._tolerance
        self.petsc_options["snes_ksp_ew"] = None
        self.petsc_options["snes_ksp_ew_version"] = 3

        self.petsc_options["ksp_atol"]  = self._tolerance * 1.0e-6

        # Setting the tolerance re-derives the margins from it — that is this
        # property's job, and a user who changes the tolerance expects it. What must NOT
        # happen is `solve()` re-deriving them on every call: it did (pyx `solve()`
        # round-trips `self.tolerance` immediately before `setFromOptions()`), which
        # overwrote any user value between it being set and PETSc reading it and made
        # both documented options silently unreachable (#477). `solve()` now re-asserts
        # only the outer keys, via `_reassert_outer_tolerances`.
        self._derive_tolerance_margins()

    def _derive_tolerance_margins(self):
        """Write this class's DERIVED tolerance keys from the current tolerance.

        One mechanism, two tables: each saddle-point class declares
        ``_TOLERANCE_DERIVED_KEYS`` ({option key: margin factor}) and this
        method applies it. Derivation happens at SET time only — a user who
        overrides a derived key afterwards keeps it (#477/#483); `solve()`
        never re-derives these.
        """
        for key, margin in self._TOLERANCE_DERIVED_KEYS.items():
            self.petsc_options[key] = self._tolerance * margin

    def _resolve_owned_option(self, key, default):
        """The value this solve should push for an option the solver OWNS,
        honouring a user-set value.

        ``solve()`` re-pushes the owned keys before every solve, so the
        resolver has to tell its OWN previous push from a value the user set —
        otherwise the first solve makes the option permanently unreachable
        (the #477 failure shape; ruling D18, generalised for #483). Call once
        per key, before this solve pushes anything.
        """
        pushed = self._owned_option_pushes.get(key)
        user = self._owned_option_user.get(key)
        if not self.petsc_options.hasName(key):
            # The key is gone from the options DB, so any value latched from a
            # previous solve is gone with it. Without this the latch outlives
            # the option: set snes_max_it=200, delete it, and the next solve
            # correctly uses the default — but the one after that reads back
            # OUR push of the default, finds `current == pushed`, falls through
            # to the latched 200 and resurrects it (#490).
            self._owned_option_user.pop(key, None)
            return default

        try:
            current = type(default)(self.petsc_options.getString(key))
        except Exception:
            # The stored value will not convert to the option's type: a user who
            # wrote `snes_max_it = "lots"`, or a key set as a bare flag and so
            # holding None. Neither is a number this solve can use, so it takes
            # its own default and leaves the value in the DB for PETSc to object
            # to in its own terms (Charter: say what is swallowed and why).
            return default

        if pushed is None or current != pushed:
            # Never pushed by us, or the user has moved it since. Latch: from here on
            # the option is theirs, because the next solve will read back OUR push of
            # THEIR value and would otherwise mistake it for our own default.
            self._owned_option_user[key] = current
            return current

        if user is not None:
            return user

        return default

    def _push_owned_option(self, key, value):
        """Push an owned option and remember what was pushed, so a later solve
        can tell this solver's own value apart from a user override."""
        self.petsc_options.setValue(key, value)
        self._owned_option_pushes[key] = value

    def _resolve_snes_max_it(self, default):
        """The nonlinear iteration cap for this solve, honouring a user-set
        ``snes_max_it`` (see ``_resolve_owned_option`` for the mechanism)."""
        return self._resolve_owned_option("snes_max_it", int(default))

    def _push_snes_max_it(self, value):
        self._push_owned_option("snes_max_it", int(value))

    def _rotated_max_it(self):
        """The rotated loop's cap through the owned-option record: resolved as
        the standard path resolves it, then pushed, so that the record reads a
        later user value correctly on either path (#920)."""
        cap = self._resolve_snes_max_it(50)
        self._push_snes_max_it(cap)
        return cap

    def _rotated_tolerances(self):
        """The rotated loop's ``(rtol, atol, stol)`` (#924): ``snes_rtol`` through the
        owned-option record, as ``_rotated_max_it`` takes the cap, since a rotated solve
        returns before ``_reassert_outer_tolerances``; a user-set ``snes_atol`` or
        ``snes_stol``, else the loop's own 1e-11 and 1e-8."""
        rtol = self._resolve_owned_option("snes_rtol", float(self._tolerance))
        self._push_owned_option("snes_rtol", rtol)
        return (rtol, self._rotated_tolerance_key("snes_atol", 1.0e-11),
                self._rotated_tolerance_key("snes_stol", 1.0e-8))

    def _reassert_outer_tolerances(self):
        """Re-push the OUTER tolerance keys before a solve, leaving the inner margins be.

        `solve()` may have changed `snes_max_it` and the SNES type for a Picard warm-up,
        so the outer settings are re-asserted before the real solve. The keys are OWNED
        (re-pushed each solve) but ownership is polite: a user who explicitly sets
        `snes_rtol` or `ksp_atol` is honoured from then on — before #483 both were
        silently discarded here every solve, the worst of the reachability middle
        grounds (documented as settable, actually owned). The sub-block rtols are
        deliberately excluded: they belong to whoever set them last, which may be the
        user (#477). Overwriting them here is what made them unsettable."""
        for key, derived in (("snes_rtol", float(self._tolerance)),
                             ("ksp_atol", float(self._tolerance) * 1.0e-6)):
            self._push_owned_option(key, self._resolve_owned_option(key, derived))
        # The Eisenstat-Walker flags are NOT re-asserted here. solve() never changes
        # them, so they stay in the options DB from the `tolerance` setter and
        # setFromOptions picks them up regardless — while re-asserting would make
        # `snes_ksp_ew` impossible to switch OFF, which is the same defect as #477 on a
        # knob that matters: EW re-picks the outer KSP rtol every Newton step and
        # OVERRIDES ksp_rtol, so "how hard is the linear solve actually being asked to
        # work" is not answerable without being able to disable it.


    @property
    def strategy(self):
        """
        What this solve should optimise for — the named intent over the
        multigrid smoother's measured regimes.

        - ``"default"``, ``"robust"``: ``gmres``/4 smoothing. Survives an operator a
          stationary smoother stalls on: Spiegelman notch (:math:`\eta` contrast
          1e26, 4 levels) per-V-cycle contraction 0.56 against richardson's 0.75, the
          margin growing with depth; transversely isotropic rotated annulus 11
          velocity iterations down to 5.
        - ``"fast"``: ``richardson``/3 smoothing. Cheaper per cycle and quicker where
          the operator is benign — on a linear, symmetric annulus at
          :math:`\eta` contrast 1e6 it beats ``"robust"`` on wall clock at every
          hierarchy depth tested (x1.16, x1.30, x1.82 at 2, 3, 4 levels) while taking
          more iterations. It gives up the regime ``"robust"`` exists for, so it is
          an opt-in.
        - ``"bulletproof"``: ``gmres``/8 smoothing preconditioned by **additive
          Schwarz**, whose subdomain solves invert the local coupling directly rather
          than relying on the operator being close to symmetric or elliptic. Slower
          per sweep, and it exists to take the linear solve OFF the list of suspects.
          When a run misbehaves and the solver, the transport scheme and the mesh
          resolution are all candidates, run it again under ``"bulletproof"``: if the
          answer is unchanged, the fault is not in the linear algebra. Measured on
          creeping Oldroyd-B past a confined cylinder (Wi 0.4, three levels), where
          ``"robust"`` spent 26947 s on one step and reached a drag of -4642 while
          ``"bulletproof"`` took 115 s and stayed finite — and produced the same
          wrong drag as every other smoother, which is what identified the real fault
          as the under-resolved elastic layer rather than the solve.

        ``"default"`` is ``"robust"``: the failure it avoids is worse than the cost it
        carries, and it carries that cost exactly where the problem is easy.

        Setting this property also resets the fieldsplit / Schur / pressure sub-solve
        configuration to the framework defaults. It does **not** write the velocity
        block's preconditioner directly — that is applied later, from
        :mod:`underworld3.utilities.multigrid_options`, which is the single writer of
        those options; this property selects which variant it applies. Values written
        by hand into :attr:`petsc_options` are respected and not overwritten.

        Returns
        -------
        str
            Current strategy name.

        The value returned is the strategy name (it compares and formats as the
        plain string) and additionally reports the preconditioner it resolved to
        when displayed::

            >>> stokes.strategy
            'default' — geometric multigrid (3 levels), full cycle,
                        smoother gmresx4 + sor, coarse redundant/lu

        See Also
        --------
        preconditioner : which multigrid FAMILY to use (geometric, algebraic, auto).
        preconditioner_settings : the same information as a dict, for assertions.
        """
        settings = self.preconditioner_settings
        if not settings or not self._pc_resolved:
            summary = "not resolved yet — configured at the first solve"
            if settings:
                summary += (f" (framework defaults in place: "
                            f"{multigrid_options.describe(settings)})")
        else:
            levels = len(getattr(self.mesh, "dm_hierarchy", []) or []) or None
            summary = multigrid_options.describe(
                settings, levels=levels,
                overridden=self._user_overridden_pc_options)
        return _StrategyName(self._strategy, summary)

    @strategy.setter
    def strategy(self, value):
        if value not in ("default", "robust", "fast", "bulletproof"):
            raise ValueError(
                f"Unknown solver strategy {value!r}: "
                "expected 'default', 'robust', 'fast', or 'bulletproof'."
            )
        # 'fast' and 'robust' now select a real smoother variant, via
        # `_mg_smoother_variant` -> `multigrid_options.geometric_mg_bundle`. They were
        # accepted-and-inert placeholders for a long time: validated on input, then
        # configured identically to 'default'. A property that checks your value and
        # then ignores it is the same defect class as #477 and #478 — the failure is
        # invisible, because the solve still converges.

        # self.is_setup = False
        self._strategy = value

        # Common to every strategy: reset the fieldsplit / Schur / pressure
        # sub-solve to the framework defaults. The strategy's effect on the VELOCITY
        # BLOCK is carried by `_mg_smoother_variant`, not by writes from here.

        self.petsc_options["snes_ksp_ew"] = None
        self.petsc_options["snes_ksp_ew_version"] = 3

        # Flexible for the same reason as in __init__ (#576/#624): the
        # sub-blocks are inexact Krylov solves, so the outer operator varies
        # between iterations. Managed, so an explicit user ksp_type wins.
        self._push_managed_option("ksp_type", "fgmres")

        self.petsc_options["pc_type"] = "fieldsplit"
        self.petsc_options["pc_fieldsplit_type"] = "schur"
        self.petsc_options["pc_fieldsplit_schur_fact_type"] = "full"     # diag is an alternative (quick/dirty)
        self.petsc_options["pc_fieldsplit_schur_precondition"] = "a11"   # despite what the docs say for saddle points

        self.petsc_options["pc_fieldsplit_diag_use_amat"] = None
        self.petsc_options["pc_fieldsplit_off_diag_use_amat"] = None
        # self.petsc_options["pc_use_amat"] = None                         # Using this puts more pressure on the inner solve

        p_name = "pressure" # pressureField.clean_name
        v_name = "velocity" # velocityField.clean_name

        # Pressure subsolve — flexible GMRES + GASM. (FGMRES is right-
        # preconditioned by construction; no need to set pc_side explicitly.)
        self.petsc_options[f"fieldsplit_{p_name}_ksp_type"] = "fgmres"
        self.petsc_options[f"fieldsplit_{p_name}_ksp_max_it"] = 200
        self.petsc_options[f"fieldsplit_{p_name}_ksp_rtol"]  = self._tolerance
        self.petsc_options[f"fieldsplit_{p_name}_pc_type"] = "gasm"
        self.petsc_options[f"fieldsplit_{p_name}_pc_gasm_type"] = "basic"

        ## may be more robust but usually slower
        # self.petsc_options[f"fieldsplit_{p_name}_ksp_type"] = "fgmres"
        # self.petsc_options[f"fieldsplit_{p_name}_ksp_rtol"]  = self._tolerance * 0.1
        # self.petsc_options[f"fieldsplit_{p_name}_pc_type"] = "gamg"
        # self.petsc_options[f"fieldsplit_{p_name}_pc_gamg_type"] = "agg"
        # self.petsc_options[f"fieldsplit_{p_name}_pc_gamg_repartition"] = True

        # Velocity subsolve — see corresponding block in __init__ for the
        # rationale (FGMRES default for robustness to non-stationary GAMG
        # preconditioning and weakly-indefinite coarse operators; issue #147).
        self.petsc_options[f"fieldsplit_velocity_ksp_type"] = "fgmres"
        self.petsc_options[f"fieldsplit_velocity_ksp_max_it"] = 200
        # The velocity BLOCK's preconditioner is not set here. `strategy` used to
        # write the whole GAMG bundle plus `pc_mg_type=kaskade`, and every one of
        # those writes was DEAD: `_apply_preconditioner_options` runs later (at
        # `_build`) and overwrites them with the geometric bundle on a refined mesh,
        # or the GAMG bundle (`additive`) without one. Measured both orders — the
        # live PC was `mg`/FULL every time, so `kaskade` never once took effect
        # despite the comment warning against changing it. The strategy's effect on
        # the velocity block now runs through `_mg_smoother_variant`, which selects
        # a bundle variant instead of racing the bundle writer.



    @property
    def PF0(self):
        """
        Pressure constraint term (incompressibility and other constraints).

        This is the :math:`\\mathbf{h}_0(p)` term in the saddle-point formulation,
        typically representing the incompressibility constraint
        :math:`\\nabla \\cdot \\mathbf{u} = 0`.

        Returns
        -------
        UWexpression
            Symbolic expression for the constraint term.

        See Also
        --------
        F0 : Velocity force term.
        F1 : Velocity flux/stress term.
        """
        return self._PF0

    @PF0.setter
    def PF0(self, value):
        self.is_setup = False
        # should add test here to make sure k is conformal
        self._PF0 = value

    @property
    def p(self):
        """
        Pressure solution variable (MeshVariable).

        The pressure field from the Stokes solve, typically a discontinuous
        field one degree lower than velocity.

        Returns
        -------
        MeshVariable
            Pressure field variable.

        See Also
        --------
        u : Velocity solution variable.
        """
        return self.Unknowns.p

    @p.setter
    def p(self, new_p):
        self.Unknowns.p = new_p
        return

    @property
    def saddle_preconditioner(self):
        """
        Custom preconditioner for the pressure Schur complement.

        A symbolic expression used to precondition the pressure solve.
        If None (default), uses the mass matrix approximation.

        Returns
        -------
        sympy expression or None
            Custom preconditioner expression.
        """
        return self._saddle_preconditioner

    @saddle_preconditioner.setter
    def saddle_preconditioner(self, function):
        self.is_setup = False
        self._saddle_preconditioner = function

    @property
    def petsc_use_nullspace(self):
        """Enable full nullspace handling: constant pressure + mesh rotation modes.

        Convenience property that enables the pressure nullspace and
        auto-populates velocity nullspace modes from ``mesh.nullspace_rotations``.

        For finer control, use ``petsc_use_pressure_nullspace`` and
        ``petsc_velocity_nullspace_basis`` separately.
        """
        return (self._petsc_use_pressure_nullspace
                or len(self._petsc_velocity_nullspace_basis) > 0)

    @petsc_use_nullspace.setter
    def petsc_use_nullspace(self, value):
        value = bool(value)
        self._petsc_use_pressure_nullspace = value
        if value:
            # Sync velocity nullspace basis to mesh rotations (even if empty)
            # to avoid stale modes carrying over between meshes/runs
            if hasattr(self.mesh, 'nullspace_rotations'):
                self.petsc_velocity_nullspace_basis = self.mesh.nullspace_rotations or ()
            else:
                self._petsc_velocity_nullspace_basis = ()
        else:
            self._petsc_velocity_nullspace_basis = ()
        self._reset_stokes_nullspace()
        self.is_setup = False

    @property
    def petsc_use_pressure_nullspace(self):
        """
        Enable PETSc handling of the constant-pressure nullspace.

        When enabled, the solver attaches the constant-pressure mode to
        the coupled Stokes nullspace basis before solve. Additional
        user-supplied velocity nullspace modes can be configured through
        ``petsc_velocity_nullspace_basis``.

        For free-slip shell problems this is typically used together with
        the rigid-body rotation modes documented on
        ``petsc_velocity_nullspace_basis``.

        Examples
        --------
        2-D annulus with pressure gauge only:
        >>> stokes.petsc_use_pressure_nullspace = True

        2-D annulus with pressure plus rigid rotation:
        >>> x, y = mesh.X
        >>> stokes.petsc_use_pressure_nullspace = True
        >>> stokes.petsc_velocity_nullspace_basis = [sympy.Matrix([-y, x])]

        3-D spherical shell with pressure plus the three rigid rotations:
        >>> x, y, z = mesh.X
        >>> stokes.petsc_use_pressure_nullspace = True
        >>> stokes.petsc_velocity_nullspace_basis = [
        ...     sympy.Matrix([0, -z, y]),
        ...     sympy.Matrix([z, 0, -x]),
        ...     sympy.Matrix([-y, x, 0]),
        ... ]
        """
        return self._petsc_use_pressure_nullspace

    @petsc_use_pressure_nullspace.setter
    def petsc_use_pressure_nullspace(self, value):
        self._petsc_use_pressure_nullspace = bool(value)
        self._reset_stokes_nullspace()
        # Force re-setup so the changed nullspace is re-registered with PETSc if
        # this is toggled after the solver has already been set up (matches
        # `petsc_use_nullspace`; `_attach_stokes_nullspace` runs inside the
        # is_setup-gated `_setup_solver`).
        self.is_setup = False

    @property
    def multiplier_schur_pc(self):
        """
        Give each Lagrange-multiplier (constraint) block its own viscosity-scaled
        Schur preconditioner.

        The constraint Schur complement ``S_lambda = C A^-1 C^T`` scales as
        ``1/mu`` (since ``A ~ mu K``), exactly like the pressure Schur
        ``S_p ~ mu^-1 M_p`` and **independent of the augmentation** ``r``. When
        enabled, the multiplier block's *preconditioner* (Pmat) diagonal reuses
        pressure's ``1/mu`` mass while the true operator (Amat) block stays the
        screening ``eps`` — so Newton is unchanged and this is a pure
        preconditioner term (the boundary-trace analog of the pressure
        ``saddle_preconditioner``).

        Effect: convergence decouples from ``r``. On moderate boundary viscosity
        contrast (e.g. annulus mu_hi ~ 1e3) the augmentation becomes optional
        (``augmentation=0`` converges) and the recovered multiplier (= dynamic
        topography) is cleaner at small ``r``. On extreme contrast (eta jump 1e6)
        a small augmentation floor is still needed, but the requirement shrinks by
        orders of magnitude. Pair with ``snes_type='ksponly'`` for linear Stokes —
        the block solver's default ``newtonls`` defect-corrects a linear system in
        many steps when the Schur approximation is stiff.

        Default ``False`` (opt-in). **Reachability** (#486, from the PETSc
        fieldsplit source): the flag swaps only the *Pmat* (h,h) block, so it
        is live in exactly two regimes —

        - ``pc_fieldsplit_schur_precondition = "a11"``: the Schur
          preconditioner is the grouped ``[p,h]`` Pmat block, which carries
          the swap;
        - a monolithic direct factorisation (``pc_type = lu``/``cholesky``)
          of the Pmat.

        Under ``Stokes_Constrained``'s own defaults (``selfp`` +
        ``diag_use_amat``) the Pmat (h,h) block is never read by the Schur
        preconditioner and the flag is INERT — setting it there records a
        ``multiplier_schur_pc`` entry in :attr:`pc_fallbacks` and warns.
        """
        return self._multiplier_schur_pc

    @multiplier_schur_pc.setter
    def multiplier_schur_pc(self, value):
        self._multiplier_schur_pc = bool(value)
        self.is_setup = False   # force DS re-registration on next solve

    @property
    def petsc_velocity_nullspace_basis(self):
        """
        Optional exact velocity nullspace modes for the coupled Stokes solve.

        Each entry must be a vector-valued SymPy expression defined in the
        mesh coordinate system and representing an exact null mode of the
        configured Stokes operator. Typical examples are rigid-body rotation
        modes for annulus or spherical-shell free-slip problems.

        For centered shell geometries with exact free-slip / no-penetration
        boundary conditions, the rigid-body rotation modes are:

        - 2-D annulus: one mode, ``(-y, x)``, equivalent to ``r e_theta``
        - 3-D spherical shell: three modes,
          ``(0, -z, y)``, ``(z, 0, -x)``, and ``(-y, x, 0)``

        These are the velocity fields generated by rigid rotations
        ``u = omega x x``. They are tangent to concentric circles / spheres
        and have zero strain rate, so they are exact velocity null modes for
        the free-slip shell Stokes operator.

        They are not exact null modes when the boundary conditions select a
        specific tangential velocity, for example:

        - essential velocity boundary conditions
        - penalty boundary conditions on the full velocity error
          ``u - u_analytic``

        To remove shell nullspaces in Stokes, set the pressure mode and then
        provide the exact rotation basis:

        Examples
        --------
        2-D annulus:
        >>> x, y = mesh.X
        >>> stokes.petsc_use_pressure_nullspace = True
        >>> stokes.petsc_velocity_nullspace_basis = [sympy.Matrix([-y, x])]

        3-D spherical shell:
        >>> x, y, z = mesh.X
        >>> stokes.petsc_use_pressure_nullspace = True
        >>> stokes.petsc_velocity_nullspace_basis = [
        ...     sympy.Matrix([0, -z, y]),
        ...     sympy.Matrix([z, 0, -x]),
        ...     sympy.Matrix([-y, x, 0]),
        ... ]
        """
        return self._petsc_velocity_nullspace_basis

    @petsc_velocity_nullspace_basis.setter
    def petsc_velocity_nullspace_basis(self, modes):
        if modes is None:
            modes = ()

        velocity_modes = []
        for mode in modes:
            matrix_mode = sympy.Matrix(mode)
            if matrix_mode.shape == (1, self.mesh.dim):
                matrix_mode = matrix_mode.T
            if matrix_mode.shape != (self.mesh.dim, 1):
                raise ValueError(
                    "Each petsc_velocity_nullspace_basis mode must have shape "
                    f"({self.mesh.dim}, 1) or (1, {self.mesh.dim}); got {matrix_mode.shape}."
                )
            velocity_modes.append(matrix_mode)

        self._petsc_velocity_nullspace_basis = tuple(velocity_modes)
        self._reset_stokes_nullspace()
        self.is_setup = False

    def _reset_stokes_nullspace(self):
        self._stokes_nullspace = None
        self._stokes_nullspace_basis = ()
        # the cached velocity rotation nullspace is built from node coordinates,
        # so it must be invalidated whenever the nullspace config / geometry
        # changes (e.g. mesh deformation) — see _build_velocity_rotation_nullspace.
        self._velocity_rotation_nullspace = None

    def _pressure_in_rheology(self):
        """True when the constitutive model's viscosity depends on the solver's pressure.

        Drucker-Prager (``tau_y = C + sin(phi) p``) is the usual case. It matters because
        the pressure LEVEL is then physics, not a gauge: a mean-pressure nullspace projection
        changes the yield stress, and the Newton tangent gains a d(stress)/dp column.
        """
        return self._form_fact("pressure_in_rheology",
                               lambda: self._reads_pressure(lambda cm: cm.viscosity))

    def _yield_reads_pressure(self):
        """True when the YIELD STRESS depends on the pressure (Drucker-Prager), as opposed
        to a pressure-dependent viscous branch. ``None`` when it cannot be determined."""
        return self._form_fact(
            "yield_reads_pressure",
            lambda: self._reads_pressure(
                lambda cm: getattr(getattr(cm, "Parameters", None), "yield_stress", None)))

    def _reads_pressure(self, pick):
        cm = getattr(self, "constitutive_model", None)
        psym = getattr(getattr(self, "p", None), "sym", None)
        if cm is None or psym is None:
            return False
        try:
            expr = pick(cm)
            if expr is None:
                return False
            return _reaches(expr, {psym[0]})
        except Exception:
            # Sanctioned: an expression we cannot unwrap is recorded as unknown (None),
            # and neither pressure warning fires on an unknown.
            return None

    def _snapshot_model_facts(self, cfg):
        """``cfg["gauge"]``: the pressure-level convention this Stokes solve runs under."""
        attached = False
        try:
            # Before the first solve SNESGetJacobian hands back NULL matrices; a method
            # call on one is a segfault, not an exception. Check the handle first.
            if self.snes is not None:
                jac = self.snes.getJacobian()
                J = jac[0] if jac else None
                if J is not None and J.handle != 0:
                    ns = J.getNullSpace()
                    attached = bool(ns is not None and ns.handle != 0)
        except Exception:
            # Sanctioned: a Jacobian PETSc will not describe yet records "not attached"
            attached = False
        pbcs = sorted({bc.boundary for bc in self._pressure_dirichlet_bcs()})
        cm = getattr(self, "constitutive_model", None)
        reg = {}
        for name in ("plastic_rate_strengthening", "shear_viscosity_min", "yield_stress_min", "strainrate_inv_II_min"):
            par = getattr(getattr(cm, "Parameters", None), name, None)
            if par is not None:
                try:
                    reg[name] = str(par.sym)
                except Exception:
                    # Sanctioned: a value with no printable form is recorded as None
                    reg[name] = None
        for name in ("yield_mode", "yield_smoother", "yield_anchor", "yield_softness", "rate_strengthening_scale"):
            if hasattr(cm, name):
                reg[name] = getattr(cm, name)
        cfg["regularisation"] = reg
        in_rheology = self._pressure_in_rheology()
        # Warnings are NOTED here and emitted by _snapshot_numerics after the snapshot is
        # stored (so a warnings-as-errors caller cannot leave the config half-written),
        # once per solve.
        notes = []
        if self.consistent_jacobian is not False and self._yield_reads_pressure() is True:
            eta_reg = getattr(getattr(cm, "Parameters", None), "plastic_rate_strengthening", None)
            from underworld3.constitutive_models import _parameter_is_zero
            if eta_reg is not None and _parameter_is_zero(eta_reg):
                notes.append(
                    f"[{self.name}] a pressure-dependent yield law with no stated "
                    f"plastic_rate_strengthening under the consistent tangent: the yielded "
                    f"tangent has no modulus along the strain-rate direction, which is the "
                    f"near-singular velocity block measured on the Spiegelman notch. State "
                    f"the regularisation (Parameters.plastic_rate_strengthening, units of "
                    f"viscosity) — its scale is the model's, there is no universal default "
                    f"— or accept the risk. Recorded in solve_report.config['regularisation'].")
        if self._petsc_use_pressure_nullspace and in_rheology is True:
            # The projection fixes mean(p) = 0 on every Krylov solve. With a pressure-
            # dependent viscosity (Drucker-Prager) the yield stress then follows that
            # gauge choice, and moves with it as the yielded region changes between
            # iterations. Legitimate only when the physical level is supplied separately
            # (lithostatic pressure written into the yield law, p the dynamic part).
            notes.append(
                f"[{self.name}] petsc_use_pressure_nullspace=True with a viscosity that "
                f"depends on the pressure: the nullspace projection imposes mean(p) = 0, so "
                f"the yield stress / viscosity reads a GAUGE-fixed pressure, not a physical "
                f"one. Either the yield law must add the reference (lithostatic) pressure "
                f"explicitly, or the level must come from the boundary conditions (a free "
                f"surface or traction boundary, in which case turn the nullspace flag off; "
                f"a pressure Dirichlet BC for a closed box). Recorded in "
                f"solve_report.config['gauge'].")
        geometry_version = getattr(self.mesh, "_geometry_version", 0)
        for interfaces, built_at in getattr(self, "_pressure_split_geometry", {}).items():
            if built_at != geometry_version:
                notes.append(
                    f"[{self.name}] the pressure split on {', '.join(interfaces)} was built "
                    f"before the mesh geometry last changed: its lift and regular force are "
                    f"those of the earlier mesh. Call pressure_split again and use the new "
                    f"fields.")
        if notes:
            cfg["_warnings"] = notes
        cfg["gauge"] = dict(
            pressure_nullspace_requested=bool(self._petsc_use_pressure_nullspace),
            pressure_nullspace_attached=attached,
            pressure_in_rheology=in_rheology,
            pressure_dirichlet_bcs=pbcs,
            natural_bcs=sorted({bc.boundary for bc in (getattr(self, "natural_bcs", None) or [])}),
        )

    def _pressure_dirichlet_bcs(self):
        """Return essential boundary conditions applied to the pressure field."""

        # A condition carries the solver's field number (velocity 0, pressure 1).
        # The pressure variable's position among the mesh's variables is another
        # number: it depends on the order the variables were created in.
        return [bc for bc in self.essential_bcs if bc.f_id == 1]

    def _build_pressure_nullspace_vector(self):
        """Create the constant-pressure basis vector for the coupled Stokes DM."""

        template_vec = self.dm.getGlobalVec()
        try:
            null_vec = template_vec.duplicate()
        finally:
            self.dm.restoreGlobalVec(template_vec)

        null_vec.set(0.0)

        pressure_is = self._subdict["pressure"][0]
        pressure_subvec = null_vec.getSubVector(pressure_is)
        pressure_subvec.set(1.0)
        null_vec.restoreSubVector(pressure_is, pressure_subvec)

        return null_vec

    def _build_velocity_nullspace_vector(self, mode):
        """Create a velocity nullspace basis vector from a user-supplied mode."""

        n_nodes = self.u.coords_nd.shape[0]
        n_components = self.u.num_components
        # Checked on the mode's symbolic shape, before any evaluation, so every
        # rank reaches the same verdict without communicating: a check on the
        # evaluated array passed on a rank with no nodes and raised on the
        # others, which then waited in a collective (#1179).
        n_entries = int(np.prod(sympy.Matrix(mode).shape))
        if n_entries != n_components:
            raise ValueError(
                f"Velocity nullspace mode {mode} has {n_entries} entries; the velocity "
                f"field has {n_components} components.")

        mode_values = np.asarray(uw.function.evaluate(mode, self.u.coords_nd), dtype=np.float64)
        # Laid out by the declared count: reshape(n, -1) cannot infer -1 from an
        # empty array, which is what raised on a rank with no velocity nodes.
        mode_values = mode_values.reshape(n_nodes, n_components)

        template_vec = self.dm.getGlobalVec()
        try:
            null_vec = template_vec.duplicate()
        finally:
            self.dm.restoreGlobalVec(template_vec)

        null_vec.set(0.0)

        velocity_is, velocity_subdm = self._subdict["velocity"]
        velocity_basis = self.u.vec.duplicate()
        try:
            velocity_basis.array[:] = mode_values.reshape(velocity_basis.array.shape)
            velocity_subvec = null_vec.getSubVector(velocity_is)
            velocity_subdm.localToGlobal(velocity_basis, velocity_subvec, addv=False)
            null_vec.restoreSubVector(velocity_is, velocity_subvec)
        finally:
            velocity_basis.destroy()

        return null_vec

    def _build_block_gauge_nullspace_vector(self):
        """Combined constant-(pressure, multiplier) gauge mode (block-constrained).

        On a free-slip (non-Dirichlet) boundary delta_u.n != 0, so
        int_Gamma n.delta_u = int_Omega div(delta_u) != 0, and a constant
        pressure (Bᵀ1) and a constant multiplier (Cᵀ1) couple to the SAME u-row
        functional. The genuine near-null mode is therefore the COMBINED
        (p = +1, h = -1 everywhere, u = 0): the u-row contribution
        (1)·int n.delta_u + (-1)·int n.delta_u cancels, the h-row leaves only
        eM·(-1) ~ 0. This replaces the pure constant-pressure mode for the block
        solver (which is NOT a null mode when the constraint boundary is free).
        """
        template_vec = self.dm.getGlobalVec()
        try:
            null_vec = template_vec.duplicate()
        finally:
            self.dm.restoreGlobalVec(template_vec)

        null_vec.set(0.0)

        pressure_is = self._subdict["pressure"][0]
        p_sub = null_vec.getSubVector(pressure_is)
        p_sub.set(1.0)
        null_vec.restoreSubVector(pressure_is, p_sub)

        for cbc in self._block_constraint_bcs:
            mult_is = self._subdict[cbc.lam._solver_field_name][0]
            m_sub = null_vec.getSubVector(mult_is)
            m_sub.set(-1.0)
            null_vec.restoreSubVector(mult_is, m_sub)

        return null_vec

    def _build_stokes_nullspace(self):
        """Create the configured coupled Stokes nullspace basis."""

        basis_vectors = []

        if self._block_constraint_bcs:
            # Block-constrained free-slip: the gauge mode is the COMBINED
            # constant-(pressure, multiplier) vector, not a pure constant
            # pressure (see _build_block_gauge_nullspace_vector).
            if self._petsc_use_pressure_nullspace:
                basis_vectors.append(self._build_block_gauge_nullspace_vector())
        elif self._petsc_use_pressure_nullspace:
            basis_vectors.append(self._build_pressure_nullspace_vector())

        for mode in self._petsc_velocity_nullspace_basis:
            basis_vectors.append(self._build_velocity_nullspace_vector(mode))

        if not basis_vectors:
            return None

        orthonormal_basis = []
        for basis_vec in basis_vectors:
            for orth_vec in orthonormal_basis:
                basis_vec.axpy(-orth_vec.dot(basis_vec), orth_vec)

            basis_norm = basis_vec.norm()
            if np.isclose(basis_norm, 0.0):
                raise ValueError(
                    "Configured Stokes nullspace basis contains a dependent or zero mode."
                )

            basis_vec.scale(1.0 / basis_norm)
            orthonormal_basis.append(basis_vec)

        self._stokes_nullspace_basis = tuple(orthonormal_basis)
        self._stokes_nullspace = PETSc.NullSpace().create(
            constant=False,
            vectors=self._stokes_nullspace_basis,
            comm=self.dm.comm,
        )

        return self._stokes_nullspace

    def _setup_block_fieldsplit_options(self):
        """Collapse the 3+ field DM to a 2-way [u,c] | [p,h] Schur split.

        Split 0 holds velocity and any coupled volume fields (add_coupled_field),
        split 1 pressure and any multipliers. We group by DM FIELD INDEX
        (pc_fieldsplit_0_fields=0,..., pc_fieldsplit_1_fields=1,2,...) rather
        than by IS: a field-index split
        keeps the DM-field association, so geometric multigrid / FMG on the
        velocity block can build its interpolation hierarchy (an IS-defined
        split has no DM and PCMG errors out with PETSC_ERR_SUP). The grouped
        splits are named "0"/"1", so we MIRROR the user-facing
        fieldsplit_velocity_* / fieldsplit_pressure_* options (defaults + any
        user/FMG overrides) onto fieldsplit_0_* / fieldsplit_1_* — existing
        configs and FMG harnesses then apply unchanged. Must run before
        setFromOptions. No-op if the user chose a non-fieldsplit pc_type.
        """
        opts = self.petsc_options
        if str(opts.getAll().get("pc_type", "")) != "fieldsplit":
            return  # respect a user's direct (lu) solve of the monolithic system

        group0 = ["0"] + [str(c.field._solver_field_id) for c in self._coupled_fields]
        group1 = ["1"] + [str(cbc.lam._solver_field_id) for cbc in self._block_constraint_bcs]
        opts["pc_fieldsplit_0_fields"] = ",".join(group0)
        opts["pc_fieldsplit_1_fields"] = ",".join(group1)
        # What this wrote, so a solver that goes back to two fields can take exactly
        # these away again (_clear_block_fieldsplit_options) and leave the user's own.
        written = {"pc_fieldsplit_0_fields", "pc_fieldsplit_1_fields"}

        # Mirror velocity_->0_ and pressure_->1_, but DON'T clobber any
        # fieldsplit_0_*/fieldsplit_1_* the user set explicitly (so the grouped
        # [p,h] block PC can be overridden directly).
        #
        # The velocity block size is NOT mirrored when coupled fields share
        # split 0: their DOFs interleave with the velocity's, so the split is
        # not node-blocked in velocity components. A block size there is wrong
        # (it groups a coupled DOF with a velocity component), and wherever a
        # rank's split-0 size is odd PETSc refuses it on that rank only, which
        # leaves the other ranks waiting in a collective.
        #
        # TODO(BUG): with multipliers only (split 0 = velocity), the mirrored
        # fieldsplit_0_mat_block_size survives _withdraw_block_size_if_not_node_blocked,
        # which removes only the fieldsplit_velocity_ key. Not reproduced yet. Fix:
        # withdraw the mirrored fieldsplit_0_ key with it.
        allopts = opts.getAll()
        for key, val in list(allopts.items()):
            mirrored = None
            if self._coupled_fields and key == "fieldsplit_velocity_mat_block_size":
                continue
            if key.startswith("fieldsplit_velocity_"):
                mirrored = "fieldsplit_0_" + key[len("fieldsplit_velocity_"):]
            elif key.startswith("fieldsplit_pressure_"):
                mirrored = "fieldsplit_1_" + key[len("fieldsplit_pressure_"):]
            if mirrored is not None and mirrored not in allopts:
                opts[mirrored] = None if val in (None, "") else val
                written.add(mirrored)
        self._block_fieldsplit_written = (
            getattr(self, "_block_fieldsplit_written", set()) | written)

    def _clear_block_fieldsplit_options(self):
        """Remove the grouped-split options :meth:`_setup_block_fieldsplit_options`
        wrote, once the solver is back to two fields (its last coupled field or
        multiplier removed): left in place, ``pc_fieldsplit_0_fields`` would name a
        field the DM no longer has."""
        written = getattr(self, "_block_fieldsplit_written", None)
        if not written:
            return
        for key in written:
            self.petsc_options.delValue(key)
        self._block_fieldsplit_written = set()

    def _attach_stokes_nullspace(self):
        """Attach the configured coupled Stokes nullspace to the solver matrices."""

        if (not self._petsc_use_pressure_nullspace
                and not self._petsc_velocity_nullspace_basis
                and not self._block_constraint_bcs):
            return

        pressure_bcs = self._pressure_dirichlet_bcs()
        if pressure_bcs:
            boundaries = ", ".join(sorted({bc.boundary for bc in pressure_bcs}))
            raise ValueError(
                "PETSc Stokes nullspace support requires the pressure field to be "
                f"free of Dirichlet boundary conditions. Found pressure Dirichlet BCs on: {boundaries}"
            )

        if "pressure" not in self._subdict or "velocity" not in self._subdict:
            raise RuntimeError("Velocity/pressure field decomposition is unavailable; cannot attach nullspace.")

        self.snes.setUp()

        jacobian = self.snes.getJacobian()
        operator_matrix = jacobian[0]
        preconditioner_matrix = jacobian[1] if len(jacobian) > 1 else None

        nullspace = self._stokes_nullspace
        if nullspace is None:
            nullspace = self._build_stokes_nullspace()

        if nullspace is None:
            return

        operator_matrix.setNullSpace(nullspace)
        operator_matrix.setTransposeNullSpace(nullspace)

        if preconditioner_matrix is not None:
            preconditioner_matrix.setNullSpace(nullspace)
            preconditioner_matrix.setTransposeNullSpace(nullspace)

        if self.verbose and uw.mpi.rank == 0:
            print(
                f"Stokes Saddle Pt ({self.name}): attached Stokes nullspace with "
                f"{len(self._stokes_nullspace_basis)} basis mode(s)",
                flush=True,
            )

    def _build_velocity_rotation_nullspace(self):
        """Cache a velocity-rotation-only ``MatNullSpace`` (zero in pressure /
        multiplier blocks). Used to project the rigid-rotation gauge out of the
        converged solution — see ``_remove_velocity_rotation_gauge``. Cached;
        the cache is invalidated by ``_reset_stokes_nullspace`` / solver rebuild
        because the modes depend on node coordinates."""
        if self._velocity_rotation_nullspace is not None:
            return self._velocity_rotation_nullspace
        if not self._petsc_velocity_nullspace_basis:
            return None

        vecs = [self._build_velocity_nullspace_vector(m)
                for m in self._petsc_velocity_nullspace_basis]
        orthonormal = []
        for bvec in vecs:
            for ovec in orthonormal:
                bvec.axpy(-ovec.dot(bvec), ovec)
            bnorm = bvec.norm()
            if np.isclose(bnorm, 0.0):
                bvec.destroy()
                continue
            bvec.scale(1.0 / bnorm)
            orthonormal.append(bvec)
        if not orthonormal:
            return None

        self._velocity_rotation_nullspace = PETSc.NullSpace().create(
            constant=False, vectors=tuple(orthonormal), comm=self.dm.comm)
        return self._velocity_rotation_nullspace

    def _remove_velocity_rotation_gauge(self, gvec):
        """Project the rigid-body rotation gauge out of the converged solution.

        For a free-slip (non-Dirichlet) velocity, the rigid rotations are a true
        nullspace of the velocity block (A_uu·rotation = 0). The monolithic
        nullspace attached for the solve is NOT removed inside a fieldsplit/Schur
        iteration — the inner velocity KSP has no rotation nullspace, so it leaves
        an unconstrained rigid rotation in the velocity. Because the operator is
        blind to it, the true residual still converges to machine precision, but
        the rotation amplitude is PARTITION-DEPENDENT (the tangential velocity then
        differs serial-vs-parallel by ~0.1-1% while the physical / radial flow is
        partition-clean to round-off). Since the rotation is a genuine nullspace,
        removing it from the converged ``gvec`` does NOT change the residual and
        yields the same rotation-free solution on any decomposition. This is the
        velocity analogue of the constant-pressure gauge (see set_pressure_gauge).
        No-op when there are no velocity rotation modes.

        Why a post-solve projection rather than attaching the rotation nullspace
        to the fieldsplit velocity SUB-BLOCK so the inner KSP removes it in-solve:
        the in-solve route was implemented and MEASURED, and it does not fix the
        gauge. A ``DMSetNullSpaceConstructor(dm, 0, ...)`` (rotations-only, built
        with ``DMPlexCreateRigidBody``) DOES attach the rotation nullspace to the
        fieldsplit velocity block — verified: the velocity sub-block operator
        carries the 1 (2-D) / 3 (3-D) rotation modes after PC setup — yet the
        converged GLOBAL velocity still retained the full rotation gauge (rotation
        coefficient ~0.18, i.e. unchanged). Removing a nullspace gauge is a
        projection on the converged GLOBAL solution; attaching the nullspace to a
        sub-block operator only constrains the inner Krylov solves, and with
        ``fgmres`` + a variable (fieldsplit/Schur) preconditioner that reintroduces
        rotation, the assembled outer solution is not gauge-free. (PETSc also
        dispatches ``DMCreateSubDM`` nullspace constructors by SUB-DM-LOCAL field
        index, so a field-0 constructor needs a block-sniffing guard to avoid
        leaking onto the ``[p,h]`` Schur block — but even with that, the global
        gauge persists.) So the explicit post-solve projection is the correct AND
        necessary mechanism, not a stopgap: it is mathematically exact (the rotation
        is a true nullspace, so it does not change the residual) and robust to
        operator rebuild. Building only the rotation modes (zero in the pressure /
        multiplier blocks) keeps it from touching the pressure/multiplier gauge,
        which is handled by the monolithic nullspace."""
        rot_ns = self._build_velocity_rotation_nullspace()
        if rot_ns is not None:
            rot_ns.remove(gvec)


    # TODO(DESIGN): residual-term naming is inconsistent (F0/F1 vs f0, plus the
    # redundant uf0/uF1 aliases used below); settle one scheme rather than
    # adding new spellings.


    def validate_solver(self):
        """Checks to see if the required properties have been set"""

        name = self.__class__.__name__

        if not isinstance(self.u, uw.discretisation._MeshVariable):
            print(f"Vector of unknowns required")
            print(f"{name}.u = uw.discretisation.MeshVariable(...)")
            raise RuntimeError("Unknowns: MeshVariable is required")

        if not isinstance(self.p, uw.discretisation._MeshVariable):
            print(f"Vector of constraint unknowns required")
            print(f"{name}.p = uw.discretisation.MeshVariable(...)")
            raise RuntimeError("Constraint (Pressure): MeshVariable is required")

        if not isinstance(self.constitutive_model, uw.constitutive_models.Constitutive_Model):
            print(f"Constitutive model required")
            print(f"{name}.constitutive_model = uw.constitutive_models...")
            raise RuntimeError("Constitutive Model is required")

        return

    def get_dof_partition(self,
                          section_type: str,
                          filename: Optional[str | None] = None,
                          outputPath: Optional[str] = ""):
        """
        Obtains how the degrees of freedom (DOF) are distributed/divided among the processors and saves them in an h5 file.
        Parameters
        ----------
        section_type:
            Can be: "local" which includes DOFs from ghost points or "global" which differentiates DOFs from ghost points by having negative values.
        filename:
            Output file name. If None, will print out results; if set to a string, the output files will be <filename>_<section_type>.u.h5 and <filename>_<section_type>.p.h5.
        outputPath:
            Path of directory where data is saved. If left empty it will save the data in the current working directory.
        """
        # NOTE: supposed to inherit get_dof_partition from SolverBaseClass
        # NOTE: _get_dof_partition_by_field_id is defined in SolverBaseClass

        self.validate_solver()

        u_id = self.Unknowns.u.field_id
        fname = None if filename is None else f"{filename}_{section_type}.u.h5"

        self._get_dof_partition_by_field_id(section_type    = section_type,
                                            field_id        = u_id,
                                            filename        = fname,
                                            outputPath      = outputPath)

        p_id = self.Unknowns.p.field_id
        fname = None if filename is None else f"{filename}_{section_type}.p.h5"

        self._get_dof_partition_by_field_id(section_type    = section_type,
                                            field_id        = p_id,
                                            filename        = fname,
                                            outputPath      = outputPath)

        return

    @timing.routine_timer_decorator
    def _setup_pointwise_functions(self, verbose=False, debug=False, debug_name=None):
        import sympy

        # Any property changes will trigger this
        if self.is_setup:
            if verbose and uw.mpi.rank == 0:
                print(f"SNES_Stokes_SaddlePt ({self.name}): Pointwise functions do not need to be rebuilt", flush=True)
            return
        else:
            if verbose and uw.mpi.rank == 0:
                print(f"SNES_Stokes_SaddlePt ({self.name}): Pointwise functions need to be built", flush=True)

        dim  = self.mesh.dim
        cdim = self.mesh.cdim
        N = self.mesh.N

        sympy.core.cache.clear_cache()

        # Nitsche terms read the model as it is now (#1391).
        self._refresh_nitsche_terms()

        # RESIDUAL: don't unwrap here — getext() lowers it onto the graph of
        # named quantities (constant UWexpressions stay constants[] slots). The
        # JACOBIAN sources are unwrapped separately below (see _jac_source) so
        # the derivative sees through the viscosity — that is the Newton fix.
        F0  = sympy.Array(self.F0.sym)
        F1  = sympy.Array(self.F1.sym)
        PF0  = sympy.Array(self.PF0.sym)

        # JIT compilation needs immutable, matrix input (not arrays)
        self._u_F0 = sympy.ImmutableDenseMatrix(F0)
        self._u_F1 = sympy.ImmutableDenseMatrix(F1)
        self._p_F0 = sympy.ImmutableDenseMatrix(PF0)

        fns_residual = [self._u_F0, self._u_F1, self._p_F0]

        ## jacobian terms

        fns_jacobian = []

        ## NOTE PETSc and sympy require some re-ordering so that
        ## a `for element in Matrix:` loop produces functions
        ## in the order that the PETSc jacobian routines expect.
        ## This needs checking and completion. Especialy if we are
        ## going to do this for arbitrary block systems.
        ## It's a bit easier for Stokes where P is a scalar field

        # This is needed to eliminate extra dims in the tensor
        U = sympy.Array(self.u.sym).reshape(dim)
        P = sympy.Array(self.p.sym).reshape(1)

        # For the Jacobian derivative ONLY, each non-constant UWexpression
        # becomes a graph node (_jacobian_unwrap, #823), whose partial
        # derivatives the chain rule composes. This exposes the field / grad-v
        # dependence of the (effective) viscosity so that the derivative forms
        # the full Newton tangent (e.g. Min -> Heaviside yield switch), instead
        # of freezing eta_eff as an opaque atom and silently running a Picard /
        # defect-correction tangent. Truly-constant atoms (eta0, tau_y, ...) stay
        # as symbols, so the constants[] runtime-update mechanism is preserved.
        # The residual fns above (self._u_F0/_u_F1/_p_F0) are left untouched —
        # getext() lowers those itself. For constant-viscosity problems this is
        # a no-op (eta has no grad-v dependence). See
        # docs/developer/design/jacobian-consistent-tangent.md
        #
        # (see consistent_jacobian / _jacobian_source: False = Picard, bit-
        # identical; True -> Newton; "continuation" -> alpha-blended.)
        F0_jac  = self._jacobian_source(F0)
        PF0_jac = self._jacobian_source(PF0)

        # Optional override: differentiate an alternative F1 to build the
        # uu and up Jacobian blocks while leaving the residual F1
        # unchanged. Used for inexact Newton (e.g. softmin Jacobian with
        # Min residual at a yield kink). When None, autodiff F1 itself —
        # the Newton flux being the model's smooth law (flux_jacobian) if it
        # provides one, else the exact flux unwrapped.
        F1_jac_src = getattr(self, "_F1_jacobian_source", None)
        if F1_jac_src is not None:
            F1_for_jac = self._jacobian_source(sympy.Array(F1_jac_src))
        else:
            F1_for_jac = self._jacobian_source(F1, self._newton_flux(F1))
        # Normalise to strict (dim, dim) Array indexing for the explicit
        # Jacobian loops below.
        F1_for_jac = sympy.Array(F1_for_jac).reshape(dim, dim)

        # Explicit-index Jacobian construction — writes each entry directly
        # into PETSc's flat [fc, gc, df, dg] layout via row-major matrices.
        # sympy.derive_by_array is dx-FIRST (derivative indices lead), so the
        # previous derive_by_array + permutedims((0,2,1,3)) form assembled the
        # MAJOR TRANSPOSE of uu_G3: it placed dF1[gc,dg]/dL[fc,df] in the
        # [fc,gc,df,dg] slot. Invisible whenever the tangent has major symmetry
        # (frozen C, isotropic eta(edot) Newton, linear transverse isotropy),
        # wrong exactly when it does not (transverse-isotropic Newton — issue
        # #457). Same explicit-loop construction as SNES_Vector above; the
        # layout contract is docs/developer/subsystems/petsc-jacobian-layout.md.
        U_list = [self.u.sym[0, c] for c in range(dim)]
        L = self.Unknowns.L
        Nc = dim

        # Normalise the F0 Jacobian source to a flat (dim,) Array — F0 arrives
        # as (1, dim) or (dim, 1) depending on how the template/bodyforce was
        # written (Array indexing is strict).
        _f0_flat = sympy.Array(F0_jac).reshape(dim)

        # Jacobian blocks are built with MATRIX-LEVEL diffs: one
        # ``diff_wrt_field(<whole block matrix>, var)`` call per derivative
        # variable instead of per-entry loops. Measured with ``sympy.diff`` ~1.7x
        # faster on large (monster-viscosity) fluxes — the batched elementwise
        # diff reuses the derivative work across the block's shared
        # subexpressions — and bit-identical to the loop form. (#823 routed it
        # through diff_wrt_field, measured no slower.)
        # The flat PETSc [fc, gc, df, dg] layout is preserved by assigning each
        # variable's matrix derivative into its slots below.

        # uu_G0[fc, gc]                  = dF0[fc] / dU[gc]
        G0 = sympy.zeros(Nc, Nc)
        for gc in range(Nc):
            dF0_dU = diff_wrt_field(_f0_flat, U_list[gc])
            for fc in range(Nc):
                G0[fc, gc] = dF0_dU[fc]

        # uu_G1[fc*Nc + gc, dg]          = dF0[fc] / dL[gc, dg]
        G1 = sympy.zeros(Nc * Nc, dim)
        for gc in range(Nc):
            for dg in range(dim):
                dF0_dL = diff_wrt_field(_f0_flat, L[gc, dg])
                for fc in range(Nc):
                    G1[fc * Nc + gc, dg] = dF0_dL[fc]

        # uu_G2[fc*Nc + gc, df]          = dF1[fc, df] / dU[gc]
        G2 = sympy.zeros(Nc * Nc, dim)
        for gc in range(Nc):
            dF1_dU = diff_wrt_field(F1_for_jac, U_list[gc])
            for fc in range(Nc):
                for df in range(dim):
                    G2[fc * Nc + gc, df] = dF1_dU[fc, df]

        # uu_G3[fc*Nc + gc, df*dim + dg] = dF1[fc, df] / dL[gc, dg]
        G3 = sympy.zeros(Nc * Nc, dim * dim)
        for gc in range(Nc):
            for dg in range(dim):
                dF1_dL = diff_wrt_field(F1_for_jac, L[gc, dg])
                for fc in range(Nc):
                    for df in range(dim):
                        G3[fc * Nc + gc, df * dim + dg] = dF1_dL[fc, df]

        self._uu_G0 = sympy.ImmutableMatrix(G0)
        self._uu_G1 = sympy.ImmutableMatrix(G1)
        self._uu_G2 = sympy.ImmutableMatrix(G2)
        self._uu_G3 = sympy.ImmutableMatrix(G3)

        fns_jacobian += [self._uu_G0, self._uu_G1, self._uu_G2, self._uu_G3]

        # U/P block. The constraint field is scalar (Nc_p == 1), so the g-index
        # is size 1 and only the derivative indices need explicit placement.
        p_scalar = self.p.sym[0]
        Gp = self._G  # (1, dim) row of dp/dx_dg symbols

        # up_G0[fc, 0]                   = dF0[fc] / dp
        G0 = sympy.zeros(dim, 1)
        dF0_dp = diff_wrt_field(_f0_flat, p_scalar)
        for fc in range(dim):
            G0[fc, 0] = dF0_dp[fc]

        # up_G1[fc, dg]                  = dF0[fc] / d(dp/dx_dg)
        G1 = sympy.zeros(dim, dim)
        for dg in range(dim):
            dF0_dGp = diff_wrt_field(_f0_flat, Gp[0, dg])
            for fc in range(dim):
                G1[fc, dg] = dF0_dGp[fc]

        # up_G2[fc, df]                  = dF1[fc, df] / dp
        # newton_pressure_coupling=False differentiates the exact flux here: its viscosity
        # is an opaque UWexpression atom, so d/dp sees only the -p I term (= Picard's
        # pressure column, -B^T) while the uu block above keeps the Newton tangent.
        F1_for_up = F1_for_jac if self.newton_pressure_coupling \
            else sympy.Array(F1).reshape(dim, dim)
        G2 = sympy.zeros(dim, dim)
        dF1_dp = diff_wrt_field(F1_for_up, p_scalar)
        for fc in range(dim):
            for df in range(dim):
                G2[fc, df] = dF1_dp[fc, df]

        # up_G3[fc*dim + df, dg]         = dF1[fc, df] / d(dp/dx_dg)
        G3 = sympy.zeros(dim * dim, dim)
        for dg in range(dim):
            dF1_dGp = diff_wrt_field(F1_for_up, Gp[0, dg])
            for fc in range(dim):
                for df in range(dim):
                    G3[fc * dim + df, dg] = dF1_dGp[fc, df]

        self._up_G0 = sympy.ImmutableMatrix(G0)  # zero in stokes tests
        self._up_G1 = sympy.ImmutableMatrix(G1)  # zero in stokes tests
        self._up_G2 = sympy.ImmutableMatrix(G2)  # pressure coupling
        self._up_G3 = sympy.ImmutableMatrix(G3)  # zero in stokes tests

        fns_jacobian += [self._up_G0, self._up_G1, self._up_G2, self._up_G3]

        # P/U block (check permutations)

        G0 = derive_by_array_wrt_field(PF0_jac, self.u.sym)
        G1 = derive_by_array_wrt_field(PF0_jac, self.Unknowns.L)
        # (there is no FP1 flux term, so the pu_G2 / pu_G3 blocks are empty)

        self._pu_G0 = sympy.ImmutableMatrix(G0.reshape(dim))  # non zero
        self._pu_G1 = sympy.ImmutableMatrix(G1.reshape(dim*dim))  # non-zero
        fns_jacobian += [self._pu_G0, self._pu_G1]

        ## PP block. The preconditioner's term approximates the pressure Schur
        ## complement (1/mu); it is not part of the Jacobian.

        if self.saddle_preconditioner is not None:
            self._pp_G0 = self.saddle_preconditioner
        else:
            self._pp_G0 = 1 / self.constitutive_model.K

        fns_jacobian.append(self._pp_G0)

        # The Jacobian's own (1,1) block is the constraint's dependence on the
        # pressure, dh0/dp (g0), and on its gradient, dh0/d(grad p) (g1). Both are
        # zero for the incompressible constraint, which then assembles exactly
        # what it did before. A compressible constraint, div u + p/kappa = 0
        # (kappa a bulk modulus), has dh0/dp = 1/kappa: without it Newton's step
        # is wrong in the pressure and the iteration degrades to a fixed point
        # (84 iterations on a linear problem with the cap raised, DIVERGED_MAX_IT
        # at the default cap; test_1393). The same term is the Schur complement's
        # extra part, so the pressure's preconditioner gains its magnitude (a row
        # written with the opposite sign must not cancel the 1/mu term);
        # _pp_G0 itself is kept for the multiplier rows that reuse it.
        PF0_flat = sympy.Array(PF0_jac).reshape(1)
        dPF0_dp = diff_wrt_field(PF0_flat, p_scalar)[0]
        dPF0_dGp = [diff_wrt_field(PF0_flat, Gp[0, dg])[0] for dg in range(dim)]
        self._pp_J_G0 = None
        self._pp_J_G1 = None
        self._pp_P_G0 = self._pp_G0
        if dPF0_dp != 0 or any(term != 0 for term in dPF0_dGp):
            self._pp_J_G0 = dPF0_dp
            fns_jacobian.append(self._pp_J_G0)
            if any(term != 0 for term in dPF0_dGp):
                self._pp_J_G1 = sympy.ImmutableMatrix(1, dim, dPF0_dGp)
                fns_jacobian.append(self._pp_J_G1)
            if dPF0_dp != 0:
                # a saddle_preconditioner given as a 1x1 matrix is its element
                if isinstance(self._pp_G0, sympy.MatrixBase):
                    if self._pp_G0.shape != (1, 1):
                        raise ValueError(
                            f"saddle_preconditioner is a {self._pp_G0.shape} matrix; the "
                            "pressure is a scalar, so it is a scalar or a 1x1 matrix.")
                    pp_base = self._pp_G0[0, 0]
                else:
                    pp_base = self._pp_G0
                self._pp_P_G0 = pp_base + sympy.Abs(dPF0_dp)
                fns_jacobian.append(self._pp_P_G0)

        self._forward_kernels = (self._uu_G0, self._uu_G1, self._uu_G2, self._uu_G3,
                                 self._up_G0, self._up_G1, self._up_G2, self._up_G3,
                                 self._pu_G0, self._pu_G1)
        if getattr(self, "_adjoint_kernels", False):
            # K^T block by block: uu transposed in place; the (u,p) block of
            # K^T is the transpose of K's (p,u) block and vice versa; pp is a
            # scalar. Same derivatives, trial and test exchanged.
            forward = list(self._forward_kernels)
            up_from_pu = _transpose_kernels(self._pu_G0, self._pu_G1, None, None, 1, dim, dim)
            pu_from_up = _transpose_kernels(self._up_G0, self._up_G1, self._up_G2, self._up_G3,
                                            dim, 1, dim)
            self._uu_G0, self._uu_G1, self._uu_G2, self._uu_G3 = _transpose_kernels(
                self._uu_G0, self._uu_G1, self._uu_G2, self._uu_G3, dim, dim, dim)
            self._up_G0, self._up_G1, self._up_G2, self._up_G3 = up_from_pu
            self._pu_G0, self._pu_G1, self._pu_G2, self._pu_G3 = pu_from_up
            fns_jacobian = [f for f in fns_jacobian if not any(f is g for g in forward)]
            fns_jacobian += [self._uu_G0, self._uu_G1, self._uu_G2, self._uu_G3,
                             self._up_G0, self._up_G1, self._up_G2, self._up_G3,
                             self._pu_G0, self._pu_G1, self._pu_G2, self._pu_G3]

        ## Lagrange-multiplier rows (block-constrained Stokes). Guarded: no-op
        ## for ordinary Stokes. Each multiplier h_k contributes an interior
        ## screening residual  f0 = eps_k * h_k  and a diagonal mass Jacobian
        ## hh_G0 = eps_k. The screening de-singularises the otherwise-empty
        ## interior h block; with no boundary coupling (M1) h is driven to 0.
        ## Boundary coupling (C, C^T) and off-diagonal blocks are added by the
        ## natural-bc loop in later milestones.
        self._h_F0 = []
        self._hh_G0 = []
        for mvar, eps in zip(self._multipliers, self._multiplier_screening):
            h_F0 = sympy.ImmutableDenseMatrix(sympy.Array([eps * mvar.sym[0]]).reshape(1))
            hh_G0 = sympy.ImmutableMatrix(
                derive_by_array_wrt_field(sympy.Array([eps * mvar.sym[0]]), mvar.sym).reshape(1, 1)
            )
            self._h_F0.append(h_F0)
            self._hh_G0.append(hh_G0)
            fns_residual.append(h_F0)
            fns_jacobian.append(hh_G0)

        ## Coupled volume fields (generalised continua). Guarded: no-op for
        ## ordinary Stokes. Field k has its own residual (f0, f1); the Jacobian
        ## holds every block touching it: its row against each column field
        ## (velocity, pressure, every coupled field) and the velocity and
        ## pressure rows against its column. Blocks are keyed by
        ## (row, column) with "u", "p" or the coupled field's index k, and a
        ## block that is identically zero is None (registered as NULL).
        self._coupled_residuals = []
        self._coupled_jacobians = {}
        if self._coupled_fields:
            columns = {"u": (U_list, L), "p": ([p_scalar], Gp)}
            rows = {"u": (_f0_flat, F1_for_jac), "p": (PF0_jac, None)}
            for k, coupled in enumerate(self._coupled_fields):
                c = coupled.field
                columns[k] = ([c.sym[0, i] for i in range(c.num_components)],
                              c.sym.jacobian(self.mesh.CoordinateSystem.N))
                c_F0 = sympy.ImmutableDenseMatrix(coupled.F0)
                c_F1 = None if coupled.F1 is None else sympy.ImmutableDenseMatrix(coupled.F1)
                self._coupled_residuals.append((c_F0, c_F1))
                fns_residual += [fn for fn in (c_F0, c_F1) if fn is not None]
                # The frozen (Picard) source is GUARDED: a coupled source is usually
                # written with the bare invariant Unknowns.Einv2 = sqrt(...), whose
                # derivative is 0/0 at rest, and the frozen form is differentiated as
                # written (for the Stokes rows the viscosity is an opaque expression
                # there, so it never arose). Unguarded, a cold solve's Picard step,
                # consistent_jacobian=False and the continuation blend all assembled
                # NaN (2026-10-11). The Newton source is the RAW form unwrapped
                # (_jacobian_unwrap guards it itself), so the full-Newton tangent is
                # unchanged; the residual is c_F0 / c_F1 above, also unchanged.
                rows[k] = tuple(
                    None if F is None else self._jacobian_source(
                        sympy.Array(F).applyfunc(_guard_sqrts),
                        newton_expr=_jacobian_unwrap(sympy.Array(F),
                                                     route=self._jit_route_in_use()))
                    for F in (coupled.F0, coupled.F1))

            for row, (f0, f1) in rows.items():
                for column, (values, gradient) in columns.items():
                    if row in ("u", "p") and column in ("u", "p"):
                        continue    # the Stokes blocks, built above
                    block = self._coupled_jacobian_block(f0, f1, values, gradient)
                    self._coupled_jacobians[(row, column)] = block
                    fns_jacobian += [G for G in block if G is not None]

        # Now natural bcs (compiled into boundary integral terms)
        # Need to loop on them all ...

        fns_bd_residual = []
        fns_bd_jacobian = []

        for index, bc in enumerate(self.natural_bcs):

            if bc.fn_f is not None:

                bd_F0  = sympy.Array(bc.fn_f)

                bc.fns["u_f0"] = sympy.ImmutableDenseMatrix(bd_F0)
                fns_bd_residual += [bc.fns["u_f0"]]

                # Boundary Jacobians follow the same PETSc [fc, gc, df, dg]
                # layout as the bulk blocks — build them with the same
                # explicit-index loops (the old permutedims form transposed
                # fc/gc here too; harmless only while every natural-BC
                # tangent happened to be symmetric).
                # The tangent is taken of the unwrapped term, as for the volume flux: a
                # named expression in fn_f (the viscosity in a Nitsche penalty) was a
                # constant to the derivative, and the tangent missed its dependence on
                # the unknowns (#1162). The residual stays exact.
                bd_f0_list = list(self._jacobian_source(sympy.Array(bc.fn_f).reshape(dim)))

                # uu_G0[fc, gc]         = d bd_F0[fc] / dU[gc]
                G0 = sympy.zeros(dim, dim)
                for fc in range(dim):
                    for gc in range(dim):
                        G0[fc, gc] = diff_wrt_field(bd_f0_list[fc], U_list[gc])

                # uu_G1[fc*dim + gc, dg] = d bd_F0[fc] / dL[gc, dg]
                G1 = sympy.zeros(dim * dim, dim)
                for fc in range(dim):
                    for gc in range(dim):
                        for dg in range(dim):
                            G1[fc * dim + gc, dg] = diff_wrt_field(bd_f0_list[fc], L[gc, dg])

                bc.fns["uu_G0"] = sympy.ImmutableMatrix(G0)
                bc.fns["uu_G1"] = sympy.ImmutableMatrix(G1)
                fns_bd_jacobian += [bc.fns["uu_G0"], bc.fns["uu_G1"]]

                # up_G0[fc, 0]          = d bd_F0[fc] / dp
                G0 = sympy.zeros(dim, 1)
                for fc in range(dim):
                    G0[fc, 0] = diff_wrt_field(bd_f0_list[fc], p_scalar)

                # up_G1[fc, dg]         = d bd_F0[fc] / d(dp/dx_dg)
                G1 = sympy.zeros(dim, dim)
                for fc in range(dim):
                    for dg in range(dim):
                        G1[fc, dg] = diff_wrt_field(bd_f0_list[fc], Gp[0, dg])

                bc.fns["up_G0"] = sympy.ImmutableMatrix(G0)
                bc.fns["up_G1"] = sympy.ImmutableMatrix(G1)
                fns_bd_jacobian += [bc.fns["up_G0"], bc.fns["up_G1"]]

                # Gradient boundary residual (f1_bd) and its Jacobians (g2, g3)
                # Used by Nitsche-type BCs; None for standard natural BCs.
                if bc.fn_F is not None:
                    bd_F1 = sympy.Array(bc.fn_F).reshape(dim, dim)
                    bc.fns["u_F1"] = sympy.ImmutableDenseMatrix(bd_F1)
                    fns_bd_residual += [bc.fns["u_F1"]]

                    # Nitsche gradient-traction depends on eta(grad v); unwrap +
                    # smooth-kink the Jacobian source so its tangent is Newton-
                    # consistent (same fix as the bulk). Residual u_F1 stays exact.
                    bd_F1_jac = self._jacobian_source(bd_F1)

                    # uu_G2[fc*dim + gc, df]          = d bd_F1[fc, df] / dU[gc]
                    G2 = sympy.zeros(dim * dim, dim)
                    for fc in range(dim):
                        for gc in range(dim):
                            for df in range(dim):
                                G2[fc * dim + gc, df] = diff_wrt_field(
                                    bd_F1_jac[fc, df], U_list[gc]
                                )

                    # uu_G3[fc*dim + gc, df*dim + dg] = d bd_F1[fc, df] / dL[gc, dg]
                    G3 = sympy.zeros(dim * dim, dim * dim)
                    for fc in range(dim):
                        for gc in range(dim):
                            for df in range(dim):
                                for dg in range(dim):
                                    G3[fc * dim + gc, df * dim + dg] = diff_wrt_field(
                                        bd_F1_jac[fc, df], L[gc, dg]
                                    )

                    bc.fns["uu_G2"] = sympy.ImmutableMatrix(G2)
                    bc.fns["uu_G3"] = sympy.ImmutableMatrix(G3)
                    fns_bd_jacobian += [bc.fns["uu_G2"], bc.fns["uu_G3"]]

                    # up_G2[fc, df]          = d bd_F1[fc, df] / dp
                    G2 = sympy.zeros(dim, dim)
                    for fc in range(dim):
                        for df in range(dim):
                            G2[fc, df] = diff_wrt_field(bd_F1[fc, df], p_scalar)

                    # up_G3[fc*dim + df, dg] = d bd_F1[fc, df] / d(dp/dx_dg)
                    G3 = sympy.zeros(dim * dim, dim)
                    for fc in range(dim):
                        for df in range(dim):
                            for dg in range(dim):
                                G3[fc * dim + df, dg] = diff_wrt_field(
                                    bd_F1[fc, df], Gp[0, dg]
                                )

                    bc.fns["up_G2"] = sympy.ImmutableMatrix(G2)
                    bc.fns["up_G3"] = sympy.ImmutableMatrix(G3)
                    fns_bd_jacobian += [bc.fns["up_G2"], bc.fns["up_G3"]]

                # Pressure boundary residual and Jacobians (pu, pp blocks)
                # Nitsche BCs provide fn_p (continuity-row boundary residual, g - u.n);
                # standard natural BCs have fn_p = None → zeros.
                if hasattr(bc, 'fn_p') and bc.fn_p is not None:
                    bd_PF0 = sympy.Array(bc.fn_p).reshape(1)
                    bc.fns["p_f0"] = sympy.ImmutableDenseMatrix(bd_PF0)
                    fns_bd_residual += [bc.fns["p_f0"]]

                    G0 = derive_by_array_wrt_field(bd_PF0, self.Unknowns.u.sym)
                    G1 = derive_by_array_wrt_field(bd_PF0, self.Unknowns.L)
                    bc.fns["pu_G0"] = sympy.ImmutableMatrix(G0.reshape(dim))
                    bc.fns["pu_G1"] = sympy.ImmutableMatrix(G1.reshape(dim*dim))
                    fns_bd_jacobian += [bc.fns["pu_G0"], bc.fns["pu_G1"]]
                else:
                    bc.fns["pu_G0"] = sympy.ImmutableMatrix(sympy.Matrix.zeros(rows=1, cols=dim))
                    bc.fns["pu_G1"] = sympy.ImmutableMatrix(sympy.Matrix.zeros(rows=dim, cols=dim))
                    fns_bd_jacobian += [bc.fns["pu_G0"], bc.fns["pu_G1"]]

                bc.fns["pp_G0"] = sympy.ImmutableMatrix([0])
                fns_bd_jacobian += [bc.fns["pp_G0"]]


        ## Lagrange-multiplier boundary coupling (block-constrained Stokes).
        ## For each constraint, the boundary contributes the symmetric pair
        ##   C^T :  field-0 traction   fn_f = h * n         (u-row, ∫_Γ h (n·δu))
        ##   C   :  field-2 constraint fn_h = n·u − g       (h-row, ∫_Γ ψ(n·u−g))
        ## off-diagonal boundary Jacobians  uh = ∂fn_f/∂h = n  (0, h)  and
        ## hu = ∂fn_h/∂u = n  (h, 0), plus the augmented-Lagrangian uu boundary
        ## stiffness uu = ∂fn_f/∂u = r·(n⊗n)  (0, 0) which conditions the [p,h]
        ## Schur complement (r=0 ⇒ bare KKT, uu=0). Guarded: no-op for ordinary
        ## Stokes.
        for cbc in self._block_constraint_bcs:
            n_row = cbc.normal           # sympy 1×dim Matrix
            g_sym = cbc.g
            r_sym = cbc.augmentation     # augmented-Lagrangian parameter
            H = sympy.Array(cbc.lam.sym).reshape(1)
            hsym = cbc.lam.sym[0]

            u_dot_n = sum(n_row[i] * self.u.sym[i] for i in range(dim))

            # u-row residual:  fn_f = h·n  +  r(n·u − g)·n
            # The r-term is the augmented-Lagrangian penalty: it adds a uu
            # boundary stiffness r·(n⊗n) that conditions the Schur complement
            # but does not change what the constraint ENFORCES (the h-row stays
            # the exact constraint). It does change what h IS: the traction is
            # h + r(n.u - g), and only the sum is r-independent. Stokes_Constrained
            # .traction() / .topography() return that sum; .multiplier() returns h.
            fn_f = sympy.Matrix(
                [(hsym + r_sym * (u_dot_n - g_sym)) * n_row[i] for i in range(dim)]
            ).as_immutable()
            cbc.fns["u_f0"] = sympy.ImmutableDenseMatrix(sympy.Array(fn_f).reshape(dim))
            fns_bd_residual += [cbc.fns["u_f0"]]

            # h-row constraint residual  fn_h = n·u − g
            fn_h = sympy.Array([u_dot_n - g_sym]).reshape(1)
            cbc.fns["h_f0"] = sympy.ImmutableDenseMatrix(fn_h)
            fns_bd_residual += [cbc.fns["h_f0"]]

            # uu (0, 0):  ∂fn_f/∂u = r·(n⊗n)  — AL stiffness (mirror Nitsche shape).
            # Explicit [fc, gc] placement like every other Jacobian block (the
            # content is symmetric, but no permutedims survives on principle —
            # see petsc-jacobian-layout.md).
            G0 = sympy.zeros(dim, dim)
            for fc in range(dim):
                for gc in range(dim):
                    G0[fc, gc] = diff_wrt_field(fn_f[fc], U_list[gc])
            cbc.fns["uu_G0"] = sympy.ImmutableMatrix(G0)
            fns_bd_jacobian += [cbc.fns["uu_G0"]]

            # uh (0, h):  ∂fn_f/∂h = n  — mirror the up_G0 (velocity,scalar) shape
            G0 = derive_by_array_wrt_field(sympy.Array(fn_f), H)
            cbc.fns["uh_G0"] = sympy.ImmutableMatrix(G0.reshape(dim))
            fns_bd_jacobian += [cbc.fns["uh_G0"]]

            # hu (h, 0):  ∂fn_h/∂u = n  — mirror the pu_G0 (scalar,velocity) shape
            G0 = derive_by_array_wrt_field(fn_h, self.Unknowns.u.sym)
            cbc.fns["hu_G0"] = sympy.ImmutableMatrix(G0.reshape(dim))
            fns_bd_jacobian += [cbc.fns["hu_G0"]]


        self._fns_bd_residual = fns_bd_residual
        self._fns_bd_jacobian = fns_bd_jacobian

        # generate JIT code.
        # first, we must specify the primary fields.
        # these are fields for which the corresponding sympy functions
        # should be replaced with the primary (instead of auxiliary) petsc
        # field value arrays. in this instance, we want to switch out
        # `self.u` and `self.p` for their primary field
        # petsc equivalents. without specifying this list,
        # the aux field equivalents will be used instead, which
        # will give incorrect results for non-linear problems.
        # note also that the order here is important.

        if self.verbose and uw.mpi.rank==0:
            print(f"Stokes: Jacobians complete, now compile", flush=True)

        prim_field_list = [self.u, self.p]
        if self._multipliers:
            prim_field_list = prim_field_list + list(self._multipliers)
        if self._coupled_fields:
            # DM field order: velocity, pressure, multipliers, coupled fields
            prim_field_list = prim_field_list + [c.field for c in self._coupled_fields]

        # Essential-BC value functions. (Block-constrained Stokes reduces the
        # interior multiplier DOFs by constraining them directly in the
        # PetscSection — see _constrain_interior_multipliers_in_section — so no
        # extra compiled essential-BC value is needed here.)
        bc_value_fns = [x.fn for x in self.essential_bcs]
        if self._coupled_essential_bcs:
            bc_value_fns = bc_value_fns + [bc.fn for _, bc in self._coupled_essential_bcs]

        _getext_result = getext(
            self.mesh,
            JITCallbackSet(
                residual=tuple(fns_residual),
                bcs=tuple(bc_value_fns),
                jacobian=tuple(fns_jacobian),
                bd_residual=tuple(fns_bd_residual),
                bd_jacobian=tuple(fns_bd_jacobian),
            ),
            prim_field_list,
            verbose=verbose,
            debug=debug,
            debug_name=debug_name,
            route=self._jit_route_in_use(),
            # Disk cache + rank-0-only compile: under MPI only rank 0 invokes
            # cc and publishes to the shared cache dir; the other ranks load
            # the compiled module. Without this, every rank compiles its own
            # copy of the (potentially enormous) pointwise module.
            cache=True,
        )
        self.compiled_extensions = _getext_result.ptrobj
        self.ext_dict = _getext_result.fn_dicts
        self.constants_manifest = _getext_result.constants_manifest
        self._current_jit_cache_key = _getext_result.cache_key

        self.is_setup = False

        return

    @timing.routine_timer_decorator
    def _setup_discretisation(self, verbose=False):
        """
        Most of what is in the init phase that is not called by _setup_terms()
        """

        # Grab the mesh
        mesh = self.mesh

        import xxhash
        import numpy as np

        xxh = xxhash.xxh64()
        xxh.update(np.ascontiguousarray(mesh.X.coords))
        mesh_dm_coord_hash = xxh.intdigest()

        # if we already set up the dm and the coordinates in the mesh dm have not
        # changed then we do not need to do everything here

        if self.dm is not None and self.mesh_dm_coordinate_hash == mesh_dm_coord_hash:
            if verbose and uw.mpi.rank == 0:
                print(f"SNES_Stokes_SaddlePt ({self.name}): Discretisation does not need to be rebuilt", flush=True)
            return

        if self.verbose:
            print(f"{uw.mpi.rank}: Building dm for {self.name}")

        # Keep a note of the coordinates that we use for this setup
        self.mesh_dm_coordinate_hash = mesh_dm_coord_hash

        cdef PtrContainer ext = self.compiled_extensions

        mesh = self.mesh
        u_degree = self.u.degree
        p_degree = self.p.degree
        p_continous = self.p.continuous

        if mesh.qdegree < u_degree:
            print(f"Caution - the mesh quadrature ({mesh.qdegree})is lower")
            print(f"than {u_degree} which is required by the {self.name} solver")

        self.dm_hierarchy = mesh.clone_dm_hierarchy()
        self.dm = self.dm_hierarchy[-1]

        if self.dm.getNumFields() == 0:

            if self.verbose:
               print(f"{uw.mpi.rank}: Building FE / quadrature for {self.name}", flush=True)


            # Both degree AND dual-space options must be set before createDefault().
            # The dual-space options control node placement on simplices: without them,
            # PETSc may choose a different nodal basis than the solver's weak form expects.
            # For P2 the defaults happen to be correct, but P3+ gets wrong node placement.

            options = PETSc.Options()
            options.setValue("private_{}_u_petscspace_degree".format(self.petsc_options_prefix), u_degree)
            options.setValue("private_{}_u_petscdualspace_lagrange_continuity".format(self.petsc_options_prefix), self.u.continuous)
            options.setValue("private_{}_u_petscdualspace_lagrange_node_endpoints".format(self.petsc_options_prefix), False)
            self.petsc_fe_u = PETSc.FE().createDefault(mesh.dim, mesh.dim, mesh.isSimplex, mesh.qdegree, "private_{}_u_".format(self.petsc_options_prefix), PETSc.COMM_SELF)
            self.petsc_fe_u.setName("velocity")
            self.petsc_fe_u_id = self.dm.getNumFields()
            self.dm.setField( self.petsc_fe_u_id, self.petsc_fe_u )

            options.setValue("private_{}_p_petscspace_degree".format(self.petsc_options_prefix), p_degree)
            options.setValue("private_{}_p_petscdualspace_lagrange_continuity".format(self.petsc_options_prefix), p_continous)
            options.setValue("private_{}_p_petscdualspace_lagrange_node_endpoints".format(self.petsc_options_prefix), False)

            self.petsc_fe_p = PETSc.FE().createDefault(mesh.dim,    1, mesh.isSimplex, mesh.qdegree, "private_{}_p_".format(self.petsc_options_prefix), PETSc.COMM_SELF)
            self.petsc_fe_p.setName("pressure")
            self.petsc_fe_p_id = self.dm.getNumFields()
            self.dm.setField( self.petsc_fe_p_id, self.petsc_fe_p)

            # Saddle-point Lagrange multiplier fields (block-constrained Stokes).
            # Registered as extra scalar fields (id 2, 3, ...) at the multiplier's
            # own degree (velocity P2 by default, so the trace reaches every
            # normal-trace DOF). Guarded: no-op for ordinary Stokes.
            for mvar in self._multipliers:
                h_degree = mvar.degree
                h_prefix = "private_{}_{}_".format(self.petsc_options_prefix, mvar._solver_field_name)
                options.setValue(h_prefix + "petscspace_degree", h_degree)
                options.setValue(h_prefix + "petscdualspace_lagrange_continuity", mvar.continuous)
                options.setValue(h_prefix + "petscdualspace_lagrange_node_endpoints", False)
                fe_h = PETSc.FE().createDefault(mesh.dim, 1, mesh.isSimplex, mesh.qdegree, h_prefix, PETSc.COMM_SELF)
                fe_h.setName(mvar._solver_field_name)
                mvar._solver_field_id = self.dm.getNumFields()
                self.dm.setField(mvar._solver_field_id, fe_h)

            # Coupled volume fields, after the multipliers, each at its own
            # degree, continuity and number of components. Guarded: no-op for
            # ordinary Stokes.
            for coupled in self._coupled_fields:
                c = coupled.field
                c_prefix = "private_{}_{}_".format(self.petsc_options_prefix, c._solver_field_name)
                options.setValue(c_prefix + "petscspace_degree", c.degree)
                options.setValue(c_prefix + "petscdualspace_lagrange_continuity", c.continuous)
                options.setValue(c_prefix + "petscdualspace_lagrange_node_endpoints", False)
                fe_c = PETSc.FE().createDefault(mesh.dim, c.num_components, mesh.isSimplex,
                                                mesh.qdegree, c_prefix, PETSc.COMM_SELF)
                fe_c.setName(c._solver_field_name)
                c._solver_field_id = self.dm.getNumFields()
                self.dm.setField(c._solver_field_id, fe_c)

        self.dm.createDS()
        # boundary terms on 3-D faces that are not at orientation 0 in their cell (#1188)
        CHKERRQ(UW_DMPairFaceQuadratureByOrientation((<DM>self.dm).dm))

        ## This part is done once on the solver dm ... not required every time we update the functions ...
        ## the values of the natural bcs can be updated

        cdef PetscInt ind=1
        cdef PetscInt [::1] comps_view  # for numpy memory view
        cdef PetscInt [::1] continuity_comps_view
        cdef DM cdm = self.dm

        # natural-bc index -> the boundary entry that carries its continuity-row term
        self._continuity_row_boundary_ids = {}

        for index,bc in enumerate(self.natural_bcs):

            if uw.mpi.rank == 0 and self.verbose:
                print("Setting bc {} ({})".format(index, bc.type))
                print(" - field:      {}".format(bc.f_id))
                print(" - component:  {}".format(bc.components))
                print(" - boundary:   {}".format(bc.boundary))
                print(" - fn:         {} ".format(bc.fn_f))

            boundary = bc.boundary
            value = mesh.boundaries[bc.boundary].value
            ind = value

            # use type 5 bc for `DM_BC_ESSENTIAL_FIELD` enum
            # use type 6 bc for `DM_BC_NATURAL_FIELD` enum

            bc_type = 6
            num_constrained_components = bc.components.shape[0]
            comps_view = bc.components
            bc = _add_boundary(cdm,
                                bc_type,
                                str(boundary+f"{bc.components}").encode('utf8'),
                                str("UW_Boundaries").encode('utf8'),
                                bc.f_id,  # field ID in the DM
                                num_constrained_components,
                                <const PetscInt *> &comps_view[0],
                                <void (*)() noexcept>NULL,
                                NULL,
                                1,
                                <const PetscInt *> &ind)


            self.natural_bcs[index] = self.natural_bcs[index]._replace(PETScID=bc, boundary_label_val=value)

            # A Nitsche condition has a term in the continuity rows as well. PETSc
            # integrates a boundary entry only for the field it is registered
            # with, so that term needs an entry of its own on the pressure field
            # (`_block_constraint_bcs` are registered once per field for the
            # same reason).
            if getattr(self.natural_bcs[index], "fn_p", None) is not None:
                continuity_comps = np.array([0], dtype=PETSc.IntType)
                continuity_comps_view = continuity_comps
                self._continuity_row_boundary_ids[index] = _add_boundary(cdm,
                                bc_type,
                                str(boundary + "_continuity").encode('utf8'),
                                str("UW_Boundaries").encode('utf8'),
                                1,  # pressure field: continuity-row term + pu Jacobian
                                continuity_comps.shape[0],
                                <const PetscInt *> &continuity_comps_view[0],
                                <void (*)() noexcept>NULL,
                                NULL,
                                1,
                                <const PetscInt *> &ind)


        # Lagrange-multiplier constraint boundaries (block-constrained Stokes).
        # PETSc evaluates a boundary entry's residual/Jacobian ONLY for the
        # field it was registered with (key.field = boundary field). So each
        # constraint registers the boundary TWICE: once for field 0 (carries the
        # u-row traction h·n and the uh Jacobian) and once for the multiplier
        # field (carries the h-row constraint n·u−g and the hu Jacobian).
        # Guarded: no-op for ordinary Stokes.
        cdef PetscInt [::1] cbc_comps_view
        cdef PetscInt [::1] cbc_hcomps_view
        for cbc in self._block_constraint_bcs:
            cbc_boundary = cbc.boundary
            cbc_value = mesh.boundaries[cbc_boundary].value
            ind = cbc_value
            cbc_fid_h = cbc.lam._solver_field_id

            cbc_comps = np.arange(mesh.dim, dtype=PETSc.IntType)
            cbc_comps_view = cbc_comps
            cbc.petsc_id_u = _add_boundary(cdm,
                                6,
                                str(cbc_boundary + "_constraint_u").encode('utf8'),
                                str("UW_Boundaries").encode('utf8'),
                                0,  # velocity field: u-row traction + uh Jacobian
                                cbc_comps.shape[0],
                                <const PetscInt *> &cbc_comps_view[0],
                                <void (*)() noexcept>NULL,
                                NULL,
                                1,
                                <const PetscInt *> &ind)

            cbc_hcomps = np.array([0], dtype=PETSc.IntType)
            cbc_hcomps_view = cbc_hcomps
            cbc.petsc_id_h = _add_boundary(cdm,
                                6,
                                str(cbc_boundary + "_constraint_h").encode('utf8'),
                                str("UW_Boundaries").encode('utf8'),
                                cbc_fid_h,  # multiplier field: h-row constraint + hu Jacobian
                                cbc_hcomps.shape[0],
                                <const PetscInt *> &cbc_hcomps_view[0],
                                <void (*)() noexcept>NULL,
                                NULL,
                                1,
                                <const PetscInt *> &ind)
            cbc.label_val = cbc_value


        for index,bc in enumerate(self.essential_bcs):
            if uw.mpi.rank == 0 and self.verbose:
                print("Setting bc {} ({})".format(index, bc.type))
                print(" - field:      {}".format(bc.f_id))
                print(" - component:  {}".format(bc.components))
                print(" - boundary:   {}".format(bc.boundary))
                print(" - fn:         {} ".format(bc.fn))
                print(flush=True)


            boundary = bc.boundary
            value = mesh.boundaries[bc.boundary].value
            ind = value

            # use type 5 bc for `DM_BC_ESSENTIAL_FIELD` enum
            # use type 6 bc for `DM_BC_NATURAL_FIELD` enum
            bc_type = 5
            fn_index = self.ext_dict.ebc[sympy.Matrix([[bc.fn]]).as_immutable()]
            num_constrained_components = bc.components.shape[0]
            comps_view = bc.components
            bc = _add_boundary(cdm,
                                bc_type,
                                str(boundary+f"{bc.components}").encode('utf8'),
                                str(boundary).encode('utf8'),
                                bc.f_id,  # field ID in the DM
                                num_constrained_components,
                                <const PetscInt *> &comps_view[0],
                                <void (*)() noexcept>ext.fns_bcs[fn_index],
                                NULL,
                                1,
                                <const PetscInt *> &ind)

            self.essential_bcs[index] = self.essential_bcs[index]._replace(PETScID=bc, boundary_label_val=value)

        # Essential conditions on coupled fields, on each field's DM id.
        # Guarded: no-op for ordinary Stokes.
        for index, (field, bc) in enumerate(self._coupled_essential_bcs):
            value = mesh.boundaries[bc.boundary].value
            petsc_id = _add_essential_boundary(cdm, ext, self.ext_dict, bc,
                                               field._solver_field_id, value)
            self._coupled_essential_bcs[index] = (
                field, bc._replace(PETScID=petsc_id, boundary_label_val=value))


        # Boundary-only multiplier reduction (block-constrained Stokes) is applied
        # LATER, in _setup_solver, by constraining the interior (off-constraint-
        # boundary) multiplier DOFs directly in the PetscSection
        # (_constrain_interior_multipliers_in_section). That path is both lossless
        # (the constraint-boundary closure is correct because createClosureIndex
        # has finalised the section) and refined-safe (no DMAddBoundary, which
        # cannot follow section creation). See that method for details.

        for coarse_dm in self.dm_hierarchy:
            self.dm.copyFields(coarse_dm)
            self.dm.copyDS(coarse_dm)

        self.is_setup = False

        return


    def _constrain_interior_multipliers_in_section(self):
        """Lossless, refined-safe boundary-only multiplier reduction.

        Block-constrained Stokes carries one Lagrange multiplier (field ``h``)
        per constraint as a full-domain field, but only its boundary trace is
        physical — the interior ``h`` DOFs are inert and merely inflate the
        ``[p,h]`` Schur block (~ndof/3 extra DOFs). Here we constrain every
        interior (off-constraint-boundary) ``h`` DOF DIRECTLY in the fine DM's
        local PetscSection, so they drop out of the GLOBAL system (smaller Schur
        block) while remaining present in the LOCAL vector at 0 (scatter-back
        stays size-correct, see below).

        This must run AFTER ``createClosureIndex`` (so the local section is
        finalised with the velocity Dirichlet constraints baked in AND the
        constraint-boundary closure is complete — the source of the earlier
        DMAddBoundary path's loss) and BEFORE any consumer of the GLOBAL section
        (the field-index fieldsplit grouping, the SNES, ``createFieldDecomposition``,
        the nullspace). Constraining in the section has no "after section creation"
        restriction, so it is also refined/FMG-safe — unlike the DMAddBoundary
        essential-field pin it replaces.

        Fine ``self.dm`` only: the coarse MG levels never carry an active ``h``
        field in the solve, and ``copyFields``/``copyDS`` copy discretisations and
        the DS (weak forms), not the section, so the velocity MG/FMG hierarchy and
        the field-index fieldsplit grouping are undisturbed (they only see the
        ``[p,h]`` block shrink).

        Note (scatter-back): PetscSection constraints remove DOFs from the GLOBAL
        section only; the LOCAL section still allocates them. The multiplier IS is
        built with ``unconstrained=False`` and takes every dof of every h-bearing
        point (two on each edge for a P3 ``h``), constrained or not, so the copy
        back into the full-domain ``h`` MeshVariable is size-correct without
        change.

        Why this is lossless (and why disabling it is NOT a "more accurate"
        reference). The interior ``h`` rows are the screening block alone,
        ``ε M_ii h_i + ε M_ib h_b = 0`` (no constraint or buoyancy source reaches
        the interior), so the interior multiplier is fully determined by the
        boundary trace, ``h_i = -M_ii^{-1} M_ib h_b`` — a *bounded* O(h_b)
        quantity that feeds back into the boundary row only at O(ε). At ε=1e-6 its
        effect on the physical solution is negligible: pinning ``h_i = 0`` instead
        moves a converged solve by ~1e-8 in velocity and ~1e-5 in topography
        (measured, 2-D annulus). So the pinned DOFs carry no physical signal.

        Disabling the reduction (``_reduce_interior_multiplier = False``) does NOT
        recover lost physics; it re-admits ~ndof/3 interior DOFs whose only
        coupling is the near-singular ``ε M_ii`` block, enlarging and
        ill-conditioning the ``[p,h]`` Schur complement. On a direct/well-converged
        solve the answer is essentially unchanged (lossless, as above); on an
        iterative grouped-Schur solve (e.g. ``snes_type=ksponly`` on the 3-D shell)
        the extra ill-conditioned DOFs degrade convergence and the solve can land
        on a different representative — which is the origin of the "answer moves a
        few percent / parallel spread worsens when off" behaviour. That is a
        conditioning effect, not evidence the knockout drops information. Keep it
        ON; it is the recommended, validated path.
        """
        from petsc4py import PETSc
        import numpy as np

        if not (self._block_constraint_bcs and self._reduce_interior_multiplier):
            return

        dm = self.dm
        Sold = dm.getLocalSection()
        cS, cE = Sold.getChart()
        nF = Sold.getNumFields()

        # 1. Boundary-trace KEEP set + interior-h set, per multiplier field.
        #    createClosureIndex has run, so getTransitiveClosure gives the
        #    COMPLETE closure — no boundary-trace h DOF is ever pinned (lossless).
        interior_pts = {}  # fid_h -> set(points to additionally constrain)
        for cbc in self._block_constraint_bcs:
            fid_h = cbc.lam._solver_field_id
            bvalue = self.mesh.boundaries[cbc.boundary].value
            bd_is = dm.getLabel("UW_Boundaries").getStratumIS(bvalue)
            # Guard for parallel: a rank owning no points with this label value
            # gets back a valid non-None PETSc.IS with size 0 (bool(bd_is) = True,
            # bd_is.handle != 0). Calling .getIndices() on that IS segfaults.
            # `if bd_is` catches the null-handle case; `.getSize() > 0` catches
            # the valid-but-empty case that None / handle checks miss (issue #291).
            keep = set()
            if bd_is and bd_is.getSize() > 0:
                for bp in bd_is.getIndices().tolist():
                    keep.update(dm.getTransitiveClosure(bp)[0].tolist())
            iset = interior_pts.setdefault(fid_h, set())
            for p in range(cS, cE):
                if Sold.getFieldDof(p, fid_h) > 0 and p not in keep:
                    iset.add(p)

        # Nothing to constrain on any rank (e.g. boundary-only multiplier
        # discretisation). COLLECTIVE, and reached on every rank: the global
        # section is rebuilt below, so a rank with nothing of its own to
        # constrain (one without cells, say) goes through it with its peers.
        if not uw.mpi.comm.allreduce(int(any(interior_pts.values())), op=uw.MPI.MAX):
            return

        # 2. Build a new local section mirroring the old (chart, fields, dofs and
        #    ALL existing constraints) plus the new interior-h constraints.
        Snew = PETSc.Section().create(comm=dm.getComm())
        Snew.setNumFields(nF)
        Snew.setChart(cS, cE)
        for f in range(nF):
            Snew.setFieldComponents(f, Sold.getFieldComponents(f))
            Snew.setFieldName(f, Sold.getFieldName(f))

        # 2a. DOFs and constraint DOF COUNTS — must precede setUp().
        #     extra_field[(p, f)] = field-local index list of the ADDED constraints
        extra_field = {}
        for p in range(cS, cE):
            Snew.setDof(p, Sold.getDof(p))
            addl_total = 0
            for f in range(nF):
                fdof = Sold.getFieldDof(p, f)
                Snew.setFieldDof(p, f, fdof)
                fc = Sold.getFieldConstraintDof(p, f)
                add_here = 0
                if p in interior_pts.get(f, ()):
                    # Constrain ALL (currently unconstrained) DOFs of this field
                    # at this point — for a scalar h that is the single dof 0.
                    old_ind = Sold.getFieldConstraintIndices(p, f)
                    old_set = set(old_ind.tolist()) if old_ind is not None else set()
                    new_idx = [i for i in range(fdof) if i not in old_set]
                    if new_idx:
                        extra_field[(p, f)] = new_idx
                        add_here = len(new_idx)
                Snew.setFieldConstraintDof(p, f, fc + add_here)
                addl_total += add_here
            Snew.setConstraintDof(p, Sold.getConstraintDof(p) + addl_total)

        # The field symmetries orient multi-dof edges and faces in reversed
        # cells; without them a P3 velocity was read in the wrong order next
        # to every such edge, and the constrained solve came out 26% low.
        copy_section_symmetries(Sold, Snew)
        Snew.setUp()

        # 2b. Constraint INDICES — must follow setUp(). Rebuild the point-local
        #     aggregate from the field views so the cross-field offset convention
        #     stays internally consistent (offset of field f = sum of lower fdof).
        for p in range(cS, cE):
            point_local = []
            field_offset = 0
            for f in range(nF):
                fdof = Sold.getFieldDof(p, f)
                old_ind = Sold.getFieldConstraintIndices(p, f)
                fidx = set(old_ind.tolist()) if old_ind is not None else set()
                if (p, f) in extra_field:
                    fidx |= set(extra_field[(p, f)])
                if fidx:
                    fidx = sorted(fidx)
                    Snew.setFieldConstraintIndices(p, f, np.array(fidx, dtype=PETSc.IntType))
                    point_local.extend(field_offset + i for i in fidx)
                field_offset += fdof
            if point_local:
                Snew.setConstraintIndices(p, np.array(sorted(point_local), dtype=PETSc.IntType))

        dm.setLocalSection(Snew)
        # Force the global-section rebuild (and fail fast if malformed); the
        # constrained interior-h DOFs are now excluded from the global system.
        dm.getGlobalSection()

        return


    @timing.routine_timer_decorator
    def _setup_solver(self, verbose=False, _rewire_only=False):

        if self.is_setup == True:
            if verbose and uw.mpi.rank == 0:
                print(f"Stokes Saddle Pt ({self.name}): SNES solver does not need to be rebuilt", flush=True)
            return

        # set functions
        cdef PetscInt ind=1
        cdef PetscInt [::1] comps_view  # for numpy memory view
        cdef DM cdm = self.dm
        cdef DS ds =  self.dm.getDS()
        cdef PtrContainer ext = self.compiled_extensions

        i_res = self.ext_dict.res

        PetscDSSetResidual(ds.ds, 0, ext.fns_residual[i_res[self._u_F0]], ext.fns_residual[i_res[self._u_F1]])
        PetscDSSetResidual(ds.ds, 1, ext.fns_residual[i_res[self._p_F0]],                          NULL)

        i_jac = self.ext_dict.jac

        PetscDSSetJacobian(              ds.ds, 0, 0, ext.fns_jacobian[i_jac[self._uu_G0]], ext.fns_jacobian[i_jac[self._uu_G1]], ext.fns_jacobian[i_jac[self._uu_G2]], ext.fns_jacobian[i_jac[self._uu_G3]])
        PetscDSSetJacobian(              ds.ds, 0, 1, ext.fns_jacobian[i_jac[self._up_G0]], ext.fns_jacobian[i_jac[self._up_G1]], ext.fns_jacobian[i_jac[self._up_G2]], ext.fns_jacobian[i_jac[self._up_G3]])
        if getattr(self, "_adjoint_kernels", False):
            # the transposed (p,u) block carries the flux derivatives of K's (u,p) block
            PetscDSSetJacobian(              ds.ds, 1, 0, ext.fns_jacobian[i_jac[self._pu_G0]], ext.fns_jacobian[i_jac[self._pu_G1]], ext.fns_jacobian[i_jac[self._pu_G2]], ext.fns_jacobian[i_jac[self._pu_G3]])
        else:
            PetscDSSetJacobian(              ds.ds, 1, 0, ext.fns_jacobian[i_jac[self._pu_G0]], ext.fns_jacobian[i_jac[self._pu_G1]],                                 NULL,                                 NULL)
        PetscDSSetJacobianPreconditioner(ds.ds, 0, 0, ext.fns_jacobian[i_jac[self._uu_G0]], ext.fns_jacobian[i_jac[self._uu_G1]], ext.fns_jacobian[i_jac[self._uu_G2]], ext.fns_jacobian[i_jac[self._uu_G3]])
        PetscDSSetJacobianPreconditioner(ds.ds, 0, 1, ext.fns_jacobian[i_jac[self._up_G0]], ext.fns_jacobian[i_jac[self._up_G1]], ext.fns_jacobian[i_jac[self._up_G2]], ext.fns_jacobian[i_jac[self._up_G3]])
        if getattr(self, "_adjoint_kernels", False):
            PetscDSSetJacobianPreconditioner(ds.ds, 1, 0, ext.fns_jacobian[i_jac[self._pu_G0]], ext.fns_jacobian[i_jac[self._pu_G1]], ext.fns_jacobian[i_jac[self._pu_G2]], ext.fns_jacobian[i_jac[self._pu_G3]])
        else:
            PetscDSSetJacobianPreconditioner(ds.ds, 1, 0, ext.fns_jacobian[i_jac[self._pu_G0]], ext.fns_jacobian[i_jac[self._pu_G1]],                                 NULL,                                 NULL)
        PetscDSSetJacobianPreconditioner(ds.ds, 1, 1, ext.fns_jacobian[i_jac[self._pp_P_G0]],                                 NULL,                                 NULL,                                 NULL)
        if self._pp_J_G0 is not None:
            # a constraint that depends on the pressure: its (1,1) tangent. The
            # gradient term is g1 (value test, gradient trial); in the adjoint's
            # transposed operator it is g2, the same scalar block's other slot.
            if self._pp_J_G1 is None:
                PetscDSSetJacobian(      ds.ds, 1, 1, ext.fns_jacobian[i_jac[self._pp_J_G0]],                                 NULL,                                 NULL,                                 NULL)
            elif getattr(self, "_adjoint_kernels", False):
                PetscDSSetJacobian(      ds.ds, 1, 1, ext.fns_jacobian[i_jac[self._pp_J_G0]],                                 NULL, ext.fns_jacobian[i_jac[self._pp_J_G1]],           NULL)
            else:
                PetscDSSetJacobian(      ds.ds, 1, 1, ext.fns_jacobian[i_jac[self._pp_J_G0]], ext.fns_jacobian[i_jac[self._pp_J_G1]],           NULL,                                 NULL)

        # Lagrange-multiplier rows (block-constrained Stokes). Guarded: no-op
        # for ordinary Stokes. Register the interior screening residual and the
        # diagonal mass Jacobian/preconditioner on each multiplier's field.
        #
        # multiplier_schur_pc reachability (#486, resolved by tracing PETSc
        # fieldsplit.c): the flag swaps only the Pmat (h,h) block below. With
        # schur_precondition=selfp the Schur preconditioner Sp is assembled by
        # MatSchurComplementGetPmat from sub-matrices split out of the AMAT
        # whenever pc_fieldsplit_diag_use_amat is set (jac->mat[1], not
        # jac->pmat[1]) — so under this class's defaults (selfp +
        # diag_use_amat) the swapped block is provably never read. It IS read
        # under schur_precondition=a11 (Sp = the grouped [p,h] Pmat block) and
        # under a monolithic direct factorisation of the Pmat. An explicit
        # opt-in silently doing nothing is exactly the #477 class -> record
        # AND warn (unlike the auto declines, this one earns the warning).
        if self._multipliers and self._multiplier_schur_pc:
            _opts = self.petsc_options
            _schur_pre = (_opts.getString("pc_fieldsplit_schur_precondition")
                          if _opts.hasName("pc_fieldsplit_schur_precondition")
                          else "")
            _pc_type = (_opts.getString("pc_type")
                        if _opts.hasName("pc_type") else "")
            # Read the VALUE, not the key's presence: diag_use_amat set to
            # "false" means the Pmat block IS read and the opt-in is live
            # (measured: Schur pre differs by rel-Frobenius 0.30 flag-on/off).
            _diag_amat = _opts.getBool("pc_fieldsplit_diag_use_amat", False)
            if (_schur_pre != "a11" and _diag_amat
                    and _pc_type not in ("lu", "cholesky")):
                self._record_pc_fallback(
                    "multiplier_schur_pc",
                    requested="1/mu multiplier Schur mass (Pmat h,h block)",
                    installed="unread — selfp builds Sp from the Amat A11 block",
                    reason="declined",
                    detail=f"pc_fieldsplit_schur_precondition="
                           f"'{_schur_pre or 'selfp'}' with diag_use_amat: the "
                           f"Pmat (h,h) block never reaches the Schur "
                           f"preconditioner; set schur_precondition='a11' (or "
                           f"factorise the Pmat directly) to make the opt-in "
                           f"live")
                if uw.mpi.rank == 0:
                    import warnings
                    warnings.warn(
                        f"[{self.name}] multiplier_schur_pc=True has no effect "
                        f"under pc_fieldsplit_schur_precondition="
                        f"'{_schur_pre or 'selfp'}' with diag_use_amat: the "
                        f"1/mu multiplier Schur mass is written into the Pmat "
                        f"(h,h) block, which selfp never reads (Sp is built "
                        f"from the Amat). Use "
                        f"petsc_options['pc_fieldsplit_schur_precondition'] = "
                        f"'a11' to make it live. See solver.pc_fallbacks.",
                        stacklevel=2,
                    )
        for k, mvar in enumerate(self._multipliers):
            fid = mvar._solver_field_id
            # Operator (Amat) (lambda,lambda) block is ALWAYS the true screening eps so
            # Newton stays exact; only the preconditioner (Pmat) block swaps to the 1/mu
            # Schur mass when _multiplier_schur_pc is on (pure-Pmat, can't corrupt Newton —
            # the exact analog of pressure's _pp_G0 living only in JacobianPreconditioner).
            # Reuse pressure's already-compiled _pp_G0 (= 1/mu, same scaling) so there is
            # NO extra JIT term (the 1/mu Piecewise of SolCx is otherwise compiled twice).
            hh_pc = self._pp_G0 if self._multiplier_schur_pc else self._hh_G0[k]
            PetscDSSetResidual(ds.ds, fid, ext.fns_residual[i_res[self._h_F0[k]]], NULL)
            PetscDSSetJacobian(              ds.ds, fid, fid, ext.fns_jacobian[i_jac[self._hh_G0[k]]], NULL, NULL, NULL)
            PetscDSSetJacobianPreconditioner(ds.ds, fid, fid, ext.fns_jacobian[i_jac[hh_pc]], NULL, NULL, NULL)

        # Coupled volume fields: residual on each field, and every Jacobian
        # block touching one, as operator and preconditioner alike. Guarded:
        # no-op for ordinary Stokes.
        if self._coupled_fields:
            field_ids = {"u": 0, "p": 1}
            for k, coupled in enumerate(self._coupled_fields):
                field_ids[k] = coupled.field._solver_field_id
                c_F0, c_F1 = self._coupled_residuals[k]
                PetscDSSetResidual(ds.ds, field_ids[k],
                                   _residual_fn(ext, i_res, c_F0), _residual_fn(ext, i_res, c_F1))
            for (row, column), block in self._coupled_jacobians.items():
                if all(G is None for G in block):
                    continue
                PetscDSSetJacobian(ds.ds, field_ids[row], field_ids[column],
                                   _jacobian_fn(ext, i_jac, block[0]), _jacobian_fn(ext, i_jac, block[1]),
                                   _jacobian_fn(ext, i_jac, block[2]), _jacobian_fn(ext, i_jac, block[3]))
                PetscDSSetJacobianPreconditioner(ds.ds, field_ids[row], field_ids[column],
                                   _jacobian_fn(ext, i_jac, block[0]), _jacobian_fn(ext, i_jac, block[1]),
                                   _jacobian_fn(ext, i_jac, block[2]), _jacobian_fn(ext, i_jac, block[3]))

        cdef DMLabel c_label

        for index, bc in enumerate(self.natural_bcs):

            boundary = bc.boundary
            boundary_id = bc.PETScID
            # the entry on the pressure field, where the condition has one:
            # PETSc integrates the continuity-row residual and the pu block
            # from that entry only
            continuity_boundary_id = self._continuity_row_boundary_ids.get(index, boundary_id)

            value = self.mesh.boundaries[bc.boundary].value
            bc_label = self.dm.getLabel("UW_Boundaries")

            label_val = value

            i_bd_res = self.ext_dict.bd_res
            i_bd_jac = self.ext_dict.bd_jac

            c_label = bc_label


            if bc.fn_f is not None:

                _has_f1 = "u_F1" in bc.fns

                # Velocity boundary residual: f0 (value) + f1 (gradient, if present)
                if _has_f1:
                    CHKERRQ(UW_PetscDSSetBdResidual(ds.ds, c_label.dmlabel, label_val, boundary_id,
                                    0, 0,
                                    ext.fns_bd_residual[i_bd_res[bc.fns["u_f0"]]],
                                    ext.fns_bd_residual[i_bd_res[bc.fns["u_F1"]]],
                                    ))
                else:
                    CHKERRQ(UW_PetscDSSetBdResidual(ds.ds, c_label.dmlabel, label_val, boundary_id,
                                    0, 0,
                                    ext.fns_bd_residual[i_bd_res[bc.fns["u_f0"]]],
                                    NULL,
                                    ))

                # Pressure boundary residual (Nitsche: f0_p = g - u.n)
                if "p_f0" in bc.fns:
                    CHKERRQ(UW_PetscDSSetBdResidual(ds.ds, c_label.dmlabel, label_val, continuity_boundary_id,
                                    1, 0,
                                    ext.fns_bd_residual[i_bd_res[bc.fns["p_f0"]]],
                                    NULL))
                else:
                    CHKERRQ(UW_PetscDSSetBdResidual(ds.ds, c_label.dmlabel, label_val, boundary_id, 1, 0, NULL, NULL))

                # Velocity-velocity boundary Jacobian: g0, g1 always; g2, g3 if f1_bd present
                if _has_f1:
                    CHKERRQ(UW_PetscDSSetBdJacobian(ds.ds, c_label.dmlabel, label_val, boundary_id,
                                    0, 0, 0,
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["uu_G0"]]],
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["uu_G1"]]],
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["uu_G2"]]],
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["uu_G3"]]],
                                    ))
                else:
                    CHKERRQ(UW_PetscDSSetBdJacobian(ds.ds, c_label.dmlabel, label_val, boundary_id,
                                    0, 0, 0,
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["uu_G0"]]],
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["uu_G1"]]],
                                    NULL, NULL,
                                    ))

                # Velocity-pressure boundary Jacobian
                if _has_f1:
                    CHKERRQ(UW_PetscDSSetBdJacobian(ds.ds, c_label.dmlabel, label_val, boundary_id,
                                    0, 1, 0,
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["up_G0"]]],
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["up_G1"]]],
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["up_G2"]]],
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["up_G3"]]],
                                    ))
                else:
                    CHKERRQ(UW_PetscDSSetBdJacobian(ds.ds, c_label.dmlabel, label_val, boundary_id,
                                    0, 1, 0,
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["up_G0"]]],
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["up_G1"]]],
                                    NULL, NULL))

                # Pressure-velocity boundary Jacobian (pu block)
                CHKERRQ(UW_PetscDSSetBdJacobian(ds.ds, c_label.dmlabel, label_val, continuity_boundary_id,
                                1, 0, 0,
                                ext.fns_bd_jacobian[i_bd_jac[bc.fns["pu_G0"]]],
                                ext.fns_bd_jacobian[i_bd_jac[bc.fns["pu_G1"]]],
                                NULL, NULL))

                # Pressure-pressure boundary Jacobian (pp block)
                CHKERRQ(UW_PetscDSSetBdJacobian(ds.ds, c_label.dmlabel, label_val, boundary_id,
                                1, 1, 0,
                                ext.fns_bd_jacobian[i_bd_jac[bc.fns["pp_G0"]]],
                                NULL, NULL, NULL))

                # Preconditioner: mirror the Jacobian structure
                if _has_f1:
                    CHKERRQ(UW_PetscDSSetBdJacobianPreconditioner(ds.ds, c_label.dmlabel, label_val, boundary_id,
                                    0, 0, 0,
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["uu_G0"]]],
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["uu_G1"]]],
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["uu_G2"]]],
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["uu_G3"]]],
                                    ))
                else:
                    CHKERRQ(UW_PetscDSSetBdJacobianPreconditioner(ds.ds, c_label.dmlabel, label_val, boundary_id,
                                    0, 0, 0,
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["uu_G0"]]],
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["uu_G1"]]],
                                    NULL, NULL,
                                    ))

                if _has_f1:
                    CHKERRQ(UW_PetscDSSetBdJacobianPreconditioner(ds.ds, c_label.dmlabel, label_val, boundary_id,
                                    0, 1, 0,
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["up_G0"]]],
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["up_G1"]]],
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["up_G2"]]],
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["up_G3"]]],
                                    ))
                else:
                    CHKERRQ(UW_PetscDSSetBdJacobianPreconditioner(ds.ds, c_label.dmlabel, label_val, boundary_id,
                                    0, 1, 0,
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["up_G0"]]],
                                    ext.fns_bd_jacobian[i_bd_jac[bc.fns["up_G1"]]],
                                    NULL, NULL))

                CHKERRQ(UW_PetscDSSetBdJacobianPreconditioner(ds.ds, c_label.dmlabel, label_val, continuity_boundary_id,
                                1, 0, 0,
                                ext.fns_bd_jacobian[i_bd_jac[bc.fns["pu_G0"]]],
                                ext.fns_bd_jacobian[i_bd_jac[bc.fns["pu_G1"]]],
                                NULL, NULL))

                CHKERRQ(UW_PetscDSSetBdJacobianPreconditioner(ds.ds, c_label.dmlabel, label_val, boundary_id,
                                1, 1, 0,
                                ext.fns_bd_jacobian[i_bd_jac[bc.fns["pp_G0"]]],
                                NULL, NULL, NULL))

        # Lagrange-multiplier boundary coupling DS registration (block-constrained
        # Stokes). Attaches the field-0 traction, field-h constraint, and the
        # off-diagonal uh/hu boundary Jacobians to each constraint's boundary
        # region. Guarded: no-op for ordinary Stokes.
        if self._block_constraint_bcs:
            i_bd_res = self.ext_dict.bd_res
            i_bd_jac = self.ext_dict.bd_jac
            c_label = self.dm.getLabel("UW_Boundaries")
            for cbc in self._block_constraint_bcs:
                label_val = cbc.label_val
                fid_h = cbc.lam._solver_field_id
                bid_u = cbc.petsc_id_u   # boundary entry registered for field 0
                bid_h = cbc.petsc_id_h   # boundary entry registered for field h

                # --- field-0 entry: u-row residual + uu (AL) + uh Jacobians ---
                # traction + AL penalty residual  fn_f = h n + r(n·u−g) n
                CHKERRQ(UW_PetscDSSetBdResidual(ds.ds, c_label.dmlabel, label_val, bid_u,
                                0, 0,
                                ext.fns_bd_residual[i_bd_res[cbc.fns["u_f0"]]],
                                NULL))
                # uu (0, 0):  ∂fn_f/∂u = r·(n⊗n)  — augmented-Lagrangian stiffness
                CHKERRQ(UW_PetscDSSetBdJacobian(ds.ds, c_label.dmlabel, label_val, bid_u,
                                0, 0, 0,
                                ext.fns_bd_jacobian[i_bd_jac[cbc.fns["uu_G0"]]],
                                NULL, NULL, NULL))
                CHKERRQ(UW_PetscDSSetBdJacobianPreconditioner(ds.ds, c_label.dmlabel, label_val, bid_u,
                                0, 0, 0,
                                ext.fns_bd_jacobian[i_bd_jac[cbc.fns["uu_G0"]]],
                                NULL, NULL, NULL))
                # uh (0, h):  ∂fn_f/∂h = n
                CHKERRQ(UW_PetscDSSetBdJacobian(ds.ds, c_label.dmlabel, label_val, bid_u,
                                0, fid_h, 0,
                                ext.fns_bd_jacobian[i_bd_jac[cbc.fns["uh_G0"]]],
                                NULL, NULL, NULL))
                CHKERRQ(UW_PetscDSSetBdJacobianPreconditioner(ds.ds, c_label.dmlabel, label_val, bid_u,
                                0, fid_h, 0,
                                ext.fns_bd_jacobian[i_bd_jac[cbc.fns["uh_G0"]]],
                                NULL, NULL, NULL))

                # --- field-h entry: h-row constraint + hu Jacobian ---
                # constraint residual  fn_h = n·u − g
                CHKERRQ(UW_PetscDSSetBdResidual(ds.ds, c_label.dmlabel, label_val, bid_h,
                                fid_h, 0,
                                ext.fns_bd_residual[i_bd_res[cbc.fns["h_f0"]]],
                                NULL))
                # hu (h, 0):  ∂fn_h/∂u = n
                CHKERRQ(UW_PetscDSSetBdJacobian(ds.ds, c_label.dmlabel, label_val, bid_h,
                                fid_h, 0, 0,
                                ext.fns_bd_jacobian[i_bd_jac[cbc.fns["hu_G0"]]],
                                NULL, NULL, NULL))
                CHKERRQ(UW_PetscDSSetBdJacobianPreconditioner(ds.ds, c_label.dmlabel, label_val, bid_h,
                                fid_h, 0, 0,
                                ext.fns_bd_jacobian[i_bd_jac[cbc.fns["hu_G0"]]],
                                NULL, NULL, NULL))

        if verbose:
            print(f"Weak form (DS)", flush=True)
            UW_PetscDSViewWF(ds.ds)
            print(f"=============", flush=True)

            print(f"Weak form(s) (Natural Boundaries)", flush=True)
            for index, boundary in enumerate(self.natural_bcs):
                UW_PetscDSViewBdWF(ds.ds, boundary.PETScID)
                if index in self._continuity_row_boundary_ids:
                    UW_PetscDSViewBdWF(ds.ds, self._continuity_row_boundary_ids[index])


        # self.dm.setUp()
        # self.dm.ds.setUp()

        # Set constants on DS before copying to coarse levels
        self._set_constants_on_ds(ds)

        # Propagate updated DS to coarse DMs (both paths need this — DS
        # holds the pointwise function pointers we just changed).
        for coarse_dm in self.dm_hierarchy:
            if not _rewire_only:
                self.dm.copyFields(coarse_dm)
            self.dm.copyDS(coarse_dm)

        if not _rewire_only:
            for coarse_dm in self.dm_hierarchy:
                coarse_dm.createClosureIndex(None)

            # Boundary-only multiplier reduction: constrain the interior h DOFs
            # directly in the (now finalised) fine local section. Lossless and
            # refined-safe; must precede the fieldsplit grouping / SNES / field
            # decomposition so they see the shrunken [p,h] global block.
            self._constrain_interior_multipliers_in_section()

            # Block-constrained or coupled: group [velocity, coupled fields] and
            # [pressure, multipliers] into the two Schur factors by DM FIELD
            # INDEX, so the velocity block keeps its DM hierarchy for geometric
            # MG/FMG. Must precede setFromOptions.
            if self._block_constraint_bcs or self._coupled_fields:
                self._setup_block_fieldsplit_options()
            else:
                self._clear_block_fieldsplit_options()

            self._withdraw_block_size_if_not_node_blocked(
                "velocity", prefix="fieldsplit_velocity_")

            self.snes = PETSc.SNES().create(PETSc.COMM_WORLD)
            self.snes.setDM(self.dm)
            self.snes.setOptionsPrefix(self.petsc_options_prefix)
            self.snes.setFromOptions()

            CHKERRQ( UW_DMPlexSetSNESLocalFEM(cdm.dm, PETSC_FALSE, NULL) )

            # Setup subdms here too.
            # These will be used to copy back/forth SNES solutions
            # into user facing variables.

            names, isets, dms = self.dm.createFieldDecomposition()
            self._subdict = {}
            for index,name in enumerate(names):
                self._subdict[name] = (isets[index],dms[index])

            self._attach_stokes_nullspace()

        self.is_setup = True
        self._form_facts = None     # forms (re)built: cached symbolic facts are stale
        self.constitutive_model._solver_is_setup = True

    def set_active_region(self, region_label_name, region_label_value):
        """Not available: solve on a region with ``mesh.extract_region`` instead.

        This configured a region discrete system (``DMSetRegionDS``) so that
        only one region's cells were assembled. It did not work (#1154):
        - the first residual evaluation segfaulted inside PETSc, while
          inserting the essential boundary values (``ISGetIndices`` in
          ``DMProjectLocal_Generic_Plex``);
        - the region value was never used, and PETSc takes a labelled system's
          cells from the label's stratum at value 1, which a region label does
          not carry;
        - with no label, the default system would still be assembled on the
          cells meant to be inactive.

        The design record (docs/developer/design/submesh-solver-architecture.md,
        2026-04-05) took ``mesh.extract_region`` as the route instead. Raised
        on every rank alike, from the call's arguments alone.

        Parameters
        ----------
        region_label_name : str
            DM label name of the region.
        region_label_value : int
            Label value of the region.
        """
        raise NotImplementedError(
            f"set_active_region({region_label_name!r}, {region_label_value}): region "
            "discrete systems are not supported (the solve segfaulted inside PETSc, "
            "and the region value was never applied: #1154). Solve on the region's "
            "own mesh instead: sub = mesh.extract_region(...), with a solver on sub.")

    def compute_volume_residual_fields(
        self,
        time=None,
        verbose=False,
        cell_indices=None,
        residual_field_id=None,
        include_boundary_terms=False,
    ):
        """Return PETSc FEM residual fields in each solver field's local layout.

        This is a low-level diagnostic hook for post-processing derived
        boundary quantities such as consistent-boundary-flux traction. By
        default it calls PETSc's ``DMPlexSNESComputeResidualFEM`` directly. If
        ``cell_indices`` is supplied, it instead calls
        a UW wrapper around ``DMPlexComputeResidualByKey`` on a cloned DM with
        a copied ``PetscDS`` that has no registered boundary objects, so the
        selected-cell path returns volume terms only. Set
        ``include_boundary_terms=True`` to call PETSc's original keyed
        residual behavior, which appends registered boundary residuals. The
        returned arrays are local to each rank and have the same flat layout as
        the corresponding MeshVariable PETSc vector.
        """
        cdef DM _time_dm_residual
        cdef DM dm
        cdef Vec xvec
        cdef Vec fvec
        cdef PetscFormKey key
        cdef IS ccell_is
        cdef PetscReal residual_time = 0.0
        cdef PetscReal implicit_form_time = <PetscReal>-1.7976931348623157e308

        self._build(verbose, False, None)

        if time is not None:
            t_nd = self._nondimensional_time(time)
            _time_dm_residual = self.dm
            UW_DMSetTime(_time_dm_residual.dm, t_nd)
            residual_time = <PetscReal>t_nd

        self.mesh.update_lvec()
        self.dm.setAuxiliaryVec(self.mesh.lvec, None)
        self.mesh._verify_integration_rule(getattr(self, "petsc_fe_u", None))
        self._update_constants()

        gvec = self.dm.getGlobalVec()
        xlocal = self.dm.getLocalVec()
        flocal = self.dm.getLocalVec()
        gvec.setArray(0.0)
        xlocal.setArray(0.0)
        flocal.setArray(0.0)

        try:
            for name, var in self.fields.items():
                sgvec = gvec.getSubVector(self._subdict[name][0])
                subdm = self._subdict[name][1]
                subdm.localToGlobal(var.vec, sgvec)
                gvec.restoreSubVector(self._subdict[name][0], sgvec)

            self.dm.globalToLocal(gvec, xlocal)

            dm = self.dm
            xvec = xlocal
            fvec = flocal
            # Constrained (Dirichlet) DOFs are ABSENT from the global vector, so the
            # round trip above leaves them ZERO in xlocal: insert the essential
            # values before integrating, exactly as _assemble_volume_reaction does,
            # or the residual is garbage wherever g != 0 (issues #407/#411 — this
            # duplicated variant missed the #407 fix).
            CHKERRQ(DMPlexInsertBoundaryValues(dm.dm, PETSC_TRUE, xvec.vec,
                                               residual_time, NULL, NULL, NULL))
            if cell_indices is None:
                CHKERRQ(DMPlexSNESComputeResidualFEM(dm.dm, xvec.vec, fvec.vec, NULL))
            else:
                if residual_field_id is None:
                    residual_field_id = 0
                cell_is = PETSc.IS().createGeneral(
                    list(cell_indices), comm=PETSc.COMM_SELF
                )
                try:
                    ccell_is = cell_is
                    key.label = NULL
                    key.value = 0
                    key.field = <PetscInt>residual_field_id
                    key.part = 0
                    if include_boundary_terms:
                        CHKERRQ(DMPlexComputeResidualByKey(
                            dm.dm, key, ccell_is.iset, implicit_form_time,
                            xvec.vec, NULL, residual_time, fvec.vec, NULL,
                        ))
                    else:
                        CHKERRQ(UW_DMPlexComputeResidualByKeyVolumeOnly(
                            dm.dm, key, ccell_is.iset, implicit_form_time,
                            xvec.vec, NULL, residual_time, fvec.vec, NULL,
                        ))
                finally:
                    cell_is.destroy()

            return self._local_vector_by_field(flocal)
        finally:
            self.dm.restoreLocalVec(flocal)
            self.dm.restoreLocalVec(xlocal)
            self.dm.restoreGlobalVec(gvec)

    def compute_boundary_residual_fields(self, boundary, time=None, verbose=False, residual_field_id=0):
        """Return the registered FEM boundary residual for one named boundary.

        This is a low-level diagnostic hook for weak-boundary-condition
        debugging. It assembles PETSc's boundary residual terms registered on
        ``boundary`` through ``DMPlexComputeBdResidualSingle``, for the rows
        of one field. For a Nitsche condition ``residual_field_id=0`` gives
        every momentum-row term, not only the scalar penalty term, and
        ``residual_field_id=1`` gives the continuity-row term. The returned
        arrays are local to each rank and have the same flat layout as the
        corresponding MeshVariable PETSc vector.
        """
        cdef DM _time_dm_boundary_residual
        cdef DM dm
        cdef Vec xvec
        cdef Vec fvec
        cdef PetscFormKey key
        cdef PetscDS ds
        cdef PetscWeakForm wf
        cdef DMLabel c_label
        cdef PetscReal residual_time = 0.0

        self._build(verbose, False, None)

        boundary_bc = None
        weak_form_id = None
        for index, bc in enumerate(self.natural_bcs):
            if bc.boundary != boundary:
                continue
            if bc.f_id == residual_field_id:
                boundary_bc, weak_form_id = bc, bc.PETScID
                break
            if residual_field_id == 1 and index in self._continuity_row_boundary_ids:
                boundary_bc, weak_form_id = bc, self._continuity_row_boundary_ids[index]
                break
        if boundary_bc is None:
            raise ValueError(
                f"No natural/Nitsche boundary residual is registered for "
                f"boundary '{boundary}' and field {residual_field_id}."
            )

        if time is not None:
            t_nd = self._nondimensional_time(time)
            _time_dm_boundary_residual = self.dm
            UW_DMSetTime(_time_dm_boundary_residual.dm, t_nd)
            residual_time = <PetscReal>t_nd

        self.mesh.update_lvec()
        self.dm.setAuxiliaryVec(self.mesh.lvec, None)
        self.mesh._verify_integration_rule(getattr(self, "petsc_fe_u", None))
        self._update_constants()

        gvec = self.dm.getGlobalVec()
        xlocal = self.dm.getLocalVec()
        flocal = self.dm.getLocalVec()
        gvec.setArray(0.0)
        xlocal.setArray(0.0)
        flocal.setArray(0.0)

        try:
            for name, var in self.fields.items():
                sgvec = gvec.getSubVector(self._subdict[name][0])
                subdm = self._subdict[name][1]
                subdm.localToGlobal(var.vec, sgvec)
                gvec.restoreSubVector(self._subdict[name][0], sgvec)

            self.dm.globalToLocal(gvec, xlocal)

            dm = self.dm
            xvec = xlocal
            fvec = flocal
            # Same insert as _assemble_volume_reaction: constrained DOFs are absent
            # from the global vector, so without this the boundary residual is
            # evaluated against zeroed essential values wherever g != 0
            # (issues #407/#411 — this duplicated variant missed the #407 fix).
            CHKERRQ(DMPlexInsertBoundaryValues(dm.dm, PETSC_TRUE, xvec.vec,
                                               residual_time, NULL, NULL, NULL))
            CHKERRQ(DMGetDS(dm.dm, &ds))
            CHKERRQ(UW_PetscDSGetBoundaryWeakForm(
                ds, <PetscInt>weak_form_id, &wf,
            ))

            c_label = self.dm.getLabel("UW_Boundaries")
            key.label = c_label.dmlabel
            key.value = <PetscInt>boundary_bc.boundary_label_val
            key.field = <PetscInt>residual_field_id
            key.part = 0
            CHKERRQ(DMPlexComputeBdResidualSingle(
                dm.dm, wf, key, xvec.vec, NULL, 0.0, fvec.vec,
            ))

            return self._local_vector_by_field(flocal)
        finally:
            self.dm.restoreLocalVec(flocal)
            self.dm.restoreLocalVec(xlocal)
            self.dm.restoreGlobalVec(gvec)

    def _adjoint_support(self):
        """The base verdict, plus the tangent the forward solve used.

        A nonlinear rheology solved with the default Picard tangent leaves
        the SNES holding the frozen-viscosity operator, not
        :math:`\\partial R/\\partial u`. The forward solve converges either way
        (defect correction), so nothing complains — and the transposed adjoint
        would be silently wrong. Refused here, with the fix in the reason.
        """
        supported, why = SolverBaseClass._adjoint_support(self)
        if not supported:
            return supported, why
        # The verdict is written on EVERY solve inside a step, so it must be
        # cheap: the symbolic test, cached until the residual can change. The
        # numerical probe (two assemblies) belongs in adjoint_solve, where an
        # adjoint is actually being taken and the cost is paid once.
        key = (self.consistent_jacobian, id(getattr(self, "_constitutive_model", None)),
               self.is_setup, self._needs_function_rewire)
        cached = getattr(self, "_adjoint_linearity_cache", None)
        if cached is None or cached[0] != key:
            cached = (key, self._residual_is_linear_in_unknown())
            self._adjoint_linearity_cache = cached
        nonlinear = not cached[1]
        # The base reaches the same conclusion by its own (uncached) linearity
        # test, so say it once: this override exists for the CACHE, not for a
        # second opinion. Without the guard the sentence appears twice in the
        # reason, which reads as two different findings about the same solve.
        if not self.consistent_jacobian and nonlinear and "Picard tangent" not in why:
            why = (why + ". The forward solve used the Picard tangent, so the "
                   "consistent tangent is assembled for the adjoint (a rebuild "
                   "of the Jacobian kernel)")
        if getattr(self, "_block_constraint_bcs", None):
            why = (why + ". A parameter in an add_constraint_bc datum is refused by "
                   "sensitivity: its part needs the constraint multiplier's adjoint, "
                   "which is not computed yet (#1161)")
        rotated = list(getattr(self, "_rotated_freeslip_bcs", None) or [])
        if rotated:
            why = (why + f". {len(rotated)} rotated free-slip constraint(s): the "
                   "forward solve inverted the ROTATED operator Q J Qᵀ, so the "
                   "adjoint is the transpose of THAT, taken in the boundary frame "
                   "and rotated back (rotated_bc.solve_rotated_adjoint). The "
                   "multiplier comes back modulo the free-slip null space — the "
                   "pressure level, and a rigid rotation on an annulus or shell")
        return True, why

    def adjoint_solve(self, rhs, target=None):
        r"""Solve :math:`K^T (\\mu, \\lambda) = b` on the composite (u, p) system.

        The same transpose the scalar solvers take, on the two-field DM.
        With a linear viscosity :math:`K` is symmetric and this reproduces
        the second-solver construction of ``docs/examples/adjoint``; with a
        strain-rate- or pressure-dependent viscosity it is the transpose of
        the consistent tangent, which that construction cannot build.

        Under rotated free-slip the operator to transpose is not :math:`K` but
        the rotated, constraint-eliminated one the forward solve actually
        inverted, :math:`Q K Q^T` — see
        :func:`~underworld3.utilities.rotated_bc.solve_rotated_adjoint`. The
        multiplier is returned in the physical frame, exactly zero in the
        wall-normal component, and modulo the free-slip null space.

        Parameters
        ----------
        rhs : numpy.ndarray or petsc4py.PETSc.Vec
            The dual on the composite global vector; :meth:`dual_of` builds
            one from a velocity-space expression.
        target : (MeshVariable, MeshVariable), optional
            ``(u_adj, p_adj)`` on the velocity and pressure spaces, to receive
            the multipliers as fields. Essential (Dirichlet) nodes are set to
            zero. A rotated free-slip node is NOT one of those: it is
            constrained in one component only, and comes back carrying its
            tangential multiplier.

        Returns
        -------
        (numpy.ndarray, int)
        """
        supported, why = self._adjoint_support()
        if not supported:
            raise RuntimeError(f"adjoint_solve: this solve refuses an adjoint — {why}")
        if self.snes is None or (not self.is_setup
                                 and not getattr(self, "_adjoint_kernel_installed", False)):
            raise RuntimeError(
                "adjoint_solve: no forward solve to take the adjoint of. Call "
                "solve() first; the adjoint is taken about the state it ended in.")
        self._refuse_adjoint_of_unconverged_solve()
        if target is not None:
            u_adj, p_adj = target
            self._check_adjoint_target(u_adj, self.u, "velocity")
            self._check_adjoint_target(p_adj, self.p, "pressure")

        import numpy as np

        by_kernels = self._adjoint_by_kernels()            # before any DM vector
        tangent = (self._install_adjoint_kernels() if by_kernels
                   else self._consistent_tangent_for_adjoint())
        if not getattr(self, "_rotated_freeslip_bcs", None):
            # The velocity block's custom-P hierarchy, as the forward solve installs
            # it before its SNES solve: switching the tangent for the adjoint resets
            # the preconditioner, and the fieldsplit rebuilt the block as a
            # one-level multigrid with no coarse correction and no FAC smoother (23
            # velocity iterations against the forward's 4, #1016). It goes in BEFORE
            # the tangent below is assembled at the forward state: the install
            # assembles at a zero vector to reach the fieldsplit, and after the
            # state's assembly it left the adjoint solving with the tangent at
            # u = 0 (a review: a power-law adjoint 73 % off in the
            # velocity, reported converged). The rotated route builds its own.
            from underworld3.utilities.custom_mg import auto_inject_custom_mg
            auto_inject_custom_mg(self, field_id=0)
        gvec = self.dm.getGlobalVec()
        gvec.setArray(0.0)
        self._gather_fields_to_global(gvec)
        self.mesh.update_lvec()
        self.dm.setAuxiliaryVec(self.mesh.lvec, None)
        jacobian = self.snes.getJacobian()
        J, P = jacobian[0], jacobian[1]
        alpha_before = self._newton_alpha_for_adjoint()
        self.snes.computeJacobian(gvec, J, P)
        self._restore_newton_alpha(alpha_before)

        b = gvec.duplicate()
        if isinstance(rhs, PETSc.Vec):
            rhs.copy(b)
        elif isinstance(rhs, (tuple, list)) and len(rhs) == 2 \
                and hasattr(rhs[0], "vec"):
            # (u_dual, p_dual) held as fields: restrict each to its block.
            b.setArray(0.0)
            for name, var in zip(("velocity", "pressure"), rhs):
                if var is None or name not in self._subdict:
                    continue
                gis, subdm = self._subdict[name]
                sub = b.getSubVector(gis)
                subdm.localToGlobal(var.vec, sub)
                b.restoreSubVector(gis, sub)
        else:
            values = np.asarray(rhs, dtype=float).ravel()
            bad = uw.mpi.comm.allreduce(int(values.size != b.getLocalSize()), op=uw.MPI.MAX)
            if bad:
                raise ValueError(
                    f"adjoint_solve: rhs has {values.size} entries; this solver's "
                    f"composite global vector has {b.getLocalSize()} on rank "
                    f"{uw.mpi.rank}")
            b.array[:] = values
        x = gvec.duplicate()
        x.set(0.0)

        try:
            if getattr(self, "_rotated_freeslip_bcs", None):
                # The forward solve never ran self.snes: it inverted the ROTATED,
                # constraint-eliminated operator in its own Krylov loop. The
                # adjoint is the transpose of THAT operator, not of K, and
                # rotated_bc owns the whole rotate / eliminate / solve /
                # rotate-back sequence here as it does forward.
                #
                # This is the MATRIX route by construction: solve_rotated_adjoint
                # forms Q K Qᵀ from the assembled forward Jacobian and transposes
                # the result, so it needs K and not Kᵀ. _adjoint_by_kernels()
                # returns False whenever a rotated constraint is present, which
                # is what guarantees J is the forward operator here.
                from underworld3.utilities.rotated_bc import solve_rotated_adjoint
                mu, reason = solve_rotated_adjoint(self, J, b, verbose=False)
                mu.copy(x)
                mu.destroy()
            elif by_kernels:
                # J IS K^T: assembled from the transposed kernels. Solve forwards.
                ksp = self.snes.getKSP()
                ksp.setOperators(J, P)
                with self._adjoint_linear_tolerance(ksp):
                    ksp.solve(b, x)
                reason = int(ksp.getConvergedReason())
            else:
                ksp = self.snes.getKSP()
                with self._adjoint_linear_tolerance(ksp):
                    reason = _solve_transposed(ksp, J, P, b, x)
        finally:
            # Teardown belongs in `finally`: the rotated path refuses by design —
            # a released rotation, a changed boundary set — and a refusal that
            # left the solver switched to the Newton tangent would make the next
            # FORWARD solve run Newton on a solver configured for Picard,
            # silently and far from here.
            if by_kernels:
                self._uninstall_adjoint_kernels(tangent)
            else:
                self._restore_tangent(tangent)

        if target is not None:
            u_adj, p_adj = target
            lvec = self.dm.getLocalVec()
            lvec.set(0.0)
            self.dm.globalToLocal(x, lvec)
            self._ensure_local_field_index_sets(lvec, self.dm.getLocalSection())
            sub = lvec.getSubVector(self._velocity_is)
            u_adj.vec.array[:] = sub.array[:]
            lvec.restoreSubVector(self._velocity_is, sub)
            sub = lvec.getSubVector(self._pressure_is)
            p_adj.vec.array[:] = sub.array[:]
            lvec.restoreSubVector(self._pressure_is, sub)
            self.dm.restoreLocalVec(lvec)
            self.mesh._stale_lvec = True
            for var in (u_adj, p_adj):
                try:
                    var._sync_lvec_to_gvec()
                except AttributeError:
                    pass

        out = np.array(x.array, copy=True)
        self.dm.restoreGlobalVec(gvec)
        b.destroy(); x.destroy()

        try:
            model = uw.get_default_model()
            part, label = self._transcript_identity()
            model._record_step_event(
                "adjoint_solve", label, part=part,
                converged=reason > 0, ksp_reason=reason)
        except Exception:
            pass
        return out, reason

    def dual_of(self, expression):
        r"""The dual of a VELOCITY-space expression on the composite vector.

        :math:`\\int \\mathbf e \\cdot \\boldsymbol\\phi_j` on the velocity
        degrees of freedom, zero on the pressure ones — the form
        :meth:`adjoint_solve` wants for a misfit in the velocity.
        """
        import numpy as np

        proj = self._dual_projection()
        proj.uw_function = expression
        proj._build(False, False, None)
        pg = proj.dm.getGlobalVec()
        pg.set(0.0)
        proj.mesh.update_lvec()
        cdef DM pdm = proj.dm
        cdef Vec pmesh_lvec = proj.mesh.lvec
        ierr = DMSetAuxiliaryVec_UW(pdm.dm, NULL, 0, 0, pmesh_lvec.vec); CHKERRQ(ierr)
        F = pg.duplicate()
        proj.snes.computeFunction(pg, F)
        velocity_dual = -np.array(F.array, copy=True)
        F.destroy()
        proj.dm.restoreGlobalVec(pg)

        gvec = self.dm.getGlobalVec()
        gvec.setArray(0.0)
        gis, _subdm = self._subdict["velocity"]
        sub = gvec.getSubVector(gis)
        n = sub.getLocalSize()
        bad = uw.mpi.comm.allreduce(int(n != velocity_dual.size), op=uw.MPI.MAX)
        if bad:
            gvec.restoreSubVector(gis, sub)
            self.dm.restoreGlobalVec(gvec)
            raise RuntimeError(
                f"dual_of: the velocity dual has {velocity_dual.size} entries and "
                f"the composite velocity block {n}; the two spaces constrain "
                f"different nodes.")
        sub.array[:] = velocity_dual
        gvec.restoreSubVector(gis, sub)
        out = np.array(gvec.array, copy=True)
        self.dm.restoreGlobalVec(gvec)
        return out

    def _local_vector_by_field(self, lvec):
        """Copies of a solver-DM local vector's entries, one array for each of ``self.fields``.

        The cached index sets split the vector by the solver's field numbers
        (velocity 0, pressure 1, then the multipliers). A variable's position
        among the mesh's variables is another number.
        """
        self._ensure_local_field_index_sets(lvec, self.dm.getLocalSection())
        field_is = {"velocity": self._velocity_is, "pressure": self._pressure_is,
                    **self._multiplier_is}
        out = {}
        for name in self.fields:
            subvec = lvec.getSubVector(field_is[name])
            try:
                out[name] = np.array(subvec.array, copy=True)
            finally:
                lvec.restoreSubVector(field_is[name], subvec)
        return out

    def _ensure_local_field_index_sets(self, clvec, local_section):
        """Build (once) and cache the LOCAL index sets that decompose a parent-DM
        local vector into the per-field MeshVariable storage: velocity, pressure
        and any block-constraint multipliers.

        The index sets are state-independent given the section, so they are built
        on first use and reused until a rebuild resets ``_pressure_is`` to None
        (see ``_build``). Used both by the post-solve copy-back and the
        mid-solve callback scatter (``_scatter_global_to_fields``).
        """
        if getattr(self, "_pressure_is", None) is not None:
            return

        # Function to get index set for a field
        def get_local_field_is(section, field, unconstrained=False):
            """
            The local indices of ``field``'s unknowns: all of them, or with
            ``unconstrained`` only those not constrained.

            Every unknown of each point is taken. The test used to read the
            PRESSURE's continuity whatever field it was asked for, and to take
            one index per point: right only for a field with one unknown per
            point. A discontinuous pressure then sent the multipliers through
            the unconstrained branch, which leaves out their pinned interior
            unknowns, and the velocity's complement grew by them (#1167).
            """
            pStart, pEnd = section.getChart()
            indices = []
            for p in range(pStart, pEnd):
                dof = section.getFieldDof(p, field)
                if dof > 0:
                    offset = section.getFieldOffset(p, field)
                    if not unconstrained:
                        indices.extend(range(offset, offset + dof))
                    else:
                        cind = section.getFieldConstraintIndices(p, field)
                        constrained = set(cind) if cind is not None else set()
                        for i in range(dof):
                            if i not in constrained:
                                index = offset + i
                                indices.append(index)
            is_field = PETSc.IS().createGeneral(indices, comm=PETSc.COMM_SELF)
            return is_field

        # Field numbers (adjust based on your setup)
        velocity_field_num = 0
        pressure_field_num = 1

        self._pressure_is = get_local_field_is(local_section, pressure_field_num)

        # Multiplier fields (block-constrained Stokes). Build a local IS per
        # multiplier so its DOFs can be (a) excluded from the velocity
        # complement and (b) copied back into the multiplier MeshVariable.
        # Guarded: empty dict for ordinary Stokes.
        self._multiplier_is = {}
        multiplier_indices = set()
        for mvar in self._multipliers:
            # unconstrained=False -> include ALL multiplier DOFs (the pinned
            # interior ones are present in the LOCAL vec at 0), so the copy
            # back into the full-domain MeshVariable is size-correct.
            mis = get_local_field_is(local_section, mvar._solver_field_id, unconstrained=False)
            self._multiplier_is[mvar._solver_field_name] = mis
            multiplier_indices |= set(mis.getIndices())

        # Coupled volume fields share the extra-field dict: the same copy-back
        # and the same exclusion from the velocity complement. Guarded: no-op
        # for ordinary Stokes.
        for coupled in self._coupled_fields:
            c = coupled.field
            cis = get_local_field_is(local_section, c._solver_field_id)
            self._multiplier_is[c._solver_field_name] = cis
            multiplier_indices |= set(cis.getIndices())

        # Get indices for velocity (complement of pressure and multipliers)
        size = clvec.getLocalSize()
        all_indices = set(range(size))
        pressure_indices = set(self._pressure_is.getIndices())
        velocity_indices = sorted(list(all_indices - pressure_indices - multiplier_indices))
        self._velocity_is = PETSc.IS().createGeneral(velocity_indices, comm=PETSc.COMM_SELF)

    def _scatter_global_to_fields(self, gvec):
        """Scatter the global iterate into the field MeshVariables, correctly on
        driven (non-zero Dirichlet) boundaries.

        The base-class scatter (per-field ``subdm.globalToLocal``) fills a field's
        interior and *zero*-Dirichlet DOFs, but NOT its non-zero Dirichlet (driven)
        boundary DOFs: those are not stored in the global vector — they are imposed
        on the *local* vector by ``DMPlexSNESComputeBoundaryFEM``. A callback that
        reads, e.g., the velocity on a lid would otherwise see stale values there
        (measured ~35% error in the Helmholtz smoother test).

        This override mirrors the post-solve copy-back: ``globalToLocal`` into a
        parent-DM local vec, apply the boundary FEM, then split per-field via the
        cached local index sets. Cache-invalidation tail matches the base method.
        """
        cdef DM dm = self.dm
        cdef Vec clvec = self.dm.getLocalVec()
        self.dm.globalToLocal(gvec, clvec)
        ierr = DMPlexSNESComputeBoundaryFEM(dm.dm, <void*>clvec.vec, NULL); CHKERRQ(ierr)

        local_section = self.dm.getLocalSection()
        self._ensure_local_field_index_sets(clvec, local_section)

        for name, var in self.fields.items():
            if name == 'velocity':
                subvec = clvec.getSubVector(self._velocity_is)
                var.vec.array[:] = subvec.array[:]
                clvec.restoreSubVector(self._velocity_is, subvec)
            elif name == 'pressure':
                subvec = clvec.getSubVector(self._pressure_is)
                var.vec.array[:] = subvec.array[:]
                clvec.restoreSubVector(self._pressure_is, subvec)
            elif name in self._multiplier_is:
                mis = self._multiplier_is[name]
                subvec = clvec.getSubVector(mis)
                var.vec.array[:] = subvec.array[:]
                clvec.restoreSubVector(mis, subvec)

        self.dm.restoreLocalVec(clvec)

        # Cache invalidation (identical to the base-class scatter)
        self.mesh._stale_lvec = True
        for name, var in self.fields.items():
            base = getattr(var, "_base_var", var)
            if hasattr(base, "_sync_lvec_to_gvec"):
                base._sync_lvec_to_gvec()
            if hasattr(base, "_canonical_data"):
                base._canonical_data = None

    def _gather_fields_to_global(self, gvec):
        """Gather velocity / pressure / multiplier fields back into the global
        iterate via the per-field sub-DMs (the multi-field counterpart of the
        single-field base-class gather)."""
        for name, var in self.fields.items():
            if name not in self._subdict:
                continue
            gis, subdm = self._subdict[name]
            sgvec = gvec.getSubVector(gis)
            subdm.localToGlobal(var.vec, sgvec)
            gvec.restoreSubVector(gis, sgvec)

    @timing.routine_timer_decorator
    def solve(self,
              zero_init_guess: bool = None,
              picard: int = 0,
              verbose=False,
              debug=False,
              debug_name=None,
              _force_setup: bool =False,
              time=None,
              divergence_retries: int = 0,
              homotopy=False,
              homotopy_options: dict = None, ):
        """
        Solve the Stokes system for velocity and pressure.

        Assembles and solves the coupled velocity-pressure system using a
        saddle-point formulation. Handles nonlinear rheologies through
        Newton or Picard iteration.

        Parameters
        ----------
        zero_init_guess : bool, optional
            Cold or warm start. The default (``None``) **auto-detects**: cold when the
            solver holds no converged solution, warm when it does (see
            :attr:`has_solution`). ``True`` forces a fresh start, discarding any
            existing solution; ``False`` insists on warming from the current field
            values. Warm-starting improves convergence for time-stepping and
            continuation; the auto default gets that without a flag, and cannot warm
            off stale data because a remesh or a diverged solve clears
            ``has_solution``.
        picard : int, default=0
            Picard warm-up: iterations with the FROZEN (Picard) tangent — linear
            Stokes solves with the viscosity held at the current state — before
            the consistent tangent takes over. Meaning by
            :attr:`consistent_jacobian`:

            * ``True``: exactly ``picard`` Picard steps, then Newton. A cold start
              takes ONE Picard step automatically; pass ``picard=-1`` to switch
              that off. (The Jacobian is compiled in a blended Picard/Newton form
              the first time this is used; switching between the two needs no
              recompile.)
            * ``"continuation"``: alpha is held at 0 (Picard) for the first
              ``picard`` iterations; after that the residual-keyed ramp sets it
              (see :attr:`consistent_jacobian`).
            * ``False``: every iteration already is a Picard step, so this is
              satisfied by the solve itself.

            Negative values mean "no warm-up".
        verbose : bool, default=False
            Print solver progress and timing information.
        debug : bool, default=False
            Enable debug output including residual norms.
        debug_name : str, optional
            Name prefix for debug output files.
        _force_setup : bool, default=False
            Force rebuild of the solver even if already set up.
        time : float or Quantity, optional
            Physical time for this solve, set as PETSc's time (``petsc_t``) on
            the solver's DM. Non-dimensionalised automatically when scaling
            is active. Default: None (petsc_t=0).

            Expressions written with ``mesh.t`` do not follow this value.
            ``mesh.t`` carries the model clock
            (``uw.get_default_model().tracker.time``), in source terms and
            in essential (Dirichlet) conditions alike (#410). Set the clock.
        divergence_retries : int, default=0
            If the final SNES solve reports DIVERGED, re-call it with warm
            start up to this many times. A single retry rescues most VEP
            yield-surface kink divergences. 0 preserves legacy behaviour.
        homotopy : bool or "rate_strengthening", default=False
            Solve a yielding (viscoplastic) model as a sequence of warm-started
            solves instead of one. ``True``: the **yield homotopy** — the model is
            put in its smooth, δ-parameterised yield mode and δ is marched down
            toward the sharp yield surface; requires ``supports_yield_homotopy``.
            ``"rate_strengthening"``: the ladder on the model's declared
            ``Parameters.plastic_rate_strengthening`` (η_reg) — its multiplier
            ``m`` runs from the viscous limit, found from the fields, down to
            exactly 1, the problem as stated
            (:func:`~underworld3.systems.yield_continuation.rate_strengthening_continuation`).
            Any other value raises. Returns the march summary rather than ``None``.
        homotopy_options : dict, optional
            March settings passed to
            :func:`~underworld3.systems.yield_continuation.yield_continuation`
            (``smoother``, ``anchor``, ``delta0``, ``down``, ``dmin``,
            ``entry_maxit``, ``step_maxit``, ``retries``) or, for
            ``"rate_strengthening"``, to ``rate_strengthening_continuation``
            (``scale0``, ``down``, ``rung_tangent``, ...). All are defaulted.

            ``smoother`` picks the soft-min family — ``"powermean"`` (default) or
            ``"sqrt"``. Which gives the better cold entry is problem-dependent, so
            it is worth trying both when a march will not start.

            Which SIDE of the exact ``Min`` the softened yield sits on belongs to
            ``anchor``, not to the family: under the default onset anchor both
            families sit below ``Min`` near yield. See ``yield_anchor`` on the
            constitutive model. Leave ``delta0`` unset unless you have a reason:
            each family supplies its own entry, and the two δ are not the same
            parameter.

        Returns
        -------
        None or dict
            ``None`` normally — the solution is stored in ``self.u`` (velocity) and
            ``self.p`` (pressure). With ``homotopy=True``, the march summary
            (``settled_delta``, ``reason``, ``steps``, ``reached_dmin``,
            ``converged``).

        Examples
        --------
        >>> # Basic Stokes solve
        >>> stokes.solve()
        >>> velocity = stokes.u.array[:, 0, :]
        >>> pressure = stokes.p.array[:, 0, 0]

        >>> # Nonlinear solve: 3 Picard steps, then Newton
        >>> stokes.consistent_jacobian = True
        >>> stokes.solve(picard=3)

        >>> # Time-stepping with previous solution
        >>> for step in range(n_steps):
        ...     # Update boundary conditions, material properties...
        ...     stokes.solve(zero_init_guess=False)

        >>> # Hard viscoplastic (Drucker-Prager) yield: march the yield homotopy
        >>> report = stokes.solve(homotopy=True)
        >>> report["settled_delta"]        # smallest yield softness reached

        Notes
        -----
        This is a **collective operation** - all MPI ranks must call it.

        For nonlinear viscosity (e.g., power-law, viscoplastic) the tangent is
        chosen by :attr:`consistent_jacobian` (frozen/Picard, consistent Newton,
        or staged Picard->Newton), and ``picard`` sets a minimum number of
        frozen-tangent iterations where that is meaningful (see above).

        See Also
        --------
        u : Velocity solution variable.
        p : Pressure solution variable.
        constitutive_model : Viscosity and stress definitions.
        """


        # Checked here as well as at registration (#464). The registration check
        # gives the better message — it knows which call was refused — but it
        # only covers what goes through the solver's own methods, and
        # `fault_contact` writes `_fault_contact_faults` directly. This runs
        # before any setup reads either list, so an unsupported pair costs
        # nothing before it is refused.
        self._reject_mixed_constraint_mechanisms("solve")
        # a split fault this solver neither ties nor constrains is an open
        # crack: said, not refused (#1099)
        from underworld3.utilities.fault_contact import (
            refuse_essential_conditions_on_law_faults, warn_unpaired_split_faults)
        # a law and an essential condition on one fault: refused (#940)
        refuse_essential_conditions_on_law_faults(self)
        warn_unpaired_split_faults(self)

        _check_homotopy_value(homotopy)
        if homotopy:
            # The march runs a SEQUENCE of ordinary solves; each one re-enters this
            # method with homotopy=False. True = the delta soft-min march;
            # "rate_strengthening" = the ladder on the declared plastic rate
            # strengthening (m from the viscous limit down to 1).
            if homotopy == "rate_strengthening":
                from underworld3.systems.yield_continuation import rate_strengthening_continuation
                options = dict(homotopy_options or {})
                options.setdefault("verbose", verbose)
                return rate_strengthening_continuation(self, **options)
            return self._solve_yield_homotopy(homotopy_options, verbose=verbose)

        if getattr(self, "_rebuild_after_pc_failure", False):
            # The last solve's preconditioner failed and keeps its failed state;
            # without a fresh setup this solve fails the same way at iteration 0,
            # however healthy the operator now is (#1059).
            self._rebuild_after_pc_failure = False
            _force_setup = True
        if _force_setup:
            self.is_setup = False
        elif not self.constitutive_model._solver_is_setup:
            # Constitutive model swapped: pointwise functions change but the
            # DM/fields/BCs are unchanged. In-place rewire is sufficient.
            self._needs_function_rewire = True

        # Tri-state: None auto-detects cold-vs-warm from has_solution. Resolved HERE,
        # after _force_setup has had its say: that invalidation clears has_solution,
        # and resolving earlier would warm-start off the flag it just cleared.
        zero_init_guess = self._resolve_zero_init_guess(zero_init_guess)

        # ---- Picard warm-up policy (#791) — decided BEFORE _build, because under the
        # consistent tangent a Picard step needs the frozen operator compiled in.
        # Rotated free-slip and fault contact run their own loop (utilities/rotated_bc.py),
        # which stages the planned steps itself (the cold start's automatic one too).
        own_loop = bool(getattr(self, "_rotated_freeslip_bcs", None)
                        or getattr(self, "_fault_contact_faults", None))
        self._plan_picard_warmup(picard, zero_init_guess,
                                 own_loop=own_loop, staged_loop=own_loop,
                                 own_loop_cold_step=True)
        picard = (self._own_loop_picard if own_loop
                  else max(int(picard or 0), 0))  # picard < 0 = "no warm-up" from here on

        self._build(verbose, debug, debug_name)
        if self._picard_blend and self.consistent_jacobian is True:
            self._set_newton_alpha(1.0)            # Newton unless a warm-up says otherwise

        # Set time on the DM so petsc_t is available in pointwise functions.
        # Non-dimensionalise if the scaling system is active.
        cdef DM _time_dm_stokes

        if self._solve_rotated_if_registered(zero_init_guess, verbose, picard, time):
            return

        if time is not None:
            t_nd = self._nondimensional_time(time)
            _time_dm_stokes = self.dm
            UW_DMSetTime(_time_dm_stokes.dm, t_nd)

        # Keep a record of these set-up parameters
        snes_type = self.snes.getType()
        # Resolved ONCE, before any of this solve's own pushes, so the resolver compares
        # against the previous solve's push rather than this one's. (Was a hardcoded 50
        # pushed unconditionally, which made `snes_max_it` unreachable — worklist rows
        # D-22/D2, ruling D18; same failure shape as the sub-block rtols in #477.)
        snes_max_it = self._resolve_snes_max_it(50)

        self.mesh.update_lvec()
        self.dm.setAuxiliaryVec(self.mesh.lvec, None)

        # Update constants (e.g. changed material params) before solve
        self._update_constants(record=True)

        gvec = self.dm.getGlobalVec()
        gvec.setArray(0.0)

        if not zero_init_guess:
            if verbose and uw.mpi.rank == 0:
                print(f"SNES pre-solve - non-zero initial guess", flush=True)
            for name,var in self.fields.items():
                sgvec = gvec.getSubVector(self._subdict[name][0])  # Get global subvec off solution gvec.
                subdm   = self._subdict[name][1]                   # Get subdm corresponding to field
                subdm.localToGlobal(var.vec,sgvec)                 # Copy variable data into gvec
                gvec.restoreSubVector(self._subdict[name][0], sgvec)

        # The absolute target is set from this solve's reference residual where every
        # solve is gated (_apply_convergence_reference); it used to be tolerance times
        # the warm start's own residual, which held a warm start to a stricter target
        # than a cold one.
        self.atol = 0.0

        # ⚠️ #791. A Picard step is a Newton iteration with the FROZEN (Picard)
        # tangent — a linear Stokes solve, velocity block and Schur complement, with
        # the viscosity held at the current state (successive substitution
        # A(u_k) u_{k+1} = f). From a cold start it IS the viscous solve. This used to
        # run SNES `nrichardson` with no nonlinear preconditioner — x <- x - lambda F(x),
        # a residual step with no linear solve, nearly inert, NOT a Picard step.
        # Semantics now, by tangent (policy decided before _build, above):
        #
        #   False — every iteration already is a Picard step, so `picard`
        #       is satisfied by the solve itself.
        #   "continuation" — alpha is held at 0 for the first `picard` iterations of
        #       the residual-keyed ramp in _continuation_solve.
        #   True — `picard` Picard steps, THEN Newton (_picard_warmup): the Jacobian is
        #       compiled in the blended form J_p + alpha (J_n - J_p) (alpha = 0 frozen,
        #       alpha = 1 Newton; a constants[] atom, no recompile to switch). A cold
        #       start takes ONE such step automatically (the Layer 1 design);
        #       picard = -1 switches it off. This matters most for boundary-driven
        #       problems, where Newton's first step from rest is NOT a Picard step
        #       (the Dirichlet values yield the driven layer at once).
        #
        # Still true from the retired warm-up (#507): a zero strain rate is not only
        # a start-up state — a rigidly translating stuck region has edot = 0 at the
        # CONVERGED solution — so finiteness of the consistent tangent at edot = 0 is
        # owned by the fractional-power guard in _jacobian_unwrap, not by any
        # warm-up.
        #
        # The policy (and the per-solve resets of _continuation_min_picard,
        # _continuation_stages, _picard_stages) was applied by _plan_picard_warmup
        # above. consistent_jacobian False: every iteration is already a Picard step.
        # True: `_snes_solve_with_retries` takes the planned frozen-tangent steps first.

        if verbose:
            uw.pprint(f"SNES solve - picard = {picard} "
                      f"(tangent: {self.consistent_jacobian!r})")

        # The standard Newton solve, run whether or not the optional Picard
        # warmup above was taken: restore the configured SNES type and
        # tolerances, then solve.
        self.snes.setType(snes_type)
        self._reassert_outer_tolerances()
        self.snes.atol = self.atol
        self._push_snes_max_it(snes_max_it)
        self.snes.setFromOptions()
        self._attach_stokes_nullspace()
        # Custom geometric-MG prolongation on the velocity block (if registered
        # via set_custom_fmg). Injected here — after setFromOptions/nullspace,
        # before the real solve — because the velocity sub-PC is only reachable
        # once the monolithic Jacobian is assembled (see custom_mg). Picks up
        # a solver-set (set_custom_fmg field_id=0) or mesh-owned (adapt child)
        # hierarchy on the velocity block.
        from underworld3.utilities.custom_mg import auto_inject_custom_mg
        auto_inject_custom_mg(self, field_id=0)
        self._snes_solve_with_retries(gvec, divergence_retries, verbose)

        # Project the rigid-body rotation gauge out of the converged solution.
        # The fieldsplit/Schur inner velocity solve leaves an unconstrained (and
        # partition-dependent) rigid rotation that the true residual is blind to;
        # removing this genuine velocity nullspace makes the tangential velocity
        # partition-independent to round-off without changing the residual.
        self._remove_velocity_rotation_gauge(gvec)

        # SNESSetUpdate fires only at the START of each iteration, so the final
        # converged iterate is otherwise un-hooked. Apply the callbacks once more
        # to it (e.g. so a pressure gauge pins the FINAL pressure, and an
        # auxiliary field is consistent with the converged solution).
        if self._snes_update_callbacks:
            self._dispatch_snes_update(self.snes, -1)

        cdef DM dm = self.dm
        cdef Vec clvec = self.dm.getLocalVec()
        self.dm.globalToLocal(gvec, clvec)
        ierr = DMPlexSNESComputeBoundaryFEM(dm.dm, <void*>clvec.vec, NULL); CHKERRQ(ierr)

        if verbose and uw.mpi.rank == 0:
                 print(f"SNES Compute Boundary FEM Successfull", flush=True)

        # get local section
        local_section = self.dm.getLocalSection()

        # Get index sets for solution decomposition (velocity, pressure, multipliers).
        # Built once and cached (shared with the mid-solve callback scatter).
        self._ensure_local_field_index_sets(clvec, local_section)

        # Copy solution back into pressure and velocity variables
        for name, var in self.fields.items():
            if name=='velocity':
                subvec = clvec.getSubVector(self._velocity_is)
                var.vec.array[:] = subvec.array[:]
                clvec.restoreSubVector(self._velocity_is, subvec)
            elif name=='pressure':
                subvec = clvec.getSubVector(self._pressure_is)
                var.vec.array[:] = subvec.array[:]
                clvec.restoreSubVector(self._pressure_is, subvec)
            elif name in self._multiplier_is:
                mis = self._multiplier_is[name]
                subvec = clvec.getSubVector(mis)
                var.vec.array[:] = subvec.array[:]
                clvec.restoreSubVector(mis, subvec)
        self.mesh._stale_lvec = True

        # Sync _gvec so downstream consumers (write, stats) see the result
        for name, var in self.fields.items():
            target_var = getattr(var, "_base_var", var)
            target_var._sync_lvec_to_gvec()
            if hasattr(target_var, "_canonical_data"):
                target_var._canonical_data = None

        # Clean up local vectors
        self.dm.restoreLocalVec(clvec)
        self.dm.restoreGlobalVec(gvec)

        self._warn_on_divergence()

        self._record_convergence_status()

        # a failure that leaves u = 0 looking like a solution is refused, on
        # every rank (#1059)
        self._refuse_unfactorable_pressure_preconditioner()

        # last: under -W error they raise on rank 0 only, after every rank has
        # recorded the solve
        self._warn_on_diverged_solve()
        self._warn_on_capped_sub_solves()

        return

    @timing.routine_timer_decorator
    def estimate_dt(self):
        """
        Calculates an appropriate advective timestep for the given
        mesh and velocity configuration.
        """
        # we'll want to do this on an element by element basis
        # for more general mesh

        # first let's extract a max global velocity magnitude
        import math

        vel = self.u.data
        magvel_squared = vel[:, 0] ** 2 + vel[:, 1] ** 2
        if self.mesh.dim == 3:
            magvel_squared += vel[:, 2] ** 2

        # A rank owning no cells owns no velocity DOFs; it contributes the
        # identity element of the MAX rather than raising on the empty array
        # while its peers wait in the allreduce (issue #405).
        max_magvel = math.sqrt(magvel_squared.max()) if magvel_squared.size else 0.0

        from mpi4py import MPI

        comm = uw.mpi.comm
        max_magvel_glob = comm.allreduce(max_magvel, op=MPI.MAX)

        min_dx = self.mesh.get_min_radius()
        dt_nd = min_dx / max_magvel_glob

        # Apply unit-aware scaling when model has units
        from underworld3.systems.solvers import _apply_unit_aware_scaling
        return _apply_unit_aware_scaling(dt_nd, self.u, self.mesh)


class SNES_MixedField(SolverBaseClass):
    r"""Monolithic SNES solver for multiple independently discretised fields.

    Each ``fields[i]`` is the unknown for residual row
    ``residuals[i] = (F0, F1)``. Every ``MeshVariable`` supplies its own
    polynomial degree and continuity to a PetscFE in one DMPlex DM. The weak
    residual convention is

    .. math::

       R_i(w_i) = \int_\Omega F_{0,i}\cdot w_i
                    + F_{1,i}:\nabla w_i\,d\Omega.

    The full ``G0``--``G3`` Jacobian is differentiated from the residuals by
    default. Explicit ``jacobian_blocks`` may override selected row/column
    pairs, and ``preconditioner_blocks`` may override the same pairs in the
    pointwise Jacobian used for the preconditioner matrix while the true
    Jacobian keeps the differentiated form. Essential boundary conditions are
    registered against the selected field ID, and ``add_natural_bc`` adds a flux
    (or traction) term to the weak form of one row rather than constraining a
    value.

    Fields that enter their equations only through a gradient -- a pressure in a
    Stokes system, say -- carry a constant null space. This class does not attach
    a PETSc null space or gauge the system for you, so provide a Dirichlet datum
    on such a field, or pin one vertex as ``TwoPhaseStokesDarcy.pin_field_at_point``
    does, before handing the system to an iterative solver. Point conditions are
    otherwise a model-specific concern and live on the subclass.

    The stock solvers take one frozen-tangent (Picard) step when they cold-start,
    with ``consistent_jacobian`` choosing how it is blended. This class takes no
    such step: a cold start goes straight to Newton on the consistent tangent,
    and ``consistent_jacobian`` has no effect. The models are evaluated
    symbolically at assembly time, so the per-iteration model-update hooks of the
    stock solvers do not apply here either.

    Parameters
    ----------
    mesh : underworld3.discretisation.Mesh
        Shared volume mesh.
    fields : sequence of MeshVariable
        Ordered primary unknowns. Field order defines PETSc DM field IDs.
    residuals : sequence of 2-tuples
        Per-field pointwise ``(F0, F1)`` expressions. ``F0`` has shape
        ``(n_components, 1)`` and ``F1`` has shape
        ``(n_components, mesh.dim)``.
    jacobian_blocks : mapping, optional
        Optional ``(row, column) -> (G0, G1, G2, G3)`` expressions. Unspecified
        blocks are obtained by symbolic differentiation.
    preconditioner_blocks : mapping, optional
        Optional ``(row, column) -> (G0, G1, G2, G3)`` expressions for the
        pointwise Jacobian used to assemble the preconditioner matrix
        (``PetscDSSetJacobianPreconditioner``). Unspecified blocks, and every
        block of the true Jacobian, keep the differentiated form, so this
        changes what the preconditioner sees and not the residual or its
        derivative.
    field_names : sequence of str, optional
        Names used in the PetscDS/field decomposition. Defaults to
        ``field_0``, ``field_1``, ... .
    verbose : bool, default=False
        Print solver setup messages.
    """

    #: What this solver is given, by the attribute it was given on. The rows
    #: are the residual pairs; the two override maps and the natural conditions
    #: are the rest of the weak form a subclass supplies. Enforced by
    #: ``tests/test_0016_solver_description_contract.py``.
    _solver_terms = (
        ("_row_residuals", "one F0/F1 residual pair per field, in field order"),
        ("_jacobian_overrides",
         "(row, column) -> G0..G3 blocks given explicitly instead of differentiated"),
        ("_preconditioner_overrides",
         "(row, column) -> G0..G3 blocks the preconditioner sees in place of "
         "the Jacobian"),
        ("natural_bcs", "flux or traction conditions added by add_natural_bc"),
    )

    def _describe_forms(self, depth=4):
        """One F0/F1 form per field, read from the solver's current rows.

        A mixed solver has no residual templates: every row is a ``(F0, F1)``
        pair in ``_row_residuals``, which a subclass rebuilds from its
        constitutive models, body force and sources. Refresh those rows first,
        as :meth:`_check_expression_meshes` does, so a description taken
        before the first solve (or after the body force changed) reports the
        equation the next solve would assemble rather than the constructor's
        zero placeholders or the previous build's rows.
        """
        import sympy

        refresh = getattr(self, "_update_residuals", None)
        if refresh is not None:
            refresh()
        # A subclass that could not build its rows (no constitutive model yet)
        # reports no forms rather than stale placeholder zeros.
        if getattr(self, "_residual_forms", ()) is None:
            return {}

        forms, seen = {}, set()
        for field_id, pair in enumerate(getattr(self, "_row_residuals", ())):
            name = self._field_names[field_id]
            for label, expression in zip(("F0", "F1"), pair):
                expression = getattr(expression, "sym", expression)
                symbolic = isinstance(expression, (sympy.Basic, sympy.MatrixBase))
                if expression is None:
                    latex, text, where = None, None, []
                elif symbolic:
                    latex = sympy.latex(expression)
                    text = str(expression)
                    where = self._unpack_named_expressions(expression, 1, depth, seen)
                else:
                    latex, text, where = None, str(expression), []
                if label == "F0":
                    description = f"field '{name}': value term F0 of its weak-form row"
                else:
                    description = f"field '{name}': flux term F1 of its weak-form row"
                forms[f"{label}[{name}]"] = {
                    "symbol": f"{label}({name})",
                    "description": description,
                    "latex": latex,
                    "text": text,
                    "where": where,
                }
        return forms

    def __init__(self, mesh, fields, residuals, jacobian_blocks=None,
                 field_names=None, verbose=False, preconditioner_blocks=None):
        super().__init__(mesh)
        fields = tuple(fields)
        if not fields:
            raise ValueError("SNES_MixedField requires at least one MeshVariable")
        if any(field.mesh is not mesh for field in fields):
            raise ValueError("All SNES_MixedField variables must use the solver mesh")
        if len(residuals) != len(fields):
            raise ValueError("Provide exactly one (F0, F1) residual pair per field")

        self.mixed_fields = fields
        self.n_fields = len(fields)
        self._field_components = tuple(int(field.num_components) for field in fields)
        if field_names is None:
            field_names = tuple(f"field_{index}" for index in range(self.n_fields))
        self._field_names = tuple(str(name) for name in field_names)
        if len(self._field_names) != self.n_fields:
            raise ValueError("field_names must contain one name per MeshVariable")
        if len(set(self._field_names)) != self.n_fields:
            raise ValueError("field_names must be unique")

        self.fields = dict(zip(self._field_names, self.mixed_fields))
        self.Unknowns.u = self.mixed_fields[0]
        self._row_residuals = tuple(
            self._normalise_residual_pair(field_id, pair)
            for field_id, pair in enumerate(residuals)
        )
        self._jacobian_overrides = dict(jacobian_blocks or {})
        self._preconditioner_overrides = dict(preconditioner_blocks or {})
        self._mixed_residual_indices = []
        self._mixed_jacobian_indices = {}
        self._mixed_preconditioner_indices = {}
        self._mixed_bc_functions = []
        self.essential_bcs = []
        self.natural_bcs = []
        self.bcs = self.essential_bcs
        self.boundary_conditions = False
        self.verbose = bool(verbose)
        self._tolerance = 1.0e-8
        self._subdict = {}
        self.petsc_options["snes_type"] = "newtonls"
        self.petsc_options["snes_max_it"] = 50
        self.petsc_options["snes_rtol"] = self._tolerance
        self.petsc_options["snes_atol"] = self._tolerance * 1.0e-6
        self._rebuild_after_mesh_update = self._build
        self.mesh._equation_systems_register.append(self)
        self.is_setup = False

    @property
    def tolerance(self):
        """SNES relative tolerance."""
        return self._tolerance

    @tolerance.setter
    def tolerance(self, value):
        self._tolerance = float(value)
        self.petsc_options["snes_rtol"] = self._tolerance
        self.petsc_options["snes_atol"] = self._tolerance * 1.0e-6

    def _condition_field(self, f_id):
        """The ``MeshVariable`` a condition on mixed field ``f_id`` applies to.

        Every field is its own variable here, so a condition on any of them is
        checked against that field's units and component count, not only the
        first two.
        """
        if 0 <= f_id < self.n_fields:
            return self.mixed_fields[f_id]
        return None

    def add_dirichlet_bc(self, conds, boundary, field_id=0):
        """Add an essential BC to a selected mixed field.

        Parameters follow the common value-first convention. ``field_id`` is
        the index in the ordered ``fields`` argument.
        """
        field_id = int(field_id)
        if field_id < 0 or field_id >= self.n_fields:
            raise ValueError(f"field_id {field_id} is outside 0..{self.n_fields - 1}")
        self.add_condition(field_id, "dirichlet", conds, boundary)

    def add_natural_bc(self, conds, boundary, field_id=0):
        """Add a natural (Neumann) condition to a selected mixed field.

        ``conds`` is the flux (scalar fields) or traction (vector fields) imposed
        on ``boundary``; it is added as a surface term to the weak form of
        ``field_id``, so unlike a Dirichlet condition it does not constrain the
        solution value. Boundaries with no condition are flux-free by
        construction.

        Parameters follow ``add_dirichlet_bc``: value first, then the boundary
        label, then the index of the row in the ordered ``fields`` argument.
        """
        field_id = int(field_id)
        if field_id < 0 or field_id >= self.n_fields:
            raise ValueError(f"field_id {field_id} is outside 0..{self.n_fields - 1}")
        self.add_condition(field_id, "neumann", conds, boundary)

    def _normalise_residual_pair(self, field_id, pair):
        if len(pair) != 2:
            raise ValueError(f"residual row {field_id} must be an (F0, F1) pair")
        ncomp = self._field_components[field_id]
        dim = self.mesh.dim
        f0, f1 = pair
        if f0 is None:
            f0_matrix = sympy.zeros(ncomp, 1)
        elif ncomp == 1 and not isinstance(f0, (sympy.MatrixBase, list, tuple)):
            f0_matrix = sympy.Matrix([sympy.sympify(f0)])
        else:
            f0_matrix = sympy.Matrix(f0)
            if f0_matrix.shape == (1, ncomp):
                f0_matrix = f0_matrix.T
        if f0_matrix.shape != (ncomp, 1):
            raise ValueError(
                f"F0 row {field_id} has shape {f0_matrix.shape}; expected {(ncomp, 1)}"
            )

        if f1 is None:
            f1_matrix = sympy.zeros(ncomp, dim)
        else:
            f1_matrix = sympy.Matrix(f1)
            if ncomp == 1 and f1_matrix.shape == (dim, 1):
                f1_matrix = f1_matrix.T
        if f1_matrix.shape != (ncomp, dim):
            raise ValueError(
                f"F1 row {field_id} has shape {f1_matrix.shape}; expected {(ncomp, dim)}"
            )
        return (
            sympy.ImmutableDenseMatrix(f0_matrix),
            sympy.ImmutableDenseMatrix(f1_matrix),
        )

    def _jacobian_block_shapes(self, row, column):
        row_components = self._field_components[row]
        column_components = self._field_components[column]
        dim = self.mesh.dim
        return (
            (row_components, column_components),
            (row_components * column_components, dim),
            (row_components * column_components, dim),
            (row_components * column_components, dim * dim),
        )

    def _normalise_block_override(self, key, supplied, shapes, label="Jacobian"):
        if len(supplied) != 4:
            raise ValueError(f"{label} block {key} must contain G0, G1, G2, G3")
        blocks = []
        for value, shape in zip(supplied, shapes):
            if value is None:
                block = sympy.zeros(*shape)
            elif shape == (1, 1) and not isinstance(value, (sympy.MatrixBase, list, tuple)):
                block = sympy.Matrix([[sympy.sympify(value)]])
            else:
                block = sympy.Matrix(value)
            if block.shape != shape:
                raise ValueError(
                    f"{label} block {key} has a component with shape {block.shape}; "
                    f"expected {shape}"
                )
            blocks.append(sympy.ImmutableDenseMatrix(block))
        return tuple(blocks)

    def _jacobian_block(self, row, column):
        key = (row, column)
        shapes = self._jacobian_block_shapes(row, column)
        if key in self._jacobian_overrides:
            return self._normalise_block_override(
                key, self._jacobian_overrides[key], shapes, label="Jacobian"
            )
        row_components = self._field_components[row]
        column_components = self._field_components[column]
        dim = self.mesh.dim

        f0, f1 = self._row_residuals[row]
        f0_jac = sympy.Array(self._jacobian_source(sympy.Array(f0))).reshape(row_components)
        f1_jac = sympy.Array(self._jacobian_source(sympy.Array(f1))).reshape(row_components, dim)
        variable = self.mixed_fields[column]
        if column_components == 1:
            values = [variable.sym[0]]
        else:
            values = [variable.sym[0, component] for component in range(column_components)]
        coordinates = list(self.mesh.CoordinateSystem.N)
        gradients = [
            [diff_wrt_field(values[component], coordinates[direction]) for direction in range(dim)]
            for component in range(column_components)
        ]

        G0 = sympy.zeros(row_components, column_components)
        G1 = sympy.zeros(row_components * column_components, dim)
        G2 = sympy.zeros(row_components * column_components, dim)
        G3 = sympy.zeros(row_components * column_components, dim * dim)
        for gc in range(column_components):
            dF0_dU = diff_wrt_field(
                sympy.Array([f0_jac[fc] for fc in range(row_components)]), values[gc]
            )
            for fc in range(row_components):
                G0[fc, gc] = dF0_dU[fc]
                for dg in range(dim):
                    dF0_dL = diff_wrt_field(
                        sympy.Array([f0_jac[fc]]), gradients[gc][dg]
                    )
                    G1[fc * column_components + gc, dg] = dF0_dL[0]
            for df in range(dim):
                dF1_dU = diff_wrt_field(
                    sympy.Array([f1_jac[fc, df] for fc in range(row_components)]),
                    values[gc],
                )
                for fc in range(row_components):
                    G2[fc * column_components + gc, df] = dF1_dU[fc]
                for dg in range(dim):
                    dF1_dL = diff_wrt_field(
                        sympy.Array([f1_jac[fc, df] for fc in range(row_components)]),
                        gradients[gc][dg],
                    )
                    for fc in range(row_components):
                        G3[fc * column_components + gc, df * dim + dg] = dF1_dL[fc]
        return tuple(sympy.ImmutableDenseMatrix(block) for block in (G0, G1, G2, G3))

    def _preconditioner_block(self, row, column, jacobian_blocks):
        key = (row, column)
        if key not in self._preconditioner_overrides:
            return jacobian_blocks
        shapes = self._jacobian_block_shapes(row, column)
        return self._normalise_block_override(
            key, self._preconditioner_overrides[key], shapes, label="Preconditioner"
        )

    def _check_expression_meshes(self):
        """Reject any solver expression built from another mesh.

        The base class checks the body force, the natural-BC fluxes and the
        constitutive-model parameters. A mixed solver also has residuals and
        explicit Jacobian (and preconditioner) blocks that nothing else
        inspects, so they are added here. A subclass that rebuilds its residuals
        lazily is refreshed first, so the rows checked are the current ones and
        not the previous build's.
        """
        from underworld3.function.expressions import extract_meshes

        refresh = getattr(self, "_update_residuals", None)
        if refresh is not None:
            refresh()
        super()._check_expression_meshes()

        expressions = [
            expression for pair in self._row_residuals for expression in pair
        ]
        expressions.extend(bc.fn for bc in self.essential_bcs)
        for overrides in (
            self._jacobian_overrides,
            getattr(self, "_preconditioner_overrides", {}),
        ):
            for blocks in overrides.values():
                expressions.extend(blocks)
        expressions = [
            expression
            for expression in expressions
            if expression is not None and hasattr(expression, "atoms")
        ]
        foreign = set()
        for expression in expressions:
            for expression_mesh in extract_meshes(expression):
                if expression_mesh is not self.mesh:
                    foreign.add(expression_mesh)
        if foreign:
            raise ValueError(
                "SNES_MixedField expressions contain MeshVariable symbols from a "
                "different mesh; fields, residuals and Jacobian blocks must all "
                "use the solver mesh"
            )

    def _setup_pointwise_functions(self, verbose=False, debug=False, debug_name=None):
        import sympy

        if self.is_setup:
            return
        residual_functions = []
        self._mixed_residual_indices = []
        for f0, f1 in self._row_residuals:
            residual_functions.extend((f0, f1))
            self._mixed_residual_indices.append((f0, f1))

        jacobian_functions = []
        self._mixed_jacobian_indices = {}
        self._mixed_preconditioner_indices = {}
        for row in range(self.n_fields):
            for column in range(self.n_fields):
                key = (row, column)
                blocks = self._jacobian_block(row, column)
                self._mixed_jacobian_indices[key] = blocks
                jacobian_functions.extend(blocks)
                pc_blocks = self._preconditioner_block(row, column, blocks)
                self._mixed_preconditioner_indices[key] = pc_blocks
                if pc_blocks is not blocks:
                    jacobian_functions.extend(pc_blocks)

        self._mixed_bc_functions = [
            sympy.Matrix([[bc.fn]]).as_immutable() for bc in self.essential_bcs
        ]

        # Natural (Neumann) conditions contribute a surface residual on their own
        # row, plus a Jacobian block against every column field.
        self._mixed_bd_residual_functions = []
        self._mixed_bd_jacobian_functions = []
        self._mixed_bd_jacobian_indices = []
        for bc in self.natural_bcs:
            row = int(bc.f_id)
            row_components = self._field_components[row]
            boundary_residual = sympy.ImmutableDenseMatrix(
                sympy.Array(bc.fn_f).reshape(row_components, 1)
            )
            self._mixed_bd_residual_functions.append(boundary_residual)
            blocks = []
            for column in range(self.n_fields):
                block = self._boundary_jacobian_block(boundary_residual, row, column)
                blocks.append(block)
                self._mixed_bd_jacobian_functions.extend(block)
            self._mixed_bd_jacobian_indices.append(blocks)

        compiled = getext(
            self.mesh,
            JITCallbackSet(
                residual=tuple(residual_functions),
                bcs=tuple(self._mixed_bc_functions),
                jacobian=tuple(jacobian_functions),
                bd_residual=tuple(self._mixed_bd_residual_functions),
                bd_jacobian=tuple(self._mixed_bd_jacobian_functions),
            ),
            list(self.mixed_fields),
            verbose=verbose,
            debug=debug,
            debug_name=debug_name,
            route=self._jit_route_in_use(),
            cache=True,
        )
        self.compiled_extensions = compiled.ptrobj
        self.ext_dict = compiled.fn_dicts
        self.constants_manifest = compiled.constants_manifest
        self._current_jit_cache_key = compiled.cache_key
        self.is_setup = False

    def _setup_discretisation(self, verbose=False):
        import xxhash
        import numpy as np

        self.mesh_dm_coordinate_hash = xxhash.xxh64(
            np.ascontiguousarray(self.mesh.X.coords)
        ).intdigest()
        self.dm_hierarchy = self.mesh.clone_dm_hierarchy()
        self.dm = self.dm_hierarchy[-1]
        if self.dm.getNumFields() != 0:
            raise RuntimeError(
                "SNES_MixedField expected an unconfigured cloned DM; found pre-existing fields"
            )

        options = PETSc.Options()
        for field_id, (field, name) in enumerate(zip(self.mixed_fields, self._field_names)):
            fe_prefix = f"private_{self.petsc_options_prefix}field_{field_id}_"
            options.setValue(fe_prefix + "petscspace_degree", field.degree)
            options.setValue(fe_prefix + "petscdualspace_lagrange_continuity", field.continuous)
            options.setValue(fe_prefix + "petscdualspace_lagrange_node_endpoints", False)
            fe = PETSc.FE().createDefault(
                self.mesh.dim, self._field_components[field_id], self.mesh.isSimplex,
                self.mesh.qdegree, fe_prefix, PETSc.COMM_SELF,
            )
            fe.setName(name)
            self.dm.setField(field_id, fe)
            field._solver_field_id = field_id
            field._solver_field_name = name
        self.dm.createDS()

        cdef PetscInt ind=1
        cdef PetscInt [::1] components_view
        cdef DM cdm = self.dm
        cdef PtrContainer ext = self.compiled_extensions
        cdef DS bd_ds = self.dm.getDS()
        cdef DMLabel bd_label
        cdef PetscInt bd_id

        # Natural conditions: register the surface term, then attach the boundary
        # residual and one Jacobian block per column field.
        if self.natural_bcs:
            i_bd_res = self.ext_dict.bd_res
            i_bd_jac = self.ext_dict.bd_jac
            for index, bc in enumerate(self.natural_bcs):
                ind = self.mesh.boundaries[bc.boundary].value
                components_view = bc.components
                bd_id = _add_boundary(
                    cdm,
                    6,
                    str(bc.boundary + f"{bc.components}").encode("utf8"),
                    str(bc.boundary).encode("utf8"),
                    bc.f_id,
                    bc.components.shape[0],
                    <const PetscInt *> &components_view[0],
                    <void (*)() noexcept>NULL,
                    <void (*)() noexcept>NULL,
                    1,
                    <const PetscInt *> &ind,
                )
                self.natural_bcs[index] = bc._replace(
                    PETScID=bd_id, boundary_label_val=ind
                )
                bd_label = self.dm.getLabel(str(bc.boundary))
                UW_PetscDSSetBdResidual(
                    bd_ds.ds,
                    bd_label.dmlabel,
                    ind,
                    bd_id,
                    bc.f_id,
                    0,
                    ext.fns_bd_residual[
                        i_bd_res[self._mixed_bd_residual_functions[index]]
                    ],
                    NULL,
                )
                for column, (g0, g1) in enumerate(
                    self._mixed_bd_jacobian_indices[index]
                ):
                    UW_PetscDSSetBdJacobian(
                        bd_ds.ds,
                        bd_label.dmlabel,
                        ind,
                        bd_id,
                        bc.f_id,
                        column,
                        0,
                        ext.fns_bd_jacobian[i_bd_jac[g0]],
                        ext.fns_bd_jacobian[i_bd_jac[g1]],
                        NULL,
                        NULL,
                    )
                    # The volume blocks register the preconditioner tangent too;
                    # without this a preconditioner that differs from the Jacobian
                    # would keep the exact boundary terms.
                    UW_PetscDSSetBdJacobianPreconditioner(
                        bd_ds.ds,
                        bd_label.dmlabel,
                        ind,
                        bd_id,
                        bc.f_id,
                        column,
                        0,
                        ext.fns_bd_jacobian[i_bd_jac[g0]],
                        ext.fns_bd_jacobian[i_bd_jac[g1]],
                        NULL,
                        NULL,
                    )
        for index, bc in enumerate(self.essential_bcs):
            ind = self.mesh.boundaries[bc.boundary].value
            components_view = bc.components
            callback_index = self.ext_dict.ebc[self._mixed_bc_functions[index]]
            boundary_id = _add_boundary(
                cdm,
                5,
                str(bc.boundary + f"{bc.components}").encode("utf8"),
                str(bc.boundary).encode("utf8"),
                bc.f_id,
                bc.components.shape[0],
                <const PetscInt *> &components_view[0],
                <void (*)() noexcept>ext.fns_bcs[callback_index],
                <void (*)() noexcept>NULL,
                1,
                <const PetscInt *> &ind,
            )
            self.essential_bcs[index] = bc._replace(
                PETScID=boundary_id, boundary_label_val=ind
            )
        for coarse_dm in self.dm_hierarchy:
            self.dm.copyFields(coarse_dm)
            self.dm.copyDS(coarse_dm)

    def _setup_solver(self, verbose=False, _rewire_only=False):
        cdef DM cdm = self.dm
        cdef DS ds = self.dm.getDS()
        cdef PtrContainer ext = self.compiled_extensions
        cdef PetscDSJacobianFn g0
        cdef PetscDSJacobianFn g1
        cdef PetscDSJacobianFn g2
        cdef PetscDSJacobianFn g3
        residual_indices = self.ext_dict.res
        jacobian_indices = self.ext_dict.jac
        for row, (f0, f1) in enumerate(self._mixed_residual_indices):
            PetscDSSetResidual(
                ds.ds, row, ext.fns_residual[residual_indices[f0]],
                ext.fns_residual[residual_indices[f1]],
            )
            for column in range(self.n_fields):
                block = self._mixed_jacobian_indices[(row, column)]
                g0 = ext.fns_jacobian[jacobian_indices[block[0]]]
                g1 = ext.fns_jacobian[jacobian_indices[block[1]]]
                g2 = ext.fns_jacobian[jacobian_indices[block[2]]]
                g3 = ext.fns_jacobian[jacobian_indices[block[3]]]
                PetscDSSetJacobian(
                    ds.ds, row, column, g0, g1, g2, g3
                )
                pc_block = self._mixed_preconditioner_indices.get((row, column), block)
                if pc_block is not block:
                    g0 = ext.fns_jacobian[jacobian_indices[pc_block[0]]]
                    g1 = ext.fns_jacobian[jacobian_indices[pc_block[1]]]
                    g2 = ext.fns_jacobian[jacobian_indices[pc_block[2]]]
                    g3 = ext.fns_jacobian[jacobian_indices[pc_block[3]]]
                PetscDSSetJacobianPreconditioner(
                    ds.ds, row, column, g0, g1, g2, g3
                )

        self._set_constants_on_ds(ds)
        for coarse_dm in self.dm_hierarchy:
            if not _rewire_only:
                self.dm.copyFields(coarse_dm)
            self.dm.copyDS(coarse_dm)
        if _rewire_only:
            self.is_setup = True
            return

        for coarse_dm in self.dm_hierarchy:
            coarse_dm.createClosureIndex(None)
        # Same sequence the stock solvers run before creating the SNES: the DM must
        # be set up and the block size withdrawn when the fields are not node-blocked,
        # which is what the fieldsplit and multigrid machinery expects to find.
        self.dm.setUp()
        self._withdraw_block_size_if_not_node_blocked()
        self.snes = PETSc.SNES().create(PETSc.COMM_WORLD)
        self.snes.setDM(self.dm)
        self.snes.setOptionsPrefix(self.petsc_options_prefix)
        self.snes.setFromOptions()
        UW_DMPlexSetSNESLocalFEM(cdm.dm, PETSC_FALSE, NULL)
        names, index_sets, subdms = self.dm.createFieldDecomposition()
        self._subdict = {
            names[index]: (index_sets[index], subdms[index])
            for index in range(len(names))
        }
        self.is_setup = True

    def _gather_fields_to_global(self, global_vector):
        for name, field in self.fields.items():
            index_set, subdm = self._subdict[name]
            subvector = global_vector.getSubVector(index_set)
            subdm.localToGlobal(field.vec, subvector)
            global_vector.restoreSubVector(index_set, subvector)

    def _scatter_global_to_fields(self, global_vector):
        """Scatter the solved global vector into every mixed field.

        This is the hook ``SolverBaseClass._dispatch_snes_update`` calls before
        an update callback, and the post-solve copy-back calls it too. The
        multi-field DM has one field per ``MeshVariable``, so it splits the
        local vector by field section; the base class's single-field copy would
        put the whole mixed vector into ``Unknowns.u``.
        """
        import numpy as np

        cdef DM dm = self.dm
        cdef Vec local_vector = dm.getLocalVec()
        dm.globalToLocal(global_vector, local_vector)
        DMPlexSNESComputeBoundaryFEM(dm.dm, <void *>local_vector.vec, NULL)
        section = self.dm.getLocalSection()
        chart_start, chart_end = section.getChart()
        for field_id, field in enumerate(self.mixed_fields):
            indices = []
            for point in range(chart_start, chart_end):
                dof = section.getFieldDof(point, field_id)
                offset = section.getFieldOffset(point, field_id)
                indices.extend(range(offset, offset + dof))
            field_is = PETSc.IS().createGeneral(
                np.asarray(indices, dtype=PETSc.IntType), comm=PETSc.COMM_SELF
            )
            local_field = local_vector.getSubVector(field_is)
            field.vec.array[:] = local_field.array[:]
            local_vector.restoreSubVector(field_is, local_field)
            field_is.destroy()
            target = getattr(field, "_base_var", field)
            target._sync_lvec_to_gvec()
            if hasattr(target, "_canonical_data"):
                target._canonical_data = None
        dm.restoreLocalVec(local_vector)
        self.mesh._stale_lvec = True

    def _before_snes_solve(self, verbose=False):
        """Hook run after the solver is built and before the SNES solve.

        The two-phase solver overrides it to advance the stress history.
        """
        return

    def solve(self, zero_init_guess=None, verbose=False, debug=False, debug_name=None,
              divergence_retries=0):
        """Solve all mixed fields in one PETSc SNES system."""
        zero_init_guess = self._resolve_zero_init_guess(zero_init_guess)
        self._build(verbose=verbose, debug=debug, debug_name=debug_name)
        self.mesh.update_lvec()
        self.dm.setAuxiliaryVec(self.mesh.lvec, None)
        # Advance any state the solve reads before recording the solve in the
        # step transcript, as the Stokes family does: the two-phase hook
        # advances the stress history here, so the transcript orders the
        # history transport before the solve event.
        self._before_snes_solve(verbose=verbose)
        # The hook may write fields -- the two-phase solver advances the stress
        # history there -- so repack and re-attach the auxiliary vector, as the
        # SNES update dispatcher does after a callback, and the first residual
        # is assembled from the values the hook left behind.
        self._refresh_auxiliary_vec()
        self._update_constants(record=True)
        global_vector = self.dm.getGlobalVec()
        global_vector.set(0.0)
        if not zero_init_guess:
            self._gather_fields_to_global(global_vector)
        self.snes.setFromOptions()
        self._snes_solve_with_retries(global_vector, divergence_retries, verbose)
        self._scatter_global_to_fields(global_vector)
        self.dm.restoreGlobalVec(global_vector)
        self._warn_on_divergence()
        self._record_convergence_status()
