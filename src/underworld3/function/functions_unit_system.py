"""
Clean unit-aware wrapper functions for evaluate and global_evaluate.

This module handles all unit conversion logic at the Python layer, providing
a clean interface that automatically converts between dimensional and
non-dimensional coordinate systems.

Architecture:
- Cython layer (_function.pyx): Works ONLY with non-dimensional [0-1] coordinates
  - Functions: evaluate_nd(), global_evaluate_nd()
  - Contract: Expects plain numpy arrays in [0-1] space, returns [0-1] results

- Python wrapper layer (this module): Handles ALL unit conversions
  - Functions: evaluate(), global_evaluate()
  - Responsibilities:
    1) Convert dimensional coords → non-dimensional [0-1]
    2) Call Cython functions with plain arrays
    3) Dimensionalise results [0-1] → dimensional values
    4) Wrap with unit-aware types (UWQuantity or UnitAwareArray)

This clean separation ensures:
- No spaghetti code between Python and Cython layers
- Clear contract: Cython = computation, Python = user interface
- Easy to maintain and test each layer independently
- Single source of truth for unit handling logic
"""

import collections
import warnings

import numpy as np
import sympy
import underworld3 as uw


def _validate_coords_not_sequence(coords):
    """Reject Python list/tuple coordinate input with a clear error.

    Coordinate lists — in particular quantity-valued lists such as
    ``[(x_qty, y_qty)]`` — are NOT a supported coordinate form
    (maintainer ruling D7, 2026-07-06: the coordinate-units family is
    unsupported). Supported forms are documented on :func:`evaluate`.
    Without this guard a list falls through to
    ``uw.non_dimensionalise(list)`` whose error message does not tell
    the user what to pass instead.
    """
    if isinstance(coords, (list, tuple)):
        raise TypeError(
            "evaluate()/global_evaluate() coordinates must be a numpy array "
            "of model-unit values with shape (n_points, dim), or a "
            "unit-aware array (UnitAwareArray, or an array-valued "
            "UWQuantity). Python lists/tuples of coordinates — including "
            "quantity-valued lists such as [(x_qty, y_qty)] — are not "
            "supported. Convert first, e.g. "
            "np.asarray(coords, dtype=float) for plain model-unit numbers, "
            "or uw.non_dimensionalise(quantity) per dimensional coordinate."
        )


def _already_dimensional(expr, scaling_is_active):
    """Whether ``expr`` evaluates to dimensional values already, so its result
    is labelled with its units rather than re-dimensionalised: a named
    expression with units, with scaling off. evaluate and global_evaluate
    decide this alike."""
    from .expressions import UWexpression
    return (not scaling_is_active and isinstance(expr, UWexpression)
            and expr.has_units)


def _evaluate_impl(
    expr,
    coords,
    coord_sys=None,
    other_arguments=None,
    simplify=False,
    verbose=False,
    evalf=False,
    mode="default",
    data_layout=None,
    check_extrapolated=False,
    smoothing=1e-6,
    # Expert overrides (override mode settings)
    rbf=None,
    force_l2=None,
    limit=None,
):
    """
    Evaluate expression at coordinates with automatic unit handling.

    Internal implementation of :func:`evaluate`. The public wrapper
    delegates here and then optionally applies the ``monotone``
    bounded-interpolation post-process. This body is unchanged from the
    historical ``evaluate`` so that ``monotone=False`` is bit-identical.

    This function wraps the Cython evaluate_nd implementation to
    automatically handle unit conversions and return unit-aware results.

    Parameters, return values, and the evaluation-mode notes are
    documented on the public wrapper, :func:`evaluate` — every parameter
    here has the same meaning (the wrapper adds only ``monotone``).
    """
    _validate_coords_not_sequence(coords)

    from ._function import evaluate_nd as _evaluate_nd
    from .unit_conversion import has_units
    from underworld3.units import get_units, _evaluated_units
    from .expressions import unwrap_for_evaluate  # NEW: Use evaluate-specific unwrapper
    from .quantities import quantity, UWQuantity
    from ..utilities.unit_aware_array import UnitAwareArray
    from .pure_sympy_evaluator import is_pure_sympy_expression, evaluate_pure_sympy
    from .expressions import UWexpression

    # Map mode to internal flags (rbf, force_l2)
    # Expert overrides take precedence when explicitly provided
    if rbf is None and force_l2 is None:
        # Use mode settings
        if mode == "fast":
            rbf_flag, force_l2_flag = True, False
        elif mode == "projection":
            rbf_flag, force_l2_flag = False, True
        elif mode == "default":
            rbf_flag, force_l2_flag = False, False
        else:
            raise ValueError(
                f"Unknown mode: '{mode}'. Use 'default', 'fast', or 'projection'."
            )
    else:
        # Expert overrides - use provided values or defaults
        rbf_flag = rbf if rbf is not None else False
        force_l2_flag = force_l2 if force_l2 is not None else False

    # Step 0: CHECK for mixed-mesh expressions
    # All MeshVariable symbols must belong to the same mesh.
    from .expressions import extract_meshes
    expr_meshes = extract_meshes(expr)
    if len(expr_meshes) > 1:
        raise ValueError(
            f"Expression contains MeshVariable symbols from {len(expr_meshes)} "
            f"different meshes. All variables in an expression must belong to "
            f"the same mesh. Use var.copy_into() to transfer data first."
        )
    _refuse_mixed_unit_leaves(expr)

    # Step 1: UNWRAP to canonical form (preprocessing/compiler IR)
    # This converts ALL expressions to a standardized form:
    # - UWexpressions substituted with base SI numeric values
    # - Result dimensionality tracked for correct unit wrapping
    # This is the single source of truth for unit handling!
    from .expressions import unwrap_for_evaluate

    scaling_is_active = uw.is_nondimensional_scaling_active()
    expr_unwrapped, result_dimensionality = unwrap_for_evaluate(expr, scaling_active=scaling_is_active)

    # IMPORTANT: Check if the unwrapped value is already in dimensional form.
    # This only applies when scaling is NOT active - in that case, unwrap_for_evaluate()
    # returns expr.value (dimensional), not expr.data (non-dimensional).
    #
    # When scaling IS active, unwrap_for_evaluate() always returns ND values (expr.data),
    # so we MUST re-dimensionalize regardless of whether the original expression has units.
    #
    # The case where this matters:
    #   T_anal = T_left + (T_right - T_left) * sympy.erf(theta)
    # where T_left, T_right are UWQuantity with units 'K'.
    # Without scaling: unwrap returns dimensional values (300 K) - don't re-dim
    # With scaling: unwrap returns ND values (0.3 if T_scale=1000K) - MUST re-dim
    expr_already_dimensional = _already_dimensional(expr, scaling_is_active)

    # Step 2: OPTIMIZE - Check if unwrapped form is pure sympy (no mesh data)
    # If so, use fast lambdified evaluation instead of full RBF machinery
    is_pure_sympy, free_symbols, symbol_type = is_pure_sympy_expression(expr_unwrapped)

    if is_pure_sympy:
        # Pure sympy expression - use optimized lambdify path
        # Note: expr_unwrapped is already in canonical form (base SI units)

        # Convert coordinates
        if isinstance(coords, UnitAwareArray):
            coords_nondim = uw.non_dimensionalise(coords)
            coords_for_eval = np.asarray(coords_nondim, dtype=np.float64)
        elif isinstance(coords, UWQuantity):
            coords_nondim = uw.non_dimensionalise(coords)
            if hasattr(coords_nondim, 'value'):
                coords_for_eval = np.asarray(coords_nondim.value, dtype=np.float64)
            else:
                coords_for_eval = np.asarray(coords_nondim, dtype=np.float64)
        elif isinstance(coords, np.ndarray):
            coords_for_eval = np.asarray(coords, dtype=np.float64)
        else:
            coords_nondim = uw.non_dimensionalise(coords)
            coords_for_eval = np.asarray(coords_nondim, dtype=np.float64)

        # Evaluate using optimized lambdification
        raw_values = evaluate_pure_sympy(expr_unwrapped, coords_for_eval)

        # Step 3: Re-dimensionalize and wrap with units
        # GATEWAY PRINCIPLE: evaluate() ALWAYS returns dimensional values when units are known
        result_units = _evaluated_units(expr)
        if result_units is not None:
            if expr_already_dimensional:
                # Expression was built from UWQuantity arithmetic - values are ALREADY dimensional
                # Just wrap with units, do NOT re-dimensionalise
                if np.isscalar(raw_values):
                    result_with_units = quantity(float(raw_values), result_units)
                else:
                    result_with_units = UnitAwareArray(raw_values, units=result_units)

                if check_extrapolated:
                    extrapolated = np.full((coords_for_eval.shape[0],), False, dtype=bool)
                    return result_with_units, extrapolated
                else:
                    return result_with_units
            elif result_dimensionality is not None:
                # Values are non-dimensional - need to re-dimensionalise
                try:
                    # Re-dimensionalize: ND value → dimensional value
                    # This multiplies by the appropriate reference scale
                    dimensional_result = uw.dimensionalise(raw_values, target_dimensionality=result_dimensionality)

                    if check_extrapolated:
                        extrapolated = np.full((coords_for_eval.shape[0],), False, dtype=bool)
                        return dimensional_result, extrapolated
                    else:
                        return dimensional_result
                except Exception:
                    # If dimensionalise fails, wrap raw values with units
                    if np.isscalar(raw_values):
                        result_with_units = quantity(float(raw_values), result_units)
                    else:
                        result_with_units = UnitAwareArray(raw_values, units=result_units)

                    if check_extrapolated:
                        extrapolated = np.full((coords_for_eval.shape[0],), False, dtype=bool)
                        return result_with_units, extrapolated
                    else:
                        return result_with_units
            else:
                # Has units but no dimensionality - just wrap with units
                if np.isscalar(raw_values):
                    result_with_units = quantity(float(raw_values), result_units)
                else:
                    result_with_units = UnitAwareArray(raw_values, units=result_units)

                if check_extrapolated:
                    extrapolated = np.full((coords_for_eval.shape[0],), False, dtype=bool)
                    return result_with_units, extrapolated
                else:
                    return result_with_units

        # No dimensionality - return plain array
        if check_extrapolated:
            extrapolated = np.full((coords_for_eval.shape[0],), False, dtype=bool)
            return raw_values, extrapolated
        else:
            return raw_values

    # Step 1: Unwrap expression with proper unit handling for evaluate path
    # NEW: unwrap_for_evaluate() handles:
    # - UWexpression composition: Recursively unwraps (rho0 * alpha) etc.
    # - Constants: Non-dimensionalized (e.g., 1500 K → 1.0)
    # - Variables: Preserved as symbols (already ND in PETSc)
    # - Dimensionality: Tracked for re-dimensionalization
    scaling_is_active = uw.is_nondimensional_scaling_active()
    expr_unwrapped, result_dimensionality = unwrap_for_evaluate(expr, scaling_active=scaling_is_active)

    # A swarm proxy the expression reads is refreshed here, on every rank
    # together, for every mode: .sym does not refresh, and the
    # rbf, evalf and derivative paths read the proxy before, or without, the
    # update_lvec of the default path.
    from underworld3.swarm import _sync_swarms_read_by
    _sync_swarms_read_by(expr_unwrapped)

    # Step 2: Convert dimensional coordinates to non-dimensional [0-1] form
    # Internal mesh KDTrees are built with non-dimensional [0-1] coordinates from PETSc
    # User-facing var.coords properties may have dimensional units (meters)

    # Handle different coordinate input types
    # IMPORTANT: Check for UnitAwareArray BEFORE np.ndarray since it inherits from ndarray
    if isinstance(coords, UnitAwareArray):
        # Unit-aware array - need to non-dimensionalise
        coords_nondim = uw.non_dimensionalise(coords)
        coords_for_eval = np.asarray(coords_nondim, dtype=np.float64)
    elif isinstance(coords, UWQuantity):
        # UWQuantity from arithmetic operations (e.g., coords - dt * velocity)
        coords_nondim = uw.non_dimensionalise(coords)
        if hasattr(coords_nondim, 'value'):
            coords_for_eval = np.asarray(coords_nondim.value, dtype=np.float64)
        else:
            coords_for_eval = np.asarray(coords_nondim, dtype=np.float64)
    elif isinstance(coords, np.ndarray):
        # Plain numpy array - assume it's already [0-1] non-dimensional
        coords_for_eval = np.asarray(coords, dtype=np.float64)
    else:
        # Other type - try to non-dimensionalise
        coords_nondim = uw.non_dimensionalise(coords)
        coords_for_eval = np.asarray(coords_nondim, dtype=np.float64)

    # Ensure coordinates are 2D: shape (N, ndim) not (ndim,)
    # This handles single coordinate evaluation: coords[60] -> shape (2,) -> (1, 2)
    if coords_for_eval.ndim == 1:
        coords_for_eval = np.atleast_2d(coords_for_eval)

    # Serial only: a rank-local evaluate in parallel does not know the global
    # extent without a collective; global_evaluate does the same check there.
    if uw.mpi.size == 1 and not check_extrapolated:
        _refuse_points_far_outside(expr, coords_for_eval, collective=False)

    # Step 3: Call Cython implementation with plain non-dimensional arrays
    # NOTE: Returns NON-DIMENSIONAL values [0-1] since we queried
    # the KDTree with non-dimensional coordinates
    raw_result_nondim = _evaluate_nd(
        expr_unwrapped,
        coords_for_eval,
        coord_sys=coord_sys,
        other_arguments=other_arguments,
        simplify=simplify,
        verbose=verbose,
        evalf=evalf,
        rbf=rbf_flag,
        data_layout=data_layout,
        check_extrapolated=True,      # always: free, and needed for the guard below
        force_l2=force_l2_flag,
        smoothing=smoothing,
        limit=limit,
    )

    # Step 4: Unpack the extrapolation flag.
    #
    # It is requested UNCONDITIONALLY. Measured cost of asking for it: none —
    # 0.0073 s/call against 0.0075 s/call without, on 1969 points, i.e. inside the
    # noise. The locator has to decide whether it located a point in order to fall
    # back, so the mask is already known and returning it is free.
    raw_values, extrapolated = raw_result_nondim

    _warn_if_points_are_not_owned(extrapolated)

    # Step 5: Re-dimensionalize and wrap with units
    # GATEWAY PRINCIPLE: evaluate() ALWAYS returns dimensional values when units are known
    # The user sees dimensional results; non-dimensional is for internal solver use only

    if result_dimensionality is not None:
        # We have unit information - re-dimensionalize and wrap the result
        result_units = _evaluated_units(expr)
        if result_units is not None:
            try:
                # Re-dimensionalize: ND value → dimensional value
                dimensional_result = uw.dimensionalise(raw_values, target_dimensionality=result_dimensionality)

                if check_extrapolated:
                    return dimensional_result, extrapolated
                else:
                    return dimensional_result
            except Exception:
                # If dimensionalise fails, wrap raw values with units
                if np.isscalar(raw_values):
                    result_with_units = quantity(float(raw_values), result_units)
                else:
                    result_with_units = UnitAwareArray(raw_values, units=result_units)

                if check_extrapolated:
                    return result_with_units, extrapolated
                else:
                    return result_with_units

    # No dimensionality info - return plain array (no units)
    if check_extrapolated:
        return raw_values, extrapolated
    else:
        return raw_values


def _global_evaluate_impl(
    expr,
    coords=None,
    coord_sys=None,
    other_arguments=None,
    simplify=False,
    verbose=False,
    evalf=False,
    mode="default",
    data_layout=None,
    check_extrapolated=False,
    smoothing=1e-6,
    # Expert overrides (override mode settings)
    rbf=None,
    force_l2=None,
    local_fallback=True,
    limit=None,
):
    """
    Global evaluate with automatic unit-aware results.

    Internal implementation of :func:`global_evaluate`. The public
    wrapper delegates here and then optionally applies the ``monotone``
    bounded-interpolation post-process. This body is unchanged from the
    historical ``global_evaluate`` so that ``monotone=False`` is
    bit-identical.

    Similar to evaluate() but performs global evaluation across all processes.
    Returns unit-aware objects when expression has units.

    Parameters
    ----------
    expr : sympy expression or UWexpression
        Expression to evaluate
    coords : array-like, optional
        Coordinates at which to evaluate (default: None)
    coord_sys : CoordinateSystem, optional
        Coordinate system to use (default: None)
    other_arguments : dict, optional
        Additional arguments for evaluation (default: None)
    simplify : bool, optional
        Whether to simplify expression (default: True)
    verbose : bool, optional
        Verbose output (default: False)
    evalf : bool, optional
        Force numerical evaluation via sympy evalf (default: False)
    mode : str, optional
        Evaluation mode controlling accuracy vs speed tradeoff.
        Options: ``"default"`` (accurate, projection for derivatives),
        ``"fast"`` (Clement gradient, RBF everywhere),
        ``"projection"`` (always L2 projection).
        Default: ``"default"``
    data_layout : callable, optional
        Data layout specification (default: None)
    check_extrapolated : bool, optional
        Check for extrapolated values (default: False)
    smoothing : float, optional
        Smoothing parameter for L2 projection (dimensionless).
        Only used when projection is active. Default: 1e-6
    rbf : bool, optional
        Expert override: Force RBF interpolation everywhere. Overrides mode.
    force_l2 : bool, optional
        Expert override: Force L2 projection path. Overrides mode.
    local_fallback : bool, optional
        Parallel-only. When True (default), query points that no rank can
        locate in-cell are resolved by a best-claim reduction so the parallel
        result matches serial ``evaluate`` (extrapolate from the true nearest
        cell). Set False to restore the legacy silently-wrong out-of-domain
        behaviour. The ``GE_LOCAL_FALLBACK`` env var, if set, overrides this.

    Returns
    -------
    UWQuantity, UnitAwareArray, or ndarray
        If non-dimensional scaling is active, returns plain ndarray.
        Otherwise returns result with appropriate unit tracking.

    Notes
    -----
    See :func:`evaluate` for details on evaluation modes.
    """
    _validate_coords_not_sequence(coords)

    from ._function import global_evaluate_nd as _global_evaluate_nd
    from ..units import get_units, _evaluated_units
    from .quantities import quantity, UWQuantity
    from ..utilities.unit_aware_array import UnitAwareArray
    from .pure_sympy_evaluator import is_pure_sympy_expression, evaluate_pure_sympy

    # Map mode to internal flags (rbf, force_l2)
    # Expert overrides take precedence when explicitly provided
    if rbf is None and force_l2 is None:
        # Use mode settings
        if mode == "fast":
            rbf_flag, force_l2_flag = True, False
        elif mode == "projection":
            rbf_flag, force_l2_flag = False, True
        elif mode == "default":
            rbf_flag, force_l2_flag = False, False
        else:
            raise ValueError(
                f"Unknown mode: '{mode}'. Use 'default', 'fast', or 'projection'."
            )
    else:
        # Expert overrides - use provided values or defaults
        rbf_flag = rbf if rbf is not None else False
        force_l2_flag = force_l2 if force_l2 is not None else False

    # OPTIMIZATION: Check if this is a pure sympy expression (no UW3 variable data)
    # If so, use fast lambdified evaluation instead of full RBF machinery
    # This includes expressions with mesh coordinates (BaseScalar) or pure symbols
    _refuse_mixed_unit_leaves(expr)
    is_pure_sympy, free_symbols, symbol_type = is_pure_sympy_expression(expr)

    if is_pure_sympy and coords is not None and (rbf_flag or evalf):
        # Pure sympy expression with explicit coords - use optimized path
        # This is the same as evaluate() but for global context

        # Convert coordinates
        if isinstance(coords, UnitAwareArray):
            coords_nondim = uw.non_dimensionalise(coords)
            coords_for_eval = np.asarray(coords_nondim, dtype=np.float64)
        elif isinstance(coords, UWQuantity):
            coords_nondim = uw.non_dimensionalise(coords)
            if hasattr(coords_nondim, 'value'):
                coords_for_eval = np.asarray(coords_nondim.value, dtype=np.float64)
            else:
                coords_for_eval = np.asarray(coords_nondim, dtype=np.float64)
        elif isinstance(coords, np.ndarray):
            coords_for_eval = np.asarray(coords, dtype=np.float64)
        else:
            coords_nondim = uw.non_dimensionalise(coords)
            coords_for_eval = np.asarray(coords_nondim, dtype=np.float64)

        # Evaluate using optimized lambdification
        raw_result = evaluate_pure_sympy(expr, coords_for_eval)

        # Handle units (same logic as evaluate())
        if uw.is_nondimensional_scaling_active():
            return raw_result

        result_units = _evaluated_units(expr)
        if result_units is None:
            return raw_result

        if np.isscalar(raw_result):
            return quantity(float(raw_result), result_units)
        else:
            return UnitAwareArray(raw_result, units=result_units)

    # CRITICAL: Extract base numpy array from UnitAwareArray before passing to Cython
    # Cython code uses typed memory views that don't work with numpy subclasses
    if coords is not None:
        if isinstance(coords, UnitAwareArray):
            # Extract base array and non-dimensionalize if needed
            coords_nondim = uw.non_dimensionalise(coords)
            coords_for_cython = np.asarray(coords_nondim, dtype=np.float64)
        elif isinstance(coords, UWQuantity):
            # UWQuantity from arithmetic operations (e.g., coords - dt * velocity)
            # Extract the underlying value and non-dimensionalize
            coords_nondim = uw.non_dimensionalise(coords)
            # coords_nondim might be a scalar or array - ensure it's an array
            if hasattr(coords_nondim, 'value'):
                coords_for_cython = np.asarray(coords_nondim.value, dtype=np.float64)
            else:
                coords_for_cython = np.asarray(coords_nondim, dtype=np.float64)
        elif isinstance(coords, np.ndarray):
            coords_for_cython = np.asarray(coords, dtype=np.float64)
        else:
            coords_for_cython = coords
    else:
        coords_for_cython = coords

    # CRITICAL FIX (2025-11-28): Match evaluate() gateway behavior.
    # global_evaluate must return dimensional results, just like evaluate().
    # Previously returned raw ND values when scaling was active - this was WRONG.

    # Step 1: Track dimensionality for re-dimensionalization (same as evaluate())
    from .expressions import unwrap_for_evaluate
    scaling_is_active = uw.is_nondimensional_scaling_active()
    _, result_dimensionality = unwrap_for_evaluate(expr, scaling_active=scaling_is_active)

    # Every rank calls both, whatever its own points: they are collective (#786).
    _refuse_non_finite_points(expr, coords_for_cython)
    if not check_extrapolated:
        _refuse_points_far_outside(expr, coords_for_cython, collective=True)

    # The Cython path lambdifies the expression as given, so it goes unwrapped,
    # as evaluate passes it: a named constant's symbol was undefined there
    # (NameError; #1331), and a named expression's symbol printed its LaTeX
    # name into the generated Python (SyntaxError; #1405).
    from .expressions import unwrap
    # the agreed refresh of any swarm proxy read, as in evaluate
    from underworld3.swarm import _sync_swarms_read_by
    _sync_swarms_read_by(unwrap(_as_symbolic(expr)))
    expr_for_nd = unwrap_for_evaluate(expr, scaling_active=scaling_is_active)[0]
    raw_result = _global_evaluate_nd(
        expr_for_nd,
        coords=coords_for_cython,
        coord_sys=coord_sys,
        other_arguments=other_arguments,
        simplify=simplify,
        verbose=verbose,
        evalf=evalf,
        rbf=rbf_flag,
        data_layout=data_layout,
        check_extrapolated=check_extrapolated,
        force_l2=force_l2_flag,
        smoothing=smoothing,
        local_fallback=local_fallback,
        limit=limit,
    )

    # Step 2: Re-dimensionalize and wrap with units (GATEWAY PRINCIPLE)
    # global_evaluate() ALWAYS returns dimensional values when units are known,
    # exactly like evaluate(). The user sees dimensional results.

    if result_dimensionality is not None:
        # We have unit information - re-dimensionalize and wrap the result
        result_units = _evaluated_units(expr)
        if result_units is not None:
            try:
                # A named expression with units is already dimensional with
                # scaling off: it is labelled, as evaluate labels it, rather
                # than re-dimensionalised (a dimensionless one would come back
                # unlabelled where evaluate says dimensionless)
                if _already_dimensional(expr, scaling_is_active):
                    if np.isscalar(raw_result):
                        return quantity(float(raw_result), result_units)
                    return UnitAwareArray(raw_result, units=result_units)
                # Re-dimensionalize: ND value → dimensional value
                dimensional_result = uw.dimensionalise(raw_result, target_dimensionality=result_dimensionality)
                return dimensional_result
            except Exception:
                # Fall through to simple wrapping if dimensionalise fails
                pass

    # Fallback: Try to get units from expression and wrap
    result_units = _evaluated_units(expr)

    if result_units is None:
        # No units - return as-is
        return raw_result

    # Expression has units but couldn't dimensionalize - wrap with units
    if np.isscalar(raw_result):
        # Scalar result - wrap as UWQuantity
        return quantity(float(raw_result), result_units)
    else:
        # Array result - wrap as UnitAwareArray
        return UnitAwareArray(raw_result, units=result_units)


# ---------------------------------------------------------------------------
# Monotone (bounded) interpolation
#
# An opt-in post-process that bounds an interpolated result to the local
# data range of its source field. Lifted from the semi-Lagrangian
# advection-diffusion trace-back (``SemiLagrangian.update_pre_solve``),
# where FE Lagrange-P3 overshoot at non-nodal upstream points ignited
# catastrophic ringing in high-Ra free-surface convection (PR #186/#188).
# Exposed here so any resampling path (remesh re-interpolation, projection,
# restart, the SL DDt itself) can request the same bounded result from one
# place. It operates on the already-computed numbers and never touches the
# symbolic evaluation path.
# ---------------------------------------------------------------------------


def _normalize_monotone(monotone):
    """Map the ``monotone`` kwarg to a canonical mode string or ``None``.

    ``False`` / ``None`` → ``None`` (no limiting); ``True`` → ``"clamp"``
    (the cheap, always-safe choice); ``"clamp"`` / ``"pick"`` pass
    through. Anything else raises ``ValueError``.
    """
    if monotone is False or monotone is None:
        return None
    if monotone is True:
        return "clamp"
    if monotone in ("clamp", "pick"):
        return monotone
    raise ValueError(
        f"Unknown monotone option: {monotone!r}. "
        f"Use False, True, 'clamp', or 'pick'."
    )


def _monotone_source_variable(expr):
    """The single MeshVariable (and component, or -1) a monotone bound is
    taken from, or ``ValueError``.

    Decided from the expression alone, so every rank reaches the same answer
    before any evaluation starts: a refusal raised on one rank only, part way
    through a collective evaluation, left the others waiting.
    """
    from .expressions import extract_meshes

    meshes = extract_meshes(expr)
    if len(meshes) != 1:
        raise ValueError(
            "monotone interpolation requires an expression backed by a "
            f"single MeshVariable, but the expression references "
            f"{len(meshes)} mesh(es). Composite / multi-field expressions "
            "are not supported (the neighbour bound across fields is "
            "ill-defined)."
        )
    mesh = next(iter(meshes))
    hit = uw.discretisation.meshVariable_lookup_by_symbol(mesh, expr)
    if hit is None:
        raise ValueError(
            "monotone interpolation requires an expression that is a "
            "single MeshVariable (or one of its components), e.g. `T.sym`. "
            "Composite expressions such as `a*T.sym + b` cannot be bounded "
            "against a single source field."
        )
    var, comp = hit
    return mesh, var, comp


def _clamp_by_containing_cell():
    """Whether ``monotone="clamp"`` bounds by the containing cell (the default,
    #682) or, with ``UW_MONOTONE_CLAMP_BOUND=nearest``, by the ``mesh.dim + 1``
    nearest DOFs on the asking rank as before (kept only to reproduce earlier
    results: it clips linear fields and is wrong in parallel)."""
    import os
    return os.environ.get("UW_MONOTONE_CLAMP_BOUND", "cell").strip().lower() != "nearest"


def _containing_cell_clamp(expr):
    """Build the ``limit`` callback for ``monotone="clamp"`` (#682).

    Each value is clipped into the per-component ``[min, max]`` of the source
    variable's DOFs in the closure of the cell the value was interpolated in:
    the element's own range. The cell is the evaluator's own answer (the cell
    ``DMInterpolationEvaluate_UW`` took the closure of), handed back up through
    ``petsc_interpolate``, so nothing is located twice and no distance is used.
    All the closure's DOFs count, P2 and higher edge and face DOFs included.

    The callback runs inside ``evaluate_nd`` on the rank that evaluated the
    points, where the cell and its closure's DOFs are local, so there is no
    seam truncation and no halo is needed. The bound is the same at any rank
    count for a point inside a cell. A point exactly on a face (or edge or
    vertex) that cells share takes the bound of whichever of them the
    evaluating rank's locator returned, so on such points it can depend on the
    partition until the locator settles ties by the mesh (the locator rework).
    A point no cell owns (``-1``) is
    left as it is: its value comes from the inverse-distance RBF rung, a
    convex combination of nodal values, which is bounded already.

    The bound is taken from ``mesh.lvec`` in non-dimensional units, the frame
    the evaluator works in, so units need no handling here.
    """
    from ._dminterp_wrapper import cell_closure_field_range

    mesh, var, comp = _monotone_source_variable(expr)
    rows, columns = var.sym.shape
    if comp is not None and comp >= 0:
        entry = var.sym_1d[comp]
        i, j = next((i, j) for i in range(rows) for j in range(columns)
                    if var.sym[i, j] == entry)
        stored_column = [var._data_layout(i, j)]
    else:
        stored_column = [var._data_layout(i, j)
                         for i in range(rows) for j in range(columns)]
    field_id = var.field_id
    num_components = var.num_components

    def limit(values, cells):
        cells = np.asarray(cells, dtype=np.int64).reshape(-1)
        located = cells >= 0
        if not located.any():
            return values
        unique_cells, which = np.unique(cells[located], return_inverse=True)
        lo, hi = cell_closure_field_range(
            mesh, field_id, num_components, unique_cells)
        lo = lo[:, stored_column][which]
        hi = hi[:, stored_column][which]
        limited = np.array(values, dtype=np.float64, copy=True)
        flat = limited.reshape(limited.shape[0], -1)
        flat[located] = np.clip(flat[located], lo, hi)
        return flat.reshape(limited.shape)

    return limit


def _apply_monotone_limit(
    expr, coords, value, mode, coord_sys=None, other_arguments=None):
    """Bound an interpolated result by the ``mesh.dim + 1`` nearest source
    DOFs, after the evaluation, on the asking rank.

    This is ``monotone="pick"``, and ``"clamp"`` only under
    ``UW_MONOTONE_CLAMP_BOUND=nearest``. The default ``"clamp"`` is applied
    inside the evaluator, by the containing cell's closure
    (:func:`_containing_cell_clamp`, #682).

    - ``mode == "pick"`` keeps the in-bounds result and re-evaluates only
      the out-of-bounds subset via the bounded RBF path (``evalf=True``,
      which is intrinsically neighbour-bounded). ``evalf=True`` is a
      deliberate override -- the FE result is exactly what overshot, so we
      do *not* honour the caller's ``mode``/``rbf``/``force_l2`` here.
      ``coord_sys`` / ``other_arguments`` are propagated so the re-eval
      stays in the same frame.

    MVP scope: a single source MeshVariable. ``expr`` must resolve
    directly to one mesh variable (or one of its components, e.g.
    ``T.sym``); composite / multi-field expressions raise ``ValueError``
    because the neighbour bound across fields is ill-defined.

    The clamp algorithm is lifted verbatim from the SL trace-back limiter
    so that routing the DDt through here is bit-identical.
    """
    from ..utilities.unit_aware_array import UnitAwareArray

    if mode not in ("clamp", "pick"):
        raise ValueError(f"Unknown monotone mode {mode!r}")

    # "pick" re-evaluates the out-of-bounds subset via a collective
    # global_evaluate, gated on a rank-local mask -> would deadlock in
    # parallel (see TODO(parallel) below). Fail fast with a clear message
    # instead of hanging. "clamp" is rank-local-only and parallel-safe.
    if mode == "pick" and uw.mpi.size > 1:
        raise NotImplementedError(
            "monotone='pick' is serial-only: its out-of-bounds "
            "re-evaluation is gated on a rank-local mask around a "
            "collective evaluate and would deadlock under MPI. Use "
            "monotone='clamp' (parallel-safe) instead."
        )

    # --- Resolve the single source MeshVariable --------------------------
    mesh, var, _comp = _monotone_source_variable(expr)

    # --- Convert coords to the ND space of the source DOF cloud ----------
    # In unit-aware runs `coords` is dimensional (e.g. metres) while
    # `var.coords_nd` is [0,1] non-dimensional, so the kdtree must compare
    # like with like. Same conversion as the SL trace-back.
    if hasattr(coords, "magnitude"):
        coords_raw = uw.non_dimensionalise(coords)
        if isinstance(coords_raw, UnitAwareArray):
            coords_nd = np.array(coords_raw)
        elif hasattr(coords_raw, "magnitude"):
            coords_nd = coords_raw.magnitude
        else:
            coords_nd = np.asarray(coords_raw)
    else:
        coords_nd = np.asarray(coords)

    psi_coords_nd = np.asarray(var.coords_nd)
    if hasattr(psi_coords_nd, "magnitude"):
        psi_coords_nd = np.asarray(psi_coords_nd.magnitude)

    # --- kNN neighbour stats from the source nodal data ------------------
    # TODO(parallel): the KDTree is built from rank-local `var.coords_nd`,
    # so near a partition seam the neighbour stats bound against a
    # truncated neighbourhood. This matches the validated SL behaviour. For
    # full parallel correctness the bound should include halo / global DOF
    # neighbours -- see the nav-only overlap-clone machinery
    # (project_parallel_point_eval_decision) as the hook if hardened.
    nnn = mesh.dim + 1
    # A rank owning no cells owns no source DOFs: there is no neighbourhood
    # to bound against, and the stencil gather would index an empty array
    # (issue #405). Such a rank also has no interior evaluation points, so
    # `value` is empty and returning it unchanged is exact, not a fallback.
    # Purely rank-local: "pick" (the only collective mode) is refused above
    # under MPI, so this early return cannot skip a collective.
    if psi_coords_nd.shape[0] == 0 or np.asarray(coords_nd).shape[0] == 0:
        return value
    kdt = uw.kdtree.KDTree(np.ascontiguousarray(psi_coords_nd))
    _, idxs = kdt.query(
        np.ascontiguousarray(coords_nd), k=nnn, sqr_dists=False)
    psi_data = np.asarray(var.data)
    # Flatten trailing dims to compute per-coord nbr stats, then restore
    # the original shape afterwards.
    psi_data_flat = psi_data.reshape(psi_data.shape[0], -1)
    nbr_vals = psi_data_flat[idxs]
    # The stored columns follow _data_layout and `value` runs by row, so each bound
    # is put in the place of the entry it bounds: a MATRIX stores by column, and a
    # symmetric tensor stores one column for two entries.
    rows, columns = var.sym.shape
    stored_column = [var._data_layout(i, j) for i in range(rows) for j in range(columns)]
    if _comp >= 0:
        # One component of the variable: ``value`` holds that entry alone, so its
        # bound is that entry's stored column, not the whole variable's (#1000).
        entry = var.sym_1d[_comp]
        i, j = next((i, j) for i in range(rows) for j in range(columns)
                    if var.sym[i, j] == entry)
        stored_column = [var._data_layout(i, j)]
    nbr_min = nbr_vals.min(axis=1)[:, stored_column]
    nbr_max = nbr_vals.max(axis=1)[:, stored_column]

    # The bounds come from var.data, which is non-dimensional, and ``value`` carries
    # units in a units model: compare them in one frame, then give the result
    # ``value``'s units back.
    value_units = getattr(value, "units", None)
    to_model = 1.0
    if value_units is not None:
        one = uw.non_dimensionalise(UnitAwareArray(np.array([1.0]), units=value_units))
        to_model = float(np.asarray(getattr(one, "magnitude", one)).reshape(-1)[0])
    veep_np = np.asarray(getattr(value, "magnitude", value)) * to_model
    orig_shape = veep_np.shape
    veep_flat = veep_np.reshape(nbr_min.shape)

    if mode == "clamp":
        limited = np.clip(veep_flat, nbr_min, nbr_max).reshape(orig_shape)
        if value_units is not None:
            limited = UnitAwareArray(limited / to_model, units=value_units)
        return limited

    # "pick": re-evaluate via RBF only at the subset of coords whose
    # result is out-of-bounds. Keeps cost dominated by the cheap pass
    # when most points are in-bounds.
    out_of_bounds = ((veep_flat < nbr_min) | (veep_flat > nbr_max))
    oob_mask = out_of_bounds.any(
        axis=tuple(range(1, out_of_bounds.ndim)))
    veep_lim = veep_flat.copy()
    # TODO(parallel): this re-evaluation is gated on a rank-local
    # `oob_mask.any()`, so in parallel one rank may enter the
    # (collective) global_evaluate while another skips it -> deadlock.
    # Guarded against above (pick is serial-only) until the rank-local
    # bound is hardened (see project_parallel_point_eval_decision).
    if oob_mask.any():
        # `coords` is an ndarray / UnitAwareArray here (the evaluator
        # rejects non-array coords upstream, before monotone runs), so
        # boolean masking preserves both the data and any units.
        oob_coords = coords[oob_mask]
        value_rbf_oob = global_evaluate(
            expr, oob_coords, coord_sys=coord_sys,
            other_arguments=other_arguments, evalf=True)
        vrbf_flat = (np.asarray(getattr(value_rbf_oob, "magnitude", value_rbf_oob))
                     * to_model).reshape((-1,) + veep_flat.shape[1:])
        # Only overwrite entries individually out of bounds
        # (multi-component case).
        sub_oob = out_of_bounds[oob_mask]
        veep_sub = veep_lim[oob_mask]
        veep_sub = np.where(sub_oob, vrbf_flat, veep_sub)
        veep_lim[oob_mask] = veep_sub

    limited = veep_lim.reshape(orig_shape)
    if value_units is not None:
        limited = UnitAwareArray(limited / to_model, units=value_units)
    return limited


@uw.timing.routine_timer_decorator
def _warn_if_points_are_not_owned(extrapolated):
    """Warn when a parallel `evaluate` silently answered for points this rank does
    not own.

    `evaluate` is RANK-LOCAL: it answers from this rank's portion of the mesh. In
    serial that is the whole mesh and everything is exact. In parallel, a query
    point owned by another rank is not located here, so the locator falls back to
    extrapolation and returns a plausible number that is simply wrong — and two
    ranks asked the identical question return different answers.

    Measured (#606), P2 field holding x^2+2y^2 on a unit box, querying every rank's
    own DOF coordinates allgathered — so every point is a mesh node:

        np=1  all coords   max error 8.9e-16
        np=2  own coords   max error 6.7e-16      <- rank-local use is exact
        np=2  all coords   max error 1.48         <- on a field whose range is 3
        np=4  all coords   max error 2.59, two thirds of points wrong

    The extrapolation mask is an EXACT detector of those points: at np=2, 69 of 166
    flagged and 69 wrong, with no wrong-but-unflagged and no flagged-but-fine; at
    np=4, 120 and 120. Maximum error among unflagged points was 8.9e-16. So this
    warning has neither false negatives nor false positives on the case that
    motivated it.

    Serial is deliberately NOT warned about: there, an extrapolated point is one
    genuinely outside the domain, which is a legitimate thing to ask for.
    """
    if uw.mpi.size == 1 or extrapolated is None:
        return
    flagged = int(np.count_nonzero(extrapolated))
    if not flagged:
        return
    total = int(np.asarray(extrapolated).size)
    warnings.warn(
        f"evaluate() is rank-local: {flagged} of {total} query points are not "
        f"located on this rank (rank {uw.mpi.rank} of {uw.mpi.size}), so their "
        "values were EXTRAPOLATED and are wrong — different ranks will disagree "
        "for the same query. Use global_evaluate() for points that may be owned "
        "elsewhere, or restrict the query to this rank's own coordinates (#606).",
        RuntimeWarning,
        stacklevel=3,
    )


_internal_resampling_depth = 0


class _internal_resampling:
    """Context for the library's own work that the user-facing units refusals
    are not meant for: a remap after a mesh move or a refinement transfer (whose
    points can lie more than a cell outside the old geometry), a solver's own
    history evaluation, and the adjoint's inert scratch assemblers (whose bare
    parameter values are overridden by their templates). Under it the far-point
    refusal (#786), the mixed-units refusal (#904) and the bare-number setter
    refusal stand aside. Entered on every rank by collective code, so the checks
    it switches off are skipped on every rank alike."""

    def __enter__(self):
        global _internal_resampling_depth
        _internal_resampling_depth += 1
        return self

    def __exit__(self, *exc):
        global _internal_resampling_depth
        _internal_resampling_depth -= 1
        return False


def _as_symbolic(expr):
    """``expr`` as sympy: a mesh or swarm variable passed itself, rather than its
    ``.sym``, is read through ``.sym``, as the evaluators read it."""
    import sympy

    if not isinstance(expr, (sympy.Basic, sympy.MatrixBase)) and hasattr(expr, "sym"):
        return expr.sym
    return expr

def _has_dimension(units):
    """True for units with a physical dimension. Pint's ``dimensionless`` (and
    any unit that reduces to it) is no units for every check here: a field or
    constant declared dimensionless is a known pure number (#904)."""
    if units is None:
        return False
    try:
        return bool(dict((1.0 * uw.units(str(units))).dimensionality))
    except Exception:
        # Sanctioned fallback: a unit label pint cannot parse is treated as
        # dimensional, the safe side for a refusal that names it.
        return True

def _unit_leaves(expr):
    """The leaves of ``expr`` that decide its units, split by whether they carry
    units: ``(unitless_fields, dimensional)``, each a sorted list of names.

    A leaf is a mesh or swarm variable (through its function's ``meshvar``
    back-reference, derivatives included) or a named expression that carries
    units. Named expressions are walked into, each once, so a nested chain costs
    one visit per expression (#1080). Coordinates and plain numbers are not
    leaves: a number is a pure number, and a coordinate inside a composite
    expression is already read in model units.
    """
    import sympy
    from .expressions import UWexpression

    unitless, dimensional = set(), set()
    seen = set()
    stack = [_as_symbolic(expr)]
    while stack:
        e = stack.pop()
        if isinstance(e, UWexpression):
            if id(e) in seen:
                continue
            seen.add(id(e))
            if (getattr(e, "has_units", False)
                    and _has_dimension(getattr(e, "units", None))):
                dimensional.add(str(e.name))
            stack.append(e.sym)
            continue
        if isinstance(e, sympy.MatrixBase):
            stack.extend(list(e))
            continue
        if not hasattr(e, "atoms"):
            continue
        for atom in e.atoms(sympy.Function, sympy.Derivative):
            ref = getattr(type(atom), "meshvar", None)
            if ref is None and isinstance(atom, sympy.Derivative):
                ref = getattr(type(atom.expr), "meshvar", None)
            var = ref() if callable(ref) else ref
            if var is None:
                continue
            units = getattr(var, "units", None)
            if units is None:
                unitless.add(str(getattr(var, "name", var)))
            elif _has_dimension(units):
                dimensional.add(str(getattr(var, "name", var)))
            # declared dimensionless: a known pure number, in neither set
        for atom in e.atoms(sympy.Symbol):
            if isinstance(atom, UWexpression):
                stack.append(atom)
    return sorted(unitless), sorted(dimensional)


def _reduces_to_a_dimension(e, coordinates_are_lengths=False):
    """True when the leaves of ``e``, reduced together, carry a physical
    dimension (``eta1/eta0`` does not; ``eta1`` does).

    Coordinates are left out by default (the mixed-units check of a product).
    With ``coordinates_are_lengths`` they keep their length, as a function's
    argument needs: ``x/L`` is dimensionless, ``x`` is not."""
    from sympy.vector import BaseScalar
    from underworld3.units import get_units

    if not coordinates_are_lengths and hasattr(e, "atoms"):
        e = e.subs({c: 1 for c in e.atoms(BaseScalar)})
    from underworld3.function.unit_conversion import MismatchedSumError

    try:
        return _has_dimension(get_units(e))
    except MismatchedSumError:
        raise                   # a sum of mismatched dimensions is refused, not unread
    except Exception:
        # Sanctioned fallback: units inference that cannot reduce an expression
        # does not make a refusal; it must not fire on what it cannot read.
        return False


# Applied functions that pass units through, or take a dimensional argument by
# design; every other applied function needs a dimensionless argument.
_UNIT_PASSING_FUNCTIONS = ("Abs", "Min", "Max", "Piecewise", "sign", "Heaviside",
                           "floor", "ceiling", "re", "im", "conjugate", "DiracDelta")

# Functions of a ratio: their arguments must share a dimension, not each be
# dimensionless. atan2(y, x) is the angle of y/x, as the library's own polar,
# cylindrical, spherical and geographic angles are built.
_RATIO_FUNCTIONS = ("atan2",)

# Verdicts of _reduces_to_a_dimension for function arguments, keyed by the
# argument and the current value and units of every named expression reachable
# from it, so a reassigned .sym is a new key. Bounded: least recently used out.
_argument_dimension_cache = collections.OrderedDict()
_ARGUMENT_DIMENSION_CACHE_SIZE = 512


def _named_expression_state(e):
    """The current value and units of every named expression reachable from
    ``e``, in a fixed order: what the units of ``e`` depend on besides ``e``."""
    import sympy
    from .expressions import UWexpression

    state, seen, stack = [], set(), [e]
    while stack:
        x = stack.pop()
        if isinstance(x, UWexpression):
            if id(x) in seen:
                continue
            seen.add(id(x))
            value = x.sym
            try:
                hash(value)
            except TypeError:
                value = str(value)          # a mutable Matrix: compared by its text
            # its units follow from its value (a transparent container), so the
            # value alone is the key; formatting units per call was the cost
            state.append((id(x), value))
            stack.append(x.sym)
            continue
        if isinstance(x, sympy.MatrixBase):
            stack.extend(list(x))
            continue
        if hasattr(x, "atoms"):
            stack.extend(a for a in x.atoms(sympy.Symbol) if isinstance(a, UWexpression))
    return tuple(state)


def _argument_has_a_dimension(arg):
    """``_reduces_to_a_dimension(arg, coordinates_are_lengths=True)``, cached on
    the argument and the current state of the named expressions in it."""
    try:
        key = (arg, _named_expression_state(arg))
        hash(key)
    except TypeError:
        return _reduces_to_a_dimension(arg, coordinates_are_lengths=True)
    cache = _argument_dimension_cache
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    verdict = _reduces_to_a_dimension(arg, coordinates_are_lengths=True)
    cache[key] = verdict
    if len(cache) > _ARGUMENT_DIMENSION_CACHE_SIZE:
        cache.popitem(last=False)
    return verdict


_expression_verdict_cache = collections.OrderedDict()


def _dimensional_function_argument(expr):
    """``_find_dimensional_function_argument``, cached on the expression and
    the current value and units of every named expression in it: a repeat with
    nothing reassigned (every solve of a time loop) is one walk and a lookup."""
    symbolic = _as_symbolic(expr)
    try:
        key = (symbolic, _named_expression_state(symbolic))
        hash(key)
    except TypeError:
        return _find_dimensional_function_argument(symbolic)
    cache = _expression_verdict_cache
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    verdict = _find_dimensional_function_argument(symbolic)
    cache[key] = verdict
    if len(cache) > _ARGUMENT_DIMENSION_CACHE_SIZE:
        cache.popitem(last=False)
    return verdict


def _find_dimensional_function_argument(expr):
    """The first applied function whose argument, or power whose exponent,
    carries a dimension once its leaves are reduced together (coordinates as
    lengths); ``(name, argument)`` or None. For a power the second item is the
    whole power, whose exponent is the argument.

    By rule, not by list: every applied sympy function (exp, log, the
    trigonometric, hyperbolic and inverse functions, erf, erfc, …) needs a
    dimensionless argument, except the few in ``_UNIT_PASSING_FUNCTIONS`` and a
    mesh or swarm variable's own function. A function of a ratio
    (``_RATIO_FUNCTIONS``) needs its arguments to share a dimension.
    ``exp(eta1)`` and ``sin(x)`` have no meaning; ``exp(eta1/eta0)``,
    ``exp(-E/(R*T0))``, ``sin(pi*x/W)`` and ``atan2(y, x)`` do. Named
    expressions are walked into, each once, on every call: their values can be
    reassigned. The units reduction of each argument is cached on the current
    values (``_argument_has_a_dimension``), and so is the whole verdict
    (``_dimensional_function_argument``).
    """
    import sympy
    from .expressions import UWexpression

    def needs_dimensionless(f):
        cls = type(f)
        return (isinstance(f, sympy.Function) and not hasattr(cls, "meshvar")
                and cls.__name__ not in _UNIT_PASSING_FUNCTIONS
                and not isinstance(f, sympy.Derivative))

    from underworld3.function.unit_conversion import MismatchedSumError
    from underworld3.units import get_units

    # A sum of terms of different dimensions anywhere in the expression, outside
    # a function too (a viscosity eta0 + T): refused where the expression is set
    # or solved, as at evaluate.
    top = _as_symbolic(expr)
    for element in (list(top) if isinstance(top, sympy.MatrixBase) else [top]):
        try:
            get_units(element)
        except MismatchedSumError as mismatch:
            return ("a sum", str(mismatch))

    seen = set()
    stack = [top]
    while stack:
        e = stack.pop()
        if isinstance(e, UWexpression):
            if id(e) in seen:
                continue
            seen.add(id(e))
            stack.append(e.sym)
            continue
        if isinstance(e, sympy.MatrixBase):
            stack.extend(list(e))
            continue
        if not isinstance(e, sympy.Basic):
            continue
        if type(e).__name__ in _RATIO_FUNCTIONS and len(e.args) == 2:
            if _argument_has_a_dimension(e.args[0] / e.args[1]):
                return (type(e).__name__, e.args[0] / e.args[1])
        elif needs_dimensionless(e):
            for arg in e.args:
                if _argument_has_a_dimension(arg):
                    return (type(e).__name__, arg)
        elif isinstance(e, sympy.Pow) and _argument_has_a_dimension(e.exp):
            return ("a power with exponent", e)     # the whole power: its base names the fix
        if hasattr(type(e), "meshvar"):
            continue            # a field's own function: its arguments are coordinates
        stack.extend(e.args)
        stack.extend(a for a in e.atoms(sympy.Symbol) if isinstance(a, UWexpression))
    return None


def _free_coordinates(e):
    """The coordinates in ``e`` outside any mesh or swarm variable's own
    function (whose arguments are coordinates whatever the field holds)."""
    import sympy
    from sympy.vector import BaseScalar

    found, stack = set(), [e]
    while stack:
        x = stack.pop()
        if isinstance(x, BaseScalar):
            found.add(str(x))
            continue
        if not isinstance(x, sympy.Basic) or hasattr(type(x), "meshvar"):
            continue
        if isinstance(x, sympy.Derivative) and hasattr(type(x.expr), "meshvar"):
            continue
        stack.extend(x.args)
    return sorted(found)


def _refuse_dimensional_function_argument(expr, where="evaluate"):
    """Raise when ``expr`` applies a function to a dimensional argument (see
    ``_dimensional_function_argument``), in a model with reference quantities,
    outside library work."""
    if _internal_resampling_depth or not uw.get_default_model().has_units():
        return
    bad = _dimensional_function_argument(expr)
    if bad is None:
        return
    name, argument = bad
    if name == "a sum":
        raise ValueError(f"{where}: {argument}")
    power = name == "a power with exponent"
    base = None
    if power:
        base, argument = argument.base, argument.exp
    coords = _free_coordinates(argument)
    if coords:
        # A coordinate carries length in a units model (ruling, 2026-11-19):
        # show the fix, divided by a length.
        shown = (f"{base}**(... {coords[0]}/W ...)" if power
                 else f"{name}(... {coords[0]}/W ...)")
        fix = (f"The coordinate {', '.join(coords)} is a length here. Divide it by "
               f"one: write {shown} with W a length, e.g. "
               "W = uw.expression(\"W\", uw.quantity(1000, \"km\"), \"width\").")
    else:
        fix = ("Divide by a reference of the same dimension (T/T0, eta1/eta0, "
               "E/(R*T0)).")
    what = "a power whose exponent is" if power else f"{name} of"
    raise ValueError(
        f"{where}: {what} {str(argument)[:120]}, which carries units once its "
        "leaves are reduced together, in a model with reference quantities. A "
        "function like exp, log or sin, or the exponent of a power, needs a "
        f"dimensionless argument. {fix}")

def _mixed_product(expr):
    """The first product (or sum) in ``expr`` that puts a field without units
    beside factors whose COMBINED dimension is not dimensionless, or None.

    The dimensional factors of a product are reduced together, so a viscosity
    contrast ``T * eta1/eta0`` or an Arrhenius factor ``T * exp(-E/(R*T0))`` is
    a known pure number beside ``T``, and is not a mix; ``T * eta1`` is. In a sum,
    a term that depends only on unitless fields beside a dimensional term is a
    mix (``T + eta1``). Coordinates are left out of the reduction. Named
    expressions are walked into, each once.
    """
    import sympy
    from sympy.vector import BaseScalar
    from underworld3.units import get_units
    from .expressions import UWexpression

    unitless_cache = {}

    def has_unitless_field(e):
        key = id(e)
        if key not in unitless_cache:
            unitless_cache[key] = bool(_unit_leaves(e)[0])
        return unitless_cache[key]

    dimensional = _reduces_to_a_dimension

    seen = set()
    stack = [_as_symbolic(expr)]
    while stack:
        e = stack.pop()
        if isinstance(e, UWexpression):
            if id(e) in seen:
                continue
            seen.add(id(e))
            stack.append(e.sym)
            continue
        if isinstance(e, sympy.MatrixBase):
            stack.extend(list(e))
            continue
        if not isinstance(e, sympy.Basic):
            continue
        if isinstance(e, sympy.Mul):
            fields = [f for f in e.args if has_unitless_field(f)]
            others = [f for f in e.args if not has_unitless_field(f)]
            if fields and others and dimensional(sympy.Mul(*others)):
                return e
        elif isinstance(e, sympy.Add):
            field_terms = [t for t in e.args
                           if has_unitless_field(t) and not _unit_leaves(t)[1]]
            dim_terms = [t for t in e.args
                         if not has_unitless_field(t) and dimensional(t)]
            if field_terms and dim_terms:
                return e
        stack.extend(e.args)
        stack.extend(a for a in e.atoms(sympy.Symbol) if isinstance(a, UWexpression))
    return None



def _refuse_unset_dimensional_defaults(leaves):
    """Refuse a dimensional parameter left at its bare-number default, in a model
    with reference quantities (ruling, 2026-11-13). ``leaves`` are named
    expressions; the mark is set by the parameter descriptor and cleared when
    the parameter is assigned. Depends only on the expressions, so it gives the
    same answer on every rank."""
    import sympy
    from .expressions import UWexpression

    if not uw.get_default_model().has_units():
        return
    seen = set()
    stack = list(leaves)
    while stack:
        e = stack.pop()
        if isinstance(e, UWexpression):
            if id(e) in seen:
                continue
            seen.add(id(e))
            mark = getattr(e, "_unset_dimensional_default", None)
            if mark:
                name, units, value = mark
                raise ValueError(
                    f"'{name}' was left at its default, {value}, which has no units "
                    f"in a model with reference quantities. Set it with units, e.g. "
                    f"Parameters.{name} = uw.quantity({value}, \"{units}\") "
                    "(units ruling, 2026-11-13).")
            stack.append(e.sym)
            continue
        if isinstance(e, sympy.MatrixBase):
            stack.extend(list(e))
        elif isinstance(e, sympy.Basic):
            stack.extend(a for a in e.atoms(sympy.Symbol) if isinstance(a, UWexpression))

def _refuse_mixed_unit_leaves(expr):
    """Refuse an expression that puts a field without units beside dimensional
    factors, in a model with reference quantities (#771, #904).

    A field without units stores a non-dimensional number of unknown dimension.
    Alone, or times a combination of dimensional leaves that reduces to a pure
    number (``eta1/eta0``), it is returned as a pure number. Times a factor with
    a dimension the result is incoherent: the gateway would re-dimensionalise
    the product with that factor's scale only.
    """
    if _internal_resampling_depth or not uw.get_default_model().has_units():
        return
    _refuse_unset_dimensional_defaults([_as_symbolic(expr)])
    _refuse_dimensional_function_argument(expr)
    unitless, dimensional = _unit_leaves(expr)
    if not (unitless and dimensional):
        return
    offending = _mixed_product(expr)
    if offending is None:
        return
    raise ValueError(
        "evaluate: this expression puts fields without units "
        f"({', '.join(unitless)}) beside factors with units "
        f"({', '.join(dimensional)}), in a model with reference quantities, in "
        f"{str(offending)[:120]}. A field without units holds a non-dimensional "
        "number of unknown dimension, so the product has no coherent units. Give "
        "the field units (MeshVariable(..., units=...), or units='dimensionless' "
        "for a pure multiplier), or evaluate the pieces separately (#771, #904)."
    )


def _refuse_non_finite_points(expr, coords_nd):
    """Refuse query points with a NaN or infinite coordinate, on every rank.

    Such a point lies in no cell and cannot be located. A NaN passes the
    far-outside refusal (a comparison with NaN is false), so before this it
    reached the swarm migration of ``global_evaluate``, where the ranks parted:
    one raised from the point location while another waited in the migration's
    barrier. Each rank counts its own non-finite points and the count is
    reduced over the ranks before any other collective, so a rank whose own
    points are finite raises the same error. Only expressions that read mesh
    data are checked, as in :func:`_refuse_points_far_outside`: a pure sympy
    expression is evaluated pointwise and returns NaN for NaN. COLLECTIVE:
    every rank calls it, a rank with no points contributing none.
    """
    from mpi4py import MPI
    from .expressions import mesh_vars_in_expression, unwrap

    # Unwrapped, so a field inside a named expression is seen too.
    if mesh_vars_in_expression(sympy.sympify(unwrap(_as_symbolic(expr))))[0] is None:
        return
    n_bad, n_all = 0, 0
    if coords_nd is not None:
        try:
            pts = np.asarray(coords_nd, dtype=np.float64)
        except (TypeError, ValueError):
            # Unit-aware tuples are converted later, in global_evaluate_nd; this
            # rank contributes nothing here rather than raising alone before the
            # reduction.
            pts = None
        if pts is not None and pts.ndim >= 1 and pts.size:
            pts = pts.reshape(-1, pts.shape[-1])
            n_bad = int(np.count_nonzero(~np.isfinite(pts).all(axis=1)))
            n_all = int(pts.shape[0])
    if uw.mpi.size > 1:
        n_bad = uw.mpi.comm.allreduce(n_bad, op=MPI.SUM)
        n_all = uw.mpi.comm.allreduce(n_all, op=MPI.SUM)
    if n_bad == 0:
        return
    raise ValueError(
        f"global_evaluate: {n_bad} of {n_all} query points have non-finite "
        "coordinates (NaN or infinite), over all ranks. Such a point lies in no "
        "cell; remove it before evaluating."
    )


def _refuse_points_far_outside(expr, coords_nd, collective):
    """Refuse query points further outside the mesh than its largest cell (#786).

    A point further outside the node bounding box than the mesh's largest cell
    radius lies in no cell, so this needs no point location and runs before any
    evaluation: the refusal is the same whatever the expression (a derivative
    included, #999) and whatever the rank count. The distance separates a
    wholesale mistake (coordinates in metres on a model-unit mesh, say) from a
    point just past a curved boundary, which semi-Lagrangian and remesh callers
    ask about routinely and which is extrapolated as before. The scale is the
    mesh's own, so it means the same on any mesh. Only expressions that read
    mesh data are checked. COLLECTIVE when ``collective`` is True: every rank
    calls it, a rank with no points contributing none.
    """
    from mpi4py import MPI
    from .expressions import mesh_vars_in_expression

    if _internal_resampling_depth:
        return
    from .expressions import unwrap
    # Unwrapped, so a field inside a named expression is seen too.
    mesh = mesh_vars_in_expression(sympy.sympify(unwrap(_as_symbolic(expr))))[0]
    if mesh is None:
        return
    nodes = np.asarray(mesh._coords, dtype=np.float64).reshape(-1, mesh.cdim)
    lo = nodes.min(axis=0) if nodes.size else np.full(mesh.cdim, np.inf)
    hi = nodes.max(axis=0) if nodes.size else np.full(mesh.cdim, -np.inf)
    if collective and uw.mpi.size > 1:
        # Buffer form: elementwise. The pickled form compares whole arrays.
        lo = np.ascontiguousarray(lo, dtype=np.float64)
        hi = np.ascontiguousarray(hi, dtype=np.float64)
        lo_g, hi_g = np.empty_like(lo), np.empty_like(hi)
        uw.mpi.comm.Allreduce(lo, lo_g, op=MPI.MIN)
        uw.mpi.comm.Allreduce(hi, hi_g, op=MPI.MAX)
        lo, hi = lo_g, hi_g
    largest_cell = mesh.get_max_radius() if collective else float(
        np.max(np.asarray(mesh._cell_radii))
    )
    if coords_nd is None or np.size(coords_nd) == 0:
        pts = np.zeros((0, mesh.cdim))
    else:
        pts = np.asarray(coords_nd, dtype=np.float64)
        pts = pts.reshape(-1, pts.shape[-1])[:, : mesh.cdim]
    if pts.shape[0]:
        beyond = np.maximum(np.maximum(lo - pts, pts - hi), 0.0).max(axis=1)
        far = beyond > largest_cell
    else:
        far = np.zeros(0, dtype=bool)
    n_far, n_all = int(np.count_nonzero(far)), int(pts.shape[0])
    if collective and uw.mpi.size > 1:
        n_far = uw.mpi.comm.allreduce(n_far, op=MPI.SUM)
        n_all = uw.mpi.comm.allreduce(n_all, op=MPI.SUM)
    if n_far == 0:
        return
    raise ValueError(
        f"evaluate: {n_far} of {n_all} query points lie outside the mesh, further "
        f"than its largest cell ({largest_cell:.3g} model units). Mesh extent "
        f"{np.round(lo, 6).tolist()} to {np.round(hi, 6).tolist()}. Coordinates "
        "are model coordinates unless they carry units (pass mesh.X.coords, or a "
        "unit-aware array). Pass check_extrapolated=True to get the extrapolation "
        "mask instead of this error (#786)."
    )


def evaluate(
    expr,
    coords,
    coord_sys=None,
    other_arguments=None,
    simplify=False,
    verbose=False,
    evalf=False,
    mode="default",
    data_layout=None,
    check_extrapolated=False,
    smoothing=1e-6,
    # Expert overrides (override mode settings)
    rbf=None,
    force_l2=None,
    monotone=False,
):
    """Evaluate ``expr`` at ``coords`` with automatic unit handling.

    Wraps the compiled ``evaluate_nd`` machinery so unit conversion
    (dimensional coordinates in, unit-aware results out) happens
    automatically. With the default ``monotone=False`` the result is
    bit-identical to the historical ``evaluate``.

    .. note::
       The answer is rank-local (below), but the call is collective: every
       rank makes it, together, when the expression reads mesh data in the
       default mode or with ``evalf=True`` (the points are located in the
       mesh either way), and in every mode (``rbf=True`` and ``evalf=True``
       included) when it reads a swarm variable. A swarm variable's proxy is
       refreshed here, agreed over the ranks, and a migration that was
       pending runs first (see ``docs/developer/subsystems/data-access.md``).
       A proxy that can never be refreshed and is behind its particles (its
       swarm, or its swarm variable, garbage collected) is refused here, on
       every rank together (#1398).

    .. warning::
       **This is RANK-LOCAL.** It answers from this rank's portion of the
       mesh. In serial that is the whole mesh. In parallel, a point owned by
       another rank cannot be located here, so it is EXTRAPOLATED and the
       value returned is wrong — and two ranks asked the same question return
       different answers. Measured on a P2 field exact in P2 (#606): querying
       every rank's own DOF coordinates allgathered gave a maximum error of
       1.48 at ``np=2`` and 2.59 at ``np=4``, on a field whose whole range is
       3, with two thirds of the points wrong at ``np=4`` — while the same
       query restricted to each rank's own coordinates was exact to 1e-16.

       Use :func:`global_evaluate` for points that may be owned elsewhere. A
       parallel call that extrapolates any point now emits a
       ``RuntimeWarning`` naming the count.

       On a rank that holds no cells there is nothing to extrapolate from:
       its points are returned as NaN, not as a value (and still warned).

    Parameters
    ----------
    expr : sympy expression or UWexpression
        Expression to evaluate. All MeshVariable symbols in the
        expression must belong to the same mesh (``ValueError``
        otherwise — use ``var.copy_into()`` to transfer data between
        meshes first).
    coords : numpy.ndarray or UnitAwareArray
        Coordinates at which to evaluate, shape ``(n_points, dim)``.
        A plain array is taken to be in model (non-dimensional) units;
        a ``UnitAwareArray`` / ``UWQuantity`` array (e.g. from
        ``mesh.X.coords``) is non-dimensionalised automatically.
        Python lists/tuples of individual quantity objects
        (``[(x_qty, y_qty)]``) are NOT supported and raise
        ``TypeError`` — convert physical locations with
        :func:`underworld3.scaling.non_dimensionalise` and pass a
        numpy array (units-family ruling, 2026-07).
    coord_sys : mesh.N vector coordinate system, optional
        Coordinate system to evaluate in (default: the mesh's own).
    other_arguments : dict, optional
        Additional arguments passed through to the compiled evaluator.
    simplify : bool, optional
        Sympy-simplify the expression before evaluation
        (default: False).
    verbose : bool, optional
        Verbose output (default: False).
    evalf : bool, optional
        Force numerical evaluation via sympy ``evalf``
        (default: False).
    mode : {"default", "fast", "projection"}, optional
        Accuracy / speed tradeoff. ``"default"`` — L2 projection for
        derivative terms, direct evaluation otherwise (DMInterp + RBF).
        ``"fast"`` — Clement gradient (no solve), RBF everywhere.
        ``"projection"`` — always L2 projection (a solve).

        A derivative of a mesh variable (``T.sym.diff(x)``, a gradient or
        strain rate) is not the element gradient at the point. It is first
        recovered as a nodal field, by an L2 projection in ``"default"`` and
        ``"projection"`` modes (smoothed by ``smoothing``) or by a Clement
        average of the cell gradients around each node in ``"fast"`` mode, and
        that nodal field is interpolated to the points. Near a steep gradient
        or a boundary it can differ from the gradient of the element that
        holds the point.
    data_layout : callable, optional
        Data layout specification (default: None).
    check_extrapolated : bool, optional
        If True, also return a boolean mask flagging points whose
        value was extrapolated from outside the domain
        (default: False).
    smoothing : float, optional
        Smoothing parameter for the L2 projection (dimensionless);
        only used when a projection path is active. Default: 1e-6.
    rbf : bool, optional
        Expert override: force RBF interpolation everywhere.
        Takes precedence over ``mode``.
    force_l2 : bool, optional
        Expert override: force the L2 projection path.
        Takes precedence over ``mode``.
    monotone : bool or str, optional
        Opt-in bounded (monotone) interpolation, applied as a
        post-process to the computed result. ``False`` (default) → no
        limiting. ``True`` / ``"clamp"`` → clip each value, per component,
        into the ``[min, max]`` of the source field's DOFs in the closure of
        the cell it was interpolated in (P2 edge DOFs included), on the rank
        that evaluated it. ``"pick"`` → keep in-bounds values and re-evaluate only the
        out-of-bounds subset via (bounded) RBF interpolation. Only
        single-MeshVariable expressions are supported; composites raise
        ``ValueError``. See :func:`_apply_monotone_limit`.

    Returns
    -------
    UWQuantity, UnitAwareArray, or numpy.ndarray
        Unit-aware whenever the expression carries units, regardless of
        whether non-dimensional scaling is active (gateway principle:
        the user always sees dimensional values when units are known):
        a ``UWQuantity`` for scalar results, a ``UnitAwareArray``
        otherwise, re-dimensionalised via the active scaling when one
        applies. A plain ndarray when the expression carries no units.
        With ``check_extrapolated=True``, a
        ``(values, extrapolated_mask)`` pair.

    Examples
    --------
    >>> result = uw.function.evaluate(T.sym, T.coords)  # dimensional coords
    >>> result = uw.function.evaluate(T.sym, mesh.X.coords[:, :2])
    >>> if hasattr(result, 'to'):
    ...     result_K = result.to('K')  # unit conversion
    """
    # Validate up front so an unknown option fails fast (no wasted eval).
    monotone_mode = _normalize_monotone(monotone)
    # The clamp is applied inside the evaluator, by the cell each value was
    # interpolated in; its eligibility is settled here, before evaluating.
    limit = (_containing_cell_clamp(expr)
             if monotone_mode == "clamp" and _clamp_by_containing_cell() else None)

    result = _evaluate_impl(
        expr,
        coords,
        coord_sys=coord_sys,
        other_arguments=other_arguments,
        simplify=simplify,
        verbose=verbose,
        evalf=evalf,
        mode=mode,
        data_layout=data_layout,
        check_extrapolated=check_extrapolated,
        smoothing=smoothing,
        rbf=rbf,
        force_l2=force_l2,
        limit=limit,
    )

    if monotone_mode is None or limit is not None:
        return result

    if check_extrapolated:
        value, extrapolated = result
        limited = _apply_monotone_limit(
            expr, coords, value, monotone_mode,
            coord_sys=coord_sys, other_arguments=other_arguments)
        return limited, extrapolated

    return _apply_monotone_limit(
        expr, coords, result, monotone_mode,
        coord_sys=coord_sys, other_arguments=other_arguments)


@uw.timing.routine_timer_decorator
def global_evaluate(
    expr,
    coords=None,
    coord_sys=None,
    other_arguments=None,
    simplify=False,
    verbose=False,
    evalf=False,
    mode="default",
    data_layout=None,
    check_extrapolated=False,
    smoothing=1e-6,
    # Expert overrides (override mode settings)
    rbf=None,
    force_l2=None,
    monotone=False,
    local_fallback=True,
):
    """Parallel-safe evaluate with automatic unit-aware results.

    Thin wrapper over :func:`_global_evaluate_impl`. See that function and
    :func:`evaluate` for the full parameter documentation. With the
    default ``monotone=False`` this is bit-identical to the historical
    ``global_evaluate``.

    A derivative of a mesh variable is evaluated as :func:`evaluate` does it:
    from a recovered nodal field (an L2 projection, or a Clement average of
    cell gradients in ``"fast"`` mode) interpolated to the points, not the
    element gradient at the point.

    Parameters
    ----------
    monotone : bool or str, optional
        Opt-in bounded (monotone) interpolation post-process. See
        :func:`evaluate` for semantics. Not supported together with
        ``check_extrapolated`` (raises ``NotImplementedError``).
    local_fallback : bool, optional
        Parallel-only best-claim resolution of out-of-domain points so the
        result matches serial ``evaluate``. Default True. See
        :func:`_global_evaluate_impl`.
    """
    # Validate up front so an unknown option or the unsupported
    # monotone + check_extrapolated combination fails fast (no wasted eval).
    monotone_mode = _normalize_monotone(monotone)
    if monotone_mode is not None and check_extrapolated:
        raise NotImplementedError(
            "monotone interpolation is not supported together with "
            "check_extrapolated in global_evaluate."
        )
    # Settled on every rank before the collective evaluation starts: a
    # refusal reached on one rank only, mid-evaluation, hung the others.
    limit = (_containing_cell_clamp(expr)
             if monotone_mode == "clamp" and _clamp_by_containing_cell() else None)

    result = _global_evaluate_impl(
        expr,
        coords=coords,
        coord_sys=coord_sys,
        other_arguments=other_arguments,
        simplify=simplify,
        verbose=verbose,
        evalf=evalf,
        mode=mode,
        data_layout=data_layout,
        check_extrapolated=check_extrapolated,
        smoothing=smoothing,
        rbf=rbf,
        force_l2=force_l2,
        local_fallback=local_fallback,
        limit=limit,
    )

    if monotone_mode is None or limit is not None:
        return result

    return _apply_monotone_limit(
        expr, coords, result, monotone_mode,
        coord_sys=coord_sys, other_arguments=other_arguments)
