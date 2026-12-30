"""
UWexpression - Lazy-evaluation expression wrapper for Underworld3

This module provides:
- UWexpression: A SymPy Symbol that wraps values for lazy evaluation
- Helper functions for unwrapping expressions for JIT compilation and display

Design Principles (Simplified Architecture 2025-11, updated 2025-12):
1. UWexpression is a SymPy Symbol that wraps something (lazy evaluation)
2. Units are DISCOVERED from the wrapped thing, not tracked separately
3. Arithmetic returns pure SymPy expressions - delegate to Symbol
4. Unit conversion (.to(), .to_base_units(), etc.) delegates to uw.* base functions
   - This follows the DRY principle: conversion logic in ONE place (units.py)
   - UWexpression.to() simply calls uw.convert_units(self, target)
"""

import weakref
import sympy
import numpy as np
from sympy import Symbol, simplify, Number
import underworld3 as uw
from underworld3.utilities._api_tools import uw_object
from underworld3.utilities.mathematical_mixin import MathematicalMixin
from underworld3.discretisation import MeshVariable
from .quantities import UWQuantity


# ============================================================================
# Helper Functions for Unit Operations
# ============================================================================

def simplify_units(units):
    """Simplify combined units to human-readable form.

    Converts complex unit expressions (e.g., megayear * centimeter / year)
    to compact, human-friendly forms (e.g., kilometer) using Pint's
    :meth:`to_compact` method.

    Parameters
    ----------
    units : pint.Unit or None
        The units to simplify.

    Returns
    -------
    pint.Unit or None
        Simplified units with appropriate prefixes, or None if input is None.
    """
    if units is None:
        return None
    try:
        # Create a quantity with value 1 and these units, then simplify
        qty = 1 * units
        simplified = qty.to_compact()
        return simplified.units
    except Exception:
        # If simplification fails, return original units
        return units


# ============================================================================
# Unified Expression Unwrapping System (2025-12)
# ============================================================================
#
# This unified system replaces the previous multiple paths for unwrapping:
# - _substitute_all_once / _unwrap_expressions (JIT compilation)
# - _expand_dimensional_once / _expand_dimensional (user display)
# - unwrap_for_evaluate (evaluation/lambdify)
#
# Key design:
# - Single tree-walking logic with mode parameter
# - Mode controls value extraction: 'nondimensional', 'dimensional', 'symbolic'
# - Uses free_symbols instead of atoms() for more reliable iteration
# ============================================================================


def _unwrap_atom(atom, mode='nondimensional'):
    """
    Extract the value from a single atom based on mode.

    Args:
        atom: UWexpression, UWQuantity, UWCoordinate, or other symbol
        mode: 'nondimensional' - use .data for ND values (JIT/evaluate)
              'dimensional' - use .value for display
              'symbolic' - use .sym for symbolic substitution
              'symbolic_keep_constants' - like 'symbolic', but stop at truly
                  constant UWexpressions (eta0, tau_y, ...), leaving them as the
                  *same* symbol object so the JIT constants[] mechanism still
                  routes them. Used to unwrap F0/F1 *before* the Jacobian
                  derivative so field/grad-v dependence of the viscosity is
                  differentiated (full Newton) while constants stay symbolic.

    Returns:
        The unwrapped value (float, sympy.Number, or sympy expression)
    """
    import underworld3
    from underworld3.coordinates import UWCoordinate

    # UWCoordinate: always unwrap to BaseScalar (placeholder for evaluation)
    if isinstance(atom, UWCoordinate):
        return atom.sym

    # UWexpression
    if isinstance(atom, UWexpression):
        if mode == 'dimensional':
            # User display: show dimensional value
            return atom.value if atom.value is not None else atom.sym
        elif mode == 'nondimensional':
            # Without reference quantities a quantity stands for its SI base value
            # (#1325); it was its magnitude in its own units
            from underworld3.units import _has_reference_scales, _si_base_magnitude
            held = atom.sym
            if (atom.has_units and isinstance(held, UWQuantity)
                    and not isinstance(held, UWexpression)
                    and getattr(held, "_pint_qty", None) is not None
                    and not _has_reference_scales(underworld3.get_default_model())):
                return sympy.sympify(_si_base_magnitude(held))
            # JIT/evaluate: non-dimensionalize if scaling active
            if atom.has_units and underworld3._is_scaling_active():
                try:
                    return float(atom.data)  # ND value
                except Exception:
                    pass
            # Recursively unwrap to get inner expression
            inner = atom.sym
            # If inner is a UWQuantity (not SymPy-compatible), resolve it
            # to a plain value so subs() doesn't fail with SympifyError.
            if isinstance(inner, UWQuantity) and not isinstance(inner, UWexpression):
                return _unwrap_atom(inner, mode)
            return inner
        elif mode == 'symbolic_keep_constants':
            # Expand non-constant UWexpressions one level (reveals the field /
            # grad-v dependence of the viscosity); leave truly-constant atoms
            # untouched as the SAME object so they survive to constants[].
            # The predicate is shared with _extract_constants() so the set of
            # atoms kept symbolic here is exactly the set routed to constants[]
            # by getext() — they cannot drift apart.
            from underworld3.utilities._jitextension import _is_truly_constant
            if _is_truly_constant(atom, UWexpression):
                return atom
            return atom.sym
        else:  # symbolic
            return atom.sym

    # UWQuantity (not wrapped in UWexpression)
    if isinstance(atom, UWQuantity):
        if mode in ('nondimensional', 'symbolic_keep_constants'):
            # A bare UWQuantity is never a constants[] entry (those are
            # UWexpression atoms), so for keep-constants we resolve it to a
            # value just like nondimensional rather than leaving it unresolved.
            import underworld3
            from underworld3.units import _has_reference_scales, _si_base_magnitude
            if (atom.has_units and getattr(atom, "_pint_qty", None) is not None
                    and not _has_reference_scales(underworld3.get_default_model())):
                return sympy.sympify(_si_base_magnitude(atom))    # SI (#1325)
            if underworld3._is_scaling_active() and atom.has_units:
                try:
                    return float(atom.data)
                except Exception:
                    pass
            return atom.value if hasattr(atom, 'value') else atom
        elif mode == 'dimensional':
            return atom.value if hasattr(atom, 'value') else atom
        else:
            return atom

    # Not a UW type - return unchanged
    return atom


def _unwrap_expression_once(expr, mode='nondimensional'):
    """
    Single substitution pass over all UW atoms in an expression.

    Uses free_symbols for reliable iteration (avoids issues with atoms()).

    Args:
        expr: SymPy expression possibly containing UW atoms
        mode: See _unwrap_atom

    Returns:
        Expression with UW atoms substituted
    """
    from underworld3.coordinates import UWCoordinate
    from underworld3.utilities import _jit_graph

    # Handle non-expression types directly
    if isinstance(expr, UWQuantity) and not isinstance(expr, UWexpression):
        return _unwrap_atom(expr, mode)

    expr = _jit_graph.expand_nodes(expr)

    if isinstance(expr, UWCoordinate):
        return _unwrap_atom(expr, mode)

    if isinstance(expr, UWexpression):
        # Unwrap the UWexpression itself first
        inner = _unwrap_atom(expr, mode)
        if inner is not expr:
            return inner

    if not hasattr(expr, 'free_symbols'):
        return expr

    # Build substitution dict for all UW atoms
    substitutions = {}
    for sym in expr.free_symbols:
        if isinstance(sym, (UWexpression, UWQuantity, UWCoordinate)):
            replacement = _unwrap_atom(sym, mode)
            if replacement is not sym:
                substitutions[sym] = replacement

    if substitutions:
        return expr.subs(substitutions)
    return expr


def _unwrap_expression_complete(expr, mode):
    r"""Complete expansion of every UW atom in ``expr`` (the ``depth=None`` case).

    Each UW atom is expanded ONCE, memoised by identity, with the same rule as
    :func:`_unwrap_atom`, including the same truly-constant predicate for
    ``'symbolic_keep_constants'``, also memoised. Each expression is then rebuilt in
    ONE ``xreplace`` pass. The result is the fixed point that repeated
    :func:`_unwrap_expression_once` passes reach, structurally identical, with two
    exceptions where the passes were wrong. An unevaluated ``Derivative`` of a UW
    atom whose content depends on the differentiation variable: ``subs`` returned
    ``Subs(Derivative(a*T, x), a, x**2)``, i.e. :math:`x^2\,\partial T/\partial x`,
    where this returns ``Derivative(x**2*T, x)``, the derivative of the content, as
    ``uw.function.derivative`` does. And a cyclic expression: the passes stopped
    after 100 with a meaningless result, where this raises ``ValueError``.

    Why not repeated ``subs`` passes (#823): each pass traverses and re-canonicalises
    the whole growing tree, and in keep-constants mode every atom on every pass ran
    ``_is_truly_constant``, itself a full unwrap. On the Spiegelman notch viscosity, a
    130-node graph with 18 named sub-expressions that expands to a 9,913-node tree,
    that took 563 s; this takes 0.11 s. Repeated sub-expressions in the result are the
    same Python object, which identity-memoised walks downstream exploit.
    """
    from underworld3.coordinates import UWCoordinate
    from underworld3.utilities import _jit_graph

    # a block lowered onto the JIT's graph holds node applications: each is one more
    # atom, whose expansion is its body (#823)
    expr = _jit_graph.expand_nodes(expr)

    uw_types = (UWexpression, UWQuantity, UWCoordinate)
    expanded = {}       # id(atom) -> (atom, expansion); the atom is held so its id stays valid
    constant = {}       # id(atom) -> (atom, bool)
    in_progress = set()

    def is_truly_constant(atom):
        hit = constant.get(id(atom))
        if hit is None:
            from underworld3.utilities._jitextension import _is_truly_constant
            hit = constant[id(atom)] = (atom, _is_truly_constant(atom, UWexpression))
        return hit[1]

    def expand_atom(atom):
        hit = expanded.get(id(atom))
        if hit is not None:
            return hit[1]
        if id(atom) in in_progress:
            raise ValueError(f"cyclic expression: {atom} contains itself")
        in_progress.add(id(atom))
        try:
            if (mode == 'symbolic_keep_constants' and isinstance(atom, UWexpression)
                    and not isinstance(atom, UWCoordinate)):
                # _unwrap_atom's keep-constants rule, with the predicate memoised
                result = atom if is_truly_constant(atom) else expand(atom.sym)
            else:
                one_level = _unwrap_atom(atom, mode)
                result = atom if one_level is atom else expand(one_level)
        finally:
            in_progress.discard(id(atom))
        expanded[id(atom)] = (atom, result)
        return result

    def expand(e):
        if isinstance(e, UWQuantity) and not isinstance(e, UWexpression):
            return _unwrap_atom(e, mode)
        if isinstance(e, uw_types):
            return expand_atom(e)
        if not hasattr(e, 'free_symbols'):
            return e
        mapping = {}
        for sym in e.free_symbols:
            if isinstance(sym, uw_types):
                replacement = expand_atom(sym)
                if replacement is not sym:
                    # as subs() did: a value that cannot be sympified (a units
                    # quantity in 'symbolic' mode) raises SympifyError here; a sympy
                    # object comes back as the same object, so sharing is kept
                    mapping[sym] = sympy.sympify(replacement)
        return e.xreplace(mapping) if mapping else e

    return expand(expr)


def unwrap_expression(expr, mode='nondimensional', depth=None):
    """
    Unified unwrapping of UW expressions.

    This is the single entry point for all expression unwrapping needs.

    Args:
        expr: Expression to unwrap (UWexpression, SymPy expr, or value)
        mode: 'nondimensional' - for JIT compilation and evaluation (uses .data)
              'dimensional' - for user display (uses .value)
              'symbolic' - just expand .sym structure
              'symbolic_keep_constants' - expand .sym structure but stop at
                  truly-constant UWexpressions (keep them as symbols for
                  constants[]). Use before Jacobian differentiation.
        depth: Maximum expansion depth (None = complete expansion)

    Returns:
        Pure SymPy expression with all UW atoms expanded
    """
    # Extract sym if needed
    if hasattr(expr, 'sym') and isinstance(expr, UWexpression):
        working = expr
    elif isinstance(expr, sympy.Basic):
        working = expr
    elif isinstance(expr, UWQuantity):
        return _unwrap_atom(expr, mode)
    else:
        return sympy.sympify(expr)

    if depth is None:
        return _unwrap_expression_complete(working, mode)
    else:
        result = working
        for _ in range(depth):
            result_next = _unwrap_expression_once(result, mode)
            if result is result_next:
                break
            result = result_next
        return result


# ============================================================================
# Legacy API - Preserved for backward compatibility
# ============================================================================

def is_constant_expr(fn):
    """Check if expression has no mesh variable dependencies.

    An expression is "constant" in the Underworld sense if it doesn't
    depend on mesh coordinates, mesh variables, or applied functions.

    Parameters
    ----------
    fn : sympy.Expr or UWexpression
        Expression to check.

    Returns
    -------
    bool
        True if the expression has no spatial dependencies.
    """
    deps = extract_expressions_and_functions(fn)
    return not bool(deps)


def extract_expressions(fn):
    """Extract all UWexpression atoms from a SymPy expression.

    Parameters
    ----------
    fn : sympy.Expr or UWexpression
        Expression to search.

    Returns
    -------
    set
        Set of :class:`UWexpression` objects found in the expression tree.
    """
    import underworld3

    if isinstance(fn, underworld3.function.expression):
        fn = fn.sym

    if not hasattr(fn, 'atoms'):
        return set()

    atoms = fn.atoms(sympy.Symbol)

    # exhaustion criterion
    # TODO(BUG): this also stops when every atom is a named expression, so
    # extract_expressions(a * b) is empty for UWexpressions a and b; and a bare
    # expression is searched from its .sym, so it never reports itself. The
    # adjoint peels read the tree directly for that reason (see adjoint._peel_except).
    if atoms == fn.atoms():
        return set()

    for atom in atoms:
        if isinstance(atom, underworld3.function.expression):
            sub_atomic = extract_expressions(atom)
            atoms = atoms.union(sub_atomic)

    return atoms


def extract_meshes(fn):
    """Extract all meshes referenced by MeshVariable symbols in an expression.

    Searches for UnderworldFunction (applied function) atoms and collects the
    meshes their variables belong to. Coordinates are not counted: a coordinate
    is a position, not mesh-owned data, and coordinates of different meshes
    compare equal by hash and structure, so they cannot say which mesh an
    expression belongs to.

    Parameters
    ----------
    fn : sympy.Expr, sympy.Matrix, or UWexpression
        Expression to search.

    Returns
    -------
    set
        Set of Mesh objects referenced by the expression.
    """
    import underworld3

    if isinstance(fn, underworld3.function.expression):
        fn = fn.sym

    if not hasattr(fn, 'atoms'):
        return set()

    meshes = set()

    # Check applied functions (e.g., {Tf}(N.x, N.y)) — the function CLASS
    # carries a weakref to the MeshVariable via 'meshvar'
    for atom in fn.atoms(sympy.Function):
        func_class = type(atom)
        if hasattr(func_class, 'meshvar'):
            ref = func_class.meshvar
            var = ref() if callable(ref) else ref  # dereference weakref
            if var is not None and hasattr(var, 'mesh') and var.mesh is not None:
                meshes.add(var.mesh)

    # Coordinates do not identify a mesh. A coordinate is a position, not data a
    # mesh owns: another mesh's x evaluated here is the same place. And two
    # meshes' coordinates are hash-equal and structurally equal (raw scalars by
    # #501, UWCoordinates by their hash), so a cached expression (an unwrap of
    # one built on an earlier mesh, for example) can carry the earlier mesh's
    # coordinates into this one's solver. The foreign- and mixed-mesh refusals
    # are for variables, which carry their mesh in their function class (#1209).

    return meshes


def extract_expressions_and_functions(fn):
    """Extract all UWexpression, Function, and coordinate atoms.

    Recursively searches an expression tree for Underworld-specific
    atoms including expressions, applied functions, and coordinate
    base scalars.

    Parameters
    ----------
    fn : sympy.Expr or UWexpression
        Expression to search.

    Returns
    -------
    set
        Set of UWexpression, Function, and BaseScalar objects.
    """
    import underworld3

    if isinstance(fn, underworld3.function.expression):
        fn = fn.sym

    # Handle UWQuantity objects - they don't have atoms() method
    if isinstance(fn, underworld3.function.UWQuantity):
        return set()

    if not hasattr(fn, 'atoms'):
        return set()

    atoms = fn.atoms(sympy.Symbol, sympy.Function, sympy.vector.scalar.BaseScalar)

    # exhaustion criterion
    if atoms == fn.atoms():
        return atoms

    for atom in atoms:
        if isinstance(atom, underworld3.function.expression):
            sub_atomic = extract_expressions_and_functions(atom)
            atoms = atoms.union(sub_atomic)

    return atoms


def _unwrap_expressions(fn, keep_constants=True, return_self=True):
    """
    Main unwrapping logic for JIT compilation.

    DEPRECATED: Use unwrap_expression(fn, mode='nondimensional') instead.
    This function is preserved for backward compatibility.
    """
    # Use unified implementation
    return unwrap_expression(fn, mode='nondimensional')


def _unwrap_for_compilation(fn, keep_constants=True, return_self=True):
    """
    INTERNAL ONLY: Unwrap UW expressions to pure SymPy for JIT compilation.

    DEPRECATED: Use unwrap_expression(fn, mode='nondimensional') instead.
    """
    # Handle UWDerivativeExpression specially
    if isinstance(fn, UWDerivativeExpression):
        result = fn.doit()
    elif isinstance(fn, sympy.Matrix):
        f = lambda x: unwrap_expression(x, mode='nondimensional')
        result = fn.applyfunc(f)
    else:
        result = unwrap_expression(fn, mode='nondimensional')

    return result


# Alias for internal use
substitute = _unwrap_for_compilation


def expand(expr, depth=None, simplify_result=False):
    """
    Expand UW expression to reveal SymPy structure for inspection.

    This function recursively expands nested UW expressions to reveal their
    underlying SymPy representation. It's designed for user inspection and
    debugging - use dimensional values (not scaled).

    Args:
        expr: UW expression to expand
        depth (int, optional): Maximum expansion depth. None = full expansion
        simplify_result (bool): If True, apply SymPy simplification

    Returns:
        Pure SymPy expression with all UW wrappers removed (dimensional values)
    """
    expanded = unwrap_expression(expr, mode='dimensional', depth=depth)

    if simplify_result:
        expanded = sympy.simplify(expanded)

    return expanded


def unwrap(fn, depth=None, keep_constants=True, return_self=True):
    """
    Expand UW expression to reveal SymPy structure.

    Args:
        fn: Expression to unwrap
        depth: Maximum expansion depth (None = complete)
        keep_constants: If False, use nondimensional mode (for JIT)
        return_self: If False, use nondimensional mode (for JIT)

    Returns:
        Unwrapped SymPy expression
    """
    if not keep_constants or not return_self:
        # JIT compilation path - use nondimensional mode
        return unwrap_expression(fn, mode='nondimensional', depth=depth)

    # Display path - use dimensional mode
    return unwrap_expression(fn, mode='dimensional', depth=depth)


def unwrap_for_evaluate(expr, scaling_active=None):
    """
    Unwrap expression for evaluate/lambdify path with proper unit handling.

    Type-based dispatch (2025-12 UWCoordinate design):
    - UWCoordinate: unwrap to BaseScalar (placeholder, NO scaling)
    - UWexpression with units: nondimensionalize via .data
    - UWexpression without units: recursively unwrap .sym
    - UWQuantity: nondimensionalize via .data
    - BaseScalar/MeshVariable.sym: pass through unchanged

    Returns:
        tuple: (unwrapped_expr, result_dimensionality)
    """
    import underworld3 as uw
    from underworld3.units import get_units, get_dimensionality
    from underworld3.coordinates import UWCoordinate

    # Step 1: Get expression dimensionality
    # IMPORTANT: For UWexpression, try the wrapper FIRST because it stores units
    # via ._value_with_units. The raw .sym expression has no unit metadata.
    if isinstance(expr, UWexpression):
        # Try wrapper first (has unit info from arithmetic)
        result_units = get_units(expr)
        # If wrapper has no units, try the .sym expression (may contain unit-aware variables)
        if result_units is None and isinstance(expr.sym, sympy.Expr) and not isinstance(expr.sym, sympy.Number):
            result_units = get_units(expr.sym)
    else:
        result_units = get_units(expr)

    if result_units is not None:
        try:
            if hasattr(result_units, 'dimensionality'):
                result_dimensionality = result_units.dimensionality
            else:
                result_dimensionality = get_dimensionality(result_units)
        except Exception:
            result_dimensionality = None
    else:
        result_dimensionality = None

    # Determine if we should non-dimensionalize
    if scaling_active is None:
        scaling_active = uw.is_nondimensional_scaling_active()

    model = uw.get_default_model()
    should_scale = scaling_active and model.has_units()
    # Without reference quantities a quantity stands for its SI base value, not
    # its magnitude in its own units (#1325)
    from underworld3.units import _has_reference_scales, _si_base_magnitude
    no_references = not _has_reference_scales(model)

    def unscaled(quantity_or_expression):
        held = quantity_or_expression
        while isinstance(held, UWexpression):     # through every named wrapper
            held = held.sym
        if no_references and getattr(held, "_pint_qty", None) is not None:
            return _si_base_magnitude(held)
        return quantity_or_expression.value

    # Step 2: Handle UWCoordinate directly (placeholder - no scaling)
    if isinstance(expr, UWCoordinate):
        # Coordinates are placeholders that take input values at evaluation
        # Unwrap to BaseScalar for JIT compatibility, don't scale
        return expr.sym, result_dimensionality

    # Step 3: Extract and process expression
    if isinstance(expr, UWexpression):
        if ((isinstance(expr.sym, sympy.Expr) and not isinstance(expr.sym, sympy.Number))
                or isinstance(expr.sym, sympy.MatrixBase)):
            # Wraps a symbolic expression (or a matrix of them)
            sym_expr = expr.sym
        elif expr.has_units:
            # Wraps a quantity with units
            if should_scale:
                return sympy.sympify(float(expr.data)), result_dimensionality
            else:
                return sympy.sympify(float(unscaled(expr))), result_dimensionality
        else:
            return sympy.sympify(expr.value), result_dimensionality

    elif isinstance(expr, UWQuantity):
        if should_scale:
            return sympy.sympify(expr.data), result_dimensionality
        return sympy.sympify(unscaled(expr)), result_dimensionality

    elif hasattr(expr, 'sym'):
        sym_expr = expr.sym
    else:
        sym_expr = expr

    # a block lowered onto the JIT's graph: nodes expand to their bodies (#823)
    from underworld3.utilities import _jit_graph
    sym_expr = _jit_graph.expand_nodes(sym_expr)

    # Step 4: Process composite expressions - TYPE-BASED DISPATCH. A matrix's
    # entries are substituted as a scalar's are: a named constant in a matrix
    # was left as its symbol, and lambdify printed its name (#1413).
    if isinstance(sym_expr, (sympy.Expr, sympy.MatrixBase)):
        substitutions = {}
        for sym in sym_expr.free_symbols:
            # UWCoordinate: unwrap to BaseScalar, NO scaling
            if isinstance(sym, UWCoordinate):
                substitutions[sym] = sym.sym  # The BaseScalar

            # UWexpression: nondimensionalize based on whether it has units
            elif isinstance(sym, UWexpression):
                if sym.has_units:
                    held = sym.sym
                    while isinstance(held, UWexpression):
                        held = held.sym
                    if should_scale:
                        substitutions[sym] = float(sym.data)
                    elif isinstance(held, sympy.Basic) and not isinstance(held, sympy.Number):
                        # a named product (#1447) holds its operands symbolically;
                        # its .value is the fold's magnitude in the fold's own
                        # unit (600 for 600 mm/s), not the SI number unwrap
                        # gives, so it is unwrapped as unwrap does
                        substitutions[sym], _ = unwrap_for_evaluate(
                            held, scaling_active=should_scale)
                    else:
                        substitutions[sym] = float(unscaled(sym))
                else:
                    # RECURSIVE UNWRAP: When a UWexpression has no units but wraps
                    # a composite expression, recursively unwrap to nondimensionalize
                    # any UWexpressions inside it.
                    inner_unwrapped, _ = unwrap_for_evaluate(sym.sym, scaling_active=should_scale)
                    substitutions[sym] = inner_unwrapped

            # UWQuantity (not wrapped in UWexpression): nondimensionalize
            elif isinstance(sym, UWQuantity):
                if should_scale:
                    substitutions[sym] = float(sym.data)
                else:
                    substitutions[sym] = float(unscaled(sym))

            # BaseScalar, MeshVariable.sym, etc.: pass through unchanged

        if substitutions:
            sym_expr = sym_expr.subs(substitutions)

    return sym_expr, result_dimensionality


def substitute_expr(fn, sub_expr, keep_constants=True, return_self=True):
    """Substitute a specific expression throughout."""
    expr = fn
    expr_s = _substitute_one_expr(expr, sub_expr, keep_constants)

    while expr is not expr_s:
        expr = expr_s
        expr_s = _substitute_one_expr(expr, sub_expr, keep_constants)
    return expr


# ============================================================================
# UWexpression Class - Simplified (no UWQuantity inheritance)
# ============================================================================

def live_expressions():
    """The persistent expression containers, in a stable order.

    Reads ``UWexpression._expr_names``, which is the registry that already
    defines what a UW expression IS: a container with identity by name, looked
    up rather than rebuilt, so the same ``uw.expression(r"\\eta", ...)`` reaches
    the same object and a formula written against it keeps seeing later edits to
    its contents. That is exactly the set whose CONTENTS a snapshot has to
    capture — the parameters of the run.

    ``_ephemeral_expr_names`` is deliberately NOT included. Those are the
    ``_unique_name_generation=True`` expressions made for derivative lowering
    and template substitution: their contents are derived, they are held weakly,
    and they are rebuilt from the persistent ones. Restoring them would write
    over a value the machinery is about to recompute.

    A list, not the live dict: capture must not iterate a mapping that other
    construction can mutate underneath it. Sorted by name so two captures of the
    same state read the same way.
    """
    return [UWexpression._expr_names[k] for k in sorted(UWexpression._expr_names)]


def _a_temperature_sum(a, b):
    """Whether two held quantities are both temperatures (points or differences).
    Their sum stays lazy, as a difference does, so a later reassignment of a
    named one is seen, and is labelled from the sum (_temperature_sum_units: a
    point and a difference make a temperature)."""
    qa, qb = getattr(a, "_pint_qty", None), getattr(b, "_pint_qty", None)
    if qa is None or qb is None:
        return False
    kelvin = qa._REGISTRY.kelvin.dimensionality
    return qa.dimensionality == kelvin and qb.dimensionality == kelvin


def _a_lazy_sum(a, b):
    """Whether the sum of two held quantities stays symbolic (#1334): both have
    units of one dimension, and it is not a temperature. A temperature sum stays
    a plain sum after the quantity sum has refused what the offset rules refuse
    (a point plus a point; _a_temperature_sum); quantities of different
    dimensions are folded, so pint refuses them."""
    qa, qb = getattr(a, "_pint_qty", None), getattr(b, "_pint_qty", None)
    if qa is None or qb is None or qa.dimensionality != qb.dimensionality:
        return False
    return qa.dimensionality != qa._REGISTRY.kelvin.dimensionality


def _quantity_as_expression(quantity):
    """Wrap a bare UWQuantity as its own UWexpression atom, so that a sum or
    difference with a symbolic operand keeps it in the tree and unwrap
    non-dimensionalises it by its own units rather than by its magnitude."""
    if quantity._pint_qty is not None:
        latex_name = f"{quantity._pint_qty:~L}"
    else:
        latex_name = str(quantity.value)
    return UWexpression(latex_name, quantity, _unique_name_generation=True)


def _held_quantity_units(term):
    """The pint units of a term that holds a quantity: a UWQuantity, a named
    expression holding one, or a lazy sum of them; None for anything else."""
    from .quantities import UWQuantity
    if isinstance(term, _LazySum):
        return term._sum_units()
    if isinstance(term, sympy.Mul):
        # a number times a held quantity (2*L1, -L2) has its units
        coefficient, rest = term.as_coeff_Mul()
        if coefficient.is_Number and rest is not term:
            return _held_quantity_units(rest)
        return None
    if isinstance(term, UWexpression):
        term = term._sym
    if isinstance(term, UWQuantity) and term._pint_qty is not None:
        return term._pint_qty.units
    return None


class _LazySum(sympy.Add):
    """A sum of named quantities of one dimension, kept symbolic so that a later
    reassignment of a term is seen (#1334). Folded, the sum was a quantity,
    and pint refused a term of another dimension added to it; a term added to (or
    subtracted from) a lazy sum is checked the same way, with pint's message. A
    term without units is taken, as it was by the folded sum. A number times,
    over or negating a lazy sum is a lazy sum (SymPy distributes the number into
    a plain Add). A Matrix does not add to it: TypeError, as for a folded sum."""

    # Above a named expression's 10.0, so ``U + W`` reaches ``W.__radd__``;
    # below a Matrix's 10.01, which keeps its own dispatch.
    _op_priority = 10.001

    def _sum_units(self):
        for term in self.args:
            units = _held_quantity_units(term)
            if units is not None:
                return units
        return None

    def _checked(self, other):
        from .quantities import UWQuantity
        mine, theirs = self._sum_units(), _held_quantity_units(other)
        if mine is not None and theirs is not None:
            # pint refuses another dimension: "Cannot convert from ... to ..."
            (1 * theirs).to(mine)
        if isinstance(other, UWQuantity):
            return _quantity_as_expression(other)
        return other

    def __add__(self, other):
        if isinstance(other, sympy.MatrixBase):
            return NotImplemented
        return _LazySum(self, self._checked(other))

    def __radd__(self, other):
        if isinstance(other, sympy.MatrixBase):
            return NotImplemented
        return _LazySum(self._checked(other), self)

    def __sub__(self, other):
        if isinstance(other, sympy.MatrixBase):
            return NotImplemented
        return _LazySum(self, -self._checked(other))

    def __rsub__(self, other):
        if isinstance(other, sympy.MatrixBase):
            return NotImplemented
        return _LazySum(self._checked(other), -self)

    def _scaled(self, factor):
        # term by term with sympy.Mul, not the terms' own operators, which
        # would fold a named quantity times a number into a new quantity
        return _LazySum(*(sympy.Mul(factor, term) for term in self.args))

    @staticmethod
    def _a_number(other):
        # Python and NumPy numbers (np.int64, np.float32) and SymPy's, not bool
        import numbers
        if isinstance(other, (bool, np.bool_)):
            return False
        return isinstance(other, (numbers.Number, np.number, sympy.Number))

    def __mul__(self, other):
        if self._a_number(other):
            return self._scaled(sympy.sympify(other))
        return super().__mul__(other)

    def __rmul__(self, other):
        if self._a_number(other):
            return self._scaled(sympy.sympify(other))
        return super().__rmul__(other)

    def __truediv__(self, other):
        if self._a_number(other):
            return self._scaled(1 / sympy.sympify(other))
        return super().__truediv__(other)

    def __neg__(self):
        return self._scaled(sympy.S.NegativeOne)


# A missing attribute, told apart from one whose value is None.
_ABSENT = object()


class UWexpression(MathematicalMixin, uw_object, Symbol):
    """
    A SymPy Symbol that wraps a value for lazy evaluation.

    UWexpression is a named symbolic placeholder. When used in SymPy expressions,
    it acts as a Symbol. At evaluation time, the wrapped value is substituted.

    Key Design (Simplified 2025-11):
    - Inherits from Symbol for SymPy compatibility
    - Does NOT inherit from UWQuantity (expressions don't have units themselves)
    - Units are discovered from the wrapped thing when needed
    - Arithmetic returns pure SymPy expressions

    Symbol Disambiguation (2025-12):
    - Uses _hashable_content() override (like sympy.Dummy) for uniqueness
    - Clean display names without invisible whitespace hacks
    - Symbols with same name but different _uw_id are distinct

    Parameters
    ----------
    name : str
        LaTeX-style name for display (e.g., r"\\alpha", r"\\rho_0")
    sym : any, optional
        The wrapped value. Can be:
        - A number
        - A UWQuantity (carries units)
        - Another UWexpression (nested lazy evaluation)
        - A SymPy expression
    description : str, optional
        Human-readable description

    Examples
    --------
    >>> alpha = uw.expression(r"\\alpha", uw.quantity(3e-5, "1/K"))
    >>> rho0 = uw.expression(r"\\rho_0", uw.quantity(3300, "kg/m^3"))
    >>>
    >>> # Symbolic multiplication
    >>> product = rho0 * alpha  # Returns SymPy Mul
    >>>
    >>> # Wrap the product for lazy evaluation
    >>> combo = uw.expression(r"\\rho_0 \\alpha", product)
    """

    _expr_count = 0
    _expr_names = {}
    _ephemeral_expr_names = {}

    # Slot for unique ID used in _hashable_content (like sympy.Dummy)
    __slots__ = ('_uw_id',)

    # Override the MathematicalMixin priority bump back to sympy's default.
    # MathematicalMixin sets _op_priority = 11.5 to win dispatch over
    # sympy.Matrix (10.01) for the bare-variable composition case (#137 —
    # MeshVariable / SwarmVariable on the right of a sympified subexpression).
    # UWexpression is itself a sympy.Symbol subclass with its own __rmul__ /
    # __rtruediv__ that already handle the Matrix case; inheriting the high
    # priority would route Matrix / UWexpression through UWexpression's
    # __rtruediv__ (which falls back to Symbol.__rtruediv__ → fails on
    # MutableDenseMatrix). Pin it back to 10.0 so sympy's standard
    # Matrix-dispatch path keeps handling these.
    _op_priority = 10.0

    def __new__(
        cls,
        name,
        *args,
        _unique_name_generation=False,
        **kwargs,
    ):
        import warnings
        import weakref

        instance_no = UWexpression._expr_count

        # If the expression already exists, return it
        if name in UWexpression._expr_names.keys() and _unique_name_generation == False:
            return UWexpression._expr_names[name]

        # Check both dicts for name collisions
        name_exists_persistent = name in UWexpression._expr_names
        # Check ephemeral dict - need to look for any key starting with this name.
        # Snapshot keys via list(...) before iterating: the underlying dict can
        # be mutated mid-iteration by weakref finalizers running asynchronously
        # during cyclic GC, raising "dictionary changed size during iteration".
        name_exists_ephemeral = any(
            k[0] == name for k in list(UWexpression._ephemeral_expr_names)
        )

        # Determine unique ID for disambiguation
        # When _unique_name_generation=True, ALWAYS use instance_no as _uw_id
        # This ensures every ephemeral expression is unique
        # When _unique_name_generation=False, use None (shared identity by name)
        if _unique_name_generation == True:
            uw_id = instance_no
        else:
            uw_id = None

        # Create symbol with CLEAN name (no invisible whitespace!)
        # Use __xnew__ to bypass SymPy's internal cache which doesn't know about _uw_id
        # This follows the same pattern as sympy.Dummy
        # Uniqueness is handled by _hashable_content() using _uw_id
        obj = Symbol.__xnew__(cls, name)
        obj._uw_id = uw_id
        obj._instance_no = instance_no
        obj._unique_name = name  # Now always the clean name
        obj._given_name = name
        obj._is_ephemeral = _unique_name_generation
        obj._display_name = name  # Display name (can be changed via rename())

        if _unique_name_generation:
            # Use (name, uw_id) as key for ephemeral storage
            storage_key = (name, uw_id)
            def cleanup_callback(ref):
                if storage_key in UWexpression._ephemeral_expr_names:
                    del UWexpression._ephemeral_expr_names[storage_key]
            try:
                UWexpression._ephemeral_expr_names[storage_key] = weakref.ref(obj, cleanup_callback)
            except TypeError:
                UWexpression._expr_names[name] = obj
        else:
            UWexpression._expr_names[name] = obj

        UWexpression._expr_count += 1

        return obj

    def _hashable_content(self):
        """
        Include _uw_id in hash so symbols with same name but different IDs are distinct.

        This follows the same pattern as sympy.Dummy which uses dummy_index.
        When _uw_id is None, symbols match by name alone (shared identity).
        When _uw_id is set, symbols with same name but different IDs are distinct.
        """
        base_content = Symbol._hashable_content(self)
        if self._uw_id is not None:
            return base_content + (self._uw_id,)
        return base_content

    def __getnewargs_ex__(self):
        """Support pickling by including _uw_id in reconstruction args."""
        # Return args and kwargs needed to reconstruct this symbol
        return ((self.name,), {'_uw_id': self._uw_id})

    # =========================================================================
    # Display Name Management (for customizing LaTeX/string output)
    # =========================================================================

    def rename(self, new_display_name: str) -> 'UWexpression':
        """
        Change the display name of this expression without changing its identity.

        This allows customizing how the expression appears in LaTeX output
        and string representations while preserving its symbolic identity
        (hash and equality remain based on the original name and _uw_id).

        Parameters
        ----------
        new_display_name : str
            The new name to use for display purposes (typically LaTeX).

        Returns
        -------
        UWexpression
            Returns self to allow method chaining.

        Examples
        --------
        >>> viscosity = uw.expression("eta", 1e21)
        >>> viscosity.rename(r"\\eta_{\\mathrm{mantle}}")
        >>> print(viscosity)  # Shows renamed version

        Notes
        -----
        The original symbol name (self.name) is preserved for:
        - SymPy identity (hash, equality)
        - Pickling/serialization
        - Expression matching in solvers

        Only the display representation changes via _latex() and _sympystr().
        """
        self._display_name = new_display_name
        return self

    def _latex(self, printer):
        """
        Custom LaTeX representation using _display_name.

        This method is called by SymPy's LaTeX printer to get the
        representation of this symbol. By overriding it, we can
        control how the expression appears in LaTeX output without
        changing its symbolic identity.

        Parameters
        ----------
        printer : LatexPrinter
            The SymPy LaTeX printer instance (not used, but required by protocol).

        Returns
        -------
        str
            The LaTeX representation of this expression.
        """
        return self._display_name

    def _sympystr(self, printer):
        """
        Custom string representation using _display_name.

        This method is called by SymPy's string printer to get the
        representation of this symbol. Like _latex(), this allows
        customizing display without affecting identity.

        Parameters
        ----------
        printer : StrPrinter
            The SymPy string printer instance (not used, but required by protocol).

        Returns
        -------
        str
            The string representation of this expression.
        """
        return self._display_name

    def __init__(
        self,
        name,
        sym=None,
        description="No description provided",
        value=None,  # Legacy parameter
        units=None,  # Units for wrapping the value
        **kwargs,
    ):
        # Handle legacy 'value' parameter
        if value is not None and sym is None:
            import warnings
            warnings.warn(
                message=f"DEPRECATION: Use 'sym' attribute instead of 'value': {value}"
            )
            sym = value

        if value is not None and sym is not None:
            raise ValueError("Both 'sym' and 'value' provided - use only one")

        from .quantities import from_raw_pint
        sym = from_raw_pint(sym)

        # If units are provided and sym is a plain numeric value, wrap it in UWQuantity
        # Don't wrap if sym is already a UWQuantity, UWexpression, or SymPy expression
        if units is not None and not isinstance(sym, UWQuantity):
            # Only wrap plain numeric values - not expressions or other complex types
            if isinstance(sym, (int, float, np.integer, np.floating)):
                sym = UWQuantity(sym, units)
            elif sym is not None and not isinstance(sym, (sympy.Basic, UWexpression)):
                # Try to wrap other numeric-like things (e.g., numpy scalars)
                try:
                    sym = UWQuantity(float(sym), units)
                except (TypeError, ValueError):
                    # Can't convert to float - ignore units parameter
                    pass

        # TRANSPARENT CONTAINER PRINCIPLE (2025-11-27):
        # Store the wrapped object directly - don't extract or decompose it.
        # The container provides access to what's inside, never "owns" metadata.
        self._wrapped = sym

        # _sym stores the wrapped object directly (not extracted parts)
        # This allows unwrap() to see UWQuantity and handle it correctly
        if isinstance(sym, UWQuantity):
            self._sym = sym  # Keep the full UWQuantity!
        elif isinstance(sym, (sympy.Basic, sympy.matrices.MatrixBase)):
            self._sym = sym
        else:
            self._sym = sympy.sympify(sym) if sym is not None else None

        # Metadata
        self.symbol = self._given_name
        self._description = description

        # UW object tracking
        self._uw_id = uw_object._obj_count
        uw_object._obj_count += 1

    # =========================================================================
    # Core Properties
    # =========================================================================

    @property
    def sym(self):
        """Get the symbolic/numeric value."""
        return self._sym

    @sym.setter
    def sym(self, new_value):
        """Update the wrapped value."""
        from .quantities import from_raw_pint
        new_value = from_raw_pint(new_value)
        # TRANSPARENT CONTAINER PRINCIPLE: Store the object directly
        self._wrapped = new_value

        if isinstance(new_value, UWQuantity):
            self._sym = new_value  # Keep the full UWQuantity!
        elif isinstance(new_value, (sympy.Basic, sympy.matrices.MatrixBase)):
            self._sym = new_value
        else:
            self._sym = sympy.sympify(new_value) if new_value is not None else None

    def copy(self, other):
        """
        Copy the symbolic value and metadata from another expression.

        This method updates this expression's content while preserving its identity
        (same Python id). Used by constitutive model parameter setters to enable
        lazy evaluation - the expression container stays the same, but its content
        can be updated.

        Parameters
        ----------
        other : UWexpression or UWQuantity or sympy.Basic or number
            The source to copy from. If UWexpression, copies both ._sym and
            any unit metadata. Otherwise, updates .sym directly.

        Notes
        -----
        This follows the same pattern as ExpressionDescriptor.__set__ in _api_tools.py
        to ensure consistent behavior for expression updates.
        """
        if isinstance(other, UWexpression):
            # Copy the symbolic value
            self.sym = other._sym

            # Copy unit metadata for compatibility with older patterns
            # (though Transparent Container principle derives these from _sym)
            for attr in ('_pint_qty', '_has_pint_qty', '_dimensionality',
                         '_custom_units', '_has_custom_units', '_model_registry',
                         '_model_instance', '_symbolic_with_units'):
                if hasattr(other, attr):
                    setattr(self, attr, getattr(other, attr))
        else:
            # For UWQuantity, numbers, sympy expressions - use .sym setter
            self.sym = other

    @property
    def value(self):
        """Get the dimensional value of the wrapped thing."""
        # TRANSPARENT CONTAINER: Always derive from _sym (the wrapped object), in
        # one read: hasattr() then a second access evaluated a nested
        # expression's property twice per level (#1080).
        value = getattr(self._sym, 'value', _ABSENT)
        return self._sym if value is _ABSENT else value

    @property
    def data(self):
        """Get the non-dimensional value for computation."""
        return self._compute_nondimensional_value()

    def _compute_nondimensional_value(self):
        """
        Internal: compute the non-dimensional value from the wrapped object.

        This is the machinery that .data uses. Named explicitly to be self-documenting.
        """
        # TRANSPARENT CONTAINER: Derive from _sym (the wrapped object): its .data,
        # else its dimensional .value, each read once (#1080).
        data = getattr(self._sym, 'data', _ABSENT)
        if data is not _ABSENT:
            return data
        value = getattr(self._sym, 'value', _ABSENT)
        return self._sym if value is _ABSENT else value

    @property
    def units(self):
        """Get units from the wrapped thing (if it has units)."""
        # TRANSPARENT CONTAINER: Always derive from _sym. One read: hasattr()
        # then a second access evaluated a nested expression's property twice
        # per level, doubling the cost with each level of nesting (#1080).
        return getattr(self._sym, 'units', None)

    @property
    def has_units(self):
        """Check if the wrapped thing has units."""
        return self.units is not None

    @property
    def dimensionality(self):
        """Get dimensionality from the wrapped thing."""
        # TRANSPARENT CONTAINER: Always derive from _sym, in one read (#1080).
        return getattr(self._sym, 'dimensionality', {})

    @property
    def expression(self):
        """Get the unwrapped expression."""
        return unwrap(self)

    @property
    def description(self):
        return self._description

    @description.setter
    def description(self, value):
        self._description = value

    @property
    def expression_number(self):
        """Unique number of the expression instance."""
        return self._instance_no

    # =========================================================================
    # Quantity accessor (for when you need to do quantity arithmetic)
    # =========================================================================

    @property
    def quantity(self):
        """
        Get the wrapped quantity for numeric arithmetic with units.

        Returns the underlying UWQuantity if one was provided, or creates
        one from the value.
        """
        # TRANSPARENT CONTAINER: Derive from _sym (the wrapped object)
        if isinstance(self._sym, UWQuantity):
            return self._sym
        else:
            return UWQuantity(self.value, units=None)

    # =========================================================================
    # Unit Conversion Methods - Delegate to uw.* base functions
    # =========================================================================

    def to(self, target_units: str) -> 'UWexpression':
        """
        Convert to different units.

        Delegates to uw.convert_units() for the actual conversion.

        Parameters
        ----------
        target_units : str
            Target units (e.g., "m/s", "km", "degC")

        Returns
        -------
        UWexpression
            New expression with converted value and units

        Examples
        --------
        >>> radius = uw.expression("r", uw.quantity(6370, "km"))
        >>> radius_m = radius.to("m")
        >>> print(radius_m.value)  # 6370000.0
        """
        import underworld3 as uw
        return uw.convert_units(self, target_units)

    def to_base_units(self) -> 'UWexpression':
        """
        Convert to SI base units.

        Delegates to uw.to_base_units() for the actual conversion.

        Returns
        -------
        UWexpression
            New expression with value in SI base units

        Examples
        --------
        >>> velocity = uw.expression("v", uw.quantity(100, "km/h"))
        >>> velocity_si = velocity.to_base_units()
        >>> print(velocity_si.value)  # 27.78 (m/s)
        """
        import underworld3 as uw
        return uw.to_base_units(self)

    def to_reduced_units(self) -> 'UWexpression':
        """
        Simplify units by canceling common factors.

        Delegates to uw.to_reduced_units() for the actual simplification.

        Returns
        -------
        UWexpression
            New expression with simplified units
        """
        import underworld3 as uw
        return uw.to_reduced_units(self)

    def to_compact(self) -> 'UWexpression':
        """
        Convert to most human-readable unit representation.

        Automatically chooses unit prefixes (kilo, mega, micro, etc.)
        to make the number more readable.

        Delegates to uw.to_compact() for the actual conversion.

        Returns
        -------
        UWexpression
            New expression with compact units

        Examples
        --------
        >>> length = uw.expression("L", uw.quantity(0.001, "km"))
        >>> length_compact = length.to_compact()
        >>> print(length_compact)  # 1.0 [meter]
        """
        import underworld3 as uw
        return uw.to_compact(self)

    # =========================================================================
    # SymPy Compatibility
    # =========================================================================

    def _sympy_(self):
        """SymPy protocol - return self (we ARE a Symbol)."""
        return self

    def _sympify_(self):
        """SymPy sympify protocol - return self."""
        return self

    def atoms(self, *types):
        """Use Symbol's atoms() method."""
        return Symbol.atoms(self, *types)

    def __bool__(self):
        """Always True for boolean contexts."""
        return True

    def __hash__(self):
        """Delegate to Symbol's hash."""
        return Symbol.__hash__(self)

    def __eq__(self, other):
        """Delegate to Symbol's equality (symbolic identity)."""
        return Symbol.__eq__(self, other)

    def __ne__(self, other):
        """Delegate to Symbol's inequality."""
        return Symbol.__ne__(self, other)

    @property
    def is_number(self):
        """UWexpression is a Symbol, not a number."""
        return False

    @property
    def is_comparable(self):
        """Never comparable: a UWexpression is a symbolic placeholder until it is
        unwrapped, even when its current contents are numeric. Advertising the
        contents' comparability made sympy's Max/Min try an immediate numeric
        comparison and reach for Float internals (``_prec``) that a Symbol subclass
        does not have (issue #415). ``False`` matches plain ``sympy.Symbol``
        semantics: Max/Min stay unevaluated and resolve after unwrap/JIT."""
        return False

    @property
    def is_extended_real(self):
        """Delegate to wrapped expression, in one read (#1080)."""
        if self._sym is None:
            return None
        return getattr(self._sym, 'is_extended_real', None)

    @property
    def is_positive(self):
        """Unknown, always: a UWexpression is a runtime constant whose value can
        change after construction, so sympy must not fold on its current sign or
        on it being zero (#696: ``exp(c)`` with ``c`` created at 0 became 1 at
        construction, freezing a time ramp). The value is read when the
        expression is unwrapped for compilation, not here."""
        return None

    @property
    def is_negative(self):
        """Unknown, always: a UWexpression is a runtime constant whose value can
        change after construction, so sympy must not fold on its current sign or
        on it being zero (#696: ``exp(c)`` with ``c`` created at 0 became 1 at
        construction, freezing a time ramp). The value is read when the
        expression is unwrapped for compilation, not here."""
        return None

    @property
    def is_zero(self):
        """Unknown, always: a UWexpression is a runtime constant whose value can
        change after construction, so sympy must not fold on its current sign or
        on it being zero (#696: ``exp(c)`` with ``c`` created at 0 became 1 at
        construction, freezing a time ramp). The value is read when the
        expression is unwrapped for compilation, not here."""
        return None

    @property
    def is_finite(self):
        """Delegate to wrapped expression, in one read (#1080)."""
        if self._sym is None:
            return None
        return getattr(self._sym, 'is_finite', None)

    def is_constant(self, *wrt, **flags):
        """SymPy-compatible is_constant - delegate to Symbol."""
        return Symbol.is_constant(self, *wrt, **flags)

    def is_uw_constant(self):
        """UW-specific: does this have no mesh variable dependencies?"""
        return is_constant_expr(self)

    def constant(self):
        """Deprecated - use is_uw_constant()."""
        return is_constant_expr(self)

    def diff(self, *args, **kwargs):
        """Differentiation as a ``Symbol``: by a coordinate this is 0, whatever
        the expression's value (sympy calls it inside its own product and chain
        rules, so it cannot follow the value without counting terms twice).
        Likewise plain ``sympy.diff`` takes another mesh's coordinates as
        constants. For the derivative through the value, and by axis, use
        ``uw.function.derivative(f, x)`` or ``mesh.vector.gradient`` and the
        other mesh operators (#1483, #1484)."""
        return Symbol.diff(self, *args, **kwargs)

    # =========================================================================
    # Arithmetic - Return UWexpression to preserve units through operations
    # =========================================================================

    def __mul__(self, other):
        """Multiplication - return UWexpression to preserve units."""
        # Handle matrix cases
        if hasattr(self, '_sym') and isinstance(self._sym, sympy.MatrixBase):
            return self._sym.__mul__(other)
        if isinstance(other, (sympy.MatrixBase, sympy.matrices.expressions.MatrixExpr)):
            # Use applyfunc to multiply each element by self (as Symbol).
            # This preserves unit tracking: result is Matrix([x * self, ...])
            # where get_units() can find units for both self AND matrix elements.
            # DON'T use self._sym * other - that loses matrix element units!
            return other.applyfunc(lambda x: x * self)

        # Handle UWQuantity - preserve units
        if isinstance(other, UWQuantity):
            return other.__rmul__(self)

        # Handle UWexpression - preserve LAZY evaluation by returning SymPy product
        # The symbolic product (self * other) preserves references to both expressions
        # as atoms in the SymPy Mul object. Units are derived on demand by get_units()
        # which traverses the expression tree and finds the UWexpression atoms.
        #
        # DESIGN: We don't store units on intermediate products because:
        # 1. SymPy Mul objects are immutable - can't attach attributes
        # 2. Storing units creates sync issues if operands change
        # 3. get_units() already has infrastructure to derive units from expression trees
        if isinstance(other, UWexpression):
            # Return raw SymPy product - units derived on demand via get_units()
            return Symbol.__mul__(self, other)

        # Scalar multiplication - preserve self's units
        if isinstance(other, (int, float)):
            if self.units is not None:
                result_value = self.value * other
                return UWexpression(
                    f"({self.name}*{other})",
                    UWQuantity(result_value, self.units),
                    _unique_name_generation=True
                )

        # Default to SymPy multiplication
        return Symbol.__mul__(self, other)

    def __rmul__(self, other):
        """Right multiplication - handle UWQuantity, Matrix, and scalars.

        This is called when `other * self` fails (other.__mul__ returns NotImplemented).
        In particular, `MutableDenseMatrix * UWexpression` triggers this because
        SymPy matrices don't understand UWexpression.
        """
        # Handle UWQuantity - preserve units
        if isinstance(other, UWQuantity):
            return other.__mul__(self)

        # Handle SymPy Matrix types - delegate to forward multiplication
        # Matrix * scalar works when scalar is on the left, so use self * other
        # which calls our __mul__ → Symbol.__mul__ → SymPy handles it correctly
        if isinstance(other, sympy.MatrixBase):
            # scalar * Matrix is handled by SymPy - returns matrix with scaled elements
            return self * other

        # Scalar multiplication - preserve self's units
        if isinstance(other, (int, float)):
            if self.units is not None:
                result_value = other * self.value
                return UWexpression(
                    f"({other}*{self.name})",
                    UWQuantity(result_value, self.units),
                    _unique_name_generation=True
                )

        return Symbol.__rmul__(self, other)

    def __truediv__(self, other):
        """Division - return UWexpression to preserve units."""
        # Handle UWQuantity - use full Pint arithmetic
        if isinstance(other, UWQuantity):
            self_units = self.units
            other_units = other.units
            if self_units is not None and other_units is not None:
                from ..scaling import units as ureg
                # Use FULL Pint quantity arithmetic
                self_pint = self.value * self_units
                other_pint = other.value * other_units
                result_pint = (self_pint / other_pint).to_compact()
                return UWexpression(
                    f"({self.name}/{other})",
                    UWQuantity(result_pint.magnitude, str(result_pint.units)),
                    _unique_name_generation=True
                )
            elif self_units is not None:
                from ..scaling import units as ureg
                self_pint = self.value * self_units
                result_pint = (self_pint / other.value).to_compact()
                return UWexpression(
                    f"({self.name}/{other})",
                    UWQuantity(result_pint.magnitude, str(result_pint.units)),
                    _unique_name_generation=True
                )
            elif other_units is not None:
                from ..scaling import units as ureg
                other_pint = other.value * other_units
                result_pint = (self.value / other_pint).to_compact()
                return UWexpression(
                    f"({self.name}/{other})",
                    UWQuantity(result_pint.magnitude, str(result_pint.units)),
                    _unique_name_generation=True
                )

        # Handle UWexpression - preserve LAZY evaluation by returning SymPy quotient
        # Same design as __mul__: return raw SymPy quotient, derive units on demand
        if isinstance(other, UWexpression):
            return Symbol.__truediv__(self, other)

        # Scalar division - preserve self's units
        if isinstance(other, (int, float)):
            if self.units is not None:
                result_value = self.value / other
                return UWexpression(
                    f"({self.name}/{other})",
                    UWQuantity(result_value, self.units),
                    _unique_name_generation=True
                )

        return Symbol.__truediv__(self, other)

    def __rtruediv__(self, other):
        """Right division - handle UWQuantity to preserve units."""
        if isinstance(other, UWQuantity):
            return other.__truediv__(self)

        # Scalar / expression - units become inverted
        if isinstance(other, (int, float)):
            self_units = self.units
            # Only handle if units is a Pint unit object (not None or string)
            if self_units is not None and hasattr(self_units, 'dimensionality'):
                from ..scaling import units as ureg
                combined_units = (1 / self_units).units
                result_value = other / self.value
                return UWexpression(
                    f"({other}/{self.name})",
                    UWQuantity(result_value, combined_units),
                    _unique_name_generation=True
                )

        return Symbol.__rtruediv__(self, other)

    def __add__(self, other):
        """Addition - handle UWQuantity and UWexpression with unit conversion."""
        from .quantities import UWQuantity

        # Handle UWexpression + UWexpression
        if isinstance(other, UWexpression):
            # TRANSPARENT CONTAINER: If self.sym is UWQuantity, use proper Pint arithmetic
            if isinstance(self._sym, UWQuantity) and isinstance(other._sym, UWQuantity):
                if _a_lazy_sum(self._sym, other._sym):
                    # stays a sum of the two named expressions, as a difference
                    # does, so reassigning either later is seen (folded, it kept
                    # the old value; #1334)
                    return _LazySum(self, other)
                if _a_temperature_sum(self._sym, other._sym):
                    # the quantity sum only refuses what the offset rules refuse
                    # (a point plus a point); the sum stays lazy, labelled from
                    # its terms, so reassigning either later is seen
                    self._sym + other._sym
                    return Symbol.__add__(self, other)
                # Both contain UWQuantity - use proper unit-aware addition
                # Pint will handle 10cm + 1m = 110cm automatically
                result_qty = self._sym + other._sym
                return UWexpression(
                    f"({self.name}+{other.name})",
                    result_qty,  # Pass full UWQuantity - Transparent Container stores it
                    _unique_name_generation=True,
                )
            # Otherwise keep both symbols in the tree, as __sub__ does, so that
            # unwrap non-dimensionalises each operand by its own units. Adding the
            # operands' .value eagerly mixed systems: a quantity's .value is its
            # dimensional magnitude (0.35 for 0.35 MPa), which then entered a
            # non-dimensional sum unscaled (#758).
            return Symbol.__add__(self, other)

        # Handle UWexpression + UWQuantity
        if isinstance(other, UWQuantity):
            # TRANSPARENT CONTAINER: If self.sym is UWQuantity, use proper Pint arithmetic
            if isinstance(self._sym, UWQuantity):
                if _a_lazy_sum(self._sym, other):
                    # stays a sum, as a difference does, so reassigning the named
                    # one later is seen (#1334)
                    return _LazySum(self, _quantity_as_expression(other))
                if _a_temperature_sum(self._sym, other):
                    # as above: refuse by the quantity sum, keep the sum lazy
                    self._sym + other
                    return Symbol.__add__(self, _quantity_as_expression(other))
                # Both are UWQuantity - Pint handles unit conversion
                result_qty = self._sym + other
                return UWexpression(
                    f"({self.name}+qty)",
                    result_qty,
                    _unique_name_generation=True,
                )
            # self is symbolic: keep the quantity as its own atom (#758), as above
            return Symbol.__add__(self, _quantity_as_expression(other))
        return Symbol.__add__(self, other)

    def __radd__(self, other):
        """Right addition - handle UWQuantity specially."""
        from .quantities import UWQuantity
        if isinstance(other, UWQuantity):
            return self.__add__(other)  # Addition is commutative
        return Symbol.__radd__(self, other)

    def __sub__(self, other):
        """Subtraction - LAZY EVALUATION pattern.

        When subtracting UWexpressions, we preserve both symbols in the tree
        rather than doing eager arithmetic. This allows unwrap_for_evaluate()
        to substitute the correct nondimensional values later.

        The key insight is that if one operand is a coordinate (no units) and
        the other has units, we CANNOT do the subtraction eagerly because:
        - Coordinates are already in ND form (from mesh scaling)
        - Unit-bearing quantities need to be nondimensionalized by .data

        By keeping both symbols, unwrap_for_evaluate can process each one
        correctly according to its type.
        """
        from .quantities import UWQuantity

        # Handle UWexpression - UWexpression: LAZY EVALUATION
        # Keep both symbols in the tree - don't do eager arithmetic
        if isinstance(other, UWexpression):
            # Delegate to SymPy Symbol subtraction - preserves both symbols
            return Symbol.__sub__(self, other)

        # Handle UWexpression - UWQuantity: Wrap in UWexpression first (LAZY)
        if isinstance(other, UWQuantity):
            # a temperature difference too: lazy, labelled from the sum
            # (_temperature_sum_units), so a later reassignment of self is seen
            return Symbol.__sub__(self, _quantity_as_expression(other))

        return Symbol.__sub__(self, other)

    def __rsub__(self, other):
        """Right subtraction - handle UWQuantity specially."""
        from .quantities import UWQuantity
        if isinstance(other, UWQuantity):
            # Both are quantities: Pint handles the unit conversion
            if isinstance(self._sym, UWQuantity):
                return UWexpression(
                    f"(qty-{self.name})",
                    other - self._sym,
                    _unique_name_generation=True,
                )
            # self is symbolic: keep the quantity as its own atom (#758), as in
            # __add__ — converting self.value by Pint scaled a symbolic magnitude
            return Symbol.__sub__(_quantity_as_expression(other), self)
        return Symbol.__rsub__(self, other)

    def __pow__(self, other):
        """Power - delegate to Symbol."""
        return Symbol.__pow__(self, other)

    def __rpow__(self, other):
        """Right power - delegate to Symbol."""
        return Symbol.__rpow__(self, other)

    def __neg__(self):
        """Negation - delegate to Symbol."""
        return Symbol.__neg__(self)

    # =========================================================================
    # Display
    # =========================================================================

    def __repr__(self):
        """
        User-friendly representation showing value with units.

        For expressions with units, shows: value [units]
        For expressions with symbolic content, shows: name = symbolic_expr
        For named expressions with simple values, shows: name = value [units]

        Note: Uses _display_name (set via rename()) rather than _given_name
        so that renamed expressions show their custom names.
        """
        units = self.units
        value = self.value

        # Use _display_name for representation (respects rename())
        display_name = getattr(self, '_display_name', self.name)

        # Check if this is a "named" expression (user-defined name vs auto-generated)
        is_named = (
            display_name is not None and
            not display_name.startswith('(')  # Auto-generated names start with (
        )

        # Format the value part
        if units is not None:
            # Has units - show value with units
            value_str = f"{value} [{units}]"
        elif self._sym is not None and isinstance(self._sym, sympy.Basic) and not self._sym.is_number:
            # Symbolic expression (not just a number)
            value_str = str(self._sym)
        else:
            # Plain numeric value
            value_str = str(value) if value is not None else str(self.name)

        # For named expressions, show "name = value"
        if is_named and display_name != value_str:
            return f"{display_name} = {value_str}"
        else:
            return value_str

    def __str__(self):
        """String representation showing value with units if available."""
        units = self.units
        if units is not None:
            return f"{self.value} [{units}]"
        elif self._sym is not None:
            return str(self._sym)
        return str(self.name)

    def _repr_latex_(self):
        """
        LaTeX representation for Jupyter notebooks.

        Jupyter prioritizes _repr_latex_ over __repr__, so we override
        SymPy's default to show units.
        """
        units = self.units
        value = self.value

        # Check if this is a "named" expression (user-defined name vs auto-generated)
        is_named = (
            hasattr(self, '_given_name') and
            self._given_name is not None and
            not self._given_name.startswith('(')
        )

        # Format value for LaTeX
        if isinstance(value, float):
            # Use scientific notation for very small/large numbers
            if value != 0 and (abs(value) < 0.01 or abs(value) >= 10000):
                value_latex = f"{value:.2e}".replace('e', r' \times 10^{') + '}'
            else:
                value_latex = str(value)
        else:
            value_latex = str(value)

        # Format units for LaTeX (Pint units have LaTeX-compatible format)
        if units is not None:
            units_str = str(units).replace('**', '^').replace('*', r' \cdot ')
            value_with_units = f"{value_latex} \\; \\mathrm{{{units_str}}}"
        else:
            value_with_units = value_latex

        # For named expressions, show name = value [units]
        if is_named:
            # Use the LaTeX name if provided (e.g., r"\alpha")
            name_latex = self._given_name
            # Clean up for LaTeX if needed
            if not name_latex.startswith('\\'):
                name_latex = f"\\mathrm{{{name_latex}}}"
            return f"${name_latex} = {value_with_units}$"
        else:
            return f"${value_with_units}$"

    def _repr_html_(self):
        """
        HTML representation for Jupyter notebooks (fallback if LaTeX not available).
        """
        units = self.units
        value = self.value

        is_named = (
            hasattr(self, '_given_name') and
            self._given_name is not None and
            not self._given_name.startswith('(')
        )

        if units is not None:
            value_str = f"{value} [{units}]"
        else:
            value_str = str(value)

        if is_named:
            return f"<b>{self._given_name}</b> = {value_str}"
        else:
            return value_str

    def _repr_png_(self):
        """
        Disable PNG rendering to ensure _repr_latex_ is used.

        SymPy's init_printing() may enable PNG rendering which bypasses
        our custom _repr_latex_. By returning None, we force Jupyter to
        fall back to text/latex format.
        """
        return None

    def _repr_svg_(self):
        """Disable SVG rendering to ensure _repr_latex_ is used."""
        return None

    def _repr_mimebundle_(self, **kwargs):
        """
        MIME bundle for Jupyter display - highest priority representation.

        This method has ABSOLUTE HIGHEST PRIORITY in Jupyter's display system.
        It overrides ANY type-based formatters (including SymPy's init_printing()).

        Why this is needed:
        - SymPy's init_printing() registers formatters for sympy.Basic types
        - UWexpression inherits from sympy.Symbol (a sympy.Basic subclass)
        - Without this, SymPy's formatter renders UWexpression as raw symbols
        - _repr_mimebundle_ cannot be overridden by type formatters

        Returns dict of MIME type → content for display.
        """
        # Get our custom LaTeX representation
        latex = self._repr_latex_()

        # Also provide plain text fallback
        text = repr(self)

        return {
            'text/latex': latex,
            'text/plain': text,
        }

    def _ipython_display_(self):
        """
        IPython/Jupyter display hook - ABSOLUTE highest priority.

        This method OVERRIDES MathematicalMixin._ipython_display_ to show
        our custom representation with units instead of raw SymPy symbols.

        Why this override is needed:
        - MathematicalMixin._ipython_display_ calls display(Math(latex(sym)))
        - This shows only the symbol name without units
        - We want to show value + units for UWexpressions
        """
        try:
            from IPython.display import display, Latex

            # Use our custom LaTeX representation with units
            latex_str = self._repr_latex_()
            display(Latex(latex_str))
        except ImportError:
            # IPython not available - silent fallback
            pass

    def _object_viewer(self):
        """
        Display expression details for solver .view() "Where:" section.

        Shows the expression name, its symbolic value, and description.
        Called by solver _object_viewer when expanding expression definitions.
        """
        from IPython.display import display, Latex, Markdown

        # Build LaTeX representation: symbol = value
        name_latex = self._given_name if hasattr(self, '_given_name') else self.name

        # Get the symbolic value
        sym_value = self._sym

        if sym_value is not None:
            # Format the value
            if hasattr(sym_value, '_repr_latex_'):
                value_latex = sym_value._repr_latex_()
                # Strip $ signs if present (we'll add our own)
                if value_latex.startswith('$') and value_latex.endswith('$'):
                    value_latex = value_latex[1:-1]
            else:
                value_latex = sympy.latex(sym_value)

            # Display: name = value (description)
            desc = self._description if self._description != "No description provided" else ""
            if desc:
                display(Latex(f"$\\quad {name_latex} = {value_latex}$ \\quad ({desc})"))
            else:
                display(Latex(f"$\\quad {name_latex} = {value_latex}$"))
        else:
            display(Latex(f"$\\quad {name_latex}$ (undefined)"))


# ============================================================================
# UWDerivativeExpression - Placeholder for derivative expressions
# ============================================================================

class UWDerivativeExpression(UWexpression):
    """Expression representing a derivative for lazy evaluation.

    A specialized expression that stores a derivative operation and
    evaluates it only when :meth:`doit` is called.

    Parameters
    ----------
    expr : sympy.Basic
        The expression to differentiate.
    *args : sympy.Symbol
        Variables to differentiate with respect to.
    **kwargs
        Additional arguments passed to :class:`UWexpression`.

    Examples
    --------
    >>> deriv = UWDerivativeExpression(x**2, x)
    >>> deriv.doit()
    2*x
    """

    def __init__(self, expr, *args, **kwargs):
        super().__init__("derivative", sym=expr, **kwargs)
        self._expr = expr
        self._args = args

    def doit(self):
        """Evaluate the derivative.

        Returns
        -------
        sympy.Basic
            The result of differentiating the expression.
        """
        result = self._expr
        for arg in self._args:
            result = result.diff(arg)
        return result


# ============================================================================
# A named product that follows its operands (#1447)
# ============================================================================

class _NamedProduct(UWexpression):
    """A named quantity times or over a number or a bare quantity, or a bare
    temperature less a named one, kept symbolic so that a later reassignment of
    the named operand is seen (#1447). Folded, the result was a new quantity
    with the operand's value at build time.

    ``.sym`` is the symbolic product of the operands (a named operand as
    itself, a bare quantity as its own atom), which unwrap, evaluate and the
    solvers read. ``.value``, ``.units``, ``.data`` and the conversions come
    from the folded product, formed from the operands' current values each
    time they are read: the same value and units the folded product had, but
    never stale. Assigning ``.sym`` makes it an ordinary named expression."""

    _recipe = None          # (the folding method, its two operands)
    _cached = None          # (the operands' held values when folded, the fold)
    _tree = None            # the symbolic operator, whose plain fold _PLAIN_FOLDS holds

    def _held_values(self):
        """The objects the fold reads: each named operand's held value, at the
        end of its chain of names and through nested products. A writer of any
        of them (the .sym setter, or a direct ._sym assignment, as constitutive
        models and snapshots make) replaces the object, so a fold cached
        against these identities is current. The end of the chain, not the
        operand's own ``_sym``: a constitutive parameter holds the user's
        named expression, whose reassignment leaves the parameter's ``_sym``
        the same object (#1463)."""
        method, a, b = self._recipe
        held = []
        for operand in (a, b):
            if not isinstance(operand, UWexpression):
                continue
            end, value = _end_of_names(operand)
            if isinstance(end, _NamedProduct) and end._recipe is not None:
                held.extend(end._held_values())
            else:
                held.append(value)
        return held

    def _folded(self):
        """The product of the operands' current values: a quantity, or, where an
        operand now holds a plain number or expression, the plain product (the
        quantity operator then returns a bare symbolic product, which has no
        value of its own)."""
        held = self._held_values()
        cached = self._cached
        if cached is not None and len(cached[0]) == len(held) \
                and all(x is y for x, y in zip(cached[0], held)):
            return cached[1]
        method, a, b = self._recipe
        result = method(a, b)
        if isinstance(result, UWexpression):
            fold = result._sym
        else:
            fold = _PLAIN_FOLDS[self._tree](_value_of(a), _value_of(b))
        self._cached = (held, fold)
        return fold

    def _snapshot(self):
        return UWexpression(self.name, self._folded(), _unique_name_generation=True)

    @property
    def sym(self):
        return self._sym

    @sym.setter
    def sym(self, new_value):
        self._recipe = None
        self._cached = None
        UWexpression.sym.fset(self, new_value)

    # The fold is read as an expression reads what it holds (UWexpression.value,
    # .data, .units), so a plain product reads as a plain number.
    @property
    def value(self):
        if self._recipe is None:
            return UWexpression.value.fget(self)
        fold = self._folded()
        return getattr(fold, "value", fold)

    @property
    def data(self):
        if self._recipe is None:
            return UWexpression.data.fget(self)
        fold = self._folded()
        data = getattr(fold, "data", _ABSENT)
        if data is not _ABSENT:
            return data
        return getattr(fold, "value", fold)

    @property
    def units(self):
        return UWexpression.units.fget(self) if self._recipe is None \
            else getattr(self._folded(), "units", None)

    @property
    def dimensionality(self):
        if self._recipe is None:
            return UWexpression.dimensionality.fget(self)
        return getattr(self._folded(), "dimensionality", {})

    @property
    def quantity(self):
        if self._recipe is None:
            return UWexpression.quantity.fget(self)
        fold = self._folded()
        return fold if isinstance(fold, UWQuantity) else UWQuantity(self.value, units=None)

    def to(self, target_units):
        return super().to(target_units) if self._recipe is None \
            else self._snapshot().to(target_units)

    def to_base_units(self):
        return super().to_base_units() if self._recipe is None \
            else self._snapshot().to_base_units()

    def to_reduced_units(self):
        return super().to_reduced_units() if self._recipe is None \
            else self._snapshot().to_reduced_units()

    def to_compact(self):
        return super().to_compact() if self._recipe is None \
            else self._snapshot().to_compact()


_A_CYCLE = object()     # the held value of a chain of names that returns to itself


def _end_of_names(x):
    """Follow a chain of named expressions, each holding the next, to its end:
    ``(the last name, the object it holds)``. A named product that keeps its
    recipe is an end in itself (its own operands are followed by its
    ``_held_values``). A chain that returns to a name it has passed ends there,
    holding ``_A_CYCLE``; such a chain cannot be evaluated anyway (its
    ``.value`` recurses), and the walk must not. Each name is visited once, so
    a chain of n names costs n attribute reads."""
    seen = set()
    while isinstance(x, UWexpression) and not (
            isinstance(x, _NamedProduct) and x._recipe is not None):
        if id(x) in seen:
            return x, _A_CYCLE
        seen.add(id(x))
        inner = x._sym
        if not isinstance(inner, UWexpression):
            return x, inner
        x = inner
    return x, None


def _a_held_named_quantity(x):
    """A named expression whose chain of names ends in a quantity, or a named
    product: an operand whose folding froze its value. The whole chain: a
    constitutive parameter is a named expression holding the user's named
    expression, and a product of the parameter must follow the user's
    reassignment as a product of the user's expression does (#1463)."""
    if isinstance(x, _NamedProduct):
        return True
    if not isinstance(x, UWexpression):
        return False
    end, value = _end_of_names(x)
    return (isinstance(end, _NamedProduct) and end._recipe is not None) \
        or isinstance(value, UWQuantity)


def _as_atom(x):
    if isinstance(x, UWexpression):
        return x
    if isinstance(x, UWQuantity):
        return _quantity_as_expression(x)
    return sympy.sympify(x)


def _following_its_operands(tree):
    """Wrap a folding operator: where it folded a held named quantity into a new
    quantity, return a _NamedProduct instead, whose symbolic product is
    ``tree(self, other)`` and whose folded value replays the operator. The fold
    still runs once here, so whatever it refuses (an offset temperature,
    another dimension) is refused as before."""
    import functools

    def wrap(method):
        @functools.wraps(method)
        def operator(self, other):
            result = method(self, other)
            if (isinstance(result, UWexpression) and not isinstance(result, _NamedProduct)
                    and isinstance(result._sym, UWQuantity)
                    and result is not self and result is not other
                    and (_a_held_named_quantity(self) or _a_held_named_quantity(other))):
                product = _NamedProduct(result.name, tree(_as_atom(self), _as_atom(other)),
                                        _unique_name_generation=True)
                product._recipe = (method, self, other)
                product._tree = tree
                return product
            return result
        return operator
    return wrap


def _product(a, b):
    return sympy.Mul(a, b)


def _reflected_product(a, b):
    return sympy.Mul(b, a)


def _quotient(a, b):
    return sympy.Mul(a, sympy.Pow(b, -1))


def _reflected_quotient(a, b):
    return sympy.Mul(b, sympy.Pow(a, -1))


def _reflected_difference(a, b):
    return sympy.Add(b, sympy.Mul(-1, a))


def _value_of(x):
    """An operand's current value for a plain fold: a name's value (to the end of
    its chain), a bare quantity as itself."""
    if not isinstance(x, UWexpression):
        return x
    value = x.value
    # a SymPy number as a Python one, so a bare quantity's arithmetic takes it
    return float(value) if isinstance(value, sympy.Number) else value


# The plain fold of each operator, for operands that no longer hold quantities.
_PLAIN_FOLDS = {
    _product: lambda a, b: a * b,
    _reflected_product: lambda a, b: b * a,
    _quotient: lambda a, b: a / b,
    _reflected_quotient: lambda a, b: b / a,
    _reflected_difference: lambda a, b: b - a,
}

UWexpression.__mul__ = _following_its_operands(_product)(UWexpression.__mul__)
UWexpression.__rmul__ = _following_its_operands(_reflected_product)(UWexpression.__rmul__)
UWexpression.__truediv__ = _following_its_operands(_quotient)(UWexpression.__truediv__)
UWexpression.__rtruediv__ = _following_its_operands(_reflected_quotient)(
    UWexpression.__rtruediv__)
UWexpression.__rsub__ = _following_its_operands(_reflected_difference)(UWexpression.__rsub__)
# a bare quantity times or over a named one folds in UWQuantity's own operators
# (UWexpression.__rmul__ hands q*L to them); this module defines the wrapper
UWQuantity.__mul__ = _following_its_operands(_product)(UWQuantity.__mul__)
UWQuantity.__truediv__ = _following_its_operands(_quotient)(UWQuantity.__truediv__)


# ============================================================================
# Differentiation by a coordinate: by axis, and through named expressions
# (#1483, #1484)
# ============================================================================

def coordinate_axis(symbol):
    """The axis (0, 1, 2) if ``symbol`` is a Cartesian position coordinate, else None.

    A coordinate is a position, not data a mesh owns: evaluate and the
    generated code read any mesh's ``x``, or that of a Cartesian ``CoordSys3D``
    of the user's own, as the same place, so a derivative takes it by axis too.
    A mesh's normal (``mesh.Gamma``, known by the marker the mesh puts on its
    normal system, not by name) is not a coordinate. A rotated, shifted or
    curvilinear system has no axis to share and is refused, naming it. This is
    the one place that decides; evaluate and the code generator do not use it
    yet."""
    from sympy.vector.scalar import BaseScalar
    from sympy.vector.vector import BaseVector

    if not isinstance(symbol, (BaseScalar, BaseVector)):
        return None
    system = symbol._id[1]
    role = getattr(system, "_uw_role", None)
    if role == "normal":
        return None
    if role == "coordinates":
        return int(symbol._id[0])
    if _is_cartesian_frame(system):
        return int(symbol._id[0])
    raise ValueError(
        f"{symbol} belongs to {system}, a rotated, shifted or curvilinear "
        f"coordinate system: it cannot be read as a mesh coordinate. Write the "
        f"expression in mesh.X.")


def _is_cartesian_frame(system):
    """A Cartesian system that is the root of its tree, or one with no shift and
    no rotation relative to that root: its axes are the root's axes."""
    if tuple(system.lame_coefficients()) != (1, 1, 1):
        return False
    root = system
    while root._parent is not None:
        root = root._parent
    if root is system:
        return True
    if tuple(root.lame_coefficients()) != (1, 1, 1):
        return False
    shift = system.position_wrt(root)
    return (sympy.simplify(system.rotation_matrix(root) - sympy.eye(3)) == sympy.zeros(3, 3)
            and all(sympy.simplify(c) == 0 for c in shift.to_matrix(root)))


def coordinates_by_axis(expr, target):
    """``expr`` with every Cartesian coordinate replaced by ``target``'s of the
    same axis (``target``: three base scalars). Normals and other symbols are
    left alone."""
    if isinstance(expr, sympy.MatrixBase):
        return expr.applyfunc(lambda e: coordinates_by_axis(e, target))
    expr = sympy.sympify(expr)
    target = tuple(target)

    def is_foreign_coordinate(node):
        axis = coordinate_axis(node)
        return axis is not None and node is not target[axis]

    from sympy.vector.scalar import BaseScalar

    return expr.replace(
        lambda n: isinstance(n, BaseScalar) and is_foreign_coordinate(n),
        lambda n: target[coordinate_axis(n)])


def _plain_scalars_of(coordinate):
    """The three plain base scalars of the system ``coordinate`` belongs to."""
    return coordinate._id[1].base_scalars()


def derivative_through_names(expr, coordinate):
    r"""The derivative of ``expr`` by a coordinate, by axis and through its
    named expressions.

    A named expression is a sympy ``Symbol``, so sympy differentiates it as a
    constant. Here each named expression ``e`` in ``expr`` whose value depends
    on the coordinate adds its chain-rule term:

    .. math::

        \frac{dF}{dx} = \frac{\partial F}{\partial x}\Big|_{e}
            + \sum_e \frac{\partial F}{\partial e}\,\frac{de}{dx},

    with :math:`de/dx` taken the same way on ``e``'s value. The names stay in
    the result as names (``f**2`` gives ``2*f*(df/dx)``), and are unwrapped,
    as everywhere else, when the expression is compiled or evaluated.

    ``coordinate`` is a mesh coordinate (``mesh.X[i]`` or ``mesh.N.x``). The
    coordinate of the same axis of another mesh, or of a Cartesian
    ``CoordSys3D`` of the user's own, counts as the same variable (see
    :func:`coordinate_axis`); the result is in ``coordinate``'s system.
    """
    target = _plain_scalars_of(coordinate)
    known = {}

    def through(f):
        f = coordinates_by_axis(f, target)
        result = sympy.diff(f, coordinate)  # every name held fixed
        for name in sorted(f.atoms(UWexpression), key=lambda n: n.name):
            key = id(name)
            if key not in known:
                known[key] = (name, sympy.S.Zero)  # also stops a cycle of names
                value = name._sym
                if isinstance(value, sympy.Basic) and not isinstance(value, sympy.MatrixBase):
                    known[key] = (name, through(value))
            inner = known[key][1]
            if inner != 0:
                result += sympy.diff(f, name) * inner
        return result

    return through(expr)


# ============================================================================
# Helper function for finding mesh variables in expressions
# ============================================================================

def mesh_vars_in_expression(expr):
    """
    Find all mesh variables and derivatives in an expression.

    Traverses the expression tree to find:
    - Regular mesh variable functions (UnderworldAppliedFunction)
    - Derivative functions (UnderworldAppliedFunctionDeriv), grouped by source variable

    Returns:
        tuple: (mesh, regular_vars, derivative_vars)
        - mesh: Common mesh for all variables (None if no mesh vars)
        - regular_vars: set of UnderworldAppliedFunction objects
        - derivative_vars: dict mapping source MeshVariable -> list of (deriv_expr, diffindex)
          where diffindex is 0=x, 1=y, 2=z derivative direction
    """
    varfns = set()
    derivfns = {}  # source_meshvar -> [(deriv_expr, diffindex), ...]

    def unpack_var_fns(exp):
        # Check for derivative functions - collect instead of raising error
        if isinstance(exp, uw.function._function.UnderworldAppliedFunctionDeriv):
            source_meshvar = exp.meshvar()
            diffindex = exp.diffindex
            if source_meshvar not in derivfns:
                derivfns[source_meshvar] = []
            derivfns[source_meshvar].append((exp, diffindex))
            # Don't recurse into derivative args - they are just coordinates
            return

        isUW = isinstance(exp, uw.function._function.UnderworldAppliedFunction)
        isMatrix = isinstance(exp, sympy.Matrix)

        if isUW:
            varfns.add(exp)
            if exp.args != exp.meshvar().mesh.r:
                raise RuntimeError(
                    f"Mesh Variable functions can only be evaluated as functions of '{exp.meshvar().mesh.r}'.\n"
                    f"However, mesh variable '{exp.meshvar().name}' appears to take the argument {exp.args}."
                )
        elif isMatrix:
            for sub_exp in exp:
                # Check derivatives FIRST - they inherit from UnderworldAppliedFunction
                # so must be checked before the parent class
                if isinstance(sub_exp, uw.function._function.UnderworldAppliedFunctionDeriv):
                    # Handle derivatives inside matrices
                    source_meshvar = sub_exp.meshvar()
                    diffindex = sub_exp.diffindex
                    if source_meshvar not in derivfns:
                        derivfns[source_meshvar] = []
                    derivfns[source_meshvar].append((sub_exp, diffindex))
                elif isinstance(sub_exp, uw.function._function.UnderworldAppliedFunction):
                    varfns.add(sub_exp)
                else:
                    for arg in sub_exp.args:
                        unpack_var_fns(arg)
        else:
            for arg in exp.args:
                unpack_var_fns(arg)

        return

    unpack_var_fns(expr)

    # Check the same mesh is used for all mesh variables (including derivative sources)
    mesh = None

    # Check regular mesh variables
    for varfn in varfns:
        if mesh is None:
            mesh = varfn.meshvar().mesh
        else:
            if mesh != varfn.meshvar().mesh:
                raise RuntimeError(
                    "In this expression there are functions defined on different meshes. "
                    "This is not supported"
                )

    # Check derivative source variables
    for source_meshvar in derivfns.keys():
        if mesh is None:
            mesh = source_meshvar.mesh
        else:
            if mesh != source_meshvar.mesh:
                raise RuntimeError(
                    "In this expression there are functions defined on different meshes. "
                    "This is not supported"
                )

    return mesh, varfns, derivfns


# ============================================================================
# Backward Compatibility Aliases
# ============================================================================

expression = UWexpression
