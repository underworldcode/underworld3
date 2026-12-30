# underworld3/units.py
"""
High-level units and dimensional analysis utilities for Underworld3.

This module provides standalone functions for dimensional analysis that work with
arbitrary expressions, quantities, and unit-aware objects. These functions wrap
the underlying units backends (Pint/SymPy) to provide a consistent API without
exposing the backend implementation details to users.

Key functions:
- check_units_consistency() - Validate dimensional consistency of expressions
- get_dimensionality() - Extract dimensionality from quantities or expressions  
- non_dimensionalise() - Convert to non-dimensional values for solvers
- dimensionalise() - Add dimensions to non-dimensional values
- simplify_units() - Cancel and simplify unit expressions
- units_of() - Get the units of any quantity or expression
"""

import warnings
from typing import Any, Union, List, Optional, Dict
from abc import ABC, abstractmethod
import numpy as np


class UnitsError(Exception):
    """Exception raised for units-related errors."""

    pass


class DimensionalityError(UnitsError):
    """Exception raised for dimensional inconsistency errors."""

    pass


class NoUnitsError(UnitsError):
    """Exception raised when units are expected but not found."""

    pass


def _get_ureg():
    """Get the Pint unit registry."""
    from .scaling import units as ureg
    return ureg


class _PintHelper:
    """
    Simple helper for Pint operations.

    This replaces the deprecated PintBackend class with direct Pint usage.
    Provides a minimal interface for the few places that need backend-like operations.
    """

    def __init__(self):
        self.ureg = _get_ureg()

    def create_quantity(self, value, units):
        """Create a Pint quantity."""
        if isinstance(units, str):
            return value * self.ureg(units)
        return value * units

    def get_units(self, quantity):
        """Get units from a Pint quantity."""
        return quantity.units

    def check_dimensionality(self, q1, q2):
        """Check if two quantities have compatible dimensionality."""
        return q1.dimensionality == q2.dimensionality

    def get_dimensionality(self, quantity):
        """Get dimensionality of a quantity."""
        return quantity.dimensionality


# Singleton instance for efficiency
_pint_helper = None

def _get_pint_helper():
    """Get the Pint helper (lazy singleton)."""
    global _pint_helper
    if _pint_helper is None:
        _pint_helper = _PintHelper()
    return _pint_helper


# Backward compatibility alias (will be removed)
def _get_default_backend():
    """DEPRECATED: Use _get_pint_helper() instead."""
    return _get_pint_helper()


def _owning_meshvar(symbol):
    """The mesh variable whose function ``symbol`` is, or None.

    Every mesh-variable function class, and each of its derivative classes, holds
    a weakref to its variable in ``func.meshvar``.
    """
    ref = getattr(getattr(symbol, "func", None), "meshvar", None)
    if ref is None:
        return None
    return ref() if callable(ref) else ref


from underworld3.function.unit_conversion import MismatchedSumError  # noqa: E402


def _matrix_units_info(matrix):
    """The units of a matrix: the dimension its entries share (#1413). Exact
    zeros and the free markers of a boundary value (sympy.oo) are skipped; an
    entry without units reads as dimensionless, as it does on its own. Entries
    of different dimensions are refused, naming them: the first entry's units
    were taken, so [v_x, U] labelled U as m/s and [0, -rho*g] read as
    dimensionless."""
    import sympy
    from underworld3.function.unit_conversion import MismatchedSumError
    seen = []
    for entry in matrix:
        if entry in (sympy.oo, -sympy.oo, sympy.zoo):
            continue
        # a zero of any kind: sympy's Float(0.0) == 0 is False, so is_zero
        if (entry.is_zero is True) if isinstance(entry, sympy.Basic) else entry == 0:
            continue
        info = _extract_units_info(entry)
        units = info[1] if info[0] else None
        dims = dict(units.dimensionality) if hasattr(units, "dimensionality") else {}
        seen.append((entry, info, dims))
    if not seen:
        return _extract_units_info(matrix[0])
    first_entry, first_info, first_dims = seen[0]
    for entry, info, dims in seen[1:]:
        if dims != first_dims:
            def shown(e, i):
                return f"{e} ({i[1] if i[0] and i[1] is not None else 'no units'})"
            raise MismatchedSumError(
                f"The matrix {matrix.tolist()} has entries of different dimensions: "
                f"{shown(first_entry, first_info)} and {shown(entry, info)}. Its "
                f"entries must share a dimension (zeros aside); give each the same "
                f"units, or evaluate them separately.")
    with_dims = [info for _e, info, dims in seen if dims]
    return with_dims[0] if with_dims else first_info


def _extract_units_info(obj):
    """
    Extract units information from various object types.

    Args:
        obj: Object that might have units (variable, quantity, expression, etc.)

    Returns:
        tuple: (has_units, units, backend) or (False, None, None)
    """
    # PRIORITY 0: Check for SymPy expressions first (including derivatives)
    # This must come before unit-aware object check because UWexpression wraps
    # SymPy derivatives and we need to detect the derivative, not the wrapper's units
    try:
        import sympy

        # Check if object has a SymPy expression inside (UWexpression, variables, etc.)
        # TRANSPARENT CONTAINER PRINCIPLE (2025-11-26): Check .sym property (UWexpression,
        # variables) or raw SymPy. The ._expr attribute was part of the deleted
        # UnitAwareExpression class and is no longer used.
        sympy_expr = None
        if hasattr(obj, 'sym'):
            sympy_expr = obj.sym
        elif isinstance(obj, sympy.Basic):
            sympy_expr = obj

        if sympy_expr is not None and isinstance(sympy_expr, sympy.Basic):
            # Check for derivatives FIRST before anything else
            if hasattr(sympy_expr, 'diffindex'):
                # This is a derivative! Compute derivative units: var_units / coord_units
                try:
                    var_units = None

                    # Get units from the underlying MeshVariable via meshvar weakref
                    # UW3 derivative functions (UnderworldAppliedFunctionDeriv) store a
                    # weakref to the parent MeshVariable in func.meshvar
                    meshvar = _owning_meshvar(sympy_expr)
                    if meshvar is not None and hasattr(meshvar, 'units'):
                        var_units = meshvar.units

                    # Fallback: try _extract_units_info on the func (for non-UW3 derivatives)
                    if var_units is None and hasattr(sympy_expr, 'func'):
                        var_units_info = _extract_units_info(sympy_expr.func)
                        var_units = var_units_info[1] if var_units_info[0] else None

                    # Get the coordinate being differentiated with respect to
                    coord_units = None
                    if hasattr(sympy_expr, 'args') and len(sympy_expr.args) > sympy_expr.diffindex:
                        coord = sympy_expr.args[sympy_expr.diffindex]
                        coord_units_info = _extract_units_info(coord)
                        coord_units = coord_units_info[1] if coord_units_info[0] else None

                    # Compute derivative units: var_units / coord_units
                    if var_units and coord_units:
                        backend = _get_pint_helper()
                        # Parse as Pint units and compute derivative
                        var_qty = backend.create_quantity(1.0, var_units)
                        coord_qty = backend.create_quantity(1.0, coord_units)
                        derivative_qty = var_qty / coord_qty
                        derivative_units = derivative_qty.units  # Keep as Pint Unit object
                        return True, derivative_units, backend
                    elif var_units:
                        # No coord units - just return var units
                        backend = _get_pint_helper()
                        return True, var_units, backend
                except Exception:
                    # Fall through to other checks if derivative units computation fails
                    pass
    except ImportError:
        pass

    # PRIORITY 1: Check for UWexpression (has has_units, units, and sym)
    # TRANSPARENT CONTAINER PRINCIPLE (2025-11-26): UWexpression is a container that
    # derives units from its contents. It doesn't store units itself when wrapping
    # a composite SymPy expression, so we must check .sym to discover units.
    if hasattr(obj, "has_units") and hasattr(obj, "units") and hasattr(obj, "sym"):
        # First check if the object directly reports units (atomic case)
        if obj.has_units and obj.units is not None:
            backend = _get_pint_helper()
            return True, obj.units, backend

        # For composite expressions, check the .sym property
        # This handles: th1 = uw.expression("th1", x - xx0 - velocity*t_now)
        # where th1.has_units=False but th1.sym contains unit-aware atoms
        try:
            import sympy
            # a named expression's matrix value (2*v.sym, a mutable Matrix, is
            # not a sympy Basic) is looked into as well: a named vector or
            # tensor dropped its units, and evaluate gave its non-dimensional
            # numbers (#1408). A variable's own .sym matrix is not: a variable
            # without units has none.
            from underworld3.function.expressions import UWexpression
            held = getattr(obj, 'sym', None)
            if ((isinstance(held, sympy.Basic) and not isinstance(held, sympy.Number))
                    or (isinstance(obj, UWexpression) and isinstance(held, sympy.MatrixBase))):
                # Recursively check the wrapped expression for units
                sym_units_info = _extract_units_info(obj.sym)
                if sym_units_info[0]:  # If .sym has units, return them
                    return sym_units_info
        except MismatchedSumError:
            raise                   # a mismatched sum inside is refused, not unread
        except Exception:
            pass
        return False, None, None

    # PRIORITY 2: Check for unit-aware objects (MeshVariable, SwarmVariable, UWQuantity, etc.)
    # These have has_units property/method and units attribute
    if hasattr(obj, "has_units") and hasattr(obj, "units"):
        if obj.has_units and obj.units is not None:
            units = obj.units
            # Convert string units to Pint Unit object for consistency
            if isinstance(units, str):
                try:
                    from underworld3.scaling import units as ureg
                    units = ureg.parse_expression(units).units
                except Exception:
                    pass
            return True, units, _get_pint_helper()
        else:
            return False, None, None

    # PRIORITY 2.5: Objects with .units property but no has_units (fallback)
    if hasattr(obj, "units") and obj.units is not None:
        units = obj.units
        # Convert string units to Pint Unit object for consistency
        if isinstance(units, str):
            try:
                from underworld3.scaling import units as ureg
                pint_units = ureg.parse_expression(units).units
                backend = _get_pint_helper()
                return True, pint_units, backend
            except Exception:
                # If parsing fails, return None
                pass
        else:
            # Already a Pint Unit object
            backend = _get_pint_helper()
            return True, units, backend

    # Check if it's a Pint quantity
    try:
        import pint

        if isinstance(obj, pint.Quantity):
            backend = _get_pint_helper()
            return True, backend.get_units(obj), backend
    except ImportError:
        pass

    # Check if it's a SymPy expression containing unit-aware variables
    try:
        import sympy

        # FIRST: Check for Matrix objects before checking sympy.Basic
        # Matrix doesn't inherit from Basic in the expected way, so check it first
        if isinstance(obj, sympy.MatrixBase) and obj.shape[0] > 0:
            return _matrix_units_info(obj)

        if isinstance(obj, sympy.Basic):
            # PRIORITY 1: Check for derivatives (diffindex attribute)
            # This must come first because derivatives need special units computation
            if hasattr(obj, 'diffindex'):
                # This is a derivative! Compute derivative units: var_units / coord_units
                try:
                    var_units = None

                    # Get units from the underlying MeshVariable via meshvar weakref
                    # UW3 derivative functions (UnderworldAppliedFunctionDeriv) store a
                    # weakref to the parent MeshVariable in func.meshvar
                    meshvar = _owning_meshvar(obj)
                    if meshvar is not None and hasattr(meshvar, 'units'):
                        var_units = meshvar.units

                    # Fallback: try _extract_units_info on the func (for non-UW3 derivatives)
                    if var_units is None and hasattr(obj, 'func'):
                        var_units_info = _extract_units_info(obj.func)
                        var_units = var_units_info[1] if var_units_info[0] else None

                    # Get the coordinate being differentiated with respect to
                    coord_units = None
                    if hasattr(obj, 'args') and len(obj.args) > obj.diffindex:
                        coord = obj.args[obj.diffindex]
                        coord_units_info = _extract_units_info(coord)
                        coord_units = coord_units_info[1] if coord_units_info[0] else None

                    # Compute derivative units: var_units / coord_units
                    if var_units and coord_units:
                        backend = _get_pint_helper()
                        # Parse as Pint units and compute derivative
                        var_qty = backend.create_quantity(1.0, var_units)
                        coord_qty = backend.create_quantity(1.0, coord_units)
                        derivative_qty = var_qty / coord_qty
                        derivative_units = derivative_qty.units  # Keep as Pint Unit object
                        return True, derivative_units, backend
                    elif var_units:
                        # No coord units - just return var units
                        backend = _get_pint_helper()
                        return True, var_units, backend
                except Exception:
                    # Fall through to other checks if derivative units computation fails
                    pass

            # PRIORITY 2: Check for patched _units attribute (coordinate units from patch_coordinate_units)
            # This handles mesh.X[0], mesh.N.x, etc. which have _units directly attached
            # Also check .units property for UWCoordinate which delegates to original BaseScalar
            if hasattr(obj, '_units') and obj._units is not None:
                backend = _get_pint_helper()
                return True, obj._units, backend
            # UWCoordinate has .units property but no ._units attribute (to avoid SymPy interference)
            if hasattr(obj, 'units') and not hasattr(obj, '_units'):
                units_val = obj.units
                if units_val is not None:
                    backend = _get_pint_helper()
                    return True, units_val, backend

            # SymPy units backend removed - use Pint-native approach instead
            # Third try: use compute_expression_units which handles symbolic expressions with dimensional analysis
            from underworld3.function.unit_conversion import compute_expression_units

            units_result = compute_expression_units(obj)
            if units_result is not None:
                backend = _get_pint_helper()
                # compute_expression_units returns pint.Unit objects - keep as Pint object
                return True, units_result, backend
            if isinstance(obj, (sympy.Add, sympy.Piecewise)) or type(obj).__name__ in ("Min", "Max"):
                # A sum (or Min, Max, Piecewise) has the units its terms give
                # it, worked out above; when they give none it has none. It does
                # not take the units of the first field in it (T/T0 + k, or
                # Max(T, x*U) with U a field without units, read as kelvin).
                return False, None, None

            # Third try: extract unit-aware variables from the expression
            units_from_variables = _extract_units_from_sympy_expression(obj)
            if units_from_variables is not None:
                return units_from_variables

            # Fourth try: check if the object contains physics units atoms
            try:
                import sympy.physics.units as units_module

                if hasattr(units_module, "dimensions"):
                    # Check if object contains any units
                    units_atoms = obj.atoms(sympy.physics.units.Quantity)
                    if units_atoms:
                        return True, obj, None  # Return the object itself as "units"
            except Exception:
                pass
    except ImportError:
        pass

    # No units found
    return False, None, None


def _extract_units_from_sympy_expression(expr):
    """
    Extract units from SymPy expressions containing unit-aware variables.

    This function analyzes mathematical expressions like 2*velocity to determine
    their units based on the unit-aware variables they contain.

    Args:
        expr: SymPy expression

    Returns:
        tuple: (has_units, units, backend) or None if no units found
    """
    try:
        # Import the function extraction utilities
        import underworld3.function.expressions as expr_utils

        # Extract all UW objects (function symbols) from the expression
        uw_objects = expr_utils.extract_expressions_and_functions(expr)

        # Get the default model to access registered variables
        import underworld3 as uw

        model = uw.get_default_model()

        # Map function symbols back to their variables
        unit_info_list = []
        for symbol in uw_objects:
            # Skip coordinate symbols
            if hasattr(symbol, "name") and symbol.name in ["N.x", "N.y", "N.z"]:
                continue

            # The variable this symbol belongs to: its own (a component or a
            # derivative of one carries a weakref to it), else a registered
            # variable with this exact symbol. Never a variable that merely has
            # the same kind of function: every mesh-variable function shares one
            # Python type, so that matched the first variable with units on the
            # model, whatever it was (#843).
            owner = _owning_meshvar(symbol)
            if owner is None:
                for variable in list(model._variables.values()):
                    if hasattr(variable, "sym") and hasattr(variable, "num_components"):
                        if symbol in [variable.sym[i] for i in range(variable.num_components)]:
                            owner = variable
                            break
            if owner is not None and getattr(owner, "has_units", False):
                unit_info_list.append((owner.units, _get_pint_helper()))

        if not unit_info_list:
            return None

        # Use the first unit-aware variable's units
        first_units, first_backend = unit_info_list[0]

        # Analyze the expression to determine result units
        result_units = _analyze_expression_units(expr, unit_info_list)

        return True, result_units, first_backend

    except Exception as e:
        # Debug: print the exception
        import warnings

        warnings.warn(f"Error in _extract_units_from_sympy_expression: {e}")
        return None


def _temperature_sum_units(expr):
    """The units of a sum of named temperatures: kelvin, the size of
    the value unwrap gives, whether the sum is a temperature (its absolute terms,
    points on an offset scale and kelvin temperatures, have coefficients summing
    to 1: T - dT) or a difference (they sum to 0: T2 - T1). None if a term is not
    a temperature held in a named expression, or for any other sum. The first
    term's units, used otherwise, labelled T - dT as a difference, and a
    difference of degF points in degF, which unwrap's kelvin value is not."""
    import sympy
    from underworld3.function.expressions import UWexpression
    if not isinstance(expr, sympy.Add):
        return None
    net, registry = sympy.S.Zero, None
    for term in expr.args:
        coeff, rest = term.as_coeff_Mul()
        held = rest
        while isinstance(held, UWexpression):
            held = held._sym
        pq = getattr(held, "_pint_qty", None)
        if pq is None or pq.dimensionality != pq._REGISTRY.kelvin.dimensionality:
            return None
        registry = pq._REGISTRY
        if getattr(held, "_offset_unit", None) is not None or not str(pq.units).startswith("delta_"):
            net += coeff
    if net in (0, 1):
        return registry.kelvin
    return None


def _analyze_expression_units(expr, unit_info_list):
    """
    Analyze a SymPy expression to determine its resultant units.

    This implements basic dimensional analysis for mathematical operations:
    - Addition/subtraction: units must be the same, result has same units
    - Multiplication: units multiply
    - Division: units divide
    - Powers: units are raised to the power

    Args:
        expr: SymPy expression
        unit_info_list: List of (units, backend) tuples from variables in expression

    Returns:
        Units for the resulting expression
    """
    try:
        import sympy

        # For now, implement simple heuristics
        # TODO: Full dimensional analysis implementation

        # If expression is multiplication, combine units using Pint
        if isinstance(expr, sympy.Mul):
            # Check if it's a constant times a variable
            constants = []
            variables = []
            for arg in expr.args:
                if arg.is_number:
                    constants.append(arg)
                else:
                    variables.append(arg)

            if len(variables) == 1 and len(unit_info_list) == 1:
                # Simple case: constant * variable
                return unit_info_list[0][0]  # Return the variable's units

            elif len(unit_info_list) > 1:
                # Multiple variables: multiply their units together using Pint
                from underworld3.scaling import units as ureg
                result_unit = ureg("dimensionless")  # Start with dimensionless
                for units_obj, backend in unit_info_list:
                    # Handle both strings and Pint Unit objects
                    if isinstance(units_obj, str):
                        units_qty = ureg(units_obj)
                    else:
                        units_qty = 1.0 * units_obj  # Convert Pint Unit to Quantity
                    result_unit = result_unit * units_qty
                return result_unit.units  # Keep as Pint Unit object

        # If expression is division, divide units using Pint
        if isinstance(expr, sympy.Pow):
            # Check for division (negative power)
            if len(expr.args) == 2 and expr.args[1] == -1:
                # This is a division: expr.args[0] ** -1
                if len(unit_info_list) >= 1:
                    # Return reciprocal units
                    from underworld3.scaling import units as ureg
                    units_obj = unit_info_list[0][0]
                    # Handle both strings and Pint Unit objects
                    if isinstance(units_obj, str):
                        units_qty = ureg(units_obj)
                    else:
                        units_qty = 1.0 * units_obj  # Convert Pint Unit to Quantity
                    result_unit = units_qty ** -1
                    return result_unit.units  # Keep as Pint Unit object
            elif len(expr.args) == 2 and len(unit_info_list) >= 1:
                # General power: raise units to the power
                from underworld3.scaling import units as ureg
                units_obj = unit_info_list[0][0]
                power = float(expr.args[1])
                # Handle both strings and Pint Unit objects
                if isinstance(units_obj, str):
                    units_qty = ureg(units_obj)
                else:
                    units_qty = 1.0 * units_obj  # Convert Pint Unit to Quantity
                result_unit = units_qty ** power
                return result_unit.units  # Keep as Pint Unit object

        # If expression is addition/subtraction, all terms must have same units
        if isinstance(expr, sympy.Add):
            temperature = _temperature_sum_units(expr)
            if temperature is not None:
                return temperature
            if len(unit_info_list) >= 1:
                # All terms should have the same units for valid addition
                return unit_info_list[0][0]

        # Default: return the first variable's units
        if unit_info_list:
            return unit_info_list[0][0]

        # No units determined
        return None

    except Exception:
        # Fallback: return first variable's units if available
        if unit_info_list:
            return unit_info_list[0][0]
        return None


def check_units_consistency(*expressions) -> bool:
    """
    Check if multiple expressions have consistent units for addition/comparison.

    This function validates that all provided expressions have the same dimensionality,
    which is required for addition, subtraction, and comparison operations.

    Parameters
    ----------
    *expressions :
        Any number of expressions, quantities, or unit-aware objects

    Returns
    -------
    bool
        True if all expressions have consistent units, False otherwise

    Raises
    ------
    DimensionalityError
        If expressions have inconsistent units
    NoUnitsError
        If some expressions have units and others don't

    Examples
    --------
    >>> velocity1 = EnhancedMeshVariable("v1", mesh, 2, units="m/s")
    >>> velocity2 = EnhancedMeshVariable("v2", mesh, 2, units="km/h")
    >>> pressure = EnhancedMeshVariable("p", mesh, 1, units="Pa")

    >>> check_units_consistency(velocity1, velocity2)  # True - both velocities
    >>> check_units_consistency(velocity1, pressure)   # False - different dimensions
    """
    if len(expressions) < 2:
        return True

    # Extract units info from all expressions
    units_info = [_extract_units_info(expr) for expr in expressions]

    # Check if all have units or all don't have units
    has_units_flags = [info[0] for info in units_info]

    if not all(has_units_flags) and any(has_units_flags):
        raise NoUnitsError("Cannot mix expressions with units and without units")

    if not any(has_units_flags):
        # All are unitless - consistent
        return True

    # All have units - check dimensional consistency
    first_units = units_info[0][1]
    first_backend = units_info[0][2]

    for i, (has_units, units, backend) in enumerate(units_info[1:], 1):
        if not first_backend.check_dimensionality(
            first_backend.create_quantity(1.0, first_units), backend.create_quantity(1.0, units)
        ):
            raise DimensionalityError(
                f"Inconsistent units: expression 0 has {first_units}, "
                f"expression {i} has {units}"
            )

    return True


def get_dimensionality(expression) -> Optional[Any]:
    """
    Get the dimensionality of an expression or quantity.

    Parameters
    ----------
    expression :
        Expression, quantity, or unit-aware object

    Returns
    -------
    Dimensionality representation (backend-specific) or None if no units

    Examples
    --------
    >>> velocity = EnhancedMeshVariable("velocity", mesh, 2, units="m/s")
    >>> dims = get_dimensionality(velocity)
    >>> print(dims)  # [length] / [time]
    """
    has_units, units, backend = _extract_units_info(expression)

    if not has_units:
        return None

    quantity = backend.create_quantity(1.0, units)
    return backend.get_dimensionality(quantity)


def _uw_default_model():
    import underworld3 as uw
    return uw.get_default_model()


def _reduces_to_si(expression):
    """Whether ``expression``'s units are the SI units of the value unwrap and
    evaluate give it: a SymPy expression (a named expression, or one built from
    them) in a model without reference quantities. There, unwrap reduces every
    named quantity to its SI value, and nothing else in an expression carries
    units of its own (a field with units needs reference quantities, and a
    coordinate reports none), so the units composed from its atoms are those of
    the value once each is in SI: a named 1 km times a coordinate x is x km,
    1000*x m. Objects that hold their own numbers in their declared units (a
    quantity, a unit-aware array) are not SymPy expressions and keep them."""
    import sympy
    if not isinstance(expression, sympy.Basic):
        return False
    return not _has_reference_scales(_uw_default_model())


def _si_units_of(units):
    """The SI base units of a quantity in ``units`` (kelvin for a temperature,
    on an offset scale or a difference; dimensionless for percent, whose value
    reduces by its factor); the units unchanged if they are not pint units."""
    try:
        q = 1 * units
    except TypeError:
        return units
    try:
        return q.to_base_units().units
    except Exception:
        return units


def _evaluated_units(expression):
    """The units of what ``evaluate`` gives for ``expression``: ``get_units``,
    except a bare quantity in a model without reference quantities, whose value
    evaluates to its SI number, so it is labelled with its SI units (1 km
    evaluates to 1000 m). ``get_units`` of the quantity keeps its declared
    units, the units of its own numbers."""
    units = get_units(expression)
    from underworld3.function.quantities import UWQuantity
    if (isinstance(expression, UWQuantity) and units is not None
            and not _has_reference_scales(_uw_default_model())):
        return _si_units_of(units)
    return units


def get_units(expression, simplify: bool = False) -> Optional[Any]:
    """
    Get the units of an expression or quantity.

    Two pairs go together, and only these: ``(q.value, q.units)`` of a quantity
    or named expression (its declared magnitude and unit), and
    ``(uw.unwrap(e), uw.get_units(e))`` or ``uw.function.evaluate(e)`` with its
    units, for an expression. Without reference quantities ``unwrap`` gives an
    expression's SI value, so ``get_units`` gives its SI units: a named 1 km
    unwraps to 1000 and is in metres. Do not join a value from one pair with a
    unit from the other (1000 with km is 1000 km). A bare quantity, and a
    unit-aware array, keep their declared units, the units of their own numbers.

    This is the unified, public API for extracting units from any object type
    (variables, quantities, SymPy expressions, etc.). It replaces the previous
    `units_of()` function and the internal `function.unit_conversion.get_units()`
    for a clean, single API surface.

    IMPORTANT: This function ALWAYS returns Pint Unit objects (or None), never strings.
    We accept strings for INPUT (user convenience), but always return Pint objects.

    Parameters
    ----------
    expression :
        Expression, quantity, or unit-aware object
    simplify : bool, default=False
        If True, simplify mixed units to base SI (default False).

    Returns
    -------
    pint.Unit or None
        Pint Unit object or None if no units

    Examples
    --------
    >>> velocity = uw.discretisation.MeshVariable("velocity", mesh, 2, units="m/s")
    >>> units = uw.get_units(velocity)
    >>> print(units)  # <Unit('meter / second')>

    >>> # Mixed units from composite expressions
    >>> th2 = uw.expression("th2", ((2 * kappa * t_now))**0.5)
    >>> uw.get_units(th2)  # megayear ** 0.5 * meter / second ** 0.5
    >>> uw.get_units(th2, simplify=True)  # meter (simplified!)
    """
    has_units, units, backend = _extract_units_info(expression)

    if not has_units or units is None:
        return None

    # Without reference quantities an expression of quantities reduces to its SI
    # value (unwrap, evaluate; #1325), so its units are the SI units of
    # that value: a named 1 km is 1000 m, 9 delta_degF is 5 K, 1 km times x is
    # 1000*x m. The declared unit with the SI number (1000 km) was a wrong pair
    # for anyone joining them (a plot, a later .to). Objects that hold their own
    # numbers in their declared units (a quantity, a unit-aware array) keep them.
    if _reduces_to_si(expression):
        units = _si_units_of(units)

    # Optionally simplify mixed units to base SI units
    if simplify:
        try:
            # Create a quantity with value 1 and these units, then simplify
            qty = 1 * units
            simplified = qty.to_base_units()
            return simplified.units
        except Exception:
            # If simplification fails, return original units
            pass

    return units


# Backward compatibility alias - deprecated, use get_units() instead
units_of = get_units


def _has_reference_scales(model) -> bool:
    """Whether ``model`` has reference quantities, so quantities have model scales."""
    return hasattr(model, "_fundamental_scales")


def _plain_fraction(quantity):
    """A dimensionless quantity as its plain fraction: 50 percent is 0.5, 200 ppm
    is 2e-4, and 0.25 (dimensionless) is 0.25. A model stores and multiplies the
    fraction, with or without reference quantities. A quantity with no units
    gives its value."""
    pint_qty = getattr(quantity, "_pint_qty", None)
    if pint_qty is None:
        return quantity.value
    from .scaling import units as ureg
    magnitude = pint_qty.to(ureg.dimensionless).magnitude
    return float(magnitude) if np.ndim(magnitude) == 0 else np.asarray(magnitude)


def _si_base_magnitude(value):
    """A quantity's value in SI base units, as a plain number or array: what a
    quantity stands for in a model with no reference quantities, whose numbers
    are SI (#1325). An offset temperature (degC) is stored in kelvin as
    its absolute temperature, and a ``delta_`` unit reduces to kelvin as a
    difference, so both follow pint's offset-temperature rules.
    Accepts a UWQuantity, a raw pint quantity, or a unit-aware array."""
    import numpy as np
    pint_qty = getattr(value, "_pint_qty", None)
    if pint_qty is not None:
        return pint_qty.to_base_units().magnitude
    if hasattr(value, "to_base_units"):                   # a raw pint quantity
        return value.to_base_units().magnitude
    units = getattr(value, "_units", None)                # a unit-aware array
    if units is not None:
        from .scaling import units as ureg
        return ureg.Quantity(np.asarray(value), units).to_base_units().magnitude
    return getattr(value, "value", value)


def non_dimensionalise(expression, model=None) -> Any:
    """
    Convert expression to non-dimensional form using model reference scales.

    This function uses dimensional analysis to compute appropriate scaling factors
    from the model's reference quantities, then divides the expression by those
    scales to produce dimensionless values. Dimensionality information is preserved
    to enable re-dimensionalization.

    Protocol-based approach works with:
    - MeshVariable/SwarmVariable (via .non_dimensional_value() method)
    - UWQuantity objects (extracts dimensionality, computes scale)
    - UnitAwareArray (extracts dimensionality from units)
    - Plain numbers (pass through unchanged)

    Parameters
    ----------
    expression :
        Expression, quantity, or unit-aware object to non-dimensionalise
    model : Model, optional
        Model instance with reference quantities (uses default if None)

    Returns
    -------
    Non-dimensional value(s) with preserved dimensionality metadata

    Raises
    ------
    NoUnitsError
        If expression has no units and model has reference quantities
    ValueError
        If model has no reference quantities

    Examples
    --------
    >>> # With variables (uses existing method)
    >>> velocity_var = MeshVariable("v", mesh, 2, units="m/s")
    >>> nondim_v = non_dimensionalise(velocity_var)

    >>> # With UWQuantity
    >>> velocity_qty = uw.quantity(5.0, "cm/year")
    >>> nondim_qty = non_dimensionalise(velocity_qty, model)
    >>> # Result is dimensionless but remembers it was velocity

    >>> # With plain number (no model reference quantities)
    >>> plain_value = 2.5
    >>> result = non_dimensionalise(plain_value)  # Returns 2.5
    """
    # Get model if not provided
    if model is None:
        import underworld3 as uw
        model = uw.get_default_model()

    # Protocol 1: Handle UWQuantity objects (check type first, not methods)
    from .function.quantities import UWQuantity
    if isinstance(expression, UWQuantity):
        # Extract dimensionality
        dimensionality = expression.dimensionality

        if not dimensionality:
            # Dimensionless: its plain fraction, so 50 percent is 0.5 and
            # 200 ppm is 2e-4 (the magnitude in its own unit, 50, made a
            # product with it, its integral and its storage 100 times too big)
            return _plain_fraction(expression)

        # Get appropriate scale from model
        if not _has_reference_scales(model):
            # No reference quantities: the model's numbers are SI, so a quantity
            # is its SI base value, not its magnitude in its own units (#1325)
            return float(_si_base_magnitude(expression)) if np.ndim(expression.value) == 0 \
                else _si_base_magnitude(expression)

        try:
            scale = model.get_scale_for_dimensionality(dimensionality)

            # Divide quantity by scale to get dimensionless value
            if hasattr(expression, '_pint_qty') and expression._pint_qty is not None:
                # CRITICAL FIX: Convert to base SI units BEFORE dividing by scale
                # The scale is in SI units (e.g., m/s), so the input must also be in SI
                # to ensure proper unit cancellation. Without this, km/yr and cm/yr both
                # give the same dimensionless value (wrong!).
                qty_si = expression._pint_qty.to_base_units()
                result_qty = qty_si / scale

                # After division, should be dimensionless (or very close)
                # Check that units actually cancelled
                if result_qty.dimensionality:
                    # Units didn't cancel - something is wrong
                    raise ValueError(
                        f"Units did not cancel during non-dimensionalisation. "
                        f"Input: {expression._pint_qty}, Scale: {scale}, "
                        f"Result: {result_qty} (expected dimensionless)"
                    )

                # Create dimensionless UWQuantity with preserved dimensionality
                # Handle both scalar and array magnitudes
                mag = result_qty.magnitude
                if hasattr(mag, '__len__') and not isinstance(mag, str):
                    # Array magnitude - return as plain array (or UnitAwareArray for consistency)
                    try:
                        from .utilities.unit_aware_array import UnitAwareArray
                        nondim_array = UnitAwareArray(np.asarray(mag), units="dimensionless")
                        nondim_array._dimensionality = dimensionality
                        return nondim_array
                    except ImportError:
                        return np.asarray(mag)
                else:
                    # Scalar magnitude
                    nondim_value = float(mag)
                    result = UWQuantity(nondim_value, units="dimensionless")
                    result._dimensionality = dimensionality  # Store for unit tracking
                    return result
            else:
                # No Pint quantity available - just return value
                # (This case should be rare)
                return expression.value
        except ValueError as e:
            # Could not compute scale - might be missing fundamental dimension
            raise ValueError(f"Cannot non-dimensionalise: {e}")

    # Protocol 2: Handle UnitAwareArray objects (before generic method check)
    # UnitAwareArray doesn't have non_dimensional_value() method but should be supported
    try:
        from .utilities.unit_aware_array import UnitAwareArray
    except ImportError:
        UnitAwareArray = None  # Not available

    if UnitAwareArray is not None and isinstance(expression, UnitAwareArray):
        # IDEMPOTENCY CHECK: Return early if already non-dimensional
        # Non-dimensional arrays have units=None or units='dimensionless'
        units_obj = expression._units if hasattr(expression, '_units') else None

        # Check if already dimensionless using Pint
        if units_obj is None:
            return expression

        # Use Pint to check if dimensionless
        from .scaling import units as ureg
        if hasattr(units_obj, 'dimensionality'):
            # Pint Unit object - check dimensionality directly
            if units_obj.dimensionality == ureg.dimensionless.dimensionality:
                if units_obj != ureg.dimensionless:
                    # percent, ppm: the plain fraction (see _plain_fraction)
                    return np.asarray(expression.to(ureg.dimensionless))
                return expression

        # Get scale for this dimensionality
        if not _has_reference_scales(model):
            # No reference quantities: SI base values (#1325)
            return np.asarray(_si_base_magnitude(expression))

        try:
            # Get dimensionality directly from Pint Unit object
            # POLICY: units_obj should always be a Pint Unit, never a string
            if not hasattr(units_obj, 'dimensionality'):
                raise ValueError(f"Units object has no dimensionality: {type(units_obj)}")

            # Extract dimensionality as dict for model.get_scale_for_dimensionality()
            dimensionality = dict(units_obj.dimensionality)

            if not dimensionality:
                # Dimensionless - return as plain array
                return np.asarray(expression)

            # Get scale from model
            scale = model.get_scale_for_dimensionality(dimensionality)

            # CRITICAL FIX (2025-11-27): Convert array to SI units BEFORE dividing by scale.
            # The scale is computed in SI units (e.g., m/s), so the input must also be
            # in SI for proper unit cancellation. Without this conversion:
            # - Array in cm/yr with values [1.0] would give 1.0 / 31709791.983765 = 3.15e-8
            # - But 1 cm/yr = 3.17e-10 m/s, so correct result = 3.17e-10 / (scale_m/s)
            #
            # Create Pint Quantity with array values and units, convert to SI, then divide
            qty_with_units = np.asarray(expression) * units_obj  # Pint Quantity
            qty_si = qty_with_units.to_base_units()              # Convert to SI base units
            result_qty = qty_si / scale                          # Divide by scale (units cancel)

            # Extract the dimensionless magnitude
            nondim_array = np.asarray(result_qty.magnitude)

            # Create new UnitAwareArray with 'dimensionless' units to make future
            # calls idempotent (subsequent non_dimensionalise calls will recognize
            # the array as already non-dimensional). IMPORTANT: Preserve the original
            # dimensionality metadata so results can be re-dimensionalized later
            nondim_ua = UnitAwareArray(nondim_array, units="dimensionless")

            # Copy the dimensionality metadata from the original array's units
            # This allows subsequent non_dimensionalise() calls to be truly idempotent
            # while preserving information needed for dimensionalization
            nondim_ua._dimensionality = dimensionality

            return nondim_ua

        except Exception as e:
            # Could not compute scale - return plain array
            import warnings
            warnings.warn(f"Could not non-dimensionalise UnitAwareArray: {e}", UserWarning)
            return np.asarray(expression)

    # Protocol 3: Handle objects with non_dimensional_value() method
    # This includes MeshVariable, SwarmVariable
    if hasattr(expression, 'non_dimensional_value') and callable(expression.non_dimensional_value):
        return expression.non_dimensional_value(model)

    # Protocol 4: Handle plain numbers (pass through)
    if isinstance(expression, (int, float, complex)):
        return expression

    # Protocol 5: Try to handle as Pint quantity directly
    try:
        import pint
        if isinstance(expression, pint.Quantity):
            # Extract dimensionality
            dimensionality = dict(expression.dimensionality)

            if not dimensionality:
                return expression.magnitude

            # Get scale from model
            if not _has_reference_scales(model):
                return expression.to_base_units().magnitude     # SI (#1325)

            try:
                scale = model.get_scale_for_dimensionality(dimensionality)
                # Convert to SI base units BEFORE dividing, matching the
                # UnitAwareArray path above: the scale is computed in SI, so
                # a non-SI input (km, cm/year, ...) must cancel through SI
                # or the magnitude keeps the unit prefactor.
                result_qty = expression.to_base_units() / scale
                # A non-dimensionalised scalar is a plain float, matching the
                # .magnitude returns above. (A dimensionless UWQuantity cannot
                # carry the source dimensionality; use dimensionalise() with
                # an explicit target_dimensionality to round-trip.)
                return float(result_qty.magnitude)
            except ValueError as e:
                raise ValueError(f"Cannot non-dimensionalise Pint quantity: {e}")
    except ImportError:
        pass

    # An expression built from fields, coordinates and quantities, or a Matrix
    # of them (temperature / velocity[0]): its model-unit form, every constant
    # as its model value and every field as the model-unit value it stores.
    # A named expression holding a quantity or a number goes to
    # its .data below.
    import sympy
    from underworld3.function.expressions import UWexpression, unwrap
    holds_a_value = isinstance(expression, UWexpression) and not isinstance(
        getattr(expression, "_sym", None), sympy.Basic)
    if isinstance(expression, (sympy.Basic, sympy.MatrixBase)) and not holds_a_value:
        return unwrap(expression, keep_constants=False)

    # Protocol 6: Check for .non_dimensional_value() method (backward compatibility for Variables)
    # This comes last because UWQuantity also has this method but it doesn't work correctly for plain quantities
    if hasattr(expression, "non_dimensional_value") and hasattr(expression, "data"):
        # It's a MeshVariable or SwarmVariable with the method AND data attribute
        return expression.non_dimensional_value()

    # Protocol 7: Objects with .data or ._compute_nondimensional_value()
    # TRANSPARENT CONTAINER PRINCIPLE (2025-11-27): Let objects handle their own
    # non-dimensionalization. If an object has .data, delegate to it.
    if hasattr(expression, 'data') and hasattr(expression, 'has_units'):
        # Object knows how to non-dimensionalize itself - delegate!
        return expression.data

    # Could not non-dimensionalise
    raise TypeError(
        f"Cannot non-dimensionalise object of type {type(expression)}. "
        f"Must be MeshVariable, SwarmVariable, UWQuantity, UnitAwareArray, or plain number."
    )


def show_nondimensional_form(expression, model=None):
    """
    Display the non-dimensionalized form of a complex expression.

    This function unwraps the expression (expanding UW wrappers to SymPy),
    applies non-dimensional scaling, and returns the result for inspection.
    Useful for seeing what will actually be compiled into C code when
    scaling is active.

    Parameters
    ----------
    expression :
        Any SymPy expression, UW expression, or variable
    model : Model, optional
        Model instance with reference quantities (uses default if None)

    Returns
    -------
    SymPy expression with non-dimensional scaling applied

    Examples
    --------
    >>> # See what the Stokes flux looks like non-dimensionally
    >>> flux = stokes.constitutive_model.flux
    >>> nondim_flux = uw.show_nondimensional_form(flux)
    >>> print(nondim_flux)  # Should show values close to 1.0, not 1e21

    >>> # Check a parameter
    >>> viscosity = model.Parameters.shear_viscosity_0
    >>> print(uw.show_nondimensional_form(viscosity))  # Should be ~1.0
    """
    import underworld3 as uw
    from .function.expressions import _unwrap_for_compilation

    # Get model
    if model is None:
        model = uw.get_default_model()

    # Check if scaling is active
    if not uw._is_scaling_active():
        raise ValueError(
            "Non-dimensional scaling is not active. "
            "Set reference quantities first: model.set_reference_quantities(...)"
        )

    # Unwrap the expression (this will apply non-dimensional scaling to parameters)
    unwrapped = _unwrap_for_compilation(expression, keep_constants=False, return_self=False)

    return unwrapped


def dimensionalise(expression, target_dimensionality=None, model=None) -> Any:
    """
    Restore dimensional form to non-dimensional values using model reference scales.

    This is the companion function to non_dimensionalise(). It multiplies dimensionless
    values by the appropriate reference scale to restore their dimensional form.

    The function can operate in two modes:
    1. **Auto mode**: Extract dimensionality from the expression itself (if preserved)
    2. **Explicit mode**: Use provided target_dimensionality

    Parameters
    ----------
    expression : UWQuantity, UnitAwareArray, or number
        Non-dimensional value with preserved dimensionality metadata.
    target_dimensionality : dict, optional
        Target dimensionality in Pint format, e.g.
        ``{'[length]': 1, '[time]': -1}`` for velocity.
        If None, uses dimensionality from the expression.
    model : Model, optional
        Model instance with reference quantities. Uses default if None.

    Returns
    -------
    quantity
        Dimensional quantity with appropriate units.

    Raises
    ------
    ValueError
        If no dimensionality information is available.
    ValueError
        If model has no reference quantities.

    Examples
    --------
    Auto mode -- dimensionality preserved from ``non_dimensionalise()``:

    >>> velocity_qty = uw.quantity(5.0, "cm/year")
    >>> nondim_vel = non_dimensionalise(velocity_qty, model)
    >>> dimensional_vel = dimensionalise(nondim_vel, model=model)

    Explicit mode -- specify dimensionality:

    >>> plain_value = 2.5
    >>> velocity_dimensionality = {'[length]': 1, '[time]': -1}
    >>> velocity = dimensionalise(plain_value, velocity_dimensionality, model)
    """
    # Get model if not provided
    if model is None:
        import underworld3 as uw
        model = uw.get_default_model()

    # IDEMPOTENCY CHECK: If input already has dimensional units, return as-is
    # This prevents double-conversion (e.g., 2900 km → 2900000 km)
    from .function.quantities import UWQuantity
    from .utilities.unit_aware_array import UnitAwareArray

    if isinstance(expression, UWQuantity):
        # Check if units are already dimensional (not "dimensionless")
        if hasattr(expression, '_units') and expression._units and expression._units != "dimensionless":
            return expression  # Already dimensional - idempotent return

    if isinstance(expression, UnitAwareArray):
        # Check if units are already dimensional
        if expression._units and expression._units != "dimensionless":
            return expression  # Already dimensional - idempotent return

    # Extract dimensionality from expression or use provided
    dimensionality = target_dimensionality

    # Try to extract from UWQuantity
    from .function.quantities import UWQuantity
    if isinstance(expression, UWQuantity) and dimensionality is None:
        dimensionality = expression.dimensionality

    # Try to extract from UnitAwareArray
    from .utilities.unit_aware_array import UnitAwareArray
    if isinstance(expression, UnitAwareArray) and dimensionality is None:
        dimensionality = expression.dimensionality

    # Check if we have dimensionality
    if not dimensionality or dimensionality == {}:
        # No dimensionality - return as-is (already dimensional or truly dimensionless)
        if isinstance(expression, UWQuantity):
            return expression
        elif isinstance(expression, UnitAwareArray):
            return expression
        else:
            return expression

    # Get scale from model
    if not hasattr(model, "_fundamental_scales"):
        raise ValueError(
            "Cannot dimensionalise: model has no reference quantities. "
            "Use model.set_reference_quantities() first."
        )

    try:
        scale = model.get_scale_for_dimensionality(dimensionality)
    except ValueError as e:
        raise ValueError(f"Cannot compute scale for dimensionality {dimensionality}: {e}")

    # Apply scale based on expression type
    import numpy as np

    if isinstance(expression, UWQuantity):
        # Multiply dimensionless quantity by scale
        if hasattr(expression, '_pint_qty') and expression._pint_qty is not None:
            result_qty = expression._pint_qty * scale
            # Return UWQuantity with proper units
            # Note: UWQuantity doesn't store dimensionality, only value and units
            return UWQuantity(
                float(result_qty.magnitude),
                units=result_qty.units  # ✅ Pass Pint Unit, not string
            )
        else:
            # Plain value - multiply by scale
            result_qty = expression.value * scale
            return UWQuantity(
                float(result_qty.magnitude),
                units=result_qty.units  # ✅ Pass Pint Unit, not string
            )

    elif isinstance(expression, UnitAwareArray):
        # Multiply array by scale
        result_qty = expression.view(np.ndarray) * scale
        # Return UnitAwareArray with proper units
        # NOTE: UnitAwareArray doesn't store dimensionality, only units
        return UnitAwareArray(
            result_qty.magnitude,
            units=result_qty.units  # ✅ Pass Pint Unit, not string
        )

    elif isinstance(expression, (int, float, complex, np.ndarray)):
        # Plain number or array - multiply by scale
        result_qty = expression * scale
        if isinstance(expression, np.ndarray):
            # Return UnitAwareArray
            # NOTE: UnitAwareArray doesn't store dimensionality, only units
            return UnitAwareArray(
                result_qty.magnitude,
                units=result_qty.units  # ✅ Pass Pint Unit, not string
            )
        else:
            # Return UWQuantity
            # Note: UWQuantity doesn't store dimensionality, only value and units
            return UWQuantity(
                float(result_qty.magnitude),
                units=result_qty.units  # ✅ Pass Pint Unit, not string
            )

    else:
        raise TypeError(
            f"Cannot dimensionalise object of type {type(expression)}. "
            f"Must be UWQuantity, UnitAwareArray, or plain number/array."
        )


def simplify_units(expression) -> Any:
    """
    Simplify and cancel units in an expression.

    This function performs dimensional analysis to simplify unit expressions,
    canceling common factors and reducing to fundamental units.

    Parameters
    ----------
    expression :
        Expression with units to simplify

    Returns
    -------
    Expression with simplified units

    Examples
    --------
    >>> # Force per area = pressure
    >>> force_per_area = force / area  # N/m²
    >>> simplified = simplify_units(force_per_area)  # Pa
    """
    has_units, units, backend = _extract_units_info(expression)

    if not has_units:
        return expression

    # This would need backend-specific implementation
    # For now, return the original expression
    warnings.warn("Unit simplification not fully implemented")
    return expression


def create_quantity(value, units: Union[str, Any], backend: Optional[str] = None) -> Any:
    """
    Create a dimensional quantity from a value and units.

    .. deprecated:: 2026-07
        ``uw.quantity`` is THE quantity factory (maintainer decision D14):
        it returns a :class:`~underworld3.function.quantities.UWQuantity`,
        which composes with expressions and non-dimensionalisation. This
        function returns a raw Pint ``Quantity`` and will be removed after one
        deprecation cycle.

    Parameters
    ----------
    value :
        Numeric value or array
    units : str or units object
        Units specification (string or units object)
    backend : str, optional
        Backend to use ('pint' or 'sympy'), defaults to 'pint'

    Returns
    -------
    Dimensional quantity (raw Pint ``Quantity``)

    Examples
    --------
    >>> velocity_qty = create_quantity([1.0, 2.0], "m/s")
    >>> pressure_qty = create_quantity(101325, "Pa")
    """
    warnings.warn(
        "create_quantity is deprecated; use uw.quantity(value, units) — note "
        "it returns a UWQuantity rather than a raw Pint Quantity",
        DeprecationWarning, stacklevel=2)
    # backend parameter is deprecated - Pint is the only supported backend
    if backend is not None and backend.lower() != "pint":
        raise ValueError(f"Unknown backend: {backend}. Only 'pint' is supported.")

    return _get_pint_helper().create_quantity(value, units)


def convert_units(quantity, target_units: Union[str, Any]) -> Any:
    """
    Convert quantity to different units.

    This is the SINGLE SOURCE OF TRUTH for unit conversion in UW3.
    All .to() methods on unit-aware types should delegate to this function.

    Handles:
    - UWQuantity → returns new UWQuantity with converted value
    - UWexpression → returns new UWexpression with converted value
    - UnitAwareArray → returns new UnitAwareArray with converted values
    - Pint Quantity → returns converted Pint Quantity

    Parameters
    ----------
    quantity :
        Quantity to convert (UWQuantity, UWexpression, UnitAwareArray, Pint)
    target_units : str or pint.Unit
        Target units for conversion (str or Pint Unit)

    Returns
    -------
    Same type as input, converted to target units

    Raises
    ------
    DimensionalityError
        If units are not compatible for conversion
    NoUnitsError
        If quantity has no units

    Examples
    --------
    >>> velocity = uw.quantity(10, "m/s")
    >>> velocity_kmh = uw.convert_units(velocity, "km/h")
    >>> print(velocity_kmh)  # 36.0 [kilometer / hour]

    >>> radius = uw.expression("r", uw.quantity(6370, "km"))
    >>> radius_m = uw.convert_units(radius, "m")
    >>> print(radius_m.value)  # 6370000.0
    """
    from underworld3.scaling import units as ureg

    # Get current units info
    has_units_flag, current_units, backend = _extract_units_info(quantity)

    if not has_units_flag:
        raise NoUnitsError("Cannot convert quantity without units")

    # Parse target units if string
    if isinstance(target_units, str):
        target_pint_unit = ureg.parse_expression(target_units).units
    else:
        target_pint_unit = target_units

    # Check dimensional compatibility
    try:
        # Create test quantities to check compatibility
        test_current = 1.0 * current_units
        test_target = 1.0 * target_pint_unit
        # This will raise DimensionalityError if incompatible
        test_current.to(target_pint_unit)
    except Exception as e:
        raise DimensionalityError(f"Cannot convert {current_units} to {target_units}: {e}")

    # === Handle different input types ===

    # 1. UWQuantity - use its native .to() method
    from underworld3.function.quantities import UWQuantity
    if isinstance(quantity, UWQuantity):
        return quantity.to(target_units)

    # 2. UWexpression - convert the wrapped value, return new expression
    from underworld3.function.expressions import UWexpression
    if isinstance(quantity, UWexpression):
        # Get the wrapped value via _sym (Transparent Container Principle)
        wrapped = quantity._sym
        if isinstance(wrapped, UWQuantity):
            # Wraps a UWQuantity - convert it
            converted_qty = convert_units(wrapped, target_units)
            return UWexpression(
                quantity._given_name,
                converted_qty,
                quantity._description if hasattr(quantity, '_description') else None,
                _unique_name_generation=True
            )
        elif hasattr(quantity, 'value') and quantity.units is not None:
            # Has value and units - create converted quantity
            pint_qty = quantity.value * current_units
            converted_pint = pint_qty.to(target_pint_unit)
            converted_uwqty = UWQuantity(converted_pint.magnitude, converted_pint.units)
            return UWexpression(
                quantity._given_name,
                converted_uwqty,
                quantity._description if hasattr(quantity, '_description') else None,
                _unique_name_generation=True
            )
        else:
            # UWexpression wraps a symbolic expression (no numeric value)
            # Check if we can at least detect units from the expression
            detected_units = get_units(quantity)
            if detected_units is not None:
                raise TypeError(
                    f"Cannot convert symbolic expression '{quantity.name}' to different units.\n"
                    f"The expression has units '{detected_units}' but no numeric value to convert.\n"
                    f"Unit conversion requires a numeric value. Options:\n"
                    f"  1. Evaluate first: result = uw.function.evaluate({quantity.name}, coords)\n"
                    f"  2. For display purposes, units are already tracked via uw.get_units()"
                )
            else:
                raise NoUnitsError(
                    f"UWexpression '{quantity.name}' is dimensionless or has no detectable units."
                )

    # 3. UnitAwareArray - use its native .to() method
    from underworld3.utilities.unit_aware_array import UnitAwareArray
    if isinstance(quantity, UnitAwareArray):
        return quantity.to(target_units)

    # 4. Pint Quantity - convert directly
    if hasattr(quantity, 'to') and hasattr(quantity, 'magnitude'):
        return quantity.to(target_pint_unit)

    # 5. Raw SymPy expressions (Pow, Mul, Add, etc.) - return unchanged with warning
    import sympy
    if isinstance(quantity, sympy.Basic):
        warnings.warn(
            f"Unit conversion on SymPy {type(quantity).__name__} only affects display. "
            f"Use uw.get_units() to check units, uw.function.evaluate() preserves units."
        )
        return quantity

    # 6. Fallback: try to create UWQuantity and convert
    if hasattr(quantity, 'value'):
        value = quantity.value
        pint_qty = value * current_units
        converted_pint = pint_qty.to(target_pint_unit)
        return UWQuantity(converted_pint.magnitude, converted_pint.units)

    raise TypeError(f"Don't know how to convert {type(quantity)} to different units")


def to_base_units(quantity) -> Any:
    """
    Convert quantity to SI base units.

    This is a convenience function that converts any unit-aware quantity
    to its SI base unit representation.

    Parameters
    ----------
    quantity :
        Quantity to convert (UWQuantity, UWexpression, UnitAwareArray, Pint)

    Returns
    -------
    Same type as input, converted to SI base units

    Raises
    ------
    NoUnitsError
        If quantity has no units

    Examples
    --------
    >>> velocity = uw.quantity(36, "km/h")
    >>> velocity_si = uw.to_base_units(velocity)
    >>> print(velocity_si)  # 10.0 [meter / second]

    >>> radius = uw.expression("r", uw.quantity(6370, "km"))
    >>> radius_si = uw.to_base_units(radius)
    >>> print(radius_si.value)  # 6370000.0
    """
    from underworld3.scaling import units as ureg

    # Get current units info
    has_units_flag, current_units, backend = _extract_units_info(quantity)

    if not has_units_flag:
        raise NoUnitsError("Cannot convert quantity without units to base units")

    # === Handle different input types ===

    # 1. UWQuantity - use its native .to_base_units() method
    from underworld3.function.quantities import UWQuantity
    if isinstance(quantity, UWQuantity):
        return quantity.to_base_units()

    # 2. UWexpression - convert the wrapped value
    from underworld3.function.expressions import UWexpression
    if isinstance(quantity, UWexpression):
        # Get the wrapped value via _sym (Transparent Container Principle)
        wrapped = quantity._sym
        if isinstance(wrapped, UWQuantity):
            converted_qty = to_base_units(wrapped)
            return UWexpression(
                quantity._given_name,
                converted_qty,
                quantity._description if hasattr(quantity, '_description') else None,
                _unique_name_generation=True
            )
        elif hasattr(quantity, 'value') and quantity.units is not None:
            pint_qty = quantity.value * current_units
            converted_pint = pint_qty.to_base_units()
            converted_uwqty = UWQuantity(converted_pint.magnitude, converted_pint.units)
            return UWexpression(
                quantity._given_name,
                converted_uwqty,
                quantity._description if hasattr(quantity, '_description') else None,
                _unique_name_generation=True
            )
        else:
            raise NoUnitsError(f"UWexpression {quantity.name} has no convertible units")

    # 3. UnitAwareArray - convert via Pint
    from underworld3.utilities.unit_aware_array import UnitAwareArray
    if isinstance(quantity, UnitAwareArray):
        import numpy as np
        pint_qty = ureg.Quantity(quantity.view(np.ndarray), quantity.units)
        converted = pint_qty.to_base_units()
        return UnitAwareArray(converted.magnitude, units=str(converted.units))

    # 4. Pint Quantity - convert directly
    if hasattr(quantity, 'to_base_units'):
        return quantity.to_base_units()

    # 5. Raw SymPy expressions (Pow, Mul, Add, etc.) - wrap and convert
    import sympy
    if isinstance(quantity, sympy.Basic):
        # For composite SymPy expressions, we can't convert in place.
        # Return the expression unchanged - it preserves units through evaluation.
        # This follows the design principle: unit conversion on composite expressions
        # only changes the display, not the expression tree.
        warnings.warn(
            f"Unit conversion on SymPy {type(quantity).__name__} only affects display. "
            f"Use uw.get_units() to check units, uw.function.evaluate() preserves units."
        )
        return quantity

    raise TypeError(f"Don't know how to convert {type(quantity)} to base units")


def to_reduced_units(quantity) -> Any:
    """
    Simplify units by canceling common factors.

    This is useful for complex unit expressions like (kg * m / s²) / (kg / m³)
    which would simplify to m⁴ / s².

    Parameters
    ----------
    quantity :
        Quantity to simplify (UWQuantity, UWexpression, UnitAwareArray, Pint)

    Returns
    -------
    Same type as input, with simplified units

    Raises
    ------
    NoUnitsError
        If quantity has no units

    Examples
    --------
    >>> force = uw.quantity(100, "kg*m/s**2")
    >>> force_simplified = uw.to_reduced_units(force)
    >>> print(force_simplified)  # 100.0 [newton]
    """
    from underworld3.scaling import units as ureg

    # Get current units info
    has_units_flag, current_units, backend = _extract_units_info(quantity)

    if not has_units_flag:
        raise NoUnitsError("Cannot simplify quantity without units")

    # === Handle different input types ===

    # 1. UWQuantity - use its native .to_reduced_units() method
    from underworld3.function.quantities import UWQuantity
    if isinstance(quantity, UWQuantity):
        return quantity.to_reduced_units()

    # 2. UWexpression - convert the wrapped value
    from underworld3.function.expressions import UWexpression
    if isinstance(quantity, UWexpression):
        # Get the wrapped value via _sym (Transparent Container Principle)
        wrapped = quantity._sym
        if isinstance(wrapped, UWQuantity):
            converted_qty = to_reduced_units(wrapped)
            return UWexpression(
                quantity._given_name,
                converted_qty,
                quantity._description if hasattr(quantity, '_description') else None,
                _unique_name_generation=True
            )
        elif hasattr(quantity, 'value') and quantity.units is not None:
            pint_qty = quantity.value * current_units
            converted_pint = pint_qty.to_reduced_units()
            converted_uwqty = UWQuantity(converted_pint.magnitude, converted_pint.units)
            return UWexpression(
                quantity._given_name,
                converted_uwqty,
                quantity._description if hasattr(quantity, '_description') else None,
                _unique_name_generation=True
            )
        else:
            raise NoUnitsError(f"UWexpression {quantity.name} has no convertible units")

    # 3. UnitAwareArray - convert via Pint
    from underworld3.utilities.unit_aware_array import UnitAwareArray
    if isinstance(quantity, UnitAwareArray):
        import numpy as np
        pint_qty = ureg.Quantity(quantity.view(np.ndarray), quantity.units)
        converted = pint_qty.to_reduced_units()
        return UnitAwareArray(converted.magnitude, units=str(converted.units))

    # 4. Pint Quantity - convert directly
    if hasattr(quantity, 'to_reduced_units'):
        return quantity.to_reduced_units()

    # 5. Raw SymPy expressions (Pow, Mul, Add, etc.) - return unchanged with warning
    import sympy
    if isinstance(quantity, sympy.Basic):
        warnings.warn(
            f"Unit simplification on SymPy {type(quantity).__name__} only affects display. "
            f"Use uw.get_units() to check units, uw.function.evaluate() preserves units."
        )
        return quantity

    raise TypeError(f"Don't know how to simplify {type(quantity)} units")


def to_compact(quantity) -> Any:
    """
    Convert quantity to most human-readable unit representation.

    This automatically chooses unit prefixes (kilo, mega, micro, etc.)
    to make the number more readable. For example, 0.001 km becomes 1 m.

    Parameters
    ----------
    quantity :
        Quantity to make compact (UWQuantity, UWexpression, UnitAwareArray, Pint)

    Returns
    -------
    Same type as input, with compact units

    Raises
    ------
    NoUnitsError
        If quantity has no units

    Examples
    --------
    >>> length = uw.quantity(0.001, "km")
    >>> length_compact = uw.to_compact(length)
    >>> print(length_compact)  # 1.0 [meter]

    >>> big_length = uw.quantity(1e9, "m")
    >>> big_compact = uw.to_compact(big_length)
    >>> print(big_compact)  # 1.0 [gigameter]
    """
    from underworld3.scaling import units as ureg

    # Get current units info
    has_units_flag, current_units, backend = _extract_units_info(quantity)

    if not has_units_flag:
        raise NoUnitsError("Cannot compact quantity without units")

    # === Handle different input types ===

    # 1. UWQuantity - use its native .to_compact() method
    from underworld3.function.quantities import UWQuantity
    if isinstance(quantity, UWQuantity):
        return quantity.to_compact()

    # 2. UWexpression - convert the wrapped value
    from underworld3.function.expressions import UWexpression
    if isinstance(quantity, UWexpression):
        # Get the wrapped value via _sym (Transparent Container Principle)
        wrapped = quantity._sym
        if isinstance(wrapped, UWQuantity):
            converted_qty = to_compact(wrapped)
            return UWexpression(
                quantity._given_name,
                converted_qty,
                quantity._description if hasattr(quantity, '_description') else None,
                _unique_name_generation=True
            )
        elif hasattr(quantity, 'value') and quantity.units is not None:
            pint_qty = quantity.value * current_units
            converted_pint = pint_qty.to_compact()
            converted_uwqty = UWQuantity(converted_pint.magnitude, converted_pint.units)
            return UWexpression(
                quantity._given_name,
                converted_uwqty,
                quantity._description if hasattr(quantity, '_description') else None,
                _unique_name_generation=True
            )
        else:
            raise NoUnitsError(f"UWexpression {quantity.name} has no convertible units")

    # 3. UnitAwareArray - convert via Pint
    from underworld3.utilities.unit_aware_array import UnitAwareArray
    if isinstance(quantity, UnitAwareArray):
        import numpy as np
        pint_qty = ureg.Quantity(quantity.view(np.ndarray), quantity.units)
        converted = pint_qty.to_compact()
        return UnitAwareArray(converted.magnitude, units=str(converted.units))

    # 4. Pint Quantity - convert directly
    if hasattr(quantity, 'to_compact'):
        return quantity.to_compact()

    # 5. Raw SymPy expressions (Pow, Mul, Add, etc.) - return unchanged with warning
    import sympy
    if isinstance(quantity, sympy.Basic):
        warnings.warn(
            f"Unit compaction on SymPy {type(quantity).__name__} only affects display. "
            f"Use uw.get_units() to check units, uw.function.evaluate() preserves units."
        )
        return quantity

    raise TypeError(f"Don't know how to compact {type(quantity)} units")


def get_scaling_coefficients() -> Dict[str, Any]:
    """
    Get the current scaling coefficients used for non-dimensionalisation.

    Returns
    -------
    dict
        Dictionary of scaling coefficients for fundamental dimensions

    Examples
    --------
    >>> coeffs = get_scaling_coefficients()
    >>> print(coeffs['[length]'])  # 1.0 meter
    >>> print(coeffs['[time]'])    # 1.0 year
    """
    # Use the existing scaling module
    import underworld3.scaling as scaling

    return scaling.get_coefficients()


def set_scaling_coefficients(coefficients: Dict[str, Any]) -> None:
    """
    Set custom scaling coefficients for non-dimensionalisation.

    Parameters
    ----------
    coefficients : dict
        Dictionary mapping dimension names to scaling quantities

    Examples
    --------
    >>> coeffs = get_scaling_coefficients()
    >>> coeffs['[length]'] = create_quantity(1000, "km")  # Geological scale
    >>> coeffs['[time]'] = create_quantity(1e6, "year")   # Geological time
    >>> set_scaling_coefficients(coeffs)
    """
    # This would need to update the scaling module's global coefficients
    warnings.warn("Setting custom scaling coefficients not implemented")


# Convenience functions for common operations
def is_dimensionless(expression) -> bool:
    """Check if expression is dimensionless."""
    return get_dimensionality(expression) is None


def has_units(expression) -> bool:
    """Check if expression has units."""
    return _extract_units_info(expression)[0]


def same_units(expr1, expr2) -> bool:
    """Check if two expressions have the same units."""
    try:
        return check_units_consistency(expr1, expr2)
    except (DimensionalityError, NoUnitsError):
        return False


def is_velocity(expression) -> bool:
    """Check if expression has velocity dimensions [length]/[time]."""
    dims = get_dimensionality(expression)
    if dims is None:
        return False
    # This would need backend-specific dimensionality checking
    # For now, check string representation
    return "[length]" in str(dims) and "[time]" in str(dims)


def is_pressure(expression) -> bool:
    """Check if expression has pressure dimensions [mass]/([length]⋅[time]²)."""
    dims = get_dimensionality(expression)
    if dims is None:
        return False
    # This would need backend-specific dimensionality checking
    return "[mass]" in str(dims) and "[length]" in str(dims) and "[time]" in str(dims)


# High-level validation functions
def validate_expression_units(expression, expected_units: Union[str, Any]) -> bool:
    """
    Validate that an expression has the expected units.

    Parameters
    ----------
    expression :
        Expression to validate
    expected_units : str or units object
        Expected units (string or units object)

    Returns
    -------
    bool
        True if units match, False otherwise

    Raises
    ------
    NoUnitsError
        If expression has no units but units are expected
    """
    has_units_flag, actual_units, backend = _extract_units_info(expression)

    if not has_units_flag:
        raise NoUnitsError("Expression has no units but units were expected")

    expected_quantity = backend.create_quantity(1.0, expected_units)
    actual_quantity = backend.create_quantity(1.0, actual_units)

    return backend.check_dimensionality(actual_quantity, expected_quantity)


def assert_dimensionality(
    value,
    expected_dimensionality: str,
    value_name: str = "value",
    allow_dimensionless: bool = True,
    strict: bool = False
) -> None:
    """
    Assert that a value has the expected dimensionality.

    This is a general type-safety gatekeeper that validates physical dimensionality
    at various points in the code. Complements get_dimensionality() by providing
    enforcement rather than just inspection.

    Parameters
    ----------
    value :
        The value to validate (quantity, expression, variable, array, etc.)
    expected_dimensionality : str
        Expected dimensionality as a string

        - Specific dimensionality: "[length]", "[length]/[time]", "[mass]*[length]/[time]**2"
        - Dimensionless: "dimensionless" or ""
    value_name : str, default="value"
        Name of the value being validated (for error messages)
    allow_dimensionless : bool, default=True
        If True, accept dimensionless values even when dimensional
        expected (default: True, as dimensionless is valid for solver operations)
    strict : bool, default=False
        If True, raise error on dimensionless when dimensional expected
        (default: False, overrides allow_dimensionless)

    Raises
    ------
    DimensionalityError
        If dimensionality doesn't match expected
    NoUnitsError
        If strict=True and value is dimensionless when dimensional expected

    Examples
    --------
    >>> # Validate coordinates have length dimensionality
    >>> coords = mesh.X.coords
    >>> assert_dimensionality(coords, "[length]", "coordinates")

    >>> # Validate velocity has correct dimensionality
    >>> velocity = uw.discretisation.MeshVariable("v", mesh, 2, units="m/s")
    >>> assert_dimensionality(velocity, "[length]/[time]", "velocity")

    >>> # Validate pressure
    >>> pressure = uw.quantity(1e5, "Pa")
    >>> assert_dimensionality(pressure, "[mass]/([length]*[time]**2)", "pressure")

    >>> # Accept dimensionless when dimensional expected (default)
    >>> dimensionless_coords = np.array([[0, 1], [1, 1]])
    >>> assert_dimensionality(dimensionless_coords, "[length]", "coords")  # OK

    >>> # Strict mode: reject dimensionless when dimensional expected
    >>> assert_dimensionality(
    ...     dimensionless_coords, "[length]", "coords", strict=True
    ... )  # Raises NoUnitsError
    """
    # Check if value has units
    has_units_flag, actual_units, backend = _extract_units_info(value)

    # Handle dimensionless values
    if not has_units_flag:
        # Dimensionless value encountered
        if expected_dimensionality in ("dimensionless", ""):
            # Expected dimensionless, got dimensionless - OK
            return

        # Expected dimensional, got dimensionless
        if strict:
            # Strict mode: reject dimensionless
            raise NoUnitsError(
                f"{value_name} is dimensionless but expected dimensionality '{expected_dimensionality}'. "
                f"In strict mode, dimensionless values are not accepted when dimensional expected."
            )
        elif allow_dimensionless:
            # Permissive mode: accept dimensionless (valid for solver operations)
            return
        else:
            # allow_dimensionless=False: reject
            raise NoUnitsError(
                f"{value_name} is dimensionless but expected dimensionality '{expected_dimensionality}'."
            )

    # Value has units - check dimensionality
    if expected_dimensionality in ("dimensionless", ""):
        # Expected dimensionless, got dimensional - error
        raise DimensionalityError(
            f"{value_name} has units '{actual_units}' but expected dimensionless value."
        )

    # Create reference quantity for expected dimensionality
    try:
        # Map common dimensionality strings to example units
        dimensionality_to_units = {
            "[length]": "meter",
            "[time]": "second",
            "[mass]": "kilogram",
            "[temperature]": "kelvin",
            "[length]/[time]": "meter/second",
            "[mass]/([length]*[time]**2)": "pascal",  # pressure
            "[mass]*[length]**2/[time]**2": "joule",  # energy
            "[mass]*[length]**2/[time]**3": "watt",   # power
        }

        # Try to get example units for this dimensionality
        example_units = dimensionality_to_units.get(expected_dimensionality, None)

        if example_units is None:
            # Try to parse the dimensionality string directly as units
            # This handles custom cases like "[mass]*[length]/[time]**2"
            # We'll just use the backend's create_quantity which should handle it
            warnings.warn(
                f"Unknown dimensionality pattern '{expected_dimensionality}', attempting direct parse",
                UserWarning
            )
            example_units = expected_dimensionality.replace("[", "").replace("]", "")

        expected_quantity = backend.create_quantity(1.0, example_units)
        actual_quantity = backend.create_quantity(1.0, actual_units)

        # Check dimensionality match
        if not backend.check_dimensionality(actual_quantity, expected_quantity):
            raise DimensionalityError(
                f"{value_name} has dimensionality '{actual_units}' but expected '{expected_dimensionality}'. "
                f"Got units '{actual_units}' which don't match the expected physical dimension."
            )

    except Exception as e:
        if isinstance(e, (DimensionalityError, NoUnitsError)):
            raise
        # If we can't check dimensionality, warn but don't fail
        warnings.warn(
            f"Could not validate dimensionality for {value_name} with units '{actual_units}': {e}",
            UserWarning
        )


def validate_coordinates_dimensionality(coords) -> None:
    """
    Validate that coordinates have length dimensionality [L].

    This function checks that the provided coordinates are either dimensionless
    (which is valid for solver operations) or have length dimensionality. It will
    raise an error if coordinates have the wrong dimensionality (e.g., time,
    temperature, velocity).

    Parameters
    ----------
    coords :
        Coordinate array to validate

    Raises
    ------
    DimensionalityError
        If coordinates have units but not length dimensionality

    Examples
    --------
    >>> # Valid: dimensionless coords (for solvers)
    >>> validate_coordinates_dimensionality(np.array([[0, 1], [1, 1]]))

    >>> # Valid: coords with length units
    >>> coords = uw.function.UnitAwareArray([[0, 1000], [1000, 1000]], units="meter")
    >>> validate_coordinates_dimensionality(coords)

    >>> # Invalid: coords with time units (would raise error)
    >>> time_coords = uw.quantity(5.0, "second")
    >>> validate_coordinates_dimensionality(time_coords)  # Raises DimensionalityError
    """
    # Check if coords have units
    has_units_flag, actual_units, backend = _extract_units_info(coords)

    if not has_units_flag:
        # Dimensionless is valid - solver space uses dimensionless coords
        return

    # Check that units have length dimensionality [L]
    try:
        length_ref = backend.create_quantity(1.0, "meter")
        coord_quantity = backend.create_quantity(1.0, actual_units)

        if not backend.check_dimensionality(coord_quantity, length_ref):
            raise DimensionalityError(
                f"Coordinates must have length dimensionality [L], but got '{actual_units}'. "
                f"Coordinates should be positions in space (e.g., meters, kilometers), "
                f"not other physical quantities like time, temperature, or velocity."
            )
    except Exception as e:
        if isinstance(e, DimensionalityError):
            raise
        # If we can't check dimensionality, warn but don't fail
        warnings.warn(
            f"Could not validate coordinate dimensionality for units '{actual_units}': {e}",
            UserWarning
        )


def enforce_units_consistency(*expressions) -> None:
    """
    Enforce units consistency, raising an error if inconsistent.

    Parameters
    ----------
    *expressions :
        Expressions that must have consistent units

    Raises
    ------
    DimensionalityError
        If units are inconsistent
    NoUnitsError
        If some have units and others don't
    """
    check_units_consistency(*expressions)  # This already raises appropriate errors


# Note: derivative_units() function has been removed (2025-10-16)
# Natural Pint arithmetic now works directly:
#   gradT_units = temperature.units / mesh.units
# This returns a pint.Unit object that can be used directly


def require_units_if_active(
    value,
    name: str,
    expected_dimensionality: str = None,
    default_unit: str = None,
) -> float:
    """
    Validate input and return nondimensional value when units are active.

    This is a gatekeeper function for mesh creation and similar contexts where:
    - When Model with units is active: inputs MUST have units (enforces explicitness)
    - When no units active: raw numbers are accepted

    This prevents ambiguity in dimensional problems where a raw number like `400`
    could mean meters, kilometers, or a nondimensional value.

    Parameters
    ----------
    value :
        Input value (quantity, expression, or raw number)
    name : str
        Parameter name for error messages (e.g., "depth_max")
    expected_dimensionality : str, optional
        Expected dimensionality string (e.g., "[length]")
        If provided, validates the input has correct dimensionality.
    default_unit : str, optional
        Default unit to assume for raw values when units not active.
        Only used for documentation in error messages.

    Returns
    -------
    float
        Nondimensional value (divided by appropriate reference scale)

    Raises
    ------
    ValueError
        If units are active but value has no units
    DimensionalityError
        If value has wrong dimensionality

    Examples
    --------
    >>> # With units active - requires quantity
    >>> model = uw.Model()
    >>> model.set_reference_quantities(length=uw.quantity(1000, "km"), ...)
    >>> depth = require_units_if_active(
    ...     uw.quantity(400, "km"),
    ...     "depth_max",
    ...     expected_dimensionality="[length]"
    ... )
    >>> depth  # Returns 0.4 (400 km / 1000 km reference)

    >>> # Without units - raw numbers accepted
    >>> depth = require_units_if_active(400, "depth_max")
    >>> depth  # Returns 400 (unchanged)

    >>> # Error case - units active but raw number provided
    >>> model.set_reference_quantities(...)
    >>> require_units_if_active(400, "depth_max")  # Raises ValueError
    """
    import underworld3 as uw

    model = uw.get_default_model()
    units_active = model is not None and model.has_units()

    # Check if value has units
    value_has_units = has_units(value)

    if units_active:
        # Units are active - require units on input
        if not value_has_units:
            unit_hint = f" (e.g., uw.quantity({value}, '{default_unit}'))" if default_unit else ""
            raise ValueError(
                f"'{name}' must have units when Model is active.\n"
                f"Got raw value: {value}\n"
                f"Use uw.quantity() to specify units{unit_hint}.\n"
                f"\n"
                f"When units are active, explicit units prevent ambiguity:\n"
                f"  - Is {value} in meters, kilometers, or nondimensional?\n"
                f"  - The units system needs to know to scale correctly."
            )

        # Validate dimensionality if specified
        if expected_dimensionality is not None:
            assert_dimensionality(
                value,
                expected_dimensionality,
                value_name=name,
                allow_dimensionless=False,
                strict=True,
            )

        # Return nondimensional value
        return non_dimensionalise(value, model)

    else:
        # No units active - accept raw numbers or extract from quantities
        if value_has_units:
            # Has units but system not active - extract magnitude
            if hasattr(value, "magnitude"):
                return float(value.magnitude)
            elif hasattr(value, "value"):
                return float(value.value)
            else:
                return float(value)
        else:
            # Raw number - return as-is
            return float(value)


def convert_angle_to_degrees(value, name: str = "angle") -> float:
    """
    Convert an angle value to degrees.

    Accepts:
    - Raw numbers: assumed to be degrees
    - Quantities with degree units: extracted as degrees
    - Quantities with radian units: converted to degrees

    Parameters
    ----------
    value :
        Angle value (quantity or raw number)
    name : str, default="angle"
        Parameter name for error messages

    Returns
    -------
    float
        Angle in degrees

    Examples
    --------
    >>> convert_angle_to_degrees(45)  # Raw number → 45 degrees
    >>> convert_angle_to_degrees(uw.quantity(45, "degree"))  # → 45
    >>> convert_angle_to_degrees(uw.quantity(np.pi/4, "radian"))  # → 45
    """
    if not has_units(value):
        # Raw number - assume degrees (conventional for geographic)
        return float(value)

    # Has units - convert to degrees
    if hasattr(value, "to"):
        # pint-style quantity
        try:
            return float(value.to("degree").magnitude)
        except Exception:
            pass

    if hasattr(value, "_pint_qty"):
        # UWQuantity with pint backend
        try:
            return float(value._pint_qty.to("degree").magnitude)
        except Exception:
            pass

    if hasattr(value, "magnitude"):
        # Fallback - assume it's already in degrees
        return float(value.magnitude)
    elif hasattr(value, "value"):
        return float(value.value)

    return float(value)
