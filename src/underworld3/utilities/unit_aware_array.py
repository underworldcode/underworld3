# underworld3/utilities/unit_aware_array.py
"""
Unit-Aware NDArray: Integration of units system with NDArray_With_Callback

This module provides UnitAwareArray, which extends NDArray_With_Callback with
comprehensive unit tracking and conversion capabilities.

Key Features:
- Automatic unit tracking for all array operations
- Unit compatibility checking for arithmetic operations
- Seamless integration with existing unit conversion utilities
- Preservation of callback functionality from NDArray_With_Callback
- Automatic conversion in mixed-unit operations when appropriate
- MPI-aware global reduction operations with unit preservation
  (global_max, global_min, global_sum, global_mean, global_var, global_std,
   global_norm, global_size, global_rms)
"""

import builtins as _builtins
import numpy as np
from typing import Optional, Union, Any, Dict, List
from .nd_array_callback import NDArray_With_Callback
from ..function.unit_conversion import (
    has_units,
    detect_quantity_units,
    convert_quantity_units,
    add_units,
    convert_array_units,
)
# NOTE: get_units has been moved to units module
from ..units import get_units


_HANDLED_UFUNCS = frozenset({
    "matmul",
    "sqrt", "cbrt", "square", "reciprocal", "power",
    "absolute", "fabs", "negative", "positive",
    "hypot", "maximum", "minimum", "fmax", "fmin", "remainder", "fmod", "floor_divide",
    "divmod",
    "equal", "not_equal", "less", "less_equal", "greater", "greater_equal",
    "exp", "exp2", "expm1", "log", "log2", "log10", "log1p",
    "sin", "cos", "tan", "arcsin", "arccos", "arctan",
    "sinh", "cosh", "tanh", "arcsinh", "arccosh", "arctanh"})

# arithmetic ufuncs: np.add(a, b), np.multiply(a, b, out=a), a *= b ... give
# what the operator gives. The operators compute on plain views, so they do
# not come back here
_ARITHMETIC_UFUNCS = {"add": "add", "subtract": "sub", "multiply": "mul",
                       "divide": "truediv", "true_divide": "truediv"}


def _units_to_the_power(units, p, _cache={}):
    """``units ** p`` as a pint Unit, cached per (units, p): pint's arithmetic
    dominated the cost of a ufunc on a small array. Raises as pint does for an
    offset unit (nothing is cached then)."""
    key = (units, p)
    result = _cache.get(key)
    if result is None:
        result = ((1 * units) ** p).units
        _cache[key] = result
    return result


class UnitAwareArray(NDArray_With_Callback):
    """A numpy ndarray subclass that combines callback functionality with unit awareness.

    Extends ``NDArray_With_Callback`` to provide automatic unit tracking,
    compatibility checking, and integration with the UW3 unit conversion system.

    Operations preserve dimensional consistency: compatible units are added,
    incompatible units raise errors, and multiplication combines units.

    **Global Reduction Operations (MPI-aware, unit-preserving)**:

    - ``global_max()`` -> UWQuantity (same units as array)
    - ``global_min()`` -> UWQuantity (same units as array)
    - ``global_sum()`` -> UWQuantity (same units as array)
    - ``global_mean()`` -> UWQuantity (same units as array)
    - ``global_size()`` -> int (count, no units)
    - ``global_norm()`` -> UWQuantity (same units as array)
    - ``global_rms()`` -> UWQuantity (same units as array)
    - ``global_var()`` -> UWQuantity (units squared)
    - ``global_std()`` -> UWQuantity (same units as array)

    Tensor arrays (ndim > 2) raise NotImplementedError for global reductions.
    Use component-wise operations or slice the array for tensors.

    Inherits the callback mechanism from ``NDArray_With_Callback``, enabling it
    to work with any storage backend (PETSc, pyvista, etc.) by changing only
    the callback. Provides consistent ``.units``, ``.magnitude``, and unit-aware
    arithmetic regardless of underlying storage.
    """

    def __new__(
        cls,
        input_array=None,
        units=None,
        owner=None,
        callback=None,
        unit_checking=True,
        auto_convert=True,
        **kwargs,
    ):
        """
        Create new UnitAwareArray instance.

        Parameters
        ----------
        input_array : array-like, optional
            Input data to create array from
        units : str or UWQuantity, optional
            Units for this array (e.g., "m", "m/s", "kg")
        owner : object, optional
            The object that owns this array (stored as weak reference)
        callback : callable, optional
            Initial callback function to register
        unit_checking : bool, optional
            If True, enforce unit compatibility in operations (default True)
        auto_convert : bool, optional
            If True, automatically convert compatible units (default True)
        **kwargs : dict
            Additional arguments passed to NDArray_With_Callback
        """
        # Create the NDArray_With_Callback instance
        obj = super().__new__(cls, input_array, owner, callback, **kwargs)

        # Initialize unit tracking
        obj._units = None
        obj._unit_checking = unit_checking
        obj._auto_convert = auto_convert
        obj._original_units = units  # Store original for reference

        # Set units if provided
        if units is not None:
            obj._set_units(units)

        return obj

    def __array_finalize__(self, obj):
        """Called whenever the system allocates a new array from this template."""
        # Call parent finalize first
        super().__array_finalize__(obj)

        if obj is None:
            return

        # Copy unit information from parent array
        self._units = getattr(obj, "_units", None)
        self._unit_checking = getattr(obj, "_unit_checking", True)
        self._auto_convert = getattr(obj, "_auto_convert", True)
        self._original_units = getattr(obj, "_original_units", None)

    def _set_units(self, units):
        """
        Internal method to set units for this array.

        Parameters
        ----------
        units : str, Pint Unit, or UWQuantity
            Units specification
        """
        from underworld3.scaling import units as ureg

        if isinstance(units, str):
            # Parse string to Pint Unit (POLICY: store Pint Units, not strings)
            try:
                self._units = ureg.parse_expression(units).units  # ✅ Pint Unit
            except Exception as e:
                raise ValueError(f"Invalid units '{units}': {e}")
        elif hasattr(units, 'dimensionality'):
            # Already a Pint Unit object - store directly
            self._units = units  # ✅ Pint Unit
        elif has_units(units):
            # Extract units from UWQuantity or similar
            extracted_units = get_units(units)
            if extracted_units is not None:
                self._units = extracted_units  # ✅ Should be Pint Unit
            else:
                # Fallback: Parse as string
                self._units = ureg.parse_expression(str(units)).units  # ✅ Pint Unit
        else:
            # Unknown type - try to parse as string
            self._units = ureg.parse_expression(str(units)).units  # ✅ Pint Unit

    @property
    def units(self):
        """Get the units of this array."""
        return self._units

    @property
    def has_units(self):
        """Check if this array has units."""
        return self._units is not None

    @property
    def dimensionality(self):
        """Get the dimensionality of this array."""
        if not self.has_units:
            return None
        # Use Pint directly to get dimensionality
        from underworld3.scaling import units as ureg
        try:
            quantity = 1.0 * ureg(self._units) if isinstance(self._units, str) else 1.0 * self._units
            return quantity.dimensionality
        except Exception:
            return None

    @property
    def unit_checking(self):
        """Check if unit compatibility checking is enabled."""
        return self._unit_checking

    @unit_checking.setter
    def unit_checking(self, value):
        """Enable/disable unit compatibility checking."""
        self._unit_checking = bool(value)

    @property
    def auto_convert(self):
        """Check if automatic unit conversion is enabled."""
        return self._auto_convert

    @auto_convert.setter
    def auto_convert(self, value):
        """Enable/disable automatic unit conversion."""
        self._auto_convert = bool(value)

    @property
    def magnitude(self):
        """
        Get the numerical values without units (like Pint's .magnitude).

        This returns a plain numpy array view of the data, stripping units.
        Useful when you need raw numerical values for dimensionless calculations.

        Returns
        -------
        np.ndarray
            Plain numpy array without unit tracking

        Examples
        --------
        >>> coords = mesh.X.coords  # UnitAwareArray with units="km"
        >>> x, y = coords[:, 0].magnitude, coords[:, 1].magnitude  # Plain arrays
        >>> temperature.array[:, 0, 0] = 300 + 2.6 * y  # Works - no units
        """
        # Use numpy's asarray to get a plain numpy array
        # This avoids our overridden view() method which preserves units
        return np.asarray(self)

    def to(self, target_units):
        """
        Convert this array to different units.

        Provides a unified interface matching Pint's `.to()` pattern.

        Parameters
        ----------
        target_units : str
            Target units to convert to

        Returns
        -------
        UnitAwareArray
            New array with converted values and target units

        Examples
        --------
        >>> coords = UnitAwareArray([1, 2, 3], units='km')
        >>> coords_m = coords.to('m')  # Convert to meters
        >>> print(coords_m)
        [1000. 2000. 3000.] [meter]
        """
        if not self.has_units:
            raise ValueError("Cannot convert units - array has no units")

        # Use Pint directly for more reliable conversion
        try:
            import underworld3 as uw

            # Get the unit registry from UW3's scaling module
            ureg = uw.scaling.units

            # Create Pint quantities using the registry
            source_quantity = ureg.Quantity(self.view(np.ndarray), self._units)
            target_quantity = source_quantity.to(target_units)

            # Create new UnitAwareArray with converted values
            return UnitAwareArray(
                target_quantity.magnitude,
                units=str(target_quantity.units),
                unit_checking=self._unit_checking,
                auto_convert=self._auto_convert,
            )

        except Exception as e:
            raise ValueError(f"Unit conversion failed: {e}")

    def _check_unit_compatibility(self, other, operation="operation"):
        """
        Check unit compatibility with another array or value.

        Parameters
        ----------
        other : array-like or scalar
            Other operand to check compatibility with
        operation : str
            Name of operation for error messages

        Returns
        -------
        tuple
            (compatible: bool, converted_other: array-like, result_units: str)
        """
        if not self._unit_checking:
            return True, other, self._units

        # Handle scalar values (dimensionless)
        if np.isscalar(other):
            # a plain 0 is zero in any unit, as elsewhere (#1339): 0 - a is -a
            if operation in ["add", "subtract"] and self.has_units and other != 0:
                raise ValueError(
                    f"Cannot {operation} dimensionless scalar {other} "
                    f"to array with units '{self._units}'. "
                    f"Use array.to_units('dimensionless') or multiply by appropriate units."
                )
            return True, other, self._units

        # Initialize other_units to None
        other_units = None

        # Check if other has units
        if hasattr(other, "units"):
            # Could be UnitAwareArray, Pint Quantity, or UWQuantity
            other_units_obj = other.units
            # Convert to string if it's a Pint Unit object. An array without
            # units has units None, not the unit "None" (#1333: a
            # product of two arrays without units raised)
            if other_units_obj is None:
                other_units = None
            elif hasattr(other_units_obj, "__str__") and not isinstance(other_units_obj, str):
                other_units = str(other_units_obj)
            else:
                other_units = other_units_obj

            # If it's a Pint Quantity or UWQuantity, extract the magnitude for operations
            if hasattr(other, "magnitude"):
                # For addition/subtraction, we need the actual value
                # For multiplication/division, this will be handled later
                if operation in ["add", "subtract"]:
                    # Extract scalar value for arithmetic
                    other = (
                        float(other.magnitude)
                        if np.isscalar(other.magnitude)
                        else np.asarray(other.magnitude)
                    )
        elif hasattr(other, "_units"):
            other_units = other._units
        elif has_units(other):
            other_units = get_units(other)

        # Both have no units - compatible
        if not self.has_units and other_units is None:
            return True, other, None

        # One has units, other doesn't - check operation type
        if self.has_units and other_units is None:
            if operation in ["add", "subtract"]:
                raise ValueError(
                    f"Cannot {operation} array with units '{self._units}' "
                    f"and dimensionless array. Convert to same unit system first."
                )
            return True, other, self._units

        if not self.has_units and other_units is not None:
            if operation in ["add", "subtract"]:
                raise ValueError(
                    f"Cannot {operation} dimensionless array "
                    f"and array with units '{other_units}'. Convert to same unit system first."
                )
            if operation == "divide":
                # a plain array over one in m is in 1/m (#1333)
                from underworld3.scaling import units as ureg
                return True, other, (1 / ureg.Quantity(1.0, other_units)).units
            return True, other, other_units

        # Both have units - check compatibility. The same units are the result
        # of a sum, not of a product or a quotient: m * m is m**2 and m / m is
        # dimensionless, which the unit algebra below gives (#1333).
        if self._units == other_units and operation not in ("multiply", "divide"):
            return True, other, self._units

        # Different units - try conversion if auto_convert enabled
        if self._auto_convert and operation in ["add", "subtract"]:
            try:
                # Try to convert other to self's units
                if hasattr(other, "to_units"):
                    converted_other = other.to_units(self._units)
                    return True, converted_other, self._units
                else:
                    # Convert using Pint directly for more reliable conversion
                    import underworld3 as uw

                    ureg = uw.scaling.units

                    # Create Pint quantities and convert
                    other_quantity = ureg.Quantity(np.asarray(other), other_units)
                    converted_quantity = other_quantity.to(self._units)

                    return True, converted_quantity.magnitude, self._units

            except Exception:
                # Conversion failed - incompatible units
                pass

        # Handle multiplication/division - use Pint for proper unit algebra
        if operation in ["multiply", "divide"]:
            try:
                import underworld3 as uw

                ureg = uw.scaling.units

                # Create Pint quantities to compute unit algebra
                self_qty = ureg.Quantity(1.0, self._units)

                # Handle if other is already a Pint Quantity
                if hasattr(other, "magnitude") and hasattr(other, "units"):
                    # Convert Pint Quantity to our units for value compatibility
                    try:
                        other_in_our_units = other.to(self._units)
                        other_qty = ureg.Quantity(1.0, self._units)
                        other_values = np.asarray(other_in_our_units.magnitude)
                    except:
                        # Can't convert - different dimensions, use as-is
                        other_qty = ureg.Quantity(1.0, other.units)
                        other_values = np.asarray(other.magnitude)
                else:
                    other_qty = ureg.Quantity(1.0, other_units)
                    other_values = np.asarray(other)

                # Perform the operation to get result units
                if operation == "multiply":
                    result_qty = self_qty * other_qty
                else:  # divide
                    result_qty = self_qty / other_qty

                # Extract the resulting units
                result_units_obj = result_qty.units

                # Check if dimensionless (both by string and by dimensionality)
                is_dimensionless = (
                    result_units_obj == ureg.dimensionless
                    or result_qty.dimensionality
                    == ureg.Quantity(1.0, "dimensionless").dimensionality
                )

                if is_dimensionless:
                    # Units cancel out - need to handle scale factor
                    # Get the magnitude which contains scale conversion factor
                    scale_factor = float(result_qty.magnitude)

                    # Convert the other array's values if scale factor != 1.0
                    if scale_factor != 1.0:
                        converted_other = other_values * scale_factor
                    else:
                        converted_other = other_values

                    # Return None for units (dimensionless)
                    return True, converted_other, None
                else:
                    # Units don't cancel - return string representation
                    result_units = str(result_units_obj)
                    return True, other_values, result_units

            except Exception as e:
                # Fallback to string concatenation if Pint fails
                if operation == "multiply":
                    result_units = f"({self._units})*({other_units})"
                else:  # divide
                    result_units = f"({self._units})/({other_units})"
                return True, other, result_units

        # Incompatible units for addition/subtraction
        raise ValueError(
            f"Cannot {operation} arrays with incompatible units: "
            f"'{self._units}' and '{other_units}'"
        )

    def _wrap_result(self, result, units="__unspecified__"):
        """
        Wrap operation result as UnitAwareArray with appropriate units.

        Parameters
        ----------
        result : array-like
            Result of operation
        units : str or None, optional
            Units for the result. If None, result is dimensionless (plain array).
            If not provided, defaults to self._units.

        Returns
        -------
        UnitAwareArray, ndarray, or scalar
            Wrapped result with units (or plain array if dimensionless)
        """
        if np.isscalar(result):
            # Scalar results don't need unit tracking
            return result

        # Determine final units
        if units == "__unspecified__":
            final_units = self._units
        else:
            final_units = units

        # If dimensionless (units explicitly set to None), return plain array
        if final_units is None:
            return np.asarray(result)

        # Preserve as UnitAwareArray with units
        wrapped = UnitAwareArray(
            result,
            units=final_units,
            unit_checking=self._unit_checking,
            auto_convert=self._auto_convert,
        )
        _carry_row_owner(wrapped, (self,))
        return wrapped

    # === REDUCTION OPERATIONS ===
    # Override reduction methods to preserve units in scalar results

    def _wrap_scalar_result(self, value):
        """Wrap scalar result with units as UWQuantity."""
        if self.has_units:
            import underworld3 as uw

            return uw.function.quantity(float(value), self._units)
        return value

    def max(self, axis=None, out=None, keepdims=False, initial=None, where=True):
        """Return maximum with units preserved."""
        result = self.view(np.ndarray).max(axis=axis, out=out, keepdims=keepdims, initial=initial, where=where)
        if axis is None and not keepdims:
            # Scalar result - wrap with units
            return self._wrap_scalar_result(result)
        elif self.has_units:
            # Array result - wrap as UnitAwareArray
            return self._wrap_result(result, self._units)
        return result

    def min(self, axis=None, out=None, keepdims=False, initial=None, where=True):
        """Return minimum with units preserved."""
        result = self.view(np.ndarray).min(axis=axis, out=out, keepdims=keepdims, initial=initial, where=where)
        if axis is None and not keepdims:
            # Scalar result - wrap with units
            return self._wrap_scalar_result(result)
        elif self.has_units:
            # Array result - wrap as UnitAwareArray
            return self._wrap_result(result, self._units)
        return result

    def mean(self, axis=None, dtype=None, out=None, keepdims=False, where=True):
        """Return mean with units preserved."""
        result = self.view(np.ndarray).mean(axis=axis, dtype=dtype, out=out, keepdims=keepdims, where=where)
        if axis is None and not keepdims:
            # Scalar result - wrap with units
            return self._wrap_scalar_result(result)
        elif self.has_units:
            # Array result - wrap as UnitAwareArray
            return self._wrap_result(result, self._units)
        return result

    def sum(self, axis=None, dtype=None, out=None, keepdims=False, initial=None, where=True):
        """Return sum with units preserved."""
        if self._units is not None and _is_offset_unit(self._units):
            raise _offset_refusal("a sum", self._units)
        result = self.view(np.ndarray).sum(
            axis=axis, dtype=dtype, out=out, keepdims=keepdims, initial=initial, where=where
        )
        if axis is None and not keepdims:
            # Scalar result - wrap with units
            return self._wrap_scalar_result(result)
        elif self.has_units:
            # Array result - wrap as UnitAwareArray
            return self._wrap_result(result, self._units)
        return result

    def std(self, axis=None, dtype=None, out=None, ddof=0, keepdims=False, where=True):
        """Return standard deviation with units preserved."""
        if not self.has_units:
            # No units - use numpy's default
            return super().std(
                axis=axis, dtype=dtype, out=out, ddof=ddof, keepdims=keepdims, where=where
            )

        # Calculate std using unit-aware variance (avoid numpy's internal mean)
        variance = self.var(
            axis=axis, dtype=dtype, out=out, ddof=ddof, keepdims=keepdims, where=where
        )

        # Take square root of variance
        if axis is None and not keepdims:
            # Scalar result - extract magnitude, compute sqrt, re-wrap with units
            import underworld3 as uw

            if hasattr(variance, "magnitude"):
                std_value = np.sqrt(float(variance.magnitude))
            else:
                std_value = np.sqrt(float(variance))
            return uw.function.quantity(std_value, self._units)
        else:
            # Array result
            if hasattr(variance, "magnitude"):
                std_array = np.sqrt(np.asarray(variance.magnitude))
            else:
                std_array = np.sqrt(np.asarray(variance))
            return self._wrap_result(std_array, self._units)

    def var(self, axis=None, dtype=None, out=None, ddof=0, keepdims=False, where=True):
        """Return variance with units squared."""
        if not self.has_units:
            # No units - use numpy's default
            return super().var(
                axis=axis, dtype=dtype, out=out, ddof=ddof, keepdims=keepdims, where=where
            )

        if _is_offset_unit(self._units):
            # pint refuses it on its own arrays: a variance needs differences
            raise _offset_refusal("a variance (or standard deviation)", self._units)

        # Calculate variance manually using unit-aware mean to avoid numpy's internal mean
        # var = mean((x - mean(x))**2)

        # Get unit-aware mean
        arr_mean = self.mean(axis=axis, dtype=dtype, keepdims=True, where=where)

        # Compute deviations: (x - mean)
        # Extract magnitude from UWQuantity mean for subtraction
        if hasattr(arr_mean, "magnitude"):
            mean_value = (
                float(arr_mean.magnitude)
                if np.isscalar(arr_mean.magnitude)
                else np.asarray(arr_mean.magnitude)
            )
        else:
            mean_value = arr_mean

        # Get raw array values (without units) for arithmetic
        arr_values = np.asarray(self)

        # Subtract mean (values are in same units, so we can use plain subtraction on magnitudes)
        deviations = arr_values - mean_value

        # Square deviations (units become squared)
        squared_devs = deviations**2

        # Take mean of squared deviations
        if where is not True:
            # Handle where parameter if provided
            variance_value = np.mean(squared_devs, axis=axis, keepdims=keepdims, where=where)
        else:
            variance_value = np.mean(squared_devs, axis=axis, keepdims=keepdims)

        # Apply ddof correction
        if ddof != 0:
            if axis is None:
                n = self.size if where is True else np.count_nonzero(where)
            else:
                n = self.shape[axis] if where is True else np.count_nonzero(where, axis=axis)
            variance_value = variance_value * n / (n - ddof)

        # Wrap result with squared units
        var_units = f"({self._units})**2"
        if axis is None and not keepdims:
            # Scalar result
            import underworld3 as uw

            return uw.function.quantity(float(variance_value), var_units)
        else:
            # Array result
            return self._wrap_result(variance_value, var_units)

    def prod(self, axis=None, dtype=None, out=None, keepdims=False, initial=None, where=True):
        """Return the product with the units raised to the number of factors."""
        result = self.view(np.ndarray).prod(
            axis=axis, dtype=dtype, out=out, keepdims=keepdims, initial=initial, where=where
        )
        if not self.has_units:
            return result
        if where is not True:
            raise ValueError(
                "a product of an array with units over a where= mask has a different "
                "number of factors in each entry, so no one unit for the result")
        if axis is None:
            n = self.size
        else:
            axes = axis if isinstance(axis, tuple) else (axis,)
            n = int(np.prod([self.shape[ax] for ax in axes]))
        try:
            units = _units_to_the_power(self._units, float(n))
        except Exception as err:
            raise _offset_refusal("prod", self._units) from err
        if axis is None and not keepdims:
            return _with_units(result, units)
        return self._wrap_result(result, units)

    def clip(self, min=None, max=None, out=None, **kwargs):
        """Clip with the bounds in this array's units, as np.clip (#1339)."""
        if out is not None and self.has_units:
            raise ValueError("clip with out= is not supported on an array with units: "
                             "assign the result")
        if out is not None:
            return np.ndarray.clip(self.view(np.ndarray), min, max, out=out, **kwargs)
        return np.clip(self, min, max, **kwargs)

    def cumsum(self, axis=None, dtype=None, out=None):
        """Return the cumulative sum with units preserved."""
        if self._units is not None and _is_offset_unit(self._units):
            raise _offset_refusal("a cumulative sum", self._units)
        result = self.view(np.ndarray).cumsum(axis=axis, dtype=dtype, out=out)
        return self._wrap_result(result, self._units) if self.has_units else result

    def cumprod(self, axis=None, dtype=None, out=None):
        """A cumulative product of an array with units is refused: each entry
        has a different power of the units."""
        if self.has_units:
            _af_cumulative_product(np.cumprod, (self,), {})
        return self.view(np.ndarray).cumprod(axis=axis, dtype=dtype, out=out)

    # === GLOBAL REDUCTION OPERATIONS (MPI-aware) ===
    # These operations extend the parent class implementations to add unit preservation.
    # The parent class (NDArray_With_Callback) handles all MPI logic.

    def global_max(self, axis=None, out=None, keepdims=False):
        """
        Return maximum across all MPI ranks with units preserved.

        For scalar results (axis=None), performs MPI reduction. For array results,
        performs component-wise maximum. For tensors (ndim > 2), raises NotImplementedError.

        Parameters
        ----------
        axis : None or int or tuple of ints, optional
            Axis along which to operate (default: None = reduce all dimensions)
        out : ndarray, optional
            Alternative output array
        keepdims : bool, optional
            Keep reduced dimensions as size 1 (default: False)

        Returns
        -------
        UWQuantity or ndarray
            Global maximum with units preserved

        Raises
        ------
        NotImplementedError
            If called on tensor data (ndim > 2)
        """
        # Check dimensionality for tensor rejection
        if axis is None and self.ndim > 2:
            raise NotImplementedError(
                f"global_max() not implemented for tensors (ndim={self.ndim}). "
                "Use global_max(axis=...) to reduce specific dimensions, or extract "
                "components individually."
            )

        # Delegate MPI reduction to parent class
        result = super().global_max(axis=axis, out=out, keepdims=keepdims)

        # Wrap result with units if present
        if self.has_units:
            import underworld3 as uw
            if np.isscalar(result) or (hasattr(result, 'ndim') and result.ndim == 0):
                return uw.function.quantity(float(result), self._units)
            else:
                return self._wrap_result(result, self._units)
        return result

    def global_min(self, axis=None, out=None, keepdims=False):
        """
        Return minimum across all MPI ranks with units preserved.

        For scalar results (axis=None), performs MPI reduction. For array results,
        performs component-wise minimum. For tensors (ndim > 2), raises NotImplementedError.

        Parameters
        ----------
        axis : None or int or tuple of ints, optional
            Axis along which to operate (default: None = reduce all dimensions)
        out : ndarray, optional
            Alternative output array
        keepdims : bool, optional
            Keep reduced dimensions as size 1 (default: False)

        Returns
        -------
        UWQuantity or ndarray
            Global minimum with units preserved

        Raises
        ------
        NotImplementedError
            If called on tensor data (ndim > 2)
        """
        # Check dimensionality for tensor rejection
        if axis is None and self.ndim > 2:
            raise NotImplementedError(
                f"global_min() not implemented for tensors (ndim={self.ndim}). "
                "Use global_min(axis=...) to reduce specific dimensions, or extract "
                "components individually."
            )

        # Delegate MPI reduction to parent class
        result = super().global_min(axis=axis, out=out, keepdims=keepdims)

        # Wrap result with units if present
        if self.has_units:
            import underworld3 as uw
            if np.isscalar(result) or (hasattr(result, 'ndim') and result.ndim == 0):
                return uw.function.quantity(float(result), self._units)
            else:
                return self._wrap_result(result, self._units)
        return result

    def global_sum(self, axis=None, dtype=None, out=None, keepdims=False):
        """
        Return sum across all MPI ranks with units preserved.

        For scalar results (axis=None), performs MPI reduction. For array results,
        performs component-wise sum. For tensors (ndim > 2), raises NotImplementedError.

        Parameters
        ----------
        axis : None or int or tuple of ints, optional
            Axis along which to operate (default: None = reduce all dimensions)
        dtype : data-type, optional
            Type of returned array
        out : ndarray, optional
            Alternative output array
        keepdims : bool, optional
            Keep reduced dimensions as size 1 (default: False)

        Returns
        -------
        UWQuantity or ndarray
            Global sum with units preserved

        Raises
        ------
        NotImplementedError
            If called on tensor data (ndim > 2)
        """
        # Check dimensionality for tensor rejection
        if axis is None and self.ndim > 2:
            raise NotImplementedError(
                f"global_sum() not implemented for tensors (ndim={self.ndim}). "
                "Use global_sum(axis=...) to reduce specific dimensions, or extract "
                "components individually."
            )

        # Delegate MPI reduction to parent class
        result = super().global_sum(axis=axis, dtype=dtype, out=out, keepdims=keepdims)

        # Wrap result with units if present
        if self.has_units:
            import underworld3 as uw
            if np.isscalar(result) or (hasattr(result, 'ndim') and result.ndim == 0):
                return uw.function.quantity(float(result), self._units)
            else:
                return self._wrap_result(result, self._units)
        return result

    def global_mean(self, axis=None, dtype=None, out=None, keepdims=False):
        """
        Return mean across all MPI ranks with units preserved.

        Computes the true global mean by summing all values across ranks and
        dividing by total count. For tensors (ndim > 2), raises NotImplementedError.

        Parameters
        ----------
        axis : None or int or tuple of ints, optional
            Axis along which to operate (default: None = reduce all dimensions)
        dtype : data-type, optional
            Type of returned array
        out : ndarray, optional
            Alternative output array
        keepdims : bool, optional
            Keep reduced dimensions as size 1 (default: False)

        Returns
        -------
        UWQuantity or ndarray
            Global mean with units preserved

        Raises
        ------
        NotImplementedError
            If called on tensor data (ndim > 2)
        """
        # Check dimensionality for tensor rejection
        if axis is None and self.ndim > 2:
            raise NotImplementedError(
                f"global_mean() not implemented for tensors (ndim={self.ndim}). "
                "Use global_mean(axis=...) to reduce specific dimensions, or extract "
                "components individually."
            )

        # Delegate MPI reduction to parent class
        result = super().global_mean(axis=axis, dtype=dtype, out=out, keepdims=keepdims)

        # Wrap result with units if present
        if self.has_units:
            import underworld3 as uw
            if np.isscalar(result) or (hasattr(result, 'ndim') and result.ndim == 0):
                return uw.function.quantity(float(result), self._units)
            else:
                return self._wrap_result(result, self._units)
        return result

    def global_var(self, axis=None, dtype=None, ddof=0, keepdims=False):
        """
        Return variance across all MPI ranks with units squared preserved.

        Uses parallel variance algorithm (Welford/Chan) for numerical stability.
        For tensors (ndim > 2), raises NotImplementedError.

        Parameters
        ----------
        axis : None or int or tuple of ints, optional
            Axis along which to operate (default: None = reduce all dimensions)
        dtype : data-type, optional
            Type of returned array
        ddof : int, optional
            Delta degrees of freedom (default: 0)
        keepdims : bool, optional
            Keep reduced dimensions as size 1 (default: False)

        Returns
        -------
        UWQuantity or ndarray
            Global variance with units squared

        Raises
        ------
        NotImplementedError
            If called on tensor data (ndim > 2)
        """
        self._reducible("global_var")
        if isinstance(getattr(self, "_row_owner", None), tuple):
            # a slice of a mesh variable's .array: the owned nodes, once each
            # (#1374), on an untagged copy (rows on one rank each)
            owned = UnitAwareArray(np.array(self._owned_values()), units=self._units)
            return owned.global_var(axis=axis, dtype=dtype, ddof=ddof, keepdims=keepdims)

        import underworld3 as uw
        from mpi4py import MPI

        # Check dimensionality for tensor rejection
        if axis is None and self.ndim > 2:
            raise NotImplementedError(
                f"global_var() not implemented for tensors (ndim={self.ndim}). "
                "Use global_var(axis=...) to reduce specific dimensions, or extract "
                "components individually."
            )

        # Get local statistics
        local_mean = self.mean(axis=axis, dtype=dtype, keepdims=True)
        local_arr = np.asarray(self)

        # Extract magnitude for calculations
        if hasattr(local_mean, "magnitude"):
            mean_val = np.asarray(local_mean.magnitude)
        else:
            mean_val = np.asarray(local_mean)

        # Compute local sum of squared deviations
        deviations = local_arr - mean_val
        local_sq_dev = np.sum(deviations**2, axis=axis, keepdims=keepdims)
        local_sum = np.sum(local_arr, axis=axis, keepdims=keepdims)

        if axis is None:
            local_count = self.size
        else:
            if isinstance(axis, int):
                local_count = self.shape[axis]
            else:
                local_count = np.prod([self.shape[ax] for ax in axis])

        # Global reduce
        global_sq_dev = uw.mpi.comm.allreduce(
            float(local_sq_dev) if np.isscalar(local_sq_dev) else local_sq_dev, op=MPI.SUM
        )
        global_sum = uw.mpi.comm.allreduce(
            float(local_sum) if np.isscalar(local_sum) else local_sum, op=MPI.SUM
        )
        global_count = uw.mpi.comm.allreduce(local_count, op=MPI.SUM)

        # Compute global variance using parallel algorithm
        # var = (sum_sq_dev + sum^2/n_local - 2*sum*mean_local) / (n_global - ddof)
        # Simplified: var = sum_sq_dev / (n_global - ddof)
        # This assumes we're computing variance from scratch

        global_mean = global_sum / global_count

        # Better approach: use two-pass algorithm for numerical stability
        # We already have local squared deviations from local means
        # Need to correct for difference between local and global means

        # Correction term for difference between local and global means
        local_mean_arr = np.asarray(self.mean(axis=axis, keepdims=True))
        correction = local_count * (local_mean_arr - global_mean) ** 2

        global_correction = uw.mpi.comm.allreduce(
            float(correction) if np.isscalar(correction) else correction, op=MPI.SUM
        )

        # Total variance
        total_sq_dev = global_sq_dev + global_correction
        global_variance = total_sq_dev / (global_count - ddof)

        # Wrap result with squared units
        var_units = f"({self._units})**2" if self.has_units else None

        if axis is None and not keepdims:
            # Scalar result
            if self.has_units:
                # Use item() for numpy scalars to avoid deprecation warning
                variance_scalar = (
                    global_variance.item()
                    if hasattr(global_variance, "item")
                    else float(global_variance)
                )
                return uw.function.quantity(variance_scalar, var_units)
            return (
                global_variance.item()
                if hasattr(global_variance, "item")
                else float(global_variance)
            )
        else:
            # Array result
            if self.has_units:
                return self._wrap_result(global_variance, var_units)
            return global_variance

    def global_std(self, axis=None, dtype=None, ddof=0, keepdims=False):
        """
        Return standard deviation across all MPI ranks with units preserved.

        Computed as square root of global variance. For tensors (ndim > 2),
        raises NotImplementedError.

        Parameters
        ----------
        axis : None or int or tuple of ints, optional
            Axis along which to operate (default: None = reduce all dimensions)
        dtype : data-type, optional
            Type of returned array
        ddof : int, optional
            Delta degrees of freedom (default: 0)
        keepdims : bool, optional
            Keep reduced dimensions as size 1 (default: False)

        Returns
        -------
        UWQuantity or ndarray
            Global standard deviation with units preserved

        Raises
        ------
        NotImplementedError
            If called on tensor data (ndim > 2)
        """
        import underworld3 as uw

        # Get global variance
        global_variance = self.global_var(axis=axis, dtype=dtype, ddof=ddof, keepdims=keepdims)

        # Take square root
        if axis is None and not keepdims:
            # Scalar result
            if self.has_units:
                std_val = np.sqrt(
                    float(global_variance.magnitude)
                    if hasattr(global_variance, "magnitude")
                    else float(global_variance)
                )
                return uw.function.quantity(std_val, self._units)
            return np.sqrt(float(global_variance))
        else:
            # Array result
            var_arr = np.asarray(
                global_variance.magnitude
                if hasattr(global_variance, "magnitude")
                else global_variance
            )
            std_arr = np.sqrt(var_arr)

            if self.has_units:
                return self._wrap_result(std_arr, self._units)
            return std_arr

    def global_norm(self, ord=None):
        """
        Return norm across all MPI ranks.

        For scalars (ndim=1), computes sqrt(sum of squares). For vectors,
        computes vector norm. For tensors (ndim > 2), raises NotImplementedError.

        Parameters
        ----------
        ord : {non-zero int, inf, -inf, 'fro', 'nuc'}, optional
            Order of the norm (default: None = 2-norm)

        Returns
        -------
        UWQuantity or float
            Global norm with units preserved

        Raises
        ------
        NotImplementedError
            If called on tensor data (ndim > 2)
        """
        # Check dimensionality for tensor rejection
        if self.ndim > 2:
            raise NotImplementedError(
                f"global_norm() not implemented for tensors (ndim={self.ndim}). "
                "Extract components individually or use global_norm() on slices."
            )

        # Delegate MPI reduction to parent class
        result = super().global_norm(ord=ord)

        # Wrap result with units if present
        if self.has_units:
            import underworld3 as uw
            return uw.function.quantity(float(result), self._units)
        return result

    def global_size(self):
        """
        Return total number of elements across all MPI ranks.

        Useful for computing global statistics that require total element count,
        such as RMS or normalized quantities.

        Returns
        -------
        int
            Total number of elements summed across all MPI ranks

        Examples
        --------
        >>> coords = mesh.X.coords  # Shape: (N_local, 2)
        >>> total_points = coords.global_size()  # Sum of N_local across all ranks
        >>> rms = coords.global_norm() / np.sqrt(total_points)
        """
        # Delegate to parent class (no unit handling needed for size)
        return super().global_size()

    def global_rms(self):
        """
        Return root mean square across all MPI ranks with units preserved.

        Computes RMS = sqrt(sum of squares / total count) across all ranks.
        For tensors (ndim > 2), raises NotImplementedError.

        The RMS is computed as:
        RMS = global_norm() / sqrt(global_size())

        Returns
        -------
        UWQuantity or float
            Global RMS with units preserved

        Raises
        ------
        NotImplementedError
            If called on tensor data (ndim > 2)

        Examples
        --------
        >>> coords = mesh.X.coords  # UnitAwareArray with units="km"
        >>> rms_coord = coords.global_rms()  # Returns UWQuantity in km
        >>> print(f"RMS coordinate: {rms_coord}")
        """
        # Check dimensionality for tensor rejection
        if self.ndim > 2:
            raise NotImplementedError(
                f"global_rms() not implemented for tensors (ndim={self.ndim}). "
                "Extract components individually or use global_rms() on slices."
            )

        # Delegate MPI reduction to parent class
        result = super().global_rms()

        # Wrap result with units if present
        if self.has_units:
            import underworld3 as uw
            return uw.function.quantity(float(result), self._units)
        return result

    # Override arithmetic operations for unit checking
    def __add__(self, other):
        """Addition with unit compatibility checking."""
        if (type(other) is UnitAwareArray and self._units is not None and other._units == self._units
                and self._unit_checking and not _is_offset_unit(self._units)):
            # the same units, no conversion: the common case, kept cheap
            return self._wrap_result(np.add(self.view(np.ndarray), other.view(np.ndarray)), self._units)
        if _involves_offset(self, other):
            return _offset_arithmetic("add", self, other)

        compatible, converted_other, result_units = self._check_unit_compatibility(other, "add")

        if compatible:
            result = _plain_binop(np.add, self, converted_other)
            if result is NotImplemented:
                return NotImplemented
            return self._wrap_result(result, result_units)
        else:
            return NotImplemented

    def __radd__(self, other):
        """Right addition with unit compatibility checking."""
        if (type(other) is UnitAwareArray and self._units is not None and other._units == self._units
                and self._unit_checking and not _is_offset_unit(self._units)):
            # the same units, no conversion: the common case, kept cheap
            return self._wrap_result(np.add(other.view(np.ndarray), self.view(np.ndarray)), self._units)
        if _involves_offset(self, other):
            return _offset_arithmetic("add", other, self)

        if _is_quantity(other):
            return _from_pint(other).__add__(self)

        compatible, converted_other, result_units = self._check_unit_compatibility(other, "add")

        if compatible:
            result = _plain_binop(np.add, converted_other, self)
            if result is NotImplemented:
                return NotImplemented
            return self._wrap_result(result, result_units)
        else:
            return NotImplemented

    def __sub__(self, other):
        """Subtraction with unit compatibility checking."""
        if (type(other) is UnitAwareArray and self._units is not None and other._units == self._units
                and self._unit_checking and not _is_offset_unit(self._units)):
            # the same units, no conversion: the common case, kept cheap
            return self._wrap_result(np.subtract(self.view(np.ndarray), other.view(np.ndarray)), self._units)
        if _involves_offset(self, other):
            return _offset_arithmetic("sub", self, other)

        compatible, converted_other, result_units = self._check_unit_compatibility(
            other, "subtract"
        )

        if compatible:
            result = _plain_binop(np.subtract, self, converted_other)
            if result is NotImplemented:
                return NotImplemented
            return self._wrap_result(result, result_units)
        else:
            return NotImplemented

    def __rsub__(self, other):
        """Right subtraction with unit compatibility checking."""
        if (type(other) is UnitAwareArray and self._units is not None and other._units == self._units
                and self._unit_checking and not _is_offset_unit(self._units)):
            # the same units, no conversion: the common case, kept cheap
            return self._wrap_result(np.subtract(other.view(np.ndarray), self.view(np.ndarray)), self._units)
        if _involves_offset(self, other):
            return _offset_arithmetic("sub", other, self)

        if _is_quantity(other):
            return _from_pint(other).__sub__(self)

        compatible, converted_other, result_units = self._check_unit_compatibility(
            other, "subtract"
        )

        if compatible:
            result = _plain_binop(np.subtract, converted_other, self)
            if result is NotImplemented:
                return NotImplemented
            return self._wrap_result(result, result_units)
        else:
            return NotImplemented

    def __mul__(self, other):
        """Multiplication with unit handling."""
        # a uw.quantity in an offset unit is stored in kelvin, so its units do
        # not show the offset: it refuses being scaled itself (#1376)
        refuse = getattr(other, "_refuse_scaling_an_offset_temperature", None)
        if refuse is not None:
            refuse("multiplication")
        if _involves_offset(self, other):
            # pint refuses 20 degC * 2: the answer depends on the scale's zero
            raise _offset_refusal("a product or quotient", next(
                u for u in map(_operand_units, (self, other)) if u is not None and _is_offset_unit(u)))

        # CRITICAL FIX (2025-11-27): Handle Pint Quantity multiplication properly.
        # UnitAwareArray * Pint Quantity: Must combine units correctly.
        import pint
        if isinstance(other, pint.Quantity):
            # Combine units: UnitAwareArray units × Pint units
            if self._units is not None:
                combined_units = (1 * self._units * other.units).units
            else:
                combined_units = other.units
            # Multiply numeric values
            result_values = np.asarray(self) * other.magnitude
            return UnitAwareArray(result_values, units=combined_units)

        if self._unit_checking and not np.isscalar(other):
            compatible, converted_other, result_units = self._check_unit_compatibility(
                other, "multiply"
            )
        else:
            # Scalar multiplication preserves units
            converted_other = other
            result_units = self._units

        result = _plain_binop(np.multiply, self, converted_other)
        if result is NotImplemented:
            return NotImplemented
        return self._wrap_result(result, result_units)

    def __rmul__(self, other):
        """Right multiplication with unit handling."""
        if _involves_offset(self, other):
            # pint refuses 20 degC * 2: the answer depends on the scale's zero
            raise _offset_refusal("a product or quotient", next(
                u for u in map(_operand_units, (self, other)) if u is not None and _is_offset_unit(u)))

        if _is_quantity(other):
            return _from_pint(other).__mul__(self)

        # CRITICAL FIX (2025-11-27): Handle Pint Quantity multiplication properly.
        # Pint Quantity * UnitAwareArray: Pint sees UnitAwareArray as plain array,
        # so it returns a Pint Quantity with wrong units. We intercept here.
        import pint
        if isinstance(other, pint.Quantity):
            # Combine units: Pint units × UnitAwareArray units
            if self._units is not None:
                combined_units = (1 * other.units * self._units).units
            else:
                combined_units = other.units
            # Multiply numeric values
            result_values = other.magnitude * np.asarray(self)
            return UnitAwareArray(result_values, units=combined_units)

        if self._unit_checking and not np.isscalar(other):
            compatible, converted_other, result_units = self._check_unit_compatibility(
                other, "multiply"
            )
        else:
            # Scalar multiplication preserves units
            converted_other = other
            result_units = self._units

        result = _plain_binop(np.multiply, converted_other, self)
        if result is NotImplemented:
            return NotImplemented
        return self._wrap_result(result, result_units)

    def __truediv__(self, other):
        """Division with unit handling."""
        # a uw.quantity in an offset unit is stored in kelvin, so its units do
        # not show the offset: it refuses being scaled itself (#1376)
        refuse = getattr(other, "_refuse_scaling_an_offset_temperature", None)
        if refuse is not None:
            refuse("division")
        if _involves_offset(self, other):
            # pint refuses 20 degC * 2: the answer depends on the scale's zero
            raise _offset_refusal("a product or quotient", next(
                u for u in map(_operand_units, (self, other)) if u is not None and _is_offset_unit(u)))

        if self._unit_checking and not np.isscalar(other):
            compatible, converted_other, result_units = self._check_unit_compatibility(
                other, "divide"
            )
        else:
            # Scalar division preserves units
            converted_other = other
            result_units = self._units

        result = _plain_binop(np.true_divide, self, converted_other)
        if result is NotImplemented:
            return NotImplemented
        return self._wrap_result(result, result_units)

    def __rtruediv__(self, other):
        """Right division: other / self, in other's units over self's."""
        if _is_quantity(other) or (
                not np.isscalar(other) and _operand_units(other) is not None):
            # a quantity on the left: divide as arrays with units
            return _from_pint(other).__truediv__(self)
        result = _plain_binop(np.true_divide, other, self)
        if result is NotImplemented:
            return NotImplemented
        if self._units is None:
            return self._wrap_result(result, None)
        # a plain number or array over this array: the units are inverted
        # (a plain array took this array's units before, #1333)
        try:
            units = _units_to_the_power(self._units, -1.0)
        except Exception as err:
            raise _offset_refusal("a quotient", self._units) from err
        return self._wrap_result(result, units)

    def __repr__(self):
        """String representation including units."""
        base_repr = super().__repr__()

        if self.has_units:
            # Insert units info before the closing parenthesis of dtype info
            if "dtype=" in base_repr:
                # Find dtype info and insert units before it
                dtype_pos = base_repr.rfind("dtype=")
                if dtype_pos > 0:
                    # Look for comma before dtype
                    comma_pos = base_repr.rfind(",", 0, dtype_pos)
                    if comma_pos > 0:
                        return (
                            base_repr[:comma_pos]
                            + f", units='{self._units}', "
                            + base_repr[comma_pos + 2 :]
                        )  # +2 to skip ", "
                    else:
                        # No comma found, insert at start of dtype
                        return (
                            base_repr[:dtype_pos]
                            + f"units='{self._units}', "
                            + base_repr[dtype_pos:]
                        )

            # Fallback - append units at end
            return base_repr.rstrip(")") + f", units='{self._units}')"

        return base_repr

    def __str__(self):
        """String representation for printing."""
        base_str = super().__str__()
        if self.has_units:
            return f"{base_str} [{self._units}]"
        return base_str

    def copy(self, order="C"):
        """Return a copy of the array with preserved units."""
        copied_array = super().copy(order=order)
        return UnitAwareArray(
            copied_array,
            units=self._units,
            unit_checking=self._unit_checking,
            auto_convert=self._auto_convert,
        )

    def astype(self, dtype, order="K", casting="unsafe", subok=True, copy=True):
        """Convert array type while preserving units."""
        converted_array = super().astype(dtype, order, casting, subok, copy)

        if subok and isinstance(converted_array, np.ndarray):
            return UnitAwareArray(
                converted_array,
                units=self._units,
                unit_checking=self._unit_checking,
                auto_convert=self._auto_convert,
            )

        return converted_array

    def view(self, dtype=None, type=None):
        """A view of the array: with its units, except a plain view.

        As numpy's: ``a.view(np.ndarray)`` (a type given in the dtype place) is a
        view of that type, a plain array without units, as callers that hand the
        values to pint expect. Wrapping it back kept the units, and pint's offset
        conversion (kelvin to degC) then subtracted 273.15 from a unit-checked
        array and was refused: ``T.array`` on a degC field raised with scaling
        on (#1328).

        A view of another ndarray subclass drops the units too:
        ``a.view(np.matrix)`` and ``a.view(NDArray_With_Callback)`` come back as
        the parent's callback array, without units. ``a.view(None, np.ndarray)``
        (a type alone, given by keyword or after a None dtype) keeps the
        array's dtype."""
        view_array = super().view(dtype, type)
        if (type is None and _builtins.isinstance(dtype, _builtins.type)
                and issubclass(dtype, np.ndarray) and dtype is not UnitAwareArray):
            # a.view(np.ndarray): numpy reads a type in the dtype place as the
            # type of the view; it is plain, and is not wrapped back. numpy's
            # own call is kept: an explicit dtype=None reads as float64 and
            # would reinterpret the data (the parent's view passes a type alone
            # for that reason). A view as np.matrix comes back as the parent's
            # callback array, without units: no caller asks for one.
            # The parent class wraps it again (its callback array), so the plain
            # view is taken here, without a copy.
            return np.asarray(view_array) if dtype is np.ndarray else view_array

        if type is None or type is UnitAwareArray:
            if isinstance(view_array, UnitAwareArray):
                # Units should already be copied via __array_finalize__
                return view_array
            else:
                # Create UnitAwareArray view
                return UnitAwareArray(
                    view_array,
                    units=self._units,
                    unit_checking=self._unit_checking,
                    auto_convert=self._auto_convert,
                )

        return view_array

    def reshape(self, *shape, order="C"):
        """Return a reshaped array with preserved units."""
        reshaped_array = super().reshape(*shape, order=order)
        return UnitAwareArray(
            reshaped_array,
            units=self._units,
            unit_checking=self._unit_checking,
            auto_convert=self._auto_convert,
        )

    def flatten(self, order="C"):
        """Return a flattened array with preserved units."""
        flattened_array = super().flatten(order)
        return UnitAwareArray(
            flattened_array,
            units=self._units,
            unit_checking=self._unit_checking,
            auto_convert=self._auto_convert,
        )

    def squeeze(self, axis=None):
        """Return a squeezed array with preserved units."""
        squeezed_array = super().squeeze(axis)
        return UnitAwareArray(
            squeezed_array,
            units=self._units,
            unit_checking=self._unit_checking,
            auto_convert=self._auto_convert,
        )

    def transpose(self, *axes):
        """Return a transposed array with preserved units."""
        transposed_array = super().transpose(*axes)
        return UnitAwareArray(
            transposed_array,
            units=self._units,
            unit_checking=self._unit_checking,
            auto_convert=self._auto_convert,
        )

    # === NUMPY FUNCTION INTEGRATION ===

    # --- elementwise ufuncs (#1333) ---------------------------------
    # The base class computes every ufunc on plain views and returns a plain
    # ndarray, so np.sqrt, square, abs, power and the ** operator dropped the
    # units. These classes are dispatched here; every other ufunc (the
    # arithmetic the operators above already handle, comparisons, ...) and
    # every out= / reduce call goes to the base class unchanged. A plain
    # ndarray never reaches this method, and an array without units leaves at
    # the first test.
    _UFUNC_POWERS = {"sqrt": 0.5, "cbrt": 1.0 / 3.0, "square": 2.0, "reciprocal": -1.0}
    _UFUNC_SAME_UNITS = frozenset({"absolute", "fabs", "negative", "positive"})
    _UFUNC_CONSISTENT = frozenset({"hypot", "maximum", "minimum", "fmax", "fmin"})
    _UFUNC_INTEGER_DIVISION = frozenset({"floor_divide", "remainder", "fmod", "divmod"})
    _UFUNC_COMPARISON = frozenset({"equal", "not_equal", "less", "less_equal",
                                   "greater", "greater_equal"})
    _UFUNC_TRANSCENDENTAL = frozenset({
        "exp", "exp2", "expm1", "log", "log2", "log10", "log1p",
        "sin", "cos", "tan", "arcsin", "arccos", "arctan",
        "sinh", "cosh", "tanh", "arcsinh", "arccosh", "arctanh"})

    def __array_ufunc__(self, ufunc, method, *inputs, out=None, **kwargs):
        result = self._array_ufunc_with_units(ufunc, method, *inputs, out=out, **kwargs)
        if out is None:
            if method == "__call__":
                _carry_row_owner(result, inputs)
            else:
                _lose_row_owner(result, inputs)
        return result

    def _array_ufunc_with_units(self, ufunc, method, *inputs, out=None, **kwargs):
        name = ufunc.__name__
        # the ufuncs not handled here (the operators' own arithmetic among them)
        # pay one set lookup; the arithmetic is handled only when it writes into
        # out= (the in-place operators), where the target's label must change
        if name not in _HANDLED_UFUNCS and name not in _ARITHMETIC_UFUNCS:
            return super().__array_ufunc__(ufunc, method, *inputs, out=out, **kwargs)
        if not any(isinstance(x, UnitAwareArray) and x._units is not None for x in inputs):
            return super().__array_ufunc__(ufunc, method, *inputs, out=out, **kwargs)
        if method != "__call__":
            return self._ufunc_method(ufunc, method, inputs, out, kwargs)

        if out is not None:
            return self._ufunc_into(ufunc, inputs, out, kwargs)

        if name in _ARITHMETIC_UFUNCS:
            if kwargs:
                raise ValueError(
                    f"np.{name} with {', '.join(kwargs)} is not supported on an array "
                    f"with units: use the operator, then convert")
            return _arithmetic(name, inputs)

        if name == "matmul":
            # a sum of products: the operands' units multiply. A 0-d result (two
            # vectors) is a quantity, as np.dot gives
            units, factor = _product_units([_operand_units(x) for x in inputs], "a matrix product")
            plain = super().__array_ufunc__(
                ufunc, method, *[_operand_values(x) for x in inputs], **kwargs)
            if units is None:
                return np.asarray(plain) * factor if factor != 1.0 else plain
            return _with_units(plain, units, like=self)

        if name in self._UFUNC_POWERS or name == "power":
            base = inputs[0]
            if name == "power":
                exponent = inputs[1]
                if (isinstance(exponent, UnitAwareArray) and exponent._units is not None
                        and not (1 * exponent._units).dimensionless):
                    raise ValueError(
                        f"a power's exponent must be a plain number, not a quantity "
                        f"in {exponent._units}")
                if not (isinstance(base, UnitAwareArray) and base._units is not None):
                    raise ValueError(
                        f"a power of a plain number to an exponent with units "
                        f"({exponent._units}) has no units to give the result")
                values = np.unique(np.asarray(exponent))
                if values.size != 1:
                    raise ValueError(
                        "a power of an array with units takes one exponent for every "
                        "entry, so that the result has one unit; this exponent varies")
                p = float(values[0])
            else:
                p = self._UFUNC_POWERS[name]
            units = base._units
            try:
                result_units = _units_to_the_power(units, p)
            except Exception as err:     # pint: OffsetUnitCalculusError and kin
                raise _offset_refusal(name, units) from err
            plain = super().__array_ufunc__(ufunc, method, *inputs, **kwargs)
            return base._wrap_result(plain, result_units)

        if name in self._UFUNC_SAME_UNITS:
            units = inputs[0]._units
            if name != "positive" and _is_offset_unit(units):
                # pint refuses abs(-10 degC) on a scalar: the sign of an offset
                # temperature depends on the scale's zero
                raise _offset_refusal(name, units)
            plain = super().__array_ufunc__(ufunc, method, *inputs, **kwargs)
            return inputs[0]._wrap_result(plain, units)

        if name in self._UFUNC_COMPARISON:
            _refuse_a_point_against_a_difference(inputs, f"np.{name}")
            # compare in one unit: a quantity or an array in other units is
            # converted, a plain number is read in the array's units. == and !=
            # of incompatible units answer as numpy does for things that cannot
            # be equal; an order between them is refused
            units = next(u for u in map(_operand_units, inputs) if u is not None)
            try:
                converted = [_values_in(x, units, name) for x in inputs]
            except ValueError:
                if name not in ("equal", "not_equal"):
                    raise
                shape = np.broadcast_shapes(*(np.shape(_operand_values(x)) for x in inputs))
                return np.full(shape, name == "not_equal")
            if all(_operand_units(x) in (None, units) for x in inputs) or kwargs:
                return super().__array_ufunc__(ufunc, method, *converted, **kwargs)
            # a conversion rounds in the last bits (68 degF is 20.000000000000004
            # degC): values that agree to a few ulps compare equal
            return _compare_converted(name, *converted, units)

        if name in self._UFUNC_INTEGER_DIVISION:
            return self._integer_division(ufunc, inputs, kwargs)

        if name in self._UFUNC_CONSISTENT:
            # one unit for the result: every operand in the first operand's
            # units; a plain operand is read in them
            units = next(u for u in map(_operand_units, inputs) if u is not None)
            if name == "hypot" and _is_offset_unit(units):
                raise _offset_refusal(name, units)
            converted = [_values_in(x, units, name) for x in inputs]
            plain = super().__array_ufunc__(ufunc, method, *converted, **kwargs)
            return self._wrap_result(plain, units)

        if name in self._UFUNC_TRANSCENDENTAL:
            converted = []
            for x in inputs:
                if isinstance(x, UnitAwareArray) and x._units is not None:
                    quantity = 1 * x._units
                    if not quantity.dimensionless:
                        raise ValueError(
                            f"{name} takes a dimensionless input; this array is in "
                            f"{x._units}")
                    factor = float(quantity.to("dimensionless").magnitude)
                    converted.append(np.asarray(x) * factor)
                else:
                    converted.append(x)
            return super().__array_ufunc__(ufunc, method, *converted, **kwargs)

        return super().__array_ufunc__(ufunc, method, *inputs, **kwargs)

    def _integer_division(self, ufunc, inputs, kwargs):
        """//, %, fmod and divmod: with two operands in units, both in the finer
        of the two units (the conversion factor then multiplies, exact for an
        integral ratio: km // m is 1000, not 999 from 1 / 0.001), a plain
        quotient and a remainder in the left operand's units. With one plain
        operand, the quotient has the quotient's units and the remainder is in
        the operand's units, the plain one read in them. Offset units refused."""
        name = ufunc.__name__
        left, right = inputs
        lu, ru = _operand_units(left), _operand_units(right)
        for units in (lu, ru):
            if units is not None and _is_offset_unit(units):
                raise _offset_refusal(f"np.{name}", units)
        lv, rv = _operand_values(left), _operand_values(right)
        back = 1.0
        if lu is not None and ru is not None:
            from underworld3.scaling import units as ureg
            try:
                factor = float(ureg.Quantity(1.0, lu).to(ru).magnitude)
            except Exception as err:
                raise ValueError(
                    f"np.{name} of operands in {lu} and {ru}: the units are not "
                    f"compatible") from err
            if factor >= 1.0:                       # the left is the coarser
                lv = np.asarray(lv) * factor
                back = 1.0 / factor
            else:
                rv = np.asarray(rv) / factor
            q_units, r_units = None, lu
        else:
            q_units = lu if lu is not None else _units_to_the_power(ru, -1.0)
            r_units = lu if lu is not None else ru
        plain = super().__array_ufunc__(ufunc, "__call__", lv, rv, **kwargs)
        if name == "floor_divide":
            return self._wrap_result(plain, q_units)
        if name == "divmod":
            q, r = plain
            return self._wrap_result(q, q_units), self._wrap_result(r * back if back != 1.0 else r, r_units)
        return self._wrap_result(plain * back if back != 1.0 else plain, r_units)

    _REDUCE_SAME_UNITS = frozenset({"add", "subtract", "maximum", "minimum", "fmax", "fmin"})

    def _ufunc_method(self, ufunc, method, inputs, out, kwargs):
        """reduce, accumulate and outer with units (np.add.reduce was a bare number).

        outer is the call on broadcast operands, so it has the call's units;
        reduce and accumulate of add, subtract, maximum and minimum keep the
        units, multiply.reduce raises them to the number of factors and
        multiply.accumulate is refused (a different power in every entry).
        Other ufuncs' methods (logical_or.reduce behind any() ...) are left to
        the base class, as before.
        """
        name = ufunc.__name__
        if out is not None:
            raise ValueError(
                f"np.{name}.{method} with out= is not supported on an array with units: "
                f"compute the result, then assign it")
        if method == "at":
            return self._ufunc_at(ufunc, inputs, kwargs)
        if method == "outer":
            left, right = inputs
            left = np.reshape(left, np.shape(left) + (1,) * np.ndim(right))
            return self.__array_ufunc__(ufunc, "__call__", left, right, **kwargs)
        if method not in ("reduce", "accumulate", "reduceat") or (
                name not in self._REDUCE_SAME_UNITS and name != "multiply"):
            return super().__array_ufunc__(ufunc, method, *inputs, **kwargs)
        array = inputs[0]
        units = array._units
        if name in ("add", "subtract") and _is_offset_unit(units):
            raise _offset_refusal(f"np.{name}.{method}", units)
        if name == "multiply":
            if method == "accumulate":
                _af_cumulative_product(np.multiply.accumulate, inputs, kwargs)
            if method == "reduceat":
                raise ValueError(
                    "np.multiply.reduceat of an array with units: segments of different "
                    "lengths have a different number of factors, so no one unit for the result")
            if kwargs.get("where", True) is not True:
                raise ValueError(
                    "a product of an array with units over a where= mask has a different "
                    "number of factors in each entry, so no one unit for the result")
            axis = kwargs.get("axis", 0)
            if axis is None:
                n = array.size
            else:
                axes = axis if isinstance(axis, tuple) else (axis,)
                n = int(np.prod([array.shape[ax] for ax in axes]))
            try:
                units = _units_to_the_power(units, float(n))
            except Exception as err:
                raise _offset_refusal(f"np.multiply.{method}", array._units) from err
        plain = super().__array_ufunc__(ufunc, method, array.view(np.ndarray), *inputs[1:], **kwargs)
        return _with_units(plain, units, like=self)

    def _ufunc_at(self, ufunc, inputs, kwargs):
        """ufunc.at, in place: add, subtract, maximum and minimum take the
        operand in the array's units (an offset temperature takes a delta for
        + and -); multiply and divide take a plain factor. Anything that would
        leave entries in different units, a plain number into an array with
        units, and the other ufuncs are refused."""
        name = ufunc.__name__
        array, indices = inputs[0], inputs[1]
        operand = inputs[2] if len(inputs) > 2 else None
        units = _operand_units(array)
        o_units = _operand_units(operand)
        if units is None or operand is None:
            raise ValueError(
                f"np.{name}.at with units on the operand only: the array has no units "
                f"to give it. Use arrays in the same units")
        if name in ("add", "subtract", "maximum", "minimum", "fmax", "fmin"):
            if o_units is None:
                raise ValueError(
                    f"np.{name}.at of a plain number into an array in {units}: give the "
                    f"number its units")
            if _is_offset_unit(units) and name in ("add", "subtract"):
                from underworld3.scaling import units as ureg
                delta = (ureg.Quantity(1.0, units) - ureg.Quantity(1.0, units)).units
                if _is_offset_unit(o_units) or str(o_units) in _ABSOLUTE_TEMPERATURES:
                    raise _offset_refusal(f"np.{name}.at (a sum of temperatures)", units)
                value = _values_in(operand, delta, f"np.{name}.at")
            else:
                value = _values_in(operand, units, f"np.{name}.at")
        elif name in ("multiply", "divide", "true_divide"):
            if _is_offset_unit(units):
                raise _offset_refusal(f"np.{name}.at", units)
            if o_units is not None and not (1 * o_units).dimensionless:
                raise ValueError(
                    f"np.{name}.at by a quantity in {o_units} would leave some entries in "
                    f"other units than the rest: scale by a plain number")
            # a dimensionless quantity scales by its value (200 percent by 2)
            value = operand if o_units is None else _values_in(operand, "dimensionless", f"np.{name}.at")
        else:
            raise ValueError(
                f"np.{name}.at is not supported on an array with units ({units}): "
                f"apply it to the magnitudes (np.asarray(x)) and keep the units yourself")
        return super().__array_ufunc__(ufunc, "at", array, indices, value, **kwargs)

    def _ufunc_into(self, ufunc, inputs, out, kwargs):
        """A ufunc with units written into out= (the in-place operators among them).

        The result is computed with its units as without out=, written into
        the target (the base class fires the target's callback) and the target
        takes the result's units: a **= 2 is in m**2, a /= (m) is
        dimensionless, a += (km) converts. A plain target takes the values.
        """
        outs = out if isinstance(out, tuple) else (out,)
        if len(outs) != 1 or kwargs:
            raise ValueError(
                f"{ufunc.__name__} with out= and further keywords "
                f"({', '.join(kwargs) or 'several outputs'}) is not supported on an "
                f"array with units: compute the result, then assign it")
        name = ufunc.__name__
        if (name in ("multiply", "divide", "true_divide") and np.isscalar(inputs[1])
                and inputs[0] is outs[0] and not _involves_offset(inputs[0])):
            # a *= 2.0, a /= 2.0: a scaling keeps the units, in place as before
            return super().__array_ufunc__(ufunc, "__call__", *inputs, out=out)
        if name in _ARITHMETIC_UFUNCS:
            result = _arithmetic(name, inputs)
        else:
            result = self.__array_ufunc__(ufunc, "__call__", *inputs)
        target = outs[0]
        super().__array_ufunc__(np.positive, "__call__", _operand_values(result), out=(target,))
        if isinstance(target, UnitAwareArray):
            target._units = _operand_units(result)
        return target

    def __array_function__(self, func, types, args, kwargs):
        """
        Intercept numpy functions to preserve units.

        This method is part of NumPy's __array_function__ protocol (NumPy 1.17+).
        It allows UnitAwareArray to control how numpy functions behave when called
        with UnitAwareArray instances.

        Supported Functions:
        -------------------
        - np.cross(): Cross product with unit multiplication
        - np.dot(): Dot product with unit multiplication
        - np.concatenate(): Concatenation with unit compatibility checking
        - np.stack(), np.vstack(), np.hstack(): Stacking with unit compatibility

        Limitations:
        -----------
        - np.array() and np.asarray() do NOT use __array_function__ protocol.
          They use the lower-level __array__() method instead, which returns
          plain numpy arrays. This is by design in NumPy.

        - Scalar indexing (arr[0]) returns plain Python scalars without units.
          This is expected behavior for ndarray subclasses.

        - For internal calculations, use raw arrays (e.g., mesh._points) instead
          of unit-aware arrays to avoid unit propagation issues.

        Parameters
        ----------
        func : callable
            NumPy function being called
        types : list
            Types of all arguments
        args : tuple
            Positional arguments to func
        kwargs : dict
            Keyword arguments to func

        Returns
        -------
        result
            Result with appropriate unit handling. A function not handled
            runs as on plain arrays when no operand has units, and is refused
            (TypeError) when one does.
        """
        # the units table (#1333) first; see _ARRAY_FUNCTION_UNITS. A
        # numpy function of a mesh variable's values loses their rows
        handler = _ARRAY_FUNCTION_UNITS.get(func)
        if handler is not None:
            return _lose_row_owner(handler(func, args, kwargs), args)

        # Supported numpy functions with unit handling
        HANDLED_FUNCTIONS = {}

        def implements(numpy_function):
            """Register an __array_function__ implementation for numpy functions."""

            def decorator(func_impl):
                HANDLED_FUNCTIONS[numpy_function] = func_impl
                return func_impl

            return decorator

        # Register handlers for common numpy functions
        @implements(np.array)
        def array_impl(arr, *args, **kwargs):
            """Preserve units when creating arrays from UnitAwareArray."""
            # Get units from the source array
            if hasattr(arr, "_units"):
                result_units = arr._units
                unit_checking = arr._unit_checking
                auto_convert = arr._auto_convert
            else:
                result_units = None
                unit_checking = True
                auto_convert = True

            # Create the array using numpy's default behavior
            result = np.asarray(arr, *args, **kwargs)

            # Wrap with units if present
            if result_units is not None:
                return UnitAwareArray(
                    result,
                    units=result_units,
                    unit_checking=unit_checking,
                    auto_convert=auto_convert,
                )
            return result

        @implements(np.cross)
        def cross_impl(a, b, *args, **kwargs):
            """Handle cross product with unit multiplication."""
            # Extract units
            a_units = getattr(a, "_units", None)
            b_units = getattr(b, "_units", None)
            for units in (a_units, b_units):     # pint's own error, in our words
                if units is not None and _is_offset_unit(units):
                    raise _offset_refusal("np.cross", units)

            # Compute cross product. numpy 2.0 removed the 2-D cross that
            # returned the scalar z-component, so emulate it for (...,2) inputs
            # (matching numpy 1.x behaviour) and delegate to np.cross for 3-D.
            aa = np.asarray(a)
            bb = np.asarray(b)
            if not args and not kwargs and aa.shape[-1] == 2 and bb.shape[-1] == 2:
                result = aa[..., 0] * bb[..., 1] - aa[..., 1] * bb[..., 0]
            else:
                result = np.cross(aa, bb, *args, **kwargs)

            # Determine result units
            if a_units is not None and b_units is not None:
                # Unit multiplication for cross product
                result_units = f"({a_units})*({b_units})"
            elif a_units is not None:
                result_units = a_units
            elif b_units is not None:
                result_units = b_units
            else:
                result_units = None

            # Wrap with units if present
            if result_units is not None:
                return UnitAwareArray(
                    result,
                    units=result_units,
                    unit_checking=getattr(a, "_unit_checking", True),
                    auto_convert=getattr(a, "_auto_convert", True),
                )
            return result

        @implements(np.dot)
        def dot_impl(a, b, *args, **kwargs):
            """Handle dot product with unit multiplication."""
            # Extract units
            a_units = getattr(a, "_units", None)
            b_units = getattr(b, "_units", None)
            for units in (a_units, b_units):     # pint's own error, in our words
                if units is not None and _is_offset_unit(units):
                    raise _offset_refusal("np.dot", units)

            # Compute dot product
            result = np.dot(np.asarray(a), np.asarray(b), *args, **kwargs)

            # Determine result units
            if a_units is not None and b_units is not None:
                # Unit multiplication for dot product
                result_units = f"({a_units})*({b_units})"
            elif a_units is not None:
                result_units = a_units
            elif b_units is not None:
                result_units = b_units
            else:
                result_units = None

            # Wrap with units if present and result is array
            if result_units is not None and not np.isscalar(result):
                return UnitAwareArray(
                    result,
                    units=result_units,
                    unit_checking=getattr(a, "_unit_checking", True),
                    auto_convert=getattr(a, "_auto_convert", True),
                )
            # a scalar result (two vectors) keeps its units too (#1333)
            if result_units is not None and np.ndim(result) == 0:
                import underworld3 as uw
                return uw.function.quantity(float(result), result_units)
            return result

        @implements(np.concatenate)
        def concatenate_impl(arrays, *args, _join=np.concatenate, **kwargs):
            """Concatenate arrays with unit compatibility checking."""
            # Check that all arrays have compatible units
            units_list = [getattr(arr, "_units", None) for arr in arrays]

            # Get first non-None units as reference
            ref_units = None
            for units in units_list:
                if units is not None:
                    ref_units = units
                    break

            # One unit for the result: compatible units are converted to the
            # first array's (#1339: [m, km] was refused), and an operand
            # without units is refused, as + refuses it (it was labelled)
            if ref_units is not None:
                for arr, units in zip(arrays, units_list):
                    if units is None:
                        raise ValueError(
                            f"Cannot join an array in {ref_units} with one without "
                            f"units: give it its units")
                values = [_values_in(arr, ref_units, "a join") for arr in arrays]
            else:
                values = [np.asarray(arr) for arr in arrays]

            # Perform concatenation
            result = _join(values, *args, **kwargs)

            # Wrap with units if present
            if ref_units is not None:
                return UnitAwareArray(
                    result,
                    units=ref_units,
                    unit_checking=getattr(arrays[0], "_unit_checking", True),
                    auto_convert=getattr(arrays[0], "_auto_convert", True),
                )
            return result

        @implements(np.stack)
        def stack_impl(arrays, *args, **kwargs):
            """Stack arrays with unit compatibility checking."""
            # Use same logic as concatenate
            # the same units check, np.stack's own shape (it concatenated: #1333)
            return concatenate_impl(arrays, *args, _join=np.stack, **kwargs)

        @implements(np.vstack)
        def vstack_impl(arrays, *args, **kwargs):
            """Vertically stack arrays with unit compatibility checking."""
            # the same units check, np.vstack's own shape (it concatenated: #1333)
            return concatenate_impl(arrays, *args, _join=np.vstack, **kwargs)

        @implements(np.hstack)
        def hstack_impl(arrays, *args, **kwargs):
            """Horizontally stack arrays with unit compatibility checking."""
            # the same units check, np.hstack's own shape (it concatenated: #1333)
            return concatenate_impl(arrays, *args, _join=np.hstack, **kwargs)

        @implements(np.array_equal)
        def array_equal_impl(a1, a2, *args, **kwargs):
            """Equal after conversion to one unit (they compared raw magnitudes:
            #1339); a plain operand is read in that unit."""
            units = next((u for u in map(_operand_units, (a1, a2)) if u is not None), None)
            if units is None:
                return np.array_equal(np.asarray(a1), np.asarray(a2), *args, **kwargs)
            _refuse_a_point_against_a_difference((a1, a2), "np.array_equal")
            for x in (a1, a2):
                if _operand_units(x) is None:
                    _values_given_units(x, units, "np.array_equal")
            try:
                v1, v2 = (_values_in(x, units, "np.array_equal") for x in (a1, a2))
            except ValueError:
                return False
            if np.shape(v1) != np.shape(v2):
                return False
            if all(_operand_units(x) in (None, units) for x in (a1, a2)):
                return np.array_equal(v1, v2, *args, **kwargs)
            return bool(np.all(_compare_converted("equal", v1, v2, units)))

        @implements(np.allclose)
        def allclose_impl(a, b, *args, **kwargs):
            """Close after conversion to one unit (#1339), as np.isclose."""
            return bool(np.all(_af_isclose(np.isclose, (a, b) + tuple(args), kwargs)))

        @implements(np.shape)
        def shape_impl(a):
            """Return shape of array (units irrelevant for shape)."""
            return np.asarray(a).shape

        @implements(np.ndim)
        def ndim_impl(a):
            """Return number of dimensions (units irrelevant for ndim)."""
            return np.asarray(a).ndim

        @implements(np.size)
        def size_impl(a, axis=None):
            """Return size of array (units irrelevant for size)."""
            return np.size(np.asarray(a), axis)

        @implements(np.column_stack)
        def column_stack_impl(tup):
            """Column stack arrays with the units check (they were dropped: #1333)."""
            return concatenate_impl(tup, _join=np.column_stack)

        # (np.row_stack was removed in numpy 2.0; it aliased np.vstack, which is
        # already handled by vstack_impl above — no separate handler needed.)

        @implements(np.dstack)
        def dstack_impl(tup):
            """Depth stack arrays with the units check (they were dropped: #1333)."""
            return concatenate_impl(tup, _join=np.dstack)

        # Look up the handler
        if func not in HANDLED_FUNCTIONS:
            return _af_unhandled(func, args, kwargs)

        result = HANDLED_FUNCTIONS[func](*args, **kwargs)
        # a join, a product, a stack of a mesh variable's values no longer has
        # its rows: the counting global reductions refuse (#1374). A copy
        # of the same shape (np.array) keeps them.
        if func is np.array:
            _carry_row_owner(result, args[:1])
            return result
        return _lose_row_owner(result, args)


# Convenience functions for creating unit-aware arrays


# --- units for NumPy's functions (#1333) --------------------------------
# __array_function__ returned NotImplemented outside a short list, so np.sum,
# np.mean, np.linalg.norm, ... raised TypeError on an array with units. The
# table below gives each function the units of its result:
#
# * the methods' functions (sum, mean, std, var, max, min, prod, cumsum,
#   cumprod) run NumPy's own implementation, which calls the method: the
#   function form and the method form are one code path and cannot disagree;
# * same units: median, ptp, diff, sort, linalg.norm, the nan- reductions ...;
# * squared: nanvar;
# * products of the operands' units: einsum, inner, outer, tensordot, kron, vdot;
# * index functions (argmax, argsort, nonzero ...): plain integers.
#
# Any other function, on an array with units, is refused with a TypeError
# naming the way to get a plain answer. A plain answer with a warning was the
# alternative; it is not taken because the warning can be filtered and the bare
# number is the mislabelling this table removes, and because a refusal is what
# NumPy gave before (no code that runs today changes). On an array without
# units, every function runs as on a plain array.

def _lose_row_owner(result, operands):
    """A result computed from a mesh variable's values (a numpy function, a
    reduction along some axes) no longer knows their rows: mark it, so its
    counting global reductions refuse rather than count ghosts."""
    from .nd_array_callback import _ROWS_LOST

    def tagged(x):
        if isinstance(x, (list, tuple)):
            return any(map(tagged, x))
        return getattr(x, "_row_owner", None) is not None
    if isinstance(result, np.ndarray) and result.ndim > 0 and tagged(list(operands)):
        try:
            result._row_owner = _ROWS_LOST
        except AttributeError:
            pass                                 # a plain ndarray: no global reductions
    return result


def _carry_row_owner(result, operands):
    """Elementwise arithmetic keeps the rows: a result of the same shape as
    its tagged operands, all with one tag, takes that tag (a slice of a mesh
    variable's .array times 2 still counts each node once, #1374). A
    result derived from a tagged operand any other way is marked as having
    lost its rows, and its counting global reductions refuse."""
    from .nd_array_callback import _ROWS_LOST
    if not isinstance(result, np.ndarray) or result.ndim == 0:
        return
    tags = [getattr(x, "_row_owner", None) for x in operands if isinstance(x, np.ndarray)]
    tagged = [(x, t) for x, t in zip([x for x in operands if isinstance(x, np.ndarray)], tags)
              if t is not None]
    if not tagged:
        return
    first = tagged[0][1]
    same = all(t == first for _, t in tagged) and isinstance(first, tuple)
    tag = first if same and all(np.shape(x) == result.shape for x, _ in tagged) else _ROWS_LOST
    try:
        result._row_owner = tag
    except AttributeError:
        pass                     # a plain ndarray (a comparison): no global reductions


def _is_offset_unit(units, _cache={}):
    """An offset unit (degC, degF): pint's non-multiplicative units."""
    flag = _cache.get(units)
    if flag is None:
        from underworld3.scaling import units as ureg
        flag = not ureg.Quantity(1.0, units)._is_multiplicative
        _cache[units] = flag
    return flag


def _offset_refusal(what, units):
    return ValueError(
        f"{what} of an array in {units}, an offset unit, is refused: it has no "
        f"meaning for a temperature measured from an offset zero. Convert to an "
        f"absolute unit first (kelvin), or work with differences (delta_degC).")


def _offset_point_unit(x):
    """The offset unit (degC, degF) a uw.quantity is a point on, or None: such
    a quantity is held in kelvin and marked with ``_offset_unit`` (#1376)."""
    unit = getattr(x, "_offset_unit", None)
    if unit is None or getattr(x, "_pint_qty", None) is None:
        return None
    return unit


def _operand_units(x):
    """The pint Unit an operand carries, or None (plain numbers, unitless arrays)."""
    if isinstance(x, UnitAwareArray):
        return x._units
    if isinstance(x, np.ndarray) or np.isscalar(x) or x is None:
        return None
    point = _offset_point_unit(x)
    if point is not None:
        # a uw.quantity in degC is held in kelvin and marked as a point on its
        # scale: read it as the point it is, not as an absolute temperature
        from underworld3.scaling import units as ureg
        return ureg.Unit(point)
    units = getattr(x, "units", None)
    if units is not None and hasattr(x, "magnitude"):
        return getattr(units, "units", units) if not hasattr(units, "dimensionality") else units
    return None


def _operand_values(x):
    """An operand's plain values (a view for an array)."""
    if isinstance(x, UnitAwareArray):
        return x.view(np.ndarray)
    if isinstance(x, np.ndarray) or np.isscalar(x):
        return x
    point = _offset_point_unit(x)
    if point is not None:
        return np.asarray(x._pint_qty.to(point).magnitude)      # on its offset scale
    if hasattr(x, "magnitude") and hasattr(x, "units"):
        return np.asarray(x.magnitude)
    if isinstance(x, (list, tuple)):
        return type(x)(_operand_values(y) for y in x)
    return x


def _values_in(x, units, what):
    """An operand's values in ``units``; a plain operand is read in them."""
    x_units = _operand_units(x)
    if x_units is None or x_units == units:
        return _operand_values(x)
    from underworld3.scaling import units as ureg
    try:
        return ureg.Quantity(np.asarray(_operand_values(x)), x_units).to(units).magnitude
    except Exception as err:
        raise ValueError(
            f"{what} of operands in {x_units} and {units}: the units are not "
            f"compatible") from err


def _product_units(units_list, what):
    """The units of a product of operands: (pint Unit, 1.0), or (None, factor)
    for a dimensionless product, whose factor scales the plain result."""
    from underworld3.scaling import units as ureg
    product = 1 * ureg.dimensionless
    for units in units_list:
        if units is None:
            continue
        if _is_offset_unit(units):
            raise _offset_refusal(what, units)
        product = product * (1 * units)
    if product.dimensionless:
        return None, float(product.to("dimensionless").magnitude)
    return product.units, float(product.magnitude)


def _with_units(result, units, like=None):
    """A result with units: a quantity when 0-d, as the methods give, else an array."""
    if units is None:
        return result
    if np.ndim(result) == 0:
        import underworld3 as uw
        return uw.function.quantity(float(result), units)
    if like is not None:
        return like._wrap_result(np.asarray(result), units)
    return UnitAwareArray(np.asarray(result), units=units)


def _has_any_units(args, kwargs):
    def carries(x):
        if isinstance(x, (list, tuple)):
            return any(map(carries, x))
        return _operand_units(x) is not None
    return any(map(carries, args)) or any(map(carries, kwargs.values()))


def _plain_call(func, args, kwargs):
    return func(*[_operand_values(x) for x in args],
                **{k: _operand_values(v) for k, v in kwargs.items()})


def _af_method(func, args, kwargs):
    # NumPy's implementation calls the array's method of the same name
    return func._implementation(*args, **kwargs)


def _af_same_units(func, args, kwargs):
    units = _operand_units(args[0])
    if units is not None and _is_offset_unit(units):
        if func in (np.diff, np.ptp):
            # a difference of temperatures is a delta, as pint gives
            from underworld3.scaling import units as ureg
            units = (ureg.Quantity(1.0, units) - ureg.Quantity(1.0, units)).units
        elif func in (np.nansum, np.nancumsum, np.nanstd):
            raise _offset_refusal(f"np.{func.__name__}", units)
    for key in ("prepend", "append"):              # np.diff's edges, in the array's units
        if key in kwargs and units is not None:
            kwargs = {**kwargs, key: _values_in(kwargs[key], units, func.__name__)}
    result = _plain_call(func, args, kwargs)
    if func is np.linalg.norm:
        order = kwargs.get("ord", args[1] if len(args) > 1 else None)
        if order == 0:                             # a count of the non-zero entries
            return result
    return _with_units(result, units)


def _af_squared(func, args, kwargs):
    units = _operand_units(args[0])
    if units is not None:
        try:
            units = _units_to_the_power(units, 2.0)
        except Exception as err:
            raise _offset_refusal(func.__name__, _operand_units(args[0])) from err
    return _with_units(_plain_call(func, args, kwargs), units)


def _af_product(func, args, kwargs):
    operands = args[1:] if func is np.einsum else args[:2]
    if func is np.einsum and not isinstance(args[0], str):
        return _af_unhandled(func, args, kwargs)   # the interleaved form
    units, factor = _product_units([_operand_units(x) for x in operands], f"np.{func.__name__}")
    result = _plain_call(func, args, kwargs)
    if units is None:
        return result * factor if factor != 1.0 else result
    return _with_units(result, units)


def _af_cumulative_product(func, args, kwargs):
    raise ValueError(
        f"a cumulative product of an array with units has a different power of "
        f"the units in every entry, so no one unit for the result: take np.{func.__name__} "
        f"of the magnitudes (np.asarray(x)) and attach the units yourself")


def _is_temperature_difference(units):
    return str(units).startswith("delta_")


def _is_temperature(units):
    """A temperature (degC, degF, K, degR), not a temperature difference."""
    if _is_temperature_difference(units):
        return False
    from underworld3.scaling import units as ureg
    return dict(ureg.Quantity(1.0, units).dimensionality) == {"[temperature]": 1}


def _refuse_a_point_against_a_difference(operands, what):
    """A temperature (degC, K) and a temperature difference (delta_degC) are
    different quantities of one dimension: comparing them has no meaning, so
    it is refused (degC == delta_degC answered False, K == delta_degC
    converted)."""
    units = [u for u in map(_operand_units, operands) if u is not None]
    if any(map(_is_temperature, units)) and any(map(_is_temperature_difference, units)):
        raise ValueError(
            f"{what} of a temperature ({', '.join(str(u) for u in units)}) with a "
            f"temperature difference is refused: they are different quantities")


def _values_given_units(x, units, what):
    """``x``'s values in ``units``, for an operand that must say its units: a
    plain operand is refused unless it is zero (zero in any unit), as a join
    and + refuse one (a plain atol=2 next to an array in km meant 2 km)."""
    if _operand_units(x) is None:
        values = np.asarray(_operand_values(x))
        if values.size and np.any(values != 0):
            raise ValueError(
                f"{what}: a plain number next to an array in {units} does not say its "
                f"units; give it its units (a plain 0 is allowed)")
        return values
    return _values_in(x, units, what)


def _af_where(func, args, kwargs):
    """np.where(cond, x, y): x and y in one unit (the first with units; a plain
    branch is read in it); np.where(cond) gives indices."""
    if len(args) + len(kwargs) < 3:
        return _plain_call(func, args, kwargs)
    condition, x, y = (list(args) + [kwargs.get("x"), kwargs.get("y")])[:3]
    units = next((u for u in map(_operand_units, (x, y)) if u is not None), None)
    if units is None:
        return _plain_call(func, args, kwargs)
    values = [_values_given_units(v, units, "np.where") for v in (x, y)]
    return _with_units(np.where(np.asarray(_operand_values(condition)), *values), units)


def _af_clip(func, args, kwargs):
    """np.clip(a, lower, upper): the bounds in a's units (a plain bound is read
    in them; None is no bound)."""
    a = args[0]
    units = _operand_units(a)
    rest = list(args[1:])
    bounds = {}
    for i, key in enumerate(("a_min", "a_max")):
        alias = ("min", "max")[i]
        if i < len(rest):
            bounds[key] = rest[i]
        else:
            bounds[key] = kwargs.pop(key, kwargs.pop(alias, None))
    if units is None:
        return func(_operand_values(a), *(_operand_values(b) for b in bounds.values()),
                    **{k: _operand_values(v) for k, v in kwargs.items()})
    lower, upper = (None if b is None else _values_given_units(b, units, "np.clip")
                    for b in bounds.values())
    return _with_units(np.clip(_operand_values(a), lower, upper,
                               **{k: _operand_values(v) for k, v in kwargs.items()}), units)


def _af_isclose(func, args, kwargs):
    """np.isclose(a, b, rtol, atol) with units: a and b in one unit (a plain
    operand must be 0). atol, when given, is a quantity in compatible units,
    and for an offset unit it is a temperature DIFFERENCE: atol=q(0.5, "degC")
    means 0.5 degC apart, as q(0.5, "delta_degC") does. A plain atol is refused
    unless 0; numpy's default atol (1e-8) and rtol (1e-5) are taken as they
    are, the atol in the array's units. rtol is dimensionless."""
    a, b = args[0], args[1]
    rest = dict(zip(("rtol", "atol", "equal_nan"), args[2:]))
    rest.update(kwargs)
    units = next((u for u in map(_operand_units, (a, b)) if u is not None), None)
    if units is None:
        return np.isclose(np.asarray(_operand_values(a)), np.asarray(_operand_values(b)), **rest)
    _refuse_a_point_against_a_difference((a, b), "np.isclose")
    av, bv = (_values_given_units(x, units, "np.isclose") for x in (a, b))
    atol = rest.get("atol")
    if atol is not None:
        target = units
        atol_units = _operand_units(atol)
        if _is_offset_unit(units):
            from underworld3.scaling import units as ureg
            target = (ureg.Quantity(1.0, units) - ureg.Quantity(1.0, units)).units
            if atol_units is not None and _is_offset_unit(atol_units):
                # a tolerance is a difference: q(0.5, "degC") as 0.5 delta_degC
                atol = ureg.Quantity(np.asarray(_operand_values(atol)), f"delta_{atol_units}")
        rest["atol"] = _values_given_units(atol, target, "np.isclose's atol")
    if "rtol" in rest and _operand_units(rest["rtol"]) is not None:
        rest["rtol"] = _values_in(rest["rtol"], "dimensionless", "np.isclose's rtol")
    return np.isclose(av, bv, **rest)


def _af_plain(func, args, kwargs):
    return _plain_call(func, args, kwargs)


def _af_unhandled(func, args, kwargs):
    if not _has_any_units(args, kwargs):
        return _plain_call(func, args, kwargs)
    units = next(u for u in (_operand_units(x) for x in args) if u is not None) \
        if any(_operand_units(x) is not None for x in args) else "its units"
    raise TypeError(
        f"np.{func.__name__} is not defined for an array with units here: a plain "
        f"answer would read as a bare number. Call it on the magnitudes "
        f"(np.asarray(x) or x.magnitude, in {units}) and attach the units the "
        f"result should carry.")


def _array_function_table():
    table = {}
    for name in ("sum", "mean", "std", "var", "max", "min", "amax", "amin",
                 "prod", "cumsum"):
        table[getattr(np, name)] = _af_method
    for name in ("cumprod", "nancumprod"):
        table[getattr(np, name)] = _af_cumulative_product
    # shape-only functions: the same values, the same units
    for name in ("reshape", "copy", "transpose", "squeeze", "ravel", "swapaxes",
                 "expand_dims", "moveaxis", "broadcast_to", "tile", "repeat", "flip",
                 "roll", "take", "zeros_like", "ones_like", "empty_like"):
        table[getattr(np, name)] = _af_same_units
    for name in ("median", "nanmedian", "ptp", "diff", "sort", "round", "around",
                 "nansum", "nanmean", "nanstd", "nanmax", "nanmin", "nancumsum",
                 "average", "percentile", "nanpercentile", "quantile", "nanquantile"):
        if hasattr(np, name):
            table[getattr(np, name)] = _af_same_units
    table[np.linalg.norm] = _af_same_units
    table[np.nanvar] = _af_squared
    table[np.where] = _af_where
    table[np.clip] = _af_clip
    table[np.isclose] = _af_isclose
    for name in ("einsum", "inner", "outer", "tensordot", "kron", "vdot"):
        table[getattr(np, name)] = _af_product
    for name in ("argmax", "argmin", "argsort", "nanargmax", "nanargmin",
                 "nonzero", "count_nonzero", "argwhere", "flatnonzero"):
        table[getattr(np, name)] = _af_plain
    return table


_ARRAY_FUNCTION_UNITS = _array_function_table()


def _involves_offset(*operands):
    for x in operands:
        units = _operand_units(x)
        if units is not None and _is_offset_unit(units):
            return True
    return False


_ABSOLUTE_TEMPERATURES = frozenset({"kelvin", "degree_Rankine"})


def _compare_converted(name, a, b, units):
    """A comparison of converted values, equal within a few ulps of the
    conversion: for an offset unit the conversion goes through kelvin, so the
    rounding scales with the absolute temperature (the scale's zero added)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    zero = 0.0
    if _is_offset_unit(units):
        from underworld3.scaling import units as ureg
        zero = abs(float(ureg.Quantity(0.0, "kelvin").to(units).magnitude))
    # non-finite entries compare exactly (inf - inf is nan; nan stays unequal)
    finite = np.isfinite(a) & np.isfinite(b)
    with np.errstate(invalid="ignore"):
        scale = np.maximum(np.abs(a), np.abs(b)) + zero
        close = np.where(finite, np.abs(a - b) <= 16 * np.finfo(float).eps * scale, a == b)
    if name == "equal":
        return close
    if name == "not_equal":
        return ~close
    if name in ("less", "greater"):
        return getattr(np, name)(a, b) & ~close
    return getattr(np, name[:-6])(a, b) | close      # less_equal, greater_equal


def _offset_arithmetic(op, left, right):
    """+ and - with an offset unit, by pint's rules on the whole arrays: a
    temperature plus a delta is a temperature, a difference of temperatures is
    a delta, a sum of temperatures is refused."""
    import operator
    from underworld3.scaling import units as ureg

    def quantity(x):
        return ureg.Quantity(np.asarray(_operand_values(x), dtype=float),
                             _operand_units(x) or ureg.dimensionless)
    def plain_zero(x):
        return _operand_units(x) is None and not np.any(np.asarray(_operand_values(x)))

    # a plain 0 added to a point, or taken from it, is the same point, as
    # q + 0 keeps a uw.quantity's mark (#1385); 0 - point stays a negation
    if plain_zero(right) and _involves_offset(left):
        return _with_units(np.array(_operand_values(left), dtype=float), _operand_units(left))
    if op == "add" and plain_zero(left) and _involves_offset(right):
        return _with_units(np.array(_operand_values(right), dtype=float), _operand_units(right))

    lq, rq = quantity(left), quantity(right)
    if op == "sub":
        # The rule of uw.quantity (#1376): follow pint where its answer does not
        # depend on the offset scale written and is what is meant, refuse
        # otherwise. absolute - point is a difference on the point's scale
        # (pint would label K - degC kelvin, so the absolute temperature is
        # taken to the point's scale first); point - absolute is refused (it
        # means a step down, where pint reads the absolute temperature as such);
        # difference - point is refused (not a temperature on any scale).
        l_point, r_point = _is_offset_unit(lq.units), _is_offset_unit(rq.units)
        l_absolute = str(lq.units) in _ABSOLUTE_TEMPERATURES
        r_absolute = str(rq.units) in _ABSOLUTE_TEMPERATURES
        if l_point and r_absolute:
            raise ValueError(
                f"a temperature in {lq.units} less an absolute temperature in {rq.units} "
                f"is refused: pint reads the absolute temperature as such, not as the "
                f"step down that is meant. Give the step as a temperature difference "
                f"(delta_{lq.units}), or convert both to kelvin.")
        if r_point and str(lq.units).startswith("delta_"):
            raise ValueError(
                f"a temperature difference in {lq.units} less a temperature in "
                f"{rq.units} (an offset scale) is refused: it is not a temperature on "
                f"any scale, and its value would depend on the scale written. Subtract "
                f"the difference from the temperature instead.")
        if l_absolute and r_point:
            lq = lq.to(rq.units)
        if r_point and str(lq.units) == "dimensionless" and not np.any(lq.magnitude):
            # 0 - T is -T: the negation of a point, refused as np.negative is
            raise _offset_refusal("a negation", rq.units)
    try:
        result = getattr(operator, op)(lq, rq)
    except Exception as err:
        offset = next(u for u in map(_operand_units, (left, right))
                      if u is not None and _is_offset_unit(u))
        raise _offset_refusal("a sum" if op == "add" else "a difference", offset) from err
    return _with_units(result.magnitude, result.units)


def _plain_binop(ufunc, left, right):
    """The operators' arithmetic on plain views: it does not come back to
    __array_ufunc__. An operand that opts out of ufuncs (__array_ufunc__ =
    None) gets NotImplemented, as the base operator gave it."""
    for x in (left, right):
        if getattr(type(x), "__array_ufunc__", True) is None:
            return NotImplemented
    return ufunc(_operand_values(left), _operand_values(right))


def _arithmetic(name, inputs):
    """np.add / subtract / multiply / divide of operands with units: the
    operator's answer (unit checks, conversion, unit algebra)."""
    import operator
    op = _ARITHMETIC_UFUNCS[name]
    left, right = inputs
    if isinstance(left, UnitAwareArray):
        result = getattr(operator, op)(left, right)
    else:
        result = getattr(right, f"__r{op}__")(left)
    if result is NotImplemented:
        raise TypeError(f"np.{name} is not supported between {type(left).__name__} "
                        f"and {type(right).__name__}")
    return result


def _is_pint_quantity(x):
    import pint
    return isinstance(x, pint.Quantity)


def _is_quantity(x):
    """A pint quantity or a uw quantity: on the left of an operator, it defers
    to the array (pint by the upcast registry, UWQuantity by NotImplemented)."""
    if _is_pint_quantity(x):
        return True
    from underworld3.function.quantities import UWQuantity
    return isinstance(x, UWQuantity)


def _from_pint(x):
    """A quantity (pint or ours) as an array with units, for the operators."""
    return UnitAwareArray(np.asarray(_operand_values(x)), units=_operand_units(x))


def _register_with_pint():
    """Tell pint to defer to UnitAwareArray: without it, a pint quantity on the
    left of an operator took the array for a plain one, so (2 m) * (array in m)
    was labelled m and (2 s) / (array in m) s. Pint then returns NotImplemented
    and the array's reflected operator gives the product its units."""
    try:
        import pint.compat as pint_compat
        key = f"{UnitAwareArray.__module__}.{UnitAwareArray.__qualname__}"
        pint_compat.upcast_type_map[key] = UnitAwareArray
    except (ImportError, AttributeError):               # a pint without the upcast registry
        import warnings
        warnings.warn("this pint has no upcast registry: a pint quantity on the left of a "
                      "UnitAwareArray will take the array as plain numbers", RuntimeWarning)


_register_with_pint()


def create_unit_aware_array(data, units=None, **kwargs):
    """
    Convenience function to create a UnitAwareArray.

    Parameters
    ----------
    data : array-like
        Input data
    units : str, optional
        Units for the array
    **kwargs : dict
        Additional arguments passed to UnitAwareArray

    Returns
    -------
    UnitAwareArray
        Array with unit tracking
    """
    return UnitAwareArray(data, units=units, **kwargs)


def zeros_with_units(shape, units, dtype=float, **kwargs):
    """
    Create a zero-filled UnitAwareArray with specified units.

    Parameters
    ----------
    shape : tuple
        Shape of the array
    units : str
        Units for the array
    dtype : data-type, optional
        Data type of the array
    **kwargs : dict
        Additional arguments passed to UnitAwareArray

    Returns
    -------
    UnitAwareArray
        Zero-filled array with units
    """
    data = np.zeros(shape, dtype=dtype)
    return UnitAwareArray(data, units=units, **kwargs)


def ones_with_units(shape, units, dtype=float, **kwargs):
    """
    Create a ones-filled UnitAwareArray with specified units.

    Parameters
    ----------
    shape : tuple
        Shape of the array
    units : str
        Units for the array
    dtype : data-type, optional
        Data type of the array
    **kwargs : dict
        Additional arguments passed to UnitAwareArray

    Returns
    -------
    UnitAwareArray
        Ones-filled array with units
    """
    data = np.ones(shape, dtype=dtype)
    return UnitAwareArray(data, units=units, **kwargs)


def full_with_units(shape, fill_value, units, dtype=None, **kwargs):
    """
    Create a UnitAwareArray filled with a specified value and units.

    Parameters
    ----------
    shape : tuple
        Shape of the array
    fill_value : scalar
        Fill value for the array
    units : str
        Units for the array
    dtype : data-type, optional
        Data type of the array
    **kwargs : dict
        Additional arguments passed to UnitAwareArray

    Returns
    -------
    UnitAwareArray
        Filled array with units
    """
    data = np.full(shape, fill_value, dtype=dtype)
    return UnitAwareArray(data, units=units, **kwargs)


# Test and demonstration function
def test_unit_aware_array():
    """Test the UnitAwareArray functionality."""
    print("Testing UnitAwareArray...")

    try:
        # Basic creation
        length = UnitAwareArray([1, 2, 3], units="m")
        time = UnitAwareArray([1, 2, 3], units="s")

        print(f"✓ Created length array: {length}")
        print(f"✓ Created time array: {time}")

        # Unit-preserving operations
        doubled_length = length * 2
        print(f"✓ Scalar multiplication: {doubled_length}")
        assert doubled_length.units == "m"

        # Unit compatibility checking
        try:
            total = length + time  # Should fail
            assert False, "Should have raised ValueError"
        except ValueError as e:
            print(f"✓ Unit compatibility checking: {e}")

        # Same units addition
        more_length = UnitAwareArray([4, 5, 6], units="m")
        total_length = length + more_length
        print(f"✓ Same units addition: {total_length}")
        assert total_length.units == "m"

        # Unit conversion
        length_mm = length.to_units("mm")
        print(f"✓ Unit conversion: {length_mm}")

        # Callback functionality preserved
        def on_change(array, info):
            print(f"📢 Callback: {info['operation']} on array with units {array.units}")

        length.set_callback(on_change)
        length[0] = 10  # Should trigger callback

        print("✓ All UnitAwareArray tests passed!")
        return True

    except Exception as e:
        print(f"✗ Test failed: {e}")
        import traceback

        traceback.print_exc()
        return False


if __name__ == "__main__":
    test_unit_aware_array()


def _to_nondim_ndarray(value, units=None):
    """Reduce a possibly unit-carrying array to a plain non-dimensional ndarray.

    The semi-Lagrangian trace-back, the DM point-location and all variable
    storage operate in the mesh's NON-DIMENSIONAL coordinate/value space
    (UW3 issue #267): every array entering that arithmetic must be a plain
    ndarray of non-dimensional values. This is the single reduction used
    by every coordinate / velocity / forcing unwrap in ``systems.ddt``.

    Parameters
    ----------
    value : array-like, UnitAwareArray, or Pint quantity
        The array to reduce. A plain ndarray with ``units=None`` is
        assumed to be non-dimensional already and is returned unchanged.
    units : pint.Unit or str, optional
        Units known out-of-band (e.g. from ``uw.get_units``) to attach
        to a plain array before non-dimensionalising. Ignored when
        ``value`` already carries units; ``None`` or ``"dimensionless"``
        means no attachment.

    Returns
    -------
    numpy.ndarray or original type
        Non-dimensional plain array (unit-carrying input), or ``value``
        unchanged (plain input with no ``units`` supplied).
    """
    carries_units = isinstance(value, UnitAwareArray) or hasattr(value, "magnitude")
    if not carries_units and units and str(units) != "dimensionless":
        value = UnitAwareArray(np.asarray(value), units=units)
        carries_units = True
    if not carries_units:
        return value
    # TODO(BUG): a raw pint.Quantity input reaches uw.non_dimensionalise(),
    # which crashes when reference scales are active (units.py protocol 5,
    # invalid `dimensionality=` kwarg). Pre-existing — the unified unwrap
    # sites had the same hasattr("magnitude") gate, and the DDt data paths
    # only ever supply UnitAwareArray/plain ndarray from uw.function
    # evaluate/global_evaluate. Fix belongs in units.py. See #328.
    import underworld3 as uw

    nd = uw.non_dimensionalise(value)
    if isinstance(nd, UnitAwareArray):
        return np.array(nd)
    if hasattr(nd, "magnitude"):
        return nd.magnitude
    if hasattr(nd, "value"):
        return nd.value
    return np.asarray(nd)


# --- #1332: a slice of a units-aware variable's .array is read-only ---

_WRITE_THROUGH_HINT = (
    "a slice of a variable's .array with units is a converted copy of its "
    "values, so a write into it would be lost: write through the variable "
    "instead, e.g. T.array[:2] = value or T.array[:2] *= 2")


_INDEXED_COPY_HINT = (
    "a slice of a variable's .array by a list, an index array or a mask is a "
    "copy of its values (numpy's fancy indexing), so a write into it would be "
    "lost: write through the variable instead, e.g. T.array[[0, 2]] = value or "
    "T.array[[0, 2]] *= 2, or take .copy() for a scratch array")


def _refuse_a_write_into_a_slice(hint=_WRITE_THROUGH_HINT):
    raise ValueError(hint)


def _write_targets(func, args, kwargs):
    """The arrays a numpy function writes into: out=, and the destination of
    copyto / put / place / putmask / fill_diagonal (by position or keyword)."""
    out = kwargs.get("out", None)
    targets = list(out) if isinstance(out, tuple) else [out]
    if func in (np.copyto, np.put, np.place, np.putmask, np.fill_diagonal):
        targets.append(args[0] if args else
                       kwargs.get("dst", kwargs.get("a", kwargs.get("arr"))))
    return targets


class _ConvertedSlice(UnitAwareArray):
    """Read-only converted slice of a units-aware variable's ``.array``.
    Writes are refused with a hint; in-place operators return new arrays;
    copies and results are ordinary (writable) UnitAwareArrays."""

    _hint = _WRITE_THROUGH_HINT

    def __setitem__(self, key, value):
        _refuse_a_write_into_a_slice(self._hint)

    def fill(self, value):
        _refuse_a_write_into_a_slice(self._hint)

    def __array_ufunc__(self, ufunc, method, *inputs, out=None, **kwargs):
        if out is not None:
            for o in out:
                if isinstance(o, _ConvertedSlice):
                    _refuse_a_write_into_a_slice(o._hint)
        if method == "at" and inputs and isinstance(inputs[0], _ConvertedSlice):
            _refuse_a_write_into_a_slice(inputs[0]._hint)
        return super().__array_ufunc__(ufunc, method, *inputs, out=out, **kwargs)

    def __array_function__(self, func, types, args, kwargs):
        for t in _write_targets(func, args, kwargs):
            if isinstance(t, _ConvertedSlice):
                _refuse_a_write_into_a_slice(t._hint)
        return super().__array_function__(func, types, args, kwargs)

    # Views of the slice stay read-only slices, with the hint: numpy's own
    # view methods keep the subclass and the read-only flag.
    def reshape(self, *shape, order="C"):
        return np.ndarray.reshape(self, *shape, order=order)

    def squeeze(self, axis=None):
        return np.ndarray.squeeze(self, axis=axis)

    def transpose(self, *axes):
        return np.ndarray.transpose(self, *axes)

    def _plain(self):
        return UnitAwareArray(np.ndarray.view(self, np.ndarray).copy(),
                              units=self._units, unit_checking=self._unit_checking,
                              auto_convert=self._auto_convert)

    def copy(self, order="C"):
        out = super().copy(order=order)
        return out if type(out) is UnitAwareArray else self._plain()

    # In-place operators return a new array: `T.array[k] op= x` then stores
    # it through the variable, which converts it; a held slice is rebound.
    def __iadd__(self, other):
        return self + other

    def __isub__(self, other):
        return self - other

    def __imul__(self, other):
        return self * other

    def __itruediv__(self, other):
        return self / other

    def __ifloordiv__(self, other):
        return self // other

    def __imod__(self, other):
        return self % other

    def __ipow__(self, other):
        return self ** other

    def __imatmul__(self, other):
        return self @ other


class _IndexedCopy(_ConvertedSlice):
    """A fancy-index slice (a list, an index array, a mask) of a variable's
    ``.array`` shown as stored (#1337): numpy gives a copy, so it is
    read-only, as a converted slice is, with a hint that says so."""

    _hint = _INDEXED_COPY_HINT


class _StoredView(UnitAwareArray):
    """A units-aware ``.array`` that IS the stored numbers: no conversion was
    needed to show them (without reference quantities, a field in SI units is
    stored as it is shown). A slice of it is a view, and a write into it lands,
    rank-local, as numpy's views do (#1332). Through ``__setitem__``,
    ``+=`` and ``-=`` a value with units is converted to the array's units, and
    a different dimension is refused; ``*=`` and ``/=`` refuse a value that
    would change its units. Other write paths (``fill``, ``.flat``, a reshaped
    view's setitem, ``**=``, a ufunc's ``out=``) write plain numbers as numpy
    does and do not check units: a known limit, shared with development."""

    def _in_my_units(self, value, difference=False, with_units=False):
        from ..scaling import units as ureg
        qty = getattr(value, "_pint_qty", None)
        if qty is None and getattr(value, "units", None) is not None \
                and hasattr(value, "magnitude"):
            qty = ureg.Quantity(np.asarray(value.magnitude), str(value.units))
        if qty is None:
            return getattr(value, "magnitude", value)
        import pint
        target = self._units
        reason = "a different dimension"
        if difference and not ureg.Quantity(1, target)._is_multiplicative:
            # Adding to an offset unit (degC) adds a difference (delta_degC).
            target = f"delta_{target}"
            reason = "not a difference in its units (or a different dimension)"
        try:
            converted = np.asarray(qty.to(target).magnitude)
            # += and -= go through the units dispatch of the in-place
            # ufuncs (#1333), which refuses a plain number into an
            # array with units: hand it the converted value with its units
            return UnitAwareArray(converted, units=target) if with_units else converted
        except pint.DimensionalityError as error:
            raise ValueError(
                f"cannot write a value in {qty.units} into an array in "
                f"{self._units}: {reason}") from error

    def _dimensionless(self, value):
        units = getattr(value, "units", None)
        if units is None:
            return getattr(value, "magnitude", value)
        from ..scaling import units as ureg
        qty = getattr(value, "_pint_qty", None)
        if qty is None:
            qty = ureg.Quantity(np.asarray(value.magnitude), str(units))
        if not qty.dimensionless:
            raise ValueError(
                f"an in-place product or quotient by a value in {qty.units} would "
                f"change the units of an array in {self._units}: compute a new "
                f"array instead (a = a * value)")
        return np.asarray(qty.to("dimensionless").magnitude)

    def __setitem__(self, key, value):
        super().__setitem__(key, self._in_my_units(value))

    def __iadd__(self, other):
        return super().__iadd__(self._in_my_units(other, difference=True, with_units=True))

    def __isub__(self, other):
        return super().__isub__(self._in_my_units(other, difference=True, with_units=True))

    def __imul__(self, other):
        return super().__imul__(self._dimensionless(other))

    def __itruediv__(self, other):
        return super().__itruediv__(self._dimensionless(other))
