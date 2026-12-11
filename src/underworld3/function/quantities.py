"""
UWQuantity - Simplified unit-aware quantities for Underworld3

This is a simplified implementation following the MeshVariable pattern:
- Stores dimensional values (what user sees via .value)
- Provides non-dimensional values (what solver sees via .data)
- All arithmetic delegated to Pint
- No UnitAwareExpression complexity

Design Principles:
1. UWQuantity is just a number with units - nothing more
2. Arithmetic uses Pint directly, returns UWQuantity
3. .value = dimensional (user view), .data = non-dimensional (solver view)
4. No symbolic complexity - that belongs in UWexpression
"""

import sympy
import numpy as np
from typing import Union, Optional, Any


def _is_unit_aware_array(x):
    """A UnitAwareArray (imported late: the module imports this one)."""
    from underworld3.utilities.unit_aware_array import UnitAwareArray
    return isinstance(x, UnitAwareArray)


class UWQuantity:
    """
    A number with units.

    Simple, clean, Pint-backed. Follows the MeshVariable pattern:
    - .value → dimensional (what user sees)
    - .data → non-dimensional (what solver sees)
    - .units → Pint Unit object

    All arithmetic is delegated to Pint. No symbolic complexity.

    Parameters
    ----------
    value : float, int, array-like
        The numerical value (dimensional)
    units : str or Pint Unit, optional
        Units specification (e.g., "Pa*s", "cm/year", "K")

    Examples
    --------
    >>> viscosity = uw.quantity(1e21, "Pa*s")
    >>> viscosity.value  # 1e21 (dimensional)
    >>> viscosity.data   # 1.0 (non-dimensional, if model is set up)
    >>> viscosity.units  # <Unit('pascal * second')>

    >>> # Arithmetic via Pint
    >>> T1 = uw.quantity(1000, "kelvin")
    >>> T2 = uw.quantity(273, "kelvin")
    >>> dT = T1 - T2  # UWQuantity(727, "kelvin")
    """

    def __init__(
        self,
        value: Union[float, int, np.ndarray],
        units: Optional[str] = None,
        _normalise_offset: bool = True,
    ):
        """
        Initialize a UWQuantity.

        Parameters
        ----------
        value : float, int, or array-like
            The dimensional value
        units : str or Pint Unit, optional
            Units specification
        _normalise_offset : bool, default True
            Internal. When True (the user-input boundary), an offset
            temperature unit (``degC`` / ``degF``) is converted to absolute
            kelvin on construction so that the stored quantity is always
            multiplicative — no internal code (arithmetic, non-dimensional-
            isation) ever meets a non-multiplicative unit. Set False only on
            the output boundary (:meth:`to`) so a ``.to("degC")`` display
            result is allowed to keep its offset unit.
        """
        from ..scaling import units as ureg

        # Store value as numpy array or scalar
        if isinstance(value, (list, tuple)):
            self._value = np.asarray(value)
        elif isinstance(value, np.ndarray):
            self._value = value
        else:
            # Scalar - store directly
            self._value = value

        # Handle units
        if units is not None:
            # Accept both strings and Pint Unit objects
            if hasattr(units, 'dimensionality'):
                # Already a Pint Unit
                self._pint_unit = units
            else:
                # String - parse it
                self._pint_unit = ureg.parse_expression(units).units

            # Create Pint Quantity for arithmetic. Use the registry Quantity
            # constructor (value, unit) rather than ``value * unit``: the
            # latter raises OffsetUnitCalculusError for offset temperature
            # units (degC/degF), since ``scalar * degC`` is ambiguous in Pint.
            self._pint_qty = ureg.Quantity(self._value, self._pint_unit)

            # Input boundary: normalise an offset temperature unit (degC/degF)
            # to absolute kelvin, so the stored quantity is multiplicative and
            # no internal code meets a non-multiplicative unit. The user still
            # reads it back in degC via .to("degC"). Multiplicative temperature
            # units (kelvin, delta_degC) and all non-temperature units are left
            # untouched.
            if _normalise_offset and self._is_offset_temperature(self._pint_qty):
                # remembered: a point on an offset scale cannot be scaled
                # (#1376), though it is stored in kelvin
                self._offset_unit = str(self._pint_qty.units)
                self._pint_qty = self._pint_qty.to(ureg.kelvin)
                self._value = self._pint_qty.magnitude
                self._pint_unit = self._pint_qty.units
        else:
            self._pint_unit = None
            self._pint_qty = None

        # Cache for non-dimensional value (computed lazily)
        self._nd_value_cache = None
        self._nd_value_valid = False

    @staticmethod
    def _is_offset_temperature(pint_qty) -> bool:
        """True if ``pint_qty`` carries a non-multiplicative (offset)
        temperature unit such as ``degC`` / ``degF``.

        These are the units for which scalar multiplication (``value * unit``,
        ``qty * 2``) is ambiguous in Pint and raises ``OffsetUnitCalculusError``
        — so they must not persist on a stored quantity. Detected via Pint's own
        ``_is_multiplicative`` flag, which is False for offset units and True for
        absolute kelvin/rankine *and* for a temperature difference
        (``delta_degC``, correctly left alone). The ``[temperature]`` guard keeps
        the kelvin conversion at the call site well-defined.
        """
        try:
            if not pint_qty.check("[temperature]"):
                return False
            return not pint_qty._is_multiplicative
        except Exception:
            return False

    @classmethod
    def _from_pint(cls, pint_qty, model_registry=None):
        """
        Create UWQuantity from a Pint Quantity object.

        This is used by Model.to_model_units() and other internal methods
        that work with Pint quantities directly.

        Parameters
        ----------
        pint_qty : pint.Quantity
            A Pint Quantity object
        model_registry : pint.UnitRegistry, optional
            Model-specific registry (for model units)

        Returns
        -------
        UWQuantity
            New quantity with the Pint quantity's value and units
        """
        value = pint_qty.magnitude
        units = pint_qty.units
        return cls(value, units)

    # =========================================================================
    # Core Properties - The MeshVariable Pattern
    # =========================================================================

    @property
    def value(self) -> Union[float, np.ndarray]:
        """
        Dimensional value (what the user sees).

        Returns
        -------
        float or np.ndarray
            The value in the quantity's units
        """
        return self._value

    @property
    def data(self) -> Union[float, np.ndarray]:
        """
        Non-dimensional value (what the solver sees).

        Returns the value scaled by the model's reference quantities.
        If no model is registered or no scaling is active, returns the
        dimensional value.

        Returns
        -------
        float or np.ndarray
            Non-dimensional value for solver use
        """
        if self._nd_value_valid:
            return self._nd_value_cache

        # Compute non-dimensional value
        self._nd_value_cache = self._compute_nd_value()
        self._nd_value_valid = True
        return self._nd_value_cache

    def _compute_nd_value(self) -> Union[float, np.ndarray]:
        """Compute the non-dimensional value using model scaling."""
        import underworld3 as uw

        # If no units, value is already "non-dimensional"
        if self._pint_unit is None:
            return self._value

        # Try to get scaling from model
        try:
            model = uw.get_default_model()
            if model is not None and model.has_units():
                # Get the scale factor for our dimensionality
                scale = model.get_scale_for_dimensionality(self.dimensionality)
                if scale is not None:
                    # Extract scalar from scale (may be Pint Quantity)
                    if hasattr(scale, 'magnitude'):
                        scale_value = scale.magnitude
                    else:
                        scale_value = float(scale)

                    if scale_value != 0:
                        # Convert to base units first, then scale
                        base_value = self._pint_qty.to_base_units().magnitude
                        return base_value / scale_value
        except Exception:
            pass

        # Fallback: return dimensional value
        return self._value

    @property
    def magnitude(self) -> Union[float, np.ndarray]:
        """Alias for .value (Pint compatibility)."""
        return self.value

    @property
    def units(self):
        """
        Get the Pint Unit object.

        Returns
        -------
        pint.Unit or None
            The unit, or None if dimensionless
        """
        return self._pint_unit

    @property
    def has_units(self) -> bool:
        """Check if this quantity has units."""
        return self._pint_unit is not None

    @property
    def dimensionality(self) -> dict:
        """
        Get the Pint dimensionality dictionary.

        Returns
        -------
        dict
            e.g., {'[length]': 1, '[time]': -1} for velocity
        """
        if self._pint_qty is not None:
            return dict(self._pint_qty.dimensionality)
        return {}

    # =========================================================================
    # Unit Conversion Methods
    # =========================================================================

    def to(self, target_units: str) -> 'UWQuantity':
        """
        Convert to different units.

        Parameters
        ----------
        target_units : str
            Target units (e.g., "m/s", "km", "degC")

        Returns
        -------
        UWQuantity
            New quantity with converted value and units
        """
        if self._pint_qty is None:
            raise ValueError("Cannot convert dimensionless quantity")

        converted = self._pint_qty.to(target_units)
        # Output boundary: a .to("degC")/.to("degF") display result is allowed
        # to keep its offset unit — do NOT re-normalise it back to kelvin
        # (normalisation is an input-only concern). For all other targets this
        # is a no-op (the unit is already multiplicative).
        result = UWQuantity(
            converted.magnitude, converted.units, _normalise_offset=False
        )
        if self._is_offset_temperature(converted):
            # A temperature shown on an offset scale is a point on it, marked as a
            # quantity given in degC is, so q - q.to("degC") is a difference
            # (#1376). q.to("K") stays unmarked: an absolute temperature.
            result._offset_unit = str(converted.units)
        return result

    def to_base_units(self) -> 'UWQuantity':
        """Convert to SI base units."""
        if self._pint_qty is None:
            return self

        base = self._pint_qty.to_base_units()
        return UWQuantity(base.magnitude, base.units)

    def to_reduced_units(self) -> 'UWQuantity':
        """Simplify units by canceling common factors."""
        if self._pint_qty is None:
            return self

        reduced = self._pint_qty.to_reduced_units()
        return UWQuantity(reduced.magnitude, reduced.units)

    def to_compact(self) -> 'UWQuantity':
        """Convert to most readable unit representation."""
        if self._pint_qty is None:
            return self

        compact = self._pint_qty.to_compact()
        return UWQuantity(compact.magnitude, compact.units)

    # =========================================================================
    # Arithmetic - Pure Pint Delegation
    # =========================================================================

    def __add__(self, other: Union['UWQuantity', float, int]) -> 'UWQuantity':
        """Addition via Pint."""
        if _is_unit_aware_array(other):
            # the array's reflected operator gives an array with units, as it
            # does for a pint quantity (#1333)
            return NotImplemented

        from .expressions import UWexpression
        other = self._temperature_from_raw_pint(other)

        if isinstance(other, UWQuantity):
            if self._pint_qty is not None and other._pint_qty is not None:
                offset = self._offset_sum(other, +1)
                if offset is not None:
                    return offset
                result = self._pint_qty + other._pint_qty
                return UWQuantity(result.magnitude, result.units)
            else:
                # One or both dimensionless
                return UWQuantity(self._value + other._value, self._pint_unit or other._pint_unit)

        # Handle UWexpression
        if isinstance(other, UWexpression):
            # Delegate to UWexpression's __radd__
            return NotImplemented

        # Handle SymPy expressions - LAZY EVALUATION approach
        if isinstance(other, sympy.Basic):
            if self._pint_qty is not None:
                # Wrap self in UWexpression first, then add symbolically
                # This preserves unit information AND the symbolic structure for diff/subs
                # Use Pint's LaTeX format for readable names (e.g., "300\ \mathrm{K}")
                # Uniqueness handled by _unique_name_generation via \hspace trick
                latex_name = f"{self._pint_qty:~L}"
                wrapped_self = UWexpression(
                    latex_name,
                    self,  # Store the full UWQuantity - Transparent Container
                    _unique_name_generation=True
                )
                # Symbolic addition: UWexpression (symbol) + sympy expr
                # Result is a sympy Add - preserves structure for differentiation
                return wrapped_self + other
            else:
                # No units - return plain SymPy result
                return self._value + other

        # Scalar addition
        if self._pint_qty is not None:
            result = self._pint_qty + other
            return self._same_point(UWQuantity(result.magnitude, result.units))
        else:
            return UWQuantity(self._value + other)

    def __radd__(self, other):
        """Right addition: ``other + self``, with the operands in that order (a
        refusal names them as written)."""
        other = self._temperature_from_raw_pint(other)
        if isinstance(other, UWQuantity):
            return other.__add__(self)
        return self.__add__(other)

    def __sub__(self, other: Union['UWQuantity', float, int]) -> 'UWQuantity':
        """Subtraction via Pint."""
        if _is_unit_aware_array(other):
            # the array's reflected operator gives an array with units, as it
            # does for a pint quantity (#1333)
            return NotImplemented

        from .expressions import UWexpression
        other = self._temperature_from_raw_pint(other)

        if isinstance(other, UWQuantity):
            if self._pint_qty is not None and other._pint_qty is not None:
                offset = self._offset_sum(other, -1)
                if offset is not None:
                    return offset
                result = self._pint_qty - other._pint_qty
                return UWQuantity(result.magnitude, result.units)
            else:
                return UWQuantity(self._value - other._value, self._pint_unit or other._pint_unit)

        # Handle UWexpression: delegate to UWexpression.__rsub__, as __add__ does,
        # which keeps a symbolic operand lazy so each side is scaled by its own
        # units (#758)
        if isinstance(other, UWexpression):
            return NotImplemented

        # Handle SymPy expressions - use LAZY EVALUATION like __add__
        if isinstance(other, sympy.Basic):
            if self._pint_qty is not None:
                # Wrap self in UWexpression first, then subtract symbolically
                # This preserves unit information AND the symbolic structure
                # Use Pint's LaTeX format for readable names
                latex_name = f"{self._pint_qty:~L}"
                wrapped_self = UWexpression(
                    latex_name,
                    self,  # Store the full UWQuantity - Transparent Container
                    _unique_name_generation=True
                )
                # Symbolic subtraction: UWexpression (symbol) - sympy expr
                # Result preserves structure for differentiation
                return wrapped_self - other
            else:
                return self._value - other

        if self._pint_qty is not None:
            result = self._pint_qty - other
            return self._same_point(UWQuantity(result.magnitude, result.units))
        else:
            return UWQuantity(self._value - other)

    def __rsub__(self, other):
        """Right subtraction: other - self."""
        from .expressions import UWexpression
        other = self._temperature_from_raw_pint(other)

        if isinstance(other, UWQuantity):
            return other.__sub__(self)

        # Handle UWexpression: UWexpression - UWQuantity is handled by UWexpression.__sub__
        # This handles: sympy.Basic - UWQuantity
        if isinstance(other, sympy.Basic):
            if self._pint_qty is not None:
                # LAZY EVALUATION approach (like __add__):
                # Wrap self in UWexpression first, preserving the full UWQuantity.
                # This ensures evaluate() knows the value has units and won't re-scale it.
                #
                # RED FLAG: Never embed bare numbers (self._value) in symbolic expressions!
                # Bare numbers get re-dimensionalized during evaluation, causing unit bugs.
                latex_name = f"{self._pint_qty:~L}"
                wrapped_self = UWexpression(
                    latex_name,
                    self,  # Store the full UWQuantity - Transparent Container
                    _unique_name_generation=True
                )
                # Symbolic subtraction: sympy expr - UWexpression (symbol)
                # Result preserves structure and unit information for evaluation
                return other - wrapped_self
            else:
                return other - self._value

        if self._pint_qty is not None:
            if getattr(self, "_offset_unit", None) is not None:
                # pint takes only a plain zero here, and 0 - q is -q: refused
                # as a negation (it gave -293.15 K)
                return -self
            result = other - self._pint_qty
            return UWQuantity(result.magnitude, result.units)
        else:
            return UWQuantity(other - self._value)

    def _temperature_from_raw_pint(self, other):
        """A raw pint TEMPERATURE operand as a UWQuantity, when ``self`` has units,
        so a point keeps its mark and a pint delta is a difference (#1376).
        Anything else is left to pint, which refuses ``2 + 3 m`` and ``2 + 3 K``
        as it should."""
        import pint
        if (self._pint_qty is not None
                and isinstance(other, pint.Quantity) and not isinstance(other, UWQuantity)
                and other.dimensionality == other._REGISTRY.kelvin.dimensionality):
            return UWQuantity(other.magnitude, str(other.units))
        return other

    def _same_point(self, result):
        """``result`` of ``self`` plus or minus a plain number (pint takes only a
        zero beside a temperature): the same point, so marked as ``self`` is. It
        lost the mark, and sum([q]) * 2 doubled the absolute temperature."""
        unit = getattr(self, "_offset_unit", None)
        return result if unit is None else result._marked_point(unit)

    def _marked_point(self, unit):
        """``self`` marked as a point on the offset scale ``unit`` (degC, degF)."""
        self._offset_unit = unit
        return self

    @staticmethod
    def _is_temperature_difference_unit(q):
        return q is not None and str(q.units).startswith("delta_")

    @staticmethod
    def _shown(magnitude):
        """A magnitude for a message: ``:g`` for a number, as printed for an array."""
        try:
            return f"{magnitude:g}"
        except (TypeError, ValueError):
            return str(magnitude)

    def _point_shown(self):
        unit = self._offset_unit
        return f"{self._shown(self._pint_qty.to(unit).magnitude)} {unit}"

    @staticmethod
    def _absolute_temperature(q):
        """A temperature quantity that is neither a marked point nor a difference
        (``delta_`` unit): an absolute temperature, such as 300 K."""
        return (getattr(q, "_offset_unit", None) is None and q._pint_qty is not None
                and q._pint_qty.dimensionality == q._pint_qty._REGISTRY.kelvin.dimensionality
                and not UWQuantity._is_temperature_difference_unit(q._pint_qty))

    def _offset_sum(self, other, sign):
        """``self + sign*other`` for two quantities with units, when either is a
        point on an offset scale (degC, degF) (#1376).

        The rule: follow pint where its answer does not depend on the offset scale
        the point was written on and is what the expression means, and refuse
        otherwise. 20 degC and 68 degF are the same temperature, so any result must
        be the same for both; and ``q - 5 K`` means a step down, where pint reads
        5 K as an absolute temperature.
        - point - point is a difference (pint's ``delta_`` unit);
        - point +/- difference (a ``delta_`` unit) is a point, still marked;
        - an absolute temperature (300 K) - point is a difference, in ``delta_`` of
          the point's scale;
        - refused: point + point and difference - point (each would depend on the
          scale; a difference less a point is not a temperature on any scale);
          point + absolute temperature (pint refuses it); point - absolute
          temperature (pint reads the absolute temperature as such, not as the
          step down that is meant)."""
        mine = getattr(self, "_offset_unit", None)
        theirs = getattr(other, "_offset_unit", None)
        if mine is None and theirs is None:
            return None
        if mine is not None and theirs is not None:
            if sign > 0:
                raise ValueError(
                    f"addition of two temperatures in an offset unit "
                    f"({self._point_shown()} + {other._point_shown()}): a point on an "
                    f"offset scale does not add to another. Add a temperature difference, "
                    f"uw.quantity(..., \"delta_{mine}\"), or convert both to kelvin, q.to(\"K\").")
            registry = self._pint_qty._REGISTRY
            a = registry.Quantity(self._pint_qty.to(mine).magnitude, mine)
            b = registry.Quantity(other._pint_qty.to(mine).magnitude, mine)
            result = a - b                                           # delta_<mine>
            return UWQuantity(result.magnitude, str(result.units))
        if mine is not None:
            if self._absolute_temperature(other):
                if sign > 0:
                    why = ("pint refuses it: an absolute temperature is not a step on "
                           "an offset scale")
                else:
                    registry = self._pint_qty._REGISTRY
                    pint_reads = (registry.Quantity(self._pint_qty.to(mine).magnitude, mine)
                                  - other._pint_qty)
                    why = (f"pint reads {other._pint_qty:~} as an absolute temperature "
                           f"and gives the point's distance from it, "
                           f"{self._shown(pint_reads.magnitude)} {pint_reads.units:~}, "
                           f"not a step down")
                raise ValueError(
                    f"{self._point_shown()} {'+' if sign > 0 else '-'} {other._pint_qty:~}: "
                    f"a point on an offset scale and an absolute temperature do not "
                    f"{'add' if sign > 0 else 'subtract'}: {why}. Give the step as a "
                    f"temperature difference, uw.quantity(..., \"delta_{mine}\").")
            result = self._pint_qty + sign * other._pint_qty
            return UWQuantity(result.magnitude, result.units)._marked_point(mine)
        # other is the point
        if sign < 0:
            if self._is_temperature_difference_unit(self._pint_qty):
                raise ValueError(
                    f"{self._pint_qty:~} - {other._point_shown()}: a temperature difference "
                    f"less a temperature on an offset scale is not a temperature on any "
                    f"scale, and its value would depend on the scale written. For a "
                    f"temperature below the point, subtract the difference from the point "
                    f"(q - dT); for the difference of two temperatures, subtract the points "
                    f"(q2 - q1).")
            # absolute - point: a difference, in delta_ of the point's scale
            kelvin = (self._pint_qty - other._pint_qty).to("kelvin").magnitude
            registry = self._pint_qty._REGISTRY
            result = registry.Quantity(kelvin, "kelvin").to(f"delta_{theirs}")
            return UWQuantity(result.magnitude, str(result.units))
        if self._absolute_temperature(self):
            raise ValueError(
                f"{self._pint_qty:~} + {other._point_shown()}: an absolute temperature and a "
                f"point on an offset scale do not add (pint refuses it: an absolute "
                f"temperature is not a step on an offset scale). Give the step as a "
                f"temperature difference, uw.quantity(..., \"delta_{theirs}\"), or add "
                f"absolute temperatures, q.to(\"K\").")
        result = self._pint_qty + other._pint_qty
        return UWQuantity(result.magnitude, result.units)._marked_point(theirs)

    def _refuse_scaling_an_offset_temperature(self, operation):
        """A temperature given in an offset unit (degC, degF) is a point on that
        scale, stored in kelvin; scaling it (20 degC * 2) doubled the absolute
        temperature silently, where pint refuses the operation (#1376)."""
        unit = getattr(self, "_offset_unit", None)
        if unit is not None:
            raise ValueError(
                f"{operation} of {self._shown(self._pint_qty.to(unit).magnitude)} {unit}: a temperature "
                f"in an offset unit is a point on that scale and cannot be "
                f"{ {'multiplication': 'multiplied', 'division': 'divided', 'power': 'raised to a power'}.get(operation, 'scaled') }. "
                f"Convert it to an absolute temperature first, q.to(\"K\"), or give a "
                f"temperature difference, uw.quantity(..., \"delta_{unit}\").")

    def __mul__(self, other: Union['UWQuantity', float, int]) -> 'UWQuantity':
        """Multiplication via Pint."""
        self._refuse_scaling_an_offset_temperature("multiplication")
        if isinstance(other, UWQuantity):
            other._refuse_scaling_an_offset_temperature("multiplication")
        if _is_unit_aware_array(other):
            # the array's reflected operator gives an array with units, as it
            # does for a pint quantity (#1333)
            return NotImplemented

        if isinstance(other, UWQuantity):
            if self._pint_qty is not None and other._pint_qty is not None:
                result = self._pint_qty * other._pint_qty
                return UWQuantity(result.magnitude, result.units)
            elif self._pint_qty is not None:
                result = self._pint_qty * other._value
                return UWQuantity(result.magnitude, result.units)
            elif other._pint_qty is not None:
                result = self._value * other._pint_qty
                return UWQuantity(result.magnitude, result.units)
            else:
                return UWQuantity(self._value * other._value)
        else:
            # Handle UnitAwareArray - Pint doesn't properly combine units with UnitAwareArray
            # We need to manually combine units and multiply values
            from ..utilities.unit_aware_array import UnitAwareArray
            if isinstance(other, UnitAwareArray):
                other_units = other.units
                if self._pint_qty is not None and other_units is not None:
                    # Both have units - combine them via Pint
                    from ..scaling import units as ureg
                    combined_units = (1 * self._pint_unit * other_units).units
                    # Multiply numeric values (extract numpy from UnitAwareArray)
                    result_values = self._value * np.array(other)
                    # Return UnitAwareArray with combined units
                    return UnitAwareArray(result_values, units=combined_units)
                elif self._pint_qty is not None:
                    # Only self has units
                    result_values = self._value * np.array(other)
                    return UnitAwareArray(result_values, units=self._pint_unit)
                elif other_units is not None:
                    # Only other has units
                    result_values = self._value * np.array(other)
                    return UnitAwareArray(result_values, units=other_units)
                else:
                    # Neither has units - return plain numpy
                    return self._value * np.array(other)

            # Check if other is a UWexpression - handle specially to preserve units
            # Import here to avoid circular import
            from .expressions import UWexpression
            if isinstance(other, UWexpression):
                # Both may have units - combine them via Pint
                other_units = other.units
                if self._pint_qty is not None and other_units is not None:
                    # Both have units - compute combined units
                    from ..scaling import units as ureg
                    combined_units = (1 * self._pint_unit * other_units).units
                    # Create SymPy product using values
                    sympy_product = self._value * other.value
                    # Return UWexpression with combined units
                    return UWexpression(
                        f"({self}*{other.name})",
                        UWQuantity(sympy_product, combined_units),
                        _unique_name_generation=True
                    )
                elif self._pint_qty is not None:
                    # Only self has units
                    sympy_product = self._value * other.value
                    return UWexpression(
                        f"({self}*{other.name})",
                        UWQuantity(sympy_product, self._pint_unit),
                        _unique_name_generation=True
                    )
                elif other_units is not None:
                    # Only other has units
                    sympy_product = self._value * other.value
                    return UWexpression(
                        f"({self}*{other.name})",
                        UWQuantity(sympy_product, other_units),
                        _unique_name_generation=True
                    )
                else:
                    # Neither has units - just delegate to SymPy
                    return NotImplemented

            # Handle SymPy expressions - LAZY EVALUATION approach
            # Keep UWQuantity in the expression tree so get_units() can find it later
            if isinstance(other, sympy.Basic):
                if self._pint_qty is not None:
                    # Check if the result will be numeric (concrete) or symbolic
                    test_product = self._value * other

                    if test_product.is_number:
                        # Concrete numeric result - compute combined units directly
                        from ..units import get_units
                        other_units = get_units(other)
                        if other_units is not None:
                            combined_units = self._pint_unit * other_units
                        else:
                            combined_units = self._pint_unit
                        return UWexpression(
                            f"({self}*sympy)",
                            UWQuantity(float(test_product), combined_units),
                            _unique_name_generation=True
                        )
                    else:
                        # LAZY EVALUATION: Keep UWQuantity in expression tree
                        # Wrap self in UWexpression first, then do symbolic multiplication
                        # This preserves unit information for later get_units() traversal
                        # Use Pint's LaTeX format for readable symbol names (e.g., "300\ \mathrm{K}")
                        latex_name = f"{self._pint_qty:~L}"
                        wrapped_self = UWexpression(
                            latex_name,
                            self,  # Store the full UWQuantity - Transparent Container
                            _unique_name_generation=True
                        )
                        # Symbolic multiplication: UWexpression (symbol) * sympy expr
                        # Result is sympy expression containing wrapped_self
                        return wrapped_self * other
                else:
                    # No units - return plain SymPy result
                    return self._value * other

            # Scalar multiplication
            if self._pint_qty is not None:
                result = self._pint_qty * other
                return UWQuantity(result.magnitude, result.units)
            else:
                return UWQuantity(self._value * other)

    def __rmul__(self, other):
        """Right multiplication."""
        return self.__mul__(other)

    def __truediv__(self, other: Union['UWQuantity', float, int]) -> 'UWQuantity':
        self._refuse_scaling_an_offset_temperature("division")
        if isinstance(other, UWQuantity):
            other._refuse_scaling_an_offset_temperature("division")
        return self._truediv(other)

    def _truediv(self, other: Union['UWQuantity', float, int]) -> 'UWQuantity':
        """Division via Pint."""
        if _is_unit_aware_array(other):
            # the array's reflected operator gives an array with units, as it
            # does for a pint quantity (#1333)
            return NotImplemented

        if isinstance(other, UWQuantity):
            if self._pint_qty is not None and other._pint_qty is not None:
                result = self._pint_qty / other._pint_qty
                return UWQuantity(result.magnitude, result.units)
            elif self._pint_qty is not None:
                result = self._pint_qty / other._value
                return UWQuantity(result.magnitude, result.units)
            elif other._pint_qty is not None:
                result = self._value / other._pint_qty
                return UWQuantity(result.magnitude, result.units)
            else:
                return UWQuantity(self._value / other._value)
        else:
            # Check if other is a UWexpression - handle specially to preserve units
            from .expressions import UWexpression
            if isinstance(other, UWexpression):
                other_units = other.units
                if self._pint_qty is not None and other_units is not None:
                    # Both have units - compute combined units (self / other)
                    from ..scaling import units as ureg
                    combined_units = (1 * self._pint_unit / other_units).units
                    sympy_quotient = self._value / other.value
                    return UWexpression(
                        f"({self}/{other.name})",
                        UWQuantity(sympy_quotient, combined_units),
                        _unique_name_generation=True
                    )
                elif self._pint_qty is not None:
                    # Only self has units
                    sympy_quotient = self._value / other.value
                    return UWexpression(
                        f"({self}/{other.name})",
                        UWQuantity(sympy_quotient, self._pint_unit),
                        _unique_name_generation=True
                    )
                elif other_units is not None:
                    # Only other has units - result has 1/other_units
                    from ..scaling import units as ureg
                    combined_units = (1 / other_units).units
                    sympy_quotient = self._value / other.value
                    return UWexpression(
                        f"({self}/{other.name})",
                        UWQuantity(sympy_quotient, combined_units),
                        _unique_name_generation=True
                    )
                else:
                    # Neither has units - just delegate to SymPy
                    return NotImplemented

            # Handle SymPy expressions - use LAZY EVALUATION
            # RED FLAG: Never embed bare numbers (self._value) in symbolic expressions!
            # Bare numbers get re-dimensionalized during evaluation, causing unit bugs.
            if isinstance(other, sympy.Basic):
                if self._pint_qty is not None:
                    # LAZY EVALUATION approach:
                    # Wrap self in UWexpression first, preserving the full UWQuantity.
                    latex_name = f"{self._pint_qty:~L}"
                    wrapped_self = UWexpression(
                        latex_name,
                        self,  # Store the full UWQuantity - Transparent Container
                        _unique_name_generation=True
                    )
                    # Symbolic division: UWexpression (symbol) / sympy expr
                    return wrapped_self / other
                else:
                    # No units - return plain SymPy result
                    return self._value / other

            if self._pint_qty is not None:
                result = self._pint_qty / other
                return UWQuantity(result.magnitude, result.units)
            else:
                return UWQuantity(self._value / other)

    def __rtruediv__(self, other):
        """Right division: other / self.

        LAZY EVALUATION approach (same as __rsub__ and __add__):
        Wrap self in UWexpression first, preserving the full UWQuantity.
        This ensures evaluate() knows the value has units and won't re-scale it.

        RED FLAG: Never embed bare numbers (self._value) in symbolic expressions!
        Bare numbers get re-dimensionalized during evaluation, causing unit bugs.
        """
        self._refuse_scaling_an_offset_temperature("division")
        from .expressions import UWexpression

        # Handle SymPy types - use LAZY EVALUATION
        if isinstance(other, sympy.Basic):
            if self._pint_qty is not None:
                # LAZY EVALUATION approach:
                # Wrap self in UWexpression first, preserving the full UWQuantity.
                # This ensures evaluate() knows the value has units and won't re-scale it.
                latex_name = f"{self._pint_qty:~L}"
                wrapped_self = UWexpression(
                    latex_name,
                    self,  # Store the full UWQuantity - Transparent Container
                    _unique_name_generation=True
                )
                # Symbolic division: sympy expr / UWexpression (symbol)
                # Result preserves structure and unit information for evaluation
                return other / wrapped_self
            else:
                return other / self._value

        # Python scalars with Pint
        if self._pint_qty is not None:
            result = other / self._pint_qty
            return UWQuantity(result.magnitude, result.units)
        else:
            return UWQuantity(other / self._value)

    def __pow__(self, exponent: Union[float, int]) -> 'UWQuantity':
        """Exponentiation via Pint."""
        self._refuse_scaling_an_offset_temperature("power")
        if self._pint_qty is not None:
            result = self._pint_qty ** exponent
            return UWQuantity(result.magnitude, result.units)
        else:
            return UWQuantity(self._value ** exponent)

    def __neg__(self) -> 'UWQuantity':
        """Negation."""
        unit = getattr(self, "_offset_unit", None)
        if unit is not None:
            # -(20 degC) would be -20 degC, -(68 degF) -20 degF: the same temperature
            # negating to two (253.15 K and 244.26 K) has no physical meaning
            # (#1376). A difference is what is meant.
            raise ValueError(
                f"negation of {self._point_shown()}: a temperature on an offset scale "
                f"cannot be negated; the answer would depend on the scale written. "
                f"Negate a temperature difference, uw.quantity(..., \"delta_{unit}\"), "
                f"or the difference of two temperatures.")
        if self._pint_qty is not None:
            result = -self._pint_qty
            return UWQuantity(result.magnitude, result.units)
        else:
            return UWQuantity(-self._value)

    # =========================================================================
    # Comparisons - Via Pint
    # =========================================================================

    def _compare(self, other, op):
        """Compare through pint when both sides carry units: a UWQuantity or a
        pint quantity on the other side (#1376: 20 K == 20 K read False,
        and 20 K < 30 K raised, with a pint quantity on either side)."""
        import pint
        if isinstance(other, UWQuantity):
            if self._pint_qty is not None and other._pint_qty is not None:
                return op(self._pint_qty, other._pint_qty)
            return op(self._value, other._value)
        if isinstance(other, pint.Quantity) and self._pint_qty is not None:
            # in base units: a pint quantity in an offset unit (20 degC) is a
            # point on its scale, compared with this one (stored in kelvin)
            return op(self._pint_qty.to_base_units(), other.to_base_units())
        return op(self._value, other)

    def __lt__(self, other):
        import operator
        return self._compare(other, operator.lt)

    def __le__(self, other):
        import operator
        return self._compare(other, operator.le)

    def __gt__(self, other):
        import operator
        return self._compare(other, operator.gt)

    def __ge__(self, other):
        import operator
        return self._compare(other, operator.ge)

    def __eq__(self, other):
        import operator
        return self._compare(other, operator.eq)

    def __ne__(self, other):
        return not self.__eq__(other)

    # =========================================================================
    # SymPy Compatibility
    # =========================================================================

    def _sympy_(self):
        """
        SymPy protocol - controls how SymPy converts this object.

        For quantities WITH units: raise SympifyError to force SymPy to
        return NotImplemented, which triggers our __rmul__/__radd__ etc.

        For quantities WITHOUT units: return the numeric value.
        """
        from sympy.core.sympify import SympifyError

        # If we have units, don't let SymPy consume us silently
        # This forces SymPy to return NotImplemented so our __rmul__ gets called
        if self._pint_unit is not None:
            raise SympifyError(self)

        # No units - safe to return numeric value
        if isinstance(self._value, np.ndarray):
            return sympy.Matrix(self._value.tolist())
        try:
            return sympy.Float(float(self._value))
        except (TypeError, ValueError):
            return sympy.sympify(self._value)

    def _numeric_value(self):
        """The value as a numpy array, or None for one numpy cannot read as a number."""
        try:
            value = np.asarray(self._value)
            return value if np.iscomplexobj(value) else value.astype(float)
        except (TypeError, ValueError):
            # Sanctioned: a value that is not a number (a string, an object); the
            # realness questions below then answer "unknown", as SymPy would
            return None

    @property
    def is_extended_real(self):
        """True when the value is real (or :math:`\\pm\\infty`), as SymPy's assumption;
        None (unknown) for NaN or a value that is not a number.

        A UW expression holding this quantity reports its realness from here. Without
        it every constitutive parameter given with units was "not known real", and
        SymPy evaluated each power over a sum containing one in the complex plane
        (#823).
        """
        if isinstance(self._value, sympy.Basic):
            return self._value.is_extended_real
        value = self._numeric_value()
        if value is None or np.any(np.isnan(value)):
            return None
        return bool(np.all(np.imag(value) == 0))

    @property
    def is_finite(self):
        """True when the value is finite, as SymPy's assumption (``yield_stress = oo``
        is real but not finite); None for NaN or a value that is not a number."""
        if isinstance(self._value, sympy.Basic):
            return self._value.is_finite
        value = self._numeric_value()
        if value is None or np.any(np.isnan(value)):
            return None
        return bool(np.all(np.isfinite(value)))

    def __float__(self):
        """Convert to float."""
        return float(self._value)

    def diff(self, *args, **kwargs):
        """Derivative of a constant is zero."""
        return 0

    # =========================================================================
    # Display
    # =========================================================================

    def __str__(self) -> str:
        """String representation matching UWexpression style: value [units]."""
        if self._pint_unit is not None:
            return f"{self._value} [{self._pint_unit}]"
        return str(self._value)

    def __repr__(self) -> str:
        """User-friendly representation matching UWexpression style: value [units]."""
        if self._pint_unit is not None:
            return f"{self._value} [{self._pint_unit}]"
        return str(self._value)

    def __format__(self, format_spec: str) -> str:
        """Formatted representation matching UWexpression style."""
        if format_spec:
            formatted = format(self._value, format_spec)
        else:
            formatted = str(self._value)

        if self._pint_unit is not None:
            return f"{formatted} [{self._pint_unit}]"
        return formatted

    # =========================================================================
    # Jupyter Display Methods
    # =========================================================================

    def _repr_latex_(self):
        """LaTeX representation for Jupyter notebooks."""
        value = self._value

        # Format value for LaTeX
        if isinstance(value, float):
            # Use scientific notation for very small/large numbers
            if value != 0 and (abs(value) < 0.01 or abs(value) >= 10000):
                value_latex = f"{value:.2e}".replace('e', r' \times 10^{') + '}'
            else:
                value_latex = str(value)
        else:
            value_latex = str(value)

        # Format units for LaTeX
        if self._pint_unit is not None:
            units_str = str(self._pint_unit).replace('**', '^').replace('*', r' \cdot ')
            return f"${value_latex} \\; \\mathrm{{{units_str}}}$"
        else:
            return f"${value_latex}$"

    def _repr_mimebundle_(self, **kwargs):
        """
        MIME bundle for Jupyter display - highest priority representation.

        This method has ABSOLUTE HIGHEST PRIORITY in Jupyter's display system.
        """
        return {
            'text/latex': self._repr_latex_(),
            'text/plain': repr(self),
        }

    def _ipython_display_(self):
        """
        IPython/Jupyter display hook - ABSOLUTE highest priority.

        Shows the quantity with units in LaTeX format.
        """
        try:
            from IPython.display import display, Latex

            latex_str = self._repr_latex_()
            display(Latex(latex_str))
        except ImportError:
            # IPython not available - silent fallback
            pass



def from_raw_pint(value):
    """A raw pint Quantity (``1e-6 * uw.units.m**2 / uw.units.s``) as a
    UWQuantity, so every setter that takes a uw.quantity takes the raw form the
    same way (#1306); anything else is returned unchanged."""
    import pint
    if isinstance(value, pint.Quantity) and not isinstance(value, UWQuantity):
        return quantity(value.magnitude, str(value.units))     # the factory uw.quantity is
    return value


def quantity(
    value: Union[float, int, np.ndarray],
    units: Optional[str] = None
) -> UWQuantity:
    """
    Create a unit-aware quantity.

    Parameters
    ----------
    value : float, int, or array-like
        The numerical value
    units : str, optional
        Units specification (e.g., "Pa*s", "cm/year", "K")

    Returns
    -------
    UWQuantity
        Unit-aware quantity

    Examples
    --------
    >>> viscosity = uw.quantity(1e21, "Pa*s")
    >>> velocity = uw.quantity(5, "cm/year")
    >>> dT = uw.quantity(1000, "K") - uw.quantity(273, "K")
    """
    return UWQuantity(value, units)


def _register_with_pint():
    """Make pint hand arithmetic with a UWQuantity to the UWQuantity.

    With a pint Quantity on the left, pint read a UWQuantity on the right as a
    bare number: (6 m) / uw.quantity(2, "m") gave 3 1/m*m, (6 m) * (2 m) gave
    12 m, and (6 m) + (2 m) raised. Registered as an upcast type, pint returns
    NotImplemented and Python calls the UWQuantity's reflected operator, which
    carries both operands' units.
    """
    import pint.compat as compat
    name = f"{UWQuantity.__module__}.{UWQuantity.__qualname__}"
    compat.upcast_type_map[name] = UWQuantity
    if name not in compat.upcast_type_names:
        compat.upcast_type_names = tuple(compat.upcast_type_names) + (name,)


_register_with_pint()
