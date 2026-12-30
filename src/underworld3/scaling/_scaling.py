"""
Utilities to convert between dimensional and non-dimensional values.
"""

from __future__ import print_function, absolute_import
import underworld3 as uw
from ._utils import TransformedDict
from pint import UnitRegistry

u = UnitRegistry()

# NOTE: Angles (degree, radian) remain dimensionless in Pint's default behavior.
# Adding an [angle] dimension requires deeper Pint customization that's not
# straightforward with the current API. For Params, this works fine because:
#   - Param(45.0, units="degree") has expected dimensionality {}
#   - CLI "45 degree" also has dimensionality {}
#   - They match, so angle parameters work correctly
# The limitation is that bare number + angle won't error, but this is a
# broader Pint issue that would need upstream changes or a custom registry.


# Define planetary and geophysical units for Earth, planetary, and stellar sciences
# These units are commonly needed for geodynamics, planetary science, and astrophysics
def _add_planetary_units(registry):
    """Add planetary, geophysical, and astronomical units to the registry."""

    # === PLANETARY MASSES ===
    # Inner Solar System
    registry.define("earth_mass = 5.97217e24 * kg = M_earth = M_e = M_⊕")
    registry.define("moon_mass = 7.342e22 * kg = M_moon = M_lunar")
    registry.define("mars_mass = 6.4171e23 * kg = M_mars")
    registry.define("venus_mass = 4.8675e24 * kg = M_venus")
    registry.define("mercury_mass = 3.3011e23 * kg = M_mercury")

    # Outer Solar System
    registry.define("jupiter_mass = 1.8982e27 * kg = M_jupiter = M_j = M_♃")
    registry.define("saturn_mass = 5.6834e26 * kg = M_saturn")
    registry.define("uranus_mass = 8.6810e25 * kg = M_uranus")
    registry.define("neptune_mass = 1.02413e26 * kg = M_neptune")

    # Stellar
    registry.define("solar_mass = 1.98847e30 * kg = M_sun = M_sol = M_☉")

    # === PLANETARY RADII ===
    # Inner Solar System
    registry.define("earth_radius = 6.3781e6 * m = R_earth = R_e = R_⊕")
    registry.define("moon_radius = 1.7374e6 * m = R_moon = R_lunar")
    registry.define("mars_radius = 3.3895e6 * m = R_mars")
    registry.define("venus_radius = 6.0518e6 * m = R_venus")
    registry.define("mercury_radius = 2.4397e6 * m = R_mercury")

    # Outer Solar System
    registry.define("jupiter_radius = 6.9911e7 * m = R_jupiter = R_j = R_♃")
    registry.define("saturn_radius = 5.8232e7 * m = R_saturn")
    registry.define("uranus_radius = 2.5362e7 * m = R_uranus")
    registry.define("neptune_radius = 2.4622e7 * m = R_neptune")

    # Stellar
    registry.define("solar_radius = 6.957e8 * m = R_sun = R_sol = R_☉")

    # === EARTH INTERNAL STRUCTURE ===
    registry.define("earth_core_radius = 3.485e6 * m = R_core")
    registry.define("earth_outer_core_radius = 3.485e6 * m = R_outer_core")
    registry.define("earth_inner_core_radius = 1.22e6 * m = R_inner_core")
    registry.define("mantle_depth = 2.89e6 * m = D_mantle")

    # === SURFACE GRAVITY ===
    registry.define("earth_gravity = 9.80665 * m/s**2 = g_earth = g_e = g_0")
    registry.define("moon_gravity = 1.62 * m/s**2 = g_moon")
    registry.define("mars_gravity = 3.71 * m/s**2 = g_mars")
    registry.define("jupiter_gravity = 24.79 * m/s**2 = g_jupiter")
    registry.define("solar_gravity = 274.0 * m/s**2 = g_sun = g_sol")


# Add planetary units to the registry
_add_planetary_units(u)

COEFFICIENTS = None

pint_degc_labels = ["degC", "degreeC", "degree_Celsius", "celsius"]


_FUNDAMENTAL = (("[length]", "length", "meter"), ("[time]", "time", "second"),
                ("[mass]", "mass", "kilogram"), ("[temperature]", "temperature", "kelvin"),
                ("[substance]", "substance", "mole"))


def _refuse_a_scales_write(*args, **kwargs):
    raise ValueError(
        "The scaling coefficients are set by the model's reference quantities. "
        "Change them with model.set_reference_quantities(...), or call "
        "uw.reset_default_model() first to set coefficients by hand for a "
        "script with no reference quantities.")


class _ModelScales(TransformedDict):
    """The current model's fundamental scales, read as scaling coefficients.
    They belong to the model's reference quantities, so a write is refused:
    it would be ignored, and the two would disagree. A held view reads them
    when it is read: references re-set before the first mesh show in it, and
    after a reset it reads what ``get_coefficients()`` would give."""
    __slots__ = ()

    __setitem__ = __delitem__ = setdefault = pop = update = popitem = clear = \
        staticmethod(_refuse_a_scales_write)

    def _refresh(self):
        current = _model_scales_dict()
        if current is None:
            current = dict(_module_coefficients())
        dict.clear(self)
        dict.update(self, current)
        return self

    def __getitem__(self, k):
        return TransformedDict.__getitem__(self._refresh(), k)

    def get(self, k, default=None):
        return TransformedDict.get(self._refresh(), k, default)

    def __contains__(self, k):
        return TransformedDict.__contains__(self._refresh(), k)

    def __iter__(self):
        return dict.__iter__(self._refresh())

    def __len__(self):
        return dict.__len__(self._refresh())

    def keys(self):
        return dict.keys(self._refresh())

    def values(self):
        return dict.values(self._refresh())

    def items(self):
        return dict.items(self._refresh())

    def copy(self):
        return dict(self.items())

    def __repr__(self):
        return dict.__repr__(self._refresh())


class _ModuleCoefficients(TransformedDict):
    """The module's own coefficients, which a script with no reference
    quantities may set by hand. A table held from before the references were
    set refuses a write while they are active, as the model's view does: the
    write would be ignored, and would come alive after a reset."""
    __slots__ = ()

    def _check(self):
        if _model_scales_dict() is not None:
            _refuse_a_scales_write()

    def __setitem__(self, k, v):
        self._check()
        return TransformedDict.__setitem__(self, k, v)

    def __delitem__(self, k):
        self._check()
        return TransformedDict.__delitem__(self, k)

    def setdefault(self, k, default=None):
        self._check()
        return TransformedDict.setdefault(self, k, default)

    def pop(self, *args):
        self._check()
        return TransformedDict.pop(self, *args)

    def update(self, *args, **kwargs):
        self._check()
        return TransformedDict.update(self, *args, **kwargs)

    def popitem(self):
        self._check()
        return dict.popitem(self)

    def clear(self):
        self._check()
        return dict.clear(self)


def _model_scales_dict():
    """The current model's fundamental scales as a plain dict, keyed as the
    coefficients are, where it has reference quantities; else None. A
    fundamental dimension the references leave out has the SI base unit, as in
    the model (#1284)."""
    model = uw.get_default_model()
    scales = getattr(model, "_fundamental_scales", None)
    if not scales or not model.has_units_active():
        return None
    return dict(TransformedDict(
        {key: scales[name] if name in scales else 1.0 * u.parse_expression(unit)
         for key, name, unit in _FUNDAMENTAL}))


def _model_scales():
    """The current model's fundamental scales, where it has reference
    quantities: the scales its mesh coordinates and ``uw.non_dimensionalise``
    use. None when the model has no references."""
    current = _model_scales_dict()
    if current is None:
        return None
    view = _ModelScales()
    dict.update(view, current)
    return view


def get_coefficients():
    """
    Returns the scaling coefficients that ``non_dimensionalise`` and
    ``dimensionalise`` use.

    With a model that has reference quantities, these are the model's
    fundamental scales, read only (#1474): a scale belongs to its model, so
    nothing is left over when the model is reset. With no reference
    quantities, the module's own dictionary, which a script may set by hand
    (meter, kilogram, year, kelvin and mole until it does).
    """
    model_scales = _model_scales()
    if model_scales is not None:
        return model_scales
    return _module_coefficients()


def _module_coefficients():
    global COEFFICIENTS
    if COEFFICIENTS is None:
        # filled past the write check: the defaults may be made while a
        # model's references are active
        COEFFICIENTS = _ModuleCoefficients()
        dict.update(COEFFICIENTS, TransformedDict({
            "[length]": 1.0 * u.meter,
            "[mass]": 1.0 * u.kilogram,
            "[time]": 1.0 * u.year,
            "[temperature]": 1.0 * u.degK,
            "[substance]": 1.0 * u.mole,
        }))
    return COEFFICIENTS


def non_dimensionalise(dimValue):
    """
    Non-dimensionalize (scale) provided quantity.

    This function uses pint to perform a dimension analysis and
    return a value scaled according to a set of scaling coefficients.

    The function is idempotent: calling it multiple times with the same
    input returns the same result. Non-dimensional arrays (plain numpy arrays,
    or UnitAwareArray with units=None or units='dimensionless') are returned
    unchanged, as they are already in non-dimensional form.

    Parameters
    ----------
    dimValue : pint.Quantity, UnitAwareArray, ndarray, or float
        A value to be non-dimensionalized.
        - pint.Quantity: Converted to non-dimensional value
        - UnitAwareArray with no units or dimensionless: Returned as-is (already ND)
        - Plain numpy array: Returned as-is (already ND)
        - Plain number (int/float): Returned as-is (assumed already ND)

    Returns
    -------
    float or ndarray
        The non-dimensional value.

    Example
    -------

    >>> import underworld as uw
    >>> u = uw.scaling.units

    >>> # Characteristic values of the system
    >>> half_rate = 0.5 * u.centimeter / u.year
    >>> model_height = 600e3 * u.meter
    >>> refViscosity = 1e24 * u.pascal * u.second
    >>> surfaceTemp = 0. * u.kelvin
    >>> baseModelTemp = 1330. * u.kelvin
    >>> baseCrustTemp = 550. * u.kelvin

    >>> KL_meters = model_height
    >>> KT_seconds = KL_meters / half_rate
    >>> KM_kilograms = refViscosity * KL_meters * KT_seconds
    >>> Kt_degrees = (baseModelTemp - surfaceTemp)
    >>> K_substance = 1. * u.mole

    >>> scaling_coefficients = uw.scaling.get_coefficients()
    >>> scaling_coefficients["[time]"] = KT_seconds
    >>> scaling_coefficients["[length]"] = KL_meters
    >>> scaling_coefficients["[mass]"] = KM_kilograms
    >>> scaling_coefficients["[temperature]"] = Kt_degrees
    >>> scaling_coefficients["[substance]"] -= K_substance

    >>> # Get a scaled value:
    >>> gravity = uw.scaling.non_dimensionalise(9.81 * u.meter / u.second**2)
    """
    # IDEMPOTENCY CHECK: Return early if already non-dimensional
    # Non-dimensional values are:
    # 1. Plain numpy arrays (no unit information)
    # 2. UnitAwareArray with units=None (no units assigned)
    # 3. UnitAwareArray with units='dimensionless' (explicitly dimensionless)
    # 4. Unitless pint quantities

    # Check if it's a plain numpy array (definitely non-dimensional)
    import numpy as np
    from pint import Quantity as PintQuantity

    if isinstance(dimValue, np.ndarray) and not hasattr(dimValue, 'units'):
        return dimValue

    # Check if it's a Pint Quantity - let it fall through to the standard handling below
    # DO NOT process Pint quantities here - they're handled by the .to_base_units() logic
    if isinstance(dimValue, PintQuantity):
        pass  # Fall through to standard Pint handling below

    # Check if it's a UnitAwareArray with units - handle via Pint
    # POLICY: Use Pint's dimensionality directly, never string comparisons
    elif hasattr(dimValue, 'units') and hasattr(dimValue, '__array__'):
        units_val = dimValue.units
        # If units is None, it's already non-dimensional
        if units_val is None:
            return dimValue

        # Use Pint to check dimensionality properly (not string comparison!)
        if hasattr(units_val, 'dimensionality'):
            # It's a Pint Unit object - check if dimensionless
            if not units_val.dimensionality:  # Empty dict = dimensionless
                return dimValue

            # Has dimensional units - convert array to Pint Quantity and non-dimensionalise
            arr = np.asarray(dimValue)
            pint_qty = arr * units_val  # Create Pint Quantity with array values

            # Now non-dimensionalise the Pint Quantity (recursive call handles it)
            # This is safe because Pint Quantities are detected above and skip this block
            nd_result = non_dimensionalise(pint_qty)

            # Return as plain numpy array (non-dimensional)
            if hasattr(nd_result, 'magnitude'):
                return nd_result.magnitude
            return nd_result

    # Check if it's a plain number (int, float) - already non-dimensional
    if isinstance(dimValue, (int, float)):
        return dimValue

    # A named expression holding a quantity or a number takes that value's path
    # (Annulus(radiusOuter=uw.expression("r_o", uw.quantity(6370, "km"), ...)));
    # any other expression, or a Matrix, is non-dimensionalised as an
    # expression by uw.non_dimensionalise.
    import sympy
    from underworld3.function.expressions import UWexpression
    if isinstance(dimValue, UWexpression):
        held = dimValue._sym
        if not isinstance(held, sympy.Basic) or isinstance(held, sympy.Number):
            return non_dimensionalise(held)
        import underworld3 as _uw
        return _uw.non_dimensionalise(dimValue)
    if isinstance(dimValue, (sympy.Basic, sympy.MatrixBase)):
        import underworld3 as _uw
        return _uw.non_dimensionalise(dimValue)

    # Check if it's a UWQuantity - extract the underlying Pint quantity
    if hasattr(dimValue, '_pint_qty'):
        if dimValue._pint_qty is not None:
            dimValue = dimValue._pint_qty
        else:
            # UWQuantity without units - return the raw value
            return dimValue.value if hasattr(dimValue, 'value') else dimValue

    # Check for pint Quantity that's already unitless
    try:
        val = dimValue.unitless
        if val:
            return dimValue.magnitude if hasattr(dimValue, 'magnitude') else dimValue
    except AttributeError:
        # Not a pint Quantity - check if it has dimensional units via .units property
        if hasattr(dimValue, 'units'):
            units_val = dimValue.units
            if units_val is not None and hasattr(units_val, 'dimensionality'):
                if units_val.dimensionality:  # Non-empty = has dimensions
                    # Has units but not a recognized type - try to convert
                    import numpy as np
                    arr = np.asarray(dimValue) if hasattr(dimValue, '__array__') else dimValue
                    pint_qty = arr * units_val
                    nd_result = non_dimensionalise(pint_qty)
                    if hasattr(nd_result, 'magnitude'):
                        return nd_result.magnitude
                    return nd_result
        # If we can't determine it has units, assume it's already non-dimensional
        if not hasattr(dimValue, 'dimensionality'):
            return dimValue

    dimValue = dimValue.to_base_units()

    scaling_coefficients = get_coefficients()

    length = scaling_coefficients["[length]"]
    time = scaling_coefficients["[time]"]
    mass = scaling_coefficients["[mass]"]
    temperature = scaling_coefficients["[temperature]"]
    substance = scaling_coefficients["[substance]"]

    length = length.to_base_units()
    time = time.to_base_units()
    mass = mass.to_base_units()
    temperature = temperature.to_base_units()
    substance = substance.to_base_units()

    @u.check("[length]", "[time]", "[mass]", "[temperature]", "[substance]")
    def check(length, time, mass, temperature, substance):
        return

    check(length, time, mass, temperature, substance)

    # Get dimensionality (use .get() for dimensions that may be absent)
    dlength = dimValue.dimensionality.get("[length]", 0)
    dtime = dimValue.dimensionality.get("[time]", 0)
    dmass = dimValue.dimensionality.get("[mass]", 0)
    dtemp = dimValue.dimensionality.get("[temperature]", 0)
    dsubstance = dimValue.dimensionality.get("[substance]", 0)
    factor = (
        length ** (-dlength)
        * time ** (-dtime)
        * mass ** (-dmass)
        * temperature ** (-dtemp)
        * substance ** (-dsubstance)
    )

    dimValue *= factor

    if dimValue.unitless:
        return dimValue.magnitude
    else:
        raise ValueError("Dimension Error")


def _refuse_a_quantity_that_is_not_a_length(value, name):
    """Raise where a mesh constructor's length argument carries units that are
    not a length (a radius of 1 s made a mesh, hung the mesher, or failed with
    an IndexError). A plain number passes."""
    from underworld3.function.expressions import UWexpression
    held = value._sym if isinstance(value, UWexpression) else value
    units = getattr(held, "units", None)
    dimensionality = getattr(units, "dimensionality", None)
    if dimensionality and dict(dimensionality) != {"[length]": 1}:
        raise ValueError(
            f"{name} = {value}: a mesh's {name} must be a length "
            f"(this has units of {units}).")


def _length_in_model_units(value, name):
    """A mesh constructor's length argument in model units, refused where it
    carries units that are not a length. Every constructor in uw.meshing passes
    its lengths through here (#1486)."""
    _refuse_a_quantity_that_is_not_a_length(value, name)
    return non_dimensionalise(value)


def _point_in_model_units(point, name):
    """A mesh constructor's point (a tuple of lengths) in model units."""
    return tuple(_length_in_model_units(c, name) for c in point)


def dimensionalise(value, units):
    """
    Dimensionalise a value.

    Parameters
    ----------
    value : float, int
        The value to be assigned units.
    units : pint units
        The units to be assigned.

    Returns
    -------
    pint quantity: dimensionalised value.

    Example
    -------
    >>> import underworld as uw
    >>> A = uw.scaling.dimensionalise(1.0, u.metre)
    """

    unit = (1.0 * units).to_base_units()

    scaling_coefficients = get_coefficients()

    length = scaling_coefficients["[length]"]
    time = scaling_coefficients["[time]"]
    mass = scaling_coefficients["[mass]"]
    temperature = scaling_coefficients["[temperature]"]
    substance = scaling_coefficients["[substance]"]

    length = length.to_base_units()
    time = time.to_base_units()
    mass = mass.to_base_units()
    temperature = temperature.to_base_units()
    substance = substance.to_base_units()

    @u.check("[length]", "[time]", "[mass]", "[temperature]", "[substance]")
    def check(length, time, mass, temperature, substance):
        return

    # Check that the scaling parameters have the correct dimensions
    check(length, time, mass, temperature, substance)

    # Get dimensionality
    dlength = unit.dimensionality["[length]"]
    dtime = unit.dimensionality["[time]"]
    dmass = unit.dimensionality["[mass]"]
    dtemp = unit.dimensionality["[temperature]"]
    dsubstance = unit.dimensionality["[substance]"]
    factor = (
        length ** (dlength)
        * time ** (dtime)
        * mass ** (dmass)
        * temperature ** (dtemp)
        * substance ** (dsubstance)
    )

    """ This section needs to be modified for UW3 swarm/mesh vars """

    if isinstance(value, uw.discretisation.MeshVariable) or isinstance(
        value, uw.swarm.SwarmVariable
    ):

        print("swarm/mesh objects not currently supported")

    #     tempVar = value.copy()
    #     tempVar.data[...] = (value.data[...] * factor).to(units).magnitude
    #     return tempVar
    else:
        return (value * factor).to(units)


def ndargs(f):
    """Decorator used to non-dimensionalise the arguments of a function"""

    def convert(obj):
        if isinstance(obj, (list, tuple)):
            return type(obj)([convert(val) for val in obj])
        else:
            return non_dimensionalise(obj)

    def new_f(*args, **kwargs):
        nd_args = [convert(arg) for arg in args]
        nd_kwargs = {name: convert(val) for name, val in kwargs.items()}
        return f(*nd_args, **nd_kwargs)

    new_f.__name__ = f.__name__
    return new_f


def _units_view(registry, verbose: int = 0, show_scaling: bool = True, show_systems: bool = True):
    """
    Display a notebook-friendly summary of the units registry and scaling system.

    Parameters
    ----------
    verbose : int, default 0
        Verbosity level:
        0 = Basic units and scaling summary
        1 = Include available unit systems and contexts
        2 = Include detailed unit listings by dimension
    show_scaling : bool, default True
        Whether to show current scaling coefficients
    show_systems : bool, default True
        Whether to show available unit systems

    Example
    -------
    >>> uw.scaling.units.view()                    # Basic summary
    >>> uw.scaling.units.view(verbose=1)           # Include systems
    >>> uw.scaling.units.view(verbose=2)           # Detailed units listing
    """
    import textwrap

    # Build markdown content
    lines = []
    lines.append("# Units Registry & Scaling System")
    lines.append(f"**Backend:** {type(registry).__module__}.{type(registry).__name__}")
    lines.append("")

    # Current scaling coefficients
    if show_scaling:
        coeffs = get_coefficients()
        lines.append("## Current Scaling Coefficients")
        lines.append("*These values are used for non-dimensionalisation:*")
        lines.append("")
        for dim_name, value in coeffs.items():
            lines.append(f"- **{dim_name}**: `{value}`")
        lines.append("")

    # Available unit systems
    if show_systems and hasattr(registry, "systems"):
        lines.append("## Available Unit Systems")
        try:
            systems = list(registry.systems.keys())
            if systems:
                if len(systems) <= 10:
                    for system in sorted(systems):
                        lines.append(f"- `{system}`")
                else:
                    for system in sorted(systems[:8]):
                        lines.append(f"- `{system}`")
                    lines.append(f"- ... and {len(systems) - 8} more systems")
            else:
                lines.append("*No unit systems available*")
        except:
            lines.append("*Unit systems information not available*")
        lines.append("")

    # Context information
    if verbose >= 1 and hasattr(registry, "contexts"):
        try:
            contexts = list(registry.contexts.keys())
            if contexts:
                lines.append("## Available Contexts")
                lines.append("*Contexts modify unit behavior:*")
                lines.append("")
                for context in sorted(contexts[:10]):  # Limit to avoid overwhelming output
                    lines.append(f"- `{context}`")
                if len(contexts) > 10:
                    lines.append(f"- ... and {len(contexts) - 10} more contexts")
                lines.append("")
        except:
            pass

    # Dimension information
    if verbose >= 2:
        lines.append("## Base Dimensions")
        try:
            # Get base dimensions from registry
            if hasattr(registry, "_dimensions"):
                dimensions = list(registry._dimensions.keys())
                if dimensions:
                    for dim in sorted(dimensions[:15]):  # Limit output
                        lines.append(f"- `[{dim}]`")
                    if len(dimensions) > 15:
                        lines.append(f"- ... and {len(dimensions) - 15} more dimensions")
                else:
                    lines.append("*No base dimensions found*")
            else:
                lines.append("*Dimension information not available*")
        except:
            lines.append("*Could not retrieve dimension information*")
        lines.append("")

    # Common units examples
    lines.append("## Common Units")
    lines.append("*Examples of available units:*")
    lines.append("")

    # Basic unit examples
    common_units = {
        "Length": ["meter", "m", "centimeter", "cm", "kilometer", "km", "inch", "foot"],
        "Mass": ["kilogram", "kg", "gram", "g", "pound", "lb"],
        "Time": ["second", "s", "minute", "min", "hour", "h", "day", "year"],
        "Temperature": ["kelvin", "K", "celsius", "degC", "fahrenheit", "degF"],
        "Force": ["newton", "N", "dyne", "pound_force", "lbf"],
        "Pressure": ["pascal", "Pa", "bar", "atmosphere", "atm", "psi"],
        "Energy": ["joule", "J", "calorie", "cal", "kilowatt_hour", "kWh"],
    }

    for category, units_list in common_units.items():
        available_units = []
        for unit_name in units_list[:4]:  # Check first 4 units
            try:
                # Test if unit exists
                getattr(registry, unit_name)
                available_units.append(f"`{unit_name}`")
            except:
                pass

        if available_units:
            lines.append(f"- **{category}**: {', '.join(available_units)}")

    lines.append("")

    # Planetary and Geophysical Units
    lines.append("## Planetary & Geophysical Units")
    lines.append("*Additional units for planetary science and geodynamics:*")
    lines.append("")

    planetary_units = {
        "**Planetary Masses**": [
            (
                "Inner Solar System",
                [
                    "earth_mass (M_earth, M_e, M_⊕)",
                    "mars_mass",
                    "venus_mass",
                    "moon_mass",
                    "mercury_mass",
                ],
            ),
            (
                "Outer Solar System",
                [
                    "jupiter_mass (M_jupiter, M_j, M_♃)",
                    "saturn_mass",
                    "uranus_mass",
                    "neptune_mass",
                ],
            ),
            ("Stellar", ["solar_mass (M_sun, M_sol, M_☉)"]),
        ],
        "**Planetary Radii**": [
            (
                "Inner Solar System",
                [
                    "earth_radius (R_earth, R_e, R_⊕)",
                    "mars_radius",
                    "venus_radius",
                    "moon_radius",
                    "mercury_radius",
                ],
            ),
            (
                "Outer Solar System",
                [
                    "jupiter_radius (R_jupiter, R_j, R_♃)",
                    "saturn_radius",
                    "uranus_radius",
                    "neptune_radius",
                ],
            ),
            ("Stellar", ["solar_radius (R_sun, R_sol, R_☉)"]),
        ],
        "**Earth Internal Structure**": [
            (
                "Radii",
                [
                    "earth_core_radius (R_core)",
                    "earth_outer_core_radius",
                    "earth_inner_core_radius (R_inner_core)",
                    "mantle_depth (D_mantle)",
                ],
            )
        ],
        "**Surface Gravity**": [
            (
                "Values",
                [
                    "earth_gravity (g_earth, g_e, g_0)",
                    "mars_gravity (g_mars)",
                    "moon_gravity (g_moon)",
                    "jupiter_gravity",
                    "solar_gravity (g_sun)",
                ],
            )
        ],
    }

    for category, subsections in planetary_units.items():
        lines.append(category)
        for subsection_name, unit_list in subsections:
            if subsection_name:
                lines.append(f"  - *{subsection_name}*: {', '.join([f'`{u}`' for u in unit_list])}")
        lines.append("")

    lines.append("**Searching for units:**")
    lines.append("```python")
    lines.append("# List all available units")
    lines.append("print(dir(uw.scaling.units))  # or uw.units")
    lines.append("")
    lines.append("# Search for specific units")
    lines.append("[u for u in dir(uw.units) if 'mass' in u.lower()]")
    lines.append("[u for u in dir(uw.units) if 'radius' in u.lower()]")
    lines.append("[u for u in dir(uw.units) if 'gravity' in u.lower()]")
    lines.append("```")
    lines.append("")

    # Usage examples
    lines.append("---")
    lines.append("**Usage Examples:**")
    lines.append("```python")
    lines.append("# Create quantities")
    lines.append("length = 5.0 * uw.scaling.units.meter")
    lines.append("velocity = 10.0 * uw.scaling.units.m / uw.scaling.units.s")
    lines.append("")
    lines.append("# Planetary units")
    lines.append("mass = 2.5 * uw.units.earth_mass  # 2.5 Earth masses")
    lines.append("radius = 0.8 * uw.units.mars_radius")
    lines.append("gravity = 1.0 * uw.units.earth_gravity")
    lines.append("")
    lines.append("# Non-dimensionalise for solvers")
    lines.append("nd_length = uw.scaling.non_dimensionalise(length)")
    lines.append("")
    lines.append("# Convert units")
    lines.append("length_in_cm = length.to('cm')")
    lines.append("mass_in_kg = mass.to('kg')  # Convert back to standard units")
    lines.append("```")
    lines.append("")

    # Advanced usage
    if verbose >= 1:
        lines.append("**Advanced Usage:**")
        lines.append("```python")
        lines.append("# Modify scaling coefficients")
        lines.append("coeffs = uw.scaling.get_coefficients()")
        lines.append("coeffs['[length]'] = 1000 * uw.scaling.units.km  # Geological scale")
        lines.append("")
        lines.append("# Unit-aware variables")
        lines.append("velocity = uw.discretisation.MeshVariable('v', mesh, 2, units='m/s')")
        lines.append("```")
        lines.append("")

    # Additional resources
    lines.append("**See Also:**")
    lines.append("- `uw.scaling.get_coefficients()` - Get/modify scaling coefficients")
    lines.append("- `uw.scaling.non_dimensionalise()` - Convert to solver units")
    lines.append("- `uw.scaling.dimensionalise()` - Convert back to dimensional")
    lines.append("- [Pint Documentation](https://pint.readthedocs.io/) - Full units library docs")

    # Display as markdown
    content = "\n".join(lines)
    try:
        from IPython.display import Markdown, display

        display(Markdown(content))
    except (ImportError, NameError):
        # Fallback to plain text if not in Jupyter
        print("=" * 80)
        # Convert markdown to plain text
        plain_text = (
            content.replace("# ", "").replace("## ", "").replace("**", "").replace("`", "'")
        )
        # Remove code blocks
        import re

        plain_text = re.sub(r"```[\s\S]*?```", "[Code examples available in Jupyter]", plain_text)
        print(plain_text)
        print("=" * 80)


# Add the view method to the UnitRegistry instance
u.view = lambda verbose=0, show_scaling=True, show_systems=True: _units_view(
    u, verbose, show_scaling, show_systems
)
