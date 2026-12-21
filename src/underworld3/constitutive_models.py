r"""
Constitutive models for Underworld3 solvers.

This module provides constitutive relationships that define how material
properties (viscosity, diffusivity, etc.) relate fluxes to gradients of
unknowns. These models are plugged into SNES solvers to complete the
governing equations.

Classes
-------
Constitutive_Model
    Base class for all constitutive models.
ViscousFlowModel
    Isotropic viscous flow with scalar or tensor viscosity.
ViscoPlasticFlowModel
    Viscous flow with yield stress (plastic behavior).
ViscoElasticPlasticFlowModel
    Combined viscous, elastic, and plastic rheology.
DiffusionModel
    Scalar diffusion (heat, chemical species).
DarcyFlowModel
    Porous media flow (Darcy's law).
TransverseIsotropicFlowModel
    Anisotropic viscosity with directional weakness.
MultiMaterialConstitutiveModel
    Level-set weighted composite of multiple materials.

See Also
--------
underworld3.systems.solvers : Solvers that use these constitutive models.
"""

from typing_extensions import Self
import sympy
from sympy import sympify
from sympy.vector import gradient, divergence
import numpy as np

from typing import Optional, Callable
from typing import NamedTuple, Union

from petsc4py import PETSc

import underworld3 as uw
import underworld3.timing as timing
import underworld3.cython
from underworld3.utilities._api_tools import uw_object
from underworld3.swarm import IndexSwarmVariable
from underworld3.discretisation import MeshVariable
from underworld3.systems.ddt import SemiLagrangian as SemiLagrangian_DDt
from underworld3.systems.ddt import _bdf_coefficients, _as_float
from underworld3.systems.ddt import (
    _create_exp_coefficients, _update_exp_values, _etd_one_minus_phi, _etd_phi_minus_alpha)
from underworld3.function.quantities import UWQuantity
from underworld3.systems.ddt import Lagrangian as Lagrangian_DDt

from underworld3.function import expression as public_expression


def _parameter_is_zero(par):
    """True when a constitutive parameter is exactly zero: ``0``, ``0.0``, a units
    quantity of zero, or an expression that unwraps to zero. ``None`` counts as zero.

    The one test every "is this term stated?" decision uses. ``sympy.Float(0.0) == 0``
    is False (SymPy >= 1.13), so ``== 0`` / ``!= 0`` on a parameter's ``.sym`` gives
    different answers for ``0`` and ``0.0``; ``is_zero`` does not.
    """
    if par is None:
        return True
    from underworld3.function.expressions import unwrap_expression
    try:
        value = unwrap_expression(par, mode="nondimensional")
        value = getattr(value, "magnitude", value)
        return sympy.sympify(value).is_zero is True
    except (TypeError, ValueError, AttributeError, sympy.SympifyError):
        # an expression we cannot reduce to a number is a stated (non-zero) term
        return False


def _fields_read_by(par):
    """The names of the mesh or swarm variables a parameter reads (the pressure, a
    damage field, ...): a value not known until the solve, which can change sign."""
    from underworld3.function.expressions import unwrap_expression
    try:
        value = unwrap_expression(par, mode="nondimensional")
    except (TypeError, ValueError, AttributeError):
        # Sanctioned: a parameter that cannot be unwrapped is not inspected, and the
        # residual-strength check then trusts it (fails open, as before #759)
        return []
    names = set()
    for f in sympy.sympify(value).atoms(sympy.Function):
        if hasattr(f, "meshvar"):
            variable = f.meshvar() if callable(f.meshvar) else f.meshvar
            names.add(getattr(variable, "name", None) or str(f.func))
    return sorted(names)


def _reads_model_time(par, mesh):
    """Whether a parameter reads the model time ``mesh.t``, directly or through the
    expressions it is built from. Unwrapping replaces the time by its current value,
    so a time-dependent parameter looks like a number to :func:`_numeric_value`."""
    from underworld3.function.expressions import UWexpression
    target = mesh.t
    stack, seen = [par], set()
    while stack:
        e = stack.pop()
        if e is target:
            return True
        if id(e) in seen:
            continue
        seen.add(id(e))
        if isinstance(e, UWexpression):
            stack.append(e.sym)
        if isinstance(e, sympy.Basic):
            stack.extend(a for a in e.atoms() if isinstance(a, UWexpression))
    return False


def _numeric_value(par):
    """A parameter's non-dimensional value as a float, or None when it is not a
    number (an expression of a field)."""
    from underworld3.function.expressions import unwrap_expression
    try:
        value = unwrap_expression(par, mode="nondimensional")
        return float(getattr(value, "magnitude", value))
    except (TypeError, ValueError, AttributeError):
        # Sanctioned: an expression has no single value; None says so
        return None


def _floor_is_off(floor):
    """True when the yield-stress floor is disabled: -oo, bare or wrapped in an
    expression (a wrapped -oo applied as a floor evaluates to NaN)."""
    if floor.sym == -sympy.oo:
        return True
    value = _numeric_value(floor)
    return value is not None and value == -float("inf")


def _require_residual_strength(constitutive_model, parameters):
    """Refuse a yield stress that reads a field (Drucker-Prager through the pressure,
    a cohesion that weakens with damage) with a floor that is not positive: where it
    reaches the floor the plastic viscosity tau_y / (2 edot_II) is zero or negative
    and the operator singular (#759). A Micromorphic regularisation counts as reading
    a field: its shift enters before the floor. The residual strength must be stated, > 0 in
    stress units; an explicit -oo removes the floor for a yield stress known to stay
    positive. A floor that is itself a field expression is trusted as stated."""
    floor = parameters.yield_stress_min
    if _floor_is_off(floor):
        return
    value = _numeric_value(floor)
    if value is not None and value > 0.0:
        return
    if value is None and not _parameter_is_zero(floor):
        return                                     # a floor that is itself a field
    fields = _fields_read_by(parameters.yield_stress)
    # The micromorphic shift m H (edot_II - chi) is added before the floor and reads
    # the velocity and chi, so a yield stress that reads no field can still fall to it.
    shifted = isinstance(getattr(parameters, "plastic_regularisation", None), Micromorphic)
    if fields or shifted:
        material = getattr(constitutive_model, "_material_name", None)
        where = type(constitutive_model).__name__ + (f" ({material})" if material else "")
        reads = ([f"the yield stress reads {', '.join(fields)}"] if fields else []) + \
                (["the Micromorphic shift m H (edot_II - chi) reads the velocity and chi"]
                 if shifted else [])
        raise ValueError(
            f"{where}: {' and '.join(reads)}, so the yield stress can fall to the "
            f"floor yield_stress_min = {floor.sym}, where the plastic viscosity is zero or "
            "negative and the operator singular. Set Parameters.yield_stress_min to the "
            "residual strength (> 0, in stress units), or to -sympy.oo if the yield "
            "stress is known to stay positive.")


def _plastic_rate_strengthening_parameter():
    """The declared plastic rate strengthening, shared by every yielding model's
    Parameters (ViscoPlastic, ViscoElasticPlastic, TransverseIsotropicVEP)."""
    import underworld3.utilities._api_tools as api_tools
    return api_tools.Parameter(
        R"{\eta_{\mathrm{reg}}}",
        lambda inner_self: 0,
        "Plastic rate strengthening: eta_pl -> tau_y/(2 edot_II) + m eta_reg (a stated "
        "regularisation; floors the plastic viscosity AND its tangent modulus; 0 = no term)",
        units="Pa*s",
    )

expression = lambda *x, **X: public_expression(*x, _unique_name_generation=True, **X)


class Micromorphic:
    r"""Micromorphic (gradient-plasticity) regularisation of a yield law.

    Gives the yield law a length scale :math:`\ell` through an extra field
    :math:`\chi`, the strain-rate invariant smoothed over :math:`\ell`, solved in the
    same Newton system as the flow:

    .. math::

        H\,(\chi - m\,\dot\varepsilon_{II}) - \nabla\cdot(H\ell^2\nabla\chi) = 0,
        \qquad
        \tau_y \rightarrow \tau_y + m\,H\,(\dot\varepsilon_{II} - \chi).

    The field :math:`\chi` carries the natural boundary condition, zero flux
    (:math:`H\ell^2\,\nabla\chi\cdot\mathbf{n} = 0`), on the whole boundary.

    Modes longer than :math:`\ell` see no extra stiffness; modes shorter than
    :math:`\ell` (a collapsing shear band) see about :math:`H`. The shift enters the
    yield stress before its floor (``yield_stress_min``), and it can lower the yield
    stress, so the model refuses a floor that is not positive: state the residual
    strength, or set the floor to ``-sympy.oo`` if the yield stress stays positive.

    Set it on a yielding model and solve; the solver registers :math:`\chi` as a
    coupled field (:meth:`SNES_Stokes.add_coupled_field`) and solves it with the flow,
    Newton only (with the automatic cold Picard warm-up)::

        cm.Parameters.yield_stress_min = uw.quantity(1, "MPa")    # residual strength
        cm.Parameters.plastic_regularisation = uw.constitutive_models.Micromorphic(
            length=uw.quantity(1, "km"))

    Parameters
    ----------
    length : float, quantity or expression
        The length scale :math:`\ell` (a length).
    modulus : float, quantity or expression, optional
        The modulus :math:`H` (a viscosity). Default :math:`0.1\,\eta_0`, a tenth of
        the model's ``shear_viscosity_0``, which must then be a constant. A viscosity
        that reads a field, the coordinates or the model time is refused with the
        default; state
        :math:`H` instead, e.g. ``modulus=uw.quantity(1e22, "Pa*s")``. On a
        visco-elastic model the default uses the Maxwell (viscous) viscosity
        ``shear_viscosity_0``, not the effective visco-elastic viscosity, which
        depends on the timestep; to base :math:`H` on another viscosity, state it.
    mask : expression, optional
        The region :math:`m` where the source and the shift apply. Default 1; inside a
        :class:`MultiMaterialConstitutiveModel`, the material's own indicator, so a
        neighbouring material's strain rate does not enter :math:`\chi`.
    degree : int, optional
        Polynomial degree of :math:`\chi` (continuous). Default 1.
    """

    _instances = 0               # names each chi field uniquely (rank-uniform order)

    def __init__(self, length, modulus=None, mask=None, degree=1):
        self._length_value = length
        self._modulus_value = modulus
        self._mask = mask
        self._degree = int(degree)
        self._model = None
        self._chi = None
        self._length = None
        self._modulus = None
        self._material_indicator = None

    def _bind(self, model):
        """Attach to the model that owns this regularisation (one model each: the
        field chi belongs to it)."""
        if self._model is not None and self._model is not model:
            raise ValueError(
                "Micromorphic: this regularisation already belongs to another model; "
                "create one per model (each owns its own chi field)")
        self._model = model
        # chi is created here, where the setter runs on every rank: creating a
        # MeshVariable is collective, so it must not wait for the first (possibly
        # rank-gated) read.
        self.chi

    @property
    def length(self):
        r"""The length scale :math:`\ell` as an expression."""
        if self._length is None:
            self._length = expression(r"\ell_{\chi}", self._length_value,
                                      "micromorphic length scale")
        return self._length

    @property
    def modulus(self):
        r"""The modulus :math:`H` as an expression (default :math:`0.1\,\eta_0`, which
        needs a constant ``shear_viscosity_0``)."""
        if self._modulus_value is None:
            if self._model is None:
                raise RuntimeError(
                    "Micromorphic: the default modulus is 0.1 x the model's "
                    "shear_viscosity_0; set the regularisation on a model first")
            # Checked at every read, not only the first: the viscosity can be
            # reassigned after the regularisation is set.
            eta_0 = self._model.Parameters.shear_viscosity_0
            if (_numeric_value(eta_0) is None
                    or _reads_model_time(eta_0, self._model.Unknowns.u.mesh)):
                raise ValueError(
                    "Micromorphic: the default modulus is 0.1 x shear_viscosity_0, which "
                    "needs a constant viscosity; this model's shear_viscosity_0 varies "
                    "(it reads a field, the coordinates or the model time). State the "
                    "modulus H, a "
                    "constant: Micromorphic(length=..., "
                    "modulus=uw.quantity(1e22, \"Pa*s\"))")
        if self._modulus is None:
            value = self._modulus_value
            if value is None:
                value = sympy.Rational(1, 10) * self._model.Parameters.shear_viscosity_0
            self._modulus = expression(r"H_{\chi}", value, "micromorphic modulus")
        return self._modulus

    @property
    def mask(self):
        """The region where the source and the shift apply."""
        if self._mask is not None:
            return self._mask
        if self._material_indicator is not None:
            return self._material_indicator
        return sympy.Integer(1)

    @property
    def chi(self):
        r"""The field :math:`\chi` (a continuous scalar ``MeshVariable``), created on
        first use on the model's mesh."""
        if self._chi is None:
            if self._model is None:
                raise RuntimeError("Micromorphic: set it on a model before using chi")
            mesh = self._model.Unknowns.u.mesh
            units = "1/s" if uw.get_default_model().has_units() else None
            Micromorphic._instances += 1
            self._chi = uw.discretisation.MeshVariable(
                f"chi_micromorphic_{Micromorphic._instances}", mesh, 1,
                degree=self._degree, continuous=True, varsymbol=r"\chi", units=units)
        return self._chi

    def _strain_rate(self):
        return self._model._regularisation_strain_rate()

    def shift(self):
        r"""The yield-stress shift :math:`m\,H\,(\dot\varepsilon_{II} - \chi)`."""
        return self.mask * self.modulus * (self._strain_rate() - self.chi.sym[0])

    def coupled_field_request(self):
        """The field and its equation, for :meth:`SNES_Stokes.add_coupled_field`.

        Returns
        -------
        tuple
            ``(chi, F0, F1)``.
        """
        chi = self.chi
        mesh = chi.mesh
        H = self.modulus
        F0 = H * (chi.sym[0] - self.mask * self._strain_rate())
        F1 = H * self.length ** 2 * chi.sym.jacobian(mesh.CoordinateSystem.N)
        return chi, F0, F1


class _PlasticRegularisationSlot:
    """``plastic_regularisation`` on a yielding model's Parameters: None (default)
    or a regularisation object (:class:`Micromorphic`)."""

    @property
    def plastic_regularisation(self):
        """The yield law's regularisation (:class:`Micromorphic`), or None."""
        return getattr(self, "_plastic_regularisation", None)

    @plastic_regularisation.setter
    def plastic_regularisation(self, value):
        if value is not None and not isinstance(value, Micromorphic):
            raise TypeError(
                f"plastic_regularisation must be a Micromorphic regularisation or None, "
                f"not {type(value).__name__}")
        # A replaced or removed regularisation's field leaves the solver at its next
        # solve (SNES_Stokes._register_model_coupled_fields).
        if value is not None:
            value._bind(self._owning_model)
        object.__setattr__(self, "_plastic_regularisation", value)
        model = self._owning_model
        if hasattr(model, "_reset"):
            model._reset()


class _ParameterBase:
    """Base class for all constitutive model ``_Parameters`` containers.

    All ``_Parameters`` nested classes must inherit from this.  It provides a
    ``__setattr__`` guard that **rejects** any public attribute assignment
    that doesn't match a defined ``Parameter`` descriptor or ``@property``
    on the class.  Without this guard, a typo like
    ``Parameters.viscocity = 1`` silently creates an instance attribute
    that the solver never reads — producing wrong results with no error.

    How to define parameters in a new constitutive model
    ----------------------------------------------------
    1. Inherit from ``_ParameterBase`` (and ``_ViscousParameterAlias`` if
       the model has a ``shear_viscosity_0`` parameter)::

           class _Parameters(_ParameterBase, _ViscousParameterAlias):
               ...

    2. Define each parameter as a **class-level** ``Parameter`` descriptor.
       The **attribute name IS the user API name** — users will set it via
       ``model.Parameters.<attribute_name> = value``::

           import underworld3.utilities._api_tools as api_tools

           shear_viscosity_0 = api_tools.Parameter(
               r"\\eta",              # LaTeX display name (cosmetic only)
               lambda self: 1,        # default value factory
               "Shear viscosity",     # description
               units="Pa*s",          # expected units
           )

    3. To add a **convenience alias** (e.g. ``viscosity`` → ``shear_viscosity_0``),
       either use a mixin like ``_ViscousParameterAlias`` or define a
       ``@property`` with getter and setter on the ``_Parameters`` class.
       The guard recognises both descriptors and properties.
    """

    @staticmethod
    def _list_valid_parameters(cls_type):
        """List valid parameter names for error messages."""
        from underworld3.utilities._api_tools import ExpressionDescriptor

        valid = []
        for cls in cls_type.__mro__:
            for k, v in cls.__dict__.items():
                if isinstance(v, (ExpressionDescriptor, property)) and k not in valid:
                    valid.append(k)
        return valid

    def __setattr__(self, name, value):
        # Private/internal attributes are always allowed
        if name.startswith("_"):
            object.__setattr__(self, name, value)
            return

        from underworld3.utilities._api_tools import ExpressionDescriptor

        # Walk the MRO looking for a matching descriptor or property
        for cls in type(self).__mro__:
            if name in cls.__dict__:
                attr = cls.__dict__[name]
                if isinstance(attr, ExpressionDescriptor):
                    # Valid descriptor — let it handle the set
                    attr.__set__(self, value)
                    return
                elif isinstance(attr, property):
                    if attr.fset is not None:
                        attr.fset(self, value)
                        return
                    raise AttributeError(
                        f"Parameter '{name}' is read-only"
                    )

        # Not a known descriptor — likely a name mismatch bug
        valid = _ParameterBase._list_valid_parameters(type(self))

        raise AttributeError(
            f"No parameter '{name}' on {type(self).__name__}. "
            f"Valid parameters: {valid}"
        )


class _ViscousParameterAlias:
    """Mixin providing ``viscosity`` as a read/write alias for ``shear_viscosity_0``.

    Add this to the inheritance of any ``_Parameters`` class that defines
    a ``shear_viscosity_0`` descriptor, so that the established
    ``Parameters.viscosity`` API continues to work::

        class _Parameters(_ParameterBase, _ViscousParameterAlias):
            shear_viscosity_0 = api_tools.Parameter(...)

    To create similar aliases for other parameters, define a ``@property``
    with a setter — the ``_ParameterBase`` guard recognises properties
    automatically.
    """

    @property
    def viscosity(self):
        return self.shear_viscosity_0

    @viscosity.setter
    def viscosity(self, value):
        self.shear_viscosity_0 = value


# How do we use the default here if input is required ?
def validate_parameters(symbol, input, default=None, allow_number=True, allow_expression=True):
    """Convert input to a UWexpression for use in constitutive models.

    Parameters
    ----------
    symbol : str
        LaTeX symbol for display (e.g., r"\\eta" for viscosity).
    input : various
        Value to convert (UWexpression, UWQuantity, float, int, sympy expr).
    default : optional
        Default value if input is None.
    allow_number : bool
        If True, accept plain numbers (int/float).
    allow_expression : bool
        If True, accept raw sympy expressions.

    Returns
    -------
    UWexpression or None
        Wrapped expression, or None if conversion failed.
    """
    # CRITICAL: Check for UWexpression FIRST, before checking sympy.Basic
    # UWexpression inherits from sympy.Symbol, so it would match the Basic check
    # and cause double-wrapping, losing unit information
    from .function.expressions import UWexpression
    if isinstance(input, UWexpression):
        # Already a UWexpression - return as-is, no wrapping needed
        return input

    elif isinstance(input, UWQuantity):
        # Convert UWQuantity to UWexpression - this is the beautiful symmetry!
        # The UWexpression constructor will handle unit conversion automatically
        input = expression(
            symbol,
            input,
            f"(converted from UWQuantity with units {input.units if input.has_units else 'dimensionless'})",
        )

    elif allow_number and isinstance(input, (float)):
        # print(f"{symbol}: Converting number to uw expression {input}")
        input = expression(symbol, input, "(converted from float)")

    elif allow_number and isinstance(input, (int)):
        # print(f"{symbol}: Converting number to uw expression {input}")
        input = expression(symbol, input, "(converted from int)")

    elif allow_expression and isinstance(input, sympy.core.basic.Basic):
        # print(f"{symbol}: Converting sympy fn to uw expression {input}")
        input = expression(symbol, input, "(imported sympy expression)")

    elif input is None and default is not None:
        input = expression(symbol, default, "(default value)")

    else:
        # That's about all we can fix automagically
        print(f"Unable to set parameter: {symbol} from {input}")
        print(f"An underworld `expression`, `UWQuantity`, or `function` is required", flush=True)
        return None

    return input


class Constitutive_Model(uw_object):
    r"""
    Base class for constitutive laws relating gradients to fluxes.

    Constitutive laws relate gradients in the unknowns to fluxes of quantities
    (for example, heat fluxes are related to temperature gradients through a
    thermal conductivity). This class is a base class for building Underworld
    constitutive laws.

    In a scalar problem, the relationship is:

    .. math::

        q_i = k_{ij} \frac{\partial T}{\partial x_j}

    and the constitutive parameters describe :math:`k_{ij}`. The template
    assumes :math:`k_{ij} = \delta_{ij}`.

    In a vector problem (such as the Stokes problem), the relationship is:

    .. math::

        t_{ij} = c_{ijkl} \frac{\partial u_k}{\partial x_l}

    but is usually written to eliminate the anti-symmetric part of the
    displacement or velocity gradients:

    .. math::

        t_{ij} = c_{ijkl} \frac{1}{2} \left[ \frac{\partial u_k}{\partial x_l}
        + \frac{\partial u_l}{\partial x_k} \right]

    and the constitutive parameters describe :math:`c_{ijkl}`. The template
    assumes :math:`k_{ij} = \frac{1}{2}(\delta_{ik}\delta_{jl} + \delta_{il}\delta_{jk})`
    which is the 4th rank identity tensor accounting for symmetry in the flux
    and the gradient terms.
    """

    # Class-level instance counter for automatic symbol uniqueness across all constitutive models
    _global_instance_count = 0
    # Per-class instance counters for class-specific numbering
    _class_instance_counts = {}

    @timing.routine_timer_decorator
    def _declared_terms(self):
        """The parameters this model was given, by the name they were set under.

        Enumerated from ``Parameters`` so every constitutive model satisfies
        the contract without writing it out; a model whose terms need a better
        account overrides this.
        """
        import types

        parameters = getattr(self, "Parameters", None)
        if parameters is None:
            return []

        terms, seen = [], set()
        for name in sorted(a for a in dir(parameters) if not a.startswith("_")):
            try:
                value = getattr(parameters, name)
            except Exception:
                continue
            # `dir()` sees anything bound into the namespace, including the
            # module imports that leak into it.
            if isinstance(value, types.ModuleType) or callable(value):
                continue
            key = str(value)
            if key in seen:
                continue            # `viscosity` and `shear_viscosity_0` alias
            seen.add(key)
            terms.append({
                "name": f"{type(self).__name__}.{name}",
                "value": getattr(value, "sym", value),
                "description": "constitutive parameter",
            })
        return terms

    def __init__(self, unknowns, material_name: str = None):
        """
        Initialize a constitutive model.

        Parameters
        ----------
        unknowns : UnknownSet
            The solver's unknowns (velocity, pressure, etc.)
        material_name : str, optional
            A distinguishing name for this material's symbols.
            If provided, symbols will be subscripted: η → η_{name}
            Useful when bundling multiple models in MultiMaterialModel.
        """
        # Define / identify the various properties in the class but leave
        # the implementation to child classes. The constitutive tensor is
        # defined as a template here, but should be instantiated via class
        # properties as required.

        # We provide a function that converts gradients / gradient history terms
        # into the relevant flux term.

        # Store material name for symbol disambiguation
        self._material_name = material_name

        # Track instance numbers for automatic symbol uniqueness
        Constitutive_Model._global_instance_count += 1
        self._global_instance_number = Constitutive_Model._global_instance_count

        # Track per-class instance numbers (0-based indexing)
        class_name = self.__class__.__name__
        if class_name not in Constitutive_Model._class_instance_counts:
            Constitutive_Model._class_instance_counts[class_name] = 0
        self._class_instance_number = Constitutive_Model._class_instance_counts[class_name]
        Constitutive_Model._class_instance_counts[class_name] += 1

        # Backing attribute for settable flux_jacobian (set to a custom
        # SymPy expression to override the Jacobian tangent independently
        # of the residual flux).  None by default, meaning the solver
        # differentiates the exact flux.
        self._flux_jacobian = None

        self.Unknowns = unknowns

        u = self.Unknowns.u
        self._DFDt = self.Unknowns.DFDt
        self._DuDt = self.Unknowns.DuDt

        # Constitutive tensors relate gradients to fluxes; both live in
        # the embedded coordinate space (cdim-dimensional), not the
        # topological one. ``u.sym.jacobian(mesh.N)`` produces a
        # (u_dim x cdim) matrix, so the conductivity / viscosity
        # tensor must also be cdim-sized to multiply against it. For
        # volume meshes ``dim == cdim`` so this is a no-op; for
        # manifold meshes (e.g. SphericalManifold: dim=2, cdim=3) the
        # constitutive tensor correctly acts on the 3-component flux.
        self.dim = u.mesh.cdim
        self.u_dim = u.num_components

        self.Parameters = self._Parameters(self)
        self.Parameters._solver = None
        self.Parameters._reset = self._reset
        self._material_properties = None

        ## Default consitutive tensor is the identity

        if self.u_dim == 1:
            self._c = sympy.Matrix.eye(self.dim)
        else:  # vector problem
            self._c = uw.maths.tensor.rank4_identity(self.dim)

        self._K = sympy.sympify(1)
        self._C = None

        self._reset()

        super().__init__()

    def create_unique_symbol(self, base_symbol, value, description):
        """
        Create a unique symbol name for constitutive model parameters.

        Symbol naming priority:
        1. If material_name is set: η → η_{material_name}
        2. Else if multiple instances of same class: η → η^{(n)}
        3. Else: use base symbol as-is

        Parameters
        ----------
        base_symbol : str
            The base LaTeX symbol name (e.g., r"\\eta", r"\\kappa")
        value : float or expression
            The initial value for the symbol
        description : str
            Description of the parameter

        Returns
        -------
        UWexpression
            Expression with unique symbol name
        """
        # Priority 1: User-specified material name (subscript notation)
        if self._material_name is not None:
            symbol_name = rf"{{{base_symbol}}}_{{\mathrm{{{self._material_name}}}}}"
        # Priority 2: Multiple instances of same class (superscript notation)
        elif self._class_instance_number > 0:
            symbol_name = rf"{{{base_symbol}}}^{{({self._class_instance_number})}}"
        # Priority 3: First/only instance - clean symbol
        else:
            symbol_name = base_symbol

        return expression(symbol_name, value, description)

    class _Parameters(_ParameterBase):
        """Any material properties that are defined by a constitutive relationship are
        collected in the parameters which can then be defined/accessed by name in
        individual instances of the class.
        """

        def __init__(inner_self, _owning_model):
            inner_self._owning_model = _owning_model
            return

    @property
    def Unknowns(self):
        r"""Reference to the solver's unknown fields.

        Returns
        -------
        Unknowns
            Container holding the primary unknown field(s) (e.g., velocity,
            pressure, temperature) that this constitutive model operates on.
        """
        return self._Unknowns

    # We probably should not be changing this ever ... does this setter even belong here ?
    @Unknowns.setter
    def Unknowns(self, unknowns):
        """Set the solver unknowns (invalidates setup)."""
        self._Unknowns = unknowns
        self._solver_is_setup = False
        return

    def _refuse_unknowns(self, unknowns):
        """Raise if this model cannot read ``unknowns``. A solver calls it before
        it sets anything on the model, so that a model it refuses is left as it
        was. A model that reads any solver's unknowns refuses none.

        Interim. Today a family overrides this with its own check (the solid
        laws refuse unknowns whose ``kinematics`` is not ``"displacement"``).
        The plan is for the solver's unknowns to declare what they supply
        (``strain``, ``strain_rate``, ...) and each model what it reads, and for
        this base method to compare the two for every model. The overrides then
        go. See ``docs/developer/design/KINEMATIC_DECLARATIONS_2026-12.md``."""
        return

    def _second_invariant(self, M):
        r"""Second invariant of a deviatoric tensor of this model (a strain
        rate, a stress), as the solver's kinematics define it.

        The solver supplies it (``Unknowns.second_invariant``) because only the
        solver knows what its tensors leave out: the thin sheet's in-plane
        tensors stand for 3-D ones with :math:`M_{nn} = -\operatorname{tr}M`.
        Otherwise the plain contraction :math:`\sqrt{M_{ij}M_{ij}/2}`."""
        invariant = getattr(self.Unknowns, "second_invariant", None)
        if invariant is None:
            return sympy.sqrt((M**2).trace() / 2)
        return invariant(M)

    @property
    def K(self):
        r"""Primary constitutive property (viscosity, diffusivity, etc.).

        Returns
        -------
        UWexpression
            The material property defining the flux-gradient relationship.
        """
        return self._K

    @property
    def u(self):
        r"""The primary unknown field from the solver.

        Returns
        -------
        MeshVariable
            The unknown field (velocity, temperature, etc.).
        """
        return self.Unknowns.u

    @property
    def grad_u(self):
        r"""Gradient of the unknown field.

        For scalar fields, this is a vector. For vector fields (velocity),
        this is the velocity gradient tensor :math:`\nabla \mathbf{u}`.

        Returns
        -------
        sympy.Matrix
            Gradient/Jacobian of the unknown field.
        """
        mesh = self.Unknowns.u.mesh
        # return mesh.vector.gradient(self.Unknowns.u.sym)
        return self.Unknowns.u.sym.jacobian(mesh.CoordinateSystem.N)

    @property
    def DuDt(self):
        r"""Material derivative operator for the unknown field.

        Used in time-dependent problems to track Lagrangian or
        semi-Lagrangian derivatives.

        Returns
        -------
        SemiLagrangian_DDt or Lagrangian_DDt or None
            The material derivative operator, or None if not set.
        """
        return self._DuDt

    @DuDt.setter
    def DuDt(
        self,
        DuDt_value: Union[SemiLagrangian_DDt, Lagrangian_DDt],
    ):
        """Set the material derivative operator for the unknown."""
        self._DuDt = DuDt_value
        self._solver_is_setup = False
        return

    @property
    def DFDt(self):
        """Material derivative operator for the flux history."""
        return self._DFDt

    # Do we want to lock this down ?
    @DFDt.setter
    def DFDt(
        self,
        DFDt_value: Union[SemiLagrangian_DDt, Lagrangian_DDt],
    ):
        """Set the material derivative operator for flux history."""
        self._DFDt = DFDt_value
        self._solver_is_setup = False
        return

    ## Properties on all sub-classes

    @property
    def C(self):
        """The matrix form of the constitutive model (the `c` property)
        that relates fluxes to gradients.
        For scalar problem, this is the matrix representation of the rank 2 tensor.
        For vector problems, the Mandel form of the rank 4 tensor is returned.
        NOTE: this is an immutable object that is _a view_ of the underlying tensor
        """
        if not self._is_setup:
            self._build_c_tensor()

        d = self.dim
        rank = len(self.c.shape)

        if rank == 2:
            return sympy.Matrix(self._c).as_immutable()
        else:
            return uw.maths.tensor.rank4_to_mandel(self._c, d).as_immutable()

    @property
    def c(self):
        """The tensor form of the constitutive model that relates fluxes to gradients. In scalar
        problems, `c` and `C` are equivalent (matrices), but in vector problems, `c` is a
        rank 4 tensor. NOTE: `c` is the canonical form of the constitutive relationship.
        """

        if not self._is_setup:
            self._build_c_tensor()
        if hasattr(self._c, "sym"):
            return sympy.Matrix(self._c.sym).as_immutable()
        else:
            return self._c.as_immutable()

    @property
    def flux(self):
        """Computes the effect of the constitutive tensor on the gradients of the unknowns.
        (always uses the `c` form of the tensor). In general cases, the history of the gradients
        may be required to evaluate the flux.
        """

        ddu = self.grad_u

        return self._q(ddu)

    def _q(self, ddu):
        """Generic flux term"""

        if not self._is_setup:
            self._build_c_tensor()

        c = self.c
        rank = len(c.shape)

        # tensor multiplication

        if rank == 2:
            flux = c * ddu.T
        else:  # rank==4
            flux = sympy.tensorcontraction(
                sympy.tensorcontraction(sympy.tensorproduct(c, ddu), (1, 5)), (0, 3)
            )

        return sympy.Matrix(flux)

    @property
    def flux_1d(self):
        """Computes the effect of the constitutive tensor on the gradients of the unknowns.
        (always uses the `c` form of the tensor). In general cases, the history of the gradients
        may be required to evaluate the flux. Returns the Voigt form that is flattened so as to
        match the PETSc field storage pattern for symmetric tensors.
        """

        flux = self.flux

        if flux.shape[0] == 1:
            return flux

        if flux.shape[1] == 1:
            return flux.T

        assert (
            flux.is_symmetric()
        ), "The conversion of tensors to Voigt form is only defined for symmetric tensors in underworld\
            but for non-symmetric tensors, the .flat() method is a potential replacement"

        return uw.maths.tensor.rank2_to_voigt(flux, dim=self.dim)

    @property
    def flux_jacobian(self):
        """Optional smooth surrogate flux for Jacobian assembly.

        Returns ``None`` by default, meaning the solver differentiates the
        exact :attr:`flux` (the Newton fix unwraps it first; a generic Min/Max
        kink-smoothing fallback then rounds any remaining yield kink).

        Set this to a custom SymPy expression to override the Jacobian tangent
        independently of the residual flux.  The residual still uses the exact
        :attr:`flux`, so the converged solution satisfies the true constitutive
        law — only the Newton search direction is smoothed, giving a robust,
        line-search-friendly tangent without changing the answer.

        Use cases:

        * A model whose flux has a non-smooth yield kink (e.g. hard-``Min``
          viscoplasticity) supplies a physically-motivated *smooth law for the
          tangent only*.

        * A model whose flux contains composition-dependent coefficients
          (e.g. multicomponent diffusion) may supply a *constant-coefficient*
          version to give the solver a clean SPD Jacobian while keeping the
          exact physics in the residual.

        Shape must match :attr:`flux` (the solver substitutes it for ``F1`` when
        forming the velocity-gradient Jacobian blocks).
        """
        return self._flux_jacobian

    @flux_jacobian.setter
    def flux_jacobian(self, value):
        """Set a custom Jacobian flux expression (or None to revert)."""
        self._flux_jacobian = value
        # Signal the solver to rebuild its pointwise Jacobian function.
        # Without this, the change is silently ignored until something
        # else triggers a re-setup.
        self._solver_is_setup = False

    def _coupled_field_requests(self, material_indicator=None):
        """Coupled volume fields this model needs solved with the flow, as
        ``(field, F0, F1)`` tuples for :meth:`SNES_Stokes.add_coupled_field`. The
        solver registers them before it is set up, and refreshes them at every
        solve. None for most models; a yielding model with a :class:`Micromorphic`
        regularisation asks for its chi, unless its yield is disabled.

        Parameters
        ----------
        material_indicator : expression, optional
            The model's material indicator when it is a constituent of a
            :class:`MultiMaterialConstitutiveModel` (the default mask of its
            regularisation); None for a model used on its own.

        Returns
        -------
        list of tuple
        """
        params = getattr(self, "Parameters", None)
        reg = getattr(params, "plastic_regularisation", None) if params is not None else None
        if reg is None:
            return []
        if reg._material_indicator is not material_indicator:
            reg._material_indicator = material_indicator
            self._reset()                       # its law reads the mask
        tau_y = getattr(params, "yield_stress", None)
        if tau_y is not None and getattr(tau_y, "sym", tau_y) == sympy.oo:
            return []                           # no yield law to regularise
        return [reg.coupled_field_request()]

    def _regularisation_strain_rate(self):
        """The strain-rate invariant a yield-law regularisation reads: the one the
        model's own yield law compares against."""
        return self._strainrate_inv_II

    def _regularised_yield_stress(self, tau_y):
        """``tau_y`` plus the regularisation's shift (none without one). Applied
        before the floor, wherever the model's yield law reads its yield stress."""
        params = getattr(self, "Parameters", None)
        reg = getattr(params, "plastic_regularisation", None) if params is not None else None
        return tau_y if reg is None else tau_y + reg.shift()

    def _reset(self):
        """Flags that the expressions in the consitutive tensor need to be refreshed and also that the
        solver will need to rebuild the stiffness matrix and jacobians"""

        self._solver_is_setup = False
        self._is_setup = False

        # Propagate invalidation to solver if we have a reference.
        # A constitutive parameter change affects the F1 pointwise function
        # only — the DM, fields, and BCs are unchanged. The solver's
        # _build() can swap functions in place without DM teardown.
        if hasattr(self, "Parameters") and hasattr(self.Parameters, "_solver"):
            if self.Parameters._solver is not None:
                self.Parameters._solver._needs_function_rewire = True

        return

    @property
    def requires_stress_history(self):
        """Whether this model needs DFDt stress history tracking.

        Models that return True require a solver with stress history
        management (e.g. VE_Stokes). Assigning such a model to a plain
        Stokes solver will raise an error.
        """
        return False

    @property
    def supports_yield_homotopy(self):
        """Whether this model can be solved by a single-parameter yield homotopy.

        ``True`` on the yielding models, which carry a δ-parameterised soft-min
        yield law that sharpens to the exact ``Min`` as δ→0 — see
        :meth:`_yield_homotopy_control`. ``solver.solve(homotopy=True)`` refuses a
        model that returns ``False`` (a purely viscous model has no yield surface to
        sharpen, so there is nothing to march).
        """
        return False

    @property
    def stress_history_ddt_kwargs(self):
        """Extra kwargs passed to the auto-DDt creation when this model
        triggers it via ``requires_stress_history = True``.

        Default: empty dict (BDF-only models). ETD-2 / exponential models
        override to inject ``with_forcing_history=True`` so the DDt
        allocates a forcing-history slot.
        """
        return {}

    def _update_history_coefficients(self):
        """Uniform pre-solve hook the Stokes solver calls before each solve.

        Default: no-op (non-stress-history models have nothing to update).
        BDF-style stress-history subclasses (VEP, TI-VEP) override to
        delegate to ``_update_bdf_coefficients``. ETD-2 / exponential
        subclasses (e.g. ``MaxwellExponentialFlowModel``) override to
        update α, φ on the DDt. The solver dispatches uniformly through
        this method — no ``isinstance`` checks at the solver layer.
        """
        return

    def _update_history_post_solve(self):
        """Uniform post-solve hook the Stokes solver calls after each solve.

        Default: no-op. Subclasses that store extra integrator state for
        the next step (e.g. ETD-2 storing ε̇ⁿ in ``forcing_star``) override.
        """
        return

    @property
    def plastic_fraction(self):
        """Fraction of strain rate that is plastic (0 for non-plastic models).

        Returns a sympy expression that can be evaluated post-solve via
        ``uw.function.evaluate(cm.plastic_fraction, coords)``.
        """
        return sympy.Integer(0)

    def _build_c_tensor(self):
        """Return the identity tensor of appropriate rank (e.g. for projections)"""

        self._c = self._K * uw.maths.tensor.rank4_identity(self.dim)
        self._is_setup = True

        return

    @classmethod
    def describe_class(cls, depth=4):
        """The family: its parameters, with symbol, units and description,
        from the descriptors on its ``_Parameters`` class, and its
        documentation — with no instance."""
        from underworld3.utilities.describe import record
        from underworld3.utilities._api_tools import ExpressionDescriptor
        doc = (cls.__doc__ or "").strip()
        terms = []
        params = getattr(cls, "_Parameters", None)
        if params is not None:
            seen = set()
            for base in params.__mro__:
                for key, attr in base.__dict__.items():
                    if isinstance(attr, ExpressionDescriptor) and key not in seen:
                        seen.add(key)
                        terms.append({"name": key, "symbol": getattr(attr, "name", None), "latex": None,
                                      "text": None, "units": getattr(attr, "units", None),
                                      "description": (getattr(attr, "description", "") or "").strip(),
                                      "where": []})
        facts = {}
        try:
            from underworld3.utilities.capabilities import guides_for
            linked = guides_for(cls.__name__)
            if linked:
                facts["guides"] = linked
        except Exception:
            pass
        return record("constitutive_model_family", cls.__name__, doc.split("\n")[0],
                      documentation=doc or None, facts=facts or None, terms=terms or None)

    def describe(self, depth=4):
        """What this constitutive model is, as data: its parameters as terms,
        with the named expressions inside each followed to ``depth``, and
        the flux it defines as a form where it can be formed."""
        import sympy
        from underworld3.utilities.describe import record, term

        def unpack(expression, level, seen):
            out = []
            if level > depth or expression is None:
                return out
            try:
                found = list(uw.function.fn_extract_expressions(expression))
            except Exception:
                return out
            for named in sorted(found, key=lambda e: str(getattr(e, "symbol", e))):
                symbol = str(getattr(named, "symbol", named))
                if symbol in seen:
                    continue
                seen.add(symbol)
                entry = term(symbol, named)
                entry["where"] = unpack(getattr(named, "sym", None), level + 1, seen)
                out.append(entry)
            return out

        terms = []
        params = getattr(self, "Parameters", None)
        if params is not None:
            from underworld3.utilities._api_tools import ExpressionDescriptor
            names = []
            for cls in type(params).__mro__:
                for key, attr in cls.__dict__.items():
                    if isinstance(attr, ExpressionDescriptor) and key not in names:
                        names.append(key)          # a property is an alias of one of these
            for name in names:
                try:
                    value = getattr(params, name)
                except Exception:
                    continue
                if not (hasattr(value, "sym") and hasattr(value, "symbol")):
                    continue
                entry = term(name, value)
                entry["where"] = unpack(value.sym, 1, set())
                terms.append(entry)
        facts = {"dimension": getattr(self, "dim", None)}
        reg = getattr(params, "plastic_regularisation", None) if params is not None else None
        if reg is not None:
            facts["plastic regularisation"] = (
                f"{type(reg).__name__}: field {reg.chi.clean_name} solved with the flow; "
                f"yield stress + mask H (edot_II - chi)")
            for name, value in (("plastic_regularisation.length", reg.length),
                                ("plastic_regularisation.modulus", reg.modulus)):
                entry = term(name, value)
                entry["where"] = unpack(value.sym, 1, set())
                terms.append(entry)
        forms = {}
        try:
            flux = self.flux
            forms["flux"] = {"symbol": r"\mathbf{F}", "description": "the flux this model defines",
                             "latex": sympy.latex(flux), "text": str(flux), "where": []}
        except Exception:
            pass
        doc = (type(self).__doc__ or "").strip().split("\n")[0]
        return record("constitutive_model", type(self).__name__, doc,
                      facts=facts, terms=terms, forms=forms or None)



class ViscousFlowModel(Constitutive_Model):
    r"""
    Viscous flow constitutive model for Stokes-type solvers.

    Defines the relationship between deviatoric stress and strain rate:

    .. math::

        \tau_{ij} = \eta_{ijkl} \cdot \frac{1}{2} \left[ \frac{\partial u_k}{\partial x_l}
        + \frac{\partial u_l}{\partial x_k} \right]

    where :math:`\eta` is the viscosity, which can be a scalar constant, SymPy
    function, Underworld mesh variable, or any valid combination. This results
    in an isotropic (but not necessarily homogeneous or linear) relationship
    between :math:`\tau` and the velocity gradients.

    Parameters
    ----------
    unknowns : Unknowns
        The solver unknowns (typically velocity and pressure fields).
    material_name : str, optional
        Name identifier for this material (used in multi-material setups).

    Examples
    --------
    >>> import underworld3 as uw
    >>> stokes = uw.systems.Stokes(mesh)
    >>> viscous = uw.constitutive_models.ViscousFlowModel(stokes.Unknowns)
    >>> viscous.Parameters.shear_viscosity_0 = 1e21  # Pa.s
    >>> stokes.constitutive_model = viscous

    See Also
    --------
    ViscoPlasticFlowModel : Adds yield stress for plastic behavior.
    ViscoElasticPlasticFlowModel : Adds viscoelastic memory.
    """

    #     ```python
    # class ViscousFlowModel(Constitutive_Model)
    # ...
    # ```
    # ### Example

    # ```python
    # viscous_model = ViscousFlowModel(dim)
    # viscous_model.material_properties = viscous_model.Parameters(viscosity=viscosity_fn)
    # solver.constititutive_model = viscous_model
    # ```

    # ```python
    # tau = viscous_model.flux(gradient_matrix)
    # ```

    def __init__(self, unknowns, material_name: str = None):
        # All this needs to do is define the
        # viscosity property and init the parent(s)
        # In this case, nothing seems to be needed.
        # The viscosity is completely defined
        # in terms of the Parameters

        super().__init__(unknowns, material_name=material_name)

        # self._viscosity = expression(
        #     R"{\eta_0}",
        #     1,
        #     " Apparent viscosity",
        # )

    class _Parameters(_ParameterBase, _ViscousParameterAlias):
        """Any material properties that are defined by a constitutive relationship are
        collected in the parameters which can then be defined/accessed by name in
        individual instances of the class.

        Now uses Parameter descriptor pattern for automatic lazy evaluation preservation
        with unit-aware quantities.
        """

        # Import Parameter descriptor (must use absolute import inside nested class)
        import underworld3.utilities._api_tools as api_tools

        # Define shear_viscosity_0 as a Parameter descriptor
        # The lambda receives the _Parameters instance and creates the expression via the owning model
        shear_viscosity_0 = api_tools.Parameter(
            r"\eta",
            lambda params_instance: params_instance._owning_model.create_unique_symbol(
                r"\eta", 1, "Shear viscosity"
            ),
            "Shear viscosity",
            units="Pa*s"
        )

        def __init__(
            inner_self,
            _owning_model,
        ):
            inner_self._owning_model = _owning_model
            # Note: shear_viscosity_0 is now a descriptor, no need to create it here

    @property
    def viscosity(self):
        """Whatever the consistutive model defines as the effective value of viscosity
        in the form of an uw.expression"""

        return self.Parameters.shear_viscosity_0

    @property
    def divergence_viscosity(self):
        r"""The viscosity the divergence correction applies to
        :math:`\nabla\cdot u`, :math:`\eta_{\mathrm{div}}`.

        A Stokes--Darcy momentum row carries the correction
        :math:`-c\,\eta_{\mathrm{div}}\,(\nabla\cdot u)\,\boldsymbol{I}`, the
        volumetric part of the stress, and this property is its coefficient.
        For an isotropic model the bulk viscosity is :attr:`viscosity`, so the
        two agree. An exponential (ETD) integrator carries the time-integration
        factor :math:`1-\varphi` in the strain rate rather than in the
        viscosity, so the coefficient is scaled by it here, as the stress is.
        That factor is this integrator's, read from the model's own
        ``_exp_phi``; an exponential model whose stress carries a different
        factor must override this property rather than rely on the default.

        The transverse-isotropic models override this. Their tensor separates a
        bulk viscosity :math:`\eta_0` from the fault-plane shear viscosity
        :math:`\eta_1`, the viscoelastic-plastic one reports :math:`\eta_1`
        from :attr:`viscosity`, and the divergence correction needs
        :math:`\eta_0`. The director's orientation does not enter: the
        anisotropic correction is trace-free, so the volumetric response is
        :math:`2\eta_0` at any angle, for the unit director the tensor assumes.
        """
        if getattr(self, "_integrator", "bdf") == "etd" and hasattr(self, "_exp_phi"):
            return (1 - self._exp_phi) * self.viscosity
        return self.viscosity

    @property
    def K(self):
        """Effective stiffness parameter (viscosity for viscous flow)"""
        return self.viscosity

    @property
    def flux(self):
        r"""Viscous stress tensor: :math:`\boldsymbol{\tau} = 2\eta\dot{\varepsilon}`."""
        edot = self.grad_u
        return self._q(edot)

    def _q(self, edot):
        """Apply constitutive tensor to strain rate to compute stress."""

        if not self._is_setup:
            self._build_c_tensor()

        c = self.c
        rank = len(c.shape)

        # tensor multiplication

        if rank == 2:
            flux = c * edot
        else:  # rank==4
            flux = sympy.tensorcontraction(
                sympy.tensorcontraction(sympy.tensorproduct(c, edot), (1, 5)), (0, 3)
            )

        return sympy.Matrix(flux)

    ## redefine the gradient for the viscous law as it relates to
    ## the symmetric part of the tensor only

    @property
    def grad_u(self):
        r"""Symmetric strain rate tensor (with 1/2 factor).

        .. math::
            \dot{\varepsilon}_{ij} = \frac{1}{2}\left(\frac{\partial u_i}{\partial x_j}
            + \frac{\partial u_j}{\partial x_i}\right)
        """
        # The solver owns the kinematics: Unknowns.E is sym(grad u) on a volume
        # mesh and the in-plane (projected) strain rate on a thin sheet.
        return sympy.Matrix(self.Unknowns.E)

    @property
    def plastic_fraction(self):
        """Fraction of strain rate that is plastic: 1 - η_vp / η_viscous."""
        return sympy.Max(0, 1 - self.viscosity / self.Parameters.shear_viscosity_0)

    def _build_c_tensor(self):
        """For this constitutive law, we expect just a viscosity function"""

        if self._is_setup:
            return

        d = self.dim
        viscosity = self.viscosity

        # Check for tensor forms first (Mandel matrix or full rank-4 tensor)
        dv = uw.maths.tensor.idxmap[d][0]
        if isinstance(viscosity, sympy.Matrix) and viscosity.shape == (dv, dv):
            # Mandel form of constitutive tensor
            self._c = 2 * uw.maths.tensor.mandel_to_rank4(viscosity, d)
        elif isinstance(viscosity, sympy.Array) and viscosity.shape == (d, d, d, d):
            # Full rank-4 tensor
            self._c = 2 * viscosity
        else:
            # Scalar viscosity case
            # UWexpression has __getitem__ from MathematicalMixin, making it Iterable,
            # which causes SymPy's array multiplication operator to reject it.
            # Solution: Use element-wise loop construction instead of operator overloading.
            # The multiplication creates Mul(scalar, UWexpression) objects which are NOT
            # Iterable, so array assignment accepts them. JIT unwrapper finds the
            # UWexpression atoms inside and substitutes correctly.

            identity = uw.maths.tensor.rank4_identity(d)
            result = sympy.MutableDenseNDimArray.zeros(d, d, d, d)

            # Element-wise multiplication: c_ijkl = 2 * I_ijkl * viscosity
            for i in range(d):
                for j in range(d):
                    for k in range(d):
                        for l in range(d):
                            val = 2 * identity[i, j, k, l] * viscosity
                            # If simplification returns bare UWexpression (e.g., 2*(1/2)*visc = visc),
                            # wrap it to avoid Iterable check failure during assignment
                            if hasattr(val, '__getitem__') and not isinstance(val, (sympy.MatrixBase, sympy.NDimArray)):
                                val = sympy.Mul(sympy.S.One, val, evaluate=False)
                            result[i, j, k, l] = val

            self._c = result

        self._is_setup = True
        self._solver_is_setup = False

        return


    # --- Yield soft-min smoother (shared by the visco-plastic subclasses) -----------
    # The δ soft-min regularisation and the smooth-min FAMILY selection live on the
    # base class so every yielding model inherits one implementation. δ is held as a
    # constants[] UWexpression atom (not a baked float) so a homotopy can ramp it at
    # runtime via PetscDSSetConstants with no JIT recompile.

    def _get_yield_softness(self):
        r"""The soft-min regularisation δ as a ``constants[]`` UWexpression atom.

        Created lazily and kept in sync with ``self._yield_softness`` (the
        configured numeric value).  Storing δ as a UWexpression — rather than
        baking the float into the compiled flux — lets a yield homotopy ramp
        δ at runtime via ``PetscDSSetConstants`` with no JIT recompile.
        ``δ = 0`` makes the sqrt law identically ``Min``.
        """
        delta_value = getattr(self, "_yield_softness", 0.0)
        if getattr(self, "_yield_softness_expr", None) is None:
            self._yield_softness_expr = expression(
                R"{\updelta_{y}}",
                sympy.Float(delta_value),
                "Yield soft-min regularisation δ (rampable constant; δ=0 ⇒ exact Min)",
            )
            # The offset fixes WHERE the smoothed curve is pinned to the exact law.
            # Held as its OWN constant atom — a single symbol in the stress tensor —
            # so it does not blow the tensor up, while still tracking δ symbolically
            # (one δ update repacks both constants). See `yield_anchor`.
            self._yield_offset_expr = expression(
                R"{\updelta_{y,0}}",
                self._yield_offset_for_anchor(),
                "Yield soft-min offset; tracks δ so the chosen anchor is exact",
            )
            # The power mean's sharpness, held as its own atom like the offset. δ is
            # floored SMOOTHLY (+0.001, not Max()) so 1/δ stays finite as δ → 0 (a Max
            # on the δ atom triggers an unsupported symbolic numeric comparison).
            # Written inline, the exponent -1/(δ + 0.001) has a sum in its
            # denominator, and SymPy then evaluates im() of the whole base each time
            # it builds a**(-s) (its test for a power of E): 40 s of the notch Newton
            # source, 0.1 s with the atom (#823).
            self._yield_sharpness_expr = expression(
                R"{s_{y}}",
                1 / (self._yield_softness_expr + sympy.Rational(1, 1000)),
                "Power-mean soft-min sharpness s = 1/(δ + 0.001); tracks δ",
            )
        else:
            self._yield_softness_expr.sym = sympy.Float(delta_value)
        return self._yield_softness_expr

    def _yield_offset_for_anchor(self):
        r"""The sqrt soft-min offset that pins the chosen anchor, symbolic in δ."""
        delta = self._yield_softness_expr
        if getattr(self, "_yield_anchor", "onset") == "yield":
            return delta / 2
        return (-1 + sympy.sqrt(1 + delta**2)) / 2

    def _with_rate_strengthening(self, viscosity_yield, parameters):
        """``viscosity_yield + m * eta_reg`` when the model states a plastic rate
        strengthening, else ``viscosity_yield`` unchanged (no term compiled)."""
        eta_reg = getattr(parameters, "plastic_rate_strengthening", None)
        if _parameter_is_zero(eta_reg):
            return viscosity_yield
        return viscosity_yield + self._get_rate_strengthening_scale() * eta_reg

    def _get_rate_strengthening_scale(self):
        r"""The homotopy multiplier on ``plastic_rate_strengthening`` as a ``constants[]`` atom.

        The law is ``eta_pl -> tau_y/(2 edot_II) + m * eta_reg`` with ``m = 1`` the stated
        problem. A ladder in ``m`` from a large value (effectively viscous) down to 1 is an
        approach from above that ends at the problem as stated; ``m`` is a rampable
        constant, so each rung is a repack and not a recompile. The
        regularisation is a DECLARED parameter with its scale stated per model — there is
        no universal dimensionless value.
        """
        value = getattr(self, "_rate_strengthening_scale", 1.0)
        if getattr(self, "_rate_strengthening_scale_expr", None) is None:
            self._rate_strengthening_scale_expr = expression(
                R"{m_{\mathrm{reg}}}",
                sympy.Float(value),
                "Homotopy multiplier on the plastic rate strengthening (1 = the stated problem)",
            )
        else:
            self._rate_strengthening_scale_expr.sym = sympy.Float(value)
        return self._rate_strengthening_scale_expr

    @property
    def rate_strengthening_scale(self):
        """Multiplier ``m`` on ``Parameters.plastic_rate_strengthening``; 1 = as stated."""
        return getattr(self, "_rate_strengthening_scale", 1.0)

    @rate_strengthening_scale.setter
    def rate_strengthening_scale(self, value):
        # No _reset(): m is a constants[] atom and the next solve repacks it. A reset
        # would force a JIT rewire on every rung (measured 5.2 s against 0.23 s per rung
        # on a 0.25 box). Before the atom exists the value is read when it is created.
        self._rate_strengthening_scale = float(value)
        if getattr(self, "_rate_strengthening_scale_expr", None) is not None:
            self._rate_strengthening_scale_expr.sym = sympy.Float(self._rate_strengthening_scale)

    def _rate_strengthening_control(self):
        """How the solver ladders the declared rate strengthening (``m`` from the viscous
        limit down to 1). ``None`` when the model states no ``plastic_rate_strengthening``."""
        from underworld3.systems.yield_continuation import RateStrengtheningControl
        eta_reg = getattr(self.Parameters, "plastic_rate_strengthening", None)
        if _parameter_is_zero(eta_reg):
            return None

        def set_scale(value):
            self.rate_strengthening_scale = value

        return RateStrengtheningControl(
            set_scale=set_scale,
            tangent=self._yield_homotopy_tangent,
            scale=self._get_rate_strengthening_scale(),
            parameter=eta_reg,
            probe_terms=self._rate_strengthening_probe_terms(),
        )

    def _rate_strengthening_probe_terms(self):
        r"""Cell-wise terms the rate-strengthening ladder reads to place its rungs, or
        ``None`` when this model does not provide them (the ladder then needs an
        explicit ``scale0``).

        Returns a dict of expressions: ``viscous`` and ``eta_reg`` (their ratio, at any
        state, sets an entry ``m`` at which nothing yields), and ``onset_num`` /
        ``onset_den``, :math:`2\dot\varepsilon_{II}\eta_{ve} - \tau_y` and
        :math:`2\dot\varepsilon_{II}\eta_{reg}`, whose ratio is the ``m`` at which a cell
        just stops yielding at the current fields. Kept as a numerator/denominator pair
        so a rigid cell (zero strain rate) or a material with no regularisation (zero
        ``eta_reg``) gives finite values that the ladder masks, instead of an infinite
        or undefined quotient inside the kernel.
        """
        return None

    def _get_yield_offset(self):
        """The offset constant atom (lazily created alongside δ)."""
        if getattr(self, "_yield_offset_expr", None) is None:
            self._get_yield_softness()
        return self._yield_offset_expr

    def _get_yield_sharpness(self):
        """The power-mean sharpness atom ``s = 1/(δ + 0.001)`` (created alongside δ)."""
        self._get_yield_softness()
        return self._yield_sharpness_expr

    @property
    def yield_anchor(self):
        r"""Which point of the ``"softmin"`` yield law is pinned to the exact ``Min``.

        A soft-min rounds the yield corner by δ, and rounding a corner moves the whole
        curve — so the family has one free constant, fixed by choosing WHICH point the
        smoothed law must reproduce exactly. Both choices apply to both smoother
        families, and both recover ``Min`` as :math:`\delta \to 0`; they differ only in
        which SIDE of the exact law the curve sits on in between. Writing
        :math:`f = \eta_{ve} / \eta_{pl}` for the overstress ratio (so :math:`f = 1` is
        the yield point and :math:`f < 1` is unyielded):

        ``"onset"`` (default)
            Pins the unyielded limit :math:`f \to 0`, where :math:`\eta = \eta_{ve}`
            exactly, so a material that never yields gives the viscous answer. At the
            default δ = 0.1 the sqrt law under-stresses the yield point by 4.5%
            (:math:`\tau/\tau_y = 0.955` at :math:`f = 1`), recovers the plastic limit
            :math:`\tau \to \tau_y` from within 0.04%, and its tangent above yield is
            at least :math:`-10^{-4}` of the viscous one — perfect plasticity to within
            rounding, made positive by any ``plastic_rate_strengthening``. For a large
            homotopy δ the curve sits well BELOW the exact law at and above the yield
            point — the sqrt family undershoots for :math:`f < 2` (at
            :math:`\delta = 64`, :math:`\eta/\eta_{ve} = 0.80` at :math:`f = 0.5` where
            the exact law gives 1.0, and the yield point itself is a third
            under-stressed, :math:`\tau/\tau_y = 0.67`), and the power mean degenerates
            to the p-norm :math:`(\eta_{ve}^{-s} + \eta_{pl}^{-s})^{-1/s}`, which falls
            away to :math:`\eta \to 0` as δ grows. So neither family approaches the
            yield surface from above under this anchor. That matters whenever the
            problem's overstress ratio is O(1), because then the smoothed problem is
            WEAKER than the sharp one it is supposed to be an easy version of.

        ``"yield"``
            Pins :math:`f = 1`, so :math:`\tau/\tau_y = 1` exactly at the yield point
            for every δ and the curve is :math:`\ge` the exact law everywhere — a
            genuine approach from above, which is the safe direction for a homotopy
            entry. The sqrt family gets there with the offset :math:`\delta/2`; the
            power mean needs no offset at all, since averaging the two terms,
            :math:`\eta = ((\eta_{ve}^{-s} + \eta_{pl}^{-s})/2)^{-1/s}`, makes it a
            generalised mean, and a generalised mean returns the common value when its
            arguments are equal. The cost is stiffened unyielded material, bounded by a
            factor 2 for the sqrt family and by :math:`2^{\delta}` for the power mean,
            both decaying to 1 as :math:`\delta \to 0`. The power-mean bound is why its
            entry δ is O(1) and not O(10). The stiffening is not confined to the corner:
            the sqrt law is :math:`1/(1 - \delta/2)` times the viscous one for EVERY
            :math:`f \ll 1` (5% at δ = 0.1), and above yield its stress falls back to
            :math:`\tau_y` from :math:`1.033\,\tau_y` at :math:`f = 1.2`, so the
            yielded tangent is NEGATIVE (−0.029 of the viscous slope at δ = 0.1); the
            power mean's plastic limit is :math:`2^{\delta}\tau_y`, not :math:`\tau_y`.
            Use it for a δ march's entry, not as a single-solve law.
        """
        return getattr(self, "_yield_anchor", "onset")

    @yield_anchor.setter
    def yield_anchor(self, value):
        if value not in ("onset", "yield"):
            raise ValueError(
                f"yield_anchor must be 'onset' or 'yield', got {value!r}")
        self._yield_anchor = value
        # The sqrt family's offset atom holds the anchor's FORMULA, so it must be
        # rebuilt, not merely revalued — and _get_yield_softness only builds it
        # alongside δ. (The power mean carries the anchor in _combine_yield itself, so
        # for that family the _reset is the whole of the update.)
        #
        # Discarding the softness atom ORPHANS the δ held by any
        # YieldHomotopyControl built before this call: the control still ramps
        # the atom it captured, and the model now reads a fresh one. That cannot
        # bite a march, because `yield_continuation` refuses `anchor=` together
        # with a ready-made control — so the only way to reach it is to build a
        # control by hand, set the anchor afterwards, and read δ back off the
        # control for diagnostics. Set the anchor BEFORE building the control
        # (#490).
        self._yield_offset_expr = None
        self._yield_softness_expr = None
        self._yield_sharpness_expr = None
        self._reset()

    def _combine_yield(self, eta_ve, eta_pl):
        r"""Combine the visco-elastic/viscous viscosity ``eta_ve`` with the plastic
        (yield) viscosity ``eta_pl`` according to ``self._yield_mode``:

        - ``"min"``: exact hard ``Min(η_ve, η_pl)`` (sharp yield surface).
        - ``"harmonic"``: ``1/(1/η_ve + 1/η_pl)`` (a distinct smooth blend).
        - ``"softmin"``: the δ-parameterised soft-min, in the family chosen by
          ``self.yield_smoother`` (``"sqrt"`` or ``"powermean"``) and on the side of
          exact ``Min`` chosen by ``self.yield_anchor``. Which side is the property
          that matters for a homotopy, and it belongs to the ANCHOR, not the family:
          ``"onset"`` puts both families below ``Min`` near the yield point,
          ``"yield"`` puts both on or above it.
          The ``sqrt`` family is exactly ``Min`` at ``δ = 0``; the ``powermean``
          family is not — its sharpness ``s = 1/(δ + 0.001)`` saturates at 1000, so it
          lands within a factor :math:`2^{\pm(\delta + 0.001)}` of ``Min``, i.e. 0.07 %
          at ``δ = 0``. Measured on a 45 %-yielded box, that leaves the converged
          solution satisfying the exact yield law to 6e-10 of the initial residual — an
          order of magnitude INSIDE a 1e-8 solver tolerance, so the difference is not
          observable in practice (2026-07-27).

        Behaviour at the stock settings (``yield_mode`` per model default,
        ``yield_smoother="sqrt"``) is identical to the previous inline law — δ merely
        moves from a baked float to a ``constants[]`` atom (same value).
        """
        mode = getattr(self, "_yield_mode", "softmin")
        if mode == "harmonic":
            return 1 / (1 / eta_ve + 1 / eta_pl)
        if mode == "min":
            return sympy.Min(eta_ve, eta_pl)

        # "softmin": δ-parameterised smooth-min family.
        smoother = getattr(self, "_yield_smoother", "sqrt")
        delta = self._get_yield_softness()
        f = eta_ve / eta_pl
        if smoother == "powermean":
            # Soft-min of order -s in an overflow-safe harmonic-normalised form.
            s = self._get_yield_sharpness()
            a = 1 + f
            b = 1 + 1 / f
            # Harmonic mean written as eta_ve/(1+f), NOT eta_ve*eta_pl/(eta_ve+eta_pl).
            # The two are algebraically identical, but the product-over-sum form
            # evaluates to inf/inf = NaN when eta_pl is infinite — which is exactly
            # what a rigid (unyielded) point gives, since eta_pl = tau_y/(2 edot_II)
            # and edot_II = 0 there. That includes every point of a cold v=0 start.
            # In this form f -> 0 and N -> eta_ve, the correct viscous limit.
            N = eta_ve / a
            softmin = a ** (-s) + b ** (-s)
            if self.yield_anchor == "yield":
                # Averaging the two terms is what makes this a power MEAN rather than
                # a p-NORM, and it is the whole of the "yield" anchor for this family:
                # a generalised mean returns the common value when its arguments are
                # equal, so η = η_ve = η_pl exactly at f = 1 — no offset atom needed.
                softmin = softmin / 2
            return N * softmin ** (-1 / s)

        # default "sqrt" soft-min: η_ve / g(f), g(0)=1, g ≈ max(1, f), exact Min at δ=0.
        offset = self._get_yield_offset()
        g = 1 + (f - 1 + sympy.sqrt((f - 1) ** 2 + delta**2)) / 2 - offset
        return eta_ve / g

    @property
    def yield_smoother(self):
        r"""Which smooth-min FAMILY regularises the ``"softmin"`` yield mode.

        Both families use the same softness parameter ``δ`` (``yield_softness``)
        and approach exact ``Min`` as ``δ → 0``, but differ in how they round
        the kink:

        - ``"sqrt"`` (default): ``η_ve / g(f, δ)`` with
          ``g = 1 + ½(f−1+√((f−1)²+δ²)) − offset``, ``f = η_ve/η_pl``.  Exact
          ``Min`` at ``δ=0``.  Its smoothing authority saturates: as ``δ → ∞``,
          ``η → 2 η_ve/(f+2)``, so the most it can move a point is a factor
          ``2f/(f+2)`` — which tends to 1 as ``f → 1``.  On a problem whose
          overstress ratio is O(1) this family therefore has very little room to
          build an easier problem, however large δ is.
        - ``"powermean"``: the soft-min of order ``−s``,
          ``η_eff = (η_ve^(−s) + η_pl^(−s))^(−1/s)`` with ``s = 1/(δ + 0.001)``
          (``s→∞`` ⇒ ``Min``).  Unlike the sqrt family it does not saturate — it
          keeps moving with δ — which is what makes it usable where the sqrt family
          has no range.

        ``δ`` is NOT the same parameter in the two families and their schedules do
        not transfer: for the power mean ``s = 1/(δ + 0.001)``, so ``δ = 1`` is
        already the harmonic mean and useful entries are ``δ ≤ 1``; for the sqrt
        family δ is a percentage stress deviation and a generous entry is O(10).
        Take the entry from ``_yield_homotopy_control``, which asks the family.

        Which SIDE of ``Min`` a family sits on is set by ``yield_anchor``, not by the
        family — see that property.

        Selecting a family never changes ``yield_softness``: the power mean runs
        at the δ the model states, ``s = 1/(δ + 0.001)`` -- ``δ = 0`` is
        ``s = 1000``, close to the exact ``Min``; ``δ = 1`` is the harmonic mean,
        a distinct, strongly smoothed law (#782: selecting it used to bump a zero
        δ to 1 silently).
        """
        return getattr(self, "_yield_smoother", "sqrt")

    @yield_smoother.setter
    def yield_smoother(self, value):
        if value not in ("sqrt", "powermean"):
            raise ValueError(
                f"yield_smoother must be 'sqrt' or 'powermean', got '{value}'"
            )
        self._yield_smoother = value
        self._reset()

    # --- Smooth lower bounds (viscosity / yield floors) -----------------------------
    # A hard sympy.Max cutoff is non-differentiable at the corner. When the flux is
    # differentiated for the consistent-Newton tangent that kink breaks the tangent —
    # and, because one operand is a UWexpression over the fields, sympy's fuzzy `>=`
    # comparison cannot resolve it and recurses. In the smooth yield modes we therefore
    # round the floor with the same δ that regularises the yield transition, so the
    # whole effective viscosity stays differentiable and δ→0 recovers the sharp bound.

    @property
    def viscosity_min_rounding(self):
        r"""Rounding scale :math:`\epsilon` for the VISCOSITY floor, in viscosity units.

        A floor is a corner, and at :math:`\epsilon = 0` the smooth-max expression is
        algebraically exactly ``Max`` — non-differentiable, which the consistent-Newton
        tangent cannot cope with (it dies at ``nl=0, DIVERGED_LINEAR_SOLVE``). Without
        this property the only rounding available came from ``yield_mode``: zero under
        ``"min"``, and :math:`\delta\,|floor|` under the smooth modes, so the smoothing
        **vanished as δ → 0** — exactly where a yield homotopy lands.

        The floor is a different corner from the yield surface and needs a scale of its
        own. Set this to a small fraction of the floor (a few per cent is usually ample)
        and the cutoff becomes usable with ``consistent_jacobian=True`` at any δ,
        including δ = 0.

        ``None`` (the default) keeps the historical ``yield_mode``-derived behaviour, so
        nothing changes for existing models.

        Notes
        -----
        This matters for more than differentiability. A viscosity floor bounds how weak
        yielded material can become, and therefore bounds the viscosity CONTRAST the
        solution can develop — which is to say it bounds how localised the solution can
        be. A floor that is relaxed toward zero is a continuation from a diffuse,
        uniquely-solvable viscous problem toward the localised (near rigid-plastic)
        limit, tracking one branch as it sharpens. That is a solution-SELECTION
        homotopy, not a smoothness fix, and it is why the floor needs to be usable
        independently of δ.
        """
        return getattr(self, "_viscosity_min_rounding", None)

    @viscosity_min_rounding.setter
    def viscosity_min_rounding(self, value):
        # A rounding scale is a width, so it is non-negative by construction:
        # zero is the exact hard Max, positive rounds the corner. A negative
        # value has no reading — it would sharpen the corner past Max — and
        # since it reaches the tangent only through the compiled expression,
        # the symptom of setting one is a solver that will not converge rather
        # than anything naming this property (#490).
        if value is not None and not isinstance(value, sympy.Basic):
            if float(value) < 0.0:
                raise ValueError(
                    f"viscosity_min_rounding is a rounding WIDTH and cannot be "
                    f"negative; got {value}. Use 0 for the exact Max.")

        self._viscosity_min_rounding = value
        self._reset()

    def _apply_floor(self, value, floor, rounding=None):
        r"""Impose the lower bound :math:`value \ge floor`.

        In ``yield_mode="min"`` this is the exact hard ``sympy.Max(value, floor)`` —
        the sharp cutoff the model has always used. In the smooth yield modes
        (``"softmin"``/``"harmonic"``) it is the differentiable ``uw.maths.smooth_max``
        rounded by the yield softness δ *relative to the floor* (:math:`\epsilon =
        \delta\,|floor|`), so the whole effective viscosity — not only the yield
        transition — is differentiable for the consistent-Newton tangent. The relative
        rounding needs a non-zero ``floor`` for a length scale, which the numerical
        viscosity/yield floors provide; a cutoff *at zero* (a tension cutoff) has no
        such scale and is rounded by its own physical parameter via
        ``uw.maths.smooth_max`` at the call site instead.
        """
        # smooth_max is 1/2 (a + b + sqrt((a-b)^2 + eps^2)) — pure arithmetic on the
        # operands, so `floor` stays the symbolic Parameter that the JIT routes
        # through constants[], and sympy is never asked for the ordering test that
        # recurses on an opaque UWexpression. At eps = 0 this is exactly
        # Max(value, floor), but written without a comparison.
        #
        # TODO(DESIGN): the rounding scale is RELATIVE (delta * floor), so it
        # collapses for a tension cutoff at floor = 0 — now the default for
        # yield_stress_min. That leaves a hard corner: the floored yield stress is
        # exactly 0 in tension, hence eta_pl = tau_y/(2 edot_II) is exactly 0 and the
        # tangent through the soft-min is undefined there. A properly rounded cap
        # (Griffith / parabolic) needs an ABSOLUTE stress scale, which this signature
        # cannot supply. Maintainer decision pending (2026-07-26).
        if rounding is None:
            rounding = 0 if getattr(self, "_yield_mode", "min") == "min" \
                else self._get_yield_softness() * floor
        return uw.maths.smooth_max(value, floor, rounding)

    # Tangent this model wants while the yield homotopy marches. Newton is right for
    # a purely viscous-plastic yield; the elastic (VEP) subclasses override to the
    # frozen/Picard tangent, because the consistent yield tangent taken across the
    # elastic stress-history block makes the Jacobian indefinite and the linear
    # solve fails outright (DIVERGED_LINEAR_SOLVE).
    _yield_homotopy_tangent = True

    #: Entry δ per soft-min family. These are NOT interchangeable numbers: for the
    #: power mean the sharpness is s = 1/(δ + 0.001), so δ ≤ 1 and δ = 1 IS the harmonic
    #: mean; for the sqrt family δ is a percentage stress deviation and a generous entry
    #: is O(10). A sqrt-family δ handed to the power mean asks for a law a factor 2^δ
    #: away from Min — 65000 at δ=16 — which is why the entry has to come from the
    #: family, not the caller.
    _YIELD_HOMOTOPY_DELTA0 = {"powermean": 1.0, "sqrt": 16.0}

    def _yield_homotopy_control(self, smoother=None, anchor=None):
        """Put this model in its smooth (δ-parameterised) yield mode and describe
        how to march it.

        The model owns what the homotopy *means* for it: which knob is the
        continuation parameter, how to set it, and which tangent to pair it with.
        The solver only marches the number. Called by
        ``solver.solve(homotopy=True)``; see
        :doc:`nonlinear-solver-homotopy-warmstart` (Layer 2).

        Defaults to the power-mean family, whose large-δ limit is the harmonic mean —
        bounded by the background viscosity even as :math:`\\dot\\varepsilon \\to 0`, so
        the first (cold) solve of the march is well posed and no separate viscous
        pre-solve is needed.

        **Which family suits a given problem is not settled by theory** — it is set by
        the problem's overstress ratio :math:`f = \\eta_{ve}/\\eta_{pl}`, which is cheap
        to measure on the viscous seed before choosing. The sqrt family's smoothing
        saturates at a factor :math:`2f/(f+2)`, so on a problem where f is O(1) it can
        barely build an easier problem at all, however large δ is; the power mean does
        not saturate and has range there. Where f is large the position reverses.

        The side the regularised law sits on is set by ``anchor=``, not by the family.
        An entry problem should be no WEAKER than the sharp problem it precedes, so
        ``anchor="yield"`` is the safe direction for both families — see
        :attr:`yield_anchor`.

        Parameters
        ----------
        smoother : {"powermean", "sqrt"}, optional
            Soft-min family to march. ``None`` keeps the default (power mean).
        anchor : {"onset", "yield"}, optional
            Which point the smoothed law reproduces exactly. ``None`` leaves the
            model's current :attr:`yield_anchor` alone.

        Returns
        -------
        YieldHomotopyControl
            ``set_delta`` (model-owned setter for δ), ``tangent`` (the
            ``consistent_jacobian`` value to use), ``delta`` (the ``constants[]``
            atom itself, for diagnostics) and ``delta0`` (the family's entry δ).
        """
        from underworld3.systems.yield_continuation import YieldHomotopyControl

        if smoother is None:
            smoother = "powermean"
        if smoother not in self._YIELD_HOMOTOPY_DELTA0:
            raise ValueError(
                f"smoother must be one of {sorted(self._YIELD_HOMOTOPY_DELTA0)}, "
                f"got {smoother!r}"
            )

        self.yield_mode = "softmin"
        self.yield_smoother = smoother
        if anchor is not None:
            self.yield_anchor = anchor

        # No strain-rate floor is needed for the cold (v = 0) start the march begins
        # from: eta_pl = tau_y/(2 edot_II) is +inf there, which the soft-min carries
        # correctly to the viscous branch. See the harmonic-mean note in
        # _combine_yield for the one form that must be written carefully to keep it
        # so.

        def set_delta(value):
            # Go through the property, not the atom: `yield_softness` updates BOTH
            # the stored value and the constants[] atom, so a later
            # _get_yield_softness() cannot silently reset δ to a stale number.
            self.yield_softness = value

        return YieldHomotopyControl(
            set_delta=set_delta,
            tangent=self._yield_homotopy_tangent,
            delta=self._get_yield_softness(),
            delta0=self._YIELD_HOMOTOPY_DELTA0[smoother],
        )


## NOTE - retrofit VEP into here


class ViscoPlasticFlowModel(ViscousFlowModel):
    r"""
    Viscoplastic flow constitutive model with yield stress.

    Extends :class:`ViscousFlowModel` with a yield stress that limits the
    maximum deviatoric stress. When stress would exceed the yield stress,
    the effective viscosity is reduced to cap the stress.

    .. math::

        \tau_{ij} = \eta_\mathrm{eff} \cdot \dot{\varepsilon}_{ij}

    where the effective viscosity is:

    .. math::

        \eta_\mathrm{eff} = \operatorname{softmin}_\delta\left(\eta_0,
            \frac{\tau_y}{2\dot{\varepsilon}_{II}} + m\,\eta_\mathrm{reg}\right)

    and :math:`\tau_y` is the yield stress and :math:`\dot{\varepsilon}_{II}`
    is the second invariant of the strain rate. The combination is the δ-smoothed
    minimum by default (sqrt family, ``"onset"`` anchor, δ = 0.1: see
    :attr:`yield_mode`); ``yield_mode="min"`` gives the exact ``min``.
    :math:`\eta_\mathrm{reg}` is the declared ``plastic_rate_strengthening``
    (default 0, no term) and :math:`m` its homotopy multiplier
    (``rate_strengthening_scale``, 1 = as stated).

    Parameters
    ----------
    unknowns : Unknowns
        The solver unknowns (typically velocity and pressure fields).
    material_name : str, optional
        Name identifier for this material.

    Notes
    -----
    If yield stress is not defined, this model behaves identically to
    :class:`ViscousFlowModel`. The message ``not~yet~defined`` in the
    effective viscosity indicates missing parameters.

    See Also
    --------
    ViscousFlowModel : Base viscous model without yielding.
    ViscoElasticPlasticFlowModel : Adds viscoelastic memory.
    """

    def __init__(self, unknowns, material_name: str = None):
        # All this needs to do is define the
        # non-paramter properties that we want to
        # use in other expressions and init the parent(s)
        #

        super().__init__(unknowns, material_name=material_name)

        self._strainrate_inv_II = expression(
            r"\dot\varepsilon_{II}",
            self._second_invariant(self.grad_u),
            "Strain rate 2nd Invariant",
        )

        self._plastic_eff_viscosity = expression(
            R"{\eta_\textrm{eff,p}}",
            1,
            "Effective viscosity (plastic)",
        )

        # Yield-combination mode (see _combine_yield on the base class). Default
        # DEFAULT = the smooth yield law (since 2026-10-05): the exact hard Min is no
        # longer the default. The kink broke the consistent tangent at the yield corner
        # (and sympy's fuzzy comparisons on UWexpressions), and every hard case in the
        # Spiegelman campaign had to set these by hand. The "onset" anchor keeps the
        # viscous branch exact (a material that never yields is unchanged) and the
        # plastic limit exact; delta = 0.1 under-stresses the yield point itself by
        # 4.5% and leaves the yielded tangent at >= -1e-4 of the viscous one. (The
        # "yield" anchor was tried as the default and refused in review: 5% stiffer
        # unyielded material everywhere and a negative yielded tangent.) yield_mode =
        # "min" with yield_softness = 0 is still available, as an explicit choice.
        self._yield_mode = "softmin"
        self._yield_softness = 0.1        # δ (sqrt family: width of the rounding in f)
        self._yield_smoother = "sqrt"     # smooth-min family: "sqrt" | "powermean"
        self._yield_anchor = "onset"      # exact viscous branch and plastic limit
        self._yield_softness_expr = None  # constants[] δ atom (created lazily)
        self._yield_offset_expr = None    # onset-offset atom (created lazily)
        self._yield_sharpness_expr = None  # power-mean sharpness atom (created lazily)

    class _Parameters(_ParameterBase, _ViscousParameterAlias, _PlasticRegularisationSlot):
        """Any material properties that are defined by a constitutive relationship are
        collected in the parameters which can then be defined/accessed by name in
        individual instances of the class.

        `sympy.oo` (infinity) for default values ensures that sympy.Min simplifies away
        the conditionals when they are not required.

        Uses Parameter descriptor pattern for automatic lazy evaluation preservation
        with unit-aware quantities.
        """

        # Import Parameter descriptor (must use absolute import inside nested class)
        import underworld3.utilities._api_tools as api_tools

        shear_viscosity_0 = api_tools.Parameter(
            R"{\eta}",
            lambda inner_self: 1,
            "Shear viscosity",
            units="Pa*s",
        )

        shear_viscosity_min = api_tools.Parameter(
            R"{\eta_{\textrm{min}}}",
            lambda inner_self: -sympy.oo,
            "Shear viscosity, minimum cutoff",
            units="Pa*s",
        )

        yield_stress = api_tools.Parameter(
            R"{\tau_{y}}",
            lambda inner_self: sympy.oo,
            "Yield stress (DP)",
            units="Pa",
        )

        yield_stress_min = api_tools.Parameter(
            R"{\tau_{y, \mathrm{min}}}",
            lambda inner_self: 0,
            "Residual strength: the floor of the yield stress (stated, > 0, when the yield stress reads a field)",
            units="Pa",
        )

        strainrate_inv_II_min = api_tools.Parameter(
            R"{\dot\varepsilon_{\mathrm{min}}}",
            lambda inner_self: 0,
            "Strain rate invariant minimum value",
            units="1/s",
        )
        plastic_rate_strengthening = _plastic_rate_strengthening_parameter()

        def __init__(inner_self, _owning_model):
            inner_self._owning_model = _owning_model
            # Parameters are now descriptors - no manual initialization needed

    @property
    def viscosity(self):
        r"""Effective viscosity with plastic yielding.

        .. math::
            \eta_{\mathrm{eff}} = \operatorname{softmin}_\delta\left(\eta_0,
                \frac{\tau_y}{2\dot{\varepsilon}_{II}} + m\,\eta_\mathrm{reg}\right)

        where :math:`\dot{\varepsilon}_{II}` is the second invariant of strain rate
        (see the class docstring for the combination and the regularisation).
        """
        inner_self = self.Parameters
        # detect if values we need are defined or are placeholder symbols

        if inner_self.yield_stress.sym == sympy.oo:
            self._plastic_eff_viscosity.symbol = inner_self.shear_viscosity_0.symbol
            self._plastic_eff_viscosity._sym = inner_self.shear_viscosity_0._sym
            return self._plastic_eff_viscosity

        # Don't put conditional behaviour in the constitutive law
        # when it is not needed

        # Lower bound on the yield stress, defaulting to ZERO and therefore normally
        # active. tau_y is compared against the second invariant of the stress, so a
        # negative tau_y is meaningless — a pressure-dependent Drucker-Prager yield
        # C + sin(phi)*p goes negative in tension and must be cut off there rather
        # than propagated into tau_y/(2 edot_II). (The ±oo defaults elsewhere in
        # Parameters exist so sympy can cancel an unused term away; that trick is
        # wrong here, so this one defaults to 0 — maintainer ruling 2026-07-26.)
        # An explicit -oo still disables the floor. A yield stress that reads a field
        # needs a stated, positive floor (_require_residual_strength).
        # A regularisation's shift (Micromorphic) enters before the floor.
        _require_residual_strength(self, inner_self)
        tau_y = self._regularised_yield_stress(inner_self.yield_stress)
        if not _floor_is_off(inner_self.yield_stress_min):
            yield_stress = self._apply_floor(tau_y, inner_self.yield_stress_min)
        else:
            yield_stress = tau_y

        # Rate regularisation. eta_pl = tau_y / (2 edot_II) is unbounded as edot -> 0;
        # adding a floor to the strain rate caps it at tau_y/(2 edot_min) and so bounds
        # the viscosity CONTRAST, which is what conditions the velocity block (the same
        # role the Perzyna/rate-strengthening xi plays in the Spiegelman studies). The
        # parameter was declared on this model but never applied — the elastic models
        # (ViscoElasticPlastic, TransverseIsotropicVEP) have always used it. Default 0
        # = off, so the unregularised law is unchanged.
        if inner_self.strainrate_inv_II_min.sym != 0:
            viscosity_yield = yield_stress / (
                2 * (self._strainrate_inv_II + inner_self.strainrate_inv_II_min)
            )
        else:
            viscosity_yield = yield_stress / (2 * self._strainrate_inv_II)
        # The declared rate strengthening: eta_pl -> eta_pl + m * eta_reg. It floors the
        # plastic viscosity AND the tangent modulus along the strain-rate direction in
        # every yielded element (a static viscosity floor clips only the fastest cells and
        # leaves the tangent at zero elsewhere — the mechanism mode of a yielded layer).
        # Scale stated by the model; m is the homotopy multiplier, 1 = as stated.
        viscosity_yield = self._with_rate_strengthening(viscosity_yield, inner_self)

        # Combine the viscous and plastic (yield) viscosities: the δ-parameterised
        # smooth-min by default (see yield_mode / yield_smoother / yield_anchor);
        # yield_mode="min" gives the exact hard Min(η_0, η_yield).
        effective_viscosity = self._combine_yield(
            inner_self.shear_viscosity_0, viscosity_yield
        )

        # If we want to apply limits to the viscosity but see caveat above
        # Keep this as an sub-expression for clarity

        if inner_self.shear_viscosity_min.sym != -sympy.oo:
            self._plastic_eff_viscosity._sym = self._apply_floor(
                effective_viscosity, inner_self.shear_viscosity_min,
                rounding=self.viscosity_min_rounding,
            )

        else:
            self._plastic_eff_viscosity._sym = effective_viscosity

        # Returns an expression that has a different description
        return self._plastic_eff_viscosity

    @property
    def supports_yield_homotopy(self):
        """This model carries a δ-parameterised yield law — ``solve(homotopy=True)``
        can march it. See :meth:`_yield_homotopy_control`."""
        return True

    def _rate_strengthening_probe_terms(self):
        # See ViscousFlowModel._rate_strengthening_probe_terms: the same floors as
        # the viscosity above, so the ladder reads the law the solve runs.
        inner_self = self.Parameters
        tau = self._regularised_yield_stress(inner_self.yield_stress)
        if not _floor_is_off(inner_self.yield_stress_min):
            tau = self._apply_floor(tau, inner_self.yield_stress_min)
        edot = self._strainrate_inv_II
        if not _parameter_is_zero(inner_self.strainrate_inv_II_min):
            edot = edot + inner_self.strainrate_inv_II_min
        eta_reg = inner_self.plastic_rate_strengthening
        return dict(
            viscous=inner_self.shear_viscosity_0,
            eta_reg=eta_reg,
            onset_num=2 * edot * inner_self.shear_viscosity_0 - tau,
            onset_den=2 * edot * eta_reg,
        )

    @property
    def yield_mode(self):
        r"""How the viscous and plastic (yield) viscosities are combined.

        - ``"softmin"`` (default since 2026-10-05): the δ-parameterised smooth-min
          (family set by ``yield_smoother``, pinned by ``yield_anchor``, rounded by
          ``yield_softness``; default sqrt, "onset", δ = 0.1) — smooth enough for the
          consistent tangent, and the scale of a homotopy toward the sharp surface.
        - ``"min"``: exact hard ``Min(η_0, η_yield)`` — the sharp yield surface this
          model used until 2026-10-05; its kink breaks the Newton tangent at yield.
        - ``"harmonic"``: ``1/(1/η_0 + 1/η_yield)`` — a smooth blend.
        """
        return self._yield_mode

    @yield_mode.setter
    def yield_mode(self, value):
        if value not in ("min", "harmonic", "softmin"):
            raise ValueError(
                f"yield_mode must be 'min', 'harmonic', or 'softmin', got '{value}'"
            )
        self._yield_mode = value
        self._reset()

    @property
    def yield_softness(self):
        r"""Soft-min regularisation δ for ``yield_mode="softmin"`` (0 ⇒ exact Min).

        δ is held as a ``constants[]`` atom, so ramping it at runtime (this setter,
        or ``cm._get_yield_softness().sym = ...`` + ``solver._update_constants()``)
        does not trigger a JIT recompile — the basis of a scalable yield homotopy.
        """
        return self._yield_softness

    @yield_softness.setter
    def yield_softness(self, value):
        self._yield_softness = float(value)
        if getattr(self, "_yield_softness_expr", None) is not None:
            self._yield_softness_expr.sym = sympy.Float(self._yield_softness)
        self._reset()

    def plastic_correction(self) -> float:
        r"""Scaling factor to reduce stress to yield surface.

        .. math::
            f = \frac{\tau_y}{\tau_{II}}

        where :math:`\tau_{II}` is the second invariant of deviatoric stress.
        Returns 1 if no yield stress is set.
        """
        parameters = self.Parameters

        if parameters.yield_stress == sympy.oo:
            return sympy.sympify(1)

        stress = self.stress_projection()

        # The yield criterion in this case is assumed to be a bound on the second invariant of the stress

        stress_II = self._second_invariant(stress)

        correction = self._regularised_yield_stress(parameters.yield_stress) / stress_II

        return correction



#: Smallest conformation eigenvalue the log-conformation history takes the
#: logarithm of. The positive-definite step never produces a smaller one except
#: by round-off, so this only bounds psi; the health check counts where it acts.
_CONFORMATION_FLOOR = 1.0e-12


def _sym2_parts(m):
    """Mean and half-spread of the eigenvalues of a symmetric 2x2 matrix; the
    spread is lifted by 1e-8 so the closed forms below stay finite at an
    isotropic point (the lift is far below the solver tolerance)."""
    a, b, c = m[0, 0], m[1, 1], m[0, 1]
    mean = (a + b) / 2
    d = sympy.sqrt(((a - b) / 2) ** 2 + c ** 2 + 1.0e-16)
    return a, b, c, mean, d


def _expm_sym2(m):
    r"""Closed-form :math:`e^{M}` of a symmetric 2x2 matrix: positive-definite for any M."""
    a, b, c, mean, d = _sym2_parts(m)
    ch, sh = sympy.cosh(d), sympy.sinh(d) / d
    return sympy.exp(mean) * sympy.Matrix([[ch + sh * (a - mean), sh * c],
                                           [sh * c, ch + sh * (b - mean)]])


def _logm_sym2(m):
    r"""Closed-form :math:`\log M` of a symmetric 2x2 matrix, eigenvalues floored
    at :data:`_CONFORMATION_FLOOR`."""
    a, b, c, mean, d = _sym2_parts(m)
    l1 = sympy.log(sympy.Max(mean + d, _CONFORMATION_FLOOR))
    l2 = sympy.log(sympy.Max(mean - d, _CONFORMATION_FLOOR))
    k = (l1 - l2) / (2 * d)
    return sympy.Matrix([[(l1 + l2) / 2 + k * (a - mean), k * c],
                         [k * c, (l1 + l2) / 2 + k * (b - mean)]])


def _nondimensional_float(par):
    """A parameter's value as the kernels see it: scaled by the units system, as a
    float. ``float(par.sym)`` would be the magnitude in the parameter's own units
    (a viscosity in Pa s against a step in kyr). Raises TypeError or ValueError
    when the parameter is not a number."""
    from underworld3.function.expressions import unwrap_expression
    value = unwrap_expression(par, mode="nondimensional")
    return float(getattr(value, "magnitude", value))


def _etd_maxwell_time(eta, mu):
    """The Maxwell time tau = eta/mu the ETD coefficients are formed from: a plain
    number when both parameters are numbers, otherwise the ratio of the parameters'
    own expression atoms -- a field the kernels evaluate pointwise, scaled by the
    units system like any other parameter."""
    if mu.sym is sympy.oo:
        return sympy.oo
    try:
        eta_val = _nondimensional_float(eta)
        mu_val = _nondimensional_float(mu)
    except (TypeError, ValueError):
        # a vanishing modulus is the elastic limit (tau -> inf), as below
        return eta / sympy.Max(mu, uw.maths.functions.vanishing)
    return eta_val / mu_val if mu_val > 0 else sympy.oo


def _etd_timestep(dt):
    """The elastic timestep as a plain number, or None when it is unset (infinite)
    or cannot be read as one."""
    try:
        return _nondimensional_float(dt) if dt.sym is not sympy.oo else None
    except (TypeError, ValueError):
        return None


class _ExponentialCoefficients:
    r"""The exponential (ETD) integrator's coefficients, owned by the model:
    :math:`\alpha = e^{-\Delta t/\tau}` and :math:`\varphi = (1-\alpha)\,\tau/\Delta t`
    with :math:`\tau` the model's own Maxwell time. Models that share one stress
    history (the constituents of a multi-material model) each relax on theirs;
    a single pair on the history would carry whichever Maxwell time was written
    last."""

    def _allocate_exp_coefficients(self):
        """Allocate ``[alpha, phi]`` at the viscous limit (both zero); called once
        the model has its instance number."""
        self._exp_coeffs = _create_exp_coefficients(self._global_instance_number)
        _update_exp_values(self._exp_coeffs, None, None)

    @property
    def _exp_alpha(self):
        r"""The ETD :math:`\alpha` coefficient UWexpression."""
        return self._exp_coeffs[0]

    @property
    def _exp_phi(self):
        r"""The ETD :math:`\varphi` coefficient UWexpression."""
        return self._exp_coeffs[1]

    @property
    def _exp_one_minus_phi(self):
        r"""The ETD :math:`1-\varphi` coefficient UWexpression, formed without
        the cancellation of the difference as :math:`\Delta t/\tau \to 0`."""
        return self._exp_coeffs[2]

    @property
    def _exp_phi_minus_alpha(self):
        r"""The ETD :math:`\varphi-\alpha` coefficient UWexpression, formed
        without the cancellation of the difference as :math:`\Delta t/\tau \to 0`."""
        return self._exp_coeffs[3]

    def _update_exp_coefficients(self, maxwell_time, first_order=False):
        """Refresh ``[alpha, phi, 1-phi, phi-alpha]`` for this step from
        ``maxwell_time``; the step enters as the ``dt_elastic`` atom, so a field
        Maxwell time stays symbolic. ``first_order`` is the ETD-1 reduction
        ``phi = alpha``."""
        dt = self.Parameters.dt_elastic
        _update_exp_values(self._exp_coeffs, _etd_timestep(dt), maxwell_time,
                           dt_symbol=dt, first_order=first_order)


class ViscoElasticPlasticFlowModel(_ExponentialCoefficients, ViscousFlowModel):
    r"""
    Viscoelastic-plastic flow constitutive model.

    The stress (flux term) is given by:

    .. math::

        \tau_{ij} = \eta_{ijkl} \cdot \frac{1}{2} \left[ \frac{\partial u_k}{\partial x_l}
        + \frac{\partial u_l}{\partial x_k} \right]

    where :math:`\eta` is the viscosity, a scalar constant, SymPy function,
    Underworld mesh variable, or any valid combination. This results in an
    isotropic (but not necessarily homogeneous or linear) relationship between
    :math:`\tau` and the velocity gradients. You can also supply :math:`\eta_{IJ}`,
    the Mandel form of the constitutive tensor, or :math:`\eta_{ijkl}`, the rank-4 tensor.

    The Mandel constitutive matrix is available in `viscous_model.C` and the rank 4 tensor form is
    in `viscous_model.c`.  Apply the constitutive model using:

    """

    def __init__(self, unknowns, order=1, integrator: str = "bdf",
                 material_name: str = None, objective_rate: str = "none",
                 stress_history: str = "stress", convected_step: str = None,
                 objective_order=None):
        """Construct a viscoelastic-plastic flow model.

        Parameters
        ----------
        unknowns : Unknowns
            The solver unknowns (velocity, pressure).
        order : int, default 1
            Time-integration order. Combines with ``integrator``:

            - ``integrator='bdf', order=1``: BDF-1 (backward Euler).
            - ``integrator='bdf', order=2``: BDF-2.
            - ``integrator='etd', order=1``: ETD-1 (single-step,
              fully L-stable, recommended default for VEP+yield).
            - ``integrator='etd', order=2``: ETD-2 (single-step
              with linear-quadrature forcing history; accurate on
              smooth VE but **unstable in tight-yield VEP** —
              produces global runaway, see EXPONENTIAL_VE_INTEGRATOR.md
              lessons #7, #9).
        integrator : str, default "bdf"
            Time-integration scheme:

            - ``"bdf"``: backward differentiation formula on the
              deviatoric-stress rate equation. Production default.
            - ``"etd"``: exponential time-differencing — integrates the
              Maxwell relaxation operator analytically (``α = exp(-Δt/τ)``).
              ``order=1`` is the recommended default for new code: same
              stability as BDF-1, exact handling of the relaxation factor
              at large ``Δt/τ``. ``order=2`` adds linear quadrature on
              the forcing history for higher accuracy on smooth VE
              (4.3× more accurate than BDF-2 on ``bench_ve_harmonic``)
              but blows up under active yield in tight-yield TI faults.
              See ``docs/developer/design/EXPONENTIAL_VE_INTEGRATOR.md``.
        material_name : str, optional
            Name identifier for this material.
        objective_rate : {"none", "upper_convected", "jaumann"}, default "none"
            The objective stress rate the carried stress obeys (see
            :meth:`_objective_term`).
        stress_history : {"stress", "log_conformation"}, default "stress"
            What the stress history stores. ``"log_conformation"`` stores
            :math:`\psi = \log(\sigma/G + I)` and the model reads
            :math:`\sigma^* = G(e^{\psi^*} - I)`, a conformation whatever the
            history's interpolation, projection or fit did to :math:`\psi`.
            The step is still taken on the conformation, where the relaxation
            is linear, so neither integrator changes. Upper-convected, first
            order, 2-D; it implies ``convected_step="deformation"``.
        convected_step : {"linear", "deformation"}, optional
            How the upper-convected stretching is taken over one step. In the
            conformation :math:`c = \sigma/G + I`, ``"linear"`` advances the
            carried state by :math:`c^* + \Delta t\,(Lc^* + c^*L^T)`, which
            loses positive-definiteness once :math:`\Delta t\,|L|` is of
            order one; ``"deformation"`` uses :math:`F c^* F^T` with
            :math:`F = I + \Delta t\,L`, positive-definite for any step and
            equally first order (with the exponential integrator the
            stretching of the relaxation target is completed the same way).
            Default ``"linear"``, or ``"deformation"`` with the
            log-conformation history, which requires it.
        objective_order : int or "cayley", optional
            How much of the step that carries the stress is taken, with
            ``convected_step="linear"``. Over one step the convected stress is
            :math:`M\sigma^*M^T` with :math:`M = e^{\Delta t K}` (:math:`K = W`
            for the Jaumann rate, :math:`L` for the upper-convected); order
            :math:`q` keeps the terms of total order up to :math:`q` in
            :math:`\Delta t`,

            .. math::
                \sum_{i+j \le q} \frac{\Delta t^{i+j}}{i!\,j!}\,
                K^i\sigma^*(K^T)^j ,

            so ``1`` is :math:`\sigma^* + \Delta t\,(K\sigma^* + \sigma^*K^T)`,
            the explicit source, and each order adds the next terms.
            ``"cayley"`` (Jaumann only) rotates by
            :math:`R = (I - \Delta tW/2)^{-1}(I + \Delta tW/2)`: exactly
            orthogonal, so a rigid rotation carries the stress rigidly at any
            step, with an angle :math:`2\arctan(\omega\Delta t/2)` against
            :math:`\omega\Delta t`. The step acts on the newest history level:
            orders above one, and ``"cayley"``, need a first-order history.
            Default ``1``; a thin sheet takes ``"cayley"`` with the Jaumann
            rate and a first-order history unless an order is given here.
        """
        if integrator not in ("bdf", "etd"):
            raise ValueError(
                f"integrator must be 'bdf' or 'etd', got '{integrator!r}'"
            )
        if integrator == "etd" and order not in (1, 2):
            raise ValueError(
                f"integrator='etd' supports order=1 (ETD-1, default-recommended) "
                f"or order=2 (ETD-2, accurate for smooth VE; avoid in tight-yield "
                f"VEP where it produces global runaway). Got order={order}."
            )
        self._integrator = integrator
        if objective_rate not in ("none", "upper_convected", "jaumann"):
            raise ValueError(
                f"objective_rate must be 'none', 'upper_convected' or 'jaumann', got {objective_rate!r}")
        # Which objective stress rate the carried stress obeys. "none" transports
        # the components as a passive tensor (a linear Maxwell fluid carried by
        # the flow); "upper_convected" adds L.sigma + sigma.L^T, which makes
        # the element the UCM / Oldroyd-B fluid; "jaumann" adds W.sigma -
        # sigma.W (co-rotational). The term is taken on the carried stress and
        # the CURRENT velocity gradient, so it is linear in the unknown and
        # first order in time.
        self._objective_rate = objective_rate
        if stress_history not in ("stress", "log_conformation"):
            raise ValueError(f"stress_history must be 'stress' or 'log_conformation', got {stress_history!r}")
        if convected_step is None:
            convected_step = "deformation" if stress_history == "log_conformation" else "linear"
        if convected_step not in ("linear", "deformation"):
            raise ValueError(f"convected_step must be 'linear' or 'deformation', got {convected_step!r}")
        # left to the solver when not given: 1, the explicit source, unless the
        # solver selects otherwise (a thin sheet takes "cayley")
        self._objective_order_given = objective_order is not None
        if objective_order is None:
            objective_order = 1
        if objective_order != "cayley" and not (isinstance(objective_order, int) and objective_order >= 1):
            raise ValueError("objective_order must be a positive integer (the order in dt of the "
                             f"step that carries the stress) or 'cayley', got {objective_order!r}")
        if objective_order == "cayley" and objective_rate != "jaumann":
            raise ValueError("objective_order='cayley' is the orthogonal rotation by the spin: it "
                             "needs objective_rate='jaumann'")
        if convected_step == "deformation" and objective_order != 1:
            raise ValueError("convected_step='deformation' takes its own positive-definite step; "
                             "objective_order applies to convected_step='linear'")
        if stress_history == "log_conformation" and convected_step != "deformation":
            raise ValueError("the log-conformation history needs convected_step='deformation': the "
                             "linear step can hand it an indefinite conformation, which has no logarithm")
        if convected_step == "deformation":
            if objective_rate != "upper_convected":
                raise ValueError("convected_step='deformation' and the log-conformation history describe a "
                                 "conformation tensor: they need objective_rate='upper_convected'")
            if stress_history == "log_conformation" and unknowns.u.mesh.dim != 2:
                raise NotImplementedError("the log-conformation history uses the closed-form 2x2 matrix "
                                          "logarithm and exponential; 3-D is not implemented")
        self._stress_history = stress_history
        self._convected_step = convected_step
        self._objective_order = objective_order

        # Store material_name before creating expressions (needed by create_unique_symbol)
        self._material_name = material_name

        # This may not be defined at initialisation time, set to None until used
        self._stress_star = expression(
            r"{\tau^{*}}",
            None,
            r"Lagrangian Stress at $t - \delta_t$",
        )

        # This may not be defined at initialisation time, set to None until used
        self._stress_2star = expression(
            r"{\tau^{**}}",
            None,
            r"Lagrangian Stress at $t - 2\delta_t$",
        )

        # This may not be well-defined at initialisation time, set to None until used
        self._E_eff = expression(
            r"{\dot{\varepsilon}_{\textrm{eff}}}",
            None,
            "Equivalent value of strain rate (accounting for stress history)",
        )

        # This may not be well-defined at initialisation time, set to None until used
        self._E_eff_inv_II = expression(
            r"{\dot{\varepsilon}_{II,\textrm{eff}}}",
            None,
            "Equivalent value of strain rate 2nd invariant (accounting for stress history)",
        )

        self._check_order_supported(order)
        self._order = order
        self._yield_mode = "softmin"  # "min", "harmonic", "smooth", or "softmin"
        self._yield_anchor = "onset"  # exact viscous branch and plastic limit
        self._yield_softness = 0.1  # δ parameter for "softmin" mode
        self._yield_smoother = "sqrt"     # smooth-min family: "sqrt" | "powermean"
        self._yield_softness_expr = None  # constants[] δ atom (created lazily)
        self._yield_offset_expr = None    # onset-offset atom (created lazily)
        self._yield_sharpness_expr = None  # power-mean sharpness atom (created lazily)

        # Timestep — set by the solver before each solve(). Not a user parameter.
        # Initialised to oo (viscous limit). The solver overwrites this with the
        # actual timestep on every call to solve(timestep=dt).
        self._dt = expression(r"{\Delta t}", sympy.oo, "Timestep (set by solver)")

        # BDF coefficients as UWexpressions — route through PetscDS constants[].
        # Updated each step by _update_bdf_coefficients() before solve.
        # Initialised to BDF-1 values: [1, -1, 0, 0].
        self._bdf_c0 = expression(r"{c_0^{\mathrm{BDF}}}", sympy.Integer(1), "BDF leading coefficient")
        self._bdf_c1 = expression(r"{c_1^{\mathrm{BDF}}}", sympy.Integer(-1), "BDF history coefficient 1")
        self._bdf_c2 = expression(r"{c_2^{\mathrm{BDF}}}", sympy.Integer(0), "BDF history coefficient 2")
        self._bdf_c3 = expression(r"{c_3^{\mathrm{BDF}}}", sympy.Integer(0), "BDF history coefficient 3")

        # Persistent container for the yield-limited VEP effective viscosity
        # (the ViscoPlasticFlowModel._plastic_eff_viscosity pattern): the
        # combined coefficient is stored INSIDE this atom so the c-tensor
        # bakes a wrapped atom and the frozen (Picard, consistent_jacobian=False) tangent stays frozen;
        # only _jacobian_unwrap (Newton) sees the strain-rate dependence of
        # the yield law. Same freezing contract as the TI classes (#457/#493).
        self._vep_eff_viscosity = expression(
            R"{\eta_{\textrm{eff}}}",
            1,
            "Yield-limited visco-elastic effective viscosity",
        )

        self._reset()

        super().__init__(unknowns, material_name=material_name)

        self._allocate_exp_coefficients()

        return

    class _Parameters(_ParameterBase, _ViscousParameterAlias, _PlasticRegularisationSlot):
        """Any material properties that are defined by a constitutive relationship are
        collected in the parameters which can then be defined/accessed by name in
        individual instances of the class.

        Uses Parameter descriptor pattern for automatic lazy evaluation preservation
        with unit-aware quantities.
        """

        # Import Parameter descriptor (must use absolute import inside nested class)
        import underworld3.utilities._api_tools as api_tools

        # Basic parameters with Parameter descriptors
        shear_viscosity_0 = api_tools.Parameter(
            R"{\eta}",
            lambda inner_self: 1,
            "Shear viscosity",
            units="Pa*s",
        )

        shear_modulus = api_tools.Parameter(
            R"{\mu}",
            lambda inner_self: sympy.oo,
            "Shear modulus",
            units="Pa",
        )
        solvent_viscosity = api_tools.Parameter(
            R"{\eta_s}",
            lambda inner_self: 0,
            "Solvent viscosity in parallel with the Maxwell element (Oldroyd-B when non-zero)",
            units="Pa*s",
        )

        @property
        def dt_elastic(inner_self):
            """Timestep for VE formulas. Set by the solver, not a user parameter.

            Returns the UWexpression that the solver updates before each solve.
            This flows through PetscDS constants[] so the JIT-compiled pointwise
            functions always see the current timestep.
            """
            return inner_self._owning_model._dt

        @dt_elastic.setter
        def dt_elastic(inner_self, value):
            """Allow the solver to set dt via Parameters.dt_elastic = timestep."""
            if hasattr(value, 'sym'):
                inner_self._owning_model._dt.sym = value.sym
            else:
                inner_self._owning_model._dt.sym = value

        shear_viscosity_min = api_tools.Parameter(
            R"{\eta_{\textrm{min}}}",
            lambda inner_self: -sympy.oo,
            "Shear viscosity, minimum cutoff",
            units="Pa*s",
        )

        yield_stress = api_tools.Parameter(
            R"{\tau_{y}}",
            lambda inner_self: sympy.oo,
            "Yield stress (DP)",
            units="Pa",
        )

        yield_stress_min = api_tools.Parameter(
            R"{\tau_{y, \mathrm{min}}}",
            lambda inner_self: 0,
            "Residual strength: the floor of the yield stress (stated, > 0, when the yield stress reads a field)",
            units="Pa",
        )

        strainrate_inv_II_min = api_tools.Parameter(
            R"{\dot\varepsilon_{II,\mathrm{min}}}",
            lambda inner_self: 0,
            "Strain rate invariant minimum value",
            units="1/s",
        )
        plastic_rate_strengthening = _plastic_rate_strengthening_parameter()

        def __init__(
            inner_self,
            _owning_model,
        ):
            inner_self._owning_model = _owning_model

            # Internal symbols for stress history (not parameters, internal state)
            strainrate_inv_II = sympy.symbols(
                r"\left|\dot\epsilon\right|\rightarrow\textrm{not\ defined}"
            )
            stress_star = sympy.symbols(r"\sigma^*\rightarrow\textrm{not\ defined}")
            inner_self._stress_star = stress_star
            inner_self._not_yielded = sympy.sympify(1)

            ## The following expressions are containers for derived/computed values.
            ## They have @property calls to retrieve / calculate them.
            ## We keep them as expression containers for lazy evaluation.

            inner_self._ve_effective_viscosity = expression(
                R"{\eta_{\mathrm{eff}}}",
                None,
                "Effective viscosity (elastic)",
            )

            inner_self._t_relax = expression(
                R"{t_{\mathrm{relax}}}",
                None,
                "Maxwell relaxation time",
            )

        ## Derived parameters of the constitutive model (these have no setters)
        ## Note, do not return new expressions, keep the old objects as containers
        ## the correct values are used in existing expressions. These really are
        ## parameters - they are solely combinations of other parameters.

        @property
        def ve_effective_viscosity(inner_self):
            r"""Visco-elastic effective viscosity: :math:`\eta_{\mathrm{eff}} = \frac{\eta G \Delta t}{\eta + G \Delta t}`."""
            # An infinite modulus or an infinite step (the default before the
            # solver sets one) is the viscous limit; written out, either is
            # inf/inf or 0*inf.
            if inner_self.shear_modulus == sympy.oo or inner_self.dt_elastic.sym is sympy.oo:
                return inner_self.shear_viscosity_0

            # BDF-k effective viscosity: eta_eff = eta*mu*dt / (c0*eta + mu*dt)
            # c0 is a UWexpression routed through PetscDS constants[],
            # updated each step by _update_bdf_coefficients().
            eta = inner_self.shear_viscosity_0
            mu = inner_self.shear_modulus
            dt_e = inner_self.dt_elastic
            c0 = inner_self._owning_model._bdf_c0

            el_eff_visc = eta * mu * dt_e / (c0 * eta + mu * dt_e)

            inner_self._ve_effective_viscosity.sym = el_eff_visc

            return inner_self._ve_effective_viscosity

        @property
        def t_relax(inner_self):
            r"""Maxwell relaxation time: :math:`t_{\mathrm{relax}} = \eta / G`."""
            # shear modulus defaults to infinity so t_relax goes to zero
            # in the viscous limit

            inner_self._t_relax.sym = inner_self.shear_viscosity_0 / inner_self.shear_modulus
            return inner_self._t_relax

    ## End of parameters definition

    @property
    def order(self):
        """Time integration order (1 or 2)."""
        return self._order

    @order.setter
    def order(self, value):
        """Set the time integration order.

        If the model is already attached to a solver with a DFDt, this will
        warn if the DFDt was created with a lower order (since it can't be
        changed after creation — the DFDt allocates history buffers at init).
        """
        self._check_order_supported(value)
        self._order = value
        self._reset()

        # Propagate to connected solver if present
        solver = getattr(self.Parameters, '_solver', None)
        if solver is not None:
            ddt = getattr(solver.Unknowns, 'DFDt', None)
            if ddt is not None and ddt.order < value:
                import warnings
                warnings.warn(
                    f"Setting order={value} but the solver's DFDt was already "
                    f"created with order={ddt.order}. The DFDt order cannot be "
                    f"changed after creation. To use order={value}, create the "
                    f"model with the desired order before assigning to the solver:\n"
                    f"  cm = ViscoElasticPlasticFlowModel(stokes.Unknowns, order={value})\n"
                    f"  stokes.constitutive_model = cm",
                    UserWarning,
                    stacklevel=2,
                )
            elif ddt is not None:
                solver._order = value
        return

    @property
    def effective_order(self):
        """Effective order accounting for DDt history startup.

        During the first few timesteps, the DDt may not have enough history
        to support the requested order. This property returns the lower of
        the requested order and the DDt's effective order (which ramps from
        1 to self.order as history accumulates).
        """
        if self.Unknowns is not None and self.Unknowns.DFDt is not None:
            return min(self._order, self.Unknowns.DFDt.effective_order)
        return self._order

    # Maximum timestep ratio (dt_new / dt_old) for which BDF-2+ is safe.
    # Beyond this, fall back to BDF-1 to avoid negative-stress extrapolation
    # when stress history is non-smooth (e.g. yield events).
    _max_dt_ratio_for_higher_order = 2.0

    def _update_bdf_coefficients(self):
        """Update BDF coefficient UWexpressions from current dt_elastic and DDt history.

        Call this before each solve so that the constants[] array carries the
        correct coefficients to the compiled pointwise functions. The coefficient
        UWexpressions (_bdf_c0..c3) are referenced symbolically in ve_effective_viscosity,
        E_eff, and stress() — their numeric values flow through PetscDSSetConstants.

        When the timestep ratio exceeds ``_max_dt_ratio_for_higher_order``,
        BDF-2+ coefficients can cause negative stress extrapolation if the
        stress history is non-smooth (e.g. after a yield event). In this case
        we fall back to BDF-1 coefficients for safety.
        """
        order = self.effective_order

        if self.Unknowns is not None and self.Unknowns.DFDt is not None:
            dt_current = self.Parameters.dt_elastic
            if hasattr(dt_current, 'sym'):
                dt_current = dt_current.sym

            # Guard: fall back to BDF-1 when timestep increases too rapidly
            dt_history = self.Unknowns.DFDt._dt_history
            if order >= 2 and len(dt_history) > 0 and dt_history[0] is not None:
                try:
                    # both as non-dimensional model time: the history keeps its
                    # steps reduced, while dt_elastic may be a quantity
                    ratio = _as_float(dt_current) / _as_float(dt_history[0])
                    if ratio > self._max_dt_ratio_for_higher_order:
                        order = 1
                except (TypeError, ZeroDivisionError):
                    pass  # symbolic dt — can't evaluate, keep requested order

            coeffs = _bdf_coefficients(order, dt_current, dt_history)
        else:
            coeffs = _bdf_coefficients(order, None, [])

        # Pad to length 4
        while len(coeffs) < 4:
            coeffs.append(sympy.Integer(0))

        self._bdf_c0.sym = coeffs[0]
        self._bdf_c1.sym = coeffs[1]
        self._bdf_c2.sym = coeffs[2]
        self._bdf_c3.sym = coeffs[3]

    def _update_history_coefficients(self):
        """Pre-solve hook: refresh integrator coefficients.

        Dispatches on ``(self._integrator, self._order)``:
        - ``"bdf"`` (order 1 or 2): updates BDF c-coefficients via
          :py:meth:`_update_bdf_coefficients`.
        - ``"etd"`` order=2 (Phase B ETD-2): updates the model's own α, φ
          from ``τ_VE = η/μ``; forcing-history slot active.
        - ``"etd"`` order=1 (ETD-1): updates α, φ as for ETD-2 then
          forces ``φ = α`` so the ``(φ-α)·ε̇*`` term zeros out — fully
          L-stable single-step, no forcing-history slot needed.
        """
        if self._integrator == "etd":
            params = self.Parameters
            # ETD-1 reduction (order 1): φ = α makes the (φ-α)·ε̇* term zero
            # AND turns (1-φ)·ε̇ into (1-α)·ε̇.
            self._update_exp_coefficients(
                _etd_maxwell_time(params.shear_viscosity_0, params.shear_modulus),
                first_order=(self._order == 1))
        else:
            self._update_bdf_coefficients()

    def _update_history_post_solve(self):
        """Post-solve hook.

        - BDF / ETD-1: no-op (no forcing-history slot).
        - ETD-2: refresh ``forcing_star`` from the just-solved ε̇ for
          the next step's history term.
        """
        if self._integrator == "etd" and self._order == 2 and self.Unknowns.DFDt is not None:
            if self.Unknowns.DFDt.forcing_star is not None:
                self.Unknowns.DFDt.update_forcing_history(forcing_fn=self.Unknowns.E)

    @property
    def stress_history_ddt_kwargs(self):
        """SemiLagrangian DDt kwargs based on integrator selection.

        ETD-2 (order=2) needs the forcing-history slot; BDF and ETD-1
        (order=1) do not.
        """
        if self._integrator == "etd" and self._order == 2:
            return {"with_forcing_history": True}
        return {}

    def _check_order_supported(self, order):
        """The positive-definite step (and so the log-conformation history) is
        first order: the second-order schemes combine history levels with
        negative weights, which does not preserve positivity."""
        if order != 1 and self._convected_step == "deformation":
            raise NotImplementedError("convected_step='deformation' and the log-conformation history "
                                      "are first order only")
        if order != 1 and self._objective_rate != "none" and self._objective_order != 1:
            raise NotImplementedError(f"objective_order={self._objective_order!r} carries the newest "
                                      "history level only: it needs a first-order history (use "
                                      "objective_order=1 with order 2)")

    def _carried_stress_sym(self, level=0):
        r"""The carried stress :math:`\sigma^*` of history level ``level``: the
        stored level, or :math:`G(e^{\psi^*} - I)` for the log-conformation
        history (the modulus as its expression, so a read of it carries units)."""
        stored = self.Unknowns.DFDt.psi_star[level].sym
        if self._stress_history == "stress":
            return stored
        return (_expm_sym2(sympy.Matrix(stored)) - sympy.eye(2)) * self.Parameters.shear_modulus

    def encode_history(self, stress):
        r"""What the history stores for a stress: the stress, or
        :math:`\log(\sigma/G + I)` for the log-conformation history."""
        if self._stress_history == "stress":
            return stress
        return _logm_sym2(sympy.Matrix(stress) / self.Parameters.shear_modulus + sympy.eye(2))

    # The following should have no setters
    @property
    def stress_star(self):
        r"""Previous timestep stress :math:`\boldsymbol{\sigma}^*` from history."""
        if self.Unknowns.DFDt is not None:
            self._stress_star.sym = self._carried_stress_sym(0)

        return self._stress_star

    @property
    def stress_2star(self):
        r"""Second-order stress history :math:`\boldsymbol{\sigma}^{**}` (for 2nd order integration)."""
        # Check if we have enough information in DFDt to update _stress_star,
        # otherwise it will be defined as zero

        if self.Unknowns.DFDt is not None:
            if self.Unknowns.DFDt.order >= 2:
                self._stress_2star.sym = self._carried_stress_sym(1)
            else:
                self._stress_2star.sym = sympy.sympify(0)

        return self._stress_2star

    @property
    def E_eff(self):
        r"""Effective strain rate including elastic-history coupling.

        With an objective rate the newest level also contributes the explicit
        source :math:`S(\sigma^*)/(2\mu)` (see :meth:`_objective_term`).

        For BDF integration:

        .. math::
            \dot{\varepsilon}_\mathrm{eff} = \dot{\varepsilon}
                - \sum_i c_i \frac{\sigma^{*(i)}}{2 \mu \Delta t}

        For ETD-2 (exponential) integration:

        .. math::
            \dot{\varepsilon}_\mathrm{eff} = (1-\varphi)\,\dot{\varepsilon}
                + \frac{\alpha}{2\eta}\,\sigma^*
                + (\varphi-\alpha)\,\dot{\varepsilon}^*

        Both forms reduce to bare ``ε̇`` when no elastic history is
        active. The yield criterion ``η_pl = τ_y/(2|E_eff|_II)`` is the
        same expression structure for both — it adapts naturally to the
        integrator's ``E_eff``.
        """
        E = self.Unknowns.E

        if self.Unknowns.DFDt is None or not self.is_elastic:
            self._E_eff.sym = E
            return self._E_eff

        DDt = self.Unknowns.DFDt

        if self._integrator == "etd":
            # ETD-2 effective strain rate carrying α·σ*/(2η) and (φ-α)·ε̇*.
            # ETD-1 (order=1): φ = α (set in _update_history_coefficients),
            # so the (φ-α)·ε̇* term zeros out and (1-φ)·ε̇ → (1-α)·ε̇ — same
            # expression tree, no separate code path needed.
            # 1-φ and φ-α are coefficients of their own: as differences of α
            # and φ they cancel as dt/τ -> 0, losing the elastic increment
            alpha = self._exp_alpha
            one_minus_phi = self._exp_one_minus_phi
            phi_minus_alpha = self._exp_phi_minus_alpha
            sigma_star = self._carried_stress_sym(0)
            if DDt.forcing_star is not None:
                edot_star = DDt.forcing_star.sym
            else:
                edot_star = sympy.zeros(*E.shape)
            eta_raw = self.Parameters.shear_viscosity_0
            if self._objective_rate != "none" and self._objective_order != 1:
                # the stress carried through the step at the chosen order
                # replaces sigma* + dt S(sigma*)
                E_eff = (
                    one_minus_phi * E
                    + (alpha / (2 * eta_raw)) * self._carried_through_step(sigma_star)
                    + phi_minus_alpha * edot_star
                )
            else:
                E_eff = (
                    one_minus_phi * E
                    + (alpha / (2 * eta_raw)) * sigma_star
                    + phi_minus_alpha * edot_star
                    # objective rate: the flux gains alpha * dt * S(sigma*)
                    + alpha * self.Parameters.dt_elastic * self._objective_term(sigma_star) / (2 * eta_raw)
                )
            if self._convected_step == "deformation":
                # The relaxation target is stretched during the step too. The
                # exponential step carries that as (1-a) I + b (L + L^T) with
                # b = lam (1 - (1+x) e^-x), x = dt/lam, exact to first order in L;
                # adding (b^2/(1-a)) L L^T makes it the product
                # (sqrt(1-a) I + b L/sqrt(1-a))(...)^T, positive semi-definite,
                # without touching the first-order part. Written in x, not in the
                # integrator's coefficients (ETD-1 sets phi = alpha), and with
                # 1 - (1+x) e^-x = x (phi - alpha) and 1 - a = -expm1(-x) formed
                # without cancellation, which as x -> 0 left b noise and 1 - a zero.
                from sympy.codegen.cfunctions import expm1
                L = sympy.Matrix(self.Unknowns.u.sym).jacobian(self.Unknowns.u.mesh.X)
                lam = eta_raw / self.Parameters.shear_modulus
                x = self.Parameters.dt_elastic / lam
                b = lam * x * _etd_phi_minus_alpha(x)
                E_eff = E_eff + (b ** 2 / -expm1(-x)) * L * L.T / (2 * lam)
            self._E_eff.sym = E_eff
            return self._E_eff

        # BDF default
        mu_dt = self.Parameters.dt_elastic * self.Parameters.shear_modulus
        bdf_cs = [self._bdf_c1, self._bdf_c2, self._bdf_c3]
        if self._objective_rate != "none" and self._objective_order != 1:
            # first-order history (checked): the newest level carried through
            # the step at the chosen order replaces sigma* + dt S(sigma*)
            E += -bdf_cs[0] * self._carried_through_step(self._carried_stress_sym(0)) / (2 * mu_dt)
            self._E_eff.sym = E
            return self._E_eff
        for i in range(DDt.order):
            E += -bdf_cs[i] * self._carried_stress_sym(i) / (2 * mu_dt)
        # objective rate on the newest level, explicit and first order: the
        # constitutive law is sigma + (eta/mu)(Dsigma/Dt - S) = 2 eta E, so the
        # flux gains (eta/mu) S(sigma*) and E_eff gains S/(2 mu) with weight
        # ONE whatever the BDF order (the BDF weights belong to the time
        # derivative, not to the source; -c1 = 2 at order 2 would double it).
        E += self._objective_term(self._carried_stress_sym(0)) / (2 * self.Parameters.shear_modulus)
        self._E_eff.sym = E
        return self._E_eff

    def _carried_through_step(self, sigma):
        r"""The stress carried through one step at ``objective_order``:
        :math:`\sum_{i+j\le q} \Delta t^{i+j} K^i\sigma(K^T)^j/(i!\,j!)`, the
        expansion of :math:`e^{\Delta tK}\sigma\,e^{\Delta tK^T}` to total order
        :math:`q` (:math:`K = W` Jaumann, :math:`L` upper-convected), or for
        ``"cayley"`` :math:`R\sigma R^T` with
        :math:`R = (I - A)^{-1}(I + A) = I + 2(A + A^2)/(1 + \theta^2)`,
        :math:`A = \Delta t\,W/2`, :math:`\theta^2 = -\mathrm{tr}(A^2)/2`
        (closed form for a skew :math:`A`, in 2-D and 3-D)."""
        dim = self.Unknowns.u.mesh.cdim
        dt = self.Parameters.dt_elastic
        sigma = sympy.Matrix(sigma)
        if self._objective_rate == "jaumann":
            K = sympy.Matrix(self.Unknowns.W)
        else:
            K = sympy.Matrix(self.Unknowns.u.sym).jacobian(self.Unknowns.u.mesh.X)
        # the first-order step, kept as the Newton tangent's stand-in for the
        # frozen carried stress (see _tangent_surrogates)
        self._carried_step_linear = sigma + dt * (K * sigma + sigma * K.T)
        if self._objective_order == "cayley":
            A = dt * K / 2
            A2 = A * A
            theta2 = -A2.trace() / 2
            R = sympy.eye(dim) + 2 * (A + A2) / (1 + theta2)
            carried = R * sigma * R.T
        else:
            q = self._objective_order
            powers = [sympy.eye(dim)]
            for _ in range(q):
                powers.append(powers[-1] * dt * K)
            carried = sympy.zeros(dim, dim)
            for i in range(q + 1):
                for j in range(q + 1 - i):
                    carried += powers[i] * sigma * powers[j].T / (sympy.factorial(i) * sympy.factorial(j))
        return self._frozen_carried_stress(carried)

    @property
    def _tangent_surrogates(self):
        r"""Frozen atoms of this model's flux and the differentiable stand-in
        the Newton tangent uses for each, ``{atom: expression}``; empty when
        nothing is frozen.

        The carried stress after an objective step above first order is frozen
        (see :meth:`_frozen_carried_stress`): differentiating the Cayley rotation
        or a long series directly is prohibitively expensive. Its first-order
        form :math:`\sigma^* + \Delta t\,(K\sigma^* + \sigma^*K^T)` carries the
        same leading dependence on the velocity gradient and is cheap to
        differentiate, so the Newton tangent (``consistent_jacobian``) uses it in
        place of each frozen entry. The residual keeps the exact step; the solver
        applies the substitution to its own flux, so a solver's closure (the
        thin sheet's plane-stress trace term) stays in the tangent."""
        atoms = getattr(self, "_carried_step_atoms", None)
        linear = getattr(self, "_carried_step_linear", None)
        if atoms is None or linear is None or self._objective_order == 1:
            return {}
        dim = atoms.shape[0]
        return {atoms[i, j]: (linear[i, j] + linear[j, i]) / 2
                for i in range(dim) for j in range(i, dim)}

    def _frozen_carried_stress(self, carried):
        r"""The carried stress as one wrapped atom per independent entry.

        The same freezing contract as the effective viscosity: the residual
        compiles the exact entries, while the default (Picard) tangent sees each
        atom as a constant, and only the Newton tangent (``consistent_jacobian``)
        differentiates through it. Differentiating the Cayley rotation or a
        high-order series directly — a rational function of all the velocity
        gradients, in every entry — took tens of minutes per setup on a sphere
        (measured 2026-10-11); its velocity dependence is O(dt), which the frozen
        tangent omits at no cost to the converged answer."""
        dim = carried.shape[0]
        atoms = getattr(self, "_carried_step_atoms", None)
        if atoms is None or atoms.shape != (dim, dim):
            atoms = sympy.zeros(dim, dim)
            for i in range(dim):
                for j in range(i, dim):
                    atoms[i, j] = expression(
                        rf"{{\sigma^{{\circ}}_{{{i}{j}}}}}", 0,
                        "carried stress after the objective step (frozen in the Picard tangent)")
                    atoms[j, i] = atoms[i, j]
            self._carried_step_atoms = atoms
        for i in range(dim):
            for j in range(i, dim):
                atoms[i, j].sym = (carried[i, j] + carried[j, i]) / 2
        return atoms

    def _objective_term(self, sigma):
        r"""The stretching / rotation source of the chosen objective rate,
        :math:`S(\sigma)`, on the carried stress with the current velocity
        gradient :math:`L_{ij} = \partial u_i / \partial x_j`: zero for
        ``"none"``, :math:`L\sigma + \sigma L^T` for ``"upper_convected"``,
        :math:`W\sigma - \sigma W` with the solver's spin :math:`W`
        (:math:`(L - L^T)/2` on a volume mesh) for ``"jaumann"``. Symmetric
        whenever ``sigma`` is."""
        # the carried stress has one component per embedding dimension
        dim = self.Unknowns.u.mesh.cdim
        if self._objective_rate == "none":
            return sympy.zeros(dim, dim)
        sigma = sympy.Matrix(sigma)
        L = sympy.Matrix(self.Unknowns.u.sym).jacobian(self.Unknowns.u.mesh.X)
        if self._objective_rate == "upper_convected":
            if self._convected_step == "deformation":
                # F c* F^T - c* = dt (L c* + c* L^T) + dt^2 L c* L^T with
                # c = sigma/G + I: the second-order term, in stress, is
                # dt (L sigma L^T + G L L^T).
                dt = self.Parameters.dt_elastic
                G = self.Parameters.shear_modulus
                return L * sigma + sigma * L.T + dt * (L * sigma * L.T + G * L * L.T)
            return L * sigma + sigma * L.T
        # The spin is the solver's: on a volume mesh it is (L - L^T)/2 of the
        # gradient above, identically; a sheet on a curved surface supplies the
        # spin of a material element including the turning of its normal, which
        # the surface gradient alone does not carry.
        W = sympy.Matrix(self.Unknowns.W)
        return W * sigma - sigma * W

    # ----- Health of the carried stress (#768) -----

    def _carried_stress(self):
        """The carried polymer stress as tensors at its own points, non-dimensional.
        Only the trace-back histories carry one tensor per point; a particle
        history does not, and is refused rather than misread."""
        DDt = self.Unknowns.DFDt
        if DDt is None:
            raise RuntimeError("the model has no stress history yet: assign it to a solver and solve once")
        if not hasattr(DDt, "carried_tensors"):
            raise NotImplementedError(f"{type(DDt).__name__} does not expose the carried stress as "
                                      "one tensor per point; the conformation check reads a "
                                      "per-point tensor history (the trace-back flavours)")
        tau, points = DDt.carried_tensors()
        if self._stress_history == "log_conformation":
            from underworld3.systems.ddt import _to_nondim_ndarray
            G = np.asarray(_to_nondim_ndarray(
                uw.function.evaluate(self.Parameters.shear_modulus.sym, points))).reshape(-1)
            w, v = np.linalg.eigh(tau)
            c = v @ (np.exp(w)[:, :, None] * np.transpose(v, (0, 2, 1)))
            tau = G[:, None, None] * (c - np.eye(tau.shape[-1])[None])
        return tau, points

    def max_elastic_timestep(self, safety: float = 0.3) -> float:
        r"""The largest step the explicit stretching term tolerates:
        ``safety`` divided by the largest strain rate anywhere.

        The objective-rate source :math:`L\sigma^* + \sigma^* L^T` is taken on
        the carried stress with the current gradient, so over one step it
        stretches the conformation by about :math:`(1 + \Delta t\,\dot\gamma)^2`
        before relaxation acts. With :math:`\Delta t\,\dot\gamma` of order one
        that update loses the positive-definiteness of the conformation in the
        first step (measured on the confined cylinder at Courant one on the
        far-field mesh, where the wall shear rate is ten times the far-field
        one), and no operator split recovers it. A run should take
        ``dt = min(courant_dt, model.max_elastic_timestep())``; 0.3 keeps the
        conformation positive on the cylinder to Wi 0.6. Like ``estimate_dt``,
        the value is a physical time when reference scales are active and a
        plain number otherwise, so the two can be compared directly.

        The strain-rate measure is :math:`\dot\gamma = \sqrt{2\,\mathbf{D}:\mathbf{D}}`,
        the shear rate in simple shear, read from the continuous projection of
        the strain rate (what ``evaluate`` returns for a gradient) at the points
        of the carried stress. That projection sits a little below the per-cell
        gradient at a wall, which the safety factor covers. Reduced over
        ranks. ``inf`` when there is no objective rate (nothing stretches),
        with ``convected_step="deformation"`` (the step is positive-definite
        for any timestep, so this limit does not apply) or with no flow; a
        velocity that is not finite raises rather than returning a silent ``nan``.
        """
        if (self._objective_rate == "none" or self._convected_step == "deformation"
                or self._objective_order == "cayley"):
            return float("inf")
        E = sympy.Matrix(self.Unknowns.E)
        rate = sympy.sqrt(2 * (E.T * E).trace())
        _, points = self._carried_stress()
        # evaluate is collective: every rank calls it, with its own (possibly empty) points
        from underworld3.systems.ddt import _to_nondim_ndarray
        values = np.asarray(_to_nondim_ndarray(uw.function.evaluate(rate, points))).reshape(-1)
        local = float(np.abs(values).max()) if values.size else 0.0
        finite = bool(np.all(np.isfinite(values))) if values.size else True
        peak = float(uw.mpi.comm.allreduce(local, op=uw.MPI.MAX))
        finite = bool(uw.mpi.comm.allreduce(finite, op=uw.MPI.LAND))
        if not finite:
            raise RuntimeError("max_elastic_timestep: the strain rate is not finite")
        if peak == 0.0:
            return float("inf")
        dt = float(safety) / peak
        try:
            return uw.dimensionalise(dt, {"[time]": 1})
        except Exception:
            return dt

    def conformation_min_eigenvalue(self):
        r"""Smallest eigenvalue of the conformation :math:`c = \sigma^*/G + I` on
        the carried polymer stress, with where it is and how much of the field
        is below zero.

        An Oldroyd-B or Maxwell stress is :math:`G(c - I)` with :math:`c`
        positive-definite, so the most compressive eigenvalue of the polymer
        stress is bounded by :math:`-G`. The symmetric part of the momentum
        tangent stays positive exactly as long as that holds. A negative value
        here is a discretisation defect (the step against the local strain rate,
        or a wall-layer excess of the nodal history), and it separates a solve
        that has lost its preconditioner from one that has lost its problem:
        the first is a solver setting, the second is not.

        Returns a dict: ``min`` and ``max`` (reduced over ranks),
        ``fraction_negative``, and ``where``, the coordinates of the minimum on
        any rank whose local minimum is the global one (``None`` on the others).
        Non-dimensional throughout. Needs a per-point stress history.
        """
        tau, points = self._carried_stress()
        dim = tau.shape[-1]
        from underworld3.systems.ddt import _to_nondim_ndarray
        G = np.asarray(_to_nondim_ndarray(
            uw.function.evaluate(self.Parameters.shear_modulus.sym, points))).reshape(-1)
        c = tau / G[:, None, None] + np.eye(dim)[None, :, :]
        ev = np.linalg.eigvalsh(c)                       # ascending per point
        lo = ev[:, 0]
        n_local = lo.size
        local_min = float(lo.min()) if n_local else float("inf")
        local_max = float(ev[:, -1].max()) if n_local else float("-inf")
        n_neg = int((lo < 0.0).sum())
        comm = uw.mpi.comm
        gmin = float(comm.allreduce(local_min, op=uw.MPI.MIN))
        gmax = float(comm.allreduce(local_max, op=uw.MPI.MAX))
        n_all = int(comm.allreduce(n_local, op=uw.MPI.SUM))
        n_neg_all = int(comm.allreduce(n_neg, op=uw.MPI.SUM))
        where = tuple(float(x) for x in points[int(lo.argmin())]) if (n_local and local_min == gmin) else None
        health = {"min": gmin, "max": gmax, "fraction_negative": (n_neg_all / n_all) if n_all else 0.0, "where": where}
        if self._stress_history == "log_conformation":
            # A decoded conformation is positive by construction, so the check
            # that matters is where the logarithm's floor acted on the record.
            psi, _ = self.Unknowns.DFDt.carried_tensors()
            n_floor = int((np.linalg.eigvalsh(psi)[:, 0] <= np.log(_CONFORMATION_FLOOR) + 1.0e-6).sum()) \
                if psi.shape[0] else 0
            n_floor_all = int(comm.allreduce(n_floor, op=uw.MPI.SUM))
            health["fraction_floored"] = (n_floor_all / n_all) if n_all else 0.0
        return health

    @property
    def E_eff_inv_II(self):
        r"""Second invariant of effective strain rate: :math:`\dot{\varepsilon}_{II} = \sqrt{\frac{1}{2}\dot{\varepsilon}_{ij}\dot{\varepsilon}_{ij}}`."""
        E_eff = self.E_eff.sym
        self._E_eff_inv_II.sym = self._second_invariant(E_eff)

        return self._E_eff_inv_II

    @property
    def K(self):
        """Effective stiffness parameter (viscosity for visco-elastic-plastic flow)."""
        return self.viscosity

    @property
    def _unclipped_ve_viscosity(self):
        """Unclipped viscoelastic viscosity (no yield wrap), depends on integrator.

        - BDF: ``ve_effective_viscosity = η·μΔt/(c₀·η + μΔt)`` —
          baked-in time-integration factor for backward differentiation.
        - ETD-2: ``η`` (raw) — the time-integration factor ``(1-φ)`` is
          carried symbolically in :py:attr:`E_eff`, not folded into
          this viscosity.
        """
        if self._integrator == "etd":
            return self.Parameters.shear_viscosity_0
        return self.Parameters.ve_effective_viscosity

    @property
    def viscosity(self):
        r"""Effective viscosity combining visco-elastic and plastic limits.

        The yield mode controls how η_ve and η_pl are combined:

        - ``"smooth"`` (default): corrected harmonic ``η_ve·(1+f)/(1+f+f²)``
          where ``f = η_ve/η_pl``. Converges to η_pl at deep yielding,
          no Min/Max discontinuities.
        - ``"harmonic"``: ``1/(1/η_ve + 1/η_pl)``. Smooth but undershoots τ_y
          when η_ve is small relative to η_pl.
        - ``"min"``: sharp ``Min(η_ve, η_pl)``. Exact yield stress but can
          cause SNES divergence with higher-order BDF time integration.

        The unclipped η_ve depends on ``self._integrator`` —
        :py:attr:`_unclipped_ve_viscosity` returns the correct base for
        BDF or ETD-2 (raw η for ETD-2 since the time factor lives in
        ``E_eff``; ``ve_effective_viscosity`` for BDF).
        """

        inner_self = self.Parameters

        if inner_self.yield_stress.sym == sympy.oo:
            return self._unclipped_ve_viscosity

        effective_viscosity = self._unclipped_ve_viscosity

        if self.is_viscoplastic:
            vp_effective_viscosity = self._plastic_effective_viscosity
            # Combine η_ve with the plastic viscosity per yield_mode (harmonic / exact
            # Min / δ-soft-min). The soft-min softness δ now lives in a constants[] atom
            # (see _combine_yield / _get_yield_softness) — value-identical to the former
            # inline float law at the same δ, but runtime-rampable with no recompile.
            effective_viscosity = self._combine_yield(
                effective_viscosity, vp_effective_viscosity
            )

        # Apply viscosity floor — but skip for smooth-blend yield modes
        # where the outer Max creates a nested Min/Max that breaks the
        # BDF-2 Jacobian. Those modes are already smooth and bounded.

        if inner_self.shear_viscosity_min.sym != -sympy.oo:
            rounding = self.viscosity_min_rounding
            if rounding is not None:
                # An explicit rounding scale makes the cutoff differentiable, which is
                # what the skip below existed to avoid needing: there is no outer Max to
                # nest, so the floor can be honoured in the smooth yield modes too.
                effective_viscosity = self._apply_floor(
                    effective_viscosity, inner_self.shear_viscosity_min,
                    rounding=rounding,
                )
            elif self.is_viscoplastic and self._yield_mode in ("harmonic", "softmin"):
                # Already smooth and bounded; a hard outer Max would nest
                # Min/Max and break the BDF-2 Jacobian — skip the floor.
                pass
            else:
                effective_viscosity = sympy.Max(
                    effective_viscosity,
                    inner_self.shear_viscosity_min,
                )

        # Store the combined coefficient INSIDE the persistent container (the
        # ViscoPlasticFlowModel._plastic_eff_viscosity pattern) so the
        # c-tensor bakes ONE wrapped atom: sympy.diff treats it as a constant
        # and the frozen (Picard) tangent stays frozen; only the Newton path
        # (_jacobian_unwrap) sees the yield law's strain-rate dependence.
        # (Same freezing contract as the TI classes — issue #457 / PR #493.)
        self._vep_eff_viscosity._sym = effective_viscosity
        return self._vep_eff_viscosity

    # NOTE: a hard-Min smooth-tangent override (flux_jacobian = harmonic) was
    # prototyped here but deferred to the yield-law / δ-homotopy follow-up. The
    # smooth-Jacobian-with-Min-residual tangent is inconsistent (it is the
    # consistent tangent of the *harmonic* problem) and converges WORSE than
    # Picard on hard-yield VEP; the robust route is problem-space homotopy
    # (ramp the softmin softness δ→0), not a smooth tangent. See the design doc
    # docs/developer/design/jacobian-consistent-tangent.md. The generic
    # Constitutive_Model.flux_jacobian hook (default None) remains available.

    def _regularisation_strain_rate(self):
        """The effective strain-rate invariant (elastic history included), the one
        the yield criterion compares against."""
        Edot = self.E_eff.sym
        return sympy.sqrt((Edot ** 2).trace() / 2)

    @property
    def _plastic_effective_viscosity(self):
        parameters = self.Parameters

        if parameters.yield_stress == sympy.oo:
            return sympy.oo

        # Use the effective strain rate (including elastic history) for the
        # yield criterion. This must use the same order-dependent BDF
        # coefficients as the stress formula.
        Edot = self.E_eff.sym

        strainrate_inv_II = expression(
            R"{\dot\varepsilon_{II}'}",
            self._second_invariant(Edot),
            "Strain rate 2nd Invariant including elastic strain rate term",
        )

        # Guard on the DISABLING sentinel, not on zero: zero is the default and a
        # physically meaningful floor (the yield stress is compared against the second
        # invariant of the stress, so a negative tau_y is meaningless). Only an
        # explicit -oo turns the floor off. A yield stress that reads a field needs a
        # stated, positive floor (_require_residual_strength).
        _require_residual_strength(self, parameters)
        if not _floor_is_off(parameters.yield_stress_min):
            # Literal 0 for the default floor, not the parameter atom: sympy cannot
            # fuzzy-compare an opaque UWexpression and Max canonicalisation recurses.
            # smooth_max keeps both operands symbolic (the JIT routes the floor
            # through constants[]) and needs no ordering test, which sympy cannot
            # resolve against an opaque UWexpression. eps = 0 makes it exactly Max.
            yield_stress = uw.maths.smooth_max(
                self._regularised_yield_stress(parameters.yield_stress),
                parameters.yield_stress_min, 0
            )
        else:
            yield_stress = self._regularised_yield_stress(parameters.yield_stress)

        if parameters.strainrate_inv_II_min.sym != 0:
            viscosity_yield = yield_stress / (
                2 * (strainrate_inv_II + parameters.strainrate_inv_II_min)
            )
        else:
            viscosity_yield = yield_stress / (2 * strainrate_inv_II)
        viscosity_yield = self._with_rate_strengthening(viscosity_yield, parameters)

        return viscosity_yield

    def plastic_correction(self):
        r"""Scaling factor to reduce stress to yield surface: :math:`f = \tau_y / \tau_{II}`."""
        parameters = self.Parameters

        if parameters.yield_stress == sympy.oo:
            return sympy.sympify(1)

        stress = self.stress_projection()

        # The yield criterion in this case is assumed to be a bound on the second invariant of the stress
        stress_inv_II = self._second_invariant(stress)
        correction = self._regularised_yield_stress(parameters.yield_stress) / stress_inv_II

        return correction
        # return sympy.Min(1, correction)

    # NOTE: no _build_c_tensor override — the base ViscousFlowModel build is
    # used, which bakes the WRAPPED self.viscosity atom (the persistent
    # _vep_eff_viscosity container) element-wise into the rank-4 tensor.
    # The previous override here baked the UNWRAPPED `.sym` contents (the
    # tidy deferred on PR #493); values are identical, but the wrapped atom
    # is the freezing contract every other yielding model follows.

    # Modify flux to use the stress history term
    # This may be preferable to using strain rate which can be discontinuous
    # and harder to map back and forth between grid and particles without numerical smoothing

    @property
    def flux(self):
        r"""Computes the effect of the constitutive tensor on the gradients of the unknowns.
        (always uses the `c` form of the tensor). In general cases, the history of the gradients
        may be required to evaluate the flux. For viscoelasticity, the
        """

        stress = self.stress()

        # if self.is_viscoplastic:
        #     plastic_scale_factor = sympy.Max(1, self.plastic_overshoot())
        #     stress /= plastic_scale_factor

        return stress

    def stress_projection(self):
        """viscoelastic stress projection (no plastic response)"""

        edot = self.grad_u

        # This is a scalar viscosity ...

        stress = 2 * self.Parameters.ve_effective_viscosity * edot

        if self.Unknowns.DFDt is not None:
            if self.is_elastic:
                # 1st order
                stress += (
                    self.Parameters.ve_effective_viscosity
                    * self._carried_stress_sym(0)
                    / (self.Parameters.dt_elastic * self.Parameters.shear_modulus)
                )

        return stress

    def stress(self):
        """Viscoelastic(-plastic) deviatoric stress for the weak form.

        Both BDF and ETD-2 are written as ``σ = 2·viscosity·E_eff``.
        :py:attr:`E_eff` carries the integrator-specific elastic-history
        coupling, and :py:attr:`viscosity` returns the appropriate yield-
        wrapped effective viscosity (``ve_effective_viscosity`` for BDF,
        raw ``η`` for ETD-2 since the time factor is in ``E_eff``).
        """
        solvent = 2 * self.Parameters.solvent_viscosity * self.Unknowns.E
        if not self.is_elastic or self.Unknowns.DFDt is None:
            return 2 * self.viscosity * self.grad_u + solvent

        # ETD-1 (order=1) uses the same E_eff machinery but with φ=α, so
        # forcing_star is not required (the (φ-α)·ε̇* term zeros out).
        # Only ETD-2 (order=2) needs forcing_star.
        if (
            self._integrator == "etd"
            and self._order == 2
            and self.Unknowns.DFDt.forcing_star is None
        ):
            raise RuntimeError(
                "integrator='etd' at order 2 needs a stress history with a "
                "forcing slot (with_forcing_history=True: the nodal or the "
                "integration-point flavour). The auto-DDt creation path "
                "reads stress_history_ddt_kwargs — re-create the solver/"
                "model so the kwargs propagate."
            )

        return 2 * self.viscosity * self.E_eff.sym + solvent

    @property
    def history_flux(self):
        """The stress the history carries: the Maxwell element's own stress,
        without the solvent's Newtonian part. The momentum flux is
        :attr:`flux` = this + 2 eta_s E; committing the total would put the
        solvent stress into the memory and feed it back a step later."""
        if not self.is_elastic or self.Unknowns.DFDt is None:
            return 2 * self.viscosity * self.grad_u
        return 2 * self.viscosity * self.E_eff.sym

    # def eff_edot(self):

    #     edot = self.grad_u

    #     if self.Unknowns.DFDt is not None:
    #         stress_star = self.Unknowns.DFDt.psi_star[0]

    #         if self.is_elastic:
    #             edot += stress_star.sym / (
    #                 2 * self.Parameters.dt_elastic * self.Parameters.shear_modulus
    #             )

    #     return edot

    # def eff_edot_inv_II(self):

    #     edot = self.eff_edot()
    #     edot_inv_II = sympy.sqrt((edot**2).trace() / 2)

    #     return edot_inv_II


    @property
    def yield_mode(self):
        r"""How to combine VE and plastic viscosities.

        ``"softmin"`` (default): smooth approximation to Min —
            ``η_ve / g(f)`` where ``g(f) ≈ max(1, f)`` with smoothing
            parameter δ (``yield_softness``, default 0.1).  Approaches
            exact Min as δ → 0; smooth derivatives at the kink.
            Recommended default: with the "onset" anchor it under-stresses the
            yield point itself by 4.5 % and recovers the plastic limit to
            0.04 %, while avoiding the SNES kink penalties of ``"min"``.
        ``"harmonic"``: parallel blending — ``1/(1/η_ve + 1/η_pl)``.
            Smooth but undershoots τ_y for soft materials.
        ``"min"``: sharp cutoff — ``Min(η_ve, η_pl)``.
            Exact yield but can cause SNES divergence with BDF-2 and
            BDF-2 phase-lag at BC discontinuities (see benchmarks).

        Note: the previous ``"smooth"`` mode (corrected harmonic
        ``η_ve·(1+f)/(1+f+f²)``) was retired — it under-clipped the
        yield surface by ~50 % under realistic forcing, with no
        compensating benefit over ``softmin``.  Recover from git
        history if needed (commit message keyword: ``smooth_yield``).
        """
        return self._yield_mode

    @yield_mode.setter
    def yield_mode(self, value):
        if value == "smooth":
            raise ValueError(
                "yield_mode='smooth' has been retired — it under-clipped "
                "the yield surface by ~50%. Use 'softmin' instead "
                "(default; close to exact Min with smooth derivatives)."
            )
        if value not in ("min", "harmonic", "softmin"):
            raise ValueError(
                f"yield_mode must be 'min', 'harmonic', or 'softmin', got '{value}'"
            )
        self._yield_mode = value
        self._reset()

    @property
    def yield_softness(self):
        r"""Regularisation parameter δ for ``"softmin"`` yield mode.

        Controls how closely the soft minimum approximates the sharp Min.
        Smaller values → sharper yield (closer to Min, less robust).
        Larger values → smoother transition (more robust, lower stress).

        Default 0.1. Only used when ``yield_mode == "softmin"``.
        Increase toward 0.5 if SNES convergence is difficult at yield onset.
        """
        return self._yield_softness

    @yield_softness.setter
    def yield_softness(self, value):
        self._yield_softness = float(value)
        # Keep the constants[] δ atom in sync (created lazily on first use) so a
        # numeric δ assignment is reflected without a JIT recompile.
        if getattr(self, "_yield_softness_expr", None) is not None:
            self._yield_softness_expr.sym = sympy.Float(self._yield_softness)
        self._reset()

    @property
    def requires_stress_history(self):
        """VEP models always require stress history tracking."""
        return True

    @property
    def supports_yield_homotopy(self):
        """This model carries a δ-parameterised yield law — ``solve(homotopy=True)``
        can march it. See :meth:`_yield_homotopy_control`."""
        return True

    # Picard, not Newton: the consistent yield tangent taken across the elastic
    # stress-history block makes the Jacobian indefinite, and the linear solve fails
    # outright (DIVERGED_LINEAR_SOLVE at 0 iterations). The frozen tangent is
    # contractive, and with the δ-march it still converges to the exact yield surface.
    _yield_homotopy_tangent = False

    @property
    def plastic_fraction(self):
        """Fraction of strain rate that is plastic: 1 - η_vep / η_ve."""
        return sympy.Max(0, 1 - self.viscosity / self.Parameters.ve_effective_viscosity.sym)

    @property
    def is_elastic(self):
        """True if elastic behavior is active (finite dt_elastic and shear_modulus)."""
        # If any of these is not defined, elasticity is switched off

        if self.Parameters.dt_elastic.sym is sympy.oo:
            return False

        if self.Parameters.shear_modulus.sym is sympy.oo:
            return False

        return True

    @property
    def is_viscoplastic(self):
        """True if plastic yielding is active (finite yield_stress)."""
        if self.Parameters.yield_stress.sym is sympy.oo:
            return False

        return True


###


class MaxwellExponentialFlowModel(ViscoElasticPlasticFlowModel):
    r"""Thin alias: ``ViscoElasticPlasticFlowModel(integrator='etd', order=1)``.

    .. deprecated:: Phase B
        Use the canonical form ``ViscoElasticPlasticFlowModel(unknowns,
        integrator='etd', order=1)`` directly. This sibling class
        survives as a thin scaffold so existing scripts continue to
        work; defaults to ETD-1 (recommended).

    See ``docs/developer/design/EXPONENTIAL_VE_INTEGRATOR.md`` for the
    formulation.
    """

    def __init__(self, unknowns, material_name=None):
        super().__init__(
            unknowns, order=1, integrator="etd",
            material_name=material_name,
        )



###


class DiffusionModel(Constitutive_Model):
    r"""
    Diffusion (Fourier/Fick) constitutive model for scalar transport.

    Defines the flux-gradient relationship for scalar diffusion:

    .. math::

        q_{i} = \kappa_{ij} \frac{\partial \phi}{\partial x_j}

    For isotropic diffusion, :math:`\kappa_{ij} = \kappa \delta_{ij}`.

    Parameters
    ----------
    unknowns : Unknowns
        The solver unknowns (the scalar field being diffused).
    material_name : str, optional
        Name identifier for this material.

    Examples
    --------
    >>> diffusion = uw.constitutive_models.DiffusionModel(poisson.Unknowns)
    >>> diffusion.Parameters.diffusivity = 1e-6  # m^2/s
    >>> poisson.constitutive_model = diffusion

    See Also
    --------
    AnisotropicDiffusionModel : For direction-dependent diffusivity.
    """

    class _Parameters(_ParameterBase):
        """Any material properties that are defined by a constitutive relationship are
        collected in the parameters which can then be defined/accessed by name in
        individual instances of the class.

        Now uses Parameter descriptor pattern for automatic lazy evaluation preservation
        with unit-aware quantities.
        """

        # Import Parameter descriptor (must use absolute import inside nested class)
        import underworld3.utilities._api_tools as api_tools

        # Define diffusivity as a Parameter descriptor
        # The lambda receives the _Parameters instance and creates the expression via the owning model
        diffusivity = api_tools.Parameter(
            r"\upkappa",
            lambda params_instance: params_instance._owning_model.create_unique_symbol(
                r"\upkappa", 1, "Diffusivity"
            ),
            "Diffusivity",
            units="m**2/s"  # Thermal or mass diffusivity
        )

        def __init__(
            inner_self,
            _owning_model,
        ):
            inner_self._owning_model = _owning_model
            # Note: diffusivity is now a descriptor, no need to create it here

    @property
    def K(self):
        r"""Diffusivity :math:`\kappa` (alias for ``diffusivity``)."""
        return self.Parameters.diffusivity

    @property
    def diffusivity(self):
        r"""Scalar or tensor diffusivity :math:`\kappa`."""
        return self.Parameters.diffusivity

    def _build_c_tensor(self):
        """Build isotropic diffusivity tensor from scalar."""

        d = self.dim
        kappa = self.Parameters.diffusivity

        # Scalar diffusivity case
        # Use element-wise construction (consistent with ViscousFlowModel pattern)
        # to handle UWexpression properly and preserve for JIT unwrapping
        result = sympy.Matrix.zeros(d, d)

        for i in range(d):
            for j in range(d):
                if i == j:
                    # Diagonal element: kappa
                    val = kappa
                    # Wrap if bare UWexpression to avoid Iterable check failure
                    if hasattr(val, '__getitem__') and not isinstance(val, (sympy.MatrixBase, sympy.NDimArray)):
                        val = sympy.Mul(sympy.S.One, val, evaluate=False)
                    result[i, j] = val
                # Off-diagonal elements remain 0

        self._c = result

        return



# AnisotropicDiffusionModel: expects a diffusivity vector and builds a diagonal tensor.
class AnisotropicDiffusionModel(DiffusionModel):
    r"""Anisotropic diffusion with direction-dependent diffusivities.

    Defines a diagonal diffusivity tensor :math:`\kappa_{ij} = \text{diag}(\kappa_0, \kappa_1, ...)`
    for direction-dependent diffusion rates.
    """

    class _Parameters(_ParameterBase):
        def __init__(inner_self, _owning_model):
            dim = _owning_model.dim
            inner_self._owning_model = _owning_model
            # Set default diffusivity as an identity matrix wrapped in an expression
            default_diffusivity = sympy.ones(_owning_model.dim, 1)
            elements = [default_diffusivity[i] for i in range(dim)]
            validated = []
            for i, v in enumerate(elements):
                comp = validate_parameters(
                    rf"\upkappa_{{{i}}}", v, f"Diffusivity in x_{i}", allow_number=True
                )
                if comp is not None:
                    validated.append(comp)
            # Store the validated diffusivity as a diagonal matrix
            inner_self._diffusivity = sympy.diag(*validated)

        @property
        def diffusivity(inner_self):
            """Diagonal diffusivity tensor."""
            return inner_self._diffusivity

        @diffusivity.setter
        def diffusivity(inner_self, value: sympy.Matrix):
            """Set diffusivity from a vector of per-direction values."""
            dim = inner_self._owning_model.dim

            # Accept shape (dim, 1) or (1, dim)
            if value.shape not in [(dim, 1), (1, dim)]:
                raise ValueError(
                    f"Diffusivity must be a vector of length {dim}. Got shape {value.shape}."
                )
            # Validate each component using validate_parameters
            elements = [value[i] for i in range(dim)]
            validated = []
            for i, v in enumerate(elements):
                diff = validate_parameters(
                    rf"\upkappa_{{{i}}}", v, f"Diffusivity in x_{i}", allow_number=True
                )
                if diff is not None:
                    validated.append(diff)
            # Store the validated diffusivity as a diagonal matrix
            inner_self._diffusivity = sympy.diag(*validated)
            inner_self._reset()

    def _build_c_tensor(self):
        """Constructs the anisotropic (diagonal) tensor from the diffusivity vector."""
        self._c = self.Parameters.diffusivity
        self._is_setup = True



class GenericFluxModel(Constitutive_Model):
    r"""
    A generic constitutive model with symbolic flux expression.

    Example usage:
    ```python
    grad_phi = sympy.Matrix([sp.Symbol("dphi_dx"), sp.Symbol("dphi_dy")])
    flux_expr = sympy.Matrix([[kappa_11, kappa_12], [kappa_21, kappa_22]]) * grad_phi

    model = GenericFluxModel(dim=2)
    model.flux = flux_expr
    scalar_solver.constititutive_model = model
    ```
    """

    class _Parameters(_ParameterBase):
        def __init__(inner_self, _owning_model):
            inner_self._owning_model = _owning_model

            # Raw sympy zero vector — NOT wrapped in UWexpressions. The default
            # (Picard) tangent differentiates the flux WITHOUT unwrapping, so a
            # wrapped whole-flux component has zero derivative w.r.t. the unknown
            # and its gradient. See the flux setter for the full rationale.
            inner_self._flux = sympy.zeros(_owning_model.dim, 1)

        @property
        def flux(inner_self):
            """User-defined flux expression."""
            return inner_self._flux

        @flux.setter
        def flux(inner_self, value: sympy.Matrix):
            """Set the flux expression (must be a vector of length dim).

            Stores the raw sympy expression directly. Previously each component
            was wrapped in a UWexpression via ``validate_parameters`` — and the
            frozen (Picard, consistent_jacobian=False) tangent differentiates the flux WITHOUT unwrapping
            (frozen-coefficient semantics; unwrap-before-differentiate runs only
            on the consistent-Newton path). An opaque wrapper holding the ENTIRE
            flux therefore has zero derivative w.r.t. the unknown and its
            gradient: G0–G3 vanish and the operator is structurally singular.
            The residual was never affected (the JIT's constants machinery
            reveals non-constant wrappers correctly); the same pre-fix model
            solved under ``consistent_jacobian=True``. Coefficient-level
            wrapping in other models is safe — d(k*grad u)/d(grad u) = k — the
            hazard is specific to wrapping a whole flux term.

            Side effect of raw storage: with nothing left to freeze, this
            model's default tangent is effectively full Newton (the
            Picard/Newton switch is a no-op for GenericFluxModel).
            """
            dim = inner_self._owning_model.dim

            # Accept shape (dim, 1) or (1, dim)
            if value.shape not in [(dim, 1), (1, dim)]:
                raise ValueError(
                    f"Flux must be a symbolic vector of length {dim}. "
                    f"Got shape {value.shape}."
                )

            inner_self._flux = sympy.Matrix(value).reshape(dim, 1)
            inner_self._reset()

    @property
    def flux(self):
        """The user-defined flux expression."""
        # if self._flux is None:
        #     raise RuntimeError("Flux expression has not been set.")
        return self.Parameters.flux



class DarcyFlowModel(Constitutive_Model):
    r"""
    Darcy flow constitutive model for porous media flow.

    The ``flux`` property returns the assembly flux
    :math:`\mathbf{F}` that enters the PDE as :math:`-\nabla\cdot\mathbf{F} = f`:

    .. math::

        F_{i} = \kappa_{ij} \left( \frac{\partial p}{\partial x_j} - s_j \right)

    where :math:`\kappa` is the permeability (or hydraulic conductivity),
    :math:`p` is the pressure (or hydraulic head), and :math:`s` is the
    body force term (e.g., gravity: :math:`s = \rho g`). The **physical Darcy
    velocity** is minus this (flow runs *down* the head gradient):

    .. math::

        q_{i} = -F_{i} = -\kappa_{ij} \left( \frac{\partial p}{\partial x_j} - s_j \right)

    Parameters
    ----------
    unknowns : Unknowns
        The solver unknowns (the pressure/head field).
    material_name : str, optional
        Name identifier for this material.

    Examples
    --------
    >>> darcy = uw.constitutive_models.DarcyFlowModel(solver.Unknowns)
    >>> darcy.Parameters.permeability = 1e-12  # m^2
    >>> darcy.Parameters.s = [0, -rho * g]  # Gravity in y-direction
    >>> solver.constitutive_model = darcy

    See Also
    --------
    DiffusionModel : For pure diffusion without body forces.
    """

    class _Parameters(_ParameterBase):
        """Any material properties that are defined by a constitutive relationship are
        collected in the parameters which can then be defined/accessed by name in
        individual instances of the class.

        Uses Parameter descriptor pattern for scalar permeability.
        Matrix-valued `s` remains instance-level (special case).
        """

        # Import Parameter descriptor (must use absolute import inside nested class)
        import underworld3.utilities._api_tools as api_tools

        # Define permeability as a Parameter descriptor
        permeability = api_tools.Parameter(
            r"\kappa",
            lambda params_instance: params_instance._owning_model.create_unique_symbol(
                r"\kappa", 1, "Permeability"
            ),
            "Permeability",
            units="m**2"  # Intrinsic permeability
        )

        def __init__(
            inner_self,
            _owning_model,
            permeabililty: Union[float, sympy.Function] = 1,  # Note: typo in param name preserved for compatibility
        ):

            inner_self._s = expression(
                R"{s}",
                sympy.Matrix.zeros(
                    rows=1, cols=_owning_model.dim
                ),  # Row matrix (1, dim) to match grad_u from jacobian
                "Gravitational forcing",
            )

            inner_self._owning_model = _owning_model
            # Note: permeability is now a descriptor, no need to create it here

        @property
        def s(inner_self):
            r"""Body force vector (e.g., gravitational source term :math:`\rho \mathbf{g}`)."""
            return inner_self._s

        @s.setter
        def s(inner_self, value: sympy.Matrix):
            """Set the body force vector."""
            # Update expression content in-place to preserve object identity
            # Cannot use validate_parameters() as it doesn't handle matrices
            # UWexpression.sym setter handles sympy.Matrix directly
            inner_self._s.sym = value
            inner_self._reset()

    @property
    def K(self):
        r"""Permeability :math:`\kappa` [m²] - the primary constitutive parameter."""
        return self.Parameters.permeability

    def _build_c_tensor(self):
        """For this constitutive law, we expect just a permeability function"""

        d = self.dim
        kappa = self.Parameters.permeability

        # Scalar permeability case
        # Use element-wise construction (consistent with ViscousFlowModel and DiffusionModel)
        # to handle UWexpression properly and preserve for JIT unwrapping
        result = sympy.Matrix.zeros(d, d)

        for i in range(d):
            for j in range(d):
                if i == j:
                    # Diagonal element: kappa
                    val = kappa
                    # Wrap if bare UWexpression to avoid Iterable check failure
                    if hasattr(val, '__getitem__') and not isinstance(val, (sympy.MatrixBase, sympy.NDimArray)):
                        val = sympy.Mul(sympy.S.One, val, evaluate=False)
                    result[i, j] = val
                # Off-diagonal elements remain 0

        self._c = result

        return


    @property
    def flux(self):
        """Computes the effect of the constitutive tensor on the gradients of the unknowns.
        (always uses the `c` form of the tensor). In general cases, the history of the gradients
        may be required to evaluate the flux.
        """

        ddu = self.grad_u - self.Parameters.s.sym

        return self._q(ddu)


def _director_as_column(value):
    """A director as a column, the shape its default has and its readers assume
    (``T = Edot * n``), #1185.

    - A row Matrix, which is what a mesh variable's ``.sym`` is, is transposed.
    - A list, a tuple or a numpy array (1-D, row or column) becomes a column.
    - A named expression (``uw.expression``) holding a matrix is refused: a row
      reads wrong in the yield law without an error, and a column is not
      followed when its value changes. A Matrix of scalar expressions works.
    - A mesh variable passed itself is refused, naming ``.sym``.
    """
    import numpy
    from underworld3.function.expressions import UWexpression

    if isinstance(value, UWexpression):
        inner = getattr(value, "_sym", None)
        if isinstance(inner, sympy.MatrixBase):
            raise ValueError(
                f"director: the expression '{value.name}' holds a {inner.shape} matrix. "
                "A matrix-valued expression does not work as a director: a row reads "
                "wrong in the yield law, and a column is not followed when its value "
                "changes. Pass a sympy Matrix of scalar expressions instead, e.g. "
                "sympy.Matrix([[nx], [ny]]) with nx and ny uw.expression scalars; it "
                "stays live (#1185).")
        return value
    if hasattr(value, "sym") and not isinstance(value, (sympy.Basic, sympy.MatrixBase)):
        raise TypeError(
            "director: pass the variable's symbolic form, e.g. "
            "Parameters.director = n.sym, not the variable itself (#1185).")
    if isinstance(value, numpy.ndarray):
        return sympy.Matrix(numpy.asarray(value).reshape(-1).tolist())
    if isinstance(value, (list, tuple)):
        return sympy.Matrix(value)
    if isinstance(value, sympy.MatrixBase) and value.shape[0] == 1 and value.shape[1] > 1:
        return value.T
    return value


class TransverseIsotropicFlowModel(ViscousFlowModel):
    # The Newton tangent is consistent with the residual (#457, fixed by #493):
    # -snes_test_jacobian for a TI power law with eta_1 = 0.01 eta_0 reads the
    # same as the isotropic control, at the finite-difference floor. It has no
    # major symmetry, so the assembled Newton velocity block is non-symmetric
    # (1e-1); the Picard block is symmetric (docs/developer/subsystems/solvers.md).
    r"""
    Transversely isotropic (anisotropic) viscous flow model.

    .. math::

        \tau_{ij} = 2 \eta_{ijkl} \dot{\varepsilon}_{kl}, \qquad
        \dot{\varepsilon}_{kl} = \frac{1}{2} \left[ \frac{\partial u_k}{\partial x_l}
        + \frac{\partial u_l}{\partial x_k} \right]

    where :math:`\eta` is the viscosity tensor (Moresi & Mühlhaus, 2006):

    .. math::

        \eta_{ijkl} = \eta_0 I_{ijkl} - (\eta_0-\eta_1) \Lambda_{ijkl},

        \Lambda_{ijkl} = \frac{1}{2} \left( n_i n_k \delta_{jl} + n_j n_k \delta_{il}
        + n_i n_l \delta_{jk} + n_j n_l \delta_{ik} \right) - 2 n_i n_j n_k n_l

    :math:`I_{ijkl} = \frac{1}{2}(\delta_{ik}\delta_{jl} + \delta_{il}\delta_{jk})`
    is the symmetric rank-4 identity and :math:`\hat{\mathbf{n}} \equiv \{n_i\}` is
    the unit normal to the weak plane (the director). :math:`\Lambda` projects a
    strain rate onto its shear on the weak plane, so shear along the plane sees
    :math:`\eta_1` and every other component sees :math:`\eta_0`: for a unit
    tangent :math:`\hat{\mathbf{t}}` in the plane,
    :math:`\tau_{nt} = 2 \eta_1 \dot{\varepsilon}_{nt}`.
    The model's tensor ``viscous_model.c`` is :math:`2\eta_{ijkl}`.

    The Mandel constitutive matrix is available in ``viscous_model.C`` and the
    rank-4 tensor form is in ``viscous_model.c``.

    Examples
    --------
    >>> viscous_model = TransverseIsotropicFlowModel(dim)
    >>> viscous_model.material_properties = viscous_model.Parameters(
    ...     eta_0=viscosity_fn,
    ...     eta_1=weak_viscosity_fn,
    ...     director=orientation_vector_fn
    ... )
    >>> solver.constitutive_model = viscous_model
    >>> tau = viscous_model.flux(gradient_matrix)
    ---
    """

    def __init__(self, unknowns, material_name: str = None):
        # All this needs to do is define the
        # viscosity property and init the parent(s)
        # In this case, nothing seems to be needed.
        # The viscosity is completely defined
        # in terms of the Parameters

        super().__init__(unknowns, material_name=material_name)

        # self._viscosity = expression(
        #     R"{\eta_0}",
        #     1,
        #     " Apparent viscosity",
        # )

    class _Parameters(_ParameterBase, _ViscousParameterAlias):
        """Any material properties that are defined by a constitutive relationship are
        collected in the parameters which can then be defined/accessed by name in
        individual instances of the class.

        Uses Parameter descriptor pattern for automatic lazy evaluation preservation
        with unit-aware quantities.
        """

        # Import Parameter descriptor (must use absolute import inside nested class)
        import underworld3.utilities._api_tools as api_tools

        shear_viscosity_0 = api_tools.Parameter(
            r"\eta_0",
            lambda inner_self: 1,
            "Shear viscosity",
            units="Pa*s",
        )

        shear_viscosity_1 = api_tools.Parameter(
            r"\eta_1",
            lambda inner_self: 1,
            "Second viscosity",
            units="Pa*s",
        )

        director = api_tools.Parameter(
            r"\hat{n}",
            lambda inner_self: sympy.Matrix([0] * (inner_self._owning_model.dim - 1) + [1]),
            "Director orientation",
            units=None,  # Dimensionless unit vector
            validator=_director_as_column,
        )

        def __init__(
            inner_self,
            _owning_model,
        ):
            inner_self._owning_model = _owning_model
            # Parameters are now descriptors - no manual initialization needed

    ## End of parameters

    @property
    def viscosity(self):
        """Whatever the consistutive model defines as the effective value of viscosity
        in the form of an uw.expression"""

        return self.Parameters.shear_viscosity_0

    @property
    def divergence_viscosity(self):
        r"""Bulk viscosity :math:`\eta_0`, the coefficient of the divergence
        correction.

        The momentum row's volumetric correction is
        :math:`-c\,\eta_0\,(\nabla\cdot u)\,\boldsymbol{I}`, and
        :math:`\eta_0` is the viscosity this model's tensor applies to every
        strain rate except the fault-plane shear. :attr:`viscosity` reports
        :math:`\eta_0` here too, but they are different quantities: the
        viscoelastic-plastic counterpart reports the fault-plane shear
        viscosity :math:`\eta_1` from :attr:`viscosity` and :math:`\eta_0`
        from this property.
        """
        return self.Parameters.shear_viscosity_0

    @property
    def K(self):
        """Whatever the consistutive model defines as the effective value of viscosity
        in the form of an uw.expression"""

        return self.Parameters.shear_viscosity_0

    @property
    def grad_u(self):
        r"""Symmetric strain rate tensor (with 1/2 factor).

        .. math::
            \dot{\varepsilon}_{ij} = \frac{1}{2}\left(\frac{\partial u_i}{\partial x_j}
            + \frac{\partial u_j}{\partial x_i}\right)
        """
        mesh = self.Unknowns.u.mesh

        return mesh.vector.strain_tensor(self.Unknowns.u.sym)

    def _build_c_tensor(self):
        """For this constitutive law, we expect two viscosity functions
        and a sympy row-matrix that describes the director components n_{i}"""

        if self._is_setup:
            return

        d = self.dim
        dv = uw.maths.tensor.idxmap[d][0]

        # Bake the WRAPPED Parameter atoms into the tensor, exactly like the
        # isotropic ViscousFlowModel path. sympy.diff treats a UWexpression
        # atom as a constant, so the frozen (Picard) tangent stays genuinely
        # frozen even when eta_0/eta_1 depend on strain rate; only the Newton
        # path (_jacobian_unwrap) exposes that dependence. Baking `.sym`
        # (unwrapped contents) here silently un-froze the TI Picard tangent —
        # issue #457. The director is `.sym` only for component indexing;
        # it carries no velocity dependence.
        eta_0 = self.Parameters.shear_viscosity_0
        eta_1 = self.Parameters.shear_viscosity_1
        n = self.Parameters.director.sym

        Delta = eta_0 - eta_1

        # Use element-wise construction (same pattern as ViscousFlowModel).
        # UWexpression has __getitem__ from MathematicalMixin, making it appear
        # "Iterable" to SymPy's array multiplication operator, which rejects it.
        # Element-wise construction avoids this by creating Mul objects that
        # don't have __getitem__.
        identity = uw.maths.tensor.rank4_identity(d)
        lambda_mat = sympy.MutableDenseNDimArray.zeros(d, d, d, d)

        for i in range(d):
            for j in range(d):
                for k in range(d):
                    for l in range(d):
                        # Build isotropic part element-wise
                        base_val = 2 * identity[i, j, k, l] * eta_0

                        # Anisotropic correction term
                        aniso_correction = (
                            2
                            * Delta
                            * (
                                (
                                    n[i] * n[k] * int(j == l)
                                    + n[j] * n[k] * int(l == i)
                                    + n[i] * n[l] * int(j == k)
                                    + n[j] * n[l] * int(k == i)
                                )
                                / 2
                                - 2 * n[i] * n[j] * n[k] * n[l]
                            )
                        )

                        val = base_val - aniso_correction

                        # Wrap if needed to avoid Iterable check during assignment
                        if hasattr(val, '__getitem__') and not isinstance(val, (sympy.MatrixBase, sympy.NDimArray)):
                            val = sympy.Mul(sympy.S.One, val, evaluate=False)

                        lambda_mat[i, j, k, l] = val

        lambda_mat = uw.maths.tensor.rank4_to_mandel(lambda_mat, d)

        self._c = uw.maths.tensor.mandel_to_rank4(lambda_mat, d)

        self._is_setup = True
        self._solver_is_setup = False

        return



class TransverseIsotropicVEPFlowModel(_ExponentialCoefficients, TransverseIsotropicFlowModel):
    r"""Transversely isotropic viscoelastic-plastic flow model for fault mechanics.

    Combines the anisotropic viscosity tensor from :class:`TransverseIsotropicFlowModel`
    with viscoelastic stress history and plastic yield limiting on the fault plane.

    The anisotropic viscosity tensor uses two viscosities (η₀ for the bulk,
    η₁ for fault-plane shear) and a director n̂ defining the weak plane.
    The yield stress τ_y limits the shear stress resolved on the fault plane.

    Parameters
    ----------
    unknowns : Unknowns
        Solver unknowns (velocity, pressure).
    order : int, default=1
        Time integration order for stress history (1 or 2).
    material_name : str, optional
        Name for disambiguation in multi-material setups.

    See Also
    --------
    TransverseIsotropicFlowModel : Anisotropic viscous model (no yield/elasticity).
    ViscoElasticPlasticFlowModel : Isotropic VEP model.
    """

    def __init__(self, unknowns, order=1, integrator: str = "bdf",
                 fault_weight=None,
                 material_name: str = None):
        """Construct a transversely isotropic VEP flow model.

        Parameters
        ----------
        unknowns : Unknowns
            Solver unknowns (velocity, pressure).
        order : int, default 1
            Time-integration order. Combines with ``integrator``:

            - ``integrator='bdf', order=1``: BDF-1 (backward Euler).
            - ``integrator='bdf', order=2``: BDF-2.
            - ``integrator='etd', order=1``: ETD-1 (single-step,
              fully L-stable, **recommended default for VEP+yield**).
              Reproduces BDF-1 byte-identically on the killer test;
              wins at large ``Δt/τ`` where the analytical relaxation
              factor matters.
            - ``integrator='etd', order=2``: ETD-2 (linear-quadrature
              forcing history). 4× more accurate than BDF-2 on smooth
              VE but blows up under active yield in tight-yield TI
              faults — see lessons #7, #9 in EXPONENTIAL_VE_INTEGRATOR.md.

            ``integrator='hybrid'`` pins ``order=1``.
        integrator : str, default "bdf"
            Time integration scheme:

            - ``'bdf'``: Backward differentiation (default, robust for VEP).
            - ``'etd'``: Exponential time-differencing — analytical
              relaxation factor ``α = exp(-Δt/τ)``. Pair with ``order=1``
              for the recommended default; ``order=2`` is available but
              unsafe under active yield (see lessons #7, #9).
            - ``'hybrid'``: **EXPERIMENTAL — DO NOT USE FOR PRODUCTION.**
              Spatial blend of BDF (inside fault) and ETD (outside
              fault). Phase E investigation: σ enforcement is
              BDF-class but |u_y| drifts monotonically over cycles
              from shared-history coupling between the two branches.
              See ``docs/developer/design/EXPONENTIAL_VE_INTEGRATOR.md``
              lesson #11. Use ``'bdf'`` for deep-yield fault problems.
              Requires ``fault_weight`` parameter.
        fault_weight : sympy expression, optional
            Spatial weight ``w(x) ∈ [0, 1]`` selecting BDF (``w=1``) vs
            ETD (``w=0``) per quadrature point. Required when
            ``integrator='hybrid'``. Typically built from the
            ``influence_function`` used to construct ``yield_stress``,
            normalised so that ``w=1`` inside the fault zone (where
            yielding can happen) and ``w=0`` in the bulk (where
            ``τ_y → τ_y_bulk`` and yielding is structurally
            unreachable). The flux blend is
            ``σ = w·σ_BDF + (1-w)·σ_ETD``.
        material_name : str, optional
            Name identifier for this material.
        """
        if integrator not in ("bdf", "etd", "hybrid"):
            raise ValueError(
                f"integrator must be 'bdf', 'etd', or 'hybrid', "
                f"got '{integrator!r}'"
            )
        if integrator == "etd" and order not in (1, 2):
            raise ValueError(
                f"integrator='etd' supports order=1 (ETD-1, default-recommended) "
                f"or order=2 (ETD-2; avoid in tight-yield VEP). "
                f"Got order={order}."
            )
        self._integrator = integrator
        if integrator == "hybrid" and order != 1:
            import warnings
            warnings.warn(
                f"integrator='hybrid' uses one stress history slot; "
                f"``order`` is pinned to 1 (you passed order={order}).",
                UserWarning, stacklevel=2,
            )
            order = 1
        if integrator == "hybrid" and fault_weight is None:
            raise ValueError(
                "integrator='hybrid' requires a ``fault_weight`` sympy "
                "expression in [0, 1] (1 inside fault → BDF; 0 outside → ETD)."
            )
        self._fault_weight = fault_weight

        self._material_name = material_name

        # Stress history expressions
        self._stress_star = expression(
            r"{\tau^{*}}", None,
            r"Lagrangian Stress at $t - \delta_t$",
        )
        self._stress_2star = expression(
            r"{\tau^{**}}", None,
            r"Lagrangian Stress at $t - 2\delta_t$",
        )
        self._E_eff = expression(
            r"{\dot{\varepsilon}_{\textrm{eff}}}", None,
            "Equivalent value of strain rate (accounting for stress history)",
        )
        self._E_eff_inv_II = expression(
            r"{\dot{\varepsilon}_{II,\textrm{eff}}}", None,
            "Equivalent value of strain rate 2nd invariant (accounting for stress history)",
        )

        # Persistent container for the yield-limited weak-plane viscosity
        # (the ViscoPlasticFlowModel._plastic_eff_viscosity pattern): the
        # combined eta_1_eff is stored INSIDE this atom so the Picard tangent
        # freezes it, and only _jacobian_unwrap (Newton) sees the strain-rate
        # dependence of the yield law. See issue #457.
        self._eta1_yield_eff = expression(
            R"{\eta_{1,\textrm{eff,p}}}",
            1,
            "Yield-limited weak-plane viscosity (effective)",
        )

        self._order = order
        self._yield_mode = "softmin"
        self._yield_softness = 0.1
        # BDF order-blending α ∈ [0, 1].  α=1 → pure BDF-2 (default);
        # α=0 → pure BDF-1 coefficients; intermediate → linear blend.
        #
        # NOTE: TI-VEP at order=2 with a spatially varying ``yield_stress``
        # field (e.g. ``influence_function``-localised faults) is unstable
        # for α > ~0.25.  The recommended user-facing fix is ``order=1``
        # (the class default).  This knob is left as an *explicit* damping
        # option for users who must use order=2 — it doesn't paper over
        # the bug at the default.  Empirical stability threshold:
        # α ≤ 0.25 stable, α ≥ 0.5 blow-up.  Investigated 2026-04.
        self._bdf_blend = 1.0
        self._max_dt_ratio_for_higher_order = 2.0

        # Timestep (set by solver)
        self._dt = expression(r"{\Delta t}", sympy.oo, "Timestep (set by solver)")

        # BDF coefficients (initialised to BDF-1)
        self._bdf_c0 = expression(r"{c_0^{\mathrm{BDF}}}", sympy.Integer(1), "BDF leading coefficient")
        self._bdf_c1 = expression(r"{c_1^{\mathrm{BDF}}}", sympy.Integer(-1), "BDF history coefficient 1")
        self._bdf_c2 = expression(r"{c_2^{\mathrm{BDF}}}", sympy.Integer(0), "BDF history coefficient 2")
        self._bdf_c3 = expression(r"{c_3^{\mathrm{BDF}}}", sympy.Integer(0), "BDF history coefficient 3")

        self._reset()

        super().__init__(unknowns, material_name=material_name)

        self._allocate_exp_coefficients()

        return

    class _Parameters(_ParameterBase, _ViscousParameterAlias, _PlasticRegularisationSlot):
        """Parameters for transverse isotropic VEP model.

        Combines anisotropic parameters (η₀, η₁, director) with VEP
        parameters (shear_modulus, yield_stress, etc.).
        """

        import underworld3.utilities._api_tools as api_tools

        # Anisotropic parameters
        shear_viscosity_0 = api_tools.Parameter(
            r"\eta_0", lambda inner_self: 1,
            "Bulk shear viscosity", units="Pa*s",
        )
        shear_viscosity_1 = api_tools.Parameter(
            r"\eta_1", lambda inner_self: 1,
            "Fault-plane shear viscosity", units="Pa*s",
        )
        director = api_tools.Parameter(
            r"\hat{n}",
            lambda inner_self: sympy.Matrix([0] * (inner_self._owning_model.dim - 1) + [1]),
            "Director orientation (fault normal)", units=None,
            validator=_director_as_column,
        )

        # Elastic parameter
        shear_modulus = api_tools.Parameter(
            R"{\mu}", lambda inner_self: sympy.oo,
            "Shear modulus", units="Pa",
        )

        # Timestep (managed by solver)
        @property
        def dt_elastic(inner_self):
            """Timestep for VE formulas. Set by the solver."""
            return inner_self._owning_model._dt

        @dt_elastic.setter
        def dt_elastic(inner_self, value):
            model = inner_self._owning_model
            was_viscous = model._dt.sym is sympy.oo
            if hasattr(value, 'sym'):
                model._dt.sym = value.sym
            else:
                model._dt.sym = value
            # The tensor is cached, and built from the raw viscosities while the
            # step is infinite (the viscous limit) but from the step's atom once
            # it is finite: crossing between the two is a different tensor.
            if was_viscous != (model._dt.sym is sympy.oo):
                model._reset()

        # Viscosity limits
        shear_viscosity_min = api_tools.Parameter(
            R"{\eta_{\textrm{min}}}",
            lambda inner_self: -sympy.oo,
            "Shear viscosity, minimum cutoff", units="Pa*s",
        )

        # Yield parameters (applied to fault-plane shear)
        yield_stress = api_tools.Parameter(
            R"{\tau_{y}}", lambda inner_self: sympy.oo,
            "Yield stress (fault-plane shear)", units="Pa",
        )
        yield_stress_min = api_tools.Parameter(
            R"{\tau_{y, \mathrm{min}}}",
            lambda inner_self: 0,
            "Residual strength: the floor of the yield stress (stated, > 0, when the yield stress reads a field)", units="Pa",
        )
        strainrate_inv_II_min = api_tools.Parameter(
            R"{\dot\varepsilon_{II,\mathrm{min}}}",
            lambda inner_self: 0,
            "Strain rate invariant minimum value", units="1/s",
        )
        plastic_rate_strengthening = _plastic_rate_strengthening_parameter()

        def __init__(inner_self, _owning_model):
            inner_self._owning_model = _owning_model

            inner_self._ve_effective_viscosity = expression(
                R"{\eta_{\mathrm{eff}}}", None,
                "Effective viscosity (elastic, fault-plane)",
            )
            inner_self._t_relax = expression(
                R"{t_{\mathrm{relax}}}", None,
                "Maxwell relaxation time",
            )

        @property
        def ve_effective_viscosity(inner_self):
            r"""VE effective viscosity using η₁ (fault-plane viscosity)."""
            mu_val = inner_self.shear_modulus.sym if hasattr(inner_self.shear_modulus, 'sym') else inner_self.shear_modulus
            # infinite modulus or infinite step: the viscous limit (see the
            # isotropic model)
            if mu_val is sympy.oo or inner_self.dt_elastic.sym is sympy.oo:
                return inner_self.shear_viscosity_1

            eta = inner_self.shear_viscosity_1
            mu = inner_self.shear_modulus
            dt_e = inner_self.dt_elastic
            c0 = inner_self._owning_model._bdf_c0

            el_eff_visc = eta * mu * dt_e / (c0 * eta + mu * dt_e)
            inner_self._ve_effective_viscosity.sym = el_eff_visc
            return inner_self._ve_effective_viscosity

        @property
        def t_relax(inner_self):
            r"""Maxwell relaxation time: η₁ / μ."""
            inner_self._t_relax.sym = inner_self.shear_viscosity_1 / inner_self.shear_modulus
            return inner_self._t_relax

    ## End of parameters

    @property
    def is_elastic(self):
        """True if elastic behavior is active (finite shear_modulus)."""
        if self.Parameters.shear_modulus.sym is sympy.oo:
            return False
        return True

    @property
    def is_viscoplastic(self):
        """True if plastic yielding is active (finite yield_stress)."""
        if self.Parameters.yield_stress.sym is sympy.oo:
            return False
        return True

    @property
    def order(self):
        """Time integration order (1 or 2)."""
        return self._order

    @order.setter
    def order(self, value):
        """Set time integration order (warns if DFDt already created)."""
        self._order = value
        self._reset()
        solver = getattr(self.Parameters, '_solver', None)
        if solver is not None:
            ddt = getattr(solver.Unknowns, 'DFDt', None)
            if ddt is not None and ddt.order < value:
                import warnings
                warnings.warn(
                    f"Setting order={value} but DFDt was created with order={ddt.order}. "
                    f"Create the model with the desired order before assigning to the solver.",
                    UserWarning, stacklevel=2,
                )
            elif ddt is not None:
                solver._order = value
        return

    @property
    def effective_order(self):
        """Effective order accounting for DDt history startup."""
        if self.Unknowns is not None and self.Unknowns.DFDt is not None:
            ddt_eff = self.Unknowns.DFDt.effective_order
            return min(self._order, ddt_eff)
        return self._order

    def _update_etd_coefficients(self, first_order=False):
        """Refresh the model's (α, φ, 1-φ, φ-α) UWexpressions from τ_eff = η_1/μ;
        ``first_order`` is the ETD-1 reduction φ = α."""
        params = self.Parameters
        self._update_exp_coefficients(
            _etd_maxwell_time(params.shear_viscosity_1, params.shear_modulus),
            first_order=first_order)

    def _update_history_coefficients(self):
        r"""Pre-solve hook — dispatches BDF, ETD (order 1/2), or hybrid.

        BDF: refresh ``_bdf_c0..c3``. ETD-2 (order=2): refresh the model's
        ``α, φ`` from ``η_1/μ``. ETD-1 (order=1): same plus force
        ``φ = α`` so the ``(φ-α)·ε̇*`` history term vanishes. Hybrid:
        refresh both BDF and ETD-2 — flux uses both per-spatial weight.
        """
        if self._integrator == "etd":
            # ETD-1 reduction (order 1): φ = α zeros (φ-α)·ε̇* and turns
            # (1-φ)·ε̇ into (1-α)·ε̇.
            self._update_etd_coefficients(first_order=(self._order == 1))
        elif self._integrator == "hybrid":
            # Hybrid uses BOTH integrators with spatial blend; update
            # both coefficient sets each step.
            self._update_bdf_coefficients()
            self._update_etd_coefficients()
        else:
            self._update_bdf_coefficients()

    def _update_history_post_solve(self):
        """Post-solve hook — refresh forcing_star for ETD-2 / hybrid.

        ETD-1 (order=1) doesn't need this; the (φ-α)·ε̇* term zeros out.
        """
        needs_forcing = (
            (self._integrator == "etd" and self._order == 2)
            or self._integrator == "hybrid"
        )
        if needs_forcing and self.Unknowns.DFDt is not None:
            if self.Unknowns.DFDt.forcing_star is not None:
                self.Unknowns.DFDt.update_forcing_history(forcing_fn=self.Unknowns.E)

    @property
    def stress_history_ddt_kwargs(self):
        """ETD-2 (order=2) and hybrid need the forcing-history slot;
        BDF and ETD-1 do not.
        """
        if self._integrator == "hybrid":
            return {"with_forcing_history": True}
        if self._integrator == "etd" and self._order == 2:
            return {"with_forcing_history": True}
        return {}

    def _update_bdf_coefficients(self):
        """Update BDF coefficient UWexpressions with blending."""
        order = self.effective_order

        if self.Unknowns is not None and self.Unknowns.DFDt is not None:
            dt_current = self.Parameters.dt_elastic
            if hasattr(dt_current, 'sym'):
                dt_current = dt_current.sym

            dt_history = self.Unknowns.DFDt._dt_history
            if order >= 2 and len(dt_history) > 0 and dt_history[0] is not None:
                try:
                    # both as non-dimensional model time: the history keeps its
                    # steps reduced, while dt_elastic may be a quantity
                    ratio = _as_float(dt_current) / _as_float(dt_history[0])
                    if ratio > self._max_dt_ratio_for_higher_order:
                        order = 1
                except (TypeError, ZeroDivisionError):
                    pass

            coeffs = _bdf_coefficients(order, dt_current, dt_history)
        else:
            coeffs = _bdf_coefficients(order, None, [])

        # BDF order blending — see ``self._bdf_blend`` docstring.
        # Linear mix of BDF-1 and the requested-order coefficients.
        # α=0 → pure BDF-1; α=1 → no blend (skip).
        alpha = self._bdf_blend
        if alpha < 1 and order >= 2:
            coeffs_o1 = _bdf_coefficients(1, dt_current, dt_history) \
                if (self.Unknowns is not None and self.Unknowns.DFDt is not None) \
                else _bdf_coefficients(1, None, [])
            while len(coeffs_o1) < len(coeffs):
                coeffs_o1.append(sympy.Integer(0))
            coeffs = [
                (1 - alpha) * c1 + alpha * ck
                for c1, ck in zip(coeffs_o1, coeffs)
            ]

        while len(coeffs) < 4:
            coeffs.append(sympy.Integer(0))

        self._bdf_c0.sym = coeffs[0]
        self._bdf_c1.sym = coeffs[1]
        self._bdf_c2.sym = coeffs[2]
        self._bdf_c3.sym = coeffs[3]

    @property
    def bdf_blend(self):
        r"""BDF coefficient blending α ∈ [0, 1].  **Damping knob.**

        Linearly mixes BDF-1 and the requested-order coefficients:
        ``c = (1-α)·c_BDF1 + α·c_requested_order``.  α=1 is no blend.

        **For TI-VEP fault simulations, prefer ``order=1`` over tuning
        this knob.**  At ``order=2`` with a spatially varying
        ``yield_stress`` field, the simulation drifts unstably:
        |σ_xy| → 10⁸ over ~10 t_r.  Empirically the instability is
        gated by the magnitude of the ψ*_{n-1} weight: α ≤ 0.25 stable,
        α ≥ 0.5 blow-up.  Lower α values stabilise but throw away
        most of BDF-2's accuracy advantage — at α=0.10 the trace
        difference vs ``order=1`` is ~0.1% of peak, for ~50% wall-time
        overhead.  Use this knob only if you specifically need
        order-2 behaviour on a problem with uniform yield_stress.
        """
        return self._bdf_blend

    @bdf_blend.setter
    def bdf_blend(self, value):
        if not (0.0 <= float(value) <= 1.0):
            raise ValueError(f"bdf_blend must be in [0, 1], got {value}")
        self._bdf_blend = float(value)

    @property
    def stress_star(self):
        r"""Previous timestep stress from history."""
        if self.Unknowns.DFDt is not None:
            self._stress_star.sym = self.Unknowns.DFDt.psi_star[0].sym
        return self._stress_star

    def _e_eff_for(self, integrator_mode):
        r"""Build E_eff for a given integrator mode (without storing on
        ``self._E_eff``). Used by both the public :py:attr:`E_eff` and
        the hybrid ``stress()`` path which needs both forms in one
        evaluation.
        """
        E = self.Unknowns.E
        if self.Unknowns.DFDt is None or not self.is_elastic:
            return E
        DDt = self.Unknowns.DFDt

        if integrator_mode == "etd":
            alpha = self._exp_alpha
            sigma_star = DDt.psi_star[0].sym
            if DDt.forcing_star is not None:
                edot_star = DDt.forcing_star.sym
            else:
                edot_star = sympy.zeros(*E.shape)
            eta_1 = self.Parameters.shear_viscosity_1
            return (
                self._exp_one_minus_phi * E
                + (alpha / (2 * eta_1)) * sigma_star
                + self._exp_phi_minus_alpha * edot_star
            )

        # BDF default
        mu_dt = self.Parameters.dt_elastic * self.Parameters.shear_modulus
        bdf_cs = [self._bdf_c1, self._bdf_c2, self._bdf_c3]
        out = E
        for i in range(DDt.order):
            out = out - bdf_cs[i] * DDt.psi_star[i].sym / (2 * mu_dt)
        return out

    @property
    def E_eff(self):
        r"""Effective strain rate including elastic-history coupling.

        BDF: ``E_eff = ε̇ - Σc_i·σ*/(2μΔt)``.
        ETD-2: ``E_eff = (1-φ)·ε̇ + α·σ*/(2η₁) + (φ-α)·ε̇*``.
        Hybrid: returns the BDF form (E_eff is consumed by yield-clip
        code that should see the BDF rate metric); the actual flux uses
        both forms inside :py:meth:`stress`.
        """
        mode = "bdf" if self._integrator in ("bdf", "hybrid") else "etd"
        self._E_eff.sym = self._e_eff_for(mode)
        return self._E_eff

    @property
    def E_eff_inv_II(self):
        r"""Second invariant of effective strain rate."""
        E_eff = self.E_eff.sym
        self._E_eff_inv_II.sym = self._second_invariant(E_eff)
        return self._E_eff_inv_II

    @property
    def viscosity(self):
        r"""Effective viscosity for the fault-plane shear component.

        Applies the yield mode (softmin/min/harmonic) to η₁, leaving
        η₀ (bulk) unchanged — the anisotropic tensor handles the
        directional dependence, and the bulk/stiffness scale stays
        ``Parameters.shear_viscosity_0`` (reported by :attr:`K`).

        Delegates to :meth:`_eta_for_tensor` with the ACTIVE integrator
        mode, so this reports exactly the coefficient the stress tensor
        is built from — under yield that is the persistent
        ``_eta1_yield_eff`` container (a wrapped atom, so the Picard
        freezing contract holds for anything that bakes this property).
        For the hybrid integrator this reports the BDF (yield-clipped)
        branch, matching the default ``self._c``.

        Issue #463: this property previously computed the yield-limited
        η₁_eff and then returned the un-yielded bulk η₀, so diagnostics,
        renders and projections saw no yielding at all.
        """
        mode = "etd" if self._integrator == "etd" else "bdf"
        _, eta_1_eff = self._eta_for_tensor(mode, apply_yield=True)
        return eta_1_eff

    @property
    def divergence_viscosity(self):
        r"""Bulk viscosity :math:`\eta_0`, the coefficient of the divergence
        correction.

        The momentum row's volumetric correction is
        :math:`-c\,\eta_0\,(\nabla\cdot u)\,\boldsymbol{I}`, so it takes the
        same :math:`\eta_0` this model's tensor is built from: the
        visco-elastic value :math:`\eta_0\mu\Delta t/(c_0\eta_0+\mu\Delta t)`
        under BDF, and the raw parameter under ETD, which carries the
        time-integration factor :math:`1-\varphi` here because the ETD stress
        keeps it in the strain rate. Yield clips :math:`\eta_1` alone, so it is
        not applied.

        This is not :attr:`viscosity`, which is the fault-plane shear
        viscosity :math:`\eta_1` for this model: using that here would scale
        the volumetric term by the weak-plane value.
        """
        mode = "etd" if self._integrator == "etd" else "bdf"
        eta_0, _ = self._eta_for_tensor(mode, apply_yield=False)
        if mode == "etd":
            return (1 - self._exp_phi) * eta_0
        return eta_0

    @property
    def K(self):
        """Effective stiffness for preconditioner."""
        return self.Parameters.shear_viscosity_0

    def _regularisation_strain_rate(self):
        """The in-plane shear rate on the weak plane, the measure the plane's yield
        law compares against: the effective strain rate resolved onto the director
        by Pythagoras."""
        Edot = self.E_eff.sym
        n = self.Parameters.director.sym
        T = Edot * n                        # "traction" vector on fault
        edot_n = (n.T * T)[0, 0]            # normal component
        T_sq = (T.T * T)[0, 0]              # |T|²
        gamma_dot_sq = T_sq - edot_n**2     # in-plane shear²
        return sympy.sqrt(sympy.Max(gamma_dot_sq, 0))

    @property
    def _plastic_effective_viscosity(self):
        """Plastic viscosity from resolved fault-plane shear strain rate.

        Computes the in-plane shear magnitude using Pythagoras:
          T = ε̇_eff · n       (traction-like vector on fault)
          ε̇_n = T · n          (normal component)
          |γ̇| = √(|T|² - ε̇_n²) (in-plane shear magnitude)

        This works in both 2D and 3D — no explicit tangent vector needed.
        The formula 2η₁_pl = τ_y / |γ̇| is the same pattern as isotropic
        Drucker-Prager but projected onto the fault plane.
        """
        parameters = self.Parameters

        ty_val = parameters.yield_stress.sym if hasattr(parameters.yield_stress, 'sym') else parameters.yield_stress
        if ty_val is sympy.oo:
            return sympy.oo

        gamma_dot_abs = self._regularisation_strain_rate()

        tau_y = self._regularised_yield_stress(parameters.yield_stress)
        # Guard on the DISABLING sentinel, not on zero — zero is the default and a
        # real floor (a negative yield stress is meaningless against an invariant).
        # A yield stress that reads a field needs a stated, positive floor.
        _require_residual_strength(self, parameters)
        if not _floor_is_off(parameters.yield_stress_min):
            # Literal 0 for the default floor (sympy fuzzy-compare recursion on atoms).
            # smooth_max: keeps the floor symbolic, no ordering test (see the note
            # in Constitutive_Model._apply_floor). eps = 0 is exactly Max.
            tau_y = uw.maths.smooth_max(tau_y, parameters.yield_stress_min, 0)

        if parameters.strainrate_inv_II_min.sym != 0:
            viscosity_yield = tau_y / (
                2 * (gamma_dot_abs + parameters.strainrate_inv_II_min)
            )
        else:
            viscosity_yield = tau_y / (2 * gamma_dot_abs)
        viscosity_yield = self._with_rate_strengthening(viscosity_yield, parameters)

        return viscosity_yield

    def _eta_for_tensor(self, integrator_mode, apply_yield):
        """Return ``(eta_0, eta_1_eff)`` for tensor build, parameterised
        by integrator mode and whether to apply yield clipping.

        - ``integrator_mode='bdf'``: η₀, η₁ are VE-effective (c₀-baked
          Δt scaling — needed for BDF's E_eff structure).
        - ``integrator_mode='etd'``: η₀, η₁ are raw (time factor lives
          in α/φ symbolically). Used for both ETD-1 and ETD-2 — the
          C tensor is identical; only the symbolic E_eff differs (via
          ``self._order``).
        - ``apply_yield=True``: softmin/min/harmonic clip on η₁_eff.
        - ``apply_yield=False``: no clipping (use this for the ETD-VE
          branch of the hybrid integrator, where the bulk is
          structurally non-yieldable so clipping is a no-op anyway).
        """
        # NOTE: bake the WRAPPED Parameter atoms (never `.sym`) — the Picard
        # tangent freezes coefficients only while they stay inside UWexpression
        # atoms; unwrapped contents expose grad-v to sympy.diff and silently
        # un-freeze the default tangent (issue #457).
        if integrator_mode == "etd":
            eta_0 = self.Parameters.shear_viscosity_0
            eta_1_eff = self.Parameters.shear_viscosity_1
        else:  # bdf
            eta_0_raw = self.Parameters.shear_viscosity_0
            mu = self.Parameters.shear_modulus
            dt_e = self.Parameters.dt_elastic
            c0 = self._bdf_c0
            mu_val = mu.sym if hasattr(mu, 'sym') else mu
            if mu_val is sympy.oo or dt_e.sym is sympy.oo:
                eta_0 = eta_0_raw
            else:
                eta_0 = eta_0_raw * mu * dt_e / (c0 * eta_0_raw + mu * dt_e)
            eta_1_eff = self.Parameters.ve_effective_viscosity

        if apply_yield and self.is_viscoplastic:
            vp_eff = self._plastic_effective_viscosity
            # Same yield envelope as the isotropic models: _combine_yield owns the
            # harmonic / soft-min / hard-Min choice, reads delta from the
            # constants[] atom (so a homotopy can ramp it without a recompile) and
            # honours yield_smoother. Previously inlined here, which pinned this
            # model to the sqrt family and to a baked float delta.
            # The combined coefficient is stored INSIDE the persistent container
            # so the Picard tangent freezes the yield law (the raw composite
            # carries grad-v through the resolved fault-plane shear rate).
            self._eta1_yield_eff._sym = self._combine_yield(eta_1_eff, vp_eff)
            eta_1_eff = self._eta1_yield_eff
        return eta_0, eta_1_eff

    def _assemble_c_tensor(self, eta_0, eta_1_eff):
        """Build the anisotropic rank-4 tensor from ``(eta_0, eta_1_eff)``.

        Loop body identical to :py:meth:`_build_c_tensor_ve`; refactored
        into a helper so the hybrid path can call it twice (BDF tensor
        with yield clip, ETD tensor without) without code duplication.
        """
        d = self.dim
        n = self.Parameters.director.sym
        Delta = eta_0 - eta_1_eff
        identity = uw.maths.tensor.rank4_identity(d)
        lambda_mat = sympy.MutableDenseNDimArray.zeros(d, d, d, d)
        for i in range(d):
            for j in range(d):
                for k in range(d):
                    for l in range(d):
                        base_val = 2 * identity[i, j, k, l] * eta_0
                        aniso_correction = (
                            2 * Delta * (
                                (n[i] * n[k] * int(j == l)
                                 + n[j] * n[k] * int(l == i)
                                 + n[i] * n[l] * int(j == k)
                                 + n[j] * n[l] * int(k == i)) / 2
                                - 2 * n[i] * n[j] * n[k] * n[l]
                            )
                        )
                        val = base_val - aniso_correction
                        if hasattr(val, '__getitem__') and not isinstance(val, (sympy.MatrixBase, sympy.NDimArray)):
                            val = sympy.Mul(sympy.S.One, val, evaluate=False)
                        lambda_mat[i, j, k, l] = val
        lambda_mat = uw.maths.tensor.rank4_to_mandel(lambda_mat, d)
        return uw.maths.tensor.mandel_to_rank4(lambda_mat, d)

    def _build_c_tensor(self):
        """Build the anisotropic tensor(s) for the active integrator.

        - ``'bdf'`` / ``'etd'``: single tensor ``self._c``.
        - ``'hybrid'``: two tensors ``self._c_bdf`` (yield-clipped) and
          ``self._c_etd`` (no clip — bulk is non-yieldable). The flux
          blend ``w·σ_BDF + (1-w)·σ_ETD`` happens in :py:meth:`stress`.
        """
        if self._is_setup:
            return

        if self._integrator == "hybrid":
            eta_0_bdf, eta_1_bdf = self._eta_for_tensor("bdf", apply_yield=True)
            self._c_bdf = self._assemble_c_tensor(eta_0_bdf, eta_1_bdf)
            eta_0_etd, eta_1_etd = self._eta_for_tensor("etd", apply_yield=False)
            self._c_etd = self._assemble_c_tensor(eta_0_etd, eta_1_etd)
            self._c = self._c_bdf  # default for any callers reading self._c
        else:
            eta_0, eta_1_eff = self._eta_for_tensor(
                self._integrator, apply_yield=self.is_viscoplastic
            )
            self._c = self._assemble_c_tensor(eta_0, eta_1_eff)

        self._is_setup = True
        self._solver_is_setup = False
        return

    @property
    def flux(self):
        """Stress flux for the weak form."""
        return self.stress()

    def stress_projection(self):
        """VE stress without plastic correction (for history storage).

        Uses the anisotropic tensor with VE effective viscosities but
        no yield limiting (η₁_ve, not η₁_eff). This is the stress that
        should be stored in the DFDt history for the next timestep.
        """
        edot = self.grad_u
        self._build_c_tensor_ve()
        # Contract with the VE-only tensor (not self._c which has yield)
        c_ve = self._c_ve
        if len(c_ve.shape) == 2:
            flux = c_ve * edot
        else:
            flux = sympy.tensorcontraction(
                sympy.tensorcontraction(sympy.tensorproduct(c_ve, edot), (1, 5)), (0, 3)
            )
        return sympy.Matrix(flux)

    def _build_c_tensor_ve(self):
        """Build anisotropic tensor with VE η₁ only (no yield)."""
        d = self.dim
        # Wrapped atom, not `.sym` — same freezing contract as _eta_for_tensor.
        eta_0 = self.Parameters.shear_viscosity_0
        eta_1_ve = self.Parameters.ve_effective_viscosity
        n = self.Parameters.director.sym
        Delta = eta_0 - eta_1_ve

        identity = uw.maths.tensor.rank4_identity(d)
        lambda_mat = sympy.MutableDenseNDimArray.zeros(d, d, d, d)

        for i in range(d):
            for j in range(d):
                for k in range(d):
                    for l in range(d):
                        base_val = 2 * identity[i, j, k, l] * eta_0
                        aniso_correction = (
                            2 * Delta * (
                                (n[i] * n[k] * int(j == l)
                                 + n[j] * n[k] * int(l == i)
                                 + n[i] * n[l] * int(j == k)
                                 + n[j] * n[l] * int(k == i)) / 2
                                - 2 * n[i] * n[j] * n[k] * n[l]
                            )
                        )
                        val = base_val - aniso_correction
                        if hasattr(val, '__getitem__') and not isinstance(val, (sympy.MatrixBase, sympy.NDimArray)):
                            val = sympy.Mul(sympy.S.One, val, evaluate=False)
                        lambda_mat[i, j, k, l] = val

        lambda_mat = uw.maths.tensor.rank4_to_mandel(lambda_mat, d)
        self._c_ve = uw.maths.tensor.mandel_to_rank4(lambda_mat, d)

    def stress(self):
        """Viscoelastic-plastic anisotropic stress for the weak form.

        Matches isotropic VEP pattern: tensor contraction for current strain
        rate, scalar yield-limited viscosity for VE history terms. The tensor
        C(η₁_eff) handles anisotropy; the history uses the same η₁_eff as
        a scalar multiplier (consistent with how isotropic VEP uses
        self.viscosity for both).

        Hybrid path: ``σ = w·σ_BDF + (1-w)·σ_ETD`` with the spatial
        weight from ``self._fault_weight``. Each branch contracts its
        own E_eff with its own C-tensor; the blend lives at the flux
        level so neither integrator's structure is compromised.
        """
        self._build_c_tensor()

        if self._integrator == "hybrid":
            # σ_BDF: BDF flux with yield-clipped C tensor
            edot_eff_bdf = self._e_eff_for("bdf")
            sigma_bdf = self._q_with(self._c_bdf, edot_eff_bdf)
            # σ_ETD: ETD flux with no-yield C tensor
            edot_eff_etd = self._e_eff_for("etd")
            sigma_etd = self._q_with(self._c_etd, edot_eff_etd)
            # Spatial blend
            w = self._fault_weight
            return w * sigma_bdf + (1 - w) * sigma_etd

        # Apply the anisotropic tensor to the effective strain rate
        # (current + VE history): σ = C(η₀_ve, η₁_eff) : ε̇_eff
        # This is the correct VE formula — the tensor handles anisotropy
        # for both current and history contributions uniformly.
        edot_eff = self.E_eff.sym if hasattr(self.E_eff, 'sym') else self.E_eff
        stress = self._q(edot_eff)

        return stress

    def _q_with(self, c, edot):
        """Apply a given rank-4 tensor to a strain rate (helper for
        the hybrid flux that needs to contract two distinct C tensors
        in one ``stress()`` call).
        """
        rank = len(c.shape)
        if rank == 2:
            flux = c * edot
        else:
            flux = sympy.tensorcontraction(
                sympy.tensorcontraction(sympy.tensorproduct(c, edot), (1, 5)),
                (0, 3),
            )
        return sympy.Matrix(flux)

    @property
    def yield_mode(self):
        r"""How to apply yield limiting to the fault-plane viscosity.

        Same options as :class:`ViscoElasticPlasticFlowModel`:
        ``"softmin"`` (default), ``"harmonic"``, ``"min"``.  The
        ``"smooth"`` option was retired (under-clipped by ~50 %); see
        the parent class's :attr:`yield_mode` docstring for details.
        """
        return self._yield_mode

    @yield_mode.setter
    def yield_mode(self, value):
        if value == "smooth":
            raise ValueError(
                "yield_mode='smooth' has been retired — it under-clipped "
                "the yield surface by ~50%. Use 'softmin' instead "
                "(default; close to exact Min with smooth derivatives)."
            )
        if value not in ("min", "harmonic", "softmin"):
            raise ValueError(
                f"yield_mode must be 'min', 'harmonic', or 'softmin', got '{value}'"
            )
        self._yield_mode = value
        self._reset()

    @property
    def yield_softness(self):
        """Regularisation parameter δ for softmin mode."""
        return self._yield_softness

    @yield_softness.setter
    def yield_softness(self, value):
        self._yield_softness = float(value)
        # Keep the constants[] atom in step: this model now shares the isotropic
        # _combine_yield, which reads δ from that atom rather than from the float.
        if getattr(self, "_yield_softness_expr", None) is not None:
            self._yield_softness_expr.sym = sympy.Float(self._yield_softness)
        self._reset()

    @property
    def requires_stress_history(self):
        """Transverse isotropic VEP requires stress history tracking."""
        return True

    @property
    def supports_yield_homotopy(self):
        """This model carries a δ-parameterised yield law — ``solve(homotopy=True)``
        can march it. It shares the isotropic yield envelope (:meth:`_combine_yield`),
        so ``yield_smoother`` applies here too; its ``yield_softness`` setter still
        triggers a rebuild, so a δ step costs a recompile the isotropic models avoid.
        See :meth:`_yield_homotopy_control`."""
        return True

    # Picard, not Newton — as for the isotropic VEP model, the consistent yield
    # tangent over the elastic stress-history block is indefinite.
    _yield_homotopy_tangent = False

    @property
    def plastic_fraction(self):
        r"""Fraction of the fault-plane response that is plastic:
        ``1 - η₁_eff / η₁_ve`` (zero when the yield limit is inactive).

        Only the weak-plane channel is compared — the bulk η₀ is
        structurally non-yieldable. Pre-#463 this was identically zero
        for a yielding fault because ``.viscosity`` returned the bulk
        η₀ (and a misplaced ternary made the ratio unconditional)."""
        if not self.is_viscoplastic:
            return sympy.sympify(0)
        mode = "etd" if self._integrator == "etd" else "bdf"
        _, eta_1_ve = self._eta_for_tensor(mode, apply_yield=False)
        return sympy.Max(0, 1 - self.viscosity / eta_1_ve)


class TransverseIsotropicMaxwellExponentialFlowModel(TransverseIsotropicVEPFlowModel):
    r"""Thin alias: ``TransverseIsotropicVEPFlowModel(integrator='etd', order=1)``.

    .. deprecated:: Phase B
        Use the canonical form ``TransverseIsotropicVEPFlowModel(unknowns,
        integrator='etd', order=1)`` directly. This sibling class
        survives as a thin scaffold for existing scripts; defaults to
        ETD-1 (recommended).
    """

    def __init__(self, unknowns, material_name=None):
        super().__init__(
            unknowns, order=1, integrator="etd",
            material_name=material_name,
        )


class TransverseIsotropicVEPSplitFlowModel(TransverseIsotropicVEPFlowModel):
    r"""**EXPERIMENTAL — DO NOT USE FOR PRODUCTION.**

    Phase D investigation artefact. The σ_∥ enforcement reaches BDF-class
    fidelity (1.21·τ_y vs BDF's 1.04·τ_y at τ_y=0.05) but the velocity
    field overshoots the boundary value and ratchets monotonically over
    cycles to ~21× BDF-1's |u_y|. The fault-tip stress concentrations
    in the PyVista field plot are non-physical for this loading.

    Retained on the branch for reproducibility of the investigation; see
    ``docs/developer/design/EXPONENTIAL_VE_INTEGRATOR.md`` lessons #9 and
    #10 for why this doesn't ship.

    For deep-yield TI fault problems use
    ``TransverseIsotropicVEPFlowModel(integrator='bdf')``.

    --

    Phase D — per-component ``(α_⊥, φ_⊥)/(α_∥, φ_∥)`` ETD-2 for TI VEP.

    The rank-4 modulus splits into two orthogonal projectors:

    .. math::
        C(\eta_0, \eta_\parallel) = 2\eta_0 \, \mathbf{P}_\perp
            + 2\eta_\parallel \, \mathbf{P}_\parallel

    where :math:`\mathbf{P}_\parallel` is the director-aligned projector
    (the ``K`` kernel built in :py:meth:`_build_c_tensor`) and
    :math:`\mathbf{P}_\perp = \mathbf{I}_4 - \mathbf{P}_\parallel`.
    Each branch has its own Maxwell relaxation time:

    .. math::
        \tau_\perp = \eta_0 / \mu, \qquad
        \tau_\parallel = \eta_\parallel^\text{eff} / \mu

    so the analytical exponential factors differ:

    .. math::
        \alpha_k = e^{-\Delta t / \tau_k}, \qquad
        \varphi_k = (1 - \alpha_k) \tau_k / \Delta t

    The split flux integrates each branch independently and sums:

    .. math::
        \sigma^{n+1} = (\alpha_\perp \mathbf{P}_\perp + \alpha_\parallel
            \mathbf{P}_\parallel) : \sigma^*
            + 2[\eta_0(1-\varphi_\perp) \mathbf{P}_\perp
                 + \eta_\parallel^\text{eff}(1-\varphi_\parallel)
                   \mathbf{P}_\parallel] : \dot\varepsilon^{n+1}
            + 2[\eta_0(\varphi_\perp - \alpha_\perp) \mathbf{P}_\perp
                 + \eta_\parallel^\text{eff}(\varphi_\parallel - \alpha_\parallel)
                   \mathbf{P}_\parallel] : \dot\varepsilon^*

    Phase B uses a single lumped ``(α, φ)`` from ``η_∥_eff/μ`` for the
    whole tensor — empirically blows up at tight yield surfaces because
    the matrix branch has no business being yielded. The split scheme
    relaxes each channel on its proper timescale; the analytical floor
    on ``σ_∥`` is then ``≲ τ_y`` by construction.

    Implementation choice: ``α_⊥, φ_⊥`` are the model's own scalar
    ``_exp_coeffs`` (matrix viscosity is fixed and spatially
    uniform — a single per-step scalar is right). ``α_∥, φ_∥`` are
    inlined as sympy expressions of the yield-clipped ``η_∥_eff`` so
    the JIT evaluates them per quadrature point (spatial heterogeneity
    captured automatically). No DDt changes, no solver changes.
    """

    # Default cap on τ_∥/Δt — recommendation 4 from the practical
    # stabilisation strategy. α_∥ ≥ exp(-1/c); c=1 → α_∥ ≥ 0.37
    # (37% of σ* retained each step, matches BDF-style elastic
    # damping). Set to 0 to disable (recovers the un-capped behaviour
    # where boundary motion goes straight into plastic slip).
    _tau_par_cap_factor = 1.0

    def __init__(self, unknowns, material_name=None):
        super().__init__(
            unknowns, order=1, integrator="etd",
            material_name=material_name,
        )

    @property
    def tau_par_cap_factor(self):
        r"""Lower bound ``c`` such that ``τ_∥ ≥ c·Δt`` in the parallel
        branch's exponential factor.

        Caps how aggressively the parallel-branch's elastic memory is
        relaxed during yielding. Without this cap, ``η_∥_eff → 0`` at
        deep yield drives ``α_∥ = exp(-Δt/τ_∥) → 0`` — boundary
        motion goes straight into slip each step with no elastic
        spring-back, ratcheting fault displacement at the BC rate.
        With ``c=1`` (default), ``α_∥ ≥ 1/e``; with ``c=2``,
        ``α_∥ ≥ exp(-0.5)``.

        Set to ``0`` to disable (recovers the explicit-plasticity
        behaviour). The cap applies only to the (α_∥, φ_∥) factors —
        ``C_∥`` keeps the natural yield-clipped η_∥ so ``σ_∥`` still
        sits at the yield surface.
        """
        return self._tau_par_cap_factor

    @tau_par_cap_factor.setter
    def tau_par_cap_factor(self, value):
        self._tau_par_cap_factor = float(value)

    def _update_history_coefficients(self):
        r"""Update ``(α_⊥, φ_⊥)`` only — the matrix branch.

        ``(α_∥, φ_∥)`` are inlined per-quadrature in :py:meth:`stress`.
        Picks ``τ_⊥ = η_0/μ`` (raw matrix viscosity).
        """
        if self._integrator != "etd":
            return super()._update_history_coefficients()
        params = self.Parameters
        # built at order 1 (there is no strain-rate history for the
        # (phi - alpha) E* term): the ETD-1 reduction phi = alpha, as the parallel
        # branch in stress(); the second-order coefficients without that term
        # loaded at half the elastic rate
        self._update_exp_coefficients(
            _etd_maxwell_time(params.shear_viscosity_0, params.shear_modulus),
            first_order=True)

    def _eta_par_eff(self):
        """Yield-clipped ``η_∥_eff`` — same softmin/min/harmonic as parent.

        For ETD the base is the raw ``η_1`` (no VE pre-clip); the yield
        envelope is then applied via the configured yield_mode.
        """
        params = self.Parameters
        eta_par = params.shear_viscosity_1
        if hasattr(eta_par, 'sym'):
            eta_par = eta_par.sym

        if not self.is_viscoplastic or params.yield_stress.sym is sympy.oo:
            return eta_par

        vp_eff = self._plastic_effective_viscosity
        # Same yield envelope as the isotropic models: _combine_yield owns the
        # harmonic / soft-min / hard-Min choice, reads delta from the
        # constants[] atom (so a homotopy can ramp it without a recompile) and
        # honours yield_smoother. Previously inlined here, which pinned this
        # model to the sqrt family and to a baked float delta.
        return self._combine_yield(eta_par, vp_eff)

    def _eta_par_eff_lagged(self):
        """Yield-clipped ``η_∥_eff`` using the **lagged** strain rate
        (``forcing_star``, projected post-solve) instead of the current
        ``E_eff``.

        Same softmin/harmonic/min envelope as :py:meth:`_eta_par_eff`,
        but the plastic estimate ``vp_eff_lag = τ_y/(2|γ̇*|)`` uses the
        *previous step's* fault-plane shear magnitude. This is the
        proper "lag η_∥_eff": elastic regime → η_1_raw (low |γ̇*|);
        yielded regime → ``τ_y/(2|γ̇*|)`` (saturated stress, large rate).
        Using the parent's E_eff-based formula here would couple α_∥
        back into the current Newton iterate, which collapses to a
        1-iteration trivial residual (over-damping). Holding the rate
        fixed at the post-solve value breaks that feedback.
        """
        params = self.Parameters
        DDt = self.Unknowns.DFDt

        eta_par = params.shear_viscosity_1
        if hasattr(eta_par, 'sym'):
            eta_par = eta_par.sym

        if not self.is_viscoplastic or params.yield_stress.sym is sympy.oo:
            return eta_par
        if DDt is None or DDt.forcing_star is None:
            return self._eta_par_eff()  # no history yet — fall back to current

        # Lagged plastic estimate: |γ̇*_∥| from forcing_star + director
        Edot_lag = DDt.forcing_star.sym
        n = params.director.sym
        T_lag = Edot_lag * n
        edot_n_lag = (n.T * T_lag)[0, 0]
        T_sq_lag = (T_lag.T * T_lag)[0, 0]
        gamma_dot_sq_lag = T_sq_lag - edot_n_lag ** 2
        gamma_dot_abs_lag = sympy.sqrt(sympy.Max(gamma_dot_sq_lag, 0))

        # Strip Pint from the ε_min floor (forcing_star is unitless storage)
        edot_min_raw = params.strainrate_inv_II_min.sym
        if hasattr(edot_min_raw, 'magnitude'):
            edot_min_val = float(edot_min_raw.magnitude)
        else:
            try:
                edot_min_val = float(edot_min_raw)
            except (TypeError, ValueError):
                edot_min_val = 1.0e-6

        # the regularisation's shift, as on the current-state path (_eta_par_eff)
        # TODO(BUG): the lagged estimate uses the unfloored yield stress, so it ignores
        # yield_stress_min and the residual-strength rule (#759); see _require_residual_strength.
        tau_y = self._regularised_yield_stress(params.yield_stress)
        tau_y_sym = getattr(tau_y, "sym", tau_y)
        vp_eff_lag = tau_y_sym / (
            2 * (gamma_dot_abs_lag + sympy.Float(edot_min_val))
        )

        # Same yield envelope as the isotropic models: _combine_yield owns the
        # harmonic / soft-min / hard-Min choice, reads delta from the
        # constants[] atom (so a homotopy can ramp it without a recompile) and
        # honours yield_smoother. Previously inlined here, which pinned this
        # model to the sqrt family and to a baked float delta.
        return self._combine_yield(eta_par, vp_eff_lag)

    def _build_split_c_tensors(self, eta_perp, eta_par):
        r"""Build ``C_⊥ = 2·η_⊥·P_⊥`` and ``C_∥ = 2·η_∥·P_∥``.

        Identical loop structure to :py:meth:`_build_c_tensor`, but
        each tensor isolates one projector by zeroing the other
        viscosity coefficient.
        """
        d = self.dim
        n = self.Parameters.director.sym
        identity = uw.maths.tensor.rank4_identity(d)

        c_perp_arr = sympy.MutableDenseNDimArray.zeros(d, d, d, d)
        c_par_arr = sympy.MutableDenseNDimArray.zeros(d, d, d, d)

        for i in range(d):
            for j in range(d):
                for k in range(d):
                    for l in range(d):
                        I_ijkl = identity[i, j, k, l]
                        K_ijkl = (
                            (n[i] * n[k] * int(j == l)
                             + n[j] * n[k] * int(l == i)
                             + n[i] * n[l] * int(j == k)
                             + n[j] * n[l] * int(k == i)) / 2
                            - 2 * n[i] * n[j] * n[k] * n[l]
                        )
                        # 2·η_⊥·P_⊥ = 2·η_⊥·(I - K)
                        v_perp = 2 * eta_perp * (I_ijkl - K_ijkl)
                        # 2·η_∥·P_∥ = 2·η_∥·K
                        v_par = 2 * eta_par * K_ijkl
                        # Same guard as parent _build_c_tensor — sympy
                        # NDimArray.__setitem__ refuses iterable RHS.
                        if hasattr(v_perp, '__getitem__') and not isinstance(
                            v_perp, (sympy.MatrixBase, sympy.NDimArray)
                        ):
                            v_perp = sympy.Mul(sympy.S.One, v_perp, evaluate=False)
                        if hasattr(v_par, '__getitem__') and not isinstance(
                            v_par, (sympy.MatrixBase, sympy.NDimArray)
                        ):
                            v_par = sympy.Mul(sympy.S.One, v_par, evaluate=False)
                        c_perp_arr[i, j, k, l] = v_perp
                        c_par_arr[i, j, k, l] = v_par

        c_perp = uw.maths.tensor.mandel_to_rank4(
            uw.maths.tensor.rank4_to_mandel(c_perp_arr, d), d)
        c_par = uw.maths.tensor.mandel_to_rank4(
            uw.maths.tensor.rank4_to_mandel(c_par_arr, d), d)
        return c_perp, c_par

    def stress(self):
        r"""Per-component ETD-2 flux with **lagged** ``(α_∥, φ_∥)``.

        Each branch's E_eff is built and contracted with its own
        sub-modulus; the two are summed.

        ``α_∥, φ_∥`` are derived from a *lagged* parallel viscosity
        computed from the projected stress and strain-rate histories:

        .. math::
            \eta_\parallel^{\,\mathrm{lag}}
              = \frac{|\sigma^*_\parallel|}
                     {2\,\max(|\dot\varepsilon^*_\parallel|, \dot\varepsilon_\min)}

        where ``|·|_∥`` is the Pythagorean fault-plane shear magnitude
        (same pattern as :py:meth:`_plastic_effective_viscosity`). This
        sits naturally on the yield surface during yielding (because
        ``|σ^*_∥|`` saturates near ``τ_y`` while ``|ε̇^*_∥|`` is large)
        and tracks the elastic VE response otherwise. Critically the
        expression depends only on previous-step storage — no
        plasticity-clip recursion through ``E_eff`` — keeping the JIT
        codegen tree shallow.

        The C_∥ sub-modulus still uses the **current** yield-clipped
        ``η_∥_eff`` (preserves Newton's nonlinear plasticity Jacobian
        through the multiplicative response weights).
        """
        params = self.Parameters
        DDt = self.Unknowns.DFDt
        E = self.Unknowns.E

        # Matrix branch: the model's scalar (α_⊥, φ_⊥)
        alpha_perp = self._exp_alpha
        one_minus_phi_perp = self._exp_one_minus_phi
        phi_minus_alpha_perp = self._exp_phi_minus_alpha
        eta_perp = params.shear_viscosity_0
        eta_perp_sym = eta_perp.sym

        # Histories
        sigma_star = DDt.psi_star[0].sym
        if DDt.forcing_star is not None:
            edot_star = DDt.forcing_star.sym
        else:
            edot_star = sympy.zeros(*E.shape)

        # ── Lagged η_∥_eff via parent's softmin envelope, evaluated
        # against forcing_star (previous-step ε̇) instead of E_eff
        # (current Newton iterate). Breaks the per-quad-split's
        # 1-iteration trivial-Newton failure mode.
        eta_par_lag_chain = self._eta_par_eff_lagged()
        if hasattr(eta_par_lag_chain, 'sym'):
            eta_par_lagged = eta_par_lag_chain.sym
        else:
            eta_par_lagged = eta_par_lag_chain

        mu_sym = params.shear_modulus.sym
        dt_sym = params.dt_elastic.sym if hasattr(params.dt_elastic, 'sym') else params.dt_elastic
        # x_par = Δt/τ_∥ — natural value (no cap)
        tau_par_natural = eta_par_lagged / mu_sym
        x_par_natural = dt_sym / tau_par_natural
        # Soft cap on x_par: x_eff = (1 - exp(-c·x))/c
        # • x → 0:    x_eff → x          (elastic, no cap)
        # • x → ∞:    x_eff → 1/c        (capped → α_∥ ≥ exp(-1/c))
        # • smooth derivatives everywhere; pre-evaluates to a finite
        #   scalar at codegen-time defaults (dt=∞, μ=∞, η=Pint) where
        #   x_natural = oo, exp(-c·oo) = 0, x_eff = 1/c — avoids the
        #   oo-vs-Pint dimensional clash that breaks sympy.Max/+ caps.
        # Equivalent to capping τ_∥ ≥ c·Δt (recommendation #4).
        if self._tau_par_cap_factor > 0.0:
            c = sympy.Float(self._tau_par_cap_factor)
            # (1 - e^-cx)/c with expm1: as 1 - exp it lost its digits as x -> 0
            # and was zero below x ~ 1e-16, with the branch's elastic increment
            from sympy.codegen.cfunctions import expm1
            x_par = -expm1(-c * x_par_natural) / c
        else:
            x_par = x_par_natural
        alpha_par = sympy.exp(-x_par)
        # 1-φ_∥ and φ_∥-α_∥ formed without the cancellation of the differences
        # as x_∥ -> 0 (the elastic limit)
        # the model is built at order 1 (no strain-rate history): the ETD-1
        # step phi = alpha, as the matrix branch
        from sympy.codegen.cfunctions import expm1
        one_minus_phi_par = -expm1(-x_par)
        phi_minus_alpha_par = sympy.Integer(0)

        # C_∥ uses the natural lagged η (no cap) — preserves the
        # σ_∥ ≈ τ_y enforcement on the yield surface. The cap only
        # tames the elastic-memory factor (α_∥, φ_∥) so the parallel
        # branch retains some spring-back instead of fully releasing
        # in one step. Recovers BDF-style behaviour where boundary
        # motion is partly absorbed by elastic accumulation rather
        # than dumped entirely into slip.
        eta_par_current = eta_par_lagged

        # Build the split sub-moduli with the lagged η_∥
        c_perp, c_par = self._build_split_c_tensors(eta_perp_sym, eta_par_current)

        # E_eff_⊥ = (1-φ_⊥)·ε̇ + α_⊥/(2η_⊥)·σ* + (φ_⊥-α_⊥)·ε̇*
        e_eff_perp = (
            one_minus_phi_perp * E
            + (alpha_perp / (2 * eta_perp)) * sigma_star
            + phi_minus_alpha_perp * edot_star
        )
        # E_eff_∥ uses lagged α_∥, φ_∥ but current η_∥_eff in the
        # σ*-projection denominator (so the projected history reads
        # off the same modulus the next step's flux is built on).
        e_eff_par = (
            one_minus_phi_par * E
            + (alpha_par / (2 * eta_par_current)) * sigma_star
            + phi_minus_alpha_par * edot_star
        )

        def _contract(c, x):
            if len(c.shape) == 2:
                return sympy.Matrix(c * x)
            return sympy.Matrix(sympy.tensorcontraction(
                sympy.tensorcontraction(sympy.tensorproduct(c, x), (1, 5)),
                (0, 3),
            ))

        return _contract(c_perp, e_eff_perp) + _contract(c_par, e_eff_par)


class MultiMaterialConstitutiveModel(Constitutive_Model):
    r"""
    Multi-material constitutive model using level-set weighted flux averaging.

    Mathematical Foundation:

    .. math::

        \mathbf{f}_{\text{composite}}(\mathbf{x}) = \sum_{i=1}^{N}
        \phi_i(\mathbf{x}) \cdot \mathbf{f}_i(\mathbf{x})

    Critical Architecture:

    - Solver owns Unknowns (including :math:`D\mathbf{F}/Dt` stress history)
    - All constituent models share solver's Unknowns
    - Composite flux becomes stress history for all materials

    Viscoelastic constituents
    -------------------------
    The stress history stores the composite stress
    :math:`\sigma^* = \sum_i \phi_i \sigma_i^*`, which inside material :math:`i`
    is that material's own stress. Each constituent advances it with its own
    law, its own integrator and its own coefficients (the BDF weights, or the
    exponential :math:`\alpha, \varphi` from its own Maxwell time), so any mix of
    viscous, viscoelastic(-plastic) and transversely isotropic constituents,
    BDF or exponential, first or second order, is the same set of Maxwell laws
    each integrated where it applies. The composite forwards the elastic
    timestep and the history hooks to every constituent; the history is
    allocated at the highest order any constituent asks for, with every slot
    (a forcing history) any of them asks for. Refused: a constituent that
    stores something other than the stress (``stress_history='log_conformation'``)
    and constituents whose history requests contradict each other.
    Across the interface the history is the projection of a stress that jumps,
    so it is smeared over about a cell there.
    """

    def __init__(
        self,
        unknowns,
        material_swarmVariable: IndexSwarmVariable,
        constitutive_models: list,
        normalize_levelsets: bool = False,
    ):
        r"""
        Parameters
        ----------
        unknowns : UnknownSet
            The solver's authoritative unknowns (:math:`\mathbf{u}`,
            :math:`D\mathbf{F}/Dt`, :math:`D\mathbf{u}/Dt`).
        material_swarmVariable : IndexSwarmVariable
            Index variable tracking material distribution on particles.
        constitutive_models : list of Constitutive_Model
            Pre-configured constitutive models for each material.
        normalize_levelsets : bool, optional
            Whether to normalize level-set functions to enforce partition of unity.
            Set to True if IndexSwarmVariable does not maintain partition of unity.
            Default: False (assumes IndexSwarmVariable maintains partition of unity)
        """
        # Constituents that share a parameter name (every ViscousFlowModel
        # calls its viscosity \eta) rely on the constants manifest keeping their
        # constants[] slots distinct (by object, ordered by creation); see
        # utilities/_jitextension.py and tests/test_0103_jit_rampable_constants.py.
        # Validate compatibility before initialization
        self._validate_model_compatibility(constitutive_models)

        self._material_var = material_swarmVariable
        self._constitutive_models = constitutive_models
        self._normalize_levelsets = normalize_levelsets

        # Ensure model count matches material indices
        if len(constitutive_models) != material_swarmVariable.indices:
            raise ValueError(
                f"Model count ({len(constitutive_models)}) must match "
                f"material indices ({material_swarmVariable.indices})"
            )

        # CRITICAL: Share solver's unknowns with all constituent models
        self._setup_shared_unknowns(constitutive_models, unknowns)

        # Composite model doesn't have its own material_name - constituents do
        super().__init__(unknowns, material_name=None)

    class _Parameters(_ParameterBase):
        """The composite has no material parameters: each constituent carries its
        own. It exposes the elastic timestep, which the solver sets once per step
        and every viscoelastic constituent integrates over, and passes the
        solver reference on to every constituent, so that a change to any
        constituent's parameters rebuilds the solver's functions."""

        def __init__(inner_self, _owning_model):
            inner_self._owning_model = _owning_model

        @property
        def dt_elastic(inner_self):
            """The elastic timestep the viscoelastic constituents share."""
            constituents = inner_self._owning_model._viscoelastic_constituents()
            if not constituents:
                raise AttributeError("no constituent of this multi-material model is viscoelastic")
            return constituents[0].Parameters.dt_elastic

        @dt_elastic.setter
        def dt_elastic(inner_self, value):
            for constituent in inner_self._owning_model._viscoelastic_constituents():
                constituent.Parameters.dt_elastic = value

        @property
        def _solver(inner_self):
            return inner_self._solver_reference

        @_solver.setter
        def _solver(inner_self, solver):
            inner_self._solver_reference = solver
            for constituent in inner_self._owning_model._constitutive_models:
                constituent.Parameters._solver = solver

    def _setup_shared_unknowns(self, constitutive_models, unknowns):
        """
        Ensure all constituent models share the solver's authoritative unknowns.
        This is critical for proper stress history management.
        """
        for i, model in enumerate(constitutive_models):
            # Share solver's unknowns - this gives access to composite D(F)/Dt history
            model.Unknowns = unknowns

            # Validation: Ensure sharing worked correctly
            assert model.Unknowns is unknowns, f"Model {i} failed to share unknowns - memory issue?"

            # For elastic models, verify DFDt access
            if hasattr(model, "_stress_star"):
                assert hasattr(
                    unknowns, "DFDt"
                ), f"Model {i} needs stress history but DFDt not available"

    def _validate_model_compatibility(self, models: list) -> bool:
        """
        Ensure all constituent models are compatible for flux averaging.

        Checks:
        - Same u_dim (scalar vs vector problem compatibility)
        - Same spatial dimension (2D/3D consistency)
        - Compatible flux tensor shapes
        - All models properly initialized
        - A stress history, if any, stores the stress: the averaged flux is a
          stress, so a constituent that stores another quantity (the
          log-conformation) cannot share it. Mixed integrators and orders are
          allowed (see the class docstring); contradictory history requests are
          refused when the history is created (:attr:`stress_history_ddt_kwargs`).
        """
        if not models:
            raise ValueError("At least one constitutive model required")

        reference_model = models[0]
        reference_u_dim = reference_model.u_dim
        reference_dim = reference_model.dim

        for i, model in enumerate(models):
            if model.u_dim != reference_u_dim:
                raise ValueError(f"Model {i} has u_dim={model.u_dim}, expected {reference_u_dim}")
            if model.dim != reference_dim:
                raise ValueError(f"Model {i} has dim={model.dim}, expected {reference_dim}")
            # Validate model is properly initialized
            if not hasattr(model, "Unknowns"):
                raise ValueError(f"Model {i} is not properly initialized")

        if any(getattr(m, "_stress_history", "stress") != "stress" for m in models):
            raise NotImplementedError(
                "the multi-material model stores its averaged flux as a stress; a constituent "
                "with stress_history='log_conformation' cannot share that history")

        return True

    def _material_indicator(self, i):
        """Material ``i``'s indicator, the weight of its flux in
        :meth:`_level_set_weighted` (normalised when the level sets are). The same
        object on every call, so a constituent's mask is compared by identity.

        The cache holds expressions in the level-set variable's symbols, whose
        values are read from the field at assembly, so a level-set update (new
        values) leaves it valid. It is rebuilt when the variable, its number of
        materials or the normalisation changes."""
        key = (id(self._material_var), self._material_var.indices,
               bool(self._normalize_levelsets))
        cache = getattr(self, "_material_indicators", None)
        if cache is None or cache[0] != key:
            phi = [self._material_var.sym[j] for j in range(self._material_var.indices)]
            if self._normalize_levelsets:
                total = sum(phi)
                phi = [p / total for p in phi]
            cache = self._material_indicators = (key, phi)
        return cache[1][i]

    def _coupled_field_requests(self, material_indicator=None):
        """The constituents' coupled-field requests. A constituent's yield-law
        regularisation that states no mask takes its material's indicator (the same
        level set that weights its flux), so a neighbouring material's strain rate
        does not enter its field."""
        requests = []
        for i, model in enumerate(self._constitutive_models):
            reg = getattr(getattr(model, "Parameters", None), "plastic_regularisation", None)
            if reg is None:
                continue
            fraction = self._material_indicator(i)
            requests.extend(model._coupled_field_requests(material_indicator=fraction))
        return requests
    # ----- the stress-history interface, forwarded to the constituents -----

    def _viscoelastic_constituents(self):
        """The constituents that integrate a stress history."""
        return [m for m in self._constitutive_models if m.requires_stress_history]

    @property
    def requires_stress_history(self):
        """True when any constituent integrates a stress history."""
        return bool(self._viscoelastic_constituents())

    @property
    def order(self):
        """The history order: the highest any constituent asks for (0 when none
        integrates a history)."""
        return max((m.order for m in self._viscoelastic_constituents()), default=0)

    @order.setter
    def order(self, value):
        """The solver passes the order of a history it already holds. Each
        constituent keeps its own order: a history of at least the highest of
        them serves every one (a lower-order constituent reads its extra levels
        with zero weight), and one of lower order cannot serve them all."""
        if value < self.order:
            raise ValueError(
                f"the stress history has order {value}, but a constituent of the "
                f"multi-material model integrates at order {self.order}; create the "
                f"history at that order or lower the constituent's order")

    @property
    def effective_order(self):
        """The highest order any constituent is integrating at this step. The
        solver rebuilds its functions when this changes, so it must follow the
        start-up ramp of the highest-order constituent; the lowest would hide
        it behind a first-order one."""
        return max((m.effective_order for m in self._viscoelastic_constituents()), default=0)

    @property
    def stress_history_ddt_kwargs(self):
        """Every history slot any constituent asks for; contradictory requests
        (one constituent asking for a slot another refuses) are an error."""
        kwargs = {}
        for constituent in self._constitutive_models:
            for key, value in constituent.stress_history_ddt_kwargs.items():
                if key in kwargs and kwargs[key] != value:
                    raise ValueError(
                        f"constituents of the multi-material model ask the stress history for "
                        f"{key}={kwargs[key]!r} and {key}={value!r}; one history cannot be both")
                kwargs[key] = value
        return kwargs

    def _update_history_coefficients(self):
        """Pre-solve: each constituent refreshes its own integrator coefficients."""
        for constituent in self._constitutive_models:
            constituent._update_history_coefficients()

    def _update_history_post_solve(self):
        """Post-solve: each constituent stores its own integrator state. The
        forcing history (ETD-2) is the strain rate, the same for every
        constituent, so a second second-order constituent rewrites the same
        values."""
        for constituent in self._constitutive_models:
            constituent._update_history_post_solve()

    @property
    def _solver_is_setup(self):
        """Set up only while every constituent is: a change to any constituent's
        parameters must rebuild what the solver compiled from the composite."""
        return self._composite_is_setup and all(
            m._solver_is_setup for m in self._constitutive_models)

    @_solver_is_setup.setter
    def _solver_is_setup(self, value):
        self._composite_is_setup = value
        for constituent in self._constitutive_models:
            constituent._solver_is_setup = value

    def _level_set_weighted(self, constituent_flux):
        r""":math:`\sum_i \phi_i\, f_i` over the constituents, with
        :math:`f_i` = ``constituent_flux(model_i)`` and the level sets
        normalised to a partition of unity when asked for."""
        weights = [self._material_var.sym[i] for i in range(self._material_var.indices)]
        if self._normalize_levelsets:
            total_levelset = sum(weights)
            weights = [w / total_levelset for w in weights]

        fluxes = [constituent_flux(m) for m in self._constitutive_models]
        combined_flux = sympy.Matrix.zeros(*fluxes[0].shape)
        for weight, flux in zip(weights, fluxes):
            combined_flux += weight * flux
        return combined_flux

    @property
    def flux(self):
        r"""
        Compute level-set weighted average of constituent model fluxes.

        CRITICAL: This composite flux becomes the stress history that
        all constituent models (including elastic ones) will read via
        ``DFDt.psi_star[0]`` in the next time step.
        """
        return self._level_set_weighted(lambda m: m.flux)

    @property
    def history_flux(self):
        r"""The stress the history carries: the level-set average of each
        constituent's own history stress (its flux without any solvent part,
        see :attr:`ViscoElasticPlasticFlowModel.history_flux`), or its flux
        when it has none."""
        def history_part(constituent):
            part = getattr(constituent, "history_flux", None)
            return constituent.flux if part is None else part

        return self._level_set_weighted(history_part)

    @property
    def K(self):
        r"""
        Effective stiffness using level-set weighted harmonic average.

        For composite materials, harmonic averaging gives the correct effective
        stiffness for preconditioning: $1/K_{eff} = \sum(\phi_i / K_i) / \sum(\phi_i)$
        """
        # Harmonic average: 1/K_eff = sum(phi_i / K_i) / sum(phi_i)
        combined_inv_K = sympy.sympify(0)

        if self._normalize_levelsets:
            # Compute normalization factor to ensure partition of unity
            total_levelset = sum(
                self._material_var.sym[i] for i in range(self._material_var.indices)
            )

            for i in range(self._material_var.indices):
                # Get normalized level-set function for material i
                material_fraction = self._material_var.sym[i] / total_levelset

                # Get stiffness from constituent model i
                model_K = self._constitutive_models[i].K

                # Add weighted contribution to inverse stiffness
                combined_inv_K += material_fraction / model_K
        else:
            # Use level-sets directly (assuming they already maintain partition of unity)
            for i in range(self._material_var.indices):
                # Get stiffness from constituent model i
                model_K = self._constitutive_models[i].K

                # Add weighted contribution using level-set directly
                combined_inv_K += self._material_var.sym[i] / model_K

        # Return harmonic average
        return 1 / combined_inv_K



# The solid-mechanics laws (written in strain, for the displacement-form
# elasticity solvers) are a family of their own, kept apart from the flow laws
# above: uw.constitutive_models.solid. Imported last, as it builds on the base
# classes defined here.
from underworld3 import _solid_laws as solid  # noqa: E402
