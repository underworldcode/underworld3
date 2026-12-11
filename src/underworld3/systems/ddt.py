r"""
Time derivative approximations for transient problems.

This module provides classes for computing time derivatives (D/Dt) using
various numerical schemes. These are used within solvers to discretize the
time dimension of PDEs.

All DDt classes share a common interface:

- ``update(dt, ...)`` — alias for ``update_pre_solve``
- ``update_pre_solve(dt, ...)`` — called before the PDE solve
- ``update_post_solve(dt, ...)`` — called after the PDE solve
- ``bdf(order)`` — backward differentiation formula (returns Δψ, divide by Δt for rate)
- ``adams_moulton_flux(order)`` — weighted flux for implicit integration

**Symbolic** -- Pure symbolic history, no mesh storage. Used for flux
tracking in SNES_Diffusion where the flux expression is a SymPy tree.

**Eulerian** -- Fixed-grid time derivative with optional grid-based
advection. When ``V_fn`` is provided, ``update_pre_solve`` applies an
explicit advection correction so that ``bdf()`` approximates the full
material derivative.

**SemiLagrangian** -- Characteristic-based D/Dt via departure points.
Traces backward along velocity field to sample upstream values.
Unconditionally stable for advection (no CFL constraint).

**Lagrangian** -- Full particle-following D/Dt. Creates and manages
its own swarm, advected during ``update_post_solve``.

**Lagrangian_Swarm** -- Specialized swarm-based Lagrangian using a
user-provided swarm. Swarm advection is the user's responsibility.

Notes
-----
The choice of time derivative scheme affects accuracy, stability, and
computational cost:

- **Eulerian**: Fixed grid, simple, best for weak-to-moderate advection
  or purely diffusive problems (e.g. Richards equation with no transport).
- **Eulerian (with V_fn)**: Adds explicit advection correction — subject
  to CFL but suitable when velocity is moderate.
- **Semi-Lagrangian**: Best for advection-dominated problems (high Péclet).
  Unconditionally stable but breaks down when v → 0.
- **Lagrangian**: Tracks material properties without numerical diffusion.
  Best for purely advected quantities (e.g. composition).

See Also
--------
underworld3.systems.solvers : PDE solvers using these time derivatives.
"""

import math
import warnings

import sympy
from sympy import sympify
import numpy as np

from dataclasses import dataclass, field
from typing import Any, Optional, Callable, Union

import underworld3 as uw
from underworld3 import VarType

import underworld3.timing as timing
from underworld3.utilities._api_tools import uw_object
from underworld3.utilities.unit_aware_array import UnitAwareArray
from underworld3.utilities.unit_aware_array import _to_nondim_ndarray
from underworld3.discretisation.discretisation_mesh_variables import (
    _evaluated_in_storage_layout, _storage_components)
from underworld3.checkpoint.state import SnapshottableState
from underworld3.discretisation.remesh import RemeshPolicy, remap_var_set

from petsc4py import PETSc


# ----- Snapshot state dataclasses for DDt flavors -----
#
# Per the design note's "General serialisation contract" section, each
# DDt class exposes a derived State dataclass via ``.state``. The
# private ``_dt_history`` / ``_history_initialised`` / etc. remain the
# authoritative store; the dataclass is built on read and unpacked on
# write. See ``src/underworld3/checkpoint/state.py``.
#
# PR 3 retrofits the Symbolic class. PR 4 will extend the pattern to
# Eulerian, SemiLagrangian, Lagrangian, and Lagrangian_Swarm — each has
# the same dt_history / history_initialised / n_solves_completed / dt
# core plus a flavor-specific psi_star shape.


@dataclass
class _DDtCoreState(SnapshottableState):
    """Common evolution-tracking fields shared by every DDt flavor.

    Each concrete flavor extends this with its own psi_star
    representation (sympy expressions for Symbolic; mesh-variable
    names for Eulerian / SemiLagrangian; swarm-variable names for
    Lagrangian / Lagrangian_Swarm). The actual variable DOF / particle
    data lives in the mesh-variable or swarm-variable path of the
    snapshot — these State dataclasses carry only the metadata needed
    to re-bind on restore.
    """

    _schema_version: int = 1
    dt_history: list = field(default_factory=list)
    history_initialised: bool = False
    n_solves_completed: int = 0
    dt: Any = None
    # the characteristic trace this history samples from, when it has one:
    # which recorded velocity levels are valid decides the mid-time velocity
    # of the next trace-back (see CharacteristicTrace._step_state). A plain
    # record rather than a nested dataclass because the disk snapshot writes
    # this state field by field, and a dict is a field it can write. Added
    # with a default, so states written before it still load (schema 1 kept).
    characteristics: Any = None


@dataclass
class DDtSymbolicState(_DDtCoreState):
    """Snapshot of a :class:`Symbolic` DDt instance's evolution state.

    ``Symbolic`` is the pure-symbolic flavor — ``psi_star`` history
    slots hold symbolic matrices whose containers are copied, but whose live
    UWexpression atoms are retained by reference. This supports in-memory
    backstepping, not isolation from subsequent changes to those atoms.
    These references cannot be transported through disk snapshots; symbolic
    history is currently skipped there. Reconstructing symbolic forms from
    the solver would be needed for a general disk-restart guarantee.
    """

    psi_star: list = field(default_factory=list)

    def __deepcopy__(self, memo):
        """Copy history containers without reconstructing symbolic atoms.

        SymPy matrices are value containers but their expression atoms include
        UWexpression objects whose identity binds them to live parameter and
        coefficient registries. Generic ``copy.deepcopy`` reconstructs those
        Symbol subclasses without their wrapped value, producing invalid atoms
        after snapshot restore. Matrix ``copy()`` keeps the immutable symbolic
        atoms while separating the mutable history list and matrices.
        """
        import copy

        duplicate = type(self)(
            _schema_version=self._schema_version,
            dt_history=copy.deepcopy(self.dt_history, memo),
            history_initialised=self.history_initialised,
            n_solves_completed=self.n_solves_completed,
            dt=copy.deepcopy(self.dt, memo),
            psi_star=[value.copy() for value in self.psi_star],
        )
        memo[id(self)] = duplicate
        return duplicate



@dataclass
class DDtEulerianState(_DDtCoreState):
    """Snapshot of an :class:`Eulerian` DDt instance.

    ``psi_star`` is a list of :class:`MeshVariable` objects; their
    DOF arrays travel via the mesh-variable snapshot path. This State
    only records the variable names for restore-side verification
    that the binding still holds.
    """

    psi_star_var_names: list[str] = field(default_factory=list)


@dataclass
class DDtSemiLagrangianState(_DDtCoreState):
    """Snapshot of a :class:`SemiLagrangian` DDt instance.

    Like :class:`DDtEulerianState`, plus an optional ``forcing_star``
    variable (when ``with_forcing_history=True``) used by ETD-2
    integration of the Maxwell relaxation operator.
    """

    psi_star_var_names: list[str] = field(default_factory=list)
    forcing_star_var_name: Optional[str] = None
    with_forcing_history: bool = False


@dataclass
class DDtIntegrationPointState(_DDtCoreState):
    """Snapshot of an :class:`IntegrationPointSemiLagrangian` instance: the
    point-value slots and their nodal snapshots are mesh variables captured
    by name; this carries the bookkeeping."""
    psi_star_var_names: list[str] = field(default_factory=list)
    psi_snap_var_names: list[str] = field(default_factory=list)
    with_forcing_history: bool = False
    history_committed: bool = False


@dataclass
class DDtForwardState(_DDtCoreState):
    """Snapshot of a :class:`ForwardSemiLagrangian` instance: the fitted
    field and the launch values are mesh variables captured by name."""
    psi_star_var_names: list[str] = field(default_factory=list)
    launch_var_name: str = ""


@dataclass
class DDtLagrangianState(_DDtCoreState):
    """Snapshot of a :class:`Lagrangian` DDt instance.

    ``psi_star`` is a list of :class:`SwarmVariable` objects on this
    DDt's internal swarm. Their data travels via the swarm-variable
    snapshot path.
    """

    psi_star_var_names: list[str] = field(default_factory=list)


@dataclass
class DDtLagrangianSwarmState(_DDtCoreState):
    """Snapshot of a :class:`Lagrangian_Swarm` DDt instance.

    Same shape as :class:`DDtLagrangianState`; the difference is
    operational (Lagrangian creates its own swarm, Lagrangian_Swarm
    uses a user-provided one) rather than state-shaped.
    """

    psi_star_var_names: list[str] = field(default_factory=list)


def _as_float(value):
    """A plain, NON-DIMENSIONAL float from a number, a Pint quantity or a UWQuantity.

    A quantity is scaled by the active model's reference scales (#701: taking
    its magnitude gave the kernels a dimensional timestep); without reference
    scales it is its SI value (100 kyr is 3.15576e12 s), which is what
    non-dimensionalisation returns there (#1325).
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if hasattr(value, "magnitude") or hasattr(value, "dimensionality"):
        if hasattr(value, "dimensionality") and not value.dimensionality:
            # a ratio such as (600 kyr) / (20 Myr) is dimensionless but not
            # reduced: its magnitude is 30 in kyr/Myr, 0.03 once reduced
            pint_value = getattr(value, "_pint_qty", value)
            if hasattr(pint_value, "to"):
                return float(pint_value.to("dimensionless").magnitude)
        nd = uw.non_dimensionalise(value)
        if hasattr(nd, "magnitude"):
            return float(nd.magnitude)
        return float(nd)
    if hasattr(value, "value"):
        return float(value.value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _step_ratio(dt, dt_previous):
    r"""The ratio :math:`\Delta t / \Delta t_{n-1}` of a step to the one before,
    rationalised (``nsimplify``) so that equal steps give exactly 1 and the
    equal-step weights to the last bit; 1 when either length is unknown or
    symbolic."""
    current, previous = _as_float(dt), _as_float(dt_previous)
    if current is None or previous is None or previous == 0.0:
        return sympy.Integer(1)
    return sympy.nsimplify(abs(current) / abs(previous), rational=True)


def _history_shape(psi_fn, vtype):
    """The ``num_components`` a history store is built with. A MATRIX variable
    takes its shape from the caller (``MeshVariable(name, mesh, (rows, cols),
    vtype=MATRIX)``); every other type derives it from the mesh. So a MATRIX
    history passes the shape of the field it tracks, which was left out and
    made the store's constructor fail on ``None`` (#995)."""
    if vtype == uw.VarType.MATRIX:
        return tuple(sympy.Matrix(psi_fn).shape)
    return None


def _history_units(psi_fn, units=None):
    """The units a history's stores are built with: ``units`` when given (a
    solver knows what its history carries), else those of ``psi_fn``; ``None``
    outside a model with reference quantities. The stores hold non-dimensional
    values in ``.data`` whatever the units; the units only say what ``.array``
    and ``evaluate`` read back as."""
    if not uw.get_default_model().has_units():
        return None
    return units if units is not None else uw.get_units(psi_fn)


def _history_evaluate(*args, **kwargs):
    """``uw.function.evaluate`` for the solver's own history. Not a user query,
    so the user-facing units refusals (far points, mixed units, unset
    dimensional defaults) stand aside; every rank enters it alike."""
    from underworld3.function.functions_unit_system import _internal_resampling
    with _internal_resampling():
        return uw.function.evaluate(*args, **kwargs)


def _history_global_evaluate(*args, **kwargs):
    """``uw.function.global_evaluate`` for the solver's own history (see
    ``_history_evaluate``). Collective, entered on every rank."""
    from underworld3.function.functions_unit_system import _internal_resampling
    with _internal_resampling():
        return uw.function.global_evaluate(*args, **kwargs)


def _write_evaluated(var, values):
    """Write an evaluation of a store's quantity into the store.

    It is written column by column into ``.data``, the store's non-dimensional
    storage, whatever units the store is built with.
    """
    stored = _evaluated_in_storage_layout(var, values)
    for (i, j) in _storage_components(var.vtype, tuple(var.sym.shape)):
        column = var._data_layout(i, j)
        var.data[:, column] = stored[:, column]


def _bdf_coefficients(order, dt_current, dt_history):
    r"""Compute BDF coefficients, handling variable timesteps.

    For uniform timesteps the classical BDF-k coefficients are returned
    as exact ``sympy.Rational`` values.  When the timestep ratio differs
    from unity the variable-step BDF-2 formula is used (BDF-3 falls back
    to variable-step BDF-2 when the ratio exceeds 5 %).

    Parameters
    ----------
    order : int
        BDF order (1, 2, or 3).
    dt_current : float or None
        Current timestep :math:`\Delta t_n`.
    dt_history : list
        Previous timesteps ``[dt_{n-1}, dt_{n-2}, ...]``.

    Returns
    -------
    list of sympy.Basic
        Coefficients ``[c0, c1, c2, ...]`` such that

        .. math::

            \Delta\psi_{\mathrm{BDF}} = c_0\,\psi^{n+1}
                + c_1\,\psi^n + c_2\,\psi^{n-1} + \cdots

    Notes
    -----
    **BDF-1** (backward Euler) always returns ``[1, -1]``.

    **BDF-2** with variable step uses
    :math:`r = \Delta t_n / \Delta t_{n-1}`:

    .. math::

        c_0 = \frac{1+2r}{1+r}, \quad
        c_1 = -(1+r), \quad
        c_2 = \frac{r^2}{1+r}

    which reduces to :math:`[3/2,\;-2,\;1/2]` when :math:`r=1`.

    **BDF-3** uses the constant-step formula when all ratios are within
    5 % of unity; otherwise it falls back to variable-step BDF-2.
    """
    if order <= 1:
        return [sympy.Integer(1), sympy.Integer(-1)]

    dt_n = _as_float(dt_current)
    dt_nm1 = (
        _as_float(dt_history[0])
        if len(dt_history) > 0 and dt_history[0] is not None
        else None
    )

    if order == 2:
        if dt_n is not None and dt_nm1 is not None and dt_nm1 > 0:
            r = dt_n / dt_nm1
            if abs(r - 1.0) < 1e-12:
                # Exactly constant dt — use exact rationals
                return [
                    sympy.Rational(3, 2),
                    sympy.Integer(-2),
                    sympy.Rational(1, 2),
                ]
            else:
                # Variable dt
                return [
                    sympy.sympify((1 + 2 * r) / (1 + r)),
                    sympy.sympify(-(1 + r)),
                    sympy.sympify(r**2 / (1 + r)),
                ]
        else:
            # No usable history — constant-dt fallback
            return [
                sympy.Rational(3, 2),
                sympy.Integer(-2),
                sympy.Rational(1, 2),
            ]

    # order >= 3
    dt_nm2 = (
        _as_float(dt_history[1])
        if len(dt_history) > 1 and dt_history[1] is not None
        else None
    )
    if (
        dt_n is not None
        and dt_nm1 is not None
        and dt_nm2 is not None
        and dt_nm1 > 0
        and dt_nm2 > 0
    ):
        r1 = dt_n / dt_nm1
        r2 = dt_nm1 / dt_nm2
        if abs(r1 - 1.0) < 0.05 and abs(r2 - 1.0) < 0.05:
            # Approximately constant dt — standard BDF-3
            return [
                sympy.Rational(11, 6),
                sympy.Integer(-3),
                sympy.Rational(3, 2),
                sympy.Rational(-1, 3),
            ]
        else:
            # Variable dt — fall back to BDF-2 with variable coefficients
            return _bdf_coefficients(2, dt_current, dt_history)
    else:
        # Insufficient history — constant-dt BDF-3
        return [
            sympy.Rational(11, 6),
            sympy.Integer(-3),
            sympy.Rational(3, 2),
            sympy.Rational(-1, 3),
        ]


# ============================================================================
# BDF/AM Coefficient Expressions
# ============================================================================
#
# These helpers create UWexpression coefficient objects and build fixed-structure
# symbolic expressions for bdf() and adams_moulton_flux(). The coefficients are
# routed through PETSc's constants[] array by the JIT compiler, so changing
# effective_order or variable dt only requires PetscDSSetConstants() — no
# recompilation.
# ============================================================================

from underworld3.function.expressions import UWexpression as _UWexpression


_SCHEME_NAMES = {"c^{BDF}": "BDF", r"c^{\mathrm{BDF}}": "BDF",
                 "a^{AM}": "Adams-Moulton", r"a^{\mathrm{AM}}": "Adams-Moulton"}


def _create_coefficients(order, prefix, instance_id):
    """Create UWexpression objects for BDF or AM coefficients.

    Parameters
    ----------
    order : int
        Maximum order (number of history terms). Creates order+1 coefficients.
    prefix : str
        LaTeX prefix for display (e.g. "c^{BDF}" or "a^{AM}").
    instance_id : int
        Unique ID to disambiguate coefficients from different DDt instances.

    Returns
    -------
    list of UWexpression
        Coefficient expressions initialised to 0.0.
    """
    coeffs = []
    for i in range(order + 1):
        c = _UWexpression(
            rf"{prefix}_{{{i},{instance_id}}}",
            sym=0.0,
            description=(f"{_SCHEME_NAMES.get(prefix, prefix)} coefficient {i} "
                         f"of history {instance_id}"),
            _unique_name_generation=True,
        )
        coeffs.append(c)
    return coeffs


def _update_bdf_values(coeffs, effective_order, dt, dt_history):
    """Update BDF coefficient UWexpression values for current state.

    Sets active coefficients from _bdf_coefficients() and zeroes the rest.
    """
    values = _bdf_coefficients(effective_order, dt, dt_history)
    for i, v in enumerate(values):
        coeffs[i].sym = float(v)
    for i in range(len(values), len(coeffs)):
        coeffs[i].sym = 0.0


def _update_am_values(coeffs, effective_order, theta=0.5):
    """Update Adams-Moulton coefficient UWexpression values for current state.

    AM coefficients for each order (constant-dt formulas):
    - Order 0: [1]
    - Order 1: [theta, 1-theta]
    - Order 2: [5/12, 8/12, -1/12]
    - Order 3: [9/24, 19/24, -5/24, 1/24]
    """
    # Exact, so the scheme's form prints as it is written: a^AM = 1/2, not
    # 0.5, and 5/12 rather than 0.41666. The JIT sees the same double.
    one = sympy.Integer(1)
    if effective_order <= 0:
        values = [one]
    elif effective_order == 1:
        theta = sympy.nsimplify(theta, rational=True)
        values = [theta, one - theta]
    elif effective_order == 2:
        values = [sympy.Rational(5, 12), sympy.Rational(8, 12), sympy.Rational(-1, 12)]
    elif effective_order >= 3:
        values = [sympy.Rational(9, 24), sympy.Rational(19, 24),
                  sympy.Rational(-5, 24), sympy.Rational(1, 24)]

    for i, v in enumerate(values):
        coeffs[i].sym = v
    for i in range(len(values), len(coeffs)):
        coeffs[i].sym = sympy.Integer(0)


# Below this x = dt/tau the two ETD differences are taken from their series: the
# direct forms lose about eps/x of their digits, the four-term series about x**4.
_ETD_SERIES_X = 1.0e-3


def _etd_one_minus_phi(x):
    r""":math:`1 - \varphi(x) = (x - 1 + e^{-x})/x`, without the cancellation of
    the difference as :math:`x \to 0` (where it is :math:`x/2`). ``x`` is a float
    or a sympy expression (a Maxwell time that varies in space)."""
    if isinstance(x, sympy.Basic) and not x.is_number:
        small = x / 2 - x**2 / 6 + x**3 / 24 - x**4 / 120
        from sympy.codegen.cfunctions import expm1
        return sympy.Piecewise((small, x < _ETD_SERIES_X), ((x + expm1(-x)) / x, True))
    x = float(x)
    if math.isinf(x):
        return 1.0  # the viscous limit, phi = 0
    if x < _ETD_SERIES_X:
        return x / 2 - x**2 / 6 + x**3 / 24 - x**4 / 120
    return (x + math.expm1(-x)) / x


def _etd_phi_minus_alpha(x):
    r""":math:`\varphi(x) - \alpha(x) = (1 - (1 + x)\,e^{-x})/x`, without the
    cancellation as :math:`x \to 0` (where it is :math:`x/2`)."""
    if isinstance(x, sympy.Basic) and not x.is_number:
        small = x / 2 - x**2 / 3 + x**3 / 8 - x**4 / 30
        from sympy.codegen.cfunctions import expm1
        return sympy.Piecewise((small, x < _ETD_SERIES_X),
                               ((-expm1(-x) - x * sympy.exp(-x)) / x, True))
    x = float(x)
    if math.isinf(x):
        return 0.0  # the viscous limit, phi = alpha = 0
    if x < _ETD_SERIES_X:
        return x / 2 - x**2 / 3 + x**3 / 8 - x**4 / 30
    return (-math.expm1(-x) - x * math.exp(-x)) / x


def _create_exp_coefficients(instance_id):
    """Create UWexpression objects for the ETD coefficients of a viscoelastic
    constitutive model: ``[α, φ, 1-φ, φ-α]``.

    ``α`` and ``φ`` render as ``α_exp`` and ``φ_exp`` (with the model's
    instance id appended) so they remain visually distinct from BDF/AM
    coefficients in symbolic output. The two differences are coefficients of
    their own because, formed from ``α`` and ``φ``, they cancel as
    ``Δt/τ → 0`` and lose the elastic increment of the step. The model owns
    them because the Maxwell time they come from is the model's.
    """
    alpha = _UWexpression(
        rf"{{\alpha^{{\mathrm{{exp}}}}_{{[{instance_id}]}}}}",
        sym=0.0,
        description=f"Exp integrator α = exp(-Δt/τ) (constitutive model {instance_id})",
        _unique_name_generation=True,
    )
    phi = _UWexpression(
        rf"{{\varphi^{{\mathrm{{exp}}}}_{{[{instance_id}]}}}}",
        sym=0.0,
        description=f"Exp integrator φ = (1-α)/(Δt/τ) (constitutive model {instance_id})",
        _unique_name_generation=True,
    )
    one_minus_phi = _UWexpression(
        rf"{{\bar{{\varphi}}^{{\mathrm{{exp}}}}_{{[{instance_id}]}}}}",
        sym=1.0,
        description=f"Exp integrator 1-φ, formed without cancellation (constitutive model {instance_id})",
        _unique_name_generation=True,
    )
    phi_minus_alpha = _UWexpression(
        rf"{{\delta^{{\mathrm{{exp}}}}_{{[{instance_id}]}}}}",
        sym=0.0,
        description=f"Exp integrator φ-α, formed without cancellation (constitutive model {instance_id})",
        _unique_name_generation=True,
    )
    return [alpha, phi, one_minus_phi, phi_minus_alpha]


def _update_exp_values(coeffs, dt, tau_eff, dt_symbol=None, first_order=False):
    r"""Update exponential-integrator coefficient values for current state.

    Computes :math:`\alpha = e^{-x}` and :math:`\varphi = (1-\alpha)/x`,
    :math:`x = \Delta t/\tau_\mathrm{eff}`, and the differences
    :math:`1-\varphi` and :math:`\varphi-\alpha` the stress step is built
    from, and stores them in ``coeffs[0..3]``. The viscous limit
    (:math:`x \to \infty`) gives ``α=0, φ=0``; the elastic limit
    (:math:`x \to 0`) gives ``α, φ → 1`` with ``1-φ`` and ``φ-α`` of order
    :math:`x` -- formed directly (expm1, or a series for small ``x``), never as
    differences, so the elastic increment :math:`2\mu\Delta t\,\varphi\,\dot\varepsilon`
    is kept however large the Maxwell time.

    ``first_order`` is the ETD-1 reduction: ``φ = α``, so ``1-φ = 1-α`` and
    ``φ-α = 0``.

    Parameters
    ----------
    coeffs : list of UWexpression
        ``[α, φ, 1-φ, φ-α]`` to update.
    dt : float or None
        Current timestep.
    tau_eff : float, sympy expression or None
        Maxwell relaxation time (η_eff/μ). When None or non-positive,
        defaults to the viscous limit. An expression (a viscosity that varies
        in space) gives symbolic coefficients, evaluated pointwise.
    dt_symbol : expression, optional
        The timestep's own atom, used in the symbolic coefficients so that a
        new step value reaches the kernels as a constant.
    first_order : bool
        Apply the ETD-1 reduction ``φ = α``.
    """
    dt_f = _as_float(dt)
    if (isinstance(tau_eff, sympy.Basic) and not tau_eff.is_number
            and dt_f is not None and dt_f > 0.0):
        # A Maxwell time that varies in space: alpha and phi are fields the
        # kernels evaluate pointwise. The step enters as its own constant atom
        # (dt_symbol), so a change of step updates a constant rather than a
        # number frozen into the compiled kernel. tau <= 0 is the viscous limit
        # there (x -> inf); the floor is the declared vanishing regulariser.
        # phi = (1 - e^-x)/x is written with expm1, which keeps its digits as
        # x -> 0 (the elastic limit) and gives 1/x as x -> inf.
        from sympy.codegen.cfunctions import expm1
        dt_s = dt_symbol if dt_symbol is not None else sympy.Float(dt_f)
        x = dt_s / sympy.Max(tau_eff, uw.maths.functions.vanishing)
        coeffs[0].sym = sympy.exp(-x)
        if first_order:
            coeffs[1].sym = sympy.exp(-x)
            coeffs[2].sym = -expm1(-x)
            coeffs[3].sym = 0.0
        else:
            coeffs[1].sym = -expm1(-x) / x
            coeffs[2].sym = _etd_one_minus_phi(x)
            coeffs[3].sym = _etd_phi_minus_alpha(x)
        return
    tau_f = _as_float(tau_eff)
    if dt_f is None or tau_f is None or tau_f <= 0.0 or dt_f <= 0.0:
        alpha, phi = 0.0, 0.0  # viscous limit
        one_minus_phi, phi_minus_alpha = 1.0, 0.0
        x = None
    else:
        x = dt_f / tau_f
        if x > 50.0:
            alpha = 0.0
            phi = 1.0 / x  # well-defined small phi, exact for large x
            one_minus_phi, phi_minus_alpha = 1.0 - phi, phi
        elif x == 0.0:
            # dt/tau underflowed: the elastic limit itself
            alpha, phi = 1.0, 1.0
            one_minus_phi, phi_minus_alpha = 0.0, 0.0
        else:
            alpha = math.exp(-x)
            phi = -math.expm1(-x) / x
            one_minus_phi = _etd_one_minus_phi(x)
            phi_minus_alpha = _etd_phi_minus_alpha(x)
    if first_order:
        # 1 - alpha, from x itself: alpha rounds to 1 long before 1 - alpha is 0
        one_minus_phi = 1.0 - alpha if x is None else -math.expm1(-x)
        phi, phi_minus_alpha = alpha, 0.0
    coeffs[0].sym = alpha
    coeffs[1].sym = phi
    coeffs[2].sym = one_minus_phi
    coeffs[3].sym = phi_minus_alpha


def _build_weighted_sum(coeffs, psi_fn, psi_star_syms):
    """Build a fixed-structure weighted sum: c0*psi + c1*psi_star[0] + ...

    The symbolic structure includes all terms up to len(coeffs)-1.
    Inactive terms have coefficient=0 and vanish numerically.

    Parameters
    ----------
    coeffs : list of UWexpression
        Coefficient expressions (length = order + 1).
    psi_fn : sympy expression
        Current-time field expression.
    psi_star_syms : list of sympy expressions
        History term symbolic expressions (psi_star[i].sym or psi_star[i]).

    Returns
    -------
    sympy expression
        The weighted sum.
    """
    result = coeffs[0] * psi_fn
    for i in range(len(psi_star_syms)):
        if i + 1 < len(coeffs):
            result = result + coeffs[i + 1] * psi_star_syms[i]
    return result


class _DDtBase(uw_object):
    r"""Shared machinery for the DDt history-manager flavors.

    The five flavors (:class:`Symbolic`, :class:`Eulerian`,
    :class:`SemiLagrangian`, :class:`Lagrangian`,
    :class:`Lagrangian_Swarm`) share the same BDF/Adams-Moulton
    coefficient bookkeeping, effective-order startup ramp,
    fixed-structure ``bdf()`` / ``adams_moulton_flux()`` expressions,
    model registration and snapshot-restore validation. Each flavor owns
    its storage (sympy expressions, mesh variables or swarm variables in
    ``psi_star``) and its ``update_*`` sequencing.

    Deliberate per-flavor divergences are passed explicitly, never
    averaged away:

    - **AM theta**: Symbolic / Eulerian / SemiLagrangian carry a
      user-settable ``theta``; the swarm-based Lagrangian flavors have
      no theta parameter and always use the Crank-Nicolson value 0.5.
    - **History symbols**: Symbolic stores raw sympy matrices in
      ``psi_star``; the storage-backed flavors store variables and
      contribute ``.sym`` (see :meth:`_history_syms`).
    """

    @classmethod
    def describe_class(cls, depth=4):
        """The scheme: its documentation and the arguments that set its
        order and weighting — with no instance."""
        import inspect
        from underworld3.utilities.describe import record
        doc = (cls.__doc__ or "").strip()
        facts = {"scheme": cls.__name__}
        try:
            params = inspect.signature(cls.__init__).parameters
            for key in ("order", "theta"):
                if key in params and params[key].default is not inspect.Parameter.empty:
                    facts[f"default {key}"] = params[key].default
        except (TypeError, ValueError):
            pass        # a class whose signature cannot be inspected reports no defaults
        try:
            from underworld3.utilities.capabilities import guides_for
            linked = guides_for(cls.__name__)
            if linked:
                facts["guides"] = linked
        except Exception:
            pass        # outside a checkout there are no guides to list
        return record("history_family", cls.__name__, doc.split("\n")[0], documentation=doc or None, facts=facts)

    def describe(self, depth=4):
        """What this history is, as data: the scheme (the class), its order,
        its weighting, the field it tracks and the history slots it keeps.
        The method metadata a run record needs to say which time integrator
        a part used."""
        import sympy
        from underworld3.utilities.describe import record, term

        facts = {"scheme": type(self).__name__, "order": getattr(self, "order", None)}
        theta = getattr(self, "theta", None)
        if theta is not None:
            facts["theta"] = theta
        terms = []
        psi = getattr(self, "_psi_fn", None)
        if psi is not None:
            terms.append(term(getattr(self, "_psi_fn_symbol", "psi"), psi,
                              description="the quantity tracked",
                              symbol=getattr(self, "_psi_fn_symbol", None)))
        slots = getattr(self, "psi_star", None) or []
        if slots:
            terms.append({"name": "history", "symbol": getattr(self, "_psi_star_symbol", None),
                          "latex": ", ".join(sympy.latex(s) for s in slots),
                          "text": ", ".join(str(s) for s in slots), "units": None,
                          "description": f"{len(slots)} history slot(s)", "where": []})
        doc = (type(self).__doc__ or "").strip().split("\n")[0]
        return record("history", type(self).__name__, doc, facts=facts, terms=terms)

    def _init_history_tracking(self, order):
        """Deferred-initialisation and variable-dt bookkeeping attributes."""
        # The timestep as a runtime constant of the compiled kernels: every
        # flavour writes it through the ``_dt`` property, so a solver that
        # composes its residual from :meth:`time_derivative` never recompiles
        # when the step changes.
        self._delta_t = _UWexpression(
            rf"\Delta t_{{{self.instance_number}}}", 1.0, "timestep of this history",
            _unique_name_generation=True)
        # History tracking: deferred initialization and effective order
        self._history_initialised = False
        self._n_solves_completed = 0
        # Snapshot substitution in the projection's source (see
        # enable_source_snapshot): every flavour that projects a flux into its
        # own history needs it, not only the semi-Lagrangian one.
        self._psi_snapshot_enabled = False
        self._psi_snapshot = None
        # Set by commit_flux_to_history: the levels are already placed for this
        # step, so a post-solve must not shift or re-record them again.
        self._history_committed = False
        # What the transported quantity is worth where the flow enters. Held on
        # the base so a driver can set it whatever flavour it holds; see the
        # inflow_value property for which flavours act on it.
        self._inflow_value = None
        self._dt = None  # current timestep (set by solver or update_pre_solve)
        self._dt_history = [None] * order  # previous timesteps for variable-dt BDF

    @property
    def _dt(self):
        return self._dt_value

    @_dt.setter
    def _dt(self, value):
        self._dt_value = value
        if value is None:
            return
        try:
            dt = float(_as_float(value))
        except Exception:
            return
        if dt > 0.0:
            self._delta_t.sym = dt

    @property
    def delta_t(self):
        r"""The timestep :math:`\Delta t` as a UW expression (a runtime constant).

        Written by ``update_pre_solve`` and by a solver's ``delta_t`` setter;
        read by :meth:`time_derivative`.
        """
        return self._delta_t

    def _init_coefficient_expressions(self, order, theta):
        """Create the BDF/AM coefficient UWexpressions.

        The coefficients are routed through PetscDS constants[] (see the
        module-level coefficient helpers), so order ramp-up and variable
        dt only change values, never the compiled symbolic structure.
        All sets are initialised to the order-1 / viscous startup values.

        Parameters
        ----------
        order : int
            Maximum BDF/AM order (creates ``order + 1`` coefficients each).
        theta : float
            Adams-Moulton order-1 implicitness for the startup values —
            ``self.theta`` for flavors that expose it, 0.5
            (Crank-Nicolson) for the Lagrangian flavors that don't.

        The exponential (ETD) coefficients are not here: each viscoelastic
        constitutive model owns its own, formed from its own Maxwell time.
        """
        self._bdf_coeffs = _create_coefficients(order, r"c^{\mathrm{BDF}}", self.instance_number)
        self._am_coeffs = _create_coefficients(order, r"a^{\mathrm{AM}}", self.instance_number)
        # Initialise to order-1 / viscous values
        _update_bdf_values(self._bdf_coeffs, 1, None, [])
        _update_am_values(self._am_coeffs, 1, theta)

    def _adjoint_support(self):
        """Whether this history's shift admits a discrete adjoint.

        ``(supported, reason)``, written onto the ``history_shift`` event.
        The default is a refusal that names the class, so a scheme added
        without a verdict shows up in the transcript as undeclared rather
        than passing as either.
        """
        return (False, f"{type(self).__name__} declares no linearisation")

    def _note_history_shift(self, dt, **detail):
        """Tell the model's open step that this history advanced.

        ``detail`` is whatever the scheme knows about the shift that a reader
        of the record would want — for a semi-Lagrangian history, which
        velocity levels the trace-back read, because that is the tie from
        this step to the last one.

        A history manager should shift EXACTLY ONCE per model step. Shifting
        twice means the step was taken twice — a Picard iteration, a corrector
        or a retry that called the solver again — and the field advances twice
        while ``n_solves_completed`` (capped at ``order``) and ``dt_history``
        look identical. Recording the shift lets ``model.step`` say so; without
        it the mistake is invisible.

        A no-op outside a ``model.step`` block.
        """
        try:
            import underworld3 as uw

            supported, why = self._adjoint_support()
            part = f"{type(self).__name__}#{self.instance_number}"
            uw.get_default_model()._part_objects[part] = self
            uw.get_default_model()._record_step_event(
                "history_shift", self._history_label(), dt=float(dt),
                part=part,
                tracks=self._tracked_expression(),
                adjoint={"supported": bool(supported), "reason": why},
                **detail,
            )
        except Exception:
            # Charter S4 — sanctioned: the transcript is a RECORD of the run,
            # never a participant in it. Every failure here is a failure to
            # describe a step that has already happened correctly (no open
            # model.step, no default model, a detail that will not serialise),
            # and none of them is a reason to take down the solve that the
            # record exists to describe. A step that goes unrecorded shows up
            # as a gap in the transcript, which is the visible symptom.
            pass

    def _tracked_expression(self):
        """What this history holds, as text, for the record."""
        try:
            return str(self.psi_fn)
        except Exception:
            return None

    def _history_label(self):
        """Name this history by what it TRACKS, for the step record.

        Not by its ``psi_star`` slot, whose name is generated from the instance
        number and tells a reader nothing.

        A solver can carry two histories on one field: the field itself
        (``DuDt``) and its flux (``DFDt``, the Crank–Nicolson midpoint's
        :math:`\kappa \nabla T`). Both are semi-Lagrangian, both follow the
        same characteristics, and only the first is the history of ``T``. They
        are distinct parts in the record — different instance numbers — but
        they must also READ as distinct, so a history of an expression in the
        field is labelled ``F[T]`` rather than ``T``.
        """
        import re

        tracked, bare = None, False
        try:
            psi = self.psi_fn
            tracked = getattr(psi, "name", None)
            if tracked is not None:
                bare = True
            else:
                # a MeshVariable's .sym prints as "{name}(N.x, N.y)", possibly
                # wrapped in a Matrix for a vector or tensor unknown; a
                # derivative prints as "{name}_{,0}(N.x, N.y)"
                text = str(psi)
                match = re.search(r"\{([^{}]+)\}", text)
                if match:
                    tracked = match.group(1)
                    bare = re.fullmatch(
                        r"(Matrix\(\[\[)?\{" + re.escape(tracked)
                        + r"\}\(N\.x(?:, N\.y)?(?:, N\.z)?\)(\]\]\))?",
                        text) is not None
        except Exception:
            # Charter S4 — sanctioned: this is a best-effort READ of what the
            # history tracks, for the label a report prints. The patterns above
            # are matched against sympy's own printing, which is not a contract;
            # when it does not match, `tracked` stays None and the report says
            # less rather than saying something wrong. Nothing downstream
            # depends on the name.
            pass
        if tracked is None:
            tracked = getattr(self, "instance_number", "?")
        elif not bare:
            tracked = f"F[{tracked}]"
        return f"{type(self).__name__}({tracked})"

    def _register_with_default_model(self):
        """Register with the active default model as a snapshot state-bearer.

        Safe if no model is active.
        """
        try:
            uw.get_default_model()._register_state_bearer(self)
        except (ImportError, AttributeError):
            # Narrowed per Copilot review on #195: only swallow the
            # genuine bootstrap modes (uw attributes not yet wired during
            # underworld3 init, or older Model without the registry
            # method). Anything else propagates rather than silently
            # masking a registration bug — exactly the silent-state-
            # loss failure mode the design note warns against.
            pass

    # ----- Snapshot / restore helpers (see checkpoint/state.py) -----

    def _core_state_kwargs(self):
        """Common evolution-tracking fields for the State dataclasses."""
        trace = getattr(self, "_characteristics", None)
        return dict(
            dt_history=list(self._dt_history),
            history_initialised=bool(self._history_initialised),
            n_solves_completed=int(self._n_solves_completed),
            dt=self._dt,
            characteristics=trace._step_state() if trace is not None else None,
        )

    def _validate_state_schema(self, s, state_cls):
        """Reject snapshots with a different schema or history depth."""
        if s._schema_version != state_cls._schema_version:
            raise ValueError(
                f"{state_cls.__name__} schema version mismatch: snapshot "
                f"{s._schema_version} vs current "
                f"{state_cls._schema_version}"
            )
        if len(s.dt_history) != len(self._dt_history):
            raise ValueError(
                f"dt_history length mismatch ({len(s.dt_history)} vs "
                f"{len(self._dt_history)}); order changed since snapshot?"
            )

    def _validate_psi_star_names(self, snapshot_names):
        """Verify the snapshot still binds to this instance's variables."""
        current_names = [ps.clean_name for ps in self.psi_star]
        if snapshot_names and snapshot_names != current_names:
            raise ValueError(
                f"psi_star variable names changed since snapshot: "
                f"{snapshot_names} vs {current_names}"
            )

    def _restore_core_state(self, s, am_theta):
        """Write the captured core state back and re-derive coefficients.

        Re-deriving the BDF/AM coefficient values means downstream reads
        see values consistent with the restored primary state without
        waiting for the next ``update_pre_solve``. ``am_theta`` carries
        the per-flavor Adams-Moulton implicitness (``self.theta`` where
        the flavor exposes it, 0.5 for the Lagrangian flavors).
        """
        self._dt_history = list(s.dt_history)
        self._history_initialised = bool(s.history_initialised)
        self._n_solves_completed = int(s.n_solves_completed)
        self._dt = s.dt
        trace = getattr(self, "_characteristics", None)
        if trace is not None:
            trace._restore_step_state(s.characteristics)
        _update_bdf_values(
            self._bdf_coeffs, self.effective_order, self._dt, self._dt_history
        )
        _update_am_values(self._am_coeffs, self.effective_order, am_theta)

    # ----- Order bookkeeping and the fixed-structure operators -----

    @property
    def effective_order(self):
        """Current effective BDF order, accounting for history startup.

        For BDF order k, k distinct history values are needed. During
        startup, ``effective_order`` ramps from 1 to ``self.order`` as
        successive solves populate the history slots with distinct values.
        """
        # BDF-k requires k completed solves to have k distinct history values.
        # With 0 or 1 completed solves → order 1. Order 2 needs ≥2 solves.
        return min(self.order, max(1, self._n_solves_completed))

    @property
    def bdf_coefficients(self):
        """Current BDF coefficients [c0, c1, ...] accounting for variable timesteps."""
        return _bdf_coefficients(self.effective_order, self._dt, self._dt_history)

    @property
    def bdf_coefficient_expressions(self):
        r"""The BDF coefficient symbols :math:`[c_0, c_1, \dots]` as UWexpressions.

        For a solver that assembles its own weighted sum of history terms
        (an Eulerian scheme applying the multistep rule to a spatial
        operator, say). The symbols are routed through PETSc's
        ``constants[]`` array, so their values follow ``effective_order``
        and the timestep without a recompile; ``bdf_coefficients`` gives
        the current values.
        """
        return list(self._bdf_coeffs)

    @property
    def am_coefficient_expressions(self):
        r"""The Adams-Moulton coefficient symbols :math:`[a_0, a_1, \dots]` as UWexpressions.

        :math:`a_0` weights the new state, :math:`a_k` the history slot
        ``psi_star[k-1]``. Same constants-routing as
        :attr:`bdf_coefficient_expressions`.
        """
        return list(self._am_coeffs)

    def _history_syms(self):
        """History terms as sympy expressions for the weighted sums.

        Storage-backed flavors contribute each history variable's
        ``.sym``; :class:`Symbolic` overrides this to return its raw
        sympy matrices.
        """
        return [ps.sym for ps in self.psi_star]

    # ----- velocity-expression snapshots (mid-time trace-back) -----
    def _V_matrix(self):
        """``V_fn`` as a sympy row matrix (a mesh variable contributes its symbol)."""
        return _velocity_row(self.V_fn, self.mesh.cdim)

    def _velocity_degree(self):
        """Degree of the nodal velocity cache: the highest degree among the
        mesh variables in ``V_fn`` (2 for an analytic velocity)."""
        _, varfns, _ = uw.function.expressions.mesh_vars_in_expression(self._V_matrix())
        degs = [fn.meshvar().degree for fn in varfns]
        return max(degs) if degs else 2

    def attach_characteristics(self, trace):
        """Trace along ``trace`` (a :class:`CharacteristicTrace` on this
        mesh and velocity) instead of a private one. The owner of the trace
        (a solver) delimits the steps with ``begin_step`` / ``finish_step``."""
        self._characteristics = trace
        self._owns_characteristics = False

    @property
    def characteristics(self):
        """The :class:`CharacteristicTrace` this history samples from; a
        private one is created on first use when no solver shared one."""
        tr = getattr(self, "_characteristics", None)
        if tr is None:
            tr = CharacteristicTrace(
                self.mesh, self.V_fn, midtime_velocity=getattr(self, "midtime_velocity", True)
            )
            self._characteristics = tr
            self._owns_characteristics = True
        return tr

    def _velocity_units(self):
        """Units of ``V_fn`` under an active units model, else None."""
        units = uw.get_units(self._V_matrix())
        if units is not None and not uw.get_default_model().has_units():
            units = None
        return units

    def bdf(self, order: Optional[int] = None):
        r"""Backward differentiation approximation of the time-derivative of :math:`\psi`.

        Returns a fixed-structure symbolic expression using UWexpression
        coefficients. The coefficient values are updated each step in
        ``update_pre_solve`` — no JIT recompilation needed when the
        order ramps up or the timestep changes.

        Parameters
        ----------
        order : int, optional
            Ignored (kept for API compatibility). The effective order is
            controlled by the coefficient values.
        """
        return _build_weighted_sum(self._bdf_coeffs, self.psi_fn, self._history_syms())

    def adams_moulton_flux(self, order: Optional[int] = None):
        r"""Adams-Moulton flux approximation for implicit time integration.

        Returns a fixed-structure symbolic expression using UWexpression
        coefficients. Values are updated each step in ``update_pre_solve``.

        Parameters
        ----------
        order : int, optional
            Ignored (kept for API compatibility).
        """
        return _build_weighted_sum(self._am_coeffs, self.psi_fn, self._history_syms())

    def initiate_history_fn(self):
        """Deprecated: use ``initialise_history`` instead."""
        self.initialise_history()

    def _build_projection_source(self, source_fn):
        """Construct the row matrix used as the projection's ``uw_function``.

        Applies snapshot substitution (psi_star[0] → snap) when enabled.
        Used by both ``psi_fn.setter`` and the ``initialise_history``
        fallback path so substitution semantics are consistent.
        """
        if getattr(self, '_psi_star_use_multicomponent', False):
            indep = self._psi_star_indep_indices
            row = sympy.Matrix([[source_fn[i, j] for (i, j) in indep]])
            if self._psi_snapshot_enabled and self._psi_snapshot is not None:
                # .subs does not reach psi_star[0] held inside a UWexpression
                # (at yield the viscosity reads E_eff_inv_II, whose .sym
                # contains it), so that occurrence reads the history live. That
                # is harmless only while the snapshot equals psi_star[0] at the
                # commit, which commit_flux_to_history checks.
                ps0 = self.psi_star[0]
                psi_snapshot = self._psi_snapshot
                substitutions = {
                    ps0.sym[i, j]: psi_snapshot.sym[i, j]
                    for i in range(self.mesh.dim)
                    for j in range(self.mesh.dim)
                }
                row = row.subs(substitutions)
            return row
        else:
            # Scalar / vector path: psi_star[0] is a scalar/vector field. If
            # snapshot is needed for these vtypes, extend here similarly.
            return source_fn

    def enable_source_snapshot(self):
        """Make the commit projection read a frozen copy of ``psi_star[0]``.

        For a flux history the source expression (``psi_fn``) contains
        ``psi_star[0]`` itself: a viscoelastic stress is formed from an
        effective strain rate whose elastic term is the stored stress. The
        snapshot is a separate mesh variable of ``psi_star[0]``'s shape, vtype
        and degree, substituted for it in the projection's compiled source.
        ``update_pre_solve`` refreshes it (a memcpy, no recompile) once the
        step has carried the history, so it holds the history the solve reads.

        The projection writes a separate flat variable, and nothing writes
        ``psi_star[0]`` between that refresh and the commit, so the copy equals
        ``psi_star[0]`` at the commit (difference 0.0 at every commit of a
        rotating flow, nodal and Eulerian, 2026-10-22) and the projected
        stress is the same with or without it. The order is the constraint:
        refreshed before the carry, the copy holds the history where it was
        made and the stored stress is rebuilt from it, so the record does not
        move with the flow (see the warning in the stress-transport subsystem
        notes).

        Wired for tensor histories only. Idempotent.
        """
        if not getattr(self, '_psi_star_use_multicomponent', False):
            # Currently only wired for tensor projections (the case that
            # exposed the bug).  Scalar/vector extension is straightforward
            # if needed later.
            return

        if self._psi_snapshot is None:
            ps0 = self.psi_star[0]
            # NOTE: this currently registers a persistent MeshVariable in the
            # mesh DM, which is overkill for a transient buffer that's only
            # read by this DDt's projection.  A future improvement would be
            # a transient/scratch-variable mechanism (likely backed by
            # PETSc's auxiliary Vec machinery — already used elsewhere in
            # the codebase via DMSetAuxiliaryVec_UW) so the snapshot doesn't
            # accumulate in the DM across DDt creations.  See:
            # docs/developer/ai-notes/historical-notes.md for the
            # variable-deletion limitation context.
            self._psi_snapshot = uw.discretisation.MeshVariable(
                f"psi_snapshot_{self.instance_number}",
                self.mesh,
                ps0.shape,
                vtype=ps0.vtype,
                degree=ps0.degree,
                continuous=ps0.continuous,
            )
            # Initialise psi_snapshot's data to current psi_star[0]'s data
            # so the source evaluates consistently before the first refresh.
            self._psi_snapshot.data[...] = ps0.data[...]

        self._psi_snapshot_enabled = True

        # Re-run the psi_fn setter so the substitution is applied to the
        # currently-installed projection source.
        self.psi_fn = self._psi_fn

    def _refresh_source_snapshot(self):
        """Freeze the projection's input for this step (a memcpy, no recompile).

        Routes through ``.data`` rather than ``.array`` to skip unit conversion
        (both variables are non-dimensional) while keeping the callback sync
        that pushes values into the underlying PETSc local vector.
        """
        if self._psi_snapshot_enabled and self._psi_snapshot is not None:
            self._psi_snapshot.data[...] = self.psi_star[0].data[...]

    def _check_snapshot_is_level_0(self):
        """The commit's frozen source must be ``psi_star[0]`` as it is now.

        The substitution of the snapshot for ``psi_star[0]`` does not reach an
        occurrence wrapped in a ``UWexpression``, which reads the history live;
        the two readings agree only while nothing has written ``psi_star[0]``
        since the refresh. Collective: every rank raises or none does.
        """
        if not (self._psi_snapshot_enabled and self._psi_snapshot is not None):
            return
        local = np.asarray(self.psi_star[0].data)
        moved = float(np.abs(np.asarray(self._psi_snapshot.data) - local).max()) if local.size else 0.0
        moved = uw.mpi.comm.allreduce(moved, op=uw.MPI.MAX)
        if moved != 0.0:
            raise RuntimeError(
                f"{type(self).__name__}: psi_star[0] was written after the source snapshot "
                f"was taken (largest difference {moved:.3g}), so the commit projection would "
                "read two different histories. Write the history before the step's "
                "update_pre_solve, which refreshes the snapshot.")

    #: A history that places the new flux on its own storage during
    #: ``update_post_solve`` (the particle flavours evaluate it at their
    #: particles) rather than through :meth:`commit_flux_to_history`.
    commits_flux_in_post_solve = False

    #: The forcing (strain-rate) history the second-order exponential
    #: integrator reads; only :class:`SemiLagrangian` allocates one, on
    #: request. ``None`` means the integrator runs at first order (#739).
    forcing_star = None

    def commit_flux_to_history(self, flux, verbose=False):
        r"""Project ``flux`` into ``psi_star[0]`` and shift the history levels.

        What a solver does after solving with a flux history (a viscoelastic
        stress, say): the flux the constitutive model has just formed becomes
        the new level 0, and the level that was 0 -- already carried to the new
        configuration by ``update_pre_solve``, whether by a trace-back or by an
        assembled transport -- becomes level 1. The shift is the history
        manager's business, so every flavour does it the same way and a solver
        does not need to know which one it holds.

        ``flux`` is the expression to project (the constitutive model's flux).
        It is ignored on the multi-component path, where the projection's source
        was compiled once and is refreshed through the snapshot machinery (see
        :meth:`enable_source_snapshot`).
        """
        if not hasattr(self, "_psi_star_projection_solver"):
            self._setup_projections()

        # The stores are non-dimensional work arrays: copies between them go
        # through .data, never the unit-aware .array (#788).
        level_0 = self.psi_star[0]
        transported = np.array(level_0.data)

        if getattr(self, "_psi_star_use_multicomponent", False):
            # The snapshot machinery has frozen the projection's input, so this
            # is a one-shot Galerkin projection and not a fixed-point iteration
            # (which at a yield kink admits the wrong branch).
            self._check_snapshot_is_level_0()
            self._psi_star_projection_solver.smoothing = 0.0
            self._psi_star_projection_solver.solve(verbose=verbose)
            for k, (i, j) in enumerate(self._psi_star_indep_indices):
                values = np.asarray(self._psi_star_flat_var.data[:, k])
                level_0.data[:, level_0._data_layout(i, j)] = values
        else:
            self._psi_star_projection_solver.uw_function = flux
            self._psi_star_projection_solver.smoothing = 0.0
            self._psi_star_projection_solver.solve(verbose=verbose)

        for level in range(self.order - 1, 0, -1):
            self.psi_star[level].data[...] = (
                transported if level == 1 else np.asarray(self.psi_star[level - 1].data))

        self._history_committed = True

    # ----- The transport contract -----
    #
    # A solver that owns an unknown composes its residual from these terms
    # and never asks which flavour it holds:
    #
    #     F0 = time_derivative() + advection() - f
    #     F1 = <the solver's own flux of the levels in spatial_weights()>
    #          + stabilisation_flux(R)
    #
    # The history flavours (Symbolic, Eulerian, SemiLagrangian, Lagrangian)
    # carry their transport in the history itself, so advection() and the
    # stabilisation flux are zero for them; EulerianSUPG assembles both.

    @property
    def integrator(self) -> str:
        """``"am"`` (the theta rule on the spatial terms) at order 1, ``"bdf"`` above."""
        return "am" if self.order == 1 else "bdf"

    @property
    def inflow_value(self):
        r"""What enters the domain where the flow comes in, or ``None``.

        A transported quantity needs data wherever the flow enters, and nowhere
        else. Which parts of the boundary those are is not fixed: on a shedding
        wake the outflow boundary carries reversed flow that migrates along it,
        so the condition is applied by the sign of :math:`\mathbf{u}\cdot\mathbf{n}`
        rather than by naming a boundary. Left ``None`` the transport is
        unconstrained at an inflow, and whatever the solve produces there is
        carried into the domain: measured on the viscoelastic cylinder, that is
        what destroys the run (the stress maximum leaves the cylinder for the
        outlet as soon as the wake reverses through it).

        Set it to an expression of the unknown's shape -- for a stress history,
        the relaxed stress of the incoming flow.

        :class:`EulerianSUPG` compiles the value into a boundary term of its
        transport solve; :class:`IntegrationPointSemiLagrangian` gives it to a
        departure point restored to the boundary; :class:`ForwardSemiLagrangian`
        fills the uncovered share of an inflow cell with it;
        :class:`Lagrangian` gives it to every particle that entered through
        an inflow: one whose back-trace over the step, or over one cell for a
        particle the refill created, leaves the domain there (#783). The nodal
        trace-back and :class:`Lagrangian_Swarm` (a swarm the caller advects)
        do not use it: a departure point or a particle that lands outside the
        domain is restored to the boundary and takes the transported field's
        value THERE, which constrains the inflow but is not the value set.
        Setting a value on such a flavour says so once rather than dropping it
        in silence (#733).
        """
        return self._inflow_value

    @inflow_value.setter
    def inflow_value(self, value):
        if value is not None:
            value = sympy.Matrix(value)
            if value.shape != self._unknown_shape():
                raise ValueError(
                    f"inflow_value has shape {value.shape}, but the transported "
                    f"quantity is {self._unknown_shape()}.")
            if not self.applies_inflow_value:
                warnings.warn(
                    f"{type(self).__name__} does not apply inflow_value: it "
                    "restores an out-of-bounds departure point to the boundary "
                    "and reads the transported field there, which constrains "
                    "the inflow but is not the value you set. EulerianSUPG, "
                    "IntegrationPointSemiLagrangian, ForwardSemiLagrangian and "
                    "Lagrangian apply it (#733, #783).",
                    stacklevel=2)
        self._inflow_value = value

    #: Whether this flavour compiles :attr:`inflow_value` into its transport.
    applies_inflow_value = False

    #: The owner's map from the carried quantity to what the history stores
    #: (a solver sets its constitutive model's ``encode_history``); ``None``
    #: stores the quantity itself.
    _encode = None

    def _inflow_record(self):
        """:attr:`inflow_value` in the form the history stores."""
        if self._encode is None:
            return self._inflow_value
        return sympy.Matrix(self._encode(self._inflow_value))

    def _nondim_timestep(self, dt):
        """The timestep as a non-dimensional model time (:func:`_as_float`); a
        symbolic timestep passes through unchanged."""
        reduced = _as_float(dt)
        return dt if reduced is None else reduced

    def _write_inflow(self, var, coords, rows):
        """Overwrite ``rows`` of ``var`` with :attr:`inflow_value` evaluated at
        ``coords`` (the positions of ALL the points, so that the read, which
        is collective when the value holds a field, is made on every rank;
        only ``rows`` are written). Storage is non-dimensional, so a value
        that evaluates with units is reduced. A flavour that calls this sets
        ``_components`` (its stored columns)."""
        expr = self._inflow_record()
        for column, (i, j) in enumerate(self._components):
            vals = _history_evaluate(expr[i, j], coords)
            var.data[rows, column] = np.asarray(
                _to_nondim_ndarray(vals)).reshape(-1)[rows]

    def _unknown_shape(self):
        """Shape of the unknown as a matrix (``Symbolic`` stores ``_shape`` as data)."""
        psi = self.psi_fn
        return psi.shape if isinstance(psi, sympy.MatrixBase) else (1, 1)

    def states(self):
        r"""``[psi^{n+1}, psi^{n}, psi^{n-1}, ...]`` as matrices of the unknown's shape."""
        return [sympy.Matrix(self.psi_fn)] + [sympy.Matrix(h) for h in self._history_syms()]

    def spatial_weights(self):
        """Weight of a spatial operator at each level of :meth:`states`.

        ``[1, 0, ...]`` for the BDF family (every spatial term at n+1); the
        Adams-Moulton weights for the theta rule.
        """
        n = len(self.psi_star)
        if self.integrator == "bdf":
            return [sympy.Integer(1)] + [sympy.Integer(0)] * n
        return list(self.am_coefficient_expressions[: n + 1])

    def time_derivative(self):
        r"""The time derivative of the scheme, a matrix of the unknown's shape.

        ``(psi^{n+1} - psi^{n}) / dt`` for the theta rule, the BDF stencil over
        the history divided by ``dt`` above order 1, with ``dt`` the runtime
        constant :attr:`delta_t`.
        """
        if self.integrator == "am":
            new, old = self.states()[:2]
            return (new - old) / self._delta_t
        return sympy.Matrix(self.bdf()) / self._delta_t

    def advection(self):
        """The assembled advection term: zero for a history-carrying flavour."""
        return sympy.zeros(*self._unknown_shape())

    def stabilisation_flux(self, R):
        r"""The stabilisation flux for a strong residual ``R``: zero here.

        Shape ``(len(R), dim)``: one flux row per component of ``R``.
        """
        mesh = getattr(self, "mesh", None)
        if mesh is None:
            raise TypeError(f"{type(self).__name__} has no mesh: no flux shape to return.")
        return sympy.zeros(len(_as_matrix(R)), mesh.dim)


def _as_matrix(R):
    """A residual as a sympy Matrix: a bare scalar becomes ``(1, 1)``."""
    return R if isinstance(R, sympy.MatrixBase) else sympy.Matrix([[R]])


def _velocity_row(V, dim):
    """A velocity expression as a sympy row matrix: a mesh variable contributes
    its symbol, and a ``(dim, 1)`` column is transposed to the ``(1, dim)`` row
    it means (the trace reads row components; a column gave its first row, the
    x component alone)."""
    if hasattr(V, "sym") and not isinstance(V, sympy.Basic):
        V = V.sym
    V = sympy.Matrix(V)
    if dim > 1 and V.shape == (dim, 1):
        return V.T
    return V


def _as_row_vector(V_fn, dim):
    """Coerce a velocity expression to a ``(1, dim)`` sympy row Matrix."""
    if isinstance(V_fn, uw.discretisation.MeshVariable):
        V_fn = V_fn.sym
    if isinstance(V_fn, sympy.MatrixBase):
        if V_fn.shape == (1, dim):
            return V_fn
        if V_fn.shape == (dim, 1):
            return V_fn.T
        raise ValueError(
            f"V_fn has shape {V_fn.shape} but the mesh is {dim}-D; expected a "
            f"(1, {dim}) row vector such as `v.sym` of a vector MeshVariable."
        )
    raise ValueError(
        f"V_fn must be a (1, {dim}) sympy Matrix or a vector MeshVariable, "
        f"not {type(V_fn).__name__}."
    )


class Symbolic(_DDtBase):
    r"""
    Symbolic history manager for time derivative approximations.

    Manages the update of a variable :math:`\psi` across timesteps. The history
    operator stores :math:`\psi` over several timesteps (given by ``order``) so
    that it can compute backward differentiation (BDF) or Adams-Moulton expressions.

    The history operator is defined as:

    .. math::

        \psi_p^{t-n\Delta t} &\leftarrow \psi_p^{t-(n-1)\Delta t} \\
        \psi_p^{t-(n-1)\Delta t} &\leftarrow \psi_p^{t-(n-2)\Delta t} \cdots \\
        \psi_p^{t-\Delta t} &\leftarrow \psi_p^{t}

    This is a purely symbolic history manager that operates on sympy expressions
    without mesh or swarm storage. It is useful for tracking symbolic expressions
    through time-stepping algorithms.

    Parameters
    ----------
    psi_fn : sympy.Basic
        The sympy expression to track. Can be scalar or matrix form.
    theta : float, optional
        Implicitness parameter for Adams-Moulton order 1 (default ``0.5``).
        Values: 0 = explicit, 1 = implicit, 0.5 = Crank-Nicolson.
    varsymbol : str, optional
        LaTeX symbol for display (default ``r"\\psi"``).
    verbose : bool, optional
        Enable verbose output (default ``False``).
    bcs : list, optional
        Accepted for interface parity with the projection-backed flavors
        (``Eulerian`` / ``SemiLagrangian``); Symbolic has no projection
        solver, so this is stored but unused (default ``[]``).
    order : int, optional
        Order of time integration (1-3) (default ``1``).
    smoothing : float, optional
        Accepted for interface parity with the projection-backed flavors;
        stored but unused by Symbolic (default ``0.0``).

    Notes
    -----
    The ``Symbolic`` class is the base for understanding BDF and Adams-Moulton
    formulas without the complexity of mesh or swarm storage. It is primarily
    useful for:

    - Understanding time-stepping algorithm behavior
    - Debugging symbolic expressions in time-dependent problems
    - Prototyping before implementing with mesh/swarm storage

    For actual simulations, use ``Eulerian``, ``SemiLagrangian``, or
    ``Lagrangian`` which store history on computational meshes or swarms.

    See Also
    --------
    Eulerian : Mesh-based history with BDF time-stepping.
    SemiLagrangian : Nodal-swarm approach for advection-dominated problems.
    Lagrangian : Swarm-based material tracking.
    """

    def _adjoint_support(self):
        return (True, "implicit residual: the linearisation is the owning solver's Jacobian")

    @timing.routine_timer_decorator
    def __init__(
        self,
        psi_fn: sympy.Basic,  # a sympy expression for ψ; can be scalar or matrix
        theta: Optional[float] = 0.5,
        varsymbol: Optional[str] = r"\psi",
        verbose: Optional[bool] = False,
        bcs=[],
        order: int = 1,
        smoothing: float = 0.0,
    ):
        super().__init__()
        self.theta = theta
        # bcs / smoothing are interface-parity parameters (see the class
        # docstring): stored so callers can treat all DDt flavors alike,
        # never read by Symbolic itself. The evalf argument threaded
        # through the update methods is likewise ignored here (there is
        # no numerical evaluation of a purely symbolic history).
        self.bcs = bcs
        self.verbose = verbose
        self.smoothing = smoothing
        self.order = order

        self._init_history_tracking(order)

        # Ensure psi_fn is a sympy Matrix.
        if not isinstance(psi_fn, sympy.Matrix):
            try:
                psi_fn = sympy.Matrix(psi_fn)
            except Exception:
                psi_fn = sympy.Matrix([[psi_fn]])
        self._psi_fn = psi_fn  # stored with its native shape
        self._shape = psi_fn.shape  # capture the shape

        # Set the display symbol for psi_fn and for the history variable.
        self._psi_fn_symbol = varsymbol  # e.g. "\psi"
        self._psi_star_symbol = varsymbol + r"^\ast"  # e.g. "\psi^\ast"

        # Create the history list: each element is a Matrix of shape _shape.
        self.psi_star = [sympy.zeros(*self._shape) for _ in range(order)]

        self._init_coefficient_expressions(order, self.theta)

        # Register with the active default model as a Snapshottable
        # state-bearer. Safe if no model is active.
        self._register_with_default_model()

        return

    # ----- Unitary snapshot / restore -----
    #
    # Option (B)-style adapter per the design note: state is a derived
    # dataclass that surfaces the mutable evolution-tracking attrs.
    # The private ``_dt_history`` / ``_history_initialised`` / etc.
    # remain the authoritative store; the State dataclass is built on
    # read and unpacked on write.
    #
    # See ``docs/developer/design/in_memory_checkpoint_design.md`` and
    # ``src/underworld3/checkpoint/state.py`` for the contract.

    @property
    def state(self) -> "DDtSymbolicState":
        """Return a snapshot-of-state dataclass for this DDt instance."""
        return DDtSymbolicState(
            **self._core_state_kwargs(),
            psi_star=list(self.psi_star),
        )

    @state.setter
    def state(self, s: "DDtSymbolicState") -> None:
        """Write a captured state back. Reconciles derived coefficients."""
        self._validate_state_schema(s, DDtSymbolicState)
        if len(s.psi_star) != len(self.psi_star):
            raise ValueError(
                f"psi_star length mismatch ({len(s.psi_star)} vs "
                f"{len(self.psi_star)}); order changed since snapshot?"
            )
        self.psi_star = list(s.psi_star)
        self._restore_core_state(s, am_theta=self.theta)

    @property
    def psi_fn(self):
        r"""Current symbolic expression :math:`\psi` being tracked."""
        return self._psi_fn

    @psi_fn.setter
    def psi_fn(self, new_fn):
        """Set the tracked symbolic expression."""
        if not isinstance(new_fn, sympy.Matrix):
            try:
                new_fn = sympy.Matrix(new_fn)
            except Exception:
                new_fn = sympy.Matrix([[new_fn]])
        # Optionally, one could check for matching shape; here we update both.
        self._psi_fn = new_fn
        self._shape = new_fn.shape
        return



    def update_history_fn(self):
        r"""Copy current :math:`\psi` to the first history slot ``psi_star[0]``."""
        # Update the first history element with a copy of the current ψ.
        self.psi_star[0] = self.psi_fn.copy()

    def initialise_history(self):
        r"""Initialize all history slots to the current value of :math:`\psi`.

        Called automatically on the first ``update_pre_solve``. Can also
        be called manually after setting initial conditions.
        """
        self.update_history_fn()
        # Propagate the initial history to all history steps.
        for i in range(1, self.order):
            self.psi_star[i] = self.psi_star[0].copy()
        self._history_initialised = True
        return

    def update(
        self,
        dt,
        evalf: Optional[bool] = False,
        verbose: Optional[bool] = False,
    ):
        """Update history (alias for ``update_pre_solve``)."""
        self.update_pre_solve(dt, evalf, verbose)
        return

    def update_pre_solve(
        self,
        dt,
        evalf: Optional[bool] = False,
        verbose: Optional[bool] = False,
    ):
        """Pre-solve update hook. Auto-initialises history on first call."""
        self._dt = dt = self._nondim_timestep(dt)

        if not self._history_initialised:
            self.initialise_history()

        # Update coefficient values for current effective_order and dt
        _update_bdf_values(self._bdf_coeffs, self.effective_order, self._dt, self._dt_history)
        _update_am_values(self._am_coeffs, self.effective_order, self.theta)

        return

    def update_post_solve(
        self,
        dt,
        evalf: Optional[bool] = False,
        verbose: Optional[bool] = False,
    ):
        r"""Shift history chain after solve: :math:`\psi^{*n} \leftarrow \psi^{*(n-1)}`."""
        self._dt = dt = self._nondim_timestep(dt)

        if verbose:
            print(f"Updating history for ψ = {self.psi_fn}", flush=True)

        # Record timestep history for variable-dt BDF
        for i in range(self.order - 1, 0, -1):
            self._dt_history[i] = self._dt_history[i - 1]
        self._dt_history[0] = dt
        self._note_history_shift(dt)

        # Shift history: copy each element down the chain.
        for i in range(self.order - 1, 0, -1):
            self.psi_star[i] = self.psi_star[i - 1].copy()
        self.update_history_fn()

        if self._n_solves_completed < self.order:
            self._n_solves_completed += 1

        return

    def _history_syms(self):
        """Symbolic stores raw sympy matrices in ``psi_star`` — return them as-is."""
        return list(self.psi_star)


class Eulerian(_DDtBase):
    r"""
    Eulerian (mesh-based) history manager for time derivatives.

    Manages the update of a variable :math:`\psi` on the mesh across timesteps,
    storing history values on mesh variables for backward differentiation.

    .. math::

        \psi_p^{t-n\Delta t} &\leftarrow \psi_p^{t-(n-1)\Delta t} \\
        \psi_p^{t-(n-1)\Delta t} &\leftarrow \psi_p^{t-(n-2)\Delta t} \cdots \\
        \psi_p^{t-\Delta t} &\leftarrow \psi_p^{t}

    When ``V_fn`` is provided, the ``update_pre_solve`` method applies an
    explicit advection correction so that ``bdf()`` approximates the full
    material derivative :math:`D\psi/Dt = \partial\psi/\partial t + \mathbf{u}\cdot\nabla\psi`
    rather than the partial time derivative alone.

    .. note::
        The optional advection capability (V_fn parameter) is suitable for
        problems where the advection is weak or where a purely grid-based
        approach is desired (e.g., Richards equation with no transport).
        For advection-dominated problems, SemiLagrangian is more mature and
        generally preferred.

    Parameters
    ----------
    mesh : underworld3.discretisation.Mesh
        The computational mesh.
    psi_fn : MeshVariable or sympy.Basic
        The quantity to track. Can be a mesh variable or symbolic expression.
    vtype : VarType
        Variable type (SCALAR, VECTOR, etc.) for history storage.
    degree : int
        Polynomial degree for history mesh variables.
    continuous : bool
        Whether history variables are continuous across element boundaries.
    V_fn : sympy.Basic, optional
        Velocity field for grid-based advection correction.
        If None (default), computes pure ∂ψ/∂t. If set, computes
        D/Dt = ∂/∂t + u·∇ via operator splitting.
    evalf : bool, default=False
        If True, evaluate expressions numerically during updates.
    theta : float, default=0.5
        Time-stepping parameter for implicit/explicit blending.
        theta=0 is fully explicit, theta=1 is fully implicit.
    varsymbol : str, default=r"u"
        LaTeX symbol for display.
    verbose : bool, default=False
        Enable verbose output during updates.
    bcs : list, default=[]
        Boundary conditions to apply to projections.
    order : int, default=1
        Number of history timesteps to store (for multi-step methods).
    smoothing : float, default=0.0
        Smoothing parameter for projections.

    See Also
    --------
    SemiLagrangian : For advection-dominated problems (characteristics traced from the nodes).
    Lagrangian : For full Lagrangian tracking on swarms.
    Symbolic : For purely symbolic history (no mesh storage).
    """

    def _adjoint_support(self):
        return (True, "implicit residual: the linearisation is the owning solver's Jacobian")

    @timing.routine_timer_decorator
    def __init__(
        self,
        mesh: uw.discretisation.Mesh,
        psi_fn: Union[
            uw.discretisation.MeshVariable, sympy.Basic
        ],  # sympy function or mesh variable
        vtype: uw.VarType,
        degree: int,
        continuous: bool,
        V_fn=None,
        evalf: Optional[bool] = False,
        theta: Optional[float] = 0.5,
        varsymbol: Optional[str] = r"u",
        verbose: Optional[bool] = False,
        bcs=[],
        order=1,
        smoothing=0.0,
        num_components=None,
        units=None,
    ):
        super().__init__()

        self.mesh = mesh
        self.V_fn = V_fn
        # With a velocity, the plain Eulerian flavour applies it as an
        # explicit splitting correction of the history ("split");
        # EulerianSUPG assembles it in the solver's residual instead.
        self._advection_mode = "split"
        self.theta = theta
        self.bcs = bcs
        self.verbose = verbose
        self.degree = degree
        self.vtype = vtype
        self.continuous = continuous
        self.smoothing = smoothing
        self.evalf = evalf
        self.num_components = num_components

        self._init_history_tracking(order)

        # meshVariables are required for:
        #
        # u(t) - evaluation of u_fn at the current time
        # u*(t) - u_* evaluated from

        # psi is evaluated/stored at `order` timesteps. We can't
        # be sure if psi is a meshVariable or a function to be evaluated
        # psi_star is reaching back through each evaluation and has to be a
        # meshVariable (storage)

        if isinstance(psi_fn, uw.discretisation.MeshVariable):
            self._psi_fn = psi_fn.sym  ### get symbolic form of the meshvariable
            self._psi_meshVar = psi_fn
        else:
            self._psi_fn = psi_fn  ### already in symbolic form
            self._psi_meshVar = None

        self.order = order

        psi_star = []
        self.psi_star = psi_star

        for i in range(order):
            self.psi_star.append(
                uw.discretisation.MeshVariable(
                    f"psi_star_Eulerian_{self.instance_number}_{i}",
                    self.mesh,
                    num_components,
                    vtype=vtype,
                    degree=degree,
                    continuous=continuous,
                    varsymbol=rf"{varsymbol}^{{ {'*'*(i+1)} }}",
                    units=_history_units(self._psi_fn, units),
                )
            )

        self._init_coefficient_expressions(order, self.theta)

        # Register with the active default model as a Snapshottable
        # state-bearer. Safe if no model is active.
        self._register_with_default_model()

        return

    @property
    def state(self) -> "DDtEulerianState":
        """Return a snapshot-of-state dataclass for this Eulerian DDt."""
        return DDtEulerianState(
            **self._core_state_kwargs(),
            psi_star_var_names=[ps.clean_name for ps in self.psi_star],
        )

    @state.setter
    def state(self, s: "DDtEulerianState") -> None:
        self._validate_state_schema(s, DDtEulerianState)
        self._validate_psi_star_names(s.psi_star_var_names)
        self._restore_core_state(s, am_theta=self.theta)

    @property
    def psi_fn(self):
        r"""Current symbolic expression :math:`\psi` being tracked."""
        return self._psi_fn

    @psi_fn.setter
    def psi_fn(self, new_fn):
        """Set the tracked expression, and the source of any live projection."""
        self._psi_fn = new_fn
        if getattr(self, "_psi_star_projection_solver", None) is not None:
            self._psi_star_projection_solver.uw_function = self._build_projection_source(new_fn)


    def _setup_projections(self):
        """Initialize projection solvers for history updates (once)."""
        if getattr(self, "_psi_star_projection_solver", None) is not None:
            return
        ### using this to store terms that can't be evaluated (e.g. derivatives)
        # The projection operator for mapping derivative values to the mesh - needs to be different for each variable type, unfortunately ...
        if self.vtype == uw.VarType.SCALAR:
            self._psi_star_projection_solver = uw.systems.solvers.SNES_Projection(
                self.mesh, self.psi_star[0], verbose=False
            )
        elif self.vtype == uw.VarType.VECTOR:
            # Manifold meshes (dim < cdim): use the multi-component
            # projection to sidestep SNES_Vector's pre-manifold
            # mesh.dim/cdim entanglement. See sibling block in the
            # SLCN init for the rationale.
            if self.mesh.dim != self.mesh.cdim:
                self._psi_star_projection_solver = uw.systems.solvers.SNES_MultiComponent_Projection(
                    self.mesh,
                    u_Field=self.psi_star[0],
                    n_components=self.mesh.cdim,
                    verbose=False,
                )
            else:
                self._psi_star_projection_solver = uw.systems.solvers.SNES_Vector_Projection(
                    self.mesh, self.psi_star[0], verbose=False
                )
        elif self.vtype == uw.VarType.SYM_TENSOR or self.vtype == uw.VarType.TENSOR:
            # a tensor history has one index per EMBEDDING dimension (a 3x3
            # stress on a sheet in three-space)
            dim = self.mesh.cdim
            if self.vtype == uw.VarType.SYM_TENSOR:
                Nc = math.comb(dim + 1, 2)  # 3 in 2D, 6 in 3D
                self._psi_star_indep_indices = [
                    (i, j) for i in range(dim) for j in range(i, dim)
                ]
            else:
                Nc = dim * dim
                self._psi_star_indep_indices = [
                    (i, j) for i in range(dim) for j in range(dim)
                ]

            self._psi_star_flat_var = uw.discretisation.MeshVariable(
                f"psi_star_flat_{self.instance_number}",
                self.mesh,
                (1, Nc),
                vtype=uw.VarType.MATRIX,
                degree=self.degree,
                continuous=self.continuous,
                varsymbol=r"{\psi^{*}_{\mathrm{flat}}}",
            )
            self._psi_star_projection_solver = uw.systems.solvers.SNES_MultiComponent_Projection(
                self.mesh,
                u_Field=self._psi_star_flat_var,
                n_components=Nc,
                degree=self.degree,
                verbose=False,
            )
            self._psi_star_use_multicomponent = True

        self._psi_star_projection_solver.uw_function = self._build_projection_source(
            self.psi_fn)
        self._psi_star_projection_solver.bcs = self.bcs
        self._psi_star_projection_solver.smoothing = self.smoothing

    def enable_source_snapshot(self):
        """As :meth:`_DDtBase.enable_source_snapshot`, building the projection first.

        This flavour builds its projection on first use, and only then knows
        whether it is the multi-component one the snapshot is wired for; asked
        before that, the base method would find no projection and do nothing.
        """
        self._setup_projections()
        super().enable_source_snapshot()

    def update_history_fn(self):
        r"""Copy current :math:`\psi` to ``psi_star[0]`` via evaluation or projection.

        Three routes, in order of preference: direct nodal copy when
        tracking a mesh variable with the same layout; pointwise
        evaluation of ``psi_fn``; an L2 projection for expressions that
        ``evaluate`` cannot handle (e.g. containing derivatives).
        """
        if self._psi_meshVar is not None:
            try:
                self.psi_star[0].data[...] = self._psi_meshVar.data[...]
                return
            except ValueError:
                # Sanctioned fallthrough: the tracked variable's nodal
                # layout differs from psi_star's (different degree /
                # continuity), so the direct copy cannot broadcast —
                # evaluate psi_fn at psi_star's own nodes instead.
                pass

        try:
            self.psi_star[0].data[...] = np.asarray(_to_nondim_ndarray(_history_evaluate(
                self.psi_fn,
                self.psi_star[0].coords,
                evalf=self.evalf,
            ))).reshape(-1, max(self.psi_fn.shape))
        except Exception:
            # Sanctioned fallback: evaluate() cannot interpolate
            # expressions containing derivatives (e.g. flux terms) —
            # project them onto psi_star[0] instead.
            self._setup_projections()
            self._psi_star_projection_solver.solve()

    def initialise_history(self):
        r"""Initialize all history slots to the current value of :math:`\psi`.

        Called automatically on the first ``update_pre_solve``. Can also
        be called manually after setting initial conditions to ensure
        the history chain starts from the correct state.
        """
        self.update_history_fn()

        ### set up all history terms to the initial values
        for i in range(self.order - 1, 0, -1):
            self.psi_star[i].data[...] = self.psi_star[0].data[...]

        self._history_initialised = True
        return

    def set_initial_history(self, values, dt=None):
        r"""Plant history values for BDF restart or analytical IC.

        The values are what the history stores: for a stress history whose
        model stores the log-conformation, ``log(sigma/G + I)``.

        Bypasses the automatic ``effective_order`` ramp so the very
        first solve runs at the full BDF order rather than starting at
        BDF-1. Use this when you have known values at :math:`t` and
        past times — e.g. an analytical periodic solution, or a
        checkpointed history loaded from disk.

        Parameters
        ----------
        values : sequence of length ``self.order``
            ``values[k]`` is :math:`\psi` at :math:`t - k\,\Delta t`,
            i.e. ``values[0]`` is the current state. Each entry must
            be assignable to ``psi_star[k].array`` — either an array
            of matching shape, or a scalar that broadcasts.
        dt : float, optional
            Uniform timestep assumed between history slots. Required
            for ``order >= 2`` to seed correct multistep coefficients
            on the first solve. Ignored for ``order = 1``.
        """
        if len(values) != self.order:
            raise ValueError(
                f"set_initial_history requires {self.order} value(s) "
                f"(one per history slot, including the current state); "
                f"got {len(values)}."
            )
        for k, val in enumerate(values):
            self.psi_star[k].array[...] = val
        self._history_initialised = True
        self._n_solves_completed = self.order
        if dt is not None:
            self._dt_history = [float(dt)] * self.order
        elif self.order >= 2:
            warnings.warn(
                "set_initial_history called with order >= 2 but no "
                "dt — variable-dt BDF coefficients will be wrong on "
                "the first solve. Pass dt=<timestep> to suppress.",
                stacklevel=2,
            )
        return

    def update(
        self,
        dt,
        evalf: Optional[bool] = False,
        verbose: Optional[bool] = False,
    ):
        """Update history (alias for ``update_pre_solve``)."""
        self.update_pre_solve(dt, evalf, verbose)
        return

    def update_pre_solve(
        self,
        dt,
        evalf: Optional[bool] = False,
        verbose: Optional[bool] = False,
        store_result: Optional[bool] = True,
    ):
        """Pre-solve: auto-initialise history and apply advection correction.

        ``store_result`` is accepted for interface parity with the
        semi-Lagrangian flavour (which can sample without storing) and is not
        used here: this flavour has nothing to sample.

        On the first call, automatically initialises history from the
        current field values. If V_fn is set, also applies an explicit
        grid-based advection correction so that bdf() approximates the
        material derivative Dφ/Dt rather than ∂φ/∂t.
        """
        self._dt = dt = self._nondim_timestep(dt)

        if not self._history_initialised:
            self.initialise_history()

        # Update coefficient values for current effective_order and dt
        _update_bdf_values(self._bdf_coeffs, self.effective_order, self._dt, self._dt_history)
        _update_am_values(self._am_coeffs, self.effective_order, self.theta)

        self._carry_history(dt, evalf=evalf, verbose=verbose)

        # Freeze the projection's source input at psi_star[0] as carried to
        # this step, the history the solve reads. It must follow the carry:
        # taken before it, the stored stress is rebuilt from the field that
        # has not moved.
        self._refresh_source_snapshot()

        return

    def _carry_history(self, dt, evalf=False, verbose=False):
        """Carry the stored history over the step: the explicit split correction."""
        if self.V_fn is not None and dt is not None and self._advection_mode == "split":
            self._apply_split_advection(dt, evalf)

    def _apply_split_advection(self, dt, evalf=False):
        """Explicit operator-splitting correction: ``psi_star[0] -= dt (V . grad) psi``."""
        coords = self.psi_star[0].coords
        dim = self.mesh.dim
        X = self.mesh.X

        # Build u·∇φ symbolically for each component of psi_fn
        # psi_fn is a Matrix; V_fn is also a Matrix. For scalar
        # psi_fn the shape is (1,1); for vector it is (1,dim).
        psi = self.psi_fn
        V = self.V_fn
        # Every stored component: a symmetric tensor stores its upper triangle,
        # each through the variable's own layout; a scalar or vector stores its
        # flat entries in order.
        level_0 = self.psi_star[0]
        rows, cols = psi.shape
        if self.vtype == uw.VarType.SYM_TENSOR:
            pairs = [(i, j) for i in range(rows) for j in range(i, cols)]
        else:
            pairs = [(i, j) for i in range(rows) for j in range(cols)]
        tensor = self.vtype in (uw.VarType.SYM_TENSOR, uw.VarType.TENSOR)

        for flat, (i, j) in enumerate(pairs):
            # u . grad(phi) for this component
            advection_expr = sum(V[k] * psi[i, j].diff(X[k]) for k in range(dim))
            advection_vals = _history_evaluate(
                advection_expr, coords, evalf=evalf,
            ).reshape(-1)
            column = level_0._data_layout(i, j) if tensor else flat
            level_0.data[:, column] -= dt * advection_vals

    def update_post_solve(
        self,
        dt,
        evalf: Optional[bool] = False,
        verbose: Optional[bool] = False,
    ):
        r"""Shift history chain after solve: :math:`\psi^{*n} \leftarrow \psi^{*(n-1)}`.

        A history committed this step (a flux projected into level 0 and the
        levels shifted by :meth:`commit_flux_to_history`) is already placed:
        shifting again pushes the new value straight into level 1 and loses the
        level it should hold. Invisible at order 1, a 150-fold error at order 2
        on the analytic Maxwell shear box.
        """
        self._dt = dt = self._nondim_timestep(dt)

        if verbose and uw.mpi.rank == 0:
            print(f"Update {self.psi_fn}", flush=True)

        # Record timestep history for variable-dt BDF
        for i in range(self.order - 1, 0, -1):
            self._dt_history[i] = self._dt_history[i - 1]
        self._dt_history[0] = dt
        self._note_history_shift(dt)

        if self._history_committed:
            self._history_committed = False
        else:
            ### copy values down the chain
            for i in range(self.order - 1, 0, -1):
                self.psi_star[i].data[...] = self.psi_star[i - 1].data[...]

            ### update the history fn
            self.update_history_fn()

        if self._n_solves_completed < self.order:
            self._n_solves_completed += 1

        return


class EulerianSUPG(Eulerian):
    r"""Eulerian history manager that assembles its transport: implicit advection with SUPG.

    The transport plugin of the Eulerian solvers. It holds the history of
    one unknown on the mesh, as :class:`Eulerian` does, and contributes the
    three terms a solver composes its residual from: the time derivative of
    the multistep scheme, the implicit advection
    :math:`\sum_k w_k\,(\mathbf{a}_k\cdot\nabla)\psi^{(k)}` applied
    component-wise to a scalar, a vector or a tensor unknown, and the
    streamline-upwind Petrov-Galerkin flux :math:`\tau\,R\otimes\mathbf{a}`
    of the solver's strong residual :math:`R`. The same solver takes a
    :class:`SemiLagrangian` history in its place: that flavour answers zero
    for the advection and the flux because its history is already traced
    back along the characteristics.

    ``V_fn`` is data: the velocity the transport uses at the new level. The
    nonlinearity of a self-advected unknown lives in what ``V_fn`` is (the
    unknown's own symbol for Newton, an extrapolated or Picard field for a
    linear step), and ``V_fn_history`` names the velocity at the stored
    levels when it is not ``V_fn`` (the stored velocity itself for momentum).

    The stabilisation parameter is

    .. math::
        \tau = \frac{w}{\sqrt{(C_t c_0/\Delta t)^2 + (C_u|\mathbf{a}|/h)^2 + (C_\kappa\kappa/h^2)^2}}

    (``tau_shape="inverse_sum"``) with :math:`h` the local cell size,
    :math:`c_0` the leading multistep coefficient, :math:`\kappa` the
    :attr:`diffusivity` the solver declares (the diffusivity of a scalar,
    :math:`\eta/\rho` for momentum, zero for a transported stress) and
    :math:`w` the product of ``supg_weight`` and the cell-Péclet weight
    :math:`Pe^2/(Pe^2 + Pe_c^2)`, :math:`Pe = |\mathbf{a}|h/2\kappa`, which
    switches the term off where diffusion dominates. ``"brooks_hughes"`` and
    ``"doubly_asymptotic"`` are the optimal 1-D shapes, each capped by the
    transient term. Every weight is a runtime constant of the kernels.

    Parameters
    ----------
    mesh, psi_fn, vtype, degree, continuous, varsymbol, verbose, bcs, smoothing
        As for :class:`Eulerian`; ``psi_fn`` is the unknown's MeshVariable.
    V_fn : MeshVariable or sympy row Matrix
        The advecting velocity, ``(1, dim)``.
    order : int, default 1
        1 is the theta rule (Crank-Nicolson at ``theta=0.5``), 2 and 3 BDF.
    theta : float, optional
        Crank-Nicolson blend at order 1 (0.5 default; 1.0 backward Euler).
        Orders 2 and 3 take ``theta=1.0`` and refuse anything else.
    diffusivity : expression, default 0
        What :math:`\tau` sees as the diffusive rate; a solver sets it from
        its constitutive model when it builds its flux.
    supg_weight, tau_weights, tau_shape, peclet_weight
        The stabilisation knobs described above.
    num_components : tuple, optional
        The history variable shape when ``vtype`` is ``MATRIX``.
    """

    _TAU_SHAPES = ("inverse_sum", "brooks_hughes", "doubly_asymptotic")

    @timing.routine_timer_decorator
    def __init__(
        self,
        mesh: uw.discretisation.Mesh,
        psi_fn,
        V_fn,
        vtype: uw.VarType,
        degree: int,
        continuous: bool,
        order: int = 1,
        theta: Optional[float] = None,
        varsymbol: Optional[str] = r"u",
        verbose: Optional[bool] = False,
        bcs=None,
        smoothing: float = 0.0,
        diffusivity=0,
        supg_weight: float = 1.0,
        tau_weights=(2.0, 2.0, 4.0),
        tau_shape: str = "inverse_sum",
        peclet_weight: float = 4.0,
        num_components=None,
        transport_on_update: bool = False,
        units=None,
    ):
        order = int(order)
        if order not in (1, 2, 3):
            raise ValueError(f"order must be 1, 2 or 3, not {order}.")
        theta = float(theta) if theta is not None else (0.5 if order == 1 else 1.0)
        if theta != 1.0 and order != 1:
            raise ValueError(
                "theta applies at order 1 only (0.5 is Crank-Nicolson, 1.0 is "
                "backward Euler); order 2 and 3 take theta=1.0 (a BDF stencil "
                "pairs with terms at n+1, not with a centred flux)."
            )
        if tau_shape not in self._TAU_SHAPES:
            raise ValueError(f"tau_shape must be one of {self._TAU_SHAPES}, got {tau_shape!r}")

        # A caller's list is kept BY REFERENCE on purpose: a solver passes its
        # live essential_bcs so conditions added later reach the projections.
        # Only the default gets a fresh list, never a shared one.
        super().__init__(
            mesh, psi_fn, vtype, degree, continuous, V_fn=None, theta=theta,
            varsymbol=varsymbol, verbose=verbose, bcs=[] if bcs is None else bcs,
            order=order, smoothing=smoothing, num_components=num_components, units=units,
        )
        self._advection_mode = "assembled"
        self._integrator = "am" if order == 1 else "bdf"
        # When the unknown is not the solver's own (a stress carried by a Stokes
        # solve, say) the manager transports its history itself, on the grid,
        # in place of a semi-Lagrangian trace-back. See _transport_history.
        self.transport_on_update = bool(transport_on_update)
        self._transport_theta = 0.5
        self._transport_flat = None
        self._transport_old = None
        self._transport_solver = None
        self._inflow_value = None
        self.V_fn = V_fn
        self.V_fn_history = None
        self.diffusivity = diffusivity
        self._tau_shape = str(tau_shape)
        # Exact, so 4 Pe_c^2 prints and cancels as 64, not 64.0.
        self._peclet_weight = sympy.nsimplify(peclet_weight, rational=True)

        # The stabilisation knobs are runtime constants.
        tag = self.instance_number
        unique = dict(_unique_name_generation=True)
        self._supg_weight = _UWexpression(
            rf"w^{{\mathrm{{SUPG}}}}_{{{tag}}}", 1.0, "SUPG term weight (0 = Galerkin)", **unique)
        self._tau_weights = [
            _UWexpression(rf"C^{{\tau}}_{{t,{tag}}}", 2.0, "tau transient weight", **unique),
            _UWexpression(rf"C^{{\tau}}_{{u,{tag}}}", 2.0, "tau advective weight", **unique),
            _UWexpression(rf"C^{{\tau}}_{{\kappa,{tag}}}", 4.0, "tau diffusive weight", **unique),
        ]
        self.supg_weight = supg_weight
        self.tau_weights = tau_weights

    # ----- data -----

    @property
    def V_fn(self):
        """The advecting velocity at the new level, ``(1, dim)``."""
        return self._V_fn

    @V_fn.setter
    def V_fn(self, value):
        self._V_fn = None if value is None else _as_row_vector(value, self.mesh.cdim)

    @property
    def integrator(self) -> str:
        return self._integrator

    def advecting_velocity(self, level: int = 0):
        """The velocity carrying the unknown at ``states()[level]``."""
        if level == 0 or not self.V_fn_history:
            return self.V_fn
        return _as_row_vector(self.V_fn_history[level - 1], self.mesh.cdim)

    @property
    def tau_shape(self) -> str:
        return self._tau_shape

    @property
    def peclet_weight(self) -> float:
        return float(self._peclet_weight)

    @property
    def supg_weight(self) -> float:
        """Scale of the SUPG term: 1 (default) or 0 for plain Galerkin. No rebuild."""
        return float(self._supg_weight.sym)

    @supg_weight.setter
    def supg_weight(self, value):
        self._supg_weight.sym = float(value)

    @property
    def tau_weights(self):
        r"""The weights :math:`(C_t, C_u, C_\kappa)` of the three terms in :math:`\tau`."""
        return tuple(float(w.sym) for w in self._tau_weights)

    @tau_weights.setter
    def tau_weights(self, values):
        for w, v in zip(self._tau_weights, values):
            w.sym = float(v)

    # ----- the contract -----

    def _convective(self, a, psi):
        r"""``(a . grad) psi`` entry by entry, a matrix of ``psi``'s shape."""
        # velocity components: one per EMBEDDING dimension (three on a surface mesh)
        dim = self.mesh.cdim
        grad = self.mesh.vector.gradient

        def entry(r, c):
            g = grad(psi[r, c])
            return sum(a[0, i] * g[0, i] for i in range(dim))

        return sympy.Matrix(*psi.shape, entry)

    def advection(self):
        r""":math:`\sum_k w_k\,(\mathbf{a}_k\cdot\nabla)\psi^{(k)}` over the levels of the scheme."""
        total = sympy.zeros(*self._unknown_shape())
        for k, (w, psi_k) in enumerate(zip(self.spatial_weights(), self.states())):
            if w == 0:
                continue
            total = total + w * self._convective(self.advecting_velocity(k), psi_k)
        return total

    def tau(self):
        r"""The stabilisation parameter :math:`\tau` (times the weights)."""
        # velocity components: one per EMBEDDING dimension (three on a surface mesh)
        dim = self.mesh.cdim
        a = self.advecting_velocity(0)
        a_mag2 = sum(a[0, i] ** 2 for i in range(dim))
        h = self.mesh.cell_size()
        nu = self.diffusivity
        if self.integrator == "bdf":
            c0 = self.bdf_coefficient_expressions[0]
        else:
            c0 = sympy.Integer(1)
        ct, cu, cv = self._tau_weights
        transient = (ct * c0 / self._delta_t) ** 2
        weight = self._supg_weight
        # The regulariser that keeps every denominator finite is the library's
        # named vanishing value, so the form prints it as a symbol.
        eps = uw.maths.functions.vanishing
        if self._peclet_weight > 0.0:
            # Pe^2 / (Pe^2 + Pe_c^2) written without dividing by nu (1 for nu = 0).
            ah2 = a_mag2 * h ** 2
            weight = weight * ah2 / (ah2 + 4 * self._peclet_weight ** 2 * nu ** 2 + eps)
        if self._tau_shape == "inverse_sum":
            advective = (cu * sympy.sqrt(a_mag2) / h) ** 2
            viscous = (cv * nu / h ** 2) ** 2
            return weight / sympy.sqrt(transient + advective + viscous + eps)
        # The 1-D optimal shapes: tau = (h / 2|a|) xi(Pe), Pe = |a| h / (2 nu).
        a_mag = sympy.sqrt(a_mag2 + eps)
        Pe = a_mag * h / (2 * nu + eps)      # finite at zero diffusivity (the default)
        if self._tau_shape == "brooks_hughes":
            xi = 1 / sympy.tanh(Pe) - 1 / Pe      # coth is not C99: the printer would rewrite it through exp
        else:
            xi = sympy.Min(Pe / 3, 1)
        tau_steady = h / (2 * a_mag) * xi
        return weight / sympy.sqrt(transient + 1 / (tau_steady ** 2 + eps))

    def stabilisation_flux(self, R):
        r"""The SUPG flux :math:`\tau\,R\otimes\mathbf{a}`, one row per component of ``R``.

        ``R`` is the solver's strong residual of the unknown's shape (first
        derivatives only). The result has shape ``(len(R), dim)``: for a
        scalar the row :math:`\tau R\mathbf{a}`, for a vector
        :math:`F_{ij} = \tau R_i a_j`.
        """
        R = _as_matrix(R)
        column = R.reshape(len(R), 1)
        return self.tau() * (column * self.advecting_velocity(0))

    applies_inflow_value = True

    @_DDtBase.inflow_value.setter
    def inflow_value(self, value):
        """As the base class, and then drop the transport solver: this flavour
        compiles the condition into the weak form, so the solver is stale."""
        _DDtBase.inflow_value.fset(self, value)
        self._transport_solver = None

    # ----- transporting the history on the grid -----

    def _transport_components(self):
        """Independent components of the history variable as ``(i, j)`` pairs.

        A symmetric tensor contributes its upper triangle; every other shape
        contributes every entry.
        """
        rows, cols = self.psi_star[0].shape
        if self.vtype == uw.VarType.SYM_TENSOR:
            return [(i, j) for i in range(rows) for j in range(i, cols)]
        return [(i, j) for i in range(rows) for j in range(cols)]

    @property
    def transport_theta(self) -> float:
        r"""Blend of the transport step: 0.5 Crank-Nicolson (default), 1 backward Euler.

        Distinct from :attr:`theta`, which weights the SCHEME's spatial terms at
        each stored level. The transport of a history level is a time
        discretisation of the same physical step as the scheme around it, so it
        must be of the same order: backward Euler here is first order and costs
        a factor of eight on uniform translation (0.0139 against 0.109 at
        Courant 0.6). There is no reason to lower it; the setter exists to make
        that measurable rather than to recommend it.
        """
        return self._transport_theta

    @transport_theta.setter
    def transport_theta(self, value):
        value = float(value)
        if not 0.0 < value <= 1.0:
            raise ValueError(f"transport_theta must be in (0, 1], not {value}.")
        self._transport_theta = value

    def _transport_residual(self, solver):
        r"""Strong residual of one transport step, one entry per component.

        The theta rule at :attr:`transport_theta`, Crank-Nicolson by default.
        """
        # velocity components: one per EMBEDDING dimension (three on a surface mesh)
        dim = self.mesh.cdim
        S, S_old = solver.u.sym, self._transport_old.sym
        gradient = self.mesh.vector.gradient
        a = self.advecting_velocity(0)
        theta = self._transport_theta
        entries = []
        for k in range(S.shape[1]):
            new = sum(a[0, i] * gradient(S[0, k])[0, i] for i in range(dim))
            old = sum(a[0, i] * gradient(S_old[0, k])[0, i] for i in range(dim))
            entries.append((S[0, k] - S_old[0, k]) / self._delta_t
                           + theta * new + (1 - theta) * old)
        return sympy.Matrix([entries])

    def _transport_flux(self, solver):
        """The SUPG flux of the transport step, one row per component."""
        return self.stabilisation_flux(self._transport_residual(solver))

    def _build_transport_solver(self):
        """The implicit SUPG solve that carries one history level over a step.

        The history's independent components are flattened onto one matrix
        variable and marched together: backward Euler in time (the step is a
        transport within a step, not the scheme's own time discretisation),
        the manager's advecting velocity and its stabilisation parameter. No
        boundary condition is imposed: the transported quantity is not the
        solver's unknown and what enters at an inflow is the caller's to say.
        """
        from underworld3.utilities._api_tools import Template

        components = len(self._transport_components())
        tag = self.instance_number
        self._transport_flat = uw.discretisation.MeshVariable(
            f"psi_transport_{tag}", self.mesh, (1, components),
            vtype=uw.VarType.MATRIX, degree=self.degree,
            continuous=self.continuous, varsymbol=rf"{{\psi^{{T}}_{{{tag}}}}}")
        self._transport_old = uw.discretisation.MeshVariable(
            f"psi_transport_old_{tag}", self.mesh, (1, components),
            vtype=uw.VarType.MATRIX, degree=self.degree,
            continuous=self.continuous, varsymbol=rf"{{\psi^{{T-}}_{{{tag}}}}}")

        class _HistoryTransport(uw.systems.SNES_MultiComponent):
            F0 = Template(r"f_0", lambda solver: solver._manager._transport_residual(solver),
                          "Transport of a history level: time derivative and advection.")
            F1 = Template(r"\mathbf{F}_1", lambda solver: solver._manager._transport_flux(solver),
                          "The SUPG flux of the transported history level.")

        solver = _HistoryTransport(self.mesh, u_Field=self._transport_flat, verbose=self.verbose)
        solver._manager = self
        solver.constitutive_model = uw.constitutive_models.Constitutive_Model
        if self._inflow_value is not None:
            # The inflow condition, weakly: on each exterior face once, the term is the
            # NEGATIVE part of u.n, so it is active exactly where the flow enters
            # and vanishes where it leaves. Walls (u.n = 0) contribute nothing,
            # so no boundary needs naming and a migrating inflow patch is covered.
            a = self.advecting_velocity(0)
            normal_flow = sum(a[0, i] * self.mesh.Gamma[i] for i in range(self.mesh.dim))
            entering = sympy.Min(normal_flow, 0)
            indices = self._transport_components()
            incoming = self._inflow_record()
            # Sign: `entering` is non-positive, so -entering is |u.n| on the
            # inflow and zero elsewhere, and the term is dissipative in
            # (sigma - sigma_in). With the sign the other way it amplifies:
            # measured on the cylinder, the stress reached 16 within ten steps.
            condition = sympy.Matrix([[
                -entering * (self._transport_flat.sym[0, k] - incoming[i, j])
                for k, (i, j) in enumerate(indices)]])
            for boundary in self.mesh._boundaries_covering_the_exterior_once():
                solver.add_natural_bc(condition, boundary.name)
        solver.petsc_options["snes_rtol"] = 1.0e-8
        solver.petsc_options["ksp_rtol"] = 1.0e-9
        solver.petsc_options["ksp_type"] = "gmres"
        solver.petsc_options["pc_type"] = "asm"
        solver.petsc_options["sub_pc_type"] = "ilu"
        self._transport_solver = solver
        return solver

    def _transport_history(self, dt, verbose=False):
        """Carry every stored level forward by one step of the flow.

        Each level is transported once per step, so the level that is two
        steps old has been carried twice: the grid counterpart of sampling
        the semi-Lagrangian trace-back at two departure points.
        """
        if self._transport_solver is None:
            self._build_transport_solver()
        indices = self._transport_components()
        flat, previous = self._transport_flat, self._transport_old

        for level in range(self.order):
            history = self.psi_star[level]
            for k, (i, j) in enumerate(indices):
                flat.data[:, k] = np.asarray(history.data[:, history._data_layout(i, j)])
            previous.data[...] = np.asarray(flat.data)
            self._transport_solver.solve(verbose=verbose)
            for k, (i, j) in enumerate(indices):
                values = np.asarray(flat.data[:, k])
                history.data[:, history._data_layout(i, j)] = values

    def _carry_history(self, dt, evalf=False, verbose=False):
        """When this manager owns the transport of its history, carry every
        level forward by one step."""
        if self.transport_on_update and self.V_fn is not None and dt:
            self._transport_history(dt, verbose=verbose)

    def _object_viewer(self):
        from IPython.display import Latex, display

        super()._object_viewer()
        display(Latex(r"$\quad\mathbf{a} = $ " + self.V_fn._repr_latex_()))
        display(Latex(rf"$\quad$ integrator: {self.integrator}, tau shape: {self.tau_shape}"))


class CharacteristicTrace:
    r"""Departure points and cached velocity levels for one advecting
    velocity on one mesh, shared by every history that follows it.

    The mathematics of a history term stays with the term: its symbols,
    its BDF / Adams-Moulton stencils, its view. What the terms share is the
    evaluation behind them: the characteristic traced back from a node set,
    and the velocity levels :math:`v^{n-1}, v^{n-2}, \dots` cached by
    EVALUATION at the true nodes, so any expression for ``V_fn`` (a
    variable, ``-v``, ``v/2``, ``c(t)\,v``) is carried as it was then.

    A solver creates one trace per advecting velocity and attaches it to
    each history manager (:meth:`_DDtBase.attach_characteristics`); a
    manager used on its own owns a private one. Within a step every request
    for the same node set and the same segment structure is served from the
    cache, so two histories on the same nodes cost one trace, and the older
    slots of a one-segment history cost nothing beyond the first.

    Steps are delimited by :meth:`begin_step` (clears the cache) and
    :meth:`finish_step` (records the velocity used this step as
    :math:`v^{n-1}`), called by the solver that owns the trace, or by the
    manager when the trace is private.

    A segment is ``("first", 0, dt)``: from the launch points, start velocity
    :math:`v^n` (``V_fn`` live), mid-time velocity
    :math:`v^n + \tfrac{r}{2}(v^n - v^{n-1})`, :math:`r` the ratio of the step
    to the last (``V_fn`` alone until a level is recorded, or with
    ``midtime_velocity=False``); or ``("older", k, dt)``:
    one more step back through cached levels, start :math:`v^{n-k}`, mid
    :math:`\tfrac12 (v^{n-k} + v^{n-k-1})`. A chain of segments is cached by
    prefix, so slot ``k`` of a multi-segment history extends slot ``k-1``.
    """

    _next_instance = 0

    def __init__(self, mesh, V_fn, midtime_velocity=True):
        self.mesh = mesh
        self.V_fn = V_fn
        self.midtime_velocity = midtime_velocity
        self.instance_number = CharacteristicTrace._next_instance
        CharacteristicTrace._next_instance += 1
        self._levels = [None]          # index k >= 1 holds v^{n-k}
        self._levels_valid = 0         # levels 1..valid hold a recorded velocity
        self._cache = {}
        self._step = 0
        self._dt = None
        self._recorded_dt = None       # length of the step that began with v^{n-1}
        self.n_velocity_evaluations = 0
        self.n_cache_hits = 0

    # -- the velocity ---------------------------------------------------------

    def V_matrix(self):
        return _velocity_row(self.V_fn, self.mesh.cdim)

    def velocity_degree(self):
        _, varfns, _ = uw.function.expressions.mesh_vars_in_expression(self.V_matrix())
        degs = [fn.meshvar().degree for fn in varfns]
        return max(degs) if degs else 2

    def velocity_units(self):
        units = uw.get_units(self.V_matrix())
        if units is not None and not uw.get_default_model().has_units():
            units = None
        return units

    def _new_level(self, k):
        snap = uw.discretisation.MeshVariable(
            f"vtrace_{self.instance_number}_n{k}", self.mesh, self.mesh.cdim,
            degree=self.velocity_degree(), continuous=True,
            varsymbol=rf"{{ V^{{ (n-{k}) }}_{{ [{self.instance_number}] }} }}",
            units=self.velocity_units(),
        )
        snap.remesh_policy = RemeshPolicy.CARRY
        snap._remesh_managed_by = self
        return {"var": snap, "expr": snap.sym}

    def ensure_levels(self, n):
        """Make cached levels ``1 .. n-1`` exist (level 0 is ``V_fn`` live)."""
        while len(self._levels) < n:
            self._levels.append(self._new_level(len(self._levels)))

    def level_expr(self, k):
        if k == 0:
            return self.V_matrix()
        self.ensure_levels(k + 1)
        return self._levels[k]["expr"]

    def level_valid(self, k):
        return k == 0 or k <= self._levels_valid

    def _evaluate_into(self, level):
        vals = _history_evaluate(self.V_matrix(), np.asarray(level["var"].coords_nd))
        vals = _to_nondim_ndarray(vals, units=self.velocity_units())
        level["var"].data[...] = np.asarray(vals).reshape(-1, self.mesh.cdim)

    def initialise_levels(self, n):
        """Every cached level ``1 .. n-1`` <- ``V_fn`` now (a history starting
        from rest in time: the older velocities are the current one)."""
        self.ensure_levels(n)
        if n > 1:
            self._evaluate_into(self._levels[1])
            for k in range(2, n):
                self._levels[k]["var"].data[...] = self._levels[1]["var"].data[...]
        self._levels_valid = max(self._levels_valid, n - 1)

    def record_velocity(self):
        """Shift the cached levels and record ``V_fn`` now as :math:`v^{n-1}`."""
        if len(self._levels) < 2:
            return
        for k in range(len(self._levels) - 1, 1, -1):
            self._levels[k]["var"].data[...] = self._levels[k - 1]["var"].data[...]
        self._evaluate_into(self._levels[1])
        self._levels_valid = min(self._levels_valid + 1, len(self._levels) - 1)

    def midtime_expr(self, dt=None):
        r"""The velocity at the middle of a step of length ``dt``,
        :math:`v^n + \tfrac{r}{2}(v^n - v^{n-1})` with
        :math:`r = \Delta t / \Delta t_{n-1}` the ratio of this step to the one
        that began with :math:`v^{n-1}` (:math:`\tfrac32 v^n - \tfrac12 v^{n-1}`
        for equal steps, and when either length is unknown); or :math:`v^n` alone
        until a level is recorded."""
        if not self.midtime_velocity:
            return self.V_matrix()
        self.ensure_levels(2)
        if not self.level_valid(1):
            return self.V_matrix()
        half_ratio = _step_ratio(dt, self._recorded_dt) / 2
        return self.V_matrix() * (1 + half_ratio) - self.level_expr(1) * half_ratio

    def velocity_at(self, expr, coords, use_global=False, evalf=False,
                    subtract_v_mesh=False, v_mesh_var=None):
        """``expr`` (a velocity expression) at ``coords``, as a plain
        non-dimensional ``(N, dim)`` array. Node points are rank-local and
        use ``evaluate``; points that may have left the partition route
        through ``global_evaluate``. With ``subtract_v_mesh`` the mesh
        velocity sampled at the same points is removed (ALE), after the
        evaluation so it inherits the unit treatment of ``V_fn``."""
        self.n_velocity_evaluations += 1
        if use_global:
            v_result = _history_global_evaluate(expr, coords, evalf=evalf)
            if subtract_v_mesh:
                v_result = v_result - _history_global_evaluate(v_mesh_var.sym, coords, evalf=evalf)
        else:
            v_result = _history_evaluate(expr, coords)
            if subtract_v_mesh:
                v_result = v_result - _history_evaluate(v_mesh_var.sym, coords)
        if isinstance(v_result, UnitAwareArray):
            v_at_pts = v_result[:, 0, :]
            if not isinstance(v_at_pts, UnitAwareArray):
                v_at_pts = UnitAwareArray(v_at_pts, units=v_result.units)
        else:
            v_at_pts = np.asarray(v_result)
            v_at_pts = v_at_pts[:, 0, :] if v_at_pts.ndim == 3 else v_at_pts
        out = _to_nondim_ndarray(v_at_pts, units=uw.get_units(self.V_fn))
        return np.asarray(out).reshape(coords.shape[0], self.mesh.cdim)

    # -- the steps and the trace -----------------------------------------------

    def _step_state(self):
        """What the trace carries from one step to the next: how many recorded
        velocity levels are valid (which decides the mid-time velocity of the
        next trace-back), the step count and the last step length. The levels'
        values are mesh variables and travel with the fields."""
        return {"levels_valid": int(self._levels_valid), "step": int(self._step),
                "dt": self._dt, "recorded_dt": self._recorded_dt}

    def _restore_step_state(self, record):
        """Put back a :meth:`_step_state` record; ``None`` (a trace made after
        the record was taken) returns the trace to its state before any step,
        as does any entry a record lacks."""
        record = record or {}
        self._levels_valid = int(record.get("levels_valid", 0))
        self._step = int(record.get("step", 0))
        self._dt = record.get("dt")
        self._recorded_dt = record.get("recorded_dt")
        self._cache.clear()

    def begin_step(self, dt):
        self._step += 1
        self._dt = _as_float(dt)       # non-dimensional, as the segments use
        self._cache.clear()

    def finish_step(self, dt=None):
        """The velocity used this step becomes :math:`v^{n-1}`; ``dt`` is the
        step's length, by default the one :meth:`begin_step` was given."""
        self.record_velocity()
        self._recorded_dt = self._dt if dt is None else _as_float(dt)

    def _segment_exprs(self, seg):
        kind, k, _ = seg
        if kind == "first":
            return self.V_matrix(), self.midtime_expr(seg[2])
        half = sympy.Rational(1, 2)
        return self.level_expr(k - 1), (self.level_expr(k - 1) + self.level_expr(k)) * half

    def departure_points(self, key, X0, segments, evalf=False, X_eval=None,
                         clamp_final=True, subtract_v_mesh=False, v_mesh_var=None):
        r"""Trace ``X0`` back through ``segments`` (RK2 midpoint each):
        ``x_mid = x - dt/2 v_start(x)``, ``x_dep = x - dt v_mid(x_mid)``.

        ``key`` names the launch node set (a variable's ``_basis_key`` plus
        a tag); ``X_eval`` are the points where the first
        segment's start velocity is evaluated when they differ from ``X0``.
        Midpoints are
        clamped to the domain; the last point is clamped unless
        ``clamp_final`` is False (old-frame reach-back).
        """
        clamp = self.mesh.return_coords_to_bounds
        vm = id(v_mesh_var) if subtract_v_mesh else None
        X = np.asarray(X0)
        for j in range(len(segments)):
            last = j == len(segments) - 1
            clamp_this = clamp_final or not last
            ckey = (key, tuple(segments[: j + 1]), clamp_this, subtract_v_mesh, vm)
            hit = self._cache.get(ckey)
            if hit is not None:
                self.n_cache_hits += 1
                X = hit
                continue
            kind, k, dt = segments[j]
            v_start, v_mid = self._segment_exprs(segments[j])
            X_start = X_eval if (j == 0 and X_eval is not None) else X
            v0 = self.velocity_at(v_start, X_start, use_global=j > 0, evalf=evalf,
                                  subtract_v_mesh=subtract_v_mesh, v_mesh_var=v_mesh_var)
            Xm = X - v0 * (0.5 * dt)
            if clamp is not None:
                Xm = clamp(Xm)
            vmid = self.velocity_at(v_mid, Xm, use_global=True, evalf=evalf,
                                    subtract_v_mesh=subtract_v_mesh, v_mesh_var=v_mesh_var)
            X = X - vmid * dt
            if clamp is not None and clamp_this:
                X = clamp(X)
            self._cache[ckey] = X
        return X


def share_characteristics(*managers, midtime_velocity=None):
    """One :class:`CharacteristicTrace` for every manager that traces along
    the same velocity on the same mesh; managers that do not trace (Eulerian,
    swarm, symbolic) are left alone. Returns the trace, or None."""
    tracers = [m for m in managers
               if m is not None and hasattr(m, "attach_characteristics") and getattr(m, "V_fn", None) is not None]
    if not tracers:
        return None
    first = tracers[0]
    same = [m for m in tracers
            if m.mesh is first.mesh and (m.V_fn is first.V_fn or sympy.Matrix(_matrix_of(m.V_fn)) == sympy.Matrix(_matrix_of(first.V_fn)))]
    if midtime_velocity is None:
        midtime_velocity = getattr(first, "midtime_velocity", True)
    trace = CharacteristicTrace(first.mesh, first.V_fn, midtime_velocity=midtime_velocity)
    for m in same:
        m.attach_characteristics(trace)
    return trace


def _basis_key_of(var):
    """A variable's node-set key (the enhanced wrapper hides underscore names)."""
    return getattr(var, "_base_var", var)._basis_key


def _matrix_of(V):
    if hasattr(V, "sym") and not isinstance(V, sympy.Basic):
        return V.sym
    return V


# TODO(BUG): a non-symmetric psi_fn under vtype=SYM_TENSOR is silently
# reduced here, and this class keeps the LOWER entry where
# IntegrationPointSemiLagrangian keeps the UPPER one. Measured 2026-09-10 on
# [[1+x, 2+y], [100.0, 3+x*y]]: nodal psi_star -> [[1.45, 100.0], [100.0, 3.21]],
# integration-point -> [[1.46, 2.47], [2.47, 3.21]]. Neither averages and
# neither warns. The integration-point path now warns; this one should too,
# and the two should agree on which triangle wins.
class SemiLagrangian(_DDtBase):
    r"""
    Semi-Lagrangian history manager.

    Manages the semi-Lagrangian update of a mesh variable :math:`\psi`
    across timesteps. The characteristics are traced back from the history
    variable's own nodes (an RK2 mid-point trace in the mesh's
    non-dimensional coordinates) and the field is sampled at the departure
    points with ``uw.function.global_evaluate``. No swarm is allocated or
    used: the departure points are plain coordinate arrays.

    .. math::

        \psi_p^{t-n\Delta t} &\leftarrow \psi_p^{t-(n-1)\Delta t} \\
        \psi_p^{t-(n-1)\Delta t} &\leftarrow \psi_p^{t-(n-2)\Delta t} \cdots \\
        \psi_p^{t-\Delta t} &\leftarrow \psi_p^{t}

    The semi-Lagrangian method traces characteristics backward in time
    to find departure points, providing stable advection without CFL
    restrictions while maintaining accuracy.

    Parameters
    ----------
    mesh : underworld3.discretisation.Mesh
        The computational mesh.
    psi_fn : sympy.Function
        The quantity to advect (typically a mesh variable's symbolic form).
    V_fn : sympy.Function
        Velocity field for advection (e.g., ``stokes.u.sym``).
    vtype : VarType
        Variable type (SCALAR, VECTOR, SYM_TENSOR, etc.).
    degree : int
        Polynomial degree for mesh variable storage.
    continuous : bool
        Whether variables are continuous across element boundaries.
    The departure points are the history variable's own nodes, i.e. the
    tracked field's ``degree`` and ``continuous``; there is no separate
    sampling discretisation (the former ``swarm_degree`` /
    ``swarm_continuous`` were never read, issue #704). Denser sampling at
    the integration points is a separate history manager
    (``IntegrationPointSemiLagrangian``, PR #703).
    varsymbol : str, optional
        LaTeX symbol for display.
    verbose : bool, default=False
        Enable verbose output during updates.
    bcs : list, default=[]
        Boundary conditions for projections.
    order : int, default=1
        Number of history timesteps and, for the time-derivative operator,
        the order of the BDF backward-difference stencil taken *along the
        characteristic*:

        - ``order = 1`` → ``[1, -1]``: single-step difference
          ``(ψ^{n+1} - ψ*)/Δt``. Paired with a trapezoidal (Crank-Nicolson,
          ``theta=0.5``) flux this is the standard **SLCN** scheme — second-
          order accurate even though the stencil and the departure point
          are first-order, because the trapezoidal-along-the-trajectory
          structure recovers the order (Spiegelman & Katz, 2006).
        - ``order = 2`` → ``[3/2, -2, 1/2]``: BDF2 stencil
          ``(3/2 ψ^{n+1} - 2 ψ* + 1/2 ψ**)/Δt``, using two departure
          points. This is the **SL-BDF2** scheme. BDF2 is a one-sided
          implicit method: it expects the *flux evaluated at* ``n+1``
          only, i.e. a Backward-Euler-centred flux (``theta=1.0``), **not**
          Crank-Nicolson. SL-BDF2 reaches the same second order as SLCN but
          avoids the spurious resonance/ringing CN can show on stiff modes
          (Bonaventura et al., 2021).

        .. important::
           BDF (time-derivative) and Adams-Moulton/θ (flux) are *distinct*
           multistep families and must be **paired consistently**: SLCN =
           ``order=1`` + ``theta=0.5``; SL-BDF2 = ``order=2`` + ``theta=1.0``.
           Mixing a BDF2 stencil with a Crank-Nicolson flux (``order=2`` +
           ``theta=0.5``) centres the two sides at different times and is
           **not** a consistent second-order scheme. In
           :class:`~underworld3.systems.solvers.SNES_AdvectionDiffusion` the
           advective ``DuDt`` carries this BDF ``order`` while the diffusive
           ``DFDt`` carries the θ-method flux — set them as a matched pair.
    smoothing : float, default=0.0
        Smoothing parameter for projections.
    preserve_moments : bool, default=False
        Not implemented. Passing ``True`` raises ``NotImplementedError``.
        (The moment-preserving projection this promised was never wired in;
        the parameter is retained so existing call signatures keep working.)
    with_forcing_history : bool, default=False
        When True, allocate an additional ``forcing_star`` MeshVariable
        (matching ``psi_star[0]``'s shape, vtype, degree, continuity) to
        store one history slot for the strain-rate forcing. Required by
        ETD-2 exponential integration of the Maxwell relaxation operator;
        ignored for BDF/AM. Populated each step via
        :meth:`update_forcing_history` (direct nodal evaluation of
        ``forcing_fn`` — typically the constitutive model's strain-rate
        symbol).
    theta : float, default=0.5
        Adams-Moulton θ for the implicit flux integrator at order 1.
        The order-1 AM coefficients are ``[θ, 1-θ]``:

        - ``θ = 0.5`` → Crank-Nicolson (trapezoidal, second-order
          accurate, A-stable). Default, matches legacy SLCN behaviour.
        - ``θ = 1.0`` → Backward Euler (L-stable, monotone for
          diffusion, first-order accurate). Use for stiff parabolic
          terms (under-resolved sharp gradients on deformed cells)
          where CN's lack of L-stability causes sign-flip ringing
          on stiff modes.

        Settable after construction as a property:
        ``adv_diff.DuDt.theta = 1.0``.

    Notes
    -----
    The semi-Lagrangian method is particularly useful for:

    - Advection-dominated problems (high Péclet number)
    - Problems where CFL stability is restrictive
    - Viscoelastic stress advection

    The time-derivative (BDF ``order``) and the diffusive flux integrator
    (Adams-Moulton ``theta``) are separate choices that must be paired
    consistently — see ``order`` and ``theta`` above and the discussion in
    ``docs/advanced/semi-lagrangian-time-integration.md``.

    References
    ----------
    Spiegelman, M., & Katz, R. F. (2006). A semi-Lagrangian Crank-Nicolson
    algorithm for the numerical solution of advection-diffusion problems.
    *Geochemistry, Geophysics, Geosystems*, 7(4).
    https://doi.org/10.1029/2005GC001073

    Bonaventura, L., Calzola, E., Carlini, E., & Ferretti, R. (2021).
    Second order fully semi-Lagrangian discretizations of
    advection-diffusion-reaction systems. *Journal of Scientific Computing*,
    88, 23. https://doi.org/10.1007/s10915-021-01518-8 — SL-BDF2 reaches
    second order while avoiding the spurious resonance of CN-type schemes.

    See Also
    --------
    Eulerian : For fixed-mesh time derivatives without advection.
    Lagrangian : For full particle-following Lagrangian tracking.
    """

    def _adjoint_support(self):
        return (False, "the departure-point trace is differentiable in the velocity, but the interpolation at the departure points is not materialised as an operator")

    @timing.routine_timer_decorator
    def __init__(
        self,
        mesh: uw.discretisation.Mesh,
        psi_fn: sympy.Function,
        V_fn: sympy.Function,
        vtype: uw.VarType,
        degree: int,
        continuous: bool,
        varsymbol: Optional[str] = None,
        verbose: Optional[bool] = False,
        bcs=[],
        order=1,
        smoothing=0.0,
        preserve_moments=False,
        with_forcing_history: bool = False,
        monotone_mode: Optional[str] = None,
        theta: float = 0.5,
        old_frame_traceback: bool = False,
        midtime_velocity: bool = True,
        units=None,
    ):
        super().__init__()

        self.mesh = mesh
        self.bcs = bcs
        self.verbose = verbose
        self.degree = degree
        self.continuous = continuous
        self._psi_fn = psi_fn
        self.V_fn = V_fn
        self.order = order
        # Mid-point velocity of the RK2 trace at the mid TIME (v^n extrapolated
        # half a step with the step ratio); False reproduces the pre-2026-09
        # v^n-only trace.
        self.midtime_velocity = bool(midtime_velocity)
        if preserve_moments:
            raise NotImplementedError(
                "preserve_moments is not currently implemented"
            )
        self.preserve_moments = preserve_moments
        self.with_forcing_history = with_forcing_history
        # Monotonicity limiter for the SL trace-back result. Bound
        # the FE-interpolated upstream sample to the local data range
        # of psi_star at each trace-back point. Cures the FE Lagrange
        # overshoot pattern in cells with sharp gradients while
        # preserving FE accuracy elsewhere.
        #   None    → pure FE (legacy; can overshoot at non-nodal
        #             points in cells with sharp gradients)
        #   "clamp" → B.2: clip FE result to the [min, max] of the
        #             psi_star DOFs in the closure of the cell it was
        #             interpolated in (#682)
        #   "pick"  → B.1: keep FE if in nbr bounds, else re-evaluate
        #             via RBF (Shepard) at out-of-bounds DOFs
        # Settable after construction:
        #   ``adv_diff.DuDt.monotone_mode = "clamp"``
        self.monotone_mode = monotone_mode
        # Adams-Moulton θ for the implicit flux at order 1.
        # The order-1 AM coefficients are ``[θ, 1-θ]``:
        #   θ=0.5  → Crank-Nicolson (A-stable, 2nd order accuracy on
        #            flux; NOT L-stable — stiff modes get amplification
        #            factor → -1, can ring on under-resolved sharp
        #            gradients in deformed cells)
        #   θ=1.0  → Backward Euler (L-stable, monotone for diffusion;
        #            1st order accuracy on flux)
        # Default 0.5 preserves the legacy SLCN behaviour.
        # Settable after construction:
        #   ``adv_diff.DuDt.theta = 1.0``
        self.theta = float(theta)

        # Old-frame semi-Lagrangian reach-back (Stage 0 of the
        # lagged-clone design, docs/developer/design/
        # lagged-clone-sl-history.md). On a moving mesh the standard
        # ALE trace-back samples the CARRY'd history on the NEW
        # geometry and subtracts v_mesh = Δx/dt to compensate the node
        # motion. That fold is lossy at a disequilibrium free surface
        # (it re-interpolates the new mesh for the exact-by-construction
        # old nodal value, and leaves a spurious normal component) and
        # blows up high-Ra free-surface convection (~step 20, Ra=1e5).
        #
        # With ``old_frame_traceback=True`` the trace-back instead:
        #   * computes the departure foot from the PHYSICAL velocity
        #     only (no v_mesh — V_fn must be the physical velocity, NOT
        #     v − v_mesh), x_dep = x_new − dt·V(x_new − ½dt·V); and
        #   * samples ``psi_star`` on the mesh EPHEMERALLY restored to
        #     the previous-step (old) geometry, where the foot is always
        #     representable (the old domain covers the vacated layer).
        # Mesh motion is then exact (known old node positions) and only
        # the physical advection is approximate, sampled where it is
        # always interpolable. ``on_remesh`` stashes the old geometry;
        # ``update_pre_solve`` consumes it. Mesh-agnostic: works for a
        # free surface or interior-node (mmpde/OT) adaptation alike.
        #
        # Settable after construction:
        #   ``adv_diff.DuDt.old_frame_traceback = True``
        self.old_frame_traceback = bool(old_frame_traceback)
        # One-step stash of the previous-step (old) geometry, set by
        # ``on_remesh`` and consumed (cleared) by ``update_pre_solve``.
        self._oldframe_X = None

        # Forcing-history storage. Allocated only if requested. Populated
        # each step via update_forcing_history(forcing_fn) — used by ETD-2
        # exponential integration of the Maxwell relaxation operator to
        # supply the ε̇ⁿ history term in the constitutive flux.
        self.forcing_star = None
        self._forcing_fn = None  # set by the constitutive model
        self._forcing_vtype = None
        self._forcing_indep_indices = None

        self._init_history_tracking(order)

        # Source snapshot machinery (opt-in via enable_source_snapshot()).
        # Used when psi_fn references psi_star[0] itself (e.g. VE/VEP stress
        # history where flux = 2·viscosity·E_eff and E_eff contains psi_star[0]
        # via its history term). Without a snapshot the projection becomes
        # implicit in psi_star[0] and Min-mode at yield admits the wrong fixed
        # point. With snapshot, psi_star[0] symbols in the source are
        # substituted with a frozen snapshot variable that's refreshed each
        # step from psi_star[0]'s data array. The projection becomes a true
        # one-shot Galerkin projection.


        if varsymbol is None:
            varsymbol = rf"u_{{ [{self.instance_number}] }}"

        # meshVariables are required for:
        #
        # u(t) - evaluation of u_fn at the current time
        # u*(t) - u_* evaluated from

        # psi is evaluated/stored at `order` timesteps. We can't
        # be sure if psi is a meshVariable or a function to be evaluated
        # but psi_star is reaching back through each evaluation and has to be a
        # meshVariable (storage)

        psi_star = []
        self.psi_star = psi_star

        psi_units = _history_units(psi_fn, units)

        for i in range(order):
            self.psi_star.append(
                uw.discretisation.MeshVariable(
                    f"psi_star_sl_{self.instance_number}_{i}",
                    self.mesh,
                    _history_shape(psi_fn, vtype),
                    vtype=vtype,
                    degree=self.degree,
                    continuous=self.continuous,
                    varsymbol=rf"{{ {varsymbol}^{{ {'*'*(i+1)} }} }}",
                    units=psi_units,
                )
            )

        # Forcing-history slot (only allocated when ETD-2 / exponential
        # integration is engaged). Mirrors psi_star[0] in shape/vtype/
        # discretisation; populated each step in update_forcing_history()
        # via direct nodal evaluation of forcing_fn (typically the model's
        # strain-rate symbol).
        #
        # Units: deliberately ``units=None``. The forcing field is the
        # strain rate (1/time), distinct from psi_star's stress units
        # (Pa·s × ε̇ = Pa). We don't know strain-rate units at construction
        # time (forcing_fn is supplied later by the constitutive model).
        # ``update_forcing_history`` non-dimensionalises the evaluated
        # forcing before storing, matching the codebase convention that
        # variable storage holds non-dimensional values internally and
        # units are re-attached at the .data interface.
        self._forcing_vtype = vtype
        if with_forcing_history:
            self.forcing_star = uw.discretisation.MeshVariable(
                f"forcing_star_sl_{self.instance_number}",
                self.mesh,
                _history_shape(psi_fn, vtype),
                vtype=vtype,
                degree=self.degree,
                continuous=self.continuous,
                varsymbol=rf"{{ {varsymbol}_{{F}}^{{ * }} }}",
                units=None,
            )
            # Phase-2: operator-managed history; see psi_star block below
            self.forcing_star.remesh_policy = RemeshPolicy.CARRY
            self.forcing_star._remesh_managed_by = self

        self._init_coefficient_expressions(order, self.theta)

        # Phase-2 remesh redesign: mark every DDt-owned mesh variable as
        # CARRY + operator-managed so the generic per-variable REMAP pass
        # in remesh_with_field_transfer SKIPS them — the on_remesh hook
        # below handles the whole stack coherently (CARRY for ALE, or
        # explicit REMAP for an opt-out adapt like OT's reset). This
        # avoids interpolation diffusion of the history each adapt —
        # critical for preserving the time-scheme order at order >= 2.
        for _v in self.psi_star:
            _v.remesh_policy = RemeshPolicy.CARRY
            _v._remesh_managed_by = self

        # Historically this allocated a NodalPointSwarm cache here, but
        # the actual trace-back path uses ``uw.function.global_evaluate``
        # on the upstream coords directly — the swarm was vestigial and
        # nothing reads ``_nswarm_psi`` anywhere in the codebase. Skip
        # the allocation; on manifold meshes it would fail anyway because
        # DMSwarm's built-in coord field is dim-sized while manifold
        # coords are cdim-sized.
        self._nswarm_psi = None

        # The projection operator for mapping swarm values to the mesh - needs to be different for
        # each variable type, unfortunately ...

        if vtype == uw.VarType.SCALAR:
            self._psi_star_projection_solver = uw.systems.solvers.SNES_Projection(
                self.mesh, self.psi_star[0], verbose=False
            )
        elif vtype == uw.VarType.VECTOR:
            # On manifold meshes (dim < cdim) SNES_Vector has
            # pre-manifold mesh.dim/cdim entanglement in its FE
            # attachment + Jacobian construction. The flux projection
            # has no cross-component coupling though, so the
            # block-diagonal SNES_MultiComponent_Projection (with
            # n_components = cdim) is mathematically the right tool
            # and sidesteps SNES_Vector entirely. Volume meshes
            # continue to use SNES_Vector_Projection.
            if self.mesh.dim != self.mesh.cdim:
                self._psi_star_projection_solver = uw.systems.solvers.SNES_MultiComponent_Projection(
                    self.mesh,
                    u_Field=self.psi_star[0],
                    n_components=self.mesh.cdim,
                    verbose=False,
                )
            else:
                self._psi_star_projection_solver = uw.systems.solvers.SNES_Vector_Projection(
                    self.mesh,
                    self.psi_star[0],
                    verbose=False,
                )

        elif vtype in (uw.VarType.SYM_TENSOR, uw.VarType.TENSOR, uw.VarType.MATRIX):
            dim = self.mesh.dim
            if vtype == uw.VarType.SYM_TENSOR:
                Nc = math.comb(dim + 1, 2)
                self._psi_star_indep_indices = [
                    (i, j) for i in range(dim) for j in range(i, dim)
                ]
            elif vtype == uw.VarType.MATRIX:
                # every entry of the field's own shape is independent (#995)
                rows, cols = _history_shape(psi_fn, vtype)
                Nc = rows * cols
                self._psi_star_indep_indices = [
                    (i, j) for i in range(rows) for j in range(cols)
                ]
            else:
                Nc = dim * dim
                self._psi_star_indep_indices = [
                    (i, j) for i in range(dim) for j in range(dim)
                ]

            self._psi_star_flat_var = uw.discretisation.MeshVariable(
                f"psi_star_flat_slcn_{self.instance_number}",
                self.mesh,
                (1, Nc),
                vtype=uw.VarType.MATRIX,
                degree=degree,
                continuous=continuous,
                varsymbol=r"{\psi^{*}_{\mathrm{flat}}}",
            )
            # Phase-2: operator-managed history flattening view
            self._psi_star_flat_var.remesh_policy = RemeshPolicy.CARRY
            self._psi_star_flat_var._remesh_managed_by = self
            self._psi_star_projection_solver = uw.systems.solvers.SNES_MultiComponent_Projection(
                self.mesh,
                u_Field=self._psi_star_flat_var,
                n_components=Nc,
                degree=degree,
                verbose=False,
            )
            self._psi_star_use_multicomponent = True

        # We should find a way to add natural bcs here
        # (self.Unknowns.u carried as a symbol from solver to solver)

        if getattr(self, '_psi_star_use_multicomponent', False):
            indep = self._psi_star_indep_indices
            fn = sympy.Matrix(self.psi_fn)
            row = sympy.Matrix([[fn[i, j] for (i, j) in indep]])
            self._psi_star_projection_solver.uw_function = row
        else:
            self._psi_star_projection_solver.uw_function = self.psi_fn
        self._psi_star_projection_solver.bcs = bcs
        self._psi_star_projection_solver.smoothing = smoothing

        self._smoothing = smoothing

        # Register with the active default model as a Snapshottable
        # state-bearer. Safe if no model is active.
        self._register_with_default_model()

        # Phase-2 remesh redesign: register the adapt-time hook.
        # ``on_remesh`` accumulates Δx into ``_pending_v_mesh_disp``
        # (initialised here); the next ``update_pre_solve`` consumes
        # it as a one-step ``v_mesh`` pulse in the SL trace-back so
        # the CARRY'd history reads at the right upstream node. See
        # docs/developer/design/REMESH_FIELD_TRANSFER_DESIGN.md.
        self._pending_v_mesh_disp = None
        # Per-DDt temporary holding v_mesh = Δx / dt for the trace-back
        # (created lazily on first ALE consumption — see
        # _activate_ale_for_traceback below).
        self._v_mesh_var = None
        try:
            self.mesh.register_remesh_hook(self)
        except AttributeError:
            # Sanctioned swallow: an older Mesh without the remesh-hook
            # registry — this DDt then simply runs without adapt-time ALE.
            pass

        return

    def on_remesh(self, ctx):
        """Adapt-time hook: ALE for the SL history stack.

        Two branches:

        * **Standard ALE (smooth adapt).** The SL-owned vars
          (``psi_star[i]``, ``forcing_star``, the
          flattening view ``_psi_star_flat_var``) are CARRY +
          operator-managed — the generic per-variable pass already
          skipped them, and we leave their ``.data`` untouched here.
          Accumulate ``ctx.total_disp`` onto
          ``self._pending_v_mesh_disp`` so the next
          :meth:`update_pre_solve` runs the SL trace-back along
          ``(V_fn − v_mesh)`` with ``v_mesh = Δx / dt`` — that
          subtraction is exactly what compensates for the arbitrary
          mesh motion when reading the CARRY'd history. One-step
          pulse: the next solve consumes Δx and clears it.

        * **Opt-out (discrete-jump adapts).** When the adapt is a
          discrete jump rather than a smooth displacement
          (``ctx.scratch.get("ale_opt_out")``), the linear
          ``Δx/dt → v_mesh`` interpretation breaks down. Fall back to
          Phase-1 REMAP for this DDt's managed vars: call
          :func:`~underworld3.discretisation.remesh.remap_var_set` with
          the pre-move snapshot in ``ctx.managed_snapshot``. The
          pending ``v_mesh`` is cleared because REMAP already brought
          the history onto the new positions.

        Accumulation across multiple adapts before one solve is
        linear: ``v_mesh_disp += ctx.total_disp``. The trace-back uses
        the SUM divided by the next ``dt``, which is the correct
        node-frame velocity for that step.
        """

        # Which DDt-owned vars do I own? Collect from the mesh.vars
        # registry by managed-by identity (matches the stamping in
        # __init__).
        owned = [v for v in self.mesh.vars.values()
                 if getattr(v, "_remesh_managed_by", None) is self]

        if ctx.scratch.get("ale_opt_out"):
            # REMAP fallback. ctx.managed_snapshot holds my vars'
            # pre-move .data (the helper snapshots all managed vars).
            # remap_var_set deforms back, restores, evaluates at new
            # DOF coords, deforms forward, writes — exactly Phase-1
            # behaviour for this DDt's stack.
            snap = {v: ctx.managed_snapshot[v]
                    for v in owned if v in ctx.managed_snapshot}
            # The dispatcher does not let a hook's exception through, so a
            # failed transfer is handed to the remesh, which raises on every
            # rank once the move is complete (#960).
            failed = remap_var_set(self.mesh, owned,
                                   ctx.old_X, ctx.new_X, snap, raise_on_failure=False)
            if failed:
                pending = getattr(self.mesh, "_remesh_failed_transfer", None)
                if pending is None:
                    self.mesh._remesh_failed_transfer = list(failed)
                else:
                    pending.extend(failed)
            # The ALE pulse / old-frame reach are meaningless on a
            # discrete reset; clear any pending state so the next solve
            # does a plain (current-mesh) trace-back.
            self._pending_v_mesh_disp = None
            self._oldframe_X = None
            return

        # Old-frame reach-back: don't build a v_mesh pulse at all.
        # Stash the geometry the CARRY'd history corresponds to (the
        # mesh as of the last solve) so the next ``update_pre_solve``
        # can sample ``psi_star`` on it. The history .data is unchanged
        # (CARRY), so across multiple adapts before one solve we keep
        # the EARLIEST old_X — the geometry the data actually belongs
        # to — rather than overwriting with each intermediate move.
        if self.old_frame_traceback:
            if self._oldframe_X is None:
                self._oldframe_X = np.asarray(ctx.old_X).copy()
            return

        # Standard ALE: leave CARRY'd .data alone, accumulate Δx for
        # the next trace-back to consume.
        disp = ctx.total_disp
        if getattr(self, "_pending_v_mesh_disp", None) is None:
            self._pending_v_mesh_disp = np.array(disp, copy=True)
        else:
            self._pending_v_mesh_disp = (
                self._pending_v_mesh_disp + disp)

    @property
    def state(self) -> "DDtSemiLagrangianState":
        return DDtSemiLagrangianState(
            **self._core_state_kwargs(),
            psi_star_var_names=[ps.clean_name for ps in self.psi_star],
            forcing_star_var_name=(
                self.forcing_star.clean_name
                if self.forcing_star is not None else None
            ),
            with_forcing_history=bool(self.with_forcing_history),
        )

    @state.setter
    def state(self, s: "DDtSemiLagrangianState") -> None:
        self._validate_state_schema(s, DDtSemiLagrangianState)
        self._validate_psi_star_names(s.psi_star_var_names)
        if s.with_forcing_history != bool(self.with_forcing_history):
            raise ValueError(
                f"with_forcing_history flag differs between snapshot "
                f"({s.with_forcing_history}) and current "
                f"({self.with_forcing_history})"
            )
        self._restore_core_state(s, am_theta=self.theta)

    @property
    def psi_fn(self):
        r"""Current symbolic expression :math:`\psi` being tracked."""
        return self._psi_fn

    @psi_fn.setter
    def psi_fn(self, new_fn):
        """Set the tracked expression and propagate to the projection's source.

        When :meth:`enable_source_snapshot` has been called, ``psi_star[0]``
        symbols in ``new_fn`` are transparently substituted with the
        snapshot variable's symbols before the source is pushed to the
        projection solver — so the projection becomes a true one-shot
        Galerkin projection regardless of whether ``new_fn`` references
        ``psi_star[0]``.
        """
        self._psi_fn = new_fn
        self._psi_star_projection_solver.uw_function = self._build_projection_source(new_fn)
        return



    def initialise_history(self):
        r"""Initialize all history slots to the current value of :math:`\psi`.

        Called automatically on the first ``update_pre_solve``. Can also
        be called manually after setting initial conditions.
        """
        # Evaluate psi_fn at psi_star node positions and store in psi_star[0]

        coords_nd = _to_nondim_ndarray(self.psi_star[0].coords)

        try:
            _write_evaluated(self.psi_star[0], _history_evaluate(self.psi_fn, coords_nd))
        except Exception:
            # Fallback: project psi_fn onto psi_star[0] via the SNES projector.
            # Route through the shared builder so snapshot substitution
            # semantics are consistent.
            self._psi_star_projection_solver.uw_function = self._build_projection_source(self.psi_fn)
            self._psi_star_projection_solver.smoothing = 0.0
            self._psi_star_projection_solver.solve()
            if getattr(self, '_psi_star_use_multicomponent', False):
                # Fan out flat result to tensor psi_star[0]
                for k, (i, j) in enumerate(self._psi_star_indep_indices):
                    vals = self._psi_star_flat_var.array[:, 0, k]
                    self.psi_star[0].array[:, i, j] = vals
                    if i != j:
                        self.psi_star[0].array[:, j, i] = vals

        # Copy to all other history slots
        for i in range(1, self.order):
            self.psi_star[i].array[...] = self.psi_star[0].array[...]

        self._history_initialised = True
        return

    def set_initial_history(self, values, dt=None):
        r"""Plant history values for BDF restart or analytical IC.

        The values are what the history stores: for a stress history whose
        model stores the log-conformation, ``log(sigma/G + I)``.

        Bypasses the automatic ``effective_order`` ramp so the very
        first solve runs at the full BDF order rather than starting
        at BDF-1. Use this when you have known values at :math:`t`
        and past times — e.g. an analytical periodic solution, or a
        checkpointed history loaded from disk.

        Parameters
        ----------
        values : sequence of length ``self.order``
            ``values[k]`` is :math:`\psi` at :math:`t - k\,\Delta t`,
            i.e. ``values[0]`` is the current state. Each entry must
            be assignable to ``psi_star[k].array`` — either an array
            of matching shape, or a scalar that broadcasts.
        dt : float, optional
            Uniform timestep assumed between history slots. Required
            for ``order >= 2`` to seed correct multistep coefficients
            on the first solve. Ignored for ``order = 1``.
        """
        if len(values) != self.order:
            raise ValueError(
                f"set_initial_history requires {self.order} value(s) "
                f"(one per history slot, including the current state); "
                f"got {len(values)}."
            )
        for k, val in enumerate(values):
            self.psi_star[k].array[...] = val
        self._history_initialised = True
        self._n_solves_completed = self.order
        if dt is not None:
            self._dt_history = [float(dt)] * self.order
        elif self.order >= 2:
            warnings.warn(
                "set_initial_history called with order >= 2 but no "
                "dt — variable-dt BDF coefficients will be wrong on "
                "the first solve. Pass dt=<timestep> to suppress.",
                stacklevel=2,
            )
        return

    def _activate_ale_for_traceback(self, dt_for_calc):
        """Populate ``self._v_mesh_var`` for the upcoming ALE trace-back.

        Called from :meth:`update_pre_solve` when
        ``self._pending_v_mesh_disp`` is set. Creates ``_v_mesh_var``
        on first use (vector MeshVariable, degree 1, continuous —
        smooth enough for the trace-back's mid-point and is the
        cheapest discretisation that still resolves a per-node mesh
        velocity), and writes ``data = Δx / dt`` so the SL trace-back
        can evaluate ``V_fn − v_mesh`` at any point on the mesh by
        sympy subtraction or post-evaluation numpy subtraction.

        The variable is REINIT-policy: its values are valid for the
        next trace-back only, and the next adapt repopulates them
        fresh. The generic remesh pass skips it.

        Returns ``True`` if ALE is active (caller should subtract
        v_mesh at each V_fn evaluation), ``False`` otherwise.
        """
        disp = self._pending_v_mesh_disp
        if disp is None:
            return False
        # Lazily create the v_mesh field. dim matches the mesh's
        # coordinate dimension (so it broadcasts cleanly against the
        # mesh-vector V_fn values).
        if self._v_mesh_var is None:
            vname = f"_v_mesh_sl_{self.instance_number}"
            self._v_mesh_var = uw.discretisation.MeshVariable(
                vname, self.mesh, self.mesh.cdim, degree=1,
                continuous=True,
                varsymbol=rf"{{v^{{\mathrm{{mesh}}}}_{{[{self.instance_number}]}} }}",
                remesh_policy=RemeshPolicy.REINIT,
            )
        # disp has shape (n_nodes, cdim) and lives in mesh-coord
        # space; dt_for_calc is in the matching time scaling, so the
        # ratio is the correct mesh velocity in the same unit system
        # V_fn evaluations land in. If dt_for_calc is a Pint quantity,
        # extract its magnitude — v_mesh_var.data is plain numpy.
        try:
            _dt_val = float(getattr(dt_for_calc, "magnitude", dt_for_calc))
        except (TypeError, ValueError):
            _dt_val = float(dt_for_calc)
        if _dt_val == 0.0:
            # No time has elapsed → no mesh velocity. Defensive.
            self._v_mesh_var.data[...] = 0.0
        else:
            # _v_mesh_var lives on the *new* mesh; disp was captured
            # against the same node ordering at adapt time. Direct
            # nodal write is correct (no interpolation needed).
            self._v_mesh_var.data[...] = np.asarray(disp) / _dt_val
        return True

    def _consume_ale_pulse(self):
        """Clear the one-step v_mesh pulse after the trace-back has used it.

        Called at the end of :meth:`update_pre_solve` so subsequent
        non-adapt steps see ``self._pending_v_mesh_disp is None`` and
        run a plain trace-back. The MeshVariable storage is left in
        place but its values become stale (REINIT policy on the var
        guarantees the generic remesh pass leaves it alone; the next
        :meth:`_activate_ale_for_traceback` rewrites .data fresh).
        """
        self._pending_v_mesh_disp = None

    def _record_psi_star_from_field_data(self):
        """Parallel-safe 'record current field into psi_star[0]'.

        The default record step evaluates ``psi_fn`` at its own node
        coordinates, which under MPI mis-locates on-vertex points at a
        process seam (first-pass ``get_closest_cells`` + FE extrapolation),
        seeding a spurious history value. When ``psi_fn`` is a single
        mesh-variable component living on this mesh with the same nodal
        layout as ``psi_star[0]``, "evaluate at own nodes" is exactly that
        variable's nodal data, so we copy it directly — no point location.

        Returns the non-dimensional values, shaped (N, 1, 1), for that case, or
        ``None`` (caller falls back to ``evaluate``) for non-scalar or
        expression ``psi_fn`` (e.g. a flux with derivatives).
        """
        try:
            comps = list(self.psi_fn)  # sympy Matrix, row-major
            if len(comps) != 1:                  # scoped to scalar fields
                return None
            hit = uw.discretisation.meshVariable_lookup_by_symbol(
                self.mesh, comps[0])
            if hit is None:
                return None
            var, comp = hit
            # The direct copy reads the NON-DIMENSIONAL storage, and returns a
            # plain array, which _write_evaluated stores as non-dimensional.
            # Reading the dimensional var.array and stripping its units stored
            # a 500 K value as 500 where 0.5 is right (#992). Only scalars and
            # vectors, whose storage column is the component index; any other
            # layout falls back to evaluate.
            if var.vtype not in (uw.VarType.SCALAR, uw.VarType.VECTOR):
                return None
            # Columns from the trailing shape, not reshape(n, -1): a rank with
            # no nodes holds zero rows, and NumPy cannot infer -1 from zero
            # elements. The ValueError sent that rank alone down the evaluate
            # route, and the step hung (review of #1234).
            vflat = np.asarray(var.data)
            vflat = vflat.reshape(vflat.shape[0], int(np.prod(vflat.shape[1:])))
            store = np.asarray(self.psi_star[0].data)
            if vflat.shape[0] != store.shape[0] or int(np.prod(store.shape[1:])) != 1:
                return None
            return np.array(vflat[:, comp]).reshape(-1, 1, 1)
        except Exception:
            return None

    def _record_velocity_history(self):
        """Cache ``V_fn`` evaluated at the true nodes as v^{n-1} for the
        next step. Evaluating at NUDGED nodes left a 0.001 h |grad v| bias
        that the extrapolation fed into every trace and moved the
        Blankenbach 1a wall Nusselt number by 0.9 %."""
        if getattr(self, "_owns_characteristics", True):
            self.characteristics.finish_step()

    def _velocity_nd_at(
        self,
        coords,
        use_global: bool = False,
        evalf: bool = False,
        subtract_v_mesh: bool = False,
        expr=None,
    ):
        r"""Evaluate the advecting velocity at ``coords``, reduced to ND space.

        Shared by the node-point and mid-point legs of the RK2
        characteristic trace-back in :meth:`update_pre_solve` — the two
        legs differ only in evaluator routing, which is what the
        parameters express. Returns a plain ``(N, dim)`` array of
        NON-DIMENSIONAL velocity values, ready for the trace-back
        arithmetic ``x_dep = x - v·dt`` in the mesh's ND coordinate
        space (issue #267).

        Parameters
        ----------
        coords : numpy.ndarray
            ND sample coordinates, shape ``(N, dim)``.
        use_global : bool, optional
            Node points are rank-local, so the node leg uses
            ``uw.function.evaluate``; mid-points may have left the
            local partition, so the mid-point leg routes through
            ``uw.function.global_evaluate`` (which also forwards
            ``evalf``).
        evalf : bool, optional
            Forwarded to ``global_evaluate`` only (matching the
            original per-leg call signatures).
        subtract_v_mesh : bool, optional
            Phase-2 ALE: subtract the mesh velocity ``v_mesh = Δx/dt``
            sampled from ``self._v_mesh_var`` at the same points, so the
            trace-back runs along ``V − v_mesh``. Done after evaluation
            (rather than symbolically as ``V_fn − v_mesh.sym``) so the
            subtraction inherits the same unit treatment as ``V_fn``.
        """
        fn = self._V_matrix() if expr is None else expr
        return self.characteristics.velocity_at(
            fn, coords, use_global=use_global, evalf=evalf,
            subtract_v_mesh=subtract_v_mesh, v_mesh_var=getattr(self, "_v_mesh_var", None),
        )

    def update(
        self,
        dt: float,
        evalf: Optional[bool] = False,
        verbose: Optional[bool] = False,
        dt_physical: Optional = None,
    ):
        """Update history (alias for ``update_pre_solve``)."""
        self.update_pre_solve(dt, evalf, verbose, dt_physical)
        return

    def update_post_solve(
        self,
        dt: float,
        evalf: Optional[bool] = False,
        verbose: Optional[bool] = False,
        dt_physical: Optional[float] = None,
    ):
        """Post-solve: record timestep and increment solve counter."""
        self._dt = dt = self._nondim_timestep(dt)

        # Record timestep history for variable-dt BDF
        for i in range(self.order - 1, 0, -1):
            self._dt_history[i] = self._dt_history[i - 1]
        self._dt_history[0] = dt
        # The tie to the previous step: the trace-back read the velocity at
        # this step and, for the midpoint, at the last one. That dependence
        # on v and its history is what the record has to carry for a reader
        # asking what this shift was computed FROM.
        trace = getattr(self, "characteristics", None)
        self._note_history_shift(
            dt,
            velocity=str(getattr(trace, "V_fn", self.V_fn))[:80],
            past_velocity_levels=int(getattr(trace, "_levels_valid", 0)),
            midtime_velocity=bool(getattr(trace, "midtime_velocity", False)),
        )

        if self._n_solves_completed < self.order:
            self._n_solves_completed += 1

        return

    def _shift_history_with_blend(self, dt, dt_physical=None):
        r"""Shift the history chain one slot, with optional time-lag blending.

        The history term is the nodal value of :math:`\psi` offset back
        along the characteristics according to the timestep:

        - ``psi_star[0]`` is the current value of ``psi_fn``, sampled at
          the location of the nodes in their previous position at
          :math:`t - \Delta t`;
        - ``psi_star[1]`` is the value of ``psi_star[0]`` from the
          previous timestep sampled at the node locations at
          :math:`t - \Delta t` (approximately the value of
          ``psi_star[0]`` at :math:`t - 2\Delta t`);
        - ``psi_star[2]`` etc. if required.

        This method performs the copy-down-the-chain step,
        :math:`\psi^*_i \leftarrow \varphi\,\psi^*_{i-1} +
        (1-\varphi)\,\psi^*_i`, working from the oldest slot so nothing
        is overwritten early. With ``dt_physical`` given,
        :math:`\varphi = \min(1, \Delta t / \Delta t_{\mathrm{phys}})`
        under-relaxes the shift when the numerical step outpaces the
        physical relaxation time; otherwise :math:`\varphi = 1` (plain
        shift).
        """
        if dt_physical is not None:
            phi = sympy.Min(1, dt / dt_physical)
        else:
            phi = sympy.sympify(1)

        for i in range(self.order - 1, 0, -1):
            self.psi_star[i].array[...] = (
                phi * self.psi_star[i - 1].array[...] + (1 - phi) * self.psi_star[i].array[...]
            )

    def carried_tensors(self, level: int = 0):
        """The carried history as one tensor per vertex, non-dimensional, with the
        vertices: ``(values[n, d, d], coords[n, cdim])``."""
        history = self.psi_star[level]
        dim = self.mesh.dim
        values = np.asarray(_to_nondim_ndarray(np.asarray(history.array), units=history.units)).reshape(-1, dim, dim)
        points = _to_nondim_ndarray(history.coords).reshape(-1, self.mesh.cdim)
        return values, points

    def _node_coords_nd(self):
        r"""ND node coordinates of ``psi_star[0]``, where the trace starts.

        The exact nodes: a node at rest traces to itself and samples the
        history at its own vertex, where a continuous field has one value
        whichever cell is chosen. These used to be nudged 0.1 % toward the
        centroid of the closest cell; the closest cell a rank can see depends
        on the partition, so the nudge made the trace's start, and the record
        step's route, differ between serial and parallel, and it moved a
        static field by the nudge at every record (#1237). Coordinates are
        plain non-dimensional arrays -- never raw ``.magnitude``, which would
        be dimensional metres (see ``_to_nondim_ndarray`` and issue #267).
        """
        return _to_nondim_ndarray(self.psi_star[0].coords)

    def _record_current_field_into_history(self, node_coords_nd, evalf, verbose):
        r"""Record the current value of :math:`\psi` into ``psi_star[0]``.

        Three routes, in order of preference, the same on any number of ranks:

        1. direct nodal copy of the tracked field's data, when ``psi_fn`` is
           a single component of a mesh variable laid out as ``psi_star[0]``;
        2. pointwise evaluation of ``psi_fn`` at the node coordinates;
        3. an L2 projection for expressions that ``evaluate`` cannot
           handle (e.g. the NS viscous flux, which contains derivatives).
        """
        try:
            # "Evaluate psi_fn at its own nodes" is, for a mesh-variable
            # component, exactly that variable's nodal data: copy it, with no
            # point location (which mis-locates on-vertex points at a process
            # seam, and on a deformed mesh re-injects interpolation error).
            # The copy used to be taken only in parallel or old-frame, with
            # serial evaluating at nudged nodes, so serial and parallel took
            # different routes and differed by the nudge (#1237). The copy
            # returns None for an expression psi_fn, which is evaluated.
            _direct = self._record_psi_star_from_field_data()
            # One route on every rank: the routes differ in their collectives.
            if uw.mpi.size > 1 and not uw.mpi.comm.allreduce(_direct is not None,
                                                             op=uw.MPI.LAND):
                _direct = None
            if _direct is not None:
                eval_result = _direct
            else:
                eval_result = _history_evaluate(
                    self.psi_fn,
                    node_coords_nd,
                    evalf=evalf,
                )
            _write_evaluated(self.psi_star[0], eval_result)

        except Exception:
            # Fallback to projection solver for expressions that can't be directly evaluated
            # (e.g., containing derivatives — true for the NS viscous flux every step).
            # With the source snapshot enabled this projection reads the
            # snapshot, which update_pre_solve otherwise refreshes only after
            # the trace-back: refresh it here, so the record reads the history
            # as it is now.
            self._refresh_source_snapshot()
            # Route via _build_projection_source so the (1, Nc) row-matrix flattening
            # required by SNES_MultiComponent_Projection is applied for tensor vtypes.
            # Without this, a (dim, dim) tensor function meets a (1, Nc) solver field
            # and SymPy raises "Matrix size mismatch: (1, Nc) + (dim, dim)" (issue #180).
            self._psi_star_projection_solver.uw_function = self._build_projection_source(
                self.psi_fn
            )
            self._psi_star_projection_solver.smoothing = 0.0
            self._psi_star_projection_solver.solve(verbose=verbose)

            # For tensor vtypes the projection writes into the flat (1, Nc) variable,
            # so we must fan it back out to psi_star[0] — otherwise subsequent
            # history operations read a stale tensor. Mirrors the same fan-out in
            # the projection fallback of initialise_history().
            if getattr(self, '_psi_star_use_multicomponent', False):
                for k, (i, j) in enumerate(self._psi_star_indep_indices):
                    vals = self._psi_star_flat_var.array[:, 0, k]
                    self.psi_star[0].array[:, i, j] = vals
                    if i != j:
                        self.psi_star[0].array[:, j, i] = vals

    def _trace_departure_points(
        self, i, dt_for_calc, evalf, subtract_v_mesh, oldframe_active
    ):
        r"""RK2 midpoint trace-back: departure points for history slot ``i``.

        Traces the characteristic backwards from each node,

        .. math::

            x_{\mathrm{mid}} = x - \tfrac{1}{2}\Delta t\, v(x), \qquad
            x_{\mathrm{dep}} = x - \Delta t\, v(x_{\mathrm{mid}}),

        entirely in the mesh's ND coordinate space. Midpoints are clamped
        to the domain; departure points are clamped unless the old-frame
        reach-back is active (the foot is then sampled on the OLD
        geometry, whose domain covers the layer a moving surface vacated
        — clamping to the new-mesh bounds would pull valid old-domain
        feet onto the boundary; the monotone limiter on the sample bounds
        any foot that falls outside the old mesh, matching the validated
        prototype, which omits this clamp).
        """
        # One RK2 segment from the nodes, the start velocity taken there.
        # Served from the shared trace: a second history on the same nodes,
        # or an older slot of this one, reuses the departure points computed
        # here.
        return self.characteristics.departure_points(
            (_basis_key_of(self.psi_star[i]), "nodes"),
            np.asarray(self.psi_star[i].coords_nd),
            (("first", 0, dt_for_calc),),
            evalf=evalf,
            clamp_final=not oldframe_active,
            subtract_v_mesh=subtract_v_mesh,
            v_mesh_var=getattr(self, "_v_mesh_var", None),
        )

    def _sample_history_at_departure(
        self, i, end_pt_coords, evalf, monotone_mode, oldframe_active, oldframe_X
    ):
        r"""Sample ``psi_star[i]`` at its departure points and store back.

        The upstream sample is the semi-Lagrangian history value:
        :math:`\psi^*_i(x) \leftarrow \psi^*_i(x_{\mathrm{dep}})`.
        """
        # Extract scalar from (1,1) Matrix for scalar variables
        # MeshVariable.sym returns Matrix([[value]]) for scalars
        expr_to_evaluate = self.psi_star[i].sym
        if hasattr(expr_to_evaluate, 'shape') and expr_to_evaluate.shape == (1, 1):
            expr_to_evaluate = expr_to_evaluate[0, 0]

        # Evaluate psi_star at upstream coordinates
        # global_evaluate now returns dimensional results (gateway fix 2025-11-28)
        # When evalf=True, route through RBF (Shepard, bounded by
        # neighbour values) instead of FE shape functions. FE
        # Lagrange P3 can overshoot at non-nodal upstream points
        # in cells with sharp gradients — observed as the 'pepper'
        # DOF scatter that ignites catastrophic ringing on free-
        # surface convection at high Ra.
        #
        # The monotonicity limiter (B.1 "pick" / B.2 "clamp") that
        # bounds the FE/RBF trace-back to the local data range of
        # psi_star now lives in the evaluator as the `monotone`
        # option (uw.function.global_evaluate), so any resampling
        # path can request the same bounded result. monotone_mode is
        # None in the default trajectory → no-op (bit-identical).
        # Old-frame: sample psi_star on the mesh ephemerally
        # restored to the previous-step (old) geometry. The foot
        # (end_pt_coords) was computed in the current frame from the
        # physical velocity; the old mesh covers the old domain so
        # the foot is representable there with no extrapolation.
        # ``ephemeral_coords`` snapshots the current (new) geometry
        # and restores it on exit; ``_deform_mesh`` only rebuilds the
        # DS / DOF-coordinate caches, leaving every variable's nodal
        # .data untouched (de-risked: bit-identical round-trip), so
        # psi_star realises "the old field on the old geometry".
        if oldframe_active:
            with self.mesh.ephemeral_coords():
                self.mesh._deform_mesh(oldframe_X)
                value_at_end_points = _history_global_evaluate(
                    expr_to_evaluate,
                    end_pt_coords,
                    evalf=evalf,
                    monotone=monotone_mode,
                )
        else:
            value_at_end_points = _history_global_evaluate(
                expr_to_evaluate,
                end_pt_coords,
                evalf=evalf,
                monotone=monotone_mode,
            )

        _write_evaluated(self.psi_star[i], value_at_end_points)

        # TODO(DESIGN): a moment-preserving correction (restore mean and L2
        # moment of psi_star after the semi-Lagrangian update) was removed
        # here as dead code — see git history for the sketch if the
        # `preserve_moments` option is ever implemented.

    # TODO(BUG): on a mesh with a split-node fault the trace-back samples the
    # history with a point evaluation, which is unreliable within about h/2 of
    # the slit and can read the other side of the fault. Measured 2026-10-09 on
    # a Maxwell thin sheet with a sliding Coulomb fault: a period-2-step
    # oscillation of the near-tip slip rate (amplitude doubling at half dt,
    # unchanged by a 1e-11 solver tolerance) and patchy stress along the trace,
    # both gone with the grid (Eulerian SUPG) history. A Stokes viscoelastic
    # model with a split fault uses this history by default and is exposed too.
    # See issue #871.
    def update_pre_solve(
        self,
        dt: float,
        evalf: Optional[bool] = False,
        verbose: Optional[bool] = False,
        dt_physical: Optional[float] = None,
        store_result: Optional[bool] = True,
        monotone_mode: Optional[str] = "__instance__",
    ):
        """Sample upstream values along characteristics before solve.

        On the first call, automatically initialises history from the
        current field values so that bdf() returns zero on the first step.

        The method reads as its four phases: shift the history chain
        (:meth:`_shift_history_with_blend`), record the current field
        (:meth:`_record_current_field_into_history`), trace the
        characteristics back (:meth:`_trace_departure_points`), and
        sample the history at the departure points
        (:meth:`_sample_history_at_departure`).

        Parameters
        ----------
        store_result : bool, optional
            If True (default), evaluate psi_fn at current positions and store
            in psi_star[0] before advection — the standard DDt behaviour.
            If False, skip this step and the history shift: only advect the
            existing psi_star levels upstream. Used by VE_Stokes where
            psi_star[0] already contains the projected actual stress from
            the previous solve.
        monotone_mode : str or None, optional
            Override the instance ``self.monotone_mode`` for this call.
            Default ``"__instance__"`` (sentinel) means "use whatever is
            on the instance". Pass ``None``, ``"clamp"``, or ``"pick"``
            to force a particular mode for one call.
        """

        self._dt = dt = self._nondim_timestep(dt)

        # Resolve monotone_mode: explicit kwarg overrides instance attr.
        if monotone_mode == "__instance__":
            monotone_mode = getattr(self, "monotone_mode", None)

        if not self._history_initialised:
            self.initialise_history()

        # A private trace delimits its own step; a shared one is delimited
        # by the solver that owns it (begin before the first manager, finish
        # after the last, so every history sees the same velocity).
        trace = self.characteristics
        if self._owns_characteristics:
            trace.begin_step(dt)

        # Old-frame reach-back (mutually exclusive with the ALE pulse:
        # ``on_remesh`` stashes ``_oldframe_X`` INSTEAD of a v_mesh disp,
        # so ``_ale_active`` is False below whenever this is True). When
        # active the foot is computed from the physical V (no v_mesh) and
        # ``psi_star`` is sampled on the mesh ephemerally restored to the
        # old geometry — see the ``global_evaluate`` block in the loop.
        # Computed up here because it also governs how psi_star[0] is
        # re-recorded (direct nodal carry, not a lossy re-evaluate on the
        # deformed mesh).
        _oldframe_active = (self.old_frame_traceback
                            and self._oldframe_X is not None)
        _oldframe_X = self._oldframe_X

        # Update coefficient values for current effective_order and dt
        _update_bdf_values(self._bdf_coeffs, self.effective_order, self._dt, self._dt_history)
        _update_am_values(self._am_coeffs, self.effective_order, self.theta)

        # 1. Shift the history chain down one slot (oldest first), with
        #    the optional dt_physical blend. Skipped when store_result is
        #    False (VE stress history: psi_star[0] is managed by the solve).
        if store_result:
            self._shift_history_with_blend(dt, dt_physical)

        # 2. Record the current value of psi_fn into psi_star[0]
        #    (direct copy / evaluate / projection — see the helper).
        #    When store_result=False (e.g. VE stress history), skip this —
        #    psi_star[0] already contains the projected actual stress from
        #    the previous solve and we want to advect *that*, not the flux.
        node_coords_nd = self._node_coords_nd()

        if store_result:
            self._record_current_field_into_history(node_coords_nd, evalf, verbose)

        # 3. Trace the characteristics back and sample each history slot
        #    at its departure points. Work from the oldest slot backwards
        #    so we don't overwrite history terms we still need to sample.
        dt_for_calc = dt

        # Phase-2 ALE: if an adapt stashed Δx, build v_mesh = Δx / dt as
        # a per-DDt MeshVariable now so the trace-back below can use
        # (V_fn − v_mesh) at any sample point. One-step pulse — cleared
        # at the end of this method.
        _ale_active = self._activate_ale_for_traceback(dt_for_calc)

        for i in range(self.order - 1, -1, -1):
            # Per-history-index ALE gating. The v_mesh correction
            # transforms a CARRY'd field's sampling from new-mesh to
            # old-mesh frame: psi_star_NEW(p) ≈ psi_star_OLD(p − Δx),
            # so to sample the OLD field at p_world we read the NEW
            # field at p_world + Δx, which is exactly what
            # X − (V − v_mesh)·dt achieves. This is only correct when
            # psi_star[i] still holds CARRY'd OLD data. When
            # ``store_result=True`` the i=0 slot is OVERWRITTEN by the
            # band-aid re-record above (psi_star[0] := current
            # psi_fn at new-mesh nodes), so for that slot the v_mesh
            # correction would double-shift — sample current T at
            # X + Δx instead of at X − V·dt. Gate it off for i=0 in
            # that case. (See REMESH_FIELD_TRANSFER_DESIGN.md §2a:
            # the order-1 re-record is the reason ALE buys nothing at
            # order=1 with theta=1 — the band-aid already did the
            # right thing.)
            _ale_this_iter = _ale_active and not (store_result and i == 0)

            end_pt_coords = self._trace_departure_points(
                i, dt_for_calc, evalf,
                _ale_this_iter, _oldframe_active,
            )
            self._sample_history_at_departure(
                i, end_pt_coords, evalf, monotone_mode,
                _oldframe_active, _oldframe_X,
            )

        # Freeze the projection's source input at psi_star[0] as carried to
        # this step: the history the solve reads. It must follow the trace:
        # taken before it, the stored stress is rebuilt from the field that
        # has not moved. A memcpy, no recompile; ``.data``
        # skips unit conversion (both variables are non-dimensional) and keeps
        # the callback sync into the PETSc local Vec.
        self._refresh_source_snapshot()

        # The velocity used this step becomes v^{n-1} for the next
        # step's mid-time extrapolation.
        if getattr(self, "midtime_velocity", True):
            self._record_velocity_history()

        # Phase-2 ALE: consume the one-step v_mesh pulse. Subsequent
        # non-adapt steps will see no pending displacement and run a
        # plain trace-back. If multiple adapts happen before the next
        # solve, on_remesh accumulates them additively and one
        # consumption clears the lot.
        if _ale_active:
            self._consume_ale_pulse()

        # Old-frame: consume the one-step old-geometry stash. The next
        # adapt re-stashes; a non-adapting step sees None and traces
        # back on the current mesh (old geom == new geom).
        if _oldframe_active:
            self._oldframe_X = None

        return

    def update_forcing_history(self, forcing_fn=None, evalf=False, verbose=False):
        r"""Refresh ``forcing_star`` from ``forcing_fn`` via direct nodal evaluation.

        Used by ETD-2 exponential integration to store the current
        strain-rate field as :math:`\dot\varepsilon^{n}` for the next
        step's history term. Called by the constitutive model from the
        solver's post-solve hook. Direct nodal evaluation (rather than an
        L2 projection through SNES) is sufficient because the strain rate
        is :math:`\nabla\mathbf{u}`, well-defined at nodes, with no
        history-coupled term that would make a projection implicit.

        Unit handling
        -------------
        ``forcing_star`` is allocated with ``units=None`` (see
        ``__init__``). When the model is unit-aware, ``forcing_fn`` is a
        symbolic expression of the velocity field whose evaluation
        returns a ``UnitAwareArray`` carrying strain-rate units (1/time).
        We non-dimensionalise that result via the active scaling system
        before assigning to ``forcing_star.array``, which keeps the
        stored values consistent with the rest of the variable storage
        (codebase convention: variable storage is non-dimensional;
        units are re-attached at the ``.data`` interface). When the
        model is not unit-aware, the evaluation returns a plain ndarray
        and assignment is a straight numpy copy.

        Parameters
        ----------
        forcing_fn : sympy expression, optional
            Symbolic strain-rate field to evaluate at each node. If
            None, falls back to ``self._forcing_fn`` (set by the
            constitutive model at solve-attach time). No-op if neither
            is set or ``with_forcing_history=False``.
        evalf : bool, optional
            Forwarded to ``uw.function.evaluate`` (forces numerical
            evaluation when True).
        verbose : bool, optional
            Enable verbose output.
        """
        if not self.with_forcing_history or self.forcing_star is None:
            return
        if forcing_fn is None:
            forcing_fn = self._forcing_fn
        if forcing_fn is None:
            return  # constitutive model hasn't wired the forcing source yet

        # Use non-dimensional coords for evaluate() (mirrors the psi_star
        # path in update_pre_solve)
        coords_nd = _to_nondim_ndarray(self.forcing_star.coords)

        def _eval_nd(component_expr):
            """Evaluate component at coords and non-dimensionalise to a
            plain 1-D float array suitable for nodal storage."""
            result = _history_evaluate(component_expr, coords_nd, evalf=evalf)
            # If the evaluation returned units (model is unit-aware),
            # non-dimensionalise before storing — keeps forcing_star's
            # internal storage non-dimensional like psi_star.
            return np.asarray(_to_nondim_ndarray(result)).flatten()

        vtype = self._forcing_vtype
        if vtype == uw.VarType.SYM_TENSOR or vtype == uw.VarType.TENSOR:
            dim = self.mesh.dim
            indep = (
                [(i, j) for i in range(dim) for j in range(i, dim)]
                if vtype == uw.VarType.SYM_TENSOR
                else [(i, j) for i in range(dim) for j in range(dim)]
            )
            new_arr = np.zeros_like(np.asarray(self.forcing_star.array))
            for (i, j) in indep:
                vals = _eval_nd(forcing_fn[i, j])
                new_arr[:, i, j] = vals
                if i != j:
                    new_arr[:, j, i] = vals
            self.forcing_star.array[...] = new_arr
        elif vtype == uw.VarType.VECTOR:
            dim = self.mesh.dim
            new_arr = np.zeros_like(np.asarray(self.forcing_star.array))
            for i in range(dim):
                new_arr[:, i] = _eval_nd(forcing_fn[i])
            self.forcing_star.array[...] = new_arr
        else:  # SCALAR
            self.forcing_star.array[:] = _eval_nd(forcing_fn)


## Consider Deprecating this one - it is the same as the Lagrangian_Swarm but
## sets up the swarm for itself. This does not have a practical use-case - the swarm version
## is slower, more cumbersome, and less stable / accurate. The only reason to use
## it is if there is an existing swarm that we can re-purpose.


class Lagrangian(_DDtBase):
    r"""
    Swarm-based Lagrangian history manager for material tracking.

    Manages the update of a Lagrangian variable :math:`\psi` on a swarm
    across timesteps. Creates and manages its own internal swarm for
    tracking material properties through the flow.

    .. math::

        \psi_p^{t-n\Delta t} \leftarrow \psi_p^{t-(n-1)\Delta t}

        \psi_p^{t-(n-1)\Delta t} \leftarrow \psi_p^{t-(n-2)\Delta t} \cdots

        \psi_p^{t-\Delta t} \leftarrow \psi_p^{t}

    The Lagrangian approach follows material points through the flow,
    avoiding numerical diffusion in advection. History values are stored
    on swarm variables with proxy mesh variables for solver integration.

    Parameters
    ----------
    mesh : underworld3.discretisation.Mesh
        The computational mesh.
    psi_fn : sympy.Function
        The quantity to track (e.g., stress tensor ``stokes.stress``).
    V_fn : sympy.Function
        Velocity field for particle advection.
    vtype : VarType
        Variable type (SCALAR, VECTOR, SYM_TENSOR, etc.).
    degree : int
        Polynomial degree for proxy mesh variables.
    continuous : bool
        Whether proxy variables are continuous across elements.
    varsymbol : str, default=r"u"
        LaTeX symbol for display.
    verbose : bool, default=False
        Enable verbose output during updates.
    bcs : list, default=[]
        Boundary conditions (currently unused for swarm variables).
    order : int, default=1
        Number of history timesteps to store.
    smoothing : float, default=0.0
        Smoothing parameter for projections.
    fill_param : int, default=3
        Fill parameter for swarm population density.

    Notes
    -----
    The Lagrangian method is ideal for:

    - Viscoelastic stress history tracking
    - Material property advection without diffusion
    - Tracking compositional fields

    The internal swarm is automatically advected during updates.

    See Also
    --------
    SemiLagrangian : Mesh-based semi-Lagrangian with departure points.
    Lagrangian_Swarm : For user-provided swarms.
    """

    def _adjoint_support(self):
        return (True, "a copy on the particle set; valid while that set is fixed across the step — the swarm's advection record says whether it was")

    commits_flux_in_post_solve = True

    #: A particle that entered through an inflow this step takes
    #: :attr:`inflow_value` (see :meth:`_apply_inflow_value`).
    applies_inflow_value = True

    instances = (
        0  # count how many of these there are in order to create unique private mesh variable ids
    )

    @timing.routine_timer_decorator
    def __init__(
        self,
        mesh: uw.discretisation.Mesh,
        psi_fn: sympy.Function,
        V_fn: sympy.Function,
        vtype: uw.VarType,
        degree: int,
        continuous: bool,
        varsymbol: Optional[str] = r"u",
        verbose: Optional[bool] = False,
        bcs=[],
        order=1,
        smoothing=0.0,
        fill_param=3,
        proxy_location="cells",
        proxy_sampling="reconstruct",
        units=None,
    ):
        super().__init__()

        # create a new swarm to manage here
        dudt_swarm = uw.swarm.Swarm(mesh)

        self.mesh = mesh
        self.swarm = dudt_swarm
        self.psi_fn = psi_fn
        self.V_fn = V_fn
        self.verbose = verbose
        self.order = order
        psi_units = _history_units(psi_fn, units)
        self._components = _storage_components(vtype, tuple(sympy.Matrix(psi_fn).shape))

        self._init_history_tracking(order)

        psi_star = []
        self.psi_star = psi_star

        for i in range(order):
            self.psi_star.append(
                uw.swarm.SwarmVariable(
                    f"psi_star_sw_{self.instance_number}_{i}",
                    self.swarm,
                    vtype=vtype,
                    proxy_degree=degree,
                    proxy_continuous=continuous,
                    proxy_location=proxy_location,
                    proxy_sampling=proxy_sampling,
                    varsymbol=rf"{varsymbol}^{{ {'*'*(i+1)} }}",
                    units=psi_units,
                )
            )

        # No user-settable theta on the swarm-based Lagrangian flavors:
        # Crank-Nicolson (0.5) is their fixed Adams-Moulton value.
        self._init_coefficient_expressions(order, 0.5)

        dudt_swarm.populate(fill_param)
        # The class owns this swarm and carries the stress on it, so it also
        # keeps it populated: without refilling starved cells, a flow that
        # carries particles out through an open boundary empties the downstream
        # cells and the proxy has nothing to interpolate. The control both fills
        # starved cells and caps over-full ones (a bare refill-only dict grows
        # the swarm without bound where particles pile up against a wall): the
        # bounds are set from the initial occupancy, with a floor at the linear
        # fit minimum.
        # The manager applies the control itself after each advection rather
        # than leaving it on the swarm, so it knows which particles the refill
        # created: those are the ones an inflow datum must reach (#783).
        _npart = int(uw.mpi.comm.allreduce(np.asarray(dudt_swarm._particle_coordinates.data).shape[0], op=uw.MPI.SUM))
        _ncell = int(uw.mpi.comm.allreduce(mesh._centroids.shape[0], op=uw.MPI.SUM))
        _mean = _npart / max(_ncell, 1)
        self._population_control = {
            "min_per_cell": max(mesh.dim + 1, int(0.5 * _mean)),
            "max_per_cell": max(2 * (mesh.dim + 1), int(3.0 * _mean)),
        }

        # Register with the active default model as a Snapshottable
        # state-bearer. Safe if no model is active.
        self._register_with_default_model()

        # Phase-1 remesh redesign: register the adapt-time hook on the
        # mesh. Lagrangian's psi_star history lives on a swarm, not on
        # the mesh — its transfer is the swarm's own particle migration
        # under the deformed cells, which is already correct.  Phase 1
        # hook is therefore a no-op (no mesh-side state to transfer);
        # Phase 2 may attach ALE-style annotation here in parallel with
        # SemiLagrangian.
        try:
            self.mesh.register_remesh_hook(self)
        except AttributeError:
            # Sanctioned swallow: an older Mesh without the remesh-hook
            # registry — this DDt then simply runs without adapt-time ALE.
            pass

        return

    def on_remesh(self, ctx):
        """Adapt-time hook (Phase 1 no-op).

        Lagrangian history is carried by the underlying swarm (each
        particle holds its own ``psi_star`` values), so there is no
        mesh-side state to transfer on an adapt — the swarm's particle
        positions stay put and the new cells re-claim them. Method is
        defined so the registration shim has a target.
        """
        del ctx  # Phase 1: explicitly unused
        return

    @property
    def state(self) -> "DDtLagrangianState":
        return DDtLagrangianState(
            **self._core_state_kwargs(),
            psi_star_var_names=[ps.clean_name for ps in self.psi_star],
        )

    @state.setter
    def state(self, s: "DDtLagrangianState") -> None:
        self._validate_state_schema(s, DDtLagrangianState)
        self._validate_psi_star_names(s.psi_star_var_names)
        # No theta parameter on this flavor — fixed Crank-Nicolson value.
        self._restore_core_state(s, am_theta=0.5)


    def initialise_history(self):
        r"""Initialize all history slots to the current value of :math:`\psi`.

        Called automatically on the first ``update_pre_solve``. Can also
        be called manually after setting initial conditions.
        """
        psi_star_0 = self.psi_star[0]
        # Every component evaluated before any is written (audit SWARM-06): a
        # partial write marks the proxy stale and a later evaluation of a psi_fn
        # that reads psi_star would see a half-updated history.
        coords = np.asarray(self.swarm._particle_coordinates.data)
        updated = {}
        for i in range(psi_star_0.shape[0]):
            for j in range(psi_star_0.shape[1]):
                ij = psi_star_0._data_layout(i, j)
                if ij in updated:
                    continue
                updated[ij] = np.asarray(_to_nondim_ndarray(
                    _history_evaluate(self.psi_fn[i, j], coords)
                )).reshape(-1)
        for ij, vals in updated.items():
            psi_star_0.data[:, ij] = vals

        # Copy to all other history slots
        for k in range(1, self.order):
            self.psi_star[k].data[...] = psi_star_0.data[...]

        self._history_initialised = True
        return

    ## Note: We may be able to eliminate this
    ## The SL updater and the Lag updater have
    ## different sequencing because of the way they
    ## update the history. It makes more sense for the
    ## full Lagrangian swarm to be updated after the solve
    ## and this means we have to grab the history values first.

    def update(
        self,
        dt: float,
        evalf: Optional[bool] = False,
        verbose: Optional[bool] = False,
    ):
        """Update history (alias for ``update_post_solve``)."""
        self.update_post_solve(dt, evalf, verbose)
        return

    def update_pre_solve(
        self,
        dt: float,
        evalf: Optional[bool] = False,
        verbose: Optional[bool] = False,
        store_result: bool = True,
        **_ignored,
    ):
        """Pre-solve: auto-initialise history on first call.

        ``store_result`` is accepted for a uniform hook signature and ignored:
        this flavour records the stress at its particles in the post-solve.
        """
        self._dt = dt = self._nondim_timestep(dt)

        if not self._history_initialised:
            self.initialise_history()

        # Update coefficient values for current effective_order and dt
        _update_bdf_values(self._bdf_coeffs, self.effective_order, self._dt, self._dt_history)
        _update_am_values(self._am_coeffs, self.effective_order, 0.5)

        return

    def _apply_inflow_value(self, dt, created):
        r"""Give every particle that entered this step the inflow datum.

        No particle arrives from outside: the population control CREATES the
        particles of an emptied inlet cell, at lattice points anywhere in the
        cell, and gives them a reconstruction from the nearest old particles,
        which is the wrong state for fluid that has just entered. The inlet
        then carries a smear of whatever was upstream a step ago and hands it
        downstream (#783).

        A particle entered if its back-trace leaves the domain and the flow
        comes in where it left. The trace is :math:`x - \hat{u}\,s` with
        :math:`s = |u|\,\Delta t` for a particle that moved (the test the
        integration-point flavour applies to a restored departure point,
        #745) and :math:`s = 2\,r_{\rm cell}` for one created this step, the
        last ``created`` rows in storage, whose position inside the cell says
        nothing about when it entered; :math:`r_{\rm cell}` is the RMS
        vertex-to-centroid distance, so :math:`2r` is the cell's own extent
        (0.9 to 1.3 of the edge on triangles). The trace of a particle beside
        a wall can leave through the wall, at a corner, along a curved wall,
        or where the flow separates, so the boundary velocity decides: at the
        point where the trace left, the flow must cross the boundary inward
        at more than 30 degrees. A no-slip wall has no velocity there and a
        free-slip wall only a tangential one. Collective: the velocities and
        the datum are read on every rank.

        TODO(DESIGN): a trace that wraps through a periodic seam also reads as
        entered, as it does in the integration-point rule (#745).
        """
        if self._inflow_value is None:
            return
        swarm = self.swarm
        dim = self.mesh.dim
        dt = self._nondim_timestep(dt)
        X = np.asarray(swarm._particle_coordinates.data).reshape(-1, dim)
        U = np.asarray(_to_nondim_ndarray(_history_evaluate(self.V_fn, X))).reshape(X.shape[0], dim)
        speed = np.linalg.norm(U, axis=1)
        moving = speed > 0.0
        direction = np.zeros_like(U)
        direction[moving] = U[moving] / speed[moving, None]
        distance = speed * dt
        if created > 0:
            cells = np.asarray(swarm._owning_cells())[-created:]
            distance[-created:] = np.maximum(
                distance[-created:], 2.0 * np.asarray(self.mesh._cell_radii)[cells])
        departure = X - direction * distance[:, None]
        restored = np.asarray(self.mesh.return_coords_to_bounds(departure.copy())).reshape(departure.shape)
        outward = departure - restored
        left = moving & np.any(outward != 0.0, axis=1)
        # The boundary velocity where each trace left; read on every rank.
        U_boundary = np.asarray(_to_nondim_ndarray(
            _history_evaluate(self.V_fn, restored[left]))).reshape(-1, dim)
        crossing = np.einsum("ij,ij->i", U_boundary, outward[left])
        steep = crossing < -0.5 * np.linalg.norm(U_boundary, axis=1) * np.linalg.norm(outward[left], axis=1)
        entered = np.zeros(X.shape[0], dtype=bool)
        entered[np.nonzero(left)[0][steep]] = True
        n_entered = int(entered.sum())
        if uw.mpi.size > 1:
            n_entered = uw.mpi.comm.allreduce(n_entered, op=uw.MPI.SUM)
        if n_entered == 0:
            return
        for slot in self.psi_star:
            self._write_inflow(slot, X, entered)

    def update_post_solve(
        self,
        dt: float,
        evalf: Optional[bool] = False,
        verbose: Optional[bool] = False,
        **_ignored,
    ):
        """Shift history chain and advect swarm after solve."""
        self._dt = dt = self._nondim_timestep(dt)

        # Record timestep history for variable-dt BDF
        for i in range(self.order - 1, 0, -1):
            self._dt_history[i] = self._dt_history[i - 1]
        self._dt_history[0] = dt
        self._note_history_shift(dt)

        for h in range(self.order - 1):
            i = self.order - (h + 1)

            # copy the information down the chain
            if verbose:
                print(f"Lagrange order = {self.order}")
                print(f"Lagrange copying {i-1} to {i}")

            self.psi_star[i].array[...] = self.psi_star[i - 1].array[...]

        # Now update the swarm variable. psi_fn is the constitutive flux and
        # reads psi_star[0] itself, so every component is evaluated BEFORE any is
        # written: writing one marks the proxy stale, and a later evaluation
        # would then read a history that is half new (audit SWARM-06, the reason
        # Lagrangian_Swarm computes all its components first).
        psi_star_0 = self.psi_star[0]
        # Any pending migration runs here, on every rank, before the particle
        # coordinates are taken: every read below refreshes proxies first,
        # agreed, and a migration inside one of those would leave ``coords``
        # describing particles that have since moved.
        self.swarm._sync_before_assembly()
        coords = np.asarray(self.swarm._particle_coordinates.data)
        updated = {}
        for i in range(psi_star_0.shape[0]):
            for j in range(psi_star_0.shape[1]):
                ij = psi_star_0._data_layout(i, j)
                if ij in updated:
                    continue
                updated[ij] = np.asarray(_to_nondim_ndarray(
                    _history_evaluate(self.psi_fn[i, j], coords, evalf=evalf)
                )).reshape(-1)
        for ij, vals in updated.items():
            psi_star_0.data[:, ij] = vals

        # Now update the swarm locations

        self.swarm.advection(
            self.V_fn,
            delta_t=dt,
            restore_points_to_domain_func=self.mesh.return_coords_to_bounds,
        )
        created, _ = self.swarm.repopulate(**self._population_control)
        self._apply_inflow_value(dt, created)

        if self._n_solves_completed < self.order:
            self._n_solves_completed += 1


class Lagrangian_Swarm(_DDtBase):
    r"""
    Swarm-based Lagrangian history manager (user-provided swarm).

    Manages the update of a Lagrangian variable :math:`\psi` on a user-supplied
    swarm across timesteps:

    .. math::

        \psi_p^{t-n\Delta t} \leftarrow \psi_p^{t-(n-1)\Delta t}

        \psi_p^{t-(n-1)\Delta t} \leftarrow \psi_p^{t-(n-2)\Delta t} \cdots

        \psi_p^{t-\Delta t} \leftarrow \psi_p^{t}

    Unlike ``Lagrangian``, this class uses a user-provided swarm rather than
    creating its own. The swarm should already be populated and configured
    for tracking material points.

    Parameters
    ----------
    swarm : underworld3.swarm.Swarm
        User-provided swarm for material point tracking.
    psi_fn : sympy.Function
        The quantity to track (e.g., stress tensor from a solver).
    vtype : underworld3.VarType
        Variable type (SCALAR, VECTOR, SYM_TENSOR, etc.).
    degree : int
        Interpolation degree for proxy mesh variables.
    continuous : bool
        Whether proxy mesh variables should be continuous.
    varsymbol : str, optional
        LaTeX symbol for display (default ``"u"``).
    verbose : bool, optional
        Enable verbose output (default ``False``).
    bcs : list, optional
        Boundary conditions (currently unused, default ``[]``).
    order : int, optional
        Order of time integration (1-3) (default ``1``).
    smoothing : float, optional
        Smoothing parameter (default ``0.0``).
    proxy_location : {"nodes", "integration_points", "cells"}, optional
        Where each history slot's proxy lives; ``"integration_points"``
        reconstructs the particle history at the integration points and the
        weak form reads it there directly, with no nodal proxy and no basis
        interpolation (the Ellipsis / Underworld PIC-LIP mapping);
        ``"cells"`` fits a least-squares polynomial of degree ``degree`` per
        cell, exact for polynomial histories and integrated exactly by the
        default rule.
    proxy_sampling : {"reconstruct", "share"}, optional
        How each slot's proxy reads the particles (default ``"reconstruct"``).
        ``"share"`` requires ``proxy_location="integration_points"`` and gives
        every integration point the mean of the particles it speaks for — the
        cell-restricted Voronoi share. For a HISTORY that is usually what is
        wanted: every particle's state contributes, the average is bounded by
        the particle values so it cannot invent a stress the swarm never held,
        and the stencil cannot reach across a cell wall into another material.
        See :doc:`../../advanced/particle-population-and-materials`.
    step_averaging : int, optional
        Number of steps for history averaging (default ``2``).

    Attributes
    ----------
    mesh : underworld3.discretisation.Mesh
        Reference to the computational mesh (from swarm).
    swarm : underworld3.swarm.Swarm
        The user-provided swarm.
    psi_fn : sympy.Function
        Symbolic expression for the tracked quantity.
    order : int
        Order of BDF integration.
    step_averaging : int
        Number of steps for averaging (affects BDF scaling).
    psi_star : list
        History values :math:`\psi^*, \psi^{**}, \ldots` as swarm variables.

    Notes
    -----
    Key differences from ``Lagrangian`` class:

    - Uses user-provided swarm (not internally created)
    - Swarm advection is NOT performed (user's responsibility)
    - Step averaging for smoothing history updates
    - Suitable when swarm is shared between multiple history managers

    The ``step_averaging`` parameter scales the BDF formula to account for
    updates that occur over multiple sub-steps within a timestep.

    See Also
    --------
    Lagrangian : Creates and manages its own swarm with advection.
    SemiLagrangian : Nodal-swarm approach for advection-dominated problems.
    Eulerian : Pure mesh-based history (no particle tracking).
    """

    def _adjoint_support(self):
        return (True, "a copy on the particle set; valid while that set is fixed across the step — the swarm's advection record says whether it was")

    commits_flux_in_post_solve = True

    instances = (
        0  # count how many of these there are in order to create unique private mesh variable ids
    )

    @timing.routine_timer_decorator
    def __init__(
        self,
        swarm: uw.swarm.Swarm,
        psi_fn: sympy.Function,
        vtype: uw.VarType,
        degree: int,
        continuous: bool,
        varsymbol: Optional[str] = r"u",
        verbose: Optional[bool] = False,
        bcs=None,
        order=1,
        smoothing=0.0,
        step_averaging=2,
        proxy_location="nodes",
        proxy_sampling="reconstruct",
        particle_update="pic",
        residual_retention=1.0,
    ):
        super().__init__()

        self.mesh = swarm.mesh
        self.swarm = swarm
        self.psi_fn = psi_fn
        self.verbose = verbose
        self.order = order
        self.step_averaging = step_averaging
        if particle_update not in ("pic", "flip"):
            raise ValueError(f"particle_update must be 'pic' or 'flip', not {particle_update!r}")
        # "pic": after a solve every particle takes the mesh solution at its
        # position (blended over step_averaging steps), so sub-cell particle
        # detail is re-projected away each step. "flip": the particle keeps
        # its own value and adds the mesh INCREMENT, solution minus the proxy
        # the mesh saw, evaluated at the particle; the sub-cell residual
        # survives, scaled by residual_retention (1 = FLIP, 0 = PIC; set it
        # to exp(-kappa dt pi^2 / l^2) to let a diffusing residual decay).
        self.particle_update = particle_update
        self.residual_retention = residual_retention
        # "integration_points": each slot's proxy is an IntegrationPointVariable
        # reconstructed from the particles at the rule and read there directly
        # (the Ellipsis / Underworld PIC-LIP mapping); no nodal proxy.
        # "cells": each slot's proxy is a least-squares polynomial per cell
        # (discontinuous, degree `degree`), exact for polynomial histories
        # and integrated exactly by the default rule.
        self.proxy_location = proxy_location
        # "share": each integration point averages the particles whose nearest
        # point within their own cell it is, so every particle's history
        # reaches the assembly and the average stays inside the range the
        # particles hold.
        self.proxy_sampling = proxy_sampling

        self._init_history_tracking(order)

        # Sample the history before the particles first move. Left to the
        # first update_pre_solve, the sampling happens AFTER the user's
        # swarm.advection() and the first step transports nothing (a
        # one-step lag, measured as 0.05 of displacement on the rotating
        # Gaussian, 2026-09-08). Weak reference: the swarm must not own us.
        import weakref

        _self = weakref.ref(self)

        def _initialise_before_first_move():
            mgr = _self()
            if mgr is not None and not mgr._history_initialised:
                mgr.initialise_history()

        hooks = getattr(swarm, "_pre_advection_hooks", None)
        if hooks is not None:
            hooks.append(_initialise_before_first_move)

        psi_star = []
        self.psi_star = psi_star

        for i in range(order):
            self.psi_star.append(
                uw.swarm.SwarmVariable(
                    f"psi_star_sw_{self.instance_number}_{i}",
                    self.swarm,
                    vtype=vtype,
                    proxy_degree=degree,
                    proxy_continuous=continuous,
                    proxy_location=proxy_location,
                    proxy_sampling=proxy_sampling,
                    varsymbol=rf"{varsymbol}^{{ {'*'*(i+1)} }}",
                )
            )

        # No user-settable theta on the swarm-based Lagrangian flavors:
        # Crank-Nicolson (0.5) is their fixed Adams-Moulton value.
        self._init_coefficient_expressions(order, 0.5)

        # Register with the active default model as a Snapshottable
        # state-bearer. Safe if no model is active.
        self._register_with_default_model()

        return

    @property
    def state(self) -> "DDtLagrangianSwarmState":
        return DDtLagrangianSwarmState(
            **self._core_state_kwargs(),
            psi_star_var_names=[ps.clean_name for ps in self.psi_star],
        )

    @state.setter
    def state(self, s: "DDtLagrangianSwarmState") -> None:
        self._validate_state_schema(s, DDtLagrangianSwarmState)
        self._validate_psi_star_names(s.psi_star_var_names)
        # No theta parameter on this flavor — fixed Crank-Nicolson value.
        self._restore_core_state(s, am_theta=0.5)


    def initialise_history(self):
        r"""Initialize all history slots to the current value of :math:`\psi`.

        Called automatically on the first ``update_pre_solve``. Can also
        be called manually after setting initial conditions.
        """
        psi_star_0 = self.psi_star[0]
        # Component-wise write through the canonical (N, components) storage.
        # Indexing the SwarmVariable itself (``psi_star_0[i, j]``) returns a
        # *symbolic* component with no ``.data`` — the modern component
        # address is ``.data[:, var._data_layout(i, j)]`` (audit SWARM-06).
        coords = np.asarray(self.swarm._particle_coordinates.data)
        for i in range(psi_star_0.shape[0]):
            for j in range(psi_star_0.shape[1]):
                updated_psi = _history_evaluate(
                    self.psi_fn[i, j],
                    coords,
                )
                psi_star_0.data[:, psi_star_0._data_layout(i, j)] = np.asarray(
                    _to_nondim_ndarray(updated_psi)
                ).reshape(-1)

        # Copy to all other history slots
        for k in range(1, self.order):
            self.psi_star[k].data[...] = psi_star_0.data[...]

        self._history_initialised = True
        return

    ## Note: We may be able to eliminate this
    ## The SL updater and the Lag updater have
    ## different sequencing because of the way they
    ## update the history. It makes more sense for the
    ## full Lagrangian swarm to be updated after the solve
    ## and this means we have to grab the history values first.

    def update(
        self,
        dt: float,
        evalf: Optional[bool] = False,
        verbose: Optional[bool] = False,
    ):
        """Update history (alias for ``update_post_solve``)."""
        self.update_post_solve(dt, evalf, verbose)
        return

    def update_pre_solve(
        self,
        dt: float,
        evalf: Optional[bool] = False,
        verbose: Optional[bool] = False,
        **_ignored,
    ):
        """Pre-solve: auto-initialise history on first call. Extra keyword
        arguments (the nodal manager's ``store_result``, ``dt_physical``,
        ``monotone_mode``) are accepted and ignored so a solver written for
        the nodal history can drive this one."""
        self._dt = dt = self._nondim_timestep(dt)

        if not self._history_initialised:
            self.initialise_history()

        # Update coefficient values for current effective_order and dt
        _update_bdf_values(self._bdf_coeffs, self.effective_order, self._dt, self._dt_history)
        _update_am_values(self._am_coeffs, self.effective_order, 0.5)

        return

    def _proxy_values_at_particles(self, slot, coords, evalf):
        """The slot's proxy evaluated at the particles, shaped like ``slot.data``.

        A ``"cells"`` proxy is read through its own fitted polynomials (exact,
        no locator round trip); any other proxy through ``evaluate`` of the
        proxy mesh variable's symbol.
        """
        # Reading the proxy's numbers: refresh first, on every rank together
        # (a refresh on this rank's own flag hung when the flags differed),
        # else the residual is taken against a stale fit.
        slot._refresh_proxy_collective()
        projector = getattr(slot, "_cell_projector", None)
        if projector is not None and getattr(slot, "_proxy_location", None) == "cells":
            vals = projector.interpolate(np.asarray(slot._meshVar.data), coords)
            return np.nan_to_num(vals)
        mv = slot._meshVar
        out = np.empty((coords.shape[0], slot.data.shape[1]))
        for i in range(slot.shape[0]):
            for j in range(slot.shape[1]):
                ij = slot._data_layout(i, j)
                out[:, ij] = np.asarray(_to_nondim_ndarray(
                    _history_evaluate(mv.sym[i, j], coords, evalf=evalf)
                )).reshape(-1)
        return out

    def update_post_solve(
        self,
        dt: float,
        evalf: Optional[bool] = False,
        verbose: Optional[bool] = False,
        **_ignored,
    ):
        r"""Evaluate the current :math:`\psi` at the particles, then shift the
        history chain and store it in slot 0.

        The evaluation comes FIRST, every component of it: ``psi_fn`` may
        read the history itself (a viscoelastic stress is
        :math:`2\eta_{\rm eff}E_{\rm eff}(\sigma^*, \sigma^{**})`), and
        writing a component of slot 0 marks its proxy stale, so an
        evaluation after a partial write would read a history that is half
        new (audit SWARM-06); a shift before the evaluation would hand the
        stress expression the wrong levels.
        """
        self._dt = dt = self._nondim_timestep(dt)

        phi = 1 / self.step_averaging
        psi_star_0 = self.psi_star[0]
        # Any pending migration runs here, on every rank, before the particle
        # coordinates are taken: every read below refreshes proxies first,
        # agreed, and a migration inside one of those would leave ``coords``
        # describing particles that have since moved.
        self.swarm._sync_before_assembly()
        coords = np.asarray(self.swarm._particle_coordinates.data)
        if self.particle_update == "flip":
            # The proxy the mesh saw during this solve, at the particles: the
            # residual psi_p - proxy(x_p) is what the mesh never resolved.
            proxy_at_p = self._proxy_values_at_particles(psi_star_0, coords, evalf)
        updated = {}
        for i in range(psi_star_0.shape[0]):
            for j in range(psi_star_0.shape[1]):
                ij = psi_star_0._data_layout(i, j)
                if ij in updated:
                    continue                       # symmetric storage: one evaluation per slot
                updated[ij] = np.asarray(_to_nondim_ndarray(
                    _history_evaluate(self.psi_fn[i, j], coords, evalf=evalf)
                )).reshape(-1)

        # Record timestep history for variable-dt BDF
        for i in range(self.order - 1, 0, -1):
            self._dt_history[i] = self._dt_history[i - 1]
        self._dt_history[0] = dt
        self._note_history_shift(dt)

        for h in range(self.order - 1):
            i = self.order - (h + 1)
            if verbose:
                print(f"Lagrange swarm order = {self.order}: copying slot {i-1} to {i}", flush=True)
            self.psi_star[i].data[...] = self.psi_star[i - 1].data[...]

        # Store slot 0 component-by-component through the canonical
        # (N, components) storage (audit SWARM-06).
        for ij, updated_psi in updated.items():
            if self.particle_update == "flip":
                residual = np.asarray(psi_star_0.data[:, ij]) - proxy_at_p[:, ij]
                psi_star_0.data[:, ij] = updated_psi + self.residual_retention * residual
            else:
                psi_star_0.data[:, ij] = (
                    phi * updated_psi + (1 - phi) * psi_star_0.data[:, ij]
                )

        if self._n_solves_completed < self.order:
            self._n_solves_completed += 1

        return



def _psi_shape_for(vtype, cdim):
    """The symbolic shape a history of ``vtype`` must have."""
    if vtype == uw.VarType.SCALAR:
        return (1, 1)
    if vtype == uw.VarType.VECTOR:
        return (1, cdim)
    if vtype in (uw.VarType.SYM_TENSOR, uw.VarType.TENSOR):
        return (cdim, cdim)
    return None                     # MATRIX and friends: shape is the caller's


class IntegrationPointSemiLagrangian(_DDtBase):
    r"""Semi-Lagrangian history stored at the mesh integration points.

    The history slots ``psi_star[k]`` are
    :class:`~underworld3.discretisation.IntegrationPointVariable` objects, so
    the value the weak form sees at each integration point is the discrete
    solution from ``k+1`` steps ago evaluated **exactly** at the departure
    point of that integration point. There is no nodal history field and no
    second interpolation: only the FE solution's own error remains in the
    advected term. Compare :class:`SemiLagrangian`, which samples at the
    nodes, stores a nodal ``psi_star`` and lets the assembler interpolate it
    to the integration points.

    Because a delta field cannot be sampled off its points, the chain
    ``psi_star[k] <- psi_star[k-1]`` of :class:`SemiLagrangian` is replaced
    by nodal **snapshots** of the solution and of the velocity at the last
    ``order`` times. Slot ``k`` is filled by tracing ``k+1`` segments back
    from every integration point (segment ``j`` with the velocity at time
    ``n-j`` and that step's ``dt``) and evaluating the snapshot from time
    ``n-k`` at the foot. Every slot carries one evaluation error rather than
    one per generation.

    Scalar, vector and tensor histories are all carried: pass ``vtype``, and
    the slots hold one value per INDEPENDENT component per integration point
    (a symmetric tensor in 2-D is 2x2 symbolically and three columns in
    storage). The trace-back and the weighted sums are shape-agnostic; only
    the fills know the shape. A vector history is what a Navier-Stokes
    momentum term needs, a symmetric tensor what a viscoelastic stress
    history needs.

    What is not here (yet): units-aware velocity reduction, ALE / old-frame
    trace-back. Use
    :class:`SemiLagrangian` for those, or :class:`Lagrangian_Swarm` when the
    history should ride on particles rather than on the rule.

    Parameters
    ----------
    mesh, psi_fn, V_fn, degree, continuous, varsymbol, verbose, bcs, order, theta
        As for :class:`SemiLagrangian`. ``psi_fn`` may be a ``MeshVariable``
        (its nodal data is then copied into the snapshot rather than
        re-evaluated) or an expression, of any ``vtype``.
    ``V_fn`` may be any expression (``-v``, ``v/2``, ``c(t) v``); the
    velocity history caches it by evaluation at each time level.
    """

    def _adjoint_support(self):
        return (False, "the departure-point trace is differentiable in the velocity, but the interpolation at the departure points is not materialised as an operator")

    #: Departure points restored to the boundary take :attr:`inflow_value`
    #: there when one is set (#745); without one they sample the edge.
    applies_inflow_value = True

    _commit_projection = None
    _commit_flat = None

    def commit_flux_to_history(self, flux, verbose=False):
        """Project the new flux into the nodal snapshot and read it at the
        points, then shift both ladders.

        Two ladders have to move together here. ``psi_star`` holds the history
        at the integration points, where the assembler reads it; ``psi_snap``
        holds it nodally, which is what the next trace-back samples at the
        departure points. A flux committed only to ``psi_star`` does not
        survive a step -- the fill overwrites it from ``psi_snap`` -- so the
        committed stress goes to both.

        The projection, rather than a pointwise evaluation, is what the nodal
        trace-back does and is what the snapshot needs: the trace-back samples
        the snapshot between its nodes, so the snapshot has to be the L2 fit of
        the flux on the history space, not the flux read at the nodes. Its
        target is a separate field from the flux's inputs, so the projection is
        explicit and needs no snapshot substitution.
        """
        history = self.psi_star[0]
        flux = sympy.Matrix(flux)
        columns = _storage_components(self.vtype, flux.shape)

        if self._commit_projection is None:
            self._commit_flat = uw.discretisation.MeshVariable(
                f"flux_nodal_{self.instance_number}", self.mesh, (1, len(columns)),
                vtype=uw.VarType.MATRIX, degree=self.degree,
                continuous=self.continuous,
                varsymbol=rf"{{F^{{\mathrm{{nodal}}}}_{{{self.instance_number}}}}}")
            self._commit_projection = uw.systems.solvers.SNES_MultiComponent_Projection(
                self.mesh, u_Field=self._commit_flat, n_components=len(columns),
                verbose=self.verbose)
        self._commit_projection.uw_function = sympy.Matrix(
            [[flux[i, j] for (i, j) in columns]])
        self._commit_projection.smoothing = self._store_smoothing_alpha()
        self._commit_projection.solve(verbose=verbose)

        # Oldest first, so each level reads the one above before it is written.
        for level in range(self.order - 1, 0, -1):
            self.psi_star[level].data[...] = self.psi_star[level - 1].data[...]
            self.psi_snap[level].data[...] = self.psi_snap[level - 1].data[...]

        points = np.asarray(history.integration_points).reshape(-1, self.mesh.cdim)
        for column in range(len(columns)):
            nodal = self._commit_flat.data[:, column]
            self.psi_snap[0].data[:, column] = np.asarray(nodal).reshape(-1)
            history.data[:, column] = np.asarray(_history_evaluate(
                self._commit_flat.sym[0, column], points)).reshape(-1)

        self._history_committed = True

    def __init__(
        self,
        mesh,
        psi_fn,
        V_fn,
        vtype=VarType.SCALAR,
        degree: int = 1,
        continuous: bool = True,
        varsymbol: Optional[str] = None,
        verbose: bool = False,
        bcs=None,
        order: int = 1,
        theta: float = 0.5,
        monotone_mode: Optional[str] = None,
        with_forcing_history: bool = False,
        store_smoothing: float = 0.0,
        units=None,
        **_unsupported,      # TODO(BUG): swallowed without a stated failure mode (Charter 5)
    ):
        super().__init__()
        self.vtype = vtype
        self.monotone_mode = monotone_mode
        self.with_forcing_history = bool(with_forcing_history)
        self.store_smoothing = store_smoothing
        self.mesh = mesh
        if bcs:
            raise ValueError("IntegrationPointSemiLagrangian applies no boundary conditions to its "
                             "store; an inflow is set through inflow_value")
        self.bcs = []
        self.verbose = verbose
        self.degree = degree
        self.continuous = continuous
        self.order = order
        self.theta = float(theta)
        self.V_fn = V_fn

        if hasattr(psi_fn, "sym") and not isinstance(psi_fn, sympy.Basic):
            self._psi_meshVar = psi_fn
            self._psi_fn = psi_fn.sym
        else:
            self._psi_meshVar = None
            self._psi_fn = psi_fn if isinstance(psi_fn, sympy.Matrix) else sympy.Matrix([[psi_fn]])

        self._check_psi_shape(self._psi_fn)

        self._init_history_tracking(order)
        self._check_rule_oversampling(degree)

        if varsymbol is None:
            varsymbol = rf"u_{{ [{self.instance_number}] }}"
        inst = self.instance_number

        psi_units = _history_units(self._psi_fn, units)

        # A vector or tensor history is one dof per INDEPENDENT component per
        # point. The trace-back and the weighted sums are shape-agnostic, so
        # the shape changes only how much each slot stores and how many
        # columns the fills write. Let the variable derive its own count from
        # the vtype (a symmetric tensor in 2-D is 2x2 symbolically and three
        # columns in storage) and read it back.

        # History slots at the integration points (injected, never sampled).
        self.psi_star = [
            uw.discretisation.IntegrationPointVariable(
                f"psi_star_ip_{inst}_{k}", mesh, vtype=vtype,
                varsymbol=rf"{{ {varsymbol}^{{ {'*' * (k + 1)} }} }}",
                units=psi_units,
            )
            for k in range(order)
        ]
        # Nodal snapshots of the solution and velocity at times n, n-1, ...
        # (sampled at the departure points).
        self.psi_snap = [
            uw.discretisation.MeshVariable(
                f"psi_snap_ip_{inst}_{k}", mesh, vtype=vtype,
                degree=degree, continuous=continuous,
                varsymbol=rf"{{ {varsymbol}^{{ (n-{k}) }} }}",
                units=psi_units,
            )
            for k in range(order)
        ]
        self.num_components = int(self.psi_star[0].num_components)
        self._components = _storage_components(
            vtype, tuple(self.psi_star[0].sym.shape)
        )
        if len(self._components) != self.num_components:
            raise RuntimeError(
                f"IntegrationPointSemiLagrangian: {vtype} maps "
                f"{len(self._components)} components onto "
                f"{self.num_components} stored columns"
            )
        # At least two velocity levels: the current interval's mid-time
        # velocity is extrapolated from v^n and v^{n-1}. Each level caches
        # V_fn evaluated at the nodes at that time, so V_fn may be any
        # expression (variables, ramping constants, swarm proxies).
        self._n_v = max(order, 2)          # velocity levels the segments read
        self._init_coefficient_expressions(order, self.theta)
        self._register_with_default_model()
        # The forcing (strain-rate) history the second-order exponential
        # integrator reads. Unlike the nodal flavour, which re-evaluates the
        # strain rate at its nodes, this one is carried along the same
        # characteristic as the stress: ``forcing_star`` at the points is what
        # the parcel saw a step ago, sampled from the continuous snapshot at
        # the departure point. Committed from the solved strain rate in
        # :meth:`update_forcing_history` (the constitutive model's post-solve
        # hook), traced in :meth:`_fill_slots`.
        self.forcing_star = None
        self._forcing_projection = None
        self._forcing_flat = None
        if self.with_forcing_history:
            self.forcing_star = uw.discretisation.IntegrationPointVariable(
                f"forcing_star_ip_{inst}", mesh, vtype=vtype,
                varsymbol=rf"{{ \dot\varepsilon^{{ * }}_{{ [{inst}] }} }}", units=None)
            self.forcing_snap = uw.discretisation.MeshVariable(
                f"forcing_snap_ip_{inst}", mesh, vtype=vtype,
                degree=degree, continuous=continuous,
                varsymbol=rf"{{ \dot\varepsilon^{{ (n) }}_{{ [{inst}] }} }}", units=None)

    @property
    def state(self) -> "DDtIntegrationPointState":
        return DDtIntegrationPointState(
            **self._core_state_kwargs(),
            psi_star_var_names=[ps.clean_name for ps in self.psi_star],
            psi_snap_var_names=[ps.clean_name for ps in self.psi_snap],
            with_forcing_history=bool(self.with_forcing_history),
            history_committed=bool(getattr(self, "_history_committed", False)),
        )

    @state.setter
    def state(self, s: "DDtIntegrationPointState") -> None:
        self._validate_state_schema(s, DDtIntegrationPointState)
        self._validate_psi_star_names(s.psi_star_var_names)
        if s.psi_snap_var_names != [ps.clean_name for ps in self.psi_snap]:
            raise ValueError("psi_snap variable names changed since snapshot")
        if s.with_forcing_history != bool(self.with_forcing_history):
            raise ValueError("with_forcing_history differs between snapshot and instance")
        self._restore_core_state(s, am_theta=self.theta)
        self._history_committed = bool(s.history_committed)

    @property
    def store_smoothing(self) -> float:
        r"""Coefficient :math:`c` of the Laplacian term in the store projection,
        :math:`\alpha = c\,h(\mathbf{x})^2` with :math:`h` the local cell size.

        Every step the new flux is L2-projected onto the continuous snapshot and
        read back at the points. That cycle is a consistent-mass Galerkin
        transport of the carried stress and has no dissipation at the cell
        scale, so below Courant one a cell-scale mode of the stress grows from
        round-off at a rate :math:`\gamma` set by the elastic feedback (about
        2.4 per unit time on the Maxwell Waters-King start-up, 1.8 with a
        solvent fraction of 0.2, and negligible at 0.59). The term
        :math:`\alpha\nabla^2` in the projection multiplies wavenumber
        :math:`k` by :math:`1/(1+\alpha k^2)` once per step, so the mode is held
        when :math:`\alpha (\pi/h)^2 \gtrsim \gamma\,\Delta t`, i.e.
        :math:`\alpha \approx \gamma\,\Delta t\,(h/\pi)^2`. Measured on the
        1/32 mesh at :math:`\Delta t = 0.01`: 1e-5 holds it for eight time
        units at 0.1% on the peak, 3e-5 holds it unconditionally at 0.5%,
        1e-4 costs 3%. In units of the mesh cell-size field (RMS vertex-to-
        centroid distance, about 2h/3 on triangles) that is :math:`c` between
        0.03 and 0.07; the irregular mesh needs 0.07. Zero (the default) is
        the plain projection. Only the stress store is smoothed; the forcing
        history is not.
        """
        return self._store_smoothing

    @store_smoothing.setter
    def store_smoothing(self, value):
        value = float(value)
        if value < 0.0:
            raise ValueError(f"store_smoothing must be >= 0, got {value}")
        self._store_smoothing = value

    def carried_tensors(self, level: int = 0):
        """The carried history as one tensor per point, non-dimensional, with the
        points: ``(values[n, d, d], coords[n, cdim])``. The integration-point
        storage keeps the independent components in columns; this is the one
        place that unpacks them."""
        history = self.psi_star[level]
        dim = self.mesh.dim
        cols = _storage_components(self.vtype, (dim, dim))
        data = np.asarray(history.data)
        values = np.zeros((data.shape[0], dim, dim))
        for k, (i, j) in enumerate(cols):
            values[:, i, j] = data[:, k]
            values[:, j, i] = data[:, k]
        points = np.asarray(history.integration_points).reshape(-1, self.mesh.cdim)
        return values, points

    def _store_smoothing_alpha(self):
        """The smoothing the store projection uses this step: a field, so the
        dose follows the local cell on a graded mesh."""
        if self._store_smoothing <= 0.0:
            return 0.0
        return self._store_smoothing * self.mesh.cell_size() ** 2

    def spatial_weights(self):
        """As the base class, except that at ``theta = 1`` the old-level
        weights, identically zero, are returned as literals. A runtime
        constant with value zero would leave ``0 * grad(psi*)`` in the weak
        form, and the slot has no gradient to differentiate (the JIT guard
        would refuse a dead term). This is what makes the history usable in
        the composed ``AdvDiffusion`` at ``order=1, theta=1``."""
        w = super().spatial_weights()
        if self.integrator == "am" and float(self.theta) == 1.0:
            return [sympy.Integer(1)] + [sympy.Integer(0)] * (len(w) - 1)
        return w

    def _check_rule_oversampling(self, degree):
        """Refuse a rule with no more points per cell than the history space
        has local dofs.

        The solve fits the sampled departure-point values to the continuous
        space by weighted least squares on the rule (the mass matrix is exact
        on the rule, so Galerkin with a sampled load *is* that fit). The fit
        contracts in the sampled norm only, and the shifted field's sampled
        norm can exceed its true norm (aliasing of the rule on grid-scale
        modes), so the pure-advection map is never strictly contractive.
        Measured one-step growth factors, P2 on triangles, Courant 0.25
        (power iteration): 6 points 1.03-1.14 (blows up), 9 points 1.005,
        12 points 1.0003; with physical diffusion at cell Peclet 100: 6
        points 1.01 (still unstable), 9 and 12 points 0.996 (stable). Nodal
        SLCN: 0.999. So: raise at <= 1x oversampling, warn below 2x.
        """
        PETSc.Options().setValue(f"ipsl_check_{self.instance_number}_petscspace_degree", degree)
        fe = PETSc.FE().createDefault(
            self.mesh.dim, 1, self.mesh.isSimplex, self.mesh.qdegree,
            f"ipsl_check_{self.instance_number}_", PETSc.COMM_SELF,
        )
        local_dofs = fe.getDimension()
        Nq = len(np.asarray(self.mesh.integration_rule.getData()[1]))
        if Nq <= local_dofs:
            need = self._qdegree_with_at_least(local_dofs + 1)
            want = self._qdegree_with_at_least(2 * local_dofs)
            raise RuntimeError(
                f"IntegrationPointSemiLagrangian: the mesh rule has {Nq} points per cell "
                f"but a degree-{degree} history has {local_dofs} local dofs; the "
                "least-squares fit is not oversampled and is unstable at small Courant "
                f"number. For this cell type and history degree the rule needs at least "
                f"qdegree={need} (more points than dofs); 2x oversampling, the verified "
                f"setting, is qdegree={want}."
            )
        if Nq < 2 * local_dofs:
            warnings.warn(
                f"IntegrationPointSemiLagrangian: {Nq} rule points per cell for "
                f"{local_dofs} local dofs is under 2x oversampling: weakly unstable under pure "
                "advection (growth ~1.005/step at 1.5x, Courant 0.25) and stable with physical "
                "diffusion at cell Peclet <= 100. 2x (qdegree 3 for P2 on triangles) is neutral.",
                stacklevel=3,
            )

    def _qdegree_with_at_least(self, npoints, qmax=12):
        """The smallest quadrature degree whose default rule on this mesh's
        cell type has at least ``npoints`` points per cell (None if none up
        to ``qmax``). Point counts come from PETSc's own rules."""
        for q in range(self.mesh.qdegree + 1, qmax + 1):
            fe = PETSc.FE().createDefault(
                self.mesh.dim, 1, self.mesh.isSimplex, q, f"ipsl_qscan_{q}_", PETSc.COMM_SELF,
            )
            if len(np.asarray(fe.getQuadrature().getData()[1])) >= npoints:
                return q
        return None

    # ------------------------------------------------------------------
    @property
    def psi_fn(self):
        r"""Current symbolic expression :math:`\psi` being tracked."""
        return self._psi_fn

    @psi_fn.setter
    def psi_fn(self, new_fn):
        # Re-checked on every assignment, not only at construction: a solver
        # reassigns this on each setup (``DFDt.psi_fn = flux.T``), so the
        # constructor's guard would be bypassed on the one path that is
        # actually driven. A wrong shape here silently truncates -- the
        # component writer reads psi_fn[i, j] for the slots it already has.
        new_fn = new_fn if isinstance(new_fn, sympy.Matrix) else sympy.Matrix([[new_fn]])
        self._check_psi_shape(new_fn)
        self._psi_meshVar = None
        self._psi_fn = new_fn

    def _check_psi_shape(self, psi_fn):
        """Refuse a psi_fn whose shape does not match this history's vtype."""
        expected = _psi_shape_for(self.vtype, self.mesh.cdim)
        if expected is not None and tuple(psi_fn.shape) != expected:
            raise ValueError(
                f"IntegrationPointSemiLagrangian: psi_fn has shape "
                f"{tuple(psi_fn.shape)} but vtype={self.vtype} on a cdim="
                f"{self.mesh.cdim} mesh needs {expected}. Pass the vtype that "
                "matches the field, or reshape psi_fn."
            )
        # SYM_TENSOR and TENSOR have the SAME symbolic shape and different
        # storage widths (3 and 4 in 2-D), so shape alone cannot tell them
        # apart. When psi_fn is a variable, it knows its own width; without
        # this a full tensor handed to a symmetric history passes the check
        # above and dies later in the component writer with a bare broadcast
        # error that names neither vtype.
        supplied_var = getattr(self, "_psi_meshVar", None)
        wanted = len(_storage_components(self.vtype, tuple(psi_fn.shape)))
        if supplied_var is not None and expected is not None:
            if int(supplied_var.num_components) != wanted:
                raise ValueError(
                    f"IntegrationPointSemiLagrangian: psi_fn stores "
                    f"{supplied_var.num_components} components but vtype="
                    f"{self.vtype} stores {wanted}. A full tensor and a "
                    "symmetric tensor share a shape; pass the vtype the field "
                    "was built with."
                )
        components = getattr(self, "num_components", None)
        if components is not None and expected is not None and wanted != components:
            raise ValueError(
                f"IntegrationPointSemiLagrangian: psi_fn needs {wanted} stored "
                f"components but this history has {components}; vtype="
                f"{self.vtype} is probably not the vtype of the field."
            )

        # A symmetric history stores the upper triangle, so an asymmetric
        # psi_fn loses its lower entries without trace. Say so rather than
        # quietly transporting half the field the user wrote.
        if self.vtype == uw.VarType.SYM_TENSOR:
            dropped = [
                (i, j) for i in range(psi_fn.shape[0])
                for j in range(i + 1, psi_fn.shape[1])
                if psi_fn[i, j] != psi_fn[j, i]
            ]
            if dropped:
                import warnings

                warnings.warn(
                    f"IntegrationPointSemiLagrangian: psi_fn is not symmetric at "
                    f"{dropped} but vtype=SYM_TENSOR stores only the upper "
                    "triangle, so the lower entries are discarded (not averaged). "
                    "Symmetrise psi_fn explicitly, or use VarType.TENSOR.",
                    stacklevel=3,
                )


    # ------------------------------------------------------------------
    def _record_current(self):
        """Snapshot slot 0 <- the current solution and velocity."""
        ps = self.psi_snap[0]
        if self._psi_meshVar is not None and (
            self._psi_meshVar.degree == ps.degree
            and self._psi_meshVar.continuous == ps.continuous
        ):
            ps.data[...] = self._psi_meshVar.data[...]
        else:
            self._write_components(ps, self.psi_fn, np.asarray(ps.coords_nd))

    def _write_components(self, var, expr, coords, evaluate=None, **kwargs):
        """Evaluate ``expr`` at ``coords`` and store it component by component.

        One evaluation per independent component rather than one of the whole
        matrix: a symmetric tensor's symbolic form repeats its off-diagonals,
        and only the independent columns exist in storage.
        """
        if evaluate is None:
            evaluate = uw.function.evaluate
        for column, (i, j) in enumerate(self._components):
            vals = evaluate(expr[i, j], coords, **kwargs)
            var.data[:, column] = np.asarray(
                _to_nondim_ndarray(vals)
            ).reshape(-1)

    def _segment_dt(self, j, dt):
        """Length of segment ``j`` (0 = the current step)."""
        if j == 0:
            return dt
        h = self._dt_history[j - 1]
        return dt if h is None else h

    def _fill_slots(self, dt, evalf):
        """Trace back from the integration points and sample the snapshots."""
        X0 = np.asarray(self.psi_star[0].coords_nd)
        trace = self.characteristics
        trace.ensure_levels(self._n_v)
        key = (_basis_key_of(self.psi_star[0]), "true")
        segments = []
        for k in range(self.order):
            # Slot k's feet are slot k-1's traced one more step back. The
            # trace caches by prefix, so this extends the previous chain by
            # one segment; the velocities per segment are described there.
            segments.append(("first", 0, self._segment_dt(0, dt)) if k == 0
                            else ("older", k, self._segment_dt(k, dt)))
            X = trace.departure_points(key, X0, tuple(segments), evalf=evalf)
            self._write_components(
                self.psi_star[k], self.psi_snap[k].sym, X,
                evaluate=uw.function.global_evaluate,
                evalf=evalf, monotone=self.monotone_mode,
            )
            if self._inflow_value is not None:
                # A departure point that left the domain was restored to the
                # boundary by the trace. What it should carry is the stress of
                # the fluid ENTERING there, not a sample of the boundary edge:
                # on a box channel that edge sample fed a growing mode in the
                # inlet cell column (#745). The unclamped end point says which
                # points left.
                X_raw = trace.departure_points(key, X0, tuple(segments), evalf=evalf,
                                               clamp_final=False)
                left = np.any(np.abs(np.asarray(X_raw) - np.asarray(X)) > 0.0, axis=1)
                # every rank decides together whether the (collective) read happens
                any_left = uw.mpi.comm.allreduce(int(left.any()), op=uw.MPI.SUM) if uw.mpi.size > 1 else int(left.any())
                if any_left:
                    self._write_inflow(self.psi_star[k], X, left)
            if k == 0 and self.forcing_star is not None:
                # the strain rate the parcel saw a step ago, at the same
                # departure point as its stress
                self._write_components(
                    self.forcing_star, self.forcing_snap.sym, X,
                    evaluate=uw.function.global_evaluate, evalf=evalf,
                )

    def update_forcing_history(self, forcing_fn=None, evalf=False, verbose=False):
        """Commit the solved strain rate as the forcing history: an L2 fit onto
        the continuous snapshot, read back at the points. Same construction
        as :meth:`commit_flux_to_history`, for the same reason -- the next
        trace-back samples the snapshot between its nodes. A no-op unless
        ``with_forcing_history`` was asked for."""
        if self.forcing_star is None or forcing_fn is None:
            return
        forcing = sympy.Matrix(forcing_fn)
        columns = _storage_components(self.vtype, forcing.shape)
        if self._forcing_projection is None:
            self._forcing_flat = uw.discretisation.MeshVariable(
                f"forcing_nodal_{self.instance_number}", self.mesh, (1, len(columns)),
                vtype=uw.VarType.MATRIX, degree=self.degree, continuous=self.continuous,
                varsymbol=rf"{{E^{{\mathrm{{nodal}}}}_{{{self.instance_number}}}}}")
            self._forcing_projection = uw.systems.solvers.SNES_MultiComponent_Projection(
                self.mesh, u_Field=self._forcing_flat, n_components=len(columns),
                verbose=self.verbose)
        self._forcing_projection.uw_function = sympy.Matrix(
            [[forcing[i, j] for (i, j) in columns]])
        self._forcing_projection.smoothing = 0.0
        self._forcing_projection.solve(verbose=verbose)
        points = np.asarray(self.forcing_star.integration_points).reshape(-1, self.mesh.cdim)
        for column in range(len(columns)):
            self.forcing_snap.data[:, column] = np.asarray(
                self._forcing_flat.data[:, column]).reshape(-1)
            self.forcing_star.data[:, column] = np.asarray(_history_evaluate(
                self._forcing_flat.sym[0, column], points)).reshape(-1)

    def initialise_history(self):
        """Start every snapshot and slot from the current field, so
        ``bdf()`` is zero on the first step. A history already placed by
        :meth:`commit_flux_to_history` is the start, and is kept."""
        if self._history_committed:
            self.characteristics.initialise_levels(self._n_v)
            self._history_initialised = True
            return
        self._record_current()
        for k in range(1, self.order):
            self.psi_snap[k].data[...] = self.psi_snap[0].data[...]
        self.characteristics.initialise_levels(self._n_v)
        X = np.asarray(self.psi_star[0].coords_nd)
        self._write_components(self.psi_star[0], self.psi_snap[0].sym, X)
        for k in range(1, self.order):
            self.psi_star[k].data[...] = self.psi_star[0].data[...]
        self._history_initialised = True

    def update_pre_solve(self, dt, evalf=False, verbose=False,
                         store_result=True, **_ignored):
        """Carry the history to the departure points of this step.

        ``store_result=False`` says the snapshots already hold what is to be
        transported and must not be rebuilt from ``psi_fn`` -- the viscoelastic
        case, where ``psi_fn`` is the constitutive flux and the flux is a
        function of the history. Recording it there applies the constitutive
        update a second time on a field that is already the stress: on the
        analytic Maxwell shear box that overshoots the relaxed stress by 12.8%
        where the nodal and grid flavours sit at 1.5% (#732). The snapshots are
        placed by ``commit_flux_to_history`` instead, and the shift with them.
        """
        self._dt = dt = self._nondim_timestep(dt)
        if not self._history_initialised:
            self.initialise_history()
        _update_bdf_values(self._bdf_coeffs, self.effective_order, self._dt, self._dt_history)
        _update_am_values(self._am_coeffs, self.effective_order, self.theta)
        if store_result:
            for k in range(self.order - 1, 0, -1):
                self.psi_snap[k].data[...] = self.psi_snap[k - 1].data[...]
        trace = self.characteristics
        if self._owns_characteristics:
            trace.begin_step(dt)
        if store_result:
            self._record_current()
        self._fill_slots(dt, evalf)
        if self._owns_characteristics:
            trace.finish_step()

    def update(self, dt, evalf=False, verbose=False, **kwargs):
        self.update_pre_solve(dt, evalf=evalf, verbose=verbose, **kwargs)

    def update_post_solve(self, dt, evalf=False, verbose=False, **_ignored):
        self._dt = dt = self._nondim_timestep(dt)
        for i in range(self.order - 1, 0, -1):
            self._dt_history[i] = self._dt_history[i - 1]
        self._dt_history[0] = dt
        self._note_history_shift(dt)
        if self._n_solves_completed < self.order:
            self._n_solves_completed += 1


class ForwardSemiLagrangian(_DDtBase):
    r"""Semi-Lagrangian history carried forward from a fixed set of launch
    points inside the cells, read by the weak form through a per-cell fit.

    The carried field is known at the launch points, the mesh's integration
    points with their quadrature weights scaled by the cell measure. Each step
    every point is moved forward one step along the velocity, the arrivals in
    each cell are fitted by weighted least squares to a linear polynomial, and
    that discontinuous P1 field is ``psi_star[0]``, what the weak form reads.
    After the solve the new flux is projected onto the continuous P1 space and
    read at the launch points. Nothing persists at the arrivals: one fixed
    point set, one velocity-dependent map, one fit, no particle state and no
    repopulation.

    Why this form. The launch points are inside the cells, so no point sits
    on a no-slip wall with zero velocity (the nodal history's wall-layer
    defect); the arrivals are fitted per cell (measured 17 s a step on the
    confined cylinder against 28 for the integration-point history, which
    samples its store at every foot); and the wall stress it carries is the
    more self-consistent (the drag by stress integral and by reaction agree
    to 1.4% where the integration-point history has them 12% apart).
    It is, like the integration-point history, a consistently transported
    scheme with no dissipation of its own at the cell scale: below Courant one
    on a Maxwell element a cell-scale mode grows from round-off, and the
    read-back projection needs :attr:`flux_smoothing` for the same reason and
    at the same dose as the integration-point store. See
    :doc:`/developer/subsystems/stress-transport`.

    First order only. In parallel the arrivals that left their rank travel
    with their values and weights to every rank, and each rank keeps the ones
    that landed in its own cells, so a point that crosses a seam is fitted by
    the rank that owns its arrival cell. A point that leaves the domain is
    dropped, so a periodic seam is not crossed. The launch set and the cell
    geometry are taken once from the mesh, so the flavour does not follow a
    mesh that moves. An inflow cell (a boundary cell whose boundary face has
    fluid entering) that receives less than it launched has the missing share
    filled with :attr:`inflow_value` when one is set; a cell whose arrivals
    cannot determine a linear fit keeps its previous fit, the one piece of
    state carried between steps.

    TODO(DESIGN): periodic seams (wrap the end point), moving meshes (refresh
    on the topology version).
    """

    applies_inflow_value = True

    def _adjoint_support(self):
        return (
            False,
            "the forward trace is differentiable in the velocity, but the "
            "per-cell least-squares fit of the arrivals is not materialised "
            "as an operator, and which cell an arrival lands in — and so "
            "which fit reads it — is piecewise constant in the velocity",
        )

    def __init__(
        self,
        mesh,
        psi_fn,
        V_fn,
        vtype=VarType.SCALAR,
        varsymbol: Optional[str] = None,
        order: int = 1,
        theta: float = 0.5,
        units=None,
        **_unsupported,
    ):
        super().__init__()
        if order != 1:
            raise NotImplementedError("ForwardSemiLagrangian carries one level; order must be 1")
        if mesh.cdim != mesh.dim:
            raise NotImplementedError("ForwardSemiLagrangian fits in the embedding coordinates; no manifolds")
        if _unsupported:
            warnings.warn(f"ForwardSemiLagrangian ignores {sorted(_unsupported)}: it has one level, "
                          "a linear fit per cell and no smoothing or monotone option", stacklevel=2)
        self.vtype = vtype
        self.mesh = mesh
        self.degree = 1
        self.continuous = False
        self.order = 1
        self.theta = float(theta)
        self.V_fn = V_fn
        self._psi_fn = psi_fn if isinstance(psi_fn, sympy.Matrix) else sympy.Matrix([[psi_fn]])
        expected = _psi_shape_for(vtype, mesh.cdim)
        if expected is not None and tuple(self._psi_fn.shape) != expected:
            raise ValueError(f"ForwardSemiLagrangian: psi_fn has shape {tuple(self._psi_fn.shape)} "
                             f"but vtype={vtype} on a cdim={mesh.cdim} mesh needs {expected}")
        self._init_history_tracking(1)
        if varsymbol is None:
            varsymbol = rf"u_{{ [{self.instance_number}] }}"
        inst = self.instance_number
        psi_units = _history_units(self._psi_fn, units)
        self.psi_star = [
            uw.discretisation.MeshVariable(
                f"psi_star_fwd_{inst}", mesh, vtype=vtype, degree=1, continuous=False,
                varsymbol=rf"{{ {varsymbol}^{{ * }} }}", units=psi_units)
        ]
        self._components = _storage_components(vtype, tuple(self.psi_star[0].sym.shape))
        self.num_components = len(self._components)
        # The launch set: the integration points, cell-major in the rule's order,
        # with the rule's weights scaled by the cell measure (a share of area).
        # The launch values live in an integration-point variable so a snapshot
        # captures them with every other variable; the class reads them as columns.
        self._launch_var = uw.discretisation.IntegrationPointVariable(
            f"launch_fwd_{inst}", mesh, vtype=vtype,
            varsymbol=rf"{{ {varsymbol}^{{ \ell }} }}", units=psi_units)
        launch_var = self._launch_var
        self._launch = np.array(np.asarray(launch_var.coords_nd).reshape(-1, mesh.cdim))
        self._nq = int(launch_var.num_points_per_cell)
        if self._nq < mesh.dim + 1:
            raise ValueError(f"ForwardSemiLagrangian needs at least {mesh.dim + 1} integration points per "
                             f"cell for a linear fit; this mesh's rule has {self._nq} (raise qdegree)")
        w_ref = np.asarray(mesh.integration_rule.getData()[1]).reshape(-1)
        self._cell_measure = self._cell_measures()
        self._launch_cell = np.repeat(np.arange(self._cell_measure.size), self._nq)
        self._launch_weights = np.tile(w_ref, self._cell_measure.size) * self._cell_measure[self._launch_cell] / w_ref.sum()
        self._n_relocated = 0          # arrivals this rank took from other ranks at the last carry
        self._launch_geometry = self._geometry_stamp()
        self._bface_cell, self._bface_centroid, self._bface_normal = self._boundary_faces()
        # The flux read at the launch points, through a continuous P1 projection.
        # `flux_smoothing` is the Laplacian coefficient of that projection, a
        # number or a field (length^2): c * mesh.cell_size()**2 with c between
        # 0.03 and 0.07 is the dose the integration-point store needs below
        # Courant one on a Maxwell element, and this cycle needs the same.
        self.flux_smoothing = 0.0
        self._flux_var = uw.discretisation.MeshVariable(
            f"flux_fwd_{inst}", mesh, (1, self.num_components), vtype=VarType.MATRIX,
            degree=1, continuous=True, varsymbol=rf"{{ F^{{\mathrm{{nodal}}}}_{{ [{inst}] }} }}")
        self._flux_projection = None
        self._n_v = 2
        self._init_coefficient_expressions(1, self.theta)
        self._register_with_default_model()

    @property
    def _launch_values(self):
        """The carried values at the launch points, one column per component."""
        return np.asarray(self._launch_var.data)

    @_launch_values.setter
    def _launch_values(self, values):
        # one write, one PETSc flush (a per-column write is a collective
        # round trip per component)
        self._launch_var.data[:, :] = np.asarray(values).reshape(self._launch.shape[0], self.num_components)

    @property
    def state(self) -> "DDtForwardState":
        return DDtForwardState(
            **self._core_state_kwargs(),
            psi_star_var_names=[ps.clean_name for ps in self.psi_star],
            launch_var_name=self._launch_var.clean_name,
        )

    @state.setter
    def state(self, s: "DDtForwardState") -> None:
        self._validate_state_schema(s, DDtForwardState)
        self._validate_psi_star_names(s.psi_star_var_names)
        if s.launch_var_name != self._launch_var.clean_name:
            raise ValueError("launch variable name changed since snapshot")
        self._restore_core_state(s, am_theta=self.theta)

    # ------------------------------------------------------------------
    def _geometry_stamp(self):
        """The mesh geometry the launch set was built for: the vertex count and
        the coordinate sum (a moved or re-meshed mesh changes one of them; adding
        a variable, which rebuilds the DM, changes neither)."""
        coords = np.asarray(self.mesh.X.coords)
        return (coords.shape, float(coords.sum()))

    def _cell_measures(self):
        """Area (2-D) or volume (3-D) of every cell, in cell order."""
        dm = self.mesh.dm
        c0, c1 = dm.getHeightStratum(0)
        return np.array([dm.computeCellGeometryFVM(c)[0] for c in range(c0, c1)])

    def _boundary_faces(self):
        """For every face on the domain boundary: its owning cell, its centroid
        and its outward normal (centroid of the face away from the centroid of
        the cell: outward on a convex cell). The inflow test reads the velocity
        at these centroids."""
        dm = self.mesh.dm
        d = self.mesh.dim
        c0, c1 = dm.getHeightStratum(0)
        f0, f1 = dm.getHeightStratum(1)
        cells, centroids, normals = [], [], []
        # A face with one local cell is a domain boundary face OR a partition face;
        # the mesh's own boundary label tells them apart.
        label = dm.getLabel("All_Boundaries") if dm.hasLabel("All_Boundaries") else None
        if label is None and uw.mpi.size > 1:
            raise RuntimeError("ForwardSemiLagrangian: the mesh has no All_Boundaries label, so "
                               "partition faces cannot be told from domain faces in parallel")
        for f in range(f0, f1):
            if dm.getSupportSize(f) != 1:
                continue
            if label is not None and label.getValue(f) == -1:
                continue
            c = dm.getSupport(f)[0] - c0
            _, fc, fn = dm.computeCellGeometryFVM(f)
            _, cc, _ = dm.computeCellGeometryFVM(c + c0)
            # the face's own normal (the centroid difference is the cell's median,
            # normal to the face only on a right cell), pointing out of the cell
            n = np.asarray(fn[:d], dtype=float)
            if np.dot(n, np.asarray(fc[:d]) - np.asarray(cc[:d])) < 0.0:
                n = -n
            cells.append(c); centroids.append(np.asarray(fc[:d])); normals.append(n / np.linalg.norm(n))
        return (np.array(cells, dtype=int),
                np.array(centroids).reshape(-1, d), np.array(normals).reshape(-1, d))

    def _inflow_cells(self, trace, evalf):
        """Boundary cells whose boundary face has fluid entering now. The
        velocity read is collective, so a rank with no boundary face still
        takes part, with no points."""
        mask = np.zeros(self._cell_measure.size, dtype=bool)
        v = trace.velocity_at(trace.V_matrix(), self._bface_centroid, use_global=True, evalf=evalf)
        if self._bface_cell.size == 0:
            return mask
        v = np.asarray(v).reshape(-1, self.mesh.dim)
        # a wall with u.n = 0 to round-off (free slip) must not flip in and out
        entering = np.einsum("fi,fi->f", v, self._bface_normal) < -1.0e-10 * (np.abs(v).max() if v.size else 0.0)
        mask[self._bface_cell[entering]] = True
        return mask

    @property
    def psi_fn(self):
        r"""Current symbolic expression :math:`\psi` being tracked."""
        return self._psi_fn

    @psi_fn.setter
    def psi_fn(self, new_fn):
        new_fn = new_fn if isinstance(new_fn, sympy.Matrix) else sympy.Matrix([[new_fn]])
        expected = _psi_shape_for(self.vtype, self.mesh.cdim)
        if expected is not None and tuple(new_fn.shape) != expected:
            raise ValueError(f"ForwardSemiLagrangian: psi_fn has shape {tuple(new_fn.shape)}, needs {expected}")
        self._psi_fn = new_fn

    def _object_viewer(self):
        from IPython.display import Latex, display
        super()._object_viewer()
        display(Latex(r"$\quad\psi = $ " + self.psi_fn._repr_latex_()))
        display(Latex(r"$\quad\mathbf{v} = $ " + sympy.Matrix(self.V_fn)._repr_latex_()))
        display(Latex(r"$\quad$Carried forward from the integration points, fitted per cell"))

    def _evaluate_at_launch(self, expr):
        """Every stored component of ``expr`` at the launch points, as columns,
        through the continuous P1 projection."""
        expr = sympy.Matrix(expr)
        if self._flux_projection is None:
            self._flux_projection = uw.systems.solvers.SNES_MultiComponent_Projection(
                self.mesh, u_Field=self._flux_var, n_components=self.num_components)
        self._flux_projection.uw_function = sympy.Matrix([[expr[i, j] for (i, j) in self._components]])
        self._flux_projection.smoothing = self.flux_smoothing
        self._flux_projection.solve()
        out = np.empty_like(self._launch_values)
        for k in range(self.num_components):
            out[:, k] = _to_nondim_ndarray(_history_evaluate(self._flux_var.sym[0, k], self._launch)).reshape(-1)
        return out

    def carried_tensors(self, level: int = 0):
        """The carried values as one tensor per launch point, non-dimensional,
        with the points: ``(values[n, d, d], coords[n, cdim])``."""
        dim = self.mesh.dim
        values = np.zeros((self._launch.shape[0], dim, dim))
        for k, (i, j) in enumerate(self._components):
            values[:, i, j] = self._launch_values[:, k]
            if self.vtype == VarType.SYM_TENSOR:
                values[:, j, i] = self._launch_values[:, k]
        return values, self._launch

    # ------------------------------------------------------------------
    def _fit_arrivals(self, X, values, cell=None, inflow=None):
        """Weighted least-squares linear fit of the carried values at their
        arrival points, cell by cell, written into ``psi_star[0]``.

        ``cell`` is the owning cell of each arrival when it is known exactly
        (the launch points themselves). Otherwise the arrivals of every rank
        are gathered with their values and weights, each rank keeps the ones
        in its partition and locates them in its cells; a point outside the
        domain (it left through an outflow) is dropped.
        A boundary cell that lost more points than it received has the
        missing share filled with the inflow value at its own dofs, weighted
        by that share: the state of the part of the cell nothing has reached
        is the incoming fluid. A cell whose arrivals cannot determine a linear
        fit keeps its previous one.
        """
        mesh = self.mesh
        d = mesh.dim
        npar = d + 1
        ncell = self._cell_measure.size
        w = self._launch_weights
        if cell is None:
            if uw.mpi.size > 1:
                # Only the points that left this rank's partition travel: each rank
                # offers its leavers to everyone and keeps the offered points that
                # land in its own cells. At Courant one that is the seam layer, not
                # the whole set. A rank with no cells owns nothing and keeps nothing.
                # Ownership is by strict containment (face tolerance zero), not the
                # evaluation locator's slab: a point a hair across a seam face would
                # otherwise be kept by the rank it left and fitted into the wrong
                # cell. The locators are local; the exchange is the only collective
                # and every rank makes it, a rank with no cells contributing and
                # taking nothing. (comm.allgather rather than gather_data: the rows
                # are vectors, and gather_data flattens.)
                X, values = np.asarray(X), np.asarray(values)
                own = np.asarray(mesh._get_closest_local_cells_internal(X, tol=0.0), dtype=int).reshape(-1)
                stay = own >= 0
                comm = uw.mpi.comm
                offered = np.concatenate(comm.allgather(X[~stay]), axis=0)
                offered_values = np.concatenate(comm.allgather(values[~stay]), axis=0)
                offered_w = np.concatenate(comm.allgather(w[~stay]), axis=0)
                taken = np.asarray(mesh._get_closest_local_cells_internal(offered, tol=0.0), dtype=int).reshape(-1)
                take = taken >= 0
                self._n_relocated = int(take.sum())
                X = np.concatenate([X[stay], offered[take]], axis=0)
                values = np.concatenate([values[stay], offered_values[take]], axis=0)
                w = np.concatenate([w[stay], offered_w[take]], axis=0)
                cell = np.concatenate([own[stay], taken[take]])
            else:
                # the same strict rule as the parallel path, so a partition does
                # not change which cell a point on a face is fitted into
                cell = np.asarray(mesh._get_closest_local_cells_internal(X, tol=0.0), dtype=int).reshape(-1)
                inside = cell >= 0
                X, values, w, cell = X[inside], values[inside], w[inside], cell[inside]
        centroid = np.asarray(mesh._centroids)[:, :d]
        h = np.sqrt(self._cell_measure) if d == 2 else np.cbrt(self._cell_measure)
        # centred on the cell and scaled by its size, so the constant is c0 and the
        # moment matrix is well conditioned exactly when the arrivals span the cell
        A = np.concatenate([np.ones((X.shape[0], 1)), (X[:, :d] - centroid[cell]) / h[cell, None]], axis=1)
        M = np.zeros((ncell, npar, npar))
        np.add.at(M, cell, w[:, None, None] * A[:, :, None] * A[:, None, :])
        R = np.zeros((ncell, npar, self.num_components))
        np.add.at(R, cell, w[:, None, None] * A[:, :, None] * values[:, None, :])
        received = np.bincount(cell, weights=w, minlength=ncell)
        dofs = np.asarray(self.psi_star[0].coords_nd).reshape(-1, mesh.cdim)
        ndof = dofs.shape[0] // ncell if ncell else 0
        dofs = dofs.reshape(ncell, ndof, mesh.cdim)
        Adof = np.concatenate([np.ones((ncell, ndof, 1)), (dofs[:, :, :d] - centroid[:, None, :]) / h[:, None, None]], axis=2)
        if self._inflow_value is not None and inflow is not None:
            deficit = np.clip(self._cell_measure - received, 0.0, None) * inflow
            fed = deficit > 0.0
            # evaluate is collective: every rank reads the inflow value at every
            # boundary-cell dof, whether or not any of its cells is short
            bcells = np.flatnonzero(np.isin(np.arange(ncell), self._bface_cell))
            filled = np.column_stack([
                _to_nondim_ndarray(_history_evaluate(self._inflow_record()[i, j],
                                                        dofs[bcells].reshape(-1, mesh.cdim))
                                   ).reshape(-1)
                for (i, j) in self._components]).reshape(bcells.size, ndof, self.num_components)
            short = fed[bcells]
            if short.any():
                sel = bcells[short]
                wi = np.broadcast_to((deficit[sel] / ndof)[:, None], (sel.size, ndof))       # per dof
                M[sel] += np.einsum("cq,cqi,cqj->cij", wi, Adof[sel], Adof[sel])
                R[sel] += np.einsum("cq,cqi,cqk->cik", wi, Adof[sel], filled[short])
        # with the columns scaled, the eigenvalue ratio of the moment matrix is a
        # conditioning number: 1e-6 rejects a cell whose arrivals sit on a line
        ev = np.linalg.eigvalsh(M)
        fit_ok = ev[:, 0] > 1.0e-6 * np.maximum(ev[:, -1], 1.0e-300)
        beta = np.zeros_like(R)
        beta[fit_ok] = np.linalg.solve(M[fit_ok], R[fit_ok])
        fitted = np.einsum("cqi,cik->cqk", Adof, beta).reshape(ncell * ndof, self.num_components)
        rows_ok = np.repeat(fit_ok, ndof)
        for k in range(self.num_components):
            column = np.array(self.psi_star[0].data[:, k])
            column[rows_ok] = fitted[rows_ok, k]
            self.psi_star[0].data[:, k] = column

    def initialise_history(self):
        """Start from the current field: its values at the launch points, and
        their fit, so ``bdf()`` is zero on the first step. A history already
        placed by :meth:`commit_flux_to_history` is the start, and is kept."""
        self.characteristics.initialise_levels(self._n_v)
        if self._history_committed:
            self._history_initialised = True
            return
        self._launch_values = self._evaluate_at_launch(self._psi_fn)
        self._fit_arrivals(self._launch, self._launch_values, cell=self._launch_cell)
        self._history_initialised = True

    def update_pre_solve(self, dt, evalf=False, verbose=False, store_result=True, **_ignored):
        """Carry the launch values forward one step and fit the arrivals.

        ``store_result=False`` says the launch values were placed by
        :meth:`commit_flux_to_history` (the viscoelastic case); otherwise the
        tracked field is read at the launch points first.
        """
        self._dt = dt = self._nondim_timestep(dt)
        if self._geometry_stamp() != self._launch_geometry:
            raise NotImplementedError(
                "ForwardSemiLagrangian: the launch set, cell measures and boundary faces were "
                "built for the mesh as it was, and the mesh has moved or been re-meshed since; "
                "this flavour does not follow a changing mesh")
        if not self._history_initialised:
            self.initialise_history()
        _update_bdf_values(self._bdf_coeffs, self.effective_order, self._dt, self._dt_history)
        _update_am_values(self._am_coeffs, self.effective_order, self.theta)
        trace = self.characteristics
        if self._owns_characteristics:
            trace.begin_step(dt)
        if store_result:
            self._launch_values = self._evaluate_at_launch(self._psi_fn)
        # forward along the same characteristic the backward flavours trace, with
        # the step reversed: start velocity v^n, mid-time velocity at n+1/2. The
        # end point is not restored to the domain: a point that leaves has left.
        key = (_basis_key_of(self.psi_star[0]), "launch")
        X = trace.departure_points(key, self._launch, (("first", 0, -float(dt)),),
                                   evalf=evalf, clamp_final=False)
        self._fit_arrivals(np.asarray(X), self._launch_values, inflow=self._inflow_cells(trace, evalf))
        if self._owns_characteristics:
            trace.finish_step()

    def update(self, dt, evalf=False, verbose=False, **kwargs):
        self.update_pre_solve(dt, evalf=evalf, verbose=verbose, **kwargs)

    def update_post_solve(self, dt, evalf=False, verbose=False, **_ignored):
        self._dt = dt = self._nondim_timestep(dt)
        self._dt_history[0] = dt
        if self._n_solves_completed < self.order:
            self._n_solves_completed += 1

    def commit_flux_to_history(self, flux, verbose=False):
        """Read the new flux at the launch points, and leave its fit in the
        slot until the next carry, as the other flavours do."""
        self._launch_values = self._evaluate_at_launch(flux)
        self._fit_arrivals(self._launch, self._launch_values, cell=self._launch_cell)
        self._history_committed = True
