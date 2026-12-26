r"""
PDE solvers for Underworld3.

This module provides finite element solvers for common PDEs in geodynamics
and computational mechanics. All solvers use PETSc's SNES (Scalable Nonlinear
Equation Solvers) framework.

Scalar Equations
----------------
SNES_Poisson
    Poisson/diffusion equation: :math:`\nabla \cdot (k \nabla T) = f`
SNES_Darcy
    Darcy flow: pressure-driven flow through porous media
SNES_TransientDarcy
    Transient groundwater flow with constant storage
SNES_Richards
    Richards equation for variably-saturated porous media flow

Vector Equations
----------------
SNES_Stokes
    Stokes flow: :math:`\nabla \cdot \boldsymbol{\tau} - \nabla p = f`
SNES_VE_Stokes
    Viscoelastic Stokes with stress history
SNES_Stokes_SaddlePt
    Stokes with saddle-point preconditioner

Transport Equations
-------------------
SNES_AdvectionDiffusion
    Scalar advection-diffusion with Lagrangian tracking

Notes
-----
Solvers support unit-aware calculations when reference quantities are
set on the model. Physical units are preserved through the solve process
and timestep estimates are returned with appropriate time units.

See Also
--------
underworld3.systems.ddt : Time derivative schemes for transient problems.
underworld3.constitutive_models : Material constitutive laws.

Examples
--------
Set up a Stokes solver:

>>> stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
>>> stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
>>> stokes.viscosity = 1e21
>>> stokes.solve()
"""

import numbers
import sympy
from sympy import sympify
import numpy as np

from typing import Optional, Callable, Union

import underworld3 as uw
from underworld3.systems import SNES_Scalar, SNES_Vector, SNES_Stokes_SaddlePt
from underworld3.cython.generic_solvers import SNES_MultiComponent, _warn_from_caller
from underworld3 import VarType
import underworld3.timing as timing
from underworld3.utilities import memprobe
from underworld3.utilities._petsc_tools import _fieldsplit_sub_ksps
from underworld3.utilities._api_tools import (
    uw_object,
    SymbolicProperty,
    Parameter,
    Template,
    ExpressionProperty,
)

from underworld3.function import expression as public_expression


def expression(*args, **kwargs):
    """UWexpression factory with per-instance unique symbol names.

    Solver residual templates re-create expressions carrying the same LaTeX
    symbol every time they are rebuilt; unique name generation keeps each
    instance distinct so symbols from different solvers/meshes cannot collide
    (see docs/developer/design/SYMBOL_DISAMBIGUATION_2025-12.md).
    """
    return public_expression(*args, _unique_name_generation=True, **kwargs)


def _nondimensional_row(value, cdim):
    """A ``(1, cdim)`` sympy row from a sequence whose entries may be
    dimensional ``UWQuantity`` values (converted to the solver's non-dimensional
    scale) or plain numbers / expressions."""
    # TODO(DESIGN): SNES_Stokes.bodyforce repeats this conversion inline; share it.
    row = []
    for item in value:
        if isinstance(item, uw.function.quantities.UWQuantity):
            nd = uw.non_dimensionalise(item)
            nd = nd.magnitude if hasattr(nd, "magnitude") else nd
            if hasattr(nd, "shape") and tuple(nd.shape) == (1, 1):
                nd = nd[0, 0]
            row.append(nd)
        else:
            row.append(item)
    return sympy.Matrix(row).reshape(1, cdim)


def _history_record(constitutive_model):
    """What a stress history stores: the model's memory part of the flux when
    it separates one out (a solvent viscosity is rebuilt each step), else the
    whole flux, in the model's encoding of it (:meth:`encode_history`)."""
    flux = getattr(constitutive_model, "history_flux", None)
    if flux is None:
        flux = constitutive_model.flux
    encode = getattr(constitutive_model, "encode_history", None)
    return flux if encode is None else encode(flux)


def _models_on_a_smooth_yield_law(constitutive_model):
    """The elastic, yielding models in ``constitutive_model`` (itself, or each
    constituent of a multi-material model) whose yield law is the smooth one
    (``yield_mode = "softmin"``, δ > 0)."""
    from underworld3.function.expressions import _unwrap_for_compilation

    def finite(m, name):
        # is_viscoplastic reads .sym, which for a yield stress given as an
        # expression is the expression, never oo: look through it. (A shear
        # modulus of oo given that way cannot be solved at all: is_elastic builds
        # the elastic terms with it.)
        sym = _unwrap_for_compilation(getattr(m.Parameters, name).sym,
                                      keep_constants=False, return_self=False)
        return sym is not sympy.oo

    models = getattr(constitutive_model, "_constitutive_models", None) or [constitutive_model]
    return [m for m in models
            if getattr(m, "yield_mode", None) == "softmin"
            and float(getattr(m, "yield_softness", 0.0)) > 0.0
            and getattr(m, "is_elastic", False) and getattr(m, "is_viscoplastic", False)
            and finite(m, "yield_stress")]


def _notice_smooth_yield_loses_stress_each_step(solver):
    """Tell the run that its smooth yield law is paid for again at every step
    (#1432): once for the model on the solver, and again when another model is
    put on it.

    The smooth yield law differs from the exact one short of yield. With the
    default sqrt smoother and ``"onset"`` anchor it sits below it: at a stress
    ratio :math:`f = \\tau/\\tau_y` it gives up about
    :math:`\\delta^2 f / (4(1 - f))` of the stress, for :math:`\\delta \\ll 1 - f`. A viscous model pays that
    once, as a change of law. An elastic model pays it again at every step,
    because its stress history keeps the stress the law produced, so the
    difference grows with the number of steps rather than with time. The law is
    the user's choice and is not changed here. Decided from the model's settings,
    which are the same on every rank; said on rank 0. Called once the step's
    elastic timestep is set, since a model without one is not elastic."""
    cm = solver.constitutive_model
    if getattr(solver, "_smooth_yield_notice_for", None) is cm:
        return
    flagged = _models_on_a_smooth_yield_law(cm)
    if not flagged:
        return
    solver._smooth_yield_notice_for = cm
    if uw.mpi.rank != 0:
        return
    m = flagged[0]
    delta = float(m.yield_softness)
    smoother = getattr(m, "yield_smoother", "sqrt")
    anchor = getattr(m, "yield_anchor", "onset")
    law = (f"yield_mode='softmin', yield_softness={delta:g}, "
           f"yield_smoother={smoother!r}, yield_anchor={anchor!r}")
    if smoother == "sqrt" and anchor == "onset":
        size = (f"Below yield it gives up about delta^2 f / (4 (1 - f)) of the "
                f"stress (for delta well below 1 - f), f being the stress over the "
                f"yield stress, and an elastic "
                f"model gives that up again at every step: a stress held near 0.8 "
                f"of yield loses 11 % over 16 steps at delta = 0.1, and 0.16 % at "
                f"delta = 0.01.")
    else:
        size = ("This law differs from the exact one below yield, and an elastic "
                "model carries that difference into its stress history again at "
                "every step, so it grows with the number of steps.")
    _warn_from_caller(
        f"an elastic model here yields on the smooth yield law ({law}). {size} "
        f"yield_mode='min' is exact; where the whole domain can yield at once, "
        f"solve the first two steps after each change of a held traction with "
        f"zero_init_guess=True (the second would otherwise start from the first "
        f"step's velocity). "
        f"See #1432 and the plasticity-solvers guide.")


def _history_psi_fn(constitutive_model):
    """:func:`_history_record`, transposed to the history's row layout."""
    return _history_record(constitutive_model).T


def _as_scalar(value):
    """Collapse a zero-dimensional array to a plain scalar, leave the rest.

    Unit-bearing values (UWQuantity / UnitAwareArray / pint) are returned
    untouched: ``.item()`` would discard their units.
    """
    if isinstance(value, np.ndarray) and value.ndim == 0 and not hasattr(
            value, "units"):
        return value.item()
    return value


def _apply_unit_aware_scaling(dt_nondimensional, field, mesh):
    """
    Convert a nondimensional timestep estimate to physical time units.

    Multiplies by the model's fundamental time scale when one is configured;
    otherwise the nondimensional value is returned unchanged.

    Parameters
    ----------
    dt_nondimensional : float or np.ndarray
        The nondimensional timestep estimate.
    field, mesh : unused
        Retained for call-site stability: the estimate_dt implementation in
        ``cython/petsc_generic_snes_solvers.pyx`` calls this helper with
        ``(dt_nd, self.u, self.mesh)``. (An earlier version inspected the
        field's units before scaling, but both branches multiplied by the
        same ``fundamental_scales['time']``, so the inspection changed
        nothing and was removed.)

    Returns
    -------
    float or UWQuantity
        Timestep with physical time units if a time scale is configured,
        otherwise the nondimensional input — always a SCALAR, never a
        zero-dimensional array. The callers reach here through
        ``np.squeeze(dt)``, which collapses a numpy scalar to a numpy scalar
        but promotes a plain Python float to a 0-d ``ndarray``. A 0-d array
        is neither of the documented return types, and it poisons the
        arithmetic downstream: ``solve(timestep=...)`` compares the estimate
        against ``self.delta_t`` (a UWexpression), and ndarray-vs-sympy
        comparison raises ``TypeError: Could not convert object to sequence``
        instead of deferring to sympy. Collapsing it here keeps the contract
        independent of whichever numeric type a caller happened to pass in.
    """
    dt_nondimensional = _as_scalar(dt_nondimensional)

    try:
        from ..function.quantities import UWQuantity

        orchestration_model = uw.get_default_model()
        if (
            orchestration_model
            and hasattr(orchestration_model, "fundamental_scales")
            and orchestration_model.fundamental_scales
        ):
            time_scale = orchestration_model.fundamental_scales.get("time")
            if time_scale is not None:
                dt_physical = dt_nondimensional * time_scale
                if not isinstance(dt_physical, UWQuantity):
                    dt_physical = UWQuantity._from_pint(dt_physical)
                return dt_physical
    except Exception:
        # Sanctioned swallow: units machinery unavailable or misconfigured
        # (no default model, Pint conversion failure) — a timestep estimate
        # must always come back, so fall back to the nondimensional value.
        pass

    return dt_nondimensional


def _timestep_is_a_constant(dt):
    """Whether a timestep enters the compiled kernels as a runtime constant.

    A number does: every solve packs the constants again
    (``_update_constants``), so a new one reaches the kernels with no rewire and
    no recompile. Anything symbolic, an expression included, changes the kernels
    themselves and needs the rewire, and so does a number replacing one (#1026).
    """
    if isinstance(dt, (int, float, np.number)):
        return True
    return isinstance(dt, sympy.Basic) and bool(dt.is_number)


def _nondimensionalise_timestep(value):
    """Convert a dimensional (time-valued) timestep to its nondimensional value.

    Parameters
    ----------
    value : float, sympy expression, Pint Quantity, or UWQuantity
        Timestep. A Pint/UWQuantity with time dimensionality is divided by
        the model's fundamental time scale; any other input is returned
        unchanged (assumed already nondimensional).

    Returns
    -------
    float, UWexpression, or the original object
        A float for a number-like array, a dimensionless quantity, or a time
        quantity reduced by the model's time scale; a ``UWexpression`` as it
        is; anything else unchanged (assumed already nondimensional).

    Raises
    ------
    ValueError
        For a quantity or expression that is not a time (a length is not a
        timestep), and for a time quantity or time-valued expression when the
        model has no reference scales to reduce it by (#1031).

    A ``UWexpression`` is returned as it is, so that a later ``E.sym = ...``
    reaches the solver; a single-element array is a number, and comes back as
    a float, so that it does not rewire the kernels on every step (#1031).
    """
    from underworld3.function.expressions import UWexpression
    from ..scaling import units as ureg

    def _time_scale(what):
        orchestration_model = uw.get_default_model()
        scale = (getattr(orchestration_model, "fundamental_scales", None) or {}).get("time")
        if scale is None:
            raise ValueError(
                f"timestep {what} has units, and this model has no reference scales "
                f"to reduce it by: set them (model.set_reference_quantities), or pass "
                f"a nondimensional number.")
        return scale

    if isinstance(value, np.ndarray) and value.size == 1:
        return float(value.reshape(()))
    if isinstance(value, UWexpression):
        dims = value.dimensionality
        if dims:
            if dims != ureg.second.dimensionality:
                raise ValueError(
                    f"timestep {value} has dimension {dims}, not a time.")
            _time_scale(value)
        return value
    if not hasattr(value, "dimensionality"):
        return value
    if not value.dimensionality:
        # a ratio such as (600 kyr) / (20 Myr) is dimensionless but not reduced:
        # its magnitude is 30 in kyr/Myr, 0.03 once reduced
        pint_value = getattr(value, "_pint_qty", value)
        if hasattr(pint_value, "to"):
            return float(pint_value.to("dimensionless").magnitude)
        return float(getattr(value, "magnitude", getattr(value, "value", value)))
    if value.dimensionality != ureg.second.dimensionality:
        raise ValueError(
            f"timestep {value} has dimension {value.dimensionality}, not a time.")
    time_scale = _time_scale(value)
    try:

        # Physical time / time scale = nondimensional time.
        # Must use to_reduced_units() to convert both quantities to the same
        # base units before extracting the magnitude. Otherwise Pint keeps
        # different unit bases (megayear/second) and .magnitude returns the
        # unconverted number!
        result = value / time_scale
        if hasattr(result, "_pint_qty"):
            # UWQuantity - reduce via the internal Pint quantity
            pint_result = result._pint_qty.to_reduced_units()
        elif hasattr(result, "to_reduced_units"):
            # Raw Pint Quantity
            pint_result = result.to_reduced_units()
        else:
            pint_result = result

        if hasattr(pint_result, "magnitude"):
            return float(pint_result.magnitude)
        return float(pint_result)
    except Exception:
        # Sanctioned swallow: units machinery unavailable or misconfigured —
        # fall back to using the value as-is (legacy behaviour of the
        # delta_t setters this was extracted from).
        return value


def _global_max_diffusivity(constitutive_K, mesh):
    r"""Global (all-rank) maximum of the diffusivity over the mesh.

    Shared by the transient solvers' ``estimate_dt``: the diffusive CFL
    limit needs one representative :math:`\kappa_{\max}` for
    :math:`\delta t = h^2 / \kappa_{\max}`.

    Parameters
    ----------
    constitutive_K : sympy expression, UWexpression, or number
        The constitutive model's ``.K`` (diffusivity, or kinematic
        viscosity for Navier-Stokes).
    mesh : Mesh
        Supplies the sampling points (cell centroids) and the coordinate
        basis.

    Returns
    -------
    float
        Nondimensional global maximum (MPI allreduce MAX across ranks).
    """
    from mpi4py import MPI

    K = constitutive_K
    if isinstance(K, sympy.Expr) or hasattr(K, "sym"):
        K_sym = K.sym if hasattr(K, "sym") else K
        if uw.function.fn_is_constant_expr(K_sym):
            diffusivity = uw.function.evaluate(
                K_sym, np.zeros((1, mesh.dim)))
        else:
            # Spatially varying: sample at cell centroids. The maximum is
            # taken once, in the reduction below — a rank owning no cells
            # samples nothing, and `.max()` of that empty array would raise
            # here while the peers waited in the allreduce (issue #405).
            diffusivity = uw.function.evaluate(
                sympy.sympify(K_sym), mesh._centroids, mesh.N)
    else:
        diffusivity = K

    # If unit-aware (UnitAwareArray), nondimensionalise so the value is
    # consistent with mesh._cell_radii. Note: .magnitude alone would keep the
    # physical-units number, which would be wrong here.
    if hasattr(diffusivity, "units") and diffusivity.units is not None:
        diffusivity = uw.non_dimensionalise(diffusivity)
    elif hasattr(diffusivity, "magnitude"):
        # Plain UWQuantity without units context - use magnitude
        diffusivity = diffusivity.magnitude

    # A rank with no local samples contributes the identity element of the
    # MAX and still receives the correct global value.
    local_values = np.asarray(diffusivity)
    local_max = float(local_values.max()) if local_values.size else float("-inf")
    return uw.mpi.comm.allreduce(local_max, op=MPI.MAX)


def _centroid_velocities_nd(V_fn, mesh, basis=None, ensure_2d=True):
    """Nondimensional velocities sampled at element centroids.

    Shared by the ``estimate_dt`` implementations: the advective CFL limit
    needs per-element centroid velocities in the same (nondimensional)
    scale as ``mesh._cell_radii``.

    Parameters
    ----------
    V_fn : sympy Matrix expression
        Velocity function to sample.
    mesh : Mesh
        Supplies the centroid sample points.
    basis : optional
        Coordinate basis forwarded to ``uw.function.evaluate`` (the
        Navier-Stokes caller passes ``mesh.N``; the others use the default).
    ensure_2d : bool, default True
        Squeeze evaluate's singleton axes ((N, 1, dim) -> (N, dim)) and
        re-expand a single-element result to 2-D. The Navier-Stokes caller
        historically skips this and reduces the raw array.

    Returns
    -------
    numpy.ndarray
        Velocity samples, shape ``(N, dim)`` when ``ensure_2d``.
    """
    if basis is not None:
        vel = uw.function.evaluate(V_fn, mesh._centroids, basis)
    else:
        vel = uw.function.evaluate(V_fn, mesh._centroids)

    # If unit-aware (UnitAwareArray), nondimensionalise so the values are
    # consistent with mesh._cell_radii. Note: .magnitude alone would keep the
    # physical-units numbers, which would be wrong here.
    if hasattr(vel, "units") and vel.units is not None:
        vel = uw.non_dimensionalise(vel)
    elif hasattr(vel, "magnitude"):
        # Plain UWQuantity without units context - use magnitude
        vel = vel.magnitude

    vel = np.asarray(vel)
    if ensure_2d:
        # Squeeze singleton axes from evaluate ((N,1,dim) -> (N,dim)) and
        # handle the single-element edge case (ensure 2D).
        vel = np.squeeze(vel)
        if vel.ndim == 1:
            vel = vel.reshape(1, -1)
    return vel


def _advective_diffusive_dt(constitutive_K, V_fn, mesh, direction_aware=False,
                            percentile=0.0):
    r"""Per-element resolution timestep, reduced to one global value.

    The minimum over cells of the advective crossing time :math:`h/|v|` and
    the diffusive time :math:`h^2/\kappa`, nondimensional. Shared by the
    semi-Lagrangian and the Eulerian advection-diffusion solvers: for both
    it is a *resolution* estimate, not a stability limit. The semi-Lagrangian
    scheme is unconditionally stable and the implicit Eulerian scheme is
    stable at any cell Courant number; what bounds either one is accuracy
    on the feature being transported, which the mesh cannot know.

    Parameters
    ----------
    constitutive_K : sympy expression or number
        Diffusivity (the constitutive model's unified ``K``).
    V_fn : sympy Matrix
        Advecting velocity, evaluated at cell centroids.
    mesh : Mesh
    direction_aware : bool, default False
        Use the per-cell extent along the local velocity instead of the
        isotropic radius (triangles only; falls back otherwise).
    percentile : float, default 0.0
        ``0`` takes the strict global minimum; ``> 0`` takes that global
        percentile of the per-element timesteps, so a few sliver cells
        cannot collapse the estimate.

    Returns
    -------
    (dt, dt_adv, dt_diff) : floats
        The estimate and its two components; ``inf`` where a component does
        not apply (zero velocity, zero diffusivity).
    """
    from mpi4py import MPI

    comm = uw.mpi.comm

    diffusivity_glob = _global_max_diffusivity(constitutive_K, mesh)
    vel = _centroid_velocities_nd(V_fn, mesh)
    vel_magnitudes = np.linalg.norm(vel, axis=1)
    element_radii = mesh._cell_radii

    def _reduce_dt(per_elem):
        fin = per_elem[np.isfinite(per_elem)] if len(per_elem) else per_elem
        if percentile and percentile > 0:
            gathered = comm.allgather(np.ascontiguousarray(fin, dtype=float))
            allv = (np.concatenate([a for a in gathered if a.size])
                    if any(a.size for a in gathered) else np.empty(0))
            return float(np.percentile(allv, percentile)) if allv.size else np.inf
        loc = float(np.min(fin)) if len(fin) else np.inf
        return comm.allreduce(loc, op=MPI.MIN)

    if diffusivity_glob > 0:
        dt_diff_per_element = (element_radii ** 2) / diffusivity_glob
    else:
        dt_diff_per_element = np.array([np.inf])

    if direction_aware:
        from underworld3.meshing.smoothing import _tri_cells
        tris = _tri_cells(mesh.dm)
        if tris is None:
            h_per_element = element_radii
        else:
            # model units: mesh.X.coords is dimensional in a model with
            # reference scales, and read as model units it made the crossing
            # time the length scale times too long (#891)
            coords = np.asarray(mesh._coords)
            centroids = coords[tris].mean(axis=1)
            vhat = np.where(
                vel_magnitudes[:, None] > 0,
                vel / np.maximum(vel_magnitudes[:, None], 1.0e-30),
                0.0)
            D = coords[tris] - centroids[:, None, :]
            # Signed projections of the cell vertices along v-hat: the
            # extent material actually traverses through the cell.
            s = np.einsum('cvd,cd->cv', D, vhat)
            h_per_element = np.maximum(s.max(axis=1) - s.min(axis=1), 0.0)
    else:
        h_per_element = element_radii

    with np.errstate(divide='ignore', invalid='ignore'):
        dt_adv_per_element = np.where(
            vel_magnitudes > 0, h_per_element / vel_magnitudes, np.inf)

    dt_diff = _reduce_dt(dt_diff_per_element)
    dt_adv = _reduce_dt(dt_adv_per_element)
    return min(dt_diff, dt_adv), dt_adv, dt_diff


def _dimensionalise_dt(dt_estimate):
    """Return a timestep estimate with physical time units when a model with
    reference scales is active, otherwise as a plain nondimensional scalar.

    ``_as_scalar`` is applied BEFORE dimensionalising, not only in the
    no-units fallback. ``np.squeeze`` promotes a Python float to a 0-d array,
    and ``uw.dimensionalise`` maps an array to a ``UnitAwareArray`` — which
    follows the transparent-container principle and drops its units under
    arithmetic. A timestep is a scalar quantity, not a field, so the estimate
    must come back as a ``UWQuantity``: the pattern's own idiom
    ``dt = fraction * solver.estimate_dt()`` silently loses the units
    otherwise, and the loss only surfaces later, wherever the bare number
    meets the dimensional clock.
    """
    scalar = _as_scalar(np.squeeze(dt_estimate))
    try:
        return uw.dimensionalise(scalar, {'[time]': 1})
    except Exception:
        # Sanctioned fallback: no active scaling model.
        return scalar


def _invalidate_solution_cache(u):
    """Drop the cached data view of a just-solved variable.

    PETSc may replace the underlying vector buffers during a solve, so the
    lazily-built ``.data`` / ``.array`` view on the unknown must be rebuilt
    on next access. Handles both EnhancedMeshVariable (the base variable
    sits behind ``_base_var``) and a bare ``_MeshVariable``.

    Parameters
    ----------
    u : MeshVariable
        The solver unknown whose cached view is invalidated.
    """
    target_var = getattr(u, "_base_var", u)
    if hasattr(target_var, "_canonical_data"):
        target_var._canonical_data = None


from .ddt import SemiLagrangian as SemiLagrangian_DDt
from .ddt import Lagrangian as Lagrangian_DDt
from .ddt import Lagrangian_Swarm as Lagrangian_Swarm_DDt
from .ddt import Eulerian as Eulerian_DDt
from .ddt import Symbolic as Symbolic_DDt


class _ConstitutiveModelStateMixin:
    """Single definition of the constitutive-model readiness flag.

    The solver base classes live in ``cython/petsc_generic_snes_solvers.pyx``,
    so the shared property is provided here as a mixin (previously defined
    verbatim on both SNES_Poisson and SNES_Stokes).
    """

    @property
    def constitutive_model_is_setup(self):
        """Whether the constitutive model is configured for this solver.

        Returns False when no constitutive model has been assigned yet.
        """
        constitutive_model = getattr(self, "_constitutive_model", None)
        return (constitutive_model is not None
                and constitutive_model._solver_is_setup)

    # Legacy abbreviated alias, kept for existing user code.
    CM_is_setup = constitutive_model_is_setup


class _StressHistoryMixin:
    """The viscoelastic stress history, shared by every solver whose
    constitutive model carries one (Stokes, the thin sheet).

    A model with ``requires_stress_history`` gets a history manager
    (``Unknowns.DFDt``) from :meth:`_create_stress_history_ddt`; a solve then
    runs :meth:`_stress_history_prepare` before the build,
    :meth:`_stress_history_advance` once per step before the momentum solve,
    and :meth:`_stress_history_post_solve` after it. The DEVSS hook is a no-op
    here; the Stokes solver, which carries the split, overrides it.
    """

    #: The stress history on a mesh without a split-node fault (see
    #: :attr:`stress_transport`); the thin sheet's is the grid.
    _default_stress_transport = "semi_lagrangian"

    #: On a faulted mesh, whose stress history is not transported, a run is told
    #: (once) when the material has moved this many cell diameters since the
    #: history was made: the store places a stress no better than about a cell,
    #: so this is where its not moving begins to matter.
    _UNMOVED_STORE_NOTICE_CELLS = 0.5

    def _devss_refresh(self, verbose=False):
        """No DEVSS split on this solver."""
        return

    @property
    def stress_transport(self) -> str:
        """How a viscoelastic stress history is carried: ``"semi_lagrangian"``
        (default), ``"integration_point"``, ``"forward"``, ``"lagrangian"`` or
        ``"eulerian"``.

        On a mesh with a split-node fault the default is ``"none"`` instead, held
        in the discontinuous store: the history at the stress's own degree,
        never transported. With a P2 velocity on simplex cells, the stress of a
        law that is linear with coefficients constant in each cell (and no
        objective-rate term) is discontinuous P1, so the store holds the
        solve's stress to the projection's tolerance and saving it loses
        nothing; elsewhere its projection is cell by cell. Keeping a history in
        its own discontinuous space is the standard practice of
        integration-point history.
        A continuous store cannot hold a stress that jumps between cells, least
        of all where the stress is singular, at a fault tip: each save drops
        that part, the next step makes it again by slipping, and the fault
        creeps at a fixed slip per step whatever the step (#1314). So
        ``"eulerian"`` is refused on a faulted mesh, and so are the tracing
        flavours (``"semi_lagrangian"``, ``"integration_point"``,
        ``"forward"``): a trace next to the slit can read the other side of it
        (#871). ``"lagrangian"`` stays available, for a deformation large
        enough that the stress must move with the material; a faulted run is
        told once the material has moved half a cell diameter from the
        stress it left in the store.

        ``"forward"`` carries the stress from a fixed set of launch points inside
        the cells (the integration points), one forward trajectory a step, and
        fits the arrivals per cell; the constitutive flux is read at the launch
        points through a continuous P1 projection. It holds the Maxwell
        start-up below Courant one where the integration-point history rings
        (see :class:`~underworld3.systems.ddt.ForwardSemiLagrangian`).

        The semi-Lagrangian history traces the stress back along characteristics
        and stores it on a nodal field, which the assembler then interpolates to
        the integration points: two interpolations a step. ``"integration_point"``
        traces back to the integration points themselves and holds the history
        there, so it carries one evaluation error and needs no projection. The
        Eulerian one transports the stress on the grid with the same
        streamline-upwind stabilisation the Eulerian solvers use, and gives the
        same answer on any partition. ``"lagrangian"`` carries the stress on a
        swarm of material points the solver creates and advects, reading the
        constitutive flux at the particles each step and never projecting it
        back to the mesh: no numerical diffusion of the history, at the cost of
        the swarm (see :class:`~underworld3.systems.ddt.Lagrangian`). ``"none"``
        keeps the stress history on the grid and never transports it: the
        choice when the displacement per step is far below a cell (a tidal or
        seismic cycle), where every transport is a numerical cost with no
        physics in it. Without a fault its store is continuous, as the
        Eulerian one's is. The default is ``"semi_lagrangian"``. Set
        it before the constitutive model is assigned: assigning the model
        creates the history, and the choice cannot change after that.
        """
        if hasattr(self, "_stress_transport"):
            return self._stress_transport
        # the effective default: on a mesh with a split-node fault the history
        # is the discontinuous store (see _resolve_stress_transport_for_faults; this
        # read is rank-local, the decision when the history is made is not)
        if getattr(self.mesh, "_fault_point_pairs", None):
            return "none"
        return self._default_stress_transport

    @stress_transport.setter
    def stress_transport(self, value):
        value = str(value)
        if value not in ("semi_lagrangian", "integration_point", "forward",
                         "lagrangian", "eulerian", "none"):
            raise ValueError(
                "stress_transport must be 'semi_lagrangian', 'integration_point', "
                f"'forward', 'lagrangian', 'eulerian' or 'none', not {value!r}.")
        if self.Unknowns.DFDt is not None:
            raise RuntimeError(
                "the stress history already exists: set stress_transport before the "
                "constitutive model that asks for one.")
        self._stress_transport = value


    def _stress_history_prepare(self, timestep, _force_setup=False):
        """Set the elastic timestep and the flags a rebuild depends on.

        Runs BEFORE the solver is built. The effective order of the stress
        history ramps over the opening steps, and when it changes the compiled
        functions must be rewired; setting that flag after the build has already
        decided whether to set up leaves the managed multigrid block asking a
        preconditioner for sub-solvers it has not created (#727).
        """
        # dt_elastic must always equal the solve timestep. The constitutive
        # model's VE formulas (eta_eff, stress history terms) all reference
        # Parameters.dt_elastic. If it differs from the actual timestep,
        # the stress computation is inconsistent with the time integration.
        self.constitutive_model.Parameters.dt_elastic = timestep
        # The integrator coefficients must be current BEFORE the history is
        # first carried: a trace-back history initialises its first level from
        # the constitutive flux of the velocity it finds, and with the
        # exponential integrator that flux read the viscous-limit coefficients
        # (alpha = phi = 0) until the update that used to follow the carry
        # (#740). The BDF coefficients are refreshed again after the carry, as
        # before, since they read the step history the carry updates.
        self.constitutive_model._update_history_coefficients()

        if _force_setup:
            self._needs_function_rewire = True

        # Re-setup when effective_order changes (DDt history ramp-up)
        _current_eff_order = self.constitutive_model.effective_order
        if _current_eff_order != self._prev_effective_order:
            self._needs_function_rewire = True
            self.constitutive_model._solver_is_setup = False
        self._prev_effective_order = _current_eff_order

        if not self.constitutive_model._solver_is_setup:
            self._needs_function_rewire = True
            self.DFDt.psi_fn = _history_psi_fn(self.constitutive_model)
            # D starts from the velocity as it is now, so the DEVSS pair
            # cancels on the first step as it does on every later one.
            self._devss_refresh()
        _notice_smooth_yield_loses_stress_each_step(self)

    def _stress_history_advance(self, timestep, verbose=False, evalf=False):
        """Carry the stress history to where the momentum solve will read it.

        Runs AFTER the solver is built, and once per step: a solver that takes
        several passes over the momentum equation (the Navier-Stokes one, with
        its Picard corrections) must not advance the history once per pass.
        """
        if uw.mpi.rank == 0 and verbose:
            print("Stokes solver - carry the stress history", flush=True)

        self.DFDt.update_pre_solve(timestep, verbose=verbose, evalf=evalf,
                                   store_result=False)
        # Uniform pre-solve coefficient hook: each model refreshes its own BDF
        # or exponential (α, φ) coefficients. No isinstance checks at the
        # solver layer.
        self.constitutive_model._update_history_coefficients()

    def _stress_history_post_solve(self, timestep, verbose=False, evalf=False):
        """Commit the stress the solve produced and shift the history levels."""
        # The history manager places the new stress in level 0 and shifts the
        # levels. A particle-carried history does that itself in its post-solve,
        # by evaluating the new stress at its own particles.
        if not self.DFDt.commits_flux_in_post_solve:
            self.DFDt.commit_flux_to_history(_history_record(self.constitutive_model), verbose=verbose)

        self.DFDt.update_post_solve(timestep, verbose=verbose, evalf=evalf)
        self._devss_refresh(verbose=verbose)
        if getattr(self, "_notices_the_unmoved_store", False):
            self._notice_material_moved_off_the_store()

        # Uniform post-solve hook for any extra integrator-state storage.
        # VEP: no-op. ETD-2 / MaxwellExponentialFlowModel: refresh
        # forcing_star with current ε̇^{n+1} so the next step's history
        # term has access to ε̇ⁿ.
        self.constitutive_model._update_history_post_solve()

        self.is_setup = True
        self.constitutive_model._solver_is_setup = True

    def _notice_material_moved_off_the_store(self):
        """Tell the run, once, when the material has moved half a cell from the
        stress it left in the store.

        On a faulted mesh the stress history is not transported. The net
        displacement since the history was made, the sum of each step's
        :math:`\mathbf v\,\Delta t` at every velocity node (a vector sum, so a
        cyclic load does not add up), is compared with the diameter (longest
        edge) of the largest cell the node belongs to. Collective: the largest
        ratio is reduced over the ranks, so every rank takes the same decision;
        one rank speaks.

        The velocity, the step and the coordinates are all in model units, so
        the ratio is the same in a units model. A notice never stops a run: with
        no step recorded it waits for the next solve, and when the velocity's
        local vector changes size (the mesh was adapted, remeshed or
        repartitioned) the count starts again from that solve, with the cell
        sizes read afresh.
        """
        # Both decisions are reduced before they are acted on: reading the cell
        # sizes builds a sub-DM, which is collective, so one rank whose vector
        # changed size must take every rank with it.
        dt = self.DFDt._dt
        if uw.mpi.comm.allreduce(dt is None, op=uw.MPI.LOR):
            return
        dim = self.mesh.dim
        step = self.u.vec.array.reshape(-1, dim) * float(dt)
        held = getattr(self, "_net_displacement", None)
        resized = held is None or held.shape != step.shape
        if uw.mpi.comm.allreduce(resized, op=uw.MPI.LOR):
            self._net_displacement = np.zeros_like(step)
            self._cell_at_the_nodes = self._cell_diameter_at_the_velocity_nodes()
        self._net_displacement += step
        moved = np.linalg.norm(self._net_displacement, axis=1) / self._cell_at_the_nodes
        cells = float(moved.max()) if moved.size else 0.0
        cells = uw.mpi.comm.allreduce(cells, op=uw.MPI.MAX)
        if cells < self._UNMOVED_STORE_NOTICE_CELLS:
            return
        self._notices_the_unmoved_store = False
        if uw.mpi.rank == 0:
            _warn_from_caller(
                f"{type(self).__name__}: on this mesh with a split-node fault the stress "
                "history is the discontinuous store, which does not move with the material; the "
                f"material has now moved up to {cells:.2g} cell diameters since the "
                "history was made. For a deformation that large see "
                "stress_transport='lagrangian' (first order in time).")

    def _cell_diameter_at_the_velocity_nodes(self):
        """The diameter (longest edge) of the largest local cell each velocity
        node belongs to, one value per row of the velocity's local vector. Read
        from the mesh topology: each cell's closure gives its vertices and the
        nodes it carries. Collective (the velocity's sub-DM)."""
        dm = self.mesh.dm
        cdim = self.mesh.cdim
        coordinate_section = dm.getCoordinateSection()
        coordinates = dm.getCoordinatesLocal()
        indexset, subdm = dm.createSubDM(self.u.field_id)
        try:
            section = subdm.getLocalSection()
            ncomp = self.u.num_components
            diameter = np.zeros(self.u.vec.array.size // ncomp)
            for cell in range(*dm.getHeightStratum(0)):
                corners = dm.vecGetClosure(coordinate_section, coordinates, cell).reshape(-1, cdim)
                edges = corners[:, None, :] - corners[None, :, :]
                size = float(np.sqrt((edges ** 2).sum(axis=-1)).max())
                for point in dm.getTransitiveClosure(cell)[0]:
                    dof = section.getDof(int(point))
                    if dof:
                        offset = section.getOffset(int(point))
                        rows = slice(offset // ncomp, (offset + dof) // ncomp)
                        diameter[rows] = np.maximum(diameter[rows], size)
        finally:
            indexset.destroy()
            subdm.destroy()
        return diameter

    #: The flavours that locate points along a trajectory and evaluate the stored
    #: history there; next to a split-node fault that evaluation can read the
    #: other side of the slit (#871).
    _TRACING_STRESS_TRANSPORTS = ("semi_lagrangian", "integration_point", "forward")

    def _resolve_stress_transport_for_faults(self):
        """Choose the stress history of a mesh with a split-node fault, and
        return whether the mesh has one.

        A trajectory traced back (or forward) from a point within about h/2 of a
        split-node fault can be located in a cell on the other side of the slit,
        and the history read there belongs to the other block: measured as a
        period-2-step slip-rate oscillation on a Maxwell thin sheet (#871). A
        continuous grid store drops, at every save, the part of the stress that
        jumps between cells, which is largest at the fault tips, and the fault
        slips by that much again at the next step: a creep of a fixed slip per
        step (#1314). So a faulted mesh gets the discontinuous store (``"none"``) by
        default, and refuses the tracing flavours and ``"eulerian"``;
        ``"lagrangian"`` (material points) does not trace and stays available.
        Collective: every rank takes the same decision.
        """
        split = bool(getattr(self.mesh, "_fault_point_pairs", None))
        split = bool(uw.mpi.comm.allreduce(int(split), op=uw.MPI.MAX))
        if not split:
            return False
        chosen = getattr(self, "_stress_transport", None)
        if chosen is None:
            self._stress_transport = "none"
        elif chosen in self._TRACING_STRESS_TRANSPORTS:
            raise ValueError(
                f"stress_transport={chosen!r} traces the stress history along "
                "characteristics, and this mesh has a split-node fault: next to the "
                "slit the trace can read the history on the other side of it (#871). "
                "Use 'none' (the default on a faulted mesh, the discontinuous store) or, for a "
                "deformation large enough that the stress must move with the "
                "material, 'lagrangian'.")
        elif chosen == "eulerian":
            raise ValueError(
                "stress_transport='eulerian' keeps the stress history in a continuous "
                "store, and this mesh has a split-node fault: at every step the store "
                "drops the part of the stress that jumps between cells, largest at the "
                "fault tips, and the fault slips by that much again, whatever the time "
                "step (#1314). Use 'none' (the default on a faulted mesh, the "
                "discontinuous store) or, for a deformation large enough that the stress must move "
                "with the material, 'lagrangian'.")
        return True

    def _create_stress_history_ddt(self, order=2):
        """Create DFDt for stress history tracking (VE/VEP models).

        Called automatically when a constitutive model with
        ``requires_stress_history = True`` is assigned. Can also be called
        explicitly to pre-create the DFDt with a specific order.
        :attr:`stress_transport` chooses which flavour carries it.

        Constitutive models can inject extra SemiLagrangian kwargs via the
        ``stress_history_ddt_kwargs`` property — used e.g. by
        ``MaxwellExponentialFlowModel`` to set ``with_forcing_history=True``.
        """
        if self.Unknowns.DFDt is not None:
            return  # already created

        split = self._resolve_stress_transport_for_faults()
        self._order = order
        # Constitutive model may request extra SemiLagrangian kwargs (e.g.
        # with_forcing_history for ETD-2 integration).
        cm = getattr(self, "constitutive_model", None)
        ddt_kwargs = {}
        if cm is not None:
            ddt_kwargs = dict(getattr(cm, "stress_history_ddt_kwargs", {}))

        common = dict(
            vtype=uw.VarType.SYM_TENSOR,
            degree=self.u.degree - 1,
            continuous=True,
            varsymbol=rf"{{F[ {self.u.symbol} ] }}",
            verbose=self.verbose,
            bcs=None,
            order=order,
            smoothing=0.0001,
            # the history carries a stress (the flux handed over at construction
            # is a zero placeholder, so it cannot say so itself), or the
            # dimensionless log-conformation of one
            units=uw.units.Pa if getattr(cm, "_stress_history", "stress") == "stress" else None,
        )
        if self.stress_transport == "integration_point":
            unsupported = set(ddt_kwargs) - {"with_forcing_history"}
            if unsupported:
                raise NotImplementedError(
                    f"{type(cm).__name__} asks its stress history for "
                    f"{sorted(unsupported)}, which the integration-point flavour "
                    "does not provide; use stress_transport='semi_lagrangian'.")
            self.Unknowns.DFDt = uw.systems.ddt.IntegrationPointSemiLagrangian(
                self.mesh,
                sympy.Matrix.zeros(self.mesh.cdim, self.mesh.cdim),
                self.u.sym,
                **ddt_kwargs,
                **{k: v for k, v in common.items() if k != "smoothing"},
            )
        elif self.stress_transport == "forward":
            if ddt_kwargs:
                raise NotImplementedError(
                    f"{type(cm).__name__} asks its stress history for "
                    f"{sorted(ddt_kwargs)}, which the forward flavour does not provide; "
                    "use stress_transport='semi_lagrangian' for it.")
            self.Unknowns.DFDt = uw.systems.ddt.ForwardSemiLagrangian(
                self.mesh,
                sympy.Matrix.zeros(self.mesh.cdim, self.mesh.cdim),
                self.u.sym,
                vtype=common["vtype"], varsymbol=common["varsymbol"], order=order,
                units=common["units"],
            )
        elif self.stress_transport == "lagrangian":
            if ddt_kwargs:
                raise NotImplementedError(
                    f"{type(cm).__name__} asks its stress history for "
                    f"{sorted(ddt_kwargs)}, which the particle Lagrangian flavour does "
                    "not provide; use stress_transport='semi_lagrangian' for it.")
            # Order 1 BDF only for now: the exponential integrator is not
            # validated on the particle flavour, and neither is order 2. Refuse cleanly rather than crash inside the first solve.
            if getattr(cm, "_integrator", "bdf") != "bdf":
                raise NotImplementedError(
                    "the particle Lagrangian stress history supports the BDF "
                    "integrator only; use stress_transport='semi_lagrangian' for the "
                    "exponential one.")
            if order > 1:
                raise NotImplementedError(
                    "the particle Lagrangian stress history is first order for now; "
                    "use stress_transport='semi_lagrangian' for order 2.")
            # The solver owns the swarm: Lagrangian creates and populates it, and
            # carries the stress on it. Lagrangian_Swarm (a user-supplied swarm)
            # stays available by passing DFDt= to the constructor.
            # A cells proxy (discontinuous, reconstructed from the particles in
            # each cell) is what the particle history is validated on
            # (test_0070); the continuous nodal store the mesh flavours use is
            # not the right target for a swarm-carried field.
            lag_common = {k: v for k, v in common.items() if k != "continuous"}
            self.Unknowns.DFDt = uw.systems.ddt.Lagrangian(
                self.mesh,
                sympy.Matrix.zeros(self.mesh.cdim, self.mesh.cdim),
                self.u.sym,
                continuous=False,
                proxy_location="cells",
                **lag_common,
            )
        elif self.stress_transport in ("eulerian", "none"):
            if ddt_kwargs:
                raise NotImplementedError(
                    f"{type(cm).__name__} asks its stress history for "
                    f"{sorted(ddt_kwargs)}, which only the semi-Lagrangian flavour "
                    "provides; use stress_transport='semi_lagrangian' for it.")
            # "none": the same grid store, with the transport switched off; on a
            # faulted mesh the discontinuous store, discontinuous at the stress's own
            # degree, which a projection onto it leaves unchanged
            store = dict(common)
            if split:
                store.update(continuous=False, smoothing=0.0)
            self.Unknowns.DFDt = uw.systems.ddt.EulerianSUPG(
                self.mesh,
                sympy.Matrix.zeros(self.mesh.cdim, self.mesh.cdim),
                self.u.sym,
                transport_on_update=(self.stress_transport == "eulerian"),
                **store,
            )
            self._notices_the_unmoved_store = split
        else:
            self.Unknowns.DFDt = uw.systems.ddt.SemiLagrangian(
                self.mesh,
                sympy.Matrix.zeros(self.mesh.cdim, self.mesh.cdim),
                self.u.sym,
                **ddt_kwargs,
                **common,
            )
        # The stress flux 2·viscosity·E_eff contains psi_star[0] in E_eff's
        # history term; the commit projection reads it through a frozen copy
        # taken after the step's transport (see enable_source_snapshot).
        self.Unknowns.DFDt.enable_source_snapshot()
        # the history stores the model's encoding of a stress; an inflow datum
        # is given as a stress and stored through the same encoding
        self.Unknowns.DFDt._encode = getattr(cm, "encode_history", None)

    @property
    def tau(self):
        r"""Deviatoric stress from the most recent solve.

        When stress history is active (VEP), returns ``psi_star[0]`` which
        contains the actual projected stress; a log-conformation history is
        decoded into a projected stress variable. Otherwise falls through to
        the base class lazy projection.
        """
        if self.Unknowns.DFDt is not None:
            cm = self.constitutive_model
            if getattr(cm, "_stress_history", "stress") == "stress":
                return self.DFDt.psi_star[0]
            if getattr(self, "_tau_decoded", None) is None:
                # This solver's own: two viscoelastic solvers on one mesh each
                # decode their own stress.
                from underworld3.discretisation.discretisation_mesh_variables import (
                    _mark_made_by, _owned_name)
                self._tau_decoded = uw.discretisation.MeshVariable(
                    _owned_name(self.mesh, "tau_decoded", lambda k: f"tau_decoded_{k}", self),
                    self.mesh, (self.mesh.cdim, self.mesh.cdim),
                    vtype=uw.VarType.SYM_TENSOR, degree=self.DFDt.psi_star[0].degree,
                    continuous=True, units=uw.units.Pa if uw.get_default_model().has_units() else None)
                _mark_made_by(self._tau_decoded, self)
                self._tau_decode = uw.systems.Tensor_Projection(self.mesh, self._tau_decoded)
                self._tau_decode.smoothing = 0.0
                # The decoded stress is a return value of the solver: project it
                # well below the momentum solve's own tolerance.
                self._tau_decode.tolerance = 1.0e-10
            self._tau_decode.uw_function = cm._carried_stress_sym(0)
            self._tau_decode.solve()
            return self._tau_decoded
        return super().tau


def _source_term_dimension(solver):
    """The dimension a source term of ``solver`` must have: that of its flux's
    divergence, the flux's units over a length. None when it cannot be known, and
    unknown units are not compared, as elsewhere in the units checks (#1197):
    - no constitutive model yet, a field without units, or a flux whose units are
      unknown;
    - a constitutive coefficient without units (the flux then has the dimension
      of the field's gradient alone);
    - a field in an offset unit (degC, degF): the units read from its gradient
      carry no length, so a correct heating rate would be refused;
    - Darcy's equation: the units read from its flux do not agree with the
      declared ones (a permeability in m**2 gives a flux that is not a velocity),
      so a correct 1/s source would be refused.

    It is read when ``f`` is assigned: a source set before the constitutive model
    or its coefficients is not compared."""
    model = getattr(solver, "constitutive_model", None)
    unknowns = getattr(solver, "Unknowns", None)
    field = getattr(unknowns, "u", None) if unknowns is not None else None
    field_units = getattr(field, "units", None)
    if model is None or field_units is None or isinstance(solver, SNES_Darcy):
        return None
    if not uw.units.Quantity(1, str(field_units))._is_multiplicative:
        return None             # an offset unit (degC, degF)
    flux_units = uw.get_units(model.flux)
    gradient_units = uw.get_units(field.sym[0].diff(solver.mesh.X[0]))
    if flux_units is None or gradient_units is None:
        return None
    # The coefficient is the flux over the gradient, both read the same way: in a
    # model without reference quantities the coordinates carry no units, so the
    # gradient reads as the field's units, with no 1/m. The source is
    # the coefficient times the field's units over a length squared, a
    # coordinate counting as metres as in the rest of such a model.
    coefficient = (uw.units(str(flux_units)).dimensionality
                   / uw.units(str(gradient_units)).dimensionality)
    if coefficient == uw.units("").dimensionality:
        return None             # a coefficient without units: not compared
    length = uw.units("m").dimensionality
    return coefficient * uw.units(str(field_units)).dimensionality / length**2


def _a_named_constant(value):
    """Whether a named expression reduces to a constant (no field, coordinate or
    other symbol)."""
    reduced = sympy.sympify(uw.function.expressions.unwrap(value))
    return not getattr(reduced, "free_symbols", None)


def _refuse_a_source_of_another_dimension(value, dimensionality, solver):
    """Raise if ``dimensionality`` is not that of ``solver``'s flux divergence,
    where that is known (:func:`_source_term_dimension`)."""
    expected = _source_term_dimension(solver)
    if expected is not None and dimensionality != expected:
        flux_units = uw.get_units(solver.constitutive_model.flux)
        raise ValueError(
            f"The source term {value} has the dimension {dimensionality}; "
            f"this solver's source term is the divergence of its flux, "
            f"{expected} (the flux reads {flux_units}, from the constitutive "
            f"model's parameters). Give the source in units of that dimension, "
            f"or check the parameters' units if the flux's are not what you meant.")


def _refuse_a_plain_body_force(value, velocity, owner="Stokes.bodyforce", unknown="velocity",
                               example_units="Pa/m"):
    """Raise if ``value``, a body force component, is a plain nonzero constant
    (a number, a SymPy number, or a named expression holding one without units)
    while the model has reference quantities and ``velocity`` has units: it is
    ambiguous (Pa/m, or model units?), as a plain nonzero boundary value is.
    Zero, an expression of a field or coordinate, and any plain constant without
    reference quantities (SI) are taken. ``owner``, ``unknown`` and
    ``example_units`` name the setting, its solver's unknown and the units a
    value should carry, for the message (another load of another solver uses
    the same rule)."""
    field_units = getattr(velocity, "units", None)
    if field_units is None or not uw.get_default_model().has_units():
        return
    val = value
    if isinstance(val, uw.function.expressions.UWexpression):
        if uw.get_units(val) is not None:
            return                      # it has units: the dimension check's
        val = sympy.sympify(uw.function.expressions.unwrap(val, keep_constants=False))
    if isinstance(val, (bool, np.bool_)):
        return
    if isinstance(val, sympy.Basic):
        if not (val.is_number and val.is_real):
            return
    elif not isinstance(val, (numbers.Real, np.number)):
        return
    if float(val) != 0.0:
        raise ValueError(
            f"{owner}: the plain number {float(val):g}, with the {unknown} "
            f"'{getattr(velocity, 'name', velocity)}' in {field_units}, in a model "
            f"with reference quantities, is ambiguous: {float(val):g} of what? Give "
            f"it units, e.g. uw.quantity({float(val):g}, \"{example_units}\"). Zero needs none.")


def _constant_dimensionality(value):
    """The dimension of ``value`` when it is a constant that carries units: a
    quantity of a number, a named constant, or a sum of named quantities.
    ``None`` for anything else (a plain number, an expression of a field or a
    coordinate, which reads without the field's units)."""
    if isinstance(value, uw.function.expressions.UWexpression):
        units = uw.get_units(value) if _a_named_constant(value) else None
        return None if units is None else uw.units(str(units)).dimensionality
    if (isinstance(value, uw.function.quantities.UWQuantity)
            and getattr(value, "_pint_qty", None) is not None
            and isinstance(value.value, numbers.Number)):
        return value._pint_qty.dimensionality
    if isinstance(value, uw.function.expressions._LazySum):
        # a sum of named quantities of one dimension, kept symbolic: compared
        # by its terms' units, as the folded sum was by its own
        units = value._sum_units()
        return None if units is None else (1 * units).dimensionality
    return None


def _refuse_a_body_force_of_another_dimension(value):
    """Raise if ``value``, a body force or one of its components, has units
    whose dimension is not a force per unit volume ([pressure]/[length]). A
    quantity of a number, a named constant and a sum of named quantities are
    compared. A quantity times a field reads without the field's units
    (rho*alpha*g*T reads per kelvin), so one that holds a field or coordinate
    is not; nor is a dimensionless one, a plain number or any other expression.
    With reference quantities a plain constant is taken in model units, unlike
    a plain boundary value: a test relies on it."""
    dimensionality = _constant_dimensionality(value)
    if dimensionality is None:
        return
    expected = uw.units("Pa/m").dimensionality
    if dimensionality == uw.units("").dimensionality or dimensionality == expected:
        return
    raise ValueError(
        f"The body force {value} has the dimension {dimensionality}; a body "
        f"force is a force per unit volume, {expected} (Pa/m or N/m**3). A "
        f"density times gravity is one: rho * g in kg/m**3 * m/s**2.")


def _source_term_in_model_units(value, solver=None):
    """A source term given as a quantity (uw.quantity or raw pint), as the
    number the solver uses: non-dimensionalised by its own dimension in a model
    with reference quantities and scaling on, and its SI magnitude otherwise
    (fields then run in SI). A dimensionless quantity is its number. Anything
    else is returned unchanged.

    A source term's dimension is not its field's: Poisson.f in K/s on a K field
    was divided by the field's temperature scale only, so the time scale was
    ignored (#1306). A quantity, or a named expression with units,
    whose dimension is not that of the flux's divergence
    (:func:`_source_term_dimension`) is refused; where that dimension is
    unknown, or the named expression holds a field or coordinate, it is not
    compared. A named expression is returned unchanged."""
    value = uw.function.quantities.from_raw_pint(value)
    if isinstance(value, uw.function.expressions.UWexpression):
        # A named source is converted on the expression path; its units are
        # checked here all the same, where it is a constant. A quantity times a
        # field reads without the field's units, so one that holds a field is
        # not compared.
        units = uw.get_units(value) if _a_named_constant(value) else None
        if units is not None and solver is not None:
            dimensionality = uw.units(str(units)).dimensionality
            if dimensionality != uw.units("").dimensionality:
                _refuse_a_source_of_another_dimension(value, dimensionality, solver)
        return value
    if (isinstance(value, uw.function.quantities.UWQuantity)
            and getattr(value, "_pint_qty", None) is not None):
        qty = value._pint_qty
        if qty.dimensionless:
            return float(qty.to("dimensionless").magnitude)
        if solver is not None:
            _refuse_a_source_of_another_dimension(value, qty.dimensionality, solver)
        if not uw.get_default_model().has_units() or not uw.is_nondimensional_scaling_active():
            # SI: the units system's one reduction for a model whose numbers are SI
            from underworld3.units import _si_base_magnitude
            return float(_si_base_magnitude(value))
        nd = uw.non_dimensionalise(value)
        return float(nd.magnitude if hasattr(nd, "magnitude") else nd)
    return value


def _per_length_coefficient(solver, value, name, symbol):
    """A storage-like coefficient (TransientDarcy's specific storage, Richards'
    moisture capacity), which has the dimension 1/length (#1326).

    - A quantity (``uw.quantity`` or raw pint) of 1/length, given directly or in
      a named expression, is held in a named expression, so ``unwrap`` converts
      it as it converts a constitutive parameter, in every units mode. Another
      dimension is refused.
    - In a model with reference quantities, on a field with units, a bare
      nonzero number is refused: 1 of what? (the 2026-11-14 ruling). That
      includes numpy numbers and a named expression holding one. Zero means the
      same in any units.
    - Anything else (a number without references, an expression of fields) is
      taken as it is."""
    import numbers
    import pint
    from underworld3.function.expressions import UWexpression
    if isinstance(value, pint.Quantity) and not isinstance(value, uw.function.quantities.UWQuantity):
        value = uw.quantity(value.magnitude, str(value.units))     # raw pint
    inner = value
    while isinstance(inner, UWexpression):                        # look inside
        inner = inner.sym
    if isinstance(inner, pint.Quantity) and not isinstance(inner, uw.function.quantities.UWQuantity):
        inner = uw.quantity(inner.magnitude, str(inner.units))
    if isinstance(inner, uw.function.quantities.UWQuantity) and inner._pint_qty is not None:
        magnitude = inner._pint_qty.magnitude
        if np.ndim(magnitude) != 0:
            raise ValueError(
                f"{name} {inner} is not a single value. A {name} is one real value per "
                f"unit length, e.g. uw.quantity(1e-4, '1/m').")
        if np.iscomplexobj(magnitude):
            raise ValueError(
                f"{name} {inner} is not a real number. A {name} is a real value per unit "
                f"length, e.g. uw.quantity(1e-4, '1/m').")
        per_length = (1 / uw.units("m")).dimensionality
        if inner._pint_qty.dimensionality != per_length:
            raise ValueError(
                f"{name} {inner} has the dimension {inner._pint_qty.dimensionality}; "
                f"a {name} is per unit length (1/[length]), e.g. uw.quantity(1e-4, '1/m').")
        return value if isinstance(value, UWexpression) else expression(symbol, value, name)
    field = getattr(getattr(solver, "Unknowns", None), "u", None)
    plain = (isinstance(inner, numbers.Number) and not isinstance(inner, bool)) or (
        isinstance(inner, sympy.Basic) and inner.is_number)
    if not plain and isinstance(inner, sympy.Basic):
        # An expression is checked term by term: the terms of a sum and the
        # value branches of a Piecewise (a head-dependent capacity such as
        # gardner_C), through named expressions. Read whole, a Piecewise's
        # units are lost and a sum's are its first term's (S + 1 passed).
        has_units = False
        for term in _per_length_terms(inner):
            if _holds_a_dimensional_quantity(term):
                units = uw.get_units(term)
                if units is None:
                    continue
                dimensionality = (1 * units).dimensionality
                if (1 * units).dimensionless:
                    # a quantity whose units cancel (a storage times a coordinate)
                    raise ValueError(
                        f"{name} {value} has a term {term} of dimension "
                        f"dimensionless; a {name} is per unit length (1/[length]). "
                        f"Inside an expression give it as a named quantity, e.g. "
                        f"uw.expression('Ss', uw.quantity(1e-4, '1/m')).")
                if dimensionality != (1 / uw.units("m")).dimensionality:
                    raise ValueError(
                        f"{name} {value} has a term {term} of dimension "
                        f"{dimensionality}; a {name} is per unit length (1/[length]). "
                        f"Inside an expression give it as a named quantity, e.g. "
                        f"uw.expression('Ss', uw.quantity(1e-4, '1/m')).")
                has_units = True
                continue
            reduced = sympy.sympify(uw.unwrap(term, keep_constants=False))
            if not reduced.is_number:
                continue                    # a term of fields and plain numbers
            if not reduced.is_extended_real:
                raise ValueError(
                    f"{name} {value} has a term {term} that is not a "
                    f"real number. A {name} is a real value per unit length; inside an "
                    f"expression give it as a named quantity, e.g. "
                    f"uw.expression('Ss', uw.quantity(1e-4, '1/m')).")
            if (float(reduced) != 0.0 and uw.get_default_model().has_units()
                    and getattr(field, "units", None) is not None):
                raise ValueError(
                    f"{name} {value} has a plain number {float(reduced):g} in it: in a "
                    f"model with reference quantities that is ambiguous (1 of what?). Inside "
                    f"an expression (a retention curve's Ss, say) give it as a named "
                    f"quantity, e.g. uw.expression('Ss', uw.quantity({float(reduced):g}, '1/m')).")
        if has_units:
            return value if isinstance(value, UWexpression) else expression(symbol, value, name)
        reduced = sympy.sympify(uw.unwrap(inner, keep_constants=False))
        if reduced.is_number:
            inner, plain = reduced, True
    if plain and not (isinstance(inner, numbers.Real) or (
            isinstance(inner, sympy.Basic) and inner.is_extended_real)):
        raise ValueError(
            f"{name} {inner} is not a real number. A {name} is a real value per unit "
            f"length, e.g. uw.quantity(1e-4, '1/m').")
    if (plain and float(inner) != 0.0 and uw.get_default_model().has_units()
            and getattr(field, "units", None) is not None):
        raise ValueError(
            f"{name} {inner}: a plain number in a model with reference quantities is "
            f"ambiguous (1 of what?). Give it units, e.g. uw.quantity({float(inner):g}, '1/m').")
    return value if isinstance(value, UWexpression) else sympy.sympify(value)


def _holds_a_dimensional_quantity(expression):
    """Whether an expression holds a quantity with units, directly or through
    named expressions."""
    from underworld3.function.expressions import UWexpression
    UWQuantity = uw.function.quantities.UWQuantity
    seen, pending = set(), [expression]
    while pending:
        item = pending.pop()
        if isinstance(item, UWQuantity):
            qty = getattr(item, "_pint_qty", None)
            if qty is not None and not qty.dimensionless:
                return True
            continue
        named = set(item.atoms(UWexpression)) if hasattr(item, "atoms") else set()
        if isinstance(item, UWexpression):
            named.add(item)
        for e in named:
            if id(e) not in seen:
                seen.add(id(e))
                pending.append(e.sym)
    return False


def _per_length_terms(expression):
    """The terms of a storage-like coefficient to check one by one: the terms
    of a sum and the value branches of a Piecewise (a zero branch states
    nothing and is skipped), through named expressions that hold an
    expression (a named quantity is one term)."""
    from underworld3.function.expressions import UWexpression
    if isinstance(expression, UWexpression) and not isinstance(
            expression.sym, uw.function.quantities.UWQuantity):
        return _per_length_terms(expression.sym)
    if isinstance(expression, sympy.Add):
        return [t for a in expression.args for t in _per_length_terms(a)]
    if isinstance(expression, sympy.Piecewise):
        return [t for value, _condition in expression.args
                if not (getattr(value, "is_zero", False))
                for t in _per_length_terms(value)]
    return [expression]


def _default_per_length_coefficient(solver, name, symbol):
    """1/m, held with its units in a model with reference quantities on a field
    with units, so it means the same storage in every units mode; a plain 1
    otherwise, as before (#1326)."""
    field = getattr(getattr(solver, "Unknowns", None), "u", None)
    if uw.get_default_model().has_units() and getattr(field, "units", None) is not None:
        return expression(symbol, uw.quantity(1, "1/m"), f"{name} (default, 1/m)")
    return sympy.sympify(1)


class SNES_Poisson(_ConstitutiveModelStateMixin, SNES_Scalar):
    r"""Poisson equation solver.

    Provides a discrete representation of the Poisson equation:

    .. math::

        - \nabla \cdot \left[ \boldsymbol{\kappa} \nabla u \right] = f

    where :math:`\mathbf{F} = \boldsymbol{\kappa} \nabla u` relates the flux to
    gradients in the unknown :math:`u`.

    Parameters
    ----------
    mesh : Mesh
        The computational mesh.
    u_Field : MeshVariable, optional
        Pre-existing mesh variable for the solution. If None, one is created.
    degree : int, optional
        Polynomial degree for the solution field (default: 2).
    verbose : bool, optional
        Enable verbose output during solve.
    DuDt : SemiLagrangian_DDt or Lagrangian_DDt, optional
        Time derivative operator for time-dependent problems.
    DFDt : SemiLagrangian_DDt or Lagrangian_DDt, optional
        Time derivative operator for the flux.

    Notes
    -----
    The constructor follows the family-wide parameter order
    ``(mesh, u_Field, degree, verbose, ...)`` (Style Charter, API
    conventions); SNES_Poisson historically inverted ``(verbose, degree)``.
    A legacy positional call is detected by ``type(degree) is bool`` (a
    polynomial degree is never a bool) and shimmed with one
    DeprecationWarning.

    """

    _solver_terms = (
        ("f", "volumetric source term"),
    )

    @timing.routine_timer_decorator
    def __init__(
        self,
        mesh: uw.discretisation.Mesh,
        u_Field: uw.discretisation.MeshVariable = None,
        degree=2,
        verbose=False,
        DuDt: Union[SemiLagrangian_DDt, Lagrangian_DDt] = None,
        DFDt: Union[SemiLagrangian_DDt, Lagrangian_DDt] = None,
    ):
        if type(degree) is bool:
            # Legacy positional order (mesh, u_Field, verbose, degree): the
            # bool in the degree slot is the legacy verbose flag; a legacy
            # positional degree, if present, landed in the verbose slot.
            import warnings
            warnings.warn(
                "SNES_Poisson(mesh, u_Field, verbose, degree) is deprecated; "
                "use SNES_Poisson(mesh, u_Field, degree, verbose)",
                DeprecationWarning, stacklevel=2)
            degree, verbose = (
                verbose if type(verbose) is not bool else 2), degree

        ## Parent class will set up default values etc
        super().__init__(
            mesh,
            u_Field,
            degree,
            verbose,
            DuDt=DuDt,
            DFDt=DFDt,
        )

        # default values for properties
        self.f = sympy.Matrix.zeros(1, 1)

        self._constitutive_model = None

    # =========================================================================
    # PETSc Residual Templates
    # For the Poisson equation: -∇·(k∇u) = f
    # =========================================================================

    F0 = Template(
        r"f_0 \left( \mathbf{u} \right)",
        lambda self: -self.f,
        r"""Source term for the Poisson equation (pointwise).

        The $f_0$ term represents the source/sink in the diffusion equation.
        Set via the ``f`` property (e.g., ``poisson.f = heat_source``).
        """,
    )

    F1 = Template(
        r"\mathbf{F}_1\left( \mathbf{u} \right)",
        lambda self: self.constitutive_model.flux.T,
        r"""Diffusive flux term for the Poisson equation (pointwise).

        The $\mathbf{F}_1$ vector represents the flux $k \nabla u$
        from the constitutive model, where $k$ is the diffusivity.
        """,
    )

    @timing.routine_timer_decorator
    def poisson_problem_description(self):
        """Build residual terms for Poisson FEM assembly."""
        # f1 residual term (weighted integration) - scalar function
        self._f0 = self.F0.sym

        # f1 residual term (integration by parts / gradients)
        # isotropic
        self._f1 = self.F1.sym

        return

    @property
    def f(self):
        r"""Source term for the Poisson equation.

        The source term :math:`f` appears on the right-hand side:

        .. math::
            - \nabla \cdot (\kappa \nabla u) = f

        Returns
        -------
        sympy.Matrix
            Source term expression (scalar, shape ``(1, 1)``).

        See Also
        --------
        constitutive_model : Provides the diffusivity :math:`\kappa`.
        """
        return self._f

    @f.setter
    def f(self, value):
        """Set the source term (handles units and scaling)."""
        # a raw pint quantity takes the uw.quantity path (#1306)
        value = uw.function.quantities.from_raw_pint(value)
        self._needs_function_rewire = True

        # A quantity is converted by its own dimension (#1306). A
        # dimensionless one is its number, and meets the plain-number rule below.
        converted = _source_term_in_model_units(value, self)
        if (converted is not value and isinstance(converted, float)
                and isinstance(value, uw.function.quantities.UWQuantity)
                and value._pint_qty is not None and value._pint_qty.dimensionless):
            value = converted
        if converted is not value and not isinstance(value, (int, float)):
            self._f = sympy.Matrix((converted,))

        # Also accept plain SymPy expressions (for variables, etc.)
        elif hasattr(value, "atoms"):  # It's a SymPy expression
            self._f = sympy.Matrix((value,))

        # Handle plain numbers - apply "units everywhere or nowhere" principle
        # Exception: allow zero always (dimensionless/no source)
        elif isinstance(value, (int, float)):
            if value == 0.0 or value == 0:
                # Zero is allowed - no source term
                self._f = sympy.Matrix((0.0,))
            else:
                # Check if model has reference quantities defined
                # If yes: enforce units everywhere
                # If no: allow plain numbers (user is responsible for consistency)
                orchestration_model = uw.get_default_model()

                if orchestration_model.has_units():
                    # Reference quantities defined - enforce units everywhere
                    raise ValueError(
                        f"Units requirement enforced: Model has reference quantities defined.\n"
                        f"Source term 'f' requires units. Use:\n"
                        f"  solver.f = uw.quantity({value}, 'appropriate_units')\n"
                        f"Example: poisson.f = uw.quantity({value}, 'K/s'), a heating rate "
                        f"for a diffusivity in m**2/s"
                    )
                else:
                    # No reference quantities - allow plain numbers
                    # User is responsible for dimensional consistency
                    self._f = sympy.Matrix((float(value),))

        else:
            # Accept other types (might be symbolic)
            self._f = sympy.Matrix((value,))


class SNES_Darcy(SNES_Scalar):
    r"""
    Darcy flow equation solver for groundwater problems.

    Provides a discrete representation of the groundwater flow equations:

    .. math::

        \underbrace{S_s \frac{\partial h}{\partial t}}_{\dot{u}}
        - \nabla \cdot \underbrace{\left[ \boldsymbol{\kappa} \left(
        \nabla h - \boldsymbol{s} \right) \right]}_{\mathbf{F}}
        = \underbrace{W}_{h}

    The physical Darcy velocity is minus the assembly flux
    :math:`\mathbf{F} = \boldsymbol{\kappa}(\nabla h - \boldsymbol{s})`
    (flow runs *down* the head gradient):

    .. math::

        \boldsymbol{v} = - \boldsymbol{\kappa} \left( \nabla h - \boldsymbol{s} \right)

    Parameters
    ----------
    mesh : Mesh
        The computational mesh.
    h_Field : MeshVariable, optional
        Mesh variable for hydraulic head. Created automatically if not provided.
    v_Field : MeshVariable, optional
        Mesh variable for Darcy velocity. Created automatically if not provided.
    degree : int, default=2
        Polynomial degree for the finite element discretization.
    verbose : bool, default=False
        Enable verbose output.
    DuDt : optional
        Time derivative operator for the unknown.
    DFDt : optional
        Time derivative operator for the flux.

    Notes
    -----
    - The unknown is :math:`h`, the hydraulic head
    - The permeability tensor :math:`\kappa` is set via the ``constitutive_model``
      property using one of the ``uw.constitutive_models`` classes
    - :math:`W` is a pressure source term
    - :math:`S_s` is the specific storage coefficient
    - The time-dependent term :math:`\dot{f}` is not implemented in this version
    - The solver returns both the primary field and the Darcy flux (mean-flow velocity)

    See Also
    --------
    SNES_Poisson : Related diffusion-only solver.
    uw.constitutive_models.DarcyFlowModel : Constitutive model for Darcy flow.
    """

    _solver_terms = (
        ("f", "volumetric source/sink W"),
    )

    @timing.routine_timer_decorator
    def __init__(
        self,
        mesh: uw.discretisation.Mesh,
        h_Field: Optional[uw.discretisation.MeshVariable] = None,
        v_Field: Optional[uw.discretisation.MeshVariable] = None,
        degree: int = 2,
        verbose=False,
        DuDt=None,
        DFDt=None,
    ):
        ## Parent class will set up default values etc
        super().__init__(
            mesh,
            h_Field,
            degree,
            verbose,
            DuDt=DuDt,
            DFDt=DFDt,
        )

        # default values for properties
        self._f = sympy.Matrix([0])
        self._k = 1

        self._constitutive_model = None

        ## Set up the projection operator that
        ## solves the flow rate

        self._v_projector = uw.systems.solvers.SNES_Vector_Projection(
            self.mesh,
            v_Field,
            degree=self.Unknowns.u.degree - 1,
        )

        self._v = self._v_projector.Unknowns.u

        # If we add smoothing, it should be small
        self._v_projector.smoothing = 1.0e-6

    # =========================================================================
    # PETSc Residual Templates
    # For Darcy flow: -∇·(K∇p) = f, with velocity v = -K∇p
    # =========================================================================

    F0 = Template(
        r"f_0 \left( \mathbf{u} \right)",
        lambda self: -self.f,
        r"""Source term for the Darcy pressure equation (pointwise).

        The $f_0$ term represents fluid sources/sinks.
        Set via the ``f`` property.
        """,
    )

    F1 = Template(
        r"\mathbf{F}_1\left( \mathbf{u} \right)",
        lambda self: self.darcy_flux,
        r"""Darcy flux term (pointwise).

        The $\mathbf{F}_1$ vector is the Darcy flux $K \nabla p$,
        where $K$ is the permeability.
        """,
    )

    @timing.routine_timer_decorator
    def darcy_problem_description(self):
        """Build residual terms for Darcy flow FEM assembly."""
        # f1 residual term (weighted integration)
        self._f0 = self.F0.sym

        # f1 residual term (integration by parts / gradients)
        self._f1 = self.F1.sym

        # Flow calculation
        self._v_projector.uw_function = -self.F1.sym

        return

    @property
    def f(self):
        """Source term for the Darcy equation."""
        return self._f

    @f.setter
    def f(self, value):
        """Set the source term."""
        self._needs_function_rewire = True
        # a quantity, raw pint included, is converted by its own dimension (#1306)
        self._f = sympy.Matrix((_source_term_in_model_units(value, self),))

    @property
    def darcy_flux(self):
        """Darcy flux velocity computed from pressure gradient."""
        flux = self.constitutive_model.flux.T
        return flux

    @property
    def v(self):
        """Projected Darcy velocity field."""
        return self._v

    @v.setter
    def v(self, value):
        """Set the velocity projection target."""
        self._v_projector.is_setup = False
        self._v = sympify(value)

    @timing.routine_timer_decorator
    def solve(
        self,
        zero_init_guess: bool = None,
        timestep: float = None,
        verbose: bool = False,
        _force_setup: bool = False,
        divergence_retries: int = 0,
    ):
        r"""Solve the Darcy flow system.

        Computes the pressure field and Darcy flux velocity.

        Parameters
        ----------
        zero_init_guess : bool, optional
            Cold or warm start. The default (``None``) auto-detects from
            :attr:`has_solution`; ``True`` forces a fresh start, ``False`` insists
            on warming from the current field values.
            If False, use current field values as initial guess.
        timestep : float, optional
            Timestep value for inertial terms (if applicable).
        verbose : bool, optional
            If True, print solver progress information.
        _force_setup : bool, optional
            Force re-setup of solver even if already configured.
        divergence_retries : int, optional
            If SNES reports DIVERGED, retry with warm start up to this
            many times. 0 preserves legacy behaviour.

        Notes
        -----
        After solving, the pressure field ``self.u`` and velocity field
        ``self.v`` contain the solution.
        """

        # Solve pressure. The base solve sets the solver up through _build, which
        # destroys the old SNES before it makes a new one; the setup run here
        # before left it alive, a whole SNES per rebuild (#1026).

        super().solve(zero_init_guess, _force_setup,
                      divergence_retries=divergence_retries)

        # Now solve flow field: v = -flux = -K(grad(h) - s)

        # self._v_projector.petsc_options["snes_rtol"] = 1.0e-6
        # self._v_projector.petsc_options.delValue("ksp_monitor")
        self._v_projector.uw_function = -self.darcy_flux
        self._v_projector.solve(zero_init_guess)

        return

    # @timing.routine_timer_decorator
    # def _setup_terms(self):
    #     self._v_projector.uw_function = self.darcy_flux
    #     self._v_projector._setup_terms()  # _setup_pointwise_functions()  #
    #     super()._setup_terms()


class SNES_TransientDarcy(SNES_Darcy):
    r"""
    Transient Darcy flow solver for time-dependent groundwater problems.

    Solves the transient groundwater flow equation:

    .. math::

        S_s \frac{\partial h}{\partial t}
        - \nabla \cdot \left[ K (\nabla h - \mathbf{s}) \right] = f

    where :math:`S_s` is the specific storage (constant), :math:`K` is the
    hydraulic conductivity, :math:`\mathbf{s}` is the body force (gravity),
    and :math:`f` is a source/sink term.

    Inherits velocity projection from :class:`SNES_Darcy`.

    Parameters
    ----------
    mesh : Mesh
        The computational mesh.
    h_Field : MeshVariable, optional
        Mesh variable for hydraulic head.
    v_Field : MeshVariable, optional
        Mesh variable for Darcy velocity.
    order : int, default=1
        Time integration order (BDF/Adams-Moulton history depth).
    theta : float, default=0.5
        Implicit time weighting (0=explicit, 0.5=Crank-Nicolson, 1=implicit).
        With the default symbolic flux history it has no effect: the history
        term is the current flux, so every step is backward Euler (#1029).
    degree : int, default=2
        Polynomial degree for finite element discretization.
    verbose : bool, default=False
        Enable verbose output.
    DuDt : optional
        Time derivative operator for the unknown.
    DFDt : optional
        Time derivative operator for the flux.

    Attributes
    ----------
    storage : sympy.Expr or quantity
        Specific storage :math:`S_s`, per unit length (1/m). Default: 1/m, held
        with its units, in a model with reference quantities on a field with
        units; a plain 1 (read in SI, 1/m) otherwise.
    delta_t : UWexpression
        Current timestep.

    See Also
    --------
    SNES_Darcy : Steady-state parent solver.
    SNES_Richards : Nonlinear extension for unsaturated flow.
    """

    @timing.routine_timer_decorator
    def __init__(
        self,
        mesh: uw.discretisation.Mesh,
        h_Field: Optional[uw.discretisation.MeshVariable] = None,
        v_Field: Optional[uw.discretisation.MeshVariable] = None,
        order: int = 1,
        theta: float = 0.5,
        degree: int = 2,
        verbose=False,
        DuDt=None,
        DFDt=None,
    ):
        super().__init__(mesh, h_Field, v_Field, degree, verbose, DuDt=DuDt, DFDt=DFDt)

        self.theta = theta
        self._delta_t = expression(R"\Delta t", 0, "Physically motivated timestep")
        self._storage = _default_per_length_coefficient(self, "specific storage", r"S_s")
        self._needs_function_rewire = True

        if DuDt is None:
            self.Unknowns.DuDt = Eulerian_DDt(
                self.mesh,
                h_Field,
                vtype=uw.VarType.SCALAR,
                degree=h_Field.degree,
                continuous=h_Field.continuous,
                varsymbol=h_Field.symbol,
                verbose=verbose,
                order=order,
                smoothing=0.0,
            )
        else:
            if order is not None and DuDt.order < order:
                raise RuntimeError(
                    f"DuDt supplied is order {DuDt.order} but order requested is {order}"
                )
            self.Unknowns.DuDt = DuDt

        if DFDt is None:
            self.Unknowns.DFDt = Symbolic_DDt(
                sympy.Matrix([[0] * self.mesh.dim]),
                varsymbol=rf"{{F[ {self.u.symbol} ] }}",
                theta=theta,
                order=order,
            )
        else:
            self.Unknowns.DFDt = DFDt

    # --- Properties ---

    @property
    def storage(self):
        """Specific storage coefficient :math:`S_s`."""
        return self._storage

    @storage.setter
    def storage(self, value):
        self._needs_function_rewire = True
        self._storage = _per_length_coefficient(self, value, "specific storage", r"S_s")

    @property
    def delta_t(self):
        """Current timestep."""
        return self._delta_t

    @delta_t.setter
    def delta_t(self, value):
        # a UWexpression is kept, so that a later E.sym reaches the solver;
        # the helper has already reduced a time quantity to a number (#1031)
        value = _nondimensionalise_timestep(value)
        if not (_timestep_is_a_constant(value)
                and _timestep_is_a_constant(self._delta_t.sym)):
            self._needs_function_rewire = True
        self._delta_t.sym = value

    @property
    def DuDt(self):
        return self.Unknowns.DuDt

    @property
    def DFDt(self):
        return self.Unknowns.DFDt

    # --- Template expressions (override Darcy's steady-state Templates) ---

    @property
    def F0(self):
        """Pointwise storage + source: :math:`S_s \\dot{h} / \\Delta t - f`."""
        f0 = expression(
            r"f_0(h)",
            -self.f + self.storage * self.DuDt.bdf() / self.delta_t,
            "Transient Darcy storage + source term",
        )
        self._f0 = f0
        return f0

    @property
    def F1(self):
        """Pointwise flux: Adams-Moulton time-weighted Darcy flux."""
        F1_val = expression(
            r"\mathbf{F}_1(h)",
            self.DFDt.adams_moulton_flux(),
            "Transient Darcy flux (time-weighted)",
        )
        self._f1 = F1_val
        return F1_val

    # --- Timestep estimation ---

    @timing.routine_timer_decorator
    def estimate_dt(self):
        r"""
        Estimate a stable timestep based on diffusive CFL.

        Returns
        -------
        float or pint.Quantity
            Diffusive timestep :math:`\delta t = (\Delta x)^2 / K_{\max}`.
        """
        diffusivity_glob = _global_max_diffusivity(
            self.constitutive_model.K, self.mesh)

        min_dx = self.mesh.get_min_radius()

        if diffusivity_glob != 0.0:
            dt_diff = (min_dx**2) / diffusivity_glob
        else:
            dt_diff = np.inf

        return _apply_unit_aware_scaling(np.squeeze(dt_diff), self.u, self.mesh)

    # --- Solve ---

    @timing.routine_timer_decorator
    def solve(
        self,
        zero_init_guess: bool = None,
        timestep=None,
        _force_setup: bool = False,
        verbose=False,
        divergence_retries: int = 0,
    ):
        r"""
        Solve the transient Darcy system for one timestep.

        Parameters
        ----------
        zero_init_guess : bool, optional
            Cold or warm start. The default (``None``) auto-detects from
            :attr:`has_solution`; ``True`` forces a fresh start, ``False`` insists
            on warming from the current field values.
        timestep : float, optional
            Timestep size. Updates ``self.delta_t`` if provided.
        _force_setup : bool, optional
            Force re-setup of solver.
        verbose : bool, optional
            Print solver progress.
        divergence_retries : int, optional
            If SNES reports DIVERGED, retry with warm start up to this
            many times. 0 preserves legacy behaviour.
        """
        if timestep is not None and timestep != self.delta_t:
            self.delta_t = timestep

        if not self.constitutive_model._solver_is_setup:
            self._needs_function_rewire = True
            self.DFDt.psi_fn = _history_psi_fn(self.constitutive_model)

        # The symbolic flux history is compiled into F1, as in SNES_Diffusion:
        # populated after the first build, it left F1 without its history term,
        # theta times the flux (half at theta = 0.5), until something else
        # rebuilt the kernels (#1027).
        if isinstance(self.DFDt, Symbolic_DDt) and not self.DFDt._history_initialised:
            self.DFDt.initialise_history()

        # Through _build, which destroys the old SNES before it makes a new one;
        # the setup run here before left it alive, a whole SNES per rebuild (#1026).
        self._build(verbose)

        # Pre-solve: update history terms
        self.DuDt.update_pre_solve(timestep, verbose=verbose)
        self.DFDt.update_pre_solve(timestep, verbose=verbose)

        # Solve PDE (bypass SNES_Darcy.solve to avoid double setup/projection)
        SNES_Scalar.solve(self, zero_init_guess, _force_setup,
                          divergence_retries=divergence_retries)

        _invalidate_solution_cache(self.u)

        # Post-solve: shift history
        self.DuDt.update_post_solve(timestep, verbose=verbose)
        self.DFDt.update_post_solve(timestep, verbose=verbose)

        # Velocity projection (inherited from Darcy). The physical Darcy
        # velocity is v = -flux = -kappa(grad(h) - s); the assembly flux F1 =
        # darcy_flux = +kappa(grad(h) - s), so project the NEGATED flux to match
        # the steady SNES_Darcy.solve sign (UW3 issue #214: transient previously
        # projected +darcy_flux, giving a sign-flipped velocity field).
        self._v_projector.uw_function = -self.darcy_flux
        self._v_projector.solve(zero_init_guess)

        self.is_setup = True
        self.constitutive_model._solver_is_setup = True

        return


class SNES_Richards(SNES_TransientDarcy):
    r"""
    Richards equation solver for variably-saturated porous media flow.

    Two formulations are supported:

    **Mixed form** (mass-conservative, preferred) — set ``water_content``:

    .. math::

        \frac{\partial \theta}{\partial t}
        - \nabla \cdot \left[ K(\psi) (\nabla \psi - \mathbf{s}) \right] = f

    discretised as :math:`(\theta(\psi^{n+1}) - \theta(\psi^n)) / \Delta t`,
    which is exactly conservative by construction (Celia et al., 1990).

    **Head-based form** (backward compatible) — set ``capacity``:

    .. math::

        C(\psi) \frac{\partial \psi}{\partial t}
        - \nabla \cdot \left[ K(\psi) (\nabla \psi - \mathbf{s}) \right] = f

    where :math:`C(\psi) = d\theta/d\psi` is the specific moisture capacity.

    Parameters
    ----------
    mesh : Mesh
        The computational mesh.
    psi_Field : MeshVariable, optional
        Mesh variable for pressure head :math:`\psi`.
    v_Field : MeshVariable, optional
        Mesh variable for Darcy velocity.
    order : int, default=1
        Time integration order.
    theta : float, default=0.5
        Implicit time weighting. With the default symbolic flux history it has
        no effect: the history term is the current flux, so every step is
        backward Euler (#1029).
    degree : int, default=2
        Polynomial degree.
    verbose : bool, default=False
        Enable verbose output.
    DuDt : optional
        Time derivative operator for the unknown.
    DFDt : optional
        Time derivative operator for the flux.

    Attributes
    ----------
    water_content : sympy.Expr or None
        Water content function :math:`\theta(\psi)` for the mixed form.
        When set, the storage term uses
        :math:`(\theta(\psi^{n+1}) - \theta(\psi^n)) / \Delta t`.
        Takes precedence over ``capacity`` if both are set.
    capacity : sympy.Expr or quantity
        Specific moisture capacity :math:`C(\psi)` for the head-based form, per
        unit length (1/m). Default: 1/m, held with its units, in a model with
        reference quantities on a field with units; a plain 1 otherwise. Used
        only when ``water_content`` is None.
    psi : MeshVariable
        Alias for ``self.u`` (pressure head).

    See Also
    --------
    SNES_TransientDarcy : Linear parent solver.
    underworld3.utilities.retention_curves : Van Genuchten and Gardner functions.

    Examples
    --------
    Mixed form (preferred):

    >>> from underworld3.utilities.retention_curves import (
    ...     van_genuchten_theta, van_genuchten_K,
    ... )
    >>> richards = uw.systems.Richards(mesh, psi_Field=psi, v_Field=v)
    >>> richards.constitutive_model = uw.constitutive_models.DarcyFlowModel
    >>> richards.constitutive_model.Parameters.permeability = van_genuchten_K(
    ...     psi.sym[0], Ks=1e-4, alpha=3.35, n=2.0,
    ... )
    >>> richards.water_content = van_genuchten_theta(
    ...     psi.sym[0], theta_r=0.045, theta_s=0.43, alpha=3.35, n=2.0,
    ... )

    Head-based form (backward compatible):

    >>> from underworld3.utilities.retention_curves import van_genuchten_C
    >>> richards.capacity = van_genuchten_C(
    ...     psi.sym[0], theta_r=0.045, theta_s=0.43, alpha=3.35, n=2.0,
    ... )
    """

    @timing.routine_timer_decorator
    def __init__(
        self,
        mesh: uw.discretisation.Mesh,
        psi_Field: Optional[uw.discretisation.MeshVariable] = None,
        v_Field: Optional[uw.discretisation.MeshVariable] = None,
        order: int = 1,
        theta: float = 0.5,
        degree: int = 2,
        verbose=False,
        DuDt=None,
        DFDt=None,
    ):
        super().__init__(
            mesh, psi_Field, v_Field, order, theta, degree, verbose, DuDt, DFDt
        )
        self._capacity = _default_per_length_coefficient(self, "moisture capacity", r"C_\psi")
        self._water_content = None  # None → head-based form; set → mixed form

    @property
    def water_content(self):
        r"""Water content function :math:`\theta(\psi)` for the mixed form.

        When set, the storage term uses
        :math:`(\theta(\psi^{n+1}) - \theta(\psi^n)) / \Delta t`
        instead of :math:`C(\psi) \cdot (\psi^{n+1} - \psi^n) / \Delta t`,
        giving exact mass conservation (Celia et al., 1990).

        The expression should be a SymPy function of ``psi.sym[0]``.
        The Jacobian :math:`\partial\theta/\partial\psi = C(\psi)` is
        computed automatically by PETSc (finite-difference colouring),
        so there is no need to provide :math:`C(\psi)` separately.
        """
        return self._water_content

    @water_content.setter
    def water_content(self, value):
        self._needs_function_rewire = True
        self._water_content = sympy.sympify(value) if value is not None else None

    @property
    def capacity(self):
        r"""Specific moisture capacity :math:`C(\psi) = d\theta/d\psi`.

        Used only when ``water_content`` is None (head-based form).
        Typically a nonlinear SymPy expression depending on ``psi.sym[0]``.
        """
        return self._capacity

    @capacity.setter
    def capacity(self, value):
        self._needs_function_rewire = True
        self._capacity = _per_length_coefficient(self, value, "moisture capacity", r"C_\psi")

    @property
    def psi(self):
        """Alias for ``self.u`` (pressure head)."""
        return self.u

    @property
    def F0(self):
        r"""Pointwise storage + source term.

        Mixed form: :math:`(\theta(\psi^{n+1}) - \theta(\psi^n)) / \Delta t - f`

        Head-based form: :math:`C(\psi) (\psi^{n+1} - \psi^n) / \Delta t - f`
        """
        if self._water_content is not None:
            # Mixed (mass-conservative) form:
            # θ(ψ^{n+1}) is self._water_content (already in terms of psi.sym[0])
            # θ(ψ^n) is water_content with psi.sym[0] → psi_star[0].sym[0]
            psi_sym = self.psi.sym[0]
            psi_star_sym = self.DuDt.psi_star[0].sym[0]
            theta_new = self._water_content
            theta_old = self._water_content.subs(psi_sym, psi_star_sym)
            storage_term = sympy.Matrix([[theta_new - theta_old]]) / self.delta_t
        else:
            # Head-based form (backward compatible)
            storage_term = self.capacity * self.DuDt.bdf() / self.delta_t

        f0 = expression(
            r"f_0(\psi)",
            -self.f + storage_term,
            "Richards storage + source term",
        )
        self._f0 = f0
        return f0


## --------------------------------
## Stokes saddle point solver plus
## ancilliary functions - note that
## we need to update the description
## of the generic saddle pt solver
## to remove the Stokes-specific stuff
## --------------------------------


def _penalty_value(penalty_expression):
    """The penalty as a plain float.

    `expression.sym` is a sympy object, and comparing one to a Python number
    does not reliably return a bool -- a guard written as `sym == 0` let a zero
    penalty through and warned about itself.
    """
    try:
        return float(penalty_expression.sym)
    except (TypeError, ValueError):
        return float("nan")      # symbolic: not a number, so not zero


class SNES_Stokes(_StressHistoryMixin, _ConstitutiveModelStateMixin, SNES_Stokes_SaddlePt):
    r"""
    Stokes equation solver for incompressible viscous flow.

    This class provides functionality for a discrete representation
    of the Stokes flow equations assuming an incompressibility
    (or near-incompressibility) constraint.

    The momentum equation is:

    .. math::

        -\nabla \cdot \left[ \boldsymbol{\tau} - p \mathbf{I} \right] = \mathbf{f}

    with the incompressibility constraint:

    .. math::

        \nabla \cdot \mathbf{u} = 0

    The flux term is a deviatoric stress (:math:`\boldsymbol{\tau}`) related to velocity
    gradients (:math:`\nabla \mathbf{u}`) through a viscosity tensor :math:`\eta`, and a
    volumetric (pressure) part :math:`p`:

    .. math::

        \boldsymbol{\tau} = \eta\left( \nabla \mathbf{u} + \nabla \mathbf{u}^T \right)

    The constraint equation gives incompressible flow by default but can be set
    to any function of the unknown :math:`\mathbf{u}` and :math:`\nabla \cdot \mathbf{u}`.

    Parameters
    ----------
    mesh : uw.discretisation.Mesh
        The computational mesh.
    velocityField : uw.discretisation.MeshVariable, optional
        Pre-existing velocity field. If None, one is created automatically.
    pressureField : uw.discretisation.MeshVariable, optional
        Pre-existing pressure field. If None, one is created automatically.
    degree : int, optional
        Polynomial degree for velocity interpolation. Default is 2.
    p_continuous : bool, optional
        If True (default), pressure is continuous. Set False for discontinuous pressure.
    verbose : bool, optional
        Enable verbose output during solving. Default is False.
    DuDt : SemiLagrangian_DDt or Lagrangian_DDt, optional
        Material derivative operator for velocity (used in derived classes).
    DFDt : SemiLagrangian_DDt or Lagrangian_DDt, optional
        Material derivative operator for flux (used in viscoelastic models).

    Notes
    -----
    **Viscosity model**: The viscosity tensor :math:`\boldsymbol{\eta}` is provided by
    setting the ``constitutive_model`` property to one of the ``uw.constitutive_models``
    classes. It may be constant, spatially varying, non-linear, or anisotropic.

    **Augmented Lagrangian**: Setting ``penalty`` to a non-zero value adds
    :math:`\lambda \nabla \cdot \mathbf{u}` to the weak form, improving convergence
    for incompressible flow (in addition to the constraint equation).

    **Mixed finite elements**: The pressure field interpolation order determines
    the integration order of the mixed method and is typically lower than the
    velocity field order.

    **Viscoelastic models**: For viscoelastic behaviour, the flux term contains
    stress history tracked on a particle swarm. See :class:`SNES_VE_Stokes`.

    See Also
    --------
    SNES_VE_Stokes : Viscoelastic Stokes solver with flux history.
    SNES_NavierStokes : Navier-Stokes solver with inertial terms.
    uw.constitutive_models : Available viscosity models.

    Examples
    --------
    >>> import underworld3 as uw
    >>> mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0,0), maxCoords=(1,1), cellSize=0.1)
    >>> stokes = uw.systems.Stokes(mesh, degree=2)
    >>> stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel()
    >>> stokes.constitutive_model.Parameters.viscosity = 1.0
    >>> stokes.bodyforce = [0, -1]  # gravity
    >>> stokes.solve()
    """
    #: DEVSS lag iterations on a plain Stokes solve: D is lagged data, so it has to
    #: catch up with the strain rate before the added and subtracted terms cancel
    #: (#754). Two passes suffice on a linear problem; the cap bounds a nonlinear one.
    _DEVSS_MAX_LAG_ITERATIONS = 4
    _DEVSS_LAG_TOLERANCE = 1.0e-8


    instances = 0

    def __init__(
        self,
        mesh: uw.discretisation.Mesh,
        velocityField: Optional[uw.discretisation.MeshVariable] = None,
        pressureField: Optional[uw.discretisation.MeshVariable] = None,
        degree: Optional[int] = 2,
        p_continuous: Optional[bool] = True,
        verbose: Optional[bool] = False,
        # Not used in Stokes, but may be used in NS, VE etc
        DuDt: Union[SemiLagrangian_DDt, Lagrangian_DDt] = None,
        DFDt: Union[SemiLagrangian_DDt, Lagrangian_DDt] = None,
    ):
        super().__init__(
            mesh,
            velocityField,
            pressureField,
            degree,
            p_continuous,
            verbose,
            DuDt=DuDt,
            DFDt=DFDt,
        )

        self._degree = degree
        # User-facing operations are matrices / vectors by preference

        self._Estar = None

        # DEVSS (Guenette & Fortin 1995): an artificial viscosity added to the
        # momentum flux on the velocity and subtracted through a projected
        # strain rate, so the velocity always sees an elliptic operator when the
        # stress is elastic and lives in a coarser, discontinuous space. Off
        # unless devss_viscosity is set; see _devss_flux.
        self._devss_viscosity = None
        self._devss_D = None
        self._devss_flat = None
        self._devss_projection = None
        self._penalty = expression(R"\uplambda", 0, "Numerical Penalty")
        # Whether `penalty` still holds its automatic value. An explicit
        # assignment latches this False and the auto default stands down --
        # the same discipline as the tolerance-derived option keys (#477/#483).
        self._penalty_is_automatic = True
        self._constraints = sympy.Matrix((self.div_u,))  # by default, incompressibility constraint

        self._bodyforce = expression(
            Rf"\mathbf{{f}}_0\left( {self.Unknowns.u.symbol} \right)",
            sympy.Matrix([[0] * self.mesh.dim]),
            "Stokes pointwise force term: f_0(u)",
        )

        # this attrib records if we need to setup the problem (again)
        self._needs_function_rewire = True

        self._constitutive_model = None

        # Optional: alternative F1 expression to autodiff for the
        # Jacobian.  When None, autodiff F1 itself (default).  Used for
        # inexact-Newton tricks like a smooth-Jacobian / sharp-residual
        # split at a VEP yield kink.  See ``set_jacobian_F1_source``.
        self._F1_jacobian_source = None

        # Last-seen constitutive effective_order (VE/VEP DDt history
        # ramp-up); solve() re-wires the pointwise functions when it changes.
        self._prev_effective_order = None

        return

    def set_jacobian_F1_source(self, F1_source, linesearch="cp"):
        r"""Override the F1 expression used to build the Jacobian blocks.

        By default, the Stokes Jacobian's uu / up G2, G3 blocks are
        autodiff'd from the residual F1.  Some problems benefit from
        differentiating a *different* but related expression — e.g. a
        smooth (softmin) viscosity formula for the Jacobian while the
        residual F1 keeps a sharp Min, so Newton sees a continuous
        derivative even when the iterate sits exactly on the yield kink.

        Setting ``F1_source`` triggers a JIT recompile (the Jacobian
        symbols change).  Pass ``None`` to revert to autodiff of F1.

        Parameters
        ----------
        F1_source : sympy.Matrix or None
            Alternative expression of the same shape as ``F1.sym``.
        linesearch : str or None, default ``"cp"``
            SNES linesearch type to install when ``F1_source`` is set.
            Defaults to ``"cp"`` (critical-point) because inexact-Newton
            steps don't reliably reduce the residual norm and PETSc's
            default ``bt`` (backtracking) consequently rejects useful
            steps with ``DIVERGED_LINE_SEARCH``.  ``cp`` accepts the
            predicted step at the optimum of the local linearisation and
            converges cleanly on the same problems where ``bt`` flails.
            Set to ``None`` to leave the linesearch type untouched (e.g.
            if you've already configured one via ``petsc_options``).
            Has no effect when ``F1_source is None``.
        """
        self._F1_jacobian_source = F1_source
        self._needs_function_rewire = True
        if F1_source is not None and linesearch is not None:
            self.petsc_options["snes_linesearch_type"] = linesearch

    def add_basal_drag(self, conds, boundary, reference_velocity=None):
        r"""Couple the model to what lies beneath ``boundary`` by a drag
        :math:`-c\,(\mathbf{u} - \mathbf{u}_\mathrm{ref})` per unit area: a
        natural condition :math:`c\,(\mathbf{u} - \mathbf{u}_\mathrm{ref})`.

        The thick form of ``ThinSheet.add_basal_drag``: a thin sheet modelled as
        a thin 3-D layer takes the same line. ``reference_velocity`` is the
        velocity of the substrate (``None``: a fixed base); for a viscous
        substrate of viscosity :math:`\eta_a` and thickness :math:`h_a`,
        :math:`c = \eta_a / h_a`. The drag acts on every component, so the base
        also resists normal motion, which the sheet never has. ``conds`` is the
        drag coefficient :math:`c`."""
        u = self.Unknowns.u.sym
        dim = self.mesh.dim
        if reference_velocity is None:
            reference = sympy.zeros(1, dim)
        elif isinstance(reference_velocity, uw.discretisation.MeshVariable):
            reference = sympy.Matrix(reference_velocity.sym).reshape(1, dim)
        else:
            reference = _nondimensional_row(reference_velocity, dim)
        self.add_natural_bc(conds * (u - reference), boundary)

    def add_basal_traction(self, conds, boundary):
        r"""Apply a traction :math:`\mathbf{t}` (``conds``, force per unit area,
        exerted on the model) on ``boundary``; the thick form of
        ``ThinSheet.add_basal_traction``."""
        dim = self.mesh.dim
        if isinstance(conds, uw.discretisation.MeshVariable):
            row = sympy.Matrix(conds.sym).reshape(1, dim)
            self.add_natural_bc(-row, boundary)
            return
        # Every check, and the row, on each rank, then agreed: a refusal or
        # any other error on one rank is raised on every rank (#1350); a
        # TypeError from the row on one rank alone hung the others.
        from underworld3.cython.generic_solvers import _refuse_on_every_rank
        try:
            row, entries, given_with_units = self._basal_traction_row(conds, boundary, dim)
            error = None
        except Exception as refused:        # agreed below and raised on every rank
            row, error = None, refused
        _refuse_on_every_rank(error)
        from underworld3.function import functions_unit_system as _fus
        if all(given_with_units(c) for c in entries):
            with _fus._internal_resampling():
                self.add_natural_bc(-row, boundary)
        else:
            self.add_natural_bc(-row, boundary)

    def _basal_traction_row(self, conds, boundary, dim):
        """``add_basal_traction`` on this rank: the checks, and the row of the
        natural condition (not collective)."""
        # A traction given with units (or zero, or symbolic) is already in model
        # units here; it is not a plain number of the user's, so it passes the
        # plain-number refusal. A plain nonzero number given by the user still
        # meets it.
        import pint
        from underworld3.function import functions_unit_system as _fus
        if isinstance(conds, sympy.MatrixBase):
            entries = list(conds)
        elif isinstance(conds, (list, tuple)):
            entries = list(conds)
        else:
            entries = [conds]
        def is_quantity(c):
            return isinstance(c, (uw.function.quantities.UWQuantity, pint.Quantity))
        def is_zero(c):
            if isinstance(c, sympy.Basic):
                return c.is_number and bool(c.is_zero)
            try:
                return c == 0
            except Exception:
                return False
        def given_with_units(c):
            # Units, zero, or a symbolic expression (read in model units).
            return (is_quantity(c) or is_zero(c)
                    or (isinstance(c, sympy.Basic) and not c.is_number))
        # a value that is not a real number, a boolean, a string or a float
        # infinity is refused in every model, as in add_condition (#1350)
        from underworld3.cython.generic_solvers import _not_real
        for index, c in enumerate(entries):
            where = f"add_basal_traction on '{boundary}' component {index}"
            if c is None:
                # a traction, as any natural condition, has no free component
                # (#1309); None raised a TypeError that named nothing
                raise ValueError(f"{where}: None is not a traction. A traction has "
                                 f"no free component: give 0.0 for no traction in it.")
            if isinstance(c, np.ndarray) and c.ndim == 0:
                c = c.item()                             # a 0-d array is its number
            if isinstance(c, (bool, np.bool_, str)):
                kind = "a str" if isinstance(c, str) else "a boolean"
                raise ValueError(f"{where}: the value {c!r} is {kind}, not a number.")
            if isinstance(c, (float, np.floating)) and np.isinf(c):
                raise ValueError(f"{where}: the value {c} is not finite.")
            why = _not_real(c)
            if why is not None:
                raise ValueError(f"{where}: the value {c} {why}.")
        if uw.get_default_model().has_units():
            stress = (1 * uw.units("Pa")).dimensionality
            for index, c in enumerate(entries):
                if is_quantity(c):
                    q = uw.function.quantities.from_raw_pint(c) if hasattr(
                        uw.function.quantities, "from_raw_pint") else c
                    pq = q._pint_qty if hasattr(q, "_pint_qty") else q
                    if pq is None or not hasattr(pq, "dimensionality"):
                        raise ValueError(
                            f"add_basal_traction on '{boundary}' component {index}: {c} "
                            f"is a quantity without units in a model with reference "
                            f"quantities. Give it units, e.g. uw.quantity(0.5, \"MPa\").")
                    if pq.dimensionality != stress:
                        raise ValueError(
                            f"add_basal_traction on '{boundary}' component {index}: {c} "
                            f"is not a traction (a stress, Pa).")
                elif not given_with_units(c):
                    raise ValueError(
                        f"add_basal_traction on '{boundary}' component {index}: the plain "
                        f"number {c} in a model with reference quantities is ambiguous. "
                        f"Give it units, e.g. uw.quantity({c}, \"MPa\").")
        if len(entries) != dim:
            # sympy's reshape would refuse it with an error that names neither
            # the call nor the count
            raise ValueError(
                f"add_basal_traction on '{boundary}': {len(entries)} entr"
                f"{'y' if len(entries) == 1 else 'ies'} for a traction on a {dim}-D "
                f"mesh. Give one entry per component, {dim} in all.")
        row = _nondimensional_row(list(entries), dim)
        return row, entries, given_with_units

    # ----- DEVSS: stabilising a discontinuous elastic stress -----

    @property
    def devss_viscosity(self):
        r"""Artificial viscosity :math:`\eta_a` of the DEVSS split, or ``None``.

        With a transported elastic stress the momentum flux is
        :math:`2\eta_{\mathrm{eff}}\dot\varepsilon(\mathbf u) + c\,\sigma^*`, and as the
        Weissenberg number rises the elastic term dominates: the velocity is
        driven by the divergence of a field that is coarser than
        :math:`\dot\varepsilon(\mathbf u)`, discontinuous across elements, and not
        derived from the velocity. The discrete operator loses its viscous
        character and the stress's inter-element jumps force the velocity at
        mesh scale with nothing to damp them -- measured on the viscoelastic
        cylinder with an integration-point stress history, 14% of the stress
        by rms, every step.

        DEVSS (Guenette & Fortin 1995) adds and subtracts a viscous term,

        .. math::
            \mathbf F_1 \mathrel{+}= 2\eta_a\,(\dot\varepsilon(\mathbf u) - \mathbf D),

        with :math:`\mathbf D` the projection of the strain rate onto the
        stress history's space, lagged one step. At convergence the two cancel
        to projection error, so nothing physical is added; but the first term
        is implicit in the velocity and the second is data, so a mesh-scale
        velocity response -- which the projection does not carry -- sees the
        full viscosity :math:`\eta_a` while smooth modes see none. It acts on
        the RESPONSE to the discontinuous stress, not on the stress, so the
        history keeps everything it carries. A natural value for our
        discretised Maxwell element is the viscosity the time discretisation
        removed, :math:`\eta - \eta_{\mathrm{eff}}`.
        """
        return self._devss_viscosity

    @devss_viscosity.setter
    def devss_viscosity(self, value):
        self._devss_viscosity = value
        # The flux expression changes: the compiled functions must be rewired.
        self._needs_function_rewire = True
        cm = getattr(self, "_constitutive_model", None)
        if cm is not None:
            cm._solver_is_setup = False

    def _devss_space(self):
        """Build the projected strain rate and its projection on first use, in
        the stress history's space (degree u-1, continuous)."""
        if self._devss_D is not None:
            return
        dim = self.mesh.dim
        columns = [(i, j) for i in range(dim) for j in range(i, dim)]
        self._devss_columns = columns
        self._devss_D = uw.discretisation.MeshVariable(
            f"devss_D_{self.instance_number}", self.mesh, (dim, dim),
            vtype=uw.VarType.SYM_TENSOR, degree=self.u.degree - 1, continuous=True,
            varsymbol=rf"{{\mathbf{{D}}_{{{self.instance_number}}}}}")
        self._devss_flat = uw.discretisation.MeshVariable(
            f"devss_flat_{self.instance_number}", self.mesh, (1, len(columns)),
            vtype=uw.VarType.MATRIX, degree=self.u.degree - 1, continuous=True)
        self._devss_projection = SNES_MultiComponent_Projection(
            self.mesh, u_Field=self._devss_flat, n_components=len(columns),
            verbose=self.verbose)
        self._devss_projection.smoothing = 0.0

    def _devss_flux(self):
        """The DEVSS term of the momentum flux, or a zero matrix when off."""
        dim = self.mesh.dim
        if self._devss_viscosity is None:
            return sympy.zeros(dim, dim)
        self._devss_space()
        return 2 * self._devss_viscosity * (
            sympy.Matrix(self.strainrate) - sympy.Matrix(self._devss_D.sym))

    def _devss_refresh(self, verbose=False):
        """Lag the projected strain rate: D <- projection of strain(u) now."""
        if self._devss_viscosity is None:
            return
        self._devss_space()
        E = sympy.Matrix(self.strainrate)
        self._devss_projection.uw_function = sympy.Matrix(
            [[E[i, j] for (i, j) in self._devss_columns]])
        self._devss_projection.solve(verbose=verbose)
        for k, (i, j) in enumerate(self._devss_columns):
            values = self._devss_flat.array[:, 0, k]
            self._devss_D.array[:, i, j] = values
            if i != j:
                self._devss_D.array[:, j, i] = values

    @timing.routine_timer_decorator
    @memprobe.instrument("Stokes.solve")
    def solve(
        self,
        zero_init_guess: bool = None,
        timestep: float = None,
        time=None,
        _force_setup: bool = False,
        verbose: bool = False,
        debug: bool = False,
        debug_name: str = None,
        evalf=False,
        order=None,
        picard: int = 0,
        divergence_retries: int = 0,
        _skip_stress_history: bool = False,
        homotopy: bool = False,
        homotopy_options: dict = None,
    ):
        """Solve the Stokes system, with optional viscoelastic stress history.

        When a constitutive model with stress history is active (DFDt is not None),
        the solve includes pre/post hooks for advecting stress history, updating
        BDF coefficients, and projecting the actual stress after the solve.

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
        timestep : float, optional
            Advection timestep. Required when stress history is active.
        time : float or Quantity, optional
            Physical time for this solve, set as PETSc's time on the solver's
            DM. This is distinct from the viscoelastic integration
            ``timestep``. Expressions written with ``mesh.t`` do not follow
            it: ``mesh.t`` carries the model clock
            (``uw.get_default_model().tracker.time``), in source terms and
            in essential conditions alike (#410). Set the clock.
        _force_setup : bool
            Force rebuild of pointwise functions.
        verbose : bool
            Enable verbose output.
        evalf : bool
            Force numerical evaluation during history updates.
        order : int, optional
            Override the VE time integration order.
        picard : int, default=0
            Number of Picard iterations before switching to Newton.
            Picard uses a simplified Jacobian and can help convergence
            for strongly nonlinear problems like VEP at yield onset.
        divergence_retries : int, default=0
            If SNES returns a DIVERGED reason after the main solve, re-call
            the underlying Newton up to this many times with a warm start
            (``zero_init_guess=False``) to try to rescue. Each retry uses
            the just-computed iterate plus the freshly-advected stress
            history, which is often enough for VEP at yield onset (Min/softmin
            kinks) to step off a bad Newton iterate. ``0`` preserves legacy
            behaviour (divergence is terminal). Typical useful value is 1.
            Only applies in the VE/VEP branch (``DFDt is not None``).
        homotopy : bool or "rate_strengthening", default=False
            Solve a yielding model as a sequence of warm-started solves instead of
            one. ``True`` marches the **yield homotopy** — the model's
            δ-parameterised yield law is sharpened toward the exact ``Min`` —
            and requires ``constitutive_model.supports_yield_homotopy``.
            ``"rate_strengthening"`` ladders the model's declared
            ``Parameters.plastic_rate_strengthening`` from the viscous limit down
            to the problem as stated (``m = 1``). Any other value raises. Returns
            the march summary instead of ``None``.
        homotopy_options : dict, optional
            March settings for
            :func:`~underworld3.systems.yield_continuation.yield_continuation`
            (``delta0``, ``down``, ``dmin``, ``entry_maxit``, ``step_maxit``,
            ``retries``) or
            :func:`~underworld3.systems.yield_continuation.rate_strengthening_continuation`.
            All defaulted.
        """

        from underworld3.cython.generic_solvers import _check_homotopy_value
        _check_homotopy_value(homotopy)
        if homotopy:
            # Each δ-step re-enters this method with homotopy=False, so per-solve
            # arguments are forwarded to EVERY step of the march rather than dropped.
            inner = {}
            for name, value in (("timestep", timestep), ("evalf", evalf),
                                ("order", order), ("debug", debug),
                                ("debug_name", debug_name),
                                ("divergence_retries", divergence_retries)):
                if value:
                    inner[name] = value
            # The march owns these: it sets the cold/warm decision per step (Layer 1)
            # and its own per-step iteration budget, so accepting a contradicting
            # value silently would be worse than saying so.
            if zero_init_guess is not None:
                raise ValueError(
                    "solve(homotopy=True) chooses cold-vs-warm for each step of the "
                    "march itself; do not also pass zero_init_guess."
                )
            if picard:
                raise ValueError(
                    "solve(homotopy=True) manages its own warm-up; do not also pass "
                    "picard. Use homotopy_options={'entry_maxit': ...} to size the "
                    "first solve."
                )
            if homotopy == "rate_strengthening":
                from underworld3.systems.yield_continuation import rate_strengthening_continuation
                options = dict(homotopy_options or {})
                options.setdefault("verbose", verbose)
                options.setdefault("solve_kwargs", inner)
                return rate_strengthening_continuation(self, **options)
            return self._solve_yield_homotopy(
                homotopy_options, verbose=verbose, solve_kwargs=inner
            )

        # A constitutive model that needs a field solved with the flow (a
        # Micromorphic yield-law regularisation) asks for it; it must be part of
        # the DM before setup.
        self._register_model_coupled_fields()

        # The penalty enters the compiled weak form, so it must be decided
        # BEFORE setup -- and it depends on which velocity preconditioner
        # will be used, which is only certain afterwards. Bet here; the
        # bet is confirmed after setup, on either path.
        self._apply_automatic_penalty()

        # A solver that takes several passes over the momentum equation drives
        # the stress history itself, once per step, and asks to be left alone.
        has_stress_history = self.Unknowns.DFDt is not None and not _skip_stress_history

        if has_stress_history:
            if timestep is None:
                raise ValueError(
                    "timestep is required for viscoelastic solve. "
                    "Call stokes.solve(timestep=dt)"
                )

            self._stress_history_prepare(timestep, _force_setup=_force_setup)

            if order is None or order > self._order:
                order = self._order

            # Through _build, which destroys the old SNES before it makes a new one;
            # the setup run here before left it alive, a whole SNES per rebuild (#1026).
            self._build(verbose)

            self._stress_history_advance(timestep, verbose=verbose, evalf=evalf)

            # 2. SOLVE
            if uw.mpi.rank == 0 and verbose:
                print(f"Stokes solver - solve", flush=True)

            super().solve(
                zero_init_guess,
                _force_setup=_force_setup,
                verbose=verbose,
                picard=picard,
                time=time,
                divergence_retries=divergence_retries,
            )

            # 3. PROJECT actual stress and SHIFT history
            if uw.mpi.rank == 0 and verbose:
                print(f"Stokes solver - store stress and shift history", flush=True)

            self._stress_history_post_solve(timestep, verbose=verbose, evalf=evalf)
            # After the solve, as on the plain path: before it the split is not set
            # up and has no velocity block to inspect (#827).
            self._check_velocity_preconditioner()

        else:
            # Plain Stokes — no stress history
            super().solve(
                zero_init_guess,
                _force_setup=_force_setup,
                verbose=verbose,
                picard=picard,
                time=time,
                divergence_retries=divergence_retries,
            )
            # DEVSS adds 2 eta_a (E - D) and relies on D tracking E for the pair to
            # cancel, leaving only the unrepresentable part of the strain rate. The
            # catch-up lived ONLY in the stress-history post-solve, so a plain Stokes
            # solve never refreshed D: the term stayed a bare 2 eta_a E and the run
            # silently used eta + eta_a, forever (#754).
            #
            # Refreshing after the solve is not enough on its own: D starts at zero, so
            # the FIRST solve is still wrong and only a second call would be right. A
            # steady problem is solved once. So lag-iterate here — refresh D from the
            # velocity just found and solve again — until the pair has settled. On a
            # time-stepping viscoelastic run the same catch-up happens across steps and
            # this loop exits after its check solve.
            # A composed solver (Navier-Stokes) makes several passes through here
            # per step and refreshes D itself in its post-solve; the lag loop
            # here is for the single-pass solve.
            if self._devss_viscosity is not None and not _skip_stress_history:
                for _ in range(self._DEVSS_MAX_LAG_ITERATIONS):
                    before = np.array(self._devss_D.array, copy=True)
                    self._devss_refresh(verbose=verbose)
                    # the exit test is collective: every rank must take the same
                    # number of solves, and a rank may hold no dofs at all
                    D = np.asarray(self._devss_D.array)
                    moved = float(np.abs(D - before).max()) if D.size else 0.0
                    scale = float(np.abs(D).max()) if D.size else 0.0
                    moved = uw.mpi.comm.allreduce(moved, op=uw.MPI.MAX)
                    scale = max(uw.mpi.comm.allreduce(scale, op=uw.MPI.MAX), 1.0e-30)
                    super().solve(
                        zero_init_guess=False,
                        _force_setup=False,
                        verbose=verbose,
                        picard=picard,
                        time=time,
                        divergence_retries=divergence_retries,
                    )
                    if moved <= self._DEVSS_LAG_TOLERANCE * scale:
                        break
            # Confirm the preconditioner the automatic penalty was chosen for.
            self._check_velocity_preconditioner()

        # The pressure error the linear solve left: estimated, kept on the solver
        # and its solve report, and warned about when large (#1448).
        from underworld3.utilities.pressure_error import report_pressure_error
        report_pressure_error(self)

    # Whether to estimate the pressure error after each solve (#1448), and what the
    # last estimate found. The estimate owns no solver, variable or option.
    check_pressure_error = True
    pressure_error_estimate = None
    pressure_error_relative_to = None
    pressure_error_skipped = None
    _pressure_error_mass = None
    _pressure_error_warned_at = None
    _pressure_error_failure_said = False

    # What this Stokes solver was given, by the name it was given under. The
    # residual shows the assembled product; this shows the name to change, so
    # a buoyancy written as ``-rho0 * alpha * g * T * rhat`` appears under
    # ``bodyforce`` rather than only as the coefficient it collapsed to.
    _solver_terms = (
        ("bodyforce", "body force per unit volume; F0 is its negative"),
        ("penalty", "augmented-Lagrangian grad-div penalty (0 = off)"),
    )

    # =========================================================================
    # PETSc Residual Templates
    # These define the weak form terms assembled by PETSc's finite element system.
    # F0/F1 are velocity equation terms, PF0 is the pressure/continuity equation.
    # =========================================================================

    F0 = Template(
        r"\mathbf{f}_0\left( \mathbf{u} \right)",
        lambda self: -self.bodyforce.sym,
        r"""Velocity equation body force term (pointwise).

        The $\mathbf{f}_0$ term represents external body forces acting on the
        fluid, typically gravity. This is the negative of the ``bodyforce`` parameter.
        """,
    )

    # F1 below adds the coupled fields' momentum flux (add_coupled_field)
    _F1_carries_coupled_momentum_flux = True

    F1 = Template(
        r"\mathbf{F}_1\left( \mathbf{u} \right)",
        lambda self: self._flux_closure(self.stress_deviator),
        r"""Velocity equation flux/stress term (pointwise).

        The $\mathbf{F}_1$ tensor represents the stress response of the fluid,
        combining deviatoric stress $\boldsymbol{\tau}$, pressure $p$,
        and the **viscosity-scaled** augmented-Lagrangian penalty term
        $\lambda\,\mu\,(\nabla\cdot\mathbf{u})\,\mathbf{I}$ for weak
        incompressibility. The penalty is multiplied by the local viscosity
        $\mu$ (``constitutive_model.K``) so that, under spatially-variable
        viscosity, the ratio penalty/$\mu$ stays uniform — a bare constant
        would over-stiffen low-viscosity regions and lock the velocity there.
        Fields solved with the flow (``add_coupled_field``) may add a stress of
        their own here, e.g. the skew stress of a Cosserat continuum.
        """,
    )

    PF0 = Template(
        r"\mathbf{h}_0\left( \mathbf{p} \right)",
        lambda self: sympy.Matrix((self.constraints)),
        r"""Pressure equation constraint term (continuity).

        The $h_0$ term enforces the incompressibility constraint
        $\nabla \cdot \mathbf{u} = 0$. Additional constraints can be
        added via ``add_condition()``.
        """,
    )

    # deprecated
    @timing.routine_timer_decorator
    def stokes_problem_description(self):
        """Build residual terms for Stokes FEM assembly (deprecated)."""
        # f0 residual term
        self._u_f0 = self.F0.sym

        # f1 residual term
        self._u_f1 = self.F1.sym

        # p0 residual term
        self._p_f0 = self.PF0.sym

        return

    @property
    def strainrate(self):
        r"""Symmetric strain rate tensor from velocity gradients.

        The strain rate tensor :math:`\dot{\varepsilon}` is computed as:

        .. math::
            \dot{\varepsilon}_{ij} = \frac{1}{2}\left(\frac{\partial u_i}{\partial x_j}
            + \frac{\partial u_j}{\partial x_i}\right)

        Returns
        -------
        sympy.Matrix
            Symmetric tensor of shape ``(dim, dim)`` where ``dim`` is the
            mesh dimensionality.

        See Also
        --------
        strainrate_1d : Voigt notation (vector) form.
        stress_deviator : Deviatoric stress computed from strain rate.
        """
        return sympy.Matrix(self.mesh.vector.strain_tensor(self.Unknowns.u.sym))

    @property
    def strainrate_1d(self):
        r"""Strain rate in Voigt notation (vector form).

        Converts the symmetric strain rate tensor to Voigt notation for
        use in constitutive model calculations. In 2D, returns a 3-component
        vector; in 3D, a 6-component vector.

        Returns
        -------
        sympy.Matrix
            Strain rate in Voigt notation.

        See Also
        --------
        strainrate : Full tensor form.
        """
        return uw.maths.tensor.rank2_to_voigt(self.strainrate, self.mesh.dim)

    @property
    def strainrate_star_1d(self):
        r"""Historical strain rate in Voigt notation (for viscoelastic models).

        Used in viscoelastic formulations where the stress depends on
        both current and historical strain rates.

        Returns
        -------
        sympy.Matrix
            Historical strain rate in Voigt notation.

        See Also
        --------
        strainrate_1d : Current strain rate.
        """
        return uw.maths.tensor.rank2_to_voigt(self.strainrate_star, self.mesh.dim)

    @property
    def stress_deviator(self):
        r"""Deviatoric stress tensor from the constitutive model.

        The deviatoric stress :math:`\boldsymbol{\tau}` is the traceless part
        of the stress tensor, computed by the constitutive model from the
        strain rate:

        .. math::
            \boldsymbol{\tau} = \boldsymbol{\eta} : \dot{\boldsymbol{\varepsilon}}

        For a Newtonian fluid: :math:`\boldsymbol{\tau} = 2\eta\dot{\boldsymbol{\varepsilon}}`

        Returns
        -------
        sympy.Matrix
            Deviatoric stress tensor of shape ``(dim, dim)``.

        See Also
        --------
        stress : Total stress (deviatoric + pressure).
        constitutive_model : Provides the viscosity relationship.
        """
        return self.constitutive_model.flux

    @property
    def stress_deviator_1d(self):
        r"""Deviatoric stress in Voigt notation.

        Returns
        -------
        sympy.Matrix
            Deviatoric stress in Voigt notation.

        See Also
        --------
        stress_deviator : Full tensor form.
        """
        return uw.maths.tensor.rank2_to_voigt(self.stress_deviator, self.mesh.dim)

    @property
    def stress(self):
        r"""Total Cauchy stress tensor.

        The total stress combines the deviatoric stress, the pressure, and the
        grad-div penalty:

        .. math::
            \boldsymbol{\sigma} = \boldsymbol{\tau}
                - \left( p - \lambda\mu\,\nabla\cdot\mathbf{u} \right)\mathbf{I}

        where :math:`\boldsymbol{\tau}` is the deviatoric stress and :math:`p`
        is the pressure (positive in compression).

        **Why the penalty lives here.** When :attr:`penalty` is non-zero the
        solved ``p`` is the Lagrange multiplier, and the mechanical pressure is
        :math:`p - \lambda\mu\,\nabla\cdot\mathbf{u}`. The term used to be
        added to :math:`\mathbf{F}_1` at assembly instead, *outside* the stress
        definition — so the operator being solved carried it while every
        recovered quantity did not, and each consumer had to remember to correct
        by hand. Measured cost of that split: the spherical dynamic topography
        recovered from the rotated free-slip reaction was 28% low
        (0.3021 against 0.4192), because :func:`boundary_normal_traction` builds
        :math:`\sigma_{nn}` from a stress that omitted a term the operator
        included.

        The term is **isotropic**, so it belongs in the total stress and not in
        :attr:`stress_deviator` — which is also why the viscoelastic history,
        which tracks the deviator through ``constitutive_model.flux``, correctly
        does not see it.

        Returns
        -------
        sympy.Matrix
            Total stress tensor of shape ``(dim, dim)``.

        See Also
        --------
        stress_deviator : Deviatoric (traceless) part, penalty-free.
        penalty : The augmentation, and its effect on the recovered pressure.
        """
        return self._stress_from_deviator(self.stress_deviator)

    def _grad_div_coefficient(self):
        """The coefficient of the grad-div penalty term in the momentum flux,
        :math:`\lambda\mu` (the penalty is scaled by the viscosity). The flux and
        the pressure-error estimate both read it."""
        return self.penalty * self.constitutive_model.K

    def _stress_from_deviator(self, tau):
        """The total stress built on a deviatoric stress ``tau``: less the
        mechanical pressure, which carries the grad-div penalty."""
        mechanical_pressure = (
            self.p.sym[0]
            - self._grad_div_coefficient() * self.div_u
        )
        return sympy.Matrix(tau) - sympy.eye(self.mesh.dim) * mechanical_pressure

    def _flux_closure(self, tau):
        """The momentum flux built on a deviatoric stress: the total stress
        plus the DEVSS term, plus the stress of any field solved with the flow
        (``add_coupled_field``'s ``momentum_flux``). ``F1`` is this applied to
        the constitutive model's flux; the Newton tangent applies it to the
        model's tangent flux (``flux_jacobian``), so those terms stay in the
        tangent."""
        flux = self._stress_from_deviator(tau) + self._devss_flux()
        if self._coupled_fields:
            flux = flux + self._coupled_momentum_flux()
        return flux

    @property
    def stress_1d(self):
        r"""Total stress in Voigt notation.

        Returns
        -------
        sympy.Matrix
            Total stress in Voigt notation.

        See Also
        --------
        stress : Full tensor form.
        """
        return uw.maths.tensor.rank2_to_voigt(self.stress, self.mesh.dim)

    @property
    def div_u(self):
        r"""Velocity divergence.

        For incompressible flow, this should be zero:

        .. math::
            \nabla \cdot \mathbf{u} = 0

        Returns
        -------
        sympy.Expr
            Scalar divergence expression.

        Notes
        -----
        Non-zero divergence indicates compressibility or mass sources/sinks.
        """
        return self.mesh.vector.divergence(self.Unknowns.u.sym)

    @property
    def constraints(self):
        r"""Constraint equation for the saddle-point system.

        By default, this is the incompressibility constraint
        :math:`\nabla \cdot \mathbf{u} = 0`. Can be modified for
        compressible or other constrained formulations.

        A constraint that depends on the pressure, such as the compressible
        :math:`\nabla\cdot\mathbf u + p/\kappa = 0` of a mixed elasticity problem
        (:math:`\kappa` a bulk modulus), gets its pressure tangent in the Newton
        Jacobian, :math:`\partial h_0/\partial p` and, if it reads the pressure
        gradient, :math:`\partial h_0/\partial\nabla p`. The pressure
        preconditioner gains :math:`|\partial h_0/\partial p|`, so a linear
        compressible problem converges in one Newton step, with the row written
        in either sign. With a nonzero :attr:`penalty`, write the constraint in
        the mechanical pressure, :math:`p - \lambda\mu\nabla\cdot\mathbf u`,
        which is the pressure the stress carries. Under the Picard tangent
        (``consistent_jacobian=False``) write the pressure bare, not inside a
        ``uw.expression``: a named expression is frozen in that tangent, so its
        pressure dependence is not seen and the term is not assembled.
        Assigning a new constraint rebuilds the forms, after a solve as before
        one.

        Returns
        -------
        sympy.Expr
            Constraint expression.
        """
        return self._constraints

    @constraints.setter
    def constraints(self, constraints_matrix):
        """Set the constraint equation (e.g., incompressibility)."""
        # the constraint is compiled into the residual and the tangent: a new
        # one rebuilds them (``_is_setup`` alone was read by nothing, and a solve
        # after the assignment kept the old constraint). An adjoint installed for
        # the old constraint is no longer about the state the forward solve left:
        # the next adjoint needs a forward solve first.
        self._needs_function_rewire = True
        self._adjoint_kernel_installed = False
        self._is_setup = False
        symval = sympify(constraints_matrix)
        self._constraints = symval

    @property
    def bodyforce(self):
        r"""Body force vector (source term).

        The volumetric body force :math:`\mathbf{f}` appears on the
        right-hand side of the momentum equation:

        .. math::
            -\nabla \cdot \boldsymbol{\sigma} = \mathbf{f}

        Common examples include gravity (:math:`\rho\mathbf{g}`) or
        buoyancy forces.

        Returns
        -------
        UWexpression
            Body force vector expression.
        """
        return self._bodyforce

    @bodyforce.setter
    def bodyforce(self, value):
        """Set the body force vector (e.g., gravity, buoyancy)."""
        from underworld3.function import functions_unit_system as _fus

        if isinstance(value, uw.function.expressions.UWexpression):
            _refuse_a_body_force_of_another_dimension(value)
            # A function of a dimensional argument (sin(pi*x) with x a length)
            # is refused here, as for a constitutive parameter; the solve
            # checks again, for a value reassigned inside it later.
            _fus._refuse_dimensional_function_argument(value, where="'bodyforce'")
            self._needs_function_rewire = True
            self._bodyforce.sym = value.sym
        else:
            # Convert UWQuantity components to their NON-DIMENSIONAL value before
            # Matrix creation — the body force feeds the non-dimensional solver
            # (see the ND<->units boundary contract / #282). The component may be
            # symbolic (e.g. a buoyancy ρα g (T − T_ref) carries the T field), so
            # non_dimensionalise yields a (1×1) array/Matrix whose element we
            # extract. (The previous code called item._sympify_(), which does not
            # exist on UWQuantity; _sympy_ raises on a dimensional quantity.)
            converted_value = []
            for item in value:
                # a raw pint quantity is taken as a uw.quantity is (#1306)
                item = uw.function.quantities.from_raw_pint(item)
                _refuse_a_body_force_of_another_dimension(item)
                _refuse_a_plain_body_force(item, self.Unknowns.u)
                if isinstance(item, uw.function.quantities.UWQuantity):
                    nd = uw.non_dimensionalise(item)
                    sympified = nd.magnitude if hasattr(nd, "magnitude") else nd
                    # If the non-dimensional value is a 1x1 array/Matrix, extract
                    # the scalar element.
                    if hasattr(sympified, "shape") and tuple(sympified.shape) == (1, 1):
                        converted_value.append(sympified[0, 0])
                    else:
                        converted_value.append(sympified)
                else:
                    converted_value.append(item)
            converted = sympy.Matrix(converted_value)
            _fus._refuse_dimensional_function_argument(converted, where="'bodyforce'")
            self._needs_function_rewire = True
            self._bodyforce.sym = converted

    def set_pressure_gauge(self, boundary, reference=0.0):
        r"""Pin the pressure gauge by removing the surface-mean pressure each iteration.

        On enclosed / all-Dirichlet-velocity problems the pressure is determined
        only up to an additive constant (a constant null space). This registers a
        per-iteration callback (see :meth:`add_update_callback`) that subtracts the
        mean pressure over ``boundary`` from the whole pressure field at every
        nonlinear iteration, fixing a *specific, physical* gauge:

        .. math:: \frac{1}{|\Gamma|}\int_\Gamma p \, dS = \texttt{reference}

        e.g. ``stokes.set_pressure_gauge("Top")`` makes the mean pressure on the
        top surface zero. This is an alternative (or complement) to a constant
        pressure null space when you want the gauge tied to a surface rather than
        to an arbitrary constant chosen by the solver.

        Parameters
        ----------
        boundary : str
            Mesh boundary label over which the mean pressure is fixed.
        reference : float, default 0.0
            Target mean pressure on ``boundary``, in the model (non-dimensional)
            frame.

        Returns
        -------
        the registered callback (so it can be identified/removed later).

        Notes
        -----
        For **pressure-dependent plasticity** (e.g. Drucker-Prager,
        :math:`\sigma_y = C + p\sin\varphi`) a pressure gauge is
        counter-productive: shifting the pressure moves the yield surface at
        every iteration and the nonlinear solve oscillates instead of
        converging. The pressure level there is physical, not a free gauge —
        set the level through the boundary conditions instead.
        """
        p = self.Unknowns.p
        area = uw.maths.BdIntegral(self.mesh, 1.0, boundary).evaluate()
        p_surface_integral = uw.maths.BdIntegral(self.mesh, p.sym[0, 0], boundary)

        def _pressure_gauge(solver, iteration):
            mean = p_surface_integral.evaluate() / area
            # This callback fires inside the SNES non-dimensionalisation
            # cordon, where p.data holds non-dimensional values. Under an
            # active units model the boundary integral is a dimensional
            # quantity, so take its non-dimensional value before applying
            # the shift (issue #271).
            if isinstance(mean, uw.function.quantities.UWQuantity):
                mean = mean.data
            p.data[...] -= (mean - reference)

        return self.add_update_callback(_pressure_gauge)

    @property
    def saddle_preconditioner(self):
        r"""Pressure Schur-complement preconditioner — **usually leave unset**.

        Approximates the Schur complement
        :math:`\mathbf{S} \approx \mathbf{B}\mathbf{A}^{-1}\mathbf{B}^T \sim 1/\eta`
        (inverse viscosity). When this is unset (the default, ``None``) the solver
        automatically uses :math:`1/\eta = 1/`\ ``constitutive_model.K`` — the
        correct local-viscosity scaling for any constitutive model. Setting it
        explicitly to ``1/viscosity`` is therefore **redundant** (and only a chance
        to supply an inconsistent viscosity); just leave it at the default.

        Returns
        -------
        sympy.Expr or None
            Preconditioner expression, or ``None`` to use the automatic
            ``1/constitutive_model.K``.

        Notes
        -----
        This is an **advanced override**, useful only when the automatic
        ``1/K`` is not the right Schur scaling — e.g. an anisotropic/tensorial
        ``K``, or deliberate preconditioner tuning. (``Stokes_Constrained`` builds
        its Schur preconditioner automatically and does not expose this property.)

        With a constraint that depends on the pressure (see :attr:`constraints`)
        the pressure block of the preconditioner is this term plus
        :math:`|\partial h_0/\partial p|`, the Schur complement's compressible
        part, whether this term is set or automatic.
        """
        return self._saddle_preconditioner

    @saddle_preconditioner.setter
    def saddle_preconditioner(self, value):
        """Set the Schur complement preconditioner."""
        self._needs_function_rewire = True
        symval = sympify(value)
        self._saddle_preconditioner = symval

    @property
    def penalty(self):
        r"""Augmented Lagrangian penalty parameter (dimensionless, viscosity-scaled).

        The penalty adds a **viscosity-weighted** grad-div term to the weak form
        that penalizes non-zero divergence:

        .. math::
            \lambda \int \mu\,(\nabla \cdot \mathbf{u})(\nabla \cdot \mathbf{v}) \, dV

        where :math:`\mu` is the local viscosity (``constitutive_model.K``). The
        :math:`\mu`-weighting keeps the effective penalty proportional to the
        local stress scale, so the ratio penalty/:math:`\mu` is uniform across a
        spatially-variable viscosity field. (A bare *constant* penalty would be
        huge relative to the stress in low-:math:`\mu` regions and negligible in
        high-:math:`\mu` regions — over-stiffening the former into velocity
        locking. See the design note ``CONSTRAINED_FREESLIP_MULTIPLIER``.) So the
        parameter here is a **dimensionless** base of :math:`O(1)`.

        Returns
        -------
        UWexpression
            Dimensionless augmented-Lagrangian penalty base (typically :math:`O(1)`).

        Notes
        -----
        Set to zero (the default) for a standard saddle-point Stokes solve; the
        ``saddle_preconditioner`` already conditions the pressure Schur, so the
        penalty is usually unnecessary for convergence.

        **Pressure correction.** This term is part of the *operator*, so when it
        is non-zero the recovered pressure ``p`` is the Lagrange multiplier, not
        the mechanical pressure. The total isotropic stress is
        :math:`-p + \lambda\,\mu\,(\nabla\cdot\mathbf{u})`, so the mechanical
        pressure is

        .. math::
            p_\text{mech} = p - \lambda\,\mu\,(\nabla\cdot\mathbf{u}).

        At convergence :math:`\nabla\cdot\mathbf{u}\to 0` so the two agree, but
        *pointwise* they differ by the penalty term (≈ a couple of percent of
        :math:`|p|` at :math:`\lambda=O(1)`). For a pressure-dependent
        constitutive law (yield, density, rheology), use :math:`p_\text{mech}`;
        for visualisation or weak pressure dependence the raw ``p`` is adequate.

        References
        ----------
        Glowinski, R., & Le Tallec, P. (1989). *Augmented Lagrangian and
        Operator-Splitting Methods in Nonlinear Mechanics*. SIAM.
        https://doi.org/10.1137/1.9781611970838
        """
        return self._penalty

    @penalty.setter
    def penalty(self, value):
        """Set the augmented Lagrangian penalty parameter."""
        self._needs_function_rewire = True
        self._penalty_is_automatic = False
        self._penalty.sym = value

    #: Default grad-div augmentation, applied unless ``penalty`` is set.
    #:
    #: Measured on SolCx (eta 1e6, P2-P0disc, 2592 cells, #625): under the
    #: custom-P multigrid this improves every axis at once -- 21% faster, Schur
    #: count per application 59 -> 18, total velocity iterations 546 -> 270 --
    #: because FMG absorbs the augmentation (8.8 -> 13.5 iterations per
    #: application). Under GAMG the same value makes the solve SLOWER
    #: (15.5 -> 20.7 s): augmentation is exactly what drives GAMG into its
    #: iteration cap.
    #:
    #: It is applied **unconditionally** all the same, and deliberately. Making
    #: it depend on the preconditioner was tried and rejected: a preconditioner
    #: must change the path to the solution, not the solution, and three tests
    #: (``test_1017``, ``test_0835``, ``test_0836``) assert exactly that by
    #: comparing FMG and GAMG answers to 1e-4. Selecting an operator term from
    #: the solver broke them, by 5.1e-4 to 1.4e-3. So the penalty is a
    #: discretisation choice, and the GAMG fallback is made loud instead --
    #: which is the real defect, since that fallback is silent on any mesh
    #: without a hierarchy.
    #:
    #: The accuracy cost is a consistent perturbation rather than a changed
    #: answer: same convergence rate, and the gap to the unaugmented solution
    #: shrinks under refinement (1.102 -> 1.087 -> 1.066 over three levels).
    #: UW3's penalty is grad-div, not a true augmented Lagrangian -- div(P2) is
    #: not inside P0, so the term does not vanish at the discrete solution --
    #: but it converges away. ``penalty = 0`` restores the unaugmented operator.
    #:
    #: **Held at 0, but no longer because of #633.** That issue turned out to be
    #: the recovery operator, not the penalty: the 3-D P2 TRIANGLE de-smearing
    #: mass has vertex rows summing to exactly zero, and ``mass="auto"`` now
    #: picks the monotone P1-projected recovery instead. The topography
    #: objection is gone.
    #:
    #: It stays at 0 because of the GAMG cost above, which is far worse than
    #: #625 recorded. Flipping it to 10 was tried and reverted: three tier-A/B
    #: tests failed (``test_0112`` swarm, ``test_1060`` Nitsche free-slip leak
    #: 1.234e-4 against a 1e-4 bound, ``test_1061`` topography correlation
    #: 0.979 against 0.99) and the same three ran **8.3x slower** -- 9.27 s to
    #: 76.92 s, warm JIT cache both ways. The 21% FMG win needs a hierarchy;
    #: without ``refinement>=1`` the velocity block falls back to GAMG, which
    #: is the default path and the one that pays. A default has to serve the
    #: default.
    #:
    #: Set ``penalty = 10`` explicitly on a solver that has an FMG hierarchy.
    #: Note it also perturbs a Nitsche free-slip constraint, whose leak bound
    #: is not slack enough to absorb it.
    DEFAULT_PENALTY = 0.0


    def _apply_automatic_penalty(self):
        """Install :attr:`DEFAULT_PENALTY`, unless the user set one."""
        if not self._penalty_is_automatic:
            return
        if not _penalty_value(self._penalty) == self.DEFAULT_PENALTY:
            self._needs_function_rewire = True
            self._penalty.sym = self.DEFAULT_PENALTY
        # Assigned through the expression, so the latch is untouched and the
        # value stays automatic.

    def _record_pc_fallback(self, site, *, requested, installed, reason, detail=""):
        """Record one preconditioner fallback / degrade / guard-skip decision.

        This mirrors the generic SNES fallback recorder for Python-side Stokes
        preconditioner checks. The record is written explicitly rather than
        inferred from PETSc options or timings.
        """
        if not hasattr(self, "_pc_fallbacks"):
            self._pc_fallbacks = {}

        self._pc_fallbacks[site] = dict(
            requested=requested,
            installed=installed,
            reason=reason,
            detail=detail,
        )

    @property
    def pc_fallbacks(self):
        """Preconditioner fallback records for the current solver state."""
        if not hasattr(self, "_pc_fallbacks"):
            self._pc_fallbacks = {}
        return self._pc_fallbacks

    def _register_model_coupled_fields(self):
        """Register the coupled fields the constitutive model asks for
        (``Constitutive_Model._coupled_field_requests``) that are not yet on this
        solver. Idempotent: a field already registered is left alone, so this runs
        before every solve. Coupled problems are Newton only (with the automatic cold
        Picard warm-up), so an explicit frozen tangent is refused."""
        cm = getattr(self, "_constitutive_model", None)
        requests = (cm._coupled_field_requests()
                    if cm is not None and hasattr(cm, "_coupled_field_requests") else [])
        # The fields registered for the model are tracked so a regularisation that
        # is replaced or removed takes its field off the solver too; fields the user
        # added with add_coupled_field are not touched.
        owned = getattr(self, "_model_coupled_fields", [])
        wanted = [field for field, _, _ in requests]
        for field in [f for f in owned if not any(f is w for w in wanted)]:
            self.remove_coupled_field(field)
        owned = [f for f in owned if any(f is w for w in wanted)]
        if requests and self.consistent_jacobian is False:
            raise ValueError(
                "the constitutive model's yield-law regularisation solves a field with "
                "the flow, which needs the consistent (Newton) tangent: "
                "consistent_jacobian = False is not supported with it")
        for field, F0, F1 in requests:
            if not any(c.field is field for c in self._coupled_fields):
                self.add_coupled_field(field, F0=F0, F1=F1)
                owned.append(field)
            else:
                # the model's request is the equation now (a changed mask, length,
                # strain-rate measure): a registered field follows it
                self._set_coupled_equation(field, F0, F1)
        self._model_coupled_fields = owned

    def _check_velocity_preconditioner(self):
        """After setup: did the velocity block fall back off the multigrid?

        This is the defect behind the recurring "the Schur solve wandered again"
        session. FMG needs a mesh hierarchy, and on a mesh without one the
        velocity block drops to GAMG with nothing said -- measured,
        ``refinement=0`` gives one hierarchy level and ``gamg``, ``refinement=2``
        gives ``mg``. GAMG then degrades under refinement until it hits its
        iteration cap, which corrupts ``S = -B A^-1 B^T`` and takes the pressure
        block down with it (976 s vs 25.6 s at h=1/30, #625).

        A fallback is worth saying out loud. An explicit
        ``preconditioner = "gamg"`` is a decision, not a fallback, and is left
        alone.
        """
        if getattr(self, "_preconditioner", "auto") == "gamg":
            return                            # asked for, not fallen back to
        if getattr(self, "_pc_user_override", False):
            return                            # the user owns this block's pc_type
        # The rotated free-slip path builds its OWN fieldsplit KSP and leaves
        # this one un-set-up: there is nothing here to inspect. A fault contact
        # (split-node pairs) takes the same rotated loop with no free-slip wall
        # registered, so it is skipped by its own marker.
        if (getattr(self, "_rotated_freeslip_bcs", None)
                or getattr(self, "_fault_contact_faults", None)):
            return
        # A split that is not set up has no blocks -- after a rebuild, or a warm
        # solve that converged before any linear solve -- and asking for them
        # prints a PETSc banner even when caught (#827); the helper asks quietly.
        blocks = _fieldsplit_sub_ksps(self.snes.getKSP().getPC())
        if not blocks:
            return                            # not a split, or not set up
        installed = blocks[0].getPC().getType()
        if installed == "mg":
            return

        import warnings
        # A mesh can have a hierarchy and still end on GAMG: the custom-P build
        # failed, which pc_fallbacks records; "no hierarchy" is then wrong (#821).
        has_hierarchy = (len(getattr(self.mesh, "dm_hierarchy", []) or []) > 1
                         or getattr(self.mesh, "_custom_mg_coarse_meshes", None) is not None)
        why = ("the custom-P multigrid could not be built on the mesh hierarchy "
               "(solver.pc_fallbacks says why)" if has_hierarchy else
               "no mesh hierarchy was available")
        remedy = ("" if has_hierarchy else
                  " Build the base mesh with refinement>=1 to get a hierarchy.")
        penalty = _penalty_value(self._penalty)
        cost = (f" The default penalty {penalty:g} is also active, and grad-div "
                f"augmentation is exactly what drives '{installed}' into its "
                f"iteration cap — set `solver.penalty = 0` if you must stay on "
                f"'{installed}'." if penalty else "")
        self._record_pc_fallback(
            "velocity.fell_back_from_fmg",
            requested="custom-P geometric MG (no explicit choice was made)",
            installed=installed,
            reason="unavailable",
            detail=f"the velocity block is running '{installed}' because {why}."
                   + (" Build the base mesh with refinement>=1, or adapt onto a "
                      "child, to get FMG." if not has_hierarchy else "") + cost)
        # attributed to the user's line: a fixed stacklevel landed on memprobe's
        # wrapper, and the filter then showed it once per process; rank 0 only,
        # as the solve's other warnings
        with uw.selective_ranks(0) as selected:
            if selected:
                _warn_from_caller(
                    f"Stokes: the velocity block fell back to '{installed}': {why}. "
                    f"FMG is 4x faster on this class of problem and does ~45x "
                    f"less velocity work (#625); '{installed}' degrades under "
                    f"refinement until it hits its iteration cap, which corrupts the "
                    f"Schur operator and stalls the pressure solve." + remedy + cost,
                    RuntimeWarning)

    # @property
    # def continuity_rhs(self):
    #     return self._continuity_rhs

    # @continuity_rhs.setter
    # def continuity_rhs(self, value):
    #     self.is_setup = False
    #     self._continuity_rhs.sym = value

    @timing.routine_timer_decorator
    def estimate_dt(self):
        r"""
        Calculates an appropriate advective timestep for the Stokes solver.

        The Stokes equations are quasi-static (no time derivative ∂v/∂t),
        so there is no diffusive CFL constraint. The only relevant timescale
        is the advective one: how long it takes material to cross an element.

        This method computes a per-element timestep:

        .. math::
            \delta t_i = h_i / \|\mathbf{v}_i\|

        where $h_i$ is the element radius and $\mathbf{v}_i$ is the velocity at the element
        centroid, then returns the global minimum. This is more accurate than
        using global max velocity with global min element size, especially for
        non-uniform meshes with spatially varying velocity.

        Returns:
            Pint Quantity or float: The advective timestep with physical time units
            if a model with reference scales is available, otherwise nondimensional.
        """

        from mpi4py import MPI

        # Velocity at element centroids (consistent with AdvDiff)
        vel = _centroid_velocities_nd(self.u.sym, self.mesh)

        # Get per-element velocity magnitudes
        vel_magnitudes = np.linalg.norm(vel, axis=1)

        # Get per-element radii (characteristic element size)
        element_radii = self.mesh._cell_radii

        # Compute per-element advective timestep: dt_i = h_i / |v_i|
        # Avoid division by zero for elements with zero velocity
        with np.errstate(divide='ignore', invalid='ignore'):
            dt_per_element = np.where(
                vel_magnitudes > 0,
                element_radii / vel_magnitudes,
                np.inf
            )

        # Get local minimum timestep
        min_dt_local = np.min(dt_per_element) if len(dt_per_element) > 0 else np.inf

        # Get global minimum timestep (parallel-safe)
        comm = uw.mpi.comm
        min_dt_glob = comm.allreduce(min_dt_local, op=MPI.MIN)

        # If all velocities are zero, return infinity
        if np.isinf(min_dt_glob):
            return np.inf

        # Dimensionalise to physical time
        try:
            return uw.dimensionalise(np.squeeze(min_dt_glob), {'[time]': 1})
        except Exception:
            # _as_scalar: np.squeeze promotes a Python float to a 0-d array
            # (see _apply_unit_aware_scaling for what that breaks).
            return _as_scalar(np.squeeze(min_dt_glob))


class SNES_VE_Stokes(SNES_Stokes):
    r"""Viscoelastic Stokes solver (backward-compatibility wrapper).

    .. deprecated::
        Use ``uw.systems.Stokes`` directly with a
        ``ViscoElasticPlasticFlowModel`` constitutive model. The Stokes
        solver now creates stress history infrastructure automatically
        when the constitutive model is assigned (the lazy-creation
        pathway also reads ``stress_history_ddt_kwargs`` from the model
        — required for ``integrator='etd'`` to allocate
        ``forcing_star``). VE_Stokes pre-creates the DDt at solver
        ``__init__`` time, before the model exists, so it can't see
        those kwargs and is incompatible with ``integrator='etd'``.

    Migration: replace::

        stokes = uw.systems.VE_Stokes(mesh, velocityField=v, pressureField=p, order=2)
        stokes.constitutive_model = uw.constitutive_models.ViscoElasticPlasticFlowModel

    with::

        stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
        stokes.constitutive_model = uw.constitutive_models.ViscoElasticPlasticFlowModel(
            stokes.Unknowns, order=2,
        )

    Parameters
    ----------
    mesh : Mesh
        The computational mesh.
    order : int, default=2
        BDF time integration order for stress history.
    **kwargs
        All other arguments are passed to :class:`SNES_Stokes`.
    """

    instances = 0

    def __init__(
        self,
        mesh: uw.discretisation.Mesh,
        velocityField: Optional[uw.discretisation.MeshVariable] = None,
        pressureField: Optional[uw.discretisation.MeshVariable] = None,
        degree: Optional[int] = 2,
        order: Optional[int] = 2,
        p_continuous: Optional[bool] = True,
        verbose: Optional[bool] = False,
        DuDt: Union[SemiLagrangian_DDt, Lagrangian_DDt] = None,
        DFDt: Union[SemiLagrangian_DDt, Lagrangian_DDt] = None,
    ):
        import warnings
        warnings.warn(
            "VE_Stokes is deprecated. Use uw.systems.Stokes(...) directly and "
            "assign the constitutive model afterwards — the Stokes solver creates "
            "DDt infrastructure lazily when the model is assigned, and the lazy "
            "path correctly forwards stress_history_ddt_kwargs from the model "
            "(required for integrator='etd' to allocate forcing_star). "
            "VE_Stokes pre-creates DDt at __init__ time, before the model exists, "
            "so it cannot use ETD-2. See the class docstring for migration.",
            DeprecationWarning, stacklevel=2,
        )
        super().__init__(
            mesh,
            velocityField,
            pressureField,
            degree,
            p_continuous,
            verbose,
            DuDt=DuDt,
            DFDt=DFDt,
        )

        # Pre-create DFDt so it's available before constitutive model is set
        self._create_stress_history_ddt(order=order)

        return

    @property
    def delta_t(self):
        """Elastic timestep from the constitutive model."""
        return self.constitutive_model.Parameters.dt_elastic


class _BlockConstraintBC:
    """Bookkeeping for one in-saddle-point multiplier constraint.

    Holds the multiplier field ``lam`` (a full-domain scalar MeshVariable
    registered as an extra DM field), the prescribed normal velocity ``g``, the
    (symbolic, row-vector) constraint normal, and the mutable PETSc bookkeeping
    (``petsc_id``/``label_val``) plus the JIT-compiled boundary functions
    (``fns``) populated during assembly. Mirrors the natural-BC namedtuple but
    stays a mutable object so the Cython assembly can stamp ids onto it.
    """

    __slots__ = ("boundary", "g", "normal", "lam", "augmentation",
                 "petsc_id_u", "petsc_id_h", "label_val", "fns")

    def __init__(self, boundary, g, normal, lam, augmentation):
        self.boundary = boundary
        self.g = g
        self.normal = normal
        self.lam = lam
        # Augmented-Lagrangian parameter r: a penalty r(n·u−g)·n added to the
        # u-row, giving a uu boundary stiffness r·(n⊗n) that conditions the
        # [p,h] Schur complement WITHOUT biasing the multiplier (the h-row is
        # still the exact constraint). 0 disables it (bare KKT).
        self.augmentation = augmentation
        # PETSc needs ONE boundary entry per (boundary, test-field): each entry
        # evaluates only its registered field's residual + that field's Jacobian
        # row. So a constraint registers the boundary twice — for field 0 (the
        # u-row traction h·n and the uh Jacobian) and for the multiplier field
        # (the h-row constraint n·u−g and the hu Jacobian).
        self.petsc_id_u = -1
        self.petsc_id_h = -1
        self.label_val = -1
        self.fns = {}


class SNES_Stokes_Constrained(SNES_Stokes):
    r"""
    Stokes solver that enforces :math:`\mathbf{u}\cdot\mathbf{n} = g` on a
    boundary via a Lagrange multiplier living **inside** the saddle-point
    system — a single coupled solve, not an outer loop.

    A scalar multiplier field :math:`h` is added as a third DM field and grouped
    with pressure into a 2-way :math:`\mathbf{u}\,|\,[p,h]` Schur split. The
    coupled block system is

    .. math::

        \begin{bmatrix} A & B^{T} & C^{T} \\ B & 0 & 0 \\ C & 0 & \varepsilon M
        \end{bmatrix}
        \begin{bmatrix} \mathbf{u} \\ p \\ h \end{bmatrix} =
        \begin{bmatrix} \mathbf{f} \\ 0 \\ g \end{bmatrix},

    where :math:`C = \int_\Gamma (\mathbf{n}\cdot\mathbf{v})\,\psi` couples the
    multiplier to the boundary normal velocity, and :math:`\varepsilon M =
    \varepsilon\int_\Omega h\,\psi` is an interior screening mass that
    de-singularises the otherwise-empty interior :math:`h` block (it does not
    bias the boundary multiplier). At convergence :math:`h|_\Gamma = -\,
    \mathbf{n}\cdot\boldsymbol{\sigma}\cdot\mathbf{n}` is the boundary normal
    traction = dynamic topography; access it via :meth:`multiplier` /
    :meth:`topography`.

    The constraint is enforced in one coupled solve (no outer iteration). The
    augmented-Lagrangian term conditions the :math:`[p,h]` Schur complement
    without changing what the constraint enforces, and the interior multiplier DOFs are reduced
    away so the solved block is boundary-sized.

    Runs in parallel: the interior-multiplier reduction is rank-local section
    surgery so the global system, velocity solve, and gauge-fixed topography are
    partition-independent (validated in
    ``tests/parallel/test_1063_constrained_freeslip_parallel.py``). On an
    **enclosed** problem (a pressure null space is active) the constant pressure
    and constant multiplier are gauge-free, and the solver lands on a
    partition-dependent level for each. To keep the raw **pressure** reproducible
    across ranks the solver pins the surface-mean pressure automatically (see
    :attr:`auto_pressure_gauge`); the raw **multiplier** keeps its own gauge level,
    so read dynamic topography through :meth:`topography` with ``reference="mean"``
    (gauge-invariant). See
    ``docs/developer/design/CONSTRAINED_FREESLIP_MULTIPLIER.md``.

    See Also
    --------
    SNES_Stokes : The unconstrained saddle-point solver this extends.
    """

    def __init__(
        self,
        mesh: uw.discretisation.Mesh,
        velocityField: Optional[uw.discretisation.MeshVariable] = None,
        pressureField: Optional[uw.discretisation.MeshVariable] = None,
        degree: Optional[int] = 2,
        p_continuous: Optional[bool] = True,
        verbose: Optional[bool] = False,
        DuDt: Union[SemiLagrangian_DDt, Lagrangian_DDt] = None,
        DFDt: Union[SemiLagrangian_DDt, Lagrangian_DDt] = None,
    ):
        super().__init__(
            mesh,
            velocityField,
            pressureField,
            degree,
            p_continuous,
            verbose,
            DuDt=DuDt,
            DFDt=DFDt,
        )

        # In-saddle multiplier constraints (see add_constraint_bc). Empty for an
        # ordinary Stokes solve, so the base assembly is unaffected.
        self._block_constraint_bcs = []

        # Guarded automatic pressure gauge (see _install_auto_pressure_gauge). On an
        # enclosed constrained problem the constant pressure and constant
        # multiplier are gauge-free; the solver lands on a partition-dependent
        # level for each, so the raw fields are not reproducible across ranks.
        # When a pressure null space is active we pin the surface-mean pressure,
        # making the raw PRESSURE reproducible at zero cost to the velocity (the
        # raw multiplier keeps its own gauge — read topography via reference="mean").
        # Set to False to opt out.
        self.auto_pressure_gauge = True
        self._auto_gauge_callback = None

        # Default the grouped [p, lambda] Schur preconditioner to `selfp` (the base
        # Stokes default is `a11`). The constraint Schur complement
        # S_lambda = C A^-1 C^T needs a preconditioner built from the actual operator
        # blocks; selfp forms S ~ A11 - A10 diag(A00)^-1 A01, whose lambda-lambda corner
        # is -C diag(A)^-1 C^T = the true constraint Schur, automatically. This cracks
        # strong boundary-viscosity-contrast walls that the bare `a11` mass cannot, makes
        # the augmentation optional on moderate contrast, and keeps the recovered
        # multiplier (= dynamic topography) clean at small augmentation. Override via
        # `solver.petsc_options["pc_fieldsplit_schur_precondition"] = "a11"` if desired.
        self.petsc_options["pc_fieldsplit_schur_precondition"] = "selfp"

        # Flexible outer Krylov (fgmres) is REQUIRED, not a tuning choice. The
        # grouped [p, lambda] Schur preconditioner runs inner *iterative* sub-solves
        # (velocity multigrid + the Schur KSP), so the preconditioner operator
        # varies from one outer iteration to the next — a variable/nonlinear
        # preconditioner. A non-flexible Krylov method (the base's gmres) is
        # invalid for that: the preconditioned residual it minimises false-converges
        # (it reported CONVERGED_RTOL in ~2 iterations while the TRUE residual
        # ||r||/||b|| blew up to ~10^3), landing on a wrong, partition-dependent
        # answer (the ~0.4% serial-vs-parallel velocity spread, and the failure to
        # reproduce the Zhong response). fgmres handles the variable preconditioner
        # correctly: the true residual converges and the solve is
        # partition-independent. Override via petsc_options["ksp_type"] if needed.
        self.petsc_options["ksp_type"] = "fgmres"

        # Judge outer convergence on the TRUE (unpreconditioned) residual. With a
        # variable preconditioner the preconditioned-residual norm is not a fixed
        # inner product and false-converges (it can report convergence while the
        # true residual is still large), so the default preconditioned-norm test
        # would stop the solve early even with a tight rtol — re-introducing the
        # partition-dependent velocity. The unpreconditioned norm costs one extra
        # matvec per iteration and makes the stopping test honest.
        self.petsc_options["ksp_norm_type"] = "unpreconditioned"

        # Bound the outer iteration count. The well-set-up solve converges in a
        # handful of outer iterations (~6 on the 3-D shell at cellSize 1/8); this
        # generous cap just guarantees a pathological case fails loudly
        # (DIVERGED_ITS) rather than silently grinding. Raise it for genuinely
        # hard problems via petsc_options["ksp_max_it"].
        self.petsc_options["ksp_max_it"] = 100

        # Tighten the Eisenstat-Walker adaptive linear tolerance (the base saddle
        # point enables snes_ksp_ew with the PETSc default initial/max rtol 0.3).
        # EW's loose-early heuristic is right for a NONLINEAR Newton solve, but the
        # constrained solver is normally run linear (snes_type=ksponly), where EW
        # then caps the single outer solve at rtol 0.3 — one outer iteration, true
        # residual ~1e-5 relative. The augmented saddle point is ill-conditioned
        # (augmentation ~1e4), so that loose residual is amplified into a ~0.1%
        # partition-dependent velocity (GAMG's per-partition aggregation makes the
        # preconditioner partition-dependent, which only cancels once the TRUE
        # residual is driven down). Pinning EW's initial = max rtol to the solver
        # tolerance makes the outer fgmres iterate until genuinely converged, so
        # the velocity is partition-independent to round-off. Applied through the
        # class derived-key table (kept in sync by the `tolerance` setter below);
        # the table also writes ksp_rtol = tolerance * 0.1, which at the class
        # default tolerance equals PETSc's own ksp_rtol default (and EW re-picks
        # ksp_rtol per step regardless).
        self._derive_tolerance_margins()
        return

    #: Constrained derives DIFFERENT keys from the tolerance than the base
    #: Stokes table: the outer ``ksp_rtol`` and the Eisenstat-Walker pins,
    #: NOT the inner fieldsplit margins. That is a real design difference —
    #: EW pinning owns this class's outer accuracy (see ``__init__``) — made
    #: explicit here rather than hand-rolled in a second code path (#483).
    _TOLERANCE_DERIVED_KEYS = {"ksp_rtol": 0.1,
                               "snes_ksp_ew_rtol0": 0.1,
                               "snes_ksp_ew_rtolmax": 0.1}

    @property
    def tolerance(self):
        """Solver tolerance (see :class:`SNES_Stokes_SaddlePt.tolerance`).

        Same two ownership classes as the base property (#483):

        **OWNED** (re-asserted each solve unless you set the key explicitly,
        after which your value is honoured): ``snes_rtol`` = ``tolerance``,
        ``ksp_atol`` = ``tolerance * 1e-6``.

        **DERIVED at set time** (the class table ``_TOLERANCE_DERIVED_KEYS``;
        yours to override afterwards): ``ksp_rtol``, ``snes_ksp_ew_rtol0``
        and ``snes_ksp_ew_rtolmax``, all ``tolerance * 0.1`` — the EW pins
        replace the base class's inner fieldsplit margins because EW's
        default (0.3) under-solves the ill-conditioned augmented constrained
        system on a linear solve and the velocity becomes
        partition-dependent (see ``__init__``).
        """
        return self._tolerance

    @tolerance.setter
    def tolerance(self, value):
        self._tolerance = value
        self.petsc_options["snes_rtol"] = value
        self.petsc_options["ksp_atol"] = value * 1.0e-6
        self._derive_tolerance_margins()

    def solve(self, *args, **kwargs):
        """Solve the constrained Stokes system (see :meth:`SNES_Stokes.solve`).

        Installs the guarded automatic pressure gauge (if eligible) before
        delegating to the base solve, so the raw pressure and multiplier are
        partition-reproducible by construction on enclosed problems.
        """
        self._warn_if_monolithic_direct()
        self._install_auto_pressure_gauge()
        return super().solve(*args, **kwargs)

    def _warn_if_monolithic_direct(self):
        """Warn that a monolithic direct solve of the constrained system is a
        serial diagnostic only.

        Setting ``pc_type = lu``/``cholesky`` factorises the whole
        :math:`[\\,u, p, h\\,]` saddle point as one block. On the constrained
        system this is a KNOWN-BAD path: it does not reproduce the validated
        grouped-Schur (``selfp``) velocity response (e.g. surface velocity ~4e-3
        vs the ~1e-2 Zhong reference on the 3-D shell) AND it segfaults in
        parallel (the indefinite KKT factorisation is not robust here). The
        grouped :math:`\\mathbf{u}\\,|\\,[p,h]` field-split is the supported path;
        use ``pc_type = lu`` only as a serial cross-check, knowing the response is
        not the benchmark reference.
        """
        if not self._block_constraint_bcs:
            return
        try:
            pc_type = self.petsc_options["pc_type"]
        except KeyError:
            return
        if pc_type in ("lu", "cholesky"):
            import warnings
            warnings.warn(
                "Stokes_Constrained: a monolithic direct solve "
                f"(pc_type='{pc_type}') of the constrained saddle point is a "
                "serial diagnostic only — it does not reproduce the validated "
                "grouped-Schur velocity response and segfaults in parallel. Use "
                "the default field-split (u | [p,h]) path for production runs.",
                stacklevel=2,
            )

    def _install_auto_pressure_gauge(self):
        """Pin the (p, h) gauge consistently on an enclosed constrained problem.

        Conservative — installs ``set_pressure_gauge`` on the first constraint
        boundary (``reference=0``) only when ALL of the following hold, otherwise
        it is a no-op and the solve path is unchanged:

        * ``auto_pressure_gauge`` is left True (the default),
        * we have not already installed it (idempotent across re-solves),
        * at least one multiplier constraint is registered,
        * a pressure null space is active (``petsc_use_nullspace`` / enclosed) —
          this is the gauge-freedom flag; with it off the pressure is determined
          and must not be shifted,
        * no pressure Dirichlet BC already pins the gauge,
        * the user has registered no update callback of their own (e.g. an
          explicit ``set_pressure_gauge`` or a smoother) — we never clobber it.

        Pinning the surface-mean pressure makes the raw **pressure** field
        partition-reproducible (measured: the enclosed-shell mean pressure goes
        from a ~10% serial-vs-np8 spread to the assembly floor, ~0.4%). It is
        physics-neutral: the velocity is bit-identical with and without the pin.
        It does NOT fix the raw **multiplier** ``h`` — the constant multiplier is
        an independent gauge freedom the pressure pin does not touch — so dynamic
        topography must still be read with ``topography(..., reference="mean")``,
        which is gauge-invariant by construction.
        """
        if not self.auto_pressure_gauge:
            return
        if self._auto_gauge_callback is not None:
            return
        if not self._block_constraint_bcs:
            return
        if not self._petsc_use_pressure_nullspace:
            return
        if self._pressure_dirichlet_bcs():
            return
        if self._snes_update_callbacks:
            return
        boundary = self._block_constraint_bcs[0].boundary
        self._auto_gauge_callback = self.set_pressure_gauge(boundary, 0.0)

    @property
    def saddle_preconditioner(self):
        """Not used by ``Stokes_Constrained`` — the Schur preconditioner is built
        automatically.

        The grouped :math:`[p,\\lambda]` Schur preconditioner is formed by
        ``selfp`` **from the operator (Amat) blocks alone**: with
        ``diag_use_amat`` set (this class's default), selfp assembles
        :math:`S_p \\approx A_{11} - A_{10}\\,\\mathrm{diag}(A_{00})^{-1}A_{01}`
        from Amat sub-blocks and never reads the Pmat — so the automatic
        ``1/viscosity`` pressure mass participates only if you override
        ``pc_fieldsplit_schur_precondition = "a11"`` (an earlier version of
        this docstring claimed selfp used it; that was drifted, see #486).
        There is nothing for the user to set; this property is inert and
        assigning to it raises. (The base :class:`SNES_Stokes` keeps a settable
        ``saddle_preconditioner`` as an advanced override.)
        """
        # TODO(BUG): should Constrained's selfp see the Pmat blocks at all?
        # Under selfp + diag_use_amat the 1/mu pressure mass (_pp_G0) and the
        # multiplier Schur mass (multiplier_schur_pc) are both provably unread
        # by the Schur preconditioner (PETSc fieldsplit.c trace, #486). Whether
        # Sp should instead be built with the Pmat A11 block is a solver-design
        # question — out of scope for the #486 instrumentation, not changed here.
        return None

    @saddle_preconditioner.setter
    def saddle_preconditioner(self, value):
        raise AttributeError(
            "Stokes_Constrained does not use `saddle_preconditioner`: the Schur "
            "preconditioner is built automatically (selfp, assembled from the "
            "operator's Amat blocks). Remove this assignment."
        )

    def _viscosity_scale(self):
        """A representative scalar viscosity, for sizing the interior screening."""
        try:
            mu = self.constitutive_model.Parameters.shear_viscosity_0
            return float(mu)
        except (TypeError, ValueError, AttributeError):
            return 1.0

    def add_constraint_bc(self, conds=None, boundary=None, normal=None, screening=None,
                          augmentation=None, augmentation_base=1.0e4, degree=None,
                          g=None):
        r"""Register a multiplier-enforced normal-velocity constraint on ``boundary``.

        Adds a scalar multiplier field ``h`` coupled into the saddle-point system
        so that :math:`\mathbf{u}\cdot\mathbf{n}=\mathrm{conds}` is enforced on
        ``boundary`` in the coupled solve. At convergence the boundary traction —
        the dynamic topography before scaling — is
        :math:`h + r(\mathbf{u}\cdot\mathbf{n} - g)`, returned by :meth:`traction`
        and :meth:`topography`. :meth:`multiplier` returns the field :math:`h`,
        which is that sum less the augmented-Lagrangian share.

        Parameters
        ----------
        conds : float or sympy expression, optional
            Prescribed normal velocity :math:`\mathbf{u}\cdot\mathbf{n}`,
            in the canonical value-first BC order. Default ``None`` means zero
            (free-slip).
        boundary : str
            Mesh boundary label (e.g. ``"Upper"``).
        normal : sympy matrix, optional
            Row-vector constraint normal. Defaults to
            ``mesh.boundary_normal(boundary)``.
        screening : float or sympy expression, optional
            Interior screening coefficient :math:`\varepsilon` (de-singularises
            the interior multiplier DOFs). Defaults to ``1e-6``.
        augmentation : float or sympy expression, optional
            Augmented-Lagrangian parameter :math:`r`. Adds a penalty
            :math:`r(\mathbf{n}\cdot\mathbf{u}-g)\,\mathbf{n}` to the u-row,
            giving a ``uu`` boundary stiffness :math:`r\,(\mathbf{n}\otimes
            \mathbf{n})` that conditions the :math:`[p,h]` Schur complement
            without changing what the constraint enforces (the h-row is still the
            exact constraint). Defaults to ``augmentation_base · μ(x)`` (viscosity-
            weighted, mesh-independent). Pass ``0`` for the bare KKT system.

            It DOES change what :math:`h` is: the traction is
            :math:`h + r(\mathbf{u}\cdot\mathbf{n} - g)` and only the sum is
            :math:`r`-independent. Read it through :meth:`traction` or
            :meth:`topography`, never off :meth:`multiplier` alone.
        augmentation_base : float, default 1e4
            Base multiple used when ``augmentation`` is not given. The CONSTRAINT
            is independent of this value and so is the traction read through
            :meth:`traction`; larger values reduce the iteration count up to a
            broad plateau. The bare multiplier :math:`h` is not independent of it
            — see :meth:`multiplier`.
        g : float or sympy expression, optional
            Deprecated keyword alias for ``conds`` (one DeprecationWarning).

        Returns
        -------
        h : MeshVariable
            The scalar multiplier field.

        Notes
        -----
        The legacy boundary-first call ``add_constraint_bc(boundary, g=...)``
        is detected conservatively (first positional argument a string while
        the second is not — a BC datum is never a string) and shimmed with one
        DeprecationWarning; see
        ``SolverBaseClass._value_first_bc_args``.
        """
        self._reject_mixed_constraint_mechanisms("add_constraint_bc")

        conds, boundary = self._value_first_bc_args(
            "add_constraint_bc", conds, boundary, alias=g)
        g = conds if conds is not None else 0.0
        # Parallel-safe: the interior-multiplier reduction
        # (_constrain_interior_multipliers_in_section) is rank-local section
        # surgery (it uses the distributed boundary label IS and iterates the
        # local chart), so the global system — and hence the velocity solve and
        # the gauge-invariant boundary traction — are partition-independent.
        # Validated bit-identical at np=1/2/4 (velocity L2 and mean-stripped
        # boundary topography) in
        # tests/parallel/test_1063_constrained_freeslip_parallel.py.
        # NOTE: on enclosed problems the constant pressure and constant multiplier
        # are gauge-free and land on a partition-dependent level. The automatic
        # pressure gauge (auto_pressure_gauge, see _install_auto_pressure_gauge) pins
        # the raw PRESSURE reproducibly, but the raw multiplier h keeps its own
        # gauge level — read dynamic topography via topography(..., reference="mean"),
        # which is gauge-invariant and partition-reproducible by construction.

        if not hasattr(self.mesh.boundaries, boundary):
            raise ValueError(
                f"'{boundary}' is not a boundary of this mesh. "
                f"Available: {[b.name for b in self.mesh.boundaries]}."
            )

        if normal is None:
            # Per-boundary assembled normal (facet normals oriented before
            # averaging) — the legacy global mesh.Gamma_P1 point-evaluates
            # petsc_n off-kernel and is deprecated (see Mesh.Gamma_P1).
            normal = self.mesh.boundary_normal(boundary)
        normal = sympy.Matrix(normal)
        if normal.shape[0] != 1:
            normal = normal.reshape(1, self.mesh.dim)

        if screening is None:
            # Small interior screening: de-singularises the interior h block
            # without biasing the boundary multiplier. A viscosity-aware scale
            # is chosen in a later milestone.
            screening = 1.0e-6

        g = sympy.sympify(g)

        if augmentation is None:
            # Viscosity-weighted augmentation r = augmentation_base · μ(x): keeps
            # the conditioning ratio uniform across viscosity contrasts (same
            # rationale as the outer-loop solver; r ∝ μ is mesh-independent).
            try:
                viscosity = self.constitutive_model.Parameters.shear_viscosity_0
                augmentation = augmentation_base * viscosity
            except (AttributeError, TypeError):
                augmentation = augmentation_base * self._viscosity_scale()
        augmentation = sympy.sympify(augmentation)

        idx = len(self._block_constraint_bcs)
        field_name = f"multiplier_{idx}"
        # Multiplier degree defaults to the velocity degree so its trace reaches
        # every velocity normal-trace DOF (no constraint floor on the P2 mid-edge
        # component). A lower degree trades a little constraint accuracy for far
        # fewer multiplier DOFs (cheaper [p,h] Schur block).
        h_degree = self._degree if degree is None else degree
        h = uw.discretisation.MeshVariable(
            f"H{self.instance_number}_{idx}",
            self.mesh,
            1,
            degree=h_degree,
        )
        h.data[:] = 0.0
        h._solver_field_name = field_name

        self._multipliers.append(h)
        self._multiplier_screening.append(screening)
        self.fields[field_name] = h
        # New DM field → the discretisation and solver must be rebuilt.
        self.is_setup = False
        self._needs_function_rewire = True

        cbc = _BlockConstraintBC(boundary, g, normal, h, augmentation)

        self._block_constraint_bcs.append(cbc)
        return h

    def multiplier(self, boundary):
        """Return the multiplier FIELD for ``boundary`` (None if not constrained).

        .. warning::
           This is :math:`h` itself, which is **not** the whole boundary traction
           whenever an augmented-Lagrangian term is in place (it is by default).
           The momentum row carries
           :math:`(h + r(\\mathbf{u}\\cdot\\mathbf{n} - g))\\mathbf{n}`, so the
           traction holding the boundary is that sum — see :meth:`traction`, and
           :meth:`topography` which is built on it. Measured on SolCx at a
           viscosity contrast of :math:`10^6`, where the viscosity-weighted default
           :math:`r = 10^4\\mu` reaches :math:`10^{10}` on the stiff half, ``h``
           alone carries about a tenth of the surface traction and is
           anti-correlated with it.
        """
        for cbc in self._block_constraint_bcs:
            if cbc.boundary == boundary:
                return cbc.lam
        return None

    def _constraint_bc(self, boundary):
        """The registered constraint record for ``boundary``, or raise."""
        for cbc in self._block_constraint_bcs:
            if cbc.boundary == boundary:
                return cbc
        raise ValueError(f"No constraint registered on boundary '{boundary}'.")

    def traction(self, boundary):
        r"""Boundary normal traction on ``boundary``, as a symbolic expression.

        The momentum row's boundary term is
        :math:`(h + r(\mathbf{u}\cdot\mathbf{n} - g))\,\mathbf{n}`, so the traction
        holding the constraint is

        .. math:: \sigma_{nn} = h + r(\mathbf{u}\cdot\mathbf{n} - g),

        with :math:`r` the augmented-Lagrangian parameter and :math:`g` the
        prescribed normal velocity. The second term vanishes only where the
        constraint row is satisfied exactly; discretely it is satisfied to the
        solver's tolerance, and :math:`r` multiplies that residual straight back
        into the traction. With the viscosity-weighted default
        :math:`r = 10^4\mu(x)` the omitted share is a few per cent of the surface
        traction on a uniform-viscosity annulus and most of it across a
        :math:`10^6` viscosity step.

        This is the same quantity the consistent boundary flux back-calculation
        recovers (Zhong, Gurnis & Hulbert 1993): at convergence the assembled
        boundary load :math:`M_\Gamma(h + r(\mathbf{u}\cdot\mathbf{n}-g))` balances
        the volume residual restricted to the boundary, which is the CBF nodal
        load, so the two differ only by the mass de-smear.

        Valid ON ``boundary``; the expression involves the multiplier field, whose
        interior degrees of freedom are constrained out of the solve.
        """
        cbc = self._constraint_bc(boundary)
        u_dot_n = sum(cbc.normal[i] * self.u.sym[i] for i in range(self.mesh.dim))
        return cbc.lam.sym[0] + cbc.augmentation * (u_dot_n - cbc.g)

    def topography(self, boundary, buoyancy_scale=1.0, reference=None):
        r"""Dynamic topography on ``boundary``, as a symbolic expression.

        :math:`\sigma_{nn} / (\Delta\rho\, g)` with :math:`\sigma_{nn}` the full
        boundary traction :math:`h + r(\mathbf{u}\cdot\mathbf{n} - g)` — see
        :meth:`traction`, and :meth:`multiplier` for why :math:`h` alone is not it.

        For an **enclosed** problem (no net normal flow through any boundary) the
        multiplier :math:`h` is determined only up to the :math:`[p,\lambda]` gauge
        constant, and the solver lands on a **partition-dependent representative**
        of it — the velocity and the *deviation* of :math:`h` are unaffected, but
        the absolute level of :math:`h` is not reproducible across ranks. For such
        problems pass ``reference="mean"`` to subtract the boundary mean and obtain
        a gauge-fixed, partition-independent topography. The default
        (``reference=None``) returns the traction unshifted — correct for problems
        with **no** gauge freedom (e.g. an open boundary), where its mean is the
        physical mean traction and must NOT be removed.

        Note that the automatic pressure gauge (:attr:`auto_pressure_gauge`) fixes
        the raw *pressure* level but NOT the raw *multiplier* level (the constant
        multiplier is an independent gauge freedom). So on an enclosed problem the
        unshifted traction (``reference=None``) is still partition-dependent —
        ``reference="mean"`` is the gauge-invariant, partition-reproducible read
        for dynamic topography and is the recommended path.

        Parameters
        ----------
        boundary : str
            Constrained boundary label.
        buoyancy_scale : float, default 1.0
            Divide by :math:`\Delta\rho\,g` to convert traction to length.
        reference : {None, "mean"}, default None
            ``None`` returns the traction unshifted (correct when there is no
            gauge freedom). ``"mean"`` subtracts the boundary mean (gauge-fixed,
            reproducible) — use for enclosed problems.

        Notes
        -----
        ``reference="mean"`` evaluates two ``BdIntegral`` reductions immediately
        to compute the boundary mean, which are **collective** MPI operations —
        in parallel it must be called on every rank (do not guard it behind a
        single-rank branch). ``reference=None`` is a pure symbolic accessor with
        no reduction.
        """
        # The WHOLE traction, not the bare multiplier: with an augmented-Lagrangian
        # term in place the momentum row carries h + r(u.n - g), and r multiplies
        # the discrete constraint residual back into the traction. Reading h alone
        # was wrong by a few per cent on a uniform-viscosity annulus and by an
        # order of magnitude (and a sign) across a 1e6 viscosity step.
        expr = self.traction(boundary)
        if reference == "mean":
            # Subtract the boundary mean via parallel-safe surface integrals
            # (BdIntegral handles the cross-rank reduction); this fixes the gauge.
            blen = uw.maths.BdIntegral(
                mesh=self.mesh, fn=sympy.Integer(1), boundary=boundary).evaluate()
            hbar = uw.maths.BdIntegral(
                mesh=self.mesh, fn=expr, boundary=boundary).evaluate() / blen
            expr = expr - hbar
        elif reference is not None:
            raise ValueError(
                f"reference must be 'mean' or None, got {reference!r}")
        return expr / buoyancy_scale


class _SmoothingLengthMixin:
    r"""Shared :math:`\alpha \leftrightarrow L` bookkeeping for the projection solvers.

    The projection solvers all implement the screened-Poisson smoother
    :math:`u - \nabla\!\cdot\!(\alpha\,\nabla u) = \tilde f`, whose natural
    filter scale is :math:`L = \sqrt{\alpha}` (Green's function
    :math:`\propto e^{-r/L}`). This mixin holds the single implementation of
    the ``smoothing`` (:math:`\alpha`, length²) setter and the unit-aware
    ``smoothing_length`` (:math:`L`, length) accessors — including the
    ``_smoothing_is_dimensional`` flag that lets a dimensional input
    round-trip as a Pint Quantity while plain-float input round-trips as a
    plain float. Subclasses keep their own property docstrings as thin
    wrappers delegating here.
    """

    def _set_smoothing(self, value):
        """Store the smoothing coefficient alpha (units length squared)."""
        self._needs_function_rewire = True
        self._smoothing = sympify(value)

    def _get_smoothing_length(self):
        r"""Return :math:`L = \sqrt{\alpha}` (unit-aware, see mixin docstring)."""
        s = self._smoothing
        try:
            sval = float(s)
        except (TypeError, ValueError):
            # Symbolic alpha (e.g. an expression): return the symbolic sqrt.
            return sympy.sqrt(s)
        if sval < 0:
            raise ValueError(
                f"smoothing is negative ({sval}); smoothing_length is undefined")
        L_nd = sval ** 0.5
        # Return a Pint Quantity only if the user set a dimensional value via
        # the setter; plain-float input round-trips as a plain float so the
        # meaning of the number the user passed is preserved.
        if getattr(self, "_smoothing_is_dimensional", False):
            return uw.scaling.dimensionalise(
                L_nd, uw.scaling.units.meter)
        return L_nd

    def _set_smoothing_length(self, L):
        r"""Store :math:`\alpha = L^2` from a unit-aware length :math:`L`."""
        self._needs_function_rewire = True
        # Unit-aware: a dimensional input (Pint Quantity / UnitAware) is
        # non-dimensionalised through the active scaling context and reduced to
        # a plain float (uw.non_dimensionalise returns a dimensionless
        # UWQuantity, which sympify can't square); a plain number is taken as
        # already non-dimensional.
        is_dim = hasattr(L, "magnitude") or hasattr(L, "units")
        if is_dim:
            L_nd = uw.non_dimensionalise(L)
            L_nd = float(getattr(L_nd, "magnitude", L_nd))
        else:
            L_nd = float(L)
        if L_nd < 0:
            raise ValueError(f"smoothing_length must be ≥ 0, got {L_nd}")
        self._smoothing_is_dimensional = is_dim
        self._smoothing = sympify(L_nd) ** 2


class SNES_Projection(_SmoothingLengthMixin, SNES_Scalar):
    r"""
    Scalar projection solver for mapping functions to mesh variables.

    Solves :math:`u = \tilde{f}` where :math:`\tilde{f}` is a function that
    can be evaluated within an element and :math:`u` is a mesh variable with
    associated shape functions.

    Typically used to obtain a continuous representation of a function not
    well-defined at mesh nodes (e.g., derivatives or flux components). More
    broadly, it is a projection from one basis to another.

    Strong form (the screened-Poisson smoother)
    -------------------------------------------

    The projection is implemented by solving

    .. math::

        u - \nabla \cdot \left( \alpha \nabla u \right) = \tilde{f},

    or equivalently, in the more familiar Helmholtz form

    .. math::

        u - \alpha \, \nabla^{2} u \;=\; \tilde{f}.

    With :math:`\alpha = 0` this is a pure pointwise L2 projection of
    :math:`\tilde f` onto the discrete space of :math:`u`. With
    :math:`\alpha > 0` it is a *screened-Poisson smoother*: the equation
    enforces a balance between fidelity to :math:`\tilde f` and curvature of
    :math:`u`. The natural length scale that emerges from this balance is

    .. math::

        L \;=\; \sqrt{\alpha},

    so :math:`\alpha` has dimensions of **length squared**. The free-space
    Green's function of the operator decays as
    :math:`\exp(-r/L)` (in 2D it is
    :math:`G(r) \propto K_{0}(r/L)/L^{2}`), so the solution behaves like a
    Gaussian-like convolution of :math:`\tilde f` of width :math:`L` —
    obtained implicitly by one elliptic solve, without ever assembling
    the kernel. Features in :math:`\tilde f` of scale much smaller than
    :math:`L` are attenuated; features much larger than :math:`L` pass
    through essentially unchanged.

    Weak form
    ---------

    Multiplying by a test function :math:`v` and integrating by parts gives
    the symmetric weak form actually assembled by PETSc:

    .. math::

        \int_\Omega (u - \tilde f)\, v \; + \;
        \int_\Omega \alpha \, \nabla u \cdot \nabla v
        \;=\; 0,

    which is exactly minimising
    :math:`\tfrac{1}{2}\!\int (u-\tilde f)^2 + \tfrac{\alpha}{2}\!\int
    |\nabla u|^2` — a Tikhonov-regularised L2 projection.

    Setting the smoothing length
    ----------------------------

    Two equivalent accessors are provided:

    * :attr:`smoothing` — set the coefficient :math:`\alpha` directly
      (units of length²). Historically used with tiny values (e.g.
      :math:`10^{-6}`) as a *numerical* regulariser, which corresponds to
      a sub-grid :math:`L` and produces no physical smoothing.
    * :attr:`smoothing_length` — set :math:`L` directly (length units,
      unit-aware via :func:`underworld3.non_dimensionalise`). This is the
      recommended path when you actually want the projection to act as
      a low-pass filter of a chosen physical scale.

    See Also
    --------
    SNES_Vector_Projection : Vector field projection.
    SNES_Tensor_Projection : Tensor field projection.

    Parameters
    ----------
    mesh : Mesh
        The computational mesh.
    u_Field : MeshVariable, optional
        Target mesh variable for the projection.
    scalar_Field : MeshVariable, optional
        Alternative name for the target field.
    degree : int, default=2
        Polynomial degree for the finite element space.
    solver_name : str, optional
        Name for the solver instance.
    verbose : bool, default=False
        Enable verbose output.
    """

    _solver_terms = (
        ("uw_function", "the function being projected onto the mesh variable"),
        ("smoothing", "screened-Poisson smoothing length alpha (0 = none)"),
    )

    # A projection is a linear solve, warm-started by default once it has a
    # solution, and the library re-solves its projections every step of a time loop
    # (stress histories' commit, flux and forcing projections, semi-Lagrangian
    # histories, the free surface's velocity, Darcy's velocity). Under the
    # stationary reference its target is rtol * ||F(0)||, the whole field, so a step
    # whose change stays inside that target takes no iteration and the projection
    # keeps the previous step's answer; a history that stores it then drifts (the
    # forward stress history: 6.4e-4 to 8.0e-3, from step 161 on). Measured against
    # its own first residual, a warm projection reduces the step's change by rtol,
    # a cold one is unchanged, and an unchanged field converges in one iteration.
    _convergence_reference_rule = "increment"

    @timing.routine_timer_decorator
    def __init__(
        self,
        mesh: uw.discretisation.Mesh,
        u_Field: uw.discretisation.MeshVariable = None,
        degree=2,
        verbose=False,
    ):

        super().__init__(
            mesh,
            u_Field,
            degree,
            verbose,
        )

        self._needs_function_rewire = True
        self._smoothing = sympy.sympify(0)
        self._uw_weighting_function = sympy.sympify(1)
        self._uw_function = sympy.Matrix([0])  # Default: project zero
        self._constitutive_model = uw.constitutive_models.Constitutive_Model(self.Unknowns)

        return

    # =========================================================================
    # PETSc Residual Templates
    # L2 projection: minimize ||u - f||^2 with optional smoothing
    # =========================================================================

    F0 = Template(
        r"f_0 \left( \mathbf{u} \right)",
        lambda self: (self.u.sym - self.uw_function) * self.uw_weighting_function,
        r"""Projection misfit term (pointwise).

        The $f_0$ term measures the weighted difference between the mesh
        variable and the target function for L2 projection.
        """,
    )

    F1 = Template(
        r"\mathbf{F}_1\left( \mathbf{u} \right)",
        lambda self: self.smoothing * self.mesh.vector.gradient(self.u.sym),
        r"""Projection smoothing term (pointwise).

        The $\mathbf{F}_1$ term provides optional regularization via
        $\alpha \nabla u$, where $\alpha$ is the ``smoothing`` parameter.
        """,
    )

    # Use SymbolicProperty for automatic unwrapping
    uw_function = SymbolicProperty(matrix_wrap=True, doc="Function to project onto mesh")

    def linear_solver(self, pc="jacobi", rtol=1.0e-10):
        """Switch this projector to a lightweight *linear* (SPD) solve.

        An L2 projection (and the screened-Poisson smoother) is a **linear,
        symmetric-positive-definite** problem, so the inherited
        ``newtonls / gmres / gamg`` default is unnecessarily heavy — GAMG
        setup/repartition dominates cost and memory at MPI scale, which is the
        bottleneck for repeated post-processing projections (UW3 issue #156).
        This replaces it with ``ksponly + CG + a cheap preconditioner`` — the
        right tool for the mass/Helmholtz matrix — and removes the now-unused
        GAMG options.

        Opt-in: the default ``SNES_Scalar`` solver stack is unchanged for code
        that relies on it. Call this on a projector used purely for output /
        post-processing.

        Parameters
        ----------
        pc : str, default "jacobi"
            Preconditioner. ``"jacobi"`` is fine for a well-conditioned mass
            matrix; use ``"bjacobi"`` or ``"icc"`` if CG iteration counts climb
            on distorted or high-degree meshes.
        rtol : float, default 1e-10
            KSP relative tolerance.

        Returns
        -------
        self (so the call can be chained).
        """
        self.petsc_options["snes_type"] = "ksponly"
        self.petsc_options["ksp_type"] = "cg"
        self.petsc_options["pc_type"] = pc
        self.petsc_options["ksp_rtol"] = rtol
        # GAMG-specific options are now unused; remove them to avoid PETSc
        # "unused option" warnings (and any stale AMG configuration).
        for _k in (
            "pc_gamg_type",
            "pc_gamg_repartition",
            "pc_gamg_agg_nsmooths",
            "pc_mg_type",
        ):
            try:
                self.petsc_options.delValue(_k)
            except Exception:
                pass
        return self

    @property
    def smoothing(self):
        r"""Smoothing coefficient :math:`\alpha` of the screened-Poisson form.

        The projection solves
        :math:`u - \nabla\!\cdot\!(\alpha\,\nabla u) = \tilde f`, so
        :math:`\alpha` has dimensions of **length²** and the implied
        smoothing length is :math:`L = \sqrt{\alpha}`. The free-space
        Green's function decays as :math:`\exp(-r/L)`, giving the
        projection the action of a Gaussian-like convolution of width
        :math:`L` — without ever forming the kernel.

        See the class docstring for the full derivation.

        Two usage patterns
        ~~~~~~~~~~~~~~~~~~

        * **Pure L2 projection** — ``smoothing = 0`` (or omit). No
          regularisation; ``u`` is the best L2 fit to ``ũ``.
        * **Genuine length-scale smoother** — set
          :attr:`smoothing_length` to the desired physical length
          (unit-aware), or equivalently
          ``smoothing = L**2``. The output is ``ũ`` smoothed at
          scale ``L``.

        .. note::

           Historical UW3 code occasionally sets ``smoothing`` to a
           tiny number (e.g. ``1e-6``) as a *numerical* regulariser
           against rank deficiency. That value corresponds to
           :math:`L \approx 10^{-3}` in the problem's ND length
           units — almost always well below the cell size, so it
           does no useful smoothing. Use a true sub-grid value only
           if you need that regularisation; for filtering, use
           :attr:`smoothing_length`.
        """
        return self._smoothing

    @smoothing.setter
    def smoothing(self, smoothing_factor):
        """Set the smoothing regularization parameter."""
        self._set_smoothing(smoothing_factor)

    @property
    def smoothing_length(self):
        r"""Smoothing length scale :math:`L` (length units, **unit-aware**).

        L-valued view on :attr:`smoothing` with the convention
        :math:`L = \sqrt{\alpha}`. Setting ``smoothing_length = L``
        is equivalent to setting ``smoothing = L**2``, but is the
        natural physical knob because :math:`L` is what the
        smoother actually filters by.

        Mathematical meaning
        --------------------

        The projection then solves the screened-Poisson equation

        .. math::

            u \;-\; L^{2}\,\nabla^{2} u \;=\; \tilde f,

        whose Green's function decays as :math:`\exp(-r/L)`. In
        practice this acts like a Gaussian convolution of width
        :math:`L`:

        * features in :math:`\tilde f` with spatial scale
          :math:`\ll L` are damped (roughly as
          :math:`1/(1+k^{2}L^{2})` for a wavenumber :math:`k`);
        * features with scale :math:`\gg L` are preserved;
        * features at :math:`\sim L` are attenuated by a factor
          near ``1/2``.

        Choosing :math:`L` smaller than the local mesh size has
        essentially no effect (the field is already band-limited
        by the discretisation). A useful default for *light*
        de-noising is :math:`L \approx 1\!-\!2\,h`, where
        :math:`h` is a representative cell size.

        Units
        -----

        The setter accepts a plain number (assumed already
        non-dimensional), a pint ``Quantity`` with length units,
        or any unit-aware object understood by
        :func:`underworld3.non_dimensionalise`. Internally the
        squared non-dimensional value is stored in
        ``self._smoothing`` (so ``smoothing`` and
        ``smoothing_length`` stay consistent).

        The getter returns a Pint ``Quantity`` with length units
        when a scaling context is configured; otherwise the plain
        non-dimensional float :math:`\sqrt{\alpha}`.
        """
        return self._get_smoothing_length()

    @smoothing_length.setter
    def smoothing_length(self, L):
        """Set the smoothing length scale.

        Accepts a Pint Quantity (with length units), a UnitAware
        scalar, or a plain non-dimensional number. The value is
        non-dimensionalised through the active scaling context
        before being squared and stored as ``self._smoothing``.
        """
        self._set_smoothing_length(L)

    @property
    def uw_weighting_function(self):
        """Weighting function applied during projection."""
        return self._uw_weighting_function

    @uw_weighting_function.setter
    def uw_weighting_function(self, user_uw_function):
        """Set the weighting function for the projection."""
        self._needs_function_rewire = True
        self._uw_weighting_function = user_uw_function


## --------------------------------
## Project from pointwise vector
## functions to nodal point unknowns
##
## We can add boundary constraints in the usual way (parent class handles this)
## We can add smoothing (which takes the form of a viscosity term)
## We could consider an incompressibility constraint ... or remove null spaces
## --------------------------------


class SNES_Vector_Projection(_SmoothingLengthMixin, SNES_Vector):
    r"""
    Vector projection solver for mapping vector functions to mesh variables.

    Solves :math:`\mathbf{u} = \tilde{\mathbf{f}}` where
    :math:`\tilde{\mathbf{f}}` is a vector function that can be evaluated
    within an element and :math:`\mathbf{u}` is a vector mesh variable
    with associated shape functions.

    Typically used to obtain a continuous representation of a vector
    function not well-defined at mesh nodes (e.g., gradient or flux
    vectors), or as a length-scale-aware smoother of an existing vector
    field.

    Strong form (screened-Poisson, vector-valued)
    ---------------------------------------------

    .. math::

        \mathbf{u} \;-\; \nabla \cdot \left( \alpha\, \nabla \mathbf{u}
        \right)
        \;+\; \lambda \left( \nabla \cdot \mathbf{u} \right) \mathbf{I}
        \;=\; \tilde{\mathbf{f}} .

    The :math:`\alpha`-term is the same screened-Poisson smoother as
    in :class:`SNES_Projection`, applied component-wise: it has the same
    :math:`L = \sqrt{\alpha}` smoothing-length interpretation and the
    same :math:`\exp(-r/L)` Green's function. The extra :math:`\lambda`
    term is a divergence penalty (see :attr:`penalty`) — set it nonzero
    when you want an approximately solenoidal projection of
    :math:`\tilde{\mathbf{f}}`.

    Setting :math:`\alpha = 0` (and :math:`\lambda = 0`) gives a pure
    pointwise L2 projection. See :class:`SNES_Projection` for the full
    mathematical context; the relationship between :attr:`smoothing`
    (units length²) and :attr:`smoothing_length` (units length) is the
    same as for the scalar projection.

    Parameters
    ----------
    mesh : Mesh
        The computational mesh.
    u_Field : MeshVariable, optional
        Target vector mesh variable for the projection.
    degree : int, default=2
        Polynomial degree for the finite element space.
    verbose : bool, default=False
        Enable verbose output.

    See Also
    --------
    SNES_Projection : Scalar field projection (full mathematical detail).
    SNES_Tensor_Projection : Tensor field projection.
    """

    _solver_terms = (
        ("uw_function", "the function being projected onto the mesh variable"),
        ("smoothing", "screened-Poisson smoothing length alpha (0 = none)"),
    )

    # Measured against its own first residual, as SNES_Projection explains.
    _convergence_reference_rule = "increment"

    @timing.routine_timer_decorator
    def __init__(
        self,
        mesh: uw.discretisation.Mesh,
        u_Field: uw.discretisation.MeshVariable = None,
        degree=2,
        verbose=False,
    ):
        super().__init__(
            mesh,
            u_Field,
            degree,
            verbose,
        )

        self._needs_function_rewire = True
        self._smoothing = 0.0
        self._penalty = 0.0
        self._uw_weighting_function = 1.0
        self._uw_function = sympy.Matrix([[0] * self.mesh.dim])  # Default: project zero vector
        self._constitutive_model = uw.constitutive_models.Constitutive_Model(self.Unknowns)

        return

    # Use Template for persistent read-only template expressions
    F0 = Template(
        r"f_0 \left( \mathbf{u} \right)",
        lambda self: (self.u.sym - self.uw_function) * self.uw_weighting_function,
        "Vector projection pointwise misfit term: f_0(u)",
    )

    F1 = Template(
        r"\mathbf{F}_1\left( \mathbf{u} \right)",
        lambda self: (
            self.smoothing * self.Unknowns.E
            + self.penalty * self.mesh.vector.divergence(self.u.sym) * sympy.eye(self.mesh.cdim)
        ),
        "Vector projection pointwise smoothing term: F_1(u)",
    )

    # Use SymbolicProperty for automatic unwrapping
    uw_function = SymbolicProperty(matrix_wrap=True, doc="Vector function to project onto mesh")

    @property
    def smoothing(self):
        r"""Smoothing coefficient :math:`\alpha` (units **length²**).

        Coefficient of the :math:`\nabla\!\cdot\!(\alpha\,\nabla
        \mathbf u)` term in the vector screened-Poisson equation
        (see the class docstring). Acts component-wise; the
        smoothing length is :math:`L = \sqrt{\alpha}` and the
        Green's function decays as :math:`\exp(-r/L)`.

        Use :attr:`smoothing_length` for the L-valued, unit-aware
        knob. See :attr:`SNES_Projection.smoothing` for the full
        derivation and usage patterns.
        """
        return self._smoothing

    @smoothing.setter
    def smoothing(self, smoothing_factor):
        """Set the smoothing regularization parameter."""
        self._set_smoothing(smoothing_factor)

    @property
    def smoothing_length(self):
        r"""Smoothing length :math:`L` (length units, **unit-aware**).

        L-valued view on :attr:`smoothing`, with
        :math:`L = \sqrt{\alpha}`. The projection then acts as a
        component-wise screened-Poisson smoother
        :math:`\mathbf u - L^{2}\,\nabla^{2}\mathbf u =
        \tilde{\mathbf f}`, i.e. a Gaussian-like convolution of
        width :math:`L` applied to each Cartesian component of
        the input vector field.

        Choose :math:`L \gtrsim h` (a cell size) for noticeable
        smoothing; :math:`L < h` does essentially nothing because
        the discretisation already band-limits at that scale.
        See :attr:`SNES_Projection.smoothing_length` for the full
        mathematical and units discussion.
        """
        return self._get_smoothing_length()

    @smoothing_length.setter
    def smoothing_length(self, L):
        """Set the smoothing length scale (unit-aware)."""
        self._set_smoothing_length(L)

    @property
    def penalty(self):
        r"""Divergence penalty :math:`\lambda` for (approx.) incompressibility.

        Coefficient of the :math:`\lambda (\nabla\!\cdot\!\mathbf u)
        \mathbf I` term in the vector projection. Large positive
        values bias the projection toward
        :math:`\nabla\!\cdot\!\mathbf u = 0`, i.e. a solenoidal
        approximation of :math:`\tilde{\mathbf f}`. Has no length
        interpretation — unlike :attr:`smoothing` it does not
        introduce a filter scale.
        """
        return self._penalty

    @penalty.setter
    def penalty(self, value):
        """Set the divergence penalty parameter."""
        self._needs_function_rewire = True
        symval = sympify(value)
        self._penalty = symval

    @property
    def uw_weighting_function(self):
        """Weighting function applied during projection."""
        return self._uw_weighting_function

    @uw_weighting_function.setter
    def uw_weighting_function(self, user_uw_function):
        """Set the weighting function for the projection."""
        self._needs_function_rewire = True
        self._uw_weighting_function = user_uw_function


class SNES_Tensor_Projection(SNES_Projection):
    r"""
    Tensor projection solver for mapping tensor functions to mesh variables.

    Solves :math:`\mathbf{u} = \tilde{\mathbf{f}}` where
    :math:`\tilde{\mathbf{f}}` is a tensor-valued function that can be
    evaluated within an element and :math:`\mathbf{u}` is a tensor mesh
    variable with associated shape functions.

    Typically used to obtain a continuous representation of a tensor
    function not well-defined at mesh nodes (e.g., stress or strain
    tensors), with optional length-scale smoothing.

    Strong form (screened-Poisson, applied component-wise)
    ------------------------------------------------------

    Internally the solve is decomposed into scalar sub-problems, one per
    tensor component :math:`u_{ij}`; each sub-problem is

    .. math::

        u_{ij} \;-\; \nabla \cdot \left( \alpha\, \nabla u_{ij}
        \right) \;=\; \tilde{f}_{ij},

    identical to :class:`SNES_Projection`. The smoothing length is
    :math:`L = \sqrt{\alpha}` and the Green's function decays as
    :math:`\exp(-r/L)`; setting :math:`\alpha = 0` gives a pure
    pointwise L2 projection. See :class:`SNES_Projection` for the full
    derivation, the choice between :attr:`smoothing` (length²) and
    :attr:`smoothing_length` (length, unit-aware), and guidance on
    picking :math:`L` relative to the cell size.

    Parameters
    ----------
    mesh : Mesh
        The computational mesh.
    tensor_Field : MeshVariable, optional
        Target tensor mesh variable for the projection.
    scalar_Field : MeshVariable, optional
        Scalar work variable used internally.
    degree : int, optional
        Polynomial degree of the scalar work variable. By default the degree
        of ``tensor_Field``, whose components are copied in and out of it
        node for node; a work variable whose nodes are not the tensor's (for
        a discontinuous tensor, or a ``scalar_Field`` of another degree) is
        refused. At degree 0 the gradient of a component is zero, so
        smoothing has no effect.
    verbose : bool, default=False
        Enable verbose output.

    Notes
    -----
    Currently implemented component-wise as there is no native solver
    for tensor unknowns. Each component sees the same :math:`\alpha`,
    so the effective smoothing length :math:`L` is uniform across the
    tensor entries.

    See Also
    --------
    SNES_Projection : Scalar field projection (full mathematical detail).
    SNES_Vector_Projection : Vector field projection.
    """

    @timing.routine_timer_decorator
    def __init__(
        self,
        mesh: uw.discretisation.Mesh,
        tensor_Field: uw.discretisation.MeshVariable = None,
        scalar_Field: uw.discretisation.MeshVariable = None,
        degree=None,
        verbose=False,
    ):
        self.t_field = tensor_Field
        if degree is None:
            degree = tensor_Field.degree if tensor_Field is not None else 2

        super().__init__(
            mesh=mesh,
            u_Field=scalar_Field,
            degree=degree,
            verbose=verbose,
        )

        # Each component is copied between the tensor and the work variable
        # node for node, so the two must have the same nodes.
        if tensor_Field is not None and (
                self.u.degree != tensor_Field.degree
                or bool(self.u.continuous) != bool(tensor_Field.continuous)):
            raise ValueError(
                f"Tensor_Projection: the work variable '{self.u.clean_name}' (degree "
                f"{self.u.degree}, continuous={self.u.continuous}) does not have the nodes "
                f"of the tensor '{tensor_Field.clean_name}' (degree {tensor_Field.degree}, "
                f"continuous={tensor_Field.continuous}). Pass a scalar_Field with the "
                f"tensor's degree and continuity."
            )

        return

    ## Need to over-ride solve method to run over all components

    @timing.routine_timer_decorator
    def solve(self, verbose=False, divergence_retries: int = 0):
        """Solve by projecting each tensor component sequentially.

        Parameters
        ----------
        verbose : bool
        divergence_retries : int, default=0
            Forwarded to each per-component SNES solve. 0 preserves
            legacy behaviour.
        """
        # Loop over the components of the tensor. If this is a symmetric
        # tensor, we'll usually be given the 1d form to prevent duplication

        # if self.t_field.sym_1d.shape != self.uw_function.shape:
        #     raise ValueError(
        #         "Tensor shapes for uw_function and MeshVariable are not the same"
        #     )

        symm = self.t_field.sym.is_symmetric()

        for i in range(self.uw_function.shape[0]):
            for j in range(self.uw_function.shape[1]):

                if symm and j > i:
                    continue

                self.uw_scalar_function = sympy.Matrix([[self.uw_function[i, j]]])

                self.u.array[:, 0, 0] = self.t_field.array[:, i, j]

                # solve the projection for the scalar sub-problem
                super().solve(verbose=verbose)

                self.t_field.array[:, i, j] = self.u.array[:, 0, 0]

        # That might be all ...

    # This is re-defined so it uses uw_scalar_function

    @property
    def F0(self):
        """Pointwise misfit term for scalar subproblem."""
        f0_val = expression(
            r"f_0 \left( \mathbf{u} \right)",
            (self.u.sym - self.uw_scalar_function) * self.uw_weighting_function,
            "Scalar subproblem of tensor projection: f_0(u)",
        )

        # backward compatibility
        self._f0 = f0_val

        return f0_val

    @property
    def F1(self):
        """Pointwise smoothing flux term for scalar subproblem."""
        F1_val = expression(
            r"\mathbf{F}_1\left( \mathbf{u} \right)",
            self.smoothing * self.mesh.vector.gradient(self.u.sym),
            "Scalar subproblem of tensor projection (smoothing): F_1(u)",
        )

        # backward compatibility
        self._f1 = F1_val

        return F1_val

    @property
    def uw_scalar_function(self):
        """Current scalar component function being projected."""
        return self._uw_scalar_function

    @uw_scalar_function.setter
    def uw_scalar_function(self, user_uw_function):
        """Set the scalar component function for current tensor element."""
        self._needs_function_rewire = True
        self._uw_scalar_function = user_uw_function


class SNES_MultiComponent_Projection(_SmoothingLengthMixin, SNES_MultiComponent):
    r"""
    Multi-component projection solver.

    Projects an N-component row-matrix expression onto an N-component
    mesh variable in a **single** SNES solve, sharing one DM across all
    components. Replaces the per-component cycling used by
    :class:`SNES_Tensor_Projection`, which tears down and rebuilds the
    PETSc DM on every inner iteration.

    Strong form (block-diagonal screened Poisson)
    ---------------------------------------------

    There is no cross-component coupling, so each component
    :math:`u_k,\ k=1,\dots,N_c` satisfies the same scalar
    screened-Poisson equation as :class:`SNES_Projection`,

    .. math::

        u_k \;-\; \nabla \cdot \left( \alpha\, \nabla u_k \right)
        \;=\; \tilde f_k.

    Setting :math:`\alpha = 0` gives a pure pointwise L2 projection per
    component. The smoothing length is :math:`L = \sqrt{\alpha}` and the
    Green's function decays as :math:`\exp(-r/L)` — the same Gaussian-like
    convolution interpretation as the scalar case. All components share a
    single :math:`\alpha`, so the smoothing scale :math:`L` is uniform
    across the multi-component target. Use :attr:`smoothing` to set
    :math:`\alpha` (units length²) or :attr:`smoothing_length` for the
    L-valued, unit-aware knob. See :class:`SNES_Projection` for the full
    derivation and guidance.

    Parameters
    ----------
    mesh : Mesh
    u_Field : MeshVariable, optional
        Target ``(1, n_components)`` MATRIX variable. If ``None``, one is
        created.
    n_components : int, optional
        Number of scalar components; required if ``u_Field`` is ``None``.
    degree : int, default=2
    verbose : bool, default=False

    See Also
    --------
    SNES_Projection : Scalar projection (Nc=1) — full mathematical detail.
    SNES_Tensor_Projection : Legacy per-component cycling projector.
    """

    _solver_terms = (
        ("uw_function", "the function being projected onto the mesh variable"),
        ("smoothing", "screened-Poisson smoothing length alpha (0 = none)"),
    )

    # Measured against its own first residual, as SNES_Projection explains.
    _convergence_reference_rule = "increment"

    @timing.routine_timer_decorator
    def __init__(
        self,
        mesh: uw.discretisation.Mesh,
        u_Field: uw.discretisation.MeshVariable = None,
        n_components: int = None,
        degree=2,
        verbose=False,
    ):
        super().__init__(
            mesh,
            u_Field=u_Field,
            n_components=n_components,
            degree=degree,
            verbose=verbose,
        )

        self._needs_function_rewire = True
        self._smoothing = sympify(0)
        self._uw_weighting_function = sympify(1)
        self._uw_function = sympy.zeros(1, self._n_components)
        self._constitutive_model = uw.constitutive_models.Constitutive_Model(self.Unknowns)

    F0 = Template(
        r"f_0 \left( \mathbf{u} \right)",
        lambda self: (self.u.sym - self.uw_function) * self.uw_weighting_function,
        "Per-component projection misfit (row matrix shape (1, Nc)).",
    )

    F1 = Template(
        r"\mathbf{F}_1 \left( \mathbf{u} \right)",
        lambda self: self.smoothing * self.Unknowns.L,
        "Per-component block-diagonal Laplacian smoothing (shape (Nc, dim)).",
    )

    uw_function = SymbolicProperty(
        matrix_wrap=True,
        doc="Row matrix (1, n_components) of expressions to project.",
    )

    @property
    def smoothing(self):
        r"""Smoothing coefficient :math:`\alpha` (units **length²**).

        Coefficient of the :math:`\nabla\!\cdot\!(\alpha\,\nabla
        u_k)` term in each component's screened-Poisson sub-problem
        (see the class docstring). One :math:`\alpha` is shared
        across all :math:`N_c` components, so the implied smoothing
        length :math:`L = \sqrt{\alpha}` is uniform.

        Use :attr:`smoothing_length` for the L-valued, unit-aware
        knob. See :attr:`SNES_Projection.smoothing` for the full
        derivation and the Gaussian-like convolution interpretation.
        """
        return self._smoothing

    @smoothing.setter
    def smoothing(self, value):
        self._set_smoothing(value)

    @property
    def smoothing_length(self):
        r"""Smoothing length :math:`L` (length units, **unit-aware**).

        L-valued view on :attr:`smoothing`, with
        :math:`L = \sqrt{\alpha}`. Each component then satisfies
        :math:`u_k - L^{2}\,\nabla^{2} u_k = \tilde f_k`, i.e. a
        Gaussian-like convolution of width :math:`L` applied
        independently to each component of the multi-component
        target. See :attr:`SNES_Projection.smoothing_length` for the
        full mathematical and units discussion.
        """
        return self._get_smoothing_length()

    @smoothing_length.setter
    def smoothing_length(self, L):
        """Set the smoothing length scale (unit-aware)."""
        self._set_smoothing_length(L)

    @property
    def uw_weighting_function(self):
        """Weighting function applied during projection."""
        return self._uw_weighting_function

    @uw_weighting_function.setter
    def uw_weighting_function(self, value):
        self._needs_function_rewire = True
        self._uw_weighting_function = value


# #################################################
# # Swarm-based advection-diffusion
# # solver based on SNES_Poisson and swarm-variable
# # projection
# #
# #################################################


class SNES_AdvectionDiffusion(SNES_Scalar):
    r"""
    Advection-diffusion equation solver using semi-Lagrangian Crank-Nicolson.

    Implements the characteristics-based method described in Spiegelman & Katz (2006):

    .. math::

        \underbrace{\frac{\partial u}{\partial t} + \left( \mathbf{v} \cdot \nabla
        \right) u}_{\dot{u}} - \nabla \cdot \underbrace{\left[ \boldsymbol{\kappa}
        \nabla u \right]}_{\mathbf{F}} = \underbrace{f}_{\mathbf{h}}

    The flux term :math:`\mathbf{F}` relates diffusive fluxes to gradients in
    :math:`u`. Advective fluxes along the velocity field :math:`\mathbf{v}` are
    handled in the :math:`\dot{u}` term.

    The time derivative :math:`\dot{u}` involves upstream sampling to find
    :math:`u^*`, the value of :math:`u` at points which later arrive at mesh
    nodes. This is achieved using a hidden swarm variable advected backwards
    from nodal points automatically during solve.

    Parameters
    ----------
    mesh : Mesh
        The computational mesh.
    u_Field : MeshVariable
        Mesh variable for the transported scalar.
    V_fn : MeshVariable or sympy.Basic
        Velocity field for advection.
    order : int, default=1
        Time integration order. Note the scheme has **two** order knobs that
        must be paired consistently (see ``theta``):

        - the advective time-derivative ``DuDt`` carries the **BDF** order of
          the backward difference along the characteristic;
        - the diffusive flux ``DFDt`` carries the **Adams-Moulton/θ** flux
          integrator.

        When ``DuDt`` is built internally (``DuDt=None``) it is fixed at BDF
        order 1, so this ``order`` raises only the *flux* AM order — i.e.
        ``order=1, theta=0.5`` is the canonical **SLCN** (BDF1 difference +
        Crank-Nicolson flux), the standard second-order scheme. To run
        **SL-BDF2** (BDF2 difference + Backward-Euler-centred flux, second
        order without CN's spurious resonance) supply an explicit order-2
        ``DuDt`` and set ``theta=1.0`` on the flux:

        .. code-block:: python

           duDt = uw.systems.ddt.SemiLagrangian(
               mesh, T.sym, V_fn, vtype=uw.VarType.SCALAR,
               degree=T.degree, continuous=T.continuous, order=2)
           adv = uw.systems.AdvDiffusionSLCN(mesh, T, V_fn, DuDt=duDt, order=1)
           adv.DFDt.theta = 1.0   # flux implicit at n+1 (BDF2-consistent)

        A BDF2 stencil with a Crank-Nicolson flux (``order=2`` + ``theta=0.5``)
        centres the two sides at different times and is **not** a consistent
        second-order scheme. See
        ``docs/advanced/semi-lagrangian-time-integration.md``.
    restore_points_func : callable, optional
        Function to restore particles to valid domain.
    verbose : bool, default=False
        Enable verbose output.
    DuDt : SemiLagrangian_DDt or Lagrangian_DDt, optional
        Time derivative operator for the unknown.
    DFDt : SemiLagrangian_DDt or Lagrangian_DDt, optional
        Time derivative operator for the flux.
    monotone_mode : str or None, optional
        Monotonicity limiter for the semi-Lagrangian trace-back.
        Forwarded to the internally-constructed ``SemiLagrangian_DDt``
        instances for ``DuDt`` and ``DFDt``.

        - ``None`` (default): pure FE trace-back. Can overshoot at
          non-nodal upstream points in cells with sharp gradients
          (e.g. thin boundary layers in deformed cells); legacy
          behaviour.
        - ``"clamp"``: clip the FE trace-back result to the range of
          the ``psi_star`` DOFs on the closure of the cell containing
          the departure point (#682; ``UW_MONOTONE_CLAMP_BOUND=nearest``
          restores the earlier ``dim + 1`` nearest DOFs, to reproduce old
          results only). Bit-identical to pure FE in smooth regions;
          bounds overshoots where the FE interpolant would otherwise
          leave the local data range.
        - ``"pick"``: keep the FE result where in-bounds; for
          out-of-bounds DOFs only, re-evaluate via Shepard's-method
          RBF. More conservative than clamp at the catastrophe edge.

        When a user supplies a pre-built ``DuDt``, this kwarg is
        applied to the internally-constructed ``DFDt`` only — the
        user's ``DuDt`` already encodes whatever ``monotone_mode``
        it was constructed with.
    theta : float, default=0.5
        Adams-Moulton theta for the diffusive flux at order 1.
        Forwarded to the internally-constructed
        ``SemiLagrangian_DDt`` instances (same forwarding rule as
        ``monotone_mode``).

        - ``0.5`` (default): Crank-Nicolson, A-stable but not
          L-stable. Second-order accurate. Rings on stiff modes
          with sharp gradients (negative amplification factor).
        - ``1.0``: Backward Euler, L-stable, monotone for the
          diffusive flux. First-order accurate. Recommended when
          SLCN+CN ringing dominates the discretisation error.
        - ``0.0``: Forward Euler — unstable for stiff diffusion;
          included for completeness.
    old_frame_traceback : bool, default=False
        Use the old-frame semi-Lagrangian reach-back for the advective
        ``DuDt`` history on a moving mesh (free surface or interior-node
        adaptation). Forwarded to the internally-constructed ``DuDt``
        only — the diffusive ``DFDt`` keeps the standard ALE path
        (validated sufficient at Ra=1e5; the unstable mode rides the
        advective scalar, not the dissipative flux).

        When ``True``, the trace-back computes the departure foot from
        the PHYSICAL velocity and samples ``psi_star`` on the mesh
        ephemerally restored to the previous-step geometry, instead of
        the lossy ``v_mesh = Δx/dt`` fold on the new mesh. This cures the
        high-Ra free-surface convection blow-up (T leaves [0,1] ~step 20
        at Ra=1e5). **Contract:** pass the physical velocity as
        ``V_fn`` (NOT ``v − v_mesh``) — the old-frame trace-back must not
        double-compensate the mesh motion. See
        ``docs/developer/design/lagged-clone-sl-history.md``.

    Notes
    -----
    - The diffusivity :math:`\kappa` is set via the ``constitutive_model`` property
    - Sources :math:`f` can be any sympy expression involving mesh/swarm variables

    References
    ----------
    Spiegelman, M., & Katz, R. F. (2006). A semi-Lagrangian Crank-Nicolson
    algorithm for the numerical solution of advection-diffusion problems.
    *Geochemistry, Geophysics, Geosystems*, 7(4).
    https://doi.org/10.1029/2005GC001073

    Bonaventura, L., Calzola, E., Carlini, E., & Ferretti, R. (2021). Second
    order fully semi-Lagrangian discretizations of advection-diffusion-reaction
    systems. *Journal of Scientific Computing*, 88, 23.
    https://doi.org/10.1007/s10915-021-01518-8 (SL-BDF2 vs SL-CN).

    See Also
    --------
    SNES_Diffusion : Pure diffusion solver without advection.
    SNES_Navier_Stokes : Full momentum advection-diffusion.
    """

    _solver_terms = (
        ("f", "volumetric source term"),
        ("V_fn", "advecting velocity"),
    )


    @timing.routine_timer_decorator
    def __init__(
        self,
        mesh: uw.discretisation.Mesh,
        u_Field: uw.discretisation.MeshVariable,
        V_fn: Union[uw.discretisation.MeshVariable, sympy.Basic],  # Should be a sympy function
        order: int = 1,
        restore_points_func: Callable = None,
        verbose=False,
        DuDt: Union[SemiLagrangian_DDt, Lagrangian_DDt] = None,
        DFDt: Union[SemiLagrangian_DDt, Lagrangian_DDt] = None,
        monotone_mode: Optional[str] = None,
        theta: float = 0.5,
        old_frame_traceback: bool = False,
    ):
        ## Parent class will set up default values etc
        super().__init__(
            mesh,
            u_Field,
            u_Field.degree,
            verbose,
            DuDt=DuDt,
            DFDt=DFDt,
        )

        if isinstance(V_fn, uw.discretisation.MeshVariable):
            self._V_fn = V_fn.sym
        else:
            self._V_fn = V_fn

        # default values for properties
        self.f = sympy.Matrix.zeros(1, 1)

        self._constitutive_model = None

        # These are unique to the advection solver
        self._delta_t = expression(R"\Delta t", 0, "Physically motivated timestep")
        self._needs_function_rewire = True

        self.restore_points_to_domain_func = restore_points_func
        ### Setup the history terms ... This version should not build anything
        ### by default - it's the template / skeleton

        ## NB - Smoothing is generally required for stability. 0.0001 is effective
        ## at the various resolutions tested.

        if DuDt is None:
            self.Unknowns.DuDt = SemiLagrangian_DDt(
                self.mesh,
                u_Field.sym,  # Symbolic expression - SemiLagrangian evaluates this at each update
                self._V_fn,
                vtype=uw.VarType.SCALAR,
                degree=u_Field.degree,
                continuous=u_Field.continuous,
                varsymbol=u_Field.symbol,
                verbose=verbose,
                bcs=self.essential_bcs,
                order=1,
                smoothing=0.0,
                monotone_mode=monotone_mode,
                theta=theta,
                old_frame_traceback=old_frame_traceback,
            )

        else:
            # validation
            if order is None:
                order = DuDt.order

            else:
                if DuDt.order < order:
                    raise RuntimeError(
                        f"DuDt supplied is order {DuDt.order} but order requested is {order}"
                    )

            self.Unknowns.DuDt = DuDt

        # Flux placeholder: cdim-sized to match the embedded-coord
        # flux vector (volume meshes have dim==cdim so this is
        # unchanged; manifold meshes have cdim > dim and need the
        # extra component).
        self.Unknowns.DFDt = SemiLagrangian_DDt(
            self.mesh,
            sympy.Matrix([[0] * self.mesh.cdim]),  # Actual function is not defined at this point
            self._V_fn,
            vtype=uw.VarType.VECTOR,
            degree=u_Field.degree,
            continuous=True,
            # The default is now to match the above and avoid
            # any use of projection.
            # swarm_degree=u_Field.degree - 1,
            # swarm_continuous=False,
            varsymbol=rf"{{F[ {self.u.symbol} ] }}",
            verbose=verbose,
            bcs=None,
            order=order,
            smoothing=0.0,
            monotone_mode=monotone_mode,
            theta=theta,
        )

        # Phase-2 remesh: the advected field must ride the mesh (CARRY)
        # coherently with its own semi-Lagrangian history (psi_star,
        # already CARRY + managed). Under the default REMAP it would be
        # geometrically re-interpolated onto the new node positions AND
        # then have v_mesh = Δx/dt subtracted in the next trace-back —
        # a DOUBLE compensation for the mesh motion, inconsistent with
        # the once-compensated CARRY'd history. Stamping it CARRY +
        # managed-by-DuDt makes deform()/adapt transfer it on the single
        # ALE trace-back path (and REMAP it correctly on an OT opt-out
        # reset). Only meaningful when DuDt traces back (SemiLagrangian);
        # Eulerian/Lagrangian fields keep the default policy.
        if isinstance(self.Unknowns.DuDt, SemiLagrangian_DDt):
            from underworld3.discretisation.remesh import RemeshPolicy
            self.u.remesh_policy = RemeshPolicy.CARRY
            self.u._remesh_managed_by = self.Unknowns.DuDt

        # The value and flux histories follow the same velocity from the
        # same nodes: one characteristic trace serves both (each term keeps
        # its own mathematics; only the departure points and the cached
        # velocity levels are shared). The solver delimits the steps.
        self._characteristics = uw.systems.ddt.share_characteristics(
            self.Unknowns.DuDt, self.Unknowns.DFDt
        )

        return

    def _flux_history_is_read(self):
        """Whether the weak form reads the old-level flux this step: only the
        theta rule with theta < 1 does (BDF orders and theta = 1 weight the
        old levels by zero). An unread flux history is a derived quantity
        (the flux of the value history) and is not traced or sampled; when
        theta later drops below 1 it initialises from the field then."""
        d = self.Unknowns.DFDt
        if getattr(d, "integrator", "am") == "bdf":
            return False
        theta = getattr(d, "theta", 0.5)
        return theta is None or float(theta) < 1.0

    @property
    def F0(self):
        """Pointwise source term including time derivative."""
        f0 = expression(
            r"f_0 \left( \mathbf{u} \right)",
            -self.f + self.DuDt.bdf(0) / self.delta_t,
            "Poisson pointwise force term: f_0(u)",
        )

        # backward compatibility
        self._f0 = f0

        return f0

    @property
    def F1(self):
        """Pointwise diffusive flux term (Adams-Moulton integration)."""
        F1_val = expression(
            r"\mathbf{F}_1\left( \mathbf{u} \right)",
            self.DFDt.adams_moulton_flux(),
            "Poisson pointwise flux term: F_1(u)",
        )

        # backward compatibility
        self._f1 = F1_val

        return F1_val

    def adv_diff_slcn_problem_description(self):
        """Build residual terms for advection-diffusion FEM assembly."""
        # f0 residual term
        self._f0 = self.F0.sym

        # f1 residual term
        self._f1 = self.F1.sym

        return

    @property
    def f(self):
        r"""Source term for the advection-diffusion equation.

        The source :math:`f` appears on the right-hand side:

        .. math::
            \frac{\partial u}{\partial t} + \mathbf{V} \cdot \nabla u
            = \nabla \cdot (\kappa \nabla u) + f

        Returns
        -------
        sympy.Matrix
            Source term expression.
        """
        return self._f

    @f.setter
    def f(self, value):
        """Set the volumetric source term."""
        self._needs_function_rewire = True
        # a quantity, raw pint included, is converted by its own dimension (#1306)
        self._f = sympy.Matrix((_source_term_in_model_units(value, self),))

    @property
    def V_fn(self):
        r"""Velocity field for advection.

        The advection velocity :math:`\mathbf{V}` transports the scalar
        field :math:`u`. Can be a MeshVariable or symbolic expression.

        Returns
        -------
        sympy.Matrix
            Velocity vector expression.
        """
        return self._V_fn

    @V_fn.setter
    def V_fn(self, value):
        """
        Set the velocity function for advection.

        Parameters:
        -----------
        value : uw.discretisation.MeshVariable or sympy.Basic
            Velocity field as either a MeshVariable or sympy expression
        """
        self.is_setup = False  # Mark as needing setup when velocity changes
        if isinstance(value, uw.discretisation.MeshVariable):
            self._V_fn = value.sym
        else:
            self._V_fn = value

    @property
    def delta_t(self):
        r"""Timestep for time integration.

        The timestep :math:`\Delta t` controls the temporal discretization.
        For explicit advection, this should satisfy the CFL condition:

        .. math::
            \Delta t < \frac{h}{|\mathbf{V}|}

        where :math:`h` is the element size and :math:`|\mathbf{V}|` is the
        velocity magnitude.

        Returns
        -------
        UWexpression
            Timestep value.

        See Also
        --------
        estimate_dt : Computes a stable timestep automatically.
        """
        return self._delta_t

    @delta_t.setter
    def delta_t(self, value):
        """Set the timestep (handles unit conversion if provided)."""
        dt = _nondimensionalise_timestep(value)
        if not (_timestep_is_a_constant(dt)
                and _timestep_is_a_constant(self._delta_t.sym)):
            self._needs_function_rewire = True
        self._delta_t.sym = dt

    @timing.routine_timer_decorator
    def estimate_dt(self, direction_aware: bool = False, percentile: float = 0.0):
        r"""
        Estimate an appropriate timestep for the advection-diffusion solver.

        This is an implicit solver so the returned :math:`\delta t` is the
        minimum of:

        - :math:`\delta t_{\textrm{diff}}`: typical time for diffusion across an element
        - :math:`\delta t_{\textrm{adv}}`: typical element-crossing time for a fluid parcel

        Parameters
        ----------
        direction_aware : bool, default False
            If True, the advective dt uses the per-cell extent
            *along the local velocity direction* — `h_eff_c =
            max_i(s_i) - min_i(s_i)` where `s_i = (x_i -
            centroid) · v̂` over the cell vertices. This is the
            distance material actually traverses through the cell
            per unit ``|v|``, and is **always ≥ the isotropic
            mesh._cell_radii estimate**, by 1.5–3× for equant cells
            (geometric factor) and up to ~10× for cells that the
            mover has stretched along the flow direction. On
            adapted meshes the gain is substantial; on uniform
            meshes it's the geometric factor only. Off by
            default to preserve historical behaviour; safe to
            enable everywhere once validated.
        percentile : float, default 0.0
            How the per-element timesteps are reduced to one global
            value. ``0`` (the default) takes the strict global
            MINIMUM — a single cell sets the limit. A value ``> 0``
            takes that global percentile of the per-element dt
            instead (``50`` = median), so a few anisotropic sliver
            cells (velocity *across* a thin cell) cannot collapse
            the timestep. SLCN is unconditionally stable, and
            ``direction_aware`` already credits cells stretched
            *along* the flow — together they give an
            orientation-aware, sliver-robust timestep.

        Returns
        -------
        pint.Quantity or float
            The recommended timestep with physical time units if a model
            with reference scales is available, otherwise nondimensional.
        """

        dt_estimate, dt_adv, dt_diff = _advective_diffusive_dt(
            self.constitutive_model.K, self.V_fn, self.mesh,
            direction_aware=direction_aware, percentile=percentile)

        # Store for user inspection
        self.dt_adv = dt_adv if not np.isinf(dt_adv) else 0.0
        self.dt_diff = dt_diff if not np.isinf(dt_diff) else 0.0

        # Both infinite (no velocity and no diffusivity): nothing to bound
        if np.isinf(dt_estimate):
            return np.inf

        return _dimensionalise_dt(dt_estimate)

    @timing.routine_timer_decorator
    def solve(
        self,
        zero_init_guess: bool = None,
        timestep: float = None,
        _force_setup: bool = False,
        _evalf=False,
        verbose=False,
        divergence_retries: int = 0,
    ):
        """
        Generates solution to constructed system.

        Params
        ------
        zero_init_guess:
            If `True`, a zero initial guess will be used for the
            system solution. Otherwise, the current values of `self.u` will be used.
        divergence_retries:
            If SNES reports DIVERGED, retry with warm start up to this
            many times. 0 preserves legacy behaviour.
        """

        if timestep is not None and timestep != self.delta_t:
            self.delta_t = timestep  # this will force an initialisation because the functions need to be updated

        if _force_setup:
            self._needs_function_rewire = True

        if not self.constitutive_model._solver_is_setup:
            self._needs_function_rewire = True
            self.DFDt.psi_fn = _history_psi_fn(self.constitutive_model)

        # Through _build, which destroys the old SNES before it makes a new one;
        # the setup run here before left it alive, a whole SNES per rebuild (#1026).
        self._build(verbose)

        # Update History / Flux History terms
        # SemiLagrange and Lagrange may have different sequencing.

        trace = getattr(self, "_characteristics", None)
        if trace is not None:
            trace.begin_step(timestep)
        self.DuDt.update_pre_solve(timestep, verbose=verbose, evalf=_evalf)
        if self._flux_history_is_read():
            self.DFDt.update_pre_solve(timestep, verbose=verbose, evalf=_evalf)
        if trace is not None:
            trace.finish_step()

        super().solve(zero_init_guess, _force_setup,
                      divergence_retries=divergence_retries)

        _invalidate_solution_cache(self.u)

        self.DuDt.update_post_solve(timestep, verbose=verbose, evalf=_evalf)
        self.DFDt.update_post_solve(timestep, verbose=verbose, evalf=_evalf)

        self.is_setup = True
        self.constitutive_model._solver_is_setup = True

        return


class SNES_AdvectionDiffusion_Swarm(SNES_AdvectionDiffusion):
    r"""Advection-diffusion with the value history carried on a swarm.

    The particle counterpart of :class:`SNES_AdvectionDiffusion` (semi-Lagrangian,
    ``AdvDiffusionSLCN``) and :class:`SNES_AdvectionDiffusion_Composed`
    (streamline-upwind, ``AdvDiffusion``). The advected quantity's history rides
    on a swarm of material points through a :class:`~underworld3.systems.ddt.Lagrangian_Swarm`
    manager: after each solve the scalar is read at the particles and, on the next
    advection, carried with them.

    The swarm is **supplied by the caller and advected by its owner** — it is the
    material swarm of a coupled model, not a private one created here (creating a
    private swarm would defeat the purpose of a particle solver, which is to share
    the one swarm every field rides on). This solver does not advect the swarm: in
    a coupled model the flow solver advects it once a step; in a standalone run,
    advect it yourself before each ``solve()``.

    ``particle_update`` and ``step_averaging`` set how the mesh solution returns to
    the particles. The default, PIC with ``step_averaging=1``, gives every particle
    the full mesh solution each step, so the diffusion the mesh applied is captured
    (a half-blend keeps the particle's old, sharper value and under-diffuses). Use
    ``particle_update="flip"`` with ``residual_retention`` near
    ``exp(-kappa dt pi^2 / h^2)`` to keep the sub-cell sharpness of a
    weakly-diffusing field while still diffusing it correctly.

    Geometry note: where the flow crosses the domain boundary, particles
    advecting out are clamped against the wall and pile up in a thin layer, and a
    high-degree per-cell projection of that layer overshoots (see ``proxy_degree``).
    With the default degree-1 projection the solver holds a rotating square (which
    the flow crosses on all four sides) as well as a disc, though a domain the flow
    keeps well filled — a disc or annulus under rotation — is still the accurate
    choice: there the rotating diffusing Gaussian matches the SLCN and SUPG solvers
    over a full revolution.

    Parameters
    ----------
    mesh, u_Field, V_fn, order, theta, restore_points_func, verbose
        As for :class:`SNES_AdvectionDiffusion`.
    swarm : underworld3.swarm.Swarm
        The material swarm the history rides on. Required. Pass it EMPTY: the
        solver declares its history variable on it, and swarm variables must be
        declared before ``swarm.populate()``. Construct the solver, then populate
        the swarm, then advect it each step (the flow solver does this in a
        coupled model). The solver does NOT advect the swarm and does NOT diffuse
        anything until a :class:`~underworld3.constitutive_models.DiffusionModel`
        is assigned to ``constitutive_model`` (as for :class:`SNES_AdvectionDiffusion`).
    particle_update : {"pic", "flip"}, default "pic"
        How the mesh solution updates the particles after a solve.
    step_averaging : int, default 1
        PIC blend length; 1 takes the whole mesh solution each step.
    residual_retention : float, default 1.0
        FLIP residual scale (1 = full FLIP, 0 = PIC).
    proxy_location : {"cells", "nodes", "integration_points"}, default "cells"
        Where the swarm history's proxy mesh variable lives.
    proxy_degree : int, default 1
        Polynomial degree of the per-cell fit that projects the particle history
        onto the mesh. Kept LOW on purpose: a high-degree per-cell least-squares
        fit needs its particles to span the cell in every direction, and where
        the flow clamps particles into a thin layer against a wall (an outflow
        boundary) they lie on a line, so a degree-2 fit is only mildly
        ill-conditioned — under the projector's guard — and overshoots the nodal
        value, which then feeds the solve and diverges. Degree 1 needs three
        spanning points, is well conditioned on the clamped layer, and holds a
        rotating square (where the flow crosses the boundary) that degree 2 blows
        up. Raise it for extra accuracy only where the flow keeps every cell's
        particles well spread (a disc under rotation).
    """

    @timing.routine_timer_decorator
    def __init__(
        self,
        mesh: uw.discretisation.Mesh,
        u_Field: uw.discretisation.MeshVariable,
        V_fn,
        swarm: uw.swarm.Swarm,
        order: int = 1,
        particle_update: str = "pic",
        step_averaging: int = 1,
        residual_retention: float = 1.0,
        proxy_location: str = "cells",
        proxy_degree: int = 1,
        restore_points_func: Callable = None,
        verbose=False,
        theta: float = 0.5,
    ):
        if swarm is None:
            raise ValueError(
                "SNES_AdvectionDiffusion_Swarm needs a swarm to carry the history on; "
                "pass the material swarm (this solver does not create a private one). "
                "Use AdvDiffusionSLCN for the mesh-based semi-Lagrangian scheme.")
        if int(step_averaging) < 1:
            raise ValueError(f"step_averaging must be >= 1, not {step_averaging!r}")
        if abs(float(theta) - 0.5) > 1e-12:
            warnings.warn(
                "theta only sets the diffusive-flux time integration here; the swarm "
                "value history is fixed Crank-Nicolson (theta=0.5). The two will be "
                "inconsistent for theta != 0.5.", stacklevel=2)
        DuDt = Lagrangian_Swarm_DDt(
            swarm=swarm,
            psi_fn=u_Field.sym,
            vtype=uw.VarType.SCALAR,
            degree=proxy_degree,
            continuous=u_Field.continuous,
            varsymbol=u_Field.symbol,
            verbose=verbose,
            order=order,
            step_averaging=step_averaging,
            proxy_location=proxy_location,
            proxy_sampling="reconstruct",
            particle_update=particle_update,
            residual_retention=residual_retention,
        )
        super().__init__(
            mesh,
            u_Field,
            V_fn,
            order=order,
            restore_points_func=restore_points_func,
            verbose=verbose,
            DuDt=DuDt,
            theta=theta,
        )
        self.swarm = swarm
        self._last_swarm_key = None
        self._warned_static_swarm = False

    def _swarm_position_key(self):
        c = np.asarray(self.swarm._particle_coordinates.data)
        return (c.shape, float(c.sum()), float((c * c).sum()))

    @timing.routine_timer_decorator
    def solve(self, *args, **kwargs):
        # The solver does not advect the swarm (its owner does). If the swarm has
        # not moved since the last solve, the material history is not being
        # transported: warn once rather than return a plausible, un-advected field.
        key = self._swarm_position_key()
        if (self._last_swarm_key is not None and key == self._last_swarm_key
                and not self._warned_static_swarm):
            warnings.warn(
                "AdvDiffusionSwarm: the swarm has not moved since the last solve, so the "
                "material history is not being transported. Advect the swarm before each "
                "solve() (swarm.advection(V, dt) in a standalone run; the flow solver in a "
                "coupled model). This warning is issued once.", stacklevel=2)
            self._warned_static_swarm = True
        self._last_swarm_key = key
        return super().solve(*args, **kwargs)


class SNES_Diffusion(SNES_Scalar):
    r"""
    Diffusion equation solver using mesh-based finite elements.

    Solves the scalar diffusion equation:

    .. math::

        \underbrace{\frac{\partial u}{\partial t}}_{\dot{f}}
        - \nabla \cdot \underbrace{\left[ \boldsymbol{\kappa} \nabla u
        \right]}_{\mathbf{F}} = \underbrace{f}_{h}

    The flux term :math:`\mathbf{F}` relates diffusive fluxes to gradients
    in the unknown :math:`u`.

    Parameters
    ----------
    mesh : Mesh
        The computational mesh.
    u_Field : MeshVariable
        Mesh variable for the diffusing scalar.
    order : int, default=1
        Time integration order.
    theta : float, default=0.0
        Time integration parameter (0=explicit, 0.5=Crank-Nicolson, 1=implicit).
        With the default symbolic flux history it has no effect: the history
        term is the current flux, so every step is backward Euler (#1029).
    evalf : bool, default=False
        Numerically evaluate symbolic expressions during setup.
    verbose : bool, default=False
        Enable verbose output.
    DuDt : Eulerian_DDt, SemiLagrangian_DDt, or Lagrangian_DDt, optional
        Time derivative operator for the unknown.
    DFDt : Eulerian_DDt, SemiLagrangian_DDt, or Lagrangian_DDt, optional
        Time derivative operator for the flux.

    Notes
    -----
    - The diffusivity :math:`\kappa` is set via the ``constitutive_model`` property
    - Sources :math:`f` can be any sympy expression involving mesh/swarm variables

    See Also
    --------
    SNES_AdvectionDiffusion : Adds advection transport.
    SNES_Poisson : Steady-state diffusion (no time derivative).
    """

    _solver_terms = (
        ("f", "volumetric source term"),
    )


    @timing.routine_timer_decorator
    def __init__(
        self,
        mesh: uw.discretisation.Mesh,
        u_Field: uw.discretisation.MeshVariable,
        order: int = 1,
        theta: float = 0.0,
        evalf: Optional[bool] = False,
        verbose=False,
        DuDt: Union[Eulerian_DDt, SemiLagrangian_DDt, Lagrangian_DDt] = None,
        DFDt: Union[Eulerian_DDt, SemiLagrangian_DDt, Lagrangian_DDt] = None,
    ):
        ## Parent class will set up default values etc
        super().__init__(
            mesh,
            u_Field,
            u_Field.degree,
            verbose,
            DuDt=DuDt,
            DFDt=DFDt,
        )

        # default values for properties
        self.f = sympy.Matrix.zeros(1, 1)

        self._constitutive_model = None

        self.theta = theta

        # These are unique to the advection solver
        self._delta_t = expression(R"\Delta t", 0, "Physically motivated timestep")
        self._needs_function_rewire = True

        ### Setup the history terms ... This version should not build anything
        ### by default - it's the template / skeleton

        ## NB - Smoothing is generally required for stability. 0.0001 is effective
        ## at the various resolutions tested.

        if DuDt is None:
            self.Unknowns.DuDt = Eulerian_DDt(
                self.mesh,
                u_Field,
                vtype=uw.VarType.SCALAR,
                degree=u_Field.degree,
                continuous=u_Field.continuous,
                varsymbol=u_Field.symbol,
                verbose=verbose,
                evalf=evalf,
                bcs=self.essential_bcs,
                order=order,
                smoothing=0.0,
            )

        else:
            # validation
            if order is None:
                order = DuDt.order

            else:
                if DuDt.order < order:
                    raise RuntimeError(
                        f"DuDt supplied is order {DuDt.order} but order requested is {order}"
                    )

            self.Unknowns.DuDt = DuDt

        if DFDt is None:
            # Flux placeholder must match the flux dimension (cdim — the
            # embedded coordinate space), not the topological dim. On
            # volume meshes dim==cdim so this is unchanged.
            self.Unknowns.DFDt = Symbolic_DDt(
                sympy.Matrix([[0] * self.mesh.cdim]),
                varsymbol=rf"{{F[ {self.u.symbol} ] }}",
                theta=theta,
                bcs=None,
                order=order,
            )
            ### solution unable to solve after n timesteps, due to the projection of flux term (???)
            # self.Unknowns.DFDt = Eulerian_DDt(
            #     self.mesh,
            #     sympy.Matrix(
            #         [[0] * self.mesh.dim]
            #     ),  # Actual function is not defined at this point
            #     vtype=uw.VarType.VECTOR,
            #     degree=u_Field.degree,
            #     continuous=u_Field.continuous,
            #     varsymbol=rf"{{F[ {self.u.symbol} ] }}",
            #     theta=theta,
            #     evalf=evalf,
            #     verbose=verbose,
            #     bcs=None,
            #     order=order,
            #     smoothing=0.0,
            # )

        return

    @property
    def F0(self):
        """Pointwise source term including time derivative."""
        f0 = expression(
            r"f_0 \left( \mathbf{u} \right)",
            -self.f + self.DuDt.bdf() / self.delta_t,
            "Diffusion pointwise force term: f_0(u)",
        )

        # backward compatibility
        self._f0 = f0

        return f0

    @property
    def F1(self):
        """Pointwise diffusive flux term."""
        F1_val = expression(
            r"\mathbf{F}_1\left( \mathbf{u} \right)",
            self.DFDt.adams_moulton_flux(),
            "Diffusion pointwise flux term: F_1(u)",
        )

        # backward compatibility
        self._f1 = F1_val

        return F1_val

    @property
    def f(self):
        """Source term for the diffusion equation."""
        return self._f

    @f.setter
    def f(self, value):
        """Set the volumetric source term."""
        self._needs_function_rewire = True
        # a quantity, raw pint included, is converted by its own dimension (#1306)
        self._f = sympy.Matrix((_source_term_in_model_units(value, self),))

    @property
    def delta_t(self):
        """Timestep for time integration."""
        return self._delta_t

    @delta_t.setter
    def delta_t(self, value):
        """Set the timestep (handles unit conversion if provided)."""
        dt = _nondimensionalise_timestep(value)
        if not (_timestep_is_a_constant(dt)
                and _timestep_is_a_constant(self._delta_t.sym)):
            self._needs_function_rewire = True
        self._delta_t.sym = dt

    @timing.routine_timer_decorator
    def estimate_dt(self):
        r"""
        Estimate an appropriate timestep for the diffusion solver.

        This solver only has a diffusive component, so the returned
        :math:`\delta t` is:

        - :math:`\delta t_{\textrm{diff}}`: typical time for diffusion across an element

        Returns
        -------
        pint.Quantity or float
            The diffusive timestep with physical time units if a model
            with reference scales is available, otherwise nondimensional.
        """

        ## global max diffusivity (unified .K property: diffusivity for
        ## diffusion models)
        diffusivity_glob = _global_max_diffusivity(
            self.constitutive_model.K, self.mesh)

        ## get mesh spacing (nondimensional, consistent with diffusivity)
        min_dx = self.mesh.get_min_radius()

        ## estimate dt of diff component (all in nondimensional units)
        self.dt_diff = 0.0

        if diffusivity_glob != 0.0:
            dt_diff = (min_dx**2) / diffusivity_glob
            self.dt_diff = dt_diff
        else:
            dt_diff = np.inf

        dt_estimate = dt_diff

        # Apply unit-aware scaling if the solver has unit-aware variables
        return _apply_unit_aware_scaling(np.squeeze(dt_estimate), self.u, self.mesh)

    @timing.routine_timer_decorator
    def solve(
        self,
        zero_init_guess: bool = None,
        timestep: float = None,
        evalf: bool = False,
        _force_setup: bool = False,
        verbose=False,
        divergence_retries: int = 0,
    ):
        """
        Generates solution to constructed system.

        Params
        ------
        zero_init_guess:
            If `True`, a zero initial guess will be used for the
            system solution. Otherwise, the current values of `self.u` will be used.
        divergence_retries:
            If SNES reports DIVERGED, retry with warm start up to this
            many times. 0 preserves legacy behaviour.
        """

        if timestep is not None and timestep != self.delta_t:
            self.delta_t = timestep  # this will force an initialisation because the functions need to be updated

        if _force_setup:
            self._needs_function_rewire = True

        if not self.constitutive_model._solver_is_setup:
            self._needs_function_rewire = True
            self.DFDt.psi_fn = _history_psi_fn(self.constitutive_model)
            # self._flux =  self.constitutive_model.flux.T
            # self._flux_star =  self._flux.copy()

        # Symbolic slots are embedded in F1 at compilation, unlike nodal
        # histories. Populate them before building, not in the later hook.
        if isinstance(self.DFDt, Symbolic_DDt) and not self.DFDt._history_initialised:
            self.DFDt.initialise_history()

        # Through _build, which destroys the old SNES before it makes a new one;
        # the setup run here before left it alive, a whole SNES per rebuild (#1026).
        self._build(verbose)

        # Update History / Flux History terms
        # SemiLagrange and Lagrange may have different sequencing.
        self.DuDt.update_pre_solve(timestep, evalf=evalf, verbose=verbose)
        self.DFDt.update_pre_solve(timestep, evalf=evalf, verbose=verbose)

        super().solve(zero_init_guess, _force_setup,
                      divergence_retries=divergence_retries)

        _invalidate_solution_cache(self.u)

        self.DuDt.update_post_solve(timestep, evalf=evalf, verbose=verbose)
        self.DFDt.update_post_solve(timestep, evalf=evalf, verbose=verbose)

        self.is_setup = True
        self.constitutive_model._solver_is_setup = True

        return


# This one is already updated to work with the Lagrange D_Dt
class SNES_NavierStokes(SNES_Stokes_SaddlePt):
    r"""
    Navier-Stokes equation solver with momentum advection.

    Provides a solver for the Navier-Stokes (vector advection-diffusion) equation
    similar to the Semi-Lagrange Crank-Nicolson method (Spiegelman & Katz, 2006)
    but using distributed upstream sampling from a swarm variable.

    .. math::

        \underbrace{\frac{\partial \mathbf{u}}{\partial t}
        + \left( \mathbf{u} \cdot \nabla \right) \mathbf{u}}_{\dot{\mathbf{u}}}
        - \nabla \cdot \underbrace{\left[ \boldsymbol{\eta}
        \left( \nabla \mathbf{u} + \nabla \mathbf{u}^T \right)
        - p \mathbf{I} \right]}_{\mathbf{F}} = \underbrace{\mathbf{f}}_{\mathbf{h}}

    The flux term :math:`\mathbf{F}` relates viscous stresses to velocity gradients.
    Advective momentum transport is handled in the :math:`\dot{\mathbf{u}}` term.

    The time derivative :math:`\dot{\mathbf{u}}` involves upstream sampling to find
    :math:`\mathbf{u}^*`, representing velocity at the start of the timestep. This is
    achieved using a swarm variable that carries history information along flow paths.

    Parameters
    ----------
    mesh : Mesh
        The computational mesh.
    velocityField : MeshVariable
        Mesh variable for velocity.
    pressureField : MeshVariable
        Mesh variable for pressure.
    rho : float or sympy.Expr
        Fluid density.
    order : int, default=1
        Time integration order.
    theta : float, default=0.5
        Time integration parameter.
    p_continuous : bool, default=True
        If False, use discontinuous pressure elements.
    verbose : bool, default=False
        Enable verbose output.
    DuDt : SemiLagrangian_DDt or Lagrangian_DDt, optional
        Time derivative operator for velocity.
    DFDt : SemiLagrangian_DDt or Lagrangian_DDt, optional
        Time derivative operator for stress.

    Notes
    -----
    - The viscosity :math:`\eta` is set via the ``constitutive_model`` property
    - High-order shape functions (cubic or higher) are recommended for accurate
      history term interpolation
    - The user must supply and update the swarm variable representing :math:`\mathbf{u}^*`

    References
    ----------
    Spiegelman, M., & Katz, R. F. (2006). A semi-Lagrangian Crank-Nicolson
    algorithm for the numerical solution of advection-diffusion problems.
    *Geochemistry, Geophysics, Geosystems*, 7(4).
    https://doi.org/10.1029/2005GC001073

    See Also
    --------
    SNES_Stokes : Steady-state Stokes flow (no inertia).
    SNES_AdvectionDiffusion : Scalar advection-diffusion.
    """

    _solver_terms = (
        ("bodyforce", "body force per unit volume; F0 is its negative"),
        ("rho", "density multiplying the inertial terms"),
        ("penalty", "augmented-Lagrangian grad-div penalty (0 = off)"),
    )


    @timing.routine_timer_decorator
    def __init__(
        self,
        mesh: uw.discretisation.Mesh,
        velocityField: uw.discretisation.MeshVariable,
        pressureField: uw.discretisation.MeshVariable,
        rho: Optional[float] = 0.0,
        restore_points_func: Callable = None,
        order: Optional[int] = 2,
        flux_order: Optional[int] = None,
        p_continuous: Optional[bool] = False,
        verbose: Optional[bool] = False,
        DuDt: Union[SemiLagrangian_DDt, Lagrangian_DDt] = None,
        DFDt: Union[SemiLagrangian_DDt, Lagrangian_DDt] = None,
    ):
        ## Parent class will set up default values and load u_Field into the solver
        super().__init__(
            mesh,
            velocityField,
            pressureField,
            order,
            p_continuous,
            verbose,
            DuDt=DuDt,
            DFDt=DFDt,
        )

        # These are unique to the advection solver
        self._delta_t = expression(r"\Delta t", sympy.oo, "Navier-Stokes timestep")

        self._needs_function_rewire = True
        self._rho = expression(R"{\uprho}", rho, "Density")
        self._first_solve = True

        self._order = order
        self._flux_order = flux_order  # None means follow effective_order
        self._penalty = expression(R"{\uplambda}", 0, "Incompressibility Penalty")

        self.restore_points_to_domain_func = restore_points_func
        # a row, as the setter stores it and F0's time term is (#1034)
        self._bodyforce = sympy.Matrix([[0] * self.mesh.dim])
        self._constitutive_model = None

        # self._E = self.mesh.vector.strain_tensor(self.u.sym)
        self._Estar = None

        self._constraints = sympy.Matrix((self.div_u,))

        ### sets up DuDt and DFDt
        ## ._setup_history_terms()

        # If DuDt is not provided, then we can build a SLCN version
        if self.Unknowns.DuDt is None:
            self.Unknowns.DuDt = uw.systems.ddt.SemiLagrangian(
                self.mesh,
                self.u.sym,  # Symbolic expression - SemiLagrangian evaluates this at each update
                self.u.sym,
                vtype=uw.VarType.VECTOR,
                degree=self.u.degree,
                continuous=self.u.continuous,
                varsymbol=self.u.symbol,
                verbose=self.verbose,
                bcs=self.essential_bcs,
                order=self._order,
                smoothing=0.0001,
            )

        # F (at least for N-S) is a nodal point variable so there is no benefit
        # to treating it as a swarm variable. We'll define and use our own SL tracker
        # as we do in the SLCN version. We'll leave the option for an over-ride.
        #
        # Maybe u.degree-1. The scalar equivalent seems to show
        # little benefit from specific choices here other than
        # discontinuous flux variables amplifying instabilities.

        # The flux history is built on first use (_ensure_flux_history): at a
        # viscoelastic model's order when one is assigned, else at the solver's.
        # Built here at the solver's order, a model of another order would replace
        # it and leave its variables on the mesh.
        self.Unknowns.DFDt = None

        ## Add in the history terms provided ...

        return

    def _flux_history(self, order):
        """The flux history: a nodal semi-Lagrangian one of the given order."""
        return uw.systems.ddt.SemiLagrangian(
            self.mesh,
            sympy.Matrix.zeros(self.mesh.dim, self.mesh.dim),
            self.u.sym,
            vtype=uw.VarType.SYM_TENSOR,
            degree=self.u.degree,
            continuous=self.u.continuous,
            varsymbol=rf"{{ F[ {self.u.symbol} ] }}",
            verbose=self.verbose,
            bcs=None,
            order=order,
        )

    def _ensure_flux_history(self, order=None):
        """The flux history, built at ``order`` (the solver's by default) if it
        does not exist yet."""
        if self.Unknowns.DFDt is None:
            self.Unknowns.DFDt = self._flux_history(self._order if order is None else order)
        return self.Unknowns.DFDt

    @property
    def constitutive_model(self):
        """The constitutive model (see :attr:`SNES_Stokes_SaddlePt.constitutive_model`)."""
        return SNES_Stokes_SaddlePt.constitutive_model.fget(self)

    @constitutive_model.setter
    def constitutive_model(self, model_or_class):
        # A model with a stress history keeps the order it asks for, and the
        # history is built at that order (#1300). The solver's own order is
        # its momentum history's; the base setter would otherwise overwrite the
        # model's order with it, so a BDF-2 model ran at the solver's order.
        wants = None
        if (isinstance(model_or_class, uw.constitutive_models.Constitutive_Model)
                and getattr(model_or_class, "requires_stress_history", False)):
            wants = int(model_or_class.order)
            self._ensure_flux_history(wants)
            if self.Unknowns.DFDt.order != wants:
                if self.Unknowns.DFDt._history_initialised:
                    raise ValueError(
                        f"NavierStokesSLCN: the stress history is order "
                        f"{self.Unknowns.DFDt.order} and has been used, so a model of "
                        f"order {wants} cannot be given to this solver now; build the "
                        f"solver with the model in place, or a new solver.")
                # an unused history built earlier (the solver's DFDt was read
                # before the model came): its variables stay on the mesh
                self.Unknowns.DFDt = self._flux_history(wants)
                if hasattr(self, "_characteristics"):
                    del self._characteristics
        self._ensure_flux_history()
        saved = self._order
        if wants is not None:
            self._order = wants
        try:
            SNES_Stokes_SaddlePt.constitutive_model.fset(self, model_or_class)
        finally:
            self._order = saved

    @property
    def F0(self):
        """Pointwise momentum source term (body force + inertia)."""
        DuDt = self.Unknowns.DuDt

        f0 = expression(
            r"\mathbf{f}_0\left( \mathbf{u} \right)",
            -self.bodyforce + self.rho * DuDt.bdf() / self.delta_t,
            "NStokes pointwise force term: f_0(u)",
        )

        self._u_f0 = f0

        return f0

    @property
    def F1(self):
        """Pointwise stress flux term (viscous + pressure)."""
        dim = self.mesh.dim

        DFDt = self._ensure_flux_history()

        if DFDt is not None:
            # We can flag to only do this if the constitutive model has been updated
            if getattr(self._constitutive_model, "_stress_history", "stress") != "stress":
                raise NotImplementedError(
                    "SNES_NavierStokes reads its history as a flux (Adams-Moulton), so it cannot "
                    "decode a log-conformation history; use uw.systems.NavierStokes")
            DFDt.psi_fn = getattr(self._constitutive_model, 'history_flux', self._constitutive_model.flux).T
            # A viscoelastic model integrates its stress in time itself (its BDF or
            # exponential update reads the stress history), so the momentum flux is
            # that stress, as in Stokes. An Adams-Moulton average of the stress
            # levels on top is a second integration in time, unstable at order 2
            # (#1300). A viscous flux has no history of its own, and the
            # average is the time integration.
            if getattr(self._constitutive_model, "requires_stress_history", False):
                flux = self._constitutive_model.flux.T
            else:
                flux = DFDt.adams_moulton_flux()

            F1 = expression(
                r"\mathbf{F}_1\left( \mathbf{u} \right)",
                flux
                - sympy.eye(self.mesh.dim) * (self.p.sym[0])
                + self.penalty * self.div_u * sympy.eye(dim),
                "NStokes pointwise flux term: F_1(u)",
            )
        # Is the else condition useful - other than to prevent a crash ?
        # Yes, because then it can just live on the Stokes solver ...
        else:
            F1 = expression(
                r"\mathbf{F}_1\left( \mathbf{u} \right)",
                self._constitutive_model.flux.T - sympy.eye(self.mesh.dim) * (self.p.sym[0]),
                "NStokes pressure gradient term: F_1(u) - No Flux history provided",
            )

        self._u_f1 = F1

        return F1

    @property
    def PF0(self):
        """Pointwise constraint term (continuity equation)."""
        dim = self.mesh.dim

        f0 = expression(
            r"\mathbf{F}_1\left( \mathbf{p} \right)",
            sympy.Matrix((self.constraints)),
            "NStokes pointwise flux term: f_0(p)",
        )

        self._p_f0 = f0

        return f0

    ## Deprecate this function
    def navier_stokes_problem_description(self):
        """Build residual terms for Navier-Stokes FEM assembly (deprecated)."""
        # f0 residual term
        self._u_f0 = self.F0.sym

        # f1 residual term
        self._u_f1 = self.F1.sym

        # p1 residual term
        self._p_f0 = self.PF0.sym

        return

    @property
    def delta_t(self):
        """Timestep for time integration."""
        return self._delta_t

    @delta_t.setter
    def delta_t(self, value):
        """Set the timestep (handles unit conversion if provided)."""
        dt = _nondimensionalise_timestep(value)
        if not (_timestep_is_a_constant(dt)
                and _timestep_is_a_constant(self._delta_t.sym)):
            self._needs_function_rewire = True
        self._delta_t.sym = dt

    @property
    def rho(self):
        """Fluid density."""
        return self._rho

    @rho.setter
    def rho(self, value):
        """Set the fluid density."""
        self._needs_function_rewire = True
        self._rho.sym = value

    @property
    def f(self):
        """Source term for the momentum equation."""
        return self._f

    @f.setter
    def f(self, value):
        """Set the volumetric source term."""
        self._needs_function_rewire = True
        # a quantity, raw pint included, is converted by its own dimension (#1306)
        self._f = sympy.Matrix((_source_term_in_model_units(value, self),))

    @property
    def div_u(self):
        r"""Velocity divergence: :math:`\nabla \cdot \mathbf{u} = \mathrm{tr}(\dot{\varepsilon})`."""
        E = self.strainrate
        divergence = E.trace()
        return divergence

    @property
    def strainrate(self):
        r"""Symmetric strain rate tensor (with 1/2 factor).

        .. math::
            \dot{\varepsilon}_{ij} = \frac{1}{2}\left(\frac{\partial u_i}{\partial x_j}
            + \frac{\partial u_j}{\partial x_i}\right)
        """
        return sympy.Matrix(self.Unknowns.E)

    @property
    def DuDt(self):
        """Time derivative operator for velocity."""
        return self.Unknowns.DuDt

    @DuDt.setter
    def DuDt(
        self,
        DuDt_value: Union[SemiLagrangian_DDt, Lagrangian_DDt],
    ):
        """Set the time derivative operator for velocity."""
        self.Unknowns.DuDt = DuDt_value
        self._solver_is_setup = False

    @property
    def stress_transport(self) -> str:
        """``"semi_lagrangian"``, the only stress history this solver carries.

        Its flux history is the nodal semi-Lagrangian one, built with the
        solver. The other flavours (``"integration_point"``, ``"forward"``,
        ``"lagrangian"``, ``"eulerian"``, ``"none"``) are on
        ``uw.systems.NavierStokes``.
        """
        return "semi_lagrangian"

    @stress_transport.setter
    def stress_transport(self, value):
        if str(value) != "semi_lagrangian":
            raise ValueError(
                f"NavierStokesSLCN carries its stress history semi-Lagrangian only, so "
                f"stress_transport={value!r} would be ignored; use 'semi_lagrangian', or "
                "uw.systems.NavierStokes for 'integration_point', 'forward', "
                "'lagrangian', 'eulerian' or 'none'.")

    @property
    def DFDt(self):
        """Time derivative operator for stress flux."""
        return self._ensure_flux_history()

    @property
    def constraints(self):
        """Constraint equation (typically incompressibility)."""
        return self._constraints

    @constraints.setter
    def constraints(self, constraints_matrix):
        """Set the constraint equation."""
        # compiled into the residual and the tangent: a new one rebuilds them,
        # and an adjoint needs a forward solve of the new one first
        self._needs_function_rewire = True
        self._adjoint_kernel_installed = False
        self._is_setup = False
        symval = sympify(constraints_matrix)
        self._constraints = symval

    @property
    def bodyforce(self):
        """Body force vector (e.g., gravity)."""
        return self._bodyforce

    @bodyforce.setter
    def bodyforce(self, value):
        """Set the body force vector."""
        self._needs_function_rewire = True
        self._bodyforce = self.mesh.vector.to_matrix(value)

    @property
    def saddle_preconditioner(self):
        """Preconditioner for the Schur complement."""
        return self._saddle_preconditioner

    @saddle_preconditioner.setter
    def saddle_preconditioner(self, value):
        """Set the Schur complement preconditioner."""
        self._needs_function_rewire = True
        symval = sympify(value)
        self._saddle_preconditioner = symval

    @property
    def penalty(self):
        """Augmented Lagrangian penalty parameter."""
        return self._penalty

    @penalty.setter
    def penalty(self, value):
        """Set the augmented Lagrangian penalty parameter."""
        self._needs_function_rewire = True
        self._penalty.sym = value

    @timing.routine_timer_decorator
    @memprobe.instrument("NavierStokes.solve")
    def solve(
        self,
        zero_init_guess: bool = None,
        timestep: float = None,
        _force_setup: bool = False,
        verbose=False,
        _evalf=False,
        order=None,
        divergence_retries: int = 0,
    ):
        """
        Generates solution to constructed system.

        Params
        ------
        zero_init_guess:
            If `True`, a zero initial guess will be used for the
            system solution. Otherwise, the current values of `self.u` will be used.
        divergence_retries:
            If SNES reports DIVERGED, retry with warm start up to this
            many times. 0 preserves legacy behaviour.
        """

        if order is None or order > self._order:
            order = self._order

        if timestep is not None and timestep != self.delta_t:
            self.delta_t = timestep  # this will force an initialisation because the functions need to be updated

        if _force_setup:
            self._needs_function_rewire = True

        if not self.constitutive_model._solver_is_setup:
            self._needs_function_rewire = True
            self.DFDt.psi_fn = _history_psi_fn(self.constitutive_model)

        # A viscoelastic constitutive model integrates its stress over the
        # solve step: it has to be told the step, and its integrator
        # coefficients refreshed, exactly as the Stokes family does in
        # _stress_history_prepare / _stress_history_advance. Without this the
        # memory term was silently absent here (dt_elastic never set) and the
        # exponential integrator ran in its viscous limit (#741).
        _cm = self.constitutive_model
        if getattr(_cm, "requires_stress_history", False) and hasattr(_cm.Parameters, "dt_elastic"):
            _cm.Parameters.dt_elastic = timestep
            _cm._update_history_coefficients()
        _notice_smooth_yield_loses_stress_each_step(self)

        # Through _build, which destroys the old SNES before it makes a new one;
        # the setup run here before left it alive, a whole SNES per rebuild (#1026).
        self._build(verbose)

        if uw.mpi.rank == 0 and verbose:
            print(f"NS solver - pre-solve DuDt update", flush=True)

        # Update SemiLagrange Flux terms. The velocity and stress histories
        # follow the same velocity: one characteristic trace (velocity
        # levels shared; departure points too where the node sets match).
        if not hasattr(self, "_characteristics"):
            self._characteristics = uw.systems.ddt.share_characteristics(self.DuDt, self.DFDt)
        trace = self._characteristics
        if trace is not None:
            trace.begin_step(timestep)
        self.DuDt.update_pre_solve(timestep, verbose=verbose, evalf=_evalf)
        # A stress history is committed after the solve, as the Stokes family
        # commits it (_stress_history_post_solve), so its level 0 holds the
        # stress the solve produced; recording it here, at the next step's
        # start, left level 0 a step stale after every solve (#742). A purely
        # viscous flux history keeps its record at the start of the step.
        _commits_stress = getattr(_cm, "requires_stress_history", False)
        self.DFDt.update_pre_solve(timestep, verbose=verbose, evalf=_evalf,
                                   store_result=not _commits_stress)
        if trace is not None:
            trace.finish_step()
        if getattr(_cm, "requires_stress_history", False):
            _cm._update_history_coefficients()      # BDF reads the carried step history

        # Override AM coefficients if flux_order is explicitly set
        if self._flux_order is not None:
            from underworld3.systems.ddt import _update_am_values
            fo = min(self._flux_order, self.DFDt.effective_order)
            _update_am_values(self.DFDt._am_coeffs, fo, 0.5)

        if uw.mpi.rank == 0 and verbose:
            print(f"NS solver - solve Stokes flow", flush=True)

        super().solve(
            zero_init_guess,
            _force_setup=_force_setup,
            verbose=verbose,
            picard=0,
            divergence_retries=divergence_retries,
        )

        if uw.mpi.rank == 0 and verbose:
            print(f"NS solver - post-solve DuDt update", flush=True)

        self.DuDt.update_post_solve(timestep, verbose=verbose, evalf=_evalf)
        if _commits_stress:
            self.DFDt.commit_flux_to_history(_history_record(self.constitutive_model),
                                             verbose=verbose)
        self.DFDt.update_post_solve(timestep, verbose=verbose, evalf=_evalf)

        self.is_setup = True
        self.constitutive_model._solver_is_setup = True

        return

    @timing.routine_timer_decorator
    def estimate_dt(self):
        r"""
        Estimate an appropriate timestep for the Navier-Stokes solver.

        This is an implicit solver, so the returned :math:`\delta t` should
        be interpreted as:

        - :math:`\delta t_{\textrm{diff}}`: typical time for vorticity diffusion across an element
        - :math:`\delta t_{\textrm{adv}}`: typical element-crossing time for a fluid parcel

        The Navier-Stokes equations include momentum diffusion via kinematic
        viscosity :math:`\nu = \eta/\rho`, so the diffusive timestep is computed
        from this quantity.

        Returns
        -------
        tuple
            (:math:`\delta t_{\textrm{diff}}`, :math:`\delta t_{\textrm{adv}}`)
        """

        ### required modules
        from mpi4py import MPI

        comm = uw.mpi.comm

        # For Navier-Stokes, diffusivity is the kinematic viscosity: ν = η/ρ
        # (the unified .K property of the constitutive model returns viscosity)
        diffusivity_glob = _global_max_diffusivity(
            self.constitutive_model.K, self.mesh)

        ### get the velocity values at element centroids.
        # ensure_2d=False preserves the historical reduction below, which
        # operates on the raw (un-squeezed) evaluate result.
        vel = _centroid_velocities_nd(
            self.u.sym, self.mesh, basis=self.mesh.N, ensure_2d=False)

        ### get global velocity from velocity field
        # TODO(DESIGN): if evaluate returns the (N, 1, dim) packed shape here,
        # this axis-1 norm reduces over the singleton axis, making max_magvel
        # the maximum |component| rather than the maximum vector magnitude
        # (the other estimate_dt implementations squeeze first). Preserved
        # as-is (Wave D is behaviour-neutral); revisit with a numerical check.
        # A rank owning no cells has no centroid samples; it contributes the
        # identity element of the MAX rather than raising on the empty array
        # while its peers wait in the allreduce (issue #405).
        magvel = np.linalg.norm(vel, axis=1)
        max_magvel = float(magvel.max()) if magvel.size else 0.0
        max_magvel_glob = comm.allreduce(max_magvel, op=MPI.MAX)

        ## get radius
        min_dx = self.mesh.get_min_radius()

        ## estimate dt of adv and diff components
        dt_diff = np.inf
        dt_adv = np.inf

        if diffusivity_glob != 0.0:
            dt_diff = (min_dx**2) / diffusivity_glob

        if max_magvel_glob != 0.0:
            dt_adv = min_dx / max_magvel_glob

        return (
            _apply_unit_aware_scaling(np.squeeze(dt_diff), self.u, self.mesh),
            _apply_unit_aware_scaling(np.squeeze(dt_adv), self.u, self.mesh),
        )
