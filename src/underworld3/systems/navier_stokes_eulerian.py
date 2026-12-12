r"""Navier-Stokes composed from a DDt transport manager.

The solver assembles the viscous flux, the pressure and the body force and
takes the momentum transport from the history manager it holds. With the
default manager, :class:`~underworld3.systems.ddt.EulerianSUPG`, it is the
Eulerian scheme with SUPG momentum transport described below.

The incompressible Navier-Stokes equations solved on the mesh with the
momentum advection assembled implicitly in the saddle-point residual and
stabilised by the streamline-upwind Petrov-Galerkin term, the vector
counterpart of :class:`~underworld3.systems.AdvDiffusion`. The time
scheme is the same multistep family: Crank-Nicolson (the theta rule) at
order 1, BDF2 at order 2, with the history held on the mesh by the
Eulerian history manager. No stress history is carried: the viscous stress
at an earlier level is rebuilt from the stored velocity level through the
constitutive model.

The advecting velocity :math:`\mathbf{a}` in :math:`(\mathbf{a}\cdot\nabla)\mathbf{u}^{n+1}`
is a choice (``advection=``): ``"extrapolated"`` (default) uses
:math:`\mathbf{u}^n + r(\mathbf{u}^n - \mathbf{u}^{n-1})` (:math:`r` the ratio
of this step to the last; :math:`2\mathbf{u}^n - \mathbf{u}^{n-1}` for equal
steps), a second-order lag that makes each step one linear (Oseen) solve;
``picard_iterations`` re-solves with the latest iterate for the fully
implicit fixed point; ``"implicit"`` puts :math:`\mathbf{u}^{n+1}` itself in
the advection and lets the SNES take Newton steps on the quadratic term.

Design note: ``docs/developer/design/eulerian-supg-transport.md``.
"""

import warnings

import numpy as np
import sympy
from dataclasses import dataclass
from typing import Optional, Union

import underworld3 as uw
from underworld3.checkpoint.state import SolverStepState
from underworld3.systems.ddt import _step_ratio
import underworld3.timing as timing
from underworld3.function import expression as public_expression
from underworld3.systems.ddt import _DDtBase
from underworld3.systems.ddt import EulerianSUPG as EulerianSUPG_DDt
from underworld3.systems.advection_diffusion_eulerian import _check_supplied_manager
from underworld3.systems.solvers import SNES_Stokes, _dimensionalise_dt

_ADVECTION_MODES = ("extrapolated", "implicit")


@dataclass
class NavierStokesStepState(SolverStepState):
    """:class:`SolverStepState` plus the step length a solve without
    ``timestep`` reuses, the velocity's rate of change ``estimate_dt`` reads,
    whether the extrapolation level has been primed, and the length of the step
    that ended at the current velocity (the extrapolation's step ratio)."""

    last_timestep: Optional[float] = None
    last_change_rate: Optional[float] = None
    history_primed: bool = False
    previous_timestep: Optional[float] = None


class SNES_NavierStokes_Composed(SNES_Stokes):
    r"""Navier-Stokes solver composed from its DDt transport manager
    (Eulerian SUPG momentum transport by default).

    Solves

    .. math::
        \rho\left(\frac{\partial \mathbf{u}}{\partial t}
        + (\mathbf{u}\cdot\nabla)\mathbf{u}\right)
        - \nabla\cdot\left[\boldsymbol{\tau}(\mathbf{u}) - p\mathbf{I}\right]
        = \mathbf{f}, \qquad \nabla\cdot\mathbf{u} = 0,

    with :math:`\boldsymbol{\tau}` the deviatoric stress of the constitutive
    model. In the pointwise form the momentum residual is

    .. math::
        \mathbf{f}_0 = \mathbf{R}, \qquad
        \mathbf{F}_1 = \sum_k w_k\,\boldsymbol{\tau}(\mathbf{u}^{(k)})
                       - p_\mathrm{mech}\mathbf{I} + \tau_\mathrm{s}\,\mathbf{R}\otimes\mathbf{a},

    where :math:`\mathbf{R} = \rho\,(\dot{\mathbf{u}} + \sum_k w_k (\mathbf{a}_k\cdot\nabla)\mathbf{u}^{(k)})
    + \nabla p - \mathbf{f}` is the strong residual of the time scheme (first
    derivatives only, so without the viscous term; :math:`\mathbf{f}_0` carries
    it without :math:`\nabla p`, which enters through the flux), :math:`w_k` the weights of the spatial operator at each time level
    (:math:`w_0 = 1` for BDF, the Adams-Moulton weights for the theta rule),
    :math:`\mathbf{a}_0 = \mathbf{a}` the advecting velocity at the new level
    and :math:`\mathbf{a}_k = \mathbf{u}^{(k)}` at the stored ones. The last
    term of :math:`\mathbf{F}_1` is the Petrov-Galerkin perturbation
    :math:`\tau_\mathrm{s}(\mathbf{a}\cdot\nabla)\mathbf{w}` applied to
    :math:`\mathbf{R}`, with

    .. math::
        \tau_\mathrm{s} = \left[\left(\frac{C_t c_0}{\Delta t}\right)^2
            + \left(\frac{C_u |\mathbf{a}|}{h}\right)^2
            + \left(\frac{C_\nu\, \nu}{h^2}\right)^2\right]^{-1/2},
        \qquad \nu = \eta / \rho,

    :math:`h` the local cell size and the three weights runtime constants
    (``tau_weights``). The pressure equation is the incompressibility
    constraint, unchanged from the Stokes solver; Taylor-Hood elements need
    no pressure stabilisation.

    Parameters
    ----------
    mesh, velocityField, pressureField
        As for :class:`~underworld3.systems.Stokes`.
    rho : float or expression, default 1.0
        Density.
    order : int, default 1
        Time scheme: 1 is the theta rule (Crank-Nicolson at ``theta=0.5``),
        2 is BDF2.
    theta : float, optional
        Crank-Nicolson blend at order 1 (0.5 default; 1.0 backward Euler).
        Order 2 takes ``theta=1.0`` and refuses anything else.
    advection : {"extrapolated", "implicit"}, default "extrapolated"
        The advecting velocity at the new time level: the second-order
        extrapolation :math:`\mathbf{u}^n + r(\mathbf{u}^n - \mathbf{u}^{n-1})`, with
        :math:`r = \Delta t_n/\Delta t_{n-1}` (a linear
        step) or the unknown itself (Newton on the quadratic term).
    picard_iterations : int, default 0
        With ``"extrapolated"``, the number of further passes per step that
        re-solve with the latest iterate as the advecting velocity, stopping
        early when the velocity stops changing (``picard_tolerance``). The
        fixed point is the fully implicit scheme without a tangent.
    picard_tolerance : float, default 1e-4
        Relative change of the velocity (max norm) below which the Picard
        passes stop.
    tau_shape : {"inverse_sum", "brooks_hughes", "doubly_asymptotic"}
        The shape of the stabilisation parameter. ``"inverse_sum"`` (default)
        is the Shakib-Tezduyar form above, smooth and cheap but above the
        optimal 1-D curve at cell Péclet numbers of order 1 to 10.
        ``"brooks_hughes"`` is the optimal 1-D form :math:`\tau = (h/2|a|)\,
        (\coth Pe - 1/Pe)`, ``"doubly_asymptotic"`` its two-limit
        approximation :math:`(h/2|a|)\min(Pe/3, 1)`, with :math:`Pe = |a| h /
        (2\nu)`; both are combined with the transient term as
        :math:`[(C_t c_0/\Delta t)^2 + \tau^{-2}]^{-1/2}` so the time step still
        caps them. The advective and viscous weights are not used by these two.
    peclet_weight : float, default 4
        A critical cell Péclet number. The SUPG term is multiplied by
        :math:`Pe^2 / (Pe^2 + Pe_c^2)`, :math:`Pe = |a| h / 2\nu`, so the
        stabilisation is off where the cell is diffusion-dominated (where it
        is not needed and costs a fixed multiple of the Galerkin error) and
        full where advection dominates. Measured on the vortex decay,
        Kovasznay and the cylinder: at 4 the resolved cases are within 1.3
        times the Galerkin error and the cylinder wall cells keep 86% of the
        term; at 8 the resolved cases sit on Galerkin and the cylinder is still
        stable. Zero gives the uniform weight ``supg_weight`` everywhere.
    degree, p_continuous, verbose
        As for :class:`~underworld3.systems.Stokes`.

    Notes
    -----
    - ``DFDt`` (a stress history) is refused: the theta rule forms the
      viscous stress at level n from the stored velocity as
      :math:`2\eta\,\dot\varepsilon(\mathbf{u}^n)` with the current effective
      viscosity, which is exact for a constant viscosity; use ``order=2``
      (all spatial terms at n+1) with a strain-rate dependent viscosity.
    - The linear solver is the Stokes fieldsplit: the velocity block is
      nonsymmetric, which its smoother and flexible outer solver already
      allow for, while the pressure Schur approximation is the viscous-limit
      one and costs outer iterations as :math:`\rho|\mathbf{a}|\Delta t/\eta`
      grows.
    - The velocity history levels, the advecting-velocity field and the
      extrapolation level are mesh variables the solver owns.
    """

    # F1 is built here, not by the SNES_Stokes template, and does not add a
    # coupled field's momentum flux (add_coupled_field refuses one)
    _F1_carries_coupled_momentum_flux = False

    _solver_terms = SNES_Stokes._solver_terms + (
        ("rho", "density multiplying the inertial terms"),
    )

    @timing.routine_timer_decorator
    def __init__(
        self,
        mesh: uw.discretisation.Mesh,
        velocityField: uw.discretisation.MeshVariable,
        pressureField: uw.discretisation.MeshVariable,
        rho=1.0,
        order: int = 1,
        theta: Optional[float] = None,
        advection: str = "extrapolated",
        picard_iterations: int = 0,
        picard_tolerance: float = 1.0e-4,
        tau_shape: str = "inverse_sum",
        peclet_weight: float = 4.0,
        degree: Optional[int] = 2,
        p_continuous: Optional[bool] = True,
        verbose: bool = False,
        DuDt: Optional[_DDtBase] = None,
        DFDt=None,
        restore_points_func=None,
    ):
        if DFDt is not None:
            raise ValueError(
                "Do not pass DFDt: a stress history is created by assigning a "
                "constitutive model that asks for one (a viscoelastic model), and "
                "`stress_transport` chooses the flavour that carries it."
            )
        if restore_points_func is not None:
            warnings.warn(
                "NavierStokes ignores restore_points_func: it configures the "
                "semi-Lagrangian trace-back and the Eulerian scheme has none.",
                stacklevel=2,
            )
        order = int(order)
        if order not in (1, 2):
            raise ValueError(f"order must be 1 or 2, not {order}.")
        theta = float(theta) if theta is not None else (0.5 if order == 1 else 1.0)
        if theta != 1.0 and order != 1:
            raise ValueError(
                "theta applies at order 1 only (0.5 is Crank-Nicolson, 1.0 is "
                "backward Euler); order 2 takes theta=1.0."
            )
        advection = str(advection)
        if advection not in _ADVECTION_MODES:
            raise ValueError(f"advection must be one of {_ADVECTION_MODES}, not {advection!r}.")

        super().__init__(
            mesh, velocityField, pressureField, degree, p_continuous, verbose,
            DuDt=None, DFDt=None,
        )

        self._theta = theta
        self._advection_mode = advection
        self._picard_iterations = int(picard_iterations)
        self._picard_tolerance = float(picard_tolerance)
        self._picard_count = 0
        self._last_timestep = None
        self._last_change_rate = None
        self._previous_timestep = None   # the step that ended at u^n

        tag = self.instance_number
        self._rho = public_expression(rf"\rho_{{{tag}}}", rho, "Density")

        # The advecting velocity at the new level (values set before each
        # solve: the extrapolation, or the latest Picard iterate) and the
        # level n-1 the extrapolation needs beyond what the history holds.
        u = self.Unknowns.u
        # Velocity-shaped things are sized by the embedding dimension, the
        # velocity's own component count: on a surface mesh (dim < cdim) the
        # velocity is carried in the embedding space, as in EulerianSUPG and
        # the Eulerian AdvDiffusion (#872). On a flat mesh cdim == dim.
        self._a_var = uw.discretisation.MeshVariable(
            f"a_NSSUPG_{tag}", self.mesh, self.mesh.cdim, degree=u.degree,
            continuous=u.continuous, varsymbol=rf"\mathbf{{a}}_{{{tag}}}")
        self._u_prev = uw.discretisation.MeshVariable(
            f"u_prev_NSSUPG_{tag}", self.mesh, self.mesh.cdim, degree=u.degree,
            continuous=u.continuous, varsymbol=rf"\mathbf{{u}}^{{n-1}}_{{{tag}}}")
        self._history_primed = False

        # The transport plugin: the history manager owns the time scheme, the
        # advecting velocity, the assembled advection and the stabilisation.
        # At the stored levels the momentum is carried by the stored velocity.
        if DuDt is None:
            self.Unknowns.DuDt = EulerianSUPG_DDt(
                self.mesh,
                u,
                self._advecting_velocity(),
                vtype=uw.VarType.VECTOR,
                degree=u.degree,
                continuous=u.continuous,
                order=order,
                theta=theta,
                varsymbol=u.symbol,
                verbose=verbose,
                bcs=self.essential_bcs,
                smoothing=0.0,
                tau_shape=tau_shape,
                peclet_weight=peclet_weight,
            )
        else:
            if not isinstance(DuDt, _DDtBase):
                raise TypeError(f"DuDt must be a DDt history manager, not {type(DuDt).__name__}.")
            if sympy.Matrix(DuDt.psi_fn).shape != u.sym.shape:
                raise ValueError("DuDt tracks a different unknown from the velocity.")
            _check_supplied_manager(DuDt, order, theta)
            self.Unknowns.DuDt = DuDt
            self._theta = float(getattr(DuDt, "theta", theta))
        # This solver decides the advecting velocity (per step: the extrapolation,
        # the Picard iterate, or the unknown) and names the stored velocity as the
        # carrier of the stored levels, whoever built the manager.
        if hasattr(self.DuDt, "V_fn_history"):
            self.DuDt.V_fn = self._advecting_velocity()
            self.DuDt.V_fn_history = [ps.sym for ps in self.DuDt.psi_star]

    # ------------------------------------------------------------------
    # Scheme description and knobs
    # ------------------------------------------------------------------

    @property
    def integrator(self) -> str:
        """``"am"`` (the theta rule) at order 1, ``"bdf"`` at order 2."""
        return self.DuDt.integrator

    @property
    def order(self) -> int:
        """Time scheme order."""
        return self.DuDt.order

    @property
    def theta(self) -> float:
        """Adams-Moulton blend at order 1 (1.0 backward Euler, 0.5 Crank-Nicolson)."""
        return self._theta

    @theta.setter
    def theta(self, value):
        value = float(value)
        if value != 1.0 and self.order != 1:
            raise ValueError("theta applies at order 1 only; order 2 takes theta=1.0.")
        if not hasattr(self.DuDt, "theta"):
            raise AttributeError(f"{type(self.DuDt).__name__} has no theta to set.")
        self._theta = value
        self.DuDt.theta = value

    @property
    def advection(self) -> str:
        """``"extrapolated"`` (linear Oseen step) or ``"implicit"`` (Newton)."""
        return self._advection_mode

    @advection.setter
    def advection(self, value):
        value = str(value)
        if value not in _ADVECTION_MODES:
            raise ValueError(f"advection must be one of {_ADVECTION_MODES}, not {value!r}.")
        if value != self._advection_mode:
            self._advection_mode = value
            if hasattr(self.DuDt, "V_fn_history"):
                self.DuDt.V_fn = self._advecting_velocity()
            self.is_setup = False

    @property
    def picard_iterations(self) -> int:
        return self._picard_iterations

    @picard_iterations.setter
    def picard_iterations(self, value):
        self._picard_iterations = int(value)

    @property
    def peclet_weight(self) -> float:
        """The critical cell Péclet number of the weight (0 = no Péclet weighting)."""
        return self.DuDt.peclet_weight

    @property
    def tau_shape(self) -> str:
        """The shape of the stabilisation parameter (constructor choice)."""
        return self.DuDt.tau_shape

    @property
    def picard_count(self) -> int:
        """Picard passes the last step took beyond the first solve."""
        return self._picard_count

    @property
    def rho(self):
        """Density (a UW expression)."""
        return self._rho

    @rho.setter
    def rho(self, value):
        self._rho.sym = value

    @property
    def delta_t(self):
        r"""The timestep :math:`\Delta t` as a UW expression (the history manager's runtime constant)."""
        return self.DuDt.delta_t

    @delta_t.setter
    def delta_t(self, value):
        value = self._nondimensional_time(value)
        self.DuDt.delta_t.sym = value
        self._last_timestep = value

    # The stabilisation knobs live on the history manager; these pass through.

    @property
    def supg_weight(self) -> float:
        """Weight of the SUPG term; 0 gives the plain Galerkin scheme."""
        return self.DuDt.supg_weight

    @supg_weight.setter
    def supg_weight(self, value):
        self.DuDt.supg_weight = value

    @property
    def tau_weights(self):
        """The three weights of tau: transient, advective, viscous."""
        return self.DuDt.tau_weights

    @tau_weights.setter
    def tau_weights(self, values):
        self.DuDt.tau_weights = values

    # ------------------------------------------------------------------
    # The residual, composed from the history manager's contributions
    # ------------------------------------------------------------------

    def _advecting_velocity(self):
        """The advecting velocity at the new level, as a ``(1, dim)`` row."""
        if self._advection_mode == "implicit":
            return self.u.sym
        return self._a_var.sym

    def _strong_residual(self, with_pressure=False):
        r"""The strong momentum residual of the time scheme, first derivatives only.

        ``with_pressure=False`` gives the terms that live in :math:`\mathbf{f}_0`:
        density times the time derivative and the advection, less the body
        force. ``with_pressure=True`` adds :math:`\nabla p`, the residual the
        SUPG term must see: the pressure is applied through the flux
        :math:`-p\mathbf{I}` in :math:`\mathbf{F}_1`, so it must not appear in
        :math:`\mathbf{f}_0`, but a strong residual without it is O(1) at the
        exact solution and the stabilisation then injects an O(tau) error
        (measured on Kovasznay flow: 50 times the Galerkin error). The
        viscous term needs second derivatives the kernels do not see; it is
        the remaining inconsistency for P2 velocity.
        """
        # The body-force setter may store a column; the residual is a row.
        dim = self.mesh.cdim
        f = sympy.Matrix(self.bodyforce.sym).reshape(1, dim)
        R = self._rho * (self.DuDt.time_derivative() + self.DuDt.advection()) - f
        if with_pressure:
            X = self.mesh.X
            R = R + sympy.Matrix([[self.p.sym[0].diff(X[i]) for i in range(dim)]])
        return R

    def _viscous_stress(self, u_row):
        r"""Deviatoric stress ``2 eta strain(u)`` for a velocity row, with the
        current effective viscosity of the constitutive model."""
        eta = self.constitutive_model.K
        return 2 * eta * sympy.Matrix(self.mesh.vector.strain_tensor(u_row))

    def _viscous_flux(self, tau_new=None):
        r"""The flux of the time scheme: the new stress, blended with the stored levels.

        ``tau_new`` replaces the constitutive model's stress at the new level (the
        Newton tangent passes the model's tangent flux through here).

        The theta rule weights the flux across time levels, so it needs the stress
        at the stored levels as well as the new one. For a viscous fluid that is
        rebuilt from the stored velocity, :math:`2\eta\dot\varepsilon(\mathbf{u}^{n})`.
        For a viscoelastic one that rebuild is wrong -- the stress there is not a
        viscous stress -- and the right object is already held by the stress
        history, which is the same quantity the theta rule is asking for. So the
        two histories meet here: the flux history of the time scheme IS the
        elastic stress history. BDF puts every spatial term at the new level and
        the question does not arise.
        """
        states = self.DuDt.states()
        weights = self.DuDt.spatial_weights()
        total = weights[0] * (self.stress_deviator if tau_new is None
                              else sympy.Matrix(tau_new))
        stress_history = self.Unknowns.DFDt
        for level, (w, u_k) in enumerate(zip(weights[1:], states[1:])):
            if w == 0:
                continue
            if stress_history is None:
                total = total + w * self._viscous_stress(u_k)
            elif level < len(stress_history.psi_star):
                # the history carries the memory part only; a solvent viscosity
                # is rebuilt from the stored velocity, as the new level has it
                eta_s = getattr(self.constitutive_model.Parameters, "solvent_viscosity", 0)
                solvent = 2 * eta_s * sympy.Matrix(self.mesh.vector.strain_tensor(u_k))
                carried = self.constitutive_model._carried_stress_sym(level) \
                    if hasattr(self.constitutive_model, "_carried_stress_sym") \
                    else stress_history.psi_star[level].sym
                total = total + w * (sympy.Matrix(carried) + solvent)
            else:
                raise ValueError(
                    f"the time scheme weights the flux at level {level + 1}, but the "
                    f"stress history holds {len(stress_history.psi_star)} level(s): "
                    "give the constitutive model a higher order, or the solver a lower one.")
        return total

    def _stabilisation_flux(self):
        if hasattr(self.DuDt, "diffusivity"):
            self.DuDt.diffusivity = self.constitutive_model.K / self._rho
        return self.DuDt.stabilisation_flux(self._strong_residual(with_pressure=True))

    @property
    def F0(self):
        """Pointwise momentum residual: strong residual of the time scheme."""
        f0 = public_expression(
            r"\mathbf{f}_0\left( \mathbf{u} \right)",
            self._strong_residual(),
            "Navier-Stokes SUPG: strong residual (time derivative, advection, body force)",
        )
        self._u_f0 = f0
        return f0

    @property
    def F1(self):
        """Pointwise flux: weighted viscous stress, mechanical pressure, SUPG term."""
        F1 = public_expression(
            r"\mathbf{F}_1\left( \mathbf{u} \right)",
            self._flux_closure(self.stress_deviator),
            "Navier-Stokes SUPG: viscous flux of the time scheme, pressure, tau R (x) a",
        )
        self._u_f1 = F1
        return F1

    def _flux_closure(self, tau):
        """The momentum flux built on the new-level deviatoric stress ``tau``:
        the time scheme's viscous flux, DEVSS, the mechanical pressure and the
        SUPG term. ``F1`` applies it to the constitutive model's flux, the Newton
        tangent to the model's tangent flux (``flux_jacobian``)."""
        dim = self.mesh.cdim
        mechanical_pressure = (
            self.p.sym[0] - self.penalty * self.constitutive_model.K * self.div_u)
        return (self._viscous_flux(tau) + self._devss_flux()
                - sympy.eye(dim) * mechanical_pressure + self._stabilisation_flux())

    # ------------------------------------------------------------------
    # Timestep and solve
    # ------------------------------------------------------------------

    def _set_advecting_velocity(self, values):
        self._a_var.array[...] = values

    @property
    def state(self):
        """:class:`NavierStokesStepState`: what the last solve left that steers
        the next one (see :attr:`SolverBaseClass.state`)."""
        return NavierStokesStepState(
            has_solution=bool(self._has_solution),
            last_timestep=self._last_timestep,
            last_change_rate=self._last_change_rate,
            history_primed=bool(self._history_primed),
            previous_timestep=self._previous_timestep)

    @state.setter
    def state(self, s):
        SNES_Stokes.state.fset(self, s)
        self._last_timestep = s.last_timestep
        self._last_change_rate = s.last_change_rate
        self._history_primed = bool(s.history_primed)
        self._previous_timestep = s.previous_timestep

    def _prime_history(self):
        """First solve: the extrapolation level equals the current velocity."""
        if not self._history_primed:
            self._u_prev.array[...] = self.u.array[...]
            self._history_primed = True

    @timing.routine_timer_decorator
    def estimate_dt(self, fraction: float = 0.02, basis: str = "accuracy"):
        r"""A timestep for this scheme.

        ``basis="accuracy"`` (default): the step at which the velocity changes
        by ``fraction`` of its range, from the realised rate of the last step;
        before the first solve, and whenever nothing has changed yet, the
        cell-crossing time of the Stokes solver (``basis="resolution"``).
        """
        if basis == "resolution" or self._last_change_rate is None:
            return SNES_Stokes.estimate_dt(self)
        if basis != "accuracy":
            raise ValueError(f"basis must be 'accuracy' or 'resolution', not {basis!r}.")
        from mpi4py import MPI
        comm = uw.mpi.comm
        speed = np.linalg.norm(np.asarray(self.u.array).reshape(-1, self.mesh.cdim), axis=1)
        hi = comm.allreduce(float(speed.max()) if speed.size else 0.0, op=MPI.MAX)
        rate = self._last_change_rate
        dt = fraction * hi / rate if rate > 0.0 else np.inf
        if np.isinf(dt) or hi <= 0.0:
            return SNES_Stokes.estimate_dt(self)
        # The same units as the resolution estimate: a quantity when a model
        # with reference scales is active, a plain number otherwise.
        return _dimensionalise_dt(dt)

    @timing.routine_timer_decorator
    def solve(
        self,
        zero_init_guess: Optional[bool] = None,
        timestep=None,
        _force_setup: bool = False,
        verbose: bool = False,
        picard_iterations: Optional[int] = None,
        divergence_retries: int = 0,
        **kwargs,
    ):
        r"""Advance the velocity and pressure by one step.

        ``timestep`` sets :attr:`delta_t`; omit it to reuse the last value.
        With ``advection="extrapolated"`` the step is one linear solve, plus
        up to ``picard_iterations`` further solves with the latest iterate as
        the advecting velocity; with ``"implicit"`` the SNES solves the
        quadratic term by Newton iteration.
        """
        for name in ("time", "order", "evalf", "_evalf", "homotopy"):
            kwargs.pop(name, None)
        if kwargs:
            warnings.warn(f"NavierStokes.solve ignores {sorted(kwargs)}", stacklevel=2)
        if timestep is not None:
            self.delta_t = timestep
        elif self._last_timestep is None:
            raise ValueError("solve() needs a timestep: pass timestep=<dt> or set solver.delta_t first.")
        dt = self._last_timestep

        if _force_setup:
            self._needs_function_rewire = True
        if not self.constitutive_model._solver_is_setup:
            self._needs_function_rewire = True
        # The base _build resolves the preconditioner choice against the mesh
        # before the SNES reads its options; the setup stages must not be run
        # directly here (they mark the solver set up first, #683).
        carries_stress = self.Unknowns.DFDt is not None
        if carries_stress:
            # BEFORE the build: the order ramp decides whether the compiled
            # functions must be rewired, and the build reads that flag (#727).
            self._stress_history_prepare(dt)

        self._build(verbose)

        if carries_stress:
            # AFTER the build, once per step -- not once per pass.
            self._stress_history_advance(dt, verbose=verbose, evalf=False)

        self._prime_history()
        u_n = np.array(self.u.array[...])
        if self._advection_mode == "extrapolated":
            # linear in time to t^{n+1}: u^n + r (u^n - u^{n-1}), r the ratio of
            # this step to the last (written so that r = 1 is 2 u^n - u^{n-1}
            # to the last bit)
            r = float(_step_ratio(dt, self._previous_timestep))
            self._set_advecting_velocity((1.0 + r) * u_n - r * np.asarray(self._u_prev.array[...]))
        self.DuDt.update_pre_solve(dt, verbose=verbose)

        passes = 1
        if self._advection_mode == "extrapolated":
            n_picard = self._picard_iterations if picard_iterations is None else int(picard_iterations)
            passes += max(n_picard, 0)
        from mpi4py import MPI
        comm = uw.mpi.comm
        self._picard_count = 0
        for k in range(passes):
            previous = np.array(self.u.array[...])
            if k > 0:
                self._set_advecting_velocity(previous)
            SNES_Stokes.solve(
                self, zero_init_guess if k == 0 else False,
                _force_setup=_force_setup if k == 0 else False,
                verbose=verbose, picard=0, divergence_retries=divergence_retries,
                _skip_stress_history=True,
            )
            # The reductions run on every pass, outside any branch: a rank must
            # never skip a collective its peers take (tests/test_0052).
            change = np.abs(np.asarray(self.u.array[...]) - previous).max() if previous.size else 0.0
            scale = np.abs(np.asarray(self.u.array[...])).max() if previous.size else 0.0
            change = comm.allreduce(float(change), op=MPI.MAX)
            scale = comm.allreduce(float(scale), op=MPI.MAX)
            if k > 0:
                self._picard_count = k
                if change <= self._picard_tolerance * max(scale, 1.0e-300):
                    break

        # Realised rate of change of the velocity, for estimate_dt.
        change = np.linalg.norm(
            (np.asarray(self.u.array[...]) - u_n).reshape(-1, self.mesh.cdim), axis=1)
        local = float(change.max()) if change.size else 0.0
        self._last_change_rate = comm.allreduce(local, op=MPI.MAX) / dt

        if carries_stress:
            self._stress_history_post_solve(dt, verbose=verbose, evalf=False)

        # Shift the extrapolation level, then the history.
        self._u_prev.array[...] = self.DuDt.psi_star[0].array[...]
        self._previous_timestep = dt
        self.DuDt.update_post_solve(dt, verbose=verbose)

        self.is_setup = True
        self.constitutive_model._solver_is_setup = True
