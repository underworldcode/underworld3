r"""Solid mechanics in total displacement: ``uw.systems.Elasticity`` and
``uw.systems.Elasticity_Mixed``.

The unknown is the total displacement :math:`\mathbf u`, and every solve is the
total equilibrium

.. math::

    \nabla\cdot\boldsymbol\sigma + \mathbf f = \mathbf 0, \qquad
    \boldsymbol\sigma = \boldsymbol\sigma_0 - p\,\mathbf I + \boldsymbol\tau ,

with :math:`\boldsymbol\tau` the deviatoric stress the constitutive law returns,
:math:`\boldsymbol\sigma_0` an initial stress and :math:`p` the pressure,
:math:`p = -K(\operatorname{tr}\boldsymbol\varepsilon - \operatorname{tr}
\boldsymbol\varepsilon^{\rm in})` for the law's bulk modulus :math:`K` and inelastic
strain :math:`\boldsymbol\varepsilon^{\rm in}`. The two solvers differ in how they
carry the pressure:

- ``Elasticity``, the **displacement form**: the pressure is eliminated, and the
  problem is a vector Poisson problem. It suits elasticity at the Poisson ratios
  of rock.
- ``Elasticity_Mixed``, the **mixed form**: the pressure is an unknown and the
  relation above is the saddle point's constraint row. A material that relaxes or
  yields becomes nearly incompressible, where the displacement form locks on
  low-order elements; the mixed form does not.

The laws are the solid-mechanics family, ``uw.constitutive_models.solid``,
written in strain. Small strain on a fixed mesh: :math:`\boldsymbol\varepsilon =
\tfrac12(\nabla\mathbf u + \nabla\mathbf u^T)`. In 2-D the problem is plane
strain, with the 3-D bulk modulus and the 3-D deviator (see the law module).

Boundary conditions are the solvers' own. ``add_essential_bc`` prescribes
displacement components. ``add_natural_bc`` takes the boundary term of the
residual, which is **minus the traction**, :math:`-\boldsymbol\sigma\cdot\hat{\mathbf n}`
with :math:`\hat{\mathbf n}` the outward normal; a pressure :math:`p` acting on a
boundary is therefore :math:`p\,\hat{\mathbf n}`.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import sympy

import underworld3 as uw
import underworld3.timing as timing
from underworld3.checkpoint.state import SolverStepState
from underworld3.systems import SNES_Vector
from underworld3.utilities._api_tools import Template

from .solvers import (SNES_Stokes, _ConstitutiveModelStateMixin, _constant_dimensionality,
                      _nondimensional_row, _refuse_a_body_force_of_another_dimension,
                      _refuse_a_plain_body_force, expression)


@dataclass
class ElasticityStepState(SolverStepState):
    """:class:`~underworld3.checkpoint.state.SolverStepState` plus the length of
    the last step that completed, which a BDF2 step reads."""

    previous_time_step: Optional[float] = None


class _SolidMechanics:
    r"""What the two elasticity solvers share: the solid law, the loads and the
    initial stress, the strain and the deviatoric stress, the convergence
    reference of a balanced prestress, and the refusal of Nitsche. Each solver
    supplies its pressure, :attr:`pressure`, and the base whose
    ``constitutive_model`` setter it extends."""

    _solver_terms = (
        ("bodyforce", "body force per unit volume f; F0 carries -f"),
        ("initial_stress", "initial stress sigma_0, added to the stress"),
    )

    def _create_initial_stress(self):
        dim = self.mesh.cdim
        self._initial_stress = expression(
            R"{\boldsymbol{\sigma}_0}",
            sympy.zeros(dim, dim),
            "Initial stress",
        )

    # ------------------------------------------------------------------
    # the constitutive law
    # ------------------------------------------------------------------

    @staticmethod
    def _refuse_what_is_not_a_solid_law(model_or_class):
        solid = uw.constitutive_models.solid.SolidLaw
        law_class = model_or_class if isinstance(model_or_class, type) else type(model_or_class)
        if issubclass(law_class, solid) and law_class is not solid:
            return
        if law_class is solid:
            reason = "SolidLaw is the family's base; choose a law, e.g. LinearElastic"
        elif issubclass(law_class, uw.constitutive_models.Constitutive_Model):
            reason = (f"{law_class.__name__} is not one; it is written for the flow and "
                      "transport solvers, whose unknown is not a displacement")
        else:
            reason = f"{model_or_class!r} is not a constitutive law"
        raise TypeError(
            "The elasticity solvers take the solid-mechanics laws, "
            f"uw.constitutive_models.solid (written in strain): {reason}.")

    # ------------------------------------------------------------------
    # loads
    # ------------------------------------------------------------------

    @property
    def bodyforce(self):
        r"""Body force per unit volume :math:`\mathbf f` (for gravity,
        :math:`\rho\mathbf g`), in Pa/m. The same rules as ``Stokes.bodyforce``:
        a component of another dimension is refused, and so is a plain nonzero
        number in a model with reference quantities when the displacement has
        units."""
        return self._bodyforce

    @bodyforce.setter
    def bodyforce(self, value):
        self._needs_function_rewire = True
        if isinstance(value, uw.function.expressions.UWexpression):
            _refuse_a_body_force_of_another_dimension(value)
            self._bodyforce.sym = value.sym
            return
        row = []
        for item in value:
            # a raw pint quantity is taken as a uw.quantity is (#1306)
            item = uw.function.quantities.from_raw_pint(item)
            _refuse_a_body_force_of_another_dimension(item)
            _refuse_a_plain_body_force(item, self.Unknowns.u, owner=f"{type(self).__name__}.bodyforce",
                                       unknown="displacement")
            row.append(item)
        self._bodyforce.sym = _nondimensional_row(row, self.mesh.cdim)

    @property
    def initial_stress(self):
        r"""Initial stress :math:`\boldsymbol\sigma_0`, a symmetric ``(dim, dim)``
        matrix of numbers or expressions (a constant or a field), in Pa. It is part
        of the stress: a body whose initial stress is not balanced by its boundary
        tractions and body force deforms until it is. An entry of another
        dimension is refused, and so is a plain nonzero number in a model with
        reference quantities when the displacement has units."""
        return self._initial_stress

    @initial_stress.setter
    def initial_stress(self, value):
        dim = self.mesh.cdim
        if isinstance(value, uw.function.expressions.UWexpression):
            value = value.sym
        if isinstance(value, sympy.MatrixBase):
            value = [list(value.row(i)) for i in range(value.shape[0])]
        rows = []
        for row in value:
            entries = []
            for item in row:
                item = uw.function.quantities.from_raw_pint(item)
                _refuse_a_stress_of_another_dimension(item, self.Unknowns.u)
                _refuse_a_plain_body_force(item, self.Unknowns.u,
                                           owner=f"{type(self).__name__}.initial_stress",
                                           unknown="displacement", example_units="Pa")
                entries.append(item)
            # row by row, so that dimensional entries are made non-dimensional
            rows.append(_nondimensional_row(entries, dim))
        sigma0 = sympy.Matrix.vstack(*rows)
        if sigma0.shape != (dim, dim) or sympy.simplify(sigma0 - sigma0.T) != sympy.zeros(dim, dim):
            raise ValueError(f"initial_stress must be a symmetric ({dim}, {dim}) matrix.")
        self._needs_function_rewire = True
        self._initial_stress.sym = sigma0

    # ------------------------------------------------------------------
    # kinematics and stress
    # ------------------------------------------------------------------

    @property
    def strain(self):
        r"""The strain :math:`\boldsymbol\varepsilon = \tfrac12(\nabla\mathbf u + \nabla\mathbf u^T)`."""
        return sympy.Matrix(self.Unknowns.E)

    @property
    def stress_deviator(self):
        r"""The deviatoric stress :math:`\boldsymbol\tau` from the constitutive law."""
        return sympy.Matrix(self._law("stress_deviator").flux)

    def _law(self, what):
        """The solver's law, for a quantity ``what`` that is the law's; before a
        law is given, an AttributeError that says so (so ``hasattr`` stays
        False)."""
        law = self.constitutive_model
        if law is None:
            raise AttributeError(
                f"{type(self).__name__.removeprefix('SNES_')}.{what} is the law's: give the "
                "solver a law first (solver.constitutive_model = "
                "uw.constitutive_models.solid.LinearElastic, for one).")
        return law

    @property
    def stress(self):
        r"""The total stress, :math:`\boldsymbol\sigma = \boldsymbol\sigma_0 - p\,\mathbf I
        + \boldsymbol\tau`."""
        return self._flux_closure(self.stress_deviator)

    def _initial_stress_term(self):
        return sympy.Matrix(self.initial_stress.sym)

    # ------------------------------------------------------------------
    # convergence
    # ------------------------------------------------------------------

    #: The round-off of one assembled residual row, as a fraction of the
    #: largest row the loads make at rest. Measured 2026-12-11 on prestresses
    #: balanced at rest (confined, lithostatic; 2-D and 3-D, P1 and P2, unit and
    #: SI magnitudes, 40 to 11 000 rows): the residual at rest, and after Newton
    #: steps with the floor off, is at most 0.8 eps (largest row) sqrt(N), with
    #: no growth under refinement. 1e3 eps leaves a factor of 1250.
    _ROUNDOFF_OF_THE_LOADS = 1.0e3 * np.finfo(float).eps

    #: Elastic problems are linear and cheap to solve tightly. At the solvers'
    #: shared 1e-4 (which the vector solver left to the SNES's own rtol of 1e-3)
    #: the solver error on Lame's cylinder was 7.5e-4, more than the P2
    #: discretisation error. Maintainer's ruling, 2026-12-11.
    DEFAULT_TOLERANCE = 1.0e-6

    def _stop_on_the_residual_alone(self):
        r"""Switch off the solve's absolute and step-norm exits (called by the
        constructors; a user's own ``snes_atol`` or ``snes_stol`` stands).

        A displacement has no absolute scale to call small, in metres or in model
        units, and every target here is relative to the problem's own loads
        (:meth:`_reference_residual`), floored at the residual's round-off. PETSc's
        step-norm test (``snes_stol``, 1e-8) accepts a step the line search could not
        take: past a limit load, where the tangent is singular, a yielding step was
        reported converged with its residual 1e7 times the target (2026-12-23). The
        rotated route's ``snes_atol``, 1e-11, did the same for a small load. With
        both at zero a stalled solve is reported as one, and a step raises."""
        self.petsc_options["snes_stol"] = 0.0
        self.petsc_options["snes_atol"] = 0.0

    @property
    def tolerance(self):
        r"""The solve's relative tolerance: the residual's target, as a fraction of the
        loads'. The linear solves follow it. The shared solvers also stop a linear
        solve at an absolute ``1e-6 * tolerance``; here that is zero, since it returned
        a zero step for a load that is small in model units (at 1e-7 the displacement
        was 2e-5 off, at 1e-12 16%, 2026-12-23), and the linear solve already stops at
        a fraction of the residual's target. A ``ksp_atol`` of your own, set after the
        tolerance, stands."""
        return super().tolerance

    @tolerance.setter
    def tolerance(self, value):
        super(_SolidMechanics, type(self)).tolerance.fset(self, value)
        self.petsc_options["ksp_atol"] = 0.0

    def _carries_a_stress_at_rest(self):
        """Whether the stress at zero displacement can be nonzero: an initial stress, or
        a law's state (a viscous or plastic strain) that is not zero. COLLECTIVE."""
        if sympy.Matrix(self.initial_stress.sym).is_zero_matrix is not True:
            return True
        state = self.law_state
        if state is None:
            return False
        largest = max((float(np.abs(np.asarray(state[name].data)).max(initial=0.0))
                       for name in state.names), default=0.0)
        return uw.mpi.comm.allreduce(largest, op=uw.MPI.MAX) > 0.0

    def _hold_the_unknowns(self):
        """Copies of the displacement, and of the mixed form's pressure, as
        ``(variable, values)``. ``.data``, not ``.array``: this is the solver's own
        non-dimensional state, saved and put back bit for bit; ``.array`` is
        unit-aware, and in a model with reference quantities it refuses a plain zero
        (and would round the restore through the units)."""
        fields = (self.Unknowns.u, getattr(self.Unknowns, "p", None))
        return [(var, np.array(var.data, copy=True)) for var in fields if var is not None]

    def _restore_the_unknowns(self, held):
        """The unknowns back to the values :meth:`_hold_the_unknowns` kept."""
        for var, values in held:
            var.data[...] = values

    def _residual_round_off(self, size):
        r"""The norm below which this problem's residual cannot be told from zero,
        for a residual of ``size`` rows; zero where nothing can cancel.

        Two things cancel. **A stress at rest:** an initial stress in equilibrium with
        its loads (a lithostatic state, a prestress balanced on its faces or by its
        constraints), or a law's uniform viscous or plastic strain with the walls
        brought back, makes :math:`F(0)` vanish to round-off although each load is
        finite. Where the balance is with the constraints (a confining stress on
        rollers), the stress acts only on the constrained rows, which the solve does
        not see, so no residual the solve assembles shows its size. The size is read
        from the local residual at rest instead, constrained rows included
        (``_assemble_volume_reaction`` with the unknowns zero, restored after):
        its largest row times :attr:`_ROUNDOFF_OF_THE_LOADS` is the round-off of a
        row, and :math:`\sqrt{\rm size}` of those the round-off of the norm.
        **A datum imposed through a stiff spring** (a natural condition on the
        displacement): the solve measures its increment, so a solve repeated at its own
        answer has only round-off to reduce, and the size is that of the residual at
        rest, the spring's term in it. Without either nothing is assembled.
        COLLECTIVE."""
        round_off = 0.0
        if self._carries_a_stress_at_rest():
            held = self._hold_the_unknowns()
            for var, _values in held:            # every unknown at rest
                var.data[...] = 0.0
            try:
                rows = self._assemble_volume_reaction()
            finally:
                self._restore_the_unknowns(held)
            largest = uw.mpi.comm.allreduce(float(np.abs(rows).max(initial=0.0)),
                                            op=uw.MPI.MAX)
            round_off = self._ROUNDOFF_OF_THE_LOADS * largest * np.sqrt(float(size))
        if self._resolved_reference_rule() == "increment":
            dm = self.snes.getDM()
            rest, residual = dm.getGlobalVec(), dm.getGlobalVec()
            rest.set(0.0)
            self.snes.computeFunction(rest, residual)
            round_off = max(round_off, self._ROUNDOFF_OF_THE_LOADS * residual.norm())
            dm.restoreGlobalVec(rest)
            dm.restoreGlobalVec(residual)
        return round_off

    def _reference_residual(self, gvec):
        r"""The norm a stationary solve measures its convergence against:
        :math:`\lVert F(0)\rVert`, floored where the loads cancel.

        Where an initial stress or a law's state balances the loads, :math:`F(0)` is
        round-off and a solve measured against it cannot converge; nor can a repeated
        solve that measures its increment, whose first residual is round-off. The
        target the reference sets, ``rtol`` times it, is floored at the residual's
        round-off (:meth:`_residual_round_off`). Anything above round-off, such as a
        small perturbation of a balanced prestress (a rupture problem's load), keeps
        :math:`\lVert F(0)\rVert` as its reference and is solved to the solver's
        tolerance. The rotated free-slip route applies the same floor. COLLECTIVE,
        like the base method."""
        reference = super()._reference_residual(gvec)
        rtol = self.snes.getTolerances()[0]
        if rtol <= 0:
            return reference
        return max(reference, self._residual_round_off(gvec.getSize()) / rtol)

    # ------------------------------------------------------------------
    # boundary conditions
    # ------------------------------------------------------------------

    def add_fault_bc(self, *args, **kwargs):
        r"""Not available on Elasticity yet: refused.

        The inherited fault condition's tangential law is viscous (a slip rate, an
        interface viscosity per unit length); on a displacement it would read a
        slip as a slip rate. Faults in displacement form (prescribed slip, then
        friction) come in a later stage (design note, section 6)."""
        raise NotImplementedError(
            "add_fault_bc is not available on the elasticity solvers: its law is viscous, written "
            "for a velocity. Faults in displacement form come in a later stage.")

    @timing.routine_timer_decorator
    def solve(self, *args, timestep=None, **kwargs):
        r"""Solve for the displacement; with ``timestep``, take one step of a law
        with state.

        Without a time step the solve is elastic: a law with state answers with
        its current state, which it keeps. With ``timestep`` (a positive, finite
        quantity of time; a plain number is taken in model units, and only in a
        model without reference quantities) the law sets its step length and the
        weights of its scheme for the solve (backward Euler or BDF2: the stress
        over the step is the law's ``flux`` at the step's end), then its state is
        set to its
        :meth:`state_update`, evaluated with each cell's own fields at the
        integration points, and the law goes back to between steps (a zero
        step). A step that does not converge raises, and nothing of it is kept: the
        displacement (and pressure) and the law's state are as they were, no step is
        recorded, and a smaller load or step can be tried at once, from the last
        converged displacement. Past a limit load Newton can take all of
        ``petsc_options["snes_max_it"]`` (50) iterations before the step raises, each
        slow, since the tangent is nearly singular. The state update
        reads only a step whose residual met its
        target; set your own ``petsc_options["snes_stol"]`` and a step that PETSc's
        step-norm test stops is accepted too. A law with no state takes a step as an
        elastic solve.

        A problem whose rigid-body motions nothing fixes is refused: with no
        displacement condition at all (no ``add_essential_bc``, no
        ``add_rotated_freeslip_bc``) the solve reported convergence with an
        arbitrary rigid displacement. Fix a point, a side, or the normal component
        on enough walls; on the mixed form, a declared rigid-body basis
        (``petsc_velocity_nullspace_basis``) also answers it. A condition that
        fixes some rigid motions and not others (rollers on one wall only) is not
        detected."""
        law = self.constitutive_model
        self._refuse_values_on_every_rank(law)
        if (not self.essential_bcs and not getattr(self, "_rotated_freeslip_bcs", None)
                and not getattr(self, "_petsc_velocity_nullspace_basis", None)):
            raise ValueError(
                f"{type(self).__name__.removeprefix('SNES_')} has no displacement condition, so "
                "its rigid-body motions "
                "are undetermined: add an essential condition (fix a point or a side) "
                "or rotated free slip on enough walls to fix them.")
        stepping = timestep is not None
        if stepping:
            timestep = uw.function.quantities.from_raw_pint(timestep)
            length = _refuse_a_step_that_is_not_one(timestep)
        steps_state = stepping and law is not None and bool(type(law).state_declaration)
        if steps_state:
            held = self._hold_the_unknowns()
            held_a_solution = self._has_solution
            order = law._begin_step(length, timestep, self.previous_time_step)
        try:
            result = super().solve(*args, **kwargs)
            if steps_state:
                if self.snes.getConvergedReason() <= 0:
                    raise RuntimeError(
                        f"the step did not converge (reason "
                        f"{self.snes.getConvergedReason()}); the displacement and the law's "
                        "state are as they were at the start of the step.")
                self.law_state.update(law.state_update())
                self._previous_time_step = float(length)
                self._record_state_update(length, order)
            if stepping:                         # a step that was taken, not one that failed
                self._annotate_the_solve_event(timestep=length)
        except Exception:
            if steps_state:                      # a step is taken whole, or not at all
                self._restore_the_unknowns(held)
                self._has_solution = held_a_solution     # the next solve starts from it
            raise
        finally:
            if steps_state:
                law._end_step()
        if steps_state and getattr(type(law), "yields", False):
            law._warn_of_points_past_the_apex(self.mesh)
        return result

    def _refuse_values_out_of_range(self, law):
        """Raise ``ValueError`` for a value this solve cannot take: a parameter of the
        law out of its range, or an initial stress with a law that yields."""
        if law is None:
            return
        law._refuse_parameters_out_of_range()
        if (getattr(type(law), "yields", False)
                and sympy.Matrix(self.initial_stress.sym).is_zero_matrix is not True):
            raise ValueError(
                f"{type(law).__name__} does not read the initial stress in its yield yet: "
                "the yield would be tested on the stress the law carries, without it. Set "
                "the initial stress to zero, or load the body to its initial state.")

    def _refuse_values_on_every_rank(self, law):
        """:meth:`_refuse_values_out_of_range`, agreed: a value may be set from one
        rank's own data, and a solve refused on one rank alone would leave the others
        waiting in it. COLLECTIVE."""
        problem = None
        try:
            self._refuse_values_out_of_range(law)
        except ValueError as error:              # raised below, on every rank together
            problem = str(error)
        uw.mpi.collective_raise(problem, error=ValueError)

    def _annotate_the_solve_event(self, **detail):
        """Add ``detail`` to the solve event this solve recorded in the open
        ``model.step``. A no-op outside one; a failure to record never stops
        the solve."""
        try:
            step = uw.get_default_model()._open_step
            if step is None:
                return
            part, _label = self._transcript_identity()
            for event in reversed(step.events):
                if event.get("kind") == "solve" and event.get("part") == part:
                    event.update(detail)
                    return
        except Exception:
            # Charter S4: sanctioned. The transcript records the run and never
            # takes part in it; a missing detail is a gap in the record.
            pass

    def _record_state_update(self, length, order):
        """Record the law's state update as an operator of the step, with its
        adjoint verdict. A no-op outside ``model.step``; a failure to record
        never stops the solve."""
        try:
            model = uw.get_default_model()
            part, _label = self._transcript_identity()
            law = self.constitutive_model
            model._record_step_event(
                "state_update", f"{type(law).__name__}({', '.join(self.law_state.names)})",
                part=part, dt=float(length), order=int(order), state=list(self.law_state.names),
                adjoint={"supported": False,
                         "reason": "the solid law's state update at the integration "
                                   "points is not differentiated by the transcript walk"})
        except Exception:
            # Charter S4: sanctioned, as above: an unrecorded update is a gap in
            # the record, not a failure of the step.
            pass

    @property
    def law_state(self):
        r"""The law's state at the integration points
        (:class:`~underworld3.systems._integration_point_state.IntegrationPointState`),
        allocated from the law's ``state_declaration`` when the law is given;
        empty for a law without state."""
        return getattr(self, "_law_state", None)

    @property
    def state(self):
        r"""What the last solve left on this solver that steers the next one
        (:class:`ElasticityStepState`): the base solver's, and the length of the
        last step that completed, which a BDF2 step reads. A snapshot
        (``model.save_state``) carries it and ``load_state`` puts it back."""
        base = super().state
        return ElasticityStepState(has_solution=base.has_solution,
                                   previous_time_step=self.previous_time_step)

    @state.setter
    def state(self, s):
        super(_SolidMechanics, type(self)).state.fset(self, s)
        self._previous_time_step = getattr(s, "previous_time_step", None)

    @property
    def previous_time_step(self):
        r"""The length of the last step that completed, in model units, or
        ``None`` (no step yet, a new law, or after :meth:`reset_step_history`): a
        BDF2 step reads it for its step ratio. After reading a law's state back
        from a checkpoint on a new solver, set it to the last step's length (a
        quantity of time, or a number in model units) to continue at order 2; left
        ``None``, the next step is a backward-Euler step."""
        return getattr(self, "_previous_time_step", None)

    @previous_time_step.setter
    def previous_time_step(self, value):
        self._previous_time_step = (None if value is None else _refuse_a_step_that_is_not_one(
            uw.function.quantities.from_raw_pint(value)))

    def reset_step_history(self):
        r"""Make the next step a backward-Euler step, as the first step is.
        Call it where the load jumps or its rate changes: BDF2's history carries
        the rate before the change, which drops the run to first order and, in
        the stiff limit, overshoots the stress for a step. The stored state is
        kept."""
        self._previous_time_step = None

    def _refuse_a_law_held_elsewhere(self, model_or_class):
        """A law instance whose state another solver holds would rebind its
        state here and leave the other solver reading this one's: refused."""
        held = getattr(model_or_class, "_law_state", None)
        owner = held.owner if held is not None else None
        if owner is not None and owner is not self:
            raise TypeError(
                f"this {type(model_or_class).__name__} is held by another solver: give "
                "each solver its own law (assign the class, or a new instance).")

    def _bind_law_state(self):
        """Allocate the state the law declares, at zero, and bind it to the law.
        A law given again to the solver that holds it keeps its state; a new law
        starts from zero."""
        from ._integration_point_state import IntegrationPointState
        law = self.constitutive_model
        if (law is not None and self.law_state is not None
                and getattr(law, "_law_state", None) is self.law_state):
            return
        declared = dict(type(law).state_declaration) if law is not None else {}
        if not uw.get_default_model().has_units():
            # a state's units mean something only beside reference quantities;
            # without them (and in strict units mode) a field may not carry any
            declared = {name: declaration[:2] for name, declaration in declared.items()}
        self._law_state = IntegrationPointState(self.mesh, declared, prefix="elasticity_state",
                                                owner=self)
        self._previous_time_step = None              # a new law's history starts here
        if law is not None:
            law._bind_state(self._law_state)

    def add_gravity_restoring_bc(self, conds, boundary):
        r"""Add the gravity restoring traction of a displaced surface or density
        interface, :math:`\mathbf t = -\Delta\rho\,g\,(\mathbf u\cdot\hat{\mathbf n})
        \hat{\mathbf n}`, on ``boundary``.

        On a fixed mesh in small strain the boundary does not move, but the
        material does: a free surface displaced by :math:`\mathbf u\cdot\hat{\mathbf n}`
        along its outward normal carries the weight of the rock above or below
        its rest position, and so does a density interface with the contrast
        :math:`\Delta\rho` across it. This is that weight, linearised (the
        incompressible, Winkler form). It holds where the normal is along
        gravity: horizontal surfaces, or concentric ones under radial gravity;
        on a dipping interface the weight acts along gravity, not the normal.

        The traction alone gives the response to a load; an initial stress and
        a body force for the reference (lithostatic) state matter only for a law
        that reads the total stress, and then the substrate boundary needs the
        reference weight :math:`\rho g H` as a natural condition, or the body
        sinks. A body that relaxes comes to isostatic support when it is nearly
        incompressible. A compressible one comes to a nearby state: the
        restoring traction on its top counts its own compression as material
        displaced, which a fixed mesh cannot tell apart; for a column on a
        substrate the relative difference is :math:`k_t k_b H/(M(k_t + k_b))`,
        with :math:`M` its uniaxial modulus (3e-4 for a 10 km column of rock).

        Parameters
        ----------
        conds : number, quantity or expression
            :math:`\Delta\rho\,g`, a weight per unit volume (Pa/m), with
            :math:`\Delta\rho` the density below the boundary less the density
            above it, "below" meaning in the direction of gravity: for a free
            surface the density of the rock, for a stably stratified interface a
            positive contrast. (The traction does not depend on which way
            :math:`\hat{\mathbf n}` points.) A field or an expression is taken as
            given.
        boundary : str
            The boundary label.

        Notes
        -----
        The traction reads the displacement, so it enters the residual and the
        Jacobian (a natural condition: ``add_natural_bc`` with the value
        :math:`\Delta\rho g(\mathbf u\cdot\hat{\mathbf n})\hat{\mathbf n}`, minus the
        traction). It also holds a body against vertical rigid motion, as an
        inviscid substrate does. The normal is the facet's, ``mesh.Gamma``, at
        each quadrature point (a flat facet's on a degree-1 mesh of a curved
        boundary: second order). On an internal interface of the mixed form,
        use a discontinuous pressure (``p_continuous=False``): with a continuous
        one the interface's displacement is first order, as for any load on
        that interface."""
        coefficient = uw.function.quantities.from_raw_pint(conds)
        _refuse_a_weight_of_another_dimension(coefficient)
        _refuse_a_plain_body_force(coefficient, self.Unknowns.u,
                                   owner=f"{type(self).__name__.removeprefix('SNES_')}"
                                         ".add_gravity_restoring_bc",
                                   unknown="displacement", example_units="Pa/m")
        coefficient = _nondimensional_row([coefficient], 1)[0, 0]
        normal = sympy.Matrix(self.mesh.Gamma).reshape(1, self.mesh.cdim)
        displacement = sympy.Matrix(self.Unknowns.u.sym).reshape(1, self.mesh.cdim)
        along_the_normal = (displacement * normal.T)[0, 0]
        self.add_natural_bc(coefficient * along_the_normal * normal, boundary)

    def add_nitsche_bc(self, *args, **kwargs):
        r"""Not available on the elasticity solvers: refused.

        The Nitsche condition builds its consistency term from the constitutive
        law's flux, which for a solid law is the deviatoric stress only (the
        volumetric stress and the initial stress are the solver's), and scales its
        penalty by the shear modulus. Here it would impose the datum with an error
        that falls only as the penalty grows. Use ``add_rotated_freeslip_bc`` for
        free slip (the preferred condition on every solver) or
        ``add_essential_bc``."""
        raise NotImplementedError(
            f"add_nitsche_bc is not available on {type(self).__name__}: its consistency "
            "term would miss the volumetric and initial stresses. Use "
            "add_rotated_freeslip_bc for free slip, or add_essential_bc.")


class SNES_Elasticity(_SolidMechanics, _ConstitutiveModelStateMixin, SNES_Vector):
    r"""Static solid mechanics in displacement form.

    Solves :math:`\nabla\cdot\boldsymbol\sigma + \mathbf f = \mathbf 0` for the
    total displacement :math:`\mathbf u`, with

    .. math::

        \boldsymbol\sigma = \boldsymbol\sigma_0 - p\,\mathbf I + \boldsymbol\tau,
        \qquad p = -K\left(\operatorname{tr}\boldsymbol\varepsilon
            - \operatorname{tr}\boldsymbol\varepsilon^{\rm in}\right),

    where the constitutive law (``uw.constitutive_models.solid``) supplies the
    deviatoric stress :math:`\boldsymbol\tau`, the bulk modulus :math:`K` and any
    inelastic strain. A purely elastic problem is one direct solve. For a nearly
    incompressible material use ``Elasticity_Mixed``.

    Parameters
    ----------
    mesh : Mesh
        A volume mesh, 2-D (plane strain) or 3-D.
    displacementField : MeshVariable, optional
        The displacement, ``dim`` components. Created if not supplied, in metres in
        a model with reference quantities; a field you pass needs units
        (``units="m"``) to read in metres.
    degree : int, default 2
        Polynomial degree of the displacement.
    verbose : bool, default False

    Notes
    -----
    ``add_natural_bc(conds, boundary)`` takes minus the traction,
    :math:`-\boldsymbol\sigma\cdot\hat{\mathbf n}`; a pressure :math:`p` on a
    boundary is ``p * n`` with ``n`` the outward normal (``mesh.Gamma``).
    Free slip is ``add_rotated_freeslip_bc``; ``add_nitsche_bc`` is refused (see
    its docstring).

    Examples
    --------
    A plane-strain block under its own weight, fixed at the base:

    >>> solver = uw.systems.Elasticity(mesh)
    >>> solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
    >>> solver.constitutive_model.Parameters.shear_modulus = 1.0
    >>> solver.constitutive_model.Parameters.bulk_modulus = 5.0 / 3.0
    >>> solver.bodyforce = [0.0, -1.0]
    >>> solver.add_essential_bc([0.0, 0.0], "Bottom")
    >>> solver.solve()
    """

    class _Unknowns(SNES_Vector._Unknowns):
        r"""The solver's kinematics: the unknown is a displacement, and ``E`` is
        the strain :math:`\tfrac12(\nabla\mathbf u + \nabla\mathbf u^T)`. The solid
        laws read ``kinematics`` and refuse any other solver's unknowns."""

        kinematics = "displacement"

    @timing.routine_timer_decorator
    def __init__(
        self,
        mesh: uw.discretisation.Mesh,
        displacementField: Optional[uw.discretisation.MeshVariable] = None,
        degree: int = 2,
        verbose: bool = False,
    ):
        _refuse_a_manifold(mesh)
        if displacementField is None:
            displacementField = _solver_displacement(mesh, degree, self)
        super().__init__(mesh, displacementField, degree, verbose)
        self._bodyforce = expression(
            Rf"\mathbf{{f}}_0\left( {self.Unknowns.u.symbol} \right)",
            sympy.Matrix([[0] * mesh.dim]),
            "Elasticity body force per unit volume: f_0",
        )
        self._create_initial_stress()
        self._constitutive_model = None
        self._needs_function_rewire = True
        self.tolerance = self.DEFAULT_TOLERANCE
        self._stop_on_the_residual_alone()

    @property
    def constitutive_model(self):
        r"""The solid-mechanics law (``uw.constitutive_models.solid``): a class,
        which the solver instantiates on its unknowns, or an instance."""
        return self._constitutive_model

    @constitutive_model.setter
    def constitutive_model(self, model_or_class):
        self._refuse_what_is_not_a_solid_law(model_or_class)
        self._refuse_a_law_held_elsewhere(model_or_class)
        SNES_Vector.constitutive_model.fset(self, model_or_class)
        self._bind_law_state()
        self._needs_function_rewire = True
        if type(self._constitutive_model).relaxes:
            import warnings
            warnings.warn(
                f"{type(self._constitutive_model).__name__} relaxes or yields: over a step "
                "its shear stiffness falls below its bulk modulus, and the displacement "
                "form locks as the effective Poisson ratio approaches one half. Use "
                "uw.systems.Elasticity_Mixed for such a law.", UserWarning, stacklevel=2)

    @property
    def pressure(self):
        r"""The pressure, :math:`p = -K(\operatorname{tr}\boldsymbol\varepsilon -
        \operatorname{tr}\boldsymbol\varepsilon^{\rm in})`, positive in compression
        (the initial stress not included)."""
        law = self._law("pressure")
        return -law.Parameters.bulk_modulus * law.volumetric_strain

    def _flux_closure(self, tau):
        r"""The momentum flux built on a deviatoric stress: the initial stress
        less the pressure. ``F1`` is this applied to the law's flux; the Newton
        tangent applies it to the law's tangent flux, so the volumetric term
        stays in the tangent."""
        return (self._initial_stress_term() - self.pressure * sympy.eye(self.mesh.cdim)
                + sympy.Matrix(tau))

    F0 = Template(
        r"\mathbf{f}_0\left( \mathbf{u} \right)",
        lambda self: -self.bodyforce.sym,
        r"""Pointwise term: less the body force.""",
    )

    F1 = Template(
        r"\mathbf{F}_1\left( \mathbf{u} \right)",
        lambda self: self._flux_closure(self.stress_deviator),
        r"""Flux term: the total stress :math:`\boldsymbol\sigma`.""",
    )


class SNES_Elasticity_Mixed(_SolidMechanics, SNES_Stokes):
    r"""Solid mechanics in mixed displacement-pressure form.

    Solves the saddle point

    .. math::

        \nabla\cdot\boldsymbol\sigma + \mathbf f = \mathbf 0, \qquad
        K\left(\operatorname{tr}\boldsymbol\varepsilon
            - \operatorname{tr}\boldsymbol\varepsilon^{\rm in}\right) + P = 0,
        \qquad \boldsymbol\sigma = \boldsymbol\sigma_0 - P\,\mathbf I + \boldsymbol\tau,

    for the total displacement :math:`\mathbf u` and the pressure, where
    :math:`P = p - \lambda\mu\nabla\cdot\mathbf u` is the mechanical pressure
    (:math:`\lambda` the augmented-Lagrangian :attr:`penalty`, zero by default, and
    :math:`\mu` the shear modulus, the law's ``K``), and the constitutive law
    (``uw.constitutive_models.solid``) supplies :math:`\boldsymbol\tau`, the bulk
    modulus :math:`K` and any inelastic strain. The pressure does not lock as
    :math:`K/\mu` grows, as it does in the displacement form on low-order elements:
    this is the form for a material that relaxes or yields. The constraint row is
    written in stress, and its pressure preconditioner is :math:`(1 + K/\mu)M`. The
    saddle point assembles the constraint's pressure tangent, so a linear problem
    takes one Newton step when its inner solves are exact; with the inexact inner
    solves a nearly incompressible problem may take two or three, and the
    displacement is within the tolerance. The constraint row is the law's:
    ``constraints`` is read-only.

    Parameters
    ----------
    mesh : Mesh
        A volume mesh, 2-D (plane strain) or 3-D.
    displacementField : MeshVariable, optional
        The displacement, ``dim`` components; created if not supplied.
    pressureField : MeshVariable, optional
        The pressure; created if not supplied.
    degree : int, default 2
        Polynomial degree of the displacement; the pressure is one lower.
    p_continuous : bool, default True
        Continuity of the pressure.
    verbose : bool, default False

    Notes
    -----
    The boundary conditions, loads and initial stress are those of
    :class:`SNES_Elasticity`. The pressure has no null space (the constraint's
    :math:`P` term
    removes it), so ``petsc_use_pressure_nullspace`` is refused; the DEVSS split,
    a viscoelastic flow device, is refused too.

    In 3-D, set a :attr:`penalty` (1 will do, or :math:`K/\mu` if that is smaller)
    where the displacement conditions
    allow a uniform dilation, as rollers on three walls that meet at a corner do. A
    dilation has no deviatoric strain, so without a penalty the displacement block is
    singular. The problem is still well posed, but the preconditioner inverts that
    block and the iterative solve stalls: it warns that it diverged.
    """

    class _Unknowns(SNES_Stokes._Unknowns):
        r"""The solver's kinematics: the unknown is a displacement. The solid laws
        read ``kinematics`` and refuse any other solver's unknowns."""

        kinematics = "displacement"

        @property
        def mechanical_pressure(inner_self):
            r"""The solver's :attr:`pressure`, for a law whose yield reads it: the
            solved ``p`` is not it where the penalty is not zero."""
            return inner_self._owning_solver.pressure

    _solver_terms = _SolidMechanics._solver_terms + (
        ("penalty", "augmented-Lagrangian grad-div penalty (0 = off); the constraint "
                    "reads the mechanical pressure"),
    )

    @timing.routine_timer_decorator
    def __init__(
        self,
        mesh: uw.discretisation.Mesh,
        displacementField: Optional[uw.discretisation.MeshVariable] = None,
        pressureField: Optional[uw.discretisation.MeshVariable] = None,
        degree: int = 2,
        p_continuous: bool = True,
        verbose: bool = False,
    ):
        _refuse_a_manifold(mesh)
        if displacementField is None:
            # the saddle point would make a velocity, in m/s in a units model
            displacementField = _solver_displacement(mesh, degree, self)
        super().__init__(mesh, displacementField, pressureField, degree, p_continuous, verbose)
        self._bodyforce.description = "Elasticity body force per unit volume: f_0"
        self._create_initial_stress()
        self.tolerance = self.DEFAULT_TOLERANCE
        self._stop_on_the_residual_alone()

    @property
    def constitutive_model(self):
        r"""The solid-mechanics law (``uw.constitutive_models.solid``): a class,
        which the solver instantiates on its unknowns, or an instance."""
        return self._constitutive_model

    @constitutive_model.setter
    def constitutive_model(self, model_or_class):
        self._refuse_what_is_not_a_solid_law(model_or_class)
        self._refuse_a_law_held_elsewhere(model_or_class)
        SNES_Stokes.constitutive_model.fset(self, model_or_class)
        self._bind_law_state()
        self._needs_function_rewire = True

    @property
    def constraints(self):
        r"""The constraint row, the law's, in units of stress:
        :math:`K(\operatorname{tr}\boldsymbol\varepsilon - \operatorname{tr}
        \boldsymbol\varepsilon^{\rm in}) + P` in the mechanical pressure :math:`P`
        (read-only).

        Written in stress, the row's residual is a force imbalance like the
        momentum rows', so the solve's convergence test weighs both alike. In
        strain units, :math:`\operatorname{tr}\boldsymbol\varepsilon + P/K`, its
        residual was :math:`K` times smaller, and a nearly incompressible solve
        stopped with the volumetric displacement unconverged (5% off a tight solve
        at :math:`K/\mu = 5000`, measured 2026-12-11)."""
        law = self.constitutive_model
        if law is None:
            return sympy.Matrix([self.div_u])
        return sympy.Matrix([law.Parameters.bulk_modulus * law.volumetric_strain + self.pressure])

    @constraints.setter
    def constraints(self, value):
        raise AttributeError(
            "Elasticity_Mixed's constraint is the law's, K (trace(eps) - trace(eps_in)) "
            "+ P, and cannot be set: set the law's bulk modulus instead.")

    @property
    def saddle_preconditioner(self):
        r"""The pressure preconditioner's term, :math:`K/\mu` unless set. The
        saddle point adds the constraint's own :math:`|\partial h_0/\partial p| = 1`,
        so the pressure block is :math:`(1 + K/\mu)M`, the Schur complement's scale
        for the row written in stress."""
        if self._saddle_preconditioner is not None:
            return self._saddle_preconditioner
        law = self.constitutive_model
        if law is None:
            return None
        return law.Parameters.bulk_modulus / law.K

    @saddle_preconditioner.setter
    def saddle_preconditioner(self, value):
        SNES_Stokes.saddle_preconditioner.fset(self, value)

    #: The mixed form's own default penalty: none. Not Stokes's, so that a change
    #: there does not move an elastic answer.
    DEFAULT_PENALTY = 0.0

    @property
    def penalty(self):
        r"""The augmented-Lagrangian penalty :math:`\lambda`, zero by default. The
        constraint reads the mechanical pressure, so the continuous problem does
        not depend on it; discretely it moves the solution from the mixed form's
        (zero) to the displacement form's (:math:`K/\mu`, where the multiplier
        vanishes). Above :math:`K/\mu` the constraint's coefficient of
        :math:`\operatorname{tr}\boldsymbol\varepsilon` changes sign and the solution
        leaves that range: refused where the moduli are numbers."""
        return SNES_Stokes.penalty.fget(self)

    @penalty.setter
    def penalty(self, value):
        self._refuse_a_penalty_out_of_range(value)
        SNES_Stokes.penalty.fset(self, value)

    def _refuse_a_penalty_out_of_range(self, value):
        """Raise if the penalty, with the moduli in force, is negative (a negative
        grad-div term makes the momentum operator indefinite) or above K/mu (the
        row's coefficient of trace(eps) changes sign). A penalty or modulus that is
        not a number (a field, an expression of the unknowns) is not checked; the
        docstring's limit applies to it."""
        penalty = _numeric_value(value)
        if penalty is None:
            return
        if penalty < 0:
            raise ValueError(f"Elasticity_Mixed.penalty = {penalty:g} is negative: a negative "
                             "grad-div term makes the momentum operator indefinite.")
        law = self.constitutive_model
        if law is None:
            return
        K, mu = _numeric_value(law.Parameters.bulk_modulus), _numeric_value(law.K)
        if K is None or mu is None or mu <= 0:
            return
        if penalty > (K / mu) * (1 + 1.0e-12):
            raise ValueError(
                f"Elasticity_Mixed.penalty = {penalty:g} is above K/mu = {K / mu:g}: the "
                "constraint's coefficient of trace(eps) would change sign. At K/mu the "
                "multiplier vanishes and the solution is the displacement form's.")

    def _refuse_values_out_of_range(self, law):
        """The law's values, and the penalty against the moduli now in force (they, or
        a named penalty, can change after the penalty was set)."""
        super()._refuse_values_out_of_range(law)
        self._refuse_a_penalty_out_of_range(self.penalty)

    def set_pressure_gauge(self, boundary, reference=0.0):
        r"""Not available: the constraint's :math:`P` term fixes the pressure, which has no
        gauge to choose. Removing a surface mean would violate the constraint."""
        raise NotImplementedError(
            "Elasticity_Mixed's pressure is fixed by its constraint; it has no gauge.")

    def estimate_dt(self, *args, **kwargs):
        r"""Not available: the unknown is a displacement, not a velocity, and there
        is no advective time step."""
        raise NotImplementedError(
            "Elasticity_Mixed has no advective time step: its unknown is a displacement.")

    @classmethod
    def describe_class(cls, depth=4):
        description = super().describe_class(depth)
        description["facts"]["unknown"] = "displacement and pressure, a saddle point"
        return description

    @property
    def pressure(self):
        r"""The mechanical pressure, :math:`P = p - \lambda\mu\nabla\cdot\mathbf u`,
        positive in compression (the initial stress not included): the solved
        pressure itself when the :attr:`penalty` is zero."""
        return self.p.sym[0] - self.penalty * self._law("pressure").K * self.div_u

    def _flux_closure(self, tau):
        r"""The momentum flux built on a deviatoric stress: the initial stress
        plus the Stokes closure (less the mechanical pressure). ``F1`` is this
        applied to the law's flux; the Newton tangent to the law's tangent flux."""
        return self._initial_stress_term() + SNES_Stokes._flux_closure(self, tau)

    F0 = Template(
        r"\mathbf{f}_0\left( \mathbf{u} \right)",
        lambda self: -self.bodyforce.sym,
        r"""Momentum equation pointwise term: less the body force.""",
    )

    F1 = Template(
        r"\mathbf{F}_1\left( \mathbf{u} \right)",
        lambda self: self._flux_closure(self.stress_deviator),
        r"""Momentum equation flux: the total stress, initial stress less the
        mechanical pressure plus the deviatoric stress,
        :math:`\boldsymbol\sigma_0 - P\mathbf I + \boldsymbol\tau`.""",
    )

    PF0 = Template(
        r"\mathbf{h}_0\left( \mathbf{p} \right)",
        lambda self: sympy.Matrix((self.constraints)),
        r"""Constraint row, in units of stress: the bulk modulus times the
        elastic volumetric strain, plus the mechanical pressure,
        :math:`K(\operatorname{tr}\boldsymbol\varepsilon
        - \operatorname{tr}\boldsymbol\varepsilon^{\rm in}) + P = 0`.""",
    )

    @property
    def petsc_use_pressure_nullspace(self):
        r"""Always ``False``: the constraint's :math:`P` term removes the pressure's
        null space."""
        return False

    @petsc_use_pressure_nullspace.setter
    def petsc_use_pressure_nullspace(self, value):
        if value:
            raise ValueError(
                "Elasticity_Mixed's pressure has no null space: the P term of its "
                "constraint fixes the pressure.")

    @property
    def petsc_use_nullspace(self):
        r"""Whether a null space is set: never the pressure's; a rigid-body
        displacement basis, if one is given with ``petsc_velocity_nullspace_basis``."""
        return len(self._petsc_velocity_nullspace_basis) > 0

    @petsc_use_nullspace.setter
    def petsc_use_nullspace(self, value):
        if value:
            raise ValueError(
                "Elasticity_Mixed's pressure has no null space; for rigid-body "
                "displacement modes set petsc_velocity_nullspace_basis.")

    @property
    def devss_viscosity(self):
        r"""Always ``None``: the DEVSS split is a device of viscoelastic flow."""
        return None

    @devss_viscosity.setter
    def devss_viscosity(self, value):
        if value is not None:
            raise NotImplementedError(
                "The DEVSS split is a device of viscoelastic flow; it does not apply to "
                "Elasticity_Mixed.")


def _solver_displacement(mesh, degree, owner):
    """The displacement a solver makes for itself: in metres in a model with
    reference quantities, a plain field otherwise."""
    from underworld3.discretisation.discretisation_mesh_variables import (_mark_made_by,
                                                                         _owned_name)
    units = "m" if uw.get_default_model().has_units() else None
    # a name a user's own field is unlikely to take: a user variable declared
    # later under the same name would share this one's storage
    displacement = uw.discretisation.MeshVariable(
        _owned_name(mesh, "elasticity_displacement",
                    lambda k: f"elasticity_displacement_{k}", owner),
        mesh, mesh.cdim, vtype=uw.VarType.VECTOR, degree=degree, units=units,
        varsymbol=r"\mathbf{u}")
    _mark_made_by(displacement, owner)
    return displacement


def _refuse_a_weight_of_another_dimension(value):
    """Raise if ``value``, a gravity restoring coefficient, carries units that
    are not a weight per unit volume (Pa/m)."""
    dimensionality = _constant_dimensionality(value)
    expected = uw.units("Pa/m").dimensionality
    if dimensionality is None or dimensionality == expected:
        return
    raise ValueError(
        f"add_gravity_restoring_bc: {value} has the dimension {dimensionality}; the "
        f"coefficient is a weight per unit volume, {expected} (Pa/m): a density "
        "(contrast) times gravity, in kg/m**3 * m/s**2.")


def _refuse_a_step_that_is_not_one(timestep):
    """The step length in model units, after refusing a step that is not a
    positive, finite time: a quantity of another dimension, a plain number in a
    model with reference quantities (ambiguous), zero, negative or infinite."""
    import math
    units = uw.get_units(timestep)
    if units is not None:
        if uw.units(str(units)).dimensionality != uw.units("s").dimensionality:
            raise ValueError(f"solve(timestep={timestep!r}): a step is a time; this is "
                             f"in {units}.")
    elif uw.get_default_model().has_units() and not isinstance(timestep, sympy.Basic):
        raise ValueError(
            f"solve(timestep={timestep!r}): in a model with reference quantities give "
            "the step as a quantity of time, e.g. uw.quantity(10, 'year').")
    length = _numeric_value(timestep)
    if length is None or not length > 0:
        raise ValueError(f"solve(timestep={timestep!r}): a step must be positive.")
    if not math.isfinite(length):
        raise ValueError(f"solve(timestep={timestep!r}): a step must be finite.")
    return length


def _numeric_value(value):
    """A number, a quantity or a named expression as a number in model units, or
    ``None`` when it is not a number (a field, an expression of the unknowns)."""
    from underworld3.function.expressions import unwrap_expression
    try:
        value = unwrap_expression(value, mode="nondimensional")
        return float(getattr(value, "magnitude", value))
    except (TypeError, ValueError):
        return None


def _refuse_a_manifold(mesh):
    if mesh.dim != mesh.cdim:
        raise NotImplementedError(
            "The elasticity solvers solve on a volume mesh (2-D plane strain or 3-D); "
            f"this mesh is a {mesh.dim}-D manifold in {mesh.cdim}-D.")


def _refuse_a_stress_of_another_dimension(value, displacement):
    """Raise if ``value``, an initial-stress entry, carries units whose dimension
    is not a pressure: a constant, a field or an expression with units. A
    quantity without units is refused in a model with reference quantities when
    the displacement has units, as a plain number is; an expression without
    units is taken in model units."""
    dimensionality = _constant_dimensionality(value)
    if dimensionality is None and not isinstance(value, uw.function.quantities.UWQuantity):
        units = uw.get_units(value)
        dimensionality = None if units is None else uw.units(str(units)).dimensionality
    expected = uw.units("Pa").dimensionality
    if dimensionality == expected:
        return
    dimensionless = uw.units("").dimensionality
    if dimensionality is None or dimensionality == dimensionless:
        unitless_quantity = isinstance(value, uw.function.quantities.UWQuantity)
        if (unitless_quantity and getattr(displacement, "units", None) is not None
                and uw.get_default_model().has_units()):
            raise ValueError(
                f"initial_stress: the quantity {value} has no units, in a model with "
                "reference quantities: give it the dimension of a stress, e.g. "
                'uw.quantity(value, "MPa").')
        return
    raise ValueError(
        f"The initial stress entry {value} has the dimension {dimensionality}; a "
        f"stress is a pressure, {expected} (Pa).")
