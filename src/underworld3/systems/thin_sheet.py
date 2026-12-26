r"""Thin-sheet solver: a vertically averaged (plane-stress) viscous or
viscoelastic sheet, flat or on a surface embedded in three dimensions.

The sheet carries a tangential velocity :math:`\mathbf{u}` and a thickness
:math:`L`. Vertical averaging with the plane-stress closure
:math:`\sigma_{nn} = 0` on the dynamic stress eliminates the pressure:
with :math:`\boldsymbol{\tau}` the deviatoric stress of an incompressible
material, :math:`p = \tau_{nn} = -\operatorname{tr}_s \boldsymbol{\tau}`, so the
in-plane stress is

.. math::

    \boldsymbol{\sigma} = \boldsymbol{\tau}
    + \operatorname{tr}(\boldsymbol{\tau})\,\mathbf{P},
    \qquad \mathbf{P} = \mathbf{I} - \hat{\mathbf{n}}\hat{\mathbf{n}}^T,

(England & McKenzie 1982). Any deviatoric constitutive law applies unchanged,
a Maxwell viscoelastic one included (a transversely isotropic one on a flat
sheet only); for a Newtonian sheet
:math:`\boldsymbol{\sigma} = 2\eta\,(\dot{\boldsymbol\varepsilon}_s
+ \operatorname{tr}\dot{\boldsymbol\varepsilon}_s\,\mathbf{P})`, whose uniaxial
limit is the Trouton viscosity :math:`3\eta`. The momentum balance solved is

.. math::

    -\nabla_s \cdot \left( L\,\boldsymbol{\sigma} \right)
    + c\,(\mathbf{u} - \mathbf{u}_\mathrm{ref})
    = L\,\mathbf{f} + \mathbf{t}_b,

with :math:`c` a basal drag coefficient (:math:`\eta_a/h_a` for a viscous
substrate) against a reference velocity, :math:`\mathbf{f}` a body force per
unit volume (as for ``Stokes``) and :math:`\mathbf{t}_b` a basal traction. There
is no pressure unknown, so this is a vector problem, not a saddle point; the
plane-stress pressure :math:`-\operatorname{tr}\boldsymbol\tau` is available as
the diagnostic ``p``.

On a flat mesh :math:`\mathbf{P} = \mathbf{I}` and the velocity has two
components. On a manifold (``mesh.dim < mesh.cdim``, e.g.
:class:`~underworld3.meshing.SphericalManifold`) the velocity is carried in the
embedding space with :math:`\mathbf{P}` built from the surface normal; the
in-plane strain rate is :math:`\dot{\boldsymbol\varepsilon}_s = \mathbf{P}\,
\operatorname{sym}(\nabla_s \mathbf{u})\,\mathbf{P}`, the outer projection
supplying the curvature term :math:`-\mathbf{u}\cdot\nabla_s\hat{\mathbf{n}}`.
"""

from typing import Optional, Union

import numpy as np
import sympy

import underworld3 as uw
import underworld3.timing as timing
from underworld3.coordinates import CoordinateSystemType
from underworld3.systems import SNES_Vector
from underworld3.utilities._api_tools import Template

# the solvers' factory: a sheet's L and c_b are its own, never a user's
# same-named expression and never another sheet's
from .solvers import (_ConstitutiveModelStateMixin, _StressHistoryMixin, _nondimensional_row,
                      expression)
from .ddt import SemiLagrangian as SemiLagrangian_DDt
from .ddt import Lagrangian as Lagrangian_DDt


def _is_transversely_isotropic(model_or_class):
    """Whether a constitutive model (a class, an instance, or a composite's
    constituents) is transversely isotropic."""
    ti = uw.constitutive_models.TransverseIsotropicFlowModel
    if isinstance(model_or_class, type):
        return issubclass(model_or_class, ti)
    parts = getattr(model_or_class, "_constitutive_models", None) or [model_or_class]
    return any(isinstance(part, ti) for part in parts)


def _sheet_normal(mesh):
    r"""Unit normal :math:`\hat{\mathbf{n}}` of the sheet as a ``(1, cdim)``
    row, or ``None`` on a flat (volume) mesh."""
    if mesh.dim == mesh.cdim:
        return None
    if mesh.CoordinateSystem.coordinate_type is CoordinateSystemType.SPHERICAL:
        return sympy.Matrix(mesh.CoordinateSystem.unit_e_0).reshape(1, mesh.cdim)
    raise NotImplementedError(
        "ThinSheet needs the surface normal of the sheet: only a flat mesh "
        "or a spherical manifold (CoordinateSystemType.SPHERICAL) is supported.")


def _facet_normal_field(mesh):
    r"""Unit normal of each (flat) cell of a manifold mesh as a cell-wise
    constant vector field, built once per mesh.

    The strain rate the assembler sees is the gradient along the flat facets,
    so the in-plane projector has to use the facet's own normal: with the
    analytic normal of the true surface a rigid rotation (a Killing field,
    zero strain on the sphere) keeps a spurious strain of order :math:`h`
    (measured: 0.7% of the velocity at h = 0.25). The sign of the normal does
    not enter :math:`\mathbf{n}\mathbf{n}^T`.
    """
    field = getattr(mesh, "_sheet_facet_normal", None)
    if field is None:
        # Recomputed from the geometry, never carried: a remesh transfer of
        # the old normals would hand the new cells the old cells' planes.
        field = uw.discretisation.MeshVariable(
            "sheet_facet_normal", mesh, mesh.cdim, degree=0, continuous=False,
            remesh_policy="reinit")
        mesh._sheet_facet_normal = field
        field._sheet_geometry_version = None
    _refresh_facet_normal(mesh)
    return field


def _refresh_facet_normal(mesh):
    """Refill the facet-normal field if the coordinates moved since it was
    filled (``mesh._geometry_version``, bumped by every deform and adapt).
    The projector reads the field's values, not a copy, so a refill is all a
    deformed sheet needs (#879: the normals were filled once and went stale)."""
    field = getattr(mesh, "_sheet_facet_normal", None)
    if field is None:
        return
    version = getattr(mesh, "_geometry_version", 0)
    if getattr(field, "_sheet_geometry_version", None) == version:
        return
    c_start, c_end = mesh.dm.getHeightStratum(0)
    normals = np.array([mesh.dm.computeCellGeometryFVM(c)[2] for c in range(c_start, c_end)],
                       dtype=float).reshape(-1, mesh.cdim)
    normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-300)[:, None]
    # written on every rank, an empty one included: the write may sync
    field.array[:, 0, :] = normals
    field._sheet_geometry_version = version


def _tangent_projector(mesh):
    r""":math:`\mathbf{P} = \mathbf{I} - \mathbf{n}\mathbf{n}^T` with the
    facet normal of the cell (the identity on a flat mesh), ``(cdim, cdim)``."""
    if mesh.dim == mesh.cdim:
        return sympy.eye(mesh.cdim)
    n = sympy.Matrix(_facet_normal_field(mesh).sym).reshape(1, mesh.cdim)
    return sympy.eye(mesh.cdim) - n.T * n


def _surface_spin(mesh, L):
    r"""Spin of a material element of a sheet on a curved surface,

    .. math::

        \mathbf{W} = \mathrm{skew}(\mathbf{P}\mathbf{L}\mathbf{P})
        + \dot{\mathbf{n}}\mathbf{n}^T - \mathbf{n}\dot{\mathbf{n}}^T,
        \qquad \dot{\mathbf{n}} = -\mathbf{L}^T\mathbf{n},

    with :math:`\mathbf{n}` the cell's facet normal, :math:`\mathbf{P}` its
    projector and :math:`\mathbf{L}` the surface velocity gradient the
    assembler supplies (projected on the derivative index only). The first term
    is the rotation within the surface; the second turns the normal, which for
    a tangential flow rotates at :math:`-\mathbf{L}^T\mathbf{n}` because
    :math:`\nabla_s(\mathbf{u}\cdot\mathbf{n}) = 0`. For a rigid rotation
    :math:`\mathbf{u} = \boldsymbol\omega\times\mathbf{X}` (exact in the P2
    space) this is the rotation tensor :math:`\boldsymbol\Omega` itself, so a
    Jaumann-rate stress is carried rigidly; :math:`\mathrm{skew}(\mathbf{L})`
    alone misses the turning of the normal."""
    n = sympy.Matrix(_facet_normal_field(mesh).sym).reshape(mesh.cdim, 1)
    P = sympy.eye(mesh.cdim) - n * n.T
    L = sympy.Matrix(L)
    PLP = P * L * P
    ndot = -L.T * n
    return (PLP - PLP.T) / 2 + ndot * n.T - n * ndot.T


class SNES_ThinSheet(_StressHistoryMixin, _ConstitutiveModelStateMixin, SNES_Vector):
    r"""Vertically averaged thin sheet (plane stress), viscous or viscoelastic.

    Solves

    .. math::

        -\nabla_s \cdot \left( L\,\boldsymbol{\sigma} \right)
        + c\,(\mathbf{u} - \mathbf{u}_\mathrm{ref})
        = L\,\mathbf{f} + \mathbf{t}_b,
        \qquad
        \boldsymbol{\sigma} = \boldsymbol{\tau}
        + \operatorname{tr}(\boldsymbol{\tau})\,\mathbf{P},

    for the sheet velocity :math:`\mathbf{u}`, with :math:`\boldsymbol{\tau}`
    the deviatoric stress of the constitutive model evaluated on the in-plane
    strain rate :math:`\dot{\boldsymbol\varepsilon}_s`. See the module
    docstring for the closure.

    Parameters
    ----------
    mesh : Mesh
        A flat mesh (``dim == cdim``) or a spherical manifold.
    velocityField : MeshVariable, optional
        Sheet velocity, ``cdim`` components. Created if not supplied.
    pressureField : MeshVariable, optional
        Receives the plane-stress pressure :math:`p = -\operatorname{tr}\boldsymbol\tau`
        after each solve (a diagnostic; the sheet has no pressure unknown).
        Created on first access of :attr:`p` if not supplied. The signature is
        Stokes', so a model script moves between a thin sheet and a thick one
        (``Stokes`` on a thin 3-D mesh) by changing the mesh and the class.
    degree : int, default 2
        Polynomial degree of the velocity space.
    p_continuous : bool, default True
        Continuity of the pressure diagnostic (degree ``degree - 1``).
    verbose : bool, default False
    DuDt, DFDt : optional
        Time-derivative managers; a viscoelastic constitutive model creates
        its own stress history when none is supplied.

    Examples
    --------
    A Newtonian sheet stretched along :math:`x` with free lateral edges
    carries :math:`\sigma_{xx} = 3\eta\dot\varepsilon` (the Trouton ratio):

    >>> sheet = uw.systems.ThinSheet(mesh)
    >>> sheet.constitutive_model = uw.constitutive_models.ViscousFlowModel
    >>> sheet.constitutive_model.Parameters.shear_viscosity_0 = 1
    >>> sheet.add_essential_bc([-1, None], "Left")
    >>> sheet.add_essential_bc([1, None], "Right")
    >>> sheet.solve()
    """

    class _Unknowns(SNES_Vector._Unknowns):
        """The sheet's kinematics: the strain rate handed to the constitutive
        model is the in-plane one, :math:`\mathbf{P}\,\mathrm{sym}(\nabla_s
        \mathbf{u})\,\mathbf{P}`."""

        @SNES_Vector._Unknowns.u.setter
        def u(inner_self, new_u):
            SNES_Vector._Unknowns.u.fset(inner_self, new_u)
            if new_u is not None:
                P = _tangent_projector(new_u.mesh)
                inner_self._E = P * inner_self._E * P
                inner_self._Einv2 = inner_self.second_invariant(sympy.Matrix(inner_self._E))
                if new_u.mesh.dim < new_u.mesh.cdim:
                    inner_self._W = _surface_spin(new_u.mesh, inner_self._L)

        def second_invariant(inner_self, M):
            r"""Second invariant of the 3-D deviatoric tensor that an in-plane
            tensor :math:`M` stands for: incompressibility puts
            :math:`M_{nn} = -\operatorname{tr} M` on the sheet normal, so

            .. math:: M_{II} = \sqrt{\tfrac12\left(M_{ij}M_{ij}
                + (\operatorname{tr} M)^2\right)}.

            Without the normal component a plane-stress uniaxial stretch yields
            at :math:`\sqrt{18/5}\,\tau_y` instead of the von Mises
            :math:`\sqrt{3}\,\tau_y` (the sheet thins where it stretches)."""
            return sympy.sqrt(((M**2).trace() + M.trace() ** 2) / 2)

    _solver_terms = (
        ("thickness", "sheet thickness L multiplying the in-plane stress"),
        ("bodyforce", "body force per unit volume; F0 carries -L f"),
        ("basal_drag", "drag coefficient c on the sheet velocity (eta_a / h_a)"),
        ("basal_coupling", "rows added by add_basal_drag / add_basal_traction, "
                           "entering F0 as residual terms"),
    )

    @timing.routine_timer_decorator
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
        super().__init__(mesh, velocityField, degree, verbose, DuDt=DuDt, DFDt=DFDt)

        self._P = _tangent_projector(mesh)
        self._thickness = expression(R"L", 1, "Sheet thickness")
        self._basal_drag = expression(R"c_b", 0, "Basal drag coefficient")
        self._bodyforce = expression(
            Rf"\mathbf{{f}}_0\left( {self.Unknowns.u.symbol} \right)",
            sympy.Matrix([[0] * self.mesh.cdim]),
            "Thin-sheet body force per unit volume: f_0(u)",
        )
        # basal coupling added by add_basal_drag / add_basal_traction: a list of
        # (1, cdim) rows entering F0 as residual terms (a drag c (u - u_ref),
        # a traction with its sign reversed)
        self._basal_terms = []
        # The pressure is not an unknown of the sheet; p = -tr(tau) is recovered
        # after each solve into a diagnostic field, created on demand so a script
        # written for Stokes (which reads solver.p) runs unchanged.
        self._p_degree = max(degree - 1, 1)
        self._p_continuous = p_continuous
        self._p_field = pressureField
        self._p_projection = None
        self._needs_function_rewire = True
        self._constitutive_model = None
        # On a manifold the velocity is carried in the embedding space; its
        # tangency u . n = 0 is a strong rotated constraint at every node (the
        # same per-node rotation as rotated free-slip and the split-node fault
        # pairs, so faults compose with it). Registering it routes solve()
        # through the rotated path.
        if mesh.dim < mesh.cdim:
            from underworld3.utilities.rotated_bc import SHEET_TANGENCY
            self._rotated_freeslip_bcs.append((SHEET_TANGENCY, _sheet_normal(mesh)))
        # Last-seen effective order of the stress history (it ramps over the
        # opening steps); a change rewires the pointwise functions.
        self._prev_effective_order = None

    @timing.routine_timer_decorator
    def solve(
        self,
        zero_init_guess: bool = None,
        timestep: float = None,
        _force_setup: bool = False,
        verbose: bool = False,
        evalf: bool = False,
        divergence_retries: int = 0,
        picard: int = 0,
    ):
        """Solve the sheet momentum balance; with a viscoelastic constitutive
        model, carry the stress history across the step first.

        Parameters
        ----------
        timestep : float
            Required when the constitutive model carries a stress history: the
            elastic timestep of the Maxwell element.
        zero_init_guess, verbose, divergence_retries, picard
            As for :meth:`SNES_Vector.solve`. A sheet on a manifold solves in the
            rotated loop (``rotated_bc.solve_rotated_freeslip``), which takes no
            automatic Picard step: ``picard=0`` is Newton from the start, and
            ``picard=N`` gives at least N Picard iterations, staying on Picard
            until the residual has fallen by ``solver.newton_switch_rtol``
            (default 1e-2). On a flat mesh a cold nonlinear solve takes one
            Picard step on its own, and ``picard=N`` gives N.
            Time reaches the sheet through ``mesh.t``, the model's clock.
        evalf : bool, default False
            Numerical evaluation during the history carry.
        """
        from underworld3.utilities.fault_contact import (
            refuse_essential_conditions_on_law_faults, warn_unpaired_split_faults)

        refuse_essential_conditions_on_law_faults(self)      # #940
        warn_unpaired_split_faults(self)
        _refresh_facet_normal(self.mesh)
        if self.Unknowns.DFDt is None:
            super().solve(zero_init_guess, _force_setup=_force_setup, verbose=verbose,
                          divergence_retries=divergence_retries, picard=picard)
            self._refresh_pressure(verbose)
            return
        if timestep is None:
            raise ValueError(
                "timestep is required for a viscoelastic sheet: call "
                "sheet.solve(timestep=dt)")
        if (self.mesh.dim < self.mesh.cdim
                and getattr(self.constitutive_model, "_objective_rate", "none") == "upper_convected"):
            raise NotImplementedError(
                "the upper-convected rate needs the full velocity gradient of a "
                "material element, which a sheet on a curved surface does not yet "
                "supply; use objective_rate='jaumann' (the spin is supplied) or 'none'.")
        self._stress_history_prepare(timestep, _force_setup=_force_setup)
        # Through _build, which destroys the old SNES before it makes a new one;
        # the setup run here before left it alive, a whole SNES per rebuild (#1026).
        self._build(verbose)
        self._stress_history_advance(timestep, verbose=verbose, evalf=evalf)
        super().solve(zero_init_guess, _force_setup=_force_setup, verbose=verbose,
                      divergence_retries=divergence_retries, picard=picard)
        self._stress_history_post_solve(timestep, verbose=verbose, evalf=evalf)
        self._keep_history_tangent()
        self._refresh_pressure(verbose)

    def _keep_history_tangent(self):
        r"""On a manifold, project every stored history level onto the tangent
        plane, :math:`\boldsymbol\sigma^* \leftarrow \mathbf{P}\boldsymbol\sigma^*\mathbf{P}`,
        with the analytic surface normal at each history node.

        The history is transported component by component in the embedding
        space, so a tensor carried along the curved surface keeps its Cartesian
        components while the tangent plane under it turns: it acquires normal
        components, which the plane-stress closure reads as a trace and so as a
        spurious pressure. Measured without this, an unfaulted Maxwell sheet
        driven by a divergence-free flow carried normal components up to 31% of
        the stress by t = 3. The projection removes the normal part left after
        the rotation.

        It is applied to the COMMITTED stress, after the solve, never between the
        transport and the solve. After the transport the history at a node still
        carries the components it had upstream, tangent to the upstream plane;
        the objective rotation inside the solve (the spin includes the turning of
        the normal) turns them into the node's own plane. Projecting first throws
        those components away before the rotation can use them: measured on a
        rigid quarter-turn of the sphere, a first-order error (4.0e-2 at 40 steps,
        1.9e-2 at 80) where the flat sheet carries the stress to 5e-4."""
        if self.mesh.dim == self.mesh.cdim:
            return
        self._record_history_projection()
        for level in self.Unknowns.DFDt.psi_star:
            coords = level.coords
            # TODO(BUG): the projection uses the sphere's radial normal, which is
            # wrong once the manifold is deformed off the sphere (as is the
            # tangency constraint, _sheet_normal); the cell's facet normal now
            # follows a deform, but these node normals do not. See issue #879.
            rhat = coords / np.linalg.norm(coords, axis=1)[:, None]
            P = np.eye(self.mesh.cdim)[None] - rhat[:, :, None] * rhat[:, None, :]
            projected = P @ np.asarray(level.array) @ P
            # symmetric to round-off; a symmetric tensor variable stores one
            # value per off-diagonal pair and refuses two that differ
            level.array[...] = 0.5 * (projected + projected.transpose(0, 2, 1))

    def _record_history_projection(self):
        """Note the projection in the transcript, after the history shift it
        follows. It rewrites every stored level, so without the record the
        shift's adjoint verdict describes an operator the run did not apply,
        and a walk through the history would leave the projection out (#879).
        The walk does not differentiate it, which the record says. A no-op
        outside ``model.step``; a failure to record never stops the solve."""
        try:
            model = uw.get_default_model()
            part = f"{type(self).__name__}#{self.instance_number}"
            model._record_step_event(
                "history_projection", f"{type(self).__name__}({self.u.name})",
                part=part,
                levels=len(self.Unknowns.DFDt.psi_star),
                adjoint={"supported": False,
                         "reason": "the tangent-plane projection of the stress "
                                   "history (P sigma* P) is applied after the "
                                   "shift and is not differentiated by the "
                                   "transcript walk"})
        except Exception:
            # Charter S4: sanctioned. The transcript records the run and never
            # takes part in it; an unrecorded projection is a gap in the record.
            pass

    @property
    def constitutive_model(self):
        """Constitutive model of the sheet (see
        :attr:`SNES_Stokes.constitutive_model`). A Jaumann stress history with a
        first-order step is carried by the Cayley rotation unless the model was
        given an ``objective_order``: exactly orthogonal, so a rigid rotation of
        the sheet carries its stress rigidly at any step."""
        return SNES_Vector.constitutive_model.fget(self)

    @constitutive_model.setter
    def constitutive_model(self, model_or_class):
        # refused before it is installed: its strain rate is the full symmetric
        # gradient, not the sheet's projected one, so a rigid rotation of the
        # sphere would strain it
        if self.mesh.dim < self.mesh.cdim and _is_transversely_isotropic(model_or_class):
            raise NotImplementedError(
                "a transversely isotropic model on a manifold sheet: its strain "
                "rate is not projected onto the surface; use it on a flat sheet")
        SNES_Vector.constitutive_model.fset(self, model_or_class)
        cm = self._constitutive_model
        if (getattr(cm, "_objective_rate", "none") == "jaumann"
                and not cm._objective_order_given and cm.order == 1):
            cm._objective_order = "cayley"

    # The stress history is carried on the grid (the streamline-upwind
    # transport the Eulerian solvers use): on a surface mesh the semi-Lagrangian
    # trace-back leaves the faceted surface. On a mesh with a split-node fault
    # the mixin's default, the discontinuous store, applies instead (#1314).
    _default_stress_transport = "eulerian"

    @property
    def stress_transport(self) -> str:
        """How a viscoelastic stress history is carried (see
        :attr:`SNES_Stokes.stress_transport`). The default is the grid
        (``"eulerian"``, the streamline-upwind transport). On a manifold the
        grid flavours are the ones available, ``"eulerian"`` and ``"none"`` (the
        history stays at its node, for a tidal or seismic cycle that moves far
        less than a cell a step): the others leave the faceted surface, the
        trace-backs (``"semi_lagrangian"``, ``"integration_point"``) along a
        characteristic and ``"forward"`` and ``"lagrangian"`` with their
        points. On a flat mesh they may be chosen. On a mesh with a split-node
        fault, flat or curved, the default is ``"none"`` in the discontinuous
        store (the history at the stress's own degree, never transported),
        and ``"eulerian"`` and the tracing flavours are refused when the history
        is made: a continuous store makes the fault creep (#1314), and a trace
        next to the slit reads the other side of it (#871)."""
        return super().stress_transport

    @stress_transport.setter
    def stress_transport(self, value):
        if self.mesh.dim < self.mesh.cdim and str(value) not in ("eulerian", "none"):
            raise ValueError(
                f"stress_transport={value!r} is not available on a manifold "
                "mesh: the thin sheet carries its history on the grid "
                "('eulerian', or 'none' to leave it at its node); the other "
                "flavours move their points off the faceted surface.")
        _StressHistoryMixin.stress_transport.fset(self, value)

    # ------------------------------------------------------------------
    # geometry
    # ------------------------------------------------------------------

    @property
    def tangent_projector(self):
        r""":math:`\mathbf{P} = \mathbf{I} - \mathbf{n}\mathbf{n}^T` with the
        cell's facet normal; the identity on a flat mesh. The tangency
        constraint at the nodes uses the analytic normal of the surface."""
        return self._P

    # ------------------------------------------------------------------
    # parameters
    # ------------------------------------------------------------------

    @property
    def thickness(self):
        r"""Sheet thickness :math:`L` (a constant or an expression)."""
        return self._thickness

    @thickness.setter
    def thickness(self, value):
        self._needs_function_rewire = True
        self._thickness.sym = value

    @property
    def basal_drag(self):
        r"""Basal drag coefficient :math:`c` in :math:`c\,\mathbf{u}`; for a
        viscous substrate of viscosity :math:`\eta_a` and thickness
        :math:`h_a`, :math:`c = \eta_a / h_a`."""
        return self._basal_drag

    @basal_drag.setter
    def basal_drag(self, value):
        self._needs_function_rewire = True
        self._basal_drag.sym = value

    @property
    def normal_velocity(self):
        r"""Prescribed velocity of the sheet along its own normal, :math:`w`
        (a number or an expression of position; time enters through a
        constant the caller updates). On a manifold it is the datum of the
        tangency constraint, :math:`\mathbf{u}\cdot\hat{\mathbf{n}} = w` at
        every node, so the embedded velocity carries the normal motion and the
        in-plane strain rate picks up its curvature term
        :math:`w\,\nabla_s\hat{\mathbf{n}}` (:math:`(w/R)\,\mathbf{P}` on a
        sphere): the breathing of a tidally flexed shell, say. ``None`` keeps
        the sheet in its tangent plane. Re-evaluated at every solve."""
        from underworld3.utilities.rotated_bc import SHEET_TANGENCY
        return self._rotated_freeslip_datum.get(SHEET_TANGENCY)

    @normal_velocity.setter
    def normal_velocity(self, w):
        from underworld3.utilities.rotated_bc import SHEET_TANGENCY
        if self.mesh.dim == self.mesh.cdim:
            raise NotImplementedError(
                "a flat sheet has no normal direction to move along; the normal "
                "velocity is a manifold sheet's datum (ThinSheet on a SphericalManifold).")
        if w is None:
            self._rotated_freeslip_datum.pop(SHEET_TANGENCY, None)
        else:
            self._rotated_freeslip_datum[SHEET_TANGENCY] = (
                w if isinstance(w, (int, float)) else sympy.sympify(w))

    def add_basal_drag(self, conds, boundary=None, reference_velocity=None):
        r"""Couple the sheet to its base by a drag
        :math:`-c\,(\mathbf{u} - \mathbf{u}_\mathrm{ref})` per unit area.

        ``reference_velocity`` is the velocity of what lies beneath (a viscous
        substrate's flow, a mantle convection model's surface velocity, plate
        motions); ``None`` drags against a fixed base. For a viscous substrate
        of viscosity :math:`\eta_a` and thickness :math:`h_a`,
        :math:`c = \eta_a / h_a`; ``conds`` is :math:`c`. Calls accumulate.

        ``boundary`` names the base of a thick sheet (``Stokes`` on a thin 3-D
        mesh applies the same drag there as a natural condition). The thin sheet
        is its own base, so it is accepted and not used — the same model line
        serves both."""
        self._needs_function_rewire = True
        u = self.Unknowns.u.sym
        if reference_velocity is None:
            reference = sympy.zeros(1, self.mesh.cdim)
        elif isinstance(reference_velocity, uw.discretisation.MeshVariable):
            reference = sympy.Matrix(reference_velocity.sym).reshape(1, self.mesh.cdim)
        else:
            reference = _nondimensional_row(reference_velocity, self.mesh.cdim)
        self._basal_terms.append(conds * (u - reference))

    def add_basal_traction(self, conds, boundary=None):
        r"""Apply a traction :math:`\mathbf{t}` (``conds``, force per unit area,
        exerted on the sheet) at its base — the shear stress of a convection model
        resolved at the base of the lithosphere, say. Calls accumulate.
        ``boundary`` as in :meth:`add_basal_drag`."""
        self._needs_function_rewire = True
        if isinstance(conds, uw.discretisation.MeshVariable):
            row = sympy.Matrix(conds.sym).reshape(1, self.mesh.cdim)
        else:
            row = _nondimensional_row(conds, self.mesh.cdim)
        self._basal_terms.append(-row)

    @property
    def basal_coupling(self):
        r"""The rows :meth:`add_basal_drag` and :meth:`add_basal_traction` added,
        summed: a ``(1, cdim)`` row entering ``F0`` (zero when none was added).
        On ``Stokes`` the same calls are natural conditions on the base."""
        total = sympy.zeros(1, self.mesh.cdim)
        for term in self._basal_terms:
            total = total + term
        return total

    def _basal_residual(self):
        # c_b and L enter as the expressions, not their values: describe() and
        # the transcript then show the names, and a units model sends them
        # through the unwrap path (#875)
        return self.basal_drag * self.Unknowns.u.sym + self.basal_coupling

    @property
    def p(self):
        r"""Plane-stress pressure :math:`p = -\operatorname{tr}\boldsymbol\tau`
        (the out-of-plane deviatoric stress), refreshed after each solve. A
        diagnostic: the sheet has no pressure unknown."""
        if self._p_field is None:
            self._p_field = uw.discretisation.MeshVariable(
                f"p_sheet_{self.instance_number}", self.mesh, 1,
                degree=self._p_degree, continuous=self._p_continuous)
            # asked for after a solve: filled from that solve, not left at zero
            # until the next one
            if self.is_setup:
                self._refresh_pressure()
        return self._p_field

    def _refresh_pressure(self, verbose=False):
        if self._p_field is None:
            return
        if self._p_projection is None:
            self._p_projection = uw.systems.Projection(self.mesh, self._p_field)
            self._p_projection.smoothing = 0.0
        # After a viscoelastic solve the newest history level is the Maxwell
        # stress just committed (the flux reads the history and so, by now, the
        # shifted one); the solvent's Newtonian part, which the history does not
        # carry, is the flux less the history flux (the history terms cancel).
        if self.Unknowns.DFDt is not None:
            cm = self.constitutive_model
            stress = sympy.Matrix(self.tau.sym)
            history_flux = getattr(cm, "history_flux", None)
            if history_flux is not None:
                stress = stress + sympy.Matrix(cm.flux) - sympy.Matrix(history_flux)
        else:
            stress = self.stress_deviator
        self._p_projection.uw_function = -sympy.Matrix(stress).trace()
        self._p_projection.solve(verbose=verbose)

    @property
    def bodyforce(self):
        r"""Body force per unit VOLUME :math:`\mathbf{f}`, as for ``Stokes``;
        the sheet integrates it through its thickness, :math:`L\mathbf{f}`.
        Forcing that acts on the base of the sheet (per unit area) belongs in
        :meth:`add_basal_traction` or :meth:`add_basal_drag`."""
        return self._bodyforce

    @bodyforce.setter
    def bodyforce(self, value):
        self._needs_function_rewire = True
        if isinstance(value, uw.function.expressions.UWexpression):
            self._bodyforce.sym = value.sym
        else:
            self._bodyforce.sym = _nondimensional_row(value, self.mesh.cdim)

    # ------------------------------------------------------------------
    # kinematics and stress
    # ------------------------------------------------------------------

    @property
    def strainrate(self):
        r"""In-plane strain rate :math:`\dot{\boldsymbol\varepsilon}_s =
        \mathbf{P}\,\mathrm{sym}(\nabla_s \mathbf{u})\,\mathbf{P}`."""
        return sympy.Matrix(self.Unknowns.E)

    @property
    def stress_deviator(self):
        r"""In-plane deviatoric stress :math:`\boldsymbol{\tau}` from the
        constitutive model."""
        return sympy.Matrix(self.constitutive_model.flux)

    @property
    def stress(self):
        r"""In-plane sheet stress :math:`\boldsymbol{\sigma} = \boldsymbol{\tau}
        + \operatorname{tr}(\boldsymbol{\tau})\,\mathbf{P}` (plane-stress
        closure, :math:`p = -\operatorname{tr}\boldsymbol{\tau}`)."""
        tau = self.stress_deviator
        return tau + tau.trace() * self._P

    def _flux_closure(self, tau):
        r"""The momentum flux built on a deviatoric stress,
        :math:`L(\boldsymbol\tau + \operatorname{tr}(\boldsymbol\tau)\mathbf{P})`.
        ``F1`` is this applied to the constitutive model's flux; the Newton
        tangent applies it to the model's tangent flux (``flux_jacobian``), so
        the plane-stress closure stays in the tangent."""
        tau = sympy.Matrix(tau)
        return self.thickness * (tau + tau.trace() * self._P)

    # ------------------------------------------------------------------
    # PETSc residual templates
    # ------------------------------------------------------------------

    F0 = Template(
        r"\mathbf{f}_0\left( \mathbf{u} \right)",
        lambda self: -self.thickness * self.bodyforce.sym + self._basal_residual(),
        r"""Pointwise term: the basal coupling (drag
        :math:`c\,(\mathbf{u} - \mathbf{u}_\mathrm{ref})`, less any basal
        traction) less the depth-integrated body force :math:`L\mathbf{f}`.""",
    )

    F1 = Template(
        r"\mathbf{F}_1\left( \mathbf{u} \right)",
        lambda self: self._flux_closure(self.stress_deviator),
        r"""Flux term: the depth-integrated in-plane stress :math:`L\,
        \boldsymbol{\sigma}`.""",
    )
