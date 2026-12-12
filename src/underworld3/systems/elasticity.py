r"""Displacement-form solid mechanics: ``uw.systems.Elasticity``.

The unknown is the total displacement :math:`\mathbf u`, and every solve is the
total equilibrium

.. math::

    \nabla\cdot\boldsymbol\sigma + \mathbf f = \mathbf 0, \qquad
    \boldsymbol\sigma = \boldsymbol\sigma_0
        + K\left(\operatorname{tr}\boldsymbol\varepsilon
        - \operatorname{tr}\boldsymbol\varepsilon^{\rm in}\right)\mathbf I
        + \boldsymbol\tau ,

with :math:`\boldsymbol\tau` the deviatoric stress the constitutive law returns,
:math:`K` its bulk modulus, :math:`\boldsymbol\varepsilon^{\rm in}` its inelastic
strain and :math:`\boldsymbol\sigma_0` an initial stress. This is the
**displacement form**: the pressure :math:`p = -K(\operatorname{tr}\boldsymbol\varepsilon
- \operatorname{tr}\boldsymbol\varepsilon^{\rm in})` is eliminated, and the problem is
a vector Poisson problem. It suits elasticity at the Poisson ratios of rock. A
material that relaxes or yields becomes nearly incompressible, where this form
locks on low-order elements; the mixed displacement-pressure form is the one for
that.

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

from typing import Optional

import numpy as np
import sympy

import underworld3 as uw
import underworld3.timing as timing
from underworld3.systems import SNES_Vector
from underworld3.utilities._api_tools import Template

from .solvers import (_ConstitutiveModelStateMixin, _constant_dimensionality,
                      _nondimensional_row, _refuse_a_body_force_of_another_dimension,
                      _refuse_a_plain_body_force, expression)


class SNES_Elasticity(_ConstitutiveModelStateMixin, SNES_Vector):
    r"""Static solid mechanics in displacement form.

    Solves :math:`\nabla\cdot\boldsymbol\sigma + \mathbf f = \mathbf 0` for the
    total displacement :math:`\mathbf u`, with

    .. math::

        \boldsymbol\sigma = \boldsymbol\sigma_0 - p\,\mathbf I + \boldsymbol\tau,
        \qquad p = -K\left(\operatorname{tr}\boldsymbol\varepsilon
            - \operatorname{tr}\boldsymbol\varepsilon^{\rm in}\right),

    where the constitutive law (``uw.constitutive_models.solid``) supplies the
    deviatoric stress :math:`\boldsymbol\tau`, the bulk modulus :math:`K` and any
    inelastic strain. A purely elastic problem is linear: one Newton step, its
    linear solve iterative (GMRES with algebraic multigrid by default) to the
    solver's tolerance, 1e-6 unless set.

    Parameters
    ----------
    mesh : Mesh
        A volume mesh, 2-D (plane strain) or 3-D.
    displacementField : MeshVariable, optional
        The displacement, ``dim`` components. Created if not supplied. In a model
        with reference quantities, give it units (``units="m"``) to read it in
        physical units.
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

    _solver_terms = (
        ("bodyforce", "body force per unit volume f; F0 carries -f"),
        ("initial_stress", "initial stress sigma_0, added to the stress"),
    )

    @timing.routine_timer_decorator
    def __init__(
        self,
        mesh: uw.discretisation.Mesh,
        displacementField: Optional[uw.discretisation.MeshVariable] = None,
        degree: int = 2,
        verbose: bool = False,
    ):
        if mesh.dim != mesh.cdim:
            raise NotImplementedError(
                "Elasticity solves on a volume mesh (2-D plane strain or 3-D); "
                f"this mesh is a {mesh.dim}-D manifold in {mesh.cdim}-D.")
        super().__init__(mesh, displacementField, degree, verbose)
        dim = mesh.dim
        self._bodyforce = expression(
            Rf"\mathbf{{f}}_0\left( {self.Unknowns.u.symbol} \right)",
            sympy.Matrix([[0] * dim]),
            "Elasticity body force per unit volume: f_0",
        )
        self._initial_stress = expression(
            R"{\boldsymbol{\sigma}_0}",
            sympy.zeros(dim, dim),
            "Initial stress",
        )
        self._constitutive_model = None
        self._needs_function_rewire = True
        # Elastic problems are linear and cheap to solve tightly; at the shared
        # default (1e-4, which the vector solver leaves to the SNES's own rtol of
        # 1e-3) the solver error on Lame's cylinder was 7.5e-4, more than the P2
        # discretisation error. Maintainer's ruling, 2026-12-11.
        self.tolerance = 1.0e-6

    # ------------------------------------------------------------------
    # the constitutive law
    # ------------------------------------------------------------------

    @property
    def constitutive_model(self):
        r"""The solid-mechanics law (``uw.constitutive_models.solid``): a class,
        which the solver instantiates on its unknowns, or an instance."""
        return self._constitutive_model

    @constitutive_model.setter
    def constitutive_model(self, model_or_class):
        solid = uw.constitutive_models.solid.SolidLaw
        law_class = model_or_class if isinstance(model_or_class, type) else type(model_or_class)
        if not issubclass(law_class, solid) or law_class is solid:
            if law_class is solid:
                reason = "SolidLaw is the family's base; choose a law, e.g. LinearElastic"
            elif issubclass(law_class, uw.constitutive_models.Constitutive_Model):
                reason = (f"{law_class.__name__} is not one; it is written for the flow and "
                          "transport solvers, whose unknown is not a displacement")
            else:
                reason = f"{model_or_class!r} is not a constitutive law"
            raise TypeError(
                "Elasticity takes the solid-mechanics laws, uw.constitutive_models.solid "
                f"(written in strain): {reason}.")
        SNES_Vector.constitutive_model.fset(self, model_or_class)
        self._needs_function_rewire = True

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
            _refuse_a_plain_body_force(item, self.Unknowns.u, owner="Elasticity.bodyforce",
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
                _refuse_a_plain_body_force(item, self.Unknowns.u, owner="Elasticity.initial_stress",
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
        return sympy.Matrix(self.constitutive_model.flux)

    @property
    def pressure(self):
        r"""The pressure, :math:`p = -K(\operatorname{tr}\boldsymbol\varepsilon -
        \operatorname{tr}\boldsymbol\varepsilon^{\rm in})`, positive in compression
        (the initial stress not included)."""
        law = self.constitutive_model
        return -law.Parameters.bulk_modulus * law.volumetric_strain

    @property
    def stress(self):
        r"""The total stress, :math:`\boldsymbol\sigma = \boldsymbol\sigma_0 - p\,\mathbf I
        + \boldsymbol\tau`."""
        return self._flux_closure(self.stress_deviator)

    def _flux_closure(self, tau):
        r"""The momentum flux built on a deviatoric stress: the initial stress
        less the pressure. ``F1`` is this applied to the law's flux; the Newton
        tangent applies it to the law's tangent flux, so the volumetric term
        stays in the tangent."""
        dim = self.mesh.cdim
        return (sympy.Matrix(self.initial_stress.sym)
                - self.pressure * sympy.eye(dim) + sympy.Matrix(tau))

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

    def _residual_round_off(self, size):
        r"""The norm below which this problem's residual cannot be told from zero,
        for a residual of ``size`` rows; zero without an initial stress.

        An initial stress in equilibrium with its loads (a lithostatic state, a
        prestress balanced on its faces or by its constraints) makes
        :math:`F(0)` vanish to round-off although each load is finite. Where the
        balance is with the constraints (a confining stress on rollers), the
        prestress acts only on the constrained rows, which the solve does not
        see, so no residual the solve assembles shows its size. The size is read
        from the local residual at rest instead, constrained rows included
        (``_assemble_volume_reaction`` with the displacement zero, restored after):
        its largest row times :attr:`_ROUNDOFF_OF_THE_LOADS` is the round-off of a
        row, and :math:`\sqrt{\rm size}` of those the round-off of the norm.
        Only an initial stress can balance the loads at rest, so without one
        nothing is assembled. COLLECTIVE."""
        if sympy.Matrix(self.initial_stress.sym).is_zero_matrix:
            return 0.0
        from mpi4py import MPI
        u = self.Unknowns.u
        held = np.array(u.data, copy=True)
        u.data[...] = 0.0
        try:
            rows = self._assemble_volume_reaction()
        finally:
            # the displacement the solve starts from, exactly as it was
            u.data[...] = held
        largest = uw.mpi.comm.allreduce(float(np.abs(rows).max(initial=0.0)), op=MPI.MAX)
        return self._ROUNDOFF_OF_THE_LOADS * largest * np.sqrt(float(size))

    def _reference_residual(self, gvec):
        r"""The norm a stationary solve measures its convergence against:
        :math:`\lVert F(0)\rVert`, floored where the loads cancel.

        Where an initial stress balances the loads, :math:`F(0)` is round-off and
        a solve measured against it cannot converge. The target the reference
        sets, ``rtol`` times it, is floored at the residual's round-off
        (:meth:`_residual_round_off`). Anything above round-off, such as a small
        perturbation of a balanced prestress (a rupture problem's load), keeps
        :math:`\lVert F(0)\rVert` as its reference and is solved to the solver's
        tolerance. The rotated free-slip route applies the same floor. COLLECTIVE,
        like the base method."""
        reference = super()._reference_residual(gvec)
        rtol = self.snes.getTolerances()[0]
        if self._resolved_reference_rule() == "increment" or rtol <= 0:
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
            "add_fault_bc is not available on Elasticity: its law is viscous, written "
            "for a velocity. Faults in displacement form come in a later stage.")

    @timing.routine_timer_decorator
    def solve(self, *args, **kwargs):
        r"""Solve, as the vector solver does, after refusing a problem whose
        rigid-body motions nothing fixes: with no displacement condition at all
        (no ``add_essential_bc``, no ``add_rotated_freeslip_bc``) the solve
        reported convergence with an arbitrary rigid displacement. Fix a point, a
        side, or the normal component on enough walls. A condition that fixes some
        rigid motions and not others (rollers on one wall only) is not detected."""
        if not self.essential_bcs and not getattr(self, "_rotated_freeslip_bcs", None):
            raise ValueError(
                "Elasticity has no displacement condition, so its rigid-body motions "
                "are undetermined: add an essential condition (fix a point or a side) "
                "or rotated free slip on enough walls to fix them.")
        return super().solve(*args, **kwargs)

    def add_nitsche_bc(self, *args, **kwargs):
        r"""Not available on Elasticity: refused.

        The vector solvers' Nitsche condition builds its consistency term from the
        constitutive law's flux, which for a solid law is the deviatoric stress
        only (the volumetric stress and the initial stress are the solver's), and
        scales its penalty by the shear modulus. On this solver it would impose
        the datum with an error that falls only as the penalty grows. Use
        ``add_rotated_freeslip_bc`` for free slip (the preferred condition on every
        solver) or ``add_essential_bc``."""
        raise NotImplementedError(
            "add_nitsche_bc is not available on Elasticity: its consistency term would "
            "miss the volumetric and initial stresses. Use add_rotated_freeslip_bc for "
            "free slip, or add_essential_bc.")

    # ------------------------------------------------------------------
    # PETSc residual templates
    # ------------------------------------------------------------------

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
                f"Elasticity.initial_stress: the quantity {value} has no units, in a model "
                "with reference quantities: give it the dimension of a stress, e.g. "
                'uw.quantity(value, "MPa").')
        return
    raise ValueError(
        f"The initial stress entry {value} has the dimension {dimensionality}; a "
        f"stress is a pressure, {expected} (Pa).")
