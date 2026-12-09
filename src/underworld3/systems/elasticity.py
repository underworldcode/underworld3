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

import sympy

import underworld3 as uw
import underworld3.timing as timing
from underworld3.systems import SNES_Vector
from underworld3.utilities._api_tools import Template

from .solvers import _ConstitutiveModelStateMixin, _nondimensional_row, expression


class SNES_Elasticity(_ConstitutiveModelStateMixin, SNES_Vector):
    r"""Static (and, with a stateful law, quasi-static) solid mechanics in
    displacement form.

    Solves :math:`\nabla\cdot\boldsymbol\sigma + \mathbf f = \mathbf 0` for the
    total displacement :math:`\mathbf u`, with

    .. math::

        \boldsymbol\sigma = \boldsymbol\sigma_0 - p\,\mathbf I + \boldsymbol\tau,
        \qquad p = -K\left(\operatorname{tr}\boldsymbol\varepsilon
            - \operatorname{tr}\boldsymbol\varepsilon^{\rm in}\right),

    where the constitutive law (``uw.constitutive_models.solid``) supplies the
    deviatoric stress :math:`\boldsymbol\tau`, the bulk modulus :math:`K` and any
    inelastic strain. A purely elastic problem is one direct solve.

    Parameters
    ----------
    mesh : Mesh
        A volume mesh, 2-D (plane strain) or 3-D.
    displacementField : MeshVariable, optional
        The displacement, ``dim`` components. Created if not supplied.
    degree : int, default 2
        Polynomial degree of the displacement.
    verbose : bool, default False

    Notes
    -----
    ``add_natural_bc(conds, boundary)`` takes minus the traction,
    :math:`-\boldsymbol\sigma\cdot\hat{\mathbf n}`; a pressure :math:`p` on a
    boundary is ``p * n`` with ``n`` the outward normal (``mesh.Gamma``).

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
        is_solid = (isinstance(model_or_class, solid)
                    or (isinstance(model_or_class, type) and issubclass(model_or_class, solid)))
        if not is_solid:
            name = getattr(model_or_class, "__name__", type(model_or_class).__name__)
            raise TypeError(
                f"Elasticity takes the solid-mechanics laws, uw.constitutive_models.solid "
                f"(written in strain); {name} is a flow law, written in strain rate, "
                "and would read the strain as a strain rate.")
        SNES_Vector.constitutive_model.fset(self, model_or_class)
        self._needs_function_rewire = True

    # ------------------------------------------------------------------
    # loads
    # ------------------------------------------------------------------

    @property
    def bodyforce(self):
        r"""Body force per unit volume :math:`\mathbf f` (for gravity,
        :math:`\rho\mathbf g`)."""
        return self._bodyforce

    @bodyforce.setter
    def bodyforce(self, value):
        self._needs_function_rewire = True
        if isinstance(value, uw.function.expressions.UWexpression):
            self._bodyforce.sym = value.sym
        else:
            self._bodyforce.sym = _nondimensional_row(value, self.mesh.cdim)

    @property
    def initial_stress(self):
        r"""Initial stress :math:`\boldsymbol\sigma_0`, a symmetric ``(dim, dim)``
        matrix of numbers or expressions (a constant or a field). It is part of
        the stress: a body whose initial stress is not balanced by its boundary
        tractions and body force deforms until it is."""
        return self._initial_stress

    @initial_stress.setter
    def initial_stress(self, value):
        dim = self.mesh.cdim
        if isinstance(value, uw.function.expressions.UWexpression):
            value = value.sym
        if isinstance(value, sympy.MatrixBase):
            value = [list(value.row(i)) for i in range(value.shape[0])]
        # row by row, so that dimensional entries are made non-dimensional
        sigma0 = sympy.Matrix.vstack(*[_nondimensional_row(row, dim) for row in value])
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
        return (sympy.Matrix(self.initial_stress.sym) - self.pressure * sympy.eye(dim)
                + sympy.Matrix(tau))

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
