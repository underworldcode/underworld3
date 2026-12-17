r"""Solid-mechanics constitutive laws, exported as ``uw.constitutive_models.solid``.

These are the laws of the displacement-form elasticity solvers
(:class:`underworld3.systems.Elasticity`). They are written in **strain**, the
way a solid mechanician writes them, and they are a family of their own: an
elasticity solver takes only these laws, and a flow solver (Stokes and its
relatives, whose laws are written in strain *rate*) refuses them.

Every law gives the solver two things:

- the **deviatoric stress** :math:`\boldsymbol\tau`, as its ``flux``;
- the **volumetric strain**, which the solver turns into a pressure,
  :math:`p = -K\,(\operatorname{tr}\boldsymbol\varepsilon - \operatorname{tr}
  \boldsymbol\varepsilon^{\rm in})`.

The deviator is always the three-dimensional one,

.. math::

    \mathbf e = \boldsymbol\varepsilon - \tfrac13\operatorname{tr}\boldsymbol\varepsilon\,\mathbf I .

In plane strain :math:`\varepsilon_{zz} = 0`, so the in-plane block of the 3-D
deviator is this same expression with the in-plane trace. With the 3-D bulk modulus
:math:`K = \lambda + \tfrac23\mu` the in-plane stress is then exact, and the
out-of-plane components of every deviator are minus the trace of its in-plane
block (:math:`e_{zz} = -\operatorname{tr}\mathbf e`).
"""

import sympy

import underworld3 as uw
from underworld3.constitutive_models import Constitutive_Model, _ParameterBase


class _SolidParameters(_ParameterBase):
    r"""Parameters of a solid law. A value that carries units must have the
    dimension its parameter declares: a modulus given in Pa s (a viscosity, the
    flow laws' parameter) is refused when it is set, not found later as a wrong
    answer. A plain number, or an expression without units, passes, as for every
    law, and is read in model units: in a model with reference quantities
    ``30.0e9`` is 3e10 reference moduli, not 30 GPa. A *quantity* without units
    is refused in such a model as ambiguous (the 2026-11-13 units ruling)."""

    def __setattr__(self, name, value):
        if not name.startswith("_"):
            _refuse_another_dimension(type(self), name, value)
        super().__setattr__(name, value)


def _refuse_another_dimension(parameters_class, name, value):
    """Raise if ``value`` carries units whose dimension differs from the one the
    parameter ``name`` declares."""
    from underworld3.utilities._api_tools import ExpressionDescriptor
    from underworld3.function.quantities import from_raw_pint

    declared = None
    for cls in parameters_class.__mro__:
        attr = cls.__dict__.get(name)
        if isinstance(attr, ExpressionDescriptor):
            declared = attr.units
            break
    if declared is None:
        return
    value = from_raw_pint(value)
    units = uw.get_units(value)
    given = None if units is None else uw.units(str(units)).dimensionality
    if given is not None and given == uw.units(declared).dimensionality:
        return
    if given is None or given == uw.units("").dimensionality:
        unitless_quantity = isinstance(value, uw.function.quantities.UWQuantity)
        if not (unitless_quantity and uw.get_default_model().has_units()):
            return
        raise ValueError(
            f"Parameters.{name} has the dimension of {declared}; a quantity without "
            "units, in a model with reference quantities, has none. Give it units, "
            f'e.g. uw.quantity(value, "{declared}").')
    raise ValueError(
        f"Parameters.{name} has the dimension of {declared}; a value in {units} "
        "has another dimension.")


def _deviator(M):
    r"""The 3-D deviator of a strain-like tensor, :math:`M - \tfrac13\operatorname{tr}M\,\mathbf I`
    (its in-plane block in 2-D, where the out-of-plane component is zero)."""
    M = sympy.Matrix(M)
    return M - M.trace() / 3 * sympy.eye(M.shape[0])


class SolidLaw(Constitutive_Model):
    r"""Base of the solid-mechanics laws.

    A solid law reads the solver's kinematics as a **strain**,
    :math:`\boldsymbol\varepsilon(\mathbf u)`, with :math:`\mathbf u` the displacement. It
    attaches only to a solver whose unknown is a displacement; a flow solver's
    unknown is a velocity, and the strain read from it would be a strain rate.

    ``K``, the stiffness every underworld3 law exposes to its solver for scaling
    (the viscosity, for a flow law), is the shear modulus. The bulk modulus is a
    parameter of the law, ``Parameters.bulk_modulus``.
    """

    @property
    def Unknowns(self):
        r"""The solver's unknowns; for a solid law, the displacement and its strain."""
        return self._Unknowns

    @Unknowns.setter
    def Unknowns(self, unknowns):
        self._refuse_unknowns(unknowns)
        self._Unknowns = unknowns
        self._solver_is_setup = False

    def _refuse_unknowns(self, unknowns):
        """Raise unless the solver's unknown is a displacement. Interim: this
        family's own check, until solvers declare what they supply and laws what
        they read (``docs/developer/design/KINEMATIC_DECLARATIONS_2026-12.md``);
        the solid laws will then declare that they read ``strain``."""
        if getattr(unknowns, "kinematics", None) != "displacement":
            raise TypeError(
                f"{type(self).__name__} is a solid-mechanics law, written in strain: it "
                "needs a solver whose unknown is a displacement, uw.systems.Elasticity. "
                "A flow solver's unknown is a velocity; use a flow law "
                "(uw.constitutive_models.ViscousFlowModel and its relatives) there.")

    @property
    def strain(self):
        r"""The strain, :math:`\boldsymbol\varepsilon = \tfrac12(\nabla\mathbf u + \nabla\mathbf u^T)`."""
        return sympy.Matrix(self.Unknowns.E)

    @property
    def volumetric_strain(self):
        r"""The elastic volumetric strain, :math:`\operatorname{tr}\boldsymbol\varepsilon
        - \operatorname{tr}\boldsymbol\varepsilon^{\rm in}`; the solver's pressure is
        :math:`-K` times it."""
        return self.strain.trace()


class LinearElastic(SolidLaw):
    r"""Isotropic linear elasticity.

    .. math::

        \boldsymbol\sigma = K\operatorname{tr}\boldsymbol\varepsilon\,\mathbf I
            + 2\mu\left(\boldsymbol\varepsilon
            - \tfrac13\operatorname{tr}\boldsymbol\varepsilon\,\mathbf I\right)
          = \lambda\operatorname{tr}\boldsymbol\varepsilon\,\mathbf I
            + 2\mu\,\boldsymbol\varepsilon ,
        \qquad \lambda = K - \tfrac23\mu .

    The law returns the deviatoric part, :math:`\boldsymbol\tau =
    2\mu\operatorname{dev}\boldsymbol\varepsilon`, as its ``flux``; the solver adds the
    volumetric part. It stores no state, so a solve takes no time step.

    Parameters
    ----------
    unknowns
        The elasticity solver's unknowns.
    material_name : str, optional
        A name that distinguishes this material's symbols.

    Notes
    -----
    Set ``Parameters.shear_modulus`` (:math:`\mu`) and ``Parameters.bulk_modulus``
    (:math:`K`), both in pascal. The other moduli are read-only views:
    :attr:`lame_lambda`, :attr:`poisson_ratio`, :attr:`youngs_modulus`. In plane strain
    :math:`K` is the 3-D bulk modulus, as for any other law of this family.

    Examples
    --------
    >>> solver = uw.systems.Elasticity(mesh)
    >>> solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
    >>> solver.constitutive_model.Parameters.shear_modulus = 30.0e9
    >>> solver.constitutive_model.Parameters.bulk_modulus = 50.0e9
    """

    class _Parameters(_SolidParameters):
        r"""The moduli of an isotropic linear elastic solid."""

        import underworld3.utilities._api_tools as api_tools

        shear_modulus = api_tools.Parameter(
            r"\mu", lambda inner_self: 1, "Shear modulus", units="Pa")
        bulk_modulus = api_tools.Parameter(
            r"K", lambda inner_self: 1, "Bulk modulus", units="Pa")

        def __init__(inner_self, _owning_model):
            inner_self._owning_model = _owning_model

    @property
    def K(self):
        r"""The solver-facing stiffness scale: the shear modulus."""
        return self.Parameters.shear_modulus

    @property
    def flux(self):
        r"""The deviatoric stress, :math:`\boldsymbol\tau = 2\mu\operatorname{dev}\boldsymbol\varepsilon`."""
        return 2 * self.Parameters.shear_modulus * _deviator(self.strain)

    def _build_c_tensor(self):
        r"""The deviatoric stiffness, :math:`c_{ijkl} = 2\mu\left(\tfrac12(\delta_{ik}\delta_{jl}
        + \delta_{il}\delta_{jk}) - \tfrac13\delta_{ij}\delta_{kl}\right)`, so that
        :math:`\tau_{ij} = c_{ijkl}\varepsilon_{kl}`."""
        d = self.dim
        c = sympy.MutableDenseNDimArray.zeros(d, d, d, d)
        mu = self.Parameters.shear_modulus
        for i in range(d):
            for j in range(d):
                for k in range(d):
                    for l in range(d):
                        sym = sympy.Rational(1, 2) * (int(i == k and j == l) + int(i == l and j == k))
                        vol = sympy.Rational(1, 3) * int(i == j and k == l)
                        c[i, j, k, l] = 2 * mu * (sym - vol)
        self._c = c
        self._is_setup = True

    def _moduli(self):
        return self.Parameters.shear_modulus.sym, self.Parameters.bulk_modulus.sym

    @property
    def lame_lambda(self):
        r"""Lamé's first parameter, :math:`\lambda = K - \tfrac23\mu` (read-only)."""
        mu, K = self._moduli()
        return K - sympy.Rational(2, 3) * mu

    @property
    def poisson_ratio(self):
        r"""Poisson's ratio, :math:`\nu = (3K - 2\mu)/(2(3K + \mu))` (read-only)."""
        mu, K = self._moduli()
        return (3 * K - 2 * mu) / (2 * (3 * K + mu))

    @property
    def youngs_modulus(self):
        r"""Young's modulus, :math:`E = 9K\mu/(3K + \mu)` (read-only)."""
        mu, K = self._moduli()
        return 9 * K * mu / (3 * K + mu)
