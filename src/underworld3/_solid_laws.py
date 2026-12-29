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

import numbers

import numpy as np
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

    #: Parameters a law needs positive (a modulus, a viscosity): a number that is not is
    #: refused when set; an expression or a field is not checked.
    _positive = ()

    def __setattr__(self, name, value):
        if not name.startswith("_"):
            _refuse_another_dimension(type(self), name, value)
            if name in self._positive:
                _refuse_what_is_not_positive(name, value)
        super().__setattr__(name, value)


def _refuse_what_is_not_positive(name, value):
    from underworld3.function.expressions import unwrap_expression
    try:
        number = float(getattr(unwrap_expression(value, mode="nondimensional"),
                               "magnitude", unwrap_expression(value, mode="nondimensional")))
    except (TypeError, ValueError):
        return                       # an expression or a field: not a number to check
    if not number > 0:
        raise ValueError(f"Parameters.{name} must be positive; {value!r} is not.")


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

    A law with memory declares its state, ``state_declaration``, as ``{name:
    (type, description)}`` with the type an integration-point variable type
    (``"SCALAR"``, ``"VECTOR"``, ``"TENSOR"``, ``"SYM_TENSOR"``). The solver
    allocates it at the integration points (``solver.law_state``), binds it to
    the law, and at the end of each step sets it to :meth:`state_update`,
    evaluated with each cell's own fields at the points.
    """

    #: The state the law stores at the integration points, ``{name: (type,
    #: description)}``: none for an elastic law.
    state_declaration = {}

    #: Whether the law's deviatoric stiffness falls over a step (it relaxes or
    #: yields), so that the displacement form locks near incompressibility.
    relaxes = False

    def _bind_state(self, state):
        """Called by the solver with the state it allocated from the declaration."""
        self._law_state = state
        self._solver_is_setup = False

    @property
    def law_state(self):
        r"""The law's state at the integration points, allocated and bound by the
        solver that holds the law."""
        state = getattr(self, "_law_state", None)
        if state is None and self.state_declaration:
            raise RuntimeError(
                f"{type(self).__name__} keeps state at the integration points, which the "
                "solver allocates: give the law to an elasticity solver first.")
        return state

    def state_update(self):
        r"""The state at the end of a step, ``{name: expression}``, in the
        displacement just solved for and the state at the start of the step.
        None for a law without state."""
        return {}

    def _begin_step(self, length, timestep, previous):
        """Called by the solver before a step's solve with the step's length (a
        number in model units), the step as given, and the length of the last
        step that completed (``None`` if none, or after a reset); returns the
        order of the step. A law without state does nothing."""
        return 1

    def _refuse_parameters_out_of_range(self):
        """The parameters' checks again, called by the solver before each solve:
        a value set through its expression (``Parameters.shear_viscosity.sym =
        -1``), or a named value changed after it was given, never met the
        setter's."""
        P = self.Parameters
        for name in type(P)._positive:
            _refuse_what_is_not_positive(name, getattr(P, name))

    def _end_step(self):
        """Called by the solver after every step, whatever happened, so the law
        is left between steps."""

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

        _positive = ("shear_modulus", "bulk_modulus")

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
        :math:`\tau_{ij} = c_{ijkl}\varepsilon_{kl}`, with :math:`\mu` the law's
        shear stiffness over a step, :attr:`K`."""
        d = self.dim
        c = sympy.MutableDenseNDimArray.zeros(d, d, d, d)
        mu = self.K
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


class MaxwellViscoelastic(LinearElastic):
    r"""Maxwell viscoelasticity: a spring and a dashpot in series in shear, an
    elastic bulk.

    .. math::

        \boldsymbol\tau = 2\mu\left(\mathbf e - \boldsymbol\varepsilon^v\right),
        \qquad \dot{\boldsymbol\varepsilon}^v = \frac{\boldsymbol\tau}{2\eta},
        \qquad p = -K\operatorname{tr}\boldsymbol\varepsilon ,

    with :math:`\mathbf e` the 3-D deviator of the strain and
    :math:`\boldsymbol\varepsilon^v` the viscous strain, the law's state, stored
    at the integration points. The Maxwell time is :math:`\tau_M = \eta/\mu`.

    **The step**, backward Euler (``order = 1``, the default), with
    :math:`x = \Delta t/\tau_M`:

    .. math::

        \boldsymbol\tau_{n+1} = \frac{2\mu\left(\mathbf e_{n+1}
            - \boldsymbol\varepsilon^v_n\right)}{1 + x}, \qquad
        \boldsymbol\varepsilon^v_{n+1} = \boldsymbol\varepsilon^v_n
            + \frac{x}{1+x}\left(\mathbf e_{n+1} - \boldsymbol\varepsilon^v_n\right).

    With ``order = 2`` the step is BDF2 on the viscous strain, with variable
    steps: for the step ratio :math:`\omega = \Delta t_n/\Delta t_{n-1}`,
    :math:`\boldsymbol\varepsilon^v_n` is replaced by the history
    :math:`\boldsymbol\varepsilon^{v*} = \alpha_1\boldsymbol\varepsilon^v_n
    - \alpha_2\boldsymbol\varepsilon^v_{n-1}` and :math:`x` by :math:`\beta x`,

    .. math::

        \alpha_1 = \frac{(1+\omega)^2}{1+2\omega}, \quad
        \alpha_2 = \frac{\omega^2}{1+2\omega}, \quad
        \beta = \frac{1+\omega}{1+2\omega}, \qquad
        \boldsymbol\varepsilon^v_{n+1} = \frac{\boldsymbol\varepsilon^{v*}
            + \beta x\,\mathbf e_{n+1}}{1 + \beta x}.

    The first step (no previous level) is a backward-Euler step, which keeps the
    scheme second order; so is a step :math:`1 + \sqrt2` or more times the one
    before it, the bound past which variable-step BDF2 is not zero-stable, and the
    step after the solver's ``reset_step_history()``. Both orders are stable at
    any step. Backward Euler is first order in time: after one Maxwell time a
    fixed strain's stress is 4.8% off at :math:`\Delta t = 0.1\tau_M`. BDF2 is
    second order for a load that is smooth in time; where the load jumps or its
    rate changes, its history carries the old rate (first order after a jump; in
    the stiff limit a one-step overshoot of the stress), so a reset at the change
    is what keeps it second order. The solver holds the previous step's length,
    with its step state, not the law.

    Either way the stress is linear in the displacement over a step (one Newton
    step when the linear solve is exact), and its tangent is the elastic one
    with the shear modulus :math:`\mu/(1 + \beta x)`, :attr:`K`. As
    :math:`x \to \infty` the deviatoric stress vanishes and the material is a
    fluid of bulk modulus :math:`K`, nearly incompressible when
    :math:`K \gg \mu/(1+x)`: use ``uw.systems.Elasticity_Mixed`` there.

    Between steps (and in a solve with no time step) the step length is zero and
    the stress is the elastic stress of the current state,
    :math:`2\mu(\mathbf e - \boldsymbol\varepsilon^v)`. In plane strain the
    viscous strain is the in-plane block of a 3-D deviator; its out-of-plane
    component is minus its in-plane trace.

    Notes
    -----
    Set ``Parameters.shear_modulus`` and ``Parameters.bulk_modulus`` (Pa) and
    ``Parameters.shear_viscosity`` (Pa s), and ``order`` (1 or 2). The step
    length ``Parameters.time_step`` and the BDF weights (``rate_weight``,
    ``history_weight``, ``history_weight_previous``) are set by the solver,
    ``solver.solve(timestep=dt)``, and are those of backward Euler with a zero
    step between steps.
    """

    state_declaration = {
        "viscous_strain": ("SYM_TENSOR",
                           "viscous strain: the 3-D deviatoric strain the dashpot has "
                           "taken (its in-plane block in plane strain)", "dimensionless"),
        "viscous_strain_previous": ("SYM_TENSOR",
                                    "the viscous strain one step earlier, BDF2's "
                                    "second level", "dimensionless"),
    }
    relaxes = True

    #: Variable-step BDF2 is zero-stable for step ratios below 1 + sqrt(2).
    BDF2_STEP_RATIO_LIMIT = 1.0 + 2.0 ** 0.5

    class _Parameters(LinearElastic._Parameters):
        r"""The moduli and the viscosity of a Maxwell solid, and the step length."""

        import underworld3.utilities._api_tools as api_tools

        _positive = LinearElastic._Parameters._positive + ("shear_viscosity",)

        shear_viscosity = api_tools.Parameter(
            r"\eta", lambda inner_self: 1, "Shear viscosity", units="Pa*s")
        time_step = api_tools.Parameter(
            r"\Delta t", lambda inner_self: 0,
            "Step length, set by the solver; zero between steps", units="s")
        rate_weight = api_tools.Parameter(
            r"\beta_{\rm BDF}", lambda inner_self: 1,
            "BDF weight of the step's rate, set by the solver (1 for backward Euler)")
        history_weight = api_tools.Parameter(
            r"\alpha_{1,\rm BDF}", lambda inner_self: 1,
            "BDF weight of the viscous strain at the start of the step, set by the solver")
        history_weight_previous = api_tools.Parameter(
            r"\alpha_{2,\rm BDF}", lambda inner_self: 0,
            "BDF weight of the viscous strain a step earlier, set by the solver")

    @property
    def order(self):
        r"""The order of the step in time: 1, backward Euler (the default), or
        2, BDF2."""
        return getattr(self, "_order", 1)

    @order.setter
    def order(self, value):
        if value not in (1, 2):
            raise ValueError(f"MaxwellViscoelastic.order is 1 (backward Euler) or 2 (BDF2), "
                             f"not {value!r}.")
        self._order = int(value)

    def _begin_step(self, length, timestep, previous):
        """Set the step length and the weights of the order this step can take:
        BDF2 when asked for, with a previous step to read (the solver's record of
        the last step that completed), and a step ratio below the stability
        bound; otherwise backward Euler."""
        ratio = length / previous if previous else None
        order = 2 if (self.order == 2 and ratio is not None
                      and ratio < self.BDF2_STEP_RATIO_LIMIT) else 1
        if order == 2:
            beta = (1 + ratio) / (1 + 2 * ratio)
            alpha1 = (1 + ratio) ** 2 / (1 + 2 * ratio)
            alpha2 = ratio ** 2 / (1 + 2 * ratio)
        else:
            beta, alpha1, alpha2 = 1.0, 1.0, 0.0
        self._set_step(timestep, beta, alpha1, alpha2)
        return order

    def _set_step(self, timestep, beta, alpha1, alpha2):
        """The step length and the BDF weights, set on the parameters' expressions:
        runtime constants that every solve packs afresh. Set as parameters, they have
        the solver derive its forms again at every step, to find the same kernels."""
        P = self.Parameters
        P.time_step.sym = timestep
        P.rate_weight.sym = beta
        P.history_weight.sym = alpha1
        P.history_weight_previous.sym = alpha2

    def _end_step(self):
        """Back to between steps: a zero step, backward-Euler weights. In a model
        with reference quantities the zero is a time, so the stress keeps its
        units where ``uw.function.evaluate`` reads it; a plain 0 made the step
        dimensionless and the stress Pa s."""
        zero = uw.quantity(0, "s") if uw.get_default_model().has_units() else 0
        self._set_step(zero, 1.0, 1.0, 0.0)

    def _history(self):
        r"""The viscous strain the step starts from,
        :math:`\alpha_1\boldsymbol\varepsilon^v_n - \alpha_2\boldsymbol\varepsilon^v_{n-1}`
        (:math:`\boldsymbol\varepsilon^v_n` for backward Euler and between steps)."""
        P = self.Parameters
        return (P.history_weight * sympy.Matrix(self.law_state["viscous_strain"].sym)
                - P.history_weight_previous
                * sympy.Matrix(self.law_state["viscous_strain_previous"].sym))

    def _relaxation(self):
        r""":math:`\beta x = \beta\,\Delta t\,\mu/\eta`."""
        P = self.Parameters
        return P.rate_weight * P.time_step * P.shear_modulus / P.shear_viscosity

    @property
    def K(self):
        r"""The shear stiffness over a step, :math:`\mu/(1 + \beta\Delta t/\tau_M)`:
        the shear modulus between steps."""
        return self.Parameters.shear_modulus / (1 + self._relaxation())

    @property
    def flux(self):
        r"""The deviatoric stress,
        :math:`2\mu(\mathbf e - \boldsymbol\varepsilon^{v*})/(1 + \beta x)`."""
        return 2 * self.K * (_deviator(self.strain) - self._history())

    def state_update(self):
        r"""The viscous strain at the end of the step,
        :math:`(\boldsymbol\varepsilon^{v*} + \beta x\,\mathbf e)/(1 + \beta x)`, and the
        previous level, the viscous strain at the start of the step."""
        x = self._relaxation()
        return {"viscous_strain": (self._history() + x * _deviator(self.strain)) / (1 + x),
                "viscous_strain_previous": sympy.Matrix(self.law_state["viscous_strain"].sym)}


#: Newton iterations of :class:`PowerLawRatio`'s kernel. From its starting bound
#: the root is at round-off in 4 (n = 3) to 5 (n = 3.5, 5) over 22 decades of g
#: (measured 2026-12-15); the rest cost nothing that matters.
_RATIO_ITERATIONS = 8


def _power_law_ratio_numpy(g, n):
    g = np.asarray(g, dtype=float)
    with np.errstate(invalid="ignore"):
        r = (1.0 + g) ** (-1.0 / n)
        for _ in range(_RATIO_ITERATIONS):
            rn1 = r ** (n - 1.0)
            r = r - (r + g * rn1 * r - 1.0) / (1.0 + n * g * rn1)
    return np.where(np.isinf(g), 0.0, r)     # the limit, where the loop meets inf * 0


class PowerLawRatio(sympy.Function):
    r"""The root :math:`r \in (0, 1]` of :math:`r + g\,r^n = 1`, for :math:`g \ge 0`:
    the pointwise implicit solve of a power-law radial return (decision 6 of the
    elastic-solver design note).

    In a compiled kernel it is a short Newton loop from the upper bound
    :math:`(1 + g)^{-1/n}` (the function is increasing and convex in :math:`r`, so
    Newton converges from above, monotonically), printed as a GNU statement
    expression, which the C compilers the JIT uses (GCC, Clang) accept under
    ``-std=c99``. Its derivative is the implicit function theorem's,
    :math:`\partial r/\partial g = -r^n/(1 + n g r^{n-1})`, so the Jacobian of a
    law built on it is consistent and compact; an unrolled Newton iteration would
    have given a derivative of 1.5 million operations at five iterations.
    Evaluated in numpy (``lambdify``, ``evaluate``) by the same Newton loop."""

    nargs = 2
    _imp_ = staticmethod(_power_law_ratio_numpy)

    @classmethod
    def eval(cls, g, n):
        if g.is_zero:
            return sympy.Integer(1)
        if g is sympy.oo:
            return sympy.Integer(0)
        if g.is_Number and n.is_Number:
            return sympy.Float(float(_power_law_ratio_numpy(float(g), float(n))), 17)
        return None

    def fdiff(self, argindex=1):
        g, n = self.args
        r = self
        denominator = 1 + n * g * r ** (n - 1)
        if argindex == 1:
            return -r ** n / denominator
        if argindex == 2:
            return -g * r ** n * sympy.log(r) / denominator
        raise sympy.ArgumentIndexError(self, argindex)

    def _ccode(self, printer):
        g, n = (printer._print(a) for a in self.args)
        return ("({ const double _g = (" + g + "); const double _n = (" + n + ");"
                " double _r = pow(1.0 + _g, -1.0 / _n);"
                f" for (int _k = 0; _k < {_RATIO_ITERATIONS}; _k++) {{"
                " const double _rn1 = pow(_r, _n - 1.0);"
                " _r -= (_r + _g * _rn1 * _r - 1.0) / (1.0 + _n * _g * _rn1); }"
                " isinf(_g) ? 0.0 : _r; })")


class PowerLawViscoelastic(MaxwellViscoelastic):
    r"""Maxwell viscoelasticity with a power-law dashpot.

    .. math::

        \boldsymbol\tau = 2\mu\left(\mathbf e - \boldsymbol\varepsilon^v\right),
        \qquad \dot{\boldsymbol\varepsilon}^v = \frac{\boldsymbol\tau}{2\eta_0}
            \left(\frac{\tau_{II}}{\tau_0}\right)^{n-1},

    :math:`\eta_0` the viscosity at the reference stress :math:`\tau_0`,
    :math:`n` the stress exponent, :math:`\tau_{II} = \sqrt{\tfrac12\boldsymbol\tau:
    \boldsymbol\tau}` the 3-D invariant (in plane strain it includes
    :math:`\tau_{zz} = -\operatorname{tr}\boldsymbol\tau`). ``n = 1`` is
    :class:`MaxwellViscoelastic`.

    The law is written in the second invariant. A laboratory flow law is measured in
    uniaxial tests, :math:`\dot\varepsilon = A|\sigma|^n` along the load. There
    :math:`\tau_{II} = |\sigma|/\sqrt 3` and the deviator along the load is
    :math:`2\sigma/3`, so its viscosity at any chosen :math:`\tau_0` is

    .. math::

        \eta_0 = \frac{1}{3^{(n+1)/2}\,A\,\tau_0^{\,n-1}} .

    **The step** is a radial return. With the trial stress
    :math:`\boldsymbol\tau^{\rm tr} = 2\mu(\mathbf e - \boldsymbol\varepsilon^{v*})`
    (:math:`\boldsymbol\varepsilon^{v*}` the history of the scheme, as for Maxwell),
    its invariant :math:`T`, and :math:`x = \beta\Delta t\,\mu/\eta_0`,

    .. math::

        \boldsymbol\tau = r\,\boldsymbol\tau^{\rm tr}, \qquad
        r + g\,r^n = 1, \qquad g = x\left(\frac{T}{\tau_0}\right)^{n-1},

    :math:`r` from :class:`PowerLawRatio`, the pointwise implicit solve, with its
    consistent derivative: Newton on the displacement converges quadratically.
    After the step :math:`\boldsymbol\varepsilon^v = \mathbf e - \boldsymbol\tau/(2\mu)`.
    Backward Euler (``order = 1``) or BDF2 (``order = 2``), as for Maxwell. Under a
    constant strain rate the stress levels at
    :math:`\tau_{II} = (2\eta_0\dot\varepsilon_{II}\,\tau_0^{n-1})^{1/n}`,
    :math:`\dot\varepsilon_{II}` the invariant of the deviatoric strain rate.

    Notes
    -----
    Set ``Parameters.shear_modulus`` and ``Parameters.bulk_modulus`` (Pa),
    ``Parameters.shear_viscosity`` (:math:`\eta_0`, Pa s),
    ``Parameters.reference_stress`` (:math:`\tau_0`, Pa) and ``stress_exponent``
    (:math:`n`, a number: 1, or 3 and above; it shapes the compiled kernel, so a
    new value recompiles). Between 1 and 3 the derivative of
    :math:`T^{n-1}` is singular at zero stress, where every solve starts, so
    those exponents are refused for now.
    """

    class _Parameters(MaxwellViscoelastic._Parameters):
        r"""The moduli, the viscosity at the reference stress and the reference
        stress of a power-law Maxwell solid, and the step's weights."""

        import underworld3.utilities._api_tools as api_tools

        _positive = MaxwellViscoelastic._Parameters._positive + ("reference_stress",)

        reference_stress = api_tools.Parameter(
            r"\tau_0", lambda inner_self: 1, "Reference stress of the creep law",
            units="Pa")

    @property
    def stress_exponent(self):
        r"""The stress exponent :math:`n` (default 3)."""
        return getattr(self, "_stress_exponent", 3)

    @stress_exponent.setter
    def stress_exponent(self, value):
        if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (numbers.Real, sympy.Number)):
            raise TypeError(
                f"PowerLawViscoelastic.stress_exponent is a number, not {value!r}: it shapes "
                "the compiled kernel.")
        value = float(value)
        if not np.isfinite(value):
            raise ValueError(
                f"PowerLawViscoelastic.stress_exponent is a finite number, not {value:g}.")
        if not (value == 1.0 or value >= 3.0):
            raise ValueError(
                f"PowerLawViscoelastic.stress_exponent is 1 or at least 3, not {value:g}: "
                "between 1 and 3 the derivative of the invariant's power is singular at "
                "zero stress, where every solve starts.")
        self._stress_exponent = int(value) if value.is_integer() else value
        self._solver_is_setup = False

    def _trial(self):
        return 2 * self.Parameters.shear_modulus * (_deviator(self.strain) - self._history())

    def _ratio(self):
        r"""The ratio :math:`r` of the step (1 between steps)."""
        P = self.Parameters
        trial = self._trial()
        J2 = sum(trial[i, j] ** 2 for i in range(trial.shape[0])
                 for j in range(trial.shape[1])) / 2
        if trial.shape[0] == 2:
            J2 = J2 + trial.trace() ** 2 / 2            # tau_zz = -tr tau
        n = sympy.nsimplify(self.stress_exponent)        # a number: a clean derivative at rest
        g = self._relaxation() * (J2 / P.reference_stress ** 2) ** ((n - 1) / 2)
        return PowerLawRatio(g, n)

    @property
    def K(self):
        r"""The secant shear stiffness over a step, :math:`\mu r`: the shear
        modulus between steps."""
        return self.Parameters.shear_modulus * self._ratio()

    @property
    def flux(self):
        r"""The deviatoric stress, :math:`r\,\boldsymbol\tau^{\rm tr}`."""
        return self._ratio() * self._trial()

    def state_update(self):
        r"""The viscous strain at the end of the step,
        :math:`\mathbf e - \boldsymbol\tau/(2\mu)`, and the previous level."""
        return {"viscous_strain": _deviator(self.strain)
                - self.flux / (2 * self.Parameters.shear_modulus),
                "viscous_strain_previous": sympy.Matrix(self.law_state["viscous_strain"].sym)}


#: A point this close below the yield surface, as a fraction of the yield stress
#: squared, counts as on it. A yielding step leaves its points on the surface to
#: round-off, so without a margin round-off chose, point by point, whether the next
#: step's first tangent was elastic or plastic. An elastic start fails the line search
#: at loads the body can carry; a plastic one is right wherever loading goes on.
ON_THE_SURFACE = 1.0e-12

#: A trial stress whose invariant is below this fraction of the shear modulus does not
#: yield: it is the round-off of a strain. Past the apex with no hardening the yield
#: stress is zero, and a step repeated at the same strain starts from such a stress. Read
#: as a yield, each repeat would add round-off to the accumulated plastic strain.
ROUND_OFF_OF_A_STRAIN = 1.0e-14


def _is_positive_numpy(x):
    return np.where(np.asarray(x, dtype=float) > 0.0, 1.0, 0.0)


class IsPositive(sympy.Function):
    r"""1 where its argument is positive and 0 elsewhere, with derivative zero: the
    switch of a yield, as a number.

    A ``sympy.Piecewise`` cannot hold the yield test. The test reads the user's
    cohesion, friction angle and hardening, and a weak zone is one of those given as a
    ``Piecewise``; sympy folds a ``Piecewise`` inside a condition into a condition of
    its own (an ``ITE``), which numpy cannot evaluate. As the argument of a function it
    stays whole. Printed to C as a comparison, evaluated in numpy by the same one."""

    nargs = 1
    _imp_ = staticmethod(_is_positive_numpy)

    @classmethod
    def eval(cls, x):
        if x.is_Number:
            return sympy.Integer(1 if x > 0 else 0)
        return None

    def fdiff(self, argindex=1):
        return sympy.Integer(0)

    def _ccode(self, printer):
        return f"((({printer._print(self.args[0])}) > 0.0) ? 1.0 : 0.0)"


def _friction_angle(value):
    """A friction angle as the kernel reads it: a number of radians, or an
    angle quantity (degrees) in radians. A quantity of another dimension is
    refused; an expression or a field is passed on."""
    value = uw.function.quantities.from_raw_pint(value)
    if isinstance(value, uw.function.quantities.UWQuantity):
        units = uw.get_units(value)
        if units is not None and uw.units(str(units)).dimensionality != uw.units("").dimensionality:
            raise ValueError(
                f"Parameters.friction_angle is an angle (a number of radians, or a quantity in "
                f"degrees); a value in {units} is not.")
        from underworld3.function.expressions import unwrap_expression
        return float(unwrap_expression(value, mode="nondimensional"))     # in radians
    return value


def _refuse_an_angle_out_of_range(value):
    """A friction angle is in [0, pi/2) radians. An expression or a field is
    not checked."""
    from underworld3.function.expressions import unwrap_expression
    try:
        number = float(unwrap_expression(value, mode="nondimensional"))
    except (TypeError, ValueError):
        return                       # an expression or a field: not a number to check
    if not 0.0 <= number < np.pi / 2:
        raise ValueError(
            f"Parameters.friction_angle is in [0, pi/2) radians; {number:g} is not.")


def _refuse_what_is_negative(name, value):
    from underworld3.function.expressions import unwrap_expression
    try:
        number = float(getattr(unwrap_expression(value, mode="nondimensional"),
                               "magnitude", unwrap_expression(value, mode="nondimensional")))
    except (TypeError, ValueError):
        return                       # an expression or a field: not a number to check
    if not (number >= 0 and np.isfinite(number)):
        raise ValueError(f"Parameters.{name} must be finite and not negative; {value!r} is not.")


class ElastoPlastic(LinearElastic):
    r"""Elastoplasticity: J2 (von Mises) or Drucker-Prager, with linear
    isotropic hardening, in total form.

    .. math::

        \boldsymbol\tau = 2\mu\left(\mathbf e - \boldsymbol\varepsilon^p\right),
        \qquad \tau_{II} \le \tau_y = \max(C\cos\phi + P\sin\phi,\ 0)
            + H\bar\varepsilon^p,
        \qquad p = -K\operatorname{tr}\boldsymbol\varepsilon ,

    with :math:`\mathbf e` the 3-D deviator of the strain, :math:`\boldsymbol\varepsilon^p`
    the plastic strain (deviatoric: the flow is isochoric, so the pressure does
    not change as the material yields), :math:`\tau_{II} =
    \sqrt{\tfrac12\boldsymbol\tau:\boldsymbol\tau}` the 3-D invariant (in plane strain
    it includes :math:`\tau_{zz} = -\operatorname{tr}\boldsymbol\tau`), :math:`P` the
    pressure, positive in compression (the displacement form's :math:`-K\operatorname{tr}
    \boldsymbol\varepsilon`; the mixed form's mechanical pressure, whatever its
    penalty), and
    :math:`\bar\varepsilon^p` the accumulated plastic strain, the sum of each step's
    :math:`(\Delta\boldsymbol\varepsilon^p)_{II}`. ``friction_angle = 0`` (the default)
    is J2; above it, Drucker-Prager with no dilatancy (the flow is deviatoric,
    non-associated). In tension beyond the apex, :math:`P = -C\cot\phi`, the
    cohesion-and-pressure part is zero and the hardening alone holds the stress.
    With no hardening a point there carries no deviatoric stress and has no shear
    stiffness, so its plastic strain is not unique. The displacement form can still
    converge, to one answer of many, and then warns, with the number of such points;
    the mixed form's linear solve fails and the step raises. Keep the pressure above
    the apex, or give a hardening modulus.

    **Mohr-Coulomb.** The cone meets Mohr-Coulomb's surface, with the same :math:`C`
    and :math:`\phi`, where the intermediate principal stress is the mean of the other
    two: in plane strain once the stress in the flow is steady, and in pure shear. It
    is not the cone through the triaxial compression corners, where Mohr-Coulomb is
    stronger, by 1.15 (:math:`\phi = 0`) to 1.39 (30 degrees). For that cone set
    :math:`\sin\phi^* = 2\sqrt3\sin\phi/(3 - \sin\phi)` and :math:`C^*\cos\phi^* =
    2\sqrt3\,C\cos\phi/(3 - \sin\phi)` (:math:`\phi` below 42 degrees).

    **The step** is a radial return, in closed form. With the trial stress
    :math:`\boldsymbol\tau^{\rm tr} = 2\mu(\mathbf e - \boldsymbol\varepsilon^p_n)`, its
    invariant :math:`T` and :math:`\tau_y` at the start of the step: if
    :math:`T \le \tau_y` the step is elastic; otherwise

    .. math::

        \Delta\bar\varepsilon^p = \frac{T - \tau_y}{2\mu + H}, \qquad
        \boldsymbol\tau = \left(1 - \frac{2\mu\,\Delta\bar\varepsilon^p}{T}\right)
            \boldsymbol\tau^{\rm tr}, \qquad
        \boldsymbol\varepsilon^p_{n+1} = \mathbf e - \frac{\boldsymbol\tau}{2\mu},

    so that :math:`\tau_{II} = \tau_y + H\Delta\bar\varepsilon^p`. The pressure is
    that of the end of the step (it is the solve's), so a Drucker-Prager step is
    implicit in it. The JIT differentiates the return, and that derivative is the
    consistent tangent: Newton converges quadratically once the set of points that
    yield settles. The law has no rate: the step's length is not read, and any
    positive step does.

    Between steps (and in a solve with no time step) the law is elastic about its
    current state, :math:`2\mu(\mathbf e - \boldsymbol\varepsilon^p)`, and does not
    yield; after a step that is the stress the step returned to.

    Notes
    -----
    Set ``Parameters.shear_modulus`` and ``Parameters.bulk_modulus`` (Pa),
    ``Parameters.cohesion`` (:math:`C`, Pa, positive), ``Parameters.friction_angle``
    (:math:`\phi`, in :math:`[0, \pi/2)`: a number of radians, or an angle quantity,
    ``uw.quantity(30, "degree")``) and ``Parameters.hardening_modulus`` (:math:`H`,
    Pa, not negative). A plain number is radians in a model with reference
    quantities too. The ranges are checked when a parameter is set and again at
    every solve. Any of them can vary in space; a weak zone is a ``sympy.Piecewise``
    of the coordinates or of a field, whose values' ranges are not checked.
    :math:`H` is the slope of :math:`\tau_{II}` against :math:`\bar\varepsilon^p`; in
    simple shear :math:`\bar\varepsilon^p` is half the plastic engineering shear
    strain. ``Parameters.in_step`` is set by the solver.

    :attr:`K`, the stiffness the solver scales its preconditioner and penalty by,
    is the elastic shear modulus: the stiffness over a step falls to zero where a
    perfectly plastic material flows. A yielding material is nearly incompressible
    in its flow: use ``uw.systems.Elasticity_Mixed``. Not yet: an initial stress
    (the yield would not see it); the solvers refuse it.
    """

    state_declaration = {
        "plastic_strain": ("SYM_TENSOR",
                           "plastic strain: the 3-D deviatoric strain the yield has taken "
                           "(its in-plane block in plane strain)", "dimensionless"),
        "accumulated_plastic_strain": ("SCALAR",
                                       "accumulated plastic strain: the sum of each step's "
                                       "plastic strain invariant", "dimensionless"),
    }
    relaxes = True

    #: The law yields: the solvers refuse what its yield cannot yet read.
    yields = True

    class _Parameters(LinearElastic._Parameters):
        r"""The moduli, the yield's cohesion, friction angle and hardening of an
        elastoplastic solid, and whether a step is under way."""

        import underworld3.utilities._api_tools as api_tools

        _positive = LinearElastic._Parameters._positive + ("cohesion",)

        cohesion = api_tools.Parameter(
            r"C", lambda inner_self: 1, "Cohesion", units="Pa")
        friction_angle = api_tools.Parameter(
            r"\phi", lambda inner_self: 0, "Friction angle, in radians")
        hardening_modulus = api_tools.Parameter(
            r"H", lambda inner_self: 0, "Hardening modulus", units="Pa")
        in_step = api_tools.Parameter(
            r"s_{\rm step}", lambda inner_self: 0,
            "1 in a step (the return applies), 0 between steps; set by the solver")

        def __setattr__(inner_self, name, value):
            if name == "friction_angle":
                value = _friction_angle(value)
                _refuse_an_angle_out_of_range(value)
            elif name == "hardening_modulus":
                _refuse_what_is_negative(name, value)
            super().__setattr__(name, value)

    def _refuse_parameters_out_of_range(self):
        super()._refuse_parameters_out_of_range()
        _refuse_an_angle_out_of_range(self.Parameters.friction_angle)
        _refuse_what_is_negative("hardening_modulus", self.Parameters.hardening_modulus)

    def _begin_step(self, length, timestep, previous):
        """A step: the return applies. The step's length is not read. The value is
        set on the parameter's expression, a runtime constant that every solve
        packs afresh; set as a parameter, it has the solver derive its kernels
        again at every step (as a new timestep did, #1026)."""
        self.Parameters.in_step.sym = 1
        return 1

    def _end_step(self):
        """Back to between steps: elastic about the state."""
        self.Parameters.in_step.sym = 0

    def _pressure(self):
        r"""The pressure the yield reads, positive in compression: the mixed
        form's mechanical pressure, or the displacement form's
        :math:`-K\operatorname{tr}\boldsymbol\varepsilon`."""
        pressure = getattr(self.Unknowns, "mechanical_pressure", None)
        if pressure is not None:
            return pressure
        return -self.Parameters.bulk_modulus * self.volumetric_strain

    def _trial(self):
        return 2 * self.Parameters.shear_modulus * (
            _deviator(self.strain) - sympy.Matrix(self.law_state["plastic_strain"].sym))

    def _strength(self):
        r""":math:`C\cos\phi + P\sin\phi`, the yield stress's cohesion-and-pressure
        part, before it is floored at zero, and :math:`H\bar\varepsilon^p_n`, its
        hardening."""
        P = self.Parameters
        accumulated = self.law_state["accumulated_plastic_strain"].sym[0]
        return (P.cohesion * sympy.cos(P.friction_angle)
                + self._pressure() * sympy.sin(P.friction_angle),
                P.hardening_modulus * accumulated)

    def _return(self):
        r"""The step's ratio :math:`\boldsymbol\tau/\boldsymbol\tau^{\rm tr}` and its
        :math:`\Delta\bar\varepsilon^p` (1 and 0 between steps)."""
        P = self.Parameters
        trial = self._trial()
        J2 = sum(trial[i, j] ** 2 for i in range(trial.shape[0])
                 for j in range(trial.shape[1])) / 2
        if trial.shape[0] == 2:
            J2 = J2 + trial.trace() ** 2 / 2            # tau_zz = -tr tau
        strength, hardening = self._strength()
        # the switches read ratios to the modulus: the argument of a function has no units
        yield_stress = strength * IsPositive(strength / P.shear_modulus) + hardening
        yields = IsPositive((J2 - (1 - ON_THE_SURFACE) * yield_stress ** 2)
                            / P.shear_modulus ** 2 - ROUND_OFF_OF_A_STRAIN ** 2)
        # the trial stress's invariant where it yields; elsewhere, where it may be zero
        # and is not read, a number the root and its derivative can take. The second
        # switch is exactly zero where the point yields. Written as (1 - yields), sympy
        # multiplied it out, to (J2 + mu^2) - mu^2, which loses a J2 below round-off of mu^2
        T = sympy.sqrt(J2 + IsPositive(1 - 2 * yields) * P.shear_modulus ** 2)
        increment = P.in_step * yields * (T - yield_stress) / (
            2 * P.shear_modulus + P.hardening_modulus)
        return 1 - 2 * P.shear_modulus * increment / T, increment

    def _warn_of_points_past_the_apex(self, mesh):
        """Warn if a step ended with points past the apex and no hardening: their
        yield stress is zero whatever the strain, so nothing there fixes how the
        strain is shared, and a solve that converges has found one answer of many.
        COLLECTIVE: decided from every rank's points, and said once, by rank 0. The
        largest plastic strain is given: an answer that is not unique can be far too
        large for a small-strain law."""
        from underworld3.cython.generic_solvers import _warn_from_caller
        from underworld3.systems._integration_point_state import evaluate_at_integration_points

        P = self.Parameters
        if P.friction_angle.sym == 0:            # J2: the cohesion alone, never zero
            return
        strength, _ = self._strength()
        values = evaluate_at_integration_points(
            sympy.Matrix([[strength, P.hardening_modulus]]), mesh)
        past = int(np.count_nonzero((values[..., 0, 0] <= 0) & (values[..., 0, 1] == 0)))
        past, points = (uw.mpi.comm.allreduce(n) for n in (past, values[..., 0, 0].size))
        if not past:
            return
        accumulated = np.asarray(self.law_state["accumulated_plastic_strain"].data)
        largest = uw.mpi.comm.allreduce(float(accumulated.max(initial=0.0)), op=uw.MPI.MAX)
        if uw.mpi.rank == 0:
            _warn_from_caller(
                f"ElastoPlastic: {past} of {points} integration points ended the step in "
                "tension past the apex (C cos(phi) + P sin(phi) <= 0) with no hardening. They "
                "carry no deviatoric stress and have no shear stiffness, so their plastic "
                "strain, and the displacement if they join up, is not unique. The largest "
                f"accumulated plastic strain is now {largest:.2g}. Keep the "
                "pressure above the apex, or give a hardening modulus.", UserWarning)

    @property
    def K(self):
        r"""The solver-facing stiffness scale: the elastic shear modulus."""
        return self.Parameters.shear_modulus

    @property
    def flux(self):
        r"""The deviatoric stress, the trial stress returned to the yield surface
        in a step, :math:`2\mu(\mathbf e - \boldsymbol\varepsilon^p)` between steps."""
        ratio, _ = self._return()
        return ratio * self._trial()

    def state_update(self):
        r"""The plastic strain at the end of the step, :math:`\mathbf e -
        \boldsymbol\tau/(2\mu)`, and the accumulated plastic strain,
        :math:`\bar\varepsilon^p_n + \Delta\bar\varepsilon^p`."""
        _, increment = self._return()
        accumulated = self.law_state["accumulated_plastic_strain"].sym[0]
        return {"plastic_strain": _deviator(self.strain)
                - self.flux / (2 * self.Parameters.shear_modulus),
                "accumulated_plastic_strain": accumulated + increment}
