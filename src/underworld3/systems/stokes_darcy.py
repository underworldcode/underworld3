"""Monolithic three-field Stokes--Darcy solver using stock rheologies."""

import re
import warnings
from enum import Enum
from types import SimpleNamespace

import numpy
import sympy

import underworld3 as uw
from underworld3.cython.generic_solvers import SNES_MixedField, _refuse_on_every_rank
from underworld3.systems.solvers import (
    _StressHistoryMixin,
    _history_record,
    _refuse_a_body_force_of_another_dimension,
    _refuse_a_plain_body_force,
)
from underworld3.utilities import multigrid_options
from underworld3.utilities._api_tools import _bare_number_message, _is_bare_number


#: Units of the two-phase coefficients, by the coefficient name. A quantity
#: given for a coefficient is checked against its dimension and converted to
#: the model's value by ``_symbolic_value``. ``c`` is the deviatoric
#: correction, a pure number.
_COEFFICIENT_UNITS = {
    "xi_inv": "1/(Pa*s)",
    "lambda_inv": "1/(Pa*s)",
    "e": "1/(Pa*s)",
    "continuity_source": "1/s",
    "darcy_source": "1/s",
    "c": "",
}

#: Default regularisation of the inverse compaction coupling, in model units.
#: It enters ``xi_e_inv = sqrt(xi_inv**2 + e**2)`` beside ``xi_inv``, so it is
#: a value of ``xi_inv`` after non-dimensionalisation and scales with the
#: model's compaction-viscosity reference, not with the mesh. It bounds the
#: fluid-pressure diagonal where ``xi_inv`` vanishes; a model whose reference
#: viscosity is far from one must scale it with the model, or pass ``e`` as a
#: quantity.
_MODEL_UNIT_REGULARISATION = sympy.Float("1e-10")

#: Default smoothing length squared of the projected Darcy velocity, in model
#: mesh units (the mesh length unit squared). It sets the projection's filter
#: width and suits a domain of order one; scale it with the model.
_MODEL_UNIT_PROJECTION_SMOOTHING = 1.0e-6


class _DefaultE:
    """Sentinel default for the constructor's ``e`` argument.

    The library default is the model-unit constant, not a bare number the
    caller gave, so it bypasses the bare-number refusal an explicit
    ``e=1e-10`` meets in a units model. Its repr is the value it stands for.
    """

    def __repr__(self):
        return "1e-10 (model units)"


_USE_DEFAULT_E = _DefaultE()


def _symbolic_value(value, name):
    """Convert a supported coefficient input to its symbolic representation.

    A scalar ``MeshVariable`` sympifies through its ``_sympy_`` to a 1x1
    matrix, so it is unwrapped to its single entry: a coefficient given as a
    field is that field's value, not a matrix. Any other matrix shape has no
    scalar meaning here and is refused by the argument's name.

    The declared dimension of each coefficient is in ``_COEFFICIENT_UNITS``. A
    quantity (``uw.quantity`` or a raw pint quantity) is checked against it and
    converted to the value the solver uses: non-dimensionalised by the model's
    scale for that dimension when the model has reference quantities and
    scaling is active, and its SI magnitude otherwise. A quantity whose
    magnitude is symbolic is converted as in
    ``_symbolic_body_force_in_model_units``. A bare number for a dimensional
    coefficient is refused when the model has reference quantities, as the
    stock parameter setters refuse one; zero is the same in any units. SymPy
    expressions of fields and numbers are taken as written in model units.
    """
    from underworld3.function import functions_unit_system as _fus
    from underworld3.function.quantities import UWQuantity, from_raw_pint

    value = from_raw_pint(value)
    units = _COEFFICIENT_UNITS[name]
    expected = uw.units(units).dimensionality
    dimensional = bool(expected)
    orchestration_model = uw.get_default_model()

    if isinstance(value, UWQuantity):
        given = value.dimensionality
        if given != expected:
            expected_text = f"{expected} ({units})" if dimensional else "dimensionless"
            raise ValueError(
                f"{name} {value} has the dimension {given}; {name} must have "
                f"the dimension {expected_text}."
            )
        if value._pint_qty is None:
            return sympy.sympify(value.value)
        raw_magnitude = value._pint_qty.magnitude
        if not isinstance(raw_magnitude, sympy.Basic) and numpy.ndim(raw_magnitude) != 0:
            raise ValueError(
                f"{name} must be a scalar or a scalar field, not a quantity "
                f"with {numpy.ndim(raw_magnitude)} dimensions"
            )
        symbolic = _symbolic_body_force_in_model_units(value)
        if symbolic is not None:
            return symbolic
        if not orchestration_model.has_units() or not uw.is_nondimensional_scaling_active():
            # Without reference quantities, or with scaling switched off, the
            # fields run unscaled in SI, so the SI magnitude is the model value.
            return float(value._pint_qty.to_base_units().magnitude)
        try:
            orchestration_model.get_scale_for_dimensionality(expected)
        except ValueError:
            # The model has no reference scale for this dimension, so its
            # fields run in SI: the SI magnitude is the model value.
            return float(value._pint_qty.to_base_units().magnitude)
        nd = uw.non_dimensionalise(value)
        return float(nd.magnitude if hasattr(nd, "magnitude") else nd)

    if (
        dimensional
        and _is_bare_number(value)
        and not _fus._internal_resampling_depth
        and orchestration_model.has_units()
    ):
        raise ValueError(_bare_number_message(name, units, value))

    if hasattr(value, "_sympify_"):
        value = value._sympify_()
    value = sympy.sympify(value)
    if isinstance(value, sympy.MatrixBase):
        if value.shape == (1, 1):
            return value[0, 0]
        raise ValueError(
            f"{name} must be a scalar or a scalar field, not a "
            f"{value.shape[0]}x{value.shape[1]} matrix"
        )
    return value


#: Characters that stop a ``MeshVariable`` name working as a PETSc option
#: prefix. The name reaches the options database as ``fieldsplit_<name>_...``,
#: so whitespace, a comma or ``=`` would split or truncate the option.
_INVALID_FIELD_NAME = re.compile(r"[\s,=]")


def _refuse_a_solved_field_as_a_projection_target(solved_fields, target):
    """Refuse a projection target that is one of the solver's own unknowns.

    The projected Darcy velocity is written into its target after every solve.
    A target that is also solved for is overwritten with the flux, and the next
    solve then starts from that flux read as its unknown: the answer is lost
    with no error to show it.
    """
    for solved in solved_fields:
        if target is solved:
            raise ValueError(
                f"v cannot be {solved.name!r}: it is one of the solved unknowns. "
                f"The projected Darcy velocity is written into its target after "
                f"every solve, so it would overwrite that unknown. Give v a field "
                f"of its own."
            )


def _symbolic_body_force_in_model_units(quantity):
    """A body-force quantity's value in model units if its magnitude is
    symbolic, else None.

    A buoyancy quantity holds an expression in its magnitude -- a temperature
    field among its terms -- and ``non_dimensionalise`` reads that magnitude
    with ``float``, which a field's symbol refuses. The constants in the
    expression are in the quantity's own units, so they are taken to SI and
    divided by the scale the model uses for a force per unit volume, which is
    what ``non_dimensionalise`` does to a number. The fields in it stay as they
    are: a field's symbol is already its model-unit value. Without reference
    quantities, or in a dimension the model has no reference for, the model
    works in SI and the SI value is the model value.
    """
    pint_value = getattr(quantity, "_pint_qty", None)
    if pint_value is None:
        return None
    magnitude = pint_value.to_base_units().magnitude
    if not isinstance(magnitude, sympy.Basic) or magnitude.is_number:
        return None
    orchestration_model = uw.get_default_model()
    if not orchestration_model.has_units() or not uw.is_nondimensional_scaling_active():
        return magnitude
    try:
        scale = orchestration_model.get_scale_for_dimensionality(quantity.dimensionality)
    except ValueError:
        # The model has no reference scale for this dimension, so its fields
        # run in SI and the SI magnitude is the model value.
        return magnitude
    return magnitude / sympy.Float(float(scale.magnitude))


class TwoPhaseStokesDarcy(_StressHistoryMixin, SNES_MixedField):
    r"""Monolithic three-field Stokes--Darcy system on caller-supplied fields.

    The weak rows use UW3's ``F0*w + F1:grad(w)`` convention. The solid
    constitutive model supplies the viscous stress, and the solver adds the
    divergence correction :math:`-c\eta\nabla\cdot\mathbf{u}_s\,\mathbf{I}`
    to momentum.

    The mixture compacts, so :math:`\nabla\cdot\mathbf{u}_s` need not vanish
    and the solid strain rate and stresses are not deviatoric. The yield and
    plasticity second invariants are taken on the deviatoric part of the
    tensor in the modelled space. With ``plane_strain=True`` (the default), a
    tensor on a 2-D mesh is read as the in-plane block of a 3-D plane-strain
    tensor with zero out-of-plane components, so the effective mechanics
    dimension is :math:`d=3` and the deviatoric part is
    :math:`M' = M - (\operatorname{tr}M/3)\,\mathbf{I}_3`. With
    ``plane_strain=False``, a 2-D mesh is a genuinely two-dimensional domain,
    :math:`d=2`, and :math:`M' = M - (\operatorname{tr}M/2)\,\mathbf{I}_2`.
    A 3-D mesh is always :math:`d=3` and refuses ``plane_strain=False``.

    The invariant is :math:`\sqrt{(\operatorname{tr}(M^2) -
    \operatorname{tr}(M)^2/d)/2}`. The volumetric rate or stress therefore
    does not inflate the invariant. The matching momentum divergence correction
    is :math:`c=2/d`: :math:`2/3` for a 3-D domain or a 2-D plane-strain model
    (the default) and :math:`1` for a genuinely 2-D domain. The solver keeps
    the user-supplied ``c`` unchanged; choosing :math:`c` to match
    ``plane_strain`` is the user's responsibility.

    ``p_t`` is the **total pressure** when ``pressure_mode="total"`` and the
    **compaction pressure** :math:`p_c` when ``pressure_mode="compaction"``.
    These modes use the same field slot but assign it different meanings.
    Compaction mode is the Keller, May & Kaus (2013) / Lu, May & Huysmans
    (2024) three-field form, with :math:`p_c=-\zeta\nabla\cdot\mathbf{u}_s`.
    The modes are algebraically equivalent at
    :math:`\lambda^{-1}=0`, :math:`e=0`, with :math:`p_t=p_c+p_f`.

    In compaction mode the Darcy row has no algebraic :math:`p_f` term. It is
    therefore a pure Poisson problem: a Dirichlet boundary condition on
    :math:`p_f` (or an equivalent volume constraint) is required for
    well-posedness. This differs from total mode, where the algebraic
    :math:`\xi_e^{-1}p_f` term supplies a pressure level.

    In **total mode** the two scalar rows anchor the pressure level rather than
    conserve the mixture exactly. Writing :math:`p_t=p_c+p_f`, the sum of the
    mass and Darcy rows is

        div(u_s) + div(q) = -(xi_e^-1 - xi^-1) p_f - lambda^-1 p_t,

    so the mixture is divergence-free only in the limit
    :math:`\lambda^{-1}\to0`, :math:`e\to0`. The :math:`\lambda^{-1}p_t` term is
    what removes the common-mode null space
    :math:`(p_t,p_f)\to(p_t+C,p_f+C)`; it is a pressure-level (gauge) term, not
    a mass-conservation penalty, and it buys the gauge at the price of that
    residual. Choose :math:`\lambda^{-1}` so that :math:`\lambda^{-1}|p_t|` is
    small against the divergence you care about.
    ``tests/test_1209_pressure_gauge_mass_balance.py`` measures the cost: with
    :math:`\xi^{-1}=0` the gauge term is the only thing that can move the
    matrix, and the column's velocity is proportional to :math:`\lambda^{-1}`
    and zero when it is zero. A Dirichlet value on :math:`p_f` fixes the level
    too, and can be used instead.

    **Buoyancy enters both phases and both are required.** Put the *mixture*
    weight in ``bodyforce``, :math:`f=(\phi\rho_f+(1-\phi)\rho_s)g`, and the
    *fluid* weight in ``fluid_model.Parameters.s``, :math:`s=\rho_f g`. The
    momentum row then carries the whole column and the Darcy row only the
    fluid's own weight, so the segregation drive is their difference,
    :math:`(1-\phi)(\rho_s-\rho_f)g`. Setting ``bodyforce`` alone leaves no
    drive at all; setting both to the fluid weight solves a single-phase
    column that looks plausible and segregates nothing.

    For **absolute** rather than deviation pressures, the static overburden
    :math:`S=(\rho_{\rm bulk}-\rho_f)g\,d` must be removed inside both scalar
    rows, with opposite signs in ``continuity_source`` and ``darcy_source`` so
    that the mixture balance above is preserved. ``tests/test_1205_absolute_pressure_hydrostatic.py``
    shows the corrected state and what the uncorrected one does.

    For pressure-dependent viscoplastic (Drucker--Prager / Terzaghi) solid
    rheologies, ``pressure_mode="compaction"`` is strongly preferred whenever a
    Dirichlet or volume constraint on :math:`p_f` is available. Because the
    carried variable in compaction mode is directly the effective (compaction)
    pressure :math:`p_c = p_t - p_f`, supplying :math:`p_c` to ``yield_stress``
    avoids coupling the nonlinear yield viscosity and its consistent Newton
    tangent to :math:`p_f`. In ``total`` mode, expressing effective pressure as
    :math:`p_t - p_f` introduces a nonlinear cross-block derivative
    :math:`\partial \eta_{\mathrm{eff}} / \partial p_f` in the momentum--Darcy
    Jacobian that can stall Newton convergence under high fluid overpressure
    (:math:`p_f \gtrsim p_t`). When modelling wet faults or lenses inside dry or
    very low-porosity rock, include a small host permeability floor (e.g.
    :math:`k_{\mathrm{floor}} > 0`) if the wet region is isolated from drained
    :math:`p_f` boundaries so spurious boundary-layer :math:`p_f` oscillations do
    not feed back into the yield criterion.

    The coupling :math:`\xi^{-1}` is mandatory and chosen by the user.
    ``DarcyFlowModel`` expects ``Unknowns.u`` to be the scalar pressure; this
    solver gives it a scalar Unknowns view pointing to the supplied ``p_f``.

    **Viscoelasticity is carried by the solver.** Assigning a solid model that
    declares ``requires_stress_history`` (``ViscoElasticPlasticFlowModel``,
    ``MaxwellExponentialFlowModel``) creates its stress history, on
    ``Unknowns.DFDt``, at the moment of assignment. ``solve`` then requires
    ``timestep`` and carries the Maxwell evolution across each step: the
    history is transported before the momentum solve and committed after it,
    so the stress a step ends with is the stress the next step starts from.
    Without a history-bearing model no history is created and the solid
    response is the effective-viscosity (quasi-static) limit of the model.

    The three unknowns take their ``MeshVariable`` names as the DM field names,
    and those names are what the PETSc option prefixes address (a one-field
    split is ``fieldsplit_<name>_``). Renaming a variable therefore moves the
    preset options with it; two variables sharing a name are rejected by the
    base class.

    Parameters
    ----------
    mesh : underworld3.discretisation.Mesh
        Shared mesh.
    u_s, p_t, p_f : MeshVariable
        Caller-supplied solid velocity, solid-pressure field, and fluid
        pressure. ``p_t`` is total pressure or compaction pressure according
        to ``pressure_mode``. Their degree and continuity flags define the
        finite-element spaces.
    xi_inv : scalar, SymPy expression, MeshVariable, or quantity
        Inverse compaction-viscosity coupling coefficient, dimension
        1/(Pa*s). A quantity is checked against that dimension and converted
        to model units in a model with reference quantities; a bare number is
        refused there. No default is provided so the user must select the
        compaction law.
    lambda_inv : scalar, SymPy expression, or None, optional
        Pressure-level (gauge) term used only in total mode, dimension
        1/(Pa*s), converted as ``xi_inv`` is. It removes the
        common-mode null space of the two pressure rows at the cost of a
        mixture-divergence residual :math:`\lambda^{-1}p_t`; see the class
        docstring. Required in total mode and ignored in compaction mode.
    v_Field : MeshVariable, optional
        Target field for the projected physical Darcy velocity. If omitted,
        a vector field is created at degree ``p_f.degree - 1``.
    e : scalar or quantity, default=1e-10 (model units)
        Regularisation in :math:`\xi_e^{-1}=\sqrt{(\xi^{-1})^2+e^2}`. It also
        perturbs the mixture balance, by
        :math:`(\xi_e^{-1}-\xi^{-1})p_f`, and is ignored in compaction mode.
        It has dimension 1/(Pa*s). The default is the library model-unit
        constant, 1e-10, taken directly in the solver's model units; it scales
        with the model's compaction viscosity, so a model whose physical
        viscosity reference is far from one should pass a quantity, e.g.
        ``uw.quantity(1e-20, "1/(Pa*s)")``. An explicit bare number is refused
        when the model has reference quantities.
    c : scalar, SymPy expression or quantity, default=2/3
        Divergence correction in the momentum stress. Dimensionless, so a bare
        number is accepted in a units model. It is used exactly as supplied.
        The consistent choice is :math:`c=2/d`, which makes the momentum
        stress the deviatoric stress in :math:`d` dimensions: :math:`2/3` for
        a 3-D domain or a 2-D plane-strain model (the default,
        ``plane_strain=True``), and :math:`1` for a genuinely 2-D domain
        (``plane_strain=False``). The solver does not infer ``c`` from
        ``plane_strain``.
    plane_strain : bool, default=True
        How tensors on a 2-D mesh are interpreted. ``True`` reads a 2-D
        tensor as the in-plane block of a 3-D plane-strain tensor with zero
        out-of-plane components, so the second invariant uses :math:`d=3`
        (matching the default ``c=2/3``). ``False`` reads it as a genuinely
        two-dimensional tensor, so the invariant uses :math:`d=2` (matching
        ``c=1``). A 3-D mesh is always three-dimensional; ``plane_strain=False``
        on a 3-D mesh raises ``ValueError``.
    pressure_mode : {"total", "compaction"}, default="total"
        Meaning of the solid-pressure field and choice of pressure residuals.
    verbose : bool, default=False
        Enable solver setup and solve messages.
    smoothing : float, default=1e-6 (model units)
        Smoothing length squared for the projection of the physical Darcy
        velocity onto ``v_Field``. It is the library model-unit constant, in
        the mesh's model coordinates squared rather than in physical units, so
        it scales with the mesh and has to be set with it: the default suits a
        domain of order one.
    solver_preset : {"mumps", "phys_schur_mumps", "phys_mult_a11", "vel_schur_a11_mumps", "vel_schur_a11", "gmres_ilu"}, default="mumps"
        Named linear solver / fieldsplit preconditioner configuration applied
        at construction (see :attr:`solver_preset` for benchmark-derived
        selection notes across linear MMS and Drucker--Prager plasticity).
    """

    class _Unknowns(SNES_MixedField._Unknowns):
        """Kinematics of a compacting mixture: invariants of the deviatoric part.

        The solid velocity is not constrained to be divergence-free, so ``E``
        and the stresses built from it carry a volumetric part. Constitutive
        models take their yield and plasticity invariants through
        :meth:`second_invariant`, which removes the volumetric part of the
        tensor in the effective mechanics dimension ``d`` before contracting.
        A 2-D mesh uses the plane-strain convention (``d = 3``) when the
        solver's ``plane_strain`` flag is true, matching the default
        ``c = 2/3`` divergence correction; with ``plane_strain=False`` the
        domain is genuinely two-dimensional (``d = 2``), matching ``c = 1``.
        A 3-D mesh is always ``d = 3``.
        """

        @SNES_MixedField._Unknowns.u.setter
        def u(inner_self, new_u):
            SNES_MixedField._Unknowns.u.fset(inner_self, new_u)
            if inner_self._E is not None:
                inner_self._Einv2 = inner_self.second_invariant(inner_self._E)

        def second_invariant(inner_self, M):
            r"""Second invariant :math:`\sqrt{\tfrac12 M'_{ij}M'_{ij}}` of the
            deviatoric part :math:`M' = M - \tfrac1d\operatorname{tr}(M)\,I_d`
            in the effective mechanics dimension :math:`d`.

            On a 3-D mesh :math:`d=3`. On a 2-D mesh, ``plane_strain=True``
            (the default) reads the tensor as the in-plane block of a 3-D
            plane-strain tensor with zero out-of-plane components, so
            :math:`d=3` and the out-of-plane part is
            :math:`M'_{zz} = -\tfrac13\operatorname{tr}(M)` rather than zero.
            The invariant is then
            :math:`\sqrt{(\operatorname{tr}(M^2) - \operatorname{tr}(M)^2/3)/2}`,
            the same expression as a 3-D mesh's deviatoric invariant. For
            example ``diag(eps, 0)`` has invariant :math:`\epsilon/\sqrt3` and
            the in-plane isotropic tensor :math:`I_2` embedded with zero
            out-of-plane component has invariant :math:`1/\sqrt3`, not zero.
            This matches the momentum row's default ``c = 2/3`` correction:
            the in-plane part of :math:`2\eta(E - \operatorname{tr}(E)/3\,I_3)`
            is :math:`2\eta E - \tfrac23\eta\operatorname{tr}(E)\,I_2`.

            With ``plane_strain=False`` a 2-D tensor is genuinely
            two-dimensional, :math:`d=2`, and the invariant is
            :math:`\sqrt{(\operatorname{tr}(M^2) - \operatorname{tr}(M)^2/2)/2}`:
            ``diag(eps, 0)`` has invariant :math:`\epsilon/2` and the
            in-plane isotropic tensor :math:`I_2` has invariant zero. This
            matches the momentum row's ``c = 1`` correction, the in-plane part
            of :math:`2\eta(E - \operatorname{tr}(E)/2\,I_2)`.

            ``None`` is returned unchanged. A scalar is not a tensor and is
            returned as its plain contraction :math:`|s|/\sqrt2`.
            """
            if M is None:
                return None
            if not isinstance(M, sympy.MatrixBase):
                scalar = sympy.sympify(M)
                return sympy.sqrt(scalar**2 / 2)
            solver = inner_self._owning_solver
            d = 2 if solver.mesh.dim == 2 and not solver._plane_strain else 3
            return sympy.sqrt(((M**2).trace() - M.trace()**2 / d) / 2)

    SOLVER_PRESETS = (
        "mumps",
        "gmres_ilu",
        "phys_schur_mumps",
        "phys_mult_a11",
        "vel_schur_a11_mumps",
        "vel_schur_a11",
    )
    _A11_FIELDSPLIT_PRESETS = (
        "phys_schur_mumps",
        "phys_mult_a11",
        "vel_schur_a11_mumps",
        "vel_schur_a11",
    )

    def __init__(
        self,
        mesh,
        u_s,
        p_t,
        p_f,
        xi_inv,
        lambda_inv=None,
        v_Field=None,
        e=_USE_DEFAULT_E,
        c=sympy.Rational(2, 3),
        plane_strain=True,
        verbose=False,
        pressure_mode="total",
        smoothing=_MODEL_UNIT_PROJECTION_SMOOTHING,
        solver_preset="mumps",
    ):
        if not plane_strain and mesh.dim != 2:
            raise ValueError(
                "plane_strain=False is only defined for a 2-D mesh; "
                f"this mesh has dimension {mesh.dim}"
            )
        if pressure_mode not in ("total", "compaction"):
            raise ValueError("pressure_mode must be 'total' or 'compaction'")
        for argument_name, field in (("u_s", u_s), ("p_t", p_t), ("p_f", p_f)):
            if not isinstance(field, uw.discretisation.MeshVariable):
                raise TypeError(
                    f"{argument_name} must be a MeshVariable; "
                    f"got {type(field).__name__}"
                )
            if _INVALID_FIELD_NAME.search(field.name):
                raise ValueError(
                    f"{argument_name} is named {field.name!r}. This solver uses "
                    "the MeshVariable name as the DM field name and as a PETSc "
                    "option prefix (fieldsplit_<name>_...), so it cannot contain "
                    "whitespace, a comma or '='. Rename the variable."
                )
        if xi_inv is None:
            raise ValueError("xi_inv is required; choose and pass the compaction law")
        if lambda_inv is None and pressure_mode == "total":
            raise ValueError(
                "lambda_inv is required in total pressure mode; pass the "
                "pressure-level (gauge) term, or use pressure_mode='compaction'"
            )
        if any(field.mesh is not mesh for field in (u_s, p_t, p_f)):
            raise ValueError("u_s, p_t, and p_f must be MeshVariables on the solver mesh")
        if u_s.num_components != mesh.dim:
            raise ValueError("u_s must have one component per mesh dimension")
        if p_t.num_components != 1 or p_f.num_components != 1:
            raise ValueError("p_t and p_f must be scalar MeshVariables")
        if v_Field is None and p_f.degree < 1:
            # The projected Darcy velocity is built on degree p_f.degree - 1,
            # so a degree-0 p_f asks PETSc for a degree -1 element.
            raise ValueError(
                "p_f must be degree 1 or higher, or pass v_Field: the projected "
                "Darcy velocity is built on degree p_f.degree - 1, and a degree-0 "
                "pressure leaves no lower degree to project onto."
            )
        if v_Field is not None and not isinstance(
            v_Field, uw.discretisation.MeshVariable
        ):
            raise TypeError(f"v_Field must be a MeshVariable; got {type(v_Field).__name__}")
        if v_Field is not None and (
            v_Field.mesh is not mesh or v_Field.num_components != mesh.dim
        ):
            raise ValueError("v_Field must be a vector MeshVariable on the solver mesh")
        if v_Field is not None:
            _refuse_a_solved_field_as_a_projection_target((u_s, p_t, p_f), v_Field)

        self.u_s = u_s
        self.p_t = p_t
        self.p_f = p_f
        self._pressure_mode = pressure_mode
        # Stored before super().__init__, which creates the Unknowns whose
        # second_invariant reads it.
        self._plane_strain = bool(plane_strain)
        self._xi_inv = _symbolic_value(xi_inv, name="xi_inv")
        self._lambda_inv = (
            None
            if lambda_inv is None
            else _symbolic_value(lambda_inv, name="lambda_inv")
        )
        # The library default is a model-unit constant, not caller input, so it
        # does not pass through the bare-number refusal an explicit e meets.
        self._e = (
            _MODEL_UNIT_REGULARISATION
            if e is _USE_DEFAULT_E
            else _symbolic_value(e, name="e")
        )
        self._divergence_coefficient = _symbolic_value(c, name="c")
        self._fluid_unknowns = SimpleNamespace(u=p_f, DuDt=None, DFDt=None)
        self._solid_model = None
        self._fluid_model = None
        # Last-seen effective order of the stress history: it ramps over the
        # opening steps, and a change rewires the pointwise functions.
        self._prev_effective_order = None
        # The step the history is advanced with, read by _before_snes_solve,
        # which runs inside SNES_MixedField.solve and cannot take it as an
        # argument.
        self._stress_history_timestep = None
        self._stress_history_evalf = False
        self._bodyforce = sympy.zeros(mesh.dim, 1)
        self._continuity_source = sympy.Integer(0)
        self._darcy_source = sympy.Integer(0)
        self._residual_forms = None
        self._saddle_preconditioner = None
        self._saddle_preconditioner_explicit = False
        self._preset_managed_keys = set()
        self._solver_preset = None

        zero_momentum = sympy.zeros(mesh.dim, 1)
        zero_stress = sympy.zeros(mesh.dim, mesh.dim)
        zero_scalar = sympy.zeros(1, 1)
        zero_flux = sympy.zeros(1, mesh.dim)
        field_names = tuple(field.name for field in (u_s, p_t, p_f))
        super().__init__(
            mesh,
            fields=(u_s, p_t, p_f),
            residuals=(
                (zero_momentum, zero_stress),
                (zero_scalar, zero_flux),
                (zero_scalar, zero_flux),
            ),
            field_names=field_names,
            verbose=verbose,
        )
        self.solid_model = uw.constitutive_models.ViscousFlowModel
        self.fluid_model = uw.constitutive_models.DarcyFlowModel
        self._v_projector = uw.systems.solvers.SNES_Vector_Projection(
            mesh,
            v_Field,
            degree=self.p_f.degree - 1,
        )
        self._v = self._v_projector.Unknowns.u
        self._v_projector.smoothing = smoothing
        self.solver_preset = solver_preset

    @property
    def solid_model(self):
        """The stock viscous constitutive model for the solid phase."""
        return self._solid_model

    @property
    def constitutive_model(self):
        """The solid model, under the name ``_StressHistoryMixin`` reads."""
        return self.solid_model

    @constitutive_model.setter
    def constitutive_model(self, model_or_class):
        """Assign through :attr:`solid_model`, so the history is created too."""
        self.solid_model = model_or_class

    @solid_model.setter
    def solid_model(self, model_or_class):
        constitutive_base = uw.constitutive_models.Constitutive_Model
        if isinstance(model_or_class, type) and issubclass(
            model_or_class, constitutive_base
        ):
            constitutive_model = model_or_class(self.Unknowns)
        elif isinstance(model_or_class, constitutive_base):
            constitutive_model = model_or_class
            constitutive_model.Unknowns = self.Unknowns
        else:
            raise TypeError("solid_model must be a constitutive model instance or class")
        # A model that carries a memory of the stress needs somewhere to keep
        # it, and the history is built at the order the model asks for: its
        # stored levels and BDF coefficients are for one order only, so an
        # order-1 history left in place would silently run an order-2 model at
        # order 1. Decided before anything is replaced, so a refused swap
        # leaves the solver as it was.
        wants = (
            int(getattr(constitutive_model, "order", 1))
            if getattr(constitutive_model, "requires_stress_history", False)
            else None
        )
        existing = self.Unknowns.DFDt
        if wants is None and existing is not None:
            # Losing the memory is a legitimate change of rheology, so this
            # warns rather than refusing: the history stops where it is.
            warnings.warn(
                "TwoPhaseStokesDarcy: this solid model carries no stress history, "
                "but the solver has one, and it is no longer advanced: the solid "
                "response reverts to the quasi-static effective-viscosity limit "
                "while tau keeps reporting the frozen stress it was left holding.",
                RuntimeWarning,
                stacklevel=2,
            )
        if wants is not None and existing is not None and existing.order != wants:
            if getattr(existing, "_history_initialised", False):
                raise ValueError(
                    f"TwoPhaseStokesDarcy: the stress history is order "
                    f"{existing.order} and has been used, so a solid model of "
                    f"order {wants} cannot be given to this solver now; assign "
                    f"the model before the first solve, or build the solver with "
                    f"it in place."
                )
            # An unused history holds nothing worth keeping; drop it so the
            # rebuild makes one at the wanted order.
            self.Unknowns.DFDt = None
        constitutive_model.Parameters._solver = self
        constitutive_model._solver_is_setup = False
        self._solid_model = constitutive_model
        if wants is not None:
            self._create_stress_history_ddt(order=wants)
            self._needs_function_rewire = True
        self.is_setup = False

    @property
    def fluid_model(self):
        """The stock Darcy constitutive model for the fluid phase."""
        return self._fluid_model

    @fluid_model.setter
    def fluid_model(self, model_or_class):
        constitutive_base = uw.constitutive_models.Constitutive_Model
        if isinstance(model_or_class, type) and issubclass(
            model_or_class, constitutive_base
        ):
            constitutive_model = model_or_class(self._fluid_unknowns)
        elif isinstance(model_or_class, constitutive_base):
            constitutive_model = model_or_class
            constitutive_model.Unknowns = self._fluid_unknowns
        else:
            raise TypeError("fluid_model must be a constitutive model instance or class")
        constitutive_model.Parameters._solver = self
        constitutive_model._solver_is_setup = False
        self._fluid_model = constitutive_model
        self.is_setup = False

    @property
    def xi_inv(self):
        """User-selected inverse compaction viscosity."""
        return self._xi_inv

    @xi_inv.setter
    def xi_inv(self, value):
        if value is None:
            raise ValueError("xi_inv is required; choose and pass the compaction law")
        self._xi_inv = _symbolic_value(value, name="xi_inv")
        self.is_setup = False

    @property
    def plane_strain(self):
        """Whether a 2-D mesh is read as a plane-strain block of a 3-D tensor."""
        return self._plane_strain

    @property
    def pressure_mode(self):
        """Pressure interpretation used by the mixed residual rows."""
        return self._pressure_mode

    @pressure_mode.setter
    def pressure_mode(self, value):
        if value not in ("total", "compaction"):
            raise ValueError("pressure_mode must be 'total' or 'compaction'")
        if value == "total" and self.lambda_inv is None:
            raise ValueError("lambda_inv is required in total pressure mode")
        self._pressure_mode = value
        self.is_setup = False

    @property
    def lambda_inv(self):
        """User-supplied mass-conservation penalty."""
        return self._lambda_inv

    @lambda_inv.setter
    def lambda_inv(self, value):
        if value is None and self.pressure_mode == "total":
            raise ValueError("lambda_inv is required when no intrinsic eta is supplied")
        self._lambda_inv = (
            None if value is None else _symbolic_value(value, name="lambda_inv")
        )
        self.is_setup = False

    @property
    def e(self):
        """Regularisation root used in the fluid-pressure diagonal."""
        return self._e

    @e.setter
    def e(self, value):
        self._e = _symbolic_value(value, name="e")
        self.is_setup = False

    @property
    def c(self):
        """Divergence coefficient applied to the momentum stress."""
        return self._divergence_coefficient

    @c.setter
    def c(self, value):
        self._divergence_coefficient = _symbolic_value(value, name="c")
        # The history source bakes in the divergence correction, so a new c
        # must rebuild the solver's pointwise functions and re-record it.
        self.constitutive_model._solver_is_setup = False
        self.is_setup = False

    @property
    def xi_e_inv(self):
        r"""Regularised inverse compaction coefficient :math:`\xi_e^{-1}`."""
        return sympy.sqrt(self.xi_inv**2 + self.e**2)

    @property
    def darcy_flux(self):
        r"""Stock Darcy assembly flux :math:`F=\kappa(\nabla p_f-s)`."""
        return self.fluid_model.flux.T

    @property
    def v(self):
        """Projected physical Darcy velocity :math:`q=-F`, as the target field."""
        return self._v

    @v.setter
    def v(self, value):
        r"""Retarget the projection of the physical Darcy velocity at ``value``.

        The projection builds its DM and its kernels from the field it writes
        to, so giving it a new field means a new DM: the target is set on the
        projector and the projector is marked unset, which is what makes the
        next solve write into ``value``. Setting the attribute alone would have
        left the projector writing into the previous field.

        The target must be a field of its own. ``u_s`` and the two pressures are
        solved unknowns: the next solve would overwrite the answer there with the
        projected flux, and the solver would read that field back as its unknown.
        """
        if not isinstance(value, uw.discretisation.MeshVariable):
            raise TypeError(f"v must be a MeshVariable; got {type(value).__name__}")
        if value.mesh is not self.mesh:
            raise ValueError("v must be a MeshVariable on the solver mesh")
        if value.num_components != self.mesh.dim:
            raise ValueError(
                f"v must have one component per mesh dimension "
                f"({self.mesh.dim}); got {value.num_components}"
            )
        _refuse_a_solved_field_as_a_projection_target(self.mixed_fields, value)
        # The public unknown, not Unknowns.u: the projector's own setter is the
        # way its unknown is retargeted, and it is where the DM's field would be
        # told too, if it ever needs telling.
        self._v_projector.u = value
        self._v_projector.is_setup = False
        self._v = value

    @property
    def bodyforce(self):
        """Additional momentum source, following the Stokes solver convention."""
        return self._bodyforce

    @bodyforce.setter
    def bodyforce(self, value):
        r"""Set the momentum source, converting quantities as the stock setter does.

        A body force is a force per unit volume, so a quantity given here
        carries both a dimension to check and a scale to remove:
        ``uw.quantity(-29500, "N/m^3")`` enters the solver at its
        non-dimensional value in a model with reference quantities. The
        checks are the stock solver's, so a wrong dimension and a bare number
        on a dimensional velocity are refused with the same messages.

        A component may be symbolic -- a buoyancy :math:`\rho g \alpha (T -
        T_{ref})` is a quantity whose magnitude holds the temperature field --
        and ``non_dimensionalise`` reads its magnitude with ``float``, which a
        field refuses. Its constants are divided by the quantity's scale here
        instead; the fields in it are already model values, which is what
        ``unwrap`` leaves them as.
        """
        converted = []
        for item in value:
            # a raw pint quantity is taken as a uw.quantity is (#1306)
            item = uw.function.quantities.from_raw_pint(item)
            _refuse_a_body_force_of_another_dimension(item)
            _refuse_a_plain_body_force(item, self.Unknowns.u)
            if isinstance(item, uw.function.quantities.UWQuantity):
                magnitude = _symbolic_body_force_in_model_units(item)
                if magnitude is not None:
                    converted.append(magnitude)
                    continue
                # Otherwise the value is a number, and non_dimensionalise reads
                # it (its magnitude may be a 1x1 array, whose single entry is
                # the number).
                nd = uw.non_dimensionalise(item)
                sympified = nd.magnitude if hasattr(nd, "magnitude") else nd
                if hasattr(sympified, "shape") and tuple(sympified.shape) == (1, 1):
                    converted.append(sympified[0, 0])
                else:
                    converted.append(sympified)
            else:
                converted.append(item)
        self._bodyforce = sympy.Matrix(converted).reshape(self.mesh.dim, 1)
        # The stock setter's remaining check: a function applied to a
        # dimensional argument -- sin(pi*x) with x a length -- has no meaning
        # until the argument is divided by a reference, and is refused rather
        # than read as a number.
        from underworld3.function import functions_unit_system as _fus

        _fus._refuse_dimensional_function_argument(
            self._bodyforce, where="'bodyforce'"
        )
        self.is_setup = False


    @property
    def continuity_source(self):
        """Source added to the UW3-native total-pressure row.

        Dimension 1/s: a quantity is checked and converted to model units in a
        model with reference quantities, where a bare number is refused.
        """
        return self._continuity_source

    @continuity_source.setter
    def continuity_source(self, value):
        self._continuity_source = _symbolic_value(value, name="continuity_source")
        self.is_setup = False

    @property
    def darcy_source(self):
        """Source in the fluid-pressure row.

        Dimension 1/s: a quantity is checked and converted to model units in a
        model with reference quantities, where a bare number is refused.
        """
        return self._darcy_source

    @darcy_source.setter
    def darcy_source(self, value):
        self._darcy_source = _symbolic_value(value, name="darcy_source")
        self.is_setup = False

    @property
    def residuals(self):
        """Current pointwise residual pairs, refreshed from stock models."""
        self._update_residuals()
        return self._residual_forms

    def pin_field_at_point(self, field_id=None, value=0.0, at=None, label_name=None,
                           tolerance=None):
        r"""Pin a single scalar dof at the mesh vertex nearest ``at``.

        A field that enters the equations only through its gradient is determined
        only up to an additive constant. Pinning one vertex fixes that level
        without over-constraining the field. Which field carries the null space
        depends on the mode, and the default ``field_id=None`` picks the field
        that removes it. In ``total`` mode the pressures enter momentum only as
        ``grad(p_t + p_f)``. In the algebraically equivalent limit
        ``lambda_inv = 0, e = 0`` (where ``xi_e_inv = xi_inv``) a common shift
        of both pressures is the free mode and a pin on either field fixes it.
        With nonzero ``lambda_inv`` or the ``xi_e_inv - xi_inv`` regularisation
        term the scalar rows already anchor the pressure level, so a pin is an
        extra constraint rather than the gauge fix. The default resolves to
        ``field_id=1``, the solid pressure. In ``compaction`` mode the mass row
        ties the solid pressure
        (compaction pressure ``p_c``) to ``div(u_s)``, so pinning it fixes that
        field alone, while the fluid pressure still enters only through its
        gradient: a constant shift of ``p_f`` alone leaves the system singular.
        The default therefore resolves to ``field_id=2``, the fluid pressure.
        An explicit ``field_id`` keeps its meaning in both modes; pinning
        ``p_c`` in compaction mode is valid when another condition, such as a
        Dirichlet datum on ``p_f``, fixes the fluid-pressure gauge. The pin
        fixes the level, not the factorisation's rank: a direct solve may still
        want a small ``pc_factor_shift_type`` (``test_1204`` uses one).

        This method is collective: it gathers candidate vertices from every rank,
        so it must be called by all of them. Calling it under ``if rank == 0``
        deadlocks.

        A field may be pinned at several vertices: each pin gets its own boundary
        label and its own label value (``1200 + field_id`` for the first pin on
        the field, widening by 1000 for each further pin), so the pins coexist
        instead of overwriting one another. One label carries one condition, so
        a name already on the mesh is refused: the first pin may take the
        default name, and every further vertex of that field needs its own
        ``label_name``.

        Parameters
        ----------
        field_id : int or None, default=None
            Index into the solver's ordered ``fields``. ``None`` selects ``1``
            (``p_t``) in ``total`` mode and ``2`` (``p_f``) in ``compaction``
            mode, the field that carries the null space in that mode. Must be
            an integer; a ``bool`` or a float, even a whole-number one, is
            refused rather than coerced. The chosen field must be a continuous
            scalar field: a discontinuous field's dofs are inside the cells, so
            a vertex label would constrain none of them.
        value : float or SymPy expression, default=0.0
            Value imposed at the pinned vertex. It is checked as a Dirichlet
            value of that field before the label is created, so a quantity must
            be in the field's units.
        at : sequence of float
            Coordinates of the vertex to pin. The nearest vertex is used, so the
            point does not have to coincide exactly with a node. If several
            distinct vertices share those coordinates -- a split-node fault, a
            periodic seam -- the call raises instead of pinning all of them,
            because one pin is one vertex and the alternative is a silently
            over-constrained solve.
        label_name : str, optional
            Boundary label to create. Defaults to ``f"pin_field_{field_id}"``; pass
            a distinct name for every further vertex of the same field.
        tolerance : float, optional
            Maximum distance between ``at`` and a mesh vertex, defaulting to
            ``1e-8`` times the mesh extent. The search is global: the nearest
            vertex is identified collectively and labelled on every rank that
            holds it, so the pin is identical in serial and parallel.

        Returns
        -------
        str
            The boundary label name, so the pin can be removed or inspected later.
        """
        if at is None:
            raise ValueError("pin_field_at_point requires at=(x, y, ...) coordinates")

        if field_id is None:
            field_id = 2 if self.pressure_mode == "compaction" else 1
        if isinstance(field_id, bool) or not isinstance(field_id, (int, numpy.integer)):
            raise ValueError(
                f"field_id must be an integer or None; got {field_id!r}"
            )
        field_id = int(field_id)
        if field_id < 0 or field_id >= self.n_fields:
            raise ValueError(f"field_id {field_id} is outside 0..{self.n_fields - 1}")
        field = self.mixed_fields[field_id]
        if field.num_components != 1:
            raise ValueError("pin_field_at_point applies to scalar fields only")
        if not getattr(field, "continuous", True):
            raise ValueError(
                f"field {field_id} ('{field.name}') is discontinuous: its dofs "
                f"live inside the cells, not on vertices, so a point pin cannot "
                f"constrain it. Constrain it with a Dirichlet boundary instead, "
                f"or pin a continuous field."
            )

        # Pin labels occupy a namespace above the mesh's own boundary values.
        # The first pin on a field keeps 1200 + field_id; further pins on that
        # field step by _PIN_STRIDE, giving 2200 + field_id, 3200 + field_id and
        # so on. The stride exceeds any field_id (checked below), so the slots
        # of different fields never collide, and the first pin's value is
        # unchanged. Free slots are found by scanning the labels already
        # present, not by counting calls, so a pin added through another solver
        # on the same mesh still gets a distinct value.
        _PIN_STRIDE = 1000
        _PIN_BASE = 1200
        if field_id >= _PIN_STRIDE:
            raise ValueError(
                f"field_id {field_id} is outside the pin-label namespace "
                f"(0..{_PIN_STRIDE - 1})"
            )
        name = label_name or f"pin_field_{field_id}"
        # __members__, not iteration: iterating an Enum skips aliases, and a
        # name that shares another member's value would vanish from the enum on
        # the next pin, failing the name lookup used during BC setup
        # (mesh.boundaries[bc.boundary]).
        labels = {
            member_name: member.value
            for member_name, member in self.mesh.boundaries.__members__.items()
        }
        used_values = set(labels.values())
        pin_index = 0
        label_value = _PIN_BASE + field_id
        while label_value in used_values:
            pin_index += 1
            label_value = _PIN_BASE + field_id + _PIN_STRIDE * pin_index
        # A label carries one condition, and a reused one would pin two
        # vertices and impose both values. Refused before the vertex search, so
        # the caller learns of it whichever point they passed.
        if name in labels:
            raise ValueError(
                f"boundary label {name!r} is already on this mesh, so reusing it "
                f"would pin this vertex under the existing condition as well. "
                f"Pass a distinct label_name for each further vertex of the same "
                f"field."
            )

        # The value is checked before the label is created. add_dirichlet_bc
        # below checks it again on the way in, but by then the name would
        # already be on the mesh: a pin refused for a value in the wrong
        # dimension would leave a label that constrains nothing and refuses its
        # own retry as a duplicate. _condition_on_this_rank is not collective
        # and does not need the label to exist, so it raises here with the same
        # message the recorded condition would raise with.
        conds = (value,)
        try:
            self._condition_on_this_rank(field_id, "dirichlet", conds, name)
            refused = None
        except Exception as refusal:        # agreed below and raised on every rank
            refused = refusal
        _refuse_on_every_rank(refused)

        section = self.mesh.dm.getCoordinateSection()
        coordinates = self.mesh.dm.getCoordinatesLocal()
        target = numpy.asarray(at, dtype=float).reshape(-1)
        if target.shape != (self.mesh.dim,):
            raise ValueError(
                f"at must have {self.mesh.dim} components; got {target.shape}"
            )

        # Vertex coordinates are distributed: each rank sees only its own points
        # (owned and ghost). Find the nearest vertex globally, broadcast its
        # coordinates, then label it on EVERY rank that holds it. Labelling on a
        # single rank would miss the residual/Jacobian assembly performed by the
        # rank that owns the adjacent cells.
        from mpi4py import MPI

        comm = uw.mpi.comm
        flat = numpy.asarray(coordinates.array).reshape(-1)
        n_local = flat.size // self.mesh.dim

        # Mesh extent sets the tolerances. Gathered rather than reduced: mpi4py's
        # predefined operators call the Python operator on the objects, and
        # comparing numpy arrays that way raises "truth value is ambiguous".
        if n_local > 0:
            xyz_all = flat[: n_local * self.mesh.dim].reshape(n_local, self.mesh.dim)
            local_low = tuple(float(v) for v in xyz_all.min(axis=0))
            local_high = tuple(float(v) for v in xyz_all.max(axis=0))
        else:
            local_low = tuple(numpy.inf for _ in range(self.mesh.dim))
            local_high = tuple(-numpy.inf for _ in range(self.mesh.dim))
        boxes = comm.allgather((local_low, local_high))
        lows = numpy.array([box[0] for box in boxes], dtype=float)
        highs = numpy.array([box[1] for box in boxes], dtype=float)
        extent = float(numpy.max(highs.max(axis=0) - lows.min(axis=0)))
        if not numpy.isfinite(extent) or extent <= 0.0:
            raise RuntimeError("mesh has zero or undefined extent")
        snap_tolerance = 1.0e-8 * extent if tolerance is None else float(tolerance)

        # Local nearest vertex, then a deterministic global choice. Gathered
        # rather than reduced with MINLOC so that every rank agrees even when a
        # vertex is ghosted on several ranks, where identical distances would
        # make the owning rank ambiguous.
        local_distance = numpy.inf
        local_coordinate = tuple(0.0 for _ in range(self.mesh.dim))
        for point in range(*section.getChart()):
            dof = section.getDof(point)
            offset = section.getOffset(point)
            if dof != self.mesh.dim:
                continue
            xyz = coordinates.array[offset : offset + dof]
            distance = float(numpy.sum((xyz - target) ** 2))
            if distance < local_distance:
                local_distance = distance
                local_coordinate = tuple(float(v) for v in xyz)

        candidates = comm.allgather((float(local_distance), local_coordinate))
        global_distance, target_coordinate = min(
            candidates, key=lambda candidate: (candidate[0], candidate[1])
        )
        if not numpy.isfinite(global_distance):
            raise RuntimeError("no mesh vertex found on any rank")
        if numpy.sqrt(global_distance) > snap_tolerance:
            raise ValueError(
                f"no mesh vertex within {snap_tolerance:g} of at={tuple(target)}; "
                f"nearest vertex is {numpy.sqrt(global_distance):g} away"
            )

        # One pin means one vertex. A split-node fault or a periodic seam leaves
        # two distinct vertices at the same coordinates, and labelling by
        # coordinate alone constrained both of them -- more dofs than the caller
        # asked for, with nothing in the answer to show it.
        #
        # A vertex is held by every rank that shares it, so the matches are
        # counted once each: a ghost is the same vertex as its owner's, and the
        # owner's rank counts it. Counting every local match and reducing with
        # MAX missed the case where the two copies sit on different ranks, each
        # holding one, which is the case a fault across a partition boundary
        # makes. The point SF says which local points are ghosts.
        match_tolerance = 1.0e-10 * extent
        # A serial DM has no ghosts, so there is nothing to filter; and its
        # empty point SF has no graph to read (petsc4py sizes the arrays from
        # the -1 that an empty SF reports).
        ghosts = set()
        if uw.mpi.size > 1:
            ghosts = set(int(point) for point in self.mesh.dm.getPointSF().getGraph()[1])
        matching_points = []
        owned_matches = 0
        for point in range(*section.getChart()):
            dof = section.getDof(point)
            offset = section.getOffset(point)
            if dof != self.mesh.dim:
                continue
            xyz = coordinates.array[offset : offset + dof]
            if numpy.allclose(xyz, target_coordinate, rtol=0.0, atol=match_tolerance):
                matching_points.append(point)
                if point not in ghosts:
                    owned_matches += 1
        distinct_vertices = comm.allreduce(int(owned_matches), op=MPI.SUM)
        if distinct_vertices > 1:
            raise ValueError(
                f"at={tuple(target)} coincides with {distinct_vertices} distinct vertices "
                f"(a split-node fault or a periodic seam); a point pin cannot choose "
                f"between them. Pin a vertex away from the seam, or constrain the "
                f"field with a Dirichlet boundary instead."
            )

        # The label is created only now that a vertex has been chosen and its
        # value accepted: a call that raises above -- no vertex in tolerance, a
        # coincidence, a value in the wrong dimension -- must leave the namespace
        # as it found it, or a name reserved for a pin that was never made would
        # refuse the next call that asks for it.
        labels[name] = label_value
        self.mesh.boundaries = Enum("Boundaries", labels)
        self.mesh.dm.createLabel(name)

        # Label the vertex on every rank that holds it, owned or ghost: assembly
        # runs on the rank owning the adjacent cells, which need not own the point.
        # The matches were collected above, against the coordinate of a vertex
        # that this rank or another holds, so this list is never empty: the
        # sample is a vertex's own coordinate, and its owner scans it too.
        for point in matching_points:
            self.mesh.dm.setLabelValue(name, point, label_value)
        self.add_dirichlet_bc(conds, name, field_id=field_id)
        self.is_setup = False
        return name

    @property
    def solver_preset(self):
        """Named linear-solver and fieldsplit preconditioner preset.

        Unlike an opaque ``"default"`` alias, this attribute always returns the
        explicit active preset name (defaulting to ``"mumps"``). Supported values:

        - ``"mumps"`` *(initial default)*: Monolithic direct LU via MUMPS
          (``preonly`` + ``lu``). The only tested preset that converges reliably
          across every regime: manufactured solutions down to
          :math:`\\phi \\ge 10^{-14}`, wet--dry compaction columns, and nonlinear
          Drucker--Prager viscoplastic yielding at both :math:`\\phi = 10^{-2}`
          and :math:`10^{-4}` in both ``total`` and ``compaction`` modes.
        - ``"phys_schur_mumps"``: Physics-split 1
          (``[(u_s, p_solid) | p_f]``, upper Schur ``"a11"``, MUMPS blocks).
          Preferred semi-direct scalable choice for ``total`` mode at low
          porosity (:math:`\\phi \\ge 10^{-13}` MMS) and low-porosity
          plasticity (:math:`\\phi = 10^{-4}`), though outer ``a11`` Schur
          iterations degrade in ``compaction`` mode at moderate/low porosity.
        - ``"phys_mult_a11"``: Physics-split 1 multiplicative with nested Stokes
          Schur (``"a11"``, GAMG on ``u_s``/``p_f``, ``bjacobi``/ILU on
          ``p_solid``). Recommended **fully iterative** preset for
          viscoplastic flow (the only fully iterative preset tested to converge
          the Drucker--Prager notch at :math:`\\phi = 10^{-2}` in both
          modes) and ``total``-mode problems down to :math:`\\phi = 10^{-14}`,
          failing below :math:`\\phi = 10^{-4}` in ``compaction`` mode.
        - ``"vel_schur_a11_mumps"``: Velocity-Schur Split 2
          (``[u_s | (p_solid, p_f)]``, upper Schur ``"a11"``, MUMPS blocks plus
          automatic ``(1, 2)`` cross-block preconditioning in ``compaction``
          mode). Fastest semi-direct solver across both pressure modes on
          moderate-:math:`\\phi` plasticity (:math:`\\phi = 10^{-2}`) and
          smooth low-:math:`\\phi` compaction flows (:math:`\\phi \\ge 10^{-13}`),
          stalling at :math:`\\phi = 10^{-4}` plasticity.
        - ``"vel_schur_a11"``: Velocity-Schur Split 2 fully iterative (GAMG on
          ``u_s`` and ``p_f``, nested ``selfp`` Schur + ILU on
          ``(p_solid, p_f)``). Recommended **fully iterative** preset for
          low-:math:`\\phi` linear/viscous ``compaction`` flows (reaches
          :math:`\\phi = 10^{-12}` in both modes), but unsuitable for sharp
          viscoplastic viscosity contrasts.
        - ``"gmres_ilu"``: Unsplit monolithic ``gmres`` + per-block ``ilu``; plain
          ``pc_type=ilu`` is serial-only, so the block form runs at any rank.

        Three of these factorise through MUMPS, and MUMPS can only solve a
        distributed matrix when it was built with MPI. A PETSc configured with
        ``--download-mumps`` can still produce a sequential MUMPS while
        reporting ``PETSC_HAVE_MUMPS``; against a distributed matrix that build
        corrupts memory inside the solver instead of raising. Above one rank,
        either confirm the build or choose ``phys_mult_a11`` or
        ``vel_schur_a11``, the two presets with no third-party direct solver
        inside.

        Unless :attr:`saddle_preconditioner` is explicitly set by the user, the
        four ``fieldsplit`` ``"a11"`` presets automatically supply
        ``1 / self.solid_model.viscosity`` for the Schur preconditioner blocks.

        These six were measured on this coupling -- the 2-D manufactured
        solution and the Drucker--Prager notch, in both pressure modes. They are
        not a mixed-field recipe: another set of rows needs its own benchmark
        before a preset is recommended for it, and the saddle term is there
        because this system's pressure block is a mass matrix, not because every
        mixed system wants one.
        """
        return self._solver_preset

    def _set_preset_option(self, key, value):
        self.petsc_options[key] = value
        self._preset_managed_keys.add(key)

    def _apply_gamg_preset(self, prefix, threshold=0.01):
        bundle = multigrid_options.gamg_bundle(block_size=1)
        # ``apply`` writes the settings and also clears the keys a sibling
        # bundle owns, which would otherwise survive the switch and be read
        # back by setFromOptions (#468). The preset owns every key under its
        # own split prefixes, so the user-ownership check is not consulted.
        bundle.apply(self.petsc_options, prefix)
        self._preset_managed_keys.update(
            f"{prefix}{key}" for key in (*bundle.settings, *bundle.stale)
        )
        if threshold is not None:
            self._set_preset_option(f"{prefix}pc_gamg_threshold", float(threshold))

    def _set_mumps_block(self, prefix):
        self._set_preset_option(f"{prefix}ksp_type", "preonly")
        self._set_preset_option(f"{prefix}pc_type", "lu")
        self._set_preset_option(f"{prefix}pc_factor_mat_solver_type", "mumps")

    def _split_prefix(self, fields, position):
        """PETSc option prefix for one field split.

        PETSc names a split after its only field's DM name, or after its
        position when the split holds more than one field.
        """
        name = self._field_names[fields[0]] if len(fields) == 1 else str(position)
        return f"fieldsplit_{name}_"

    @solver_preset.setter
    def solver_preset(self, value):
        if value not in self.SOLVER_PRESETS:
            raise ValueError(
                f"solver_preset must be one of {self.SOLVER_PRESETS}; got {value!r}"
            )
        opts = self.petsc_options
        for old_key in self._preset_managed_keys:
            opts.delValue(old_key)
        self._preset_managed_keys.clear()
        self._solver_preset = value

        if value == "mumps":
            self._set_mumps_block("")
            self.is_setup = False
            return

        ksp_rtol = 1.0e-6
        ksp_max_it = 1200
        self._set_preset_option("ksp_rtol", ksp_rtol)
        self._set_preset_option("ksp_atol", ksp_rtol * 1.0e-3)
        self._set_preset_option("ksp_max_it", ksp_max_it)
        self._set_preset_option("ksp_gmres_restart", min(ksp_max_it, 200))
        self._set_preset_option("ksp_norm_type", "unpreconditioned")

        if value == "gmres_ilu":
            self._set_preset_option("ksp_type", "gmres")
            self._set_preset_option("pc_type", "bjacobi")
            self._set_preset_option("sub_pc_type", "ilu")
            self.is_setup = False
            return

        self._set_preset_option("ksp_type", "fgmres")
        self._set_preset_option("pc_type", "fieldsplit")
        self._set_preset_option("pc_fieldsplit_diag_use_amat", None)
        self._set_preset_option("pc_fieldsplit_off_diag_use_amat", None)

        if value in ("phys_schur_mumps", "phys_mult_a11"):
            self._set_preset_option("pc_fieldsplit_0_fields", "0,1")
            self._set_preset_option("pc_fieldsplit_1_fields", "2")
            physics = self._split_prefix((0, 1), 0)
            fluid = self._split_prefix((2,), 1)
            if value == "phys_schur_mumps":
                self._set_preset_option("pc_fieldsplit_type", "schur")
                self._set_preset_option("pc_fieldsplit_schur_fact_type", "upper")
                self._set_preset_option("pc_fieldsplit_schur_precondition", "a11")
                self._set_mumps_block(physics)
                self._set_mumps_block(fluid)
            else:
                self._set_preset_option("pc_fieldsplit_type", "multiplicative")
                self._set_preset_option(f"{physics}ksp_type", "fgmres")
                self._set_preset_option(f"{physics}ksp_rtol", 1.0e-1)
                self._set_preset_option(f"{physics}ksp_max_it", 10)
                self._set_preset_option(f"{physics}pc_type", "fieldsplit")
                self._set_preset_option(f"{physics}pc_fieldsplit_type", "schur")
                self._set_preset_option(f"{physics}pc_fieldsplit_schur_fact_type", "upper")
                self._set_preset_option(f"{physics}pc_fieldsplit_schur_precondition", "a11")
                self._set_preset_option(f"{physics}pc_fieldsplit_diag_use_amat", None)
                self._set_preset_option(f"{physics}pc_fieldsplit_off_diag_use_amat", None)
                self._set_preset_option(f"{physics}pc_fieldsplit_0_fields", "0")
                self._set_preset_option(f"{physics}pc_fieldsplit_1_fields", "1")
                # The nested splits inside the physics block are single-field,
                # so their prefixes come from the DM field names.
                physics_velocity = physics + self._split_prefix((0,), 0)
                physics_solid_pressure = physics + self._split_prefix((1,), 1)
                self._apply_gamg_preset(physics_velocity)
                self._set_preset_option(f"{physics_velocity}ksp_type", "preonly")
                self._set_preset_option(f"{physics_solid_pressure}ksp_type", "preonly")
                self._set_preset_option(f"{physics_solid_pressure}pc_type", "bjacobi")
                self._set_preset_option(f"{physics_solid_pressure}sub_pc_type", "ilu")
                self._apply_gamg_preset(fluid)
                self._set_preset_option(f"{fluid}ksp_type", "preonly")
        else:
            self._set_preset_option("pc_fieldsplit_0_fields", "0")
            self._set_preset_option("pc_fieldsplit_1_fields", "1,2")
            velocity = self._split_prefix((0,), 0)
            pressure_pair = self._split_prefix((1, 2), 1)
            self._set_preset_option("pc_fieldsplit_type", "schur")
            self._set_preset_option("pc_fieldsplit_schur_fact_type", "upper")
            self._set_preset_option("pc_fieldsplit_schur_precondition", "a11")
            if value == "vel_schur_a11_mumps":
                self._set_mumps_block(velocity)
                self._set_mumps_block(pressure_pair)
            else:
                self._apply_gamg_preset(velocity)
                self._set_preset_option(f"{velocity}ksp_type", "preonly")
                nested = pressure_pair + self._split_prefix((1,), 1)
                nested_fluid = pressure_pair + self._split_prefix((2,), 2)
                self._set_preset_option(f"{pressure_pair}ksp_type", "preonly")
                self._set_preset_option(f"{pressure_pair}pc_type", "fieldsplit")
                self._set_preset_option(f"{pressure_pair}pc_fieldsplit_type", "schur")
                self._set_preset_option(f"{pressure_pair}pc_fieldsplit_schur_fact_type", "upper")
                self._set_preset_option(f"{pressure_pair}pc_fieldsplit_schur_precondition", "selfp")
                self._set_preset_option(f"{pressure_pair}pc_fieldsplit_0_fields", "0")
                self._set_preset_option(f"{pressure_pair}pc_fieldsplit_1_fields", "1")
                self._set_preset_option(f"{nested}ksp_type", "preonly")
                self._set_preset_option(f"{nested}pc_type", "bjacobi")
                self._set_preset_option(f"{nested}sub_pc_type", "ilu")
                self._apply_gamg_preset(nested_fluid)
                self._set_preset_option(f"{nested_fluid}ksp_type", "preonly")
        self.is_setup = False

    def _effective_saddle_preconditioner(self):
        if self._saddle_preconditioner_explicit:
            return self._saddle_preconditioner
        if self._solver_preset in self._A11_FIELDSPLIT_PRESETS and self.solid_model is not None:
            return sympy.Integer(1) / self.solid_model.viscosity
        return None

    @property
    def saddle_preconditioner(self):
        """Symbolic approximation added to the solid pressure ``(1, 1)`` preconditioner block.

        When set (for example ``1 / visc_eff``), ``Pmat`` adds this term to
        block ``(1, 1)`` while keeping ``Amat`` unchanged (and also adds it to
        block ``(1, 2)`` in ``compaction`` mode under Split 2). Monolithic
        ``lu`` and ``cholesky`` solves ignore this override so direct solvers
        always factorize the exact Jacobian. With ``fieldsplit`` Schur
        preconditioning (``pc_fieldsplit_schur_precondition = "a11"``), enable
        ``pc_fieldsplit_diag_use_amat`` and ``pc_fieldsplit_off_diag_use_amat``
        on every split enclosing field ``1``. When using one of the ``fieldsplit``
        entries of :attr:`solver_preset` without setting this property
        explicitly, ``1 / self.solid_model.viscosity`` is supplied
        automatically.

        This getter returns the value in force, so the automatically supplied
        ``1 / self.solid_model.viscosity`` is visible here rather than ``None``.
        Assigning ``None`` disables the term for the life of the solver: the
        attribute stays explicit, so getting it back means assigning an
        expression, and ``self.solid_model.viscosity**-1`` restores what the
        preset supplied.
        """
        return self._effective_saddle_preconditioner()

    @saddle_preconditioner.setter
    def saddle_preconditioner(self, value):
        self._saddle_preconditioner_explicit = True
        self._saddle_preconditioner = None if value is None else sympy.sympify(value)
        self.is_setup = False

    def _preconditioner_mode_active(self):
        if self._effective_saddle_preconditioner() is None:
            return False
        pc_type = self.petsc_options.getAll().get("pc_type")
        return pc_type not in ("lu", "cholesky")

    def _saddle_cross_active(self):
        if not self._preconditioner_mode_active() or self.pressure_mode != "compaction":
            return False
        opts = self.petsc_options.getAll()
        return (
            opts.get("pc_type") == "fieldsplit"
            and opts.get("pc_fieldsplit_1_fields", "").replace(" ", "") == "1,2"
        )

    def _update_preconditioner_blocks(self):
        saddle = self._effective_saddle_preconditioner()
        if not self._preconditioner_mode_active() or self._residual_forms is None:
            self._preconditioner_overrides = {}
            return
        g0, g1, g2, g3 = self._jacobian_block(1, 1)
        pc_g0 = sympy.Matrix([[g0[0, 0] + saddle]])
        overrides = {(1, 1): (pc_g0, g1, g2, g3)}
        if self._saddle_cross_active():
            c0, c1, c2, c3 = self._jacobian_block(1, 2)
            pc_c0 = sympy.Matrix([[c0[0, 0] + saddle]])
            overrides[(1, 2)] = (pc_c0, c1, c2, c3)
        self._preconditioner_overrides = overrides

    def _update_residuals(self):
        if self.solid_model is None or self.fluid_model is None:
            self._residual_forms = None
            self._preconditioner_overrides = {}
            return

        dim = self.mesh.dim
        p_t = self.p_t.sym[0]
        p_f = self.p_f.sym[0]
        grad_u_s = sympy.Matrix(self.Unknowns.L)
        div_u_s = sympy.trace(grad_u_s)

        momentum_f0 = -sympy.Matrix(self.bodyforce).reshape(dim, 1)
        # Two viscosities, and they are different for the transverse-isotropic
        # models: `.viscosity` is the fault-plane shear value (eta_1, yield
        # clipped), while the volumetric term of the stress needs the bulk
        # viscosity eta_0. `.divergence_viscosity` reports the latter, and the
        # two agree for every isotropic model.
        eta_div = self.solid_model.divergence_viscosity
        if self.pressure_mode == "total":
            momentum_f1 = (
                self.solid_model.flux.T
                - p_t * sympy.eye(dim)
                - self.c * eta_div * div_u_s * sympy.eye(dim)
            )
            continuity_f0 = (
                div_u_s
                + (self.xi_inv + self.lambda_inv) * p_t
                - self.xi_inv * p_f
                + self.continuity_source
            )
            darcy_f0 = (
                -self.xi_inv * p_t
                + self.xi_e_inv * p_f
                + self.darcy_source
            )
        else:
            momentum_f1 = (
                self.solid_model.flux.T
                - self.c * eta_div * div_u_s * sympy.eye(dim)
                - (p_t + p_f) * sympy.eye(dim)
            )
            continuity_f0 = (
                div_u_s + self.xi_inv * p_t + self.continuity_source
            )
            darcy_f0 = -self.xi_inv * p_t + self.darcy_source
        darcy_f1 = self.fluid_model.flux.T
        self._residual_forms = (
            (momentum_f0, momentum_f1),
            (sympy.Matrix([continuity_f0]), sympy.zeros(1, dim)),
            (sympy.Matrix([darcy_f0]), sympy.Matrix(darcy_f1)),
        )
        self._row_residuals = tuple(
            self._normalise_residual_pair(row, residual)
            for row, residual in enumerate(self._residual_forms)
        )
        self._update_preconditioner_blocks()

    def _setup_pointwise_functions(self, verbose=False, debug=False, debug_name=None):
        self._update_residuals()
        self.is_setup = False
        super()._setup_pointwise_functions(
            verbose=verbose, debug=debug, debug_name=debug_name
        )

    def _stress_history_active(self):
        """Whether a stress history is carried on this solve."""
        return self.Unknowns.DFDt is not None and getattr(
            self.solid_model, "requires_stress_history", False
        )

    def _stress_history_record(self, constitutive_model):
        """The memory stress the momentum row carries, in the history encoding.

        The momentum row subtracts ``c * eta_div * div(u_s) * I`` from the
        constitutive flux, so the history commits the memory part of that
        corrected stress: a model that separates a solvent keeps it out of the
        history, as :attr:`history_flux` requires. If the uncorrected flux
        were committed the volumetric stress would never relax and steady
        creep would depend on the elastic modulus.
        """
        flux = getattr(constitutive_model, "history_flux", None)
        if flux is None:
            flux = constitutive_model.flux
        # Same divergence expression as the momentum row in _update_residuals;
        # the two must stay in step.
        div_u_s = sympy.trace(sympy.Matrix(self.Unknowns.L))
        corrected = flux - (
            self.c
            * constitutive_model.divergence_viscosity
            * div_u_s
            * sympy.eye(self.mesh.dim)
        )
        return _history_record(constitutive_model, flux=corrected)

    def _before_snes_solve(self, verbose=False):
        """Advance the stress history to the state the momentum solve reads."""
        if not self._stress_history_active():
            return
        self._stress_history_advance(
            self._stress_history_timestep,
            verbose=verbose,
            evalf=self._stress_history_evalf,
        )
        # The advance refreshes the model's BDF coefficients. This hook runs
        # before the solve's _update_constants(record=True), so the refreshed
        # coefficients are pushed to the DS here before the auxiliary vector
        # is repacked and the solve runs; _update_constants(record=True) then
        # records the solve and pushes the same constants again. The push here
        # keeps the DS current at the order the history just advanced to.
        self._update_constants(record=False)

    def solve(
        self,
        zero_init_guess=None,
        *,
        timestep=None,
        verbose=False,
        debug=False,
        debug_name=None,
        divergence_retries=0,
        evalf=False,
    ):
        """Solve the coupled fields, then project the physical Darcy velocity.

        Every argument after ``zero_init_guess`` is keyword-only. ``timestep``
        sits second in the documented order, so a positional second argument --
        read as ``verbose`` by the generation of callers before ``timestep``
        existed -- would now step the model by 1.0. It is refused instead:
        ``solve(zero_init_guess, timestep=...)`` is the only way to give it.

        Parameters
        ----------
        zero_init_guess : bool, optional
            Start the SNES iterate from zero instead of the current fields.
            Defaults to the solver's own setting; see
            :meth:`SNES_MixedField.solve`.
        timestep : float, optional keyword
            The Maxwell timestep, and the interval the stress history is
            transported over. Required when the solid model carries a stress
            history; accepted and ignored otherwise.
        verbose, debug, debug_name, divergence_retries
            As for :meth:`SNES_MixedField.solve`. Keyword only.
        evalf : bool, default=False, keyword
            Force numerical evaluation during the history update.
        """
        if (
            self._preconditioner_mode_active() != ((1, 1) in self._preconditioner_overrides)
            or self._saddle_cross_active() != ((1, 2) in self._preconditioner_overrides)
        ):
            self.is_setup = False
        has_history = self._stress_history_active()
        if has_history:
            if timestep is None:
                raise ValueError(
                    "pass timestep=... : the solid model carries a viscoelastic "
                    "stress history, so the solve has to know the step it advances by."
                )
            self._stress_history_timestep = timestep
            self._stress_history_evalf = evalf
            self._stress_history_prepare(timestep)
        super().solve(
            zero_init_guess=zero_init_guess,
            verbose=verbose,
            debug=debug,
            debug_name=debug_name,
            divergence_retries=divergence_retries,
        )
        self._v_projector.uw_function = -self.darcy_flux
        self._v_projector.solve(zero_init_guess)
        if has_history:
            self._stress_history_post_solve(
                timestep, verbose=verbose, evalf=self._stress_history_evalf
            )
