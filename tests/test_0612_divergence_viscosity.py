r"""The viscosity a divergence correction applies is the bulk one, :math:`\eta_0`.

A Stokes--Darcy momentum row adds :math:`-c\,\eta_{\mathrm{div}}\,(\nabla\cdot
u)\,\boldsymbol{I}`, the volumetric part of the stress. For the isotropic models
the coefficient is the viscosity the model reports. The transverse-isotropic
models are different: their ``.viscosity`` is the fault-plane shear viscosity
:math:`\eta_1`, which scales only the shear on the weak plane, and the
volumetric term belongs to the bulk viscosity :math:`\eta_0`. Using
:math:`\eta_1` there would make the correction depend on how weak the fault
plane is.

Every baseline below is a number the model was given: :math:`\eta_0 = 6`,
:math:`\eta_1 = 2`, and an ETD coefficient :math:`\varphi = 1/4` whose factor
:math:`1-\varphi = 3/4` gives :math:`9/2`.
"""
import pytest
import sympy

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]

ETA_0 = sympy.Integer(6)
ETA_1 = sympy.Integer(2)
PHI = sympy.Rational(1, 4)


def _model(model_class, parameters, **constructor_keywords):
    """A model on a solver's unknown set, with the given parameters set.

    A model needs an ``UnknownSet`` and a mesh to build its tensor, and a
    ``Stokes`` solver is the cheapest place the suite gets both. Nothing is
    solved.
    """
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(2, 2), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), qdegree=3
    )
    stokes = uw.systems.Stokes(mesh)
    model = model_class(stokes.Unknowns, **constructor_keywords)
    stokes.constitutive_model = model
    for name, value in parameters.items():
        setattr(model.Parameters, name, value)
    return model


def _etd_coefficient(model, phi):
    """Set the ETD :math:`\\varphi` coefficient the history would advance.

    The coefficients are the model's own atoms, refreshed from its Maxwell time
    when a step's history is prepared; a model that has never been stepped
    holds the viscous limit :math:`\\varphi = 0`, which would leave the factor
    untested. The atom keeps its symbol, so the expression stays the one a solve
    would assemble.
    """
    model._exp_coeffs[1].sym = phi


def _number(expression, model):
    """``expression`` with the model's parameter atoms replaced by their values."""
    parameters = (model.Parameters.shear_viscosity_0,)
    if hasattr(model.Parameters, "shear_viscosity_1"):
        parameters += (model.Parameters.shear_viscosity_1,)
    replacements = {parameter: parameter.sym for parameter in parameters}
    if hasattr(model, "_exp_phi"):
        replacements[model._exp_phi] = model._exp_phi.sym
    return sympy.simplify(sympy.sympify(expression).xreplace(replacements))


def test_a_viscous_model_reports_one_viscosity_for_both_terms():
    model = _model(
        uw.constitutive_models.ViscousFlowModel, {"shear_viscosity_0": ETA_0}
    )
    assert _number(model.divergence_viscosity, model) == ETA_0
    assert sympy.simplify(model.divergence_viscosity - model.viscosity) == 0


def test_a_viscoelastic_plastic_model_reports_its_effective_viscosity():
    """Yield clips one viscosity, and the divergence term takes the same one."""
    model = _model(
        uw.constitutive_models.ViscoElasticPlasticFlowModel,
        {"shear_viscosity_0": ETA_0, "shear_modulus": sympy.Integer(10)},
    )
    assert _number(model.divergence_viscosity, model) == ETA_0
    assert sympy.simplify(model.divergence_viscosity - model.viscosity) == 0


def test_an_etd_integrator_carries_the_time_factor_in_the_divergence_viscosity():
    r"""Under ETD the stress keeps :math:`1-\varphi` in the strain rate.

    The divergence correction is part of that stress, so its coefficient is
    scaled by the same factor: :math:`(1-1/4)\times 6 = 9/2`. The model's
    ``.viscosity`` is the un-scaled parameter and stays at 6.
    """
    model = _model(
        uw.constitutive_models.ViscoElasticPlasticFlowModel,
        {"shear_viscosity_0": ETA_0, "shear_modulus": sympy.Integer(10)},
        integrator="etd",
    )
    _etd_coefficient(model, PHI)
    assert _number(model.viscosity, model) == ETA_0
    assert _number(model.divergence_viscosity, model) == sympy.Rational(9, 2)


def test_a_transverse_isotropic_model_reports_its_bulk_viscosity():
    model = _model(
        uw.constitutive_models.TransverseIsotropicFlowModel,
        {
            "shear_viscosity_0": ETA_0,
            "shear_viscosity_1": ETA_1,
            "director": sympy.Matrix([1, 0]),
        },
    )
    assert _number(model.divergence_viscosity, model) == ETA_0


def test_a_transverse_isotropic_vep_model_reports_the_bulk_not_the_shear_viscosity():
    r"""``.viscosity`` is :math:`\eta_1` here, and the divergence term needs
    :math:`\eta_0`.

    With no timestep the model sits in the viscous limit, where BDF's
    :math:`\eta_0` is the parameter itself, so the two properties are the two
    numbers the model was given: 6 and 2.
    """
    model = _model(
        uw.constitutive_models.TransverseIsotropicVEPFlowModel,
        {
            "shear_viscosity_0": ETA_0,
            "shear_viscosity_1": ETA_1,
            "shear_modulus": sympy.Integer(10),
            "director": sympy.Matrix([1, 0]),
        },
    )
    eta_0_tensor, _ = model._eta_for_tensor("bdf", apply_yield=False)
    assert _number(eta_0_tensor, model) == ETA_0
    assert _number(model.divergence_viscosity, model) == ETA_0
    assert _number(model.viscosity, model) == ETA_1
    assert sympy.simplify(model.divergence_viscosity - eta_0_tensor) == 0


def test_a_transverse_isotropic_vep_model_scales_the_bulk_viscosity_under_etd():
    r"""ETD scales :math:`\eta_0` by :math:`1-\varphi`, and :math:`\eta_1` is
    not involved: :math:`(1-1/4)\times 6 = 9/2` against ``.viscosity`` of 2."""
    model = _model(
        uw.constitutive_models.TransverseIsotropicVEPFlowModel,
        {
            "shear_viscosity_0": ETA_0,
            "shear_viscosity_1": ETA_1,
            "shear_modulus": sympy.Integer(10),
            "director": sympy.Matrix([1, 0]),
        },
        integrator="etd",
    )
    _etd_coefficient(model, PHI)
    assert _number(model.divergence_viscosity, model) == sympy.Rational(9, 2)
    assert _number(model.viscosity, model) == ETA_1
