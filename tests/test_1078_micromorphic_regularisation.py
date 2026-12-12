"""Micromorphic yield-law regularisation as a constitutive option.

``cm.Parameters.plastic_regularisation = Micromorphic(length, modulus)`` gives the
yield law a length scale through a field chi solved with the flow. The model asks for
the field; the solver registers it as a coupled field before set-up. These tests hold
the option to the hand-built formulation it replaces (``add_coupled_field`` plus the
shift written into the yield stress), to round-off.
"""
import numpy as np
import pytest
import sympy

import underworld3 as uw
from underworld3.constitutive_models import Micromorphic

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b]

ELL = 0.1


RESIDUAL_STRENGTH = 0.1     # the stated floor of a yield stress that reads a field,
                            # or that the Micromorphic shift can lower (#759)


def _probe():
    g = np.linspace(0.05, 0.95, 7)
    return np.array([[2 * a, b] for a in g for b in g])


def _shear_box():
    mesh = uw.meshing.UnstructuredSimplexBox(
        minCoords=(0.0, 0.0), maxCoords=(2.0, 1.0), cellSize=1.0 / 12, qdegree=3)
    stokes = uw.systems.Stokes(mesh)
    stokes.add_dirichlet_bc((1.0, 0.0), "Top")
    stokes.add_dirichlet_bc((0.0, 0.0), "Bottom")
    x, y = mesh.X
    # a weak spot at the base seeds a band
    tau0 = 0.6 + 0.4 * sympy.exp(-((x - 1) ** 2 + y ** 2) / 0.02)
    return mesh, stokes, tau0


def _solve(stokes):
    stokes.consistent_jacobian = True
    stokes.petsc_options["snes_rtol"] = 1.0e-10
    stokes.solve()
    assert stokes.snes.getConvergedReason() > 0
    return np.asarray(uw.function.global_evaluate(stokes.Unknowns.u.sym, _probe()))


def test_option_reproduces_the_hand_built_formulation():
    # hand-built: the field, its equation and the shift written by the user
    mesh, stokes, tau0 = _shear_box()
    stokes.constitutive_model = uw.constitutive_models.ViscoPlasticFlowModel
    cm = stokes.constitutive_model
    cm.Parameters.shear_viscosity_0 = 1.0
    chi = uw.discretisation.MeshVariable("chi_hand", mesh, 1, degree=1)
    e = cm._strainrate_inv_II
    H = 0.1 * cm.Parameters.shear_viscosity_0
    stokes.add_coupled_field(
        chi, F0=H * (chi.sym[0] - e),
        F1=H * ELL ** 2 * chi.sym.jacobian(mesh.CoordinateSystem.N))
    cm.Parameters.yield_stress = tau0 + H * (e - chi.sym[0])
    # a yield stress that reads a field states its residual strength (#759); the
    # option below is given the same floor, so the two laws are the same
    cm.Parameters.yield_stress_min = RESIDUAL_STRENGTH
    u_hand = _solve(stokes)
    its_hand = stokes.snes.getIterationNumber()
    chi_hand = np.asarray(uw.function.global_evaluate(chi.sym, _probe()))

    # the option: the default modulus is 0.1 x shear_viscosity_0
    mesh, stokes, tau0 = _shear_box()
    stokes.constitutive_model = uw.constitutive_models.ViscoPlasticFlowModel
    cm = stokes.constitutive_model
    cm.Parameters.shear_viscosity_0 = 1.0
    cm.Parameters.yield_stress = tau0
    cm.Parameters.yield_stress_min = RESIDUAL_STRENGTH
    reg = Micromorphic(length=ELL)
    cm.Parameters.plastic_regularisation = reg
    u_opt = _solve(stokes)
    chi_opt = np.asarray(uw.function.global_evaluate(reg.chi.sym, _probe()))

    assert [c.field for c in stokes._coupled_fields] == [reg.chi]
    assert np.abs(chi_hand).max() > 0.1                 # chi is driven
    assert np.abs(u_opt - u_hand).max() < 1.0e-12 * np.abs(u_hand).max()
    assert np.abs(chi_opt - chi_hand).max() < 1.0e-12 * np.abs(chi_hand).max()
    assert stokes.snes.getIterationNumber() == its_hand


def test_no_regularisation_adds_no_field():
    mesh, stokes, tau0 = _shear_box()
    stokes.constitutive_model = uw.constitutive_models.ViscoPlasticFlowModel
    stokes.constitutive_model.Parameters.yield_stress = tau0
    assert stokes.constitutive_model.Parameters.plastic_regularisation is None
    stokes._register_model_coupled_fields()
    assert stokes._coupled_fields == []


def test_a_stated_modulus_and_the_refusals():
    mesh, stokes, tau0 = _shear_box()
    stokes.constitutive_model = uw.constitutive_models.ViscoPlasticFlowModel
    cm = stokes.constitutive_model
    cm.Parameters.yield_stress = tau0
    cm.Parameters.yield_stress_min = RESIDUAL_STRENGTH
    reg = Micromorphic(length=ELL, modulus=0.5)
    cm.Parameters.plastic_regularisation = reg
    assert float(sympy.sympify(reg.modulus.sym)) == 0.5

    # one object per model: chi belongs to its model
    other = uw.constitutive_models.ViscoPlasticFlowModel(stokes.Unknowns)
    with pytest.raises(ValueError, match="already belongs"):
        other.Parameters.plastic_regularisation = reg
    with pytest.raises(TypeError, match="Micromorphic"):
        cm.Parameters.plastic_regularisation = 0.1

    # coupled problems are Newton only
    stokes.consistent_jacobian = False
    with pytest.raises(ValueError, match="consistent"):
        stokes.solve()


def test_the_default_modulus_is_a_constant():
    # The default H is 0.1 x shear_viscosity_0 only when that viscosity is a constant;
    # a viscosity that reads a field or a coordinate gives no single default, so the
    # model refuses it and names the parameter, rather than letting H vary in space.
    mesh, stokes, tau0 = _shear_box()
    x, y = mesh.X
    damage = uw.discretisation.MeshVariable("damage_1078", mesh, 1, degree=1)

    def model(eta, modulus=None):
        cm = uw.constitutive_models.ViscoPlasticFlowModel(stokes.Unknowns)
        cm.Parameters.shear_viscosity_0 = eta
        cm.Parameters.yield_stress = tau0
        cm.Parameters.yield_stress_min = RESIDUAL_STRENGTH
        reg = Micromorphic(length=ELL, modulus=modulus)
        cm.Parameters.plastic_regularisation = reg
        return cm, reg

    # a constant viscosity: H = 0.1 eta
    cm, reg = model(3.0)
    from underworld3.function.expressions import unwrap
    assert float(sympy.sympify(unwrap(reg.modulus))) == pytest.approx(0.3, rel=1e-15)

    # a viscosity that reads a field, the coordinates or the model time, with the
    # default modulus
    # (model time counts: its value is a number, but H would change at every step)
    for eta in (1.0 + damage.sym[0], 1.0 + 10 * y, 1.0 + mesh.t):
        cm, reg = model(eta)
        with pytest.raises(ValueError, match=r"modulus=uw\.quantity\(.*Pa\*s"):
            reg.modulus
        with pytest.raises(ValueError, match="modulus"):
            cm._coupled_field_requests()

    # the same viscosity with a stated modulus is accepted
    cm, reg = model(1.0 + damage.sym[0], modulus=0.5)
    assert float(sympy.sympify(unwrap(reg.modulus))) == 0.5
    (field, F0, F1), = cm._coupled_field_requests()
    assert field is reg.chi


def _flux_has(cm, symbol):
    """Whether the model's compiled flux depends on ``symbol``."""
    from underworld3.function.expressions import unwrap
    flux = sympy.Matrix(cm.flux)
    return any(sympy.sympify(unwrap(e)).has(symbol) for e in flux)


def test_each_yielding_family_takes_the_shift():
    # The model's own flux, not the helper, must carry chi: a family whose law
    # skipped _regularised_yield_stress would pass a test of the helper alone.
    mesh = uw.meshing.UnstructuredSimplexBox(cellSize=0.25)
    stokes = uw.systems.Stokes(mesh)
    families = (
        (uw.constitutive_models.ViscoPlasticFlowModel, {}, {}),
        (uw.constitutive_models.ViscoElasticPlasticFlowModel, {},
         dict(shear_modulus=1.0, dt_elastic=0.1)),
        (uw.constitutive_models.TransverseIsotropicVEPFlowModel, {},
         dict(shear_modulus=1.0, dt_elastic=0.1)),
    )
    for family, kwargs, params in families:
        cm = family(stokes.Unknowns, **kwargs)
        for key, value in params.items():
            setattr(cm.Parameters, key, value)
        if family is uw.constitutive_models.TransverseIsotropicVEPFlowModel:
            cm.Parameters.director = sympy.Matrix([0.0, 1.0])
        cm.Parameters.yield_stress = 1.0
        cm.Parameters.yield_stress_min = RESIDUAL_STRENGTH
        reg = Micromorphic(length=ELL)
        cm.Parameters.plastic_regularisation = reg
        assert _flux_has(cm, reg.chi.sym[0]), family.__name__
        (field, F0, F1), = cm._coupled_field_requests()
        assert field is reg.chi


@pytest.mark.parametrize("family", ["ViscoPlasticFlowModel", "ViscoElasticPlasticFlowModel",
                                    "TransverseIsotropicVEPFlowModel"])
def test_a_zero_floor_under_the_shift_is_refused(family):
    # The shift m H (edot - chi) reads the velocity and chi, so it can take a constant
    # yield stress down to a floor of zero, where the plastic viscosity vanishes and
    # the operator is singular (#759). The user's yield stress reads no field here,
    # so only the shift can trigger the refusal.
    mesh = uw.meshing.UnstructuredSimplexBox(cellSize=0.25)
    stokes = uw.systems.Stokes(mesh)

    def model(floor):
        cm = getattr(uw.constitutive_models, family)(stokes.Unknowns)
        if family != "ViscoPlasticFlowModel":
            cm.Parameters.shear_modulus = 1.0
            cm.Parameters.dt_elastic = 0.1
        if family == "TransverseIsotropicVEPFlowModel":
            cm.Parameters.director = sympy.Matrix([0.0, 1.0])
        cm.Parameters.yield_stress = 1.0
        if floor is not None:
            cm.Parameters.yield_stress_min = floor
        cm.Parameters.plastic_regularisation = Micromorphic(length=ELL)
        return cm

    with pytest.raises(ValueError, match="Micromorphic shift"):
        model(None).flux                    # the default floor, 0
    with pytest.raises(ValueError, match="Micromorphic shift"):
        model(0.0).flux
    model(RESIDUAL_STRENGTH).flux           # a stated residual strength
    model(-sympy.oo).flux                   # the floor removed, by choice


def test_no_field_when_the_yield_is_disabled():
    mesh, stokes, tau0 = _shear_box()
    stokes.constitutive_model = uw.constitutive_models.ViscoPlasticFlowModel
    cm = stokes.constitutive_model
    cm.Parameters.plastic_regularisation = Micromorphic(length=ELL)  # yield_stress oo
    assert cm._coupled_field_requests() == []


def test_multimaterial_masks_each_source_by_its_material():
    mesh = uw.meshing.UnstructuredSimplexBox(cellSize=0.2, qdegree=2, regular=True)
    swarm = uw.swarm.Swarm(mesh)
    material = uw.swarm.IndexSwarmVariable("Mmm", swarm, indices=2, proxy_degree=1)
    swarm.populate(fill_param=2)
    stokes = uw.systems.Stokes(mesh)
    weak = uw.constitutive_models.ViscousFlowModel(stokes.Unknowns, material_name="weak")
    strong = uw.constitutive_models.ViscoPlasticFlowModel(stokes.Unknowns, material_name="strong")
    strong.Parameters.yield_stress = 1.0
    reg = Micromorphic(length=ELL)
    strong.Parameters.plastic_regularisation = reg
    stokes.constitutive_model = uw.MultiMaterialConstitutiveModel(
        stokes.Unknowns, material, [weak, strong])
    stokes._register_model_coupled_fields()
    assert [c.field for c in stokes._coupled_fields] == [reg.chi]
    assert reg.mask == material.sym[1]

    # the registered chi equation follows the mask: normalised level sets
    stokes.constitutive_model = uw.MultiMaterialConstitutiveModel(
        stokes.Unknowns, material, [weak, strong], normalize_levelsets=True)
    stokes._register_model_coupled_fields()
    total = material.sym[0] + material.sym[1]
    assert sympy.simplify(reg.mask - material.sym[1] / total) == 0
    (coupled,) = stokes._coupled_fields
    assert sympy.sympify(coupled.F0).has(total)

    # used on its own, the model is not masked by a material it no longer has
    stokes.constitutive_model = strong
    stokes._register_model_coupled_fields()
    assert reg.mask == 1


def test_describe_reports_the_regularisation():
    mesh, stokes, tau0 = _shear_box()
    stokes.constitutive_model = uw.constitutive_models.ViscoPlasticFlowModel
    cm = stokes.constitutive_model
    cm.Parameters.yield_stress = tau0
    cm.Parameters.yield_stress_min = RESIDUAL_STRENGTH
    cm.Parameters.plastic_regularisation = Micromorphic(length=ELL)
    d = cm.describe()
    assert "Micromorphic" in d["facts"]["plastic regularisation"]
    names = {t["name"] for t in d["terms"]}
    assert {"plastic_regularisation.length", "plastic_regularisation.modulus"} <= names


@pytest.mark.skipif(uw.mpi.size > 1, reason="tmp_path differs per rank")
def test_a_snapshot_carries_chi(tmp_path):
    # chi is part of the state: restored with the flow, the next solve starts converged
    mesh, stokes, tau0 = _shear_box()
    stokes.constitutive_model = uw.constitutive_models.ViscoPlasticFlowModel
    cm = stokes.constitutive_model
    cm.Parameters.yield_stress = tau0
    cm.Parameters.yield_stress_min = RESIDUAL_STRENGTH
    reg = Micromorphic(length=ELL)
    cm.Parameters.plastic_regularisation = reg
    _solve(stokes)
    saved = np.array(reg.chi.array)
    path = str(tmp_path / "micromorphic.snap.h5")
    orchestration_model = uw.get_default_model()
    orchestration_model.save_state(file=path)
    reg.chi.array[...] = 0.0
    stokes.Unknowns.u.array[...] = 0.0
    orchestration_model.load_state(path)
    assert np.array_equal(np.asarray(reg.chi.array), saved)
    stokes.solve(zero_init_guess=False)
    assert stokes.snes.getIterationNumber() == 0


def test_the_regularisation_can_be_replaced_and_removed():
    # Changing the slot after a solve changes what is solved: the old field leaves the
    # solver, the new one joins it, and with none the solve is the plain yield law.
    mesh, stokes, tau0 = _shear_box()
    stokes.constitutive_model = uw.constitutive_models.ViscoPlasticFlowModel
    cm = stokes.constitutive_model
    cm.Parameters.yield_stress = tau0
    cm.Parameters.yield_stress_min = RESIDUAL_STRENGTH
    first = Micromorphic(length=ELL)
    cm.Parameters.plastic_regularisation = first
    _solve(stokes)

    second = Micromorphic(length=2 * ELL, degree=2)
    cm.Parameters.plastic_regularisation = second
    _solve(stokes)
    assert [c.field for c in stokes._coupled_fields] == [second.chi]
    assert second.chi is not first.chi and second.chi.degree == 2

    cm.Parameters.plastic_regularisation = None
    u_removed = _solve(stokes)
    assert stokes._coupled_fields == []

    mesh, plain, tau0 = _shear_box()
    plain.constitutive_model = uw.constitutive_models.ViscoPlasticFlowModel
    plain.constitutive_model.Parameters.yield_stress = tau0
    plain.constitutive_model.Parameters.yield_stress_min = RESIDUAL_STRENGTH   # the same law
    u_plain = _solve(plain)
    assert np.abs(u_removed - u_plain).max() < 1.0e-8 * np.abs(u_plain).max()


def test_cold_start_under_a_rotated_wall_takes_the_picard_step():
    # A cold micromorphic solve under a rotated free-slip wall: the automatic Picard
    # step reaches the rotated loop, then Newton converges.
    mesh = uw.meshing.UnstructuredSimplexBox(
        minCoords=(0.0, 0.0), maxCoords=(2.0, 1.0), cellSize=1.0 / 12, qdegree=3)
    stokes = uw.systems.Stokes(mesh)
    stokes.add_dirichlet_bc((1.0, 0.0), "Top")
    stokes.add_dirichlet_bc((0.0, 0.0), "Bottom")
    stokes.add_rotated_freeslip_bc(0, "Left")
    x, y = mesh.X
    stokes.constitutive_model = uw.constitutive_models.ViscoPlasticFlowModel
    cm = stokes.constitutive_model
    cm.Parameters.yield_stress = 0.6 + 0.4 * sympy.exp(-((x - 1) ** 2 + y ** 2) / 0.02)
    cm.Parameters.yield_stress_min = RESIDUAL_STRENGTH
    cm.Parameters.plastic_regularisation = Micromorphic(length=ELL)
    stokes.tolerance = 1.0e-8
    stokes.solve()
    info = stokes._rotated_freeslip_info
    assert stokes.snes.getConvergedReason() > 0
    assert info["picard_steps"] == 1
