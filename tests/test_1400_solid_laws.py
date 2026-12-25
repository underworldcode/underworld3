r"""The solid-mechanics laws, ``uw.constitutive_models.solid``.

These are the laws of the displacement-form elasticity solvers. They are
written in strain, not strain rate, and they are a separate family from the
viscous-elastic-plastic flow models: an elasticity solver takes only these
laws, and a flow solver refuses them.

The deviator is the three-dimensional one, :math:`\mathbf e = \boldsymbol\varepsilon
- \tfrac13\operatorname{tr}\boldsymbol\varepsilon\,\mathbf I`, in 2-D as in 3-D: in plane
strain :math:`\varepsilon_{zz} = 0`, so the in-plane block of the 3-D deviator is this
expression with the in-plane trace, and with the 3-D bulk modulus
:math:`K = \lambda + \tfrac23\mu` the in-plane stress is exact.
"""

import pytest
import sympy

import underworld3 as uw

pytestmark = pytest.mark.level_1


@pytest.fixture(scope="module")
def mesh2d():
    return uw.meshing.UnstructuredSimplexBox(
        minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=0.5)


@pytest.fixture(scope="module")
def mesh3d():
    return uw.meshing.UnstructuredSimplexBox(
        minCoords=(0.0, 0.0, 0.0), maxCoords=(1.0, 1.0, 1.0), cellSize=0.5)


def _elastic(mesh, mu, K):
    solver = uw.systems.Elasticity(mesh, degree=1)
    solver.constitutive_model = uw.constitutive_models.solid.LinearElastic
    solver.constitutive_model.Parameters.shear_modulus = mu
    solver.constitutive_model.Parameters.bulk_modulus = K
    return solver


@pytest.mark.tier_b
@pytest.mark.parametrize("which", ["mesh2d", "mesh3d"])
def test_deviatoric_stress_is_twice_mu_times_the_3d_deviator(which, request):
    """The law's flux is :math:`2\\mu(\\boldsymbol\\varepsilon - \\tfrac13\\operatorname{tr}
    \\boldsymbol\\varepsilon\\,\\mathbf I)`, exactly, in 2-D and 3-D."""
    mesh = request.getfixturevalue(which)
    solver = _elastic(mesh, 3, 5)
    law = solver.constitutive_model
    eps = sympy.Matrix(solver.Unknowns.E)
    expected = 2 * 3 * (eps - eps.trace() / 3 * sympy.eye(mesh.dim))
    mu = law.Parameters.shear_modulus
    tau = sympy.Matrix(law.flux).xreplace({mu: mu.sym})     # the parameter atom, valued
    assert sympy.simplify(tau - expected) == sympy.zeros(mesh.dim, mesh.dim)


@pytest.mark.tier_b
def test_volumetric_strain_is_the_trace_of_the_strain(mesh2d):
    """With no inelastic strain the volumetric strain is :math:`\\operatorname{tr}\\boldsymbol\\varepsilon`."""
    solver = _elastic(mesh2d, 3, 5)
    eps = sympy.Matrix(solver.Unknowns.E)
    assert sympy.simplify(solver.constitutive_model.volumetric_strain - eps.trace()) == 0


@pytest.mark.tier_b
def test_derived_moduli_are_exact(mesh2d):
    """From :math:`\\mu = 3`, :math:`K = 5`: :math:`\\lambda = K - \\tfrac23\\mu = 3`,
    :math:`\\nu = (3K - 2\\mu)/(2(3K + \\mu)) = \\tfrac14`,
    :math:`E = 9K\\mu/(3K + \\mu) = \\tfrac{15}{2}`."""
    law = _elastic(mesh2d, 3, 5).constitutive_model
    assert sympy.nsimplify(law.lame_lambda) == 3
    assert sympy.nsimplify(law.poisson_ratio) == sympy.Rational(1, 4)
    assert sympy.nsimplify(law.youngs_modulus) == sympy.Rational(15, 2)


@pytest.mark.tier_b
def test_a_flow_solver_refuses_a_solid_law(mesh2d):
    """A law written in strain is not a flow law: Stokes refuses it."""
    stokes = uw.systems.Stokes(mesh2d)
    with pytest.raises(TypeError, match="Elasticity"):
        stokes.constitutive_model = uw.constitutive_models.solid.LinearElastic


@pytest.mark.tier_b
def test_a_refused_law_is_not_kept(mesh2d):
    """A solid law bound to an elasticity solver's displacement, given to Stokes,
    is refused and leaves Stokes as it was, and the law bound where it was. It
    stayed on Stokes, reading the other solver's unknown, when the setter stored
    the law before binding it (2026-12-11). The same both ways."""
    elastic = uw.systems.Elasticity(mesh2d)
    law = uw.constitutive_models.solid.LinearElastic(elastic.Unknowns)
    stokes = uw.systems.Stokes(mesh2d)
    before = stokes.constitutive_model
    with pytest.raises(TypeError, match="Elasticity"):
        stokes.constitutive_model = law
    assert stokes.constitutive_model is before
    assert law.Unknowns is elastic.Unknowns

    elastic.constitutive_model = law
    flow = uw.constitutive_models.ViscousFlowModel(stokes.Unknowns)
    with pytest.raises(TypeError, match="solid"):
        elastic.constitutive_model = flow
    assert elastic.constitutive_model is law


@pytest.mark.tier_b
def test_a_refused_law_is_left_as_it_was(mesh2d):
    """A viscoelastic flow solver sets its stress-history order on a law it is
    given. A solid law it refuses is refused before that, so the law comes away
    unchanged; it came away with the flow solver's order (2026-12-17)."""
    stokes = uw.systems.Stokes(mesh2d)
    stokes.constitutive_model = uw.constitutive_models.ViscoElasticPlasticFlowModel(
        stokes.Unknowns, order=2)
    elastic = uw.systems.Elasticity(mesh2d)
    law = uw.constitutive_models.solid.LinearElastic(elastic.Unknowns)
    before = dict(vars(law))
    with pytest.raises(TypeError, match="Elasticity"):
        stokes.constitutive_model = law
    assert set(vars(law)) == set(before)
    assert type(stokes.constitutive_model).__name__ == "ViscoElasticPlasticFlowModel"


@pytest.mark.tier_b
def test_an_elasticity_solver_refuses_a_flow_law(mesh2d):
    """A flow law fed a displacement would read a strain as a strain rate:
    the elasticity solver refuses it."""
    solver = uw.systems.Elasticity(mesh2d)
    with pytest.raises(TypeError, match="solid"):
        solver.constitutive_model = uw.constitutive_models.ViscousFlowModel


@pytest.mark.tier_b
@pytest.mark.parametrize("value", ["base", None, "text"])
def test_an_elasticity_solver_refuses_what_is_not_a_solid_law(mesh2d, value):
    """The family's abstract base, and things that are not laws at all, are refused
    when assigned, not at the first solve."""
    solver = uw.systems.Elasticity(mesh2d)
    value = uw.constitutive_models.solid.SolidLaw if value == "base" else value
    with pytest.raises(TypeError, match="solid"):
        solver.constitutive_model = value


@pytest.mark.tier_b
def test_nitsche_is_refused_on_elasticity(mesh2d):
    """The vector solvers' Nitsche term reads the law's flux, which for a solid law
    is the deviatoric stress only: on Elasticity it would impose its datum with an
    error that falls only as the penalty grows (4.4e-2 at gamma = 10 on an affine
    patch, measured 2026-12-10). It is refused."""
    solver = _elastic(mesh2d, 3, 5)
    with pytest.raises(NotImplementedError, match="rotated_freeslip"):
        solver.add_nitsche_bc(0.0, "Right")
