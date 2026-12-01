"""An essential condition that leaves every component free is refused when it
is added (UNFILED 46); so is a natural one.

``add_dirichlet_bc((None, None), "Left")`` names no component to fix. It was
accepted, then failed at the solve inside the discretisation set-up with
``IndexError: Out of bounds on buffer access (axis 0)``, on any boundary, a
plain wall included. It constrains nothing, so it is refused at the call that
made it, with a message saying how to fix one component or drop it. A
condition fixing at least one component is unchanged.
"""
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]


def _stokes():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0, 0), maxCoords=(1, 1), cellSize=1 / 4,
                                             regular=True, qdegree=2)
    s = uw.systems.Stokes(mesh)
    s.constitutive_model = uw.constitutive_models.ViscousFlowModel
    s.constitutive_model.Parameters.shear_viscosity_0 = 1
    return s


@pytest.mark.parametrize("conds", [(None, None), [None, None]])
def test_an_all_free_condition_is_refused_where_it_is_added(conds):
    s = _stokes()
    with pytest.raises(ValueError, match=r"essential condition on 'Left'.*constrains nothing") as err:
        s.add_dirichlet_bc(conds, "Left")
    assert "'Left'" in str(err.value)


@pytest.mark.parametrize("conds", [(None, None), (None, 1.0)])
def test_a_natural_condition_with_a_free_component_is_refused(conds):
    """A natural condition is a traction on every component: (None, 1.0)
    solved to NaN (SNES reason -4); what it means is (0.0, 1.0)."""
    s = _stokes()
    with pytest.raises(ValueError, match=r"natural condition on 'Left'.*give 0.0 for no traction"):
        s.add_natural_bc(conds, "Left")


def test_a_natural_condition_with_every_component_set_still_solves():
    s = _stokes()
    for wall in ("Top", "Bottom", "Right"):
        s.add_dirichlet_bc((0.0, 0.0), wall)
    s.add_natural_bc((0.0, 1.0), "Left")
    s.solve()
    assert s.snes.getConvergedReason() > 0


@pytest.mark.parametrize("conds, components", [((None, None), [1]), ((None, 0.0), [0])])
def test_a_named_component_with_no_value_is_refused(conds, components):
    """It was accepted and solved to NaN (SNES reason -4), on development too."""
    s = _stokes()
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match=r"names component"):
        s.add_dirichlet_bc(conds, "Left", components=components)


def test_the_message_shows_what_was_written_and_the_solver_is_untouched():
    s = _stokes()
    s.add_dirichlet_bc((0.0, 0.0), "Top")
    s.is_setup = True                     # as after a solve
    with pytest.raises(ValueError) as err:
        s.add_dirichlet_bc((None, None), "Left")
    assert "(None, None)" in str(err.value) and "oo" not in str(err.value)
    assert s.is_setup, "a refused call must not mark the solver for a rebuild"


def test_a_condition_fixing_one_component_still_solves():
    s = _stokes()
    s.add_dirichlet_bc((None, 0.0), "Left")
    s.add_dirichlet_bc((None, 0.0), "Right")
    s.add_dirichlet_bc((1.0, 0.0), "Top")
    s.add_dirichlet_bc((0.0, 0.0), "Bottom")
    s.solve()
    assert s.snes.getConvergedReason() > 0


def test_a_natural_condition_with_no_component_named_says_natural():
    """(0.0, 0.0) with components=[] sets nothing: refused as a natural
    condition, with the fix that applies (no None)."""
    s = _stokes()
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError) as err:
        s.add_natural_bc((0.0, 0.0), "Left", components=[])
    message = str(err.value)
    assert "natural condition on 'Left'" in message and "None" not in message


def test_the_natural_example_fits_a_scalar_field():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0, 0), maxCoords=(1, 1), cellSize=1 / 4,
                                             regular=True, qdegree=2)
    T = uw.discretisation.MeshVariable("T1301", mesh, 1, degree=1)
    poisson = uw.systems.Poisson(mesh, u_Field=T)
    with pytest.raises(ValueError) as err:
        poisson.add_natural_bc((None,), "Left")
    message = str(err.value)
    assert "e.g. 0.0;" in message and "(0.0, 1.0)" not in message
