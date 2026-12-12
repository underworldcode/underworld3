"""A swarm variable's proxy whose swarm is gone (#1398).

A swarm variable holds its swarm by weak reference, so it can outlive it. Its
proxy mesh variable then can never be refreshed. When the proxy was fresh when
the swarm went, it keeps that projection (a fossil, with a warning). When it
was stale (never projected, or the particles changed since), its numbers never
matched the particles, and reading it gave wrong values silently: a cells proxy
read values off by up to ~5.9 on a field of range ~1..6, while ``var.swarm``
itself refused. Evaluating it is refused now. Taking its symbol still only
warns (test_0113): building an expression reads no values.

The swarm holds its variables by weak reference too, so the same holds for a
proxy held in an expression after its swarm variable is gone, with the swarm
still alive: nothing can refresh it either.
"""
import gc
import warnings

import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]


def _mesh():
    uw.reset_default_model()
    return uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=1.0 / 8, regular=False)


def _swarm_var(mesh, location):
    swarm = uw.swarm.Swarm(mesh)
    var = uw.swarm.SwarmVariable("v1398", swarm, 1, proxy_location=location, proxy_degree=1)
    swarm.populate(fill_param=2)
    xy = np.asarray(swarm._particle_coordinates.data).reshape(-1, 2)
    var.data[:, 0] = 1.0 + 2.0 * xy[:, 0] + 3.0 * xy[:, 1]
    return swarm, var


_POINT = np.array([[0.5, 0.5]])


@pytest.mark.parametrize("location", ["cells", "nodes"])
def test_a_never_projected_proxy_of_a_freed_swarm_warns_and_is_refused(location):
    mesh = _mesh()
    swarm, var = _swarm_var(mesh, location)
    del swarm
    gc.collect()
    with pytest.warns(UserWarning, match="no longer exists"):
        expression = var.sym[0]                   # the symbol only warns
    with pytest.raises(RuntimeError, match="outlive"):
        uw.function.evaluate(expression, _POINT)  # reading it is refused
    with pytest.raises(RuntimeError, match="outlive"):
        uw.function.global_evaluate(expression, _POINT)


@pytest.mark.parametrize("location", ["cells", "nodes"])
def test_an_expression_held_from_before_is_refused_when_evaluated(location):
    mesh = _mesh()
    swarm, var = _swarm_var(mesh, location)
    expression = var.sym[0]                       # taken while the swarm lives
    del swarm
    gc.collect()
    with pytest.raises(RuntimeError, match="outlive"):
        uw.function.evaluate(expression, _POINT)


@pytest.mark.parametrize("location", ["cells", "nodes"])
def test_a_proxy_changed_since_its_last_projection_is_refused(location):
    mesh = _mesh()
    swarm, var = _swarm_var(mesh, location)
    expression = var.sym[0]
    uw.function.evaluate(expression, _POINT)      # projected
    var.data[:, 0] = 7.0                          # stale again
    del swarm
    gc.collect()
    with pytest.raises(RuntimeError, match="outlive"):
        uw.function.evaluate(expression, _POINT)


@pytest.mark.parametrize("location", ["cells", "nodes"])
def test_a_fresh_proxy_of_a_freed_swarm_keeps_its_projection(location):
    mesh = _mesh()
    swarm, var = _swarm_var(mesh, location)
    expression = var.sym[0]
    before = float(np.asarray(uw.function.evaluate(expression, _POINT)).ravel()[0])
    del swarm
    gc.collect()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        after = float(np.asarray(uw.function.evaluate(expression, _POINT)).ravel()[0])
    assert after == pytest.approx(before)


@pytest.mark.parametrize("location", ["cells", "nodes"])
def test_a_stale_proxy_whose_variable_is_gone_is_refused(location):
    """The swarm lives; only the variable that refreshes the proxy is gone."""
    mesh = _mesh()
    swarm, var = _swarm_var(mesh, location)
    expression = var.sym[0]
    del var
    gc.collect()
    with pytest.raises(RuntimeError, match="outlive"):
        uw.function.evaluate(expression, _POINT)
    assert swarm.local_size > 0                   # the swarm itself is alive


def _stokes_driven_by_a_swarm_density(mesh):
    import sympy
    swarm = uw.swarm.Swarm(mesh)
    rho = uw.swarm.SwarmVariable("rho1398", swarm, 1, proxy_degree=1)
    swarm.populate(fill_param=2)
    rho.data[:, 0] = 1.0
    v = uw.discretisation.MeshVariable("v1398", mesh, mesh.dim, degree=2)
    p = uw.discretisation.MeshVariable("p1398", mesh, 1, degree=1)
    stokes = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    stokes.constitutive_model.Parameters.shear_viscosity_0 = 1.0
    x, y = mesh.X
    stokes.bodyforce = sympy.Matrix([[0, -rho.sym[0] * sympy.sin(sympy.pi * x)]])
    for wall in ("Top", "Bottom", "Left", "Right"):
        stokes.add_dirichlet_bc((0.0, 0.0), wall)
    stokes.solve()
    return swarm, rho, v, stokes


def test_a_solve_reading_a_stale_proxy_whose_swarm_is_gone_is_refused():
    """The density changed after the last solve, then the swarm went: the
    solver would solve silently with the old projection."""
    swarm, rho, v, stokes = _stokes_driven_by_a_swarm_density(_mesh())
    rho.data[:, 0] = 3.0
    del swarm
    gc.collect()
    with pytest.raises(RuntimeError, match="outlive"):
        stokes.solve()


def test_a_solve_reading_a_fresh_proxy_whose_swarm_is_gone_solves():
    swarm, rho, v, stokes = _stokes_driven_by_a_swarm_density(_mesh())
    rho.data[:, 0] = 3.0
    stokes.solve()                                # the proxy is fitted to 3
    speed = np.abs(np.asarray(v.data)).max()
    del swarm
    gc.collect()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stokes.solve()
    assert np.abs(np.asarray(v.data)).max() == pytest.approx(speed, rel=1.0e-6)


def _symbol_of_a_variable_made_here(swarm, location):
    """A variable made, filled with x and read here; only its symbol leaves,
    so the variable is collected while its proxy is fresh."""
    var = uw.swarm.SwarmVariable("w1398", swarm, 1, proxy_location=location, proxy_degree=1)
    swarm.populate(fill_param=2)
    var.data[:, 0] = np.asarray(swarm._particle_coordinates.data)[:, 0]
    expression = var.sym[0]
    uw.function.evaluate(expression, _POINT)
    return expression


def _mirror_in_x(swarm):
    coords = swarm._particle_coordinates.data
    with swarm.migration_control():
        coords[:, 0] = 1.0 - coords[:, 0]


@pytest.mark.parametrize("location", ["cells", "nodes"])
def test_a_fresh_proxy_whose_variable_is_gone_is_refused_once_the_particles_move(location):
    """The swarm lives; the particles move after the variable went, so the
    proxy is behind, and nothing is left that could mark it so."""
    mesh = _mesh()
    swarm = uw.swarm.Swarm(mesh)
    expression = _symbol_of_a_variable_made_here(swarm, location)
    gc.collect()
    _mirror_in_x(swarm)
    with pytest.raises(RuntimeError, match="outlive"):
        uw.function.evaluate(expression, _POINT)


@pytest.mark.parametrize("location", ["cells", "nodes"])
def test_a_fresh_proxy_whose_variable_is_gone_keeps_its_projection_while_the_particles_stay(location):
    mesh = _mesh()
    swarm = uw.swarm.Swarm(mesh)
    expression = _symbol_of_a_variable_made_here(swarm, location)
    gc.collect()
    value = float(np.asarray(uw.function.evaluate(expression, _POINT)).ravel()[0])
    assert value == pytest.approx(0.5, abs=0.05)
    assert swarm.local_size > 0
