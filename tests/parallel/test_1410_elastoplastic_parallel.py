r"""Elastoplasticity on several ranks: what one rank decides from its own values
is agreed by all. A value set on one rank only is refused on every rank (the
others waited in the solve, 2026-12-23), and a step with points past the apex
in one corner of the mesh warns on every rank."""

import warnings

import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_2, pytest.mark.tier_b,
              pytest.mark.timeout(300)]

COHESION = 1.0e-2


def _strained_box(strain, form="Elasticity"):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.125)
    solver = getattr(uw.systems, form)(mesh)
    solver.constitutive_model = uw.constitutive_models.solid.ElastoPlastic
    P = solver.constitutive_model.Parameters
    P.shear_modulus, P.bulk_modulus, P.cohesion = 1.0, 5.0 / 3.0, COHESION
    exact = sympy.Matrix(strain) * sympy.Matrix(mesh.X).reshape(2, 1)
    for wall in ("Left", "Right", "Bottom", "Top"):
        solver.add_essential_bc(exact.T, wall)
    return mesh, solver


def _on_every_rank(verdict):
    return all(uw.mpi.comm.allgather(bool(verdict)))


@pytest.mark.parametrize("form,what", [
    ("Elasticity", "cohesion"), ("Elasticity", "initial_stress"),
    ("Elasticity_Mixed", "friction_angle"), ("Elasticity_Mixed", "penalty")])
def test_a_value_refused_on_one_rank_is_refused_on_every_rank(form, what):
    """The last rank alone sets a parameter out of the law's range, an initial stress
    (the yield does not read it) or a penalty above K/mu; every rank raises, and once
    it is put right every rank solves."""
    _mesh, solver = _strained_box([[0.0, 0.002], [0.002, 0.0]], form)
    law = solver.constitutive_model
    if what == "penalty":
        value, bad = uw.function.expression(r"\lambda_{\rm rank}", 1.0, "a penalty"), 100.0
        solver.penalty = value
    elif what == "initial_stress":
        value, bad = solver.initial_stress, 1.0e-3 * sympy.eye(2)
    else:
        value, bad = getattr(law.Parameters, what), -1.0
    good = value.sym
    if uw.mpi.rank == uw.mpi.size - 1:
        value.sym = bad
    with pytest.raises(ValueError, match=what.replace("_", ".")):
        solver.solve(timestep=1.0)
    value.sym = good
    solver.solve(timestep=1.0)
    assert _on_every_rank(solver.snes.getConvergedReason() > 0)


def test_points_past_the_apex_on_one_rank_are_told_to_every_rank():
    """Pulled past the apex of a weak corner, with no hardening; the rest is a hundred
    times stronger. The corner lies on one rank or two, and every rank warns."""
    mesh, solver = _strained_box([[0.008, 0.012], [0.012, 0.008]])
    x, y = mesh.X
    P = solver.constitutive_model.Parameters
    corner = sympy.Piecewise((sympy.Piecewise((COHESION, y < 0.2), (100 * COHESION, True)),
                              x < 0.2), (100 * COHESION, True))
    P.cohesion, P.friction_angle = corner, 0.4
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver.solve(timestep=1.0)
    yielded = np.asarray(solver.law_state["accumulated_plastic_strain"].data).max(initial=0.0) > 0
    assert not _on_every_rank(yielded)              # some rank has none of the corner
    assert _on_every_rank(any("past the apex" in str(w.message) for w in caught))
