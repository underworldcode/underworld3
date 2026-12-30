#!/usr/bin/env python3
"""The built-in tolerance and ``tolerance = 1e-4`` give one set of relative tolerances (#1461).

Every solver reports ``tolerance == 1e-4`` when it is built, but the constructors wrote
other relative tolerances than the ``tolerance`` setter derives from the same number: the
vector classes solved to 1e-3, and Stokes left its inner solves up to ten times looser.

``ksp_atol`` is deliberately NOT part of this. The setter writes an absolute limit of
``1e-6 * tolerance``; as a built-in value it would stop, or fail, the solve of a problem
whose numbers are small. The last test holds that.
"""
import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

INNER = ("fieldsplit_pressure_ksp_rtol", "fieldsplit_velocity_ksp_rtol")
OUTER = ("snes_rtol", "ksp_rtol")


@pytest.fixture(scope="module")
def mesh():
    return uw.meshing.UnstructuredSimplexBox(
        minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=0.25, qdegree=3)


def _multi_component(mesh, tag):
    field = uw.discretisation.MeshVariable(
        f"m{tag}", mesh, (1, 3), degree=1, vtype=uw.VarType.MATRIX)
    return uw.systems.MultiComponent_Projection(mesh, u_Field=field, n_components=3)


def _vector(mesh, tag):
    field = uw.discretisation.MeshVariable(f"w{tag}", mesh, mesh.dim, degree=1)
    return uw.systems.Vector_Projection(mesh, field)


SOLVERS = {
    "scalar": (lambda mesh, tag: uw.systems.Poisson(mesh), OUTER),
    "vector": (_vector, OUTER),
    "multi-component": (_multi_component, OUTER),
    "stokes": (lambda mesh, tag: uw.systems.Stokes(mesh), ("snes_rtol",) + INNER),
    "constrained stokes": (lambda mesh, tag: uw.systems.Stokes_Constrained(mesh),
                           OUTER + INNER + ("snes_ksp_ew_rtol0", "snes_ksp_ew_rtolmax")),
}


def _read(solver, keys):
    options = solver.petsc_options
    # PETSc's own default stands in for a relative tolerance that was never written
    return {k: options.getReal(k) if options.hasName(k) else 1.0e-5 for k in keys}


@pytest.mark.parametrize("name", SOLVERS)
def test_default_relative_tolerances_are_the_setters(mesh, name):
    build, keys = SOLVERS[name]
    tag = name[:3].replace(" ", "")
    default = build(mesh, tag + "a")
    chosen = build(mesh, tag + "b")
    assert default.tolerance == 1.0e-4
    chosen.tolerance = default.tolerance
    assert _read(default, keys) == pytest.approx(_read(chosen, keys), rel=1e-12)


def test_constrained_stokes_keeps_its_own_inner_tolerances(mesh):
    """Its table derives the outer keys, not the inner ones, so those stay as built."""
    solver = uw.systems.Stokes_Constrained(mesh)
    assert _read(solver, INNER) == pytest.approx(
        {"fieldsplit_pressure_ksp_rtol": 1.0e-4, "fieldsplit_velocity_ksp_rtol": 1.0e-5})


def test_default_stokes_solve_is_the_tolerance_1e4_solve(mesh):
    """Not only the options: the inner solvers run with them, and the answers agree."""
    x, y = mesh.X
    answers, live = [], []
    for tolerance in (None, 1.0e-4):
        stokes = uw.systems.Stokes(mesh)
        stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
        stokes.constitutive_model.Parameters.shear_viscosity_0 = sympy.Piecewise(
            (100.0, x > 0.5), (1.0, True))
        stokes.bodyforce = sympy.Matrix([0, sympy.sin(sympy.pi * x)])
        for wall in ("Bottom", "Top", "Left", "Right"):
            stokes.add_essential_bc((0.0, 0.0), wall)
        stokes.petsc_use_pressure_nullspace = True
        if tolerance is not None:
            stokes.tolerance = tolerance
        stokes.solve()
        blocks = stokes.snes.getKSP().getPC().getFieldSplitSubKSP()
        live.append([block.getTolerances()[0] for block in blocks])
        answers.append(np.array(stokes.u.data))
    assert live[0] == pytest.approx(live[1], rel=1e-12)
    assert np.linalg.norm(answers[1]) > 0
    assert np.allclose(answers[0], answers[1], rtol=0,
                       atol=1e-12 * np.abs(answers[1]).max())


def test_a_small_poisson_problem_solves_at_the_built_in_tolerance(mesh):
    """The built-in tolerances are relative: 1e-10 times the load, 1e-10 times the answer."""
    answers = []
    for scale in (1.0, 1.0e-10):
        poisson = uw.systems.Poisson(mesh)
        poisson.constitutive_model = uw.constitutive_models.DiffusionModel
        poisson.constitutive_model.Parameters.diffusivity = 1.0
        poisson.f = scale * sympy.sin(3 * mesh.X[0])
        poisson.add_essential_bc((0.0,), "Bottom")
        poisson.add_essential_bc((0.0,), "Top")
        poisson.solve()
        assert poisson.snes.getConvergedReason() > 0
        answers.append(np.array(poisson.u.data) / scale)
    assert np.linalg.norm(answers[1] - answers[0]) < 1e-3 * np.linalg.norm(answers[0])
