"""Fast residual and Jacobian tests for TwoPhaseStokesDarcy."""

import numpy as np
import pytest
import sympy

import underworld3 as uw


pytestmark = pytest.mark.level_1


def _solver(mesh, compaction_law, nonlinear=True):
    u_s = uw.discretisation.MeshVariable(
        f"u_s_{compaction_law}", mesh, mesh.dim, degree=2, continuous=True
    )
    p_t = uw.discretisation.MeshVariable(
        f"p_t_{compaction_law}", mesh, 1, degree=1, continuous=True
    )
    p_f = uw.discretisation.MeshVariable(
        f"p_f_{compaction_law}", mesh, 1, degree=1, continuous=True
    )
    eta0 = sympy.Integer(1)
    phi = sympy.Rational(1, 10)
    pressure_scale = sympy.Integer(1000)
    a = sympy.Rational(1, 2) if nonlinear else sympy.Integer(0)
    b = sympy.Integer(1) if nonlinear else sympy.Integer(0)
    eta = eta0 * sympy.exp(a * p_t.sym[0] / pressure_scale)
    eta_phi = (1 - phi) * eta
    if compaction_law == "reference":
        xi_inv = phi / eta
    else:
        xi_inv = phi / eta_phi
    lambda_inv = 1 / (eta0 * sympy.Integer(10**8))

    solver = uw.systems.TwoPhaseStokesDarcy(
        mesh,
        u_s,
        p_t,
        p_f,
        xi_inv=xi_inv,
        lambda_inv=lambda_inv,
        e=sympy.Float("1e-10"),
    )
    solver.solid_model.Parameters.shear_viscosity_0 = eta_phi
    solver.fluid_model.Parameters.permeability = (
        sympy.Integer(5000)
        * phi**3
        * (1 + b * (p_f.sym[0] / pressure_scale) ** 2)
    )
    return solver


def _expand_stock_parameters(expressions, solver):
    parameters = (
        solver.solid_model.Parameters.shear_viscosity_0,
        solver.fluid_model.Parameters.permeability,
    )
    replacements = {
        sympy.sympify(parameter): sympy.sympify(parameter.sym)
        for parameter in parameters
    }
    expanded = [sympy.sympify(expression) for expression in expressions]
    for _ in range(len(replacements) + 1):
        expanded = [expression.xreplace(replacements) for expression in expanded]
    return expanded


def _random_state_values(expressions, solver, seed=20261106):
    rng = np.random.default_rng(seed)
    expressions = _expand_stock_parameters(expressions, solver)
    symbols = set()
    field_values = set()
    for expression in expressions:
        symbols.update(expression.free_symbols)
        field_values.update(
            atom
            for atom in expression.atoms(sympy.Function)
            if isinstance(atom, sympy.core.function.AppliedUndef)
        )
    coordinates = {symbol for symbol in symbols if str(symbol).startswith("N.")}
    unknown_symbols = symbols - coordinates
    assert not unknown_symbols, f"Unexpanded symbols in residual forms: {unknown_symbols}"
    replacements = {
        coordinate: sympy.Float(rng.uniform(0.0, 1.0))
        for coordinate in sorted(coordinates, key=str)
    }
    replacements.update(
        {
            field_value: sympy.Float(rng.uniform(-0.9, 1.1))
            for field_value in sorted(field_values, key=str)
        }
    )
    return np.asarray(
        [float(sympy.N(expression.xreplace(replacements))) for expression in expressions],
        dtype=float,
    )


@pytest.mark.parametrize("compaction_law", ("reference", "paper"))
@pytest.mark.tier_a
def test_random_state_residual_matches_prototype(compaction_law):
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(2, 2), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), qdegree=5
    )
    solver = _solver(mesh, compaction_law)
    solver.bodyforce = sympy.Matrix([sympy.Rational(1, 7), -sympy.Rational(2, 9)])
    solver.continuity_source = sympy.Rational(3, 11)
    solver.darcy_source = -sympy.Rational(4, 13)

    velocity = solver.u_s.sym
    p_t = solver.p_t.sym[0]
    p_f = solver.p_f.sym[0]
    gradient = velocity.jacobian(mesh.CoordinateSystem.N)
    divergence = sympy.trace(gradient)
    eta_phi = solver.solid_model.Parameters.shear_viscosity_0
    c = solver.c
    xi_inv = solver.xi_inv
    lambda_inv = solver.lambda_inv
    xi_e_inv = solver.xi_e_inv
    permeability = solver.fluid_model.Parameters.permeability
    grad_p_f = solver.p_f.sym.jacobian(mesh.CoordinateSystem.N)
    prototype_stress = (
        eta_phi * (gradient + gradient.T)
        - c * eta_phi * divergence * sympy.eye(mesh.dim)
    )
    prototype_rows = (
        (
            -sympy.Matrix(solver.bodyforce),
            prototype_stress - p_t * sympy.eye(mesh.dim),
        ),
        (
            sympy.Matrix(
                [
                    divergence
                    + (xi_inv + lambda_inv) * p_t
                    - xi_inv * p_f
                    + solver.continuity_source
                ]
            ),
            sympy.zeros(1, mesh.dim),
        ),
        (
            sympy.Matrix([-xi_inv * p_t + xi_e_inv * p_f + solver.darcy_source]),
            permeability * grad_p_f,
        ),
    )

    actual_entries = [
        entry
        for row in solver.residuals
        for block in row
        for entry in sympy.Matrix(block)
    ]
    expected_entries = [
        entry
        for row in prototype_rows
        for block in row
        for entry in sympy.Matrix(block)
    ]
    combined_values = _random_state_values(actual_entries + expected_entries, solver)
    actual_values = combined_values[: len(actual_entries)]
    expected_values = combined_values[len(actual_entries) :]
    relative_difference = np.linalg.norm(actual_values - expected_values) / max(
        np.linalg.norm(expected_values), np.finfo(float).tiny
    )
    assert relative_difference < 1.0e-12
    assert isinstance(solver.solid_model, uw.constitutive_models.ViscousFlowModel)
    assert isinstance(solver.fluid_model, uw.constitutive_models.DarcyFlowModel)
    assert solver.fluid_model.Unknowns.u is solver.p_f


@pytest.mark.parametrize(
    ("argument_name", "invalid_value"),
    (
        ("u_s", None),
        ("u_s", 1.0),
        ("p_t", None),
        ("p_t", 1.0),
        ("p_f", None),
        ("p_f", 1.0),
    ),
)
@pytest.mark.tier_a
def test_unknown_fields_must_be_meshvariables(argument_name, invalid_value):
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(1, 1), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), qdegree=3
    )
    fields = {
        "u_s": uw.discretisation.MeshVariable("validation_u_s", mesh, 2, degree=2),
        "p_t": uw.discretisation.MeshVariable("validation_p_t", mesh, 1, degree=1),
        "p_f": uw.discretisation.MeshVariable("validation_p_f", mesh, 1, degree=1),
    }
    fields[argument_name] = invalid_value
    with pytest.raises(TypeError, match=argument_name):
        uw.systems.TwoPhaseStokesDarcy(
            mesh,
            fields["u_s"],
            fields["p_t"],
            fields["p_f"],
            xi_inv=sympy.Rational(1, 10),
            lambda_inv=sympy.Float("1e-8"),
        )


@pytest.mark.parametrize("compaction_law", ("reference", "paper"))
@pytest.mark.tier_a
def test_nonlinear_manufactured_strong_residuals_are_zero(compaction_law):
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(2, 2), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), qdegree=5
    )
    x, y = mesh.X
    eta0 = sympy.Integer(1)
    phi = sympy.Rational(1, 10)
    pressure_scale = sympy.Integer(1000)
    kD0 = sympy.Integer(5000)
    a = sympy.Rational(1, 2)
    b = sympy.Integer(1)
    c = sympy.Rational(2, 3)
    e = sympy.Float("1e-10")
    lambda_inv = 1 / (eta0 * sympy.Integer(10**8))

    exact_pt = pressure_scale * sympy.exp(
        sympy.Rational(1, 10) * x**3 - sympy.Rational(2, 5) * y**2
    )
    exact_pf = 20 * phi * pressure_scale * sympy.exp(
        sympy.Rational(11, 100) * x + sympy.Rational(17, 100) * y
    )
    exact_velocity = sympy.Matrix(
        [
            sympy.sin(10 * x + 9 * y),
            sympy.cos(9 * x + 6 * y**2),
        ]
    )
    exact_gradient = exact_velocity.jacobian(mesh.CoordinateSystem.N)
    exact_divergence = sympy.trace(exact_gradient)
    exact_eta = eta0 * sympy.exp(a * exact_pt / pressure_scale)
    exact_eta_phi = (1 - phi) * exact_eta
    exact_permeability = kD0 * phi**3 * (
        1 + b * (exact_pf / pressure_scale) ** 2
    )
    if compaction_law == "reference":
        exact_xi_inv = phi / exact_eta
    else:
        exact_xi_inv = phi / exact_eta_phi
    exact_xi_lambda_inv = exact_xi_inv + lambda_inv
    exact_xi_e_inv = sympy.sqrt(exact_xi_inv**2 + e**2)
    exact_stress = exact_eta_phi * (exact_gradient + exact_gradient.T) - (
        c * exact_eta_phi * exact_divergence * sympy.eye(mesh.dim)
    )
    momentum_source = sympy.Matrix(
        [
            sum(
                sympy.diff(
                    exact_pt * sympy.eye(mesh.dim)[row, column]
                    - exact_stress[row, column],
                    mesh.CoordinateSystem.N[column],
                )
                for column in range(mesh.dim)
            )
            for row in range(mesh.dim)
        ]
    )
    continuity_source = (
        -exact_divergence
        - exact_xi_lambda_inv * exact_pt
        + exact_xi_inv * exact_pf
    )
    darcy_source = (
        sympy.diff(exact_permeability * sympy.diff(exact_pf, x), x)
        + sympy.diff(exact_permeability * sympy.diff(exact_pf, y), y)
        + exact_xi_inv * exact_pt
        - exact_xi_e_inv * exact_pf
    )

    solver = _solver(mesh, compaction_law)
    solver.bodyforce = momentum_source
    solver.continuity_source = continuity_source
    solver.darcy_source = darcy_source
    rows = solver.residuals
    entries = [entry for row in rows for block in row for entry in sympy.Matrix(block)]
    expanded = _expand_stock_parameters(entries, solver)

    field_substitutions = {
        solver.u_s.sym[0, 0]: exact_velocity[0],
        solver.u_s.sym[0, 1]: exact_velocity[1],
        solver.p_t.sym[0]: exact_pt,
        solver.p_f.sym[0]: exact_pf,
    }
    for field, exact_field in (
        (solver.u_s, exact_velocity),
        (solver.p_f, sympy.Matrix([exact_pf])),
    ):
        field_gradient = field.sym.jacobian(mesh.CoordinateSystem.N)
        exact_field_gradient = exact_field.jacobian(mesh.CoordinateSystem.N)
        for row in range(field_gradient.rows):
            for column in range(field_gradient.cols):
                field_substitutions[field_gradient[row, column]] = exact_field_gradient[
                    row, column
                ]
    substituted = [expression.xreplace(field_substitutions) for expression in expanded]

    cursor = 0
    f0_u = sympy.Matrix(substituted[cursor : cursor + mesh.dim])
    cursor += mesh.dim
    f1_u = sympy.Matrix(mesh.dim, mesh.dim, substituted[cursor : cursor + mesh.dim**2])
    cursor += mesh.dim**2
    f0_pt = substituted[cursor]
    cursor += 1 + mesh.dim
    f0_pf = substituted[cursor]
    cursor += 1
    f1_pf = sympy.Matrix(1, mesh.dim, substituted[cursor : cursor + mesh.dim])

    strong_residuals = [
        f0_u[row]
        - sum(
            sympy.diff(f1_u[row, column], mesh.CoordinateSystem.N[column])
            for column in range(mesh.dim)
        )
        for row in range(mesh.dim)
    ]
    strong_residuals.append(f0_pt)
    strong_residuals.append(
        f0_pf
        - sum(
            sympy.diff(f1_pf[0, column], mesh.CoordinateSystem.N[column])
            for column in range(mesh.dim)
        )
    )
    simplified = [sympy.simplify(sympy.expand(item)) for item in strong_residuals]
    assert simplified == [0] * len(simplified), simplified


@pytest.mark.parametrize("compaction_law", ("reference", "paper"))
@pytest.mark.tier_a
def test_nonlinear_jacobian_matches_central_difference(compaction_law):
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(2, 2), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), qdegree=5
    )
    solver = _solver(mesh, compaction_law)
    solver.bodyforce = sympy.Matrix([0, -sympy.Integer(29500)])
    solver.fluid_model.Parameters.s = sympy.Matrix(
        [[0, -sympy.Integer(25000)]]
    )
    solver._build(verbose=False)
    mesh.update_lvec()
    solver.dm.setAuxiliaryVec(mesh.lvec, None)
    solver._update_constants()
    solver.snes.setUp()

    state = solver.dm.createGlobalVec()
    direction = state.duplicate()
    residual_plus = state.duplicate()
    residual_minus = state.duplicate()
    perturbed = state.duplicate()
    finite_difference = state.duplicate()
    jacobian_action = state.duplicate()
    mismatch = state.duplicate()
    try:
        _names, field_index_sets, _field_dms = solver.dm.createFieldDecomposition()
        rng = np.random.default_rng(20261106)
        for field_is, scale in zip(field_index_sets, (1.0, 1000.0, 1000.0)):
            state_subvector = state.getSubVector(field_is)
            state_subvector.array[:] = scale * rng.standard_normal(
                state_subvector.getSize()
            )
            state.restoreSubVector(field_is, state_subvector)
            direction_subvector = direction.getSubVector(field_is)
            direction_subvector.array[:] = scale * rng.standard_normal(
                direction_subvector.getSize()
            )
            direction.restoreSubVector(field_is, direction_subvector)

        solver.snes.setSolution(state)
        jacobian, preconditioner, _jacobian_callback = solver.snes.getJacobian()
        solver.snes.computeJacobian(state, jacobian, preconditioner)
        jacobian.mult(direction, jacobian_action)

        relative_mismatches = []
        for step in (1.0e-2, 3.0e-3, 1.0e-3, 3.0e-4, 1.0e-4):
            state.copy(perturbed)
            perturbed.axpy(step, direction)
            solver.snes.computeFunction(perturbed, residual_plus)
            state.copy(perturbed)
            perturbed.axpy(-step, direction)
            solver.snes.computeFunction(perturbed, residual_minus)
            residual_plus.copy(finite_difference)
            finite_difference.axpy(-1.0, residual_minus)
            finite_difference.scale(0.5 / step)
            finite_difference.copy(mismatch)
            mismatch.axpy(-1.0, jacobian_action)
            relative_mismatches.append(
                mismatch.norm() / max(jacobian_action.norm(), 1.0e-30)
            )

        best_relative_mismatch = min(relative_mismatches)
        assert best_relative_mismatch <= 1.0e-7, relative_mismatches
    finally:
        for vector in (
            state,
            direction,
            residual_plus,
            residual_minus,
            perturbed,
            finite_difference,
            jacobian_action,
            mismatch,
        ):
            vector.destroy()


@pytest.mark.tier_a
def test_hydrostatic_momentum_sign_matches_mixture_density_gravity():
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(2, 2), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), qdegree=4
    )
    solver = _solver(mesh, "reference", nonlinear=False)
    rho_s = sympy.Integer(3000)
    rho_f = sympy.Integer(2500)
    phi = sympy.Rational(1, 10)
    gravity = sympy.Matrix([0, -10])
    mixture_force = (phi * rho_f + (1 - phi) * rho_s) * gravity
    solver.bodyforce = mixture_force
    x, y = mesh.X
    exact_pressure = mixture_force[1] * y

    momentum_f0, momentum_f1 = solver.residuals[0]
    substitutions = {
        solver.u_s.sym[0, 0]: sympy.Integer(0),
        solver.u_s.sym[0, 1]: sympy.Integer(0),
        solver.p_t.sym[0]: exact_pressure,
    }
    velocity_gradient = solver.u_s.sym.jacobian(mesh.CoordinateSystem.N)
    for row in range(mesh.dim):
        for column in range(mesh.dim):
            substitutions[velocity_gradient[row, column]] = sympy.Integer(0)
    expanded = _expand_stock_parameters(
        list(sympy.Matrix(momentum_f0)) + list(sympy.Matrix(momentum_f1)), solver
    )
    substituted = [expression.xreplace(substitutions) for expression in expanded]
    f0 = sympy.Matrix(substituted[: mesh.dim])
    f1 = sympy.Matrix(mesh.dim, mesh.dim, substituted[mesh.dim :])
    strong_residual = [
        sympy.simplify(
            f0[row]
            - sum(
                sympy.diff(f1[row, column], mesh.CoordinateSystem.N[column])
                for column in range(mesh.dim)
            )
        )
        for row in range(mesh.dim)
    ]
    pressure_gradient = sympy.Matrix(
        [sympy.diff(exact_pressure, coordinate) for coordinate in mesh.CoordinateSystem.N]
    )
    assert pressure_gradient == mixture_force
    assert strong_residual == [0] * mesh.dim
