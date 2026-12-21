"""Fast residual and Jacobian tests for TwoPhaseStokesDarcy."""

import numpy as np
import pytest
import sympy

import underworld3 as uw


pytestmark = pytest.mark.level_1

# Maximum field difference allowed between the auto-wired fieldsplit presets
# and the mumps reference solve below. Measured at np=1 over both pressure
# modes and all four presets, the worst case was 1.14e-9 (mode="total",
# preset="phys_schur_mumps"); the other seven were <= 1.11e-10. The tolerance
# leaves about tenfold headroom over that worst value.
PRESET_EQUIVALENCE_TOLERANCE = 1.0e-8


def _solver(mesh, compaction_law, nonlinear=True, **solver_parameters):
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
        **solver_parameters,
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


def _anisotropic_solver(mesh, mode, director):
    """TwoPhaseStokesDarcy on a TI-VEP solid whose two viscosities differ.

    ``eta_0 = 6`` and ``eta_1 = 2``, so the residual's divergence coefficient
    says which of the two it is: 6 for the bulk viscosity the volumetric term
    needs, 2 for the fault-plane shear viscosity ``.viscosity`` reports. The
    director is passed in so the caller can rotate it: it must be a unit
    vector, which the tensor and the divergence coefficient both assume.
    """
    u_s = uw.discretisation.MeshVariable(
        f"u_s_ti_{mode}", mesh, mesh.dim, degree=2, continuous=True
    )
    p_t = uw.discretisation.MeshVariable(
        f"p_t_ti_{mode}", mesh, 1, degree=1, continuous=True
    )
    p_f = uw.discretisation.MeshVariable(
        f"p_f_ti_{mode}", mesh, 1, degree=1, continuous=True
    )
    solver = uw.systems.TwoPhaseStokesDarcy(
        mesh,
        u_s,
        p_t,
        p_f,
        xi_inv=sympy.Integer(1),
        lambda_inv=sympy.Integer(1),
        c=sympy.Rational(2, 3),
        pressure_mode=mode,
    )
    solver.solid_model = uw.constitutive_models.TransverseIsotropicVEPFlowModel
    parameters = solver.solid_model.Parameters
    parameters.shear_viscosity_0 = sympy.Integer(6)
    parameters.shear_viscosity_1 = sympy.Integer(2)
    parameters.shear_modulus = sympy.Integer(10)
    parameters.director = director
    solver.fluid_model.Parameters.permeability = sympy.Integer(1)
    return solver


@pytest.mark.parametrize("mode", ("total", "compaction"))
@pytest.mark.parametrize(
    "director",
    (
        sympy.Matrix([sympy.Integer(1), sympy.Integer(0)]),
        sympy.Matrix([sympy.Rational(3, 5), sympy.Rational(4, 5)]),
        sympy.Matrix([sympy.Rational(-4, 5), sympy.Rational(3, 5)]),
    ),
    ids=("0deg", "53deg", "143deg"),
)
@pytest.mark.tier_b
def test_the_divergence_term_carries_the_bulk_viscosity_of_a_transverse_isotropic_solid(
    mode,
    director,
):
    r"""The momentum row's :math:`\nabla\cdot u_s` coefficient is
    :math:`\eta_0`, not the fault-plane :math:`\eta_1`.

    ``TransverseIsotropicVEPFlowModel.viscosity`` is the fault-plane shear
    viscosity :math:`\eta_1`, and the solver used it for the divergence
    correction, which is the volumetric part of the stress and belongs to the
    bulk viscosity :math:`\eta_0`. Reading the coefficient back out of
    ``_row_residuals[0]`` gives exactly 6 with the model's two viscosities at
    6 and 2: the response to a volumetric strain rate was a third of what the
    tensor gives it.

    With no timestep the model is in the viscous limit, where BDF's
    :math:`\eta_0` is the parameter itself, so the coefficient is a plain
    number and the assertion is exact.

    The director is rotated over three unit orientations -- 0, 53 and 143
    degrees -- because the anisotropic correction is trace-free for a unit
    director, so the volumetric coefficient must not move with it. A director
    that was not unit would break the tensor as well as this coefficient, which
    is why the vector is unit here and not an arbitrary pair.
    """
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(2, 2), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), qdegree=3
    )
    solver = _anisotropic_solver(mesh, mode, director)
    parameters = solver.solid_model.Parameters
    eta_0 = sympy.Integer(6)
    eta_1 = sympy.Integer(2)
    parameter_values = {
        parameter: parameter.sym
        for parameter in (
            parameters.shear_viscosity_0,
            parameters.shear_viscosity_1,
        )
    }
    bulk = sympy.simplify(
        sympy.sympify(solver.solid_model.divergence_viscosity).xreplace(
            parameter_values
        )
    )
    assert bulk == eta_0, "the model is not in the viscous limit this test reads"

    # Reading the residuals refreshes `_row_residuals` from the stock models.
    solver.residuals
    _momentum_f0, momentum_f1 = solver._row_residuals[0]
    momentum_f1 = sympy.Matrix(momentum_f1)
    divergence = sympy.trace(sympy.Matrix(solver.Unknowns.L))
    if mode == "total":
        pressure = solver.p_t.sym[0]
    else:
        pressure = solver.p_t.sym[0] + solver.p_f.sym[0]
    stress = sympy.Matrix(solver.solid_model.flux).T

    # f1 = stress - pressure*I - c*eta_div*div(u_s)*I. Everything but the
    # divergence term cancels, leaving its coefficient.
    volumetric = sympy.simplify(momentum_f1[0, 0] - stress[0, 0] + pressure)
    coefficient = sympy.simplify(-volumetric / (solver.c * divergence))
    coefficient = coefficient.xreplace(parameter_values)
    assert coefficient == eta_0
    assert coefficient != eta_1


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


@pytest.mark.tier_a
def test_field_names_must_work_as_petsc_option_prefixes():
    """A name that breaks the option prefix is refused at construction.

    The DM field name becomes ``fieldsplit_<name>_...`` in the options
    database, so whitespace, a comma or ``=`` would split or truncate the
    option and the presets would silently stop applying. The guard is the
    alternative to discovering that through a solver that quietly falls back
    to PETSc's defaults.
    """
    for bad_name in ("fluid p", "fluid,p", "fluid=p"):
        uw.reset_default_model()
        mesh = uw.meshing.StructuredQuadBox(
            elementRes=(1, 1), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), qdegree=3
        )
        u_s = uw.discretisation.MeshVariable("guard_u_s", mesh, 2, degree=2)
        p_t = uw.discretisation.MeshVariable("guard_p_t", mesh, 1, degree=1)
        p_f = uw.discretisation.MeshVariable(bad_name, mesh, 1, degree=1)
        with pytest.raises(ValueError, match="option prefix"):
            uw.systems.TwoPhaseStokesDarcy(
                mesh,
                u_s,
                p_t,
                p_f,
                xi_inv=sympy.Rational(1, 10),
                lambda_inv=sympy.Float("1e-8"),
            )


@pytest.mark.tier_b
def test_a_degree_0_fluid_pressure_needs_an_explicit_projection_field():
    """A degree-0 ``p_f`` has no lower degree for the Darcy velocity to use.

    The projected velocity is built on ``p_f.degree - 1``, so a degree-0
    pressure asked PETSc for a degree -1 element and failed inside the element
    constructor. The refusal says which field and which way out: pass
    ``v_Field``, at whatever degree the caller wants.
    """
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(2, 2), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), qdegree=3
    )
    u_s = uw.discretisation.MeshVariable("dg_u_s", mesh, 2, degree=2)
    p_t = uw.discretisation.MeshVariable("dg_p_t", mesh, 1, degree=1)
    p_f = uw.discretisation.MeshVariable("dg_p_f", mesh, 1, degree=0)
    with pytest.raises(ValueError, match="degree 1 or higher"):
        uw.systems.TwoPhaseStokesDarcy(
            mesh,
            u_s,
            p_t,
            p_f,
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


def _build_saddle_test_solver(mesh, mode, eta_value):
    u_s = uw.discretisation.MeshVariable(
        f"u_s_spc_{mode}", mesh, mesh.dim, degree=2, continuous=True
    )
    p_t = uw.discretisation.MeshVariable(
        f"p_t_spc_{mode}", mesh, 1, degree=1, continuous=True
    )
    p_f = uw.discretisation.MeshVariable(
        f"p_f_spc_{mode}", mesh, 1, degree=1, continuous=True
    )
    solver = uw.systems.TwoPhaseStokesDarcy(
        mesh,
        u_s,
        p_t,
        p_f,
        xi_inv=sympy.Integer(1),
        lambda_inv=sympy.Integer(1),
        pressure_mode=mode,
    )
    solver.solid_model.Parameters.shear_viscosity_0 = eta_value
    solver.fluid_model.Parameters.permeability = sympy.Integer(1)
    solver.bodyforce = sympy.Matrix([0, -1])
    solver.add_dirichlet_bc((0.0, 0.0), "Bottom", field_id=0)
    solver.add_dirichlet_bc((0.0, 0.0), "Top", field_id=0)
    solver.add_dirichlet_bc((0.0, None), "Left", field_id=0)
    solver.add_dirichlet_bc((0.0, None), "Right", field_id=0)
    solver.add_dirichlet_bc(0.0, "Top", field_id=2)
    solver.saddle_preconditioner = sympy.Integer(1) / eta_value
    return solver


def _reset_options(solver):
    """Remove every option currently set on the solver's prefixed options.

    ``PETSc.Options.clear()`` is a no-op on a prefixed viewer in petsc4py
    3.25: keys written through ``__setitem__`` survive it, so a configuration
    used to inherit the constructor's ``mumps`` preset and whatever the
    previous configuration had set. Deleting the keys one by one is a real
    reset.
    """
    opts = solver.petsc_options
    for key in list(opts.getAll()):
        opts.delValue(key)


def _configure_a11_split1(solver):
    """Physics split ``[(u_s, p_t) | p_f]``, multiplicative, inner Schur on a11.

    The prefixes come from ``_split_prefix`` rather than written out, because
    PETSc names a one-field split after the DM field and a multi-field split
    after its position. Literals here would go inert the moment the field
    names differ, which is what happened to the presets themselves.
    """
    opts = solver.petsc_options
    _reset_options(solver)
    physics = solver._split_prefix((0, 1), 0)
    fluid = solver._split_prefix((2,), 1)
    velocity = physics + solver._split_prefix((0,), 0)
    solid_pressure = physics + solver._split_prefix((1,), 1)
    opts["snes_rtol"] = 1.0e-9
    opts["ksp_type"] = "fgmres"
    opts["ksp_rtol"] = 1.0e-9
    opts["pc_type"] = "fieldsplit"
    opts["pc_fieldsplit_type"] = "multiplicative"
    opts["pc_fieldsplit_0_fields"] = "0,1"
    opts["pc_fieldsplit_1_fields"] = "2"
    opts["pc_fieldsplit_diag_use_amat"] = None
    opts["pc_fieldsplit_off_diag_use_amat"] = None
    opts[f"{physics}ksp_type"] = "fgmres"
    opts[f"{physics}ksp_rtol"] = 1.0e-6
    opts[f"{physics}pc_type"] = "fieldsplit"
    opts[f"{physics}pc_fieldsplit_type"] = "schur"
    opts[f"{physics}pc_fieldsplit_schur_fact_type"] = "lower"
    opts[f"{physics}pc_fieldsplit_schur_precondition"] = "a11"
    opts[f"{physics}pc_fieldsplit_diag_use_amat"] = None
    opts[f"{physics}pc_fieldsplit_off_diag_use_amat"] = None
    opts[f"{velocity}ksp_type"] = "preonly"
    opts[f"{velocity}pc_type"] = "gamg"
    opts[f"{solid_pressure}ksp_type"] = "preonly"
    opts[f"{solid_pressure}pc_type"] = "bjacobi"
    opts[f"{fluid}ksp_type"] = "preonly"
    opts[f"{fluid}pc_type"] = "gamg"


def _configure_a11_split2(solver):
    """Velocity split ``[u_s | (p_t, p_f)]``, Schur on a11, BJacobi/ILU inner."""
    opts = solver.petsc_options
    _reset_options(solver)
    velocity = solver._split_prefix((0,), 0)
    pressure_pair = solver._split_prefix((1, 2), 1)
    opts["snes_rtol"] = 1.0e-9
    opts["ksp_type"] = "fgmres"
    opts["ksp_rtol"] = 1.0e-9
    opts["pc_type"] = "fieldsplit"
    opts["pc_fieldsplit_type"] = "schur"
    opts["pc_fieldsplit_schur_fact_type"] = "lower"
    opts["pc_fieldsplit_schur_precondition"] = "a11"
    opts["pc_fieldsplit_diag_use_amat"] = None
    opts["pc_fieldsplit_off_diag_use_amat"] = None
    opts["pc_fieldsplit_0_fields"] = "0"
    opts["pc_fieldsplit_1_fields"] = "1,2"
    opts[f"{velocity}ksp_type"] = "preonly"
    opts[f"{velocity}pc_type"] = "gamg"
    opts[f"{pressure_pair}ksp_type"] = "fgmres"
    opts[f"{pressure_pair}ksp_rtol"] = 1.0e-6
    opts[f"{pressure_pair}pc_type"] = "bjacobi"
    opts[f"{pressure_pair}sub_pc_type"] = "ilu"


@pytest.mark.tier_a
@pytest.mark.parametrize("mode", ("total", "compaction"))
def test_saddle_preconditioner_separates_pmat_from_amat(mode):
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(4, 4), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0)
    )
    solver = _build_saddle_test_solver(mesh, mode, sympy.Integer(100))

    _configure_a11_split1(solver)
    solver.solve(zero_init_guess=True)
    jac, pmat = solver.snes.getJacobian()[:2]
    diff = pmat - jac
    is_pt = solver._subdict[solver.p_t.name][0]
    d_pt = diff.createSubMatrix(is_pt, is_pt)
    assert diff.norm() > 0.0
    assert abs(d_pt.norm() - diff.norm()) <= 1.0e-12 * diff.norm()
    assert d_pt.getDiagonal().min()[1] > 0.0
    d_pt.destroy()
    diff.destroy()

    _configure_a11_split2(solver)
    solver.solve(zero_init_guess=True)
    jac2, pmat2 = solver.snes.getJacobian()[:2]
    diff2 = pmat2 - jac2
    is_pt2 = solver._subdict[solver.p_t.name][0]
    is_pf2 = solver._subdict[solver.p_f.name][0]
    d2_11 = diff2.createSubMatrix(is_pt2, is_pt2)
    d2_12 = diff2.createSubMatrix(is_pt2, is_pf2)
    if mode == "compaction":
        assert d2_12.norm() > 0.0
        assert d2_12.getSize() == (is_pt2.getSize(), is_pf2.getSize())
        assert abs(np.hypot(d2_11.norm(), d2_12.norm()) - diff2.norm()) <= 1.0e-12 * diff2.norm()
    else:
        assert d2_12.norm() == 0.0
        assert abs(d2_11.norm() - diff2.norm()) <= 1.0e-12 * diff2.norm()
    d2_11.destroy()
    d2_12.destroy()
    diff2.destroy()

    _reset_options(solver)
    solver.petsc_options["pc_type"] = "lu"
    solver.solve(zero_init_guess=True)
    jac_lu, pmat_lu = solver.snes.getJacobian()[:2]
    assert (pmat_lu - jac_lu).norm() == 0.0


@pytest.mark.tier_a
@pytest.mark.parametrize("mode", ("total", "compaction"))
def test_saddle_preconditioner_fieldsplit_a11_matches_lu(mode):
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(4, 4), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0)
    )
    solver = _build_saddle_test_solver(mesh, mode, sympy.Integer(100))
    edot = solver.Unknowns.E
    inv2 = sympy.Integer(0)
    for row in range(mesh.dim):
        for col in range(mesh.dim):
            inv2 += edot[row, col] ** 2
    eta_nl = sympy.Integer(100) / (
        sympy.Integer(1) + sympy.Integer(10) * sympy.sqrt(sympy.Rational(1, 2) * inv2 + sympy.Float("1e-6"))
    )
    solver.solid_model.Parameters.shear_viscosity_0 = eta_nl
    solver.saddle_preconditioner = sympy.Integer(1) / eta_nl

    solver.petsc_options["pc_type"] = "lu"
    solver.solve(zero_init_guess=True)
    u_ref = np.array(solver.u_s.array, copy=True)
    pt_ref = np.array(solver.p_t.array, copy=True)
    pf_ref = np.array(solver.p_f.array, copy=True)

    for configure_fn in (_configure_a11_split1, _configure_a11_split2):
        configure_fn(solver)
        solver.solve(zero_init_guess=True)
        err = max(
            np.max(np.abs(np.asarray(solver.u_s.array) - u_ref)),
            np.max(np.abs(np.asarray(solver.p_t.array) - pt_ref)),
            np.max(np.abs(np.asarray(solver.p_f.array) - pf_ref)),
        )
        assert err <= 1.0e-7, f"{mode} {configure_fn.__name__} err={err}"


@pytest.mark.tier_a
@pytest.mark.parametrize("mode", ("total", "compaction"))
def test_solver_preset_defaults_cleanup_and_nonlinear_equivalence(mode):
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(4, 4), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0)
    )
    u_s = uw.discretisation.MeshVariable(
        f"u_s_pre_{mode}", mesh, mesh.dim, degree=2, continuous=True
    )
    p_t = uw.discretisation.MeshVariable(
        f"p_t_pre_{mode}", mesh, 1, degree=1, continuous=True
    )
    p_f = uw.discretisation.MeshVariable(
        f"p_f_pre_{mode}", mesh, 1, degree=1, continuous=True
    )
    solver = uw.systems.TwoPhaseStokesDarcy(
        mesh,
        u_s,
        p_t,
        p_f,
        xi_inv=sympy.Integer(1),
        lambda_inv=sympy.Integer(1),
        pressure_mode=mode,
    )
    assert solver.solver_preset == "mumps"
    assert solver.petsc_options.getAll()["pc_type"] == "lu"
    assert solver.petsc_options.getAll()["pc_factor_mat_solver_type"] == "mumps"

    with pytest.raises(ValueError):
        solver.solver_preset = "not_a_preset"

    edot = solver.Unknowns.E
    inv2 = sympy.Integer(0)
    for row in range(mesh.dim):
        for col in range(mesh.dim):
            inv2 += edot[row, col] ** 2
    eta_nl = sympy.Integer(100) / (
        sympy.Integer(1)
        + sympy.Integer(10) * sympy.sqrt(sympy.Rational(1, 2) * inv2 + sympy.Float("1e-6"))
    )
    solver.solid_model.Parameters.shear_viscosity_0 = eta_nl
    solver.fluid_model.Parameters.permeability = sympy.Integer(1)
    solver.bodyforce = sympy.Matrix([0, -1])
    solver.add_dirichlet_bc((0.0, 0.0), "Bottom", field_id=0)
    solver.add_dirichlet_bc((0.0, 0.0), "Top", field_id=0)
    solver.add_dirichlet_bc((0.0, None), "Left", field_id=0)
    solver.add_dirichlet_bc((0.0, None), "Right", field_id=0)
    solver.add_dirichlet_bc(0.0, "Top", field_id=2)

    solver.solve(zero_init_guess=True)
    assert int(solver.snes.getConvergedReason()) > 0, "mumps reference solve did not converge"
    u_ref = np.array(solver.u_s.array, copy=True)
    pt_ref = np.array(solver.p_t.array, copy=True)
    pf_ref = np.array(solver.p_f.array, copy=True)

    # Without manually setting saddle_preconditioner, fieldsplit presets auto-wire 1 / solid_model.viscosity
    for preset in ("phys_schur_mumps", "phys_mult_a11", "vel_schur_a11_mumps", "vel_schur_a11"):
        solver.solver_preset = preset
        solver.solve(zero_init_guess=True)
        assert int(solver.snes.getConvergedReason()) > 0
        if preset == "phys_mult_a11":
            # The auto-wire is real: the getter reports the viscosity the Pmat
            # carries, and the assembled Pmat is not the Amat.
            assert solver._effective_saddle_preconditioner() is not None
            amat, pmat = solver.snes.getJacobian()[:2]
            difference = pmat - amat
            try:
                assert difference.norm() > 0.0
            finally:
                difference.destroy()
        err = max(
            np.max(np.abs(np.asarray(solver.u_s.array) - u_ref)),
            np.max(np.abs(np.asarray(solver.p_t.array) - pt_ref)),
            np.max(np.abs(np.asarray(solver.p_f.array) - pf_ref)),
        )
        assert err <= PRESET_EQUIVALENCE_TOLERANCE, f"{mode} {preset} err={err}"

    # Switching back to mumps cleans out all fieldsplit_* keys
    solver.solver_preset = "mumps"
    remaining = solver.petsc_options.getAll()
    assert not any(k.startswith(("pc_fieldsplit", "fieldsplit_")) for k in remaining)
    assert remaining["pc_type"] == "lu"


def _fieldsplit_subsolvers(ksp):
    """``(options prefix, ksp type, pc type)`` for a KSP and its sub-KSPs.

    PETSc gives each field split's sub-KSP an options prefix built from the
    split's name, so the prefix recorded here is the one the preset's options
    must match for them to apply at all.
    """
    rows = [(ksp.getOptionsPrefix() or "", ksp.getType(), ksp.getPC().getType())]
    pc = ksp.getPC()
    if pc.getType() != "fieldsplit":
        return rows
    for sub_ksp in pc.getFieldSplitSubKSP():
        rows.extend(_fieldsplit_subsolvers(sub_ksp))
    return rows


@pytest.mark.tier_a
@pytest.mark.parametrize(
    ("preset", "expected"),
    (
        (
            "phys_mult_a11",
            {
                "": ("fgmres", "fieldsplit"),
                "fieldsplit_0_": ("fgmres", "fieldsplit"),
                "fieldsplit_0_fieldsplit_velocity_": ("preonly", "gamg"),
                "fieldsplit_0_fieldsplit_solid_pressure_": ("preonly", "bjacobi"),
                "fieldsplit_fluid_pressure_": ("preonly", "gamg"),
            },
        ),
        (
            "vel_schur_a11",
            {
                "": ("fgmres", "fieldsplit"),
                "fieldsplit_velocity_": ("preonly", "gamg"),
                "fieldsplit_1_": ("preonly", "fieldsplit"),
                "fieldsplit_1_fieldsplit_solid_pressure_": ("preonly", "bjacobi"),
                "fieldsplit_1_fieldsplit_fluid_pressure_": ("preonly", "gamg"),
            },
        ),
    ),
)
def test_preset_prefixes_follow_dm_field_names(preset, expected):
    r"""A preset reaches its sub-solvers under whatever the variables are called.

    A fieldsplit preset applies only where the option prefixes match the names
    PETSc gives the sub-solvers, and PETSc takes a single-field split's name
    from the DM field rather than from the split's position. The setter once
    wrote those names as literals (``fieldsplit_u_s_``, ``fieldsplit_p_t_``,
    ``fieldsplit_p_f_``), so every option stopped applying the moment the field
    names changed and the sub-solvers silently fell back to PETSc's defaults,
    ``gmres`` with ``ilu``. The DM field names are now taken from the
    ``MeshVariable`` names, so naming these ``velocity``,
    ``solid_pressure`` and ``fluid_pressure`` is the whole test: the prefixes
    must follow them and the live KSP tree must still show GAMG on the velocity
    and fluid-pressure splits and ``preonly``/``bjacobi`` on the solid-pressure
    split.
    """
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(4, 4), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0)
    )
    u_s = uw.discretisation.MeshVariable(
        "velocity", mesh, mesh.dim, degree=2, continuous=True
    )
    p_t = uw.discretisation.MeshVariable(
        "solid_pressure", mesh, 1, degree=1, continuous=True
    )
    p_f = uw.discretisation.MeshVariable(
        "fluid_pressure", mesh, 1, degree=1, continuous=True
    )
    solver = uw.systems.TwoPhaseStokesDarcy(
        mesh,
        u_s,
        p_t,
        p_f,
        xi_inv=sympy.Integer(1),
        lambda_inv=sympy.Integer(1),
        pressure_mode="total",
    )
    solver.solid_model.Parameters.shear_viscosity_0 = sympy.Integer(100)
    solver.fluid_model.Parameters.permeability = sympy.Integer(1)
    solver.bodyforce = sympy.Matrix([0, -1])
    solver.add_dirichlet_bc((0.0, 0.0), "Bottom", field_id=0)
    solver.add_dirichlet_bc((0.0, 0.0), "Top", field_id=0)
    solver.add_dirichlet_bc((0.0, None), "Left", field_id=0)
    solver.add_dirichlet_bc((0.0, None), "Right", field_id=0)
    solver.add_dirichlet_bc(0.0, "Top", field_id=2)

    # The preset is chosen after the variables exist, so its prefixes are
    # written from the names they carry into the DM.
    solver.solver_preset = preset
    solver.solve(zero_init_guess=True)
    assert int(solver.snes.getConvergedReason()) > 0

    outer_ksp = solver.snes.getKSP()
    outer_ksp.setUp()
    prefix = solver.petsc_options_prefix
    subsolvers = {
        options_prefix.removeprefix(prefix): (ksp_type, pc_type)
        for options_prefix, ksp_type, pc_type in _fieldsplit_subsolvers(outer_ksp)
    }
    assert subsolvers == expected


def _hydrostatic_column(model_class=None, stress_transport=None, units=None,
                        scales=None, plane_strain=True, c=None, **parameters):
    """Hydrostatic column with a chosen solid model; return the solver.

    The fluid weight is left in ``darcy_source`` so the solid carries the column
    alone, which makes the vertical velocity a direct readout of the solid
    response: stiffer means slower. ``stress_transport`` is set before the model
    because assigning the model is what creates the history.

    ``units`` gives the fields their dimensions (velocity, ``p_t``, ``p_f``) in a
    model with reference quantities of one SI unit each, so a boundary value has
    a dimension to be checked against and the column solves in the same numbers
    as the dimensionless one. The parameters then need units too. ``scales``
    replaces those reference quantities one at a time, for a test that has to
    tell a converted value from the raw magnitude it came from: a scale of one
    makes the two the same number.
    """
    uw.reset_default_model()
    units = units or (None, None, None)
    if units[0] is not None:
        reference = {
            "length": uw.quantity(1, "m"),
            "velocity": uw.quantity(1, "m/s"),
            "pressure": uw.quantity(1, "Pa"),
        }
        reference.update(scales or {})
        uw.get_default_model().set_reference_quantities(**reference)
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(8, 8), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0)
    )
    variable = uw.discretisation.MeshVariable
    u_s = variable("u_s_model", mesh, mesh.dim, degree=2, continuous=True, units=units[0])
    p_t = variable("p_t_model", mesh, 1, degree=1, continuous=True, units=units[1])
    p_f = variable("p_f_model", mesh, 1, degree=1, continuous=True, units=units[2])
    if units[0] is None:
        xi_inv = lambda_inv = sympy.Integer(1)
    else:
        # A dimensional coefficient needs units in a model with reference
        # quantities. One model unit of 1/(Pa s) is the model's own scale for
        # that dimension, which keeps the column's numbers the same whatever
        # the reference quantities are.
        coupling_scale = uw.get_default_model().get_scale_for_dimensionality(
            uw.units("1/(Pa*s)").dimensionality
        )
        xi_inv = lambda_inv = uw.quantity(
            coupling_scale.magnitude, str(coupling_scale.units)
        )
    solver_parameters = {"plane_strain": plane_strain}
    if c is not None:
        solver_parameters["c"] = c
    solver = uw.systems.TwoPhaseStokesDarcy(
        mesh,
        u_s,
        p_t,
        p_f,
        xi_inv=xi_inv,
        lambda_inv=lambda_inv,
        **solver_parameters,
    )
    if stress_transport is not None:
        solver.stress_transport = stress_transport
    if model_class is not None:
        solver.solid_model = model_class
    if units[0] is None:
        viscosity, permeability, bodyforce = (
            sympy.Integer(100), sympy.Integer(1), sympy.Matrix([0, -1])
        )
    else:
        # A parameter and a body force with units: a bare number is ambiguous
        # in a model with reference quantities.
        viscosity = uw.quantity(100, "Pa*s")
        permeability = uw.quantity(1, "m**2")
        bodyforce = (0, uw.quantity(-1, "Pa/m"))
    solver.solid_model.Parameters.shear_viscosity_0 = viscosity
    for parameter, value in parameters.items():
        setattr(solver.solid_model.Parameters, parameter, value)
    solver.fluid_model.Parameters.permeability = permeability
    solver.bodyforce = bodyforce
    for boundary in ("Bottom", "Top"):
        solver.add_dirichlet_bc((0.0, 0.0), boundary, field_id=0)
    for boundary in ("Left", "Right"):
        solver.add_dirichlet_bc((0.0, None), boundary, field_id=0)
    solver.add_dirichlet_bc(0.0, "Top", field_id=2)
    return solver


def _settle_with_solid_model(model_class=None, timestep=None, steps=1, **parameters):
    """Solve the hydrostatic column ``steps`` times; return the solver and max |u_y|.

    ``timestep`` is given to every solve, so a solid model that carries a stress
    history advances it across the steps and the last velocity read out is the
    one the final step settled on.
    """
    solver = _hydrostatic_column(model_class, **parameters)
    for _ in range(steps):
        solver.solve(zero_init_guess=True, timestep=timestep)
        assert int(solver.snes.getConvergedReason()) > 0
    vertical = np.asarray(solver.u_s.array)[:, 0, 1]
    return solver, float(np.abs(vertical).max())


@pytest.mark.tier_a
def test_viscoplastic_solid_model_yields_and_speeds_the_flow():
    """A yield stress above the stress reproduces the viscous solve; below it, it speeds it up.

    The Stokes--Darcy rows pass the constitutive model's effective viscosity
    through unchanged, so the yield reaches the solution rather than being
    carried as a parameter. Measured: unyielded 9.338408e-04, the same value as
    the viscous solve to six figures; yielded 9.348333e-04, 0.106% faster, in
    three Newton iterations against one. The yield invariant is the
    plane-strain deviatoric one, so the small volumetric part of the column does
    not inflate it; the speed-up is a little larger than the in-plane deviatoric
    invariant gave, and below what the full contraction gave.
    """
    _, viscous = _settle_with_solid_model()
    _, unyielded = _settle_with_solid_model(
        uw.constitutive_models.ViscoPlasticFlowModel,
        yield_stress=sympy.Integer(10**9),
    )
    assert unyielded == pytest.approx(viscous, rel=1.0e-9)

    solver, yielded = _settle_with_solid_model(
        uw.constitutive_models.ViscoPlasticFlowModel,
        yield_stress=sympy.Integer(1),
    )
    assert yielded == pytest.approx(9.348333e-4, rel=1.0e-5)
    assert yielded > 1.0008 * viscous
    assert int(solver.snes.getIterationNumber()) > 1


@pytest.mark.tier_b
def test_a_viscoelastic_model_requires_a_timestep():
    """A solid model that declares a stress history makes ``timestep`` mandatory.

    Before the solver carried the history itself, the viscoelastic model solved
    happily without a timestep and silently dropped the Maxwell term. The raise
    is the fix: the message names ``timestep`` and what it is for.
    """
    solver = _hydrostatic_column(
        uw.constitutive_models.ViscoElasticPlasticFlowModel,
        shear_modulus=sympy.Integer(100),
    )
    assert solver.Unknowns.DFDt is not None
    with pytest.raises(ValueError, match="timestep"):
        solver.solve(zero_init_guess=True)


@pytest.mark.tier_b
def test_maxwell_stress_history_is_carried_between_steps():
    """The solver keeps the solid's stress between steps, so step two is not step one.

    ``eta = 100`` and ``dt = 1``, so a modulus of 100 is one relaxation time per
    step and the elastic memory matters; ``1e12`` relaxes within a step and the
    history cannot matter. Measured at mu = 100: a fresh column's first step
    gives 1.860420e-03 (twice the viscous 9.338408e-04, as the first step starts
    from zero history), the same column's second step gives 9.374190e-04, a
    relative difference of 4.96e-01, and the third step is 9.338512e-04, so the
    transient settles at the viscous rate rather than the 7.477e-04 the
    uncorrected history left it oscillating around. At mu = 1e12 the two steps
    agree to 1.49e-10. The comparison assumes the BDF coefficients are
    step-invariant: ``ViscoElasticPlasticFlowModel`` defaults to order 1, so
    they are, and the stiff-modulus pair is a genuine control rather than a
    second moving part.
    """
    solver, first = _settle_with_solid_model(
        uw.constitutive_models.ViscoElasticPlasticFlowModel,
        timestep=sympy.Integer(1),
        shear_modulus=sympy.Integer(100),
    )
    history = solver.Unknowns.DFDt
    assert history is not None
    stored = max(float(np.abs(np.asarray(level.array)).max()) for level in history.psi_star)
    assert stored > 0.0
    print(f"stored stress after one step: {stored:.6e}, first-step velocity: {first:.6e}")

    # Same parameters, same one-step solve: reproduced exactly, so the
    # difference below is the history and not the solver being restless.
    _, fresh = _settle_with_solid_model(
        uw.constitutive_models.ViscoElasticPlasticFlowModel,
        timestep=sympy.Integer(1),
        shear_modulus=sympy.Integer(100),
    )
    assert fresh == pytest.approx(first, rel=1.0e-9)

    _, second = _settle_with_solid_model(
        uw.constitutive_models.ViscoElasticPlasticFlowModel,
        timestep=sympy.Integer(1),
        steps=2,
        shear_modulus=sympy.Integer(100),
    )
    relative_change = abs(second - first) / abs(first)
    print(f"second-step velocity: {second:.6e}, relative change: {relative_change:.6e}")
    assert 0.4 < relative_change < 0.6

    # A modulus far above eta/dt relaxes inside one step: two identical steps
    # then agree, which is the check that the history is not merely noise.
    _, stiff_one = _settle_with_solid_model(
        uw.constitutive_models.ViscoElasticPlasticFlowModel,
        timestep=sympy.Integer(1),
        shear_modulus=sympy.Integer(10**12),
    )
    _, stiff_two = _settle_with_solid_model(
        uw.constitutive_models.ViscoElasticPlasticFlowModel,
        timestep=sympy.Integer(1),
        steps=2,
        shear_modulus=sympy.Integer(10**12),
    )
    print(f"stiff one step: {stiff_one:.6e}, two steps: {stiff_two:.6e}")
    assert stiff_two == pytest.approx(stiff_one, rel=1.0e-8)


@pytest.mark.tier_b
def test_changing_c_after_a_history_solve_re_records_the_history_source():
    """Changing ``c`` after a history-bearing solve re-records ``DFDt.psi_fn``.

    The history source bakes the divergence correction
    ``c * eta_div * div(u_s) * I`` into ``DFDt.psi_fn`` when the history is
    prepared. A solve leaves the constitutive model marked set up, so the
    ``c`` setter must clear that flag for the next prepare to record the new
    correction.
    """
    solver, _ = _settle_with_solid_model(
        uw.constitutive_models.ViscoElasticPlasticFlowModel,
        timestep=sympy.Integer(1),
        shear_modulus=sympy.Integer(100),
    )
    history = solver.Unknowns.DFDt
    assert history is not None
    before = sympy.Matrix(history.psi_fn)
    solver.c = sympy.Integer(1)
    assert solver.constitutive_model._solver_is_setup is False
    solver.solve(zero_init_guess=True, timestep=sympy.Integer(1))
    assert int(solver.snes.getConvergedReason()) > 0
    after = sympy.Matrix(history.psi_fn)
    expected = sympy.Matrix(solver._stress_history_record(solver.constitutive_model).T)
    assert after != before
    assert after == expected


@pytest.mark.tier_b
def test_maxwell_steady_creep_is_the_viscous_rate_at_any_modulus():
    """A Maxwell body under constant load creeps at the viscous rate whatever mu is.

    The momentum row subtracts the divergence correction
    ``-c * eta_div * div(u) * I`` from the solid flux, so the stress history
    has to commit the memory part of the corrected stress. If it stores the
    uncorrected constitutive flux the volumetric part never relaxes and the
    steady creep rate depends on the elastic modulus. Measured on the column at
    eta = 100, dt = 1 against the viscous 9.338408e-04: at mu = 10, 30 steps
    give 9.337559e-04 (ratio 0.9999, gap 9.1e-5, asserted at 2e-4); at
    mu = 100, 14 steps give 9.338413e-04 (ratio 1.000000); before the fix the
    ratios were 0.6883 and 0.8006. At mu * dt = eta (mu = 100) the first step
    starts from zero history at twice the viscous rate and the second step is
    within 1% of it, 9.374190e-04 (ratio 1.0038), instead of the 4.759160e-04
    the uncorrected history gave. The viscous column is also pinned to its
    fixed baseline 9.338408e-04, so a change to both paths cannot pass.
    """
    _, viscous = _settle_with_solid_model()
    assert viscous == pytest.approx(9.338408e-4, rel=1.0e-5)
    _, soft = _settle_with_solid_model(
        uw.constitutive_models.ViscoElasticPlasticFlowModel,
        timestep=sympy.Integer(1),
        steps=30,
        shear_modulus=sympy.Integer(10),
    )
    assert soft == pytest.approx(viscous, rel=2.0e-4)

    _, stiffer = _settle_with_solid_model(
        uw.constitutive_models.ViscoElasticPlasticFlowModel,
        timestep=sympy.Integer(1),
        steps=14,
        shear_modulus=sympy.Integer(100),
    )
    assert stiffer == pytest.approx(viscous, rel=1.0e-4)

    _, second = _settle_with_solid_model(
        uw.constitutive_models.ViscoElasticPlasticFlowModel,
        timestep=sympy.Integer(1),
        steps=2,
        shear_modulus=sympy.Integer(100),
    )
    assert second == pytest.approx(viscous, rel=0.01)


def _field_dofs(mesh, field_id):
    """The mesh local-vector slots one field occupies, from its local section."""
    section = mesh.dm.getLocalSection()
    start, end = section.getChart()
    slots = []
    for point in range(start, end):
        dof = section.getFieldDof(point, field_id)
        offset = section.getFieldOffset(point, field_id)
        slots.extend(range(offset, offset + dof))
    return np.asarray(slots)


@pytest.mark.tier_b
def test_the_assembled_auxiliary_vector_carries_the_advanced_stress():
    r"""The stress the hook writes is the stress the SNES assembles from.

    ``_before_snes_solve`` advances the history after the mesh local vector has
    been packed and attached as the DM's auxiliary vector, so the first residual
    of the step is assembled from whatever that vector holds. The Eulerian
    transport is what makes the lag observable: it rewrites the stored stress in
    place and runs no nested solve that would repack the vector on its way (the
    semi-Lagrangian and integration-point histories run a projection that does,
    which hides the lag behind a coincidence).

    Measured on the column at eta = mu = 100, dt = 1, on the second step: the
    transport moves the stored stress by up to 2.802e-03, and the auxiliary
    vector the DM holds carries the moved value exactly, dof for dof.
    """
    solver = _hydrostatic_column(
        uw.constitutive_models.ViscoElasticPlasticFlowModel,
        stress_transport="eulerian",
        shear_modulus=sympy.Integer(100),
    )
    history = solver.Unknowns.DFDt.psi_star[0]
    solver.solve(zero_init_guess=True, timestep=sympy.Integer(1))
    assert int(solver.snes.getConvergedReason()) > 0
    # The stress the packed vector holds going into the step below; the hook
    # is what changes it.
    carried_before = np.array(history.vec.array).copy()

    observed = {}

    def capture(global_vector, divergence_retries, verbose):
        # The mesh local vector is the one SNES_MixedField.solve attaches as the
        # DM's auxiliary vector, so what it holds is what the residual sees.
        observed["stale"] = solver.mesh._stale_lvec
        observed["carried"] = np.array(solver.mesh._lvec.array)[slots]
        observed["advanced"] = np.array(history.vec.array).copy()
        return original(global_vector, divergence_retries, verbose)

    slots = _field_dofs(solver.mesh, history.field_id)
    original = solver._snes_solve_with_retries
    solver._snes_solve_with_retries = capture
    solver.solve(zero_init_guess=True, timestep=sympy.Integer(1))

    # The hook wrote something: without this the comparison below is vacuous.
    assert not np.array_equal(carried_before, observed["advanced"])
    assert np.array_equal(observed["carried"], observed["advanced"]), (
        "the local vector the step is assembled from does not hold the stress "
        "the hook advanced it to"
    )
    assert observed["stale"] is False, (
        "the mesh local vector is marked stale when the SNES starts, so the "
        "step is assembled from pre-advance fields"
    )


@pytest.mark.tier_b
def test_swapping_to_a_model_without_a_history_warns_that_it_stops():
    """A viscous model given to a solver that has a history warns, and stops it.

    The swap is legitimate -- a model can lose its memory -- but the history on
    ``Unknowns.DFDt`` stays where it was, so ``tau`` would keep reporting the
    frozen stress while the solve no longer advances it. The warning names that;
    the observable below is that the next solve needs no timestep at all.
    """
    solver, _ = _settle_with_solid_model(
        uw.constitutive_models.ViscoElasticPlasticFlowModel,
        timestep=sympy.Integer(1),
        shear_modulus=sympy.Integer(100),
    )
    assert solver.Unknowns.DFDt is not None
    with pytest.warns(RuntimeWarning, match="no longer advanced"):
        solver.solid_model = uw.constitutive_models.ViscousFlowModel
    assert solver.Unknowns.DFDt is not None
    solver.solve(zero_init_guess=True)
    assert int(solver.snes.getConvergedReason()) > 0


@pytest.mark.tier_b
def test_an_order_2_model_replaces_an_unused_order_1_history():
    """An order-2 model gets an order-2 history while nothing is stored in it.

    The history is created when a model is assigned, so replacing an order-1
    model with an order-2 one would otherwise leave the order-1 history in
    place and run the model at order 1 without saying so.
    """
    solver = _hydrostatic_column(
        uw.constitutive_models.ViscoElasticPlasticFlowModel,
        shear_modulus=sympy.Integer(100),
    )
    assert solver.Unknowns.DFDt.order == 1
    solver.solid_model = uw.constitutive_models.ViscoElasticPlasticFlowModel(
        solver.Unknowns, order=2
    )
    assert solver.Unknowns.DFDt.order == 2
    assert solver.solid_model.order == 2


@pytest.mark.tier_b
def test_an_order_2_model_after_a_solve_is_refused():
    """A used order-1 history cannot be swapped for an order-2 model.

    The stored levels and the BDF coefficients are built for one order, and a
    used history holds state at that order, so the swap is refused by name
    rather than run at the wrong order.
    """
    solver, _ = _settle_with_solid_model(
        uw.constitutive_models.ViscoElasticPlasticFlowModel,
        timestep=sympy.Integer(1),
        shear_modulus=sympy.Integer(100),
    )
    assert solver.Unknowns.DFDt.order == 1
    with pytest.raises(ValueError, match="order 2"):
        solver.solid_model = uw.constitutive_models.ViscoElasticPlasticFlowModel(
            solver.Unknowns, order=2
        )
    # The refused swap left the solver as it was.
    assert solver.Unknowns.DFDt.order == 1
    assert solver.solid_model.order == 1


@pytest.mark.tier_b
def test_constitutive_model_is_a_settable_alias_for_solid_model():
    """Assigning through ``constitutive_model`` behaves exactly as ``solid_model``.

    The read-only alias added for ``_StressHistoryMixin`` shadowed the base
    class's settable property, so ``solver.constitutive_model = model`` raised
    ``AttributeError`` and could not create the stress history either.
    """
    solver = _hydrostatic_column()
    solver.constitutive_model = uw.constitutive_models.ViscoElasticPlasticFlowModel
    assert isinstance(
        solver.solid_model, uw.constitutive_models.ViscoElasticPlasticFlowModel
    )
    assert solver.solid_model is solver.constitutive_model
    assert solver.Unknowns.DFDt is not None
    with pytest.warns(RuntimeWarning, match="no longer advanced"):
        solver.constitutive_model = uw.constitutive_models.ViscousFlowModel
    assert isinstance(solver.solid_model, uw.constitutive_models.ViscousFlowModel)
    assert solver.solid_model is solver.constitutive_model


@pytest.mark.tier_a
def test_viscoelastic_solid_model_approaches_viscous_as_the_modulus_grows():
    """The elastic term vanishes as mu grows; at mu = eta/dt it halves eta_eff.

    The Maxwell response is ``eta_eff = dt*eta*mu / (dt*mu + eta*c0)``, so a
    large modulus leaves ``eta`` and a modulus equal to ``eta/dt`` gives ``eta/2``
    -- twice the flow. Measured against the viscous solve: 9.338408e-04 at
    mu = 1e12, and 1.860420e-03 at mu = 100 with dt = 1, a ratio of 1.99 (the
    compaction term is why it is not exactly 2). The first step starts from zero
    stress history, so these are the effective viscosities the Maxwell law gives
    before any memory is carried.
    """
    _, viscous = _settle_with_solid_model()
    _, stiff = _settle_with_solid_model(
        uw.constitutive_models.ViscoElasticPlasticFlowModel,
        timestep=sympy.Integer(1),
        shear_modulus=sympy.Integer(10**12),
    )
    assert stiff == pytest.approx(viscous, rel=1.0e-9)

    _, soft = _settle_with_solid_model(
        uw.constitutive_models.ViscoElasticPlasticFlowModel,
        timestep=sympy.Integer(1),
        shear_modulus=sympy.Integer(100),
    )
    assert 1.9 < soft / viscous < 2.1


@pytest.mark.tier_b
def test_describe_reports_a_mixed_solver_without_templates():
    """``describe`` reports one F0/F1 form per field, not the templates.

    The description contract asks a solver to declare the terms it was given,
    and ``describe`` is what reads them. ``SolverBaseClass.F0``/``F1`` are
    guards that raise, and a mixed-field solver has no templates: each field
    has its own ``(F0, F1)`` row in ``_row_residuals``. ``describe`` reports
    those rows as one F0 and one F1 form per field, keyed by field name.
    """
    description = _hydrostatic_column().describe()
    assert description["terms_declared"] is True
    field_names = ("u_s_model", "p_t_model", "p_f_model")
    assert set(description["forms"]) == {
        f"{label}[{name}]" for name in field_names for label in ("F0", "F1")
    }
    for form in description["forms"].values():
        assert form["text"]
        assert form["latex"]
        assert form["description"]
        assert isinstance(form["where"], list)
    assert "_row_residuals" in [term["name"] for term in description["terms"]]


@pytest.mark.tier_b
def test_describe_refreshes_the_rows_before_and_after_a_bodyforce_change():
    """The description reads the live rows, not the constructor's placeholders.

    ``TwoPhaseStokesDarcy`` starts with placeholder zero residuals until its
    first build. ``describe()`` refreshes them from the configured body force
    and constitutive models, so before any solve the momentum F0 is the
    negative of ``bodyforce``, and changing ``bodyforce`` without solving
    updates the described row at once. Measured on the standard column with
    ``bodyforce = (0, -1)`` then ``(0, -7)``: momentum F0 is ``(0, 1)`` and
    then ``(0, 7)``.
    """
    solver = _hydrostatic_column()
    first = solver.describe()["forms"]["F0[u_s_model]"]
    assert first["text"] == str(sympy.Matrix([0, 1]))
    assert first["latex"] == sympy.latex(sympy.Matrix([0, 1]))

    solver.bodyforce = (0, -7)
    changed = solver.describe()["forms"]["F0[u_s_model]"]
    assert changed["text"] == str(sympy.Matrix([0, 7]))
    assert changed["latex"] == sympy.latex(sympy.Matrix([0, 7]))


@pytest.mark.tier_b
def test_a_stepped_run_transcript_records_the_two_phase_solver_forms():
    """The transcript holds the two-phase part's forms, not only its solves.

    ``_describe_part`` writes a part record only when ``describe()`` reports
    forms. A stepped viscoelastic column records the projections and the solve
    event; the ``TwoPhaseStokesDarcy`` part itself must also appear, with one
    F0/F1 form per field and the configured body force in the momentum row.
    """
    solver = _hydrostatic_column(
        uw.constitutive_models.ViscoElasticPlasticFlowModel,
        shear_modulus=sympy.Integer(100),
    )
    orchestration_model = uw.get_default_model()
    orchestration_model.transcript_file = None
    with orchestration_model.step(sympy.Integer(1)):
        solver.solve(zero_init_guess=True, timestep=sympy.Integer(1))

    transcript = uw.Transcript(orchestration_model)
    parts = [name for name in transcript.part_names() if name.startswith("TwoPhaseStokesDarcy")]
    assert parts, transcript.part_names()
    record = transcript.part(parts[0])
    field_names = ("u_s_model", "p_t_model", "p_f_model")
    assert set(record["forms"]) == {
        f"{label}[{name}]" for name in field_names for label in ("F0", "F1")
    }
    assert record["forms"]["F0[u_s_model]"]["text"] == str(sympy.Matrix([0, 1]))


@pytest.mark.tier_b
def test_a_viscoelastic_step_records_the_history_transport_before_the_solve():
    """The transport hook runs before the solve is recorded in the transcript.

    ``SNES_MixedField.solve`` records the solve event through
    ``_update_constants(record=True)``. The two-phase solver advances its
    stress history in ``_before_snes_solve``, which runs a projection; moving
    the hook ahead of the recording puts that transport event before the
    two-phase solve event, as the Stokes family orders them. Measured on the
    viscoelastic column, step 0: before the fix the event order was
    ``[TwoPhaseStokesDarcy, projection]``; after it is
    ``[projection, TwoPhaseStokesDarcy]``.
    """
    solver = _hydrostatic_column(
        uw.constitutive_models.ViscoElasticPlasticFlowModel,
        shear_modulus=sympy.Integer(100),
    )
    orchestration_model = uw.get_default_model()
    orchestration_model.transcript_file = None
    with orchestration_model.step(sympy.Integer(1)):
        solver.solve(zero_init_guess=True, timestep=sympy.Integer(1))

    events = orchestration_model.transcript[0].events
    solve_index = next(
        index
        for index, event in enumerate(events)
        if event["kind"] == "solve" and event.get("name", "").startswith("TwoPhaseStokesDarcy")
    )
    assert solve_index > 0, [event.get("name") for event in events]
    transport = events[:solve_index]
    assert all(
        event["kind"] == "solve" and "Projection" in event.get("name", "")
        for event in transport
    ), [(event["kind"], event.get("name")) for event in transport]


@pytest.mark.parametrize("field_id", (1, 2))
@pytest.mark.tier_b
def test_a_boundary_value_of_the_wrong_dimension_is_refused_on_every_field(field_id):
    """Every mixed field checks a condition's dimension against itself.

    The units check resolved the field the condition applies to from a lookup
    that knew only the single-field layout: ``Unknowns.u`` for field 0 and
    ``Unknowns.p`` for field 1, nothing beyond. A mixed solver keeps its three
    fields in ``mixed_fields`` and its ``Unknowns`` has no ``p``, so fields 1
    and 2 had no field to check against and a temperature passed as a fluid
    pressure. Measured: 300 K on ``p_f`` raised nothing before the fix.
    """
    solver = _hydrostatic_column(units=("m/s", "Pa", "Pa"))
    with pytest.raises(ValueError, match="has the dimension.*field 'p_"):
        solver.add_dirichlet_bc(uw.quantity(300, "K"), "Top", field_id=field_id)


@pytest.mark.tier_b
def test_a_boundary_value_in_the_field_units_is_accepted_and_solves():
    """The refusal above is about the dimension, not about values in general.

    A fluid pressure given in pascals on the last field is taken, and the
    column it configures solves. The values matter only as a dimensional
    pressure: what this pins is that the field's own unit passes the check and
    reaches a complete solve.
    """
    solver = _hydrostatic_column(units=("m/s", "Pa", "Pa"))
    solver.add_dirichlet_bc(uw.quantity(29500, "Pa"), "Bottom", field_id=2)
    solver.add_dirichlet_bc(uw.quantity(0, "Pa"), "Top", field_id=2)
    solver.solve(zero_init_guess=True)
    assert int(solver.snes.getConvergedReason()) > 0


@pytest.mark.parametrize("field_id", (1, 2))
@pytest.mark.tier_b
def test_the_component_count_is_checked_on_every_field(field_id):
    """A value with more entries than its field has components is refused.

    That check was guarded by the same lookup, which returns nothing for the
    mixed solver's ``Unknowns`` (it has no ``p``), so two values on the scalar
    ``p_f`` were recorded. The message names the field the condition applies
    to, which is also what the lookup supplies.
    """
    solver = _hydrostatic_column(units=("m/s", "Pa", "Pa"))
    with pytest.raises(ValueError, match="2 values for the field 'p_") as refused:
        solver.add_condition(field_id, "dirichlet", (0.0, 1.0), "Top")
    assert "which has 1 component" in str(refused.value)


def _xi_inv_column(compaction_law):
    """The reference column with ``compaction_law(mesh, variable)`` as xi_inv.

    ``lambda_inv=1`` closes the continuum row with its level term, the solid
    viscosity is 100 and the fluid permeability 1, and the body force is a unit
    weight downwards, so the vertical velocity is a readout of the compaction
    response. Returns the solver, the solid velocity field and the coefficient
    the law built (a field, or the scalar passed through).
    """
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(8, 8), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0)
    )
    variable = uw.discretisation.MeshVariable
    xi_inv = compaction_law(mesh, variable)
    u_s = variable("u_s_xi", mesh, mesh.dim, degree=2, continuous=True)
    p_t = variable("p_t_xi", mesh, 1, degree=1, continuous=True)
    p_f = variable("p_f_xi", mesh, 1, degree=1, continuous=True)
    solver = uw.systems.TwoPhaseStokesDarcy(
        mesh, u_s, p_t, p_f, xi_inv=xi_inv, lambda_inv=sympy.Integer(1)
    )
    solver.solid_model.Parameters.shear_viscosity_0 = sympy.Integer(100)
    solver.fluid_model.Parameters.permeability = sympy.Integer(1)
    solver.bodyforce = sympy.Matrix([0, -1])
    for boundary in ("Bottom", "Top"):
        solver.add_dirichlet_bc((0.0, 0.0), boundary, field_id=0)
    for boundary in ("Left", "Right"):
        solver.add_dirichlet_bc((0.0, None), boundary, field_id=0)
    solver.add_dirichlet_bc(0.0, "Top", field_id=2)
    solver.solve(zero_init_guess=True)
    return solver, u_s, xi_inv


def _max_vertical_velocity(solver, u_s):
    """The converged column's largest |u_y|, asserting it converged."""
    assert int(solver.snes.getConvergedReason()) > 0
    return float(np.abs(np.asarray(u_s.array)[:, 0, 1]).max())


@pytest.mark.tier_b
def test_a_scalar_field_as_xi_inv_builds_and_solves_the_column():
    """``xi_inv`` may be a field, and its value is the coefficient.

    A scalar ``MeshVariable`` sympifies through ``_sympy_`` to a 1x1 matrix, so
    ``sqrt(xi_inv**2 + e**2)`` raised ``TypeError`` on a matrix plus an integer
    before the coefficient was unwrapped. A uniform field of 1 is the same
    compaction law as the scalar 1, so the column must reach the same velocity
    the scalar reference does: 9.338408e-04 is the viscous column's max |u_y|
    (see ``test_viscoplastic_solid_model_yields_and_speeds_the_flow``).
    """

    def uniform_one(mesh, variable):
        field = variable("xi_inv_field", mesh, 1, degree=1, continuous=True)
        field.array[:, 0, 0] = 1.0
        return field

    solver, u_s, xi_inv = _xi_inv_column(uniform_one)
    assert solver.xi_inv == xi_inv.sym[0]
    assert _max_vertical_velocity(solver, u_s) == pytest.approx(
        9.338408e-04, rel=1.0e-5
    )


@pytest.mark.tier_b
def test_a_varying_field_as_xi_inv_changes_the_column():
    """A field that varies is read where it varies, not as one number.

    The uniform field above cannot tell a field from a constant: a substitution
    of the field's single value passes it. ``xi_inv = 1 + x/2`` is largest at
    the right wall and smallest at the left, so the compaction response differs
    from the uniform law's, and it must agree with the same law written
    symbolically -- which is the reference the field has to reproduce. Measured
    on this column: 9.343227e-04 against the uniform law's 9.338408e-04, a
    relative difference of 5.2e-5, and the symbolic law gives the same 9.343227e-04
    to every printed digit.
    """

    def varying(mesh, variable):
        field = variable("xi_inv_field", mesh, 1, degree=1, continuous=True)
        field.array[:, 0, 0] = 1.0 + 0.5 * np.asarray(field.coords)[:, 0]
        return field

    def varying_symbolic(mesh, variable):
        return 1 + sympy.Rational(1, 2) * mesh.X[0]

    solver, u_s, xi_inv = _xi_inv_column(varying)
    assert solver.xi_inv == xi_inv.sym[0], "the property does not carry the field"
    varying_velocity = _max_vertical_velocity(solver, u_s)

    symbolic_solver, symbolic_u_s, _ = _xi_inv_column(varying_symbolic)
    symbolic_velocity = _max_vertical_velocity(symbolic_solver, symbolic_u_s)

    assert varying_velocity == pytest.approx(symbolic_velocity, rel=1.0e-9)
    assert varying_velocity > 9.338408e-04 * (1.0 + 1.0e-5), (
        f"the varying field gave {varying_velocity:.9e}, the uniform law's "
        f"answer, so its values were not read"
    )


@pytest.mark.tier_b
def test_a_matrix_as_xi_inv_is_refused_by_name():
    """A non-scalar matrix has no meaning as a coefficient and names itself.

    ``xi_inv=sympy.Matrix([1, 2])`` would otherwise enter the compaction term
    as a 2x1 object and fail later, inside the assembly, with nothing to say
    which argument was wrong.
    """
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(1, 1), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), qdegree=3
    )
    variable = uw.discretisation.MeshVariable
    u_s = variable("u_s_xi_bad", mesh, mesh.dim, degree=2)
    p_t = variable("p_t_xi_bad", mesh, 1, degree=1)
    p_f = variable("p_f_xi_bad", mesh, 1, degree=1)
    with pytest.raises(ValueError, match="xi_inv must be a scalar"):
        uw.systems.TwoPhaseStokesDarcy(
            mesh,
            u_s,
            p_t,
            p_f,
            xi_inv=sympy.Matrix([sympy.Integer(1), sympy.Integer(2)]),
            lambda_inv=sympy.Integer(1),
        )


@pytest.mark.tier_b
def test_assigning_v_retargets_the_projection():
    """``solver.v = field`` sends the projected Darcy velocity into that field.

    The assignment used to sympify its argument and leave the projector writing
    into the field it was built with, so the given field stayed empty and ``v``
    was no longer a ``MeshVariable``. The fresh field is a different polynomial
    degree, so the projection has to rebuild its DM around it; the values must
    then match a standalone projection of the same flux, and the field that was
    replaced must not move.
    """
    solver = _hydrostatic_column()
    solver.solve(zero_init_guess=True)
    assert int(solver.snes.getConvergedReason()) > 0
    original = solver.v
    original_before = np.array(original.array)
    assert np.abs(original_before).max() > 0.0

    retarget = uw.discretisation.MeshVariable(
        "v_retarget", solver.mesh, solver.mesh.dim, degree=1, continuous=True
    )
    solver.v = retarget
    assert solver.v is retarget
    solver.solve(zero_init_guess=True)
    assert int(solver.snes.getConvergedReason()) > 0

    reference = uw.discretisation.MeshVariable(
        "v_reference", solver.mesh, solver.mesh.dim, degree=1, continuous=True
    )
    projection = uw.systems.Vector_Projection(solver.mesh, reference)
    projection.uw_function = -solver.darcy_flux
    projection.smoothing = solver._v_projector.smoothing
    projection.solve(zero_init_guess=True)

    projected = np.asarray(retarget.array)
    expected = np.asarray(reference.array)
    assert np.abs(projected).max() > 0.0
    np.testing.assert_allclose(
        projected[np.lexsort(retarget.coords.T)],
        expected[np.lexsort(reference.coords.T)],
        rtol=1.0e-12,
        atol=1.0e-15,
    )
    np.testing.assert_array_equal(np.asarray(original.array), original_before)


@pytest.mark.tier_b
def test_a_solved_field_cannot_be_the_projection_target():
    """The projection target must be a field of its own, not a solved unknown.

    ``solver.v = solver.u_s`` was accepted: the next solve projected the Darcy
    flux into the velocity field and the solve after that read the flux back as
    its velocity unknown, with nothing raised. The two pressures are refused
    even earlier, for their component count; ``u_s`` is the one that matched
    every type and shape check.
    """
    solver = _hydrostatic_column()
    with pytest.raises(ValueError, match="one of the solved unknowns"):
        solver.v = solver.u_s
    assert solver.v is not solver.u_s, "the refused assignment retargeted the projector"


@pytest.mark.tier_b
def test_a_solved_field_cannot_be_the_projection_field_of_the_constructor():
    """``v_Field`` is refused for a solved field too, before any solve.

    The constructor has the three fields at hand rather than in
    ``mixed_fields``, and passing ``u_s`` as ``v_Field`` builds a projector that
    overwrites the velocity on its first solve.
    """
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(2, 2), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), qdegree=3
    )
    variable = uw.discretisation.MeshVariable
    u_s = variable("shared_u_s", mesh, mesh.dim, degree=2, continuous=True)
    p_t = variable("shared_p_t", mesh, 1, degree=1, continuous=True)
    p_f = variable("shared_p_f", mesh, 1, degree=1, continuous=True)
    with pytest.raises(ValueError, match="one of the solved unknowns"):
        uw.systems.TwoPhaseStokesDarcy(
            mesh, u_s, p_t, p_f, v_Field=u_s, xi_inv=sympy.Integer(1),
            lambda_inv=sympy.Integer(1),
        )


@pytest.mark.tier_b
def test_a_dimensional_body_force_configures_and_solves():
    """A body force given as a quantity enters at its converted value.

    ``uw.quantity(-29500, "N/m^3")`` sympifies by raising, so the dimensional
    form was refused outright. It is a force per unit volume, which is what the
    stock setter checks and converts. The pressure reference here is 1 MPa and
    the length reference 1 m, so a force density's scale is 1e6 N/m^3: the
    stored value is -29500 / 1e6 = -0.0295, and a setter that used the raw
    magnitude would store -29500. With one SI unit per reference the two are
    the same number, which is why the earlier form of this test could not tell
    them apart.
    """
    solver = _hydrostatic_column(
        units=("m/s", "Pa", "Pa"),
        scales={"pressure": uw.quantity(1, "MPa")},
    )
    solver.bodyforce = (0, uw.quantity(-29500, "N/m^3"))
    assert solver.bodyforce.shape == (2, 1)
    assert float(solver.bodyforce[0, 0]) == 0.0
    assert float(solver.bodyforce[1, 0]) == pytest.approx(-0.0295, rel=1.0e-12)
    solver.solve(zero_init_guess=True)
    assert int(solver.snes.getConvergedReason()) > 0
    assert np.abs(np.asarray(solver.u_s.array)[:, 0, 1]).max() > 0.0


@pytest.mark.tier_b
def test_a_buoyancy_body_force_carrying_a_field_is_accepted_and_solves():
    r"""A body force whose magnitude is a field is taken as the expression.

    A buoyancy :math:`\rho g \alpha (T - T_{ref})` is a quantity whose magnitude
    holds the temperature field, and ``non_dimensionalise`` reads a magnitude
    with ``float``, which a field's symbol refuses (measured: ``TypeError:
    Cannot convert expression to float``). The setter divides the expression's
    constants by the quantity's scale and leaves the field's symbol alone, so
    the residual assembles the buoyancy the model was given.

    The temperature is held at 1800 K against a 1600 K reference, so the
    buoyancy is 3300 * 9.8 * 2.5e-5 * 200 = 161.7 N/m^3 upwards. The pressure
    reference is 1 MPa and the length reference 1 m, so a force density is
    stored in units of 1e6 N/m^3: the constant reaches the residual as
    161.7e-6, and a setter that kept the raw magnitude would store 161.7.
    """
    solver = _hydrostatic_column(
        units=("m/s", "Pa", "Pa"),
        scales={"pressure": uw.quantity(1, "MPa")},
    )
    temperature = uw.discretisation.MeshVariable(
        "buoyancy_T", solver.mesh, 1, degree=2, continuous=True
    )
    temperature.array[:, 0, 0] = 1800.0
    buoyancy = 3300 * 9.8 * 2.5e-5 * (temperature.sym[0] - 1600.0)
    solver.bodyforce = (0, uw.quantity(buoyancy, "N/m^3"))

    stored = sympy.sympify(solver.bodyforce[1, 0])
    assert stored.has(temperature.sym[0]), (
        f"the stored body force {stored} does not carry the field"
    )
    assert float(stored.subs(temperature.sym[0], 1800.0)) == pytest.approx(
        161.7e-6, rel=1.0e-9
    )

    solver.solve(zero_init_guess=True)
    assert int(solver.snes.getConvergedReason()) > 0
    assert np.abs(np.asarray(solver.u_s.array)[:, 0, 1]).max() > 0.0


@pytest.mark.tier_b
def test_a_body_force_of_the_wrong_dimension_is_refused():
    """A temperature is not a force per unit volume, and says so.

    The refusal is the stock solver's, reused: the message names the dimension
    it found and the one a body force has.
    """
    solver = _hydrostatic_column(units=("m/s", "Pa", "Pa"))
    with pytest.raises(ValueError, match="force per unit volume"):
        solver.bodyforce = (0, uw.quantity(-29500, "K"))


@pytest.mark.tier_b
def test_a_body_force_of_a_dimensional_function_argument_is_refused():
    """A function applied to a length has no meaning until the argument is scaled.

    ``sin(pi*x)`` with ``x`` a length is the stock solver's example: the
    argument carries units, so the expression would be read as a number in
    model units. The setter's docstring says these are the stock checks, and
    this is the one of them that refuses a form rather than a dimension.
    """
    solver = _hydrostatic_column(units=("m/s", "Pa", "Pa"))
    with pytest.raises(ValueError, match="carries units"):
        solver.bodyforce = (0, sympy.sin(sympy.pi * solver.mesh.X[0]))


@pytest.mark.tier_b
def test_a_plain_body_force_matrix_is_still_taken():
    """A ``sympy.Matrix`` of plain model numbers keeps working, as it did.

    Without reference quantities every value is in SI and a bare number is a
    model value, so the conversion path the quantity takes must leave the
    ordinary form alone.
    """
    solver = _hydrostatic_column()
    solver.bodyforce = sympy.Matrix([0, -1])
    assert solver.bodyforce == sympy.Matrix([0, -1])
    solver.solve(zero_init_guess=True)
    assert int(solver.snes.getConvergedReason()) > 0


def _coefficient_units_solver(xi_inv=None, lambda_inv=None, **coefficients):
    """Two-phase solver in a model whose reference quantities are not one.

    The references are the review probe's: length 1000 m, viscosity
    1e20 Pa*s and time 1e12 s. Their derived scale for 1/(Pa s) is
    1e-20 m s/kg, so 1e-20 1/(Pa s) is one model unit, and the time scale for
    1/s is 1e-12 s. A coefficient left at None is one model unit of its own
    dimension, so the defaults solve the same numbers as the dimensionless
    column.
    """
    uw.reset_default_model()
    uw.get_default_model().set_reference_quantities(
        length=uw.quantity(1000, "m"),
        viscosity=uw.quantity(1e20, "Pa*s"),
        time=uw.quantity(1e12, "s"),
    )
    coupling_scale = uw.get_default_model().get_scale_for_dimensionality(
        uw.units("1/(Pa*s)").dimensionality
    )
    model_unit = uw.quantity(coupling_scale.magnitude, str(coupling_scale.units))
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(2, 2), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), qdegree=3
    )
    variable = uw.discretisation.MeshVariable
    u_s = variable(
        "coefficient_units_u_s", mesh, mesh.dim, degree=2, continuous=True,
        units="m/s",
    )
    p_t = variable(
        "coefficient_units_p_t", mesh, 1, degree=1, continuous=True, units="Pa"
    )
    p_f = variable(
        "coefficient_units_p_f", mesh, 1, degree=1, continuous=True, units="Pa"
    )
    return uw.systems.TwoPhaseStokesDarcy(
        mesh,
        u_s,
        p_t,
        p_f,
        xi_inv=model_unit if xi_inv is None else xi_inv,
        lambda_inv=model_unit if lambda_inv is None else lambda_inv,
        **coefficients,
    )


@pytest.mark.tier_b
def test_a_coefficient_quantity_is_non_dimensionalised_by_its_own_dimension():
    """A dimensional coefficient given as a quantity enters at its model value.

    The reference scales here are not one: 1e-20 1/(Pa s) is one model unit of
    compaction-viscosity inverse and 1e-12 1/s is one model unit of source.
    A setter that used the raw magnitude would store 1e-20 or 1e-12 instead.
    """
    solver = _coefficient_units_solver()
    assert float(solver.xi_inv) == pytest.approx(1.0, rel=1.0e-12)
    assert float(solver.lambda_inv) == pytest.approx(1.0, rel=1.0e-12)

    solver.xi_inv = uw.quantity(1e-20, "1/(Pa*s)")
    solver.lambda_inv = uw.quantity(1e-20, "1/(Pa*s)")
    solver.e = uw.quantity(1e-20, "1/(Pa*s)")
    solver.continuity_source = uw.quantity(1e-12, "1/s")
    solver.darcy_source = uw.quantity(1e-12, "1/s")

    assert float(solver.xi_inv) == pytest.approx(1.0, rel=1.0e-12)
    assert float(solver.lambda_inv) == pytest.approx(1.0, rel=1.0e-12)
    assert float(solver.e) == pytest.approx(1.0, rel=1.0e-12)
    assert float(solver.continuity_source) == pytest.approx(1.0, rel=1.0e-12)
    assert float(solver.darcy_source) == pytest.approx(1.0, rel=1.0e-12)
    # The stored values are the converted ones, not the given magnitudes.
    assert float(solver.xi_inv) != pytest.approx(1e-20)
    assert float(solver.continuity_source) != pytest.approx(1e-12)

    # A raw pint quantity takes the same path as a uw.quantity.
    solver.xi_inv = 1e-20 * uw.units("1/(Pa*s)")
    assert float(solver.xi_inv) == pytest.approx(1.0, rel=1.0e-12)


@pytest.mark.tier_b
def test_a_coefficient_quantity_with_a_symbolic_magnitude_is_converted():
    """A quantity whose magnitude holds a field keeps the field and converts its constants.

    A porosity-dependent coefficient is a quantity whose magnitude is a SymPy
    expression. The field's symbol is already a model-unit value; the
    quantity's constant is divided by the scale of the coefficient's dimension,
    as the body-force setter does for a buoyancy quantity.
    """
    solver = _coefficient_units_solver()
    porosity = uw.discretisation.MeshVariable(
        "coefficient_symbolic_porosity", solver.mesh, 1, degree=1, continuous=True
    )
    solver.xi_inv = uw.quantity(1e-20 * (1 + porosity.sym[0]), "1/(Pa*s)")
    stored = sympy.sympify(solver.xi_inv)
    assert stored.has(porosity.sym[0])
    assert float(stored.subs(porosity.sym[0], 0.0)) == pytest.approx(
        1.0, rel=1.0e-12
    )
    assert float(stored.subs(porosity.sym[0], 1.0)) == pytest.approx(
        2.0, rel=1.0e-12
    )


@pytest.mark.tier_b
def test_a_mixed_unit_coefficient_quantity_is_converted():
    """A quantity in a prefixed unit converts through its SI value.

    1e-17 1/(kPa s) is 1e-20 1/(Pa s), which is one model unit in the probe's
    model. A converter that took the magnitude before converting units would
    store 1e-17 / 1e-20 = 1e3, or leave 1e-17.
    """
    solver = _coefficient_units_solver()
    solver.xi_inv = uw.quantity(1e-17, "1/(kPa*s)")
    assert float(solver.xi_inv) == pytest.approx(1.0, rel=1.0e-12)


@pytest.mark.parametrize(
    "coefficient, value, expected_text",
    [
        ("xi_inv", uw.quantity(1.0, "m"), "1/(Pa*s)"),
        ("lambda_inv", uw.quantity(1.0, "m"), "1/(Pa*s)"),
        ("e", uw.quantity(1.0, "m"), "1/(Pa*s)"),
        ("continuity_source", uw.quantity(1.0, "Pa"), "1/s"),
        ("darcy_source", uw.quantity(1.0, "Pa"), "1/s"),
        ("c", uw.quantity(1.0, "m"), "dimensionless"),
    ],
)
@pytest.mark.tier_b
def test_a_coefficient_of_the_wrong_dimension_is_refused_by_name(
    coefficient, value, expected_text
):
    """A quantity of another dimension is refused, naming both dimensions.

    The message names the coefficient, the dimension found and the dimension
    the coefficient has; a raw SympifyError says none of these.
    """
    solver = _coefficient_units_solver()
    with pytest.raises(ValueError) as refused:
        setattr(solver, coefficient, value)
    message = str(refused.value)
    assert coefficient in message
    assert "has the dimension" in message
    assert expected_text in message
    assert "must have the dimension" in message
    if expected_text == "dimensionless":
        assert "dimensionless" in message
    else:
        expected_dim = str(uw.units(expected_text).dimensionality)
        assert str(value.dimensionality) != expected_dim
        assert expected_dim in message


@pytest.mark.parametrize(
    "coefficient, units",
    [
        ("xi_inv", "1/(Pa*s)"),
        ("lambda_inv", "1/(Pa*s)"),
        ("e", "1/(Pa*s)"),
        ("continuity_source", "1/s"),
        ("darcy_source", "1/s"),
    ],
)
@pytest.mark.tier_b
def test_a_bare_number_for_a_dimensional_coefficient_is_refused_in_a_units_model(
    coefficient, units
):
    """A bare number of a dimensional coefficient is ambiguous: 1e-20 of what?

    The stock parameter setter's wording is reused, naming the coefficient,
    its units and the fix. Zero is the same in any units, so it stays accepted.
    """
    solver = _coefficient_units_solver()
    with pytest.raises(ValueError) as refused:
        setattr(solver, coefficient, 1e-20)
    message = str(refused.value)
    assert "bare number is ambiguous" in message
    assert coefficient in message
    assert units in message
    setattr(solver, coefficient, 0.0)
    assert float(getattr(solver, coefficient)) == 0.0


@pytest.mark.tier_b
def test_a_bare_number_for_a_dimensional_coefficient_is_ambiguous_at_construction():
    """The constructor refuses a bare number as the setters do.

    Only the library default ``e`` bypasses the check: an explicit ``e`` is
    caller input and is refused like the other dimensional coefficients.
    """
    with pytest.raises(ValueError, match="bare number is ambiguous") as refused:
        _coefficient_units_solver(xi_inv=1e-20)
    assert "xi_inv" in str(refused.value)
    with pytest.raises(ValueError, match="bare number is ambiguous") as refused:
        _coefficient_units_solver(e=1e-10)
    assert "'e'" in str(refused.value)


@pytest.mark.tier_b
def test_a_bare_number_without_reference_quantities_is_still_taken():
    """Without reference quantities every number is SI and a bare number is a value.

    The bare-number refusal belongs to a model with reference quantities; the
    no-units column still takes its coefficients as plain model numbers, and a
    quantity given there is its SI magnitude.
    """
    solver = _hydrostatic_column()
    assert not uw.get_default_model().has_units()
    solver.xi_inv = 1e-20
    solver.continuity_source = 1e-3
    assert float(solver.xi_inv) == 1e-20
    assert float(solver.continuity_source) == 1e-3

    solver.xi_inv = uw.quantity(1e-20, "1/(Pa*s)")
    solver.continuity_source = uw.quantity(1e-12, "1/s")
    assert float(solver.xi_inv) == pytest.approx(1e-20, rel=1.0e-12)
    assert float(solver.continuity_source) == pytest.approx(1e-12, rel=1.0e-12)


@pytest.mark.tier_b
def test_the_default_e_constructs_in_a_units_model():
    """The default ``e`` is a library model-unit constant, not a bare number.

    A units model must still construct with its default; the explicit bare
    number is refused by the test above, so this pins the sentinel default.
    """
    solver = _coefficient_units_solver()
    assert solver.e == sympy.Float("1e-10")
    assert float(solver.e) == pytest.approx(1e-10)
    assert float(solver.c) == pytest.approx(2 / 3)


@pytest.mark.tier_b
def test_a_bare_dimensionless_c_is_accepted_in_a_units_model():
    """``c`` is dimensionless, so a bare number for it is not ambiguous."""
    solver = _coefficient_units_solver()
    solver.c = sympy.Rational(2, 3)
    assert solver.c == sympy.Rational(2, 3)
    solver.c = 2 / 3
    assert float(solver.c) == pytest.approx(2 / 3)
    solver.c = uw.quantity(0.5, "")
    assert float(solver.c) == pytest.approx(0.5)


@pytest.mark.tier_b
def test_solve_takes_every_argument_after_the_first_by_keyword():
    """``solve`` refuses a positional second argument.

    ``timestep`` sits second in the documented order, so ``solve(False, True)``
    -- a ``verbose`` flag in the generation of callers that predates the stress
    history -- would step the model by 1.0 instead of raising. Every argument
    but ``zero_init_guess`` is keyword-only, so it raises.
    """
    solver = _hydrostatic_column()
    with pytest.raises(TypeError, match="positional"):
        solver.solve(False, True)
    solver.solve(zero_init_guess=True)
    assert int(solver.snes.getConvergedReason()) > 0


@pytest.mark.tier_b
def test_a_degree_0_fluid_pressure_with_an_explicit_projection_field_solves():
    """A DG0 ``p_f`` with its own ``v_Field`` builds and solves.

    The projected velocity is built on ``p_f.degree - 1``, so a degree-0
    pressure asks for a degree -1 element. The projector takes its unknown from
    ``v_Field`` when one is given and never reads that ``degree`` (measured:
    ``solver._v_projector.Unknowns.u is v``, at v's own degree), so the solve
    is unaffected; this is the test that says so, and it finishes with a
    projection that is not empty.

    A DG0 pressure has no gradient inside a cell, so the Darcy flux comes from
    the fluid model's own body term ``s``: with ``s = (0, -1)`` and a unit
    permeability the assembly flux is ``F = (0, 1)`` and the physical velocity
    ``q = -F = (0, -1)``, which the projection reproduces.
    """
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(4, 4), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), qdegree=3
    )
    variable = uw.discretisation.MeshVariable
    u_s = variable("dg0_u_s", mesh, mesh.dim, degree=2, continuous=True)
    p_t = variable("dg0_p_t", mesh, 1, degree=1, continuous=True)
    p_f = variable("dg0_p_f", mesh, 1, degree=0, continuous=False)
    v = variable("dg0_v", mesh, mesh.dim, degree=1, continuous=True)
    solver = uw.systems.TwoPhaseStokesDarcy(
        mesh, u_s, p_t, p_f, v_Field=v, xi_inv=sympy.Integer(10),
        lambda_inv=sympy.Float("1e-8"),
    )
    assert solver._v_projector.Unknowns.u is v
    assert solver._v_projector.Unknowns.u.degree == v.degree

    solver.solid_model.Parameters.shear_viscosity_0 = sympy.Integer(100)
    solver.fluid_model.Parameters.permeability = sympy.Integer(1)
    solver.fluid_model.Parameters.s = sympy.Matrix([[0, -1]])
    solver.bodyforce = sympy.Matrix([0, -1])
    for boundary in ("Bottom", "Top"):
        solver.add_dirichlet_bc((0.0, 0.0), boundary, field_id=0)
    for boundary in ("Left", "Right"):
        solver.add_dirichlet_bc((0.0, None), boundary, field_id=0)
    for boundary in ("Bottom", "Top", "Left", "Right"):
        solver.add_dirichlet_bc(sympy.Matrix([0.0]), boundary, field_id=2)
    solver.solve(zero_init_guess=True)

    assert int(solver.snes.getConvergedReason()) > 0
    projected = np.asarray(v.array)
    assert np.abs(projected).max() > 0.0, "the projection wrote nothing into v"
    np.testing.assert_allclose(
        projected[:, 0, 0], 0.0, rtol=0.0, atol=1.0e-12
    )
    np.testing.assert_allclose(
        projected[:, 0, 1], -1.0, rtol=0.0, atol=1.0e-10
    )


def _compaction_pin_solver(resolution=4):
    """Compaction-mode solver with no fluid-pressure Dirichlet condition.

    The drive is a unit downward body force, so ``p_f`` is not constant; its
    level is free until a pin fixes it. The pins are the only gauge condition.
    """
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(resolution, resolution),
        minCoords=(0.0, 0.0),
        maxCoords=(1.0, 1.0),
        qdegree=4,
    )
    variable = uw.discretisation.MeshVariable
    u_s = variable("pin_comp_u_s", mesh, mesh.dim, degree=2, continuous=True)
    p_c = variable("pin_comp_p_c", mesh, 1, degree=1, continuous=True)
    p_f = variable("pin_comp_p_f", mesh, 1, degree=1, continuous=True)
    solver = uw.systems.TwoPhaseStokesDarcy(
        mesh, u_s, p_c, p_f, xi_inv=1.0, pressure_mode="compaction"
    )
    solver.solid_model.Parameters.shear_viscosity_0 = 1.0
    solver.fluid_model.Parameters.permeability = 1.0
    solver.bodyforce = sympy.Matrix([0.0, -1.0])
    solver.fluid_model.Parameters.s = sympy.Matrix([[0.0, -1.0]])
    solver.petsc_options["ksp_type"] = "preonly"
    solver.petsc_options["pc_type"] = "lu"
    solver.add_dirichlet_bc(sympy.Matrix([1.0, 0.0]), "Top", field_id=0)
    for boundary in ("Bottom", "Left", "Right"):
        solver.add_dirichlet_bc(sympy.Matrix([0.0, 0.0]), boundary, field_id=0)
    return solver, p_c, p_f


def _vertex_value(field, at):
    coordinates = np.asarray(field.coords)
    values = np.asarray(field.array)[:, 0, 0]
    nearest = np.argmin(
        np.sum((coordinates - np.array(at, dtype=float)) ** 2, axis=1)
    )
    return float(values[nearest])


@pytest.mark.tier_b
def test_default_pin_in_compaction_mode_pins_the_fluid_pressure():
    """The default pin must be the field whose null space it removes.

    In compaction mode the fluid pressure enters only through its gradient, so
    a pin on the solid (compaction) pressure leaves the fluid-pressure constant
    free and the solve diverges. With ``field_id=None`` the default resolves to
    the fluid pressure (field 2) and the solve is well posed.
    """
    solver, _p_c, p_f = _compaction_pin_solver()
    pinned_value = 5.0
    name = solver.pin_field_at_point(value=pinned_value, at=(0.0, 0.0))

    assert name == "pin_field_2"
    assert solver.mesh.boundaries[name].value == 1202
    assert solver.essential_bcs[-1].f_id == 2

    solver.solve(zero_init_guess=True)
    assert int(solver.snes.getConvergedReason()) > 0
    assert int(solver.snes.getIterationNumber()) == 1
    assert np.all(np.isfinite(p_f.array))
    assert _vertex_value(p_f, (0.0, 0.0)) == pytest.approx(pinned_value, abs=1.0e-8)


@pytest.mark.tier_b
def test_explicit_pin_field_id_keeps_its_meaning_in_compaction_mode():
    """An explicit field id still selects that field, including the old default.

    Both explicit pins keep their labels and values. Pinning the compaction
    pressure (field 1) in compaction mode is valid once a Dirichlet datum on
    the fluid pressure fixes its gauge; it pins ``p_c`` and the solve converges.
    Non-integer explicit ids, including whole-number floats, ``bool`` values
    and ``float("inf")``, are refused rather than coerced.
    """
    solver, _p_c, p_f = _compaction_pin_solver()
    assert solver.pin_field_at_point(
        field_id=np.int64(2), value=5.0, at=(0.0, 0.0)
    ) == "pin_field_2"
    solver.solve(zero_init_guess=True)
    assert int(solver.snes.getConvergedReason()) > 0
    assert _vertex_value(p_f, (0.0, 0.0)) == pytest.approx(5.0, abs=1.0e-8)

    solver, p_c, _p_f = _compaction_pin_solver()
    name = solver.pin_field_at_point(field_id=1, value=5.0, at=(0.0, 0.0))
    assert name == "pin_field_1"
    assert solver.mesh.boundaries[name].value == 1201
    solver.add_dirichlet_bc(sympy.Matrix([0.0]), "Top", field_id=2)
    solver.solve(zero_init_guess=True)
    assert int(solver.snes.getConvergedReason()) > 0
    assert _vertex_value(p_c, (0.0, 0.0)) == pytest.approx(5.0, abs=1.0e-8)

    for bad_id in ("p_f", 1.0, 1.5, True, float("inf")):
        with pytest.raises(ValueError, match="integer or None"):
            solver.pin_field_at_point(field_id=bad_id, value=0.0, at=(0.0, 0.0))


@pytest.mark.tier_b
def test_default_pin_in_total_mode_still_pins_field_1():
    """The mode-dependent default leaves total mode on the solid pressure."""
    solver = _hydrostatic_column()
    name = solver.pin_field_at_point(value=0.0, at=(0.0, 0.0))
    assert name == "pin_field_1"
    assert solver.mesh.boundaries[name].value == 1201
    assert solver.essential_bcs[-1].f_id == 1


@pytest.mark.tier_b
def test_a_pin_on_a_discontinuous_field_is_refused():
    """A DG0 field's dofs are inside the cells, so a vertex label pins nothing.

    The call used to return a label name and constrain no dof at all, which
    reads as a pin that fixed the level while the system stayed singular.
    """
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(4, 4), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), qdegree=3
    )
    variable = uw.discretisation.MeshVariable
    u_s = variable("dg_u_s", mesh, mesh.dim, degree=2, continuous=True)
    p_t = variable("dg_p_t", mesh, 1, degree=1, continuous=True)
    p_f = variable("dg_p_f", mesh, 1, degree=0, continuous=False)
    # The projected-velocity field is created at ``p_f.degree - 1``, which a
    # degree-0 pressure cannot supply: given explicitly here.
    v = variable("dg_v", mesh, mesh.dim, degree=1, continuous=True)
    solver = uw.systems.TwoPhaseStokesDarcy(
        mesh, u_s, p_t, p_f, v_Field=v, xi_inv=sympy.Integer(1),
        lambda_inv=sympy.Integer(1),
    )
    with pytest.raises(ValueError, match="discontinuous"):
        solver.pin_field_at_point(field_id=2, value=0.0, at=(0.0, 0.0))


@pytest.mark.tier_b
def test_a_second_pin_under_the_default_name_is_refused():
    """One label carries one condition, so a second default-named pin refuses.

    The second call used to be accepted and the label then carried both
    vertices and both values, which is two conditions under one name. The
    default name is per field, so the first further pin has to be named; the
    message says which.
    """
    solver = _hydrostatic_column()
    first = solver.pin_field_at_point(field_id=1, value=0.0, at=(0.0, 0.0))
    assert first == "pin_field_1"
    with pytest.raises(ValueError, match="distinct label_name"):
        solver.pin_field_at_point(field_id=1, value=1.0, at=(1.0, 0.0))


@pytest.mark.tier_b
def test_a_refused_pin_leaves_no_label_behind():
    """A pin that finds no vertex must not reserve its name.

    The label was registered before the vertex search, so a refused call left
    the name in ``mesh.boundaries`` and every later call that asked for it was
    refused in turn.
    """
    solver = _hydrostatic_column()
    name = "pin_off_the_mesh"
    with pytest.raises(ValueError, match="no mesh vertex within"):
        solver.pin_field_at_point(
            field_id=1, value=0.0, at=(10.0, 10.0), label_name=name
        )
    assert name not in solver.mesh.boundaries.__members__
    # The name is free, so the pin the caller meant to make can still be made.
    assert solver.pin_field_at_point(
        field_id=1, value=0.0, at=(0.0, 0.0), label_name=name
    ) == name


@pytest.mark.tier_b
def test_a_pin_refused_for_its_value_leaves_no_label_behind():
    """A pin whose value is refused must not reserve its name either.

    The condition was recorded after the label had been registered and the
    vertex marked, so a value in the wrong dimension raised from
    ``add_dirichlet_bc`` with the name already on the mesh: it pinned nothing,
    and the retry with a good value was refused as a duplicate. The value is
    checked before anything is created now.
    """
    solver = _hydrostatic_column(units=("m/s", "Pa", "Pa"))
    name = "pin_bad_value"
    with pytest.raises(ValueError, match="has the dimension"):
        solver.pin_field_at_point(
            field_id=1, value=uw.quantity(300, "K"), at=(0.0, 0.0), label_name=name
        )
    assert name not in solver.mesh.boundaries.__members__
    # Zero is the same value in any units, so the retry goes through.
    assert solver.pin_field_at_point(
        field_id=1, value=0.0, at=(0.0, 0.0), label_name=name
    ) == name


@pytest.mark.tier_b
def test_an_update_callback_on_a_mixed_solver_sees_the_iterate():
    r"""A per-iteration callback runs on a mixed solver and reads its fields.

    The dispatcher scatters the current iterate through
    :meth:`_scatter_global_to_fields`, which :class:`SNES_MixedField` defined
    under the post-solve name ``_scatter_solution_to_fields``. The base class's
    single-field copy ran instead, assigning the whole mixed local vector to
    the velocity field, so the callback never reached its first line.

    The column is warm-started from a velocity of its own so the first iterate
    is a number the test knows. The callback must see that number at every node
    the walls do not hold, and the imposed zero on the top and bottom walls,
    which is the boundary-correct scatter a callback reading a driven boundary
    relies on. A field left empty, or holding the wrong vector, fails both.
    """
    solver = _hydrostatic_column()
    solver.u_s.array[:, 0, 1] = 0.123
    seen = {"iterations": [], "velocity": []}

    def record(inner_solver, iteration):
        seen["iterations"].append(int(iteration))
        seen["velocity"].append(np.array(inner_solver.u_s.array))

    solver.add_update_callback(record)
    solver.solve(zero_init_guess=False)

    assert int(solver.snes.getConvergedReason()) > 0
    assert seen["iterations"], "the update callback never ran"
    assert seen["iterations"][0] == 0
    vertical = seen["velocity"][0][:, 0, 1]
    coords = np.asarray(solver.u_s.coords)
    off_the_walls = (coords[:, 1] > 0.0) & (coords[:, 1] < 1.0)
    np.testing.assert_allclose(
        vertical[off_the_walls], 0.123, rtol=0.0, atol=1.0e-12
    )
    np.testing.assert_allclose(
        vertical[~off_the_walls], 0.0, rtol=0.0, atol=1.0e-12
    )


@pytest.mark.parametrize(
    "plane_strain", (True, False), ids=("plane_strain", "two_dimensional")
)
@pytest.mark.tier_b
def test_the_second_invariant_is_taken_on_the_deviatoric_part(plane_strain):
    r"""The solid of a compacting mixture is not divergence-free, so its
    strain rate and stresses carry a volumetric part and the yield invariant
    must remove it.

    In plane strain (``plane_strain=True``) a 2-D tensor is the in-plane block
    of a 3-D plane-strain tensor with zero out-of-plane component. For
    ``M = diag(1, 0)`` the 3-D deviatoric part is ``diag(2/3, -1/3, -1/3)``,
    with invariant ``1/sqrt(3)``; the full contraction gives ``1/sqrt(2)``,
    about 22% high. An in-plane isotropic tensor ``I_2`` embedded with zero
    out-of-plane component has deviatoric part ``diag(2/3, 2/3, -2/3)`` and
    invariant ``1/sqrt(3)``, not zero, where the full contraction gives ``1``.

    With ``plane_strain=False`` the 2-D tensor is genuinely two-dimensional:
    ``diag(1, 0)`` has deviatoric invariant ``1/2``, ``I_2`` is already
    deviatoric and has invariant zero, and ``[[3, 1], [1, 5]]`` has invariant
    ``sqrt(2)``. The constitutive model routes through the solver's hook, and
    the solver's diagnostic ``Einv2`` uses it too. The scalar fallback is the
    same under both conventions.
    """
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(2, 2), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0)
    )
    solver = _solver(mesh, "reference", plane_strain=plane_strain)
    assert solver.plane_strain is plane_strain
    unknowns = solver.Unknowns

    M = sympy.Matrix([[1, 0], [0, 0]])
    deviatoric = unknowns.second_invariant(M)
    full = sympy.sqrt((M**2).trace() / 2)
    expected_M = 1 / sympy.sqrt(3) if plane_strain else sympy.Rational(1, 2)
    expected_I2 = 1 / sympy.sqrt(3) if plane_strain else sympy.Integer(0)
    expected_anisotropic = (
        sympy.sqrt(sympy.Rational(22, 3)) if plane_strain else sympy.sqrt(2)
    )
    assert sympy.simplify(deviatoric - expected_M) == 0
    if plane_strain:
        assert sympy.simplify(full - sympy.sqrt(2) / 2) == 0
        assert sympy.simplify(deviatoric - full) != 0
    assert sympy.simplify(solver.solid_model._second_invariant(M) - deviatoric) == 0

    assert sympy.simplify(
        unknowns.second_invariant(sympy.eye(2)) - expected_I2
    ) == 0
    assert sympy.simplify(
        unknowns.second_invariant(sympy.Matrix([[3, 1], [1, 5]]))
        - expected_anisotropic
    ) == 0
    assert unknowns.second_invariant(None) is None
    assert sympy.simplify(
        unknowns.second_invariant(sympy.Integer(1)) - sympy.sqrt(2) / 2
    ) == 0
    assert sympy.simplify(
        unknowns.Einv2 - unknowns.second_invariant(unknowns.E)
    ) == 0


@pytest.mark.parametrize(
    "plane_strain, expected",
    ((True, 25 * np.sqrt(3.0)), (False, 50.0)),
    ids=("plane_strain", "two_dimensional"),
)
@pytest.mark.tier_b
def test_a_compacting_solids_yield_viscosity_uses_the_deviatoric_rate(
    plane_strain, expected
):
    r"""The plastic viscosity is ``tau_y / (2 edot_II')`` of the deviatoric
    rate, not of the full one.

    A prescribed solid velocity ``u_s = (eps x, 0)`` on a 2-D mesh gives
    ``E = diag(eps, 0)``. In plane strain its deviatoric invariant is
    ``eps/sqrt(3)`` and its full invariant is ``eps/sqrt(2)``; with
    ``tau_y = 1``, ``eta_0 = 100`` and ``eps = 0.02`` the yielded viscosity is
    ``sqrt(3)/(2 eps) = 25*sqrt(3) = 43.3013``, where the full invariant gives
    ``1/(sqrt(2) eps) = 35.36``.

    In a genuinely 2-D domain (``plane_strain=False``, with the consistent
    ``c = 1``) its deviatoric invariant is ``eps/2``, so the yielded viscosity
    is ``1/(2 eps/2) = 1/eps = 50``.
    """
    solver_parameters = {"plane_strain": plane_strain}
    if not plane_strain:
        solver_parameters["c"] = sympy.Integer(1)
    solver = _hydrostatic_column(
        uw.constitutive_models.ViscoPlasticFlowModel,
        yield_stress=sympy.Integer(1),
        **solver_parameters,
    )
    constitutive_model = solver.solid_model
    constitutive_model.yield_mode = "min"

    eps = 0.02
    coords = np.asarray(solver.u_s.coords)
    velocity = np.zeros_like(solver.u_s.array)
    velocity[:, 0, 0] = eps * coords[:, 0]
    solver.u_s.array[:] = velocity
    points = np.array([[0.25, 0.25], [0.5, 0.5], [0.75, 0.75]])

    viscosity = uw.function.evaluate(constitutive_model.viscosity.sym, points)
    np.testing.assert_allclose(viscosity, expected, rtol=1.0e-12)


@pytest.mark.tier_b
def test_a_three_dimensional_mesh_is_always_three_dimensional():
    r"""A 3-D mesh has three-dimensional invariants under the default
    ``plane_strain=True``, and refuses ``plane_strain=False`` because the
    flag is defined only for a 2-D mesh.
    """
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(2, 2, 2),
        minCoords=(0.0, 0.0, 0.0),
        maxCoords=(1.0, 1.0, 1.0),
        degree=1,
        qdegree=1,
    )
    solver = _solver(mesh, "reference")
    assert solver.plane_strain is True
    unknowns = solver.Unknowns

    M = sympy.Matrix.diag(1, 0, 0)
    assert sympy.simplify(
        unknowns.second_invariant(M) - 1 / sympy.sqrt(3)
    ) == 0
    assert unknowns.second_invariant(sympy.eye(3)) == 0
    assert sympy.simplify(
        solver.solid_model._second_invariant(M)
        - unknowns.second_invariant(M)
    ) == 0
    assert sympy.simplify(
        unknowns.Einv2 - unknowns.second_invariant(unknowns.E)
    ) == 0

    with pytest.raises(ValueError, match="plane_strain=False is only defined for a 2-D mesh"):
        _solver(mesh, "reference", plane_strain=False)
