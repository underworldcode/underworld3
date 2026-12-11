"""Manufactured convergence tests for the stock-model Stokes--Darcy solver."""

from enum import Enum

import numpy as np
import pytest
import sympy

import underworld3 as uw


pytestmark = pytest.mark.level_3


LINEAR_REFERENCE_ERRORS = {
    8: {"u_s": 1.2369e-2, "p_t": 4.6393e-4, "p_f": 5.6445e-5},
    16: {"u_s": 1.5790e-3, "p_t": 1.1535e-4, "p_f": 1.4112e-5},
}


def _pin_total_pressure_at_origin(mesh, solver, exact_pressure):
    """Apply the reference pressure pin to the vertex at coordinates (0, 0)."""
    label_name = "MMS_LowerLeft_TotalPressure_Pin"
    labels = {boundary.name: boundary.value for boundary in mesh.boundaries}
    label_value = 1207
    labels[label_name] = label_value
    mesh.boundaries = Enum("Boundaries", labels)
    mesh.dm.createLabel(label_name)

    coordinate_section = mesh.dm.getCoordinateSection()
    coordinate_vector = mesh.dm.getCoordinatesLocal()
    pin_point = None
    for point in range(*coordinate_section.getChart()):
        dof = coordinate_section.getDof(point)
        offset = coordinate_section.getOffset(point)
        if dof == mesh.dim and np.allclose(
            coordinate_vector.array[offset : offset + dof],
            (0.0, 0.0),
            rtol=0.0,
            atol=1.0e-12,
        ):
            pin_point = point
            break
    if pin_point is None:
        raise RuntimeError("The MMS mesh has no lower-left vertex")
    mesh.dm.setLabelValue(label_name, pin_point, label_value)
    solver.add_dirichlet_bc(sympy.Matrix([exact_pressure]), label_name, field_id=1)


def _mms_problem(
    element_res,
    compaction_law,
    a,
    b,
    buoyancy=False,
    pressure_mode="total",
    lambda_inv=None,
    e=None,
    pin="label",
):
    """Build the manufactured problem at ``element_res``.

    ``pin`` selects how the reference pressure level is fixed: ``"label"`` labels
    the origin vertex from each rank's own points (correct in serial only),
    ``"api"`` calls :meth:`TwoPhaseStokesDarcy.pin_field_at_point`, which is
    collective, and ``None`` applies no pin.
    """
    if pressure_mode not in ("total", "compaction"):
        raise ValueError("pressure_mode must be 'total' or 'compaction'")
    if pin not in ("label", "api", None):
        raise ValueError("pin must be 'label', 'api' or None")
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(element_res, element_res),
        minCoords=(0.0, 0.0),
        maxCoords=(1.0, 1.0),
        qdegree=8,
    )
    x, y = mesh.X
    eta0 = sympy.Integer(1)
    phi = sympy.Rational(1, 10)
    pressure_scale = sympy.Integer(1000)
    kD0 = sympy.Integer(5000)
    if pressure_mode == "total":
        e = sympy.Float("1e-10") if e is None else sympy.sympify(e)
        lambda_inv = (
            1 / (eta0 * sympy.Integer(10**8))
            if lambda_inv is None
            else sympy.sympify(lambda_inv)
        )
    else:
        e = sympy.Integer(0)
        lambda_inv = sympy.Integer(0)
    c = sympy.Rational(2, 3)
    rho_s = sympy.Integer(3000)
    rho_f = sympy.Integer(2500)
    gravity = sympy.Matrix([0, -10])
    mixture_force = (phi * rho_f + (1 - phi) * rho_s) * gravity
    fluid_force = rho_f * gravity.T
    if not buoyancy:
        mixture_force = sympy.zeros(mesh.dim, 1)
        fluid_force = sympy.zeros(1, mesh.dim)

    exact_pt = pressure_scale * sympy.exp(
        sympy.Rational(1, 10) * x**3 - sympy.Rational(2, 5) * y**2
    )
    exact_pf = 20 * phi * pressure_scale * sympy.exp(
        sympy.Rational(11, 100) * x + sympy.Rational(17, 100) * y
    )
    exact_pc = exact_pt - exact_pf
    exact_velocity = sympy.Matrix(
        [
            sympy.sin(10 * x + 9 * y),
            sympy.cos(9 * x + 6 * y**2),
        ]
    )
    exact_gradient = exact_velocity.jacobian(mesh.CoordinateSystem.N)
    exact_divergence = sympy.trace(exact_gradient)
    exact_solid_pressure = (
        exact_pt if pressure_mode == "total" else exact_pc
    )
    exact_eta = eta0 * sympy.exp(a * exact_solid_pressure / pressure_scale)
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
    manufactured_momentum_force = sympy.Matrix(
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
    # The mixture force cancels here; buoyancy exercises Darcy's s term only.
    manufactured_momentum_source = manufactured_momentum_force - mixture_force
    momentum_source = mixture_force + manufactured_momentum_source
    if pressure_mode == "total":
        continuity_source = (
            -exact_divergence
            - exact_xi_lambda_inv * exact_pt
            + exact_xi_inv * exact_pf
        )
        darcy_source = (
            sympy.diff(exact_permeability * sympy.diff(exact_pf, x), x)
            + sympy.diff(exact_permeability * sympy.diff(exact_pf, y), y)
            - sum(
                sympy.diff(
                    exact_permeability * fluid_force[0, direction],
                    mesh.CoordinateSystem.N[direction],
                )
                for direction in range(mesh.dim)
            )
            + exact_xi_inv * exact_pt
            - exact_xi_e_inv * exact_pf
        )
    else:
        continuity_source = -exact_divergence - exact_xi_inv * exact_pc
        darcy_source = (
            sympy.diff(exact_permeability * sympy.diff(exact_pf, x), x)
            + sympy.diff(exact_permeability * sympy.diff(exact_pf, y), y)
            - sum(
                sympy.diff(
                    exact_permeability * fluid_force[0, direction],
                    mesh.CoordinateSystem.N[direction],
                )
                for direction in range(mesh.dim)
            )
            + exact_xi_inv * exact_pc
        )

    u_s = uw.discretisation.MeshVariable(
        f"mms_u_s_{compaction_law}_{element_res}",
        mesh,
        2,
        degree=2,
        continuous=True,
    )
    p_t = uw.discretisation.MeshVariable(
        f"mms_p_t_{compaction_law}_{element_res}",
        mesh,
        1,
        degree=1,
        continuous=True,
    )
    p_f = uw.discretisation.MeshVariable(
        f"mms_p_f_{compaction_law}_{element_res}",
        mesh,
        1,
        degree=1,
        continuous=True,
    )
    # In compaction mode p_t is the p_c field slot, not total pressure.
    eta_unknown = eta0 * sympy.exp(a * p_t.sym[0] / pressure_scale)
    eta_phi_unknown = (1 - phi) * eta_unknown
    xi_inv_unknown = (
        phi / eta_unknown
        if compaction_law == "reference"
        else phi / eta_phi_unknown
    )
    solver = uw.systems.TwoPhaseStokesDarcy(
        mesh,
        u_s,
        p_t,
        p_f,
        xi_inv=xi_inv_unknown,
        lambda_inv=lambda_inv,
        e=e,
        c=c,
        pressure_mode=pressure_mode,
    )
    solver.solid_model.Parameters.shear_viscosity_0 = eta_phi_unknown
    solver.fluid_model.Parameters.permeability = kD0 * phi**3 * (
        1 + b * (p_f.sym[0] / pressure_scale) ** 2
    )
    solver.fluid_model.Parameters.s = fluid_force
    solver.bodyforce = momentum_source
    solver.continuity_source = continuity_source
    solver.darcy_source = darcy_source
    # ``pin`` chooses the mechanism, not whether a pin is applied. The "label"
    # path scans each rank's own vertices, so it fixes the level only where the
    # scan happens to find the origin; "api" goes through the solver method, which
    # identifies the vertex collectively and labels it on every rank holding it.
    if pressure_mode == "total" and not (lambda_inv == 0 and e == 0):
        if pin == "label":
            _pin_total_pressure_at_origin(mesh, solver, exact_pt)
        elif pin == "api":
            solver.pin_field_at_point(
                field_id=1,
                value=float(exact_pt.subs({x: 0.0, y: 0.0})),
                at=(0.0, 0.0),
            )
    for boundary in ("Bottom", "Top", "Left", "Right"):
        solver.add_dirichlet_bc(
            sympy.Matrix([exact_velocity[0], exact_velocity[1]]),
            boundary,
            field_id=0,
        )
        solver.add_dirichlet_bc(sympy.Matrix([exact_pf]), boundary, field_id=2)

    solver.tolerance = 1.0e-10
    solver.petsc_options["snes_type"] = "newtonls"
    solver.petsc_options["snes_max_it"] = 50
    solver.petsc_options["snes_rtol"] = 1.0e-10
    solver.petsc_options["snes_atol"] = 1.0e-10
    solver.petsc_options["ksp_type"] = "preonly"
    solver.petsc_options["pc_type"] = "lu"
    solver.petsc_options["pc_factor_mat_solver_type"] = "mumps"
    return solver, (exact_velocity, exact_pt, exact_pf)


def _strong_residuals_at_exact_fields(solver, exact_fields):
    exact_velocity, exact_pt, exact_pf = exact_fields
    exact_pc = exact_pt - exact_pf
    exact_solid_pressure = (
        exact_pt if solver.pressure_mode == "total" else exact_pc
    )
    rows = solver.residuals
    entries = [entry for row in rows for block in row for entry in sympy.Matrix(block)]
    parameters = (
        solver.solid_model.Parameters.shear_viscosity_0,
        solver.fluid_model.Parameters.permeability,
    )
    parameter_replacements = {
        sympy.sympify(parameter): sympy.sympify(parameter.sym)
        for parameter in parameters
    }
    expanded = [sympy.sympify(entry) for entry in entries]
    for _ in range(len(parameter_replacements) + 1):
        expanded = [entry.xreplace(parameter_replacements) for entry in expanded]

    field_substitutions = {
        solver.u_s.sym[0, 0]: exact_velocity[0],
        solver.u_s.sym[0, 1]: exact_velocity[1],
        solver.p_t.sym[0]: exact_solid_pressure,
        solver.p_f.sym[0]: exact_pf,
    }
    for field, exact_field in (
        (solver.u_s, exact_velocity),
        (solver.p_f, sympy.Matrix([exact_pf])),
    ):
        field_gradient = field.sym.jacobian(solver.mesh.CoordinateSystem.N)
        exact_gradient = exact_field.jacobian(solver.mesh.CoordinateSystem.N)
        for row in range(field_gradient.rows):
            for column in range(field_gradient.cols):
                field_substitutions[field_gradient[row, column]] = exact_gradient[
                    row, column
                ]
    residual_entries = [entry.xreplace(field_substitutions) for entry in expanded]

    dim = solver.mesh.dim
    coordinates = solver.mesh.CoordinateSystem.N
    cursor = 0
    momentum_f0 = sympy.Matrix(residual_entries[cursor : cursor + dim])
    cursor += dim
    momentum_f1 = sympy.Matrix(
        dim, dim, residual_entries[cursor : cursor + dim * dim]
    )
    cursor += dim * dim
    continuity_f0 = residual_entries[cursor]
    cursor += 1 + dim
    darcy_f0 = residual_entries[cursor]
    cursor += 1
    darcy_f1 = sympy.Matrix(1, dim, residual_entries[cursor : cursor + dim])
    return [
        *[
            momentum_f0[row]
            - sum(
                sympy.diff(momentum_f1[row, column], coordinates[column])
                for column in range(dim)
            )
            for row in range(dim)
        ],
        continuity_f0,
        darcy_f0
        - sum(
            sympy.diff(darcy_f1[0, column], coordinates[column])
            for column in range(dim)
        ),
    ]


def _exact_solid_pressure(solver, exact_fields):
    _exact_velocity, exact_pt, exact_pf = exact_fields
    return exact_pt if solver.pressure_mode == "total" else exact_pt - exact_pf


def _canonicalize_symbols_by_name(expression):
    expression = sympy.sympify(expression)
    replacements = {
        symbol: sympy.Symbol(str(symbol)) for symbol in expression.free_symbols
    }
    return expression.xreplace(replacements)


def _volume_relative_l2(field, exact):
    exact_components = tuple(exact) if field.num_components > 1 else (exact,)
    numerical_components = tuple(
        field.sym[index] for index in range(field.num_components)
    )
    error_integrand = sum(
        (numerical - analytical) ** 2
        for numerical, analytical in zip(numerical_components, exact_components)
    )
    exact_integrand = sum(component**2 for component in exact_components)
    error = float(uw.maths.Integral(field.mesh, fn=error_integrand).evaluate())
    norm = float(uw.maths.Integral(field.mesh, fn=exact_integrand).evaluate())
    return np.sqrt(max(error, 0.0) / max(norm, np.finfo(float).tiny))


@pytest.mark.tier_b
def test_total_and_compaction_mms_sources_are_symbolically_identical():
    """The pressure substitution makes the scalar sources identical at lambda=e=0."""
    p_t, p_c, p_f = sympy.symbols("p_t p_c p_f")
    xi_inv = sympy.symbols("xi_inv", positive=True)
    lambda_inv, regularization = sympy.symbols("lambda_inv regularization")
    div_u, div_darcy = sympy.symbols("div_u div_darcy")

    total_continuity_source = (
        -div_u - (xi_inv + lambda_inv) * p_t + xi_inv * p_f
    )
    compaction_continuity_source = -div_u - xi_inv * p_c
    total_darcy_source = (
        div_darcy + xi_inv * p_t
        - sympy.sqrt(xi_inv**2 + regularization**2) * p_f
    )
    compaction_darcy_source = div_darcy + xi_inv * p_c
    total_momentum_pressure = -p_t
    compaction_momentum_pressure = -(p_c + p_f)
    pressure_substitution = {p_t: p_c + p_f, lambda_inv: 0, regularization: 0}

    assert sympy.simplify(
        total_continuity_source.subs(pressure_substitution)
        - compaction_continuity_source
    ) == 0
    assert sympy.simplify(
        total_darcy_source.subs(pressure_substitution)
        - compaction_darcy_source
    ) == 0
    assert sympy.simplify(
        total_momentum_pressure.subs(pressure_substitution)
        - compaction_momentum_pressure
    ) == 0


@pytest.mark.parametrize("compaction_law", ("reference", "paper"))
@pytest.mark.tier_b
def test_buoyancy_mms_symbolic_residuals_are_zero(compaction_law):
    """Our own buoyancy MMS; the paper's Sec. 4.1.1 does not specify whether buoyancy was retained."""
    solver, exact_fields = _mms_problem(
        2,
        compaction_law,
        a=sympy.Rational(1, 2),
        b=sympy.Integer(1),
        buoyancy=True,
    )
    residuals = _strong_residuals_at_exact_fields(solver, exact_fields)
    simplified = [sympy.simplify(sympy.expand(residual)) for residual in residuals]
    assert simplified == [0] * len(simplified), simplified


@pytest.mark.parametrize("compaction_law", ("reference", "paper"))
@pytest.mark.parametrize(
    ("a", "b"),
    (
        (sympy.Integer(0), sympy.Integer(0)),
        (sympy.Rational(1, 2), sympy.Integer(1)),
    ),
)
@pytest.mark.tier_b
def test_compaction_mms_symbolic_residuals_are_zero(compaction_law, a, b):
    solver, exact_fields = _mms_problem(
        2,
        compaction_law,
        a=a,
        b=b,
        buoyancy=True,
        pressure_mode="compaction",
    )
    residuals = _strong_residuals_at_exact_fields(solver, exact_fields)
    simplified = [sympy.simplify(sympy.expand(residual)) for residual in residuals]
    assert simplified == [0] * len(simplified), simplified


@pytest.mark.parametrize("element_res", (8, 16))
@pytest.mark.tier_b
def test_linear_mms_reference_and_paper_laws(element_res):
    for compaction_law in ("reference", "paper"):
        solver, exact_fields = _mms_problem(
            element_res, compaction_law, a=sympy.Integer(0), b=sympy.Integer(0)
        )
        np.testing.assert_allclose(
            np.asarray(solver.fluid_model.Parameters.s.sym, dtype=float),
            np.zeros((1, solver.mesh.dim)),
        )
        solver.solve(zero_init_guess=True)
        iterations = int(solver.snes.getIterationNumber())
        pressure_name = "p_t" if solver.pressure_mode == "total" else "p_c"
        errors = {
            name: _volume_relative_l2(field, exact)
            for name, field, exact in zip(
                ("u_s", pressure_name, "p_f"),
                solver.mixed_fields,
                (
                    exact_fields[0],
                    _exact_solid_pressure(solver, exact_fields),
                    exact_fields[2],
                ),
            )
        }
        assert int(solver.snes.getConvergedReason()) > 0
        assert iterations == 1
        print(
            f"linear {compaction_law} {element_res}x{element_res}: "
            f"iterations={iterations}, relative volume-L2 errors={errors}"
        )
        if compaction_law == "reference":
            for name, target in LINEAR_REFERENCE_ERRORS[element_res].items():
                assert abs(errors[name] - target) / target < 1.0e-3


@pytest.mark.tier_b
def test_compaction_mms_error_orders_and_newton_steps():
    relative_errors = {}
    for element_res in (8, 16):
        solver, exact_fields = _mms_problem(
            element_res,
            "reference",
            a=sympy.Integer(0),
            b=sympy.Integer(0),
            buoyancy=True,
            pressure_mode="compaction",
        )
        solver.solve(zero_init_guess=True)
        assert int(solver.snes.getConvergedReason()) > 0
        assert int(solver.snes.getIterationNumber()) == 1
        relative_errors[element_res] = {
            name: _volume_relative_l2(field, exact)
            for name, field, exact in zip(
                ("u_s", "p_c", "p_f"),
                solver.mixed_fields,
                (
                    exact_fields[0],
                    _exact_solid_pressure(solver, exact_fields),
                    exact_fields[2],
                ),
            )
        }
        print(
            f"linear compaction {element_res}x{element_res}: "
            f"one Newton step, relative errors={relative_errors[element_res]}"
        )

    coarse = relative_errors[8]
    fine = relative_errors[16]
    orders = {
        name: np.log(coarse[name] / fine[name]) / np.log(2.0)
        for name in coarse
    }
    assert abs(orders["u_s"] - 3.0) < 0.2, orders
    assert abs(orders["p_c"] - 2.0) < 0.2, orders
    assert abs(orders["p_f"] - 2.0) < 0.2, orders
    print(f"linear compaction convergence orders={orders}")


@pytest.mark.tier_b
def test_total_and_compaction_modes_are_discretely_equivalent():
    """A linear, zero-regularisation MMS compares the transformed discrete systems."""
    total_solver, _exact_fields = _mms_problem(
        8,
        "reference",
        a=sympy.Integer(0),
        b=sympy.Integer(0),
        buoyancy=True,
        pressure_mode="total",
        lambda_inv=0,
        e=0,
    )
    total_solver.solve(zero_init_guess=True)
    assert int(total_solver.snes.getConvergedReason()) > 0
    total_velocity = np.array(total_solver.u_s.array, copy=True)
    total_pressure = np.array(total_solver.p_t.array, copy=True)
    total_fluid_pressure = np.array(total_solver.p_f.array, copy=True)

    compaction_solver, _compaction_exact_fields = _mms_problem(
        8,
        "reference",
        a=sympy.Integer(0),
        b=sympy.Integer(0),
        buoyancy=True,
        pressure_mode="compaction",
    )
    assert sympy.simplify(
        _canonicalize_symbols_by_name(total_solver.continuity_source)
        - _canonicalize_symbols_by_name(compaction_solver.continuity_source)
    ) == 0
    assert sympy.simplify(
        _canonicalize_symbols_by_name(total_solver.darcy_source)
        - _canonicalize_symbols_by_name(compaction_solver.darcy_source)
    ) == 0
    compaction_solver.solve(zero_init_guess=True)
    assert int(compaction_solver.snes.getConvergedReason()) > 0

    max_pressure_difference = float(
        np.max(
            np.abs(
                compaction_solver.p_t.array[:, 0, 0]
                + compaction_solver.p_f.array[:, 0, 0]
                - total_pressure[:, 0, 0]
            )
        )
    )
    max_velocity_difference = float(
        np.max(np.abs(compaction_solver.u_s.array - total_velocity))
    )
    max_fluid_pressure_difference = float(
        np.max(
            np.abs(compaction_solver.p_f.array[:, 0, 0] - total_fluid_pressure[:, 0, 0])
        )
    )
    print(
        "MMS mode-equivalence max differences: "
        f"|p_c+p_f-p_t|={max_pressure_difference:.6e}; "
        f"|u_c-u_t|={max_velocity_difference:.6e}; "
        f"|p_f,c-p_f,t|={max_fluid_pressure_difference:.6e}"
    )
    assert max_pressure_difference < 1.0e-8
    assert max_velocity_difference < 1.0e-8
    assert max_fluid_pressure_difference < 1.0e-8


@pytest.mark.parametrize("compaction_law", ("reference", "paper"))
@pytest.mark.tier_b
def test_buoyant_nonlinear_mms_symbolic_residuals_are_zero(compaction_law):
    """Our own buoyancy MMS; the paper's Sec. 4.1.1 does not specify whether buoyancy was retained."""
    solver, exact_fields = _mms_problem(
        2,
        compaction_law,
        a=sympy.Rational(1, 2),
        b=sympy.Integer(1),
        buoyancy=True,
    )
    residuals = _strong_residuals_at_exact_fields(solver, exact_fields)
    simplified = [sympy.simplify(sympy.expand(residual)) for residual in residuals]
    assert simplified == [0] * len(simplified), simplified


@pytest.mark.tier_b
def test_linear_buoyant_mms_error_orders_and_newton_steps():
    densities = {"solid": 3000.0, "fluid": 2500.0}
    relative_errors = {}
    for compaction_law in ("reference", "paper"):
        relative_errors[compaction_law] = {}
        for element_res in (8, 16):
            solver, exact_fields = _mms_problem(
                element_res,
                compaction_law,
                a=sympy.Integer(0),
                b=sympy.Integer(0),
                buoyancy=True,
            )
            np.testing.assert_allclose(
                np.asarray(solver.fluid_model.Parameters.s.sym, dtype=float),
                np.asarray([[0.0, -densities["fluid"] * 10.0]]),
            )
            solver.solve(zero_init_guess=True)
            assert int(solver.snes.getConvergedReason()) > 0
            assert int(solver.snes.getIterationNumber()) == 1
            relative_errors[compaction_law][element_res] = {
                name: _volume_relative_l2(field, exact)
                for name, field, exact in zip(
                    ("u_s", "p_t", "p_f"), solver.mixed_fields, exact_fields
                )
            }
            print(
                f"buoyant linear {compaction_law} {element_res}x{element_res}: "
                f"one Newton step, errors={relative_errors[compaction_law][element_res]}"
            )

    for compaction_law in relative_errors:
        coarse = relative_errors[compaction_law][8]
        fine = relative_errors[compaction_law][16]
        orders = {
            name: np.log(coarse[name] / fine[name]) / np.log(2.0)
            for name in coarse
        }
        assert abs(orders["u_s"] - 3.0) < 0.2, orders
        assert abs(orders["p_t"] - 2.0) < 0.2, orders
        assert abs(orders["p_f"] - 2.0) < 0.2, orders
        print(f"buoyant linear {compaction_law} convergence orders={orders}")


@pytest.mark.parametrize(
    "element_res",
    (8, 16, pytest.param(32, marks=pytest.mark.slow)),
)
@pytest.mark.tier_b
def test_nonlinear_mms_cold_start_has_quadratic_newton_convergence(element_res):
    solver, _exact_fields = _mms_problem(
        element_res,
        "reference",
        a=sympy.Rational(1, 2),
        b=sympy.Integer(1),
    )
    solver._build(verbose=False)
    solver.snes.setConvergenceHistory()
    solver.solve(zero_init_guess=True)
    reason = int(solver.snes.getConvergedReason())
    iterations = int(solver.snes.getIterationNumber())
    final_residual = float(solver.snes.getFunctionNorm())
    residual_history = [
        float(value) for value in solver.snes.getConvergenceHistory()[0]
    ]
    orders = [
        float(
            np.log(residual_history[index + 1] / residual_history[index])
            / np.log(residual_history[index] / residual_history[index - 1])
        )
        for index in range(1, len(residual_history) - 1)
        if residual_history[index - 1] > residual_history[index] > residual_history[index + 1] > 0.0
    ]

    residual_tolerance = 1.0e-8
    monotonicity_tolerance = 1.0e-8
    late_order_tolerance = 0.15
    assert reason > 0
    assert final_residual < residual_tolerance
    assert all(
        later <= earlier * (1.0 + monotonicity_tolerance)
        for earlier, later in zip(residual_history[:-1], residual_history[1:])
    ), residual_history
    assert orders and abs(orders[-1] - 2.0) <= late_order_tolerance, orders
    print(
        f"nonlinear reference {element_res}x{element_res}: "
        f"Newton iterations={iterations}, final residual={final_residual:.3e}, "
        f"residuals={residual_history}, orders={orders}"
    )


@pytest.mark.tier_b
def test_projected_darcy_velocity_matches_negative_stock_flux():
    solver, _exact_fields = _mms_problem(
        8, "reference", a=sympy.Integer(0), b=sympy.Integer(0)
    )
    solver.solve(zero_init_guess=True)

    projected_components = tuple(solver.v.sym[index] for index in range(solver.mesh.dim))
    target_flux = -solver.fluid_model.flux.T
    target_components = tuple(target_flux[0, index] for index in range(solver.mesh.dim))
    error_integrand = sum(
        (projected - target) ** 2
        for projected, target in zip(projected_components, target_components)
    )
    target_integrand = sum(target**2 for target in target_components)
    error_squared = float(
        uw.maths.Integral(solver.mesh, fn=error_integrand).evaluate()
    )
    target_squared = float(
        uw.maths.Integral(solver.mesh, fn=target_integrand).evaluate()
    )
    relative_projection_error = np.sqrt(
        max(error_squared, 0.0) / max(target_squared, np.finfo(float).tiny)
    )
    tolerance = 0.1
    assert target_squared > 0.0
    assert relative_projection_error < tolerance
    assert float(np.linalg.norm(solver.v.array)) > 0.0
    print(
        "Darcy physical velocity projection: "
        f"relative L2 error={relative_projection_error:.3e}, tolerance={tolerance:.1e}"
    )
