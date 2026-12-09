"""Several ``pin_field_at_point`` calls on one field must not collide.

Each pin used to register under ``1200 + field_id`` regardless of how many pins
that field already had. Python's Enum treats equal values as aliases, and
iterating an Enum skips aliases, so the next pin rebuilt the enum without the
aliased name. BC setup then raised ``KeyError`` for that name
(``mesh.boundaries[bc.boundary]``) before the solve could start.

The first test checks the label bookkeeping on its own; the second checks that
both pins actually constrain the solution, so a registration fix that never
reaches the assembly would still fail here.
"""

import numpy as np
import pytest
import sympy

import underworld3 as uw


pytestmark = pytest.mark.level_1


def _pinned_solver(resolution=8):
    """Two-phase solver with ``xi_inv = 0``, so ``p_t`` has a constant null space."""
    uw.reset_default_model()
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(resolution, resolution),
        minCoords=(0.0, 0.0),
        maxCoords=(1.0, 1.0),
        qdegree=4,
    )
    u_s = uw.discretisation.MeshVariable("pins_u_s", mesh, 2, degree=2, continuous=True)
    p_t = uw.discretisation.MeshVariable("pins_p_t", mesh, 1, degree=1, continuous=True)
    p_f = uw.discretisation.MeshVariable("pins_p_f", mesh, 1, degree=1, continuous=True)

    solver = uw.systems.TwoPhaseStokesDarcy(
        mesh,
        u_s,
        p_t,
        p_f,
        xi_inv=0.0,
        lambda_inv=0.0,
        e=0.0,
        pressure_mode="total",
    )
    solver.solid_model.Parameters.shear_viscosity_0 = 1.0
    solver.fluid_model.Parameters.permeability = 1.0
    solver.petsc_options["ksp_type"] = "preonly"
    solver.petsc_options["pc_type"] = "lu"

    solver.add_dirichlet_bc(sympy.Matrix([1.0, 0.0]), "Top", field_id=0)
    for boundary in ("Bottom", "Left", "Right"):
        solver.add_dirichlet_bc(sympy.Matrix([0.0, 0.0]), boundary, field_id=0)
    for boundary in ("Bottom", "Top", "Left", "Right"):
        solver.add_dirichlet_bc(sympy.Matrix([0.0]), boundary, field_id=2)
    return solver, p_t


@pytest.mark.tier_a
def test_third_pin_keeps_the_earlier_label_names():
    """Three pins on one field leave three distinct, addressable labels.

    This is the exact case that raised ``KeyError: 'pin_pf_1'``: the third pin
    rebuilt the boundary enum from an iteration, which had dropped the aliased
    second name. Only the first pin may keep the historical value.
    """
    solver, _ = _pinned_solver()

    names = [
        solver.pin_field_at_point(field_id=1, value=0.0, at=at, label_name=name)
        for at, name in (
            ((0.0, 0.0), "pin_pf_0"),
            ((1.0, 0.0), "pin_pf_1"),
            ((0.0, 1.0), "pin_pf_2"),
        )
    ]

    members = solver.mesh.boundaries.__members__
    values = [solver.mesh.boundaries[name].value for name in names]
    assert all(name in members for name in names)
    assert len(set(values)) == len(values), values
    assert values[0] == 1200 + 1
    # The lookup BC setup performs, and the one that used to raise KeyError for
    # the middle pin after the enum was rebuilt.
    assert solver.mesh.boundaries["pin_pf_1"].value == values[1]


@pytest.mark.tier_a
def test_default_label_name_is_unchanged_for_a_single_pin():
    """A lone pin keeps the default name and value existing callers rely on."""
    solver, _ = _pinned_solver()
    name = solver.pin_field_at_point(field_id=1, value=0.0, at=(0.0, 0.0))
    assert name == "pin_field_1"
    assert solver.mesh.boundaries[name].value == 1200 + 1


@pytest.mark.tier_a
def test_two_pins_both_constrain_the_solution():
    """Two pins with different values both hold in the solved field."""
    solver, p_t = _pinned_solver()

    pinned = {(0.0, 0.0): 5.0, (1.0, 0.0): 7.0}
    for index, (at, value) in enumerate(pinned.items()):
        solver.pin_field_at_point(
            field_id=1, value=value, at=at, label_name=f"pin_pf_{index}"
        )

    solver.petsc_options["pc_factor_shift_type"] = "nonzero"
    solver.petsc_options["pc_factor_shift_amount"] = 1.0e-10
    solver.solve(zero_init_guess=True)
    assert int(solver.snes.getConvergedReason()) > 0

    coordinates = np.asarray(p_t.coords)
    values = np.asarray(p_t.array)[:, 0, 0]
    for at, expected in pinned.items():
        nearest = np.argmin(np.sum((coordinates - np.array(at)) ** 2, axis=1))
        assert values[nearest] == pytest.approx(expected, abs=1.0e-8)


@pytest.mark.tier_a
def test_pin_at_a_split_trace_labels_one_vertex():
    """A pin at a duplicated vertex constrains one dof, not both copies.

    A split-node fault leaves two distinct vertices at every coordinate along
    its trace. The label used to be applied to every point whose coordinates
    matched, so a pin on the trace constrained two dofs -- more than the caller
    asked for, and invisible in the solution. Counting the labelled points is
    the direct measure; in serial exactly one may carry the pin.
    """
    from test_0846_fault_contact import _split_box

    uw.reset_default_model()
    mesh = _split_box(cell_size=1 / 10)

    section = mesh.dm.getCoordinateSection()
    coordinates = mesh.dm.getCoordinatesLocal()
    counts = {}
    for point in range(*section.getChart()):
        if section.getDof(point) != mesh.dim:
            continue
        offset = section.getOffset(point)
        xyz = tuple(
            float(round(value, 12)) for value in coordinates.array[offset : offset + mesh.dim]
        )
        counts[xyz] = counts.get(xyz, 0) + 1
    coincident = next((c for c, n in counts.items() if n > 1), None)
    unique = next((c for c, n in counts.items() if n == 1), None)
    assert coincident is not None, "the split mesh has no duplicated vertex"

    variable = uw.discretisation.MeshVariable
    u_s = variable("split_pin_u", mesh, mesh.dim, degree=2, continuous=True)
    p_c = variable("split_pin_pc", mesh, 1, degree=1, continuous=True)
    p_f = variable("split_pin_pf", mesh, 1, degree=1, continuous=True)
    solver = uw.systems.TwoPhaseStokesDarcy(
        mesh, u_s, p_c, p_f, xi_inv=1.0, lambda_inv=1.0, pressure_mode="total"
    )
    with pytest.raises(ValueError, match="distinct vertices"):
        solver.pin_field_at_point(field_id=2, value=1.0, at=coincident)
    name = None

    # The same call one vertex away from the seam pinpoints one dof, so the
    # refusal above is about the coincidence and not about the mesh.
    name = solver.pin_field_at_point(field_id=2, value=1.0, at=unique)
    value = mesh.boundaries[name].value
    labelled = [
        point
        for point in range(*section.getChart())
        if mesh.dm.getLabelValue(name, point) == value
    ]
    print(f"coincident vertex at {coincident} refused; pin off the seam labelled "
          f"{len(labelled)} point(s)")
    assert len(labelled) == 1
