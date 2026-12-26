r"""State at the integration points: each cell's own update.

A solid law's stored state (a viscous or plastic strain) lives at the
integration points, and its update must read each cell's own gradient there.
The oracle here is independent of the code under test: the field's values at a
cell's integration points (exact: point interpolation in the field's own
basis) are fitted by the cell's polynomial space, and the fit differentiated.
The field's nodal values come from a non-polynomial function, so its gradient
jumps between cells and a projected gradient cannot pass: the projection
misses by 1.0e-2 on the triangles, 1.8e-1 on the tetrahedra and 8.6e-3 on the
quadrilaterals here (measured 2026-12-11), where the update agrees with the fit
to round-off (4e-14).
"""

import itertools
from pathlib import Path

import numpy as np
import pytest
import sympy

import underworld3 as uw
from underworld3.systems._integration_point_state import (
    IntegrationPointState, evaluate_at_integration_points, integration_points)

pytestmark = pytest.mark.level_2

# the fit and the update are both exact; what is left is round-off
ROUNDOFF = 1.0e-12

MESHES = {
    "triangles": (lambda: uw.meshing.UnstructuredSimplexBox(
        minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=1.0 / 8.0, qdegree=3), False),
    "tetrahedra": (lambda: uw.meshing.UnstructuredSimplexBox(
        minCoords=(0.0, 0.0, 0.0), maxCoords=(1.0, 1.0, 1.0), cellSize=1.0 / 3.0,
        qdegree=3), False),
    "quadrilaterals": (lambda: uw.meshing.StructuredQuadBox(elementRes=(6, 5), qdegree=3),
                       True),
}


def _global_max(local):
    return uw.mpi.comm.allreduce(float(local), op=__import__("mpi4py").MPI.MAX)


def _field(mesh, name):
    """A P2 displacement with nodal values from a non-polynomial function."""
    dim = mesh.dim
    u = uw.discretisation.MeshVariable(name, mesh, dim, degree=2)
    c = np.asarray(u.coords)
    columns = [np.sin(3.0 * c[:, 0]) * c[:, 1] ** 2 + (c[:, 2] ** 3 if dim == 3 else 0.0),
               np.cos(2.0 * c[:, 1]) * c[:, 0] ** 2]
    if dim == 3:
        columns.append(np.exp(c[:, 0] * c[:, 2]))
    u.data[...] = np.stack(columns, axis=1).reshape(u.data.shape)
    return u


def _cell_fit(mesh, u, tensor_product):
    """The oracle: values of ``u`` and its gradient at every integration point,
    from a per-cell fit of exactly interpolated values by the cell's space
    (complete quadratics on simplices, degree 2 in each direction on the
    affine quadrilaterals)."""
    dim = mesh.dim
    P = integration_points(mesh)
    ncells, Nq, _ = P.shape
    flat = P.reshape(-1, dim)
    values = np.asarray(uw.function.evaluate(u.sym, flat)).reshape(-1, dim)
    exponents = [e for e in itertools.product(range(3), repeat=dim)
                 if tensor_product or sum(e) <= 2]
    gradient = np.empty((flat.shape[0], dim, dim))
    for cell in range(ncells):
        X = P[cell]
        V = np.stack([np.prod(X ** np.array(e), axis=1) for e in exponents], axis=1)
        coefficients = np.linalg.lstsq(V, values[cell * Nq:(cell + 1) * Nq], rcond=None)[0]
        for k in range(dim):
            dV = np.stack([e[k] * np.prod(X ** np.array([p - (q == k) for q, p in enumerate(e)]),
                                          axis=1) if e[k] else np.zeros(Nq)
                           for e in exponents], axis=1)
            gradient[cell * Nq:(cell + 1) * Nq, :, k] = dV @ coefficients
    return flat, values, gradient


def _stored(var):
    """An integration-point variable's values as ``(n,) + sym.shape``."""
    data = np.asarray(var.data).reshape(-1, var.num_components)
    out = np.empty((data.shape[0],) + var.sym.shape)
    for (i, j), atom in np.ndenumerate(np.array(var.sym.tolist(), dtype=object)):
        out[:, i, j] = data[:, atom.component]
    return out


@pytest.mark.tier_b
@pytest.mark.parametrize("kind", list(MESHES))
def test_the_update_is_each_cells_own_gradient(kind):
    """A strain and a nonlinear function of the field, its gradient and the
    coordinates, stored at every integration point, equal the oracle's to
    round-off; the projected gradient does not."""
    build, tensor_product = MESHES[kind]
    mesh = build()
    dim = mesh.dim
    u = _field(mesh, f"u_{kind}")
    N = mesh.CoordinateSystem.N
    grad = u.sym.jacobian(N)
    eps = (grad + grad.T) / 2
    state = IntegrationPointState(
        mesh, {"strain": (uw.VarType.SYM_TENSOR, "the strain of u"),
               "work": (uw.VarType.SCALAR, "a nonlinear function of u")}, prefix=f"t1_{kind}")
    state.update({"strain": eps, "work": eps.trace() ** 2 + N[0] * u.sym[1] * grad[0, 1]})

    flat, values, G = _cell_fit(mesh, u, tensor_product)
    E = (G + np.transpose(G, (0, 2, 1))) / 2
    scale = _global_max(np.abs(E).max(initial=0.0))
    error = np.abs(_stored(state["strain"]) - E).max(initial=0.0)
    assert _global_max(error) < ROUNDOFF * scale

    work = np.trace(E, axis1=1, axis2=2) ** 2 + flat[:, 0] * values[:, 1] * G[:, 0, 1]
    work_error = np.abs(_stored(state["work"])[:, 0, 0] - work).max(initial=0.0)
    assert _global_max(work_error) < ROUNDOFF * _global_max(np.abs(work).max(initial=0.0))

    projected = np.asarray(uw.function.evaluate(eps, flat)).reshape(-1, dim, dim)
    assert _global_max(np.abs(projected - E).max(initial=0.0)) > 1.0e-3 * scale


def _move_interior_vertices(mesh, amplitude):
    """Move the interior vertices of the unit square or cube by a smooth pattern
    of the given size, the same for a vertex on every rank; the boundary stays
    put."""
    X = np.asarray(mesh.X.coords).copy()
    interior = np.all((X > 1.0e-9) & (X < 1.0 - 1.0e-9), axis=1)
    pattern = np.sin(37.0 * X[:, :1] + 11.0 * X[:, 1:2] * (1 + np.arange(X.shape[1]))
                     + 5.0 * X[:, -1:])
    mesh.deform(X + amplitude * pattern * interior[:, None])


CURVED = {
    "deformed quadrilaterals": lambda: uw.meshing.StructuredQuadBox(
        elementRes=(8, 8), minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), qdegree=3),
    "deformed hexahedra": lambda: uw.meshing.StructuredQuadBox(
        elementRes=(5, 5, 5), minCoords=(0.0, 0.0, 0.0), maxCoords=(1.0, 1.0, 1.0), qdegree=3),
    "cubed sphere": lambda: uw.meshing.CubedSphere(numElements=4, qdegree=3),
}


@pytest.mark.tier_b
@pytest.mark.parametrize("kind", list(CURVED))
def test_every_point_reads_its_own_cell_on_cells_that_are_not_affine(kind):
    """A cell-constant field holding each cell's index reads back as that index
    at every one of the cell's points; a field linear in the coordinates, which
    an isoparametric element holds exactly, has its exact gradient at every
    point. Locating the points again, as the first build of this store did, put
    11 of 8000 points in a neighbouring cell on hexahedra with interior vertices
    moved by 0.01, and failed to locate any on the cubed sphere (PETSc error 62;
    measured 2026-12-11): faces that are not planar."""
    mesh = CURVED[kind]()
    if kind.startswith("deformed"):
        _move_interior_vertices(mesh, 0.01)
    dim = mesh.dim
    tag = kind.replace(" ", "_")
    cells = uw.discretisation.MeshVariable(f"t5_cells_{tag}", mesh, 1, degree=0,
                                           continuous=False)
    start, end = mesh.dm.getHeightStratum(0)
    cells.data[:, 0] = np.arange(end - start, dtype=float)
    A = np.array([[0.3, -1.2, 0.7], [2.0, 0.5, -0.4], [-0.9, 1.1, 0.2]])[:dim, :dim]
    linear = uw.discretisation.MeshVariable(f"t5_linear_{tag}", mesh, dim, degree=2)
    linear.data[...] = np.asarray(linear.coords) @ A.T
    state = IntegrationPointState(
        mesh, {"cell": (uw.VarType.SCALAR, "the owning cell's index"),
               "gradient": (uw.VarType.TENSOR, "the gradient of a linear field")},
        prefix=f"t5_{tag}")
    state.update({"cell": cells.sym[0],
                  "gradient": linear.sym.jacobian(mesh.CoordinateSystem.N)})
    Nq = integration_points(mesh).shape[1]
    misplaced = np.count_nonzero(_stored(state["cell"])[:, 0, 0]
                                 != np.repeat(np.arange(end - start), Nq))
    assert uw.mpi.comm.allreduce(int(misplaced)) == 0
    error = np.abs(_stored(state["gradient"]) - A).max(initial=0.0)
    assert _global_max(error) < ROUNDOFF * np.abs(A).max()


@pytest.mark.tier_b
def test_a_symmetric_state_stores_the_symmetric_part():
    """A symmetric-tensor state given a value that is not symmetric stores its
    symmetric part, not one triangle of it."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.5, qdegree=2)
    x, y = mesh.CoordinateSystem.N[0], mesh.CoordinateSystem.N[1]
    state = IntegrationPointState(mesh, {"s": (uw.VarType.SYM_TENSOR, "a tensor")},
                                  prefix="t6")
    state.update({"s": sympy.Matrix([[x, 2 * y], [0, y]])})
    P = integration_points(mesh).reshape(-1, 2)
    expected = np.stack([np.stack([P[:, 0], P[:, 1]], axis=1),
                         np.stack([P[:, 1], P[:, 1]], axis=1)], axis=1)
    assert np.abs(_stored(state["s"]) - expected).max(initial=0.0) < ROUNDOFF


@pytest.mark.tier_b
def test_a_value_of_another_dimension_is_refused():
    """A state declared in Pa takes a value in GPa and an exact zero, and
    refuses one in km and a plain nonzero number."""
    uw.reset_default_model()
    try:
        uw.get_default_model().set_reference_quantities(
            domain_size=uw.quantity(1, "km"), rock_rigidity=uw.quantity(10, "GPa"),
            loading_time=uw.quantity(1, "kyr"))
        uw.use_nondimensional_scaling(True)
        mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                                 cellSize=0.5, qdegree=2)
        state = IntegrationPointState(mesh, {"stress": (uw.VarType.SCALAR, "a stress", "Pa")},
                                      prefix="t7")
        modulus = uw.expression(r"G_{t7}", uw.quantity(30, "GPa"), "a modulus")
        state.update({"stress": modulus})
        length = uw.expression(r"L_{t7}", uw.quantity(2, "km"), "a length")
        # the units by name: "in Pa", not "in 1 Pa"
        with pytest.raises(ValueError, match=r"declared in Pa, and its value holds km,"):
            state.update({"stress": length})
        # every entry is checked, not the first only (a vector, a tensor)
        tensors = IntegrationPointState(
            mesh, {"traction": (uw.VarType.VECTOR, "a traction", "Pa"),
                   "stress": (uw.VarType.SYM_TENSOR, "a stress", "Pa")}, prefix="t7b")
        with pytest.raises(ValueError, match="another dimension"):
            tensors.update({"traction": [modulus, length]})
        with pytest.raises(ValueError, match="another dimension"):
            tensors.update({"stress": sympy.Matrix([[modulus, 0], [0, length]])})
        # an exact zero is zero in any units: a plain 0 entry is taken (it was
        # refused as "of another dimension", 2026-12-18); a plain nonzero number
        # is ambiguous and refused, saying so
        tensors.update({"stress": sympy.Matrix([[modulus, 0], [0, modulus]]),
                        "traction": [0, modulus]})
        stored = _stored(tensors["stress"])
        assert np.allclose(stored[:, 0, 0], 3.0) and np.allclose(stored[:, 0, 1], 0.0)
        with pytest.raises(ValueError, match="without units"):
            tensors.update({"traction": [2.5, modulus]})
        # a quantity as the value: in model units (30 GPa is 3 reference moduli)
        state.update({"stress": uw.quantity(30, "GPa")})
        assert np.allclose(np.asarray(state["stress"].data), 3.0)
        with pytest.raises(ValueError, match="another dimension"):
            state.update({"stress": uw.quantity(2, "km")})
    finally:
        uw.reset_default_model()
        uw.use_nondimensional_scaling(False)


@pytest.mark.tier_b
def test_an_update_reads_the_start_of_step_state():
    """Every new value is evaluated before any is written, whatever the order
    of the entries."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25, qdegree=2)
    state = IntegrationPointState(mesh, {"a": (uw.VarType.SCALAR, "a scalar"),
                                         "b": (uw.VarType.VECTOR, "a vector")}, prefix="t2")
    P = integration_points(mesh)
    state["a"].cell_data[...] = (P[..., 0] + 2.0 * P[..., 1])[..., None]
    state["b"].cell_data[...] = P
    a, b = state["a"].sym[0], state["b"].sym
    state.update({"b": [a, 2 * b[1]], "a": b[0] + 1})
    x, y = P[..., 0], P[..., 1]
    assert np.abs(state["a"].cell_data[..., 0] - (x + 1)).max(initial=0.0) < ROUNDOFF
    assert np.abs(state["b"].cell_data[..., 0] - (x + 2 * y)).max(initial=0.0) < ROUNDOFF
    assert np.abs(state["b"].cell_data[..., 1] - 2 * y).max(initial=0.0) < ROUNDOFF


@pytest.mark.tier_b
def test_an_update_seen_before_reuses_its_function_on_the_new_values(monkeypatch):
    """A law stepped at a constant step gives the same expression every step: its
    numpy function is built once, and evaluated on each step's own values."""
    import collections
    import underworld3.systems._integration_point_state as store

    built = []
    lambdify = sympy.lambdify
    monkeypatch.setattr(store, "_LAMBDIFIED", collections.OrderedDict())
    monkeypatch.setattr(sympy, "lambdify",
                        lambda *args, **kwargs: built.append(1) or lambdify(*args, **kwargs))
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25, qdegree=2)
    state = IntegrationPointState(mesh, {"a": (uw.VarType.SCALAR, "a scalar")}, prefix="t9")
    P = integration_points(mesh)
    x = P[..., 0]
    a = state["a"].sym[0]
    state["a"].cell_data[...] = x[..., None]
    for step in range(1, 4):                     # a <- 2 a + 1, a new expression each time
        state.update({"a": 2 * state["a"].sym[0] + sympy.Integer(1)})
        expected = 2**step * x + (2**step - 1)
        assert np.abs(state["a"].cell_data[..., 0] - expected).max(initial=0.0) < ROUNDOFF
    assert len(built) == 1
    state.update({"a": 3 * a})                   # another expression builds its own
    assert len(built) == 2


@pytest.mark.tier_b
def test_a_value_that_is_not_finite_is_refused():
    """A NaN or an infinity (a logarithm of a negative number, a division by
    zero) is refused on every rank, not written into the state: numpy's
    warnings are off while a Piecewise's branches are all evaluated, so this is
    the check that sees it."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.5, qdegree=2)
    x = mesh.CoordinateSystem.N[0]
    state = IntegrationPointState(mesh, {"a": (uw.VarType.SCALAR, "a scalar")}, prefix="t10")
    with pytest.raises(FloatingPointError, match="not finite"):
        evaluate_at_integration_points(sympy.log(x - 2), mesh)
    with pytest.raises(FloatingPointError, match="not finite"):
        state.update({"a": sympy.sqrt(x - 2)})
    assert _global_max(np.abs(np.asarray(state["a"].data)).max(initial=0.0)) == 0.0
    # a Piecewise whose untaken branch is not finite is finite where it is taken
    value = evaluate_at_integration_points(sympy.Piecewise((1, x >= 0), (sympy.sqrt(x - 2), True)),
                                           mesh)
    assert np.all(value == 1.0)


@pytest.mark.tier_b
def test_what_the_update_refuses():
    """A derivative of a stored state (it has none), a field of another mesh, a
    symbol that is neither a field nor a coordinate, a value of the wrong
    shape, an undeclared name and a type that is not a state."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.5, qdegree=2)
    other = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                              cellSize=0.5, qdegree=2)
    elsewhere = uw.discretisation.MeshVariable("t3_elsewhere", other, 1, degree=1)
    state = IntegrationPointState(mesh, {"a": (uw.VarType.SCALAR, "a scalar"),
                                         "b": (uw.VarType.VECTOR, "a vector")}, prefix="t3")
    N = mesh.CoordinateSystem.N
    with pytest.raises(ValueError, match="no gradient"):
        state.update({"a": sympy.diff(state["a"].sym[0], N[0])})
    with pytest.raises(ValueError, match="another mesh"):
        state.update({"a": elsewhere.sym[0]})
    with pytest.raises(ValueError, match="neither a field"):
        state.update({"a": sympy.Symbol("t")})
    with pytest.raises(ValueError, match="shape"):
        state.update({"b": sympy.eye(3)})
    with pytest.raises(ValueError, match="scalar"):
        state.update({"b": N[0]})
    with pytest.raises(KeyError, match="holds"):
        state.update({"c": 1.0})
    with pytest.raises(ValueError, match="SCALAR, VECTOR"):
        IntegrationPointState(mesh, {"d": ("scalar", "not a VarType")}, prefix="t3d")
    with pytest.raises(ValueError, match="unevaluated derivative"):
        state.update({"a": sympy.Derivative(N[0] ** 2, N[0])})
    manifold = uw.meshing.SphericalManifold(radius=1.0, cellSize=0.5)
    with pytest.raises(NotImplementedError, match="manifold"):
        IntegrationPointState(manifold, {"a": (uw.VarType.SCALAR, "a scalar")}, prefix="t3m")
    with pytest.raises(NotImplementedError, match="manifold"):
        evaluate_at_integration_points(sympy.Integer(1), manifold)


@pytest.mark.tier_b
def test_the_state_reloads_on_the_mesh_read_back_from_its_file(tmp_path):
    """Written by the native writer and read on the mesh rebuilt from its file
    (repartitioned in parallel), every point gets its own value back. Measured
    also across rank counts: written at 1 and 2, read at 1, 3 and 4, exact."""
    directory = Path(uw.mpi.comm.bcast(str(tmp_path), root=0))
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.2, qdegree=3)

    def exact(P):
        return np.stack([P[..., 0] + 2.0 * P[..., 1], np.sin(3.0 * P[..., 0]) * P[..., 1],
                         P[..., 0] * P[..., 1]], axis=-1)

    declarations = {"strain": (uw.VarType.SYM_TENSOR, "a strain")}
    state = IntegrationPointState(mesh, declarations, prefix="t4")
    state["strain"].cell_data[...] = exact(integration_points(mesh))
    mesh.write_timestep("state", 0, outputPath=str(directory), meshVars=state.variables,
                        petsc_reload=True, create_xdmf=False)

    reloaded = uw.discretisation.Mesh(str(directory / "state.mesh.00000.h5"), qdegree=3)
    restored = IntegrationPointState(reloaded, declarations, prefix="t4")
    restored.read_checkpoint("state", 0, outputPath=str(directory))
    var = restored["strain"]
    error = np.abs(var.cell_data - exact(integration_points(reloaded))).max(initial=0.0)
    assert _global_max(error) < ROUNDOFF

    # another quadrature degree has other points: its values would land on the
    # wrong ones (0.19 off, measured 2026-12-11), so it is refused
    coarser = uw.discretisation.Mesh(str(directory / "state.mesh.00000.h5"), qdegree=2)
    other = IntegrationPointState(coarser, declarations, prefix="t4")
    with pytest.raises(ValueError, match="quadrature degree"):
        other.read_checkpoint("state", 0, outputPath=str(directory))
    # a file that is not there is refused on every rank, not on rank 0 alone
    with pytest.raises(FileNotFoundError, match="cannot read"):
        restored.read_checkpoint("state", 1, outputPath=str(directory))


@pytest.mark.tier_b
def test_a_constant_and_a_coordinate_fill_every_point():
    """An expression of no field is evaluated at every point, broadcast."""
    mesh = uw.meshing.StructuredQuadBox(elementRes=(3, 2), qdegree=2)
    x, y = mesh.CoordinateSystem.N[0], mesh.CoordinateSystem.N[1]
    value = evaluate_at_integration_points(sympy.Matrix([[2.5, x * y]]), mesh)
    P = integration_points(mesh)
    assert value.shape == P.shape[:2] + (1, 2)
    assert np.all(value[..., 0, 0] == 2.5)
    assert np.abs(value[..., 0, 1] - P[..., 0] * P[..., 1]).max(initial=0.0) < ROUNDOFF
