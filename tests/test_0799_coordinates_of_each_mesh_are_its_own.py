"""Each mesh's coordinates are its own, however many meshes a process builds (#1483).

Every mesh used to build its coordinate system as ``CoordSys3D("N")``. The
plain base scalars of two systems with the same name are equal and hash alike,
so sympy's cache, which keys on equality, handed the second mesh expressions
built from the first mesh's scalars. ``uw.function.derivative`` unwraps its
expression, which turns each ``UWCoordinate`` into the plain scalar, met the
cached expression, found none of the second mesh's coordinates among its free
symbols and returned 0, silently. A convergence study that built its source
term this way solved -lap(u) = 0 on every mesh after the first.

Now each mesh has a coordinate system of its own, whose scalars still print as
``N.x``, ``N.y``, ``N.z``. The checks below build two meshes of a kind in one
process and differentiate on both, in both orders, checking the values at
points: a derivative that came back 0, or in the other mesh's coordinates,
fails.

A coordinate is a position, not data a mesh owns: evaluate and the generated
code read another mesh's ``x`` as the same place. So a derivative takes the
coordinate of the same axis of any mesh, or of a Cartesian ``CoordSys3D`` of the
user's own, as the same variable. A mesh's normal (``mesh.Gamma``) is never a
coordinate, and a rotated or shifted system is refused, naming it.
"""

import numpy as np
import pytest
import sympy

import underworld3 as uw
from underworld3.function.expressions import unwrap

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]


def _box(cellSize=0.5):
    return uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=cellSize)


def _annulus(cellSize=0.3):
    return uw.meshing.Annulus(radiusOuter=1.0, radiusInner=0.5, cellSize=cellSize)


def _shell(cellSize=0.5):
    return uw.meshing.SphericalShell(radiusOuter=1.0, radiusInner=0.5, cellSize=cellSize)


KINDS = {"box": _box, "annulus": _annulus, "shell": _shell}

POINTS = {2: np.array([[0.3, 0.6], [0.7, -0.2], [-0.55, 0.4]]),
          3: np.array([[0.3, 0.6, 0.2], [0.7, -0.2, 0.1], [-0.4, 0.4, -0.5]])}


def _values(expr, mesh):
    """expr at POINTS, with only `mesh`'s own coordinates as the arguments.

    A coordinate of another system left in expr is not an argument, so the
    generated function fails on it."""
    P = POINTS[mesh.cdim]
    args = mesh.N.base_scalars()[: mesh.cdim]
    f = sympy.lambdify(args, unwrap(expr), "numpy")
    return np.broadcast_to(np.asarray(f(*P.T), dtype=float), (len(P),))


def _cases(mesh):
    """(expression, variable, exact derivative as a function of the points)."""
    X = mesh.X
    x, y = X[0], X[1]
    if mesh.cdim == 2:
        return [(x**3 + y, x, lambda P: 3 * P[:, 0] ** 2),
                (sympy.sin(x * y), y, lambda P: P[:, 0] * np.cos(P[:, 0] * P[:, 1]))]
    z = X[2]
    return [(x**3 + y * z, z, lambda P: P[:, 1]),
            (sympy.sin(x * y) + z**2, y, lambda P: P[:, 0] * np.cos(P[:, 0] * P[:, 1]))]


def _check_derivatives(mesh):
    P = POINTS[mesh.cdim]
    for expr, var, exact in _cases(mesh):
        want = exact(P)
        # the route the issue reported: unwrap inside derivative
        got = _values(uw.function.derivative(expr, var), mesh)
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12,
                                   err_msg=f"derivative({expr}, {var})")
        # sympy.diff on the unwrapped expression, by the UWCoordinate and by the plain scalar
        plain = mesh.N.base_scalars()[list(mesh.X).index(var)]
        for v in (var, plain):
            got = _values(sympy.diff(unwrap(expr), v), mesh)
            np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12,
                                       err_msg=f"sympy.diff(unwrap({expr}), {v})")


@pytest.mark.parametrize("kind", list(KINDS))
def test_derivatives_on_two_meshes_of_a_kind(kind):
    """Differentiate on the first mesh, build the second, differentiate on the
    second and then on the first again."""
    first = KINDS[kind]()
    _check_derivatives(first)
    second = KINDS[kind]()
    _check_derivatives(second)
    _check_derivatives(first)


def test_a_box_after_an_annulus():
    """Different kinds share the system name too."""
    _check_derivatives(_annulus())
    _check_derivatives(_box())


def test_a_coordinate_system_of_the_users_own_named_N():
    """One mesh is enough if something else built the expression first in a
    system called N."""
    from sympy.vector import CoordSys3D

    N = CoordSys3D("N")
    _ = sympy.diff(N.x**3 + N.y, N.x)
    mesh = _box()
    _check_derivatives(mesh)


def test_the_coordinates_of_two_meshes_are_distinct_but_print_alike():
    m1, m2 = _box(), _box()
    for a, b in zip(m1.N.base_scalars(), m2.N.base_scalars()):
        assert a != b and hash(a) != hash(b)
    for a, b in zip(m1.X, m2.X):
        assert a != b
    for a, b in zip(m1.Gamma, m2.Gamma):
        assert a != b
    # what users and the code generator see is unchanged
    for m in (m1, m2):
        assert [str(c) for c in m.N.base_scalars()] == ["N.x", "N.y", "N.z"]
        assert [str(c) for c in m.X] == ["N.x", "N.y"]
        assert str(m.X[0] ** 2 + m.X[1]) == "N.x**2 + N.y"
        assert sympy.latex(m.N.x) == r"\mathrm{\xi_0}"
        assert [str(c) for c in m.Gamma] == [r"\Gamma.x", r"\Gamma.y"]
    # a scalar sympy rebuilds from its arguments prints alike too
    for m in (m1, m2):
        rebuilt = m.N.x.func(*m.N.x.args)
        other = m2 if m is m1 else m1
        assert str(rebuilt) == "N.x" and rebuilt == m.N.x and rebuilt != other.N.x
        g = m.Gamma[0]
        assert str(g.func(*g.args)) == r"\Gamma.x"
    # each mesh's own coordinate and its plain scalar are still the same variable
    assert m2.X[0] == m2.N.x and hash(m2.X[0]) == hash(m2.N.x)


def test_another_meshs_coordinates_are_differentiated_by_axis():
    """Replaces the isolation of the first version of this change: a source in
    mesh 1's X solves and evaluates on mesh 2, so its derivative by mesh 2's X
    must be the derivative of that same function."""
    m1, m2 = _box(), _box()
    X, Y = POINTS[2].T
    x1, y1 = m1.X
    x2, y2 = m2.X
    cases = [
        (x1**2, x2, 2 * X),
        (x1**2 * y1, m2.N.y, X**2),
        (x1 * x2 + y1, x2, 2 * X),                      # two meshes' coordinates mixed
        (uw.expression("s_1483", x1**3), x2, 3 * X**2),  # through a name
    ]
    for expr, var, want in cases:
        got = _values(uw.function.derivative(expr, var), m2)  # in mesh 2's coordinates only
        np.testing.assert_allclose(got, want, rtol=1e-12, err_msg=f"d({expr})/d({var})")
    # the operators the same way
    grad = m2.vector.gradient(x1**2 * y2)
    np.testing.assert_allclose(_values(grad[0], m2), 2 * X * Y, rtol=1e-12)
    np.testing.assert_allclose(_values(grad[1], m2), X**2, rtol=1e-12)
    # plain sympy.diff is sympy's own: another system's coordinates are constants
    assert sympy.diff(m1.N.x**2, m2.N.x) == 0


def test_a_cartesian_system_of_the_users_own_is_read_by_axis():
    from sympy.vector import CoordSys3D

    mesh = _box()
    X, Y = POINTS[2].T
    for N in (CoordSys3D("N"), CoordSys3D("MyGamma"), CoordSys3D("U").orient_new_axis(
            "Z", 0, CoordSys3D("U").k)):
        got = _values(uw.function.derivative(N.x**3 + N.y, mesh.X[0]), mesh)
        np.testing.assert_allclose(got, 3 * X**2, rtol=1e-12, err_msg=str(N))
        got = _values(mesh.vector.gradient(N.x * N.y)[1], mesh)
        np.testing.assert_allclose(got, X, rtol=1e-12, err_msg=str(N))
    # and its unit vectors
    N = CoordSys3D("N")
    div = mesh.vector.divergence(mesh.X[0] ** 2 * N.i + mesh.X[1] * N.j)
    np.testing.assert_allclose(_values(div, mesh), 2 * X + 1, rtol=1e-12)


def test_a_rotated_shifted_or_curvilinear_system_is_refused():
    from sympy.vector import CoordSys3D

    mesh = _box()
    N = CoordSys3D("N")
    for system in (N.orient_new_axis("Rot", sympy.Symbol("a"), N.k),
                   N.locate_new("Shift", 2 * N.i),
                   CoordSys3D("Sph", transformation="spherical")):
        first = system.base_scalars()[0]
        with pytest.raises(ValueError, match=str(system)):
            uw.function.derivative(first**2, mesh.X[0])
        with pytest.raises(ValueError, match=str(system)):
            mesh.vector.gradient(first**2)


def test_a_normal_is_never_a_coordinate():
    """mesh.Gamma's scalars are base scalars too, of each mesh's normal system."""
    m1, m2 = _box(), _box()
    x2 = m2.X[0]
    for G in (m2.Gamma, m1.Gamma):
        assert uw.function.derivative(G[0] * x2**2, x2) == 2 * G[0] * m2.N.x
        assert uw.function.derivative(G[0], x2) == 0
        assert m2.vector.gradient(G[0] * x2) == sympy.Matrix([[G[0], 0]])
    with pytest.raises(ValueError, match="normal"):
        m2.vector.divergence(m1._Gamma.i)


def test_moving_an_expression_to_another_mesh_by_subs():
    """The documented route for using one mesh's expression on another."""
    m1, m2 = _box(), _box()
    expr1 = m1.X[0] ** 3 + m1.X[1]
    expr2 = expr1.subs({m1.X[0]: m2.X[0], m1.X[1]: m2.X[1]})
    got = _values(uw.function.derivative(expr2, m2.X[0]), m2)
    np.testing.assert_allclose(got, 3 * POINTS[2][:, 0] ** 2, rtol=1e-12)


def _poisson_error(cellSize):
    """-lap(u) = f with u = sin(pi x) sin(pi y), f built by uw.function.derivative."""
    mesh = _box(cellSize)
    x, y = mesh.X
    u_exact = sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y)
    f = -(uw.function.derivative(uw.function.derivative(u_exact, x), x)
          + uw.function.derivative(uw.function.derivative(u_exact, y), y))
    u = uw.discretisation.MeshVariable("u", mesh, 1, degree=2)
    poisson = uw.systems.Poisson(mesh, u_Field=u)
    poisson.constitutive_model = uw.constitutive_models.DiffusionModel
    poisson.constitutive_model.Parameters.diffusivity = 1
    poisson.f = f
    for wall in ("Top", "Bottom", "Left", "Right"):
        poisson.add_dirichlet_bc(0.0, wall)
    poisson.solve()
    coords = u.coords
    exact = np.sin(np.pi * coords[:, 0]) * np.sin(np.pi * coords[:, 1])
    return np.linalg.norm(u.data[:, 0] - exact) / np.linalg.norm(exact)


def test_a_source_in_another_meshs_coordinates_with_this_meshs_operators():
    """u written in mesh 1's X; f = -div(grad(u)) by mesh 2's operators, solved on
    mesh 2. The first version of this change gave f = 0 here (error 0.99)."""
    m1 = _box(0.25)
    mesh = _box(0.125)
    x, y = m1.X
    u_exact = sympy.sin(sympy.pi * x) * sympy.sin(sympy.pi * y)
    u = uw.discretisation.MeshVariable("u_m1", mesh, 1, degree=2)
    poisson = uw.systems.Poisson(mesh, u_Field=u)
    poisson.constitutive_model = uw.constitutive_models.DiffusionModel
    poisson.constitutive_model.Parameters.diffusivity = 1
    poisson.f = -mesh.vector.divergence(mesh.vector.gradient(u_exact))
    for wall in ("Top", "Bottom", "Left", "Right"):
        poisson.add_dirichlet_bc(0.0, wall)
    poisson.solve()
    c = u.coords
    exact = np.sin(np.pi * c[:, 0]) * np.sin(np.pi * c[:, 1])
    err = np.linalg.norm(u.data[:, 0] - exact) / np.linalg.norm(exact)
    assert err < 2e-3, err


def test_a_convergence_loop_converges():
    """The loop from the issue: the second, finer mesh solved -lap(u) = 0."""
    coarse = _poisson_error(0.25)
    fine = _poisson_error(0.125)
    assert coarse < 1e-2
    assert fine < coarse / 4, (coarse, fine)
