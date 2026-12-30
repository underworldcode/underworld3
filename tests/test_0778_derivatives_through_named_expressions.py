"""The mesh's vector operators differentiate through named expressions (#1484).

A ``uw.expression`` is a sympy ``Symbol``, so sympy's differentiation sees a
named expression as a constant: ``mesh.vector.gradient``, ``divergence`` and
``curl`` returned 0 for its dependence on the coordinates, silently. That covers a user's ``uw.expression("f", x**2*y)``
and the mesh's own ``r``, ``theta`` and ``phi``, which are named expressions
too: ``-mesh.vector.divergence(mesh.vector.gradient(r**4))`` was 0 on an
annulus, and a Poisson solve with it as the source was 39% off. Only
``uw.function.derivative`` unwrapped first.

The operators now apply the chain rule through each named expression, one name
at a time, so the names stay in the result as names (``gradient(f**2)`` is
``2 f grad f``). The checks run on the second mesh of a pair, so they also
need #1483, and compare values at points with closed forms: a derivative that
lost a named expression's dependence, or came back in another mesh's
coordinates, fails.

``sympy.diff(f, x)`` and ``f.diff(x)`` stay 0 for a named ``f``, as for any
symbol: sympy calls ``.diff`` inside its own product rule, so following the
value there would count terms twice, and the code generator relies on a named
expression being a symbol. ``uw.function.derivative`` unwraps and is right.
"""

import numpy as np
import pytest
import sympy

import underworld3 as uw
from underworld3.function.expressions import UWexpression, unwrap

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]


def _pair(build):
    build()
    return build()


def _box():
    return uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.5)


def _annulus(cellSize=0.3):
    return uw.meshing.Annulus(radiusOuter=1.0, radiusInner=0.5, cellSize=cellSize)


def _shell():
    return uw.meshing.SphericalShell(radiusOuter=1.0, radiusInner=0.5, cellSize=0.5)


P2 = np.array([[0.3, 0.6], [0.7, -0.2], [-0.55, 0.4], [-0.3, -0.65]])
P3 = np.array([[0.3, 0.6, 0.2], [0.7, -0.2, 0.1], [-0.4, 0.4, -0.5], [-0.2, -0.5, 0.6]])


def _values(expr, mesh, P):
    """expr at the points P, every name unwrapped, with only `mesh`'s own
    coordinates as arguments."""
    args = mesh.N.base_scalars()[: mesh.cdim]
    full = unwrap(sympy.sympify(expr), keep_constants=False, return_self=False)
    f = sympy.lambdify(args, full, "numpy")
    return np.broadcast_to(np.asarray(f(*P.T), dtype=float), (len(P),))


def _assert_values(got, want, mesh, P, what):
    got = sympy.Matrix(got) if isinstance(got, sympy.MatrixBase) else sympy.Matrix([got])
    want = [want] if not isinstance(want, (list, tuple)) else want
    assert len(got) == len(want), (what, got.shape, len(want))
    for k, (g, w) in enumerate(zip(got, want)):
        np.testing.assert_allclose(_values(g, mesh, P), w, rtol=1e-11, atol=1e-11,
                                   err_msg=f"{what}, component {k}")


# --- a user's named expressions on a box --------------------------------------


@pytest.fixture(scope="module")
def box_fg():
    mesh = _pair(_box)
    x, y = mesh.X
    f = uw.expression("f_1484", x**2 * y)
    g = uw.expression("g_1484", x * y**3)
    return mesh, f, g


def test_gradient_of_a_named_expression(box_fg):
    mesh, f, g = box_fg
    X, Y = P2.T
    _assert_values(mesh.vector.gradient(f), [2 * X * Y, X**2], mesh, P2, "gradient(f)")
    _assert_values(mesh.vector.gradient(f**2), [4 * X**3 * Y**2, 2 * X**4 * Y], mesh, P2,
                   "gradient(f**2)")


def test_divergence_curl_jacobian_strain_of_named_components(box_fg):
    mesh, f, g = box_fg
    X, Y = P2.T
    V = sympy.Matrix([[f, g]])
    _assert_values(mesh.vector.divergence(V), 2 * X * Y + 3 * X * Y**2, mesh, P2, "divergence")
    _assert_values(mesh.vector.curl(V), Y**3 - X**2, mesh, P2, "curl")
    _assert_values(mesh.vector.jacobian(V), [2 * X * Y, X**2, Y**3, 3 * X * Y**2], mesh, P2,
                   "jacobian")
    off = (X**2 + Y**3) / 2
    _assert_values(mesh.vector.strain_tensor(V), [2 * X * Y, off, off, 3 * X * Y**2], mesh, P2,
                   "strain_tensor")


def test_derivative_through_names_by_each_coordinate(box_fg):
    """The helper the operators use, by a UWCoordinate and by the plain scalar,
    beside the route that always worked."""
    from underworld3.function.expressions import derivative_through_names

    mesh, f, g = box_fg
    x, y = mesh.X
    X, Y = P2.T
    _assert_values(derivative_through_names(f * x, x), 3 * X**2 * Y, mesh, P2, "d(f x)/dx")
    _assert_values(derivative_through_names(f, mesh.N.y), X**2, mesh, P2, "df/dN.y")
    _assert_values(uw.function.derivative(f, x), 2 * X * Y, mesh, P2, "derivative(f, x)")


def test_names_stay_names(box_fg):
    """The chain rule keeps f in the result rather than its value."""
    mesh, f, g = box_fg
    grad = mesh.vector.gradient(f**2)
    assert all(f in c.atoms(UWexpression) for c in grad), grad


def test_names_with_no_coordinates_are_constants(box_fg):
    mesh, f, g = box_fg
    x, y = mesh.X
    k = uw.expression("k_1484", 3.0)
    X, Y = P2.T
    _assert_values(mesh.vector.gradient(k * f), [6 * X * Y, 3 * X**2], mesh, P2, "gradient(k f)")
    _assert_values(mesh.vector.gradient(k * x), [3 + 0 * X, 0 * X], mesh, P2, "gradient(k x)")


def test_a_name_holding_a_name(box_fg):
    mesh, f, g = box_fg
    h = uw.expression("h_1484", f + 1)
    X, Y = P2.T
    _assert_values(mesh.vector.gradient(h**2), [2 * (X**2 * Y + 1) * 2 * X * Y,
                                               2 * (X**2 * Y + 1) * X**2], mesh, P2,
                   "gradient(h**2), h = f + 1")


# --- r and theta on an annulus ------------------------------------------------


@pytest.fixture(scope="module")
def annulus():
    return _pair(_annulus)


def test_r_and_theta_on_an_annulus(annulus):
    mesh = annulus
    r, t = mesh.CoordinateSystem.R
    x, y = mesh.X
    X, Y = P2.T
    R2 = X**2 + Y**2
    R = np.sqrt(R2)
    _assert_values(mesh.vector.gradient(r**4), [4 * R2 * X, 4 * R2 * Y], mesh, P2, "gradient(r**4)")
    _assert_values(mesh.vector.gradient(t), [-Y / R2, X / R2], mesh, P2, "gradient(theta)")
    _assert_values(mesh.vector.divergence(r**2 * mesh.CoordinateSystem.unit_e_0), 3 * R,
                   mesh, P2, "divergence(r**2 e_r)")
    _assert_values(mesh.vector.divergence(mesh.vector.gradient(r**4)), 16 * R2, mesh, P2,
                   "lap(r**4)")
    _assert_values(mesh.vector.curl(sympy.Matrix([[-y * r, x * r]])), 2 * R + R2 / R, mesh, P2,
                   "curl(r (-y, x))")
    _assert_values(mesh.vector.gradient(sympy.exp(-r**2))[0],
                   -2 * X * np.exp(-R2), mesh, P2, "d/dx exp(-r**2)")


def test_a_poisson_source_from_the_operators(annulus):
    """u = r**4, f = -div(grad(u)), through the code generator: the names in
    the operators' result reach the compiled residual."""
    mesh = _annulus(0.1)
    r = mesh.CoordinateSystem.R[0]
    u = uw.discretisation.MeshVariable("u_1484", mesh, 1, degree=2)
    poisson = uw.systems.Poisson(mesh, u_Field=u)
    poisson.constitutive_model = uw.constitutive_models.DiffusionModel
    poisson.constitutive_model.Parameters.diffusivity = 1
    poisson.f = -mesh.vector.divergence(mesh.vector.gradient(r**4))
    poisson.add_dirichlet_bc(1.0, "Upper")
    poisson.add_dirichlet_bc(0.5**4, "Lower")
    poisson.solve()
    c = u.coords
    exact = (c[:, 0] ** 2 + c[:, 1] ** 2) ** 2
    err = np.linalg.norm(u.data[:, 0] - exact) / np.linalg.norm(exact)
    assert err < 1e-2, err


# --- r, theta and phi on a spherical shell -------------------------------------


@pytest.fixture(scope="module")
def shell():
    return _pair(_shell)


def test_r_theta_phi_on_a_spherical_shell(shell):
    mesh = shell
    r, th, ph = mesh.CoordinateSystem.R
    x, y, z = mesh.X
    X, Y, Z = P3.T
    R2 = X**2 + Y**2 + Z**2
    R = np.sqrt(R2)
    rho2 = X**2 + Y**2
    rho = np.sqrt(rho2)
    _assert_values(mesh.vector.gradient(r), [X / R, Y / R, Z / R], mesh, P3, "gradient(r)")
    # theta = acos(z / r) holds r by name: two levels of names
    _assert_values(mesh.vector.gradient(th), [X * Z / (R2 * rho), Y * Z / (R2 * rho), -rho / R2],
                   mesh, P3, "gradient(theta)")
    _assert_values(mesh.vector.gradient(ph), [-Y / rho2, X / rho2, 0 * X], mesh, P3,
                   "gradient(phi)")
    _assert_values(mesh.vector.divergence(r * mesh.CoordinateSystem.unit_e_0), 3 + 0 * X,
                   mesh, P3, "divergence(r e_r)")
    _assert_values(mesh.vector.curl(sympy.Matrix([[-y * r, x * r, 0]])),
                   [-X * Z / R, -Y * Z / R, 2 * R + rho2 / R], mesh, P3, "curl(r (-y, x, 0))")
    _assert_values(mesh.vector.jacobian(sympy.Matrix([[r, th, ph]]))[1, 2], -rho / R2, mesh, P3,
                   "dtheta/dz by jacobian")


def test_the_gradient_of_a_non_scalar_is_refused(box_fg):
    """As before the operators were rewritten: a vector field's gradient is its
    jacobian, not a flattened row."""
    mesh, f, g = box_fg
    v = uw.discretisation.MeshVariable("v_1484", mesh, 2, degree=1)
    for field in (v.sym, sympy.Matrix([[f, g]]), uw.expression("m_1484", sympy.Matrix([[f, g]]))):
        with pytest.raises(TypeError, match="scalar"):
            mesh.vector.gradient(field)
    # a 1x1 matrix is a scalar
    X, Y = P2.T
    _assert_values(mesh.vector.gradient(sympy.Matrix([[f]])), [2 * X * Y, X**2], mesh, P2,
                   "gradient of a 1x1")
