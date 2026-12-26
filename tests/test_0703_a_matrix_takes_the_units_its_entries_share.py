r"""A matrix takes the units its entries share (#1413).

The units of a matrix expression were read from its first entry only: ``[0,
-rho*g]`` (a body force) read as unitless, ``[U, v_x]`` (U without units) as
unitless, and ``[v_x, U]`` labelled the unitless U as m/s, so evaluate
re-dimensionalised it (4 came back as 0.004 m/s with a 1 mm/s reference). The
units now come from every entry, exact zeros skipped. Entries that share a
dimension give the matrix that dimension; entries of different dimensions are
refused, naming them. Plain and named, through evaluate and global_evaluate.
"""
import numpy as np
import pytest
import sympy
import underworld3 as uw
from underworld3.function.unit_conversion import MismatchedSumError

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

q = uw.quantity
_POINTS = np.array([[0.5, 0.5], [0.25, 0.75]])
_MM_S = 1e-3


@pytest.fixture
def fields():
    uw.reset_default_model()
    uw.get_default_model().set_reference_quantities(
        length=q(1, "km"), velocity=q(1, "mm/s"), viscosity=q(1, "MPa*s"))
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    v = uw.discretisation.MeshVariable("v_mx", mesh, mesh.dim, degree=2, units="m/s")
    v.array[:, 0, 0] = q(2e-3, "m/s")
    v.array[:, 0, 1] = q(3e-3, "m/s")
    U = uw.discretisation.MeshVariable("U_mx", mesh, 1, degree=1)       # no units
    U.data[:, 0] = 4.0
    rho_g = uw.expression(r"\rho g", q(3e4, "Pa/m"), "a body force density")
    yield v, U, rho_g
    uw.reset_default_model()


def _evaluate(how, expr):
    return getattr(uw.function, how)(expr, _POINTS)


def _both(expr):
    """The plain matrix and the same matrix named."""
    return [expr, uw.expression(r"\mathbf{m}", expr, "a matrix")]


_HOW = ["evaluate", "global_evaluate"]


@pytest.mark.parametrize("how", _HOW)
def test_a_body_force_with_a_zero_first_entry_has_its_units(fields, how):
    v, U, rho_g = fields
    for expr in _both(sympy.Matrix([[0, -rho_g]])):
        assert uw.get_units(expr) == uw.units("Pa/m").units
        got = _evaluate(how, expr)
        assert got.units.dimensionality == uw.units("Pa/m").dimensionality
        assert np.allclose(np.asarray(got.to("Pa/m")).reshape(-1, 2), [0.0, -3e4])


@pytest.mark.parametrize("how", _HOW)
def test_entries_in_one_dimension_take_it(fields, how):
    v, U, rho_g = fields
    for expr in _both(sympy.Matrix([[v.sym[1], 2 * v.sym[0]]])):
        got = _evaluate(how, expr)
        assert got.units.dimensionality == uw.units("m/s").dimensionality
        values = np.asarray(got.to("m/s")).reshape(-1, 2)
        assert np.allclose(values, [3e-3, 4e-3])


@pytest.mark.parametrize("order", ["unitless-first", "unitless-second"])
def test_entries_of_different_dimensions_are_refused(fields, order):
    """[U, v_x] read as unitless and [v_x, U] labelled U as m/s; both are refused."""
    v, U, rho_g = fields
    entries = [U.sym[0], v.sym[0]] if order == "unitless-first" else [v.sym[0], U.sym[0]]
    for expr in _both(sympy.Matrix([entries])):
        with pytest.raises(MismatchedSumError, match="different dimensions"):
            uw.get_units(expr)
        for how in _HOW:
            # evaluate reports it as a ValueError (MismatchedSumError is one)
            with pytest.raises(ValueError, match="different dimensions"):
                _evaluate(how, expr)


def test_a_matrix_of_entries_without_units_reads_as_they_do(fields):
    """Plain numbers and a field without units read as dimensionless, each on
    its own; a matrix of them reads the same, and is not refused."""
    v, U, rho_g = fields
    for expr in (sympy.Matrix([[0, -1.0]]), sympy.Matrix([[U.sym[0], 2 * U.sym[0]]])):
        assert uw.get_units(expr) == uw.get_units(expr[1])


@pytest.mark.parametrize("zero", [0, 0.0, sympy.Float(0.0), sympy.S.Zero],
                         ids=["int", "float", "sympy-float", "sympy-zero"])
def test_a_zero_of_any_kind_is_skipped(fields, zero):
    v, U, rho_g = fields
    assert uw.get_units(sympy.Matrix([[zero, v.sym[1]]])) == uw.units("m/s").units


def test_a_free_marker_is_not_an_entry(fields):
    """A boundary value's free component (sympy.oo) is skipped, as a zero is."""
    v, U, rho_g = fields
    assert uw.get_units(sympy.Matrix([[sympy.oo, v.sym[1]]])) == uw.units("m/s").units
