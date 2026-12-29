"""A coordinate reaches lambdify as its argument, whichever coordinate system it came from.

Before an expression is lambdified, every coordinate in it is replaced by one
dummy per axis, which becomes the function's argument. A coordinate left over
is printed as ``_uw_x`` / ``_uw_y`` / ``_uw_z`` (``UWCoordinate._numpycode``),
names the generated function does not define: ``NameError``.

The replacement matched coordinates by equality, through a set of the
expression's free symbols and a dict, and equality between coordinates is not
transitive. Two coordinate systems named ``N`` give plain base scalars that are
equal to each other, a mesh's ``UWCoordinate`` is equal only to its own
system's base scalar, and all three hash alike. Which object stands for the
axis in the set then depends on the order in which sympy meets them, which
depends on the hash seed. With the other system's scalar standing for it, the
``UWCoordinate`` is matched by nothing and survives.

Any other system named ``N`` will do: a second mesh, or the one
``_lambdify_and_evaluate`` makes when it is given no mesh, and sympy's cache
hands back subexpressions built from them. Measured: a swarm advected on two
annuli in turn failed at hash seed 3 in serial, and at seeds 2 and 3 at np 2,
where the rank that raised left the other in a collective, which hung.
"""

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import sympy

import underworld3 as uw
from underworld3.function import _function

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]


def _boxes():
    return [uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0), cellSize=0.5)
            for _ in range(2)]


def _variants(m1, m2):
    """Expressions holding mesh 2's UWCoordinate y beside a plain y of both systems.

    atan2 keeps its arguments apart (a product or a sum would merge equal
    factors). Several arrangements, so that the sets meet the three objects in
    different orders under any hash seed."""
    y1 = m1.N.base_scalars()[1]
    y2 = m2.N.base_scalars()[1]
    Y2 = m2.X[1]
    x2 = m2.X[0]
    return [
        sympy.Matrix([[y1, sympy.atan2(y2, Y2)]]),
        sympy.Matrix([[sympy.atan2(y2, Y2), y1]]),
        sympy.Matrix([[y1, sympy.atan2(Y2, y2)]]),
        sympy.Matrix([[sympy.atan2(Y2, y2), y1]]),
        sympy.Matrix([[sympy.atan2(y2, Y2) + y1 * x2]]),
        sympy.Matrix([[sympy.atan2(y1, sympy.atan2(y2, Y2))]]),
    ]


def _reference(e, P):
    """The value with every coordinate replaced by hand, by axis, as (points, rows, cols)."""
    x, y = sympy.symbols("x y")
    flat = e.replace(lambda n: isinstance(n, sympy.vector.scalar.BaseScalar),
                     lambda n: (x, y)[n._id[0]])
    out = np.asarray(sympy.lambdify((x, y), flat, "numpy")(P[:, 0], P[:, 1]), dtype=float)
    return np.moveaxis(out, -1, 0)


def test_the_coordinates_of_two_meshes_are_no_longer_equal():
    """The premise of the failure, as it stood: two meshes' plain scalars were
    equal and hashed alike. Since #1483 each mesh has a coordinate system of its
    own, so they are not; the replacement by type and axis checked below holds
    either way, and still matters for a coordinate system of the user's own."""
    m1, m2 = _boxes()
    y1, y2, Y2 = m1.N.base_scalars()[1], m2.N.base_scalars()[1], m2.X[1]
    assert not (y1 == y2) and y2 == Y2 and not (y1 == Y2)
    assert hash(y1) != hash(y2) and hash(y2) == hash(Y2)


def test_every_coordinate_becomes_the_argument_whatever_its_system():
    m1, m2 = _boxes()
    P = np.array([[0.25, 0.5], [0.75, 0.25], [0.5, 0.9]])
    for e in _variants(m1, m2):
        got = np.asarray(_function._lambdify_and_evaluate(e, P, {}, mesh=m2), dtype=float)
        want = _reference(e, P)
        assert got.shape == want.shape and np.array_equal(got, want), (e, got, want)


_SCRIPT = textwrap.dedent("""
    import numpy as np, sympy, underworld3 as uw
    from underworld3.function import _function
    m1, m2 = [uw.meshing.UnstructuredSimplexBox(minCoords=(0., 0.), maxCoords=(1., 1.), cellSize=0.5)
              for _ in range(2)]
    y1, y2, Y2 = m1.N.base_scalars()[1], m2.N.base_scalars()[1], m2.X[1]
    P = np.array([[0.25, 0.5], [0.75, 0.25]])
    e = sympy.Matrix([[y1, sympy.atan2(y2, Y2)]])
    v = np.asarray(_function._lambdify_and_evaluate(e, P, {}, mesh=m2)).ravel()
    print("VALUES", " ".join(repr(float(a)) for a in v))
""")


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_the_answer_does_not_depend_on_the_hash_seed(seed, tmp_path):
    """The same expression in a fresh process at fixed hash seeds. Before the fix
    one seed or another of these raised NameError in every run (which ones
    varied: the order sympy meets the objects in does not follow the seed
    alone)."""
    script = tmp_path / "probe.py"
    script.write_text(_SCRIPT)
    env = dict(os.environ, PYTHONHASHSEED=str(seed))
    out = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True,
                         timeout=600, cwd=tmp_path)
    assert "NameError" not in out.stderr, out.stderr[-2000:]
    assert out.returncode == 0, out.stderr[-2000:]
    line = [l for l in out.stdout.splitlines() if l.startswith("VALUES")]
    assert line, out.stdout[-2000:]
    values = [float(a) for a in line[0].split()[1:]]
    want = [0.5, np.arctan2(0.5, 0.5), 0.25, np.arctan2(0.25, 0.25)]
    assert values == want, values
