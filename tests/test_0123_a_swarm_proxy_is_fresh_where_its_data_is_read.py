"""A swarm variable's proxy is refreshed where its data is read, not by ``.sym``.

A write to a swarm variable marks its proxy mesh variable stale on the ranks
that wrote. The refresh writes the proxy, which is collective, so it has to run
on every rank together. ``.sym`` used to refresh on the rank's own flag, which
hung after a write some ranks did not make (UNFILED 171). ``.sym`` now returns
the symbol only, and every reader of the proxy's numbers refreshes first,
agreed over the ranks: solves and the default evaluate at ``Mesh.update_lvec``,
the other evaluate modes at the evaluate entry, the writers at theirs.

Every case writes a linear field, which the proxy reproduces exactly, to a
proxy made fresh beforehand, and then reads it without touching ``.sym`` first.
Before the change, the readers that built ``.sym`` passed and the others read
the old numbers: write_timestep, evaluate_gradient on the proxy and the direct
read through ``_refresh_proxy_collective``. The parallel half, with writes on
one rank only, is ``tests/parallel/test_0123_*``.
"""
import numpy as np
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]

POINTS = np.array([[0.3, 0.4], [0.6, 0.5], [0.45, 0.7]])
GRADIENT = np.array([1.0, 2.0])


def _linear(coords):
    return 0.5 + np.asarray(coords)[:, :2] @ GRADIENT


def _fresh_swarm(proxy_location="nodes"):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.1)
    swarm = uw.swarm.Swarm(mesh)
    s = uw.swarm.SwarmVariable("s", swarm, 1, proxy_degree=1,
                               proxy_location=proxy_location)
    swarm.populate(fill_param=3)
    s.array[...] = 0.0
    mesh.update_lvec()                 # the agreed refresh: the proxy is fresh, all zero
    assert not s._proxy_stale
    return mesh, swarm, s


def _write_linear(swarm, s):
    s.array[:, 0, 0] = _linear(swarm._particle_coordinates.data)


def _value(result):
    return np.asarray(getattr(result, "magnitude", result), dtype=float).reshape(-1)


def test_sym_returns_the_symbol_and_leaves_the_proxy_stale():
    _mesh, swarm, s = _fresh_swarm()
    _write_linear(swarm, s)
    assert s._proxy_stale
    s.sym
    assert s._proxy_stale


@pytest.mark.parametrize("mode", ["default", "rbf", "evalf", "global", "global rbf"])
def test_evaluate_reads_the_written_values(mode):
    _mesh, swarm, s = _fresh_swarm()
    _write_linear(swarm, s)
    if mode == "global":
        got = uw.function.global_evaluate(s.sym[0], POINTS)
    elif mode == "global rbf":
        got = uw.function.global_evaluate(s.sym[0], POINTS, rbf=True)
    elif mode == "rbf":
        got = uw.function.evaluate(s.sym[0], POINTS, rbf=True)
    elif mode == "evalf":
        got = uw.function.evaluate(s.sym[0], POINTS, evalf=True)
    else:
        got = uw.function.evaluate(s.sym[0], POINTS)
    # the rbf and evalf modes interpolate the proxy's nodes by distance
    # weights, which are not exact for a linear field (1.5 % here); a stale
    # proxy reads 0, so the band still tells fresh from stale
    atol = 0.05 if mode in ("rbf", "evalf", "global rbf") else 1e-6
    assert np.allclose(_value(got), _linear(POINTS), atol=atol)
    assert not s._proxy_stale


@pytest.mark.parametrize("proxy_location, rbf", [("nodes", True),
                                                 ("integration_points", False)])
def test_a_derivative_reads_the_written_values(proxy_location, rbf):
    # nodes with rbf: the Clement recovery reads the proxy's numbers before any
    # refresh point inside evaluate; integration points: the per-cell fit does.
    # (The fast mode on integration points is wrong with a fresh proxy as well,
    # a separate fault, so that case takes the default mode.)
    mesh, swarm, s = _fresh_swarm(proxy_location)
    _write_linear(swarm, s)
    x = mesh.N.base_scalars()[0]
    got = uw.function.evaluate(s.sym[0].diff(x), POINTS, rbf=rbf)
    assert np.allclose(_value(got), GRADIENT[0], atol=1e-6)


def test_evaluate_gradient_of_the_proxy_reads_the_written_values():
    from underworld3.function.gradient_evaluation import evaluate_gradient
    _mesh, swarm, s = _fresh_swarm()
    _write_linear(swarm, s)
    got = np.asarray(evaluate_gradient(s._meshVar, POINTS))
    assert np.allclose(got, GRADIENT[None, :], atol=1e-6)


def test_the_collective_refresh_brings_the_proxy_up_to_date():
    _mesh, swarm, s = _fresh_swarm()
    _write_linear(swarm, s)
    s._refresh_proxy_collective()
    assert not s._proxy_stale
    assert np.allclose(np.asarray(s._meshVar.data[:, 0]), _linear(s._meshVar.coords),
                       atol=1e-6)


def test_write_timestep_writes_the_written_values(tmp_path):
    mesh, swarm, s = _fresh_swarm()
    _write_linear(swarm, s)
    import h5py
    mesh.write_timestep("p", index=0, outputPath=str(tmp_path), swarmVars=[s])
    # the proxy file carries its node coordinates beside the values
    with h5py.File(tmp_path / "p.proxy.s.00000.h5", "r") as f:
        coords = np.asarray(f["fields/coordinates"])
        values = np.asarray(f["fields/proxy_s"]).reshape(-1)
    assert np.allclose(values, _linear(coords), atol=1e-6)


def test_a_write_before_migration_disabled_is_read_inside_it():
    _mesh, swarm, s = _fresh_swarm()
    _write_linear(swarm, s)
    with swarm.migration_disabled():
        got = uw.function.evaluate(s.sym[0], POINTS)
    assert np.allclose(_value(got), _linear(POINTS), atol=1e-6)


def test_a_write_inside_migration_disabled_is_read_after_its_exit():
    # deferred, not stale: inside the context the proxy holds what was there
    # before it; the exit packs the write and the next read takes it
    _mesh, swarm, s = _fresh_swarm()
    _write_linear(swarm, s)
    with swarm.migration_disabled():
        s.array[:, 0, 0] = 2.0 * _linear(swarm._particle_coordinates.data)
        inside = uw.function.evaluate(s.sym[0], POINTS)
    after = uw.function.evaluate(s.sym[0], POINTS)
    assert np.allclose(_value(inside), _linear(POINTS), atol=1e-6)
    assert np.allclose(_value(after), 2.0 * _linear(POINTS), atol=1e-6)


def test_a_pending_coordinate_write_holds_the_refresh_until_the_exit():
    # the refresh pairs particle positions with packed values; a coordinate
    # write still pending would pair new positions with old values
    _mesh, swarm, s = _fresh_swarm()
    _write_linear(swarm, s)
    with swarm.migration_disabled():
        coords = swarm._particle_coordinates.data
        swarm._particle_coordinates.data[...] = 0.5 + 0.99 * (coords - 0.5)
        uw.function.evaluate(s.sym[0], POINTS)
        assert s._proxy_stale
    got = uw.function.evaluate(s.sym[0], POINTS)
    assert not s._proxy_stale
    # the values travelled with the particles: the field is the old linear
    # field at the old positions, so linear again in the new ones
    expected = 0.5 + ((POINTS - 0.5) / 0.99 + 0.5) @ GRADIENT
    assert np.allclose(_value(got), expected, atol=1e-6)
