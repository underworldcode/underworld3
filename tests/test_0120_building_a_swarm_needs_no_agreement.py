"""Building a swarm makes no exchange between ranks.

The "already populated" refusal in ``SwarmVariable`` is agreed over the ranks
(``uw.mpi.collective_raise``), which makes creating a variable collective.
``Swarm.__init__`` creates its own coordinate variables the same way, but on a
swarm no rank can have populated yet, so it skips the agreement: building a
swarm makes no exchange between ranks. (That does not make a swarm built on
some ranks only safe to keep: it is registered with the model, and numbered,
on those ranks only.)

Run: pixi run python -m pytest tests/test_0120_building_a_swarm_needs_no_agreement.py -v
"""
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]


def test_building_a_swarm_makes_no_verdict_exchange(monkeypatch):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.5)

    def _exchange(*args, **kwargs):
        raise AssertionError("Swarm() made a verdict exchange")

    monkeypatch.setattr(uw.mpi, "first_verdict", _exchange)
    swarm = uw.swarm.Swarm(mesh)
    assert swarm.local_size == 0


def test_a_user_variable_is_still_agreed(monkeypatch):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.5)
    swarm = uw.swarm.Swarm(mesh)
    sites = []
    real = uw.mpi.first_verdict

    def _counted(*args, **kwargs):
        sites.append(kwargs.get("site"))
        return real(*args, **kwargs)

    monkeypatch.setattr(uw.mpi, "first_verdict", _counted)
    uw.swarm.SwarmVariable("s", swarm, 1)
    assert sites == ["mpi.collective_raise"]
