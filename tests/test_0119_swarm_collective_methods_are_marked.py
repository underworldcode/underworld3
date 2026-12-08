"""The public swarm methods that end in a collective say so, and are marked.

A driver called ``Swarm.add_particles_with_coordinates`` on some ranks only
(``if len(points):``) and hung: the add ends in a particle migration, and its
docstring said only that the same array may be passed to every rank. Every
public method that ends in a collective now carries ``uw.collective_operation``
(which refuses a call inside ``uw.selective_ranks`` that leaves a rank out) and
says "Collective" in its docstring. The two context managers that migrate on
exit say so too.

Run: pixi run python -m pytest tests/test_0119_swarm_collective_methods_are_marked.py -v
"""
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]

COLLECTIVE = ["populate", "repopulate", "migrate",
              "add_particles_with_coordinates", "add_particles_with_global_coordinates",
              "advection", "estimate_dt",
              "save", "write_timestep", "read_timestep", "petsc_save_checkpoint"]


@pytest.mark.parametrize("name", COLLECTIVE)
def test_a_collective_swarm_method_is_marked_and_says_so(name):
    method = getattr(uw.swarm.Swarm, name)
    assert getattr(method, "_is_collective", False), f"Swarm.{name} is not marked collective"
    assert "ollective" in (method.__doc__ or ""), f"Swarm.{name}'s docstring does not say collective"


@pytest.mark.parametrize("name", ["migration_control", "dont_clip_to_mesh"])
def test_a_context_manager_that_migrates_on_exit_says_so(name):
    assert "Collective" in (getattr(uw.swarm.Swarm, name).__doc__ or "")
