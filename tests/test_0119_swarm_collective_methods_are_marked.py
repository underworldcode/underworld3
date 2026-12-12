"""The public swarm methods that end in a collective say so, and are marked.

A driver called ``Swarm.add_particles_with_coordinates`` on some ranks only
(``if len(points):``) and hung: the add ends in a particle migration, and its
docstring said only that the same array may be passed to every rank. The public
swarm methods found to end in a collective now say "Collective" in their
docstrings, and those that are collective whatever their arguments carry
``uw.collective_operation``, which refuses a call inside ``uw.selective_ranks``
that leaves a rank out. A plain ``if`` cannot be caught, so the docstrings
carry the rule.

``add_particles_with_global_coordinates`` and ``Swarm.read_timestep`` are
collective only with their default ``migrate=True``, so they say so and are not
marked. The context managers that
migrate on exit, the ``mesh`` setter and ``MaterialSwarm.populate`` say so.

Run: pixi run python -m pytest tests/test_0119_swarm_collective_methods_are_marked.py -v
"""
import inspect
import re

import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]

Swarm = uw.swarm.Swarm

MARKED = [(Swarm, name) for name in
          ["populate", "repopulate", "migrate", "add_particles_with_coordinates",
           "advection", "estimate_dt", "save", "write_timestep",
           "petsc_save_checkpoint", "add_variable", "apply_snapshot_payload"]]
MARKED.append((uw.swarm.NodalPointSwarm, "advection"))

DOCUMENTED = [Swarm.add_particles_with_global_coordinates, Swarm.read_timestep,
              Swarm.migration_control,
              Swarm.dont_clip_to_mesh, Swarm.mesh.fset, uw.swarm.MaterialSwarm.populate]


def _says_collective(doc):
    # the word itself ("MPI-collective" counts; "collectively" does not)
    return re.search(r"\bcollective\b", doc or "", re.IGNORECASE) is not None


@pytest.mark.parametrize("owner,name", MARKED, ids=[f"{o.__name__}.{n}" for o, n in MARKED])
def test_a_collective_swarm_method_is_marked_and_says_so(owner, name):
    method = getattr(owner, name)
    assert getattr(method, "_is_collective", False), f"{owner.__name__}.{name} is not marked"
    assert _says_collective(method.__doc__), f"{owner.__name__}.{name} does not say collective"


@pytest.mark.parametrize("function", DOCUMENTED, ids=lambda f: f.__qualname__)
def test_a_collective_entry_says_so(function):
    assert _says_collective(function.__doc__), function.__qualname__


def test_a_marked_method_keeps_its_signature():
    # the mark wraps the method; help() and inspect must still show its own
    # arguments, not (*args, **kwargs)
    params = inspect.signature(Swarm.add_particles_with_coordinates).parameters
    assert list(params) == ["self", "coordinatesArray"], list(params)
    assert Swarm.migrate.__qualname__ == "Swarm.migrate"


@pytest.mark.parametrize("name", ["add_particles_with_global_coordinates", "read_timestep"])
def test_a_method_rank_local_with_migrate_false_is_not_marked(name):
    # with migrate=False each rank inserts on its own, so a call on some
    # ranks only (inside selective_ranks) is legitimate and must not be refused
    assert not getattr(getattr(Swarm, name), "_is_collective", False)
