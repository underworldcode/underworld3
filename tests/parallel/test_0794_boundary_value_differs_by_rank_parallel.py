"""A boundary value refused on one rank is refused on every rank (UNFILED 90).

A boundary value computed from rank-local data can differ by rank: nan on a rank
whose local mean has no nodes, or a plain number on one rank and zero on the
others. A refusal on that rank alone left the other ranks in the solve's
collectives, and the job hung. Every rank now raises the same message, naming
the ranks that had the refused value, before anything is recorded. At np 1 the
one rank is the last, and refuses on its own.

    python scripts/mpi_supervisor.py --silence 120 -- mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_0794_boundary_value_differs_by_rank_parallel.py
"""
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a,
              pytest.mark.timeout(120, method="thread")]


@pytest.fixture
def model():
    uw.reset_default_model()
    yield uw.get_default_model()
    uw.reset_default_model()


def _messages(call):
    """Run ``call`` on every rank and gather what each raised."""
    message = ""
    try:
        call()
    except Exception as error:  # recorded: a refusal on one rank only is the defect
        message = f"{type(error).__name__}: {error}"
    return uw.mpi.comm.allgather(message)


def _refused_everywhere(messages, text):
    last = uw.mpi.size - 1
    assert all(m == messages[0] for m in messages), messages
    assert messages[0].startswith("ValueError: ") and text in messages[0], messages
    if uw.mpi.size > 1:
        assert f"(on rank {last})" in messages[0], messages


def _poisson(units=None):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    T = uw.discretisation.MeshVariable("T_0794p", mesh, 1, degree=1, units=units)
    poisson = uw.systems.Poisson(mesh, u_Field=T)
    poisson.constitutive_model = uw.constitutive_models.DiffusionModel
    return poisson


def test_nan_on_the_last_rank_is_refused_on_every_rank(model):
    poisson = _poisson()
    value = float("nan") if uw.mpi.rank == uw.mpi.size - 1 else 0.5
    messages = _messages(lambda: poisson.add_dirichlet_bc(value, "Left"))
    _refused_everywhere(messages, "the value nan is not a real number")
    assert not poisson.essential_bcs


def test_an_ambiguous_plain_number_on_the_last_rank_is_refused_on_every_rank(model):
    """With reference quantities, 0 needs no units and 0.5 is ambiguous."""
    model.set_reference_quantities(
        length=uw.quantity(10, "km"), viscosity=uw.quantity(1e21, "Pa*s"),
        velocity=uw.quantity(10, "mm/yr"), temperature=uw.quantity(1000, "K"))
    poisson = _poisson(units="K")
    value = 0.5 if uw.mpi.rank == uw.mpi.size - 1 else 0.0
    messages = _messages(lambda: poisson.add_dirichlet_bc(value, "Left"))
    _refused_everywhere(messages, "is ambiguous")
    assert not poisson.essential_bcs


def test_an_error_that_is_not_a_refusal_on_the_last_rank_is_raised_on_every_rank(model):
    """10**400 on the last rank: float() raises OverflowError there. Any error in
    the checks is agreed, in a ValueError that names the original type."""
    model.set_reference_quantities(
        length=uw.quantity(10, "km"), viscosity=uw.quantity(1e21, "Pa*s"),
        velocity=uw.quantity(10, "mm/yr"), temperature=uw.quantity(1000, "K"))
    poisson = _poisson(units="K")
    value = 10 ** 400 if uw.mpi.rank == uw.mpi.size - 1 else 0
    messages = _messages(lambda: poisson.add_dirichlet_bc(value, "Left"))
    _refused_everywhere(messages, "OverflowError")
    assert not poisson.essential_bcs


@pytest.mark.parametrize("method", ["add_rotated_freeslip_bc", "add_nitsche_bc"])
def test_a_wall_datum_nan_on_the_last_rank_is_refused_on_every_rank(model, method):
    """The wall datum of a rotated free-slip wall or a Nitsche condition is
    checked as a boundary value is, and agreed across ranks."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    stokes = uw.systems.Stokes(mesh)
    stokes.constitutive_model = uw.constitutive_models.ViscousFlowModel
    value = float("nan") if uw.mpi.rank == uw.mpi.size - 1 else 0.0
    messages = _messages(lambda: getattr(stokes, method)(value, "Top"))
    _refused_everywhere(messages, "the value nan is not a real number")
    assert not getattr(stokes, "_rotated_freeslip_datum", {})
