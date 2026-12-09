"""A basal traction refused on one rank is refused on every rank (UNFILED 119).

add_basal_traction runs its checks and builds the row of its natural condition
on each rank, then agrees the outcome. A value on one rank alone that the row
could not take (True raised a TypeError there) left the other ranks waiting in
the agreement. At np 1 the one rank is the last, and refuses on its own.

    python scripts/mpi_supervisor.py --silence 120 -- mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_0749_basal_traction_differs_by_rank_parallel.py
"""
import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a,
              pytest.mark.timeout(120, method="thread")]


@pytest.fixture
def stokes():
    uw.reset_default_model()
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    st = uw.systems.Stokes(mesh)
    st.constitutive_model = uw.constitutive_models.ViscousFlowModel
    yield st
    uw.reset_default_model()


def _messages(call):
    """Run ``call`` on every rank and gather what each raised."""
    message = ""
    try:
        call()
    except Exception as error:  # recorded: a refusal on one rank only is the defect
        message = f"{type(error).__name__}: {error}"
    return uw.mpi.comm.allgather(message)


@pytest.mark.parametrize("bad, text", [
    (True, "is a boolean"), (float("inf"), "is not finite"), ("abc", "is a str"),
    (float("nan"), "is not a real number"),
], ids=["boolean", "inf", "string", "nan"])
def test_a_bad_basal_entry_on_the_last_rank_is_refused_on_every_rank(stokes, bad, text):
    value = bad if uw.mpi.rank == uw.mpi.size - 1 else 0.5
    messages = _messages(lambda: stokes.add_basal_traction([0.0, value], "Bottom"))
    assert all(m == messages[0] for m in messages), messages
    assert messages[0].startswith("ValueError: ") and text in messages[0], messages
    if uw.mpi.size > 1:
        assert f"(on rank {uw.mpi.size - 1})" in messages[0], messages
    assert not stokes.natural_bcs
