"""Check the warning against the walls affected by the refinement guard (#949).

Gmsh 4.15 and 5.0 can reverse which of numElements 3 and 4 produces a crease.
Exercise both triangulations and check the unambiguous hexahedral case too.
"""
import ast
import re
import warnings

import pytest

import underworld3 as uw

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b]


def _messages(num_elements, simplex=True):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        mesh = uw.meshing.CubedSphere(
            radiusOuter=1.0, radiusInner=0.547, numElements=num_elements,
            simplex=simplex, refinement=2, smooth_refinement=False,
        )
    walls = set().union(*uw.mpi.comm.allgather(mesh._refinement_left_off_surface))
    messages = [str(w.message) for w in record if "stay where refinement placed them" in str(w.message)]
    return walls, messages


def test_a_crease_that_holds_vertices_back_names_the_walls_and_the_remedy():
    saw_crease = False
    for resolution in (3, 4):
        walls, messages = _messages(resolution)
        saw_crease |= bool(walls)
        with uw.selective_ranks(0) as selected:
            if selected:
                assert len(messages) == int(bool(walls)), messages
                if walls:
                    held = re.search(r"(\d+) vertices it moved", messages[0])
                    assert held and int(held.group(1)) > 0, messages[0]
                    named = re.search(r"off the walls (\[[^\]]*\])", messages[0])
                    assert named and set(ast.literal_eval(named.group(1))) == walls
                    assert walls <= {"Lower", "Upper"}
                    assert "numElements" in messages[0] and "simplex=False" in messages[0]
    assert saw_crease


def test_a_mesh_whose_refinement_holds_nothing_back_says_nothing():
    assert _messages(4, simplex=False) == (set(), [])
