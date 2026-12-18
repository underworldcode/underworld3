"""``Mesh.extract_surface`` on several ranks, where the surface is split between them.

The contract is in tests/test_0772_surface_extract_whole_boundary.py; here the
seam faces, the rim and the return of points to the surface must hold when the
labelled faces, the rim and the surface's cells are spread over the ranks.

    mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_0772_surface_extract_whole_boundary_parallel.py
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from test_0772_surface_extract_whole_boundary import (  # noqa: E402,F401
    test_a_point_returns_to_the_nearest_point_of_the_surface,
    test_every_face_of_the_boundary_becomes_a_cell,
    test_the_parent_label_is_left_as_it_was,
    test_the_rim_of_the_surface_is_its_all_boundaries,
)

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_1, pytest.mark.tier_b,
              pytest.mark.timeout(300)]
