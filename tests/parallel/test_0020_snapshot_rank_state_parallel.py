"""Per-rank state-bearers on several ranks, where each rank's state differs.

The contract is in tests/test_0020_snapshot_rank_state.py; here a disk snapshot
must give rank 1 its own state rather than rank 0's, refuse on every rank when one
rank's sidecar is gone, and restore the setters in the same order on every rank.

    mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_0020_snapshot_rank_state_parallel.py
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from test_0020_snapshot_rank_state import (  # noqa: E402,F401
    test_a_missing_sidecar_is_refused_on_every_rank,
    test_disk_restore_gives_every_rank_its_own_state,
    test_setters_run_in_key_order_on_every_rank,
)

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_1, pytest.mark.tier_b,
              pytest.mark.timeout(300)]
