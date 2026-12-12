"""The two-phase MMS reproduces its serial answer in parallel, under an iterative preset.

The serial MMS file (``test_1143``) reaches the exact discrete solution in one
Newton step with a direct factorisation: ``pc_type=lu`` plus
``pc_factor_mat_solver_type=mumps``. Neither half of that is addressable beyond
one rank everywhere. MUMPS is correct only where it was built with MPI, and a
build without it aborts at ``np > 1``; a direct factorisation also fixes the
pressure level itself, so a pin that misses its vertex leaves no trace in the
error. So this file keeps the manufactured solution and changes the
solver: ``phys_mult_a11``, a fully iterative preset with no third-party direct
solver inside, solved at every rank count the runner gives it.

The pressure level is pinned through ``solver.pin_field_at_point``, not through
the serial helper's rank-local label scan. That scan walks each rank's own
vertices, so at several ranks it labels the origin only where the origin happens
to live and the remaining ranks pin nothing; ``pin_field_at_point`` identifies
the vertex collectively and labels it on every rank holding it.

The errors are compared against ``LINEAR_REFERENCE_ERRORS[8]``, which holds the
serial values, so the test asks the parallel solve to reproduce the serial answer
rather than merely to converge. The second test repeats it in ``compaction`` mode
with no pin at all, where the fluid pressure carries its own Dirichlet datum on
all four walls and the level is therefore already fixed; its errors are compared
against ``COMPACTION_REFERENCE_ERRORS[8]``, the same way.

Measured 2026-12-11 against the serial references ``u_s`` 1.2369e-2, ``p_t``
4.6393e-4, ``p_f`` 5.6445e-5. Total mode with ``pin="api"``: at np=1 ``u_s``
1.23692305e-2, ``p_t`` 4.63925823e-4, ``p_f`` 5.64447592e-5; np=2 agrees with
np=1 within 3e-8 relative and np=4 within 5e-7. The deviation from the reference
is 1.9e-5 relative at worst, inside the half-ulp those five-figure values can
carry (5e-5 relative), so the tolerance below is tenfold the measurement and no
tighter.

Measured 2026-12-11 for compaction mode, ``element_res=8``, ``pin=None``: at np=1
``u_s`` 1.23539296e-2, ``p_c`` 3.01599164e-4, ``p_f`` 5.64456705e-5, reached in
one Newton step against a direct factorisation and in two under
``phys_mult_a11``, to the same errors. The compaction reference below is those
values.

Both reference tables are the discrete solution of the problem, not an iterate
that stopped where a tolerance said so: the serial solve is a direct
factorisation of the same operator, so these are the values any correct solver
reaches, and a solve that misses them is wrong rather than merely converged.
The serial direct solve and the iterative preset were compared at np = 2 and
np = 4. The largest relative deviation from the reference is 6e-6 against the
2e-4 tolerance (compaction mode, ``u_s``), while the parallel answers agree with
np = 1 to within 4e-7 and np = 2 with np = 4 to 1e-8 -- so the 6e-6 is the
rounding of a five-figure reference, not a difference between the solves.

    mpirun -n 2 python -m pytest --with-mpi tests/parallel/test_1210_stokes_darcy_mms_parallel.py
    mpirun -n 4 python -m pytest --with-mpi tests/parallel/test_1210_stokes_darcy_mms_parallel.py
"""

import sys
from pathlib import Path

import pytest
import sympy

import underworld3 as uw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_1202_stokes_darcy_mms import (
    LINEAR_REFERENCE_ERRORS,
    _exact_solid_pressure,
    _mms_problem,
    _volume_relative_l2,
)

pytestmark = [pytest.mark.mpi(min_size=2), pytest.mark.level_3, pytest.mark.tier_a]

# Ten times the largest measured deviation from the serial reference, which sits
# inside that reference's own five-figure rounding.
REFERENCE_TOLERANCE = 2.0e-4

# The serial value of the same compaction problem at element_res=8 with no pin,
# from a direct factorisation: the gauge is fixed by the Dirichlet p_f on every
# wall, so no pin is needed and the two answers are comparable. Kept in the
# structure LINEAR_REFERENCE_ERRORS uses; the key is the solid-pressure field of
# that mode (p_c), not p_t.
COMPACTION_REFERENCE_ERRORS = {
    8: {"u_s": 1.2354e-2, "p_c": 3.0160e-4, "p_f": 5.6446e-5},
}


def _solve_with_iterative_preset(element_res, pressure_mode, pin):
    """Solve the linear MMS with ``phys_mult_a11``; return the solver and errors."""
    solver, exact_fields = _mms_problem(
        element_res,
        "reference",
        a=sympy.Integer(0),
        b=sympy.Integer(0),
        pressure_mode=pressure_mode,
        pin=pin,
    )
    solver.solver_preset = "phys_mult_a11"
    solver.solve(zero_init_guess=True)
    pressure_name = "p_t" if pressure_mode == "total" else "p_c"
    errors = {
        name: _volume_relative_l2(field, exact)
        for name, field, exact in zip(
            ("u_s", pressure_name, "p_f"),
            solver.mixed_fields,
            (
                exact_fields[0],
                _exact_solid_pressure(solver, exact_fields),
                exact_fields[2],
            ),
        )
    }
    return solver, errors


@pytest.mark.parametrize("element_res", (8,))
def test_linear_total_mms_matches_the_serial_reference(element_res):
    solver, errors = _solve_with_iterative_preset(element_res, "total", "api")
    assert int(solver.snes.getConvergedReason()) > 0
    print(
        f"np={uw.mpi.size} total pin=api: "
        f"iterations={int(solver.snes.getIterationNumber())}, errors={errors}"
    )
    for name, target in LINEAR_REFERENCE_ERRORS[element_res].items():
        assert abs(errors[name] - target) / target < REFERENCE_TOLERANCE, (
            f"{name} at np={uw.mpi.size}: {errors[name]:.6e} against the serial "
            f"reference {target:.6e}"
        )


@pytest.mark.parametrize("element_res", (8,))
def test_linear_compaction_mms_converges_without_a_pin(element_res):
    """Compaction mode fixes the gauge itself: every wall carries ``p_f``.

    The Dirichlet datum on ``p_f`` is what makes the serial and the parallel
    answers the same field rather than the same field plus a constant, so the
    errors are compared against the serial ``COMPACTION_REFERENCE_ERRORS`` and
    not merely checked for convergence: a compaction system assembled wrongly
    can converge to a different field, and convergence alone cannot say.

    The solid-pressure key is ``p_c`` here, the field the compaction mode
    carries in the ``p_t`` slot.
    """
    solver, errors = _solve_with_iterative_preset(element_res, "compaction", None)
    assert int(solver.snes.getConvergedReason()) > 0
    print(
        f"np={uw.mpi.size} compaction pin=None: "
        f"iterations={int(solver.snes.getIterationNumber())}, errors={errors}"
    )
    for name, target in COMPACTION_REFERENCE_ERRORS[element_res].items():
        assert abs(errors[name] - target) / target < REFERENCE_TOLERANCE, (
            f"{name} at np={uw.mpi.size}: {errors[name]:.6e} against the serial "
            f"reference {target:.6e}"
        )
