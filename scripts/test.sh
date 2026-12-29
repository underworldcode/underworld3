#!/bin/bash

## Testing script (runs pytest in batches)
#
# Usage: ./test.sh [OPTIONS]
#   --p N            Run parallel tests with N MPI ranks (default: skip parallel tests)
#   --full-parallel  Add parallel passes at 3 and 4 ranks (see below; slow on CI)
#   --parallel-only  Run ONLY parallel tests (skip all serial tests)
#   --shard K/N      Run only the batches assigned to shard K of N (see
#                    "Shard assignment" below). Omit it and everything runs,
#                    which is what a local full run wants.
#   --tier-c-report  Run ONLY the tier C characterisations and report them.
#                    Never gates: it always exits 0. CI asks for this on a
#                    push to development, not on every pull request.
#
# Examples:
#   ./test.sh                     # All serial tests only
#   ./test.sh --p 2               # All serial + parallel (2 ranks)
#   ./test.sh --p 2 --full-parallel   # ... and again at 3 and 4 ranks
#   ./test.sh --parallel-only --p 2   # Only parallel tests (debugging)
#   ./test.sh --p 2 --shard 1/5   # One CI shard's worth (N must match --print-shards)
#
# We do not run one monolithic pytest because tests produce a large number of
# PETSc objects which we cannot always guarantee that PETSc / petsc4py will free
# This makes it possible for individual tests to interact with each other.

status=0

# Parse arguments
PARALLEL_RANKS=0
PARALLEL_ONLY=0
TIER_C_REPORT=0
# Further parallel passes at three and four ranks. OFF by default: on a
# 2-core CI runner np=3 and np=4 are oversubscribed and cost far more than on
# a workstation — enough to exceed the 120-minute job cap (#573).
FULL_PARALLEL=0
# The rank counts of those passes. Three is there because two and four split
# the usual test meshes evenly and symmetrically, and an odd count does not:
# a DOF on a region's edge owned by a rank outside the region failed only at
# np 3 and 5 (#1087).
FULL_PARALLEL_RANKS=(3 4)
# 0/0 means "no sharding": every batch runs. CI passes --shard K/N.
SHARD=0
SHARD_COUNT=0
PRINT_SHARDS=0
while [[ $# -gt 0 ]]; do
    case $1 in
        --p)
            PARALLEL_RANKS="$2"
            shift 2
            ;;
        --shard)
            if [[ ! "$2" =~ ^[0-9]+/[0-9]+$ ]]; then
                echo "Error: --shard wants K/N, got '$2'"
                exit 1
            fi
            SHARD="${2%/*}"
            SHARD_COUNT="${2#*/}"
            shift 2
            ;;
        --print-shards)
            # The shard count, read out of the batch assignment below, as a JSON
            # array. The CI matrix is built from THIS rather than from a second
            # copy of the number: a matrix of [1,2,3] against an assignment that
            # uses 4 would run green while shard 4's batches -- the largest group
            # -- never ran at all. That is the #721 failure, files going dark
            # with nothing to say so, and the only safe fix is one definition.
            PRINT_SHARDS=1
            shift
            ;;
        --full-parallel)
            FULL_PARALLEL=1
            shift
            ;;
        --parallel-only)
            PARALLEL_ONLY=1
            shift
            ;;
        --tier-c-report)
            TIER_C_REPORT=1
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--p N] [--full-parallel] [--parallel-only] [--shard K/N] [--tier-c-report]"
            exit 1
            ;;
    esac
done

# Validate arguments
if [ $PARALLEL_ONLY -eq 1 ] && [ $PARALLEL_RANKS -eq 0 ]; then
    echo "Error: --parallel-only requires --p N"
    echo "Usage: $0 --parallel-only --p N"
    exit 1
fi

# ---------------------------------------------------------------------------
# Shard assignment
#
# The batches below differ by two orders of magnitude in cost, so they are
# assigned to shards BY HAND from measurements. Round-robin would be worse than
# useless here: it would put test_106*/test_107* (33 min), test_105* (12 min)
# and test_110* (10 min) in whatever order the list happens to be in.
#
# Measured on run 40623403571 (development, 2026-10-28, SUCCESS, 4 xdist
# workers), per serial batch:
#
#   test_106*,test_107*        33:00     <- sets the floor; see the note below
#   test_105*                  11:42
#   test_110*                  10:23
#   test_08*                    7:14
#   test_101*,test_102*         7:05
#   test_00[0-4]*               5:14
#   test_05*,test_06*,test_07*  3:44
#   test_005[1-9],test_00[6-7]* 3:29
#   test_02*,test_03*           1:13
#   test_01*                    0:56
#   test_100[0-9]*,test_103*    0:54
#   docstring/jit_cache/...     0:48
#   test_1110*,test_1120*       0:25
#   parallel/test_1069          0:14
#   test_0050*                  0:08
#   test_1450*                  0:07
#   the --p N mpirun phase       4:38
#   ----------------------------------
#   total                      91:19   (job wall-clock was 96 min with build)
#
# Giving an ESTIMATED 33 / 19 / 18 / 22 minutes across the four shards.
# MEASURED on the first sharded run (40638600008), including install and build:
# 23.6 / 28.3 / 17.3 / 22.6, wall-clock 28.7 min against 96 before. The
# estimates are conservative and do not rank the same way -- a batch costs less
# in a job running only its own batches. Shard 2 is the long pole, not shard 1.
# Re-measure over several runs before re-assigning: runner variance here is of
# the same order as the imbalance left.
#
# 2026-11-03: shard 4 had grown to 55:32 on development (run 41564997729, #930)
# and ran past the 60-minute cap on PR #934, against 29 min for shards 2 and 3.
# Shard 4 owns the whole --p N phase, and every new file under tests/parallel/
# had also put its serial run in batch 4. Those serial runs (about 6 min) moved
# to shard 3, and test_05*/06*/07* (about 4 min) to shard 2.
#
# 2026-11-08: shard times depend on the runner's CPU by up to 2x, so compare
# like with like. Across 9 successful four-shard runs on 37aa2a11 and the PRs
# just after it:
#
#   shard   AMD EPYC 7763        EPYC 9V74      EPYC 9V45      Xeon 8370C/8573C
#   3       54:37, 54:49         41:34-51:59    31:11          56:30 (8370C)
#   4       54:57-56:53 (6 runs) 43:58          25:17, 27:13   -
#   1       43:13-44:49          30:47, 32:15   -              37:18, 38:25 (8573C)
#   2       33:13-33:32          24:20-26:00    19:54          -
#
# On the slow runners shards 3 and 4 are within 5 minutes of the 60-minute
# budget (the job's hard limit is 70). On run 42412307017 (shard 3 on a Xeon
# 8370C) the test_108*/test_109* batch took 25:47 of shard 3's 56:30, and
# test_110* 10:08; shard 4's test_00[0-4]* took 27:29 on an EPYC 7763, which
# #985 and #911 put nearly all on test_0022. The test_108*/test_109* batch
# moves to a fifth shard. By subtraction, on a slow runner, shard 3 falls to
# about 31 minutes and shard 5 runs about 31 with install and build. Shard 5
# loses the JIT cache it shared on shard 3, so re-measure both, CPU by CPU.
# test_0022_rotated_adjoint.py later moved to a shard of its own, 6 (see the
# batch 6 line), until #911's fix, which should shorten it.
#
# The floor is test_106*/test_107*, and it is a TAIL, not a volume: 48% of its
# 149 tests finish in the first 2 minutes, then the remainder takes 31. Since
# the distribution is --dist loadfile, a file is atomic on a worker, so the
# batch cannot finish before its slowest FILE does. Splitting that band further
# is the next step and wants the per-file numbers, not a guess.
#
# How many shards the assignment below actually uses, read from the `batch`
# call sites in this file. Nothing else states the number, so nothing else can
# disagree with it: add a `batch 5 ...` line and CI grows a fifth shard on the
# next run. The CI matrix comes from --print-shards.
SHARDS_ASSIGNED=$(
    grep -oE '^[[:space:]]*batch[[:space:]]+[0-9]+' "$0" \
        | grep -oE '[0-9]+' | sort -n | tail -1
)
if [ -z "$SHARDS_ASSIGNED" ]; then
    echo "Error: no 'batch <shard> ...' call sites found in $0."
    echo "       Either the assignment was removed or the grep no longer matches it."
    exit 1
fi

if [ "$PRINT_SHARDS" -eq 1 ]; then
    # A JSON array for the CI matrix: 4 -> [1,2,3,4]
    printf '['
    for ((i = 1; i <= SHARDS_ASSIGNED; i++)); do
        [ "$i" -gt 1 ] && printf ','
        printf '%d' "$i"
    done
    printf ']\n'
    exit 0
fi

if [ "$SHARD_COUNT" -gt 0 ]; then
    if [ "$SHARD" -lt 1 ] || [ "$SHARD" -gt "$SHARD_COUNT" ]; then
        echo "Error: shard $SHARD is outside 1..$SHARD_COUNT"
        exit 1
    fi
    if [ "$SHARD_COUNT" -ne "$SHARDS_ASSIGNED" ]; then
        echo "Error: asked for shard $SHARD of $SHARD_COUNT, but the batches below"
        echo "       are assigned to $SHARDS_ASSIGNED shards. Running anyway would"
        echo "       leave whole batches unrun with nothing to say so."
        exit 1
    fi
    echo "Shard $SHARD of $SHARD_COUNT"
fi

# batch <shard> <pytest args...> — run a batch if this shard owns it.
#
# Call sites pass globs unquoted, so bash expands them before we see them and
# "$@" carries the file list intact.
batch() {
    local owner=$1
    shift
    if [ "$SHARD_COUNT" -gt 0 ] && [ "$owner" -ne "$SHARD" ]; then
        return 0
    fi
    # A glob that matched nothing reaches here as its own pattern (no nullglob):
    # a decade line with no files yet. Skip it rather than hand pytest a path that
    # does not exist; any file the line names keeps it running.
    local arg found=0
    for arg in "$@"; do
        case $arg in tests/*) [ -e "$arg" ] && found=1 ;; esac
    done
    if [ "$found" -eq 0 ]; then
        echo "batch $owner: no test files match: $*"
        return 0
    fi
    "${PYTEST[@]}" "$@" || status=1
}

# shard_owns <shard> — for the phases that are not a single pytest call.
shard_owns() {
    [ "$SHARD_COUNT" -eq 0 ] || [ "$1" -eq "$SHARD" ]
}

# parallel_batch_owned <k> — the k-th batch of tests/parallel/test_*.py: shard 4
# runs the even-numbered batches and shard 6 the odd; unsharded, every batch.
parallel_batch_owned() {
    if [ $(( $1 % 2 )) -eq 0 ]; then shard_owns 4; else shard_owns 6; fi
}

export UW_NO_USAGE_METRICS=0
# A hard crash must print a Python stack, not just "Segmentation fault".
export PYTHONFAULTHANDLER=1

# Each worker is a full PETSc/BLAS process. Without pinning the thread pools,
# N workers each start their own and oversubscribe the runner badly enough to
# run slower than serial.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# WORKERS distributes the serial batches, one file at a time per worker. It was
# held back while #567 was open: the worker count decides which files share a
# process, and a units test that switched the units system on at IMPORT time
# then reached a module-scoped fixture in the point-locator suite before
# anything reset it. Fixed at source in tests/conftest.py, so this is now just
# a speed knob. Measured here, ./scripts/test.sh --p 2 on 16 cores:
#
#   serial batches   25.1 min -> 9.6 min at 8 workers
#   end to end       28:04    -> 12:21
#
# Unset (or 1) still runs everything in one process, which is what you want
# when a test passes alone and fails in a full run.
# An ARRAY, not a string. Every call site below expands it unquoted, so a string
# would be word-split by bash: `-m 'not tier_c'` becomes the two words `'not` and
# `tier_c'`, and pytest answers that by silently collecting NOTHING and exiting 0
# — a green run that tested nothing. An array carries its elements intact through
# "${PYTEST[@]}", and globs on the command line still expand normally.
PYTEST=(pytest --config-file=tests/pytest.ini)
# Tier C is a REPORT, not a gate: this mode runs the characterisations, prints
# what changed, and always exits 0.
#
# It is separate from the main run because the tier C set includes the slow
# level_3 cases — test_1064 alone is most of it — costing ~42 min, which took
# the job from ~45 to ~100 minutes against a 120-minute cap. Dropping the slow
# ones would re-hide test_1064, whose two-month absence concealed #734, so the
# COST moves off the pull-request path rather than the COVERAGE being cut.
#
# Since #730 it also runs in its own CI job rather than as a step on the test
# job: the test job is now a shard matrix, and a step on it would pay those
# ~42 minutes once per shard to produce one report.
if [ $TIER_C_REPORT -eq 1 ]; then
  echo "=========================================="
  echo "Tier C characterisations (reported, not gating)"
  echo "=========================================="
  if pytest --config-file=tests/pytest.ini -m tier_c tests/; then
    echo "Tier C: all characterisations still hold."
  else
    echo ""
    echo "⚠️  A tier C characterisation changed. This is NOT a failure."
    echo "    Explain what moved and re-characterise the test — do not revert"
    echo "    code to make it pass. See docs/developer/TESTING-RELIABILITY-SYSTEM.md."
  fi
  exit 0
fi

if [ -n "$WORKERS" ] && [ "$WORKERS" -gt 1 ]; then
    echo "Serial batches: $WORKERS worker process(es)"
    PYTEST+=(--dist loadfile -n "$WORKERS")
else
    echo "Serial batches: in-process (set WORKERS=N to distribute)"
fi

# Tier C never gates. A tier C failure demands an EXPLANATION, not a revert
# (Charter S8, docs/developer/TESTING-RELIABILITY-SYSTEM.md): these are
# characterisations that can fail because the code got BETTER, and comparisons
# whose result moves with the fixture. They are excluded from the batches that
# set $status and run in their own reporting pass at the end, which is read but
# cannot fail the build.
# Tier C never gates. A tier C failure demands an EXPLANATION, not a revert
# (Charter S8, docs/developer/TESTING-RELIABILITY-SYSTEM.md): these are
# characterisations that can fail because the code got BETTER, and comparisons
# whose result moves with the fixture. They are excluded from the batches that
# set $status and run in their own reporting pass at the end, which is read but
# cannot fail the build.
PYTEST+=(-m "not tier_c")

# Run serial tests (unless --parallel-only specified)
if [ $PARALLEL_ONLY -eq 0 ]; then
  echo "Running serial test suite..."
  echo ""

  # Every test file must be reachable from a glob below. #721 was a range that
  # stopped covering its own band; 586224f6 took 006x-007x whole so that one
  # cannot recur, but the other ranges are still hand-maintained. This is what
  # notices when one of them goes stale.
  python3 "$(dirname "$0")/check_test_coverage.py" || status=1

  # Run simple tests (0000-0299: basic functionality, imports, simple operations)
  # test_0022_rotated_adjoint.py runs on a shard of its own until #911's linear floor
  # lands. Its last Newton step solves past round-off (#985), and its cost varies widely:
  # on #964's runs on a Xeon 8370C this batch took 26:37 at one commit and 55:38 at the
  # next (the job then hit the 70-minute cap); development's took 27:50 on an EPYC 7763.
  # The cause of that spread is not established. When #911 merges, drop the --deselect
  # and the batch 6 line together, and shard 6 goes with them.
  # --deselect, not --ignore: the glob names the file on the command line, and pytest
  # collects a named file even under --ignore. The node id is relative to tests/, the
  # rootdir that tests/pytest.ini sets.
  batch 4 tests/test_00[0-4]*py --deselect=test_0022_rotated_adjoint.py \
    --deselect=test_0022_rotated_adjoint_shell.py
  # The shell's adjoint against finite differences (about 5 min serial) runs with the
  # annulus one on shard 6, off shard 4's slow tail.
  batch 6 tests/test_0022_rotated_adjoint.py tests/test_0022_rotated_adjoint_shell.py
  batch 4 tests/test_0050*py
  # test_006[2-9] and test_007x matched NO batch glob and so never ran in CI:
  # the whole integration-point suite (0064-0067), swarm repopulation,
  # mid-time velocity and the VE stress history. They are not covered by the
  # disabled test_06*py line below either - that one is 0600-0699. The band is
  # taken whole (00[6-7]) rather than enumerated, so a test added next to its
  # siblings is not dark again. Verified passing (103 tests) before wiring in.
  batch 4 tests/test_005[1-9]*py tests/test_00[6-7]*py
  batch 4 tests/test_01*py
  batch 4 tests/test_02*py tests/test_03*py
  batch 4 tests/test_04*py

  # Intermediate tests (0500-0799: data structures, transformations, enhanced interfaces)
  # test_06*py was disabled as "potentially problematic" and stayed that way. The
  # whole band was measured 2026-09-12 and passes; a band is not a unit of trust,
  # and holding one back for a suspicion nobody recorded meant its level_1 files
  # never ran at all.
  batch 2 tests/test_05*py tests/test_06*py tests/test_07*py

  # Units system tests (0800-0899: unit-aware functions, arrays, and conversions)
  batch 3 tests/test_08*py
  # the 09xx decade (#940 opened it): on shard 6, not shard 3, the longest (#1245)
  batch 6 tests/test_09*py

  # 0900-0999 (the spherical generators' refinement, #949). The band had no
  # line, so a test placed in it matched no glob.
  batch 5 tests/test_09*py

  # Poisson solvers (including Darcy flow)
  batch 4 tests/test_100[0-9]*py tests/test_103*py

  # Solver / system tests (advanced solver problems)
  # test_101* / test_102* include the rotated free-slip suite (test_1018,
  # issue #504) and the MG / boundary-flux suites, which previously matched
  # no batch glob and never ran in CI.
  batch 2 tests/test_101*py tests/test_102*py
  batch 2 tests/test_105*py

  # The boundary-normal guard lives under tests/parallel/ but carries NO
  # mpi(min_size=2) mark, because the defect it guards is present in SERIAL in
  # 3-D as well (#564: the facet-to-DOF routing, up to 5.9 degrees on a uniform
  # spherical shell at np=1). Run it here so the serial job covers that path —
  # every other serial test of the default boundary normal is on a box, where
  # flat walls make the question vacuous. It also runs in the --p N batch below.
  batch 3 tests/parallel/test_1069_boundary_normal_parallel.py
  # The live multigrid configuration (#892) is the same check in serial and in
  # parallel, so it is one file under tests/parallel/ with no min_size mark too.
  batch 3 tests/parallel/test_1090_mg_live_configuration_parallel.py
  # What global_evaluate returns reaches storage in the right place, the same
  # question in serial and in parallel (#977).
  batch 3 tests/parallel/test_0785_evaluated_values_reach_storage_parallel.py
  # So is the live finest-smoother operator of the rotated Newton loop (#894).
  batch 3 tests/parallel/test_1088_rotated_interface_operator_parallel.py
  # So is the band patch, the same rows at any rank count (#896).
  batch 3 tests/parallel/test_1106_fac_cover_partition_parallel.py
  # So is the static mark of a moved base finest (#919).
  batch 3 tests/parallel/test_1132_addon_partition_static_mark_parallel.py
  # So is a fault cut into an adapt child: every add-on level split, straight or curved, through the add-on partition.
  batch 3 tests/parallel/test_0913_addon_replay_splits_the_levels_parallel.py
  # So is the FAC patch summary, the same on every rank (test_1133).
  batch 3 tests/parallel/test_1133_fac_patch_summary_parallel.py
  # So is the serial reference child's environment (#922).
  batch 3 tests/parallel/test_1138_serial_reference_child_env.py
  # So is the split level's FAC patch, taken over the old cover gate (#918).
  batch 3 tests/parallel/test_1134_fac_cover_gate_split_parallel.py
  # So is the zone-keyed patch of a split level, which keeps its structural rows (#921).
  batch 3 tests/parallel/test_1135_fac_zone_split_structural_parallel.py
  # So are the zone-keyed patch's blocks, the same at any rank count (#925).
  batch 3 tests/parallel/test_1139_fac_zone_blocks_any_rank_count_parallel.py
  # So are the structural patch's blocks, one per fault apart (#895).
  batch 3 tests/parallel/test_1147_fac_structural_blocks_per_fault_parallel.py
  # So is a zone-keyed patch that a mover keeps, with the same solution (#1017).
  batch 3 tests/parallel/test_1152_fac_zone_survives_a_mover_parallel.py
  # So is the boundary-slip classification of seam vertices (#1086).
  batch 3 tests/parallel/test_1086_boundary_slip_classification_parallel.py
  # So is a split fault's sides slipping as in serial (#1103).
  batch 3 tests/parallel/test_1103_split_fault_slip_parallel.py
  # So is the merge of coarse unknowns sharing one fine image (#1101).
  batch 3 tests/parallel/test_1101_custom_mg_dependent_columns_parallel.py
  # So is a fault cut into a moved adapt child under the #1101 guard (#1111).
  batch 3 tests/parallel/test_1111_custom_mg_cut_of_a_moved_child_parallel.py
  # Shell Inner/Outer cell labels follow the Internal surface, not a radius test:
  # the same assertions hold on one rank, so the file also runs serially.
  batch 3 tests/parallel/test_1175_shell_region_labels.py
  # So is a failed JIT build, raised on every rank with the compiler's output (#842).
  batch 3 tests/parallel/test_0842_jit_build_failure_collective_parallel.py
  # So is points_in_domain by the exact locator, a swarm's claims agreeing with global_evaluate.
  batch 3 tests/parallel/test_1213_points_in_domain_exact_parallel.py
  # So is the adjoint dual on a field in a Dirichlet datum, the same at any rank count (#787).
  batch 3 tests/parallel/test_0787_field_dual_through_dirichlet_datum_parallel.py
  # So is Stokes.set_active_region's refusal (#1154).
  batch 3 tests/parallel/test_1154_stokes_active_region_refused_parallel.py
  # So is a constrained Stokes solve with a discontinuous pressure (#1167).
  batch 3 tests/parallel/test_1167_constrained_stokes_discontinuous_pressure_parallel.py
  # So are a solver's scoped resets, the same on every rank (#1169).
  batch 3 tests/parallel/test_1169_solver_reset_scopes_parallel.py
  # So is a constrained Stokes solve with a P3 velocity, the essential-wall solution.
  batch 3 tests/parallel/test_1200_constrained_stokes_p3_velocity_parallel.py
  # So is the refusal of a Stokes solve whose pressure preconditioner cannot be factored (#1059).
  batch 3 tests/parallel/test_1059_stokes_unfactorable_pressure_pc_refused_parallel.py
  # So is #1123's sheared mesh: every inside point owned at any rank count, exact serially.
  batch 3 tests/parallel/test_1123_exact_locator_parallel.py
  # So are the contained points the walk misses on that mesh, found by the exact fallback (#1183).
  batch 3 tests/parallel/test_1183_contained_points_owned_parallel.py
  # So is the line cut on a mesh wound clockwise throughout (#874).
  batch 3 tests/parallel/test_0874_mirrored_mesh_cut_parallel.py
  # So is a ribbon beside a wall: placed gathered, refused seam-conforming, alike on every rank.
  batch 3 tests/parallel/test_0904_place_ribbon_beside_the_wall_parallel.py
  # So is the outcrop sliver warning: the same angle on every rank, printed once.
  batch 3 tests/parallel/test_0907_outcrop_sliver_warning_parallel.py
  # So are the multigrid levels an adapt keeps, the same at any rank count (#865).
  batch 3 tests/parallel/test_1177_mg_levels_same_at_any_rank_count_parallel.py
  # So is a P3 velocity's route off native FMG, which PETSc cannot inject (#821).
  batch 3 tests/parallel/test_0821_stokes_p3_velocity_fmg_parallel.py
  # So are custom_mg's builder statistics, per call, counting only nodes a rebuild can place (#885).
  batch 3 tests/parallel/test_0885_custom_mg_builder_stats_parallel.py
  # So is the monotone clamp by the containing cell, the same bound at any rank count for a point inside a cell (#682).
  batch 3 tests/parallel/test_0682_clamp_by_containing_cell_parallel.py
  # So is adapt's node_budget, one cut for the whole mesh at any rank count (#1122).
  batch 3 tests/parallel/test_1122_adapt_node_budget_global_parallel.py
  # So is a boundary value refused on one rank, refused on every rank (#1350).
  batch 3 tests/parallel/test_0794_boundary_value_differs_by_rank_parallel.py
  # So is a basal traction refused on one rank, refused on every rank (#1372).
  batch 3 tests/parallel/test_0749_basal_traction_differs_by_rank_parallel.py
  # test_106*/test_107* were held back pending "a triage/deselect decision". That
  # decision is made: the band is not the unit of exclusion. Of the 243 tests in
  # the deferred bands only 26 are level_3 or tier_c; 55 are level_1 AND tier_a —
  # hardened, fast, and exactly what CI exists to run. test_1064 is the slow one
  # and it is excluded by WHAT IT IS (tier_c) below, not by its number.
  batch 1 tests/test_106*py tests/test_107*py
  # test_108*: thin sheet (objective step, the Newton tangent's closure, thin vs
  # thick, the quadratic benchmark); the two slow sphere tests (1081, 1084) are
  # tier C, so the "not tier_c" filter leaves them out. test_109*: the fault
  # placement and split-level multigrid tests that follow. Their own shard, 5:
  # 25:47 of shard 3's 56:28 on run 42412307017 (see the header).
  batch 5 tests/test_108*py tests/test_109*py
  # The docs examples gate (#944 part C): 17 scripts to their first solve,
  # each in a subprocess, and 5 beginner tutorials run whole as notebooks;
  # about 45 s with 6 workers on a laptop.
  batch 5 tests/test_1293_docs_examples_reach_their_first_solve.py
  #
  # test_1072 used to be pulled forward out of test_107* by name, because that
  # band was not batched and it is the ONLY guard on the 3-D free-surface sign
  # and relaxation rate (#496 exists because those regressions were invisible to
  # CI). The band runs as a whole now, so the named line is gone rather than
  # running it twice.

  # Diffusion / Advection tests (test_110*: SUPG/SLCN/swarm adv-diff benchmarks)
  batch 3 tests/test_110*py
  # One line per decade from 1110 up: a new test in an existing decade needs no edit
  # here, so PRs adding tests stop colliding on this block. A file that runs on
  # another shard keeps its own line and is taken out of its decade's line with a
  # whole-file --deselect (node id relative to tests/, as for test_0022 above). The
  # files of a decade share one pytest process, as the tests below 1100 already do.
  # A decade with no files yet is skipped by batch(); 118 and 119 are listed ahead of
  # the PRs that bring them.
  batch 4 tests/test_111*py
  batch 4 tests/test_112*py
  batch 4 tests/test_113*py --deselect=test_1131_rotated_nullspace_from_mesh.py \
    --deselect=test_1131_rotated_shell_warm_start_matches_fresh.py \
    --deselect=test_1131_rotated_gauge_correction_conditioning.py
  # The shell warm-start test's cell 0.2 case (level 3, about 17 min serial) stays off
  # this path; its cells 0.4 and 0.3 (about 2.5 min) run here.
  batch 3 tests/test_1131*py \
    "--deselect=test_1131_rotated_shell_warm_start_matches_fresh.py::test_a_warm_re_solve_matches_a_fresh_solve[0.2]"  # 6-7 min
  batch 4 tests/test_114*py --deselect=test_1141_rotated_traction_constrained_node.py \
    --deselect=test_1142_rotated_exact_mode_projected_pc.py
  batch 3 tests/test_1141*py
  batch 3 tests/test_1142*py
  batch 4 tests/test_115*py
  batch 4 tests/test_116*py
  batch 4 tests/test_117*py
  batch 4 tests/test_118*py
  batch 4 tests/test_119*py
  batch 4 tests/test_120*py
  batch 4 tests/test_121*py
  batch 4 tests/test_122*py
  batch 4 tests/test_123*py
  batch 4 tests/test_124*py
  batch 4 tests/test_125*py
  batch 4 tests/test_126*py
  batch 4 tests/test_127*py
  batch 4 tests/test_128*py
  batch 4 tests/test_129*py --deselect=test_1293_docs_examples_reach_their_first_solve.py
  batch 4 tests/test_13*py
  # The elasticity tests take 21 to 25 minutes on a CI runner, and with them shard 4 was
  # cancelled at its 80-minute limit twice (run 51790572588). Shard 6 took 23 there.
  batch 6 tests/test_140*py tests/test_1410*py
  batch 4 tests/test_142*py
  batch 4 tests/test_143*py tests/test_144*py
  batch 4 tests/test_1450*py tests/test_146*py tests/test_147*py
  batch 4 tests/test_1451*py

  # Named (un-numbered) test files - JIT, docstrings, projections
  batch 4 tests/test_docstring_utils.py tests/test_jit_cache.py \
          tests/test_jit_deterministic_ordering.py \
          tests/test_multicomponent_projection.py \
          tests/test_snes_vector_asymmetric_jacobian.py \
          tests/test_symbol_disambiguation_prototype.py
else
  echo "Skipping serial tests (--parallel-only specified)"
  echo ""
fi

# Parallel tests (run if --p N specified)
#
# The test_* mpirun phase belongs to TWO shards (4 and 6, alternate batches), not
# to each of them, and the ptest_* loop below to shard 2. The phase costs ~4:38 and is the shard's
# smallest component, but running it on every shard
# would multiply the only part of the suite that holds several MPI ranks at
# once, which is also the part most likely to contend on a shared runner.
# The ptest_* files that run under pytest and pass (#900): named, in their own loop,
# owned by shard 2. Shard 4 is at its cap, and a loop of their own moves no test_* batch
# boundary, whatever is added to either list: a hang has followed a batch boundary
# before. The others are listed with their reason in scripts/check_test_coverage.py,
# which fails on a file in neither place.
PTEST_FILES=(
  tests/parallel/ptest_0762_read_timestep_swarm_routed.py
  tests/parallel/ptest_0843_edge_split_parallel.py
  tests/parallel/ptest_0844_line_cut_parallel.py
  tests/parallel/ptest_0844_reconnect_parallel.py
  tests/parallel/ptest_0845_fault_split_parallel.py
  tests/parallel/ptest_0845_relax_pinned_band_parallel.py
  tests/parallel/ptest_0851_fault_network_3d_parallel.py
  tests/parallel/ptest_0852_place_split_contact.py
  tests/parallel/ptest_0853_place_lines_parallel.py
  tests/parallel/ptest_0854_place_sheet_parallel.py
  tests/parallel/ptest_0855_place_thin_volume_parallel.py
  tests/parallel/ptest_0856_remove_embedded_parallel.py
  tests/parallel/ptest_0857_gather_regions_parallel.py
  tests/parallel/ptest_0859_fault_network_parallel.py
  tests/parallel/ptest_0864_split_checkpoint_parallel.py
  tests/parallel/ptest_1094_thin_sheet_parallel.py
  tests/parallel/ptest_jit_cache.py
)
# These fail at np 3 and np 4 (#956), so they run at np 2 only.
PTEST_NP2_ONLY=(
  tests/parallel/ptest_0864_seam_ligament_parallel.py
  tests/parallel/ptest_0865_seam_split_parallel.py
)
if [ $PARALLEL_RANKS -gt 0 ] && shard_owns 2 && command -v mpirun &> /dev/null; then
  echo "Parallel ptest_* files ($PARALLEL_RANKS ranks), on shard 2"
  PTEST_SUPERVISE="python $(dirname "$0")/mpi_supervisor.py --silence ${PARALLEL_SILENCE:-300} --"
  if [ "$PARALLEL_RANKS" -eq 2 ]; then
    PTEST_RUN=("${PTEST_FILES[@]}" "${PTEST_NP2_ONLY[@]}")
  else
    PTEST_RUN=("${PTEST_FILES[@]}")
  fi
  for ((i = 0; i < ${#PTEST_RUN[@]}; i += ${PARALLEL_BATCH:-6})); do
    $PTEST_SUPERVISE mpirun -n $PARALLEL_RANKS python -m pytest --with-mpi \
      "${PTEST_RUN[@]:i:${PARALLEL_BATCH:-6}}" || status=1
  done
  if [ $FULL_PARALLEL -eq 1 ]; then
    for ranks in "${FULL_PARALLEL_RANKS[@]}"; do
      [ "$ranks" -eq "$PARALLEL_RANKS" ] && continue
      for ((i = 0; i < ${#PTEST_FILES[@]}; i += ${PARALLEL_BATCH:-6})); do
        $PTEST_SUPERVISE mpirun -n $ranks python -m pytest --with-mpi \
          "${PTEST_FILES[@]:i:${PARALLEL_BATCH:-6}}" || status=1
      done
    done
  fi
fi

if [ $PARALLEL_RANKS -gt 0 ] && { shard_owns 4 || shard_owns 6; }; then
  if command -v mpirun &> /dev/null; then
    echo ""
    echo "=========================================="
    echo "Running parallel tests ($PARALLEL_RANKS ranks)"
    echo "=========================================="

    # Test areas where parallel complexity is likely:
    # - Global statistics (mesh/swarm)
    # - Parallel file I/O
    # - Mesh construction and distribution
    # - Solver operations
    # - Global evaluations

    # Every mpirun goes through the supervisor. A rank blocked in a collective
    # produces nothing and never returns, so an unsupervised batch spends the
    # whole job budget in silence and is cancelled from outside with no
    # diagnosis -- measured at 76 minutes (#675). The supervisor bounds that on
    # silence rather than total runtime, so a legitimately slow batch is not
    # punished, and it dumps and compares the ranks before killing them.
    #
    # It matters more here than it did on the two globs it replaced: this pass
    # covers the directory by enumeration, so files that had never run in CI
    # now do, and a new file is exactly where an unbounded hang comes from.
    SUPERVISE="python $(dirname "$0")/mpi_supervisor.py --silence ${PARALLEL_SILENCE:-300} --"

    # Every file under tests/parallel/, in BATCHES. Two things matter here and
    # they pull in opposite directions.
    #
    # Coverage: the batches used to be `test_075*py` and `test_10*py`, which
    # between them named 14 of the 32 files and left a hole from 0760 to 0999 —
    # test_0760, test_0765..test_0790, test_0855 and test_0873 ran in parallel
    # at NO rank count, in CI or locally. That is how the np=4 hang in #611
    # survived unnoticed, and it is the #570 class: a glob naming ranges grows
    # holes as files are added between them. So the list is ENUMERATED, and
    # covers the directory by construction.
    #
    # Batching: this script does not run one monolithic pytest, for the reason
    # in its header — PETSc objects accumulate across files and tests start
    # interacting. Handing the whole directory to a single mpirun took the CI
    # job past its 120-minute cap while the same set in batches costs a couple
    # of minutes. So the enumeration is chunked rather than passed in one go.
    PARALLEL_BATCH=${PARALLEL_BATCH:-6}
    PARALLEL_FILES=(tests/parallel/test_*.py)
    echo "Testing parallel operations, swarms and solvers"
    echo "  ${#PARALLEL_FILES[@]} files in batches of $PARALLEL_BATCH"
    #
    # Sharded, the batches alternate between shards 4 and 6: even-numbered
    # batches on shard 4, odd on shard 6. The batch boundaries are the same as
    # unsharded (a hang has followed a batch boundary before), and a new file
    # adds to whichever shard its batch falls on, so neither grows alone. On
    # #1225's run this phase took 26.5 of shard 4's 68.6 minutes, which put it
    # at its time limit; shard 6 had about 4 minutes of work.
    for ((i = 0; i < ${#PARALLEL_FILES[@]}; i += PARALLEL_BATCH)); do
      parallel_batch_owned $((i / PARALLEL_BATCH)) || continue
      $SUPERVISE mpirun -n $PARALLEL_RANKS python -m pytest --with-mpi \
        "${PARALLEL_FILES[@]:i:PARALLEL_BATCH}" || status=1
    done

    # The always-on runs at three and four ranks are shard 6's (below).

    # Further passes at three and four ranks, because two is a special case:
    # the failure this suite exists to catch is a collective entered by some
    # ranks and not others, and with two ranks the mismatched pair often still
    # meets. Both #609's conditional collective and #611 passed at np=2 and
    # hung at np=4. Three adds an odd, uneven split: #1087 passed at np 2 and
    # 4 and failed at np 3.
    #
    # Opt-in via --full-parallel. A CI runner has two cores, so these are
    # oversubscribed there; they belong in a nightly or a separate job (#573).
    if [ $FULL_PARALLEL -eq 1 ]; then
      for ranks in "${FULL_PARALLEL_RANKS[@]}"; do
        [ "$ranks" -eq "$PARALLEL_RANKS" ] && continue
        echo "Testing the same set at $ranks ranks..."
        for ((i = 0; i < ${#PARALLEL_FILES[@]}; i += PARALLEL_BATCH)); do
          parallel_batch_owned $((i / PARALLEL_BATCH)) || continue
          $SUPERVISE mpirun -n $ranks python -m pytest --with-mpi \
            "${PARALLEL_FILES[@]:i:PARALLEL_BATCH}" || status=1
        done
      done
    fi

    echo "Parallel tests complete"
    echo "=========================================="
  else
    echo "⚠️  Warning: --p $PARALLEL_RANKS specified but mpirun not available"
    echo "⚠️  Skipping parallel tests"
  fi
elif [ $PARALLEL_RANKS -gt 0 ]; then
  # --p N was given, but this shard does not own the mpirun phase. Say which
  # one does, so a reader of one shard's log does not conclude the parallel
  # tests were skipped for the whole run.
  echo ""
  echo "Parallel tests belong to shards 4 and 6 (alternate batches; the always-on np 3 and np 4 runs to shard 6); this is shard $SHARD."
else
  echo ""
  echo "⚠️  Skipping parallel tests (use --p N to enable)"
fi

# The always-on runs at three and four ranks: the files whose case needs a rank
# with no cells, an odd split or a rank holding none of a boundary's faces, so
# they run at that rank count on every run. They belong to shard 6 (about 3.4
# minutes there), which also takes the odd-numbered np 2 batches above, so that
# shard 4 (most serial batches) stays clear of its time limit.
if [ $PARALLEL_RANKS -gt 0 ] && shard_owns 6 && command -v mpirun &> /dev/null; then
    echo ""
    echo "=========================================="
    echo "Running the always-on parallel runs at 3 and 4 ranks"
    echo "=========================================="
    SUPERVISE="python $(dirname "$0")/mpi_supervisor.py --silence ${PARALLEL_SILENCE:-300} --"
    # Three ranks exercise a process owning no prescribed-wall groups. The np 3
    # pass below is opt-in (--full-parallel), so this one file runs at np 3 always.
    # (The variable lets Open MPI start three ranks on a two-slot host; MPICH ignores it.)
    OMPI_MCA_rmaps_base_oversubscribe=1 $SUPERVISE mpirun -n 3 python -m pytest --with-mpi \
      tests/parallel/test_1084_rotated_datum_collectives.py || status=1

    # The shell's warm re-solve against a fresh one at two ranks, cell 0.4 only (about
    # 35 s): a measure that gathers ranks' values is where np > 1 has gone wrong before.
    $SUPERVISE mpirun -n 2 python -m pytest --with-mpi \
      tests/test_1131_rotated_shell_warm_start_matches_fresh.py -k "0.4" || status=1

    # An internal boundary's facet on a partition seam once took a normal at
    # three ranks and more, never at two (seeds 1 to 12 measured): this file
    # runs at np 3 always (#1135).
    OMPI_MCA_rmaps_base_oversubscribe=1 $SUPERVISE mpirun -n 3 python -m pytest --with-mpi \
      tests/parallel/test_1135_internal_boundary_normal_on_a_seam_parallel.py || status=1

    # At two ranks the triangle of cells in this file is skipped (one cell, nothing
    # to solve for), so the solve on it with a rank without cells runs at np 3 always.
    OMPI_MCA_rmaps_base_oversubscribe=1 $SUPERVISE mpirun -n 3 python -m pytest --with-mpi \
      tests/parallel/test_0786_stokes_rank_without_cells_parallel.py || status=1

    # At three ranks the outcrop's surgery runs on a rank that is not rank 0, so the
    # sliver warning's reduction over the ranks is exercised; at two it is not.
    OMPI_MCA_rmaps_base_oversubscribe=1 $SUPERVISE mpirun -n 3 python -m pytest --with-mpi \
      tests/parallel/test_0907_outcrop_sliver_warning_parallel.py || status=1

    # The parallel plotting helpers: the non-plotting ranks join the plotting
    # rank's global_evaluate with no points; at three ranks two of them do.
    OMPI_MCA_rmaps_base_oversubscribe=1 $SUPERVISE mpirun -n 3 python -m pytest --with-mpi \
      tests/parallel/test_1243_parallel_plot_helpers_parallel.py || status=1

    # add_particles_with_coordinates with a rank without cells: the triangle of
    # cells leaves a rank empty only from np 3, so this file runs at np 3 always.
    OMPI_MCA_rmaps_base_oversubscribe=1 $SUPERVISE mpirun -n 3 python -m pytest --with-mpi \
      tests/parallel/test_1260_add_particles_one_owner_per_point_parallel.py || status=1
    # adapt(engine='nvb') with a rank without cells: the box that leaves a rank
    # empty does so from np 3 (at np 2 the test skips), so it runs at np 3 always.
    OMPI_MCA_rmaps_base_oversubscribe=1 $SUPERVISE mpirun -n 3 python -m pytest --with-mpi \
      tests/parallel/test_1189_adapt_nvb_rank_without_cells_parallel.py || status=1
    # A label only some ranks hold: at np 2 the fixture's one cell is redistributed
    # onto both ranks and the test skips, so it runs at np 3 always.
    OMPI_MCA_rmaps_base_oversubscribe=1 $SUPERVISE mpirun -n 3 python -m pytest --with-mpi \
      tests/parallel/test_1069_boundary_label_on_some_ranks_parallel.py || status=1
    # An SLCN step with an empty rank: the fixture empties a rank from np 3 only.
    OMPI_MCA_rmaps_base_oversubscribe=1 $SUPERVISE mpirun -n 3 python -m pytest --with-mpi \
      tests/parallel/test_1236_slcn_step_on_an_empty_rank_parallel.py || status=1
    # A static field under the semi-Lagrangian history, with and without an empty
    # rank: the same fixture, so np 3 always.
    OMPI_MCA_rmaps_base_oversubscribe=1 $SUPERVISE mpirun -n 3 python -m pytest --with-mpi \
      tests/parallel/test_1244_semi_lagrangian_static_field_parallel.py || status=1
    # A free surface with a rank without cells: the shell partition empties a rank
    # from np 3 (at np 2 it would leave one rank holding every cell), so np 3 always.
    OMPI_MCA_rmaps_base_oversubscribe=1 $SUPERVISE mpirun -n 3 python -m pytest --with-mpi \
      tests/parallel/test_1074_free_surface_on_an_empty_rank_parallel.py || status=1
    # Integration-point variables on a rank without cells: at two ranks the
    # fixture keeps a rank empty only with a one-cell mesh, so the case of two
    # populated ranks beside an empty one runs at np 3 always.
    OMPI_MCA_rmaps_base_oversubscribe=1 $SUPERVISE mpirun -n 3 python -m pytest --with-mpi \
      tests/parallel/test_1222_integration_point_variable_on_an_empty_rank_parallel.py || status=1
    # The advective-rate estimate on a rank without cells: the fixture keeps a
    # rank empty beside populated ones from np 3 only.
    OMPI_MCA_rmaps_base_oversubscribe=1 $SUPERVISE mpirun -n 3 python -m pytest --with-mpi \
      tests/parallel/test_1362_a_collective_evaluate_is_made_on_every_rank_parallel.py || status=1

    # Four ranks give a rank that shares an interface vertex and holds none of the
    # interface's facets, which the pressure split must still be told about: with
    # that exchange skipped these cases pass at one and two ranks and fail at four.
    # The np 4 pass below is opt-in, so this one file runs at np 4 always.
    OMPI_MCA_rmaps_base_oversubscribe=1 $SUPERVISE mpirun -n 4 python -m pytest --with-mpi \
      tests/test_1184_general_pressure_split.py || status=1

    # Boundary terms on 3-D faces not at orientation 0 (#1188, #1150), on a rank
    # that may hold none of a boundary's faces. The np 4 pass below is opt-in, so
    # this one file runs at np 4 always.
    OMPI_MCA_rmaps_base_oversubscribe=1 $SUPERVISE mpirun -n 4 python -m pytest --with-mpi \
      tests/test_1188_boundary_terms_on_rotated_faces.py || status=1

    # A wall that refinement left off its surface is released on every rank, also on
    # a rank holding none of the held-back vertices. At two ranks both hold one (the
    # case then skips); at four, one rank holds none. So this file runs at np 4 always.
    OMPI_MCA_rmaps_base_oversubscribe=1 $SUPERVISE mpirun -n 4 python -m pytest --with-mpi \
      tests/parallel/test_1189_refinement_release_agrees_across_ranks_parallel.py || status=1

    # The facet-slip seam layouts: #1109's 3-D seam defect showed at np 3 and 4
    # (rand3), and the serial driver no longer launches four ranks (#1155), so
    # this one file runs at np 4 always. np 5 is run locally only.
    OMPI_MCA_rmaps_base_oversubscribe=1 $SUPERVISE mpirun -n 4 python -m pytest --with-mpi \
      tests/parallel/test_1103_facet_slip_against_serial_parallel.py || status=1

    # The outcropping ribbon's base is dealt to four ranks by cell number, so the
    # cells a path-measured partition leaves out are on other ranks (#1172); at
    # two ranks the file is skipped. This one file runs at np 4 always.
    OMPI_MCA_rmaps_base_oversubscribe=1 $SUPERVISE mpirun -n 4 python -m pytest --with-mpi \
      tests/parallel/test_1097_outcropping_ribbon_partitioned_parallel.py || status=1

fi

#
if [ $status -ne 0 ]; then
  echo ""
  echo "❌ Some tests failed."
  exit 1
else
  echo ""
  echo "✅ All tests passed!"
  exit 0
fi
