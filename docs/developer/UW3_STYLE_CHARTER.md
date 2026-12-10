# UW3 Style Charter

**Status**: Normative. Every development session — human or AI — loads this document
and follows it. It is deliberately short; there is no excuse for not reading all of it.

## 1. The Founding Rule

Anyone — specifically, any working geodynamicist — must be able to read this code and
understand it. Over-complication and inconsistent patterns are the enemies of that
rule: a clever construction that saves ten lines but costs the reader a detour has
made the code worse. When in doubt, write the plain version.

Don't forget this: Underworld3 is a Python API for building mathematical models,
particularly for geoscience. The founding rule applies as much to the Python scripts
and Jupyter notebooks as it does to the code we write under the hood. We write code
that makes models easy to read, and we always hide complex or irrelevant detail at
least one level below the notebooks and scripts. Inner workings (private
`_method_xxx()`) are never visible to the user.

Consistent patterns: common choices are the defaults; uncommon choices are harder to
find. Documentation is great — the docstrings turn into the documentation and are
Jupyter-friendly. We do not shy away from equations in docstrings, and we do provide
good, simple examples. We don't overdo it, we don't force-feed our users with emoji,
and we don't pat ourselves on the back for our cleverness. We also don't care how
complicated something was to code or debug; we just report how it works.

## 2. Match the Charter, Not the Surrounding Code

**This is a load-bearing clause.** A month of drift means existing code is not a
reliable pattern to copy — drifted code copied becomes drift squared. You MUST follow
this Charter even where nearby code disagrees with it. When you find such a
disagreement, do not silently imitate it and do not silently "fix" it either: follow
the Charter in the code you write, and flag the existing deviation with a
`# TODO(BUG):` marker or a note to the maintainer. NEVER treat "the file next door
does it this way" as authority.

## 3. Naming

- Names state what a thing IS or DOES. No hedging prefixes — `maybe_`, `try_`, `do_`
  are banned (this rule has been enforced twice already; it keeps coming back).
- Private helpers and attributes take a single underscore prefix; everything without
  one is public API and must behave like it.
- Never name a variable `model`: use `constitutive_model` (material behaviour) or
  `orchestration_model` / `uw.get_default_model()` (serialization system).

```python
# BAD:  def _maybe_install_snes_update(self): ...
# GOOD: def _attach_snes_update_dispatcher(self): ...
```

- Usually default to the mathematical naming - surface_flux_recovery is better than compute_topography. Geographic meshes might be the main exception. 

## 4. Comments

- Comments state the physical or mathematical intent and the constraints the code
  cannot show: why this term is in the weak form, why this barrier must precede that
  collective, why a tolerance has this value.
- Never narrate mechanics (`# increment i`), never address the reviewer
  (`# as requested`), never leave editorial musings (`# why is this here??`) — file
  those as `# TODO(DESIGN):` or delete them.
- Delete commented-out code. Git remembers; the reader should not have to. Leave a TODO if there is reason to look up the deleted code for another time. 
- Every intentional exception swallow states its sanctioned failure mode on the same
  block. A bare `except Exception: pass` with no comment is a defect.
- Refer to methods by name, never by line number — line references rot within weeks.

## 5. Structure

- DRY after the 2nd occurrence: the moment you would paste a block a second time,
  extract it instead. Copy-paste-as-reuse is the single worst drift pattern found in
  the 2026-07 audit (2–6 diverging copies of the same machinery per hotspot file).
- No speculative generality: no parameters "for forward-compatibility", no reserved
  branches that `pass`, no dead flags. Build it when it is needed.
- No defensive bloat: do not guard states that cannot occur (e.g. `try/except` around
  importing a hard dependency). Guards imply the state is reachable; false guards lie.
- Before writing a helper, look for the existing one: `uw.function`, `uw.maths`, and
  `src/underworld3/utilities/` are the discovery paths. Prefer a battle-tested
  package over a hand-rolled implementation.

## 6. API Conventions

These settle the June-2026 drift (see `docs/reviews/2026-07/API-CONSISTENCY-REVIEW.md`).

| Topic | Rule |
|---|---|
| BC argument order | `add_<kind>_bc(conds, boundary, ...)` — value first, matching the original trio, the published examples/benchmarks, and previous major versions (maintainer decision 2026-07-04). The newer boundary-first methods (`add_nitsche_bc`, `add_rotated_freeslip_bc`, `add_constraint_bc`) migrate to it; their current signatures are shimmed. |
| BC value parameter | ONE name across all BC methods: **`conds`** (maintainer decision 2026-07-06, recorded in `docs/reviews/2026-07/REMEDIATION-WORKLIST.md`). Other spellings (`g`, `value`, ...) exist only as deprecated keyword aliases where they existed before the decision; never introduce a new spelling. |
| Direction selection | Component masking via `None`/`sympy.oo` entries in the value vector; `direction=` only for a scalar constraint along a vector (defaults to outward normal); `normal=` strictly overrides the geometric surface-normal source. `components=` is deprecated — never in new code. |
| Solver capabilities | Anything that configures or reads one solver is a METHOD on that solver, lazily importing its `utilities/*` implementation (the `boundary_flux` pattern) — never a free function as the documented entry point. |
| Namespaces | Every user-facing module is exported from its subpackage `__init__`/`__all__` in the PR that creates it. No deep-import-only features. |
| Docstrings | NumPy/Sphinx style with RST `:math:`. This SUPERSEDES the Markdown-for-pdoc prescription still printed in `UW3_Style_and_Patterns_Guide.md` — that section is wrong; do not follow it. |
| Constants in symbolic forms | A number that enters a residual, a scheme or a constitutive law is EXACT where it is exact: `sympy.Rational(1, 2)` for a theta of one half, `sympy.Integer(4)` for a weight of four, never `0.5` or `4.0`. A float cannot cancel, and prints as `0.5` or `64.0` in the form the run records. A regulariser that keeps a denominator finite is `uw.maths.functions.vanishing`, which prints as :math:`\varepsilon`, never a literal `1e-30`. User-supplied floats are made exact at the boundary with `sympy.nsimplify(x, rational=True)`. |
| Field numbers | A solver's field numbers are on its own DM: velocity 0, pressure 1, multipliers from 2 (a scalar solver's unknown is 0). A variable's `field_id` is its index on the mesh DM, which the solver sees only as the auxiliary vector. Nothing relates the two: nothing makes the mesh's 0 and 1 the solver's velocity and pressure. Never pass a `field_id` to a solver method that takes a field number, and never compare one with a solver's number. Values cross between the DMs only through the solver's field decomposition, looked up by field name, and that decomposition is rebuilt whenever the solver's DM is. (maintainer decision 2026-11-14) |
| Resetting an object | An object that can be returned to an earlier state exposes `obj.reset` with named scopes and `reset.all()`, the union. Each scope clears exactly what it names and is idempotent. It never resets configuration (options, constitutive model, parameters). It takes the same path on every rank and needs no communication, so a rank without cells takes part like any other. `obj.reset.scopes` lists the scopes. A private `_reset()` is never the public way to do it; where one exists it is a deprecated alias of `reset.all()`. Solvers have it (`conditions`, `nullspace`, `discretisation`, `all`; #1169). (maintainer decision 2026-11-19) |

## 7. Data Access

- Variable data in new code uses the `array` property with the three-index shapes:
  scalars `(N, 1, 1)`, vectors `(N, 1, dim)`, tensors `(N, dim, dim)`.
- Mesh coordinates are `mesh.X.coords`.
- NEVER in new code: `with mesh.access(...)` / `with swarm.access(...)`, `mesh.data`,
  or `mesh.points`. They exist only so old code keeps running.
- The flat `.data` property carries ONE sanctioned exception: it bypasses all units
  evaluation and re-packing, so it may be used for a raw variable-to-variable copy
  inside the non-dimensionalisation boundary (where values are already consistent).
  Any other use in new code goes through `.array`.

```python
temperature.array[:, 0, 0] = values      # GOOD — scalar, three indices
temperature.data[:, 0] = values          # BAD  — compatibility layer in new code
```

## 8. Tests

- Every bug fix ships the regression test that would have caught the bug — written
  first, shown to fail, then fixed.
- Test files follow `tests/test_NNNN_description.py` numbering and carry both markers:
  a level (`level_1`/`level_2`/`level_3`) and a tier (`tier_a`/`tier_b`/`tier_c`).
  The number sets a broad sequence, nothing more — selection is by marker, and a
  shared number is not a conflict.
- Validate a new test's own correctness before changing library code to satisfy it.
- **Every test asserts against a HARD BASELINE.** An analytic solution, a published
  value, a closed-form geometric quantity, a conservation identity, an exactness
  property. If a failure cannot name what is broken, it is not a test — it is a
  drift detector, and it belongs in a benchmark rather than the suite.
- **A baseline must be tight enough to fail the moment a default changes.** This is
  the point of the rule. A loose test does not fail when behaviour moves: it absorbs
  the change, drifts inside its own margin, and fails later somewhere else for
  reasons that are hard to trace back. #692 redefined `mesh.cell_size()`, nothing
  failed, the Nitsche penalty moved 43%, and a spherical-shell benchmark slid from
  0.2% to 2.4% — still inside its 5% tolerance — before breaking months later on one
  platform's triangulation (#734). The test that would have caught it on the day is
  `cell_size` pinned to its closed form on a known simplex.
- **Never assert that one method beats another.** A ratio between two errors moves
  when either moves, so it cannot say which; it is strictly less informative than the
  numbers it was computed from, and it encodes a preference rather than a contract.
  Assert each method against the baseline instead. Convergence ORDER and mathematical
  exactness are contracts and may be asserted freely.
- **Prefer a relative bound to an absolute one** where the scale is set elsewhere. An
  absolute threshold silently tracks whatever sets that scale — a free-slip test
  asserting `|v_n| < 1e-4` was really asserting 5.7e-3 relative, and tracked the
  buoyancy forcing rather than the method under test.

### The tiers

| Tier | Meaning |
|---|---|
| `tier_a` | Hardened and reviewed. Safe to build code around, and safe to gate a merge on. |
| `tier_b` | Validated; trustworthy but not yet hardened. |
| `tier_c` | Validates that the code works, but MUST NOT block a change. A failure demands an EXPLANATION, not a revert. |

Tier C is where a characterisation lives: a comparison between methods, a recorded
measurement, a relationship that holds today and may legitimately stop holding when
something improves. Give such a test a failure message that says so, and record the
measured numbers and their configuration in the docstring, dated. Do not revert code
to make a tier C test pass — re-characterise it and say why.

**A test carries exactly one tier, and it goes on the test, not the module.**
pytest MERGES a module-level `pytestmark` with a function's own marks rather than
overriding them, so a `tier_c` test inside a `tier_a` module carries BOTH and is
still selected by `tier_a or tier_b` — which is what `scripts/release_gate.py`
asks for. Where the tests in a file do not share a tier, put the level on the
module and the tier on each test.

## 9. Scope Discipline for AI Sessions

Fix what you were asked to fix. No drive-by refactors, renames, or "while I was here"
cleanups — they turn a reviewable diff into an unreviewable one and have been the
main vector of drift. When you find a real problem outside your task, mark the exact
location with the project's `# TODO(BUG): description` format (see `AGENTS.md`) and
mention it in your report; do not fix it silently.

## 10. Authority

This Charter wins on any conflict. One governing document per topic:

| Topic | Governing document |
|---|---|
| Data access | `docs/developer/subsystems/data-access.md` |
| Units | `docs/developer/design/UNITS_SIMPLIFIED_DESIGN_2025-11.md` |
| Testing tiers | `docs/developer/TESTING-RELIABILITY-SYSTEM.md` |
| Branching & releases | `docs/developer/guides/branching-strategy.md` |

`UW3_Style_and_Patterns_Guide.md` remains as the detailed reference, but where it and
this Charter disagree (notably docstring format and coordinate access), the Charter wins.

**Machine enforcement**: the cheapest-to-check rules here (§3 hedging names, §4 silent
swallows, §6 field numbers, §7 deprecated data access) are enforced in CI by
`scripts/check_deprecated_patterns.py` via `.github/workflows/style-gates.yml`; its
allowlist records pre-existing legacy hits and may only shrink. See `guides/style-gates.md`.

## 11. Things to Remember

Underworld is a parallel code — no feature is complete if it only works in serial.

Underworld functions are a better choice than PETSc, PETSc is a better choice than MPI,
and serial libraries like scipy are usually a poor choice, generally only for
prototypes. Do not leave them in code without checking.

Examples:

- `uw.print` or `uw.timing` are better than PETSc because they wrap the best of the
  PETSc tools in a uw-styled interface. Avoid `.npz` or `.csv` logging when we have
  good parallel output that is properly flushed.
- The user should never see parallel / mpi calls. `uw.mpi.rank` or `mpi.rank` is a
  mistake — there should be a wrapper already and it will work better. Guide the users!
- Scripts and drivers written during development sessions use uw's own machinery, not
  hand-rolled equivalents. Option parsing is the canonical example: use `uw.Params` /
  `Param` (notebook-editable defaults, units-aware, `-uw_name value` CLI overrides via
  PETSc options) — not `argparse`, not ad-hoc `sys.argv` handling, not a config dict at
  the top of the file. A session script is a model a reader should be able to run and
  read; the founding rule applies to it in full.

Mesh geometry is degree 1, for the time being: higher-order coordinates are refused at
construction (maintainer decision 2026-11-12; #1088; #978 not planned). Don't build
features for curved geometry or ask a review for them; a check that relies on affine cells
or planar faces is correct under this rule. Curved geometry would be a campaign across
particle location, cell geometry, boundary normals, mesh motion and the multigrid
hierarchy. For particle location, the inside/outside test is exact
only on planar faces, a curved face needs a nonlinear inverse map for every particle on
every step, and parallel migration needs a crisp answer
([Finding Particles in a Distributed, Unstructured Mesh](https://www.underworldcode.org/finding-particles-in-a-distributed-unstructured-mesh/), UWTN 2026-009).

## 12. Identity, Geometry and Tolerances

Coordinates are values, not names. A 2026-11 survey found 41 coordinate-keyed sites and
49 absolute tolerances in the library, and each one can give a different answer when the
partition, the mesh size or the unit system changes.

- **Identity is topological.** A vertex, facet, fault side or owning rank is identified
  by its mesh point, its label or its point-SF ownership, NEVER by its coordinates. Where
  a choice must be the same at every rank count, say so in the code. A DMPlex point
  number, local or global, depends on the partition, so a partition-independent
  tie-break needs a partition-independent key. Once topology has fixed the candidates,
  and they are the same on every rank, ordering them by their coordinates is such a
  key: the coordinates rank the candidates, they do not identify them.
- **Properties are declared and maintained, not re-measured.** An operation that writes
  coordinates either preserves a declared property by construction or releases it, and
  says which. A mover that keeps boundary nodes on their wall is the example: it keeps
  them there, or it says it has let them go. It does not leave the next caller to find
  out by measuring.
- **Geometric search is only for points that are not mesh entities.** It starts from
  connectivity where a start cell is known, and it tests containment in the cell's
  reference coordinates, with relative tolerances.
- **Any tolerance that remains is named in one place**, with a comment saying what it
  bounds and what it scales with. NEVER an absolute number in model units.

**The exception.** Reconstructing from saved data whose topology or numbering does not
match the live mesh, such as a reload on a different partition, may match by
coordinates, because nothing else is available. The tolerance is then scaled by the
mesh (its cell size or extent) and stated, and the match refuses rather than guesses
when a point has no partner, or more than one.
