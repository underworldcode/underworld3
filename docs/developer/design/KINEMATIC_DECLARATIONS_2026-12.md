# Kinematic declarations: what a solver supplies, what a law reads

**Status**: Proposed (2026-12-17). Agreed in outline with the maintainer the same day, as the long-term
replacement for an interim refusal hook (`Constitutive_Model._refuse_unknowns`, below). The
vocabulary is to be settled here before any law changes. No code yet beyond the hook.

## The problem

A constitutive law reads its solver's kinematics through `Unknowns`. Nothing states what those
kinematics are, so a law cannot tell whether it is reading the quantity it was written for:

- `Unknowns.E` is the **strain** on a displacement solver (`uw.systems.Elasticity`,
  `Elasticity_Mixed`) and the **strain rate** on a velocity solver (Stokes and its relatives). The
  symbol is the same; its meaning depends on the solver.
- The only marker is one string, `kinematics = "displacement"`, on the elasticity solvers' unknowns.
  The solid laws (`uw.constitutive_models.solid`) refuse unknowns that lack it. The flow laws check
  nothing. An elasticity solver refuses a flow law by its class, in its own setter, not by anything
  the law states.
- So compatibility is decided by type lists in two places, and the checks are one-sided.

## The interim hook

`Constitutive_Model._refuse_unknowns(unknowns)` raises if a model cannot read the unknowns it is
being given. The base version refuses nothing; the solid laws' version is the `kinematics` check
above. The generic `constitutive_model` setter (`SolverBaseClass`, in
`cython/petsc_generic_snes_solvers.pyx`) calls it before it sets anything on the model, so a
refused model is left as it was. Before the hook, a viscoelastic flow solver set its
stress-history order on a solid law and only then refused it.

The hook is the right **place** for the check: it runs first, it is per model, and it raises before
anything changes. What it checks is the temporary part. When the declarations below exist, its
base implementation compares them, and the per-family overrides go.

## The proposal

Both sides declare, and one generic check compares them.

- **A solver's unknowns declare what they supply**: the named kinematic quantities a law may read.
  An elasticity solver supplies `strain`. Stokes supplies `strain_rate`. A future dynamic elastic
  solver, holding the displacement, its rate and its acceleration, supplies both.
- **A law declares what it reads**: `MaxwellViscoelastic` and the other solid laws read `strain`;
  `ViscousFlowModel` and the flow laws read `strain_rate`. A law that reads none of these, such as a
  scalar diffusivity, declares `"any"` and is not checked.
- **One check** in the base `_refuse_unknowns`. It refuses a law whose reads are not all supplied,
  before anything is set. It builds the message from the declarations, for example: "reads
  `strain_rate`; this solver supplies `strain`".
- **Laws ask for quantities by name.** For example `self.Unknowns.supplied("strain")`, in place of
  reading `E` and trusting the solver's meaning of it. This removes the `E` ambiguity rather than
  documenting around it.

Consequences:

- **Compatibility becomes a capability question, not a type question.** If a viscous law should
  ever run on a displacement solver, the displacement unknowns can supply `strain_rate` as
  (ε − εₙ)/Δt over a step. The law then works unchanged. (The elastic-solver design note set that
  route aside for the user's sake, not because it fails:
  `ELASTIC_DISPLACEMENT_SOLVER_2026-12.md`, section 2.)
- **Solvers keep no lists of the laws they accept.** The elasticity solvers'
  `_refuse_what_is_not_a_solid_law` would go.

**Units are a cross-check, not the mechanism.** "A displacement is in metres, a velocity in metres
per second" holds only where reference quantities are set; a non-dimensional model has no units to
compare. The declarations hold in every model. Where units exist, a supplied quantity can be checked
against them: a solver that supplies `strain` from a field with time in its units is inconsistent.

## Vocabulary to settle

To start: `strain`, `strain_rate`, and `gradient` (a scalar solver's ∇T, for the diffusivity laws),
plus `"any"`. Open questions:

- **The thin sheet.** Its in-plane tensors stand for 3-D ones, and it already supplies its own
  `second_invariant`. Is that a supplied quantity, or a property of the supplied tensor?
- **Rotation and vorticity** (`W`). Are they supplied separately, or derived by the law from a
  supplied gradient?
- **Stress histories.** A viscoelastic flow law reads a stored stress as well as the strain rate.
  Do the declarations cover history fields (`DFDt`), or only the instantaneous kinematics?
- **Multi-material laws.** Is the supplied set the union of the constituents' reads, checked per
  constituent?

## Migration

1. Settle the vocabulary here; maintainer approval.
2. Add `supplies` to each solver's unknowns, and `reads` to `Constitutive_Model`, defaulting to
   `"any"`. Nothing is refused that is accepted today.
3. Declare the solid and flow laws. Move the check into the base `_refuse_unknowns`, and remove the
   solid laws' override and the elasticity solvers' class check. Tests: every law on every solver
   family, accepted or refused, as today.
4. Move the laws from reading `E` to asking for their quantity by name, one family at a time.
