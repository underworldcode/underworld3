# Mixed-field boundary conditions — behaviour and solver caveats

Technical note covering two things that cost time to establish and are easy to
rediscover the hard way: the natural-BC sign convention, and why a point pin is
enforced but does not remove the operator's null space.

Applies to `SNES_MixedField` (`src/underworld3/cython/petsc_generic_snes_solvers.pyx`)
and `TwoPhaseStokesDarcy` (`src/underworld3/systems/stokes_darcy.py`).

---

## 1. Natural (Neumann) BC sign convention

`add_natural_bc(value, boundary, field_id=...)` contributes a surface term to the
row's weak form. The supplied value is **`-F1 . n`**, where `F1` is that row's
flux block and `n` the outward normal.

| Row | `F1` | Supplied value means |
|---|---|---|
| momentum | stress `sigma` | `-sigma.n` (negative traction) |
| Darcy / scalar | `kappa*grad(p)` | `-kappa*dp/dn`, i.e. the physical flux `q.n` |

Established empirically: with `F1 = grad(T)`, `T = 0` on the left and a natural
value of `+1` on the right, the solution is exactly `T = -x`, so `grad(T).n = -1`
on that boundary.

**Natural BCs do work in parallel.** An earlier version of this note claimed
otherwise; that was wrong. Errors of 12-90% at np = 2 were caused by the test
harness overriding `ksp_type = preonly` / `pc_type = lu`, not by the solver.

The lesson is in the harness, not the physics: UW3's solvers own their KSP/PC
configuration and `petsc_options["ksp_rtol"]` is silently overridden. Set
`solver.tolerance`, and do not force a factorisation from outside. With the
solver's own defaults, both the reference problem from
`tests/parallel/test_0768` and a Dirichlet/natural Laplace problem are exact at
np = 2 (relative L2 ~1e-12).

Verified on `SNES_MixedField` at np = 2: global max|T + x| = 3.0e-12, and
every rank agrees. Encoded as `tests/parallel/test_1212_parallel_natural_bc.py`.

The one deliberate exception to "do not override the factorisation" is the point
pin on a degenerate `xi_inv = 0` system: the operator keeps its constant null
space, so `tests/parallel/test_1211_parallel_pin.py` uses a `pc_factor_shift` to make it
factorisable. That test only asserts the collective vertex selection and the
pinned value, both of which are unaffected by the factorisation choice; it passes
at np = 2, 4 and 6.

Diagnostic scripts kept alongside: `models/simple_shear/check_against_existing_test.py`
(replicates the reference problem from `test_0768`), `check_parallel_natural_bc.py`
and `check_parallel_natural_bc_base.py`.

Unconstrained boundaries are **flux-free** automatically, because the surface
term simply drops out of the weak form. No explicit zero-flux BC is needed — but
a manufactured solution used to verify such a problem must have zero normal
derivative on those sides.

`SNES_MixedField` raises `NotImplementedError` if natural BCs are registered
without the assembly path present; that guard was removed when the per-field
boundary residual/Jacobian path was added.

---

## 2. Point pins: enforced, but not structurally complete

`pin_field_at_point(field_id=None, value, at=(x, y))` finds the nearest vertex,
creates a label, and registers a Dirichlet BC there. With the default
`field_id=None` the pin goes on field 1 (`p_t`) in `total` mode and field 2
(`p_f`) in `compaction` mode, which is the field whose constant null space the
pin removes. An explicit `field_id` selects that field in either mode.

**What works:** the pinned value is reproduced exactly, because the residual row
is constrained by the BC.

**What does not:** the operator keeps its null space. With
`xi_inv = 0` on `TwoPhaseStokesDarcy`, the solid pressure appears only in the
momentum equation, so the `(p, p)` Jacobian block is identically zero and the
constant mode is a genuine null space. A direct factorisation then fails with
`DIVERGED_LINEAR_SOLVE` at 0 iterations — with a vertex pin, an interior-vertex
pin, or even a full Dirichlet *edge* on the pressure. So it is not a
point-label-versus-facet problem: the essential BC is not eliminating the row.

Current workaround, used in `tests/test_1204_mixed_natural_and_pin_bcs.py`:

```python
solver.petsc_options["pc_factor_shift_type"] = "nonzero"
solver.petsc_options["pc_factor_shift_amount"] = 1.0e-10
```

### Why you should not "just declare a null space" as well

`SNES_Stokes` refuses to attach a pressure null space when the pressure has any
Dirichlet BC, and says why: if a BC pins the field, the constant mode is *not* in
the operator's null space, and projecting it out corrupts the solution. Pinning
and declaring a null space are therefore mutually exclusive by design.

### Parallel behaviour

`pin_field_at_point` is collective. Each rank reports its local nearest vertex,
all ranks select the same global minimum, and ties are broken on the coordinates
so that a ghosted vertex cannot make the choice partition-dependent. The vertex
is then labelled on **every** rank that holds it, owned or ghost: residual and
Jacobian assembly run per cell, so the rank owning an adjacent cell needs the
label even when it does not own the vertex.

Verified with `mpirun -np 2` and `-np 4` on the `xi_inv = 0` case. The pin at
`(0.5, 0.5)` is the cross-point where all four subdomains meet, so every rank
holds it as a ghost: each reports one labelled point, the gathered coordinate
union contains exactly one vertex, and every rank converges with the pinned dof
equal to 5.0. `tests/parallel/test_1211_parallel_pin.py` encodes this.

Collectives are `allgather` plus an integer `SUM`. Predefined numpy reductions
must not be used here — mpi4py's operators compare the Python objects, so
reducing a coordinate array with `MPI.MIN` raises "truth value of an array with
more than one element is ambiguous".

### The structurally correct route (if it ever matters)

Follow `SNES_Stokes`:

1. obtain per-field dof ISs from a fieldsplit decomposition (`self._subdict`);
2. build the null vector with `vec.set(0)` then `getSubVector(is).set(1)`;
3. `NullSpace().create(constant=False, vectors=...)`, and attach with
   `setNullSpace`, `setTransposeNullSpace` and `setNearNullSpace`;
4. fix the *level* with a gauge (boundary-mean callback), not a pin.

The blocker is step 1: `DMPlex` in this petsc4py build has no `getFieldIS`, and
calling `createFieldDecomposition()` on the built mixed DM terminated the process
without a Python exception. That work has to be done in Cython.

**In practice none of this is needed.** Any `xi_inv > 0` makes the solid pressure
algebraically determined, so there is no null space and no pin is required. The
default models never reach the degenerate case.

---
