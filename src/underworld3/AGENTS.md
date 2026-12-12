# Working in the library source

The root [`AGENTS.md`](../../AGENTS.md) and the
[Style Charter](../../docs/developer/UW3_STYLE_CHARTER.md) apply here in full: the
Charter's data access (§7), naming (§3) and identity rules (§12) are not repeated. These
are the rulings for library code on top of them.

**Unwrap before extracting atoms.** UWexpressions hide coordinates and fields, so the
order matters:

```python
expr = _unwrap_for_compilation(expr, keep_constants=False, return_self=False)
symbols = expr.atoms(...)      # only now
```

**Solver internals use `vec`**, not `.array` or `.data`.
Governing doc: [`subsystems/data-access.md`](../../docs/developer/subsystems/data-access.md).

**Parallelism.** PETSc handles synchronisation; avoid direct mpi4py. Use `uw.pprint()`
and `uw.selective_ranks()`: a user never sees an MPI call.

**Swarms.** Migration moves particles between processes automatically; batch moves with
`migration_disabled()`. A swarm variable with `proxy_degree > 0` carries a proxy mesh
variable that is refreshed where its numbers are read (a solve, `evaluate`, a write), on every
rank together; `.sym` does not refresh. Mark it stale (`swarmVar._update()`) when its data or the particle
positions change. Governing doc:
[`subsystems/swarm-system.md`](../../docs/developer/subsystems/swarm-system.md).

**The rotated free-slip constraint is transparent to the tangent**, and the Stokes
rotated loop takes the standard path's Picard warm-up (the cold start's one automatic
step, or an explicit `picard=N`), staged by its own loop and counted against its
iteration cap. The vector solvers' rotated path (a manifold sheet) stages an explicit
`picard=N` only.
Governing doc: [`subsystems/rotated-freeslip.md`](../../docs/developer/subsystems/rotated-freeslip.md).

## Key files

| | |
|---|---|
| `mpi.py` | parallel-safe output |
| `scaling/` | units system |
| `function/expressions.py` | UWexpression, lazy evaluation |
| `function/_function.pyx` | mesh-variable symbols |
| `utilities/mathematical_mixin.py` | mathematical objects |
| `utilities/rotated_bc.py` | rotated free-slip |
| `discretisation/enhanced_variables.py` | units, math ops, persistence |
