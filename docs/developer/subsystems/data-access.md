---
title: "Data Access Patterns"
---

## Purpose

The data access system provides a uniform interface for reading and writing field data on meshes and swarms while maintaining compatibility with PETSc's parallel infrastructure. The design enables direct array manipulation with automatic synchronization, eliminating the need for explicit context managers while preserving solver performance.

## Current Implementation (2025+)

### Direct Array Access

Variables now provide direct array access through the `array` property, which returns an `NDArray_With_Callback` object that automatically handles PETSc synchronization:

```python
# MeshVariable - direct access
temperature.array[...] = initial_conditions

# SwarmVariable - direct access  
material.array[:, 0, 0] = material_indices

# No context manager needed
velocity.array[mask] = boundary_values
```

The `NDArray_With_Callback` class wraps NumPy arrays with callbacks that synchronize changes to PETSc's internal storage. This provides NumPy's convenience while maintaining PETSc's parallel correctness.

### Array Shapes

Variables follow a consistent shape convention:

- **array property**: `(N, a, b)` format
  - Scalars: `(N, 1, 1)`
  - Vectors: `(N, 1, dim)` where dim=2 or 3
  - Tensors: `(N, dim, dim)`
  - Symmetric tensors: `(N, dim, dim)` (unpacked)

- **data property**: `(-1, num_components)` flat format
  - Scalars: `(N, 1)`
  - Vectors: `(N, dim)`
  - Tensors: `(N, dim²)`
  - Symmetric tensors: `(N, 6)` for 3D (packed)

The `data` property provides backward compatibility with code expecting flat arrays.

### Batch Operations

For operations updating multiple variables simultaneously, use the `synchronised_array_update()` context manager:

```python
with uw.synchronised_array_update():
    temperature.array[...] = T_values
    velocity.array[...] = V_values
    pressure.array[...] = P_values
# All synchronization happens here atomically
```

This defers PETSc synchronization until all assignments complete, ensuring atomic updates and better performance for batch operations.

### Writes in Parallel

A write that synchronises at once is collective when its synchronisation is, so every rank makes it, including a rank whose selection is empty. A write deferred to the exit of a collective context may differ from rank to rank when that exit synchronises every variable that any rank wrote. Each kind of variable has its own such context.

| Variable | Write outside a context | Context where ranks may write unevenly |
|---|---|---|
| `MeshVariable` | collective (the pack into the PETSc vectors) | `uw.synchronised_array_update()` |
| `IndexSwarmVariable` | collective (the mask proxies are refreshed) | `swarm.migration_control()` |
| other `SwarmVariable` | rank-local: the write marks the proxy stale on the writing ranks, and whatever reads the proxy refreshes it on every rank together | any; no context is needed |

`uw.synchronised_array_update()` does not cover swarm variables: each rank synchronises only the swarm variables it wrote.

A write through a held slice of a `MeshVariable`'s `.array` (`v = T.array[0:2]; v[...] = x`, including a tensor's basic slice) is rank-local: it lands in the writing rank's values at once and marks the variable, and other ranks' ghost copies take it at the next solve or evaluate (`Mesh.update_lvec`, which every rank calls), not at once. A write through the variable itself (`T.array[...] = x`) reaches them at once.

```python
# Safe: every rank writes; on some ranks the mask selects nothing
material.array[mask] = 1

# Hangs: the refresh runs on rank 0 alone
if uw.mpi.rank == 0:
    material.array[...] = 1

# Safe: deferred to the exit, which every rank leaves together
with swarm.migration_control():
    if uw.mpi.rank == 0:
        material.array[...] = 1
```

`swarm.migration_disabled()` (`migration_control(disable=True)`) does not count: it need not be entered on every rank, so its exit synchronises each rank's own writes only. For the same reason a `migration_control()` nested inside `migration_disabled()` loses the promise. The inner exit leaves its writes to the outer one, which synchronises them rank by rank.

### Solver Integration

Solvers access data through the `vec` property, which provides direct PETSc vector access:

```python
# Solver internal code
petsc_vec = variable.vec
petsc_vec.assemble()
```

This separation preserves solver performance. User code uses `array`, solver code uses `vec`, and the system handles synchronization between them.

## Architecture Details

### NDArray_With_Callback

The callback mechanism wraps NumPy arrays with synchronization logic:

```python
class NDArray_With_Callback:
    def __init__(self, data, callback):
        self._data = data
        self._callback = callback
    
    def __setitem__(self, key, value):
        self._data[key] = value
        if self._callback:
            self._callback(self._data)
```

When array data changes, the callback updates the corresponding PETSc vector. This ensures consistency between NumPy-style manipulation and PETSc's parallel infrastructure.

### Lazy Proxy Updates (Swarm Variables)

A swarm variable with a proxy mesh variable refreshes the proxy lazily. A write marks the proxy stale; the refresh interpolates the particles onto the proxy's nodes, and it runs where the proxy's numbers are read:

```python
swarm_var.array[...] = values    # marks the proxy stale, on this rank
expr = swarm_var.sym             # the symbol only: no refresh
uw.function.evaluate(expr, pts)  # refreshes the proxy first, on every rank
```

The refresh writes the proxy mesh variable, which is collective, so it runs only where every rank is present and agrees which proxies are stale (`Swarm._sync_before_assembly`). It is reached from `Mesh.update_lvec` (every solve, the default `evaluate`, integrals), from the entries of `uw.function.evaluate` and `global_evaluate` (every mode), and from `mesh.write_timestep`, `write_checkpoint` and `SwarmVariable.write_proxy`. `.sym` does not refresh: a refresh on each rank's own flag hung after a write that some ranks did not make.

Read swarm data through the swarm variable (`swarm_var.array`, `uw.function.evaluate(swarm_var.sym, ...)`), not through its proxy. The proxy mesh variable (`swarm_var._meshVar`) is private, and its numbers are current only after one of the readers above. Library code that reads them directly calls `swarm_var._refresh_proxy_collective()` first, on every rank.

Inside `swarm.migration_control()` or `swarm.migration_disabled()`, a `SwarmVariable` write is deferred, not stale: it reaches the particles' PETSc fields, and so the proxy, at the exit. A solve or `evaluate` inside the context sees the values from before it, and the values written inside it only after the exit. An `IndexSwarmVariable` differs: its proxies are fitted from its own array, which holds the writes at once.

Because a read refreshes, `uw.function.evaluate` and `global_evaluate` of an expression holding a swarm variable are collective in every mode, `rbf=True` and `evalf=True` included, and the read may run a migration that was pending. One refresh waits for the exit as well: while a coordinate write is pending on any rank, a stale proxy is left as it is, because the refresh would pair the new positions with the old values.

The interpolation itself — which fields the proxy transfer reproduces exactly,
how to choose `nnn`, and when boundedness matters more than accuracy — is
covered in [Local Scattered-Point Interpolation](interpolation.md).

### Vector Availability

Variables set `_available=True` by default, ensuring solvers can access vectors without modification. Lazy initialization creates vectors on first access:

```python
@property
def vec(self):
    if self._lvec is None:
        self._set_vec(available=True)
    return self._lvec
```

This guarantees solver compatibility while maintaining the simple user interface.

### Data Property Caching and Self-Validation

The `.data` property on `_BaseMeshVariable` caches an `NDArray_With_Callback` object (`_canonical_data`) that wraps a NumPy view into the PETSc local vector (`_lvec.array`). This cache avoids recreating the view on every access, which would cause PETSc field access conflicts.

**The stale cache problem**: The cached view becomes invalid when `_lvec` is destroyed and recreated. This happens in two situations:

1. **DM rebuild**: When a new MeshVariable is added to a mesh that already has fields, PETSc requires a new DM. All existing variables' vectors are destroyed and recreated from the new DM (see `_setup_ds()` in `discretisation_mesh_variables.py`).
2. **Mesh adaptation**: When `mesh.adapt()` replaces the mesh, all variables get new vectors on the adapted mesh.

If the cached `_canonical_data` still references the old (destroyed) `_lvec`, it reads freed memory and returns zeros — even though the solver correctly wrote results to the new `_lvec`.

**Self-validating cache**: The `.data` property tracks `id(self._lvec)` when the cache is created. On every access, it verifies the cached view still corresponds to the current `_lvec`:

```python
@property
def data(self):
    cache_valid = (
        "_canonical_data" in self.__dict__
        and self._canonical_data is not None
        and "_canonical_data_lvec_id" in self.__dict__
        and self._canonical_data_lvec_id == id(self._lvec)
    )

    if not cache_valid:
        self._canonical_data = self._create_canonical_data_array()
        self._canonical_data_lvec_id = id(self._lvec)

    return self._canonical_data
```

This makes the cache self-healing — no code path that replaces `_lvec` needs to manually invalidate `_canonical_data`. The DM rebuild loop and `mesh.adapt()` also eagerly clear `_canonical_data` as a performance optimization, but correctness does not depend on it.

```{warning} Variable Creation After Data Access
Creating new MeshVariables on a mesh triggers a DM rebuild that replaces all existing variables' PETSc vectors. Code that accesses `.data` before all variables are created will get a stale cache automatically healed on the next access — but the old NumPy array reference becomes invalid. Always re-read `.data` after creating new variables.

**The rule (issue #492)**: a raw NumPy view of variable data — anything like
`view = np.asarray(var.data)` or a kept reference to `var.data` / `var.array`
— does **not** survive creating another variable on the same mesh. The rebuild
releases the underlying PETSc vector, so a held view silently reads and writes
freed memory (no error is raised; on glibc the write corrupts the heap and the
process crashes much later, at an unrelated allocation). UW3 invalidates every
cache it hands out (`_canonical_data`, `_data_cache`, `_array_cache`), so
property access is always safe; raw views captured by user code cannot be
reached and must be re-read after any variable creation.

Captured PETSc *handles* (`mesh.dm`, `var.vec`) get the gentler contract: since
the #492 fix the rebuild drops its reference instead of destroying the object,
so a held handle stays valid — it is merely stale (it describes the pre-rebuild
layout) and should also be re-read.
```

## Performance Considerations

### Direct Access Overhead

The `NDArray_With_Callback` approach adds minimal overhead. Each array assignment triggers a callback, but this is necessary regardless of API style to maintain PETSc consistency. Benchmarks show negligible performance difference compared to context manager patterns.

### Batch Update Benefits

The `synchronised_array_update()` context provides performance benefits by:

1. Deferring PETSc synchronization until batch completion
2. Reducing redundant parallel communication
3. Ensuring atomic updates across multiple variables
4. Including MPI barriers for proper parallel coordination

### Solver Performance Preservation

```{important} Solver Code Unchanged
Solver internals continue using direct `vec` property access. No performance impact from data access API changes.
```

## Implementation Files

Key implementation locations:

- **MeshVariable**: `discretisation_mesh_variables.py`
  - `array` property (lines 700-720)
  - `data` property for compatibility (lines 680-700)
  - Callback registration in `_create_canonical_data_array()` via
    `NDArray_With_Callback.add_canonical_callback()` (central view/copy guard)

- **SwarmVariable**: `swarm.py`
  - `array` property with caching (lines 857-871)
  - Lazy proxy updates via `_update_proxy_if_stale()` (lines 424-445)
  - Flat data property for compatibility (lines 832-854)

- **NDArray_With_Callback**: `utilities/_utils.py`
  - Core wrapper class
  - Global callback delay mechanism
  - Data synchronization callbacks

## Migration Guide (Legacy Patterns)

### Access Context Manager (Pre-2025)

Previously, data access required explicit context managers:

```python
# OLD: Context manager required
with mesh.access(temperature):
    temperature.data[...] = values

with swarm.access(material):
    material.data[...] = indices
```

The context manager handled PETSc vector retrieval and restoration. This pattern is no longer necessary - direct array access is now the standard approach.

### Migration Steps

To update legacy code:

1. **Remove context managers**:
   ```python
   # Before
   with mesh.access(var):
       var.data[...] = values
   
   # After
   var.array[...] = values
   ```

2. **Update multi-variable operations**:
   ```python
   # Before
   with mesh.access(var1, var2, var3):
       var1.data[...] = values1
       var2.data[...] = values2
       var3.data[...] = values3
   
   # After
   with uw.synchronised_array_update():
       var1.array[...] = values1
       var2.array[...] = values2
       var3.array[...] = values3
   ```

3. **Shape adjustments** (if using data property):
   ```python
   # data property: flat (N, components)
   var.data[:, 0] = scalars
   
   # array property: shaped (N, a, b)
   var.array[:, 0, 0] = scalars
   ```

### Compatibility Layer

The legacy `mesh.access()` method remains available but now acts as a no-op dummy wrapper. It defers callbacks but does not manage PETSc access. This provides compatibility for old code while allowing gradual migration.

The `data` property continues to work, providing flat array views with automatic synchronization. It exists solely for backward compatibility - new code should use `array`.

### Deprecated Methods

The following methods exist only for compatibility with migration test scaffolding and should not be used:

- `variable.use_legacy_array()` - No-op placeholder
- `variable.use_enhanced_array()` - No-op placeholder

These will be removed in a future cleanup phase.