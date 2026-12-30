r"""
Mesh variable implementations for finite element discretization.

This module provides the core variable classes that store field values
on finite element meshes. Variables can be scalar, vector, or tensor
valued and support:

- Continuous (nodal) and discontinuous (elemental) representations
- Symbolic expressions via SymPy integration
- Unit-aware calculations when reference quantities are set
- Parallel I/O for checkpointing and visualization

Classes
-------
_BaseMeshVariable
    Internal base class with core variable functionality.
MeshVariable
    User-facing mesh variable with full symbolic support.

See Also
--------
underworld3.swarm.SwarmVariable : Particle-based variable.
underworld3.discretisation.Mesh : Supporting mesh object.
underworld3.discretisation.enhanced_variables : Enhanced variable wrappers.
"""

from typing import Optional, Tuple, Union
from enum import Enum

import os
import weakref
from mpi4py.MPI import Info
import numpy
import sympy
from sympy.matrices.expressions.blockmatrix import bc_dist
import sympy.vector
from petsc4py import PETSc
import underworld3 as uw

from underworld3.utilities._api_tools import Stateful
from underworld3.utilities.nd_array_callback import (
    fire_canonical_callbacks,
    register_collective_flush,
)
from underworld3.utilities._api_tools import uw_object
from underworld3.utilities._utils import gather_data
from underworld3.utilities._io import _short_io_path

# Mathematical operations moved to PersistentMeshVariable wrapper
# from underworld3.utilities.mathematical_mixin import MathematicalMixin

from underworld3.coordinates import CoordinateSystem, CoordinateSystemType

# from underworld3.cython import petsc_discretisation
import underworld3.timing as timing

## Introduce these two specific types of coordinate tracking vector objects

from sympy.vector import CoordSys3D

## Add the ability to inherit an Enum, so we can add standard boundary
## types to ones that are supplied by the users / the meshing module
## https://stackoverflow.com/questions/46073413/python-enum-combination


def _physical_dataset_model_values(dataset):
    """Read physical output in the destination model's solver frame.

    An active units model defines the destination scaling. Without reference
    quantities, restore the writer's solver frame using its saved conversion
    factor, rather than treating physical magnitudes as solver magnitudes.
    """
    values = dataset[()]
    units = dataset.attrs.get("units")
    if isinstance(units, bytes):
        units = units.decode()
    if not units or units == "dimensionless":
        return values
    if uw.get_default_model().has_units_active():
        return numpy.asarray(uw.non_dimensionalise(uw.quantity(values, units)))
    scale = dataset.attrs.get("model_to_physical_scale")
    if scale is None:
        raise RuntimeError(
            f"Physical dataset {dataset.name} in {dataset.file.filename} has no saved "
            "model-to-physical scale. Set the writer's reference quantities before "
            "reading, or rewrite the timestep with the current writer."
        )
    return values / scale


def _storage_components(vtype, shape):
    """(i, j) of the symbolic matrix that each stored column holds.

    A vector or tensor field stores one dof per INDEPENDENT component, which
    is not the same as one per matrix entry: a symmetric tensor in 2-D has a
    2x2 symbolic form and three stored columns. The order is the one the
    variable's own ``.sym`` reconstructs from — diagonal first, then the
    off-diagonals in row-major upper-triangular order — and
    ``test_0066_integration_point_slcn.py`` asserts that round trip, so
    a change of convention fails there rather than silently transposing a
    stress.

    The tensor dimension is read off ``shape``, not off ``mesh.dim``: on a
    manifold the two differ (a spherical surface is dim 2, cdim 3) and the
    variable sizes its storage by the embedding dimension, which is what
    ``.sym`` is shaped by.
    """
    if vtype == uw.VarType.SCALAR or shape == (1, 1):
        return [(0, 0)]
    if shape[0] == 1:                                    # VECTOR
        return [(0, j) for j in range(shape[1])]
    if vtype == uw.VarType.SYM_TENSOR:
        dim = shape[0]
        return ([(i, i) for i in range(dim)]
                + [(i, j) for i in range(dim) for j in range(i + 1, dim)])
    return [(i, j) for i in range(shape[0]) for j in range(shape[1])]


def _evaluated_in_storage_layout(var, values):
    """An evaluation of a store's quantity, as its ``.data`` holds it.

    ``values`` is what ``evaluate`` or ``global_evaluate`` returned: dimensional
    when it carries units (it is reduced), non-dimensional when it does not. The
    result is ``(N, components)`` in ``_data_layout`` order. A flat reshape would
    not do: a symmetric tensor stores fewer entries than its symbol has, and a
    MATRIX stores by column.
    """
    shape = tuple(var.sym.shape)
    from underworld3.utilities.unit_aware_array import _to_nondim_ndarray

    values = numpy.asarray(_to_nondim_ndarray(values)).reshape(-1, *shape)
    stored = numpy.empty(numpy.shape(var.data), dtype=numpy.float64)
    for (i, j) in _storage_components(var.vtype, shape):
        stored[:, var._data_layout(i, j)] = values[:, i, j]
    return stored


def extend_enum(inherited):
    def wrapper(final):
        joined = {}
        inherited.append(final)
        for i in inherited:
            for j in i:
                joined[j.name] = j.value
        return Enum(final.__name__, joined)

    return wrapper


def _clean_name(name):
    """The name a mesh variable is held under in ``mesh.vars``: its letters,
    digits and underscores."""
    import re

    return re.sub(r"[^a-zA-Z0-9_]", "", name)


def _owned_name(mesh, name, numbered, owner):
    """The name a mesh variable that ``owner`` makes on ``mesh`` takes: ``name``
    if no variable holds it or ``owner`` made the one that does, else the first
    of ``numbered(1)``, ``numbered(2)``, ... that is free or ``owner``'s.

    The choice reads only ``mesh.vars``, which collective creation keeps the
    same on every rank, so every rank chooses the same name; a creation count
    would not, since an object made on one rank only (an expression printed on
    rank 0) advances it there alone. A single owner keeps the plain name, and
    so the name its checkpoints carry."""
    import itertools

    def free(candidate):
        held = mesh.vars.get(_clean_name(candidate))
        if held is None:
            return True
        made_by = getattr(held, "_made_by", None)
        return made_by is not None and made_by() is owner

    if free(name):
        return name
    for k in itertools.count(1):
        if free(numbered(k)):
            return numbered(k)


def _mark_made_by(variable, owner):
    """Record on ``variable``'s base, which ``mesh.vars`` holds, the owner that
    made it (weakly: the mesh owns the variable)."""
    import weakref

    base = getattr(variable, "_base_var", variable)
    base._made_by = weakref.ref(owner)


def _declared_layout(mesh, num_components, vtype):
    """The ``(vtype, shape, num_components)`` a declaration asks for on ``mesh``.

    The type is inferred from ``num_components`` when it is not given. Vector
    and tensor fields are sized by ``cdim`` (the embedding space) rather than
    ``dim``: on a manifold mesh (e.g. ``SphericalManifold``, dim 2 and cdim 3)
    a vector has three components, the tangent-constrained embedded-Cartesian
    form, and a rank-2 tensor is 3 x 3, the gradient and flux dimensions the
    JIT and solver layers expect. A vector or tensor may be declared with
    ``dim`` or ``cdim``; on a volume mesh the two coincide. For a type this
    does not size, the shape is ``num_components`` as given and the component
    count ``None``.
    """
    import math

    if vtype is None:
        if isinstance(num_components, int) and num_components == 1:
            vtype = uw.VarType.SCALAR
        elif (isinstance(num_components, int)
              and (num_components == mesh.dim or num_components == mesh.cdim)):
            vtype = uw.VarType.VECTOR
        elif isinstance(num_components, tuple):
            if ((num_components[0] == mesh.dim and num_components[1] == mesh.dim)
                    or (num_components[0] == mesh.cdim and num_components[1] == mesh.cdim)):
                vtype = uw.VarType.TENSOR
            else:
                vtype = uw.VarType.MATRIX
        else:
            raise ValueError(
                "Unable to infer variable type from `num_components`. Please explicitly set the `vtype` parameter."
            )

    if not isinstance(vtype, uw.VarType):
        raise ValueError(
            "'vtype' must be an instance of 'Variable_Type', for example `underworld.VarType.SCALAR`."
        )

    if vtype == uw.VarType.SCALAR:
        return vtype, (1, 1), 1
    if vtype == uw.VarType.VECTOR:
        return vtype, (1, mesh.cdim), mesh.cdim
    if vtype == uw.VarType.TENSOR:
        return vtype, (mesh.cdim, mesh.cdim), mesh.cdim * mesh.cdim
    if vtype == uw.VarType.SYM_TENSOR:
        return vtype, (mesh.cdim, mesh.cdim), math.comb(mesh.cdim + 1, 2)
    if vtype == uw.VarType.MATRIX:
        return vtype, num_components, num_components[0] * num_components[1]
    return vtype, num_components, None



def _mark_a_view_write(array, change_context):
    """A write through a view of the stored numbers (#1335): mark the
    variable, rank-local and with no collective. The next canonical point,
    ``mesh.update_lvec()`` on all ranks, agrees the marks and synchronises
    each marked variable once, as a direct ``T.array[sel] = x`` does."""
    var = array.owner
    if var is not None and change_context.get("data_has_changed", True):
        var._view_writes_pending = True


def _a_stored_view(var, reshaped, units):
    """A ``_StoredView`` of ``var``'s stored numbers whose writes mark ``var``
    (a view built from the canonical array's buffer carries none of its
    callbacks, so a write into it never reached the other ranks' ghosts)."""
    from ..utilities.unit_aware_array import _StoredView
    return _StoredView(reshaped, units=units, owner=var, callback=_mark_a_view_write)


def _with_row_owner(result, var, key):
    """Tag a slice of ``var.array[key]`` with the variable and the row part of
    the key, so its global reductions count each node once (#1374).
    A single row (an integer) is left untagged."""
    import weakref
    if not isinstance(result, numpy.ndarray) or numpy.ndim(result) == 0:
        return result
    row = key[0] if isinstance(key, tuple) and key else key
    if row is Ellipsis or (isinstance(key, tuple) and not key):
        row = slice(None)
    if isinstance(row, (int, numpy.integer)) and not isinstance(row, bool):
        return result
    try:
        result._row_owner = (weakref.ref(var), (row,))
    except AttributeError:
        pass                                 # a plain ndarray: no tag, counted as is
    return result


def _view_global(view, name):
    """``view.global_<name>()``: per shown entry (a scalar for one component,
    a tuple in row-major order otherwise), over every node of the mesh,
    each counted once. Collective."""
    import itertools
    from ..utilities import NDArray_With_Callback

    def component(entry):
        key = (slice(None),) + entry
        values = view[key]
        if not hasattr(values, f"global_{name}"):
            # a plain array (a tensor view's unpacked values without units)
            values = _with_row_owner(NDArray_With_Callback(numpy.asarray(values)), view.parent, key)
        return values

    entries = list(itertools.product(*(range(n) for n in view.parent.shape)))
    results = [getattr(component(entry), f"global_{name}")() for entry in entries]
    return results[0] if len(results) == 1 else tuple(results)

class _NumberingMismatch(RuntimeError):
    """A checkpoint refused because the reading mesh numbers its points
    differently from the writing one (#1477). A RuntimeError, so callers that
    catch that still do; a disk snapshot catches this one to name its own
    remedy."""


class _HeldSliceMixin:
    """A held basic slice of a tensor variable's ``.array`` (#1367): its
    writes store the touched elements through the variable. ``_root`` is the
    slice ``.array[key]`` returned; a view of it carries the same root."""

    def __array_finalize__(self, obj):
        super().__array_finalize__(obj)
        self._root = getattr(obj, "_root", None)

    def _refresh_root(self):
        root = self._root
        if root is not None:
            root._refresh(keep_pending=True)

    def _trigger_callback(self, operation, indices=None, old_value=None, new_value=None,
                          data_has_changed=True):
        """Every write into a held slice (setitem, an in-place operator,
        out=, fill, sort, put) stores at once, inside
        uw.synchronised_array_update as outside it: the store is rank-local
        (no collective; the variable is marked for the next canonical point),
        so nothing waits for the context exit, and writes land in the order
        they are made (two slices, a direct write, a write back to an old
        value; a write in an aborted context stays with the slice that shows
        it)."""
        root = self._root
        if root is None or not data_has_changed:
            return
        root._write_through_now(indices if self is root and operation == "setitem" else None)

    def __array_ufunc__(self, ufunc, method, *inputs, out=None, **kwargs):
        # an in-place operation (out= a held slice) starts from the stored
        # values, as on a numpy view: a slice held across a change made
        # through the variable is refreshed first
        if out is not None:
            for target in out:
                if isinstance(target, _HeldSliceMixin):
                    target._refresh_root()
        return super().__array_ufunc__(ufunc, method, *inputs, out=out, **kwargs)

    def put(self, indices, values, mode="raise"):
        numpy.ndarray.put(self, indices, values, mode=mode)
        self._trigger_callback("put")

    def partition(self, kth, axis=-1, kind="introselect", order=None):
        numpy.ndarray.partition(self, kth, axis=axis, kind=kind, order=order)
        self._trigger_callback("partition")

    def resize(self, *args, **kwargs):
        raise ValueError(
            "resize of a held slice of a variable's .array is refused: its shape is "
            "the shape of that part of the variable")

    def __array_function__(self, func, types, args, kwargs):
        from ..utilities.unit_aware_array import _write_targets
        targets = [t for t in _write_targets(func, args, kwargs)
                   if isinstance(t, _HeldSliceMixin)]
        result = super().__array_function__(func, types, args, kwargs)
        for target in targets:              # copyto & co. write without a callback
            if target._root is not None:
                target._root._write_through_now()
        return result


def _held_tensor_slice(view, part, key):
    """``part`` (``view``'s ``.array[key]``, a copy of the unpacked storage)
    as a held slice that writes the touched elements through."""
    from ..utilities.unit_aware_array import _StoredView, UnitAwareArray

    plain_cls, stored_cls = _held_slice_classes()
    cls = stored_cls if isinstance(part, _StoredView) else plain_cls
    held = numpy.ndarray.view(part if isinstance(part, UnitAwareArray) else numpy.asarray(part), cls)
    held._root = held
    held._view = view
    held._key = key
    held._snapshot = numpy.asarray(held).copy()

    held._callbacks = []          # its writes store through _HeldSliceMixin._trigger_callback
    return held


class _HeldSliceStore:
    """The store and refresh of a held tensor slice (see ``_HeldSliceMixin``)."""

    def _pending(self):
        """The elements this slice changed since its last store."""
        now = numpy.asarray(self)
        before = self._snapshot
        touched = now != before
        if numpy.issubdtype(now.dtype, numpy.floating):
            touched &= ~(numpy.isnan(now) & numpy.isnan(before))
        return touched

    def _refresh(self, keep_pending=False):
        """Take the stored values. After a store every element is refreshed;
        before an in-place operation (``keep_pending``) the elements this
        slice changed since its last store are kept, and stay pending: inside
        uw.synchronised_array_update their store waits for the context exit,
        and a refresh must not write over them."""
        fresh = numpy.asarray(self._view._get_array_data(sync=False)[self._key])
        plain = numpy.ndarray.view(self, numpy.ndarray)
        if keep_pending:
            pending = self._pending()
            snapshot = fresh.copy()
            snapshot[pending] = self._snapshot[pending]     # still pending
            plain[~pending] = fresh[~pending]
            self._snapshot = snapshot
            return
        plain[...] = fresh
        self._snapshot = numpy.asarray(self).copy()

    def _write_through_now(self, indices=None):
        now = numpy.asarray(self).copy()
        touched = self._pending()
        if indices is not None:
            # a direct write: these elements, even where the value is the
            # one the (stale) slice already showed
            mark = numpy.zeros(now.shape, dtype=bool)
            mark[indices] = True
            touched |= mark
        if not touched.any():
            return
        stored = numpy.asarray(self._view._get_array_data(sync=False)[self._key]).copy()
        stored[touched] = now[touched]
        units = getattr(self, "_units", None)
        if units is not None:
            from ..utilities.unit_aware_array import UnitAwareArray
            value = UnitAwareArray(stored, units=units)
        else:
            value = stored
        self._view._assign(self._key, value, deferred=True)
        self._refresh()


_HELD_SLICE_CLASSES = []


def _held_slice_classes():
    """The held-slice classes, a plain one and one shown with units, made on
    first use (their bases live in the utilities package)."""
    if not _HELD_SLICE_CLASSES:
        from ..utilities import NDArray_With_Callback
        from ..utilities.unit_aware_array import _StoredView

        class _HeldTensorSlice(_HeldSliceMixin, _HeldSliceStore, NDArray_With_Callback):
            pass

        class _HeldStoredTensorSlice(_HeldSliceMixin, _HeldSliceStore, _StoredView):
            pass

        _HELD_SLICE_CLASSES.extend([_HeldTensorSlice, _HeldStoredTensorSlice])
    return tuple(_HELD_SLICE_CLASSES)


def _is_basic_index(key):
    """True for numpy basic indexing (ints, slices, Ellipsis, None), which gives
    a view; False for a list, an index array or a mask (a copy)."""
    keys = key if isinstance(key, tuple) else (key,)
    return all(
        k is Ellipsis or k is None or isinstance(k, slice)
        or (isinstance(k, (int, numpy.integer)) and not isinstance(k, bool))
        for k in keys)


def _storage_owner(array):
    """The object that owns an array's memory, by numpy's ``.base`` chain."""
    while isinstance(array, numpy.ndarray) and array.base is not None:
        array = array.base
    return array


def _read_only_slice(part, whole=None):
    """A slice of a variable's ``.array``.

    With units and references the slice is a converted copy, not a view of
    the stored numbers, so ``v = T.array[:2]; v[...] = q`` changed the copy and
    the write was lost: it is read-only with a hint to write through the
    variable (#1332). A fancy-index slice (a list, an index array, a
    mask) of an array shown as stored (a ``_StoredView``) is numpy's copy, so
    it is read-only too, with its own hint (#1337): it is told from a
    view by whether it shares ``whole``'s storage owner (identity, so a
    zero-size view is still a view). The in-place operators of either return
    a new array, so ``T.array[k] *= 2`` (which Python stores back through the
    variable) works. Anything else is returned as it is: a basic slice of a
    ``_StoredView`` is a view of the data, and every slice of a plain array
    (no units) keeps numpy's semantics, a fancy one a writable copy."""
    from ..utilities.unit_aware_array import (
        UnitAwareArray, _ConvertedSlice, _StoredView, _IndexedCopy)
    if numpy.ndim(part) == 0:
        return part
    if isinstance(part, UnitAwareArray) and not isinstance(part, _StoredView):
        ro = numpy.ndarray.view(part, _ConvertedSlice)
        ro._callbacks = []
        ro.flags.writeable = False
        return ro
    if (isinstance(part, _StoredView) and whole is not None
            and _storage_owner(part) is not _storage_owner(whole)):
        ro = numpy.ndarray.view(part, _IndexedCopy)
        ro._callbacks = []
        ro.flags.writeable = False
        return ro
    return part


def _point_map_verdict(saved_order, source_file):
    """``"match"`` when a variable file's saved point order is the order of the
    topology file a mesh's SF maps from, ``"mismatch"`` when it is not,
    ``"no order"`` when the variable file saves no order (nothing to check it
    by), ``"gone"`` when the source file no longer exists, and
    ``None`` when the source cannot be read (gone, moved, unreadable, or none).
    Rank 0 only: it reads ``source_file``."""
    if saved_order is None:
        return "no order"
    if not source_file:
        return None
    if not os.path.exists(source_file):
        return "gone"
    import h5py
    try:
        with h5py.File(source_file, "r") as source_h5:
            for key in ("topology/order", "topologies/uw_mesh/topology/order",
                        "restart/petsc/topologies/uw_mesh/topology/order",
                        "uw_checkpoint/topologies/uw_mesh/topology/order"):
                if key in source_h5:
                    source_order = source_h5[key][()]
                    break
            else:
                # storage version 3 keeps no topology/order: every DM saved on
                # the topology carries the same point order (dms/<name>/order)
                source_order = None
                for prefix in ("", "restart/petsc/", "uw_checkpoint/"):
                    group = f"{prefix}topologies/uw_mesh/dms"
                    if group in source_h5:
                        for name in source_h5[group]:
                            if f"{group}/{name}/order" in source_h5:
                                source_order = source_h5[f"{group}/{name}/order"][()]
                                break
                    if source_order is not None:
                        break
                if source_order is None:
                    return None
    except OSError:        # unreadable: unknown, decided on every rank after the bcast
        return None
    return "match" if numpy.array_equal(saved_order, source_order) else "mismatch"


def _saved_mesh_file_for(filename):
    """The mesh file written beside a variable file, by name:
    ``<base>.mesh.<index>.h5`` for ``<base>.<variable>.<index>.h5``
    (write_checkpoint) and ``<base>.mesh.<variable>.<index>.h5``
    (write_timestep). None when the name has neither form."""
    import re
    match = re.match(r"^(.*?)\.(?:mesh\.)?[^.]+\.(\d+)\.h5$", os.path.basename(filename))
    if match is None:
        return None
    return os.path.join(os.path.dirname(filename),
                        f"{match.group(1)}.mesh.{match.group(2)}.h5")


def _saved_mesh_digest(mesh_file):
    """The numbering digest of the topology in ``mesh_file``, in its own point
    numbers (``_point_numbering``), or None, on every rank, if it cannot be
    loaded. Collective."""
    from mpi4py import MPI as _MPI
    from ._point_numbering import numbering_digest, file_point_numbers
    digest, failed = None, 0
    try:
        with _short_io_path(mesh_file) as io_filename:
            viewer = PETSc.ViewerHDF5().create(io_filename, "r", comm=PETSc.COMM_WORLD)
            plex = PETSc.DMPlex().create(comm=PETSc.COMM_WORLD)
            plex.setName("uw_mesh")
            viewer.pushFormat(PETSc.Viewer.Format.HDF5_PETSC)
            try:
                sf = plex.topologyLoad(viewer)
                digest = numbering_digest(plex, file_point_numbers(plex, sf))
            finally:
                viewer.popFormat()
                viewer.destroy()
                plex.destroy()
    except Exception:          # sanctioned: unknown, agreed over the ranks below
        failed = 1
    if uw.mpi.comm.allreduce(failed, op=_MPI.MAX):
        return None
    return digest


def _written_here(mesh, filename):
    """Whether ``mesh``, in its present parallel layout, wrote ``filename``, on
    every rank (agreed). Collective."""
    from mpi4py import MPI as _MPI
    written = getattr(mesh, "_petsc_reload_written", None) or {}
    token = written.get(os.path.realpath(filename))
    mine = token is not None and token == mesh._petsc_layout_token()
    # every rank's layout must be the one it wrote with
    return bool(uw.mpi.comm.allreduce(int(mine), op=_MPI.MIN))


def _si_array_in(values, var_units, var=None):
    """``values``, SI numbers of a variable declared in ``var_units``, as a
    UnitAwareArray in those units (a variable with units works in SI without
    reference quantities; #1330). Shown as stored, it is a view whose
    writes mark ``var`` for synchronisation (#1335)."""
    from ..scaling import units as ureg
    from ..utilities.unit_aware_array import UnitAwareArray, _StoredView
    if isinstance(var_units, str):
        var_units = ureg(var_units).units
    si = (1 * var_units).to_base_units().units
    if si == var_units:
        # Shown as stored: the stored numbers themselves, a writable view.
        if var is not None:
            return _a_stored_view(var, values, var_units)
        return _StoredView(values, units=var_units)
    return UnitAwareArray(values, units=si).to(var_units)


def _si_magnitude_of(value, var_units):
    """The SI magnitude of a quantity or unit-aware array assigned to a variable
    with units ``var_units`` in a model without reference quantities (1 km is
    stored as 1000). It is converted to the variable's units first, so a value
    of another dimension is refused (pint's DimensionalityError), as with
    reference quantities."""
    import numpy as np
    from ..scaling import units as ureg
    pint_qty = getattr(value, "_pint_qty", None)
    if pint_qty is None and hasattr(value, "units") and hasattr(value, "magnitude"):
        pint_qty = ureg.Quantity(np.asarray(value), str(value.units))
    if pint_qty is None:
        if hasattr(value, "value"):
            return value.value
        if hasattr(value, "magnitude"):
            return value.magnitude
        return value
    return pint_qty.to(str(var_units)).to_base_units().magnitude


def _as_assigned(value, variable):
    """A value assigned to ``variable.array``, ready for the units pipeline.

    - A variable's array view (``w.array[...] = v.array``) is its numbers as
      displayed, with their units, so it is converted by them: 2 km copies as
      2 km, not as 2 of the stored SI numbers. A view with units is refused
      by a variable without units.
    - Without reference quantities, a plain number written to a variable with
      units is in the variable's declared units, as ``.array`` shows them (3
      written to a km variable reads back 3 km), and is stored as its SI value
      (#1330)."""
    import underworld3 as uw
    units = getattr(variable, "units", None)
    if hasattr(value, "_get_array_data") and hasattr(value, "parent"):
        source_units = getattr(value.parent, "units", None)
        if source_units and not units:
            raise ValueError(
                f"Cannot copy '{value.parent.name}.array', in {source_units}, into "
                f"'{variable.name}', which has no units: there is no telling what "
                f"its values would mean. Give '{variable.name}' units, or assign "
                f"the numbers you mean, e.g. "
                f"'{value.parent.name}.array.to(...).magnitude'.")
        value = value._get_array_data()
    if (units and not uw.get_default_model().has_units()
            and not (hasattr(value, "magnitude") or hasattr(value, "value"))):
        from ..scaling import units as ureg
        value = ureg.Quantity(numpy.asarray(value, dtype=float),
                              str(units)).to_base_units().magnitude
    return value


class _BaseMeshVariable(Stateful, uw_object):
    """
    The MeshVariable class generates a variable supported by a finite element mesh and the
    underlying sympy representation that makes it possible to construct expressions that
    depend on the values of the MeshVariable.

    To set / read nodal values, use the numpy interface via the 'data' property.

    Parameters
    ----------
    varname :
        A text name for this variable. Use an R-string if a latex-expression is used
    mesh :
        The supporting underworld mesh.
    num_components :
        The number of components this variable has.
        For example, scalars will have `num_components=1`,
        while a 2d vector would have `num_components=2`.
    vtype :
        Optional. The underworld variable type for this variable.
        If not defined it will be inferred from `num_components`
        if possible.
    degree :
        The polynomial degree for this variable.
    varsymbol:
        Over-ride the varname with a symbolic form for printing etc (latex). Should be an R-string.

    """

    def __new__(
        cls,
        varname: Union[str, list],
        mesh: "Mesh",
        num_components: Union[int, tuple] = None,
        vtype: Optional["uw.VarType"] = None,
        degree: int = 1,
        continuous: bool = True,
        varsymbol: Union[str, list] = None,
        _register: bool = True,
        units: Optional[str] = None,
        units_backend: Optional[str] = None,
        remesh_policy=None,
    ):
        """
        Create or return existing MeshVariable instance.

        Handles object uniqueness and mesh DM state management.
        """
        if isinstance(varname, list):
            name = varname[0] + R"+ \dots"
        else:
            name = varname

        ## Check if already defined (return existing object)
        clean_name = _clean_name(name)

        if clean_name in mesh.vars.keys():
            existing = mesh.vars[clean_name]
            changes = existing._declaration_changes(
                cls, num_components, vtype, degree, continuous,
                None if isinstance(varname, list) else varsymbol)
            if changes:
                raise ValueError(
                    f"A variable '{existing.name}' already exists on this mesh under the "
                    f"name '{clean_name}', and declaring '{name}' would change its "
                    f"{', '.join(changes)}. Declare it with its own arguments to use it, "
                    f"or give the new variable another name (#1118)."
                )
            return existing

        # NOTE: DM reconstruction is now handled in _setup_ds() - no snapshotting needed here

        # Create new instance
        obj = super().__new__(cls)

        # Store parameters for __init__
        obj._init_params = {
            "varname": name,
            "mesh": mesh,
            "num_components": num_components,
            "vtype": vtype,
            "degree": degree,
            "continuous": continuous,
            "varsymbol": varsymbol,
            "_register": _register,
            "units": units,
            "units_backend": units_backend,
            "remesh_policy": remesh_policy,
        }

        return obj

    def _declaration_changes(self, cls, num_components, vtype, degree, continuous, varsymbol):
        """What a re-declaration under this variable's name asks for differently.

        The variable is identified by its name, so a declaration under the name
        either asks for this variable or is an error. Returns the attributes it
        would change, empty when it asks for what is held. The declared type and
        components are compared as ``_declared_layout`` resolves them, which is
        how the variable was built. Units and the remesh policy are not compared.
        """
        changes = []
        if cls.is_integration_point != self.is_integration_point:
            changes.append("kind (mesh or integration-point variable)")
        if num_components is not None or vtype is not None:
            asked_vtype, asked_shape, _ = _declared_layout(self.mesh, num_components, vtype)
            if asked_vtype != self.vtype:
                changes.append("type")
            elif tuple(numpy.atleast_1d(asked_shape)) != tuple(numpy.atleast_1d(self.shape)):
                changes.append("number of components")
        if degree != self.degree:
            changes.append("degree")
        if bool(continuous) != bool(self.continuous):
            changes.append("continuity")
        if varsymbol is not None and "{" + varsymbol + "}" != self.symbol:
            changes.append("symbol")
        return changes

    @timing.routine_timer_decorator
    def __init__(
        self,
        varname=None,
        mesh=None,
        num_components=None,
        vtype=None,
        degree=1,
        continuous=True,
        varsymbol=None,
        _register=True,
        units=None,
        units_backend=None,
        remesh_policy=None,
    ):
        """
        Initialize MeshVariable (only called for NEW objects).

        Retrieves initialization parameters from __new__ and handles DM reconstruction.
        """
        # Only initialize if this is a new object (not returned existing)
        if hasattr(self, "_initialized"):
            return  # Already initialized

        # Get parameters - either from __new__ (via _init_params) or direct arguments
        if hasattr(self, "_init_params"):
            # Parameters from __new__ method
            params = self._init_params
            varname = params["varname"]
            mesh = params["mesh"]
            num_components = params["num_components"]
            vtype = params["vtype"]
            degree = params["degree"]
            continuous = params["continuous"]
            varsymbol = params["varsymbol"]
            _register = params["_register"]
            units = params["units"]
            units_backend = params["units_backend"]
            remesh_policy = params.get("remesh_policy", remesh_policy)
            # consumed: kept, its strong "mesh" entry pinned the mesh for as
            # long as the variable lived (the variable holds its mesh weakly)
            del self._init_params
        else:
            # Direct initialization (should not happen with __new__ pattern, but for safety)
            pass

        # Variable initialization logic
        import re

        # Variable naming and symbol handling
        if isinstance(varname, list):
            name = varname[0] + " ... "
            symbol = "{" + varname[0] + R"\cdots" + "}"
        else:
            name = varname
            if varsymbol is not None:
                symbol = "{" + varsymbol + "}"
            else:
                symbol = "{" + varname + "}"

        self._lvec = None
        self._gvec = None
        self._data = None

        self._is_accessed = False
        self._available = True  # Make vectors available by default for solver compatibility

        ## Note sympy needs a unique symbol even across different meshes
        ## or it will get confused when it clones objects. We try this: add
        ## a label to the variable that is not rendered - CHECK this works !!!

        self.name = name
        self.symbol = symbol

        # The variable's symbol is told apart from any other by
        # UnderworldFunction's _uw_id: the mesh and this clean name, which is
        # unique on the mesh. Two variables may show the same symbol.

        self.clean_name = re.sub(r"[^a-zA-Z0-9_]", "", name)

        vtype, layout_shape, layout_components = _declared_layout(mesh, num_components, vtype)

        self.vtype = vtype
        self._mesh_ref = weakref.ref(mesh)
        # A variable keeps its mesh alive: a helper may return only the
        # variable. The variable's symbols hold the variable weakly, so caches
        # of those symbols do not pin it, or the mesh.
        self._mesh_owner = mesh
        self.shape = num_components
        self.degree = degree
        self.continuous = continuous

        # Remesh transfer policy (see discretisation/remesh.py). Default
        # REMAP: on a mesh adapt, the value is the old field evaluated at
        # the new node positions — safe for any Eulerian quantity, and
        # safe-by-default for forgotten variables. Operators / the
        # framework can stamp REINIT (recomputed from a source) or CARRY
        # (Lagrangian / operator-managed) on hidden vars they create.
        from underworld3.discretisation.remesh import RemeshPolicy
        if remesh_policy is None:
            self._remesh_policy = RemeshPolicy.REMAP
        elif isinstance(remesh_policy, RemeshPolicy):
            self._remesh_policy = remesh_policy
        else:
            self._remesh_policy = RemeshPolicy(remesh_policy)
        # Set to a weakref of an operator (e.g. a SemiLagrangian DDt)
        # that owns this variable's transfer; the generic per-var pass
        # in remesh_with_field_transfer skips it and the operator's
        # on_remesh hook handles it instead. None = generic pass owns it.
        self._remesh_managed_by = None

        # Store unit metadata for variable and initialize backend
        # Convert string units to pint.Unit using the global uw.units registry
        # This ensures all units use the same registry and can be combined
        if units is not None:
            if isinstance(units, str):
                # Convert string to pint.Unit using uw.units registry
                # uw.units('K') returns a Quantity (1 kelvin), so we extract .units to get the Unit
                self._units = uw.units(units).units
            elif hasattr(units, "dimensionality"):
                # Already a pint.Unit object
                self._units = units
            else:
                # Fallback: store as-is (shouldn't happen)
                self._units = units

            # units_backend parameter is deprecated - Pint is the only supported backend
            if units_backend is not None and units_backend != "pint":
                raise ValueError(
                    f"Unknown units backend: {units_backend}. Only 'pint' is supported."
                )
        else:
            self._units = None

        # Vector and tensor fields are sized by ``cdim``: see _declared_layout.
        self.shape = layout_shape
        if layout_components is not None:
            self.num_components = layout_components

        self._data_container = numpy.empty(self.shape, dtype=object)

        # create associated sympy function
        from underworld3.function import UnderworldFunction

        if vtype == uw.VarType.SCALAR:
            self._sym = sympy.Matrix.zeros(1, 1)
            self._sym[0] = UnderworldFunction(
                self.symbol,
                self,
                vtype,
                0,
                0,
            )(*self.mesh.r)
            self._ijk = self._sym[0]

        elif vtype == uw.VarType.VECTOR:
            # cdim components — embedded-coord vector. Volume meshes
            # have dim==cdim so unchanged; manifold meshes get the
            # extra component(s) the gradient/flux need.
            self._sym = sympy.Matrix.zeros(1, mesh.cdim)
            for comp in range(mesh.cdim):
                self._sym[0, comp] = UnderworldFunction(
                    self.symbol,
                    self,
                    vtype,
                    comp,
                    comp,
                )(*self.mesh.r)

            self._ijk = sympy.vector.matrix_to_vector(self._sym, self.mesh.N)

        elif vtype == uw.VarType.TENSOR:
            # cdim x cdim — embedded-coord rank-2 tensor.
            self._sym = sympy.Matrix.zeros(mesh.cdim, mesh.cdim)

            # Matrix form (any number of components)
            for i in range(mesh.cdim):
                for j in range(mesh.cdim):
                    self._sym[i, j] = UnderworldFunction(
                        self.symbol,
                        self,
                        vtype,
                        (i, j),
                        self._data_layout(i, j),
                    )(*self.mesh.r)

        elif vtype == uw.VarType.SYM_TENSOR:
            # cdim x cdim symmetric.
            self._sym = sympy.Matrix.zeros(mesh.cdim, mesh.cdim)

            # Matrix form (any number of components)
            for i in range(mesh.cdim):
                for j in range(0, mesh.cdim):
                    if j >= i:
                        self._sym[i, j] = UnderworldFunction(
                            self.symbol,
                            self,
                            vtype,
                            (i, j),
                            self._data_layout(i, j),
                        )(*self.mesh.r)

                    else:
                        self._sym[i, j] = self._sym[j, i]

        elif vtype == uw.VarType.MATRIX:
            self._sym = sympy.Matrix.zeros(self.shape[0], self.shape[1])

            # Matrix form (any number of components)
            for i in range(self.shape[0]):
                for j in range(self.shape[1]):
                    self._sym[i, j] = UnderworldFunction(
                        self.symbol,
                        self,
                        vtype,
                        (i, j),
                        self._data_layout(i, j),
                    )(*self.mesh.r)

        # Set up data container
        from collections import namedtuple

        MeshVariable_ij = namedtuple("MeshVariable_ij", ["data", "sym"])

        for i in range(0, self.shape[0]):
            for j in range(0, self.shape[1]):
                self._data_container[i, j] = MeshVariable_ij(
                    data=f"MeshVariable[...].data is only available within mesh.access() context",
                    sym=self.sym[i, j],
                )

        super().__init__()

        self.mesh.vars[self.clean_name] = self
        self._setup_ds()

        # Creation-order id for the synchronised-update collective flush.
        # Variable construction is collective (see the coordinate-cache note
        # below), so this counter advances in lockstep on every rank and the
        # id is a valid cross-rank key. Variable NAMES are not: temporary
        # variables embed rank-local id() values in their names.
        self._collective_flush_id = register_collective_flush(self)

        # BUGFIX(#130): pre-populate the mesh's coordinate cache for this
        # variable's basis. mesh._get_coords_for_basis contains MPI
        # collectives (DMClone, createInterpolation, globalToLocal) that
        # deadlock when triggered lazily from rank-local code paths (e.g.
        # rbf_interpolate inside global_evaluate_nd's per-particle loop):
        # ranks with no exterior points skip the call, while ranks with
        # exterior points enter the collective and wait forever. Variable
        # construction is collective, so filling the cache here ensures all
        # ranks populate it together and subsequent rank-local lookups are
        # cache hits.
        self.mesh._get_coords_for_var(self)

        # Eager canonical-array creation, for the same reason: the first
        # .data access performs collective vec setup (_set_vec), so a lazy
        # first touch from rank-conditional code — e.g. a masked write on
        # one rank inside uw.synchronised_array_update — deadlocks. Create
        # it here, while every rank is constructing together.
        _ = self.data

        # Setup public view of data - using NDArray_With_Callback
        self._array_cache = None  # Will be created lazily when first accessed
        self._data_cache = None  # Will be created lazily when first accessed

        # Register with default model for orchestration (only if _register=True)
        if _register:
            uw.get_default_model()._register_variable(self.name, self)

        # Phase 4: Validate reference quantities if variable has units
        if units is not None:
            from underworld3.utilities.nondimensional import validate_variable_reference_quantities

            model = uw.get_default_model()
            is_valid, warning_msg = validate_variable_reference_quantities(
                self.name, str(units), model
            )

            if not is_valid:
                import warnings

                # Say what the model does with it: a dimension without a
                # reference takes its SI base unit as its scale, so the
                # variable's model unit is the scale below (for K/s, one
                # kelvin per model time unit).
                if model.has_units():
                    try:
                        scale = model.get_scale_for_dimensionality(
                            uw.units(str(units)).dimensionality).to_base_units()
                        what = (f"The dimension without a reference takes its SI base unit as "
                                f"its scale, so one model unit of '{self.name}' is "
                                f"{float(scale.magnitude):.3g} {scale.units:~}; values far from "
                                "it may be poorly conditioned.")
                    except ValueError:
                        what = ("Its scale cannot be formed from the reference quantities.")
                else:
                    what = "Without reference quantities the variable works in SI."
                warnings.warn(
                    f"\n{warning_msg}\n{what}\n",
                    UserWarning,
                    stacklevel=2,
                )

        # NOTE: DM reconstruction is now handled in _setup_ds() when fields already exist
        # The old DM rebuild code here has been removed to avoid double rebuilds
        # _setup_ds() rebuilds the DM when num_existing_fields > 0

        # Mark as initialized
        self._initialized = True

        return

    @property
    def units(self):
        """Return the units associated with this variable."""
        return self._units

    @units.setter
    def units(self, value):
        """Set the units for this variable."""
        self._units = value

    @property
    def has_units(self):
        """Check if this variable has units."""
        return self._units is not None

    @property
    def dimensionality(self):
        """Get the dimensionality of this variable."""
        if not self.has_units:
            return None
        # Use Pint directly to get dimensionality
        from underworld3.scaling import units as ureg
        try:
            quantity = 1.0 * ureg(self._units) if isinstance(self._units, str) else 1.0 * self._units
            return quantity.dimensionality
        except Exception:
            return None

    @property
    def remesh_policy(self):
        """Per-variable transfer policy on a mesh adapt.

        See :class:`underworld3.discretisation.remesh.RemeshPolicy`.
        Default is :attr:`~underworld3.discretisation.remesh.RemeshPolicy.REMAP`
        (the safe Eulerian default — evaluate the old field at the new
        node positions). Set to ``REINIT`` for stateless work-vars
        (gradient/Hessian projection targets, RBF proxies) and ``CARRY``
        only for genuinely Lagrangian fields.
        """
        return self._remesh_policy

    @remesh_policy.setter
    def remesh_policy(self, value):
        from underworld3.discretisation.remesh import RemeshPolicy
        if isinstance(value, RemeshPolicy):
            self._remesh_policy = value
        else:
            self._remesh_policy = RemeshPolicy(value)

    def describe(self, depth=4):
        """What this variable is, as data: its symbol, shape, degree,
        continuity, type and units, and the mesh it lives on."""
        from underworld3.utilities.describe import record
        import sympy
        facts = {
            "symbol": str(getattr(self, "symbol", "")),
            "components": int(getattr(self, "num_components", 1)),
            "shape": str(getattr(self, "shape", "")),
            "degree": int(getattr(self, "degree", 0)),
            "continuous": bool(getattr(self, "continuous", True)),
            "type": getattr(getattr(self, "vtype", None), "name", None),
            "mesh": getattr(getattr(self, "mesh", None), "name", None),
        }
        units = getattr(self, "units", None)
        if units:
            facts["units"] = str(units)
        summary = (f"{facts['type'] or 'field'}, {facts['components']} component(s), "
                   f"P{facts['degree']}{'' if facts['continuous'] else ' discontinuous'}")
        return record("variable", getattr(self, "name", None), summary, facts=facts)

    def clone(self, name, varsymbol):
        """Create a copy of this variable with new name and symbol.

        Creates a new mesh variable with the same mesh, shape, type,
        degree, and continuity as this variable, but with a different
        name and symbolic representation.

        Parameters
        ----------
        name : str
            Name for the new variable.
        varsymbol : str
            LaTeX symbol for the new variable.

        Returns
        -------
        MeshVariable
            New mesh variable with copied structure but independent data.
        """
        # Built through the public factory rather than a bare `MeshVariable`,
        # which is not a name in this module — the clone therefore came back as
        # a NameError for every caller. See issue #498. Going through the
        # factory also returns the same enhanced type the caller started with,
        # so a clone behaves like its original.
        return uw.discretisation.MeshVariable(
            varname=name,
            mesh=self.mesh,
            num_components=self.shape,
            vtype=self.vtype,
            degree=self.degree,
            continuous=self.continuous,
            varsymbol=varsymbol,
        )

    def pack_raw_data_to_petsc(self, data_array, sync=True):
        """
        Pack data array to PETSc using traditional data shape (-1, num_components).
        Direct PETSc access without access() context for backward compatibility.

        Parameters
        ----------
        data_array : numpy.ndarray
            Array data in traditional flat format (-1, num_components)
        sync : bool
            Whether to sync parallel operations (default True)
        """
        import numpy as np

        # Convert to expected shape: (-1, num_components)
        data_array = np.atleast_2d(data_array)
        if data_array.shape[1] != self.num_components:
            raise ValueError(
                f"Data array must have shape (-1, {self.num_components}), got {data_array.shape}"
            )

        # Direct PETSc access (following mesh.access pattern)
        # Ensure vector is available
        self._set_vec(available=True)

        # Mark mesh DM as initialized (replaces old _accessed flag logic)
        self.mesh._dm_initialized = True

        try:
            # Direct assignment to PETSc vec (like mesh.access does at line 1156)
            vec_data = self.vec.array.reshape(-1, self.num_components)
            vec_data[:] = data_array

            # Increment variable state to track changes
            self._increment()

            # Mark mesh local vector as stale so update_lvec() will rebuild it
            self.mesh._stale_lvec = True

            # Sync parallel operations if requested
            if sync:
                # Sync ghost values (following lines 1191-1203 pattern)
                indexset, subdm = self.mesh.dm.createSubDM(self.field_id)
                subdm.localToGlobal(self.vec, self._gvec, addv=False)
                subdm.globalToLocal(self._gvec, self.vec, addv=False)
                indexset.destroy()
                subdm.destroy()

        finally:
            # Keep vector available for future access
            pass

        return

    def pack_uw_data_to_petsc(self, data_array, sync=True):
        """
        Enhanced pack method that directly accesses mesh data without access() context.
        Designed for the new meshVariable.array interface.

        CRITICAL: This is the entry point where dimensional data enters PETSc storage.
        All unit conversion and non-dimensionalization must happen here.

        Parameters
        ----------
        data_array : numpy.ndarray or UWQuantity or UnitAwareArray
            Array data to pack into mesh field. Can have units (will be converted).
        sync : bool
            Whether to sync parallel operations (default True)
        """
        import numpy as np
        import underworld3 as uw
        from ..function.quantities import UWQuantity
        from ..utilities.unit_aware_array import UnitAwareArray

        # STEP 1: Handle unit conversion for incoming data
        # This is CRITICAL for the array setter to work correctly with units
        processed_data = data_array

        # Check if data has units (UWQuantity or UnitAwareArray)
        if isinstance(data_array, (UWQuantity, UnitAwareArray)):
            # Data has units - need to convert and extract magnitude
            model = uw.get_default_model()

            if model.has_units() and hasattr(self, 'units') and self.units is not None:
                # Convert incoming units to variable's units
                from ..scaling import units as ureg

                # Get target units (variable's units)
                target_units = self.units
                if isinstance(target_units, str):
                    target_units = ureg(target_units)

                # Convert data to target units
                if isinstance(data_array, UWQuantity):
                    # UWQuantity: convert and extract magnitude
                    converted = data_array.to(target_units)
                    processed_data = converted.magnitude
                else:
                    # UnitAwareArray: convert and extract array
                    converted = data_array.to(target_units)
                    processed_data = converted.magnitude if hasattr(converted, 'magnitude') else np.asarray(converted)

                # STEP 2: Non-dimensionalize if scaling is active
                # Check if we're in non-dimensional scaling mode
                if uw.is_nondimensional_scaling_active():
                    # Non-dimensionalize the converted value
                    # Create a temporary UWQuantity for non-dimensionalization
                    temp_qty = uw.quantity(processed_data, target_units)
                    processed_data = uw.non_dimensionalise(temp_qty)
            else:
                # No units mode or variable has no units - extract raw magnitude
                if hasattr(data_array, 'magnitude'):
                    processed_data = data_array.magnitude
                else:
                    processed_data = np.asarray(data_array)

        # STEP 3: Pack the processed (potentially non-dimensional) data into PETSc
        shape = self.shape
        data_array_2d = np.atleast_2d(processed_data)

        # Direct PETSc access (following mesh.access pattern)
        # Ensure vector is available
        self._set_vec(available=True)

        # Mark mesh DM as initialized (replaces old _accessed flag logic)
        self.mesh._dm_initialized = True

        try:
            # Get data directly from PETSc vec (like mesh.access does at line 1156)
            flat_data = self.vec.array.reshape(-1, self.num_components)

            # Pack data using same layout as original method
            for i in range(shape[0]):
                for j in range(shape[1]):
                    ij = self._data_layout(i, j)
                    flat_data[:, ij] = data_array_2d[:, i, j]

            # Increment variable state to track changes
            self._increment()

            # Mark mesh local vector as stale so update_lvec() will rebuild it
            self.mesh._stale_lvec = True

            # Sync parallel operations if requested
            if sync:
                # Sync ghost values (following lines 1191-1203 pattern)
                indexset, subdm = self.mesh.dm.createSubDM(self.field_id)
                subdm.localToGlobal(self.vec, self._gvec, addv=False)
                subdm.globalToLocal(self._gvec, self.vec, addv=False)
                indexset.destroy()
                subdm.destroy()

        finally:
            # Clean up
            # Keep vector available for future access
            pass

    def unpack_raw_data_from_petsc(self, squeeze=True, sync=True):
        """
        Unpack data from PETSc in traditional data shape (-1, num_components).
        Direct PETSc access without access() context for backward compatibility.

        Parameters
        ----------
        squeeze : bool
            Whether to remove singleton dimensions (default True)
        sync : bool
            Whether to sync parallel operations (default True)

        Returns
        -------
        numpy.ndarray
            Array data in traditional flat format (-1, num_components)
        """
        import numpy as np

        # Direct PETSc access (following mesh.access pattern at line 1156)
        # Ensure vector is available
        self._set_vec(available=True)

        # Mark mesh DM as initialized (replaces old _accessed flag logic)
        self.mesh._dm_initialized = True

        try:
            # Get data directly from PETSc vec (like mesh.access does)
            result = self.vec.array.reshape(-1, self.num_components).copy()

            # Sync parallel operations if requested
            if sync:
                # Sync ghost values (following lines 1191-1203 pattern)
                indexset, subdm = self.mesh.dm.createSubDM(self.field_id)
                subdm.localToGlobal(self.vec, self._gvec, addv=False)
                subdm.globalToLocal(self._gvec, self.vec, addv=False)
                indexset.destroy()
                subdm.destroy()

        finally:
            # Clean up
            # Keep vector available for future access
            pass

        if squeeze:
            return result.squeeze()
        else:
            return result

    def unpack_uw_data_from_petsc(self, squeeze=True, sync=True):
        """
        Enhanced unpack method that directly accesses mesh data without access() context.
        Designed for the new meshVariable.array interface.

        Parameters
        ----------
        squeeze : bool
            Whether to remove singleton dimensions (default True)
        sync : bool
            Whether to sync parallel operations (default True)

        Returns
        -------
        numpy.ndarray
            Array data in correct shape for the variable
        """
        import numpy as np

        shape = self.shape

        # Direct PETSc access (following mesh.access pattern at line 1156)
        # Ensure vector is available
        self._set_vec(available=True)

        # Mark mesh DM as initialized (replaces old _accessed flag logic)
        self.mesh._dm_initialized = True

        try:
            # Get data directly from PETSc vec (like mesh.access does)
            flat_data = self.vec.array.reshape(-1, self.num_components)
            points = flat_data.shape[0]
            data_array_3d = np.empty(shape=(points, *shape), dtype=flat_data.dtype)

            # Unpack data using same layout as original method
            for i in range(shape[0]):
                for j in range(shape[1]):
                    ij = self._data_layout(i, j)
                    data_array_3d[:, i, j] = flat_data[:, ij]

            # Sync parallel operations if requested
            if sync:
                # Sync ghost values (following lines 1191-1203 pattern)
                indexset, subdm = self.mesh.dm.createSubDM(self.field_id)
                subdm.localToGlobal(self.vec, self._gvec, addv=False)
                subdm.globalToLocal(self._gvec, self.vec, addv=False)
                indexset.destroy()
                subdm.destroy()

        finally:
            # Clean up
            # Keep vector available for future access
            pass

        if squeeze:
            return data_array_3d.squeeze()
        else:
            return data_array_3d

    def _get_kdtree(self):
        """
        Return a cached KDTree for this variable's DOF locations.
        Rebuilds automatically if the parent mesh has deformed.
        """
        # Use non-dimensional coordinates for internal caching (avoids UnitAwareArray overhead)
        if (
            not hasattr(self, "_kdtree")
            or self._kdtree is None
            or getattr(self, "_kdtree_geometry_version", -1) != self.mesh._geometry_version
        ):
            self._kdtree = uw.kdtree.KDTree(self.coords_nd)
            self._kdtree_geometry_version = self.mesh._geometry_version

        return self._kdtree

    def rbf_interpolate(self, new_coords, nnn=None, p=1, verbose=False,
                        order=0, monotone=False):
        """Interpolate variable data to new coordinates using RBF.

        Uses inverse distance weighting with k-nearest neighbors to
        interpolate values from mesh nodes to arbitrary coordinates.

        The default ``order=0`` is deliberate and differs from the swarm proxy
        path: this method is the RBF rung of the point-location fallback ladder
        in :func:`underworld3.function.evaluate`, whose documented contract is
        that it is *bounded*. Inverse-distance weights are a convex combination
        and so cannot overshoot; ``order=1`` weights can. Pass ``order=1``
        explicitly where linear exactness matters more than boundedness.

        Parameters
        ----------
        new_coords : numpy.ndarray
            Target coordinates of shape ``(n_points, dim)``.
        nnn : int, optional
            Number of nearest neighbours (default: 4 for 3D, 3 for 2D).
        p : float, optional
            Power parameter for inverse distance weighting on the actual
            distance (default: 1, i.e. inverse distance).
        verbose : bool, optional
            Print progress information.
        order : int, optional
            Polynomial reproduction order, 0 (default, bounded) or 1
            (constants and linears exact; requires ``nnn >= dim + 2``).
        monotone : bool or str, optional
            Bound each value to the min/max of its own stencil.

        Returns
        -------
        numpy.ndarray
            Interpolated values at new coordinates.
        """
        # An inverse-distance mapping is quite robust here ... as long
        # as long we take care of the case where some nodes coincide (likely if used mesh2mesh)

        import numpy as np

        if nnn == None:
            if self.mesh.dim == 3:
                nnn = 4
            else:
                nnn = 3

        D = self.data.copy()

        # A rank owning no cells owns no DOFs either, so there is nothing to
        # interpolate FROM: the kd-tree below would be built over an empty
        # point cloud and the stencil gather would index an empty array
        # (issue #405). Return the correctly-shaped zeros — this is a purely
        # rank-local path, so returning early takes no collective with it.
        # (The equivalent SwarmVariable path guards the same way.)
        if D.shape[0] == 0:
            return np.zeros((np.asarray(new_coords).shape[0], D.shape[1]))

        if verbose and uw.mpi.rank == 0:
            print("Building K-D tree", flush=True)

        # Use cached KDTree for interpolation
        kdt = self._get_kdtree()
        values = kdt.rbf_interpolator_local(
            new_coords, D, nnn, p=p, verbose=verbose, order=order, monotone=monotone
        )

        return values

    @timing.routine_timer_decorator
    def save(
        self,
        filename: str,
        name: Optional[str] = None,
        index: Optional[int] = None,
    ):
        """
        Append variable data to the specified mesh hdf5
        data file. The file must already exist.

        Parameters
        ----------
        filename :
            The filename of the mesh checkpoint file. It
            must already exist.
        name :
            Textual name for dataset. In particular, this
            will be used for XDMF generation. If not
            provided, the variable name will be used.
        index :
            Not currently supported. An optional index which
            might correspond to the timestep (for example).
        """

        # Keep vector available for future access
        pass

        # Ensure global vector is up-to-date before writing.
        self._sync_lvec_to_gvec()

        with _short_io_path(filename) as io_filename:
            viewer = PETSc.ViewerHDF5().create(io_filename, "a", comm=PETSc.COMM_WORLD)
            if index:
                raise RuntimeError("Recording `index` not currently supported")
                ## JM:To enable timestep recording, the following needs to be called.
                ## I'm unsure if the corresponding xdmf functionality is enabled via
                ## the PETSc xdmf script.
                # PetscViewerHDF5PushTimestepping(cviewer)
                # viewer.setTimestep(index)

            if name:
                oldname = self._gvec.getName()
                self._gvec.setName(name)
            viewer(self._gvec)
            if name:
                self._gvec.setName(oldname)
            viewer.destroy()

        ## Add variable unit metadata to the file
        import h5py, json

        # Use preferred selective_ranks pattern for unit metadata
        with uw.selective_ranks(0) as should_execute:
            if should_execute:
                # Context manager: an exception mid-block must not leak the
                # handle (a live handle keeps the HDF5 lock held).
                with h5py.File(filename, "a") as f:
                    # Create or get metadata group
                    if "metadata" not in f:
                        g = f.create_group("metadata")
                    else:
                        g = f["metadata"]

                    # Add variable unit metadata
                    var_metadata = {
                        "units": str(self.units) if hasattr(self, "units") and self.units else None,
                        "dimensionality": (
                            str(self.dimensionality) if hasattr(self, "dimensionality") else None
                        ),
                        "units_backend": "pint" if self.has_units else None,
                        "num_components": self.num_components,
                        "variable_type": str(self.vtype),
                        "variable_name": self.name,
                    }

                    g.attrs[f"variable_{self.clean_name}_units"] = json.dumps(var_metadata)

        # Same quiescence contract as Swarm.save (issue #330): every rank
        # waits for rank 0's metadata append, so an immediate reopen
        # (read_timestep after write_timestep) cannot hit HDF5 file locking.
        uw.mpi.barrier()

        lvec = self.mesh.dm.getCoordinates()

    # ToDo: rename to vertex_checkpoint (or similar)
    @timing.routine_timer_decorator
    @uw.collective_operation
    def write(
        self,
        filename: str,
    ):
        """
        Write variable data to the specified mesh hdf5
        data file. The file will be over-written.

        Note: This is a low-level method intended to be called by wrapper
        functions such as ``mesh.write_timestep()`` which handle output paths,
        optional XDMF generation, optional PETSc reload metadata, and
        multi-variable coordination. Prefer using ``mesh.write_timestep()`` for
        mesh-variable output.

        Note: This is a COLLECTIVE operation - all MPI ranks must call it.

        Parameters
        ----------
        filename :
            The filename of the mesh checkpoint file
        """

        # Keep vector available for future access
        pass

        # Variable coordinates - let's put those in the file to
        # make it a standalone "swarm"

        dmold = self.mesh.dm.getCoordinateDM()
        dmold.createDS()
        dmnew = dmold.clone()

        options = PETSc.Options()
        options["coordinterp_petscspace_degree"] = self.degree
        options["coordinterp_petscdualspace_lagrange_continuity"] = self.continuous
        options["coordinterp_petscdualspace_lagrange_node_endpoints"] = False

        dmfe = PETSc.FE().createDefault(
            self.mesh.dim,
            self.mesh.cdim,
            self.mesh.isSimplex,
            self.mesh.qdegree,
            "coordinterp_",
            PETSc.COMM_SELF,
        )

        dmnew.setField(0, dmfe)
        dmnew.createDS()

        lvec = dmnew.getLocalVec()
        gvec = dmnew.getGlobalVec()

        # Frame contract (#269): the remap dataset stores MODEL-frame
        # (non-dimensional) coordinates — the same frame as the mesh-file
        # geometry and as a reading session's ``coords_nd``, independent of
        # the units state of either session. ``.coords`` is frame-dependent
        # (dimensional under an active units model) and baked a
        # session-dependent frame into the file, which made
        # ``read_timestep`` silently mis-match in any other session.
        lvec.array[...] = numpy.asarray(self.coords_nd).reshape(-1)[...]
        dmnew.localToGlobal(lvec, gvec, addv=False)
        gvec.setName("coordinates")

        # Ensure global vector is up-to-date before writing.
        self._sync_lvec_to_gvec()

        with _short_io_path(filename) as io_filename:
            viewer = PETSc.ViewerHDF5().create(io_filename, "w", comm=PETSc.COMM_WORLD)
            viewer(self._gvec)
            viewer(gvec)

            dmnew.restoreGlobalVec(gvec)
            dmnew.restoreLocalVec(lvec)

            uw.mpi.barrier()
            viewer.destroy()
        dmfe.destroy()

        ## Add variable unit metadata to standalone file
        import h5py, json

        # Use preferred selective_ranks pattern for unit metadata
        with uw.selective_ranks(0) as should_execute:
            if should_execute:
                f = h5py.File(filename, "a")

                # Add variable metadata to standalone file
                var_metadata = {
                    "units": str(self.units) if hasattr(self, "units") and self.units else None,
                    "dimensionality": (
                        str(self.dimensionality) if hasattr(self, "dimensionality") else None
                    ),
                    "units_backend": "pint" if self.has_units else None,
                    "coordinate_units": (
                        str(self.mesh.coordinate_units)
                        if hasattr(self.mesh, "coordinate_units")
                        else None
                    ),
                    "mesh_type": type(self.mesh).__name__,
                    "variable_name": self.name,
                    "num_components": self.num_components,
                    "variable_type": str(self.vtype),
                }

                # Store as root-level attribute for standalone files
                f.attrs["variable_metadata"] = json.dumps(var_metadata)
                f.close()

        return

    def _live_coincident_count(self):
        """Coordinates carrying more than one DOF, summed over ranks.

        A fallback measure only. It undercounts badly in parallel: the
        partitioner routinely puts the two sides of a cut node on
        DIFFERENT ranks, and neither rank then sees a duplicate (measured
        at np=2: 15 coincident groups in serial, 0 seen rank-locally).
        The authoritative test is on the saved cloud — see
        :meth:`_saved_cloud_stats`.
        """
        import numpy as np

        coords = np.asarray(self.coords_nd)
        if coords.shape[0]:
            _, counts = np.unique(coords, axis=0, return_counts=True)
            local = int((counts > 1).sum())
        else:
            local = 0
        return uw.mpi.comm.allreduce(local)

    @staticmethod
    def _saved_cloud_stats(data_file, cdim):
        """``(rows, duplicated_coordinates)`` of the file's saved cloud.

        This is the question that actually decides whether a
        nearest-neighbour remap is well posed: the file is a global
        object, so one rank-0 read answers it for every rank, whatever
        the live partition did with the two sides of a cut.
        """
        import h5py
        import numpy as np

        stats = (0, 0)
        if uw.mpi.rank == 0:
            try:
                with h5py.File(data_file, "r") as h5f:
                    saved = h5f["fields"]["coordinates"][()].reshape(-1, cdim)
                _, counts = np.unique(saved, axis=0, return_counts=True)
                stats = (int(saved.shape[0]), int((counts > 1).sum()))
            except (OSError, KeyError):
                stats = (0, 0)
        return uw.mpi.comm.bcast(stats, root=0)

    @staticmethod
    def _petsc_payload_name(data_file, data_name):
        """The DM group in ``data_file`` holding ``data_name``'s section.

        ``None`` when the file was written without ``petsc_reload=True``.
        """
        # TODO(BUG): the writer puts the native payload under
        # /restart/petsc/topologies (Mesh._write_petsc_reload_file, since
        # 36c01399) while this looks for a top-level "topologies" group, so a
        # payload written with petsc_reload=True is never found and a split
        # mesh's read_timestep refuses (tests/test_0864_split_checkpoint_
        # roundtrip.py::test_roundtrip_keeps_the_two_sides_distinct fails on
        # feature/tidal-shell too). Found 2026-10-18; not fixed on this branch.
        import h5py

        found = None
        if uw.mpi.rank == 0:
            try:
                with h5py.File(data_file, "r") as h5f:
                    # The payload sat at the file root before #756 and under
                    # /restart/petsc after it. Look in both: this is only an
                    # existence check, and a file written by either version
                    # has to stay readable. Checking one place is what
                    # regressed #640 -- the writer still emits the per-field
                    # section and its vector, just one group deeper.
                    for group in ("topologies", "restart/petsc/topologies"):
                        topologies = h5f.get(group)
                        for topology in (topologies or {}):
                            dms = topologies[topology].get("dms")
                            if dms is not None and data_name in dms:
                                found = data_name
                                break
                        if found is not None:
                            break
            except (OSError, KeyError):
                found = None
        return uw.mpi.comm.bcast(found, root=0)

    def _guard_coincident_dofs(self, data_file, data_name, is_v1_1,
                               verbose=False):
        """Refuse a coordinate remap that cannot resolve a cut (#640)."""
        if is_v1_1:
            saved_rows, self._n_coincident = 0, self._live_coincident_count()
        else:
            saved_rows, self._n_coincident = self._saved_cloud_stats(
                data_file, self.mesh.cdim)
        if self._n_coincident == 0:
            return

        if self._lvec is None:
            self._set_vec(available=True)
        live_rows = self._gvec.getSize() // self.num_components
        # Look for the section in either format. `_petsc_payload_name` is a
        # structural lookup (topologies/*/dms/<name>) and does not care which
        # wrapper the file uses, and `read_timestep` calls
        # `_read_native_payload` on a v1.1 file straight after this guard --
        # so treating v1.1 as payload-free refused the very files the native
        # path was about to read correctly (#640 regressed by #756).
        payload = self._petsc_payload_name(data_file, data_name)

        # v1.1 shares one compact geometry across the fields (#756), so there
        # is no per-field saved cloud to count and `saved_rows` is 0 above by
        # construction; the row comparison only means something for a legacy
        # file. The payload carries the section, which is what resolves the
        # cut, so in v1.1 its presence is the whole test.
        if payload is not None and (is_v1_1 or saved_rows == live_rows):
            return  # `_read_native_payload` will take it

        raise RuntimeError(
            f"read_timestep: the saved field '{data_name}' holds "
            f"{self._n_coincident} coordinates carrying more than one DOF "
            "(a split fault duplicates a node on each side of the cut), "
            "and this file cannot resolve which side is which — a "
            "nearest-neighbour remap would hand both sides the same "
            "value and smear the slip discontinuity into the first "
            "element ring (#640).\n"
            + (
                "The file carries no PETSc-native payload: re-write it "
                "with Mesh.write_timestep(..., petsc_reload=True)."
                if payload is None else
                f"The saved field has {saved_rows} DOFs and this "
                f"variable has {live_rows}, so the native payload does "
                "not apply — a cross-mesh remap cannot disambiguate a "
                "cut, and the source and target splits must match."
            )
            + "\nPass allow_ambiguous_duplicates=True to force the old "
            "behaviour: valid for far-field quantities only, never for "
            "anything sampled near a fault."
        )

    def _read_native_payload(self, data_file, data_name, verbose=False):
        """Load through the section when the coordinates cannot decide.

        Returns ``True`` when the read was served here.
        """
        if getattr(self, "_n_coincident", 0) == 0:
            return False
        if verbose and uw.mpi.rank == 0:
            print(
                f"read_timestep: {self._n_coincident} coincident DOF "
                "coordinates (a cut mesh) — reading through the PETSc "
                "section instead of the coordinate remap",
                flush=True,
            )
        self.read_checkpoint(data_file, data_name=data_name)
        return True

    @timing.routine_timer_decorator
    def read_timestep(
        self,
        data_filename,
        data_name,
        index,
        outputPath="",
        verbose=False,
        allow_ambiguous_duplicates=False,
    ):
        """
        Read a mesh variable from ``Mesh.write_timestep()`` output. Standard
        nodal fields use coordinate-remap interpolation. Compact simplex DG1
        fields use their exact element-corner representation: complete cells
        are matched by geometry and the local affine polynomial is evaluated
        at the live DG1 nodes. The latter supports MPI repartitioning without
        averaging the discontinuous traces at shared vertices.

        This is the flexible remap reader. It is distinct from
        ``read_checkpoint()``, which loads PETSc DMPlex section/vector metadata
        for PETSc-native same-mesh reload.

        Parallel-safe and memory-bounded. Two transient swarms route the
        work without ever holding the full file on more than one rank:

          1. **Source swarm** — rank 0 reads the file; saved
             ``(coord, value)`` pairs migrate to whichever rank owns the
             centroid-domain of each location.

          2. **Query swarm** — each rank inserts *its own* live DOF
             coordinates. They migrate using the same centroid logic, so
             a live DOF and a saved point at the same coordinate land on
             the same rank regardless of how PETSc partitioned the DM.
             Each rank then runs a rank-local KDTree against the saved
             data it received, and the interpolated values migrate back to
             the live DOF's home rank.

        Per-rank memory is bounded by ``file_size / n_ranks`` rather than
        ``file_size`` per rank.

        **Split (``add_fault``) meshes.** A cut duplicates nodes at exactly
        the same coordinate, one copy per side, so nearest-neighbour
        matching cannot tell the two sides apart and would hand both the
        same saved value — smearing the slip discontinuity into the first
        element ring (#640). When coincident DOFs are present this method
        therefore uses the PETSc-native payload instead, which carries the
        section and restores the sides exactly; write it with
        ``Mesh.write_timestep(..., petsc_reload=True)``. If the file has no
        such payload, or the saved and live DOF counts differ (a genuine
        cross-mesh remap, which no coordinate can disambiguate at a cut),
        the read raises rather than return a quietly wrong field. Pass
        ``allow_ambiguous_duplicates=True`` to force the old
        nearest-neighbour behaviour anyway — valid only for far-field
        quantities, never for anything sampled near a fault.
        """

        # Format dispatch: ``data_filename`` may be either the
        # ``write_timestep`` filename base (in which case we reconstruct the
        # per-variable file path the usual way) or a v1.1 snapshot wrapper path
        # produced by
        # ``model.save_state(file=…)``. The format-detection logic is
        # hidden from the user — same call, both formats.
        import h5py
        import numpy as np
        from underworld3.checkpoint.disk_snapshot import (
            is_snapshot_wrapper as _is_snapshot_wrapper,
            extract_var_via_bridge as _extract_var_via_bridge,
        )

        output_base_name = os.path.join(outputPath, data_filename)
        legacy_file = output_base_name + f".mesh.{data_name}.{index:05}.h5"

        is_v1_1 = (
            os.path.isfile(data_filename)
            and not data_filename.endswith(
                f".mesh.{data_name}.{index:05}.h5"
            )
            and _is_snapshot_wrapper(data_filename)
        )

        if is_v1_1:
            data_file = data_filename
        else:
            data_file = legacy_file
            if not os.path.isfile(os.path.abspath(data_file)):
                raise RuntimeError(
                    f"{os.path.abspath(data_file)} does not exist"
                )

        # ---- #640: a cut makes the coordinate remap ambiguous ----
        # A split mesh carries duplicated nodes at exactly the same
        # coordinate, one per side of the fault. ``nnn=1`` cannot choose
        # between them, so BOTH sides receive whichever saved point the
        # tree returned first and part of the slip jump is smeared into
        # the first element ring (measured on a 2-D fault box: every
        # coincident group collapsed onto one value; near-fault stress
        # came back ~200x the in-memory answer). The PETSc-native payload
        # stores the section, so it restores the two sides exactly.
        if not allow_ambiguous_duplicates:
            self._guard_coincident_dofs(data_file, data_name, is_v1_1,
                                        verbose=verbose)
            if self._read_native_payload(data_file, data_name,
                                         verbose=verbose):
                return

        # ``self.num_components`` is correct for SCALAR (1), VECTOR (dim),
        # TENSOR (dim**2) and SYM_TENSOR (dim*(dim+1)/2). ``self.shape[1]``
        # would silently drop components for tensor types because shape is
        # ``(N, dim, dim)`` and ``[1]`` returns just ``dim``.
        n_components = self.num_components
        cdim = self.mesh.cdim

        if not is_v1_1:
            # Rank 0 alone reads the file. A file written with
            # create_xdmf=False holds no fields/ group, and rank 0 raised
            # KeyError while the others waited in the bcast (#1310). What
            # it found is shared first; a PETSc-native payload, if the file has
            # one, is then read through read_checkpoint, and otherwise every
            # rank raises the same error.
            has_field, representation = False, None
            if uw.mpi.rank == 0:
                with h5py.File(data_file, "r") as h5f:
                    has_field = f"fields/{data_name}" in h5f
                    if has_field:
                        representation = h5f[f"fields/{data_name}"].attrs.get(
                            "representation"
                        )
                        if isinstance(representation, bytes):
                            representation = representation.decode()
            has_field, representation = uw.mpi.comm.bcast(
                (has_field, representation), root=0)
            if not has_field:
                if self._petsc_payload_name(data_file, data_name) is not None:
                    return self.read_checkpoint(data_file, data_name=data_name)
                raise RuntimeError(
                    f"read_timestep: {data_file} holds no field {data_name!r} "
                    f"(no fields/{data_name}) and no PETSc reload payload for it. "
                    f"Write it with create_xdmf=True for read_timestep, or with "
                    f"petsc_reload=True for read_checkpoint.")
            if representation == "dg1_corner_nodal":
                return self._read_dg1_corner_timestep(
                    data_file,
                    data_name,
                    verbose=verbose,
                )

        # ---- Phase 1: source swarm carries saved (coord, value) pairs ----
        source_swarm = uw.swarm.Swarm(self.mesh)
        saved = uw.swarm.SwarmVariable(
            "_read_timestep_saved",
            source_swarm,
            vtype=uw.VarType.MATRIX,
            size=(1, n_components),
            dtype=float,
            _proxy=False,
            varsymbol=r"\cal{S}",
        )

        if uw.mpi.rank == 0:
            if verbose:
                print(
                    f"Reading data file {data_file} "
                    f"(format: {'v1.1 snapshot' if is_v1_1 else 'legacy timestep'})",
                    flush=True,
                )
            if is_v1_1:
                X_src, D_src = _extract_var_via_bridge(data_file, data_name)
                X_src = X_src.reshape(-1, cdim)
                D_src = D_src.reshape(-1, n_components)
            else:
                with h5py.File(data_file, "r") as h5f:
                    coordinate_dataset = h5f["fields"]["coordinates"]
                    field_dataset = h5f["fields"][data_name]
                    X_src = coordinate_dataset[()].reshape(-1, cdim)
                    D_src = field_dataset[()].reshape(-1, n_components)
                    storage_frame = field_dataset.attrs.get(
                        "storage_frame", h5f.attrs.get("storage_frame")
                    )
                    if isinstance(storage_frame, bytes):
                        storage_frame = storage_frame.decode()
                    if storage_frame == "physical":
                        X_src = _physical_dataset_model_values(coordinate_dataset).reshape(-1, cdim)
                        D_src = _physical_dataset_model_values(field_dataset).reshape(-1, n_components)
        else:
            X_src = np.empty((0, cdim), dtype=np.float64)
            D_src = np.empty((0, n_components), dtype=np.float64)

        src_size_before = max(source_swarm.dm.getLocalSize(), 0)
        source_swarm.add_particles_with_global_coordinates(X_src, migrate=False)
        source_swarm._invalidate_canonical_data()
        saved.array[src_size_before:, 0, :] = D_src[:, :]
        # Deterministic centroid-distance routing: nearest rank-centroid
        # owns the point. Both swarms (source + query below) use the same
        # rule, so a saved point at coord X and a live-DOF query at the
        # same X always land on the same rank — exact match restored.
        # ``Swarm.migrate``'s ``points_in_domain`` test isn't enough on its
        # own: at partition boundaries it can return True on multiple ranks
        # (vertex DOFs are shared) and source/query end up apart.
        source_swarm._route_by_nearest_centroid()

        landed_X = source_swarm._particle_coordinates.array[...].reshape(-1, cdim)
        landed_D = saved.array[:, 0, :]

        # ---- Phase 2: query swarm round-trips live DOFs to source rank ----
        # Model-frame query to match the file's model-frame coordinates —
        # the frame contract stated on ``write`` (#269). ``.coords`` is
        # frame-dependent (dimensional under an active units model) and
        # silently mis-matched whenever the writing and reading sessions
        # differed in units state.
        query_coords = np.asarray(self.coords_nd)
        n_query_local = query_coords.shape[0]

        # Frame guard (#269): a checkpoint from the older writer under an
        # active units model stores DIMENSIONAL coordinates instead of the
        # model frame; nearest-neighbour matching across that scale
        # mismatch returns a silently wrong, near-constant field. Compare
        # the two clouds' extents and refuse loudly instead. (Collective:
        # extents are reduced on every rank, so all ranks raise together.)
        from mpi4py import MPI

        file_diag = 0.0
        if uw.mpi.rank == 0 and X_src.shape[0] > 0:
            file_diag = float(np.linalg.norm(X_src.max(axis=0) - X_src.min(axis=0)))
        file_diag = uw.mpi.comm.bcast(file_diag, root=0)

        if n_query_local > 0:
            local_min = np.ascontiguousarray(query_coords.min(axis=0), dtype=np.float64)
            local_max = np.ascontiguousarray(query_coords.max(axis=0), dtype=np.float64)
        else:
            local_min = np.full(cdim, np.inf)
            local_max = np.full(cdim, -np.inf)
        q_min = np.empty(cdim, dtype=np.float64)
        q_max = np.empty(cdim, dtype=np.float64)
        uw.mpi.comm.Allreduce(local_min, q_min, op=MPI.MIN)
        uw.mpi.comm.Allreduce(local_max, q_max, op=MPI.MAX)
        query_diag = float(np.linalg.norm(q_max - q_min))

        if file_diag > 0.0 and query_diag > 0.0:
            scale_ratio = file_diag / query_diag
            if scale_ratio > 10.0 or scale_ratio < 0.1:
                raise RuntimeError(
                    f"read_timestep: the saved coordinate cloud extent "
                    f"({file_diag:.4g}) and the live DOF extent ({query_diag:.4g}) "
                    f"differ by x{scale_ratio:.3g} — the coordinate frames do not "
                    "match, and a nearest-neighbour remap would return silently "
                    "wrong values. This usually means the checkpoint was written "
                    "by an older writer with an active units model (dimensional "
                    "coordinates in 'fields/coordinates'; issue #269). Re-write "
                    "the checkpoint with current code, or read the raw dataset "
                    "directly from the HDF5 file ('fields/<name>')."
                )
        original_index = np.arange(n_query_local).reshape(-1, 1, 1)

        query_swarm = uw.swarm.Swarm(self.mesh)
        origin_rank = uw.swarm.SwarmVariable(
            "rank", query_swarm,
            vtype=uw.VarType.SCALAR, dtype=int, _proxy=False,
            varsymbol=r"\cal{R}_o",
        )
        origin_index_var = uw.swarm.SwarmVariable(
            "index", query_swarm,
            vtype=uw.VarType.SCALAR, dtype=int, _proxy=False,
            varsymbol=r"\cal{I}",
        )
        result = uw.swarm.SwarmVariable(
            "_read_timestep_result", query_swarm,
            vtype=uw.VarType.MATRIX, size=(1, n_components),
            dtype=float, _proxy=False, varsymbol=r"\cal{D}",
        )

        q_size_before = max(query_swarm.dm.getLocalSize(), 0)
        query_swarm.add_particles_with_global_coordinates(query_coords, migrate=False)
        query_swarm._invalidate_canonical_data()
        origin_rank.array[q_size_before:, 0, 0] = uw.mpi.rank
        origin_index_var.array[q_size_before:, 0, 0] = original_index[:, 0, 0]

        # Forward: live DOF coords go to the rank whose centroid is
        # closest — same deterministic rule as the source swarm above.
        query_swarm._route_by_nearest_centroid()

        local_query = query_swarm._particle_coordinates.array[...].reshape(-1, cdim)

        if landed_X.shape[0] > 0 and local_query.shape[0] > 0:
            kdt = uw.kdtree.KDTree(landed_X)
            # ``nnn=1`` — exact match for round-trip reads, sensible
            # nearest-neighbour fallback for cross-mesh reads.
            result.array[:, 0, :] = kdt.rbf_interpolator_local(
                local_query, landed_D, nnn=1, verbose=verbose
            )
        elif local_query.shape[0] > 0:
            # No saved data landed on this rank — leave query payload zero
            # and warn; callers can detect via a missing-rank pattern.
            if verbose:
                print(
                    f"[rank {uw.mpi.rank}] read_timestep: no saved points landed; "
                    f"queries from this rank will receive zeros",
                    flush=True,
                )

        # Reverse: stamp the destination rank from origin_rank and use the
        # bare DMSwarm migrate to send each query particle back home.
        query_swarm._rank_var.array[...] = origin_rank.array[...]
        query_swarm.dm.migrate(remove_sent_points=True)
        uw.mpi.barrier()
        query_swarm._invalidate_canonical_data()

        # Reorder by original_index and write into self.data
        idx = origin_index_var.array[:, 0, 0]
        out = np.zeros((n_query_local, n_components), dtype=np.float64)
        out[idx, :] = result.array[:, 0, :]
        self.data[...] = out

        # `self.data` is a view into the per-variable local PETSc vector
        # (`_lvec`). Three follow-ups are required so the load is visible
        # to anything reading the *mesh-level* vector:
        #
        # 1. Push the per-var local data into the per-var global vector
        #    so other callers of `_gvec` see it.
        # 2. Destroy the cached mesh-level lvec (and mark stale) so that
        #    ``mesh.update_lvec()`` reconstructs it from scratch. Without
        #    this, the existing mesh._lvec retains its pre-load contents
        #    in any slot whose owning variable wasn't reloaded — and
        #    even the freshly-loaded slots can be corrupted by subtle
        #    ordering bugs in update_lvec's zip(self.vars.values(),
        #    isets, dms) loop.
        # 3. Mark the mesh-level lvec stale so update_lvec actually
        #    rebuilds.
        self._sync_lvec_to_gvec()
        if self.mesh._lvec is not None:
            self.mesh._lvec.destroy()
            self.mesh._lvec = None
        self.mesh._stale_lvec = True

        return

    def _read_dg1_corner_timestep(self, data_file, data_name, verbose=False):
        """Reload one exact simplex DG1 field from disconnected corner values.

        A coordinate-only nearest-neighbour lookup cannot distinguish the
        separate traces of cells meeting at one vertex. This reader routes
        complete source and destination cells by centroid, matches their full
        corner geometry, and evaluates each source cell's affine polynomial at
        the live variable's native DG1 nodes. The cell match remains exact when
        the same mesh is repartitioned across a different MPI rank count.
        """
        import h5py
        import numpy as np
        from mpi4py import MPI

        mesh = self.mesh
        dim = mesh.dim
        corner_count = dim + 1
        n_components = self.num_components
        if (
            self.continuous
            or self.degree != 1
            or not mesh.isSimplex
            or dim not in (2, 3)
            or mesh.cdim != dim
        ):
            raise RuntimeError(
                "dg1_corner_nodal data require a discontinuous degree-one "
                "variable on a full-dimensional triangle or tetrahedron mesh"
            )

        if uw.mpi.rank == 0:
            with h5py.File(data_file, "r") as field_handle:
                field = field_handle[f"fields/{data_name}"]
                values = _physical_dataset_model_values(field).reshape(-1, n_components)
                mesh_file = field_handle.attrs.get("dg1_mesh_file")
                geometry_path = field_handle.attrs.get(
                    "dg1_geometry_path", "/viz/dg1"
                )
            for name, value in (
                ("mesh file", mesh_file),
                ("geometry path", geometry_path),
            ):
                if isinstance(value, bytes):
                    if name == "mesh file":
                        mesh_file = value.decode()
                    else:
                        geometry_path = value.decode()
            if not mesh_file:
                raise RuntimeError(
                    f"{data_file} does not identify its shared DG1 mesh geometry"
                )
            mesh_path = os.path.join(os.path.dirname(data_file), mesh_file)
            with h5py.File(mesh_path, "r") as mesh_handle:
                coordinates_dataset = mesh_handle[
                    f"{geometry_path.strip('/')}/coordinates"
                ]
                coordinates = _physical_dataset_model_values(coordinates_dataset).reshape(-1, dim)
                cells = mesh_handle[f"{geometry_path.strip('/')}/cells"][()].reshape(
                    -1, corner_count
                )
            source_corners = coordinates[cells]
            source_values = values[cells]
            source_centroids = np.round(source_corners.mean(axis=1), decimals=12)
        else:
            source_corners = np.empty((0, corner_count, dim), dtype=np.float64)
            source_values = np.empty(
                (0, corner_count, n_components), dtype=np.float64
            )
            source_centroids = np.empty((0, dim), dtype=np.float64)

        source_swarm = uw.swarm.Swarm(mesh)
        saved_corners = uw.swarm.SwarmVariable(
            "_dg1_source_corners",
            source_swarm,
            vtype=uw.VarType.MATRIX,
            size=(1, corner_count * dim),
            dtype=float,
            _proxy=False,
            varsymbol=r"\cal{C}_s",
        )
        saved_values = uw.swarm.SwarmVariable(
            "_dg1_source_values",
            source_swarm,
            vtype=uw.VarType.MATRIX,
            size=(1, corner_count * n_components),
            dtype=float,
            _proxy=False,
            varsymbol=r"\cal{V}_s",
        )
        source_before = max(source_swarm.dm.getLocalSize(), 0)
        source_swarm.add_particles_with_global_coordinates(
            source_centroids, migrate=False
        )
        source_swarm._invalidate_canonical_data()
        saved_corners.array[source_before:, 0, :] = source_corners.reshape(
            -1, corner_count * dim
        )
        saved_values.array[source_before:, 0, :] = source_values.reshape(
            -1, corner_count * n_components
        )
        source_swarm._route_by_nearest_centroid()

        landed_corners = np.asarray(saved_corners.array)[:, 0, :].reshape(
            -1, corner_count, dim
        )
        landed_values = np.asarray(saved_values.array)[:, 0, :].reshape(
            -1, corner_count, n_components
        )

        cell_start, cell_end = mesh.dm.getHeightStratum(0)
        owned = np.ones(cell_end - cell_start, dtype=bool)
        if mesh.dm.comm.getSize() > 1:
            _, leaves, remote = mesh.dm.getPointSF().getGraph()
            if leaves is None:
                leaves = np.arange(len(remote))
            leaves = np.asarray(leaves)
            owned[leaves[(leaves >= cell_start) & (leaves < cell_end)] - cell_start] = (
                False
            )
        native_rows = mesh._cell_node_indices(1, False).reshape(-1, corner_count)[owned]
        vertex_rows = mesh._cell_node_indices(1, True).reshape(-1, corner_count)[owned]
        target_nodes = np.asarray(self.coords_nd)[native_rows]
        target_corners = mesh._get_coords_for_basis(1, True)[vertex_rows]
        target_centroids = np.round(target_corners.mean(axis=1), decimals=12)
        n_owned = len(native_rows)

        query_swarm = uw.swarm.Swarm(mesh)
        origin_rank = uw.swarm.SwarmVariable(
            "_dg1_origin_rank",
            query_swarm,
            vtype=uw.VarType.SCALAR,
            dtype=int,
            _proxy=False,
            varsymbol=r"\cal{R}_d",
        )
        origin_index = uw.swarm.SwarmVariable(
            "_dg1_origin_index",
            query_swarm,
            vtype=uw.VarType.SCALAR,
            dtype=int,
            _proxy=False,
            varsymbol=r"\cal{I}_d",
        )
        query_nodes = uw.swarm.SwarmVariable(
            "_dg1_query_nodes",
            query_swarm,
            vtype=uw.VarType.MATRIX,
            size=(1, corner_count * dim),
            dtype=float,
            _proxy=False,
            varsymbol=r"\cal{X}_d",
        )
        query_corners = uw.swarm.SwarmVariable(
            "_dg1_query_corners",
            query_swarm,
            vtype=uw.VarType.MATRIX,
            size=(1, corner_count * dim),
            dtype=float,
            _proxy=False,
            varsymbol=r"\cal{C}_d",
        )
        result = uw.swarm.SwarmVariable(
            "_dg1_result",
            query_swarm,
            vtype=uw.VarType.MATRIX,
            size=(1, corner_count * n_components),
            dtype=float,
            _proxy=False,
            varsymbol=r"\cal{D}_d",
        )
        query_before = max(query_swarm.dm.getLocalSize(), 0)
        query_swarm.add_particles_with_global_coordinates(
            target_centroids, migrate=False
        )
        query_swarm._invalidate_canonical_data()
        origin_rank.array[query_before:, 0, 0] = uw.mpi.rank
        origin_index.array[query_before:, 0, 0] = np.arange(n_owned)
        query_nodes.array[query_before:, 0, :] = target_nodes.reshape(
            -1, corner_count * dim
        )
        query_corners.array[query_before:, 0, :] = target_corners.reshape(
            -1, corner_count * dim
        )
        query_swarm._route_by_nearest_centroid()

        def cell_key(corners):
            rounded = np.round(np.asarray(corners), decimals=12)
            order = np.lexsort(
                tuple(rounded[:, axis] for axis in range(dim - 1, -1, -1))
            )
            return tuple(rounded[order].reshape(-1))

        source_by_cell = {}
        duplicate_source = 0
        for source_index, corners in enumerate(landed_corners):
            key = cell_key(corners)
            if key in source_by_cell:
                duplicate_source += 1
            source_by_cell[key] = source_index

        local_query_nodes = np.asarray(query_nodes.array)[:, 0, :].reshape(
            -1, corner_count, dim
        )
        local_query_corners = np.asarray(query_corners.array)[:, 0, :].reshape(
            -1, corner_count, dim
        )
        missing = 0
        for query_index, (query_cell_corners, nodes) in enumerate(
            zip(local_query_corners, local_query_nodes, strict=True)
        ):
            key = cell_key(query_cell_corners)
            matched_index = source_by_cell.get(key)
            if matched_index is None:
                missing += 1
                continue
            corners = landed_corners[matched_index]
            coefficients = landed_values[matched_index]
            matrix = (corners[1:] - corners[:1]).T
            local = np.linalg.solve(matrix, (nodes - corners[:1]).T).T
            weights = np.column_stack((1.0 - local.sum(axis=1), local))
            result.array[query_index, 0, :] = (weights @ coefficients).reshape(-1)

        failures = uw.mpi.comm.allreduce(missing + duplicate_source, op=MPI.SUM)
        if failures:
            raise RuntimeError(
                "DG1 corner reload could not match every destination cell to "
                "one source cell. The cell-aware path supports identical mesh "
                "geometry across arbitrary MPI repartitioning."
            )

        query_swarm._rank_var.array[...] = origin_rank.array[...]
        query_swarm.dm.migrate(remove_sent_points=True)
        uw.mpi.barrier()
        query_swarm._invalidate_canonical_data()

        returned_indices = origin_index.array[:, 0, 0].astype(int)
        returned = np.asarray(result.array)[:, 0, :].reshape(
            -1, corner_count, n_components
        )
        cell_values = np.empty((n_owned, corner_count, n_components))
        cell_values[returned_indices] = returned
        self.data[...] = 0.0
        self.data[native_rows.reshape(-1), :] = cell_values.reshape(
            -1, n_components
        )

        indexset, subdm = mesh.dm.createSubDM(self.field_id)
        subdm.localToGlobal(self._lvec, self._gvec, addv=False)
        subdm.globalToLocal(self._gvec, self._lvec, addv=False)
        indexset.destroy()
        subdm.destroy()
        if mesh._lvec is not None:
            mesh._lvec.destroy()
            mesh._lvec = None
        mesh._stale_lvec = True
        if verbose and uw.mpi.rank == 0:
            print(
                f"Reloaded DG1 field {data_name!r} from exact corner-nodal data",
                flush=True,
            )
        return

    @timing.routine_timer_decorator
    def load_from_h5_plex_vector(
        self,
        filename: str,
        data_name: Optional[str] = None,
    ):
        """Load this variable from a PETSc reload file: ``read_checkpoint``.

        It loaded the stored vector as it stood, which is this field only in
        the layout that wrote it, and in vector order only for a continuous
        field: on a rebuilt or fresh mesh, at any np for a file written in
        parallel, and for a discontinuous field at every np, it was the wrong
        field, silently (#1310). ``read_checkpoint`` maps the points, or
        reads the writing mesh's own layout back, or refuses.
        """
        return self.read_checkpoint(filename, data_name=data_name)

    @timing.routine_timer_decorator
    @uw.collective_operation
    def read_checkpoint(
        self,
        filename: str,
        data_name: Optional[str] = None,
        same_layout: bool = False,
    ):
        """Load this mesh variable from PETSc reload output.

        By default, DMPlex section/global-vector data are restored through the
        topology migration SF, so a mesh reconstructed from its checkpoint may
        have a different parallel DOF ordering. With ``same_layout=True``, the
        existing PETSc variable vector is loaded directly into the original
        layout. Both paths read the same stored values; no duplicate checkpoint
        vector is required.

        This method does not use the coordinate/KDTree remapping provided by
        ``read_timestep()``. New output should be written with
        ``Mesh.write_timestep(..., petsc_reload=True)``; legacy
        ``Mesh.write_checkpoint()`` files are also supported by the default
        DMPlex path.
        """

        if data_name is None:
            data_name = self.clean_name

        if self._lvec is None:
            self._set_vec(available=True)

        # The default path maps the file's points onto this mesh's through the
        # topology SF that loading the mesh's own file returned. A mesh built
        # from a DMPlex object (SphericalManifold, a mesh handed a DM) has
        # none, and the path failed inside sectionLoad (a TypeError on
        # development; a segfault when found, #870). Refused here, with the two
        # routes that do apply to it. (read_timestep, the coordinate remap, is
        # not one on a manifold yet: it sizes coordinates by mesh.dim, #870.)
        if not same_layout and self.mesh.sf is None:
            raise RuntimeError(
                f"read_checkpoint({filename!r}): mesh '{self.mesh.name}' was built "
                f"from a DMPlex object, not loaded from a mesh file, so it has no "
                f"topology SF mapping a checkpoint's points onto its own. Pass "
                f"same_layout=True if this mesh, in this parallel layout, wrote the "
                f"file; or rebuild the mesh from its checkpoint "
                f"(uw.discretisation.Mesh('<name>.mesh.<index>.h5')) and read into "
                f"a variable on that.")
        import h5py

        open_error = None
        if uw.mpi.rank == 0:
            try:
                checkpoint_h5 = h5py.File(filename, "r")
            except OSError as err:     # rank 0 alone: agreed just below
                kind = ("FileNotFoundError" if isinstance(err, FileNotFoundError)
                        or not os.path.exists(filename) else
                        "PermissionError" if isinstance(err, PermissionError) else "OSError")
                open_error = (kind, f"{type(err).__name__}: {err}")
        open_error = uw.mpi.comm.bcast(open_error, root=0)
        if open_error is not None:
            # the type the user's except clause expects, on every rank
            kind = {"FileNotFoundError": FileNotFoundError,
                    "PermissionError": PermissionError}.get(open_error[0], OSError)
            raise kind(f"read_checkpoint: cannot open {filename!r} ({open_error[1]})")
        if uw.mpi.rank == 0:
            with checkpoint_h5:
                if "restart/petsc/topologies" in checkpoint_h5:
                    checkpoint_group = "/restart/petsc"
                elif "uw_checkpoint/topologies" in checkpoint_h5:
                    checkpoint_group = "/uw_checkpoint"
                else:
                    checkpoint_group = None

                if f"restart/petsc/{data_name}" in checkpoint_h5:
                    direct_vector_group = "/restart/petsc"
                elif f"uw_checkpoint/{data_name}" in checkpoint_h5:
                    direct_vector_group = "/uw_checkpoint"
                else:
                    direct_vector_group = None
                saved_order = None
                # grouped (/restart/petsc, /uw_checkpoint), or at the file root:
                # reload files written before 2026-09-18 keep their topologies
                # there (review of #1310)
                prefix = (f"{checkpoint_group.strip('/')}/" if checkpoint_group else "")
                for key in (f"{prefix}topologies/uw_mesh/dms/uw_mesh/order",
                            "topologies/uw_mesh/dms/uw_mesh/order"):
                    if key in checkpoint_h5:
                        saved_order = checkpoint_h5[key][()]
                        break
                from ._point_numbering import ATTRIBUTE as _NUMBERING
                file_digest = checkpoint_h5.attrs.get(_NUMBERING)
            if isinstance(file_digest, bytes):
                file_digest = file_digest.decode()
            point_map = _point_map_verdict(saved_order, getattr(self.mesh, "_sf_source_file", None))
            # a file written before #1477 has no digest; the mesh file written
            # with it stands in if it is there and in the same layout
            legacy_mesh_file = None
            if file_digest is None:
                candidate = _saved_mesh_file_for(filename)
                if (candidate and os.path.exists(candidate)
                        and _point_map_verdict(saved_order, candidate) == "match"):
                    legacy_mesh_file = candidate
        else:
            checkpoint_group = None
            direct_vector_group = None
            point_map = None
            file_digest = None
            legacy_mesh_file = None
        checkpoint_group = uw.mpi.comm.bcast(checkpoint_group, root=0)
        direct_vector_group = uw.mpi.comm.bcast(direct_vector_group, root=0)
        point_map = uw.mpi.comm.bcast(point_map, root=0)
        file_digest = uw.mpi.comm.bcast(file_digest, root=0)
        legacy_mesh_file = uw.mpi.comm.bcast(legacy_mesh_file, root=0)

        # The default path maps the file's points through the mesh's topology SF,
        # which maps from the file the mesh was loaded from. That holds only when
        # the variable was written on that topology (a mesh rebuilt from the
        # checkpoint). The mesh that wrote the file was loaded from another (the
        # gmsh cache), whose points are numbered differently from np 2 on: the
        # read then gave the wrong field, silently (#1310). The file's saved
        # point order is compared with the source's; on a mismatch the mesh that
        # wrote the file, unchanged since, reads it back in its own layout, and
        # any other mesh is refused.
        # When the map cannot be checked (the source gone, moved or unreadable;
        # a file that saves no point order) it is unverified, at any np: a file
        # written at np 3 and read at np 1 is numbered for another layout. Only
        # the writing mesh's own layout is trusted then, as on a mismatch.
        unverified = point_map in (None, "gone", "no order")
        saved_mesh = _saved_mesh_file_for(filename) or "<name>.mesh.<index>.h5"
        if not same_layout and (point_map == "mismatch" or unverified):
            if _written_here(self.mesh, filename):
                same_layout = True
            else:
                source = getattr(self.mesh, "_sf_source_file", None)
                why = {
                    "mismatch": ("its points are numbered for another topology "
                                 f"than the one mesh '{self.mesh.name}' was loaded "
                                 f"from ({source})"),
                    "gone": ("the file mesh '{0}' was loaded from ({1}) has gone "
                             "(moved or deleted), so its point numbering cannot be "
                             "checked against it").format(self.mesh.name, source),
                    "no order": ("the file saves no point order, so its numbering "
                                 "cannot be checked against the file mesh "
                                 f"'{self.mesh.name}' was loaded from"),
                }.get(point_map, "its point numbering cannot be checked against "
                      f"the file mesh '{self.mesh.name}' was loaded from")
                if point_map == "gone":
                    raise RuntimeError(
                        f"read_checkpoint({filename!r}): restore {source}, or "
                        f"rebuild the mesh from it at its new location "
                        f"(uw.discretisation.Mesh('<new path>')) and read into a "
                        f"variable on that. This mesh was loaded from that file, "
                        f"which has gone (moved or deleted); without it "
                        f"this file's point numbering cannot be checked, and the "
                        f"read could give the wrong field.")
                raise RuntimeError(
                    f"read_checkpoint({filename!r}): {why}, so the point map may "
                    f"not apply and the read could give the wrong field. Rebuild "
                    f"the mesh from the mesh file saved with the checkpoint "
                    f"(uw.discretisation.Mesh({saved_mesh!r})) and read "
                    f"into a variable on that; or, if the file holds fields/ "
                    f"(written with create_xdmf=True), read it with read_timestep "
                    f"(the coordinate remap); or pass same_layout=True if this "
                    f"mesh, in this parallel layout, wrote the file.")
        grouped_checkpoint = checkpoint_group is not None
        legacy_direct_vector = direct_vector_group is not None

        if same_layout and not (grouped_checkpoint or legacy_direct_vector):
            raise RuntimeError(
                f"{filename} has no direct checkpoint vector for {data_name!r}. "
                "Reload it with same_layout=False."
            )

        # The point map, or the direct read, puts each stored value on the point
        # with the same number. That is the point it was written on only if the
        # two meshes number their points alike, and the same point counts do
        # not make it so: the same geometry built by another route (another
        # gmsh version, the cells or their vertices in another order) numbers
        # its edges, faces and cells differently, and values of degree 2 or
        # more, and discontinuous ones (DG1 too), landed on the wrong points
        # with no error (#1477). Every field is checked, P1 included. The file's digest of the
        # writing mesh's numbering is compared with this mesh's, in the file's
        # point numbers (the direct read: in this mesh's own). A file written
        # before has none: the mesh file written with it stands in where it is
        # there, in the same layout; otherwise the read goes ahead with a
        # warning, since most such files are read onto the mesh that wrote them.
        if file_digest is None and legacy_mesh_file is not None:
            file_digest = _saved_mesh_digest(legacy_mesh_file)
        if file_digest is not None:
            this_digest = self.mesh._numbering_digest("own" if same_layout else "file")
            if this_digest != file_digest:
                if same_layout:
                    raise _NumberingMismatch(
                        f"read_checkpoint({filename!r}, same_layout=True): the "
                        f"points of mesh '{self.mesh.name}' are numbered "
                        f"differently from those of the mesh that wrote the file "
                        f"(another partition, or the same geometry built by "
                        f"another route), so the stored "
                        f"vector would land on the wrong points. Rebuild the mesh "
                        f"from the mesh file saved with the checkpoint "
                        f"(uw.discretisation.Mesh({saved_mesh!r})) and read into a "
                        f"variable on that, with same_layout=False.")
                raise _NumberingMismatch(
                    f"read_checkpoint({filename!r}): its points are numbered for "
                    f"another mesh than '{self.mesh.name}'. The point counts agree "
                    f"but the edges, faces or cells are numbered differently (the "
                    f"same geometry built by another route: another gmsh version, "
                    f"or the cells or their vertices listed in another order), so "
                    f"values would land on the wrong points. Rebuild the mesh from "
                    f"the mesh file saved with the checkpoint "
                    f"(uw.discretisation.Mesh({saved_mesh!r})) and read into a "
                    f"variable on that; or, if the file holds fields/ (written "
                    f"with create_xdmf=True), read it with read_timestep (the "
                    f"coordinate remap).")
        elif not _written_here(self.mesh, filename):
            # given on rank 0, raised on every rank together if a warnings
            # filter makes it an error: rank 0 alone leaving the read left the
            # others waiting in its next collective
            problem, error = None, RuntimeError
            if uw.mpi.rank == 0:
                import warnings
                try:
                    warnings.warn(
                        f"read_checkpoint({filename!r}): the file was written before "
                        f"checkpoints recorded their mesh's numbering, and the mesh file "
                        f"written with it ({saved_mesh}) is not there in the same layout, "
                        f"so its numbering cannot be checked. If mesh '{self.mesh.name}' "
                        f"was built by another route than the mesh that wrote the file, "
                        f"values on edges and faces may land on the wrong ones; rebuilding "
                        f"the mesh from the mesh file saved with the checkpoint avoids "
                        f"that.", UserWarning, stacklevel=2)
                except Exception as err:
                    problem, error = str(err), type(err)
            uw.mpi.collective_raise(problem, error=error)

        indexset, subdm = self.mesh.dm.createSubDM(self.field_id)
        sectiondm = self.mesh.dm.clone()
        with _short_io_path(filename) as io_filename:
            viewer = PETSc.ViewerHDF5().create(io_filename, "r", comm=PETSc.COMM_WORLD)
            viewer.pushFormat(PETSc.Viewer.Format.HDF5_PETSC)
            if grouped_checkpoint and not same_layout:
                viewer.pushGroup(checkpoint_group)

            old_mesh_name = self.mesh.dm.getName()
            old_lvec_name = self._lvec.getName()
            old_vec_name = self._gvec.getName()

            try:
                self.mesh.dm.setName("uw_mesh")
                subdm.setName(data_name)
                sectiondm.setName(data_name)
                self._lvec.setName(data_name)
                self._gvec.setName(data_name)

                if same_layout:
                    vector_group = (
                        f"{checkpoint_group}/topologies/uw_mesh/dms/{data_name}/"
                        f"vecs/{data_name}"
                        if grouped_checkpoint
                        else direct_vector_group
                    )
                    # A DM-associated Vec ignores the viewer group and redirects
                    # HDF5 I/O through /fields. A plain Vec reads the requested
                    # restart dataset when /fields is intentionally absent.
                    checkpoint_vec = PETSc.Vec().createMPI(
                        (self._gvec.getLocalSize(), PETSc.DECIDE),
                        comm=PETSc.COMM_WORLD,
                    )
                    checkpoint_vec.setName(data_name)
                    viewer.pushGroup(vector_group)
                    checkpoint_vec.load(viewer)
                    viewer.popGroup()
                    self._gvec.array[...] = checkpoint_vec.array_r
                    subdm.globalToLocal(self._gvec, self._lvec, addv=False)
                    checkpoint_vec.destroy()
                else:
                    global_sf, local_sf = self.mesh.dm.sectionLoad(
                        viewer, sectiondm, self.mesh.sf
                    )
                    loaded_gvec = sectiondm.createGlobalVec()
                    loaded_gvec.setName(data_name)
                    self.mesh.dm.globalVectorLoad(
                        viewer, sectiondm, global_sf, loaded_gvec
                    )
                    loaded_lvec = sectiondm.createLocalVec()
                    sectiondm.globalToLocal(loaded_gvec, loaded_lvec, addv=False)

                    source_section = sectiondm.getSection()
                    target_section = subdm.getSection()
                    source_array = loaded_lvec.array_r
                    target_array = self._lvec.array
                    p_start, p_end = target_section.getChart()

                    for point in range(p_start, p_end):
                        target_dof = target_section.getDof(point)
                        if target_dof == 0:
                            continue

                        source_dof = source_section.getDof(point)
                        if source_dof < target_dof:
                            raise RuntimeError(
                                f"Checkpoint section has {source_dof} dofs for point "
                                f"{point}, but target variable requires {target_dof}."
                            )

                        source_offset = source_section.getOffset(point)
                        target_offset = target_section.getOffset(point)
                        target_array[target_offset : target_offset + target_dof] = (
                            source_array[source_offset : source_offset + target_dof]
                        )

                    loaded_lvec.destroy()
                    loaded_gvec.destroy()
                    if global_sf is not None:
                        global_sf.destroy()
                    if local_sf is not None:
                        local_sf.destroy()
                    self._sync_lvec_to_gvec()
            finally:
                self._lvec.setName(old_lvec_name)
                self._gvec.setName(old_vec_name)
                if old_mesh_name is not None:
                    self.mesh.dm.setName(old_mesh_name)
                if grouped_checkpoint and not same_layout:
                    viewer.popGroup()
                viewer.popFormat()
                viewer.destroy()
                sectiondm.destroy()
                indexset.destroy()
                subdm.destroy()

        # The mesh-wide auxiliary vector packs every registered field and may
        # still contain values from before this reload. Force the next residual
        # assembly to rebuild it from the restored per-variable vectors.
        self.mesh._stale_lvec = True

        return

    @property
    def fn(self) -> sympy.Basic:
        """
        The handle to the (i,j,k) spatial view of this variable if it exists (deprecated)
        """
        return self._ijk

    @property
    def ijk(self) -> sympy.Basic:
        """
        The handle to the (i,j,k) spatial view of this variable if it exists
        """
        return self._ijk

    @property
    def sym(self) -> sympy.Basic:
        """
        Symbolic representation for use in equations and expressions.

        Returns the SymPy Matrix representation of this variable, which can
        be used in constitutive models, boundary conditions, and PDE definitions.
        The symbolic form is used during equation assembly and JIT compilation.

        Returns
        -------
        sympy.Matrix
            Symbolic matrix with shape depending on variable type:
            - Scalar: (1, 1)
            - Vector: (dim, 1)
            - Tensor: (dim, dim)

        Notes
        -----
        - Unit scaling is applied during ``unwrap()``, not when accessing ``.sym``
        - For arithmetic operations, variables support direct use without ``.sym``
          (e.g., ``density * velocity`` works directly)

        Examples
        --------
        >>> # Use in constitutive model
        >>> stokes.constitutive_model.viscosity = viscosity.sym[0, 0]
        >>> # Use in boundary condition
        >>> solver.add_dirichlet_bc(temperature.sym[0, 0], "Top")
        >>> # Direct arithmetic (no .sym needed)
        >>> momentum = density * velocity  # Works directly

        See Also
        --------
        sym_1d : Flattened symbolic representation (Voigt notation for tensors).
        array : Numerical data access with unit handling.
        """
        # Note: Scaling is applied during unwrap(), not here
        return self._sym

    @property
    def sym_1d(self) -> sympy.Basic:
        """
        The handle to a flattened version of the sympy.Matrix view of this variable.
        Assume components are stored in the same order that sympy iterates entries in
        a matrix except for the symmetric tensor case where we store in a Voigt form
        """

        if self.vtype != uw.VarType.SYM_TENSOR:
            return self._sym.reshape(1, len(self._sym))
        else:
            # Voigt order of a tensor with one index per EMBEDDING dimension
            if self.mesh.cdim == 2:
                return sympy.Matrix(
                    [
                        self._sym[0, 0],
                        self._sym[1, 1],
                        self._sym[0, 1],
                    ]
                ).T
            else:
                return sympy.Matrix(
                    [
                        self._sym[0, 0],
                        self._sym[1, 1],
                        self._sym[2, 2],
                        self._sym[0, 1],
                        self._sym[0, 2],
                        self._sym[1, 2],
                    ]
                ).T

    def _data_layout(self, i, j=None):
        # mapping; vectors and tensors carry one component per EMBEDDING
        # dimension (cdim), which is what sizes the layout on a manifold mesh

        if self.vtype == uw.VarType.SCALAR:
            return 0
        if self.vtype == uw.VarType.VECTOR:
            if i < 0 or j < 0:
                return self.mesh.cdim
            else:
                if j is None:
                    return i
                elif i == 0:
                    return j
                else:
                    raise IndexError(f"Vectors have shape {self.mesh.cdim} or {(1, self.mesh.cdim)} ")
        if self.vtype == uw.VarType.TENSOR:
            if self.mesh.cdim == 2:
                if i < 0 or j < 0:
                    return 4
                else:
                    return ((0, 1), (2, 3))[i][j]
            else:
                if i < 0 or j < 0:
                    return 9
                else:
                    return ((0, 1, 2), (3, 4, 5), (6, 7, 8))[i][j]

        if self.vtype == uw.VarType.SYM_TENSOR:
            if self.mesh.cdim == 2:
                if i < 0 or j < 0:
                    return 3
                else:
                    return ((0, 2), (2, 1))[i][j]
            else:
                if i < 0 or j < 0:
                    return 6
                else:
                    return ((0, 3, 4), (3, 1, 5), (4, 5, 2))[i][j]

        if self.vtype == uw.VarType.MATRIX:
            if i < 0 or j < 0:
                return self.shape[0] * self.shape[1]
            else:
                return i + j * self.shape[0]

    # Discretisation hooks. Subclasses with a different element (the
    # integration-point variable) override these three; everything else in
    # the class works from the PETSc field they produce.
    is_integration_point = False

    @property
    def _basis_key(self):
        """Key for the mesh's per-basis coordinate cache."""
        return (self.mesh.isSimplex, self.degree, self.continuous)

    def _create_petsc_fe(self, dim, prefix):
        """The PetscFE this variable's field is built on (Lagrange by default)."""
        return PETSc.FE().createDefault(
            dim,
            self.num_components,
            self.mesh.isSimplex,
            self.mesh.qdegree,
            prefix,
            PETSc.COMM_SELF,
        )

    def _setup_ds(self):
        options = PETSc.Options()
        name0 = "VAR"  # self.clean_name ## Filling up the options database
        options.setValue(f"{name0}_petscspace_degree", self.degree)
        options.setValue(f"{name0}_petscdualspace_lagrange_continuity", self.continuous)
        options.setValue(
            f"{name0}_petscdualspace_lagrange_node_endpoints", False
        )  # only active if discontinuous

        dim = self.mesh.dm.getDimension()
        petsc_fe = self._create_petsc_fe(dim, name0 + "_")

        # Check if this is the first field or if we need to rebuild the DM
        # (needed to ensure Section is properly synchronized with field list)
        num_existing_fields = self.mesh.dm.getNumFields()

        if num_existing_fields > 0:
            # DM already has fields - need to rebuild to sync Section
            # This follows the pattern from __init__ (lines 353-383)
            dm_old = self.mesh.dm
            dm_new = dm_old.clone()

            # Copy existing fields to new DM
            dm_old.copyFields(dm_new)

            # Add our new field to the new DM
            field_id = dm_new.getNumFields()
            dm_new.addField(petsc_fe)
            field, _ = dm_new.getField(field_id)
            field.setName(self.clean_name)

            # Create DS on new DM (this builds a fresh Section with all fields)
            dm_new.createDS()

            # CRITICAL FIX: Transfer data from old vectors to new DM
            # When we rebuild the DM, existing variables' vectors must be recreated
            # from the new DM, but we need to preserve their data

            # Save old variable data, then RELEASE (not destroy) the old
            # vectors. petsc4py's ``destroy()`` zeroes the handle of the very
            # wrapper object a user may still hold (``var.vec`` returns the
            # same wrapper), turning a later call on it into a NULL-handle
            # dereference — a hard SIGSEGV on an optimized PETSc (issue #492).
            # Dropping our reference instead lets PETSc refcounting free the
            # Vec with its last holder: same memory behaviour when nobody
            # else holds it, a stale-but-valid handle when someone does.
            var_data_backup = {}
            for var in self.mesh.vars.values():
                if var._lvec is not None:
                    var_data_backup[var.clean_name] = var._lvec.array.copy()
                    var._lvec = None
                if var._gvec is not None:
                    var._gvec = None

            # Release the mesh's combined local vector the same way; it is
            # rebuilt from the new DM on the next update_lvec().
            if self.mesh._lvec is not None:
                self.mesh._lvec = None
                self.mesh._stale_lvec = True

            # Swap in the rebuilt DM. The old DM is deliberately NOT
            # destroyed (issue #492): ``mesh.dm`` is a plain attribute, so a
            # user-captured handle is the SAME wrapper object — an eager
            # destroy blinds it (handle -> 0, SIGSEGV on next use) and frees
            # the C object while numpy views of the old vectors still alias
            # its pages (the delayed heap-corruption crash on Linux CI).
            # Dropping the reference is leak-free: solver-side holders are
            # clones, so the old DM's last reference is normally this one and
            # it is collected immediately; measured RSS over repeated
            # rebuild+solve cycles is identical with and without the destroy.
            self.mesh.dm = dm_new
            self.mesh.dm_hierarchy[-1] = dm_new

            # Invalidate DMInterpolation cache since DM structure changed
            self.mesh._topology_version += 1
            self.mesh._dminterpolation_cache.invalidate_all("DM rebuilt - new variable added")

            # Restore data to variables (this will create new vectors from new DM)
            for var in self.mesh.vars.values():
                if var.clean_name in var_data_backup:
                    # _set_vec will create new vectors from the new DM
                    var._set_vec(available=True)
                    # Eagerly invalidate cached data/array views. The .data
                    # property also self-validates via _lvec identity check,
                    # but clearing here guarantees UW3 never hands back a view
                    # of the released vectors (matches _on_mesh_adapted).
                    if hasattr(var, '_canonical_data'):
                        var._canonical_data = None
                    var._data_cache = None
                    var._array_cache = None
                    # Restore the data
                    var._lvec.array[...] = var_data_backup[var.clean_name]

            self.field_id = field_id

            # The released DM and vectors are, in parallel, put on petsc4py's
            # deferred-destroy list, which only a collective cleanup empties; a
            # run on one fixed mesh that keeps adding variables never reached
            # one (#868). Every rank rebuilds here, so the call is collective.
            # It destroys only wrappers already collected, so a handle a user
            # still holds is untouched (#492). No Python gc.collect(): the
            # released objects are freed by reference count as they are
            # dropped, and a collection on every new variable cost ~90 ms
            # each, serially too. In serial nothing is deferred.
            comm = dm_new.getComm()
            if comm.getSize() > 1:
                PETSc.garbage_cleanup(comm)
        else:
            # First field - normal fast path
            self.field_id = self.mesh.dm.getNumFields()
            self.mesh.dm.addField(petsc_fe)
            field, _ = self.mesh.dm.getField(self.field_id)
            field.setName(self.clean_name)
            self.mesh.dm.createDS()

        return

    def _set_vec(self, available):
        if self._lvec == None:
            indexset, subdm = self.mesh.dm.createSubDM(self.field_id)

            self._lvec = subdm.createLocalVector()
            self._lvec.zeroEntries()  # not sure if required, but to be sure.
            self._gvec = subdm.createGlobalVector()
            self._gvec.setName(self.clean_name)  # This is set for checkpointing.
            self._gvec.zeroEntries()

        self._available = available

    def _replace_from_adapted_mesh(self, temp_var, adapted_mesh):
        """
        Replace internal storage after mesh adaptation.

        Called by mesh.remesh() to update this variable's internal PETSc
        structures after the mesh's discretization has changed. The data
        has already been interpolated to temp_var; this method copies that
        data into this variable's updated storage.

        Parameters
        ----------
        temp_var : MeshVariable
            A temporary variable on the adapted mesh containing the
            interpolated data for this variable.
        adapted_mesh : Mesh
            The mesh object (same object, but with updated internal DM).

        Notes
        -----
        This is an internal method called by mesh.remesh(). Users should
        not need to call this directly.

        After this method returns, all user references to this variable
        remain valid and contain the interpolated data on the adapted mesh.
        """
        # Destroy old PETSc vectors
        if self._lvec is not None:
            self._lvec.destroy()
            self._lvec = None
        if self._gvec is not None:
            self._gvec.destroy()
            self._gvec = None

        # The mesh reference is still valid (same object, updated internals)
        # But we need to find/create our field on the new DM

        # Check if our field exists on the new DM
        dm = adapted_mesh.dm
        found_field_id = None
        for i in range(dm.getNumFields()):
            field, _ = dm.getField(i)
            if field.getName() == self.clean_name:
                found_field_id = i
                break

        if found_field_id is None:
            # Need to add field to new DM (this happens if adapt() didn't pre-create variables)
            options = PETSc.Options()
            name0 = "VAR"
            options.setValue(f"{name0}_petscspace_degree", self.degree)
            options.setValue(f"{name0}_petscdualspace_lagrange_continuity", self.continuous)
            options.setValue(f"{name0}_petscdualspace_lagrange_node_endpoints", False)

            dim = dm.getDimension()
            petsc_fe = PETSc.FE().createDefault(
                dim,
                self.num_components,
                adapted_mesh.isSimplex,
                adapted_mesh.qdegree,
                name0 + "_",
                PETSc.COMM_SELF,
            )

            self.field_id = dm.getNumFields()
            dm.addField(petsc_fe)
            field, _ = dm.getField(self.field_id)
            field.setName(self.clean_name)
            dm.createDS()
        else:
            self.field_id = found_field_id

        # Create new vectors on the updated DM
        self._set_vec(available=True)

        # Copy data from temporary variable
        if temp_var._lvec is not None:
            self._lvec.array[...] = temp_var._lvec.array[...]

        # Invalidate any cached data views
        self._data_cache = None
        self._array_cache = None

    # No __del__ destroying the vectors: a variable is in a reference cycle
    # with its mesh, so it is freed by the cyclic collector, at a different
    # moment on each rank. An explicit destroy of the parallel vector there
    # would be a collective call made by one rank. petsc4py frees both vectors
    # when the variable goes, deferring the parallel one to the collective
    # cleanup that the next mesh construction runs (mpi._free_petsc_garbage).

    @property
    def mesh(self):
        """
        The mesh this variable belongs to (accessed via weak reference).
        Raises RuntimeError if the mesh has been garbage collected.
        """
        if self._mesh_ref is None:
            raise RuntimeError("MeshVariable has no mesh reference (internal error)")

        mesh = self._mesh_ref()
        if mesh is None:
            raise RuntimeError(
                f"Mesh for variable '{self.clean_name}' has been garbage collected. "
                "Variables cannot outlive their parent mesh."
            )
        return mesh

    @property
    def vec(self) -> PETSc.Vec:
        """
        The corresponding PETSc local vector for this variable.
        """
        if not self._available:
            raise RuntimeError("Vector must be accessed via the mesh `access()` context manager.")

        # Ensure vector is initialized when accessed
        if self._lvec is None:
            self._set_vec(available=self._available)

        return self._lvec

    def _owned_row_mask(self):
        """Which local rows (nodes) of ``.data`` / ``.array`` this rank owns:
        False for a ghost, a copy of a node another rank owns (the point SF's
        leaves). A global reduction counts each node once, on its owner
        (#1374). Collective (the sub-DM), cached until the local
        vector is rebuilt."""
        import numpy as np
        cached = getattr(self, "_owned_row_mask_cache", None)
        if cached is not None and cached[0] == id(self._lvec):
            return cached[1]
        indexset, subdm = self.mesh.dm.createSubDM(self.field_id)
        try:
            section = subdm.getLocalSection()
            ncomp = self.num_components
            rows = numpy.asarray(self.data).shape[0]
            mask = np.ones(rows, dtype=bool)
            import underworld3 as uw
            # one rank: no ghosts (and the point SF has no graph to ask)
            leaves = self.mesh.dm.getPointSF().getGraph()[1] if uw.mpi.size > 1 else None
            if leaves is not None:
                start, end = section.getChart()
                for point in np.asarray(leaves):
                    if not (start <= point < end):
                        continue
                    dof = section.getDof(int(point))
                    if dof:
                        offset = section.getOffset(int(point))
                        mask[offset // ncomp:(offset + dof) // ncomp] = False
        finally:
            indexset.destroy()
            subdm.destroy()
        self._owned_row_mask_cache = (id(self._lvec), mask)
        return mask

    def _sync_lvec_to_gvec(self):
        """Ensure the global vector reflects the current local vector.

        After PETSc solves (Stokes, Projection, etc.), data lives only in
        ``_lvec``.  Any operation that reads ``_gvec`` (writes, norms, etc.)
        must call this first.  The scatter uses the variable's sub-DM so it
        works for any field order (P1, P2, DG-0, …).

        The operation is idempotent — calling it when ``_gvec`` is already
        up-to-date is harmless.
        """
        if self._lvec is None or self._gvec is None:
            return
        indexset, subdm = self.mesh.dm.createSubDM(self.field_id)
        subdm.localToGlobal(self._lvec, self._gvec, addv=False)
        indexset.destroy()
        subdm.destroy()

    @property
    def old_data(self) -> numpy.ndarray:
        """
        TESTING: Original data property implementation.
        Numpy proxy array to underlying variable data.
        Note that the returned array is a proxy for all the *local* nodal
        data, and is provided as 1d list.

        For both read and write, this array can only be accessed via the
        mesh `access()` context manager.
        """
        if self._data is None:
            raise RuntimeError("Data must be accessed via the mesh `access()` context manager.")
        return self._data

    @property
    def array(self):
        """
        Primary interface for reading and writing variable data.

        Returns a structured array view with shape ``(N, a, b)`` where ``N`` is the
        number of mesh nodes and ``(a, b)`` depends on the variable type:

        - Scalar: ``(N, 1, 1)``
        - Vector: ``(N, 1, dim)``
        - Tensor: ``(N, dim, dim)``
        - Symmetric tensor: ``(N, dim, dim)`` (symmetric storage)

        When the variable has units, values are automatically converted:

        - **Reading**: Returns values in physical units
        - **Writing**: Accepts physical units, converts to non-dimensional for storage
        - **Copying**: ``w.array[...] = v.array`` converts ``v``'s values by
          their units into ``w``'s
        - **Without reference quantities** (strict units off), the variable
          works in SI: ``.array`` shows its SI values in the declared unit, and
          a plain number written to it is in the declared unit, what you see
          is what you write (3 written to a km variable is stored as 3000 m)

        A fancy or boolean index (``T.array[[0, 2]]``, ``T.array[mask]``)
        returns a copy, as in NumPy, so a write into a held one does not reach
        the variable: write through the variable (``T.array[[0, 2]] = x``).
        With units such a copy is read-only and says so.

        A write through a held slice that is a view (``v = T.array[0:2];
        v[...] = x``, also a tensor's basic slice) lands in this rank's values
        at once; other ranks' ghost copies of those nodes take it at the next
        solve or evaluate, not at once. A write through the variable
        (``T.array[...] = x``) reaches them at once.

        Returns
        -------
        NDArray
            Array view that delegates changes back to canonical storage.

        Examples
        --------
        >>> # Scalar field initialization
        >>> temperature.array[:, 0, 0] = 300.0  # Set all nodes to 300

        >>> # Vector field initialization
        >>> velocity.array[:, 0, 0] = 1.0  # x-component
        >>> velocity.array[:, 0, 1] = 0.0  # y-component
        >>> # Or set entire vector at once
        >>> velocity.array[:, 0, :] = np.column_stack([vx, vy])

        >>> # Coordinate-based initialization
        >>> temperature.array[:, 0, 0] = 1000 + 500 * mesh.X.coords[:, 0]

        >>> # Reading values
        >>> max_temp = temperature.array[:, 0, 0].max()

        Notes
        -----
        This property is a view of the canonical ``.data`` property with
        automatic shape conversion. All modifications are synchronized
        with PETSc storage.

        See Also
        --------
        data : Flat format ``(-1, components)`` for variable-to-variable transfers.
        sym : Symbolic representation for equations.
        coords : Spatial coordinates of data points.
        """
        return self._create_array_view()

    def _create_array_view(self):
        """
        Create array view of canonical data using appropriate conversion strategy.

        Strategy depends on variable complexity:
        - Scalars/Vectors: Simple reshape operations
        - 2D+ Tensors: Complex pack/unpack operations

        Returns
        -------
        ArrayView
            Array-like object that delegates changes back to canonical data
        """
        if self._is_simple_variable():
            return self._create_simple_array_view()
        else:
            return self._create_tensor_array_view()

    def _is_simple_variable(self):
        """Check if this is a simple scalar/vector variable (not a complex tensor)"""
        return len(self.shape) <= 1 or (len(self.shape) == 2 and self.shape[1] == 1)

    def _create_simple_array_view(self):
        """Array view for scalars/vectors using simple reshape operations"""
        import numpy as np
        from underworld3.utilities.unit_aware_array import UnitAwareArray, _StoredView

        class SimpleMeshArrayView:
            def __init__(self, parent_var):
                self.parent = parent_var

            def _get_array_data(self):
                # Simple reshape: (-1, num_components) -> (N, a, b)
                data = self.parent.data
                # For simple variables, reshape to (N, a, b) format
                reshaped = data.reshape(data.shape[0], *self.parent.shape)

                # Apply dimensionalization if needed
                import underworld3 as uw

                # Check if variable has units and model has reference quantities
                model = uw.get_default_model()
                has_units = hasattr(self.parent, "units") and self.parent.units is not None

                if has_units and model.has_units():
                    # Variable has units - wrap with UnitAwareArray
                    # Get variable units (needed for both branches)
                    from ..scaling import units as ureg
                    var_units = self.parent.units
                    if isinstance(var_units, str):
                        var_units = ureg(var_units)

                    # If ND scaling is active, data is non-dimensional and needs dimensionalization
                    if uw.is_nondimensional_scaling_active():
                        # Get dimensionality
                        pint_qty = 1.0 * var_units
                        dimensionality = dict(pint_qty.dimensionality)

                        # Dimensionalize: ND → dimensional using model reference scales
                        # This returns a UnitAwareArray with SI base units
                        dimensional_values = uw.dimensionalise(reshaped, target_dimensionality=dimensionality)

                        # Convert from SI base units to variable's units (e.g., m/s → cm/yr)
                        return dimensional_values.to(var_units)
                    else:
                        # ND scaling not active - data is already dimensional
                        return _a_stored_view(self.parent, reshaped, var_units)
                elif has_units:
                    # Without reference quantities a variable with units works in
                    # SI: its numbers are SI values. Shown in its declared units,
                    # as with references, so .units and .to() agree with them
                    # (#1330: .to() said it had no units).
                    return _si_array_in(reshaped, self.parent.units, self.parent)
                else:
                    # No units - return plain array
                    return reshaped

            def __getitem__(self, key):
                whole = self._get_array_data()
                return _with_row_owner(_read_only_slice(whole[key], whole), self.parent, key)

            def __setitem__(self, key, value):
                # Get current NON-DIMENSIONAL array data from PETSc
                array_data = self.parent.data
                reshaped = array_data.reshape(array_data.shape[0], *self.parent.shape)

                # Create a copy to modify
                modified_data = reshaped.copy()

                # FULL CONVERSION PIPELINE for the input value
                # Step 1: Check for unit-awareness when required
                # Step 2: Convert units if needed
                # Step 3: Non-dimensionalize if scaling active
                # Step 4: Assign NON-DIMENSIONAL value to array

                import underworld3 as uw

                # PRINCIPLE (2025-11-27): When units are active and variable has units,
                # we REQUIRE unit-aware input to avoid ambiguity. Plain arrays are ambiguous:
                # are they dimensional or non-dimensional? We don't guess.
                #
                # - Use .array for unit-aware assignment (requires UnitAwareArray)
                # - Use .data for non-dimensional assignment (plain arrays OK)
                #
                # This prevents subtle bugs where users assign dimensional values thinking
                # they'll be stored as-is, but they get re-dimensionalized on read.

                value = _as_assigned(value, self.parent)
                has_unit_info = hasattr(value, 'magnitude') or hasattr(value, 'value')
                model = uw.get_default_model()
                var_has_units = hasattr(self.parent, 'units') and self.parent.units is not None
                units_active = model.has_units() and uw.is_nondimensional_scaling_active()

                if not has_unit_info and var_has_units and units_active:
                    # Plain array assigned to unit-aware variable with scaling active
                    # This is ambiguous - reject with helpful error
                    var_units = self.parent.units
                    raise ValueError(
                        f"Cannot assign plain array to '{self.parent.name}.array' when units are active.\n"
                        f"\n"
                        f"The variable '{self.parent.name}' has units '{var_units}', but the assigned\n"
                        f"value has no unit information. This is ambiguous: should the values be\n"
                        f"interpreted as dimensional (in {var_units}) or non-dimensional?\n"
                        f"\n"
                        f"Solutions:\n"
                        f"  1. Wrap with units: UnitAwareArray(data, units='{var_units}')\n"
                        f"  2. Use uw.function.evaluate() which returns unit-aware arrays\n"
                        f"  3. For non-dimensional values, use: {self.parent.name}.data[...] = value\n"
                    )

                if has_unit_info:
                    # Value has units - need full conversion pipeline
                    model = uw.get_default_model()

                    if model.has_units() and hasattr(self.parent, 'units') and self.parent.units:
                        from ..scaling import units as ureg

                        # SPECIAL CASE (2025-11-27): Dimensionless input values
                        # If the input is already dimensionless, it's already in non-dimensional
                        # form. No conversion needed - accept it directly. This supports:
                        # - Results from uw.non_dimensionalise() which return dimensionless
                        # - Pre-computed non-dimensional values
                        input_is_dimensionless = False
                        if hasattr(value, 'units') and value.units is not None:
                            val_units = value.units
                            # Check for dimensionless: either string 'dimensionless' or Pint dimensionless
                            if str(val_units).lower() == 'dimensionless':
                                input_is_dimensionless = True
                            elif hasattr(val_units, 'dimensionality') and not val_units.dimensionality:
                                input_is_dimensionless = True

                        if input_is_dimensionless:
                            # Already non-dimensional - extract numeric value and use directly
                            if hasattr(value, 'value'):
                                value = value.value
                            elif hasattr(value, 'magnitude'):
                                value = value.magnitude
                            else:
                                value = np.asarray(value)
                        else:
                            # REFACTORED (2025-11-27): Use Pint objects throughout, not strings.
                            # self.parent.units is already a Pint Unit object (converted at init).
                            # We use Pint arithmetic for unit conversion, never string intermediates.
                            target_units = self.parent.units  # Pint Unit object

                            # Step 1: Convert to variable's units using Pint
                            # Create Pint Quantity from input, then convert
                            if hasattr(value, '_pint_qty'):
                                # UWQuantity - use internal Pint quantity
                                pint_qty = value._pint_qty
                            elif hasattr(value, 'units') and hasattr(value, 'magnitude'):
                                # UnitAwareArray or Pint Quantity
                                pint_qty = np.asarray(value) * value.units  # Pint Quantity
                            elif hasattr(value, 'value') and hasattr(value, 'units'):
                                # Other unit-aware object
                                pint_qty = value.value * value.units
                            else:
                                # Fallback - assume already in target units
                                pint_qty = np.asarray(value) * target_units

                            # Convert to target units using Pint
                            converted_qty = pint_qty.to(target_units)
                            dimensional_value = converted_qty.magnitude

                            # Step 2: Non-dimensionalize if scaling active
                            if uw.is_nondimensional_scaling_active():
                                # Create temporary quantity for non-dimensionalization
                                temp_qty = uw.quantity(dimensional_value, target_units)
                                nd_value = uw.non_dimensionalise(temp_qty)
                                # Extract value - nd_value should be plain float or UWQuantity with value
                                if hasattr(nd_value, 'value'):
                                    value = nd_value.value
                                elif hasattr(nd_value, 'magnitude'):
                                    value = nd_value.magnitude
                                else:
                                    value = nd_value
                            else:
                                # No scaling - use dimensional value
                                value = dimensional_value
                    elif hasattr(self.parent, 'units') and self.parent.units:
                        # Without reference quantities the variable works in SI:
                        # a quantity is stored as its SI value (1 km as 1000)
                        value = _si_magnitude_of(value, self.parent.units)
                    else:
                        # No units mode - just extract value/magnitude
                        if hasattr(value, 'value'):
                            value = value.value
                        elif hasattr(value, 'magnitude'):
                            value = value.magnitude
                        else:
                            value = float(value)

                # Step 3: Assign the (now non-dimensional) value
                modified_data[key] = value

                # Route the write through the canonical array. A direct pack
                # here is a per-write collective (localToGlobal ghost sync),
                # which desynchronises ranks that write unevenly inside
                # uw.synchronised_array_update. The canonical callback packs
                # immediately outside a delay context and defers to the
                # single rank-agreed flush inside one.
                flat_data = modified_data.reshape(-1, self.parent.num_components)
                self.parent.data[...] = flat_data

            @property
            def shape(self):
                return self._get_array_data().shape

            @property
            def dtype(self):
                return self._get_array_data().dtype

            @property
            def units(self):
                """Get units from parent variable for consistency with evaluate() results"""
                if hasattr(self.parent, "units") and self.parent.units is not None:
                    # Return string representation to match evaluate() results (UnitAwareArray)
                    return str(self.parent.units)
                return None

            @property
            def _units(self):
                """Alias for uw.get_units() compatibility"""
                return self.units

            def to(self, target_units):
                """
                Convert to target units (unified interface).

                Delegates to UnitAwareArray.to() for the actual conversion.

                Parameters
                ----------
                target_units : str
                    Target units to convert to

                Returns
                -------
                UnitAwareArray
                    Converted array with target units
                """
                data = self._get_array_data()
                if hasattr(data, "to"):
                    return data.to(target_units)
                else:
                    raise ValueError(f"Variable '{self.parent.name}' has no units - cannot convert")

            def __repr__(self):
                units_str = f", units='{self.units}'" if self.units else ""
                return f"SimpleMeshArrayView(shape={self.shape}, dtype={self.dtype}{units_str})"

            def __array__(self, dtype=None, copy=None):
                """Support for numpy functions like np.allclose(), np.isfinite(), etc.

                numpy 2.0 calls __array__ with dtype/copy keywords; honour them.
                """
                arr = self._get_array_data()
                if dtype is not None:
                    arr = arr.astype(dtype, copy=bool(copy))
                elif copy:
                    arr = arr.copy()
                return arr

            def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
                """Support for numpy universal functions"""
                # Convert all MeshArrayView inputs to arrays
                converted_inputs = []
                for input in inputs:
                    if hasattr(input, "_get_array_data"):  # Duck typing for array views
                        converted_inputs.append(input._get_array_data())
                    else:
                        converted_inputs.append(input)

                # Apply the ufunc to the converted inputs
                return ufunc(*converted_inputs, **kwargs)

            def max(self, axis=None, out=None, keepdims=False, **kwargs):
                """
                Local maximum: over this rank's nodes (owned and ghost). Not
                collective, so it may be called from code only some ranks run
                (#1374: it was documented as global). For the whole mesh
                use ``global_max()``.
                Returns scalar for single-component variables, tuple for multi-component.
                With numpy's keywords (``np.max(T.array, axis=...)``) it is
                numpy's max of the local values.
                """
                data = self._get_array_data()
                if axis is not None or out is not None or keepdims or kwargs:
                    return np.max(data, axis=axis, out=out, keepdims=keepdims, **kwargs)
                if self.parent.num_components == 1:
                    # For single-component: return scalar (reshape to handle (N,1,1) → scalar)
                    return float(np.max(data))
                else:
                    # For multi-component: return tuple of component maxima
                    return tuple(
                        [float(np.max(data[..., i])) for i in range(self.parent.num_components)]
                    )

            def min(self, axis=None, out=None, keepdims=False, **kwargs):
                """
                Local minimum: over this rank's nodes (owned and ghost). Not
                collective, so it may be called from code only some ranks run
                (#1374: it was documented as global). For the whole mesh
                use ``global_min()``.
                Returns scalar for single-component variables, tuple for multi-component.
                With numpy's keywords (``np.min(T.array, axis=...)``) it is
                numpy's min of the local values.
                """
                data = self._get_array_data()
                if axis is not None or out is not None or keepdims or kwargs:
                    return np.min(data, axis=axis, out=out, keepdims=keepdims, **kwargs)
                if self.parent.num_components == 1:
                    # For single-component: return scalar
                    return float(np.min(data))
                else:
                    # For multi-component: return tuple of component minima
                    return tuple(
                        [float(np.min(data[..., i])) for i in range(self.parent.num_components)]
                    )

            def mean(self, axis=None, out=None, keepdims=False, **kwargs):
                """
                Local mean: over this rank's nodes (owned and ghost). Not
                collective, so it may be called from code only some ranks run
                (#1374: it was documented as global). For the whole mesh
                use ``global_mean()``.
                Returns scalar for single-component variables, tuple for multi-component.
                With numpy's keywords (``np.mean(T.array, axis=...)``) it is
                numpy's mean of the local values.
                """
                data = self._get_array_data()
                if axis is not None or out is not None or keepdims or kwargs:
                    return np.mean(data, axis=axis, out=out, keepdims=keepdims, **kwargs)
                if self.parent.num_components == 1:
                    # For single-component: return scalar
                    return float(np.mean(data))
                else:
                    # For multi-component: return tuple of component means
                    return tuple(
                        [float(np.mean(data[..., i])) for i in range(self.parent.num_components)]
                    )

            def sum(self, axis=None, out=None, keepdims=False, **kwargs):
                """
                Local sum: over this rank's nodes (owned and ghost). Not
                collective, so it may be called from code only some ranks run
                (#1374: it was documented as global). For the whole mesh
                use ``global_sum()``.
                Returns scalar for single-component variables, tuple for multi-component.
                With numpy's keywords (``np.sum(T.array, axis=...)``) it is
                numpy's sum of the local values.
                """
                data = self._get_array_data()
                if axis is not None or out is not None or keepdims or kwargs:
                    return np.sum(data, axis=axis, out=out, keepdims=keepdims, **kwargs)
                if self.parent.num_components == 1:
                    # For single-component: return scalar
                    return float(np.sum(data))
                else:
                    # For multi-component: return tuple of component sums
                    return tuple(
                        [float(np.sum(data[..., i])) for i in range(self.parent.num_components)]
                    )

            def std(self, axis=None, out=None, keepdims=False, **kwargs):
                """
                Local standard deviation: over this rank's nodes (owned and ghost). Not
                collective, so it may be called from code only some ranks run
                (#1374: it was documented as global). For the whole mesh
                use the global reductions.
                Returns scalar for single-component variables, tuple for multi-component.
                With numpy's keywords (``np.std(T.array, axis=...)``) it is
                numpy's std of the local values.
                """
                data = self._get_array_data()
                if axis is not None or out is not None or keepdims or kwargs:
                    return np.std(data, axis=axis, out=out, keepdims=keepdims, **kwargs)
                if self.parent.num_components == 1:
                    # For single-component: return scalar
                    return float(np.std(data))
                else:
                    # For multi-component: return tuple of component standard deviations
                    return tuple(
                        [float(np.std(data[..., i])) for i in range(self.parent.num_components)]
                    )


            def global_min(self):
                """Minimum over every node of the mesh (collective). A scalar for
                one component, a tuple per shown entry otherwise (#1374)."""
                return _view_global(self, "min")

            def global_max(self):
                """Maximum over every node of the mesh (collective)."""
                return _view_global(self, "max")

            def global_sum(self):
                """Sum over every node of the mesh, each counted once (collective;
                #1374)."""
                return _view_global(self, "sum")

            def global_mean(self):
                """Mean over every node of the mesh, each counted once (collective;
                #1374)."""
                return _view_global(self, "mean")

        return SimpleMeshArrayView(self)

    def _create_tensor_array_view(self):
        """Array view for complex tensors using pack/unpack operations"""
        import numpy as np
        from underworld3.utilities.unit_aware_array import UnitAwareArray, _StoredView

        class TensorMeshArrayView:
            def __init__(self, parent_var):
                self.parent = parent_var

            def _get_array_data(self, sync=True):
                # Use complex pack/unpack for tensor layouts. ``sync`` is the
                # unpack's ghost synchronisation, a collective: a held slice's
                # rank-local write-through refreshes with sync=False.
                unpacked = self.parent.unpack_uw_data_from_petsc(squeeze=False, sync=sync)

                # Apply dimensionalization if needed
                import underworld3 as uw

                # Check if variable has units and model has reference quantities
                model = uw.get_default_model()
                has_units = hasattr(self.parent, "units") and self.parent.units is not None

                if has_units and model.has_units():
                    # Variable has units - wrap with UnitAwareArray
                    # Get variable units (needed for both branches)
                    from ..scaling import units as ureg
                    var_units = self.parent.units
                    if isinstance(var_units, str):
                        var_units = ureg(var_units)

                    # If ND scaling is active, unpacked data is non-dimensional and needs dimensionalization
                    if uw.is_nondimensional_scaling_active():
                        # Get dimensionality
                        pint_qty = 1.0 * var_units
                        dimensionality = dict(pint_qty.dimensionality)

                        # Dimensionalize: ND → dimensional using model reference scales
                        # This returns a UnitAwareArray with SI base units
                        dimensional_values = uw.dimensionalise(unpacked, target_dimensionality=dimensionality)

                        # Ensure we have a UnitAwareArray (dimensionalise may return numpy for empty dimensionality)
                        if not isinstance(dimensional_values, UnitAwareArray):
                            # Wrap plain array - treat as already in target units
                            return UnitAwareArray(dimensional_values, units=var_units)

                        # Convert from SI base units to variable's units (e.g., m/s → cm/yr)
                        return dimensional_values.to(var_units)
                    else:
                        # ND scaling not active - data is already dimensional
                        return _a_stored_view(self.parent, unpacked, var_units)
                elif has_units:
                    # Without reference quantities the variable works in SI (see
                    # SimpleMeshArrayView; #1330)
                    return _si_array_in(unpacked, self.parent.units, self.parent)
                else:
                    # No units - return plain array
                    return unpacked

            def __getitem__(self, key):
                whole = self._get_array_data()
                part = whole[key]
                if (numpy.ndim(part) == 0 or not _is_basic_index(key)
                        or (isinstance(part, UnitAwareArray)
                            and not isinstance(part, _StoredView))):
                    # a scalar; a fancy index (numpy's copy: #1337); a
                    # converted slice (read-only: #1332)
                    return _with_row_owner(_read_only_slice(part, whole), self.parent, key)
                return _with_row_owner(self._held_slice(part, key), self.parent, key)

            def _held_slice(self, part, key):
                """A basic slice that writes through (#1367).

                ``.array`` of a tensor is unpacked from the packed storage
                into a new array, so a basic slice of it is a copy, not the
                view numpy gives; a write into a held one was lost. A write
                into the slice (setitem, an in-place operator, out=, copyto,
                a view of it) now stores the TOUCHED elements only, by the
                variable's own assignment for this key (a symmetric pair's
                mirror with them), rank-locally and marked for the next
                canonical point (#1335: no per-write collective). An
                in-place operation first refreshes the slice from the stored
                values, as on a numpy view; after every store the slice is
                refreshed. A slice held across other changes therefore never
                writes its old values back over newer ones.
                """
                return _held_tensor_slice(self, part, key)

            def __setitem__(self, key, value):
                self._assign(key, value, deferred=False)

            def _assign(self, key, value, deferred):
                # Get current NON-DIMENSIONAL array data from PETSc (a held
                # slice's write is rank-local: no ghost-sync collective here)
                unpacked = self.parent.unpack_uw_data_from_petsc(squeeze=False, sync=not deferred)

                # Create a copy to modify
                modified_data = unpacked.copy()

                # FULL CONVERSION PIPELINE for the input value
                # Step 1: Convert units if needed
                # Step 2: Non-dimensionalize if scaling active
                # Step 3: Assign NON-DIMENSIONAL value to array

                import underworld3 as uw

                # PRINCIPLE (2025-11-27): When units are active and variable has units,
                # we REQUIRE unit-aware input to avoid ambiguity. Plain arrays are ambiguous:
                # are they dimensional or non-dimensional? We don't guess.
                #
                # - Use .array for unit-aware assignment (requires UnitAwareArray)
                # - Use .data for non-dimensional assignment (plain arrays OK)

                value = _as_assigned(value, self.parent)
                has_unit_info = hasattr(value, 'magnitude') or hasattr(value, 'value')
                model = uw.get_default_model()
                var_has_units = hasattr(self.parent, 'units') and self.parent.units is not None
                units_active = model.has_units() and uw.is_nondimensional_scaling_active()

                if not has_unit_info and var_has_units and units_active:
                    # Plain array assigned to unit-aware variable with scaling active
                    # This is ambiguous - reject with helpful error
                    var_units = self.parent.units
                    raise ValueError(
                        f"Cannot assign plain array to '{self.parent.name}.array' when units are active.\n"
                        f"\n"
                        f"The variable '{self.parent.name}' has units '{var_units}', but the assigned\n"
                        f"value has no unit information. This is ambiguous: should the values be\n"
                        f"interpreted as dimensional (in {var_units}) or non-dimensional?\n"
                        f"\n"
                        f"Solutions:\n"
                        f"  1. Wrap with units: UnitAwareArray(data, units='{var_units}')\n"
                        f"  2. Use uw.function.evaluate() which returns unit-aware arrays\n"
                        f"  3. For non-dimensional values, use: {self.parent.name}.data[...] = value\n"
                    )

                if has_unit_info:
                    # Value has units - need full conversion pipeline

                    if model.has_units() and hasattr(self.parent, 'units') and self.parent.units:
                        from ..scaling import units as ureg

                        # SPECIAL CASE (2025-11-27): Dimensionless input values
                        # If the input is already dimensionless, it's already in non-dimensional
                        # form. No conversion needed - accept it directly.
                        input_is_dimensionless = False
                        if hasattr(value, 'units') and value.units is not None:
                            val_units = value.units
                            if str(val_units).lower() == 'dimensionless':
                                input_is_dimensionless = True
                            elif hasattr(val_units, 'dimensionality') and not val_units.dimensionality:
                                input_is_dimensionless = True

                        if input_is_dimensionless:
                            # Already non-dimensional - extract numeric value and use directly
                            if hasattr(value, 'value'):
                                value = value.value
                            elif hasattr(value, 'magnitude'):
                                value = value.magnitude
                            else:
                                value = np.asarray(value)
                        else:
                            # REFACTORED (2025-11-27): Use Pint objects throughout, not strings.
                            target_units = self.parent.units  # Pint Unit object

                            # Create Pint Quantity from input, then convert
                            if hasattr(value, '_pint_qty'):
                                pint_qty = value._pint_qty
                            elif hasattr(value, 'units') and hasattr(value, 'magnitude'):
                                pint_qty = np.asarray(value) * value.units
                            elif hasattr(value, 'value') and hasattr(value, 'units'):
                                pint_qty = value.value * value.units
                            else:
                                pint_qty = np.asarray(value) * target_units

                            # TODO(BUG): the branches above reference np.*
                            # but this method has no numpy import in scope
                            # (module imports `numpy`, not `np`) — a latent
                            # NameError on the unit-aware tensor write path.
                            # Convert to target units using Pint
                            converted_qty = pint_qty.to(target_units)
                            dimensional_value = converted_qty.magnitude

                            # Step 2: Non-dimensionalize if scaling active
                            if uw.is_nondimensional_scaling_active():
                                temp_qty = uw.quantity(dimensional_value, target_units)
                                nd_value = uw.non_dimensionalise(temp_qty)
                                if hasattr(nd_value, 'value'):
                                    value = nd_value.value
                                elif hasattr(nd_value, 'magnitude'):
                                    value = nd_value.magnitude
                                else:
                                    value = nd_value
                            else:
                                value = dimensional_value
                    elif hasattr(self.parent, 'units') and self.parent.units:
                        # Without reference quantities the variable works in SI:
                        # a quantity is stored as its SI value (1 km as 1000)
                        value = _si_magnitude_of(value, self.parent.units)
                    else:
                        # No units mode - just extract value/magnitude
                        if hasattr(value, 'value'):
                            value = value.value
                        elif hasattr(value, 'magnitude'):
                            value = value.magnitude
                        else:
                            value = float(value)

                # Step 3: Assign the (now non-dimensional) value
                modified_data[key] = value

                # A symmetric tensor is (dim, dim) here and stores only its
                # independent components, so both entries of an off-diagonal
                # pair map to ONE column. The pack loop below writes every
                # (i, j), which means the pair's second visit overwrites the
                # first: setting array[:, 0, 1] alone was silently discarded
                # (the stale [1, 0] won), while array[:, 1, 0] alone worked.
                # Mirror whichever half the caller actually changed.
                self._mirror_symmetric_pairs(unpacked, modified_data)

                # Route the write through the canonical array (see
                # SimpleMeshArrayView.__setitem__: a direct pack is a
                # per-write collective). _data_layout maps the structured
                # components onto the packed PETSc ordering, as
                # pack_uw_data_to_petsc does internally.
                flat_data = numpy.empty(
                    (modified_data.shape[0], self.parent.num_components),
                    dtype=modified_data.dtype,
                )
                var_shape = self.parent.shape
                for i in range(var_shape[0]):
                    for j in range(var_shape[1]):
                        flat_data[:, self.parent._data_layout(i, j)] = modified_data[:, i, j]
                if deferred:
                    # a write through a held slice (#1367): stored here,
                    # rank-locally, without the canonical pack's collective;
                    # the mark has the next canonical point synchronise it
                    canonical = self.parent.data
                    numpy.ndarray.view(canonical, numpy.ndarray)[...] = flat_data
                    self.parent._view_writes_pending = True
                    return
                self.parent.data[...] = flat_data

            def _mirror_symmetric_pairs(self, before, after):
                """Carry an off-diagonal write across to its mirror entry.

                Only for a symmetric variable, whose (i, j) and (j, i) share a
                stored column. Writing one half and leaving the other stale is
                how the write got lost, so the half that changed is copied onto
                the half that did not. Changing BOTH halves to different values
                asks for something the storage cannot hold, and is refused
                rather than resolved by the loop order.
                """
                import underworld3 as uw

                if self.parent.vtype != uw.VarType.SYM_TENSOR:
                    return
                rows, cols = self.parent.shape
                for i in range(rows):
                    for j in range(i + 1, cols):
                        upper_moved = not numpy.array_equal(after[:, i, j], before[:, i, j])
                        lower_moved = not numpy.array_equal(after[:, j, i], before[:, j, i])
                        if upper_moved and not lower_moved:
                            after[:, j, i] = after[:, i, j]
                        elif lower_moved and not upper_moved:
                            after[:, i, j] = after[:, j, i]
                        elif upper_moved and lower_moved and not numpy.array_equal(
                            after[:, i, j], after[:, j, i]
                        ):
                            raise ValueError(
                                f"'{self.parent.name}' is a symmetric tensor: "
                                f"components [{i}, {j}] and [{j}, {i}] share one "
                                "stored value and cannot be set to different "
                                "values in a single assignment."
                            )

            @property
            def shape(self):
                return self._get_array_data().shape

            @property
            def dtype(self):
                return self._get_array_data().dtype

            @property
            def units(self):
                """Get units from parent variable for consistency with evaluate() results"""
                if hasattr(self.parent, "units") and self.parent.units is not None:
                    # Return string representation to match evaluate() results (UnitAwareArray)
                    return str(self.parent.units)
                return None

            @property
            def _units(self):
                """Alias for uw.get_units() compatibility"""
                return self.units

            def to(self, target_units):
                """
                Convert to target units (unified interface).

                Delegates to UnitAwareArray.to() for the actual conversion.

                Parameters
                ----------
                target_units : str
                    Target units to convert to

                Returns
                -------
                UnitAwareArray
                    Converted array with target units
                """
                data = self._get_array_data()
                if hasattr(data, "to"):
                    return data.to(target_units)
                else:
                    raise ValueError(f"Variable '{self.parent.name}' has no units - cannot convert")

            def __repr__(self):
                units_str = f", units='{self.units}'" if self.units else ""
                return f"TensorMeshArrayView(shape={self.shape}, dtype={self.dtype}{units_str})"

            def __array__(self, dtype=None, copy=None):
                """Support for numpy functions like np.allclose(), np.isfinite(), etc.

                numpy 2.0 calls __array__ with dtype/copy keywords; honour them.
                """
                arr = self._get_array_data()
                if dtype is not None:
                    arr = arr.astype(dtype, copy=bool(copy))
                elif copy:
                    arr = arr.copy()
                return arr

            def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
                """Support for numpy universal functions"""
                # Convert all MeshArrayView inputs to arrays
                converted_inputs = []
                for input in inputs:
                    if hasattr(input, "_get_array_data"):  # Duck typing for array views
                        converted_inputs.append(input._get_array_data())
                    else:
                        converted_inputs.append(input)

                # Apply the ufunc to the converted inputs
                return ufunc(*converted_inputs, **kwargs)

            def max(self, axis=None, out=None, keepdims=False, **kwargs):
                """
                Local maximum: over this rank's nodes (owned and ghost). Not
                collective, so it may be called from code only some ranks run
                (#1374: it was documented as global). For the whole mesh
                use ``global_max()``.
                Returns scalar for single-component variables, tuple for multi-component.
                With numpy's keywords (``np.max(T.array, axis=...)``) it is
                numpy's max of the local values.
                """
                data = self._get_array_data()
                if axis is not None or out is not None or keepdims or kwargs:
                    return np.max(data, axis=axis, out=out, keepdims=keepdims, **kwargs)
                if self.parent.num_components == 1:
                    # For single-component: return scalar
                    return float(np.max(data))
                else:
                    # For multi-component: return tuple of component maxima
                    return tuple(
                        [float(np.max(data[..., i])) for i in range(self.parent.num_components)]
                    )

            def min(self, axis=None, out=None, keepdims=False, **kwargs):
                """
                Local minimum: over this rank's nodes (owned and ghost). Not
                collective, so it may be called from code only some ranks run
                (#1374: it was documented as global). For the whole mesh
                use ``global_min()``.
                Returns scalar for single-component variables, tuple for multi-component.
                With numpy's keywords (``np.min(T.array, axis=...)``) it is
                numpy's min of the local values.
                """
                data = self._get_array_data()
                if axis is not None or out is not None or keepdims or kwargs:
                    return np.min(data, axis=axis, out=out, keepdims=keepdims, **kwargs)
                if self.parent.num_components == 1:
                    # For single-component: return scalar
                    return float(np.min(data))
                else:
                    # For multi-component: return tuple of component minima
                    return tuple(
                        [float(np.min(data[..., i])) for i in range(self.parent.num_components)]
                    )

            def mean(self, axis=None, out=None, keepdims=False, **kwargs):
                """
                Local mean: over this rank's nodes (owned and ghost). Not
                collective, so it may be called from code only some ranks run
                (#1374: it was documented as global). For the whole mesh
                use ``global_mean()``.
                Returns scalar for single-component variables, tuple for multi-component.
                With numpy's keywords (``np.mean(T.array, axis=...)``) it is
                numpy's mean of the local values.
                """
                data = self._get_array_data()
                if axis is not None or out is not None or keepdims or kwargs:
                    return np.mean(data, axis=axis, out=out, keepdims=keepdims, **kwargs)
                if self.parent.num_components == 1:
                    # For single-component: return scalar
                    return float(np.mean(data))
                else:
                    # For multi-component: return tuple of component means
                    return tuple(
                        [float(np.mean(data[..., i])) for i in range(self.parent.num_components)]
                    )

            def sum(self, axis=None, out=None, keepdims=False, **kwargs):
                """
                Local sum: over this rank's nodes (owned and ghost). Not
                collective, so it may be called from code only some ranks run
                (#1374: it was documented as global). For the whole mesh
                use ``global_sum()``.
                Returns scalar for single-component variables, tuple for multi-component.
                With numpy's keywords (``np.sum(T.array, axis=...)``) it is
                numpy's sum of the local values.
                """
                data = self._get_array_data()
                if axis is not None or out is not None or keepdims or kwargs:
                    return np.sum(data, axis=axis, out=out, keepdims=keepdims, **kwargs)
                if self.parent.num_components == 1:
                    # For single-component: return scalar
                    return float(np.sum(data))
                else:
                    # For multi-component: return tuple of component sums
                    return tuple(
                        [float(np.sum(data[..., i])) for i in range(self.parent.num_components)]
                    )

            def std(self, axis=None, out=None, keepdims=False, **kwargs):
                """
                Local standard deviation: over this rank's nodes (owned and ghost). Not
                collective, so it may be called from code only some ranks run
                (#1374: it was documented as global). For the whole mesh
                use the global reductions.
                Returns scalar for single-component variables, tuple for multi-component.
                With numpy's keywords (``np.std(T.array, axis=...)``) it is
                numpy's std of the local values.
                """
                data = self._get_array_data()
                if axis is not None or out is not None or keepdims or kwargs:
                    return np.std(data, axis=axis, out=out, keepdims=keepdims, **kwargs)
                if self.parent.num_components == 1:
                    # For single-component: return scalar
                    return float(np.std(data))
                else:
                    # For multi-component: return tuple of component standard deviations
                    return tuple(
                        [float(np.std(data[..., i])) for i in range(self.parent.num_components)]
                    )


            def global_min(self):
                """Minimum over every node of the mesh (collective). A scalar for
                one component, a tuple per shown entry otherwise (#1374)."""
                return _view_global(self, "min")

            def global_max(self):
                """Maximum over every node of the mesh (collective)."""
                return _view_global(self, "max")

            def global_sum(self):
                """Sum over every node of the mesh, each counted once (collective;
                #1374)."""
                return _view_global(self, "sum")

            def global_mean(self):
                """Mean over every node of the mesh, each counted once (collective;
                #1374)."""
                return _view_global(self, "mean")

        return TensorMeshArrayView(self)

    @property
    def data(self):
        """
        Canonical data storage in flat format for internal operations.

        Returns data in shape ``(-1, num_components)`` regardless of variable type.
        Values are always **non-dimensional** (no unit conversion applied).

        This property is the canonical storage that handles PETSc synchronization.
        The ``.array`` property is a view of this with shape conversion.

        When to Use
        -----------
        - **Variable-to-variable transfers**: Copying data between variables that
          both operate in non-dimensional space avoids redundant unit conversions
        - **Low-level PETSc operations**: Direct access to solver data
        - **Backward compatibility**: Existing code using flat format

        For general user access, prefer ``.array`` which handles units and provides
        a structured shape.

        Returns
        -------
        NDArray_With_Callback
            Array with shape ``(-1, num_components)`` with automatic PETSc sync.

        Examples
        --------
        >>> # Efficient variable-to-variable copy (no unit conversion)
        >>> new_temperature.data[...] = old_temperature.data[...]

        >>> # Check data shape
        >>> scalar_var.data.shape  # (N, 1)
        >>> vector_var.data.shape  # (N, dim)

        See Also
        --------
        array : Structured format ``(N, a, b)`` with automatic unit handling.
        sym : Symbolic representation for equations.
        """
        # Cache validation: the cached array is a numpy view into _lvec.array.
        # If _lvec has been destroyed and recreated (e.g. DM rebuild when new
        # variables are added, or mesh adaptation), the cached view becomes a
        # dangling reference to freed memory. We detect this by tracking the
        # Python object identity of _lvec when the cache was created.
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

    def _create_canonical_data_array(self):
        """
        Create the single canonical data array with PETSc synchronization for MeshVariable.
        This is the ONLY method that creates arrays with PETSc callbacks.

        Handles mesh-specific requirements like locking and ghost value synchronization.

        Returns
        -------
        NDArray_With_Callback
            Canonical array object with callback for automatic PETSc synchronization
        """
        # Ensure PETSc vector is available
        self._set_vec(available=True)
        self.mesh._dm_initialized = True

        # Get direct access to PETSc vector in packed format
        flat_petsc_data = self.vec.array.reshape(-1, self.num_components)

        # Create NDArray_With_Callback with proper shape and data
        from underworld3.utilities import NDArray_With_Callback
        array_obj = NDArray_With_Callback(flat_petsc_data, owner=self)
        # its rows are the variable's nodes, ghosts included: a global
        # reduction counts each on its owner (#1374)
        import weakref
        array_obj._row_owner = (weakref.ref(self), (slice(None),))

        # Single canonical callback for PETSc synchronization. The
        # add_canonical_callback dispatch guarantees `array` IS the canonical
        # storage (views resolved to it, fancy-index copies skipped), so the
        # pack below always covers the full local vector — never a
        # partition-dependent subset whose collectives would run on some
        # ranks only (#376).
        def canonical_data_callback(array, change_context):
            """ONLY callback that handles PETSc synchronization - prevents conflicts"""
            var = array.owner
            if var is None:
                # Array outlived its variable (teardown / mesh rebuild)
                return

            if not change_context.get("data_has_changed", True):
                return

            var._flush_canonical_to_petsc(array)

        array_obj.add_canonical_callback(canonical_data_callback)
        return array_obj

    def _flush_canonical_to_petsc(self, array):
        """Pack canonical-storage values into PETSc, with ghost synchronisation.

        The single write-back path behind the canonical data callback. The
        pack with ``sync=True`` performs a local-to-global / global-to-local
        round trip, which is collective: every rank must call this for the
        same variable.
        """
        # This pack covers the whole variable on every rank, the values written
        # through views with it: a mark left by a view write (#1335) is
        # settled, so the next canonical point does not pack it again.
        self._view_writes_pending = False

        canonical_array = numpy.atleast_2d(array)
        if canonical_array.shape != (canonical_array.shape[0], self.num_components):
            canonical_array = canonical_array.reshape(-1, self.num_components)

        # A mesh-coordinate update owns the lock; packing mid-update would
        # corrupt the coordinate change, so this write-back is skipped (the
        # deform path re-syncs variables when it completes).
        if hasattr(self.mesh, "_mesh_update_lock"):
            if not self.mesh._mesh_update_lock.acquire(blocking=False):
                return
            try:
                self.pack_raw_data_to_petsc(canonical_array, sync=True)
            finally:
                self.mesh._mesh_update_lock.release()
        else:
            self.pack_raw_data_to_petsc(canonical_array, sync=True)

        if hasattr(self, "_on_data_changed"):
            self._on_data_changed()

    def _deferred_canonical_flush(self):
        """Collective flush target for ``uw.synchronised_array_update``.

        Called on EVERY rank for each variable in the agreed flush set —
        ranks that made no local writes pack unchanged values, which keeps
        the per-variable ghost-sync collective matched. Touching
        ``self.data`` first creates the canonical array lazily on ranks
        that never accessed it.
        """
        fire_canonical_callbacks(self.data)

    @array.setter
    def array(self, array_value):
        """
        Set variable data through the standard write path.
        """
        # Attribute assignment follows the same route as view writes: the
        # full conversion pipeline, then the canonical array. A direct pack
        # here is a per-write collective, which desynchronises rank-uneven
        # writes inside uw.synchronised_array_update (round-1 review).
        self.array[...] = array_value

    ## ToDo: We should probably deprecate this in favour of using integrals

    def _dimensionalise_stat(self, value: Union[float, tuple]) -> Union[float, tuple]:
        """
        Helper to dimensionalise statistical values using uw.dimensionalise().

        Takes non-dimensional value(s) from PETSc and converts to dimensional
        form using the variable's units and model reference quantities.

        Parameters
        ----------
        value : float or tuple
            Non-dimensional value(s) from PETSc

        Returns
        -------
        float, tuple, or UWQuantity
            Dimensionalised value(s) if units are enabled, else unchanged
        """
        # Check if units mode is enabled
        model = uw.get_default_model()
        if not model.has_units() or not hasattr(self, 'units') or self.units is None:
            return value  # Backward compatible - no units mode or variable has no units

        # Extract dimensionality from units
        # self.units is already a Pint Unit object with .dimensionality attribute
        try:
            if hasattr(self.units, 'dimensionality'):
                # Pint Unit object - extract dimensionality directly
                dimensionality = dict(self.units.dimensionality)
            else:
                # String or other - parse using Pint
                from ..scaling import units as ureg
                pint_unit = ureg(self.units)
                dimensionality = dict(pint_unit.dimensionality)
        except Exception as e:
            # If extraction fails, fall back to no dimensionality
            import warnings
            warnings.warn(f"Failed to extract dimensionality from units '{self.units}': {e}")
            return value

        # Dimensionalise using proper units system
        if isinstance(value, tuple):
            return tuple(uw.dimensionalise(val, target_dimensionality=dimensionality, model=model) for val in value)
        else:
            return uw.dimensionalise(value, target_dimensionality=dimensionality, model=model)

    def min(self) -> Union[float, tuple]:
        """
        The global variable minimum value.
        Returns the value only (not the rank). For multi-component variables,
        returns a tuple of minimum values for each component.

        When units are enabled (model.has_units() == True), returns UWQuantity
        with proper dimensionality.
        """
        if not self._lvec:
            raise RuntimeError("It doesn't appear that any data has been set.")

        # Sync local→global to ensure global vector has latest data
        indexset, subdm = self.mesh.dm.createSubDM(self.field_id)
        subdm.localToGlobal(self._lvec, self._gvec, addv=False)
        indexset.destroy()
        subdm.destroy()

        # Get raw non-dimensional values from PETSc
        if self.num_components == 1:
            rank, value = self._gvec.min()
            min_vals = value
        else:
            min_vals = tuple([self._gvec.strideMin(i)[1] for i in range(self.num_components)])

        # Dimensionalise using units system
        return self._dimensionalise_stat(min_vals)

    def max(self) -> Union[float, tuple]:
        """
        The global variable maximum value.
        Returns the value only (not the rank). For multi-component variables,
        returns a tuple of maximum values for each component.

        When units are enabled (model.has_units() == True), returns UWQuantity
        with proper dimensionality.
        """
        if not self._lvec:
            raise RuntimeError("It doesn't appear that any data has been set.")

        # Sync local→global to ensure global vector has latest data
        indexset, subdm = self.mesh.dm.createSubDM(self.field_id)
        subdm.localToGlobal(self._lvec, self._gvec, addv=False)
        indexset.destroy()
        subdm.destroy()

        # Get raw non-dimensional values from PETSc
        if self.num_components == 1:
            rank, value = self._gvec.max()
            max_vals = value
        else:
            max_vals = tuple([self._gvec.strideMax(i)[1] for i in range(self.num_components)])

        # Dimensionalise using units system
        return self._dimensionalise_stat(max_vals)

    def sum(self) -> Union[float, tuple]:
        """
        The global variable sum value.

        When units are enabled (model.has_units() == True), returns UWQuantity
        with proper dimensionality.
        """
        if not self._lvec:
            raise RuntimeError("It doesn't appear that any data has been set.")

        # Sync local→global to ensure global vector has latest data
        indexset, subdm = self.mesh.dm.createSubDM(self.field_id)
        subdm.localToGlobal(self._lvec, self._gvec, addv=False)
        indexset.destroy()
        subdm.destroy()

        # Get raw non-dimensional values from PETSc
        if self.num_components == 1:
            sum_vals = self._gvec.sum()
        else:
            cpts = []
            for i in range(0, self.num_components):
                cpts.append(self._gvec.strideSum(i))
            sum_vals = tuple(cpts)

        # Dimensionalise using units system
        return self._dimensionalise_stat(sum_vals)

    def norm(self, norm_type) -> Union[float, tuple]:
        """
        The global variable norm value.

        norm_type: type of norm, one of
            - 0: NORM 1 ||v|| = sum_i | v_i |. ||A|| = max_j || v_*j ||
            - 1: NORM 2 ||v|| = sqrt(sum_i |v_i|^2) (vectors only)
            - 3: NORM INFINITY ||v|| = max_i |v_i|. ||A|| = max_i || v_i* ||, maximum row sum

        When units are enabled (model.has_units() == True), returns UWQuantity
        with proper dimensionality.
        """
        if not self._lvec:
            raise RuntimeError("It doesn't appear that any data has been set.")

        if self.num_components > 1 and norm_type == 2:
            raise RuntimeError("Norm 2 is only available for vectors.")

        # Sync local→global to ensure global vector has latest data
        indexset, subdm = self.mesh.dm.createSubDM(self.field_id)
        subdm.localToGlobal(self._lvec, self._gvec, addv=False)
        indexset.destroy()
        subdm.destroy()

        # Get raw non-dimensional values from PETSc
        if self.num_components == 1:
            norm_vals = self._gvec.norm(norm_type)
        else:
            norm_vals = tuple([self._gvec.strideNorm(i, norm_type) for i in range(self.num_components)])

        # Dimensionalise using units system
        return self._dimensionalise_stat(norm_vals)

    def mean(self) -> Union[float, tuple]:
        """
        The global variable mean value.

        When units are enabled (model.has_units() == True), returns UWQuantity
        with proper dimensionality.
        """
        if not self._lvec:
            raise RuntimeError("It doesn't appear that any data has been set.")

        # Sync local→global to ensure global vector has latest data
        indexset, subdm = self.mesh.dm.createSubDM(self.field_id)
        subdm.localToGlobal(self._lvec, self._gvec, addv=False)
        indexset.destroy()
        subdm.destroy()

        # Get raw non-dimensional values from PETSc
        if self.num_components == 1:
            vecsize = self._gvec.getSize()
            mean_vals = self._gvec.sum() / vecsize
        else:
            vecsize = self._gvec.getSize() / self.num_components
            mean_vals = tuple([self._gvec.strideSum(i) / vecsize for i in range(self.num_components)])

        # Dimensionalise using units system
        return self._dimensionalise_stat(mean_vals)

    def std(self) -> Union[float, tuple]:
        """
        The global variable standard deviation value.

        When units are enabled (model.has_units() == True), returns UWQuantity
        with proper dimensionality.
        """
        if not self._lvec:
            raise RuntimeError("It doesn't appear that any data has been set.")

        # Sync local→global to ensure global vector has latest data
        indexset, subdm = self.mesh.dm.createSubDM(self.field_id)
        subdm.localToGlobal(self._lvec, self._gvec, addv=False)
        indexset.destroy()
        subdm.destroy()

        # Get raw values from PETSc
        if self.num_components == 1:
            # For scalar: std = sqrt((sum(x^2)/n) - (sum(x)/n)^2)
            vecsize = self._gvec.getSize()
            vec_sum = self._gvec.sum()
            vec_mean = vec_sum / vecsize

            # Create a temporary vector for x^2 computation
            vec_squared = self._gvec.duplicate()
            vec_squared.pointwiseMult(self._gvec, self._gvec)
            sum_squared = vec_squared.sum()
            vec_squared.destroy()

            # Calculate variance: E[x^2] - (E[x])^2
            variance = (sum_squared / vecsize) - (vec_mean**2)
            std_vals = float(numpy.sqrt(max(variance, 0.0)))  # max() ensures non-negative
        else:
            vecsize = self._gvec.getSize() / self.num_components
            stds = []
            for i in range(self.num_components):
                component_sum = self._gvec.strideSum(i)
                component_mean = component_sum / vecsize

                # Create temporary for squared values
                vec_squared = self._gvec.duplicate()
                vec_squared.pointwiseMult(self._gvec, self._gvec)
                # Sum only the i-th component
                sum_squared = vec_squared.strideSum(i)
                vec_squared.destroy()

                # Variance for this component
                variance = (sum_squared / vecsize) - (component_mean**2)
                stds.append(float(numpy.sqrt(max(variance, 0.0))))

            std_vals = tuple(stds)

        # Dimensionalise using units system
        return self._dimensionalise_stat(std_vals)

    @uw.collective_operation
    def stats(self):
        """
        Universal statistics method for all variable types.

        Returns various statistical measures appropriate for the variable type.
        For scalars: standard statistical measures.
        For vectors: magnitude-based statistics.
        For tensors: Frobenius norm and invariant-based measures.

        Returns
        -------
        dict
            Dictionary containing statistical measures:
            - 'type': Variable type ('scalar', 'vector', 'tensor')
            - 'components': Number of components
            - 'size': Number of elements
            - 'mean': Mean value (scalar) or magnitude mean (vector/tensor)
            - 'min': Minimum value (scalar) or magnitude min (vector/tensor)
            - 'max': Maximum value (scalar) or magnitude max (vector/tensor)
            - 'sum': Sum of all values
            - 'norm2': L2 norm
            - 'rms': Root mean square

            Additional keys for vectors/tensors:
            - 'magnitude_*': Statistics on vector magnitude
            - 'frobenius_*': Statistics on tensor Frobenius norm (for tensors)

        Note: This is a COLLECTIVE operation - all MPI ranks must call it.
        """

        if self.num_components == 1:
            return self._scalar_stats()
        elif self.num_components <= self.mesh.dim:
            return self._vector_stats()
        else:
            return self._tensor_stats()

        #       This uses a private work MeshVariable and the various norms defined there but
        #       could either be simplified to just use petsc vectors, or extended to
        #       compute integrals over the elements which is in line with uw1 and uw2

        from petsc4py.PETSc import NormType

        vsize = self._gvec.getSize()
        vmean = self.mean()
        vmax = self.max()[1]
        vmin = self.min()[1]
        vsum = self.sum()
        vnorm2 = self.norm(NormType.NORM_2)
        vrms = vnorm2 / numpy.sqrt(vsize)

        return {
            "type": "scalar",
            "components": 1,
            "size": vsize,
            "mean": vmean,
            "min": vmin,
            "max": vmax,
            "sum": vsum,
            "norm2": vnorm2,
            "rms": vrms,
        }

    def _scalar_stats(self):
        """Statistics for scalar variables (original implementation)."""
        from petsc4py.PETSc import NormType

        vsize = self._gvec.getSize()
        vmean = self.mean()
        vmax = self.max()  # Now returns value directly, not tuple
        vmin = self.min()  # Now returns value directly, not tuple
        vsum = self.sum()
        vnorm2 = self.norm(NormType.NORM_2)
        vrms = vnorm2 / numpy.sqrt(vsize)

        return {
            "type": "scalar",
            "components": 1,
            "size": vsize,
            "mean": vmean,
            "min": vmin,
            "max": vmax,
            "sum": vsum,
            "norm2": vnorm2,
            "rms": vrms,
        }

    def _discard_temporary(self, temporary):
        """Take a statistics temporary off the mesh and destroy its vectors.

        Every rank reaches this at the same point, the end of a collective
        statistics call, so the parallel vector is destroyed collectively here.
        Left to the collector, it waits on petsc4py's deferred list until the
        next mesh is built, one vector per call on a fixed mesh."""
        if temporary.name in self.mesh.vars:
            del self.mesh.vars[temporary.name]
        for vector in (temporary._lvec, temporary._gvec):
            if vector is not None:
                vector.destroy()

    def _vector_stats(self):
        """Statistics for vector variables using magnitude."""
        import numpy as np

        # Temporary scalar variable for the magnitude. The name suffix must
        # be rank-symmetric: variable creation/destruction performs
        # collective DM operations keyed by field name, and id(self) is a
        # rank-local address that differs across ranks (issue #384).
        temp_name = f"_temp_mag_{self.clean_name}"
        # A name collision would silently ALIAS an existing variable
        # (creation returns the registered object), and the stats pass
        # would then overwrite its data and deregister it — refuse instead.
        if temp_name in self.mesh.vars:
            raise RuntimeError(
                f"Cannot compute vector stats: a variable named '{temp_name}' "
                "already exists on this mesh (reserved as a stats temporary)."
            )
        magnitude_var = _BaseMeshVariable(temp_name, self.mesh, 1, degree=self.degree)

        try:
            # Compute magnitude: |v| = sqrt(v·v)
            with uw.synchronised_array_update():
                mag_squared = 0.0
                for i in range(self.num_components):
                    component = self.array[:, 0, i].flatten()
                    mag_squared += component**2
                magnitude_var.array[:, 0, 0] = np.sqrt(mag_squared)

            # Get scalar stats on magnitude
            mag_stats = magnitude_var._scalar_stats()

            # Update with vector-specific info
            mag_stats.update(
                {
                    "type": "vector",
                    "components": self.num_components,
                    "magnitude_mean": mag_stats["mean"],
                    "magnitude_max": mag_stats["max"],
                    "magnitude_min": mag_stats["min"],
                    "magnitude_rms": mag_stats["rms"],
                }
            )

            return mag_stats

        finally:
            self._discard_temporary(magnitude_var)

    def _tensor_stats(self):
        """Statistics for tensor variables using Frobenius norm."""
        import numpy as np

        # Temporary scalar variable for the Frobenius norm — rank-symmetric
        # name suffix and collision refusal for the same reasons as
        # _vector_stats (issue #384).
        temp_name = f"_temp_frob_{self.clean_name}"
        if temp_name in self.mesh.vars:
            raise RuntimeError(
                f"Cannot compute tensor stats: a variable named '{temp_name}' "
                "already exists on this mesh (reserved as a stats temporary)."
            )
        # _BaseMeshVariable, matching _vector_stats: the enhanced wrapper's
        # __getattr__ refuses underscore-name delegation, so the
        # _scalar_stats call below would raise AttributeError through it
        # (second latent defect under issue #400).
        frobenius_var = _BaseMeshVariable(
            temp_name, self.mesh, 1, degree=self.degree
        )

        try:
            # Compute Frobenius norm: ||A||_F = sqrt(sum_ij(A_ij^2))
            # Structured (N, d, d) reads (issue #400): correct for full
            # tensors AND for symmetric storage — the .array view mirrors
            # the Voigt components, so off-diagonals are counted twice as
            # the Frobenius sum requires. (Flat component reads counted
            # each Voigt entry once and under-measured SYM_TENSOR norms;
            # the original structured read with the FLAT component count
            # walked off the axis.)
            with uw.synchronised_array_update():
                arr = np.asarray(self.array)
                sum_squares = 0.0
                for i in range(self.shape[0]):
                    for j in range(self.shape[1]):
                        sum_squares = sum_squares + arr[:, i, j] ** 2
                frobenius_var.array[:, 0, 0] = np.sqrt(sum_squares)

            # Get scalar stats on Frobenius norm
            frob_stats = frobenius_var._scalar_stats()

            # Update with tensor-specific info
            frob_stats.update(
                {
                    "type": "tensor",
                    "components": self.num_components,
                    "frobenius_mean": frob_stats["mean"],
                    "frobenius_max": frob_stats["max"],
                    "frobenius_min": frob_stats["min"],
                    "frobenius_rms": frob_stats["rms"],
                }
            )

            return frob_stats

        finally:
            self._discard_temporary(frobenius_var)

    @property
    def coords(self) -> numpy.ndarray:
        """The coordinates of this variable's nodes (see ``_coords_of_nodes``),
        carrying the variable's rows: a global reduction of them counts each
        node once, on its owner."""
        import weakref
        from underworld3.utilities import NDArray_With_Callback
        values = self._coords_of_nodes()
        if isinstance(values, NDArray_With_Callback):
            held = self if hasattr(self, "_owned_row_mask") else self.mesh.vars[self.name]
            values._row_owner = (weakref.ref(held), (slice(None),))
        return values

    def _coords_of_nodes(self) -> numpy.ndarray:
        """
        Spatial coordinates of this variable's degree-of-freedom locations.

        Returns coordinates for this variable's specific DOF locations, which may
        differ from mesh vertex locations if the variable degree differs from the
        mesh coordinate degree.

        When the mesh has reference quantities set, returns dimensional coordinates
        in physical units. Otherwise returns non-dimensional model coordinates.

        Returns
        -------
        ndarray or UnitAwareArray
            Coordinates with shape ``(N, dim)`` where ``N`` is the number of DOFs.
            Returns unit-aware array if mesh has units configured.

        Examples
        --------
        >>> # Get DOF coordinates for initialization
        >>> x_coords = temperature.coords[:, 0]
        >>> temperature.array[:, 0, 0] = 300 + 100 * x_coords

        >>> # Pass to evaluation functions
        >>> values = uw.function.evaluate(expression, var.coords)

        See Also
        --------
        coords_nd : Non-dimensional coordinates for internal operations.
        mesh.X.coords : Mesh vertex coordinates (may differ from DOF coords).
        """
        # Get non-dimensional [0-1] model coordinates for this variable's specific DOF locations
        coords_nondim = self.mesh._get_coords_for_var(self)

        # If mesh has units, dimensionalise to physical coordinates
        if self.mesh.units is not None:
            import underworld3 as uw

            model = uw.get_default_model()

            # Only dimensionalise if model has reference quantities set
            # (mesh can have units attribute even when model lacks scales)
            if not model.has_units_active():
                return coords_nondim

            # Try to dimensionalise; fall back to raw coordinates if
            # length scale is not defined (e.g., only temperature_diff was set)
            try:
                length_dimensionality = {'[length]': 1}
                coords_dimensional = uw.dimensionalise(
                    coords_nondim,
                    target_dimensionality=length_dimensionality
                )
                return coords_dimensional
            except ValueError:
                # Length scale not available - return raw model-unit coordinates
                return coords_nondim
        else:
            # No units - return non-dimensional coordinates
            return coords_nondim

    @property
    def coords_nd(self) -> numpy.ndarray:
        """
        Non-dimensional [0-1] coordinates for this variable's DOF locations.

        Returns raw model coordinates from PETSc without any unit wrapping.
        This is the coordinate system used by internal KDTree indexing, evaluation,
        and other algorithmic operations.

        For user-facing operations with physical units, use `.coords` which returns
        dimensional coordinates when the model has reference quantities set.

        Returns
        -------
        ndarray
            Non-dimensional [0-1] coordinates, shape (N, dim)

        Examples
        --------
        >>> # Internal algorithmic use - KDTree indexing
        >>> kd_tree = uw.kdtree.KDTree(var.coords_nd)
        >>>
        >>> # User-facing display with dimensional units
        >>> print(f"Positions: {var.coords}")  # Shows meters, km, etc.

        Notes
        -----
        This is a zero-copy operation that returns a view of the cached coordinate
        array directly from the mesh. No memory allocation or copying occurs.

        See Also
        --------
        coords : Dimensional coordinates with unit wrapping (user-facing)
        """
        # Direct access to non-dimensional coordinates from mesh cache
        # This is a ZERO-COPY operation - returns cached array directly
        return self.mesh._get_coords_for_var(self)

    # vector calculus routines - the advantage of using these inbuilt routines is
    # that they are tied to the appropriate mesh definition.

    def divergence(self):
        r"""Divergence of this variable: :math:`\nabla \cdot \mathbf{v}`.

        Uses the mesh's coordinate-aware vector calculus operators,
        which correctly handle cylindrical, spherical, or other
        non-Cartesian coordinate systems.

        Returns
        -------
        sympy.Expr or None
            Scalar divergence expression, or None if the operation fails.
        """
        try:
            return self.mesh.vector.divergence(self.sym)
        except:
            return None

    def gradient(self):
        r"""Gradient of this variable: :math:`\nabla u`.

        Uses the mesh's coordinate-aware vector calculus operators.

        Returns
        -------
        sympy.Matrix or None
            Gradient vector as row matrix, or None if the operation fails.
        """
        try:
            return self.mesh.vector.gradient(self.sym)
        except:
            return None

    def curl(self):
        r"""Curl of this variable: :math:`\nabla \times \mathbf{v}`.

        Uses the mesh's coordinate-aware vector calculus operators.

        Returns
        -------
        sympy.Matrix, sympy.Expr, or None
            Curl vector (3D) or scalar vorticity (2D), or None if fails.
        """
        try:
            return self.mesh.vector.curl(self.sym)
        except:
            return None

    def jacobian(self):
        r"""Jacobian matrix of this variable.

        Computes partial derivatives with respect to mesh coordinates:
        :math:`J_{ij} = \partial v_i / \partial x_j`.

        Returns
        -------
        sympy.Matrix
            Jacobian matrix of shape (var_dim, mesh_dim).
        """
        return self.mesh.vector.jacobian(self.sym)


# Note: EnhancedMeshVariable is imported as MeshVariable in __init__.py to avoid circular imports


class _BaseIntegrationPointVariable(_BaseMeshVariable):
    r"""A field stored at the mesh integration points (quadrature rule).

    One degree of freedom per quadrature point per cell, on the element built by
    :func:`underworld3.cython.petsc_quadrature_fe.create_delta_fe`: the basis is
    the identity on the mesh rule, so the pointwise functions read the stored
    value at each integration point with no interpolation. Values are
    *injected* here (a semi-Lagrangian history, a material property
    reconstructed from a swarm); the field is a peer of mesh and swarm
    variables, not a degree-0 mesh variable.

    Between its points the field is defined as piecewise constant on the
    nearest-integration-point partition of each cell. That is what
    ``evaluate()`` returns, and it is the only extension under which a query
    agrees with what the assembler used at that point.

    Layout: ``data`` is ``(ncells * Nq, num_components)`` in local cell order,
    point-minor; ``cell_data`` views it as ``(ncells, Nq, num_components)`` and
    ``coords`` are the physical integration points in the same order.

    Derivatives of the symbol are meaningless (the tabulated gradient is zero)
    and the JIT refuses them. Any number of components: the element is the
    scalar delta element wrapped as a vector element, dofs point-major and
    component-minor within a cell.
    """

    is_integration_point = True

    def __init__(self, varname=None, mesh=None, num_components=None, vtype=None,
                 varsymbol=None, _register=True, units=None, units_backend=None,
                 remesh_policy=None, **kwargs):
        # degree/continuous are not meaningful here; 0/False keeps the base
        # class's bookkeeping consistent with a cell-interior field.
        kwargs.pop("degree", None)
        kwargs.pop("continuous", None)
        self._ip_coords_cache = None
        super().__init__(varname=varname, mesh=mesh, num_components=num_components,
                         vtype=vtype, degree=0, continuous=False, varsymbol=varsymbol,
                         _register=_register, units=units, units_backend=units_backend,
                         remesh_policy=remesh_policy, **kwargs)

    # -- discretisation hooks -------------------------------------------------

    @property
    def _basis_key(self):
        return ("integration", self.mesh.isSimplex, self.mesh.qdegree)

    def _create_petsc_fe(self, dim, prefix):
        from underworld3.cython.petsc_quadrature_fe import create_delta_fe
        # The reference cell comes from facts every rank agrees on (the dimension
        # and the reconciled isSimplex, from which the rule itself is built), not
        # from a local cell: a rank with no cells has none to ask, and it must
        # build the same element as the others to enter the same collectives.
        polytope = {
            (1, True): PETSc.DM.PolytopeType.SEGMENT,
            (1, False): PETSc.DM.PolytopeType.SEGMENT,
            (2, True): PETSc.DM.PolytopeType.TRIANGLE,
            (2, False): PETSc.DM.PolytopeType.QUADRILATERAL,
            (3, True): PETSc.DM.PolytopeType.TETRAHEDRON,
            (3, False): PETSc.DM.PolytopeType.HEXAHEDRON,
        }[(dim, bool(self.mesh.isSimplex))]
        return create_delta_fe(
            self.mesh.integration_rule, polytope,
            name=f"{prefix}integration_point_fe", num_components=self.num_components,
        )

    # -- geometry ---------------------------------------------------------------

    @property
    def integration_points(self):
        """Physical integration points, ``(ncells, Nq, cdim)``, local cell order."""
        if self._ip_coords_cache is None or self._ip_coords_cache[0] != self.mesh._topology_version:
            from underworld3.cython.petsc_quadrature_fe import cell_quadrature_points
            pts = cell_quadrature_points(self.mesh.dm, self.mesh.integration_rule)
            self._ip_coords_cache = (self.mesh._topology_version, pts)
        return self._ip_coords_cache[1]

    @property
    def num_points_per_cell(self):
        return self.integration_points.shape[1]

    @property
    def cell_data(self):
        """``data`` viewed as ``(ncells, Nq, num_components)``."""
        Nq = self.num_points_per_cell
        return self.data.reshape(-1, Nq, self.num_components)

    # -- evaluation ---------------------------------------------------------------

    def _nearest_point_values(self, coords_nd, cells):
        """Values at ``coords_nd`` by the nearest integration point of the
        owning cell ``cells`` (local index; -1 or None means unowned -> the
        nearest point anywhere on this rank)."""
        coords_nd = numpy.asarray(coords_nd, dtype=float).reshape(-1, self.mesh.cdim)
        n = coords_nd.shape[0]
        vals = numpy.empty((n, self.num_components), dtype=float)
        if n == 0:
            return vals
        ipc = self.integration_points
        cdat = numpy.asarray(self.data).reshape(ipc.shape[0], ipc.shape[1], self.num_components)
        cells = None if cells is None else numpy.asarray(cells).reshape(-1)
        owned = numpy.ones(n, dtype=bool) if cells is None else (cells >= 0)
        if cells is None:
            owned[:] = False
        if owned.any():
            cc = cells[owned]
            d2 = ((ipc[cc] - coords_nd[owned][:, None, :]) ** 2).sum(axis=-1)
            j = d2.argmin(axis=1)
            vals[owned] = cdat[cc, j]
        if (~owned).any():
            vals[~owned] = self.rbf_interpolate(coords_nd[~owned])
        return vals

    def rbf_interpolate(self, new_coords, nnn=None, p=1, verbose=False, **kwargs):
        """Nearest integration point on this rank (the exterior / unowned-point rule)."""
        new_coords = numpy.asarray(new_coords, dtype=float).reshape(-1, self.mesh.cdim)
        ipc = self.integration_points.reshape(-1, self.mesh.cdim)
        if ipc.shape[0] == 0:
            return numpy.full((new_coords.shape[0], self.num_components), numpy.nan)
        import underworld3 as uw
        tree = uw.kdtree.KDTree(ipc)
        _, idx = tree.query(new_coords, k=1)
        return numpy.asarray(self.data).reshape(-1, self.num_components)[numpy.asarray(idx).reshape(-1)]
