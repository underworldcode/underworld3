r"""State at the integration points, and its exact update.

A solid law with memory (a viscous or a plastic strain) stores it where the
weak form reads it: one value per integration point of the mesh rule, in
:class:`~underworld3.discretisation.IntegrationPointVariable` fields, which the
pointwise functions read with no interpolation. At the end of a step the law's
closed-form update is evaluated at those points, from each cell's own values
and gradients of the fields it reads (PETSc's ``DMFieldEvaluateFE`` on every
cell at the rule's reference points: the element's basis there, no point
location and no projection), and written back.

Every other route projects a derivative onto a continuous field first, and
locating the points again (``DMFieldEvaluate``) put some in a neighbouring cell
on hexahedra with non-planar faces.
Measured on a P2 field: at the integration points the projected gradient
differs from the element's own by 1.0e-2 of its size on triangles at
:math:`h = 1/8`, 1.8e-1 on tetrahedra at :math:`h = 1/3` and 8.6e-3 on
quadrilaterals, where this evaluation agrees with an independent per-cell
polynomial fit to round-off (4e-14). An update that projects would drift a
stored strain by that much at every step.

The state is checkpointed with the mesh's native writer, which maps it onto
another partition by cell::

    mesh.write_timestep(name, index, outputPath=path,
                        meshVars=state.variables, petsc_reload=True,
                        create_xdmf=False)
    # later, on the mesh read back from <name>.mesh.<index>.h5:
    state.read_checkpoint(name, index, outputPath=path)

(XDMF output refuses integration-point fields, so ``create_xdmf=False``. The
reader refuses a file written with another quadrature degree.)
"""

import collections

import numpy as np
import sympy

#: The numpy functions of recent updates, by their expressions in the store's
#: argument symbols (which hold no field and no mesh), so a law stepped at a
#: constant step builds its update once. A change of step length or parameter
#: is a new expression and builds again.
_LAMBDIFIED = collections.OrderedDict()
_LAMBDIFIED_KEPT = 16


def _lambdified(arguments, matrices):
    """One numpy function of ``arguments`` returning every entry of
    ``matrices``, in order, the common subexpressions computed once."""
    key = (len(arguments), tuple(sympy.ImmutableMatrix(m) for m in matrices))
    function = _LAMBDIFIED.get(key)
    if function is None:
        entries = [entry for m in matrices for entry in m]
        function = sympy.lambdify(arguments, entries, modules="numpy", cse=True)
        _LAMBDIFIED[key] = function
        while len(_LAMBDIFIED) > _LAMBDIFIED_KEPT:
            _LAMBDIFIED.popitem(last=False)
    else:
        _LAMBDIFIED.move_to_end(key)
    return function


def integration_points(mesh):
    r"""The physical integration points of the mesh rule, ``(ncells, Nq,
    cdim)``, in local cell order and model units: the order of an
    integration-point variable's ``data``."""
    from underworld3.cython.petsc_quadrature_fe import cell_quadrature_points
    return cell_quadrature_points(mesh.dm, mesh.integration_rule)


def evaluate_at_integration_points(expression, mesh):
    r"""An expression at every integration point of ``mesh``, from each cell's
    own field values and gradients.

    Parameters
    ----------
    expression : sympy expression or Matrix
        Any expression of the mesh's fields and their first derivatives, of its
        integration-point fields (not their derivatives) and of the
        coordinates. Named expressions and quantities are unwrapped to model
        units.
    mesh : Mesh

    Returns
    -------
    numpy.ndarray
        ``(ncells, Nq)`` for a scalar, ``(ncells, Nq, rows, cols)`` for a
        Matrix, in model (nondimensional) units.

    Collective: every rank calls it with the same expression. A failure on one
    rank is raised on every rank.
    """
    is_matrix = isinstance(expression, sympy.MatrixBase)
    matrix = sympy.Matrix(expression) if is_matrix else sympy.Matrix([[expression]])
    (out,) = _evaluate(mesh, [matrix])
    return out if is_matrix else out[..., 0, 0]


def _evaluate(mesh, matrices):
    """Each Matrix of ``matrices`` at every integration point, ``(ncells, Nq,
    rows, cols)`` apiece, the fields sampled once for all of them.

    In three parts. What depends only on the expressions (the refusals) runs
    first, alike on every rank. Then the one collective step, the fields'
    values into the mesh's local vector. Then rank-local work: the geometry,
    each field sampled on this rank's own cells at the rule's points, the
    expressions evaluated. A failure there is agreed across ranks before
    anything returns, so no rank is left waiting in a later collective."""
    import underworld3 as uw
    from underworld3.function._function import (UnderworldAppliedFunction,
                                                UnderworldAppliedFunctionDeriv)
    from underworld3.function.expressions import unwrap_expression

    _refuse_a_manifold(mesh)
    matrices = [m.applyfunc(lambda e: sympy.sympify(unwrap_expression(e, mode="nondimensional")))
                for m in matrices]
    entries = [entry for m in matrices for entry in m]
    if any(entry.atoms(sympy.Derivative) for entry in entries):
        raise ValueError(
            "evaluate_at_integration_points: the expression holds an unevaluated "
            "derivative; differentiate a field through its symbol (u.sym.jacobian, "
            "u.sym.diff), which the update reads at each cell's own points.")
    atoms = set()
    for entry in entries:
        atoms |= entry.atoms(UnderworldAppliedFunction)
    atoms = sorted(atoms, key=lambda a: (a.meshvar().clean_name, str(a)))
    for atom in atoms:
        var = atom.meshvar()
        if var.mesh is not mesh:
            raise ValueError(
                f"evaluate_at_integration_points: {var.name} lives on another mesh "
                f"than the one whose integration points were asked for.")
        if (getattr(var, "is_integration_point", False)
                and isinstance(atom, UnderworldAppliedFunctionDeriv)):
            raise ValueError(
                f"evaluate_at_integration_points: {var.name} is stored at the "
                "integration points and has no gradient; an update may read its "
                "value, not its derivative.")
    coordinates = list(mesh.CoordinateSystem.N)[:mesh.cdim]
    arguments = atoms + coordinates
    # the same symbols at every call (a Dummy is equal to another of its name
    # and index), so an expression seen before finds its function
    dummies = [sympy.Dummy(f"ip{k}", dummy_index=k) for k in range(len(arguments))]
    replaced = [m.xreplace(dict(zip(arguments, dummies))) for m in matrices]
    leftover = set()
    for m in replaced:
        for entry in m:
            leftover |= entry.free_symbols
    leftover -= set(dummies)
    if leftover:
        raise ValueError(
            f"evaluate_at_integration_points: the expression depends on "
            f"{sorted(map(str, leftover))}, which is neither a field of the mesh nor "
            "a coordinate.")

    mesh.update_lvec()                   # the one collective step

    failure, outputs = None, []
    not_finite = entries_seen = 0
    try:
        from underworld3.function._dmfield_wrapper import cell_geometry
        points, inverse = cell_geometry(mesh, mesh.integration_rule)
        ncells, Nq, cdim = points.shape
        flat = points.reshape(-1, cdim)
        n = flat.shape[0]
        sampled = {}
        values = []
        for atom in atoms:
            var = atom.meshvar()
            if getattr(var, "is_integration_point", False):
                column = np.asarray(var.data).reshape(-1, var.num_components)[:, atom.component]
            else:
                if var not in sampled:
                    sampled[var] = _sample_on_cells(var, mesh, inverse)
                B, D = sampled[var]
                column = (D[:, atom.component, atom.diffindex]
                          if isinstance(atom, UnderworldAppliedFunctionDeriv)
                          else B[:, atom.component])
            values.append(np.asarray(column, dtype=float))
        values += [flat[:, i] for i in range(cdim)]
        # numpy evaluates every branch of a Piecewise: one not taken may divide by zero
        with np.errstate(divide="ignore", invalid="ignore"):
            results = iter(_lambdified(dummies, replaced)(*values))
        for m in replaced:
            out = np.empty((n,) + m.shape, dtype=float)
            for i in range(m.rows):
                for j in range(m.cols):
                    out[:, i, j] = np.broadcast_to(np.asarray(next(results), dtype=float), (n,))
            # numpy's warnings are off above, so a NaN or an infinity in a value
            # (not in a branch not taken) is counted here, and raised below on every rank
            not_finite += int(np.count_nonzero(~np.isfinite(out)))
            entries_seen += out.size
            outputs.append(out.reshape((ncells, Nq) + m.shape))
    except Exception as error:           # agreed below, then raised on every rank
        failure = error
    failed, not_finite, entries_seen = uw.mpi.comm.allreduce(
        np.array([failure is not None, not_finite, entries_seen], dtype=int))
    if failed:
        if failure is not None:
            raise failure
        raise RuntimeError("evaluate_at_integration_points: another rank failed "
                           "while evaluating; its error is raised there.")
    if not_finite:                       # before any value is written, on every rank
        raise FloatingPointError(
            f"evaluate_at_integration_points: the value is not finite (NaN or "
            f"infinite) in {not_finite} of {entries_seen} entries.")
    return outputs


def _dofs_per_cell(path, name):
    """The largest number of values a mesh point holds for ``name`` in a native
    checkpoint file: for an integration-point field, the values per cell."""
    import h5py
    import numpy as np
    with h5py.File(path, "r") as handle:
        group = handle[f"restart/petsc/topologies/uw_mesh/dms/{name}/section"]
        return int(np.asarray(group["atlasDof"]).max(initial=0))


def _refuse_a_manifold(mesh):
    if mesh.dim != mesh.cdim:
        raise NotImplementedError(
            f"integration-point state is for a volume mesh; this mesh is a "
            f"{mesh.dim}-D manifold in {mesh.cdim}-D.")


def _refuse_another_dimension(name, var, entries):
    """Raise if the state carries units and an entry of its value has another
    dimension. An exact zero is zero in any units and is taken. A plain nonzero
    number reports no dimension, so in a state with units it is refused as
    ambiguous: give it units (``uw.quantity``)."""
    import underworld3 as uw
    declared = uw.get_units(var)
    if declared is None:
        return
    declared = uw.units(str(declared))
    dimensionless = uw.units("").dimensionality
    for entry in entries:
        if getattr(entry, "is_zero", None) is True:     # a sympy zero; a quantity is checked
            continue
        given = uw.get_units(entry)
        if given is None:
            continue
        given = uw.units(str(given))
        if declared.dimensionality == given.dimensionality:
            continue
        if given.dimensionality == dimensionless:
            raise ValueError(
                f"IntegrationPointState.update: {name!r} is declared in {declared.units:~}, and "
                f"its value holds {entry}, without units (a plain number, or a "
                f"dimensionless expression). Give it units, e.g. uw.quantity(value, "
                f"\"{declared.units:~}\").")
        raise ValueError(
            f"IntegrationPointState.update: {name!r} is declared in {declared.units:~}, "
            f"and its value holds {given.units:~}, of another dimension.")


def _as_matrix(value):
    """A value as a sympy Matrix whose entries are expressions; a quantity
    (``uw.quantity``) is kept as an entry with its units, through ``sympify``."""
    import underworld3 as uw
    from underworld3.function.quantities import from_raw_pint

    def entry(item):
        item = from_raw_pint(item)
        if isinstance(item, sympy.Basic):
            return item
        if uw.get_units(item) is not None:          # a quantity: keep it, with its units
            return item
        return sympy.sympify(item)

    if isinstance(value, sympy.MatrixBase):
        return value, list(value)
    rows = value if isinstance(value, (list, tuple)) else [[value]]
    rows = [row if isinstance(row, (list, tuple)) else [row] for row in rows]
    items = [[entry(item) for item in row] for row in rows]
    flat = [item for row in items for item in row]
    nondimensional = [[_nondimensional(item) for item in row] for row in items]
    return sympy.Matrix(nondimensional), flat


def _nondimensional(item):
    """An entry as a sympy expression; a quantity as its model-unit number."""
    if isinstance(item, sympy.Basic):
        return item
    from underworld3.function.expressions import unwrap_expression
    return sympy.sympify(unwrap_expression(item, mode="nondimensional"))


def _sample_on_cells(var, mesh, inverse_jacobian):
    """A field's values ``(n, nc)`` and gradients ``(n, nc, dim)`` at the
    integration points, in local cell order, point-minor: each cell's own basis
    at the rule's reference points, gradients mapped with each point's inverse
    Jacobian (``cell_geometry``)."""
    from underworld3.function._dmfield_wrapper import DMFieldEvaluator
    evaluator = DMFieldEvaluator()
    try:
        evaluator.create(mesh, var)
        B, D = evaluator.evaluate_on_cells(mesh, var, mesh.integration_rule, inverse_jacobian)
    finally:
        evaluator.destroy()
    nc, dim = var.num_components, mesh.dim
    return B.reshape(-1, nc), D.reshape(-1, nc, dim)


class IntegrationPointState:
    r"""Named state at the integration points, and its update.

    Each entry is an :class:`~underworld3.discretisation.IntegrationPointVariable`
    of the declared type, read in a weak form through its ``sym``.
    :meth:`update` evaluates every new value first, from the state as it stands,
    then writes them all: an update reads the start-of-step state, whatever the
    order of its entries. A ``SYM_TENSOR`` entry stores the symmetric part of
    its value.

    Parameters
    ----------
    mesh : Mesh
    declarations : dict
        ``{name: (vtype, description)}`` or ``{name: (vtype, description,
        units)}``; ``vtype`` a :class:`~underworld3.VarType` (``SCALAR``,
        ``VECTOR``, ``TENSOR`` or ``SYM_TENSOR``), or its name.
    prefix : str
        Prefixed to each variable's name, so two owners on one mesh do not
        share storage.
    owner : object, optional
        The object the state belongs to (a solver). A variable name another
        owner holds on the mesh is then numbered, ``<prefix><k>_<name>``, as a
        solver's own fields are; the state starts at zero.
    """

    def __init__(self, mesh, declarations, prefix="state", owner=None):
        import underworld3 as uw
        from underworld3.discretisation.discretisation_mesh_variables import (_mark_made_by,
                                                                             _owned_name)
        _refuse_a_manifold(mesh)
        import weakref
        self.mesh = mesh
        self._owner = weakref.ref(owner) if owner is not None else None
        self._variables = {}
        self._descriptions = {}
        dim = mesh.dim
        components = {uw.VarType.SCALAR: 1, uw.VarType.VECTOR: dim,
                      uw.VarType.TENSOR: dim * dim,
                      uw.VarType.SYM_TENSOR: dim * (dim + 1) // 2}
        for name, declaration in declarations.items():
            vtype, description, *rest = declaration
            if isinstance(vtype, str) and vtype in ("SCALAR", "VECTOR", "TENSOR", "SYM_TENSOR"):
                vtype = getattr(uw.VarType, vtype)
            if vtype not in components:
                raise ValueError(
                    f"IntegrationPointState: {name!r} has type {vtype}; a state is a "
                    "SCALAR, VECTOR, TENSOR or SYM_TENSOR.")
            units = rest[0] if rest else None
            varname = (f"{prefix}_{name}" if owner is None else
                       _owned_name(mesh, f"{prefix}_{name}",
                                   lambda k, name=name: f"{prefix}{k}_{name}", owner))
            var = uw.discretisation.IntegrationPointVariable(
                varname, mesh, num_components=components[vtype], vtype=vtype, units=units)
            if owner is not None:
                _mark_made_by(var, owner)
                var.data[...] = 0.0          # a new owner's state starts at zero
            self._variables[name] = var
            self._descriptions[name] = description

    @property
    def owner(self):
        """The object the state belongs to, or ``None``."""
        return self._owner() if self._owner is not None else None

    def __getitem__(self, name):
        try:
            return self._variables[name]
        except KeyError:
            raise KeyError(f"IntegrationPointState has no {name!r}; it holds "
                           f"{sorted(self._variables)}") from None

    def __contains__(self, name):
        return name in self._variables

    @property
    def names(self):
        """The declared names, in declaration order."""
        return list(self._variables)

    @property
    def variables(self):
        """The integration-point variables, in declaration order (for a
        checkpoint's ``meshVars``)."""
        return list(self._variables.values())

    def description(self, name):
        """The declared description of ``name``."""
        return self._descriptions[name]

    def read_checkpoint(self, filename, index, outputPath=""):
        r"""Read every state variable back from the files that
        ``mesh.write_timestep(filename, index, outputPath=outputPath,
        meshVars=state.variables, petsc_reload=True, create_xdmf=False)`` wrote,
        onto this state's mesh (the mesh read back from
        ``<filename>.mesh.<index>.h5``, on any number of ranks). A file written
        with another number of points per cell (another quadrature degree) is
        refused: its values would land on the wrong points. A file rank 0
        cannot read (missing, or not a native checkpoint of this variable) is
        refused on every rank. Collective."""
        import os
        import underworld3 as uw
        for var in self._variables.values():
            path = os.path.join(outputPath, f"{filename}.mesh.{var.clean_name}.{index:05d}.h5")
            expected = var.num_points_per_cell * var.num_components
            found = None
            if uw.mpi.rank == 0:
                try:
                    found = (_dofs_per_cell(path, var.clean_name), None)
                except (OSError, KeyError) as error:   # told to every rank, raised there
                    found = (None, (type(error).__name__, str(error)))
            stored, error = uw.mpi.comm.bcast(found, root=0)
            if error is not None:
                kind = {"FileNotFoundError": FileNotFoundError, "KeyError": KeyError}.get(
                    error[0], OSError)
                raise kind(f"IntegrationPointState.read_checkpoint: cannot read "
                           f"{var.clean_name!r} from {path}: {error[1]}")
            if stored != expected:
                raise ValueError(
                    f"IntegrationPointState.read_checkpoint: {path} holds {stored} values "
                    f"per cell for {var.clean_name!r}; this mesh's rule gives {expected} "
                    f"({var.num_points_per_cell} points x {var.num_components} "
                    "components). Read it with the quadrature degree it was written with.")
            var.read_checkpoint(path, data_name=var.clean_name)

    def update(self, values):
        r"""Set each named state to an expression evaluated at the integration
        points (:func:`evaluate_at_integration_points`). All are evaluated
        before any is written. Collective."""
        import underworld3 as uw
        unknown = [name for name in values if name not in self._variables]
        if unknown:
            raise KeyError(f"IntegrationPointState has no {unknown}; it holds "
                           f"{sorted(self._variables)}")
        expressions = {}
        for name in self._variables:            # declaration order, on every rank
            if name not in values:
                continue
            var = self._variables[name]
            expression, entries = _as_matrix(values[name])
            if isinstance(values[name], (list, tuple)) and expression.shape[0] > 1 \
                    and expression.shape[1] == 1:
                expression = expression.T            # a list is a row
            if expression.shape == (1, 1) and var.sym.shape != (1, 1):
                raise ValueError(f"IntegrationPointState.update: {name!r} is "
                                 f"{var.sym.shape}, the value is a scalar.")
            if expression.shape != var.sym.shape:
                if expression.shape == var.sym.T.shape:
                    expression = expression.T
                else:
                    raise ValueError(
                        f"IntegrationPointState.update: {name!r} has shape "
                        f"{var.sym.shape}; the value has {expression.shape}.")
            _refuse_another_dimension(name, var, entries)
            if var.vtype == uw.VarType.SYM_TENSOR:
                expression = (expression + expression.T) / 2
            expressions[name] = expression
        new = dict(zip(expressions, _evaluate(self.mesh, list(expressions.values()))))
        for name, value in new.items():             # every rank, the same order
            var = self._variables[name]
            data = np.asarray(var.data).reshape(-1, var.num_components)
            flat = value.reshape((data.shape[0],) + var.sym.shape)
            for (i, j), atom in np.ndenumerate(np.array(var.sym.tolist(), dtype=object)):
                data[:, atom.component] = flat[:, i, j]
            var.data[...] = data.reshape(var.data.shape)
