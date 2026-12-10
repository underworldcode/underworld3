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

import numpy as np
import sympy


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

    Collective: every rank calls it with the same expression.
    """
    from underworld3.function._function import (UnderworldAppliedFunction,
                                                UnderworldAppliedFunctionDeriv)
    from underworld3.function.expressions import unwrap_expression

    _refuse_a_manifold(mesh)
    is_matrix = isinstance(expression, sympy.MatrixBase)
    matrix = sympy.Matrix(expression) if is_matrix else sympy.Matrix([[expression]])
    matrix = matrix.applyfunc(lambda e: sympy.sympify(unwrap_expression(e, mode="nondimensional")))
    if any(entry.atoms(sympy.Derivative) for entry in matrix):
        raise ValueError(
            "evaluate_at_integration_points: the expression holds an unevaluated "
            "derivative; differentiate a field through its symbol (u.sym.jacobian, "
            "u.sym.diff), which the update reads at each cell's own points.")

    points = integration_points(mesh)
    ncells, Nq, cdim = points.shape
    flat = points.reshape(-1, cdim)
    n = flat.shape[0]

    atoms = set()
    for entry in matrix:
        atoms |= entry.atoms(UnderworldAppliedFunction)
    atoms = sorted(atoms, key=lambda a: (a.meshvar().clean_name, str(a)))
    # the one collective step, on every rank before any can raise: the fields'
    # values into the mesh's local vector. Each field is then sampled on this
    # rank's own cells, with no point location and no communication.
    mesh.update_lvec()

    sampled = {}            # a continuous field -> (values, gradients) at the points
    arguments, values = [], []
    for atom in atoms:
        var = atom.meshvar()
        if var.mesh is not mesh:
            raise ValueError(
                f"evaluate_at_integration_points: {var.name} lives on another mesh "
                f"than the one whose integration points were asked for.")
        derivative = isinstance(atom, UnderworldAppliedFunctionDeriv)
        if getattr(var, "is_integration_point", False):
            if derivative:
                raise ValueError(
                    f"evaluate_at_integration_points: {var.name} is stored at the "
                    "integration points and has no gradient; an update may read its "
                    "value, not its derivative.")
            column = np.asarray(var.data).reshape(-1, var.num_components)[:, atom.component]
        else:
            if var not in sampled:
                sampled[var] = _sample_on_cells(var, mesh)
            B, D = sampled[var]
            column = D[:, atom.component, atom.diffindex] if derivative else B[:, atom.component]
        arguments.append(atom)
        values.append(np.asarray(column, dtype=float))

    coordinates = list(mesh.CoordinateSystem.N)[:cdim]
    arguments += coordinates
    values += [flat[:, i] for i in range(cdim)]

    dummies = [sympy.Dummy() for _ in arguments]
    replaced = matrix.xreplace(dict(zip(arguments, dummies)))
    leftover = set()
    for entry in replaced:
        leftover |= entry.free_symbols
    leftover -= set(dummies)
    if leftover:
        raise ValueError(
            f"evaluate_at_integration_points: the expression depends on "
            f"{sorted(map(str, leftover))}, which is neither a field of the mesh nor "
            "a coordinate.")

    out = np.empty((n,) + matrix.shape, dtype=float)
    for (i, j), entry in np.ndenumerate(np.array(replaced.tolist(), dtype=object)):
        function = sympy.lambdify(dummies, entry, modules="numpy")
        out[:, i, j] = np.broadcast_to(np.asarray(function(*values), dtype=float), (n,))
    out = out.reshape((ncells, Nq) + matrix.shape)
    return out if is_matrix else out[..., 0, 0]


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


def _refuse_another_dimension(name, var, expression):
    """Raise if both the state and the value carry units, of different
    dimensions. A value without units is taken in model units, as everywhere."""
    import underworld3 as uw
    declared, given = uw.get_units(var), uw.get_units(expression)
    if declared is None or given is None:
        return
    declared, given = uw.units(str(declared)), uw.units(str(given))
    if declared.dimensionality != given.dimensionality:
        raise ValueError(
            f"IntegrationPointState.update: {name!r} is declared in {declared:~}, "
            f"and its value is in {given:~}, of another dimension.")


def _sample_on_cells(var, mesh):
    """A field's values ``(n, nc)`` and gradients ``(n, nc, dim)`` at the
    integration points, in local cell order, point-minor: each cell's own basis
    at the rule's reference points."""
    from underworld3.function._dmfield_wrapper import DMFieldEvaluator
    evaluator = DMFieldEvaluator()
    try:
        evaluator.create(mesh, var)
        B, D = evaluator.evaluate_on_cells(mesh, var, mesh.integration_rule, gradient=True)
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
        ``VECTOR``, ``TENSOR`` or ``SYM_TENSOR``).
    prefix : str
        Prefixed to each variable's name, so two owners on one mesh do not
        share storage.
    """

    def __init__(self, mesh, declarations, prefix="state"):
        import underworld3 as uw
        _refuse_a_manifold(mesh)
        self.mesh = mesh
        self._variables = {}
        self._descriptions = {}
        dim = mesh.dim
        components = {uw.VarType.SCALAR: 1, uw.VarType.VECTOR: dim,
                      uw.VarType.TENSOR: dim * dim,
                      uw.VarType.SYM_TENSOR: dim * (dim + 1) // 2}
        for name, declaration in declarations.items():
            vtype, description, *rest = declaration
            if vtype not in components:
                raise ValueError(
                    f"IntegrationPointState: {name!r} has type {vtype}; a state is a "
                    "SCALAR, VECTOR, TENSOR or SYM_TENSOR.")
            units = rest[0] if rest else None
            self._variables[name] = uw.discretisation.IntegrationPointVariable(
                f"{prefix}_{name}", mesh, num_components=components[vtype], vtype=vtype,
                units=units)
            self._descriptions[name] = description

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
        refused: its values would land on the wrong points. Collective."""
        import os
        import underworld3 as uw
        for var in self._variables.values():
            path = os.path.join(outputPath, f"{filename}.mesh.{var.clean_name}.{index:05d}.h5")
            expected = var.num_points_per_cell * var.num_components
            stored = uw.mpi.comm.bcast(
                _dofs_per_cell(path, var.clean_name) if uw.mpi.rank == 0 else None, root=0)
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
        unknown = [name for name in values if name not in self._variables]
        if unknown:
            raise KeyError(f"IntegrationPointState has no {unknown}; it holds "
                           f"{sorted(self._variables)}")
        new = {}
        for name in self._variables:            # declaration order, on every rank
            if name not in values:
                continue
            var = self._variables[name]
            value = values[name]
            if isinstance(value, sympy.MatrixBase):
                expression = value
            elif isinstance(value, (list, tuple)):
                expression = sympy.Matrix(value)
            else:
                expression = sympy.Matrix([[value]])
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
            import underworld3 as uw
            if var.vtype == uw.VarType.SYM_TENSOR:
                expression = (expression + expression.T) / 2
            _refuse_another_dimension(name, var, expression)
            new[name] = evaluate_at_integration_points(expression, self.mesh)
        for name, value in new.items():
            var = self._variables[name]
            data = np.asarray(var.data).reshape(-1, var.num_components)
            flat = value.reshape((data.shape[0],) + var.sym.shape)
            for (i, j), atom in np.ndenumerate(np.array(var.sym.tolist(), dtype=object)):
                data[:, atom.component] = flat[:, i, j]
            var.data[...] = data.reshape(var.data.shape)
