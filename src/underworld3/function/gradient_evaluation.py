"""
Gradient evaluation at arbitrary coordinates.

This module provides functions for evaluating gradients of mesh variables
at arbitrary coordinates, with two methods offering different accuracy/cost tradeoffs.

Methods
-------
Two gradient evaluation methods are available:

1. **Interpolant (Clement)**: Fast gradient recovery via vertex averaging.

   - Accuracy: O(h) - first order convergence
   - Cost: No linear solve required, just local averaging
   - Best for: Quick estimates, RBF evaluation, error indicators
   - Reference: Clément, P. (1975). "Approximation by finite element functions
     using local regularization". RAIRO Analyse numérique, 9(R-2), 77-84.

2. **Projection (L2)**: Solve a mass matrix system for optimal L2 gradient.

   - Accuracy: O(h²) for smooth solutions
   - Cost: Requires solving linear system (cached for repeated calls)
   - Best for: High accuracy requirements, PETSc evaluation path

Comparison
----------
| Method       | Name          | Accuracy | Cost         | Use Case                |
|--------------|---------------|----------|--------------|-------------------------|
| Interpolant  | "interpolant" | O(h)     | No solve     | Quick estimates, RBF    |
| Projection   | "projection"  | O(h²)    | Linear solve | High accuracy, PETSc    |

Default Routing
---------------
When called via `uw.function.evaluate()`:
- `rbf=True` (RBF path): defaults to "interpolant" (fast)
- `rbf=False` (PETSc path): defaults to "projection" (accurate)

Caching
-------
The projection method caches gradient variables on the mesh to avoid repeated
setup costs. Subsequent solves use `zero_init_guess=False` for warm-starting.
"""

import numpy as np
from petsc4py import PETSc


def evaluate_gradient(scalar_var, coords, method="interpolant", component=None):
    """
    Evaluate gradient of a mesh variable at arbitrary coordinates.

    Computes the gradient of a MeshVariable (or one of its components) and
    evaluates it at the specified coordinates.

    Parameters
    ----------
    scalar_var : MeshVariable
        Field to compute gradient of. Can be scalar (num_components=1) or
        vector/tensor field. For multi-component fields, use `component`
        parameter to specify which component's gradient to compute.
    coords : array-like
        Coordinates at which to evaluate gradient, shape (n_points, dim).
        Can be numpy array or UnitAwareArray.
    method : str, optional
        Gradient computation method:
        - "interpolant": Clement interpolant (O(h) accurate, no solve). Default.
        - "projection": L2 projection (O(h²) accurate, requires solve).
    component : int or None, optional
        For multi-component fields, which component to compute gradient of.
        If None and field has multiple components, raises ValueError.
        For scalar fields, this parameter is ignored.

    Returns
    -------
    ndarray
        Gradient values at requested coordinates, shape (n_points, dim).
        gradient[i, j] = ∂f/∂xⱼ at coords[i].

    Notes
    -----
    **Interpolant (Clement) Method**: Uses PETSc's
    `DMPlexComputeGradientClementInterpolant` which averages cell-wise gradients
    at vertices. This is O(h) accurate - error halves when mesh resolution doubles.
    Fast but limited to first-order accuracy. A continuous field is recovered
    from its vertex values (as P1); a discontinuous field from its own element,
    cell by cell (a degree-0 field has zero gradient in every cell). An
    integration-point variable has no element to differentiate and is refused.

    **Projection (L2) Method**: Solves a mass matrix system to find the optimal
    L2 projection of the gradient onto the finite element space. This is O(h²)
    accurate for smooth solutions. The projection is cached on the mesh for
    repeated calls, using the previous solution as initial guess.

    Examples
    --------
    >>> mesh = uw.meshing.StructuredQuadBox(elementRes=(16, 16))
    >>> T = uw.discretisation.MeshVariable('T', mesh, 1)
    >>> T.array[:, 0, 0] = T.coords[:, 0]**2  # T = x²
    >>>
    >>> # Fast gradient (O(h))
    >>> grad_fast = evaluate_gradient(T, coords, method="interpolant")
    >>>
    >>> # Accurate gradient (O(h²))
    >>> grad_accurate = evaluate_gradient(T, coords, method="projection")

    See Also
    --------
    uw.systems.Projection : Direct L2 projection for explicit control
    uw.function.evaluate : General function evaluation

    References
    ----------
    .. [1] Clément, P. (1975). "Approximation by finite element functions
       using local regularization". RAIRO Analyse numérique, 9(R-2), 77-84.
    """
    if method == "interpolant":
        return _evaluate_gradient_interpolant(scalar_var, coords, component)
    elif method == "projection":
        return _evaluate_gradient_projection(scalar_var, coords, component)
    else:
        raise ValueError(
            f"Unknown gradient method: '{method}'. "
            f"Use 'interpolant' (fast, O(h)) or 'projection' (accurate, O(h²))"
        )


def _clement_source(var, component, mesh, prefix):
    """The scalar field a Clement recovery differentiates: a scratch DM
    holding one component of ``var``, its FE, and its local vector.

    A continuous field is sampled at the mesh vertices and recovered as P1,
    as before. A discontinuous field stores every dof on its cells, so it has
    no vertex values to sample (the first ``n_vertices`` dofs of its vector
    are the first cells' dofs, and recovering from them returned noise,
    #1363): it is handed to PETSc on a discontinuous element of its own
    degree, whose cell gradients the recovery averages at each vertex.

    Returns ``(scratch_dm, fe, lvec)``; the caller destroys all three.
    """
    if getattr(var, "is_integration_point", False):
        raise ValueError(
            f"{var.name!r} holds values at integration points, with no element "
            f"to differentiate. Build the swarm variable with "
            f"proxy_location='cells' for a field with a gradient, or take its "
            f"derivative through uw.function.evaluate, which fits it per cell."
        )
    num_components = var.num_components
    field_degree = var.degree
    options = PETSc.Options()

    continuous = getattr(var, "continuous", True)
    if continuous:
        if field_degree == 1 and num_components == 1:
            values = var._lvec.getArray().copy()
        else:
            values = _evaluate_field_at_vertices(var, component, mesh)
        options.setValue(f"{prefix}petscspace_degree", 1)
        options.setValue(f"{prefix}petscdualspace_lagrange_continuity", True)
    else:
        # the components of each dof are interleaved, as for any Plex field
        values = var._lvec.getArray().reshape(-1, num_components)[
            :, 0 if component is None else component].copy()
        options.setValue(f"{prefix}petscspace_degree", field_degree)
        options.setValue(f"{prefix}petscdualspace_lagrange_continuity", False)
        # the variable's own element sets this (only active if discontinuous)
        options.setValue(f"{prefix}petscdualspace_lagrange_node_endpoints", False)

    scratch_dm = mesh.dm.clone()
    fe = PETSc.FE().createDefault(
        mesh.dim, 1, mesh.isSimplex, mesh.qdegree, prefix, PETSc.COMM_SELF,
    )
    scratch_dm.addField(fe)
    scratch_dm.createDS()

    lvec = scratch_dm.createLocalVec()
    expected_size = lvec.getLocalSize()
    if len(values) != expected_size:
        lvec.destroy()
        scratch_dm.destroy()
        fe.destroy()
        raise ValueError(
            f"Size mismatch: the Clement source has {len(values)} entries, "
            f"expected {expected_size}. Field degree={field_degree}, "
            f"num_components={num_components}, continuous={continuous}"
        )
    lvec.setArray(values)
    return scratch_dm, fe, lvec


def _evaluate_gradient_interpolant(scalar_var, coords, component=None):
    """
    Evaluate gradient via Clement interpolant (fast, O(h) accurate).

    Uses PETSc's DMPlexComputeGradientClementInterpolant which averages
    cell-wise gradients at vertices. A scratch DM is used internally to
    avoid polluting the mesh's DM.

    Parameters
    ----------
    scalar_var : MeshVariable
        Field to compute gradient of.
    coords : array-like
        Coordinates at which to evaluate gradient.
    component : int or None
        For multi-component fields, which component.

    Returns
    -------
    ndarray
        Gradient values, shape (n_points, dim).
    """
    import underworld3 as uw

    mesh = scalar_var.mesh
    # a swarm proxy is refreshed here, on every rank together: this reads
    # its vector directly (.sym does not refresh)
    from underworld3.swarm import _sync_swarms_holding
    _sync_swarms_holding(mesh, [scalar_var])

    # Handle multi-component fields
    num_components = scalar_var.num_components
    if num_components > 1:
        if component is None:
            raise ValueError(
                f"Field '{scalar_var.name}' has {num_components} components. "
                f"Specify which component's gradient to compute using component=0, 1, ..."
            )
        if component < 0 or component >= num_components:
            raise ValueError(
                f"component={component} out of range for field with {num_components} components"
            )

    # Convert coords to numpy array if needed
    if hasattr(coords, 'magnitude'):
        coords_nd = uw.scaling.non_dimensionalise(coords)
        coords_array = np.asarray(coords_nd, dtype=np.float64)
    else:
        coords_array = np.asarray(coords, dtype=np.float64)

    if coords_array.ndim == 1:
        coords_array = coords_array.reshape(1, -1)

    n_points = coords_array.shape[0]

    scalar_scratch_dm, scalar_fe, scalar_lvec = _clement_source(
        scalar_var, component, mesh, "_scratch_scalar_")

    # Compute Clement gradient at mesh nodes
    cdm = scalar_scratch_dm.getCoordinateDM()
    grad_vec = cdm.createLocalVec()
    grad_vec.zeroEntries()

    result = scalar_scratch_dm.computeGradientClementInterpolant(scalar_lvec, grad_vec)
    gradient_at_nodes = result.getArray().copy()

    # Cleanup scratch objects
    scalar_lvec.destroy()
    scalar_scratch_dm.destroy()
    scalar_fe.destroy()

    # Interpolate gradient to requested coordinates
    n_vertices = mesh.X.coords.shape[0]
    gradient_reshaped = gradient_at_nodes.reshape(n_vertices, mesh.dim)

    cells = mesh.get_closest_cells(coords_array)
    outarray = np.zeros((n_points, mesh.dim), dtype=np.float64)

    for i in range(n_points):
        cell = cells[i]
        point = coords_array[i]

        try:
            closure = mesh.dm.getTransitiveClosure(cell)[0]
            vertices = [v for v in closure if mesh.dm.getPointDepth(v) == 0]

            if len(vertices) >= mesh.dim + 1:
                vertex_coords_cell = np.array([mesh.dm.getCoordinatesLocal().getArray()[
                    mesh.dm.getCoordinateSection().getOffset(v):
                    mesh.dm.getCoordinateSection().getOffset(v) + mesh.dim
                ] for v in vertices[:mesh.dim + 1]])

                vertex_grads = np.array([gradient_reshaped[v - mesh.dm.getDepthStratum(0)[0]]
                                         for v in vertices[:mesh.dim + 1]])

                bary = _compute_barycentric(point, vertex_coords_cell)
                outarray[i] = np.sum(bary[:, np.newaxis] * vertex_grads, axis=0)
            else:
                outarray[i] = gradient_reshaped[vertices[0] - mesh.dm.getDepthStratum(0)[0]]
        except Exception:
            outarray[i] = gradient_reshaped[0]

    grad_vec.destroy()
    return outarray


def _evaluate_gradient_projection(scalar_var, coords, component=None):
    """
    Evaluate gradient via L2 projection (accurate, O(h²)).

    Creates a cached gradient MeshVariable and projector on the mesh.
    Subsequent calls reuse the cached objects and warm-start the solve
    from the previous solution.

    Parameters
    ----------
    scalar_var : MeshVariable
        Field to compute gradient of.
    coords : array-like
        Coordinates at which to evaluate gradient.
    component : int or None
        For multi-component fields, which component.

    Returns
    -------
    ndarray
        Gradient values, shape (n_points, dim).
    """
    import underworld3 as uw

    mesh = scalar_var.mesh
    # a swarm proxy is refreshed here, on every rank together: this reads
    # its vector directly (.sym does not refresh)
    from underworld3.swarm import _sync_swarms_holding
    _sync_swarms_holding(mesh, [scalar_var])
    dim = mesh.dim

    # Handle multi-component fields
    num_components = scalar_var.num_components
    if num_components > 1:
        if component is None:
            raise ValueError(
                f"Field '{scalar_var.name}' has {num_components} components. "
                f"Specify which component's gradient to compute using component=0, 1, ..."
            )
        if component < 0 or component >= num_components:
            raise ValueError(
                f"component={component} out of range for field with {num_components} components"
            )

    # Convert coords to numpy array if needed
    if hasattr(coords, 'magnitude'):
        coords_nd = uw.scaling.non_dimensionalise(coords)
        coords_array = np.asarray(coords_nd, dtype=np.float64)
    else:
        coords_array = np.asarray(coords, dtype=np.float64)

    if coords_array.ndim == 1:
        coords_array = coords_array.reshape(1, -1)

    n_points = coords_array.shape[0]

    # Cache key based on variable and component
    comp_suffix = f"_c{component}" if component is not None else ""
    cache_name = f"_grad_proj_{scalar_var.name}{comp_suffix}"

    # Initialize gradient cache on mesh if not present
    if not hasattr(mesh, '_gradient_cache'):
        mesh._gradient_cache = {}

    # Get or create cached projectors for each gradient component
    if cache_name not in mesh._gradient_cache:
        # Determine degree for gradient variable
        # For P1 source, gradient is P0 (constant per cell) but we project to P1
        # For higher order, use degree-1 but at least 1
        grad_degree = max(1, scalar_var.degree - 1)

        # Build symbolic expression for the source field component
        if num_components == 1:
            source_sym = scalar_var.sym[0, 0]
        else:
            source_sym = scalar_var.sym[component, 0]

        # Create projector for each spatial dimension
        projectors = []
        for d in range(dim):
            # Create gradient component variable
            proj_var = uw.discretisation.MeshVariable(
                f"{cache_name}_d{d}", mesh, num_components=1, degree=grad_degree
            )

            # Create projector
            projector = uw.systems.Projection(mesh, proj_var)
            projector.uw_function = source_sym.diff(mesh.X[d])
            projector.smoothing = 0.0

            projectors.append((proj_var, projector))

        mesh._gradient_cache[cache_name] = {
            'projectors': projectors,
            'source_var': scalar_var,
            'component': component,
        }

    cache = mesh._gradient_cache[cache_name]

    # Solve projections cold: the gradient must not depend on what an earlier
    # call left in the cached projector (#1298's increment rule stops a warm
    # projection on its own increment from that state)
    for proj_var, projector in cache['projectors']:
        projector.solve(zero_init_guess=True)

    # Evaluate gradient components at coordinates
    result = np.zeros((n_points, dim), dtype=np.float64)
    for d, (proj_var, _) in enumerate(cache['projectors']):
        result[:, d] = uw.function.evaluate(proj_var.sym, coords_array).flatten()

    return result


def _compute_barycentric(point, vertices):
    """
    Compute barycentric coordinates of a point within a simplex.

    Parameters
    ----------
    point : ndarray
        Query point, shape (dim,).
    vertices : ndarray
        Simplex vertices, shape (dim+1, dim).

    Returns
    -------
    ndarray
        Barycentric coordinates, shape (dim+1,).
    """
    dim = len(point)
    n_vertices = len(vertices)

    if n_vertices != dim + 1:
        # Not a simplex, return uniform weights
        return np.ones(n_vertices) / n_vertices

    # Build matrix T where columns are (v_i - v_n) for i = 0..dim-1
    T = (vertices[:-1] - vertices[-1]).T  # shape (dim, dim)

    try:
        # Solve T @ lambda = (point - v_n)
        lambdas = np.linalg.solve(T, point - vertices[-1])
        # Last barycentric coordinate
        lambda_n = 1.0 - np.sum(lambdas)
        return np.append(lambdas, lambda_n)
    except np.linalg.LinAlgError:
        # Degenerate simplex, return uniform
        return np.ones(n_vertices) / n_vertices


def _evaluate_field_at_vertices(var, component, mesh):
    """
    A continuous field's values at the mesh vertices, one component.

    These are the field's own vertex dofs: the local vector itself for a P1
    scalar, otherwise read through the field's section (a continuous Lagrange
    field has one node at every vertex).

    Parameters
    ----------
    var : MeshVariable
        The mesh variable to sample.
    component : int or None
        Which component to evaluate (for multi-component fields).
    mesh : Mesh
        The mesh.

    Returns
    -------
    ndarray
        Field values at vertices, shape (n_vertices,).
    """
    num_components = var.num_components
    field_degree = var.degree

    # Get vertex count
    vertex_coords = mesh.X.coords
    n_vertices = vertex_coords.shape[0]

    # P1 scalar - return data directly
    if field_degree == 1 and num_components == 1:
        return var._lvec.getArray().copy()

    # P1 multi-component - extract the component directly from data
    if field_degree == 1:
        # Data layout: [v0_c0, v0_c1, ..., v1_c0, v1_c1, ...]
        all_data = var._lvec.getArray()
        # Reshape to (n_vertices, num_components) and extract component
        data_reshaped = all_data.reshape(n_vertices, num_components)
        return data_reshaped[:, component].copy()

    # For degree > 1, read each vertex's dofs through the field's own section.
    # Taking the first n_vertices dofs assumed the vertices are numbered first;
    # Plex numbers cells first, so wherever the cells carry dofs of their own
    # (P3 triangles, Q2 and Q3 quadrilaterals and hexahedra) those were cell
    # dofs and the recovered gradient was noise (#1363). The components of a
    # point's dofs are interleaved, as for any Plex field.
    indexset, subdm = mesh.dm.createSubDM(var.field_id)
    try:
        section = subdm.getLocalSection()
        v_start, v_end = mesh.dm.getDepthStratum(0)     # the sub-DM shares the chart
        offsets = np.array([section.getOffset(v) for v in range(v_start, v_end)],
                           dtype=np.int64)
        all_data = var._lvec.getArray()
        return all_data[offsets + (0 if component is None else component)].copy()
    finally:
        indexset.destroy()
        subdm.destroy()


def interpolate_gradients_at_coords(source_vars, coords, mesh, method="interpolant"):
    """
    Compute gradients for multiple source variables and interpolate.

    Computes gradients for each source variable using the specified method
    and evaluates at the specified coordinates.

    Parameters
    ----------
    source_vars : list of MeshVariable or list of (MeshVariable, int) tuples
        Fields needing gradient computation. For scalar fields, just pass
        the MeshVariable. For multi-component fields, pass tuples of
        (MeshVariable, component_index).
    coords : array-like
        Coordinates at which to evaluate gradients, shape (n_points, dim).
    mesh : Mesh
        The mesh containing the variables.
    method : str, optional
        Gradient computation method:
        - "interpolant": Clement interpolant (O(h) accurate, no solve). Default.
        - "projection": L2 projection (O(h²) accurate, requires solve).

    Returns
    -------
    dict
        Mapping from (var, component) tuple to gradient array (n_points, dim).
        For scalar fields, component is 0.
        result[(var, component)][i, j] = ∂var[component]/∂xⱼ at coords[i].

    Notes
    -----
    For an expression with multiple derivatives like `T.diff(x) + v[0].diff(y)`:
    - Identifies source variables and components: {(T, 0), (v, 0)}
    - Computes gradient once per (variable, component) pair
    - Each derivative component extracted from the appropriate gradient

    This is called internally by evaluate_nd when derivatives are detected.
    """
    if not source_vars:
        return {}

    # Normalize input: convert bare variables to (var, component) tuples
    normalized_vars = []
    for item in source_vars:
        if isinstance(item, tuple):
            normalized_vars.append(item)
        else:
            # Bare variable - assume scalar (component 0)
            # For multi-component fields, caller should specify components
            var = item
            if var.num_components == 1:
                normalized_vars.append((var, 0))
            else:
                # Multi-component field passed without component spec
                # Compute gradient for all components
                for c in range(var.num_components):
                    normalized_vars.append((var, c))

    # Remove duplicates while preserving order
    seen = set()
    unique_vars = []
    for item in normalized_vars:
        if item not in seen:
            seen.add(item)
            unique_vars.append(item)

    # Evaluate gradient for each (variable, component) pair
    result = {}
    for var, component in unique_vars:
        if var.num_components == 1:
            result[(var, 0)] = evaluate_gradient(var, coords, method=method, component=None)
        else:
            result[(var, component)] = evaluate_gradient(var, coords, method=method, component=component)

    return result


def compute_clement_gradient_at_nodes(var, component=None):
    """
    Compute Clement gradient at mesh nodes only (no interpolation).

    This is the raw Clement interpolant without arbitrary point evaluation.
    Useful when you only need values at mesh nodes, e.g., for error estimation
    or visualization at node locations.

    Parameters
    ----------
    var : MeshVariable
        Field to compute gradient of. Can be scalar or multi-component.
    component : int or None, optional
        For multi-component fields, which component to compute gradient of.
        If None and field is scalar, uses the only component.
        If None and field is multi-component, raises ValueError.

    Returns
    -------
    ndarray
        Gradient at mesh nodes, shape (n_nodes, dim).
        gradient[i, j] = ∂f/∂xⱼ at node i.

    Notes
    -----
    Uses PETSc's `DMPlexComputeGradientClementInterpolant`, which averages
    each cell's gradient at the cell's vertices, weighted by cell volume.

    This is O(h) accurate - suitable for error estimation, quick visualization,
    or when higher accuracy is not required.

    A continuous field enters through its vertex values: a higher-degree
    field (P2, Q2, ...) is reduced to its vertex dofs and recovered as P1.
    A discontinuous field enters on its own element, so each cell's gradient
    is the gradient of the field in that cell (zero for a degree-0 field). An
    integration-point variable has no element to differentiate and is refused.

    Examples
    --------
    >>> T.array[:, 0, 0] = T.coords[:, 0]**2 + T.coords[:, 1]**2
    >>> grad = compute_clement_gradient_at_nodes(T)
    >>> # grad[i] ≈ [2*x_i, 2*y_i] at each node

    >>> # For vector field, specify component
    >>> grad_vx = compute_clement_gradient_at_nodes(v, component=0)
    """
    mesh = var.mesh
    # a swarm proxy is refreshed here, on every rank together: this reads
    # its vector directly (.sym does not refresh)
    from underworld3.swarm import _sync_swarms_holding
    _sync_swarms_holding(mesh, [var])

    # Handle multi-component fields
    num_components = var.num_components
    if num_components > 1:
        if component is None:
            raise ValueError(
                f"Field '{var.name}' has {num_components} components. "
                f"Specify which component's gradient to compute using component=0, 1, ..."
            )
        if component < 0 or component >= num_components:
            raise ValueError(
                f"component={component} out of range for field with {num_components} components"
            )

    # The field (one component of it) on a scratch DM, the recovery's input
    scalar_scratch_dm, scalar_fe, scalar_lvec = _clement_source(
        var, component, mesh, "_scratch_clement_")

    # Compute Clement gradient
    cdm = scalar_scratch_dm.getCoordinateDM()
    grad_vec = cdm.createLocalVec()
    grad_vec.zeroEntries()

    result = scalar_scratch_dm.computeGradientClementInterpolant(scalar_lvec, grad_vec)
    arr = result.getArray().copy()

    # Cleanup
    grad_vec.destroy()
    scalar_lvec.destroy()
    scalar_scratch_dm.destroy()
    scalar_fe.destroy()

    num_nodes = len(arr) // mesh.dim
    return arr.reshape(num_nodes, mesh.dim)
