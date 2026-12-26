"""A sparse swarm's proxy reads a stated value where there are no particles.

``SwarmVariable(..., proxy_location="cells", proxy_empty=value)``: a cell that
holds no particles, and every cell of a rank that holds none, takes ``value``.
A swarm seeded only where a field is non-zero (damage made along a fault) needs
absence to mean the field's background value. Without ``proxy_empty`` an empty
cell keeps its previous fit, and on the first fit takes a linear fit to the
nearest particles anywhere, so a sparse field never reads its background away
from its particles.

The nodal proxy (``proxy_location="nodes"``) takes ``proxy_empty`` with
``proxy_empty_radius``: a node with no particle within that distance takes the
stated value; the others reconstruct from their nearest particles as before,
including those of neighbouring ranks (the shadow particles).

Serial cases here; the parallel ones (a rank with no particles, a rank with one,
cells beside an empty rank) are in
``tests/parallel/test_1403_swarm_proxy_empty_parallel.py``.
"""

import numpy as np
import pytest

import underworld3 as uw
from underworld3.utilities.cell_polynomial_projection import CellPolynomialProjector
from underworld3.utilities import rbf_stencil

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

EMPTY = -2.5          # not zero, so it cannot be mistaken for an unset proxy


def field(xy):
    """Linear in x and y: a degree-1 cell fit reproduces it to rounding."""
    return 1.0 + 2.0 * xy[:, 0] + 3.0 * xy[:, 1]


# Interior points of the reference triangle, in PETSc's [-1, 1] frame shifted by
# one: six per cell, more than the five a degree-1 fit needs to count as dense.
_REF = np.array([[0.3, 0.3], [0.8, 0.3], [0.3, 0.8], [0.55, 0.55], [0.9, 0.6], [0.6, 0.9]])


def band_points(mesh, in_band):
    """Six interior points in every local cell whose centroid ``in_band`` selects."""
    from underworld3.utilities.cell_polynomial_projection import cell_affine_maps

    v0, invJ, _ = cell_affine_maps(mesh.dm)
    if v0.shape[0] == 0:
        return np.zeros((0, 2)), np.zeros((0, 2))
    J = np.linalg.inv(invJ)
    centroids = v0 + np.einsum("cij,j->ci", J, np.full(2, 2.0 / 3.0))
    pick = np.flatnonzero(in_band(centroids))
    pts = (v0[pick][:, None, :] + np.einsum("cij,pj->cpi", J[pick], _REF)).reshape(-1, 2)
    return pts, centroids


def sparse_swarm(mesh, points, **kw):
    swarm = uw.swarm.Swarm(mesh)
    var = uw.swarm.SwarmVariable("damage", swarm, 1, proxy_location="cells", proxy_degree=1, **kw)
    swarm.add_particles_with_coordinates(np.ascontiguousarray(points, dtype=float))
    coords = np.asarray(swarm._particle_coordinates.data).reshape(-1, 2)
    var.array[:, 0, 0] = field(coords)
    return swarm, var


def proxy_by_cell(var):
    """The refreshed proxy, one row per local cell: (centroid, mean of its dofs)."""
    uw.function.global_evaluate(var.sym[0], np.array([[0.5, 0.5]]))   # agreed refresh
    proxy = var._meshVar
    P = CellPolynomialProjector(proxy)
    U = np.asarray(proxy.data).reshape(P.ncells, P.Nb)
    return P.centroids, U.mean(axis=1)


def diagonal_band(c, half_width=0.12):
    return np.abs(c[:, 1] - c[:, 0]) < half_width


@pytest.fixture
def mesh():
    uw.reset_default_model()
    return uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=1.0 / 16, regular=False)


def test_a_sparse_band_reads_the_stated_value_away_from_its_particles(mesh):
    points, _ = band_points(mesh, diagonal_band)
    swarm, var = sparse_swarm(mesh, points, proxy_empty=EMPTY)
    centroids, values = proxy_by_cell(var)
    band = diagonal_band(centroids)
    assert band.any() and (~band).any()
    # the band's cells reproduce the linear field (the mean of a P1 cell's dofs is its centroid value)
    assert np.allclose(values[band], field(centroids[band]), atol=1e-8), \
        np.abs(values[band] - field(centroids[band])).max()
    # every cell clear of the band reads the stated value, not a fit to far particles
    assert np.all(values[~band] == EMPTY), np.unique(values[~band])[:5]


def test_one_particle_alone_gives_its_cell_its_value(mesh):
    target = np.array([[0.37, 0.61]])
    swarm, var = sparse_swarm(mesh, target, proxy_empty=0.0)
    var.array[:, 0, 0] = 7.0
    centroids, values = proxy_by_cell(var)
    nonzero = np.flatnonzero(values != 0.0)
    assert len(nonzero) == 1, len(nonzero)
    assert values[nonzero[0]] == pytest.approx(7.0, abs=1e-9)


def test_proxy_empty_and_its_radius_are_refused_where_they_do_not_apply(mesh):
    swarm = uw.swarm.Swarm(mesh)
    # the nodal proxy needs the radius that says what "no particle" means
    with pytest.raises(ValueError, match="proxy_empty_radius"):
        uw.swarm.SwarmVariable("d1", swarm, 1, proxy_location="nodes", proxy_empty=0.0)
    # a radius without proxy_empty, or on the cells proxy, means nothing
    with pytest.raises(ValueError, match="proxy_empty_radius"):
        uw.swarm.SwarmVariable("d2", swarm, 1, proxy_location="nodes", proxy_empty_radius=0.08)
    with pytest.raises(ValueError, match="proxy_empty_radius"):
        uw.swarm.SwarmVariable("d3", swarm, 1, proxy_location="cells", proxy_empty=0.0,
                               proxy_empty_radius=0.08)


def test_the_default_leaves_the_cells_proxy_unchanged(mesh):
    """proxy_empty=None is the fit without it, bit for bit, including the empty cells.
    Both swarms are kept alive while their proxies are read."""
    points, _ = band_points(mesh, diagonal_band)
    swarm_plain, plain = sparse_swarm(mesh, points)
    swarm_explicit, explicit = sparse_swarm(mesh, points, proxy_empty=None)
    centroids, a = proxy_by_cell(plain)
    _, b = proxy_by_cell(explicit)
    assert np.array_equal(a, b)
    # the band's cells fit the field, so the comparison is between real fits
    band = diagonal_band(centroids)
    assert np.allclose(a[band], field(centroids[band]), atol=1e-8)
    # and without proxy_empty an empty cell is NOT set to a stated value: it carries a patch fit
    assert not np.any(a[~band] == EMPTY)


# --- the nodal proxy ---------------------------------------------------------------

RADIUS = 0.08


def nodal_swarm(mesh, points, **kw):
    swarm = uw.swarm.Swarm(mesh)
    var = uw.swarm.SwarmVariable("damage_n", swarm, 1, proxy_location="nodes", proxy_degree=1, **kw)
    swarm.add_particles_with_coordinates(np.ascontiguousarray(points, dtype=float))
    var.array[:, 0, 0] = field(np.asarray(swarm._particle_coordinates.data).reshape(-1, 2))
    return swarm, var


def proxy_by_node(var):
    """The refreshed nodal proxy: (node coordinates, values)."""
    uw.function.global_evaluate(var.sym[0], np.array([[0.5, 0.5]]))   # agreed refresh
    proxy = var._meshVar
    return np.asarray(proxy.coords).reshape(-1, 2), np.asarray(proxy.data).reshape(-1)


def nearest_particle(nodes, particles):
    return np.sqrt(((nodes[:, None, :] - particles[None, :, :]) ** 2).sum(-1)).min(axis=1)


def test_nodes_clear_of_a_sparse_band_read_the_stated_value(mesh):
    """Each node reads only the particles within the radius: with its whole stencil (the
    6 nearest) inside, the fit, which reproduces the linear field; with some inside, their
    bounded mean; with none, the stated value.

    A node just off the band's edge can have its whole stencil inside the radius yet lie
    outside it, all six particles to one side: its fit amplifies past the proxy's limit
    (#1443) and is re-solved on a wider stencil (linear-exact again) or takes
    inverse-distance weights (within its own particles' range)."""
    points, _ = band_points(mesh, diagonal_band)
    swarm, var = nodal_swarm(mesh, points, proxy_empty=EMPTY, proxy_empty_radius=RADIUS)
    nodes, values = proxy_by_node(var)
    d = np.sqrt(((nodes[:, None, :] - points[None, :, :]) ** 2).sum(-1))
    ds = np.sort(d, axis=1)
    full, none = ds[:, 5] <= RADIUS, ds[:, 0] > RADIUS
    partial = ~full & ~none
    assert full.any() and none.any() and partial.any()
    stencil = points[np.argsort(d, axis=1)[:, :6]]
    w, _ = rbf_stencil.linear_exact_weights(nodes, stencil)
    fits = full & (np.abs(w).sum(axis=1) <= rbf_stencil.PROXY_AMPLIFICATION_LIMIT)
    gated = full & ~fits
    assert fits.any()
    assert np.allclose(values[fits], field(nodes[fits]), atol=1e-8), \
        np.abs(values[fits] - field(nodes[fits])).max()
    fp = field(points)
    # a gated node is linear-exact (the wider stencil recovered it) or within its own
    # six particles' range (inverse-distance weights)
    own = fp[np.argsort(d, axis=1)[:, :6]]
    exact = np.abs(values - field(nodes)) <= 1e-8
    held = (values >= own.min(axis=1) - 1e-12) & (values <= own.max(axis=1) + 1e-12)
    assert np.all((exact | held)[gated]), values[gated & ~exact & ~held]
    lo = np.array([fp[row <= RADIUS].min() for row in d[partial]])
    hi = np.array([fp[row <= RADIUS].max() for row in d[partial]])
    assert np.all((values[partial] >= lo - 1e-12) & (values[partial] <= hi + 1e-12))
    # every node with no particle within the radius reads the stated value
    assert np.all(values[none] == EMPTY), np.unique(values[none])[:5]


def test_one_particle_gives_the_nodes_within_the_radius_its_value(mesh):
    target = np.array([[0.37, 0.61]])
    swarm, var = nodal_swarm(mesh, target, proxy_empty=0.0, proxy_empty_radius=RADIUS)
    var.array[:, 0, 0] = 7.0
    nodes, values = proxy_by_node(var)
    near = nearest_particle(nodes, target) <= RADIUS
    assert near.any()
    assert np.allclose(values[near], 7.0, atol=1e-12)
    assert np.all(values[~near] == 0.0)


def test_the_default_leaves_the_nodal_proxy_unchanged(mesh):
    """proxy_empty=None is the nodal fit without it, bit for bit (both swarms alive)."""
    points, _ = band_points(mesh, diagonal_band)
    swarm_plain, plain = nodal_swarm(mesh, points)
    swarm_explicit, explicit = nodal_swarm(mesh, points, proxy_empty=None)
    nodes, a = proxy_by_node(plain)
    _, b = proxy_by_node(explicit)
    assert np.array_equal(a, b)
    # without proxy_empty the band's field reaches every node, however far from it
    far = nearest_particle(nodes, points) > RADIUS
    assert far.any() and not np.any(a[far] == EMPTY)


# --- proxy_order: a bounded nodal reconstruction for a field with a step ------------


def step_band(mesh):
    """Points in the diagonal band carrying 10 on one side of its centre line and 1 on the other."""
    points, _ = band_points(mesh, diagonal_band)
    values = np.where(points[:, 1] > points[:, 0], 10.0, 1.0)
    return points, values


def _step_proxy(mesh, **kw):
    points, values = step_band(mesh)
    swarm = uw.swarm.Swarm(mesh)
    var = uw.swarm.SwarmVariable("step", swarm, 1, proxy_location="nodes", proxy_degree=1,
                                 proxy_empty=0.0, proxy_empty_radius=RADIUS, **kw)
    swarm.add_particles_with_coordinates(np.ascontiguousarray(points))
    xy = np.asarray(swarm._particle_coordinates.data).reshape(-1, 2)
    var.array[:, 0, 0] = np.where(xy[:, 1] > xy[:, 0], 10.0, 1.0)
    nodes, values_n = proxy_by_node(var)
    near = nearest_particle(nodes, points) <= RADIUS
    return swarm, var, values_n[near]


def test_order_zero_keeps_every_node_within_the_step(mesh):
    swarm, var, fitted = _step_proxy(mesh, proxy_order=0)
    assert fitted.min() >= 1.0 - 1e-12 and fitted.max() <= 10.0 + 1e-12, (fitted.min(), fitted.max())


def test_order_one_is_the_default_and_overshoots_a_step(mesh):
    """The default (order 1, linear-exact) is unchanged; across a step its affine
    tail carries nodes past the neighbouring values, which is why order 0 exists."""
    swarm_d, var_d, default = _step_proxy(mesh)
    swarm_1, var_1, one = _step_proxy(mesh, proxy_order=1)
    assert np.array_equal(default, one)
    assert default.min() < 1.0 or default.max() > 10.0


def test_proxy_order_is_zero_or_one(mesh):
    swarm = uw.swarm.Swarm(mesh)
    with pytest.raises(ValueError, match="proxy_order"):
        uw.swarm.SwarmVariable("o2", swarm, 1, proxy_location="nodes", proxy_order=2)
    # order 0 is a nodal reconstruction: refused where there is none, not ignored
    for location in ("cells", "integration_points"):
        with pytest.raises(ValueError, match="proxy_order"):
            uw.swarm.SwarmVariable(f"o0_{location}", swarm, 1, proxy_location=location, proxy_order=0)


# --- proxy_empty and proxy_empty_radius in a units model ----------------------------


@pytest.fixture
def units_box():
    """A 10 km box, with reference quantities 10 km and 2 MPa (a stress of 2 MPa is 1 in model units)."""
    uw.reset_default_model()
    uw.get_default_model().set_reference_quantities(
        length=uw.quantity(10, "km"), velocity=uw.quantity(5, "mm/year"), pressure=uw.quantity(2, "MPa"))
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(uw.quantity(0, "km"),) * 2,
                                             maxCoords=(uw.quantity(10, "km"),) * 2,
                                             cellSize=uw.quantity(1, "km"))
    yield mesh
    uw.reset_default_model()


def _one_particle_proxy(mesh, location, **kw):
    swarm = uw.swarm.Swarm(mesh)
    var = uw.swarm.SwarmVariable("stress", swarm, 1, units="MPa", proxy_location=location,
                                 proxy_degree=1, **kw)
    swarm.add_particles_with_coordinates(np.array([[0.5, 0.5]]))        # model units
    var.array[:, 0, 0] = uw.quantity(6, "MPa")                            # 3 in model units
    uw.function.global_evaluate(var.sym[0], np.array([[0.5, 0.5]]))
    nodes = np.asarray(var._meshVar.coords_nd).reshape(-1, 2)              # model units, as the radius is
    return swarm, var, np.asarray(var._meshVar.data).reshape(-1), nodes


@pytest.mark.parametrize("location", ["cells", "nodes"])
@pytest.mark.parametrize("empty", [uw.quantity(2, "MPa"), uw.quantity(2e6, "Pa")], ids=["MPa", "Pa"])
def test_a_stated_value_with_units_is_read_in_the_variables_units(units_box, location, empty):
    """2 MPa or 2e6 Pa is 1 in model units, wherever there are no particles."""
    kw = dict(proxy_empty_radius=uw.quantity(1, "km")) if location == "nodes" else {}
    swarm, var, values, _ = _one_particle_proxy(units_box, location, proxy_empty=empty, **kw)
    assert np.isclose(values, 1.0).sum() > 0.5 * len(values)
    assert not np.any(np.isclose(values, 4.0))              # the number 2 read as 2 x 2 MPa


@pytest.mark.parametrize("radius", [uw.quantity(1, "km"), uw.quantity(1000, "m")], ids=["km", "m"])
def test_a_radius_with_units_is_a_length_in_model_units(units_box, radius):
    """1 km (or 1000 m) is 0.1 in model units: only nodes within it of the particle are fitted."""
    swarm, var, values, nodes = _one_particle_proxy(units_box, "nodes", proxy_empty=0.0,
                                                    proxy_empty_radius=radius)
    near = np.sqrt(((nodes - 0.5) ** 2).sum(axis=1)) <= 0.1
    assert near.any() and (~near).any()
    assert np.allclose(values[near], 3.0) and np.all(values[~near] == 0.0)


def test_a_stated_value_or_radius_of_the_wrong_dimension_is_refused(units_box):
    swarm = uw.swarm.Swarm(units_box)
    with pytest.raises(ValueError, match="proxy_empty must be in the variable's units"):
        uw.swarm.SwarmVariable("w1", swarm, 1, units="MPa", proxy_location="cells",
                               proxy_empty=uw.quantity(2, "km"))
    with pytest.raises(ValueError, match="proxy_empty_radius must be in a length"):
        uw.swarm.SwarmVariable("w2", swarm, 1, units="MPa", proxy_location="nodes", proxy_empty=0.0,
                               proxy_empty_radius=uw.quantity(1, "s"))
    with pytest.raises(ValueError, match="the variable has none"):
        uw.swarm.SwarmVariable("w3", swarm, 1, proxy_location="cells", proxy_empty=uw.quantity(2, "MPa"))


@pytest.mark.parametrize("radius", [0.0, -0.1])
def test_a_radius_that_is_not_positive_is_refused(mesh, radius):
    swarm = uw.swarm.Swarm(mesh)
    with pytest.raises(ValueError, match="must be positive"):
        uw.swarm.SwarmVariable("r", swarm, 1, proxy_location="nodes", proxy_empty=0.0,
                               proxy_empty_radius=radius)


def test_a_quantity_is_refused_without_reference_quantities(mesh):
    """With no reference quantities there are no units to read a quantity in: a radius of
    1 km would silently become 1000 model units. Refused, as a variable with units is."""
    swarm = uw.swarm.Swarm(mesh)
    with pytest.raises(ValueError, match="no reference"):
        uw.swarm.SwarmVariable("q1", swarm, 1, proxy_location="nodes", proxy_empty=0.0,
                               proxy_empty_radius=uw.quantity(1, "km"))
    with pytest.raises(ValueError, match="no reference"):
        uw.swarm.SwarmVariable("q2", swarm, 1, proxy_location="cells", proxy_empty=uw.quantity(2, "MPa"))
    # plain numbers are model units, as before
    uw.swarm.SwarmVariable("q3", swarm, 1, proxy_location="nodes", proxy_empty=0.0, proxy_empty_radius=0.08)


# --- proxy_sampling="project": the lumped projection --------------------------------


def projected(mesh, points, values_of, **kw):
    swarm = uw.swarm.Swarm(mesh)
    var = uw.swarm.SwarmVariable("proj", swarm, 1, proxy_location="nodes", proxy_degree=1,
                                 proxy_sampling="project", **kw)
    swarm.add_particles_with_coordinates(np.ascontiguousarray(points, dtype=float))
    var.array[:, 0, 0] = values_of(np.asarray(swarm._particle_coordinates.data).reshape(-1, 2))
    nodes, values = proxy_by_node(var)
    return swarm, var, nodes, values


def test_project_is_exact_for_a_constant_and_bounded_across_a_step(mesh):
    rng = np.random.default_rng(5)
    P = rng.uniform(0, 1, (3000, 2))
    swarm_c, var_c, nodes, values = projected(mesh, P, lambda xy: np.full(len(xy), 3.25), proxy_empty=0.0)
    assert np.allclose(values[values != 0.0], 3.25, atol=1e-12)
    band = P[np.abs(P[:, 1] - P[:, 0]) < 0.1]
    swarm_s, var_s, nodes, values = projected(mesh, band, lambda xy: np.where(xy[:, 1] > xy[:, 0], 10.0, 1.0),
                                              proxy_empty=0.0)
    fitted = values[values != 0.0]
    assert fitted.min() >= 1.0 - 1e-12 and fitted.max() <= 10.0 + 1e-12, (fitted.min(), fitted.max())


def test_project_keeps_each_side_of_a_split_fault():
    """A particle reaches only its own cell's nodes, so the two copies of a node split
    by a fault read their own side's value; the nearest-particle fit mixes them."""
    uw.reset_default_model()
    box = uw.meshing.UnstructuredSimplexBox(minCoords=(0, 0), maxCoords=(1, 1), cellSize=1 / 12, regular=False)
    faulted = box.add_fault(("F", np.array([[0.5, 0.2], [0.5, 0.8]])))
    rng = np.random.default_rng(7)
    P = rng.uniform(0, 1, (4000, 2))
    P = P[(np.abs(P[:, 0] - 0.5) < 0.12) & (np.abs(P[:, 0] - 0.5) > 1e-3) & (P[:, 1] > 0.15) & (P[:, 1] < 0.85)]
    swarm, var, nodes, values = projected(faulted, P, lambda xy: np.where(xy[:, 0] < 0.5, 1.0, 10.0),
                                          proxy_empty=0.0)
    on = (np.abs(nodes[:, 0] - 0.5) < 1e-9) & (nodes[:, 1] > 0.25) & (nodes[:, 1] < 0.75)
    keys = np.round(nodes[on], 9)
    split = [np.sort(values[on][np.all(keys == k, axis=1)]) for k in np.unique(keys, axis=0)]
    assert split and all(len(v) == 2 and np.allclose(v, [1.0, 10.0]) for v in split), split


def test_a_node_below_the_minimum_weight_takes_the_stated_value(mesh):
    """One particle near a cell's vertex: the far vertices get tiny basis weights and,
    under proxy_min_weight, the stated value."""
    from underworld3.utilities.cell_polynomial_projection import cell_affine_maps
    v0, invJ, _ = cell_affine_maps(mesh.dm)
    J = np.linalg.inv(invJ[0])
    p = (v0[0] + J @ np.array([0.02, 0.02]))[None, :]      # near the cell's first vertex
    swarm, var, nodes, values = projected(mesh, p, lambda xy: np.full(len(xy), 7.0),
                                          proxy_empty=0.0, proxy_min_weight=0.05)
    assert np.sum(values == 7.0) == 1, np.unique(values)


def test_project_options_are_refused_where_they_do_not_apply(mesh):
    swarm = uw.swarm.Swarm(mesh)
    with pytest.raises(ValueError, match="proxy_degree=1"):
        uw.swarm.SwarmVariable("p2", swarm, 1, proxy_location="nodes", proxy_degree=2,
                               proxy_sampling="project")
    with pytest.raises(ValueError, match="continuous P1"):
        uw.swarm.SwarmVariable("pd", swarm, 1, proxy_location="nodes", proxy_degree=1,
                               proxy_continuous=False, proxy_sampling="project")
    with pytest.raises(ValueError, match="does not apply to proxy_sampling='project'"):
        uw.swarm.SwarmVariable("po", swarm, 1, proxy_location="nodes", proxy_degree=1,
                               proxy_sampling="project", proxy_order=0)
    with pytest.raises(ValueError, match="proxy_min_weight"):
        uw.swarm.SwarmVariable("pm", swarm, 1, proxy_location="nodes", proxy_min_weight=0.1)
    with pytest.raises(ValueError, match="proxy_empty_radius"):
        uw.swarm.SwarmVariable("pr", swarm, 1, proxy_location="nodes", proxy_sampling="project",
                               proxy_empty=0.0, proxy_empty_radius=0.08)


@pytest.mark.parametrize("empty", [uw.quantity(2, "MPa"), uw.quantity(2e6, "Pa")], ids=["MPa", "Pa"])
def test_project_reads_a_stated_value_with_units_in_the_variables_units(units_box, empty):
    """The projection takes proxy_empty through the same conversion: 2 MPa is 1 in model units."""
    swarm, var, values, _ = _one_particle_proxy(units_box, "nodes", proxy_sampling="project",
                                                proxy_empty=empty)
    assert np.isclose(values, 1.0).sum() > 0.5 * len(values)
    assert not np.any(np.isclose(values, 4.0))
