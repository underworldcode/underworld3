"""Triangulations of spherical gmsh surfaces that are the convex hull of their nodes (#946)."""
import numpy as np


def _flip_creased_sphere_edges(centre=(0.0, 0.0, 0.0)):
    r"""Make gmsh's triangulation of every spherical surface the convex hull of its nodes.

    gmsh meshes a sphere in a parameter plane, (longitude, latitude) for an OCC sphere.
    Near a pole it can join four neighbouring nodes along the long diagonal of their
    quadrilateral instead of the short one, and a structured surface splits every
    quadrilateral the same way whatever its shape. Either way the surface creases toward
    the centre. Where the domain lies outside the surface (the inner wall of a shell,
    either side of an internal surface), the pocket under the crease is meshed as one
    cell whose four vertices are on the sphere. Refinement snaps the midpoint of the
    creased edge outward onto the sphere, past the midpoint of the cell's other
    diagonal, and folds the cell's children (#946).

    An edge is creased when the far vertex of one of its triangles lies outside the
    plane of the other, on the side away from the centre. Flipping the edge to the other
    diagonal removes the crease. On a closed sphere, repeating until no edge is creased
    leaves the convex hull of the nodes, their spherical Delaunay triangulation;
    the flips terminate as Lawson's do. Four nodes on one circle tie and are left alone.
    Edges of curves embedded in a surface are never flipped. An edge on a curve that
    bounds the surface has one triangle in it and is not flipped either, so a wall
    made of patches is locally convex inside each patch, not necessarily across them.

    The surfaces flipped are those whose triangle nodes are all at one distance from
    ``centre``. Call it on gmsh's current model between ``generate(2)`` and
    ``generate(3)``: the volume mesh is then built on the flipped surfaces.

    Parameters
    ----------
    centre : tuple of float
        The centre of the spheres.
    """
    import gmsh

    centre = np.asarray(centre, dtype=float)
    node_tags, xyz, _ = gmsh.model.mesh.getNodes()
    coords = np.zeros((int(node_tags.max()) + 1, 3))
    coords[node_tags] = xyz.reshape(-1, 3)

    for _, surface in gmsh.model.getEntities(2):
        _, nodes = gmsh.model.mesh.getElementsByType(2, surface)
        if nodes.size == 0:
            continue
        radius = np.linalg.norm(coords[nodes] - centre, axis=1)
        if radius.max() - radius.min() > 1.0e-9 * radius.max():
            continue
        fixed = set()
        for dim, curve in gmsh.model.mesh.getEmbedded(2, surface):
            if dim == 1:
                _, lines = gmsh.model.mesh.getElementsByType(1, curve)
                fixed |= {frozenset(line) for line in lines.reshape(-1, 2)}
        triangles = nodes.reshape(-1, 3).astype(np.int64, copy=True)
        while _flip_creased_edges_once(triangles, coords, centre, fixed):
            pass
        gmsh.model.mesh.removeElements(2, surface)
        gmsh.model.mesh.addElementsByType(surface, 2, [], np.ravel(triangles))


def _generate_volume_on_convex_spheres(centre=(0.0, 0.0, 0.0)):
    """Mesh gmsh's current model: the surfaces, then every spherical surface flipped
    to the convex hull of its nodes (:func:`_flip_creased_sphere_edges`), then the
    volume on them (#946). Call it in place of ``gmsh.model.mesh.generate(3)`` in a
    generator whose walls are spheres about ``centre``."""
    import gmsh

    gmsh.model.mesh.generate(2)
    _flip_creased_sphere_edges(centre)
    gmsh.model.mesh.generate(3)


def _flip_creased_edges_once(triangles, coords, centre, fixed):
    """One sweep over the creased edges of a consistently oriented triangulation, flipping
    each, in place; returns the number of flips. A triangle changed in this sweep waits
    for the next one, so every flip sees its two triangles as they are."""
    # Stable sorting groups copies of each undirected edge. Only pairs
    # are eligible, so patch boundaries and non-manifold edges stay fixed.
    tri = np.asarray(triangles)
    u = tri.ravel()
    v = np.roll(tri, -1, axis=1).ravel()
    stride = len(coords)
    keys = np.minimum(u, v) * stride + np.maximum(u, v)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    starts = np.flatnonzero(np.r_[True, sorted_keys[1:] != sorted_keys[:-1], True])
    pairs = starts[:-1][np.diff(starts) == 2]
    if fixed:
        locked = [int(min(e)) * stride + int(max(e)) for e in fixed]
        pairs = pairs[~np.isin(sorted_keys[pairs], locked)]
    # Visit candidate flips in the original triangle/edge order. Restrict
    # floating-point work arrays to one block even on multi-million-face walls.
    pairs = pairs[np.argsort(order[pairs])]
    changed = np.zeros(len(tri), dtype=bool)
    for start in range(0, len(pairs), 65536):
        pos = pairs[start:start + 65536]
        left, right = order[pos], order[pos + 1]
        i, j = left // 3, right // 3
        a, b = u[left], v[left]
        c = tri[i, (left + 2) % 3]
        d = tri[j, (right + 2) % 3]
        x, y, z = coords[a], coords[b], coords[c]
        normal = np.cross(y - x, z - x)
        far = coords[d] - x
        rise = np.einsum("ij,ij->i", normal, far)
        rise[np.einsum("ij,ij->i", normal, x + y + z - 3 * centre) < 0] *= -1
        tol = 1.e-12 * np.linalg.norm(normal, axis=1) * np.linalg.norm(far, axis=1)
        for h in np.flatnonzero(rise > tol):
            if changed[i[h]] or changed[j[h]]:
                continue
            triangles[i[h]] = [a[h], d[h], c[h]]
            triangles[j[h]] = [d[h], b[h], c[h]]
            changed[i[h]] = changed[j[h]] = True
    return int(changed.sum()) // 2
