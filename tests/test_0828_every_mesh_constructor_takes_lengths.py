"""Every mesh constructor takes its lengths as quantities (#1486).

With a reference length of 1000 km, ``CubedSphere`` and
``SegmentedSphericalShell`` built a radius of 6370 km as 6.37e9 m, 1000 times
too big, with no error, and ``SphericalShell`` refused km. A quantity that is
not a length built a mesh, hung the mesher, or failed with an ``IndexError``.
``RegionalGeographicBox`` with no reference quantities took a depth of 1 s as
1 km, and dropped the unit of a depth given in metres.

Every constructor in ``uw.meshing`` now passes each length through one helper
that converts a length and refuses anything else, naming the argument. The
table below lists every constructor and its lengths; a test fails when a new
constructor, or a new length argument, is not in it.

Each constructor is built once per mode with one length in metres and the rest
in km (a mixed-unit case), and checked against the radii it should have. Every
length argument is then given a time, one at a time, and must be refused before
the mesher starts.
"""
import inspect

import numpy as np
import pytest
import underworld3 as uw
from underworld3.scaling import _scaling

pytestmark = [pytest.mark.level_2, pytest.mark.tier_a]

q = uw.quantity


def _references(length_km=1000):
    uw.get_default_model().set_reference_quantities(
        length=q(length_km, "km"), viscosity=q(1e21, "Pa*s"),
        velocity=q(1, "cm/year"), temperature=q(1000, "K"))


@pytest.fixture(autouse=True)
def _clean_scaling():
    """Each test starts and ends with no model scales and the module defaults."""
    uw.reset_default_model()
    uw.use_nondimensional_scaling(False)
    _scaling.COEFFICIENTS = None
    yield
    uw.reset_default_model()
    uw.use_nondimensional_scaling(False)
    _scaling.COEFFICIENTS = None


@pytest.fixture(params=["references", "no-references"])
def mode(request):
    if request.param == "references":
        _references()
    return request.param


def _km(v):
    return q(v, "km")


def _m(v):
    return q(v, "m")


def _patch_points():
    """A triangle inside the patch box, in model units (BoxInternalPatch takes
    its polygon as coordinates, not as quantities)."""
    km = np.array([[1000, 300, 500], [1500, 300, 500], [1250, 700, 500]], dtype=float)
    return np.vectorize(lambda v: float(uw.scaling.non_dimensionalise(_km(v))))(km)


_BOX2 = dict(minCoords=(_m(500_000), _km(0)), maxCoords=(_km(2000), _km(1000)))
_BOX2_RADII = (5e5, np.hypot(2e6, 1e6))

_SHELL = dict(radiusOuter=_km(6370), radiusInner=_m(3_480_000))
_SHELL_RADII = (3.48e6, 6.37e6)

# Earth-like radii at the WGS84 surface over the default box (35 to 30 S),
# 0 to 400 km deep; measured from the box built with plain km depths, which
# is how the box is documented and which this change leaves alone.
_GEO_RADII_M = (5962279.85859374, 6372824.342719932)

# name -> (keyword arguments, length arguments, (smallest, largest) distance
# from the origin in metres; None where the mesh reaches the centre)
SPECS = {
    "UnstructuredSimplexBox": (
        dict(_BOX2, cellSize=_km(500)),
        ["minCoords", "maxCoords", "cellSize"], _BOX2_RADII),
    "StructuredQuadBox": (
        dict(_BOX2, elementRes=(2, 2)),
        ["minCoords", "maxCoords"], _BOX2_RADII),
    "BoxInternalBoundary": (
        dict(_BOX2, elementRes=(2, 2), zelementRes=(1, 1), zintCoord=_km(400),
             simplex=True, cellSize=_km(500)),
        ["cellSize", "minCoords", "maxCoords", "zintCoord"], _BOX2_RADII),
    "BoxInternalPatch": (
        dict(minCoords=(_m(500_000), _km(0), _km(0)),
             maxCoords=(_km(2000), _km(1000), _km(1000)),
             cellSize=_km(500), patch_points=_patch_points,
             patch_cellSize=_km(250), grading_distance=_km(1000)),
        ["cellSize", "minCoords", "maxCoords", "patch_cellSize", "grading_distance"],
        (5e5, np.sqrt(6) * 1e6)),
    "Annulus": (
        dict(_SHELL, cellSize=_km(1500), cellSizeOuter=_km(1500), cellSizeInner=_km(1500)),
        ["radiusOuter", "radiusInner", "cellSize", "cellSizeOuter", "cellSizeInner"],
        _SHELL_RADII),
    "SegmentofAnnulus": (
        dict(_SHELL, cellSize=_km(1500), angleExtent=90),
        ["radiusOuter", "radiusInner", "cellSize"], _SHELL_RADII),
    "AnnulusWithSpokes": (
        dict(_SHELL, cellSizeOuter=_km(1500), cellSizeInner=_km(1500)),
        ["radiusOuter", "radiusInner", "cellSizeOuter", "cellSizeInner"], _SHELL_RADII),
    "AnnulusInternalBoundary": (
        dict(_SHELL, radiusInternal=_km(5000), cellSize=_km(1500),
             cellSize_Outer=_km(1500), cellSize_Inner=_km(1500),
             cellSize_Internal=_km(1500)),
        ["radiusOuter", "radiusInternal", "radiusInner", "cellSize",
         "cellSize_Outer", "cellSize_Inner", "cellSize_Internal"], _SHELL_RADII),
    "DiscInternalBoundaries": (
        dict(radiusUpper=_km(6370), radiusInternal=_km(5000), radiusLower=_m(3_480_000),
             cellSize=_km(1500), cellSize_Upper=_km(1500), cellSize_Lower=_km(1500),
             cellSize_Internal=_km(1500), cellSize_Centre=_km(1500)),
        ["radiusUpper", "radiusInternal", "radiusLower", "cellSize", "cellSize_Upper",
         "cellSize_Lower", "cellSize_Internal", "cellSize_Centre"], (None, 6.37e6)),
    "SphericalShell": (
        dict(_SHELL, cellSize=_km(3000)),
        ["radiusOuter", "radiusInner", "cellSize"], _SHELL_RADII),
    "SphericalManifold": (
        dict(radius=_km(6370), cellSize=_m(3e6)),
        ["radius", "cellSize"], (6.37e6, 6.37e6)),
    "SphericalShellInternalBoundary": (
        dict(_SHELL, radiusInternal=_km(5000), cellSize=_km(3000)),
        ["radiusOuter", "radiusInternal", "radiusInner", "cellSize"], _SHELL_RADII),
    "SegmentofSphere": (
        dict(_SHELL, cellSize=_km(3000), centroid=(_km(0), _km(0), _m(0))),
        ["radiusOuter", "radiusInner", "cellSize", "centroid"], _SHELL_RADII),
    "CubedSphere": (
        dict(_SHELL, numElements=2),
        ["radiusOuter", "radiusInner"], _SHELL_RADII),
    "SegmentedSphericalShell": (
        dict(_SHELL, cellSize=_km(3000)),
        ["radiusOuter", "radiusInner", "cellSize"], _SHELL_RADII),
    "SegmentedSphericalBall": (
        dict(radius=_km(6370), cellSize=_m(3e6)),
        ["radius", "cellSize"], (None, 6.37e6)),
    "RegionalSphericalBox": (
        dict(_SHELL, numElementsLon=2, numElementsLat=2, numElementsDepth=2),
        ["radiusOuter", "radiusInner"], _SHELL_RADII),
    "RegionalGeographicBox": (
        dict(depth_range=(_km(0), _m(400_000)), numElements=(2, 2, 2)),
        ["depth_range"], _GEO_RADII_M),
}

# Constructors that refuse every call, so take no lengths: QuarterAnnulus was
# removed (#1442); SegmentedSphericalSurface2D needs the native coordinates
# removed in #1283.
REMOVED = {"QuarterAnnulus", "SegmentedSphericalSurface2D"}

# Argument names that hold a length; a constructor argument matching one of
# these must be listed in SPECS.
_LENGTHY = ("radius", "cellsize", "coords", "coord", "centroid", "depth",
            "distance", "thickness", "width", "height")
# names that match but are not lengths
_NOT_LENGTHS = {"coordinatesNative", "numElementsDepth"}


def _constructors():
    return sorted(n for n in dir(uw.meshing)
                  if n[:1].isupper() and inspect.isfunction(getattr(uw.meshing, n)))


def _kwargs(name):
    kw, _lengths, _radii = SPECS[name]
    return {k: (v() if callable(v) and not hasattr(v, "units") else v) for k, v in kw.items()}


def _radii_in_metres(mesh, name, mode):
    coords = mesh.X.coords
    if getattr(coords, "units", None) is not None:
        coords = coords.to("m")
    r = np.linalg.norm(np.asarray(coords, dtype=float), axis=1)
    if name == "RegionalGeographicBox" and mode == "no-references":
        r = r * 1000.0          # the box is in km without references, as documented
    return r.min(), r.max()


# --- the table covers every constructor and every length argument -----------

def test_every_constructor_is_in_the_table():
    assert set(_constructors()) == set(SPECS) | REMOVED


@pytest.mark.parametrize("name", sorted(SPECS))
def test_every_length_argument_is_in_the_table(name):
    params = inspect.signature(getattr(uw.meshing, name)).parameters
    lengthy = {p for p in params
               if any(t in p.lower() for t in _LENGTHY) and p not in _NOT_LENGTHS}
    assert lengthy <= set(SPECS[name][1]), \
        f"{name}: length arguments not in the table: {sorted(lengthy - set(SPECS[name][1]))}"


# --- a mesh from lengths in km and m has the radii it was given ------------

@pytest.mark.timeout(300)
@pytest.mark.parametrize("name", sorted(SPECS))
def test_a_mesh_from_lengths_with_units_has_the_given_size(name, mode, tmp_path, request):
    if mode == "no-references" and name in _OCC_SPHERES:
        request.applymarker(pytest.mark.xfail(strict=True, reason=_OCC_SPHERE_LIMIT))
    # a file of its own: the shared mesh cache names some meshes alike
    # (CubedSphere and RegionalSphericalBox, Annulus and AnnulusWithSpokes)
    mesh = getattr(uw.meshing, name)(**_kwargs(name), filename=str(tmp_path / f"{name}.msh"))
    rmin, rmax = _radii_in_metres(mesh, name, mode)
    want_min, want_max = SPECS[name][2]
    assert rmax == pytest.approx(want_max, rel=1e-6)
    if want_min is not None:
        assert rmin == pytest.approx(want_min, rel=1e-6)


# Spheres built on the mesher's sphere primitive leave their surfaces without
# elements once the radius reaches about 6e5 in model units (6.37e4 meshes,
# 6.37e5 does not), whatever the units: an Earth-sized sphere in metres, as a
# model with no reference quantities has, does not mesh. This predates #1486,
# where a radius in km without references lost its unit and stayed small.
_OCC_SPHERES = {"SphericalShell", "SphericalManifold", "SphericalShellInternalBoundary"}
_OCC_SPHERE_LIMIT = ("the mesher leaves a sphere's surfaces empty at radii of about "
                     "6e5 and above in model units (an Earth radius in metres)")

_SMALL_SPHERES = {
    "SphericalShell": (
        dict(radiusOuter=_km(63.7), radiusInner=_m(34_800), cellSize=_km(30)),
        (3.48e4, 6.37e4)),
    "SphericalManifold": (
        dict(radius=_km(63.7), cellSize=_m(30_000)), (6.37e4, 6.37e4)),
    "SphericalShellInternalBoundary": (
        dict(radiusOuter=_km(63.7), radiusInternal=_km(50), radiusInner=_m(34_800),
             cellSize=_km(30)),
        (3.48e4, 6.37e4)),
}


@pytest.mark.timeout(300)
@pytest.mark.parametrize("name", sorted(_SMALL_SPHERES))
def test_a_small_sphere_in_km_without_references_is_in_metres(name, tmp_path):
    """The same constructors at a size the mesher takes, with no references:
    a radius in km is built in metres (its unit was dropped)."""
    kw, (want_min, want_max) = _SMALL_SPHERES[name]
    mesh = getattr(uw.meshing, name)(**kw, filename=str(tmp_path / f"{name}.msh"))
    rmin, rmax = _radii_in_metres(mesh, name, "no-references")
    assert (rmin, rmax) == (pytest.approx(want_min, rel=1e-6), pytest.approx(want_max, rel=1e-6))


# --- a quantity that is not a length is refused, naming the argument -------

def _wrong_dimension_cases():
    for name in sorted(SPECS):
        for arg in SPECS[name][1]:
            yield pytest.param(name, arg, id=f"{name}-{arg}")


@pytest.mark.timeout(60)
@pytest.mark.parametrize("name, arg", list(_wrong_dimension_cases()))
def test_a_length_that_is_not_a_length_is_refused(name, arg, mode):
    kw = _kwargs(name)
    if isinstance(kw[arg], tuple):
        kw[arg] = (q(1, "s"),) + tuple(kw[arg][1:])
    else:
        kw[arg] = q(1, "s")
    with pytest.raises(ValueError, match=fr"{arg}.*must be a length"):
        getattr(uw.meshing, name)(**kw)
