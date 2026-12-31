r"""An integral is in the units it is labelled with (#1466).

With reference quantities a volume, boundary or cell-wise integral returned the
model-frame number labelled with the coordinate unit: over a 500 km box with a
500 km reference length, Integral(1) was 1 km^2 (2.5e5 km^2 is right) and the top
edge 1 km (500 km). The factor left out was (reference length / coordinate
unit)^dim, which is 1 only when the reference length is one coordinate unit;
CellWiseIntegral returned bare model numbers. Without reference quantities the
mesh is in metres, and an integral of a temperature was labelled K where
K m^2 is right. A scaling that fails now raises rather than handing back the
model-frame number.

Hand values: a box of side 500 km, T = 300 K everywhere, 4 cells a side.
"""
import numpy as np
import pytest
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

q = uw.quantity
SIDE_KM = 500.0
N = 4

# reference sets: the length scale is 500 km (the box), 1 km (one coordinate
# unit, where the old code was right), 2900 km, and 500 km given in metres
_REFERENCES = {
    "L-500km": dict(domain_depth=q(500, "km")),
    "L-1km": dict(domain_depth=q(1, "km")),
    "L-2900km": dict(domain_depth=q(2900, "km")),
    "L-in-metres": dict(domain_depth=q(5.0e5, "m")),
}
_OTHERS = dict(material_viscosity=q(1e21, "Pa*s"), plate_velocity=q(5, "cm/yr"),
               temperature_difference=q(1000, "K"))


@pytest.fixture(params=list(_REFERENCES) + ["no-references"])
def mode(request):
    uw.reset_default_model()
    strict = uw.is_strict_units_active()
    scaling = uw.is_nondimensional_scaling_active()
    if request.param == "no-references":
        uw.use_strict_units(False)
        uw.use_nondimensional_scaling(False)     # a reset leaves the flag as it was
        # A reset also leaves the scaling coefficients an earlier model set,
        # which a mesh's coordinates given as quantities are scaled by (a
        # separate fault, reported); start from the defaults here.
        import underworld3.scaling._scaling as _scaling
        _scaling.COEFFICIENTS = None
    else:
        uw.get_default_model().set_reference_quantities(
            **_REFERENCES[request.param], **_OTHERS)
    yield request.param
    uw.use_strict_units(strict)
    uw.reset_default_model()
    uw.use_nondimensional_scaling(scaling)


def _box(dim):
    mesh = uw.meshing.StructuredQuadBox(
        elementRes=(N,) * dim, minCoords=(0.0,) * dim, maxCoords=(q(SIDE_KM, "km"),) * dim)
    T = uw.discretisation.MeshVariable("T", mesh, 1, degree=1, units="K")
    T.array[...] = q(300, "K")
    return mesh, T


def _in(value, units):
    """The number of ``value`` in ``units``; a bare number is taken as SI."""
    if hasattr(value, "to"):
        return float(np.asarray(value.to(units).magnitude))
    return float(value)


def _one(mesh):
    return 1 + 0 * mesh.X[0]


@pytest.mark.parametrize("dim", [2, 3])
def test_a_volume_integral_is_the_volume(mode, dim):
    mesh, _ = _box(dim)
    got = uw.maths.Integral(mesh, _one(mesh)).evaluate()
    unit = f"km**{dim}"
    if mode == "no-references":
        assert not hasattr(got, "to")          # no units in it: a plain number, in m^dim
        assert float(got) == pytest.approx((SIDE_KM * 1e3) ** dim, rel=1e-10)
    else:
        assert _in(got, unit) == pytest.approx(SIDE_KM ** dim, rel=1e-10)


@pytest.mark.parametrize("dim", [2, 3])
def test_an_integral_of_a_temperature_is_in_kelvin_times_the_volume(mode, dim):
    mesh, T = _box(dim)
    got = uw.maths.Integral(mesh, T.sym[0]).evaluate()
    assert _in(got, f"K*km**{dim}") == pytest.approx(300 * SIDE_KM ** dim, rel=1e-10)
    with pytest.raises(Exception, match="(?i)dimension|cannot convert"):
        got.to(f"K*m**{dim + 1}")             # the wrong dimension is not taken


@pytest.mark.parametrize("dim", [2, 3])
def test_a_boundary_integral_is_the_boundary(mode, dim):
    mesh, _ = _box(dim)
    got = uw.maths.BdIntegral(mesh, _one(mesh), "Top").evaluate()
    if mode == "no-references":
        assert not hasattr(got, "to")
        assert float(got) == pytest.approx((SIDE_KM * 1e3) ** (dim - 1), rel=1e-10)
    else:
        assert _in(got, f"km**{dim - 1}") == pytest.approx(SIDE_KM ** (dim - 1), rel=1e-10)


@pytest.mark.parametrize("dim", [2, 3])
def test_a_boundary_integral_of_a_temperature(mode, dim):
    mesh, T = _box(dim)
    got = uw.maths.BdIntegral(mesh, T.sym[0], "Top").evaluate()
    assert _in(got, f"K*km**{dim - 1}") == pytest.approx(300 * SIDE_KM ** (dim - 1), rel=1e-10)


@pytest.mark.parametrize("dim", [2, 3])
def test_cell_wise_integrals_are_the_cell_volumes(mode, dim):
    mesh, T = _box(dim)
    cell_km = (SIDE_KM / N) ** dim
    ones = uw.maths.CellWiseIntegral(mesh, _one(mesh)).evaluate()
    temps = uw.maths.CellWiseIntegral(mesh, T.sym[0]).evaluate()
    if mode == "no-references":
        assert not hasattr(ones, "to")
        assert np.allclose(np.asarray(ones), cell_km * 1e3 ** dim, rtol=1e-10)
    else:
        assert np.allclose(np.asarray(ones.to(f"km**{dim}")), cell_km, rtol=1e-10)
    assert np.allclose(np.asarray(temps.to(f"K*km**{dim}")), 300 * cell_km, rtol=1e-10)


def test_a_mixed_unit_integrand_is_in_its_own_units(mode):
    """A velocity in cm/yr integrated over the box: cm/yr km^2, the hand value."""
    mesh, _ = _box(2)
    v = uw.expression("v_mix", q(5, "cm/yr"), "v")
    got = uw.maths.Integral(mesh, v * _one(mesh)).evaluate()
    assert _in(got, "cm/yr*km**2") == pytest.approx(5 * SIDE_KM ** 2, rel=1e-10)


def test_a_failed_scaling_raises(mode, monkeypatch):
    """It used to hand back the model-frame number, labelled as physical."""
    if mode == "no-references":
        pytest.skip("no scaling without reference quantities")
    mesh, T = _box(2)
    model = uw.get_default_model()

    def fails(*args, **kwargs):
        raise ValueError("no scale")
    monkeypatch.setattr(type(model), "get_scale_for_dimensionality", fails)
    with pytest.raises(Exception, match="no scale|integral"):
        uw.maths.Integral(mesh, T.sym[0]).evaluate()


def test_a_ratio_of_integrals_does_not_move(mode):
    """free_surface and rotated_bc take float() of two integrals over one boundary,
    each of an integrand with no units of its own, and divide: the length factor
    cancels, so their answers are the same as before."""
    mesh, T = _box(2)
    flux = uw.maths.BdIntegral(mesh, 3.0 * _one(mesh), "Top").evaluate()
    scale = uw.maths.BdIntegral(mesh, _one(mesh), "Top").evaluate()
    assert float(flux) / float(scale) == pytest.approx(3.0, rel=1e-10)
    if mode != "no-references":
        ratio = uw.maths.BdIntegral(mesh, T.sym[0], "Top").evaluate() / scale
        assert _in(ratio, "K") == pytest.approx(300.0, rel=1e-10)


# --- a dimensionless unit with a factor (percent, ppm) ------------------------------
# With reference quantities a percent field holding 50 % stores 50, its number in
# percent, where the fraction 0.5 is what a product needs, and the factor is lost
# from the units of a product. So an integral of it over the box was 100 times
# too big (1.25e7 km^2 for 1.25e5), ppm 1e6 times. Storage is a change of its
# own; until then the three integrals refuse such an integrand while reference
# quantities are set. Without them the field stores the fraction (SI numbers,
# #1325) and the integral is right.

_FACTOR = "dimensionless unit with a factor"


def _fraction_fields(mesh):
    pc = uw.discretisation.MeshVariable("pc", mesh, 1, degree=1, units="percent")
    pc.array[...] = q(50, "percent")
    pp = uw.discretisation.MeshVariable("pp", mesh, 1, degree=1, units="ppm")
    pp.array[...] = q(200, "ppm")
    return pc, pp


def _integrands(mesh, T, pc, pp):
    named = uw.expression(r"c_{pc}", q(50, "percent"), "a constant in percent")
    held = uw.expression(r"h_{pc}", 2 * pc.sym[0], "an expression holding a percent field")
    return {"pc": pc.sym[0], "pp": pp.sym[0], "3*pc": 3 * pc.sym[0],
            "pc*pp": pc.sym[0] * pp.sym[0], "pc*T": pc.sym[0] * T.sym[0],
            "named-constant*T": named * T.sym[0],
            "held-expression": held,
            "constant-mm/m": uw.expression(r"r_{mm}", q(1000, "mm/m"), "1") * T.sym[0]}


@pytest.mark.parametrize("integrand, want, unit", [
    ("pc", 0.5 * SIDE_KM ** 2, "km**2"),
    ("pp", 2e-4 * SIDE_KM ** 2, "km**2"),
    ("3*pc", 1.5 * SIDE_KM ** 2, "km**2"),
    ("pc*pp", 0.5 * 2e-4 * SIDE_KM ** 2, "km**2"),
    ("pc*T", 0.5 * 300 * SIDE_KM ** 2, "K*km**2"),
])
def test_an_integral_of_a_percent_or_ppm_field_without_references(integrand, want, unit):
    uw.reset_default_model()
    strict, scaling = uw.is_strict_units_active(), uw.is_nondimensional_scaling_active()
    uw.use_strict_units(False)
    uw.use_nondimensional_scaling(False)
    import underworld3.scaling._scaling as _scaling
    _scaling.COEFFICIENTS = None
    try:
        mesh, T = _box(2)
        pc, pp = _fraction_fields(mesh)
        got = uw.maths.Integral(mesh, _integrands(mesh, T, pc, pp)[integrand]).evaluate()
        if hasattr(got, "to"):
            assert _in(got, unit) == pytest.approx(want, rel=1e-10)
        else:                                      # no units on it: SI, m^2
            assert float(got) == pytest.approx(want * 1e6, rel=1e-10)
    finally:
        uw.use_strict_units(strict)
        uw.reset_default_model()
        uw.use_nondimensional_scaling(scaling)


@pytest.mark.parametrize("integrand", ["pc", "pp", "3*pc", "pc*pp", "pc*T",
                                       "named-constant*T", "held-expression",
                                       "constant-mm/m"])
@pytest.mark.parametrize("kind", ["Integral", "BdIntegral", "CellWiseIntegral"])
def test_an_integrand_in_percent_is_refused_with_references(mode, integrand, kind):
    if mode == "no-references":
        pytest.skip("without reference quantities the fraction is stored: see above")
    mesh, T = _box(2)
    pc, pp = _fraction_fields(mesh)
    fn = _integrands(mesh, T, pc, pp)[integrand]
    integral = {"Integral": lambda: uw.maths.Integral(mesh, fn),
                "BdIntegral": lambda: uw.maths.BdIntegral(mesh, fn, "Top"),
                "CellWiseIntegral": lambda: uw.maths.CellWiseIntegral(mesh, fn)}[kind]()
    with pytest.raises(ValueError, match=_FACTOR) as refused:
        integral.evaluate()
    message = str(refused.value)
    assert kind in message and "reference quantities" in message
    assert ("percent" in message or "ppm" in message or "millimeter / meter" in message), message


def test_a_plain_dimensionless_integrand_is_not_refused(mode):
    mesh, T = _box(2)
    f = uw.discretisation.MeshVariable("f", mesh, 1, degree=1, units="dimensionless")
    f.array[...] = q(0.25, "dimensionless")
    got = uw.maths.Integral(mesh, f.sym[0] * T.sym[0]).evaluate()
    want = 0.25 * 300 * SIDE_KM ** 2
    if hasattr(got, "to"):
        assert _in(got, "K*km**2") == pytest.approx(want, rel=1e-10)
    else:
        assert float(got) == pytest.approx(want * 1e6, rel=1e-10)


# --- a coordinate inside an integrand with an extra reference quantity (#1468) ---
# A density the depth, viscosity and velocity don't imply is refused since #1468
# (it put the mesh on a length other than the model's: Integral(x) over the box
# was out by the ratio of the two). One they do imply is accepted, and the
# integral is right.

def _implied_density():
    """eta / (L v): the density the depth, viscosity and velocity imply."""
    L = q(500, "km").to("m").magnitude
    v = _OTHERS["plate_velocity"].to("m/s").magnitude
    return _OTHERS["material_viscosity"].to("Pa*s").magnitude / (L * v)


def test_a_coordinate_in_an_integrand_with_a_density_the_others_imply():
    uw.reset_default_model()
    try:
        uw.get_default_model().set_reference_quantities(
            domain_depth=q(500, "km"), **_OTHERS,
            material_density=q(_implied_density(), "kg/m**3"))
        mesh, _ = _box(2)
        got = uw.maths.Integral(mesh, mesh.X[0]).evaluate()
        assert _in(got, "km**3") == pytest.approx(0.5 * SIDE_KM ** 3, rel=1e-8)
    finally:
        uw.reset_default_model()


def test_a_density_the_others_do_not_imply_is_refused():
    uw.reset_default_model()
    try:
        with pytest.raises(ValueError, match="material_density.*contradicts"):
            uw.get_default_model().set_reference_quantities(
                domain_depth=q(500, "km"), **_OTHERS,
                material_density=q(3300, "kg/m**3"))
    finally:
        uw.reset_default_model()
