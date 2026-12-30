r"""``uw.scaling`` reads the current model's scales (#1474).

``set_reference_quantities()`` copied the model's scales into the module
coefficients of ``uw.scaling``, and ``reset_default_model()`` left them there.
A second model in the same process, with no reference quantities, still had
``uw.scaling.non_dimensionalise`` divide by the first model's scales: an
Annulus of 6370 km came out with an outer radius of 6.37, not 6.37e6, with no
warning. ``uw.non_dimensionalise`` gave 6.37e6 in the same process.

``uw.scaling.non_dimensionalise`` and ``dimensionalise`` now read the current
model's fundamental scales when it has reference quantities (the scales the
mesh coordinates use), and the module coefficients only when it has none. A
script with no model that sets the coefficients by hand works as before.

The mesh constructors that take a quantity refuse one that is not a length.
"""
import numpy as np
import pytest
import underworld3 as uw
from underworld3.scaling import _scaling

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

q = uw.quantity
u = uw.scaling.units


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


def _plain(x):
    """A number, from a dimensionless quantity or a float."""
    return float(getattr(x, "magnitude", x))


def _second_model_without_references():
    _references()
    uw.reset_default_model()
    uw.use_nondimensional_scaling(False)        # as the reset's docstring says to


def _annulus_radii(**kw):
    """The mesh's radii in metres where its coordinates carry units (a model
    with references), and as stored where they do not."""
    coords = uw.meshing.Annulus(**kw).X.coords
    if getattr(coords, "units", None) is not None:
        coords = coords.to("m")
    r = np.hypot(*np.asarray(coords).T)
    return r.min(), r.max()


_EARTH = dict(radiusOuter=q(6370, "km"), radiusInner=q(3480, "km"), cellSize=q(1500, "km"))


# --- a model with no references after one with them ------------------------

def test_a_second_model_does_not_keep_the_first_models_scales():
    _second_model_without_references()
    assert uw.scaling.non_dimensionalise(q(6370, "km")) == pytest.approx(6.37e6)
    assert uw.scaling.non_dimensionalise(q(6370, "km")) == \
        pytest.approx(_plain(uw.non_dimensionalise(q(6370, "km"))))


def test_a_second_models_annulus_is_in_metres():
    _second_model_without_references()
    rmin, rmax = _annulus_radii(**_EARTH)
    assert rmin == pytest.approx(3.48e6, rel=1e-9)
    assert rmax == pytest.approx(6.37e6, rel=1e-9)


def test_a_second_model_dimensionalises_in_metres():
    _second_model_without_references()
    assert uw.scaling.dimensionalise(2.0, u.meter).to("m").magnitude == pytest.approx(2.0)


# --- a model with references: the numbers do not change ---------------------

def test_a_model_with_references_scales_by_its_length():
    _references()
    assert uw.scaling.non_dimensionalise(q(6370, "km")) == pytest.approx(6.37)
    assert uw.scaling.dimensionalise(6.37, u.km).to("km").magnitude == pytest.approx(6370.0)
    rmin, rmax = _annulus_radii(**_EARTH)
    assert (rmin, rmax) == (pytest.approx(3.48e6), pytest.approx(6.37e6))


def test_a_model_with_references_matches_the_other_non_dimensionaliser():
    """Every fundamental dimension, including one the references leave out."""
    uw.get_default_model().set_reference_quantities(length=q(1000, "km"))
    for value in (q(6370, "km"), q(1, "s"), q(1, "kg"), q(1, "K"), q(1, "mol"),
                  q(1, "cm/year"), q(1e21, "Pa*s")):
        assert uw.scaling.non_dimensionalise(value) == \
            pytest.approx(_plain(uw.non_dimensionalise(value))), value


def test_the_coefficients_read_the_models_scales_and_refuse_a_write():
    _references()
    coefficients = uw.scaling.get_coefficients()
    assert coefficients["[length]"].to("km").magnitude == pytest.approx(1000.0)
    with pytest.raises(ValueError, match="reference quantities"):
        coefficients["[length]"] = 10 * u.km


def test_a_table_held_from_before_the_references_refuses_a_write():
    """A table taken from get_coefficients() before the references were set is
    the module's own. A write to it while they are active was ignored with no
    message, and came alive after reset_default_model(). It is refused, as a
    write to a fresh table is."""
    held = uw.scaling.get_coefficients()
    held["[length]"] = 1000 * u.km
    _references(500)
    assert uw.scaling.non_dimensionalise(q(2000, "km")) == pytest.approx(4.0)
    for write in (lambda: held.__setitem__("[length]", 7 * u.km),
                  lambda: held.update({"[length]": 7 * u.km}),
                  lambda: held.setdefault("[mass]", 7 * u.kg),
                  lambda: held.pop("[length]"),
                  lambda: held.__delitem__("[length]")):
        with pytest.raises(ValueError, match="reference quantities"):
            write()
    with pytest.raises(ValueError, match="reference quantities"):
        held["[length]"] *= 2
    assert uw.scaling.non_dimensionalise(q(2000, "km")) == pytest.approx(4.0)
    uw.reset_default_model()
    uw.use_nondimensional_scaling(False)
    # the value set by hand before the references, not a refused write
    assert uw.scaling.non_dimensionalise(q(2000, "km")) == pytest.approx(2.0)
    held["[length]"] = 7 * u.km                  # no references: a write works
    assert uw.scaling.non_dimensionalise(q(7, "km")) == pytest.approx(1.0)


def test_a_held_view_reads_the_models_scales_when_indexed():
    """A view held while the references are re-set (allowed before a mesh)
    gave the old scales; it reads the model's scales when indexed."""
    _references(1000)
    view = uw.scaling.get_coefficients()
    assert view["[length]"].to("km").magnitude == pytest.approx(1000.0)
    _references(3000)
    assert view["[length]"].to("km").magnitude == pytest.approx(3000.0)
    assert dict(view)["[length]"].to("km").magnitude == pytest.approx(3000.0)
    assert view.get("[length]").to("km").magnitude == pytest.approx(3000.0)
    assert uw.scaling.non_dimensionalise(q(3000, "km")) == pytest.approx(1.0)
    private = dict(view)
    private["[length]"] = 1 * u.km                # a private copy: changes nothing
    assert view["[length]"].to("km").magnitude == pytest.approx(3000.0)


# --- coefficients set by hand, with no model ---------------------------------

def _by_hand(length_km=10):
    coefficients = uw.scaling.get_coefficients()
    coefficients["[length]"] = length_km * u.kilometer
    coefficients["[time]"] = length_km * u.kilometer / (1 * u.centimeter / u.year)
    coefficients["[mass]"] = (1e21 * u.pascal * u.second) * coefficients["[length]"] \
        * coefficients["[time]"]
    return coefficients


def test_coefficients_set_by_hand_are_used_without_a_model():
    _by_hand()
    assert uw.scaling.non_dimensionalise(q(20, "km")) == pytest.approx(2.0)
    assert uw.scaling.non_dimensionalise(q(1, "cm/year")) == pytest.approx(1.0)
    assert uw.scaling.dimensionalise(2.0, u.km).to("km").magnitude == pytest.approx(20.0)
    rmin, rmax = _annulus_radii(radiusOuter=q(60, "km"), radiusInner=q(30, "km"),
                                cellSize=q(15, "km"))
    assert (rmin, rmax) == (pytest.approx(3.0), pytest.approx(6.0))


def test_coefficients_set_by_hand_return_after_a_model_is_reset():
    _by_hand()
    _references()
    assert uw.scaling.non_dimensionalise(q(20, "km")) == pytest.approx(0.02)
    uw.reset_default_model()
    uw.use_nondimensional_scaling(False)
    assert uw.scaling.non_dimensionalise(q(20, "km")) == pytest.approx(2.0)


# --- a mesh length that is not a length --------------------------------------

@pytest.fixture(params=["references", "no-references"])
def mode(request):
    if request.param == "references":
        _references()
    return request.param


def test_an_annulus_radius_that_is_not_a_length_is_refused(mode):
    with pytest.raises(ValueError, match="radiusOuter.*length"):
        uw.meshing.Annulus(radiusOuter=q(1, "s"), radiusInner=q(3480, "km"),
                           cellSize=q(1500, "km"))


def test_an_annulus_cell_size_that_is_not_a_length_is_refused(mode):
    with pytest.raises(ValueError, match="cellSize.*length"):
        uw.meshing.Annulus(radiusOuter=q(6370, "km"), radiusInner=q(3480, "km"),
                           cellSize=q(1, "Pa"))


def test_a_box_corner_that_is_not_a_length_is_refused(mode):
    with pytest.raises(ValueError, match="maxCoords.*length"):
        uw.meshing.UnstructuredSimplexBox(minCoords=(q(0, "km"), q(0, "km")),
                                          maxCoords=(q(1, "s"), q(1000, "km")),
                                          cellSize=q(500, "km"))


def test_an_annulus_in_mixed_length_units_is_built(mode):
    rmin, rmax = _annulus_radii(radiusOuter=q(6370, "km"), radiusInner=q(3480000, "m"),
                                cellSize=q(1.5e8, "cm"))
    assert (rmin, rmax) == (pytest.approx(3.48e6), pytest.approx(6.37e6))
