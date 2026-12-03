"""Reference quantities need non-dimensional scaling on.

With reference quantities set and scaling switched off, values were read in SI
in some places and in model units in others, so a value could come back scaled
twice (a 300 K wall read back as 300,000 K by evaluate). That mode is refused:
at set_reference_quantities(..., nondimensional_scaling=False), and at
use_nondimensional_scaling(False) or nondimensional_scaling_context(False) while
the model has reference quantities. Without reference quantities, scaling off is
the SI model and is taken.
"""
import pytest
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

q = uw.quantity
_REFS = dict(length=q(1000, "km"), time=q(1, "Myr"), mass=q(1e24, "kg"),
             temperature=q(1000, "K"))


@pytest.fixture(autouse=True)
def fresh():
    uw.reset_default_model()
    yield
    uw.reset_default_model()
    uw.use_nondimensional_scaling(False)


def test_references_set_with_scaling_off_are_refused():
    with pytest.raises(ValueError, match="scaling switched off .* reference quantities"):
        uw.get_default_model().set_reference_quantities(nondimensional_scaling=False, **_REFS)


def test_scaling_switched_off_after_references_is_refused():
    uw.get_default_model().set_reference_quantities(**_REFS)
    with pytest.raises(ValueError, match="not supported"):
        uw.use_nondimensional_scaling(False)
    assert uw.is_nondimensional_scaling_active()


def test_a_scaling_off_context_with_references_is_refused():
    uw.get_default_model().set_reference_quantities(**_REFS)
    with pytest.raises(ValueError, match="not supported"):
        with uw.nondimensional_scaling_context(False):
            pass
    assert uw.is_nondimensional_scaling_active()


def test_scaling_on_with_references_is_taken():
    uw.get_default_model().set_reference_quantities(**_REFS)
    uw.use_nondimensional_scaling(True)
    with uw.nondimensional_scaling_context(True):
        assert uw.is_nondimensional_scaling_active()


def test_scaling_off_without_references_is_taken():
    uw.use_nondimensional_scaling(False)
    with uw.nondimensional_scaling_context(False):
        assert not uw.is_nondimensional_scaling_active()


def test_after_a_reset_scaling_can_be_switched_off():
    uw.get_default_model().set_reference_quantities(**_REFS)
    uw.reset_default_model()
    uw.use_nondimensional_scaling(False)
    assert not uw.is_nondimensional_scaling_active()


@pytest.mark.parametrize("inside", [False, True], ids=["context-off", "context-on"])
def test_references_set_inside_a_context_keep_scaling_on_after_it(inside):
    """Entered from scaling off (no references), a context that sets reference
    quantities would restore "off" on exit, leaving the refused mode. The exit
    keeps scaling on instead: the model now has reference quantities, which need
    it, as set_reference_quantities itself switches it on."""
    uw.use_nondimensional_scaling(False)
    with uw.nondimensional_scaling_context(inside):
        uw.get_default_model().set_reference_quantities(**_REFS)
    assert uw.is_nondimensional_scaling_active()
    with pytest.raises(ValueError, match="not supported"):
        uw.use_nondimensional_scaling(False)


def test_a_context_without_new_references_restores_off():
    uw.use_nondimensional_scaling(False)
    with uw.nondimensional_scaling_context(True):
        assert uw.is_nondimensional_scaling_active()
    assert not uw.is_nondimensional_scaling_active()
