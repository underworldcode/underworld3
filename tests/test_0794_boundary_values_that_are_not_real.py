r"""A boundary value that is not a real number is refused in every model (UNFILED 90).

The refusal of nan, zoo and complex constants ran only inside the units checks,
so a nan was taken on a field without units and in a model without reference
quantities. ``np.float32`` and a 0-d array as a lone value met an
"Unsupported BC conds" message that did not say what was given;
``uw.quantity(nan, "K")`` was taken; and a basal traction ``[nan, 0]`` was called
an ambiguous plain number. A Python or numpy complex inside a tuple was solved
as 0, a lone infinity freed every component, and a value that differed by rank
was refused on that rank alone, which hung the others.
"""
import os
import signal
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import sympy
import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_a]

_NOT_REAL = [float("nan"), np.float32("nan"), np.float64("nan"), sympy.nan, sympy.zoo,
             sympy.I, np.array(float("nan"))]
_IDS = ["float-nan", "float32-nan", "float64-nan", "sympy-nan", "zoo", "I", "0d-nan"]


@pytest.fixture
def units_model():
    model = uw.get_default_model()
    model.set_reference_quantities(
        length=uw.quantity(10, "km"), viscosity=uw.quantity(1e21, "Pa*s"),
        velocity=uw.quantity(10, "mm/yr"), temperature=uw.quantity(1000, "K"))
    yield model
    uw.reset_default_model()


def _poisson(units=None):
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.5)
    T = uw.discretisation.MeshVariable("T_nr", mesh, 1, degree=1, units=units)
    return mesh, uw.systems.Poisson(mesh, u_Field=T)


@pytest.mark.parametrize("value", _NOT_REAL, ids=_IDS)
def test_without_reference_quantities(value):
    uw.reset_default_model()
    _mesh, poisson = _poisson()
    for given in (value, (value,)):
        with pytest.raises(ValueError, match="not a real number"):
            poisson.add_dirichlet_bc(given, "Left")
    with pytest.raises(ValueError, match="not a real number"):
        poisson.add_natural_bc(value, "Top")


@pytest.mark.parametrize("value", _NOT_REAL, ids=_IDS)
def test_on_a_field_without_units_in_a_units_model(units_model, value):
    _mesh, poisson = _poisson()
    with pytest.raises(ValueError, match="not a real number"):
        poisson.add_dirichlet_bc(value, "Left")


@pytest.mark.parametrize("value", [np.float32(0.5), np.float64(0.5), np.array(0.5),
                                   np.int64(2)],
                         ids=["float32", "float64", "0d-array", "int64"])
def test_a_numpy_number_is_a_lone_value(value):
    uw.reset_default_model()
    _mesh, poisson = _poisson()
    poisson.add_dirichlet_bc(value, "Left")
    recorded = [float(v) for v in poisson.essential_bcs[-1].fn if v != sympy.oo]
    assert recorded == [float(value)]


def test_an_unsupported_value_is_named():
    uw.reset_default_model()
    _mesh, poisson = _poisson()
    with pytest.raises(ValueError, match="Unsupported BC conds 'Left!'.*a str"):
        poisson.add_dirichlet_bc("Left!", "Left")


def test_a_quantity_of_nan_is_refused(units_model):
    _mesh, poisson = _poisson(units="K")
    with pytest.raises(ValueError, match="not a real number"):
        poisson.add_dirichlet_bc(uw.quantity(float("nan"), "K"), "Left")


@pytest.mark.parametrize("references", [True, False], ids=["references", "no references"])
def test_a_basal_traction_of_nan_is_not_real(references):
    uw.reset_default_model()
    if references:
        uw.get_default_model().set_reference_quantities(
            length=uw.quantity(10, "km"), viscosity=uw.quantity(1e21, "Pa*s"),
            velocity=uw.quantity(10, "mm/yr"))
    try:
        mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                                 cellSize=0.5)
        st = uw.systems.Stokes(mesh)
        st.constitutive_model = uw.constitutive_models.ViscousFlowModel
        st.constitutive_model.Parameters.shear_viscosity_0 = (
            uw.quantity(1e21, "Pa*s") if references else 1.0)
        for given in ([float("nan"), 0], [np.array(float("nan")), 0]):
            with pytest.raises(ValueError, match="add_basal_traction on 'Bottom' component 0: "
                                                 "the value nan is not a real number"):
                st.add_basal_traction(given, "Bottom")
    finally:
        uw.reset_default_model()


def _stokes():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.5)
    st = uw.systems.Stokes(mesh)
    st.constitutive_model = uw.constitutive_models.ViscousFlowModel
    return st


@pytest.mark.parametrize("given", [(2j,), (np.complex128(2j),)], ids=["complex", "complex128"])
def test_a_complex_in_a_tuple_is_refused(given):
    """It was recorded as 2.0*I and solved as 0."""
    uw.reset_default_model()
    _mesh, poisson = _poisson()
    with pytest.raises(ValueError, match="the value 2j is not a real number"):
        poisson.add_dirichlet_bc(given, "Left")
    st = _stokes()
    for add in (st.add_dirichlet_bc, st.add_natural_bc):
        with pytest.raises(ValueError, match="component 1: the value 2j is not a real number"):
            add((0, given[0]), "Left")


def test_a_constant_not_known_to_be_real_is_refused_with_evalf_named():
    """exp(I/7) + exp(-I/7) is real, but sympy cannot tell; it was solved as 2."""
    uw.reset_default_model()
    _mesh, poisson = _poisson()
    value = sympy.exp(sympy.I / 7) + sympy.exp(-sympy.I / 7)
    with pytest.raises(ValueError, match=r"is not known to be real.*evalf"):
        poisson.add_dirichlet_bc(value, "Left")
    poisson.add_dirichlet_bc(value.evalf(chop=True), "Left")


@pytest.mark.parametrize("value", [float("inf"), np.float32("inf"), -np.float64("inf")],
                         ids=["float", "float32", "minus-float64"])
def test_a_lone_infinity_is_refused(value):
    """It freed every component, and the solve failed with an IndexError."""
    uw.reset_default_model()
    _mesh, poisson = _poisson()
    with pytest.raises(ValueError, match="frees every component"):
        poisson.add_dirichlet_bc(value, "Left")


_RANK_LOCAL = textwrap.dedent("""
    import underworld3 as uw
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.25)
    T = uw.discretisation.MeshVariable("T_r", mesh, 1, degree=1)
    poisson = uw.systems.Poisson(mesh, u_Field=T)
    poisson.constitutive_model = uw.constitutive_models.DiffusionModel
    value = float("nan") if uw.mpi.rank == uw.mpi.size - 1 else 0.5
    try:
        poisson.add_dirichlet_bc(value, "Left")
        poisson.add_dirichlet_bc(0.0, "Right")
        poisson.solve()
        print("RANK", uw.mpi.rank, "solved", flush=True)
    except ValueError as error:
        print("RANK", uw.mpi.rank, "refused:", error, flush=True)
""")


def test_a_value_that_is_nan_on_one_rank_is_refused_on_every_rank(tmp_path):
    """A boundary value computed from rank-local data, nan on the last rank only:
    every rank raises the same message (refused on one rank alone, the others
    went on into the solve and the job hung)."""
    if uw.mpi.size > 1:
        pytest.skip("launches its own two-rank job")
    script = tmp_path / "rank_local.py"
    script.write_text(_RANK_LOCAL)
    job = subprocess.Popen(["mpiexec", "-n", "2", sys.executable, str(script)],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                           env={**os.environ, "OMP_NUM_THREADS": "1"},
                           start_new_session=True)
    try:
        out, err = job.communicate(timeout=300)
    except subprocess.TimeoutExpired:
        os.killpg(job.pid, signal.SIGKILL)
        job.communicate()
        pytest.fail("the two-rank job hung")
    lines = sorted(line for line in out.splitlines() if line.startswith("RANK"))
    assert len(lines) == 2, out + err
    messages = {line.split(" ", 2)[2] for line in lines}
    assert len(messages) == 1, lines
    assert "the value nan is not a real number" in lines[0] and "(on rank 1)" in lines[0], lines
