"""#1450: a warm start that is a worse guess than zero starts from zero.

A stationary solve measures its convergence against
``max(||F(x0)||, ||F(0)||)``. After the load drops by a factor d, the old field
``x0`` is a worse guess than zero and ``||F(x0)||`` is the old load's size, so
the target was d times too loose: on an annulus, a drop of 100 left the answer
6% wrong (standard route) and reported convergence.

With ``zero_init_guess=None`` (the default) a solve now starts from zero when
``||F(x0)|| > ||F(0)||``: the rotated route compares with its load scale S
(#1458), elasticity with its floored reference. Where that reference is zero
the old field is kept: zero is then itself a root. An explicit ``True`` or
``False`` is always honoured. A solve whose reference is its own increment (a
history in DuDt/DFDt), a weakly imposed datum or a projection keeps the old
field; a solid law with its history in its own state is eligible, and so is
ordinary stepping. The decision is the same on every rank.
"""
import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = [pytest.mark.level_2, pytest.mark.tier_b]


@pytest.fixture(autouse=True)
def _reset():
    uw.reset_default_model()
    yield
    uw.reset_default_model()


_COUNT = [0]


def _started_from_zero(st):
    """This solve's record of whether it left the old field for zero."""
    info = getattr(st, "_rotated_freeslip_info", None)
    if getattr(st, "_rotated_freeslip_bcs", None) and info is not None:
        return info.get("started_from_zero")
    return st._convergence_reference.get("started_from_zero")


def _annulus(route):
    """The issue's case: annulus, no-slip inner wall, outer wall rotated free slip
    or no slip, load ``A r_hat cos(2 theta)``, linear viscosity 1."""
    _COUNT[0] += 1
    k = _COUNT[0]
    mesh = uw.meshing.Annulus(radiusOuter=1.0, radiusInner=0.5, cellSize=0.15)
    x, y = mesh.X
    r = sympy.sqrt(x**2 + y**2)
    th = sympy.atan2(y, x)
    v = uw.discretisation.MeshVariable(f"V{k}", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable(f"P{k}", mesh, 1, degree=1)
    st = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    st.constitutive_model = uw.constitutive_models.ViscousFlowModel
    st.constitutive_model.Parameters.shear_viscosity_0 = 1.0
    st.petsc_use_pressure_nullspace = True
    A = uw.function.expression(rf"A_{{{k}}}", sympy.Float(1.0), "load")
    st.bodyforce = A * sympy.Matrix([x / r, y / r]) * sympy.cos(2 * th)
    st.add_dirichlet_bc((0.0, 0.0), "Lower")
    if route == "rotated":
        st.add_rotated_freeslip_bc(0.0, "Upper")
    else:
        st.add_dirichlet_bc((0.0, 0.0), "Upper")
    return st, v, A


def _rows(v):
    return np.asarray(v.array).reshape(np.asarray(v.array).shape[0], -1).copy()


def _relative_error(v, scale, uref):
    """Global ||scale*v - uref|| / ||uref|| over the rows this rank owns, so each
    node counts once at any np (a local norm counts ghosts and differs by rank)."""
    owned = np.asarray(getattr(v, "_base_var", v)._owned_row_mask(), dtype=bool)
    diff = (scale * _rows(v) - uref)[owned]
    num = uw.mpi.comm.allreduce(float(np.sum(diff ** 2)))
    den = uw.mpi.comm.allreduce(float(np.sum(uref[owned] ** 2)))
    return float(np.sqrt(num / den))


def _tight_then_loose(st, v):
    st.tolerance = 1e-10
    st.solve()
    uref = _rows(v)
    st.tolerance = 1e-4
    st.solve()
    return uref


@pytest.mark.parametrize("drop", [10.0, 100.0, 1000.0])
@pytest.mark.parametrize("route", ["standard", "rotated"])
def test_a_solve_after_a_load_drop_starts_from_zero_and_is_right(route, drop):
    st, v, A = _annulus(route)
    uref = _tight_then_loose(st, v)
    A.sym = sympy.Float(1.0 / drop)
    st.tolerance = 1e-5
    st.solve()                                      # zero_init_guess=None
    assert _started_from_zero(st) is True
    err = _relative_error(v, drop, uref)
    # From zero the error is that of a cold solve, a fraction of the tolerance:
    # 2.4e-6 (standard) and 2.5e-6 (rotated) at np 1. At tolerance 1e-4 it was
    # 5.0e-5, 7.8e-5 and 1.35e-4 at np 1, 2 and 4, so allow 3 times np 1's
    # factor: the bound 1e-4 leaves a margin of at least 10 at np 4.
    # The old warm start at this tolerance, global norm, np 1 (standard / rotated):
    # 2.1e-5 / 2.2e-5 for a drop of 10, inside the bound, where the record above
    # is what tells the two apart; 2.3e-4 / 2.4e-4 for 100 and about ten times
    # that for 1000, outside it.
    assert err < 1e-4, err


@pytest.mark.parametrize("route", ["standard", "rotated"])
def test_an_ordinary_warm_start_keeps_the_old_field(route):
    """A small change: the old field is a better guess than zero."""
    st, v, A = _annulus(route)
    _tight_then_loose(st, v)
    A.sym = sympy.Float(1.0 / 1.1)
    st.solve()
    assert _started_from_zero(st) is False


@pytest.mark.parametrize("route", ["standard", "rotated"])
def test_an_explicit_choice_is_honoured(route):
    st, v, A = _annulus(route)
    uref = _tight_then_loose(st, v)
    A.sym = sympy.Float(1.0 / 100.0)
    st.solve(zero_init_guess=False)
    assert not _started_from_zero(st)
    err = _relative_error(v, 100.0, uref)
    assert err > 1e-3, err                          # the old field, as asked
    st.solve(zero_init_guess=True)
    assert not _started_from_zero(st)               # a cold start is not a switch


def test_a_solve_with_memory_keeps_the_old_field():
    """A viscoelastic step measures its increment; its old field is not compared."""
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.2)
    v = uw.discretisation.MeshVariable("Vve", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable("Pve", mesh, 1, degree=1)
    st = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    cm = uw.constitutive_models.ViscoElasticPlasticFlowModel(st.Unknowns, order=1)
    cm.Parameters.shear_viscosity_0 = 1.0
    cm.Parameters.shear_modulus = 1.0
    st.constitutive_model = cm
    A = uw.function.expression(r"A_{ve}", sympy.Float(1.0), "load")
    x, y = mesh.X
    st.bodyforce = sympy.Matrix([0, -A * sympy.cos(sympy.pi * x)])
    st.add_dirichlet_bc((0.0, 0.0), "Bottom")
    st.add_dirichlet_bc((0.0, 0.0), "Top")
    st.add_dirichlet_bc((0.0, None), "Left")
    st.add_dirichlet_bc((0.0, None), "Right")
    st.solve(timestep=0.1)
    A.sym = sympy.Float(0.01)
    st.solve(timestep=0.1)
    assert not st._convergence_reference.get("started_from_zero")


def test_a_weak_datum_keeps_the_old_field():
    """A nonzero velocity imposed by a penalty: ||F(0)|| measures the penalty."""
    mesh = uw.meshing.StructuredQuadBox(elementRes=(6, 6), minCoords=(0.0, 0.0),
                                        maxCoords=(1.0, 1.0))
    v = uw.discretisation.MeshVariable("Vwd", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable("Pwd", mesh, 1, degree=1)
    st = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    st.constitutive_model = uw.constitutive_models.ViscousFlowModel
    st.constitutive_model.Parameters.shear_viscosity_0 = 1.0
    lid = uw.function.expression(r"U_{lid}", sympy.Float(1.0), "lid")
    st.add_natural_bc(1e4 * (v.sym - sympy.Matrix([[lid, 0]])), "Top")
    st.add_dirichlet_bc((0.0, 0.0), "Bottom")
    st.add_dirichlet_bc((0.0, None), "Left")
    st.add_dirichlet_bc((0.0, None), "Right")
    st.solve()
    lid.sym = sympy.Float(0.01)
    st.solve()
    assert not st._convergence_reference.get("started_from_zero")


def test_a_projection_keeps_the_old_field():
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=0.2)
    s = uw.discretisation.MeshVariable("Sproj", mesh, 1, degree=2)
    A = uw.function.expression(r"A_{pr}", sympy.Float(1.0), "load")
    x, y = mesh.X
    proj = uw.systems.Projection(mesh, s)
    proj.uw_function = A * sympy.sin(sympy.pi * x)
    proj.solve()
    A.sym = sympy.Float(0.01)
    proj.solve()
    assert not proj._convergence_reference.get("started_from_zero")


def test_an_elastic_solve_after_a_load_drop_starts_from_zero_and_is_right():
    """Elasticity compares with its floored reference."""
    def block():
        mesh = uw.meshing.StructuredQuadBox(elementRes=(6, 6), minCoords=(0.0, 0.0),
                                            maxCoords=(1.0, 1.0))
        _COUNT[0] += 1
        el = uw.systems.Elasticity(mesh)
        el.constitutive_model = uw.constitutive_models.solid.LinearElastic
        el.constitutive_model.Parameters.shear_modulus = 1.0
        el.constitutive_model.Parameters.bulk_modulus = 2.0
        A = uw.function.expression(rf"A_{{el{_COUNT[0]}}}", sympy.Float(1.0), "load")
        el.bodyforce = (0.0, -A)
        el.add_essential_bc((0.0, 0.0), "Bottom")
        return el, el.u, A

    el, u, A = block()
    el.solve()
    A.sym = sympy.Float(0.01)
    el.solve()
    assert el._convergence_reference.get("started_from_zero") is True
    fresh, uf, Af = block()
    Af.sym = sympy.Float(0.01)
    fresh.solve()
    # the two meshes are built alike, so their rows match on every rank
    assert _relative_error(u, 1.0, _rows(uf)) <= 1e-5


def _box(cell=0.12):
    return uw.meshing.UnstructuredSimplexBox(minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
                                             cellSize=cell, qdegree=3)


def test_a_converged_root_of_a_problem_with_zero_residual_at_rest_is_kept():
    """Where F(0) = 0, zero is itself a root, and round-off in F(x0) is no reason to
    leave a converged answer. Poisson with source lam T - T^3, zero walls: from a
    guess, the solve finds the nonzero root (max 5.54 at lam 40); solved again with
    the default, and then at a slightly larger lam, it keeps following that root.
    Before this was guarded the repeat returned T = 0 and reported convergence."""
    _COUNT[0] += 1
    mesh = _box()
    lam = uw.function.expression(rf"\lambda_{{{_COUNT[0]}}}", sympy.Float(40.0), "lam")
    s = uw.systems.Poisson(mesh)
    s.tolerance = 1e-6
    s.constitutive_model = uw.constitutive_models.DiffusionModel
    s.constitutive_model.Parameters.diffusivity = 1.0
    T = s.u.sym[0]
    s.f = lam * T - T ** 3
    for wall in ("Bottom", "Top", "Left", "Right"):
        s.add_essential_bc((0.0,), wall)
    s.petsc_options["ksp_type"] = "preonly"
    s.petsc_options["pc_type"] = "lu"
    xy = np.asarray(s.u.coords)
    s.u.data[:, 0] = 5 * np.sin(np.pi * xy[:, 0]) * np.sin(np.pi * xy[:, 1])
    s.solve(zero_init_guess=False)
    top = uw.mpi.comm.allreduce(float(np.abs(s.u.data).max()), op=__import__("mpi4py").MPI.MAX)
    assert top > 5.0, top
    for value in (40.0, 40.4):
        lam.sym = sympy.Float(value)
        s.solve()
        assert not s._convergence_reference["started_from_zero"], value
        top = uw.mpi.comm.allreduce(float(np.abs(s.u.data).max()), op=__import__("mpi4py").MPI.MAX)
        assert top > 5.0, (value, top)


def test_a_power_law_solve_that_starts_from_zero_takes_the_picard_step():
    """A nonlinear solve that leaves its old field for zero takes the cold start's
    automatic Picard step, as a first solve from zero does."""
    _COUNT[0] += 1
    k = _COUNT[0]
    mesh = uw.meshing.Annulus(radiusOuter=1.0, radiusInner=0.5, cellSize=0.15)
    x, y = mesh.X
    r = sympy.sqrt(x**2 + y**2)
    th = sympy.atan2(y, x)
    v = uw.discretisation.MeshVariable(f"V{k}", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable(f"P{k}", mesh, 1, degree=1)
    st = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    st.constitutive_model = uw.constitutive_models.ViscousFlowModel
    E = st.strainrate
    e2 = sympy.sqrt(sum(E[i, j] ** 2 for i in range(2) for j in range(2)) / 2 + 1e-8)
    st.constitutive_model.Parameters.shear_viscosity_0 = e2 ** (-2.0 / 3.0)   # n = 3
    st.petsc_use_pressure_nullspace = True
    A = uw.function.expression(rf"A_{{{k}}}", sympy.Float(1.0), "load")
    st.bodyforce = A * sympy.Matrix([x / r, y / r]) * sympy.cos(2 * th)
    st.add_dirichlet_bc((0.0, 0.0), "Lower")
    st.add_dirichlet_bc((0.0, 0.0), "Upper")
    st.tolerance = 1e-5
    st.solve()
    assert st._picard_stages, "the first, cold solve takes the Picard step"
    st.solve()                                       # an ordinary warm start: no Picard
    assert not st._convergence_reference["started_from_zero"]
    assert not st._picard_stages
    A.sym = sympy.Float(0.1)
    st.solve()
    assert st._convergence_reference["started_from_zero"] is True
    assert st._picard_stages and st._picard_stages["picard_iterations"] >= 1, st._picard_stages
    assert st.snes.getConvergedReason() > 0


def test_ordinary_stepping_can_start_from_zero_and_is_right():
    """Ordinary stepping can switch: a constant load and a strong viscosity anomaly
    (contrast e^12) that moves a fifth of its width each step make the last step's
    field a worse guess than zero. Each such step is as right as a cold solve."""
    _COUNT[0] += 1
    k = _COUNT[0]
    mesh = _box(0.1)
    X = mesh.X
    psi = uw.function.expression(rf"\psi_{{{k}}}", sympy.Float(0.0), "centre angle")
    c = (0.5 + 0.25 * sympy.cos(psi), 0.45 + 0.2 * sympy.sin(psi))
    T = sympy.exp(-((X[0] - c[0]) ** 2 + (X[1] - c[1]) ** 2) / 0.015)

    def stokes(tol):
        st = uw.systems.Stokes(mesh)
        st.tolerance = tol
        st.constitutive_model = uw.constitutive_models.ViscousFlowModel
        st.constitutive_model.Parameters.shear_viscosity_0 = sympy.exp(-12.0 * T)
        st.bodyforce = sympy.Matrix([0, T])
        st.add_essential_bc((0.0, 0.0), "Bottom")
        st.add_essential_bc((0.0, None), "Left")
        st.add_essential_bc((0.0, None), "Right")
        return st

    st, tight = stokes(1e-4), stokes(1e-9)
    switched = 0
    for i in range(4):
        psi.sym = sympy.Float(0.2 * i)
        st.solve()
        tight.solve(zero_init_guess=True)
        if i:
            switched += bool(st._convergence_reference["started_from_zero"])
        assert _relative_error(st.u, 1.0, _rows(tight.u)) < 1e-3, i
    assert switched >= 1, switched


def test_a_viscoelastic_step_after_a_load_drop_starts_from_zero():
    """A law that keeps its history in its own state (here Maxwell, on Elasticity)
    is eligible: its stationary step after a tenfold drop of the wall load starts
    from zero, and gives the step a cold start from the same state gives."""
    def block():
        _COUNT[0] += 1
        mesh = _box(0.2)
        X = mesh.X
        s = uw.systems.Elasticity(mesh, degree=2)
        s.constitutive_model = uw.constitutive_models.solid.MaxwellViscoelastic
        P = s.constitutive_model.Parameters
        P.shear_modulus, P.bulk_modulus, P.shear_viscosity = 1.0, 5.0 / 3.0, 2.0
        amp = uw.function.expression(rf"a_{{mx{_COUNT[0]}}}", sympy.Float(1.0), "amp")
        s.add_essential_bc((0.0, 0.0), "Bottom")
        s.add_essential_bc((0.02 * amp, -0.01 * amp * (1 + X[0])), "Top")
        s.tolerance = 1e-8
        return s, amp

    (a, amp_a), (b, amp_b) = block(), block()
    for step in range(3):
        if step == 2:
            amp_a.sym = amp_b.sym = sympy.Float(0.1)
        a.solve(timestep=0.4)
        b.solve(timestep=0.4, zero_init_guess=(step == 2))
    assert a._convergence_reference["started_from_zero"] is True
    assert _relative_error(a.u, 1.0, _rows(b.u)) < 1e-6
