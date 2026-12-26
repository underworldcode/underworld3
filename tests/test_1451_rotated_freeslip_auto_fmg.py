"""Rotated free slip drives geometric FMG on a refined mesh's own levels.

A Stokes solve with rotated free slip builds its own fieldsplit, so the native
FMG the options give a refined mesh never reached it: the velocity block ran on
GAMG unless the levels were registered by hand with ``set_custom_fmg``. On a
spherical shell at np 4 GAMG hit its 200-iteration cap where the registered
levels took 9 iterations. These tests pin the automatic choice and what still
wins over it:

* a refined mesh's levels are used, and the answer matches GAMG's;
* an unrefined mesh, an explicit "gamg", a faulted mesh and the mixed
  elasticity solver keep GAMG;
* ``preconditioner="fmg"`` on a mesh without levels says so;
* a failed transfer build goes straight to GAMG with one notice, no RBF retry;
* after ``mesh.deform`` the levels follow and the transfers are rebuilt.
"""

import numpy as np
import pytest
import sympy

import underworld3 as uw
from underworld3.utilities import custom_mg

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b]

RI, RO = 0.5, 1.0


def _stand_in_build_failure():
    """The failure a stand-in builder raises. In parallel the library acts only on
    a failure every rank holds (CollectiveBuildError, #886) and raises any other,
    so the stand-in raises that one there; in serial any exception is a build
    failure."""
    if uw.mpi.size > 1:
        return custom_mg.CollectiveBuildError("stand-in transfer failure",
                                              builder_failure=True)
    return RuntimeError("stand-in transfer failure")


def _on_rank_0(count):
    """Notices print on rank 0 alone: ``count`` there, none on the other ranks."""
    return count if uw.mpi.rank == 0 else 0


def _annulus(refinement, cell=0.25):
    return uw.meshing.Annulus(radiusInner=RI, radiusOuter=RO, cellSize=cell,
                              refinement=refinement, qdegree=3)


def _annulus_stokes(mesh, preconditioner=None, tag="a"):
    """Full free slip on both arcs: the rigid rotation is undetermined, so the
    coarse levels carry the rotation null mode too."""
    x, y = mesh.X
    r = sympy.sqrt(x**2 + y**2)
    th = sympy.atan2(y, x)
    v = uw.discretisation.MeshVariable(f"V{tag}", mesh, mesh.dim, degree=2)
    p = uw.discretisation.MeshVariable(f"P{tag}", mesh, 1, degree=1, continuous=True)
    s = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    s.constitutive_model = uw.constitutive_models.ViscousFlowModel
    s.constitutive_model.Parameters.shear_viscosity_0 = 1.0
    s.bodyforce = sympy.Matrix([[x / r * sympy.cos(3 * th) * (r - RI) * (RO - r) * 40.0,
                                 y / r * sympy.cos(3 * th) * (r - RI) * (RO - r) * 40.0]])
    nhat = sympy.Matrix([[x / r, y / r]])
    s.add_rotated_freeslip_bc(0, "Lower", normal=nhat)
    s.add_rotated_freeslip_bc(0, "Upper", normal=nhat)
    s.petsc_use_pressure_nullspace = True
    s.petsc_options["snes_type"] = "ksponly"
    s.tolerance = 1.0e-9
    if preconditioner is not None:
        s.preconditioner = preconditioner
    return s, v, p


def _no_rotation(v):
    """The velocity with its rigid-rotation part removed."""
    vc = np.asarray(v.coords)
    u = np.asarray(v.array).reshape(-1, 2)
    t = np.column_stack([-vc[:, 1], vc[:, 0]])
    return u - (np.sum(u * t) / np.sum(t * t)) * t


def _no_mean(p):
    q = np.asarray(p.array).ravel()
    return q - q.mean()


def _rel(a, b):
    return np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300)


def test_refined_annulus_takes_its_own_levels_and_matches_gamg():
    mesh = _annulus(1)
    s, v, p = _annulus_stokes(mesh, tag="f")
    s.solve()
    info = s._rotated_freeslip_info
    assert info["ksp_reason"] > 0
    assert info["velocity_pc"] == "custom-FMG", info["velocity_pc"]
    assert info["velocity_pc_type"] == "mg"

    g, vg, pg = _annulus_stokes(mesh, preconditioner="gamg", tag="g")
    g.solve()
    assert g._rotated_freeslip_info["velocity_pc"] == "GAMG"
    # both solved to rtol 1e-9: the answers agree to well within 1e-6
    assert _rel(_no_rotation(v), _no_rotation(vg)) < 1e-6
    assert _rel(_no_mean(p), _no_mean(pg)) < 1e-6


def test_unrefined_mesh_keeps_gamg():
    s, v, p = _annulus_stokes(_annulus(None), tag="u")
    s.solve()
    assert s._rotated_freeslip_info["velocity_pc"] == "GAMG"


def test_explicit_gamg_wins_and_is_not_told_to_register_levels(capsys):
    s, v, p = _annulus_stokes(_annulus(1), preconditioner="gamg", tag="e")
    s.solve()
    assert s._rotated_freeslip_info["velocity_pc"] == "GAMG"
    # GAMG was chosen, so the fallback advice to register the levels is noise
    assert "set_custom_fmg" not in capsys.readouterr().out


def test_fmg_asked_for_without_levels_says_so(capsys):
    s, v, p = _annulus_stokes(_annulus(None), preconditioner="fmg", tag="n")
    s.solve()
    assert s._rotated_freeslip_info["velocity_pc"] == "GAMG"
    out = capsys.readouterr().out
    assert out.count("preconditioner='fmg'") == _on_rank_0(1), out
    assert ("no refinement levels" in out) == (uw.mpi.rank == 0), out


def test_an_explicit_registration_still_wins():
    mesh = _annulus(1)
    s, v, p = _annulus_stokes(mesh, tag="r")
    custom_mg.set_custom_fmg(s, mesh.multigrid_levels[:-1], field_id=0)
    s.solve()
    assert s._rotated_freeslip_info["velocity_pc"] == "custom-FMG"
    assert s._custom_mg is not None          # the registration, not the pickup


def test_a_faulted_mesh_keeps_what_it_had():
    mesh = _annulus(1)
    mesh._fault_specs = [("stand-in", None)]   # what a fault split leaves on its mesh
    s, v, p = _annulus_stokes(mesh, tag="x")
    s.solve()
    assert s._rotated_freeslip_info["velocity_pc"] == "GAMG"


def test_mixed_elasticity_keeps_gamg():
    mesh = _annulus(1)
    x, y = mesh.X
    r = sympy.sqrt(x**2 + y**2)
    s = uw.systems.Elasticity_Mixed(mesh)
    s.constitutive_model = uw.constitutive_models.solid.LinearElastic
    s.constitutive_model.Parameters.shear_modulus = 1.0
    s.constitutive_model.Parameters.bulk_modulus = 3.0
    s.bodyforce = sympy.Matrix([[x / r * (r - RI) * (RO - r), y / r * (r - RI) * (RO - r)]])
    nhat = sympy.Matrix([[x / r, y / r]])
    s.add_rotated_freeslip_bc(0, "Lower", normal=nhat)
    s.add_rotated_freeslip_bc(0, "Upper", normal=nhat)
    s.solve()
    assert s._rotated_freeslip_info["velocity_pc"] == "GAMG"


def test_a_failed_build_goes_to_gamg_once_without_rbf(monkeypatch, capsys):
    builders = []
    real_build = custom_mg.CustomMGHierarchy.build

    def failing_build(self, solver):
        builders.append(getattr(self.builder, "__name__", str(self.builder)))
        raise _stand_in_build_failure()

    monkeypatch.setattr(custom_mg.CustomMGHierarchy, "build", failing_build)
    s, v, p = _annulus_stokes(_annulus(1), tag="b")
    s.solve()
    s.solve()
    monkeypatch.setattr(custom_mg.CustomMGHierarchy, "build", real_build)
    assert s._rotated_freeslip_info["velocity_pc"] == "GAMG"
    # one barycentric attempt over both solves: no RBF retry, and no second try
    # on an unmoved mesh
    assert len(builders) == 1 and "barycentric" in builders[0], builders
    out = capsys.readouterr().out
    assert out.count("stand-in transfer failure") == _on_rank_0(1), out
    rec = s.pc_fallbacks.get("custom_mg.build")
    assert rec is not None and rec["reason"] == "build_failed", s.pc_fallbacks


def test_a_build_that_still_fails_after_a_move_says_so_again(monkeypatch, capsys):
    # a fallback is never silent: the notice is once per solver per mesh
    # position, so a mesh that moves and still cannot serve is told again
    builders = []

    def failing_build(self, solver):
        builders.append(getattr(self.builder, "__name__", str(self.builder)))
        raise _stand_in_build_failure()

    monkeypatch.setattr(custom_mg.CustomMGHierarchy, "build", failing_build)
    mesh = _annulus(1)
    s, v, p = _annulus_stokes(mesh, tag="m")
    s.solve()
    X = np.asarray(mesh.X.coords)
    rr = np.hypot(X[:, 0], X[:, 1])
    mesh.deform(X * (1.0 + 0.05 * (rr - RI) * (RO - rr) / ((RO - RI) / 2) ** 2)[:, None])
    s.solve()
    s.solve()
    assert s._rotated_freeslip_info["velocity_pc"] == "GAMG"
    # one attempt per mesh position, the second solve after the move not retrying
    assert len(builders) == 2, builders
    out = capsys.readouterr().out
    assert out.count("stand-in transfer failure") == _on_rank_0(2), out
    # and the generic GAMG advice stays out of it: the notice already said why
    assert "falls back to GAMG" not in out, out


def test_after_a_deform_the_levels_follow_the_finest_mesh():
    mesh = _annulus(1)
    s, v, p = _annulus_stokes(mesh, tag="d")
    s.solve()
    # a smooth radial stretch that keeps both arcs circular
    X = np.asarray(mesh.X.coords)
    rr = np.hypot(X[:, 0], X[:, 1])
    scale = 1.0 + 0.05 * (rr - RI) * (RO - rr) / ((RO - RI) / 2) ** 2
    mesh.deform(X * scale[:, None])
    s.solve()
    info = s._rotated_freeslip_info
    assert info["velocity_pc"] == "custom-FMG"
    assert info["workspace_reused"] is False   # the geometry tier was rebuilt

    # a solver built fresh on the deformed mesh takes the same inner velocity
    # iterations: the reused solver's transfers were rebuilt on the moved
    # levels, not kept from the undeformed mesh
    f, vf, pf = _annulus_stokes(mesh, tag="d2")
    f.solve()
    fresh = f._rotated_freeslip_info
    assert fresh["velocity_pc"] == "custom-FMG"
    assert fresh["vel_its_last"] == info["vel_its_last"]
    assert fresh["ksp_its"] == info["ksp_its"]
    assert _rel(_no_rotation(v), _no_rotation(vf)) < 1e-6
