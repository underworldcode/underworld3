"""Reference cases for the merge of development into the shear-band branch.

The rotated free-slip and fault-contact cases measured serially for the merge
(development against the merge), written out so that a parallel run can compare
like with like. One case per process:

    python reference_cases.py -uw_case rotated-plaw
    python reference_cases.py -uw_case coulomb-vp -uw_tol 1e-10
    mpirun -np 4 python reference_cases.py -uw_case rotated-fmg

Cases (mesh, rheology, boundary conditions, warm-up, default tolerance):

- ``rotated``: StructuredQuadBox 8 x 8, Q2/Q1; viscosity 1 + 10 y (linear); body
  force (sin(pi y), cos(pi x)(1 + x)); rotated free-slip on all four walls;
  tolerance 1e-10.
- ``rotated-fmg``: UnstructuredSimplexBox cellSize 1/4, refinement 2, regular,
  P2/P1 (geometric FMG on the hierarchy); the same viscosity, body force and walls;
  tolerance 1e-9.
- ``rotated-plaw``, ``rotated-plaw-picard2``: StructuredQuadBox 8 x 8, Q2 velocity,
  discontinuous P1 pressure; power law eta = eps_II^(1/3 - 1) with
  eps_II = sqrt(J2 + 1e-12); body force (0, -2 cos(pi x)); consistent_jacobian
  True; rotated free-slip on all four walls; tolerance 1e-9; cold, or picard=2.
- ``coulomb-vp``, ``coulomb-vp-picard2``: unit box, UnstructuredSimplexBox
  cellSize 1/24, irregular, cut along the segment (0.30, 0.45) to (0.70, 0.55) and
  split into a fault "Flt"; P2 velocity, P0 pressure; viscoplastic, eta_0 = 1,
  yield stress 0.6, strainrate_inv_II_min 1e-4; Dirichlet (y - 0.5, 0) on all
  walls (simple shear); Coulomb contact with friction 1, sigma_n = 0.5 tau_inf
  (tau_inf the far-field shear traction on the fault plane), V0 = 1e-5;
  tolerance 1e-6 (the hash runs) or 1e-10 (the iteration table); cold, or picard=2.

What the tolerance sets. ``solver.tolerance = tol`` on Stokes sets ``snes_rtol = tol``,
``ksp_atol = tol * 1e-6``, ``fieldsplit_pressure_ksp_rtol = tol * 0.1``,
``fieldsplit_velocity_ksp_rtol = tol * 0.033`` and turns on Eisenstat-Walker. A
rotated or fault-contact solve runs its own Newton loop: it stops when
``|F| <= rtol * ref + atol`` with rtol = ``snes_rtol``, atol = 1e-11 (``snes_atol``
if set) and an increment test stol = 1e-8 (``snes_stol`` if set). On a cold start
``ref`` is the initial residual norm. No case here sets ``snes_atol`` or
``snes_stol``.

Hashes. With ``-vec_mdot_use_gemv 0 -vec_maxpy_use_gemv 0`` (set below) a serial
run repeats bit for bit, and the printed SHA-256 prefixes of u and p compare two
builds exactly. In parallel the hashes depend on the partition; compare the
iteration counts, the convergence flag and the norms instead.

Serial results on the merge, measured on macOS (Apple silicon, conda-forge PETSc 3.25.3).
The coulomb mesh comes from gmsh, which does not mesh identically on every
platform: on a Linux workstation its |u| differs by about 1.3e-6 relative, so
there compare iteration counts and agreement to that level, not digits or hashes.
(Iterations of the rotated loop, Picard steps
included; ``|u|`` is the serial full-array norm; hashes in the RES line):

    rotated              its 1 (linear)
    rotated-fmg          its 1
    rotated-plaw         its 8, switch at 1,  |u| 1.377806284828877e-02
    rotated-plaw-picard2 its 8, switch at 2,  |u| 1.377806284830044e-02
    coulomb-vp           its 12 at 1e-6, 13 at 1e-10, converged, |u| 1.570491923097283e+01 (1e-6)
    coulomb-vp-picard2   its 12 at 1e-6, 13 at 1e-10, converged

Development, before the merge: rotated-plaw-picard2 18 its; coulomb-vp 13 its at
1e-10 and not converged (line search stalled); coulomb-vp-picard2 29 its at 1e-10.
"""

from petsc4py import PETSc

_options = PETSc.Options()
_options["vec_mdot_use_gemv"] = 0
_options["vec_maxpy_use_gemv"] = 0

import hashlib

import numpy as np
import sympy

import underworld3 as uw
from underworld3.utilities.fault_contact import add_coulomb_fault_bc
from underworld3.utilities.fault_split import split_fault
from underworld3.utilities.line_cut import cut_along_lines, pull_vertex_onto

CASES = ("rotated", "rotated-fmg", "rotated-plaw", "rotated-plaw-picard2",
         "coulomb-vp", "coulomb-vp-picard2")
DEFAULT_TOL = {"rotated": 1e-10, "rotated-fmg": 1e-9, "rotated-plaw": 1e-9,
               "rotated-plaw-picard2": 1e-9, "coulomb-vp": 1e-6,
               "coulomb-vp-picard2": 1e-6}
WALLS = ("Left", "Right", "Top", "Bottom")
TIP_A = np.array([0.30, 0.45])
TIP_B = np.array([0.70, 0.55])

params = uw.Params(
    uw_case=uw.Param("rotated-plaw", description=f"one of {', '.join(CASES)}"),
    uw_tol=uw.Param(0.0, description="solver tolerance; 0 takes the case's default"),
)
case = str(params.uw_case)
if case not in CASES:
    raise ValueError(f"unknown case {case!r}; choose one of {CASES}")
tol = float(params.uw_tol) or DEFAULT_TOL[case]


def sha(array):
    data = np.ascontiguousarray(np.asarray(array, dtype=np.float64))
    return hashlib.sha256(data.tobytes()).hexdigest()[:16]


def linear_rotated(mesh):
    x, y = mesh.X
    v = uw.discretisation.MeshVariable("v", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable("p", mesh, 1, degree=1)
    s = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    s.constitutive_model = uw.constitutive_models.ViscousFlowModel
    s.constitutive_model.Parameters.shear_viscosity_0 = 1.0 + 10 * y
    s.bodyforce = sympy.Matrix([sympy.sin(sympy.pi * y), sympy.cos(sympy.pi * x) * (1 + x)])
    for wall in WALLS:
        s.add_rotated_freeslip_bc(0, wall)
    s.petsc_use_pressure_nullspace = True
    return s, v, p


def power_law_rotated(mesh):
    x, y = mesh.X
    v = uw.discretisation.MeshVariable("plv", mesh, 2, degree=2, continuous=True)
    p = uw.discretisation.MeshVariable("plp", mesh, 1, degree=1, continuous=False)
    s = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    s.constitutive_model = uw.constitutive_models.ViscousFlowModel
    g = sympy.Matrix([[v.sym[0].diff(x), v.sym[0].diff(y)],
                      [v.sym[1].diff(x), v.sym[1].diff(y)]])
    e = 0.5 * (g + g.T)
    e_II = sympy.sqrt(0.5 * (e[0, 0] ** 2 + e[1, 1] ** 2) + e[0, 1] ** 2 + 1.0e-12)
    s.constitutive_model.Parameters.shear_viscosity_0 = e_II ** (1.0 / 3.0 - 1.0)
    s.bodyforce = sympy.Matrix([[0.0, -2.0 * sympy.cos(sympy.pi * x)]])
    s.penalty = 0.0
    s.petsc_use_pressure_nullspace = True
    s.consistent_jacobian = True
    for wall in WALLS:
        s.add_rotated_freeslip_bc(0, wall)
    return s, v, p


def split_box(cell_size=1 / 24, name="Flt"):
    base = uw.meshing.UnstructuredSimplexBox(
        minCoords=(0.0, 0.0), maxCoords=(1.0, 1.0),
        cellSize=cell_size, regular=False, qdegree=2)
    boundaries = base._boundaries_with(name)
    dm = pull_vertex_onto(base.dm, np.vstack([TIP_A, TIP_B]))
    dm, _info = cut_along_lines(dm, [np.vstack([TIP_A, TIP_B])],
                                label=name, label_value=boundaries[name].value)
    cut = uw.discretisation.Mesh(
        dm, simplex=True, coordinate_system_type=base.CoordinateSystem.coordinate_type,
        qdegree=base.qdegree, boundaries=boundaries, verbose=False)
    cut.parent = base
    cut._relationship_kind = "refinement"
    cut._refine_dofs_coincide = False
    cut.regions = base.regions
    cut._parent_mesh_version = base._mesh_version
    return split_fault(cut, name)


def coulomb_viscoplastic():
    mesh = split_box()
    x, y = mesh.X
    d = (TIP_B - TIP_A) / np.linalg.norm(TIP_B - TIP_A)
    tau_inf = float(d[0] ** 2 - d[1] ** 2)
    v = uw.discretisation.MeshVariable("v", mesh, 2, degree=2)
    p = uw.discretisation.MeshVariable("p", mesh, 1, degree=0, continuous=False)
    s = uw.systems.Stokes(mesh, velocityField=v, pressureField=p)
    s.constitutive_model = uw.constitutive_models.ViscoPlasticFlowModel
    s.constitutive_model.Parameters.shear_viscosity_0 = 1.0
    s.constitutive_model.Parameters.yield_stress = 0.6
    s.constitutive_model.Parameters.strainrate_inv_II_min = 1.0e-4
    s.petsc_use_pressure_nullspace = True
    for wall in WALLS:
        s.add_dirichlet_bc((y - 0.5, 0.0), wall)
    add_coulomb_fault_bc(s, 1.0, "Flt", sigma_n=0.5 * tau_inf, V0=1e-5)
    return s, v, p


if case == "rotated":
    mesh = uw.meshing.StructuredQuadBox(elementRes=(8, 8), minCoords=(0.0, 0.0),
                                        maxCoords=(1.0, 1.0))
    s, v, p = linear_rotated(mesh)
elif case == "rotated-fmg":
    mesh = uw.meshing.UnstructuredSimplexBox(minCoords=(0, 0), maxCoords=(1, 1),
                                             cellSize=1 / 4, refinement=2, regular=True,
                                             qdegree=3)
    s, v, p = linear_rotated(mesh)
elif case.startswith("rotated-plaw"):
    mesh = uw.meshing.StructuredQuadBox(elementRes=(8, 8), minCoords=(0, 0),
                                        maxCoords=(1, 1), qdegree=3)
    s, v, p = power_law_rotated(mesh)
else:
    s, v, p = coulomb_viscoplastic()

s.tolerance = tol
if case.endswith("picard2"):
    s.solve(picard=2)
elif case.startswith("rotated") and not case.startswith("rotated-plaw"):
    s.solve(zero_init_guess=True)
else:
    s.solve()

info = getattr(s, "_rotated_freeslip_info", None) or {}
# Global 2-norms from PETSc's global vectors, each owned value counted once: comparable
# at any process count. Serially they agree with the hash table's full-array norms to
# the last digit or two; those are printed too, with the hashes.
u_global = float(np.sqrt(sum(c ** 2 for c in v.norm(1))))
p_global = float(p.norm(1))
line = (f"RES {case} tol={tol:g} np={uw.mpi.size} its={info.get('nonlinear_iterations')} "
        f"converged={info.get('converged')} switch_it={info.get('continuation_switch_iteration')} "
        f"picard_steps={info.get('picard_steps')} global|u|={u_global:.15e} global|p|={p_global:.15e}")
if uw.mpi.size == 1:
    u_array, p_array = np.asarray(v.array), np.asarray(p.array)
    line += (f" |u|={np.linalg.norm(u_array):.15e} |p|={np.linalg.norm(p_array):.15e}"
             f" u={sha(u_array)} p={sha(p_array)}")
uw.pprint(line)
