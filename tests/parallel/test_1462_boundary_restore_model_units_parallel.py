"""The boundary restore works in model units with reference quantities, at np > 1
(#1462): a SphericalShell pushed outward keeps every particle on every rank."""
import numpy as np
import pytest
import sympy

import underworld3 as uw

pytestmark = [pytest.mark.level_1, pytest.mark.tier_b, pytest.mark.mpi(min_size=2),
              pytest.mark.timeout(300, method="thread")]


def test_a_spherical_shell_with_reference_quantities_keeps_its_particles():
    uw.reset_default_model()
    uw.get_default_model().set_reference_quantities(
        shell_thickness=uw.quantity(2200, "km"),
        thermal_diffusivity=uw.quantity(1e-6, "m**2/s"),
        mantle_viscosity=uw.quantity(1e22, "Pa*s"),
        temperature_contrast=uw.quantity(2500, "K"))
    try:
        mesh = uw.meshing.SphericalShell(radiusInner=0.55, radiusOuter=1.0, cellSize=0.25,
                                         qdegree=2)
        swarm = uw.swarm.Swarm(mesh)
        swarm.populate(fill_param=2)
        n0 = uw.mpi.comm.allreduce(swarm.local_size)
        x = mesh.X
        r = sympy.sqrt(sum(xi**2 for xi in x))
        for _ in range(3):
            swarm.advection(sympy.Matrix([[xi / r for xi in x]]), 0.05)
        assert uw.mpi.comm.allreduce(swarm.local_size) == n0
    finally:
        uw.reset_default_model()
