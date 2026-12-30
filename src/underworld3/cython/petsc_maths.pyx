from typing import Union
import sympy
import numpy as np

import underworld3
import underworld3.timing as timing
from   underworld3.utilities._jitextension import getext, JITCallbackSet

from petsc4py import PETSc

include "petsc_extras.pxi"

cdef extern from "petsc.h" nogil:
    PetscErrorCode PetscDSSetObjective( PetscDS, PetscInt, PetscDSResidualFn )
    PetscErrorCode DMPlexComputeIntegralFEM( PetscDM, PetscVec, PetscScalar*, void* )
    PetscErrorCode DMPlexComputeCellwiseIntegralFEM( PetscDM, PetscVec, PetscVec, void* )


def _pack_manifest(manifest):
    """The current values of the JIT constants manifest as a contiguous array."""
    from underworld3.utilities._jitextension import _pack_constants
    if not manifest:
        return None
    return np.ascontiguousarray(_pack_constants(manifest), dtype=np.float64)


cdef _set_ds_constants(PetscDS ds, manifest):
    """Hand the current UWexpression values to the DS the integral kernel reads.

    The JIT routes every ``uw.function.expression`` in the integrand to PETSc's
    constants array (the same mechanism the solvers use, so a changed value does
    not recompile). A DS that never receives the values hands the kernel zeros:
    a viscosity, a time or any other expression in an integrand silently
    integrated to nothing (found on the cylinder drag, 2026-09-05).
    """
    cdef double[::1] vals
    values = _pack_manifest(manifest)
    if values is None or len(values) == 0:
        return
    vals = values
    CHKERRQ(PetscDSSetConstants(ds, len(values), <const PetscScalar*>&vals[0]))


def dm_force_coordinate_field(dm):
    """Force coordinate field creation and strip boundary labels from the
    coordinate DM.  Must be called after createCoordinateSpace and after
    boundary labels have been added to mesh.dm.

    Two effects, both on ``dm``'s coordinate DM and the field over it: the
    coordinate ``DMField`` is created now, on every rank that calls this (a
    lazily created one appeared only on ranks holding cells, and each creation
    takes a tag from the communicator, #1271, #975); and every label of the
    coordinate DM but ``depth`` and ``celltype`` is removed. ``dm``'s own
    labels are untouched.

    Issue #96: DMClone (inside createCoordinateSpace) copies ALL labels from
    mesh.dm to the coordinate DM.  When DMPlexComputeBdIntegral later lazily
    recreates the coordinate field, DMCompleteBCLabels_Internal fails with
    MPI errors on the boundary labels.  This function forces the coordinate
    field to be created NOW and strips the labels so the cached field is used
    instead of being lazily recreated.
    """
    cdef DM c_dm = dm
    CHKERRQ(UW_DMForceCoordinateField(c_dm.dm))


def _dimensionless_factor(units):
    """0.01 for percent, 1e-6 for ppm, 1e-3 for mm/m: the factor of a
    dimensionless unit that has one. None for any other unit, or none."""
    if units is None:
        return None
    from underworld3.scaling import units as ureg
    try:
        unit = ureg.parse_expression(units).units if isinstance(units, str) else units
        unit = getattr(unit, "units", unit)
        if dict(unit.dimensionality):
            return None
        factor = float(ureg.Quantity(1.0, unit).to(ureg.dimensionless).magnitude)
    except Exception:          # sanctioned: not a unit pint reads, so no factor
        return None
    return None if factor == 1.0 else factor


def _refuse_a_unit_with_a_factor(fn, what):
    """Refuse an integrand that holds a variable or constant in percent, ppm or
    another dimensionless unit with a factor, while reference quantities are set.

    There such a value is stored as its number in that unit (50 for 50 percent),
    where a product needs the fraction, and the factor is lost from the units of
    a product, so the integral would be out by the factor (100 for percent). The
    storage is a change of its own; until it is made the integral is refused
    rather than returned wrong. Without reference quantities the value is stored
    as the fraction (SI numbers, #1325) and the integral is right."""
    import sympy
    model = underworld3.get_default_model()
    if not model.has_units_active():
        return
    from underworld3.units import _owning_meshvar
    from underworld3.function.expressions import UWexpression
    from underworld3.function.quantities import UWQuantity

    found = []
    stack, seen = [fn], set()
    while stack:
        item = stack.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, sympy.MatrixBase):
            stack.extend(item)
            continue
        if isinstance(item, (UWexpression, UWQuantity)):
            units = getattr(item, "units", None)
            if _dimensionless_factor(units) is not None:
                found.append((str(getattr(item, "name", None) or item), units))
            inner = getattr(item, "sym", None) if isinstance(item, UWexpression) else None
            if inner is not None and inner is not item:
                stack.append(inner)
            continue
        if not isinstance(item, sympy.Basic):
            continue
        variable = _owning_meshvar(item)
        if variable is not None:
            units = getattr(variable, "units", None)
            if _dimensionless_factor(units) is not None:
                found.append((f"variable '{variable.name}'", units))
            continue
        stack.extend(item.args)
    if not found:
        return
    listed = ", ".join(f"{name} in {units}" for name, units in found)
    raise ValueError(
        f"{what}: the integrand holds {listed}, a dimensionless unit with a "
        f"factor. With reference quantities such a value is stored as its number "
        f"in that unit (50 for 50 percent), where the fraction is needed, so the "
        f"integral would be out by that factor; this is a known fault in how "
        f"such values are stored, and the integral is refused rather than "
        f"returned wrong. Declare the variable or constant 'dimensionless' "
        f"holding the fraction (0.5 for 50 percent), or integrate in a model "
        f"without reference quantities, where the fraction is stored.")


def _integral_in_its_units(raw, fn, mesh, power, what):
    """The integral ``raw`` (PETSc's number, or one per cell, in the model's frame)
    in the units it is labelled with: the integrand's units times the coordinate
    unit to ``power`` (the measure's dimension).

    The model-frame number is the integrand in its model scale times the measure
    in model lengths. The integrand's scale is the one its values were written
    in (``get_scale_for_dimensionality``); the length is the one this mesh's
    coordinates are stored in (``CoordinateSystem._length_scale``, metres per
    model unit, fixed when the mesh was made). The factor (length / coordinate
    unit)**power was left out, which is 1 only when the reference length is
    one coordinate unit (#1466). Without reference quantities the integrand's
    values are SI numbers (#1325) and the mesh is in metres. An integrand
    holding a value in percent, ppm or another dimensionless unit with a factor
    is refused while reference quantities are set
    (``_refuse_a_unit_with_a_factor``).

    Not yet right under overdetermined reference quantities (#1468): there the
    mesh's length can differ from the model's length scale, and a coordinate
    inside the integrand (``Integral(mesh, x)``) is scaled by the model's
    length, so the result is out by the ratio of the two. Integrands of field
    values and constants are unaffected.

    No units in the integrand or the coordinates: the number, as before. A
    scaling that fails raises; the model-frame number was handed back as if it
    were physical.
    """
    from underworld3.scaling import units as ureg

    def meaningful(u):
        if u is None:
            return False
        try:
            return u != ureg.dimensionless
        except Exception:
            return True

    integrand_units = underworld3.get_units(fn)
    coord_units = underworld3.get_units(mesh.X[0])
    integrand_has = meaningful(integrand_units)
    coord_has = meaningful(coord_units)
    if not (integrand_has or coord_has):
        return raw

    try:
        model = underworld3.get_default_model()
        cs = mesh.CoordinateSystem
        metres = float(cs._length_scale) if getattr(cs, "_scaled", False) else 1.0
        if not integrand_has:
            integrand = 1.0 * ureg.dimensionless
        elif underworld3.is_nondimensional_scaling_active() and model.has_units():
            integrand = model.get_scale_for_dimensionality(
                (1.0 * integrand_units).dimensionality)
            integrand = getattr(integrand, "_pint_qty", integrand)
        else:
            integrand = 1.0 * (1.0 * integrand_units).to_base_units().units
        target = ((integrand_units if integrand_has else ureg.dimensionless)
                  * (coord_units if coord_has else ureg.meter) ** power)
        factor = (integrand * (metres * ureg.meter) ** power).to(target).magnitude
    except Exception as err:
        raise RuntimeError(
            f"{what}: the integral could not be put in its units "
            f"({integrand_units} times the coordinate unit to the power {power}): "
            f"{err}") from err

    if np.ndim(raw) == 0:
        return underworld3.quantity(float(raw) * factor, target)
    from underworld3.utilities.unit_aware_array import UnitAwareArray
    return UnitAwareArray(np.asarray(raw) * factor, units=target)


class Integral:
    """
    The `Integral` class constructs the volume integral

    .. math:: F_{i}  =   \int_V \, f(\mathbf{x}) \, \mathrm{d} V

    for some scalar function :math:`f` over the mesh domain :math:`V`.

    Parameters
    ----------
    mesh :
        The mesh over which integration is performed.
    fn :
        Function to be integrated.

    Example
    -------
    Calculate volume of mesh:

    >>> import underworld3 as uw
    >>> import numpy as np
    >>> mesh = uw.discretisation.Box()
    >>> volumeIntegral = uw.maths.Integral(mesh=mesh, fn=1.)
    >>> np.allclose( 1., volumeIntegral.evaluate(), rtol=1e-8)
    True
    """

    @timing.routine_timer_decorator
    def __init__( self,
                  mesh:  underworld3.discretisation.Mesh,
                  fn:    Union[float, int, sympy.Basic] ):

        self.mesh = mesh
        self.fn = sympy.sympify(fn)
        # In a model with reference quantities a function of a dimensional
        # argument (sin(pi*x), x a length) is refused, as at evaluate.
        from underworld3.function import functions_unit_system as _fus
        _fus._refuse_dimensional_function_argument(self.fn, where="Integral")
        super().__init__()

    @timing.routine_timer_decorator
    def _integrate(self, verbose=False):
        """The integral, as PETSc computed it: in the model's own frame, with no units.

        :meth:`evaluate` labels and re-scales this number. A caller working in
        the solver's frame (the adjoint, whose state and duals live there)
        needs the number itself.
        """
        if len(self.mesh.vars)==0:
            raise RuntimeError("The mesh requires at least a single variable for integration to function correctly.\n"
                               "This is a PETSc limitation.")

        # Create JIT extension.
        #
        # Note that - we pass in the mesh variables as primary variables, as this
        # is how they are represented on the mesh DM.

        # Note that -  (at this time) PETSc does not support vector integrands, so
        # if we wish to do vector integrals we'll need to split out the components
        # and calculate them individually. Let's support only scalars for now.

        # Note that - DMPlexComputeIntegralFEM returns an array even though we have set only
        # one objective function and only expect one non-zero value to be returned
        # Temporary workaround for this is to over-allocate the array we collect.

        if isinstance(self.fn, sympy.vector.Vector):
            raise RuntimeError("Integral evaluation for Vector integrands not supported.")
        elif isinstance(self.fn, sympy.vector.Dyadic):
            raise RuntimeError("Integral evaluation for Dyadic integrands not supported.")


        self.dm = self.mesh.dm  # .clone()
        mesh=self.mesh

        _getext_result = getext(self.mesh, JITCallbackSet(residual=(self.fn,)),
                                self.mesh.vars.values(), verbose=verbose)
        cdef PtrContainer ext = _getext_result.ptrobj

        # Pull out vec for variables, and go ahead with the integral

        self.mesh.update_lvec()
        a_global = self.dm.getGlobalVec()
        self.dm.localToGlobal(self.mesh.lvec, a_global)

        cdef Vec cgvec
        cgvec = a_global

        cdef DM dm = self.dm
        cdef DS ds = self.dm.getDS()
        cdef PetscScalar val_array[256]

        # Now set callback (and the current constant values the kernel reads)...
        ierr = PetscDSSetObjective(ds.ds, 0, ext.fns_residual[0]); CHKERRQ(ierr)
        _set_ds_constants(ds.ds, _getext_result.constants_manifest)
        ierr = DMPlexComputeIntegralFEM(dm.dm, cgvec.vec, &(val_array[0]), NULL); CHKERRQ(ierr)

        self.dm.restoreGlobalVec(a_global)

        # We're making an assumption here that PetscScalar is same as double.
        # Need to check where this may not be the case.
        cdef double vald = <double> val_array[0]
        return vald

    def evaluate(self, verbose=False):
        """
        Evaluate the integral and return the result with units (if applicable).

        Returns
        -------
        float or UWQuantity
            The integral value. If the integrand has units AND the mesh coordinates
            have units, returns a UWQuantity with proper dimensional analysis
            (integrand_units * volume_units). Otherwise returns a plain float.
        """
        _refuse_a_unit_with_a_factor(self.fn, "Integral")
        return _integral_in_its_units(
            self._integrate(verbose), self.fn, self.mesh, self.mesh.dim, "Integral")


class CellWiseIntegral:
    """
    Compute volume integrals over each mesh cell individually.

    The ``CellWiseIntegral`` class constructs cell-by-cell volume integrals:

    .. math:: F_c  =   \\int_{V_c} \\, f(\\mathbf{x}) \\, \\mathrm{d} V

    for some scalar function :math:`f` over each cell volume :math:`V_c`.

    Unlike :class:`Integral` which returns a single scalar over the entire
    mesh domain, this class returns an array with one value per mesh cell.

    Parameters
    ----------
    mesh : underworld3.discretisation.Mesh
        The mesh over which integration is performed.
    fn : float, int, or sympy.Basic
        Function to be integrated.

    See Also
    --------
    Integral : For domain-wide (global) volume integrals.
    """

    @timing.routine_timer_decorator
    def __init__( self,
                  mesh:  underworld3.discretisation.Mesh,
                  fn:    Union[float, int, sympy.Basic] ):

        self.mesh = mesh
        self.fn = sympy.sympify(fn)
        # In a model with reference quantities a function of a dimensional
        # argument (sin(pi*x), x a length) is refused, as at evaluate.
        from underworld3.function import functions_unit_system as _fus
        _fus._refuse_dimensional_function_argument(self.fn, where="CellWiseIntegral")
        super().__init__()

    @timing.routine_timer_decorator
    def evaluate(self):
        """
        Evaluate the cell-wise integral and return results per cell.

        Returns
        -------
        ndarray
            Array of integral values, one per (rank-local) mesh cell.

        Raises
        ------
        RuntimeError
            If the mesh has no variables (PETSc limitation).
            If the integrand is a Vector or Dyadic (not supported).
        """
        if len(self.mesh.vars)==0:
            raise RuntimeError("The mesh requires at least a single variable for integration to function correctly.\n"
                               "This is a PETSc limitation.")

        # Create JIT extension.
        # Note that we pass in the mesh variables as primary variables, as this
        # is how they are represented on the mesh DM.

        # Note that (at this time) PETSc does not support vector integrands, so
        # if we wish to do vector integrals we'll need to split out the components
        # and calculate them individually. Let's support only scalars for now.
        _refuse_a_unit_with_a_factor(self.fn, "CellWiseIntegral")
        if isinstance(self.fn, sympy.vector.Vector):
            raise RuntimeError("Integral evaluation for Vector integrands not supported.")
        elif isinstance(self.fn, sympy.vector.Dyadic):
            raise RuntimeError("Integral evaluation for Dyadic integrands not supported.")

        _getext_result = getext(self.mesh, JITCallbackSet(residual=(self.fn,)),
                                self.mesh.vars.values())
        cdef PtrContainer ext = _getext_result.ptrobj

        # Pull out vec for variables, and go ahead with the integral
        self.mesh.update_lvec()
        a_global = self.mesh.dm.getGlobalVec()
        self.mesh.dm.localToGlobal(self.mesh.lvec, a_global)
        cdef Vec cgvec
        cgvec = a_global

        # Integrate on the mesh DM with its own DS (the `Integral` pattern
        # above).  The JIT objective is compiled against the mesh's
        # multi-field packing, so it must be evaluated with the mesh DS and
        # the mesh-packed solution vector.  An earlier clone + createDefault
        # + createDS variant attached a single P1 field to the cloned DM
        # while cgvec remained packed for mesh.dm — the layout mismatch made
        # the integral read the wrong DOFs and over-count (~2x for fn=1 on
        # the unit square; the same defect that forced the PR #172 revert
        # for Integral, see 88807c26).
        #
        # Note: setting the objective on the shared mesh DS re-inherits the
        # issue-#171 repeated-call cost-growth behaviour that Integral has —
        # accepted here for correctness parity.
        cdef DM dm = self.mesh.dm
        cdef DS ds = self.mesh.dm.getDS()
        CHKERRQ( PetscDSSetObjective(ds.ds, 0, ext.fns_residual[0]) )
        _set_ds_constants(ds.ds, _getext_result.constants_manifest)

        # DMPlexComputeCellwiseIntegralFEM writes Nf scalars per cell into a
        # flat [cell*Nf + field] layout when the output vector carries no
        # DM/section.  Only field 0 has an objective; the other field slots
        # are left at zero.
        num_fields = self.mesh.dm.getNumFields()
        cStart, cEnd = self.mesh.dm.getHeightStratum(0)
        num_cells = cEnd - cStart

        rvec_py = PETSc.Vec().createMPI((num_cells * num_fields, None),
                                        comm=self.mesh.dm.comm)
        cdef Vec rvec = rvec_py
        CHKERRQ( DMPlexComputeCellwiseIntegralFEM(dm.dm, cgvec.vec, rvec.vec, NULL) )
        self.mesh.dm.restoreGlobalVec(a_global)

        results = rvec_py.array.reshape(-1, num_fields)[:, 0].copy()
        rvec_py.destroy()

        return _integral_in_its_units(results, self.fn, self.mesh, self.mesh.dim,
                                      "CellWiseIntegral")


class BdIntegral:
    r"""
    The ``BdIntegral`` class constructs the boundary (surface/line) integral

    .. math:: F  =  \int_{\partial \Omega} \, f(\mathbf{x}, \mathbf{n}) \, \mathrm{d} S

    for some scalar function :math:`f` over a named boundary :math:`\partial \Omega`
    of the mesh. In 2D this is a line integral; in 3D a surface integral.

    The integrand may reference the outward unit normal via ``mesh.Gamma``
    (on external boundaries the components map to ``petsc_n[0], petsc_n[1],
    ...`` in the generated C code; on internal boundaries they resolve to the
    mesh's declared analytic normal — see ``Mesh._resolve_boundary_normals``).

    Parameters
    ----------
    mesh : underworld3.discretisation.Mesh
        The mesh whose boundary is integrated over.
    fn : float, int, or sympy.Basic
        Scalar function to be integrated.
    boundary : str
        Name of the boundary label (e.g. ``"Top"``, ``"Bottom"``, ``"Internal"``).
        Must be present in ``mesh.boundaries``.

    Example
    -------
    Calculate length of the top boundary of a unit box:

    >>> import underworld3 as uw
    >>> import numpy as np
    >>> mesh = uw.discretisation.Box()
    >>> bdIntegral = uw.maths.BdIntegral(mesh=mesh, fn=1., boundary="Top")
    >>> np.allclose( 1., bdIntegral.evaluate(), rtol=1e-8)
    True

    See Also
    --------
    Integral : For volume integrals over the entire mesh domain.
    """

    @timing.routine_timer_decorator
    def __init__( self,
                  mesh:     underworld3.discretisation.Mesh,
                  fn:       Union[float, int, sympy.Basic],
                  boundary: str ):

        self.mesh = mesh
        self.fn = sympy.sympify(fn)
        # In a model with reference quantities a function of a dimensional
        # argument (sin(pi*x), x a length) is refused, as at evaluate.
        from underworld3.function import functions_unit_system as _fus
        _fus._refuse_dimensional_function_argument(self.fn, where="BdIntegral")
        self.boundary = boundary

        # Validate boundary name
        if boundary not in [b.name for b in mesh.boundaries]:
            available = [b.name for b in mesh.boundaries]
            raise ValueError(
                f"Boundary '{boundary}' not found on mesh. "
                f"Available boundaries: {available}"
            )

        super().__init__()

    @timing.routine_timer_decorator
    def _integrate(self, verbose=False):
        """The boundary integral, as PETSc computed it: in the model's own frame, with no units.

        :meth:`evaluate` labels and re-scales this number. A caller working in
        the solver's frame (the adjoint, whose state and duals live there)
        needs the number itself.
        """
        if len(self.mesh.vars) == 0:
            raise RuntimeError(
                "The mesh requires at least a single variable for integration "
                "to function correctly.\nThis is a PETSc limitation."
            )

        if isinstance(self.fn, sympy.vector.Vector):
            raise RuntimeError("BdIntegral evaluation for Vector integrands not supported.")
        elif isinstance(self.fn, sympy.vector.Dyadic):
            raise RuntimeError("BdIntegral evaluation for Dyadic integrands not supported.")

        mesh = self.mesh

        # mesh.Gamma is resolved per boundary: external boundaries keep the
        # exact per-quadrature petsc_n[]; internal boundaries substitute the
        # declared analytic normal (petsc_n is orientation-ambiguous there,
        # see Mesh._resolve_boundary_normals / issue #327).
        fn = mesh._resolve_boundary_normals(self.fn, self.boundary)

        # Compile integrand using the boundary residual slot (includes petsc_n[] in signature)
        _getext_result = getext(
            self.mesh, JITCallbackSet(bd_residual=(fn,)),
            self.mesh.vars.values(), verbose=verbose)
        cdef PtrContainer ext = _getext_result.ptrobj

        # Prepare the solution vector on the original mesh DM
        self.mesh.update_lvec()
        a_global = mesh.dm.getGlobalVec()
        mesh.dm.localToGlobal(self.mesh.lvec, a_global)

        cdef Vec cgvec = a_global

        # Create a sandbox DM via DMClone + fresh coordinate space.
        # DMPlexComputeBdIntegral lazily initialises height-trace FE caches
        # on the coordinate DMField, which is shared via DMClone's refcount.
        # This corrupts solver DMs cloned from the same mesh.  The sandbox
        # gets its own coordinate field with empty caches, so the lazy init
        # writes there instead of on the original mesh DM.
        cdef PetscDM sandbox_dm = NULL
        CHKERRQ(UW_DMCreateBdIntegralSandbox(
            (<DM>mesh.dm).dm, &sandbox_dm))

        # Get the boundary label from the sandbox (shared with mesh.dm via DMClone)
        boundary_enum = mesh.boundaries[self.boundary]
        cdef PetscInt label_val = boundary_enum.value
        cdef PetscInt num_vals = 1
        cdef bytes boundary_bytes = self.boundary.encode('utf-8')

        cdef PetscDMLabel sandbox_label = NULL
        CHKERRQ(DMGetLabel(sandbox_dm, boundary_bytes, &sandbox_label))

        # The sandbox has its own DS (DMCreateDS): the constants go there.
        cdef PetscDS sandbox_ds = NULL
        CHKERRQ(DMGetDS(sandbox_dm, &sandbox_ds))
        _set_ds_constants(sandbox_ds, _getext_result.constants_manifest)

        # Output value
        cdef PetscScalar result = 0.0

        # Call the boundary integral on the SANDBOX DM
        ierr = UW_DMPlexComputeBdIntegral(
            sandbox_dm, cgvec.vec,
            sandbox_label, num_vals, &label_val,
            ext.fns_bd_residual[0],
            &result, NULL
        )
        CHKERRQ(ierr)

        # Clean up sandbox
        CHKERRQ(DMDestroy(&sandbox_dm))
        mesh.dm.restoreGlobalVec(a_global)

        cdef double vald = <double> result
        return vald

    def evaluate(self, verbose=False):
        """
        Evaluate the boundary integral and return the result.

        Returns
        -------
        float or UWQuantity
            The boundary integral value. If the integrand has units AND the
            mesh coordinates have units, returns a UWQuantity with proper
            dimensional analysis (integrand_units * coord_units^(dim-1)).
            Otherwise returns a plain float.
        """
        _refuse_a_unit_with_a_factor(self.fn, "BdIntegral")
        return _integral_in_its_units(
            self._integrate(verbose), self.fn, self.mesh, self.mesh.dim - 1, "BdIntegral")
