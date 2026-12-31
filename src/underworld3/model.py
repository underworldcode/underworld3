"""
Underworld3 Model Architecture

This module provides the Model class that serves as a central orchestrator for 
simulation components and object lifecycle management.

The Model object:
- Eliminates circular references by becoming the central authority for mesh/swarms
- Enables mesh swapping with automatic notification to dependent objects
- Provides simple container for organizing simulation components
- Supports serialization for model reuse and sharing

Design Philosophy:
- Simple orchestration, not complex validation
- Use existing sympy expressions, not separate parameter system
- PETSc handles command-line options
- Materials are just dictionaries of expressions/values
"""

import gc
import weakref
import json
from typing import Optional, Dict, Any, List
from enum import Enum
from pathlib import Path
import sympy
from datetime import datetime

# Pydantic imports for enhanced functionality
from pydantic import BaseModel, Field, ConfigDict, PrivateAttr
import yaml

# Import the Pint-native implementation
import os
import re
import sys

sys.path.append(os.path.dirname(__file__))

try:
    from pint_model_implementation import PintNativeModelMixin
except ImportError:
    # Create a minimal version if import fails
    class PintNativeModelMixin:
        pass



# The SI base unit of each fundamental dimension. Any of them the model has no
# reference for takes it as its scale: amount of substance always, and length,
# mass, time or temperature when the reference quantities do not fix it (see
# Model.get_scale_for_dimensionality).
_SI_BASE_UNITS = {
    "length": "meter", "mass": "kilogram", "time": "second", "temperature": "kelvin",
    "substance": "mole", "current": "ampere", "luminosity": "candela",
}

class _AutoSentinel:
    """Sentinel for "the user has not said where the transcript goes".

    Distinct from None, which means "off": the two have to be told apart,
    because a default that cannot be switched off is worse than no default.

    Copy-stable on purpose. ``PrivateAttr`` deep-copies its default, and a bare
    ``object()`` would come back as a DIFFERENT object per model, so every
    identity check against it would silently fail.
    """

    __slots__ = ()

    def __repr__(self):
        return "<auto>"

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


_AUTO = _AutoSentinel()

TRANSCRIPTS_DIR = "transcripts"

# An extra reference quantity (one whose dimensions the quantities before it
# already cover) is accepted when it agrees with the value they imply within
# this relative tolerance, and refused otherwise (#1468).
REFERENCE_QUANTITY_RTOL = 1e-6

_REFERENCE_DIMENSIONS = ("[length]", "[time]", "[mass]", "[temperature]")


def _refuse_contradictory_reference_quantities(quantities):
    """Raise if the reference quantities contradict each other (#1468).

    ``quantities`` maps names to Pint quantities, in the order the user gave
    them. Each quantity is taken in turn: one whose dimensions are not covered
    by the quantities before it sets a scale; one whose dimensions are covered
    is an extra, and must agree, within ``REFERENCE_QUANTITY_RTOL``, with the
    value those quantities imply. The extra is therefore the quantity given
    last among those that over-determine a scale. A quantity that sets no scale
    (dimensionless, or with a dimension other than length, time, mass and
    temperature) is refused. Nothing is changed: the caller checks first.
    """
    import numpy as np

    advice = ("Set it as an ordinary parameter (a uw.quantity or a model "
              "parameter), not as a reference quantity.")
    kept_rows, kept_logs, kept_names = [], [], []
    for name, qty in quantities.items():
        given = (f"{qty.magnitude:g} {qty.units}" if hasattr(qty, "units")
                 else repr(qty))
        dims = dict(getattr(qty, "dimensionality", {}) or {})
        other = sorted(d for d, p in dims.items()
                       if p != 0 and d not in _REFERENCE_DIMENSIONS)
        row = [dims.get(d, 0) for d in _REFERENCE_DIMENSIONS]
        if other or not any(row):
            what = (f"has the dimension {', '.join(other)}" if other
                    else "is dimensionless")
            raise ValueError(
                f"{name} = {given}: a reference quantity sets the scale of length, "
                f"time, mass or temperature, and this one {what}, so it sets no "
                f"scale. {advice}")
        magnitude = float(qty.to_base_units().magnitude)
        if np.linalg.matrix_rank(np.array(kept_rows + [row], dtype=float)) > len(kept_rows):
            kept_rows.append(row)
            kept_logs.append(np.log10(magnitude))
            kept_names.append(name)
            continue
        # covered: the row is a combination of the kept rows, so the value the
        # kept quantities imply is the same for any solution of their system
        scales_log = np.linalg.lstsq(np.array(kept_rows, dtype=float),
                                     np.array(kept_logs), rcond=None)[0]
        implied_si = 10.0 ** float(np.dot(row, scales_log))
        if abs(magnitude / implied_si - 1.0) <= REFERENCE_QUANTITY_RTOL:
            continue
        base = qty.to_base_units().units
        implied = (implied_si * base).to(qty.units)
        raise ValueError(
            f"{name} = {given} contradicts the other reference quantities: "
            f"{', '.join(kept_names)} already set the scale of its dimensions, and "
            f"imply {name} = {implied.magnitude:.4g} {implied.units}. An extra "
            f"reference quantity must agree with them (to a relative tolerance of "
            f"{REFERENCE_QUANTITY_RTOL:g}); one that does not would put the mesh "
            f"and the material properties on different scales. {advice}")


def _transcript_disabled():
    """Whether the automatic transcript should stay off.

    Off under pytest — 1800 tests should not each leave a directory — and off
    when ``UW_TRANSCRIPT`` says so, which is the switch for CI and for anyone
    who does not want the files.
    """
    setting = os.environ.get("UW_TRANSCRIPT", "").strip().lower()
    if setting in ("off", "0", "no", "none", "false"):
        return True
    if setting:
        return False
    return "PYTEST_CURRENT_TEST" in os.environ or "pytest" in sys.modules


def _launch_stem():
    """A short name for the run, taken from the script that started it."""
    entry = sys.argv[0] if sys.argv else ""
    if not entry or entry == "-c":
        return "interactive"
    stem = os.path.splitext(os.path.basename(entry))[0]
    return "".join(c if (c.isalnum() or c in "-_") else "-" for c in stem) or "run"


def _launch_manifest():
    """What was invoked, as far as it can be known.

    A programmatic launcher cannot be made reproducible by fiat, but what was
    actually run CAN be written down: the command line, the interpreter, the
    working directory, the package version, and the commit if there is one.
    That is the difference between "I cannot reproduce this" and "I know
    exactly what produced it and can decide what to change".
    """
    from datetime import datetime, timezone

    import underworld3 as uw

    manifest = {
        "started": datetime.now().astimezone().isoformat(timespec="seconds"),
        "argv": list(sys.argv),
        "executable": sys.executable,
        "cwd": os.getcwd(),
        "underworld3": getattr(uw, "__version__", "unknown"),
        "underworld3_path": os.path.dirname(getattr(uw, "__file__", "") or ""),
        "python": sys.version.split()[0],
        "mpi_size": int(uw.mpi.size),
    }
    try:
        manifest["host"] = os.uname().nodename
    except Exception:
        pass
    # The entry script is copied beside this; imported modules are NOT, so a
    # commit id is what covers the rest when the work is under version control.
    try:
        import subprocess

        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            timeout=5, cwd=os.getcwd(),
        )
        if sha.returncode == 0:
            manifest["git_commit"] = sha.stdout.strip()
            dirty = subprocess.run(
                ["git", "status", "--porcelain"], capture_output=True, text=True,
                timeout=5, cwd=os.getcwd(),
            )
            manifest["git_dirty"] = bool(dirty.stdout.strip())
    except Exception:
        pass
    return manifest


class ModelState(Enum):
    """Model lifecycle states"""

    INITIALIZING = "initializing"
    CONFIGURED = "configured"
    READY = "ready"
    RUNNING = "running"
    COMPLETED = "completed"
    ERROR = "error"


class ModelStep:
    """What one timestep did — the transcript entry for a ``model.step`` block.

    Ordered, so ``[e.name for e in step.events]`` is the sequence of operators
    the step actually applied. That sequence is what makes a step auditable
    (did this run do what the write-up says?) and what a replay needs in
    order to reproduce it.
    """

    __slots__ = ("index", "t0", "dt", "label", "events", "completed", "snapshot",
                 "wall", "abandoned_by")

    def __init__(self, index, t0, dt, label=None):
        self.index = index
        self.t0 = t0
        self.dt = dt
        self.label = label
        self.events = []
        self.completed = False
        # Seconds of wall clock the block took. Not physics, but the number you
        # want when watching a run: a step that suddenly takes ten times as
        # long is the first sign of a solver in trouble.
        self.wall = None
        # What stopped a step that did not commit: the exception's class and
        # message, so the record says why a step was abandoned and not only
        # that it was.
        self.abandoned_by = None
        # The state this step STARTED from, when the recording policy kept one.
        # Taken before the operators ran, which is the only correct point: a
        # DDt shifts its history in its post-solve hook, so a snapshot taken
        # afterwards holds the shifted history rather than the step's input.
        self.snapshot = None

    @property
    def restorable(self):
        """Whether this step kept the state it started from."""
        return self.snapshot is not None

    @property
    def t1(self):
        """The end of the interval this step covers."""
        return self.t0 + self.dt

    def _record(self, kind, name, **detail):
        self.events.append({"kind": kind, "name": name, **detail})

    def as_dict(self):
        """This step as plain JSON-able data — the on-disk log's line format.

        Dimensional values become ``{"magnitude": ..., "units": ...}``, the
        same split the on-disk snapshot uses, so a log written by a run with
        units is readable without a live model to interpret it.

        ``snapshot`` is deliberately absent: it is megabytes of field data and
        does not survive the process. ``restorable`` records whether one was
        held, which is what a reader of the log can act on.

        Each value keeps the units the run actually held it in, which is why
        ``t0`` may read in Myr beside a ``dt`` in seconds: the clock came from
        the tracker and the interval from ``estimate_dt()``. The log is a
        transcript of the run, not a tidied report of it — convert on the way out.
        """
        return {
            "kind": "step",
            "index": self.index,
            "label": self.label,
            "t0": _jsonable_quantity(self.t0),
            "t1": _jsonable_quantity(self.t1),
            "dt": _jsonable_quantity(self.dt),
            "completed": bool(self.completed),
            "restorable": bool(self.restorable),
            "wall": None if self.wall is None else float(self.wall),
            "events": [dict(e) for e in self.events],
            **({"abandoned_by": dict(self.abandoned_by)} if self.abandoned_by else {}),
        }

    def __repr__(self):
        state = "" if self.completed else " ABANDONED"
        seq = " -> ".join(_operator_text(e) for e in self.events) or "(nothing)"
        tag = f" {self.label!r}" if self.label else ""
        return f"<step {self.index}{tag} dt={self.dt} {seq}{state}>"


def _operator_text(event):
    """One operator as a reader sees it, in every view: ``Stokes(v)`` — the
    name the user wrote, not ``solve:SNES_Stokes(v)`` — and a history shift
    as ``shift EulerianSUPG(T)``. Anything else keeps its kind as a prefix."""
    from underworld3.utilities.transcript_report import _short_operator

    kind, name = event.get("kind"), _short_operator(event.get("name", "?"))
    if kind == "solve":
        return name
    if kind == "history_shift":
        return f"shift {name}"
    if kind == "history_projection":
        return f"project {name}"
    if kind == "adjoint_solve":
        return f"adjoint {name}"
    return f"{kind}:{name}"


def _quantity_parts(value):
    """``(magnitude, unit string or None)`` for a value that may be dimensional."""
    if hasattr(value, "magnitude") and hasattr(value, "units"):
        try:
            return float(value.magnitude), str(value.units)
        except (TypeError, ValueError):
            return None, str(value.units)
    try:
        return float(value), None
    except (TypeError, ValueError):
        return None, None


_UNIT_SYMBOLS = {
    "second": "s", "minute": "min", "hour": "hr", "day": "d",
    "year": "yr", "kiloyear": "kyr", "megayear": "Myr", "gigayear": "Gyr",
    "meter": "m", "kilometer": "km", "centimeter": "cm", "millimeter": "mm",
    "kelvin": "K", "kilogram": "kg", "pascal": "Pa", "newton": "N",
    "joule": "J", "watt": "W",
}


def _abbreviate_unit(unit):
    """A short unit name for a column header or a scale: each unit name in a
    pint unit string by its symbol, "pascal * second" as "Pa s" and
    "millimeter / year" as "mm/yr". Names without a symbol stay as they are."""
    if unit is None:
        return ""
    text = re.sub(r"[A-Za-z_]+", lambda m: _UNIT_SYMBOLS.get(m.group(0), m.group(0)), str(unit))
    return text.replace(" * ", " ").replace(" / ", "/")


def _in_units_of(value, unit):
    """``value`` as a bare number in ``unit``, or its own magnitude if it cannot
    be converted. A text log is a report: one time column, one unit."""
    if unit is None:
        magnitude, _ = _quantity_parts(value)
        return magnitude
    try:
        return float(value.to(unit).magnitude)
    except Exception:
        magnitude, _ = _quantity_parts(value)
        return magnitude


def _bare(value, unit):
    """A serialised value as a bare number, converted to ``unit`` if it can be.

    ``value`` is what :meth:`ModelStep.as_dict` produced: a float, or a
    ``{"magnitude", "units"}`` pair. The text log shows one time column in one
    unit, so a ``dt`` in seconds beside a clock in Myr is converted rather than
    printed as it stands.
    """
    if not isinstance(value, dict):
        try:
            return float(value)
        except (TypeError, ValueError):
            return float("nan")
    magnitude = value.get("magnitude")
    units = value.get("units")
    if unit is None or units is None or str(units) == str(unit):
        try:
            return float(magnitude)
        except (TypeError, ValueError):
            return float("nan")
    try:
        import underworld3 as uw

        return float(uw.quantity(float(magnitude), str(units)).to(unit).magnitude)
    except Exception:
        try:
            return float(magnitude)
        except (TypeError, ValueError):
            return float("nan")


def _pretty_time(value):
    """A compact, readable rendering of a clock value for a log note."""
    magnitude, unit = _quantity_parts(value)
    if magnitude is None:
        return str(value)
    if unit is None:
        return f"{magnitude:.6g}"
    return f"{magnitude:.6g} {_abbreviate_unit(unit)}"


def _jsonable_quantity(value):
    """A number, or a dimensional value split into magnitude and units.

    Duck-typed, because ``uw.quantity`` returns a ``UWQuantity``, which is not
    a ``pint.Quantity`` subclass — an isinstance test against either would
    miss one of them. Both carry ``magnitude`` and ``units``.
    """
    if hasattr(value, "magnitude") and hasattr(value, "units"):
        magnitude = value.magnitude
        try:
            magnitude = float(magnitude)
        except (TypeError, ValueError):
            magnitude = str(magnitude)
        return {"magnitude": magnitude, "units": str(value.units)}
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value)


class Model(PintNativeModelMixin, BaseModel):
    """
    Central orchestrator for Underworld3 simulations.

    Enhanced with Pydantic for validation, serialization, and configuration management
    while preserving the original design philosophy of simple orchestration.

    The Model object manages:
    - Mesh and coordinate system lifecycle
    - Swarm registration and migration
    - Variable dependencies and updates
    - Parameter validation and propagation
    - Material definitions and assignments
    - Solver coordination

    Benefits:
    - Eliminates circular references between components
    - Enables mesh swapping and dynamic reconfiguration
    - Provides single point for parameter management
    - Supports model composition and reuse
    - Enhanced serialization with YAML/JSON support
    - Optional validation with Pydantic

    Example:
        >>> model = uw.Model()
        >>> model.set_mesh(mesh)
        >>> swarm = model.create_swarm()
        >>> temperature = model.add_variable("temperature", mesh, uw.VarType.SCALAR)
    """

    # Pydantic fields with validation
    name: str = Field(default_factory=lambda: f"Model_{id(object())}")
    state: ModelState = ModelState.CONFIGURED
    materials: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    version: int = Field(default=0, description="Model version for change tracking")

    # Unit system configuration
    unit_rounding_mode: str = Field(
        default="powers_of_10",
        description="Mode for rounding unit magnitudes: 'powers_of_10' (1,10,100,...) or 'engineering' (1,1000,1e6,...)",
    )

    # NEW: Optional PETSc state for complete reproducibility
    petsc_state: Optional[Dict[str, str]] = None

    model_config = ConfigDict(
        # Allow complex objects like PETSc objects, weak references
        arbitrary_types_allowed=True,
        # Validate on assignment for immediate error catching
        validate_assignment=True,
        # Allow extra attributes for extensibility
        extra="allow",
    )

    # Declare private attributes for Pydantic v2
    # Weak, like the swarms below: a strong registry kept every mesh ever
    # built, with its DM hierarchy, its variables' vectors and its solvers'
    # matrices. A driver that rebuilds a faulted mesh at each fault move grew
    # by ~0.4 GB per rank per rebuild until it was killed (an HPC cluster, 2026-10).
    _meshes: Any = PrivateAttr(default_factory=weakref.WeakValueDictionary)
    _primary_mesh_id: Optional[int] = PrivateAttr(default=None)
    # The primary mesh itself, held weakly: an id alone outlives its mesh and
    # can be reused by an unrelated later mesh (differently on each rank).
    _primary_mesh_ref: Any = PrivateAttr(default=None)
    # WeakValueDictionary so dropping the user's last reference to a swarm
    # actually lets it be garbage-collected. Without this, transient swarms
    # used inside functions (global expression evaluation, checkpoint reads,
    # mesh-adapt transfers) accumulate forever via the registry's strong
    # reference and ``Swarm.__del__`` never fires. Length and membership
    # checks are dictionary-like; iteration is *not* stable in the way a
    # plain dict's is, because entries can disappear asynchronously as
    # their swarm value is collected. Call sites that need a stable
    # traversal (summaries, snapshots) should iterate a copy such as
    # ``list(self._swarms.items())``.
    _swarms: Any = PrivateAttr(default_factory=weakref.WeakValueDictionary)
    # Weak: the model indexes variables and solvers, it does not own them (a
    # mesh owns its variables; a variable or solver holds its mesh), so a
    # strong entry here pinned the mesh.
    _variables: Any = PrivateAttr(default_factory=weakref.WeakValueDictionary)
    _solvers: Any = PrivateAttr(default_factory=weakref.WeakValueDictionary)

    # State-bearing objects (DDt instances, parameter-history holders,
    # any helper that exposes a .state dataclass per the Snapshottable
    # protocol — see src/underworld3/checkpoint/snapshot.py). WeakSet so
    # the registry does not pin objects past their natural lifetime.
    # Snapshot capture and restore iterate this registry; consumers
    # other than checkpoint may also walk it.
    _state_bearers: Any = PrivateAttr(default_factory=weakref.WeakSet)

    # Model-dwelling tracker: the snapshot-managed record of where a
    # run is (time, step, dt) plus any user-registered quantities.
    # Auto-registered as a state-bearer in __init__ so snapshot /
    # restore manage it automatically. See
    # src/underworld3/checkpoint/tracker.py.
    _tracker: Any = PrivateAttr(default=None)

    # The step transcript: an ordered record of what each timestep actually did.
    # ``_open_step`` is the ModelStep currently in progress (None outside a
    # ``with model.step(dt):`` block); ``_transcript`` is the bounded history of
    # completed steps. See :meth:`step`.
    _open_step: Any = PrivateAttr(default=None)
    _transcript: Any = PrivateAttr(default_factory=list)
    _transcript_limit: Any = PrivateAttr(default=512)

    # Optional on-disk log of the transcript: one JSON object per line, appended
    # and flushed as each step closes. See :attr:`transcript_file`.
    # ``_AUTO`` until the user says otherwise: a transcript lands in
    # ``transcripts/<stamp>-<script>/`` on the first step, and nothing is
    # created for a script that never takes one. Assigning a path overrides it;
    # assigning None turns it off.
    _transcript_path: Any = PrivateAttr(default=_AUTO)
    _transcript_dir: Any = PrivateAttr(default=None)
    _transcript_fh: Any = PrivateAttr(default=None)
    _transcript_format: Any = PrivateAttr(default=None)
    _transcript_last_refusals: Any = PrivateAttr(default=None)
    _transcript_columns: Any = PrivateAttr(default=None)
    _announced_transcript: Any = PrivateAttr(default=None)
    # The automatic run directory carries BOTH renderings: the text one is for
    # watching, the JSON one is the record a score or an analysis reads. Having
    # to have chosen the right format in advance is the same mistake as making
    # the transcript opt-in — it asks for foresight in the case that arises
    # without it.
    _transcript_jsonl_fh: Any = PrivateAttr(default=None)
    # What each part SOLVES, keyed by part id: the residual as implemented,
    # recorded once per run and again if the form changes. See _describe_part.
    _parts: Dict[str, Any] = PrivateAttr(default_factory=dict)
    # part -> the live object behind it (solver, history manager), so a
    # pass over the transcript can call the operator a record names.
    # Weak: a record names its part's object while it lives; a strong entry
    # kept every solver that ever solved in a step, and its mesh.
    _part_objects: Any = PrivateAttr(default_factory=weakref.WeakValueDictionary)
    # Set while rewind() is doing its own restore, so load_state does not log a
    # second, less informative note for the same backtrack.
    _restoring: Any = PrivateAttr(default=False)

    # Recording policy: how often a step keeps a restorable snapshot of the
    # state it started from, and how many of those to retain. See :meth:`step`.
    _record_every: Any = PrivateAttr(default=None)
    _record_limit: Any = PrivateAttr(default=8)
    _record_warned: Any = PrivateAttr(default=False)

    def __init__(self, name: Optional[str] = None, **kwargs):
        """
        Initialize a new Model instance.

        Parameters
        ----------
        name : str, optional
            Human-readable name for this model instance
        **kwargs : dict
            Additional arguments for Pydantic BaseModel
        """
        # Handle name generation before calling super().__init__
        if name is not None:
            kwargs["name"] = name

        super().__init__(**kwargs)

        # Model-dwelling tracker, auto-registered so snapshot/restore
        # manage time/step/dt and any user-added quantities for free.
        from underworld3.checkpoint.tracker import ModelTracker

        self._tracker = ModelTracker()
        self._register_state_bearer(self._tracker)

        # Set initial state if not provided
        if self.state == ModelState.CONFIGURED:
            # Transition through initializing to configured
            self.state = ModelState.INITIALIZING
            self.state = ModelState.CONFIGURED

        # Auto-register as default model if no default exists
        # This ensures the first user-created model becomes default automatically
        global _default_model
        if _default_model is None:
            _default_model = self

    @property
    def mesh(self):
        """The primary mesh for this model (``None`` once it has been freed)."""
        ref = self._primary_mesh_ref
        return ref() if ref is not None else None

    def _register_mesh(self, mesh):
        """
        Internal method to register a mesh with this model.
        Called automatically from Mesh.__init__

        Parameters:
        -----------
        mesh : uw.discretisation.Mesh
            Mesh instance to register
        """
        mesh_id = id(mesh)
        self._meshes[mesh_id] = mesh

        # Set as primary mesh if there is none, or it has been freed
        if self.mesh is None:
            self._primary_mesh_id = mesh_id
            self._primary_mesh_ref = weakref.ref(mesh)

        self.version += 1

    def list_meshes(self) -> Dict[int, Any]:
        """List all meshes registered with this model"""
        return dict(self._meshes)

    def get_mesh(self, mesh_id: int):
        """Get a mesh by ID from the model registry"""
        return self._meshes.get(mesh_id)

    def _live_meshes(self):
        """The registered meshes, after a collection pass.

        A dropped mesh with variables is a reference cycle (the mesh owns its
        variables, each variable holds its mesh), so it stays in the weak
        registry until the cyclic collector runs, and that runs at a different
        moment on each rank. A traversal that makes a collective call per mesh
        (a snapshot's checkpoint writes) takes its list from here, so every
        rank visits the same meshes.
        """
        gc.collect()
        return list(self._meshes.values())

    def set_primary_mesh(self, mesh):
        """
        Set a mesh as the primary mesh for this model.

        Parameters:
        -----------
        mesh : uw.discretisation.Mesh
            Mesh to set as primary (must already be registered)
        """
        mesh_id = id(mesh)
        if mesh_id not in self._meshes:
            self._register_mesh(mesh)
        # always this mesh: registering alone keeps an existing live primary
        self._primary_mesh_id = mesh_id
        self._primary_mesh_ref = weakref.ref(mesh)
        self.version += 1

    def _register_swarm(self, swarm):
        """
        Internal method to register a swarm with this model.
        Called automatically from Swarm.__init__

        Parameters:
        -----------
        swarm : uw.swarm.Swarm
            Swarm instance to register
        """
        swarm_id = id(swarm)
        self._swarms[swarm_id] = swarm

    def _unregister_swarm(self, swarm):
        """
        Internal method to drop a swarm and all its variables from the registry.

        Without this, transient swarms (used for global expression evaluation,
        checkpoint reads, mesh adaptation transfers) accumulate in the registry
        forever, leaking the underlying PETSc DMs and field storage. Called
        from :meth:`Swarm.__del__`.
        """
        swarm_id = id(swarm)
        self._swarms.pop(swarm_id, None)
        # Drop any variables that belong to this swarm. Building the list of
        # names first avoids mutating the dict during iteration.
        try:
            from .swarm import SwarmVariable
        except ImportError:
            return
        names_to_drop = [
            name for name, var in list(self._variables.items())
            if isinstance(var, SwarmVariable) and getattr(var, "_swarm_ref", None) is not None
            and var._swarm_ref() is swarm
        ]
        for name in names_to_drop:
            self._variables.pop(name, None)

    def _register_variable(self, name, variable):
        """
        Internal method to register a variable with this model.
        Called automatically from MeshVariable/SwarmVariable.__init__

        Handles namespace collision by creating fully qualified names for variables
        on different meshes/swarms but with the same symbolic name.

        Parameters:
        -----------
        name : str
            Variable name (may not be unique across meshes/swarms)
        variable : MeshVariable or SwarmVariable
            Variable instance to register
        """
        # For SwarmVariables, make sure the parent swarm has been registered.
        # Registration is via WeakValueDictionary, so it does not pin the
        # swarm — when the user drops their last reference the swarm dies
        # and ``Swarm.__del__`` cleans up the variable side of the registry.
        from .swarm import SwarmVariable

        if isinstance(variable, SwarmVariable):
            swarm = variable.swarm  # This will raise if swarm already garbage collected
            swarm_id = id(swarm)
            if swarm_id not in self._swarms:
                self._register_swarm(swarm)

        # Check for namespace collision
        if name in self._variables:
            existing_var = self._variables[name]
            # If same variable object, nothing to do
            if existing_var is variable:
                return

            # If different variable with same name, create qualified names
            # Use attribute detection instead of isinstance for wrapper compatibility

            # Determine variable types by available attributes
            existing_is_mesh = hasattr(existing_var, "mesh") and not hasattr(existing_var, "swarm")
            existing_is_swarm = hasattr(existing_var, "swarm")
            variable_is_mesh = hasattr(variable, "mesh") and not hasattr(variable, "swarm")
            variable_is_swarm = hasattr(variable, "swarm")

            if existing_is_mesh and variable_is_mesh:
                # Both mesh variables - qualify by mesh ID
                existing_qualified = f"{name}_mesh{id(existing_var.mesh)}"
                new_qualified = f"{name}_mesh{id(variable.mesh)}"

                # Move existing variable to qualified name
                self._variables[existing_qualified] = existing_var
                self._variables[new_qualified] = variable

                # Keep original name pointing to most recent (backward compatibility)
                self._variables[name] = variable

            elif existing_is_swarm and variable_is_swarm:
                # Both swarm variables - qualify by swarm ID
                existing_qualified = f"{name}_swarm{id(existing_var.swarm)}"
                new_qualified = f"{name}_swarm{id(variable.swarm)}"

                # Move existing variable to qualified name
                self._variables[existing_qualified] = existing_var
                self._variables[new_qualified] = variable

                # Keep original name pointing to most recent (backward compatibility)
                self._variables[name] = variable

                # Ensure both swarms are strongly referenced
                if existing_is_swarm:
                    existing_swarm = existing_var.swarm
                    if id(existing_swarm) not in self._swarms:
                        self._register_swarm(existing_swarm)

            else:
                # Mixed types (mesh vs swarm) - qualify by type and container ID
                if existing_is_mesh:
                    existing_qualified = f"{name}_mesh{id(existing_var.mesh)}"
                else:
                    existing_qualified = f"{name}_swarm{id(existing_var.swarm)}"
                    # Ensure existing swarm is strongly referenced
                    existing_swarm = existing_var.swarm
                    if id(existing_swarm) not in self._swarms:
                        self._register_swarm(existing_swarm)

                if variable_is_mesh:
                    new_qualified = f"{name}_mesh{id(variable.mesh)}"
                else:
                    new_qualified = f"{name}_swarm{id(variable.swarm)}"
                    # Swarm already handled above for SwarmVariable

                # Move existing variable to qualified name
                self._variables[existing_qualified] = existing_var
                self._variables[new_qualified] = variable

                # Keep original name pointing to most recent (backward compatibility)
                self._variables[name] = variable
        else:
            # No collision, simple registration
            self._variables[name] = variable

    def _register_solver(self, name, solver):
        """
        Internal method to register a solver with this model.
        Called automatically from solver.__init__

        Parameters:
        -----------
        name : str
            Solver name/identifier
        solver : Solver instance
            Solver to register
        """
        self._solvers[name] = solver

    def set_mesh(self, mesh):
        """
        Set or replace the primary mesh for this model.

        This method handles:
        - Registering mesh if not already registered
        - Setting as primary mesh
        - Incrementing version for change tracking

        Parameters:
        -----------
        mesh : uw.discretisation.Mesh
            The new mesh to use as primary for this model
        """
        old_primary_id = self._primary_mesh_id
        self.set_primary_mesh(mesh)

        if old_primary_id != self._primary_mesh_id:
            print(f"Model '{self.name}': Replaced mesh (version {self.version})")

        # TODO: Implement mesh change notifications
        # - Notify swarms of mesh change
        # - Update variable dependencies
        # - Invalidate solver caches

    def _update_mesh_for_swarm(self, swarm, new_mesh):
        """
        Internal method to coordinate mesh handover for a specific swarm.

        This method handles the model-level coordination when a swarm
        is assigned to a new mesh via swarm.mesh = new_mesh.

        Parameters
        ----------
        swarm : uw.swarm.Swarm
            Swarm being reassigned to new mesh
        new_mesh : uw.discretisation.Mesh
            New mesh to assign

        Notes
        -----
        This is called from swarm.mesh setter and handles:
        - Unregistering swarm from old mesh
        - Updating model's mesh reference
        - Registering swarm with new mesh
        """
        # The mesh the swarm is LEAVING, which need not be the model's primary
        # mesh: unregistering from the primary left the swarm on its old mesh,
        # synchronised (a per-swarm allreduce) on every update_lvec there (#867).
        old_mesh = getattr(swarm, "_mesh", None)

        # Unregister swarm from old mesh
        if old_mesh is not None:
            try:
                old_mesh.unregister_swarm(swarm)
            except (AttributeError, ValueError):
                # Mesh may not support swarm registration or swarm not registered
                pass

        # Update model's mesh reference
        self._register_mesh(new_mesh)

        # Register swarm with new mesh
        new_mesh.register_swarm(swarm)

        print(f"Model '{self.name}': Swarm reassigned to new mesh")

    def get_variable(self, name: str, mesh=None, swarm=None):
        """
        Get a variable by name from the model registry.

        Parameters:
        -----------
        name : str
            Variable name to look up
        mesh : Mesh, optional
            If provided, look for variable specifically on this mesh
        swarm : Swarm, optional
            If provided, look for variable specifically on this swarm

        Returns:
        --------
        Variable or None
        """
        # Try exact name first
        if name in self._variables:
            variable = self._variables[name]

            # If mesh/swarm specified, verify it matches
            if mesh is not None:
                from .discretisation import MeshVariable

                if isinstance(variable, MeshVariable) and variable.mesh is mesh:
                    return variable
                # Look for qualified name
                qualified_name = f"{name}_mesh{id(mesh)}"
                return self._variables.get(qualified_name)

            if swarm is not None:
                from .swarm import SwarmVariable

                if isinstance(variable, SwarmVariable) and variable.swarm is swarm:
                    return variable
                # Look for qualified name
                qualified_name = f"{name}_swarm{id(swarm)}"
                return self._variables.get(qualified_name)

            # No specific container requested, return whatever we found
            return variable

        # Try qualified names if exact name not found
        if mesh is not None:
            qualified_name = f"{name}_mesh{id(mesh)}"
            return self._variables.get(qualified_name)

        if swarm is not None:
            qualified_name = f"{name}_swarm{id(swarm)}"
            return self._variables.get(qualified_name)

        return None

    def get_qualified_name(self, variable):
        """
        Get the fully qualified name for a variable.

        Returns the name that uniquely identifies this variable in the model registry,
        which may include mesh/swarm ID qualifiers to resolve namespace conflicts.

        Parameters:
        -----------
        variable : MeshVariable or SwarmVariable
            Variable to get qualified name for

        Returns:
        --------
        str or None : Qualified name if found, None otherwise
        """
        # Search through all registered names
        for name, registered_var in list(self._variables.items()):
            if registered_var is variable:
                return name
        return None

    def transfer_variable_data(self, source_var, target_var):
        """
        Transfer data from source variable to target variable using global_evaluate.

        This enables persistent variable identity across mesh changes by transferring
        data from variables on old meshes to variables on new meshes.

        Parameters:
        -----------
        source_var : MeshVariable or SwarmVariable
            Source variable to transfer data from
        target_var : MeshVariable or SwarmVariable
            Target variable to transfer data to

        Returns:
        --------
        bool : True if transfer successful, False otherwise
        """
        try:
            # Import global_evaluate for mesh-to-mesh transfer
            import underworld3 as uw
            import numpy as np

            # Get target coordinates based on variable type
            from .discretisation import MeshVariable
            from .swarm import SwarmVariable

            # Use attribute detection for wrapper compatibility
            if hasattr(target_var, "coords") and hasattr(target_var, "mesh"):
                # Mesh variable (direct or wrapped)
                target_coords = target_var.coords
            elif hasattr(target_var, "swarm"):
                # Swarm variable: model-unit coordinates, matching the
                # non-dimensional space evaluate() works in. (swarm.coords
                # returns a pint Quantity under active units, which
                # evaluate cannot consume — the blanket except below then
                # silently skipped the transfer.)
                target_coords = np.asarray(target_var.swarm._particle_coordinates.data)
            else:
                raise ValueError(f"Unsupported target variable type: {type(target_var)}")

            # Perform the transfer using global_evaluate
            # This handles arbitrary mesh decompositions and refinement
            with uw.synchronised_array_update("persistent variable transfer"):
                target_var.array[...] = uw.function.evaluate(source_var.sym, target_coords)

            return True

        except Exception as e:
            print(
                f"Warning: Failed to transfer data from {source_var.name} to {target_var.name}: {e}"
            )
            return False

    def list_variables(self) -> Dict[str, Any]:
        """List all variables registered with this model"""
        return dict(self._variables)

    def list_swarms(self) -> Dict[str, Any]:
        """List all swarms registered with this model"""
        return dict(self._swarms)

    def add_solver(self, name: str, solver):
        """Register a solver with this model"""
        self._solvers[name] = solver
        return solver

    def get_solver(self, name: str):
        """Get a solver by name from the model registry"""
        return self._solvers.get(name)

    @property
    def tracker(self):
        """Snapshot-managed record of where this run is.

        Holds ``time`` / ``step`` / ``dt`` (pre-seeded conventions)
        plus any quantity you assign — ``model.tracker.foo = ...``.
        Everything on the tracker is captured by :meth:`snapshot` and
        reverted by :meth:`restore`; loose Python variables are not.
        Solvers do not depend on it; using it is optional.
        """
        return self._tracker

    # ------------------------------------------------------------------
    # The step transcript
    # ------------------------------------------------------------------

    @property
    def transcript(self) -> List[Any]:
        """Completed :class:`ModelStep` records, oldest first.

        An ordered account of what each timestep did — which solvers ran, in
        what order, over which time interval. Answers "is this model doing the
        thing I said it does" without instrumenting the script, and is the
        record a replay needs.

        Bounded by ``model.transcript_limit`` (default 512 steps); set it to
        ``None`` to keep everything.
        """
        return list(self._transcript)

    @property
    def transcript_limit(self):
        """How many completed steps to retain (None keeps all)."""
        return self._transcript_limit

    @transcript_limit.setter
    def transcript_limit(self, value):
        self._transcript_limit = value
        self._trim_transcript()

    @property
    def open_step(self):
        """The step in progress, or None outside a ``model.step`` block."""
        return self._open_step

    def clear_transcript(self):
        """Start a new run's transcript, discarding the entries and snapshots in it.

        A driver that runs the same model many times — an inversion, a
        parameter sweep, a restart from a saved state — needs each run to have
        its own account. Without this the transcript is a concatenation of every
        run the process has done, and ``rewind()`` will happily walk back into
        the previous one.

        Does not touch the clock: reset ``model.tracker.time`` / ``step``
        yourself if the new run starts from zero.
        """
        if self._open_step is not None:
            raise RuntimeError(
                "cannot clear the transcript from inside a model.step block "
                f"(step {self._open_step.index} is open)."
            )
        self._transcript.clear()
        self._record_warned = False
        # A new run gets a new section in the log rather than a new file, so
        # one file holds the whole process — thirteen forward runs of an
        # inversion, say — delimited by their headers.
        self._write_transcript_line(self._run_header())

    @property
    def transcript_file(self):
        """Where the transcript is written, or None when it is off.

        **On by default.** A run that takes a step lands in a stamped
        directory under ``transcripts/`` beside the working directory::

            transcripts/2026-09-11T14-32-05-my_model/
                my_model.py          the script that launched it, verbatim
                launch.json          argv, interpreter, cwd, version, commit
                transcript.log       one aligned line per step, flushed

        The stamp is why: the run you want is the one from this morning, and a
        fixed filename would have overwritten it. Nothing is created for a
        script that never opens a step, and nothing is created before the first
        one — so an import, or a script that only builds a mesh, leaves no
        trace.

        Assign a path to put it somewhere else, or ``None`` to turn it off::

            model.transcript_file = "output/run.jsonl"     # somewhere else
            model.transcript_file = None                   # off

        ``UW_TRANSCRIPT=off`` turns it off for a whole session; any other value
        is taken as the directory the stamped run directories go in. It is off
        under pytest, because 1800 tests should not each leave a directory.

        Every step that closes — completed OR abandoned — is appended and
        flushed, so a run that crashes keeps its transcript up to the crash,
        which is when it is worth most.

        The file records what the run DID; ``model.transcript`` is what it can
        still UNDO. They differ in two ways, both deliberate: an abandoned step
        appears in the file and not in memory, and a step trimmed by
        ``transcript_limit`` leaves memory but stays in the file.

        Read one back with :func:`underworld3.read_transcript`. Rank 0 writes;
        other ranks record in memory as usual.
        """
        if self._transcript_path is _AUTO:
            return None if _transcript_disabled() else self._auto_transcript_path()
        return self._transcript_path

    @transcript_file.setter
    def transcript_file(self, path):
        self._close_transcript()
        self._transcript_path = None if path is None else str(path)
        self._transcript_dir = None
        self._transcript_columns = None

    def announce_transcript(self):
        """Print where this run's transcript went. A no-op if there isn't one.

        Called automatically when the interpreter exits, because the end of the
        run is when the path is wanted and the start of it is where the message
        has already scrolled away.
        """
        directory = self._announced_transcript
        if not directory:
            return
        import underworld3 as uw

        self._close_transcript(completed=True)
        uw.pprint(f"underworld3: transcript -> {directory}", clean_display=False)

    def _close_transcript(self, completed=False):
        """Close the transcript, optionally marking the run as finished.

        A transcript that just STOPS is ambiguous three ways: still running,
        killed, or done. A terminator on clean exit separates them, which is
        what lets a score of a partial record say which it is looking at.
        """
        if completed and self._transcript_fh is not None:
            from datetime import datetime, timezone

            self._write_transcript_line({
                "kind": "run_end",
                "message": f"run ended after {len(self._transcript)} recorded step(s)",
                "ended": datetime.now().astimezone().isoformat(timespec="seconds"),
                "steps": len(self._transcript),
            })
        for attr in ("_transcript_fh", "_transcript_jsonl_fh"):
            handle = getattr(self, attr)
            if handle is not None:
                try:
                    handle.close()
                except Exception:
                    pass
                setattr(self, attr, None)

    def _auto_transcript_path(self):
        """The stamped path this run would use. Computed once; creates nothing."""
        if self._transcript_dir is None:
            from datetime import datetime

            root = os.environ.get("UW_TRANSCRIPT", "").strip()
            if root.lower() in ("", "on", "1", "yes", "true"):
                root = TRANSCRIPTS_DIR
            stamp = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
            # Absolute, because this path gets printed and the first thing
            # anyone does with it is paste it somewhere. A relative path is
            # only meaningful next to the working directory it was resolved
            # in, which is exactly the context a reader no longer has.
            self._transcript_dir = os.path.abspath(
                os.path.join(root, f"{stamp}-{_launch_stem()}"))
        return os.path.join(self._transcript_dir, "transcript.log")

    def _open_transcript(self):
        """Create the destination and write the run header. Idempotent.

        Deferred to the first step on purpose: a transcript is about a run, and
        a run is a sequence of steps. Creating the directory at model
        construction would leave one behind for every import.
        """
        if self._transcript_fh is not None:
            return
        import underworld3 as uw

        if uw.mpi.rank != 0:
            return
        path = self.transcript_file
        if path is None:
            return

        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        try:
            self._transcript_fh = open(path, "w", encoding="utf-8")
        except OSError as exc:
            import warnings

            warnings.warn(
                f"could not open the transcript at {path!r} ({exc}); this run "
                f"will not leave one. model.transcript is unaffected.",
                RuntimeWarning,
            )
            self._transcript_path = None
            return

        # Only an automatic, stamped directory gets the launch record: a path
        # the user named is a file they asked for, not a place to put things.
        automatic = bool(
            directory and self._transcript_dir
            and os.path.abspath(directory) == os.path.abspath(self._transcript_dir)
        )
        if automatic:
            self._write_launch_record(directory)
            self._point_latest_at(directory)
            # The second rendering. A score, or any analysis, reads the record
            # rather than the report — and the run you want to score is the one
            # already going, so it cannot be a format chosen up front.
            other = "transcript.jsonl" if self.transcript_format == "text" \
                else "transcript.log"
            try:
                self._transcript_jsonl_fh = open(
                    os.path.join(directory, other), "w", encoding="utf-8")
            except OSError:
                self._transcript_jsonl_fh = None

        self._write_transcript_line(self._run_header())

        # Say where it went. A file created without being asked has to
        # announce itself, or it is litter the user cannot find — and the
        # path is the thing they will want at the END of the run, so it is
        # worth one line now and one line then.
        if automatic:
            import atexit

            import underworld3 as uw

            uw.pprint(f"underworld3: transcript -> {directory}", clean_display=False)
            if self._announced_transcript is None:
                atexit.register(self.announce_transcript)
            self._announced_transcript = directory

    def _point_latest_at(self, directory):
        """Leave a ``latest`` pointer beside the stamped directories.

        The stamp answers "where is this morning's run"; ``latest`` answers
        "where is the one I just ran", which is the question asked far more
        often and the one a timestamp is worst at.
        """
        try:
            parent = os.path.dirname(directory)
            link = os.path.join(parent, "latest")
            if os.path.islink(link) or os.path.exists(link):
                os.remove(link)
            os.symlink(os.path.basename(directory), link)
        except Exception:
            # Symlinks are not available everywhere. The stamped directory is
            # the record; this is a convenience on top of it.
            pass

    def _write_launch_record(self, directory):
        """Copy the entry script and write what invoked it.

        A programmatic launcher cannot be made reproducible by fiat. What CAN
        be done is to write down exactly what was run, so the question six
        months later is "what do I change" rather than "what was this".
        """
        import json as _json
        import shutil

        try:
            manifest = _launch_manifest()
            entry = sys.argv[0] if sys.argv else ""
            if entry and entry != "-c" and os.path.isfile(entry):
                target = os.path.join(directory, os.path.basename(entry))
                shutil.copyfile(entry, target)
                manifest["script"] = os.path.basename(entry)
                manifest["script_source"] = os.path.abspath(entry)
            else:
                manifest["script"] = None
                manifest["script_note"] = (
                    "no entry script to copy (interactive, -c, or a notebook); "
                    "argv and the commit id below are what identifies this run"
                )
            manifest["imported_modules_note"] = (
                "only the entry script is copied; anything it imports is not — "
                "git_commit covers the rest when the work is committed"
            )
            with open(os.path.join(directory, "launch.json"), "w",
                      encoding="utf-8") as handle:
                _json.dump(manifest, handle, indent=2, default=str)
        except Exception:
            # The launch record is a convenience. Never take a run down for it.
            pass

    @property
    def transcript_format(self):
        """``"text"`` (default) or ``"jsonl"``.

        Text is for reading — aligned columns, one line per step, designed to
        be watched with ``tail -f`` while a run is going. It is a report: the
        time column is converted to a single unit named in the header.

        ``"jsonl"`` is for parsing — one JSON object per line, every value in
        the units the run actually held it in. Chosen automatically when the
        path ends ``.jsonl``, ``.ndjson`` or ``.json``; set this explicitly to
        override.
        """
        if self._transcript_format is not None:
            return self._transcript_format
        path = self.transcript_file
        if path and str(path).lower().endswith((".jsonl", ".ndjson", ".json")):
            return "jsonl"
        return "text"

    @transcript_format.setter
    def transcript_format(self, value):
        if value not in (None, "text", "jsonl"):
            raise ValueError(
                f"transcript_format must be 'text', 'jsonl' or None, not {value!r}")
        self._transcript_format = value

    def _run_header(self):
        """The record that opens a run in the log, so the file is self-describing."""
        from datetime import datetime, timezone

        # The record keeps the fundamental scales, and beside them the
        # reference quantities as they were declared, in the units they were
        # quoted in. The readable header reports the declaration when there is
        # one: "domain_depth 10 km", not the fundamental length in metres.
        scales, reference = {}, {}
        try:
            for name, scale in (self.get_fundamental_scales() or {}).items():
                scales[str(name)] = _jsonable_quantity(scale)
        except Exception:
            scales = {}
        try:
            from .scaling import units as ureg

            for name, quantity in (self.get_reference_quantities() or {}).items():
                if not (isinstance(quantity, dict) and "magnitude" in quantity):
                    continue
                magnitude, unit = float(quantity["magnitude"]), str(quantity.get("units"))
                # A quantity declared as an expression of others carries the
                # raw composite of their units; in SI base units it reads.
                if "**" in unit or unit.count("/") > 1:
                    base = ureg.Quantity(magnitude, unit).to_base_units()
                    magnitude, unit = float(base.magnitude), str(base.units)
                reference[str(name)] = {"magnitude": magnitude, "units": unit}
        except Exception:
            reference = {}
        script = None
        try:
            entry = sys.argv[0] if sys.argv else ""
            if entry and not entry.startswith("-"):
                script = os.path.basename(entry)
        except Exception:
            script = None
        return {
            "kind": "run",
            "model": getattr(self, "name", None),
            "script": script,
            "started": datetime.now().astimezone().isoformat(timespec="seconds"),
            "scales": scales,
            "reference": reference,
        }

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _render_transcript_text(self, payload):
        """One record as human-readable text. Returns a string, possibly
        several lines, or None for an entry this format does not show."""
        kind = payload.get("kind")

        if kind == "run":
            scales = payload.get("reference") or payload.get("scales") or {}
            summary = " | ".join(
                f"{name} {value['magnitude']:.4g} {_abbreviate_unit(value['units'])}"
                for name, value in scales.items()
                if isinstance(value, dict)
            )
            from underworld3.utilities.transcript_report import _run_title

            lines = [
                "",
                f"# underworld3 run transcript · {_run_title(payload, fallback='')} "
                f"· started {payload.get('started')}",
            ]
            if summary:
                lines.append(f"# scales: {summary}")
            else:
                lines.append("# scales: none declared (nondimensional run)")
            # Column names are written lazily, with the first step, because the
            # time unit is not known until a step carries one.
            self._transcript_columns = None
            self._transcript_last_refusals = None
            return "\n".join(lines)

        if kind == "step":
            prefix = ""
            unit = (payload["t1"] or {}).get("units") if isinstance(
                payload.get("t1"), dict) else None
            short = _abbreviate_unit(unit)
            if self._transcript_columns is None:
                self._transcript_columns = short
                t_col = f"t/{short}" if short else "t"
                dt_col = f"dt/{short}" if short else "dt"
                prefix = (
                    f"#{'step':>5s}  {t_col:>14s}  {dt_col:>14s}  {'wall/s':>8s}  "
                    f"{'outcome':<9s}  operators, in order\n"
                )

            t1 = _bare(payload["t1"], unit)
            dt = _bare(payload["dt"], unit)

            wall = payload.get("wall")
            wall_text = "-" if wall is None else f"{wall:.2f}"
            events = payload.get("events", [])

            # A step whose solves did not converge is not an "ok" step. The
            # column says so at a glance and the notes below say which solve
            # and why — a run that logged only "ok" for three hundred steps,
            # fifty of them diverged, is a record of a run rather than an
            # account of it.
            failed = [e for e in events
                      if e.get("kind") == "solve" and e.get("converged") is False]
            if not payload.get("completed"):
                outcome = "ABANDONED"
            elif failed:
                outcome = "DIVERGED"
            else:
                outcome = "ok"

            label = payload.get("label")
            label = " ".join(str(label).split()) if label else None   # one row
            tag = f"[{label}] " if label else ""
            # Only what the step APPLIED goes in the sequence. Anything else an
            # older transcript may carry is not an operator and is left out.
            operators = " > ".join(
                _operator_text(e) for e in events
                if e.get("kind") in ("solve", "history_shift", "history_projection",
                                     "adjoint_solve")
            ) or "(nothing)"

            notes = []
            for event in failed:
                fnorm = event.get("fnorm")
                tail = "" if fnorm is None else f", |F| {fnorm:.3g}"
                notes.append(
                    f"  !! {event['name']}: {event.get('reason', 'did not converge')}"
                    f" after {event.get('nl_its', 0)} its"
                    f" ({event.get('ksp_its', 0)} ksp){tail}"
                )
            # Warnings: identical ones once, with a count, and at most a few
            # per step — the record holds them all; the log is for reading.
            seen, order = {}, []
            for event in events:
                if event.get("kind") != "warning":
                    continue
                text = " ".join(str(event.get("message", "")).split())
                if len(text) > 120:
                    text = text[:117] + "..."
                key = (event["name"], text)
                if key not in seen:
                    seen[key] = 0
                    order.append(key)
                seen[key] += 1
            for key in order[:8]:
                name, text = key
                times = f" (x{seen[key]})" if seen[key] > 1 else ""
                notes.append(f"  ~~ {name}: {text}{times}")
            if len(order) > 8:
                notes.append(f"  ~~ ... and {len(order) - 8} more distinct warning(s) "
                             f"in the record")

            # Where the adjoint breaks. Written when the set of refusals
            # CHANGES from the previous step, not on every step — a
            # semi-Lagrangian run refuses identically three hundred times, and
            # a note that repeats is a note nobody reads.
            refusals = tuple(sorted({
                (e.get("name", "?"), e["adjoint"].get("reason", ""))
                for e in events
                if isinstance(e.get("adjoint"), dict)
                and e["adjoint"].get("supported") is False
            }))
            previous = self._transcript_last_refusals or ()
            if refusals != previous:
                self._transcript_last_refusals = refusals
                if refusals:
                    for name, why in refusals:
                        notes.append(f"  -- no adjoint through {name}: {why}")
                else:
                    # Only after a refusal has cleared. A run whose every step
                    # admits an adjoint says nothing about it — one aligned
                    # line per step is the format's promise.
                    notes.append("  -- adjoint: every operator in this step "
                                 "admits one again")

            return "\n".join([
                f"{prefix}"
                f"  {payload['index']:>5d}  {t1:>14.6g}  {dt:>14.6g}  "
                f"{wall_text:>8s}  {outcome:<9s}  {tag}{operators}"
            ] + notes)

        if kind == "part":
            from underworld3.utilities.transcript_report import _short_operator

            forms = ", ".join(sorted(payload.get("forms", {})))
            return (f"  -- solves: {_short_operator(payload.get('label'))}  [{forms}]  "
                    f"(the form is in the record; uw.transcript_key renders it)")

        if kind == "run_end":
            return f"# {payload.get('message', 'run ended')} · {payload.get('ended', '')}"

        # Everything else — rewind, restore — is a note about the run rather
        # than a row of the table, so it breaks the columns deliberately.
        return f"  -- {payload.get('message', kind)}"

    def transcript_record_path(self):
        """The path of this run's JSON Lines record, if one is being written.

        The complete record: abandoned and rewound steps are in it and not in
        ``model.transcript``. The renderers read it in preference to memory.
        """
        for handle in (self._transcript_jsonl_fh, self._transcript_fh):
            name = getattr(handle, "name", None)
            if name and str(name).endswith(".jsonl"):
                return str(name)
        return None

    def _write_transcript_line(self, payload):
        """Append one record and flush, so a killed run keeps its log."""
        if self._transcript_fh is None:
            return
        import json

        try:
            primary_is_json = self.transcript_format == "jsonl"
            if primary_is_json:
                text = json.dumps(payload, default=str)
            else:
                text = self._render_transcript_text(payload)
            if text is not None:
                self._transcript_fh.write(text + "\n")
                self._transcript_fh.flush()

            if self._transcript_jsonl_fh is not None:
                if primary_is_json:
                    other = self._render_transcript_text(payload)
                else:
                    other = json.dumps(payload, default=str)
                if other is not None:
                    self._transcript_jsonl_fh.write(other + "\n")
                    self._transcript_jsonl_fh.flush()
        except Exception:
            # A log is a convenience: never take a run down for it. Drop the
            # handle so the failure is reported once rather than per step.
            try:
                self._transcript_fh.close()
            except Exception:
                pass
            self._transcript_fh = None
            import warnings

            warnings.warn(
                f"could not append to the transcript at {self.transcript_file!r}; "
                f"logging is off for the rest of this run. The in-memory "
                f"model.transcript is unaffected.",
                RuntimeWarning,
            )

    def _write_transcript_note(self, kind, message, **fields):
        """Log something that happened to the run but is not a step.

        A backtrack above all: a log that shows step 7, then step 7 again, with
        nothing in between, is not a log of what happened.
        """
        payload = {"kind": kind, "message": message}
        payload.update(fields)
        self._write_transcript_line(payload)

    def _trim_transcript(self):
        limit = self._transcript_limit
        if limit is not None and len(self._transcript) > limit:
            del self._transcript[: len(self._transcript) - limit]

    @property
    def record_every(self):
        """Keep a restorable snapshot every N steps (None keeps none).

        ``1`` records every step, which is what replay and debugging want.
        Snapshots cost roughly 13 bytes per primary degree of freedom each, so
        a long run on a large mesh should either raise :attr:`record_limit`
        with care or record less often and recompute between.
        """
        return self._record_every

    @record_every.setter
    def record_every(self, value):
        self._record_every = value

    @property
    def record_limit(self):
        """How many snapshots to retain (None retains all).

        Older steps keep their transcript record and lose their snapshot, so the
        account of what happened survives even where the state does not.
        """
        return self._record_limit

    @record_limit.setter
    def record_limit(self, value):
        self._record_limit = value
        self._trim_records()

    @property
    def restore_points(self):
        """Completed steps that can still be restored, oldest first."""
        return [entry for entry in self._transcript if entry.restorable]

    def _trim_records(self):
        limit = self._record_limit
        if limit is None:
            return
        restorable = [e for e in self._transcript if e.restorable]
        for entry in restorable[: max(0, len(restorable) - limit)]:
            entry.snapshot = None

    def rewind(self, steps: int = 1, reason=None, **detail):
        """Go back to the state at the start of a completed step.

        ``reason`` says why, in a word or a sentence — ``"timestep rejected"``,
        ``"free surface displacement over the limit"`` — and ``detail`` carries
        the numbers behind it (``observed=0.18, threshold=0.10,
        action="halve dt"``). The transcript cannot infer either, since the
        acceptance test lives in the caller's loop; recorded here, a reader
        of the run sees the decision and not only the backtrack.

        ``steps=1`` returns to the beginning of the most recent completed step,
        undoing it. Fields, histories and the clock all come back together,
        because the clock lives on the tracker and the tracker is captured with
        everything else.

        The transcript is truncated to match, so it continues to describe the run
        that actually happened.
        """
        restorable = [e for e in self._transcript if e.restorable]
        if not restorable:
            raise RuntimeError(
                "nothing to rewind to: no completed step kept a snapshot. "
                "Set model.record_every = 1 before the loop to record every step."
            )
        if steps < 1 or steps > len(restorable):
            raise ValueError(
                f"cannot rewind {steps} step(s); {len(restorable)} restorable "
                f"step(s) are retained (see model.record_limit)."
            )
        target = restorable[-steps]
        self._restoring = True
        try:
            self.load_state(target.snapshot)
        finally:
            self._restoring = False
        cut = self._transcript.index(target)
        dropped = len(self._transcript) - cut
        del self._transcript[cut:]

        # A log that shows step 7, then step 7 again with nothing in between is
        # not a log of what happened. Say where the run went back to.
        self._write_transcript_note(
            "rewind",
            f"rewind to the start of step {target.index} "
            f"(t = {_pretty_time(self.tracker.time)}); {dropped} step(s) undone",
            to_step=int(target.index),
            steps_undone=int(dropped),
            t=_jsonable_quantity(self.tracker.time),
            **({"reason": str(reason)} if reason is not None else {}),
            **({"detail": {str(k): _jsonable_quantity(v) if hasattr(v, "magnitude") else v
                           for k, v in detail.items()}} if detail else {}),
        )
        return target

    def _describe_part(self, owner, part: str, label: str, constants=None) -> None:
        """Record what a part SOLVES, not just that it ran.

        Underworld3's residuals are SymPy, so the weak form a solver assembles
        can be written down exactly as implemented — and at the right level,
        because the constitutive pieces stay as named expressions rather than
        expanding into the algebra that reaches the compiler. A transcript that
        says ``solve:Stokes(v)`` says which solver ran; this says which
        equation it ran.

        Written once per part per run. A residual is a LIVE template and can
        change mid-run, so the form is re-read whenever the solver is about to
        rebuild — the signal that something it depends on was reassigned — and
        a new record is written if it differs.
        """
        if self._open_step is None:
            return
        self._part_objects[part] = owner
        known = self._parts.get(part)
        rebuilding = not getattr(owner, "is_setup", True)
        # a parameter's value is part of the equation as solved: a change
        # re-reads the form even though nothing was rebuilt
        changed = (known is not None and constants is not None
                   and known.get("constants") != constants)
        if known is not None and not rebuilding and not changed:
            return

        described = None
        try:
            described = owner.describe()
        except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
            import warnings

            warnings.warn(
                f"could not record what {label} solves: "
                f"{type(exc).__name__}: {exc}",
                RuntimeWarning,
            )
            return
        if not described or not described.get("forms"):
            return

        fingerprint = "".join(
            described["forms"][f].get("text", "")
            for f in sorted(described["forms"])
        )
        if constants:
            fingerprint += json.dumps(constants, sort_keys=True)
        if known is not None and known.get("fingerprint") == fingerprint:
            return

        record = {
            "kind": "part",
            "part": part,
            "label": label,
            "at_step": self._open_step.index,
            "fingerprint": fingerprint,
        }
        if constants is not None:
            record["constants"] = constants
        # the description's own kind and its contained objects stay out of
        # the record: a part record IS a kind, and the children are recorded
        # as parts of their own when they act
        record.update({k: v for k, v in described.items() if k not in ("kind", "children")})
        self._parts[part] = record
        self._write_transcript_line(record)

    def part_object(self, part: str):
        """The live object behind a recorded part, or None if it is not in
        this process — a transcript read back from disk names parts that no
        longer exist."""
        return self._part_objects.get(part)

    def _record_step_event(self, kind: str, name: str, **detail) -> None:
        """Note that something happened inside the step in progress.

        Called by the machinery (solvers, history managers), not by users.
        A no-op outside a ``model.step`` block, so nothing is required of a
        script that does not use one.
        """
        step = self._open_step
        if step is not None:
            step._record(kind, name, **detail)

    def _record_solve_outcome(self, part: str, report) -> None:
        """Attach how a solve went to the event that recorded it running.

        The ``solve`` event goes in before the solve, because the order the
        operators ran in is what the transcript exists to preserve; the outcome
        is only known afterwards. Rather than a second event, it lands on the
        same one, so a solve is one row carrying both its place in the sequence
        and its result.

        The event is found by ``part`` and from the end, so an inner solve (a
        projection inside a Darcy solve, say) claims its own event rather than
        the enclosing solver's. A no-op outside a ``model.step`` block.
        """
        step = self._open_step
        if step is None:
            return
        for event in reversed(step.events):
            if event.get("kind") != "solve" or event.get("part") != part:
                continue
            if "converged" in event:
                continue          # already carries an outcome: an earlier solve
            event["converged"] = bool(getattr(report, "converged", False))
            event["reason"] = str(getattr(report, "reason_str", ""))
            event["nl_its"] = int(getattr(report, "nl_its", 0) or 0)
            event["ksp_its"] = int(getattr(report, "ksp_its", 0) or 0)
            fnorm = getattr(report, "fnorm", None)
            if fnorm is not None:
                event["fnorm"] = float(fnorm)
            reduction = getattr(report, "reduction", None)
            if reduction is not None:
                event["reduction"] = float(reduction)

            # A converged solve is not necessarily a solve that worked. A
            # fieldsplit block that ended at its iteration cap did NOT solve:
            # the Schur operator is applied through the velocity solve, so a
            # capped block hands the pressure Krylov an operator that moves
            # between applications (#625). The outer SNES can still report
            # CONVERGED. Record it, so the figure can mark the difference
            # between "converged" and "converged, and a block gave up".
            capped = {}
            for name, sub in (getattr(report, "sub", None) or {}).items():
                count = int(getattr(sub, "capped", 0) or 0)
                if count:
                    capped[str(name)] = count
            if capped:
                event["capped"] = capped
            if getattr(report, "deadline_expired", False):
                event["deadline_expired"] = True
            if getattr(report, "bounded", False):
                event["bounded"] = True
            # Formulation facts the solve ran under (solve_report.config, #806): the
            # tangent in force and, for Stokes, the pressure gauge and the yield-law
            # regularisation (yield mode, softness, anchor, the declared rate
            # strengthening and its ladder multiplier). These are what a reader
            # needs to debug the MODEL from the transcript alone — which pressure a
            # pressure-dependent yield law saw, whether a mean was projected out,
            # which tangent and which law produced the step, one ladder rung from
            # the next — without a live process to introspect.
            config = getattr(report, "config", None) or {}
            for key in ("tangent", "gauge", "regularisation"):
                facts = config.get(key)
                if facts:
                    event[key] = {k: v for k, v in facts.items() if not str(k).startswith("_")}

            # The structural verdict was written before the solve. A solve
            # that did not converge is linearised about a state it never
            # reached, and that is not the adjoint of anything — so the
            # outcome overrides it, and says why.
            if not event["converged"]:
                event["adjoint"] = {
                    "supported": False,
                    "reason": f"the solve did not converge ({event['reason']}); "
                              f"a linearisation about an unreached state is "
                              f"not an adjoint",
                }
            elif event.get("capped") and event.get("adjoint", {}).get("supported"):
                event["adjoint"] = {
                    "supported": True,
                    "reason": event["adjoint"]["reason"]
                              + "; the forward solve was inexact (a block hit "
                                "its cap) and the adjoint inherits that",
                }
            return

    def _record_warning(self, message, category, filename, lineno) -> None:
        """Note a warning raised inside the step in progress.

        A warning is the other half of how a step went. "The velocity block
        fell back to gamg" changes what the numbers mean, and a transcript that
        kept the residual norms but not that line would be an account of the
        run with the explanation removed.

        Three limits, all of the warnings machinery rather than the record:
        the shim sees what Python SHOWS, so under the default filter a warning
        that recurs at one location is recorded the first time only
        (``warnings.simplefilter("always")`` records every occurrence); a
        warning inside a nested ``catch_warnings(record=True)`` goes to that
        list and not here; and the file is written by rank 0, so a warning
        raised on another rank is in that rank's in-memory step (tagged with
        its rank) and not in the file.
        """
        step = self._open_step
        if step is None:
            return
        try:
            import underworld3 as uw

            rank = int(uw.mpi.rank)
        except Exception:
            rank = 0
        step._record(
            "warning",
            getattr(category, "__name__", str(category)),
            message=str(message),
            where=f"{filename}:{lineno}",
            rank=rank,
        )

    def step(self, dt, label: Optional[str] = None):
        """One timestep, as a transaction.

        ::

            with model.step(dt):
                adv_diff.solve(timestep=dt)
                stokes.solve(zero_init_guess=False)

        The block owns a time INTERVAL. Three things follow:

        **The clock reads as the end of the interval for the whole block.**
        An implicit scheme centres its residual at the new time, so a
        time-dependent coefficient — a driven boundary above all — belongs at
        ``t + dt``. Advancing only on exit would evaluate every implicit
        coefficient one step late.

        **The advance commits on clean exit, and only then.** An exception, or
        a step abandoned because the Courant number came out too large, leaves
        ``model.tracker`` exactly as it was. Backstepping no longer has to
        remember to unwind a counter.

        **Everything the block did is recorded** in :attr:`transcript`, in order,
        with the interval it ran over.

        Nothing is compulsory: a script that never opens a step behaves as
        before, and the machinery's recording calls become no-ops.

        Parameters
        ----------
        dt : float or dimensional quantity
            The interval this step covers.
        label : str, optional
            A name for the step, carried into the transcript.
        """
        from contextlib import contextmanager

        @contextmanager
        def _step_context():
            if self._open_step is not None:
                raise RuntimeError(
                    "a model step is already open "
                    f"(step {self._open_step.index}, label {self._open_step.label!r}). "
                    "Steps do not nest — close the outer one first."
                )

            t0 = self.tracker.time if "time" in self.tracker else 0.0
            index = self.tracker.step if "step" in self.tracker else 0
            record = ModelStep(index=index, t0=t0, dt=dt, label=label)

            # Record the state this step starts FROM, before any operator runs.
            every = self._record_every
            if every and index % every == 0:
                try:
                    record.snapshot = self.save_state()
                except Exception as exc:
                    # A snapshot is a convenience here, not a precondition — a
                    # deforming or adapted mesh cannot be captured yet, and the
                    # run should carry on with a transcript but no restore
                    # point rather than fail. Say so once.
                    if not self._record_warned:
                        self._record_warned = True
                        import warnings

                        warnings.warn(
                            f"step {index}: could not record the starting state "
                            f"({type(exc).__name__}: {exc}). The transcript still "
                            f"holds what ran, but model.rewind() will not "
                            f"reach this step. This is expected on a mesh that "
                            f"deforms or adapts.",
                            RuntimeWarning,
                        )

            self._open_step = record
            # First step of the run: this is where the transcript comes into
            # existence, if it is going to.
            self._open_transcript()

            # Position the clock at the END of the interval for the duration of
            # the block, so implicit coefficients (mesh.t) are evaluated there.
            self.tracker.time = record.t1
            import time as _time

            wall0 = _time.monotonic()
            # Warnings raised inside the block join the record. The shim
            # delegates to whatever was already installed, so pytest's capture
            # and the user's own filters keep working and the warning is still
            # shown; the transcript gets a copy rather than the only copy.
            import warnings as _warnings

            previous_showwarning = _warnings.showwarning

            def _record_and_show(message, category, filename, lineno,
                                 file=None, line=None):
                self._record_warning(message, category, filename, lineno)
                try:
                    previous_showwarning(message, category, filename, lineno,
                                         file, line)
                except TypeError:
                    # an older-style hook taking the four positional arguments
                    previous_showwarning(message, category, filename, lineno)

            def _restore():
                # Only if it is still ours: a hook the block installed is
                # the block's business, not something to undo behind it.
                if _warnings.showwarning is _record_and_show:
                    _warnings.showwarning = previous_showwarning

            _warnings.showwarning = _record_and_show
            try:
                yield record
            except BaseException as exc:
                _restore()
                record.wall = _time.monotonic() - wall0
                # Abandon: put the clock back and do not commit.
                self.tracker.time = t0
                record.completed = False
                record.abandoned_by = {"type": type(exc).__name__, "message": str(exc)[:300]}
                self._open_step = None
                # The abandoned record never joins the transcript, so the state it
                # captured is unreachable — drop it rather than hold a field-
                # sized object until the exception's traceback is collected.
                # The idiom for going back is the caller's own save_state()
                # taken before the block.
                record.snapshot = None
                # The transcript keeps the entry itself. A rejected step is the part
                # of a run's history that is otherwise invisible, and it is
                # usually the part you want when asking why a run went the way
                # it did.
                self._write_transcript_line(record.as_dict())
                raise

            _restore()
            record.wall = _time.monotonic() - wall0

            # Commit.
            self.tracker.time = record.t1
            self.tracker.step = index + 1
            self.tracker.dt = dt
            record.completed = True
            self._open_step = None
            self._transcript.append(record)
            self._write_transcript_line(record.as_dict())
            self._trim_transcript()
            self._trim_records()

        return _step_context()

    def _register_state_bearer(self, obj) -> None:
        """Register a Snapshottable object with this model.

        Called by helper classes (DDt, parameter-history holders, ...)
        in their ``__init__``. ``obj`` should expose a ``.state``
        attribute returning a dataclass with ``_schema_version``.
        Membership is via WeakSet, so registration does not extend
        ``obj``'s lifetime.
        """
        self._state_bearers.add(obj)

    def save_state(self, *, file: Optional[str] = None):
        """Save the model's current state — memory or disk, one entry point.

        Without ``file``, captures an in-memory :class:`Snapshot`
        token suitable for in-run backtracking ("stash for
        timesteps"). The token is plain Python / numpy — fast to
        produce, fast to restore, does not survive the process.

        With ``file=<path>``, writes a persistent on-disk snapshot at
        that path (plus a sibling ``.bulk/`` directory holding the
        bulk PETSc + swarm sidecars). Survives the process; suitable
        for same-model restart and postprocessing workflows.

        Either way the captured state is the full model: all
        registered meshes and mesh-variables, all swarms with
        per-particle data, all solver-internal state-bearers
        (:class:`ModelTracker`, ``DDt`` instances, anything else
        exposing the ``Snapshottable`` contract).

        Parameters
        ----------
        file : str, optional
            Path to write a disk snapshot to. If omitted, an in-memory
            token is returned instead.

        Returns
        -------
        Snapshot
            When called without ``file`` — pass to
            :meth:`load_state` to restore.
        str
            When ``file`` is given — the path the snapshot was
            written to (same as ``file``).
        """
        from underworld3.checkpoint import snapshot as _snapshot
        from underworld3.checkpoint import write_snapshot as _write_snapshot

        if file is None:
            return _snapshot(self)
        return _write_snapshot(self, file)

    def load_state(self, source) -> None:
        """Restore the model from a previously saved state — memory or disk.

        ``source`` is either:

          - a :class:`Snapshot` token returned by an earlier
            ``save_state()`` call (in-memory restore — bit-exact),
          - a path string to a disk-snapshot file (disk restore —
            same-rank, same-model contract; mesh-rebuild on read is
            v1.2 scope).

        A disk snapshot finds each stored mesh by its name. Mesh names
        need not be unique (every mesh made by ``add_fault`` is named
        ``"plexmesh"``), so where several meshes share a name a stored
        mesh goes to the one that holds its variables (the same names,
        components, degree, continuity and sizes). If that leaves none or several,
        the load is refused and nothing is loaded. Meshes given their
        own names (``mesh.name = ...``) are always told apart.

        Raises
        ------
        TypeError
            ``source`` is neither a :class:`Snapshot` nor a string.
        :class:`SnapshotInvalidatedError`
            The captured state no longer matches what is registered
            (mesh adapted, state-bearer missing, ...).
        """
        from underworld3.checkpoint import Snapshot
        from underworld3.checkpoint import restore as _restore
        from underworld3.checkpoint import read_snapshot as _read_snapshot

        if isinstance(source, Snapshot):
            result = _restore(self, source)
        elif isinstance(source, (str, os.PathLike)):
            result = _read_snapshot(self, str(source))
        else:
            raise TypeError(
                f"load_state expects a Snapshot token or a path string, "
                f"got {type(source).__name__}"
            )

        # A restore moves the run backwards. It belongs in the log for the same
        # reason a rewind does: without it the log shows a step, then an
        # earlier step, with nothing to say why. ``rewind`` writes its own,
        # more specific, note and suppresses this one.
        if not self._restoring:
            where = "a file" if isinstance(source, (str, os.PathLike)) else "a snapshot"
            self._write_transcript_note(
                "restore",
                f"restore from {where}; the clock now reads "
                f"{_pretty_time(self.tracker.time)}",
                source=str(source) if isinstance(source, (str, os.PathLike)) else "memory",
                t=_jsonable_quantity(self.tracker.time),
            )
        return result

    def define_parameter(self, name: str, ptype=None, **kwargs):
        """
        Define a new parameter with validation rules.

        NOTE: Parameter system not yet implemented. Use model.materials dict directly.

        Parameters
        ----------
        name : str
            Parameter path (e.g., 'material.viscosity', 'solver.tolerance')
        ptype : ParameterType, optional
            Parameter type for validation (not used yet)
        **kwargs : dict
            Additional arguments
        """
        # TODO: Implement when parameter system is ready
        raise NotImplementedError(
            "Parameter system not yet implemented. Use model.materials dict directly."
        )

    def set_material(self, name: str, properties: Dict[str, Any]):
        """
        Set material properties (simple dictionary).

        Parameters:
        -----------
        name : str
            Material name (e.g., 'mantle', 'crust', 'plume')
        properties : dict
            Dictionary of property_name -> value/expression

        Example:
        --------
        >>> model.set_material('mantle', {'viscosity': 1e21, 'density': 3300})
        """
        self.materials[name] = properties
        print(f"Model '{self.name}': Set material '{name}' with {len(properties)} properties")

    def get_material(self, name: str):
        """Get material properties by name"""
        return self.materials.get(name, {})

    def set_reference_quantities(self, verbose=False, nondimensional_scaling=True, **quantities):
        """
        Set reference quantities for automatic units scaling.

        This method enables the hybrid SymPy+Pint units workflow by allowing users
        to specify their problem in natural units, from which the system derives
        optimal scaling for numerical conditioning.

        By default, this automatically enables non-dimensionalization for solvers,
        ensuring consistent behavior between user-facing units and solver internals.

        Parameters
        ----------
        verbose : bool, optional
            If True, print diagnostic information about dimensional analysis
            and scale derivation. Default: False.
        nondimensional_scaling : bool, optional
            Enable automatic non-dimensionalization for solvers (default: True).
            Solver operations work in non-dimensional [0-1] space while
            user-facing values remain in physical units. ``False`` is refused:
            scaling off with reference quantities is not supported (values were
            read in SI in some places and in model units in others). To work in
            dimensional units with no scaling, set no reference quantities: every
            value is then SI.
        **quantities : dict
            Named reference quantities using Pint units or UWQuantity objects,
            e.g. ``domain_depth=uw.quantity(2900, "km")``.

        Raises
        ------
        RuntimeError
            If called after a mesh has been created (units are locked)
        ValueError
            If ``nondimensional_scaling=False``
        ValueError
            If the quantities contradict each other (#1468). They are taken in
            the order given; a quantity whose dimensions the earlier ones
            already cover (a density after a depth, a viscosity and a
            velocity) must agree with the value they imply, to a relative
            tolerance of ``REFERENCE_QUANTITY_RTOL`` (1e-6). The message names
            it and gives the implied value; set it as an ordinary parameter
            instead. A quantity that sets no scale (dimensionless, or with a
            dimension other than length, time, mass and temperature) is
            refused too. Nothing on the model changes when a call is refused.
            Each call gives the whole set: a second call replaces the first.

        Notes
        -----
        This method creates a Pint-native registry with model-specific constants
        using the _constants pattern for optimal numerical conditioning.

        The default behavior (nondimensional_scaling=True) ensures user-facing
        values in physical units, solver operations in well-conditioned
        non-dimensional [0-1] space, and automatic conversions.
        """
        # Check if units are locked
        self._check_units_locked()

        # Reference quantities need non-dimensional scaling on
        if not nondimensional_scaling:
            import underworld3 as uw
            raise ValueError(uw._SCALING_OFF_WITH_REFERENCES)

        # Convert UWQuantity to Pint Quantity for consistency
        # IMPORTANT: Use the global uw.units registry to ensure all units are compatible
        from .scaling import units as ureg

        processed_quantities = {}
        for name, qty in quantities.items():
            # Check if this is a UWQuantity
            if hasattr(qty, "_sym") and hasattr(qty, "units") and hasattr(qty, "_has_pint_qty"):
                # UWQuantity - extract pure numeric value from sympy representation
                # This ensures the magnitude is a pure float, not wrapped in UWQuantity
                sym_val = qty._sym
                units_obj = qty.units  # This is now a Pint Unit object, not a string

                # Force conversion to pure float
                if hasattr(sym_val, "evalf"):
                    try:
                        numeric_value = float(sym_val.evalf())
                    except (TypeError, ValueError):
                        # Fall back to direct float conversion
                        numeric_value = float(sym_val)
                else:
                    numeric_value = float(sym_val)

                # Create fresh Pint Quantity with clean numeric magnitude
                # Check if units_obj is already a Pint Unit (after units system fix)
                if hasattr(units_obj, '_REGISTRY'):
                    # Already a Pint Unit object - use directly
                    processed_quantities[name] = numeric_value * units_obj
                elif isinstance(units_obj, str):
                    # Legacy string units - parse it
                    processed_quantities[name] = numeric_value * ureg.parse_expression(units_obj)
                else:
                    # Unknown type - try to parse as string
                    processed_quantities[name] = numeric_value * ureg.parse_expression(str(units_obj))
            elif isinstance(qty, str):
                # String input like "1 meter" or "5 cm/year" - parse it
                # This provides user-friendly input similar to uw.quantity(1, "meter")
                processed_quantities[name] = ureg.parse_expression(qty)
            else:
                # Already a Pint Quantity or compatible
                processed_quantities[name] = qty

        # Refuse quantities that contradict each other before anything on the
        # model changes (#1468)
        _refuse_contradictory_reference_quantities(processed_quantities)

        # Store verbose flag for use in helper methods
        self._verbose_units = verbose

        # Store reference quantities (now all Pint Quantities with numeric magnitudes)
        self._reference_quantities = processed_quantities

        if verbose:
            import underworld3 as uw

            uw.pprint(f"Model '{self.name}': Set {len(quantities)} reference quantities", proc=0)
            for name, qty in quantities.items():
                uw.pprint(f"  {name}: {qty}", proc=0)

        # Perform dimensional analysis to derive fundamental scales
        self._fundamental_scales = self._comprehensive_dimensional_analysis()

        # Create Pint registry with model-specific _constants
        self._create_pint_registry()

        # Store metadata for serialization (use processed_quantities with clean numeric magnitudes).
        # Each call gives the whole set, so a second call replaces the first's names.
        self.metadata["reference_quantities"] = {}

        for name, qty in processed_quantities.items():
            self.metadata["reference_quantities"][name] = {
                "value": str(qty),
                "magnitude": float(qty.magnitude) if hasattr(qty, "magnitude") else qty,
                "units": str(qty.units) if hasattr(qty, "units") else "dimensionless",
            }

        # Mark that this model has units scaling enabled
        self.metadata["units_enabled"] = True
        self.metadata["units_backend"] = "pint_native"

        # Set default scaling mode
        if not hasattr(self, "_scaling_mode"):
            self._scaling_mode = "exact"

        # Auto-register as default model when reference quantities are set
        # This ensures the model with units becomes the active default
        global _default_model
        _default_model = self

        # Derive scaling coefficients for all variables based on reference quantities
        try:
            from .utilities.nondimensional import derive_scaling_coefficients

            derive_scaling_coefficients(self)
            if verbose:
                print("Derived scaling coefficients for variables from reference quantities")
        except ImportError:
            pass  # Module not available yet

        # CRITICAL: Update the global COEFFICIENTS dictionary used by non_dimensionalise()
        # This connects the model's fundamental scales to the scaling system
        if hasattr(self, '_fundamental_scales') and self._fundamental_scales:
            from .scaling._scaling import get_coefficients
            coeffs = get_coefficients()

            # Map model scale names to COEFFICIENTS keys
            scale_map = {
                'length': '[length]',
                'time': '[time]',
                'mass': '[mass]',
                'temperature': '[temperature]',
            }

            for model_key, coeff_key in scale_map.items():
                if model_key in self._fundamental_scales:
                    scale_val = self._fundamental_scales[model_key]
                    # Ensure it's a Pint Quantity
                    if hasattr(scale_val, 'magnitude'):
                        coeffs[coeff_key] = scale_val
                    else:
                        # Wrap in Pint quantity with correct units
                        coeffs[coeff_key] = scale_val * ureg.parse_expression(
                            coeff_key.strip('[]')
                        )

            if verbose:
                print("Updated global scaling coefficients from model fundamental scales")

        # Enable/disable non-dimensionalization based on parameter
        import underworld3 as uw

        uw.use_nondimensional_scaling(bool(nondimensional_scaling))
        if verbose:
            if nondimensional_scaling:
                uw.pprint("Units system active with automatic non-dimensionalization", proc=0)
            else:
                uw.pprint("Units active without non-dimensionalization", proc=0)
            uw.pprint("  (Warning: This mode may have numerical conditioning issues)", proc=0)

    def get_reference_quantities(self):
        """Get the reference quantities for this model."""
        return self.metadata.get("reference_quantities", {})

    @property
    def fundamental_scales(self):
        """
        Access the derived fundamental scales for dimensional analysis.

        Returns the canonical fundamental scaling quantities [L], [M], [T], [θ]
        that were automatically derived from the reference quantities via dimensional analysis.
        These scales are used throughout the system for automatic non-dimensionalization.

        The system extracts these fundamental scales from user-provided reference quantities
        (which can have any domain-specific names) through pure dimensional analysis.
        This provides a domain-agnostic API independent of parameter naming.

        Returns
        -------
        dict
            Dictionary mapping canonical dimension names to their scaling quantities:
            - 'length': Length scale [L] (e.g., 1000 m)
            - 'time': Time scale [T] (e.g., 1 Myr)
            - 'mass': Mass scale [M] (e.g., 1e24 kg)
            - 'temperature': Temperature scale [θ] (e.g., 1000 K)
            - Plus any additional dimensions (velocity, viscosity, pressure, etc.)

        Example
        -------
        >>> model = uw.get_default_model()
        >>> model.set_reference_quantities(
        ...     domain_depth=uw.quantity(2900, "km"),
        ...     plate_velocity=uw.quantity(5, "cm/year"),
        ...     mantle_viscosity=uw.quantity(1e21, "Pa*s"),
        ...     temperature_difference=uw.quantity(3000, "K")
        ... )
        >>> # Access derived fundamental scales (NOT the user-provided reference quantities)
        >>> L0 = model.fundamental_scales['length']      # 2900 km
        >>> T0 = model.fundamental_scales['time']        # ~1.8 Myr
        >>> eta0 = model.fundamental_scales['viscosity'] # 1e21 Pa*s
        >>> DeltaT = model.fundamental_scales['temperature']  # 3000 K

        Notes
        -----
        - These are the ROUNDED fundamental scales stored internally after dimensional analysis
        - The scales may have been rounded to nice values for O(1) numerical conditioning
        - Use these scales for physical interpretation of non-dimensional solutions
        - Do NOT use user-provided reference quantity names (domain-specific)
        """
        return self.get_fundamental_scales()

    def has_units(self):
        """Check if this model has units scaling enabled."""
        return self.metadata.get("units_enabled", False)

    def validate_reference_quantities(self, raise_on_error=False):
        """
        Validate that all registered variables with units have required reference quantities.

        This method checks each variable and reports any missing reference quantities
        needed to properly derive scaling coefficients.

        Parameters:
        -----------
        raise_on_error : bool, optional
            If True, raise ValueError on validation failure. If False (default),
            return validation results without raising.

        Returns:
        --------
        dict
            Validation results with keys:
            - 'valid': bool - Overall validation status
            - 'warnings': list of warning messages
            - 'errors': list of error messages

        Example:
        --------
        >>> model = uw.get_default_model()
        >>> model.set_reference_quantities(domain_depth=uw.quantity(1000, "km"))
        >>> mesh = uw.meshing.StructuredQuadBox(...)
        >>> v = uw.discretisation.MeshVariable('v', mesh, 2, degree=2, units='m/s')
        >>> result = model.validate_reference_quantities()
        >>> if not result['valid']:
        ...     print("\\n".join(result['errors']))
        """
        from underworld3.utilities.nondimensional import validate_variable_reference_quantities

        results = {"valid": True, "warnings": [], "errors": []}

        # Check all registered variables
        for var_name, var in list(self._variables.items()):
            # Skip variables without units
            if not hasattr(var, "units") or var.units is None:
                continue

            # Validate this variable
            is_valid, msg = validate_variable_reference_quantities(var_name, str(var.units), self)

            if not is_valid:
                results["valid"] = False
                results["errors"].append(msg)

                # Also check if scaling_coefficient is still 1.0
                if hasattr(var, "scaling_coefficient") and var.scaling_coefficient == 1.0:
                    results["warnings"].append(
                        f"Variable '{var_name}' with units '{var.units}' has scaling_coefficient=1.0"
                    )

        if not results["valid"] and raise_on_error:
            error_msg = "\n\nReference Quantity Validation Errors:\n" + "\n".join(results["errors"])
            raise ValueError(error_msg)

        return results

    def get_coordinate_unit(self):
        """
        Get the coordinate unit for this model.

        Returns the length unit from reference quantities if set,
        otherwise returns None (dimensionless).

        Returns:
        --------
        pint.Unit or None
            Coordinate unit object (e.g., <Unit('kilometer')>) or None if no units set

        Example:
        --------
        >>> model.set_reference_quantities(domain_depth=uw.quantity(500, "km"))
        >>> model.get_coordinate_unit()
        <Unit('kilometer')>  # Or <Unit('megameter')> if using engineering rounding

        Changed in 2025-10-16: Now returns pint.Unit objects instead of strings
        for consistency and to enable natural unit arithmetic (e.g., var.units / mesh.units).
        """
        # Check if we have reference quantities with length scale
        if hasattr(self, "_reference_quantities"):
            # Look for any length-dimensioned quantity
            for name, qty in self._reference_quantities.items():
                # Check if this is a Pint quantity (has _pint_qty attribute)
                if hasattr(qty, "_pint_qty") and qty._pint_qty is not None:
                    # Get the Pint unit object directly (not the string property)
                    pint_unit = qty._pint_qty.units
                    # Check if this has length dimension
                    if hasattr(pint_unit, "dimensionality"):
                        dim = pint_unit.dimensionality
                        # Pure length dimension: [length]^1, others zero
                        if dim.get("[length]", 0) == 1 and all(
                            d == 0 for k, d in dim.items() if k != "[length]"
                        ):
                            # Return the pint.Unit object directly (not the string)
                            return pint_unit
                # Fallback: check dimensionality directly on qty (for backward compatibility)
                elif hasattr(qty, "dimensionality"):
                    dim = qty.dimensionality
                    # Pure length dimension: [length]^1, others zero
                    if dim.get("[length]", 0) == 1 and all(
                        d == 0 for k, d in dim.items() if k != "[length]"
                    ):
                        # This case shouldn't happen with current UWQuantity, but keep for safety
                        return qty.units if hasattr(qty, "units") else None

        # No length scale defined - return None (dimensionless)
        return None

    def _lock_units(self):
        """
        Lock the model units to prevent changes after mesh creation.

        This is called automatically when the first mesh is registered.
        Once locked, calling set_reference_quantities() will raise an error.
        """
        self.metadata["units_locked"] = True

    def _check_units_locked(self):
        """
        Check if model units are locked.

        Raises:
        -------
        RuntimeError
            If units are locked and user tries to change reference quantities
        """
        if self.metadata.get("units_locked", False):
            raise RuntimeError(
                "Cannot change model reference quantities after mesh has been created. "
                "The model units are locked to ensure consistency across all meshes and variables. "
                "Create a new model if you need different units."
            )

    def set_as_default(self):
        """
        Explicitly set this model as the default model.

        This is useful when working with multiple models (e.g., loading from disk)
        and you want to explicitly control which model is active.

        Returns:
        --------
        Model
            Returns self for method chaining

        Example:
        --------
        >>> model1 = uw.Model()
        >>> model2 = uw.Model()
        >>> model2.set_as_default()  # Make model2 the active default
        >>> assert uw.get_default_model() is model2
        """
        global _default_model
        _default_model = self
        return self

    def _simple_dimensional_analysis(self) -> dict:
        """
        Pure mathematical dimensional analysis using linear algebra.

        Uses physics (dimensional structure) not linguistics (names) to derive
        fundamental scales. Works with any user terminology.
        """
        return self._comprehensive_dimensional_analysis()

    def _comprehensive_dimensional_analysis(self) -> dict:
        """
        Comprehensive dimensional analysis using linear algebra and Pint.

        Analyzes dimensional coverage, provides intelligent error handling,
        and uses human-friendly formatting. Zero dependency on naming conventions.
        """
        import numpy as np

        # Use the SHARED underworld3 unit registry to avoid registry mismatch errors
        try:
            from .scaling import units as ureg
        except ImportError:
            import pint
            ureg = pint.UnitRegistry()

        fundamental_dims = ["[length]", "[time]", "[mass]", "[temperature]"]

        # Build dimensional matrix from pure physics
        matrix = []
        magnitudes = []
        names = []

        for name, qty in self._reference_quantities.items():
            dims = dict(qty.dimensionality)
            row = [dims.get(dim, 0) for dim in fundamental_dims]
            matrix.append(row)
            magnitudes.append(qty.to_base_units().magnitude)
            names.append(name)

        matrix = np.array(matrix)

        # Analyze system properties
        rank = np.linalg.matrix_rank(matrix)
        n_dims = len(fundamental_dims)
        n_quantities = len(names)

        if getattr(self, "_verbose_units", False):
            import underworld3 as uw

            uw.pprint(f"\n=== Dimensional Analysis ===", proc=0)
            uw.pprint(f"Matrix rank: {rank}/{n_dims} (need {n_dims} for complete system)", proc=0)
            uw.pprint(f"Quantities: {n_quantities}", proc=0)

        # Handle different system types
        if rank < n_dims:
            return self._solve_available_dimensions(matrix, names, fundamental_dims, ureg)
        elif rank == n_dims:
            return self._solve_complete_system(matrix, magnitudes, names, fundamental_dims, ureg)
        else:
            # Always show warnings (parallel-safe)
            import underworld3 as uw

            uw.pprint("⚠️  Unexpected matrix rank - proceeding with best approximation", proc=0)
            return self._solve_complete_system(matrix, magnitudes, names, fundamental_dims, ureg)

    def _solve_available_dimensions(self, matrix, names, fundamental_dims, ureg):
        """
        Solve for fundamental scales from the dimensions available in reference quantities.

        Derives scales for whatever dimensions are covered by the user's reference
        quantities (e.g., L, M, T from viscosity, velocity, length). Dimensions not
        covered are left undefined and will only cause errors if actually requested.
        This follows Pint's approach: work with what's available.
        """
        import numpy as np

        # Identify which dimensions are covered (have non-zero entries in matrix)
        dim_names = ["length", "time", "mass", "temperature"]
        covered_indices = []
        covered_dims = []
        missing_dims = []

        for i, dim in enumerate(fundamental_dims):
            dim_name = dim.strip("[]")
            if np.any(matrix[:, i] != 0):
                covered_indices.append(i)
                covered_dims.append(dim_name)
            else:
                missing_dims.append(dim_name)

        import underworld3 as uw

        # Informational message about missing dimensions (not an error!)
        if missing_dims and getattr(self, "_verbose_units", False):
            uw.pprint(f"Dimensional coverage: {covered_dims}", proc=0)
            uw.pprint(f"   (not covered: {missing_dims}; needed only if a quantity uses them)", proc=0)

        # Extract sub-matrix for covered dimensions only
        sub_matrix = matrix[:, covered_indices]
        sub_rank = np.linalg.matrix_rank(sub_matrix)
        n_covered = len(covered_indices)

        # Get magnitudes in SI base units
        magnitudes = []
        for name in names:
            qty = self._reference_quantities[name]
            magnitudes.append(qty.to_base_units().magnitude)
        magnitudes = np.array(magnitudes)

        # Can we solve the sub-system?
        if sub_rank >= n_covered and len(names) >= n_covered:
            # System is solvable - solve in log space
            try:
                log_mags = np.log10(magnitudes)
                # Use lstsq for potentially over-determined systems
                scales_log, residuals, rank, s = np.linalg.lstsq(sub_matrix, log_mags, rcond=None)
                fundamental_scales_values = 10**scales_log

                # Build fundamental scales dict for covered dimensions
                base_units = [ureg.meter, ureg.second, ureg.kilogram, ureg.kelvin]
                fundamental_scales = {}
                scale_sources = {}

                for idx, col_idx in enumerate(covered_indices):
                    dim_name = dim_names[col_idx]
                    base_unit = base_units[col_idx]
                    fundamental_scales[dim_name] = fundamental_scales_values[idx] * base_unit
                    scale_sources[dim_name] = "derived"

                self._scale_sources = scale_sources
                return fundamental_scales

            except Exception as e:
                uw.pprint(f"⚠️  Could not solve dimensional system: {e}", proc=0)
                # Fall through to simple extraction below

        # Fallback: extract simple scales where possible
        partial_scales = {}
        scale_sources = {}

        for i, dim_name in enumerate(dim_names):
            if np.any(matrix[:, i] != 0):
                for j, name in enumerate(names):
                    if matrix[j, i] != 0:
                        if matrix[j, i] == 1 and np.sum(np.abs(matrix[j, :])) == 1:
                            partial_scales[dim_name] = self._reference_quantities[name]
                            scale_sources[dim_name] = name
                            break

        self._scale_sources = scale_sources
        return partial_scales

    def _solve_complete_system(self, matrix, magnitudes, names, fundamental_dims, ureg):
        """
        Solve complete dimensional system using linear algebra.

        Given n reference quantities with known dimensionalities, solves for the
        fundamental scales [L, T, M, θ] that are consistent with all constraints.

        The system is: matrix @ log10(scales) = log10(magnitudes)
        where matrix[i,j] is the power of fundamental dimension j in quantity i.
        """
        import numpy as np

        try:
            # Solve the linear system in log space
            log_mags = np.log10(magnitudes)
            scales_log = np.linalg.lstsq(matrix, log_mags, rcond=None)[0]
            fundamental_scales_values = 10**scales_log

            # Create Pint quantities for the fundamental scales - direct, no rounding
            base_units = [ureg.meter, ureg.second, ureg.kilogram, ureg.kelvin]
            dim_names = ["length", "time", "mass", "temperature"]

            fundamental_scales = {}
            for dim_name, base_unit, scale_value in zip(dim_names, base_units, fundamental_scales_values):
                fundamental_scales[dim_name] = scale_value * base_unit

            # Verification (only shown if verbose=True)
            if getattr(self, "_verbose_units", False):
                import underworld3 as uw

                uw.pprint("\n✅ Dimensional analysis complete", proc=0)
                uw.pprint("Fundamental scales:", proc=0)
                for dim_name, scale in fundamental_scales.items():
                    uw.pprint(f"  {dim_name}: {scale:.3e}", proc=0)

                uw.pprint("\nVerification (reconstructed/original, should be ≈ 1.0):", proc=0)
                for j, name in enumerate(names):
                    predicted_mag = np.prod(
                        [
                            fundamental_scales_values[i] ** matrix[j, i]
                            for i in range(len(fundamental_scales_values))
                        ]
                    )
                    ratio = magnitudes[j] / predicted_mag
                    uw.pprint(f"  {name}: {ratio:.6f}", proc=0)

            return fundamental_scales

        except Exception as e:
            import underworld3 as uw
            uw.pprint(f"❌ Linear system solving failed: {e}", proc=0)
            uw.pprint("Falling back to partial analysis...", proc=0)
            return self._solve_available_dimensions(matrix, names, fundamental_dims, ureg)

    def _create_pint_registry(self):
        """
        Create Pint registry with model-specific _constants.

        Uses Pint's _constants pattern like _100km for model units.
        """
        import pint

        # Create model-specific registry
        self._pint_registry = pint.UnitRegistry()

        # Store constant definitions for inspection
        self._model_constants = {}

        # Define multiple aliases for fundamental dimensions
        # ASCII aliases: Easy to type
        # Unicode aliases: Beautiful for display
        self._dimension_aliases = {
            "length": {
                "ascii": ["L_ref", "L_scale", "L_model", "length_scale"],
                "unicode": "ℒ",  # U+2112, SCRIPT CAPITAL L
                "display": "ℒ",  # Preferred for display
            },
            "time": {
                "ascii": ["T_ref", "T_scale", "T_model", "time_scale"],
                "unicode": "𝒯",  # U+1D4AF, MATHEMATICAL SCRIPT CAPITAL T
                "display": "𝒯",
            },
            "mass": {
                "ascii": ["M_ref", "M_scale", "M_model", "mass_scale"],
                "unicode": "ℳ",  # U+2133, SCRIPT CAPITAL M
                "display": "ℳ",
            },
            "temperature": {
                "ascii": ["Temp_ref", "Theta_ref", "T_thermal", "temp_scale"],
                "unicode": "Θ",  # U+0398, GREEK CAPITAL THETA
                "display": "Θ",
            },
            "current": {
                "ascii": ["I_ref", "I_scale", "current_scale"],
                "unicode": "ℐ",  # U+2110, SCRIPT CAPITAL I
                "display": "ℐ",
            },
            "amount": {
                "ascii": ["N_ref", "amount_scale", "mol_scale"],
                "unicode": "ℕ",  # U+2115, DOUBLE-STRUCK CAPITAL N
                "display": "ℕ",
            },
            "luminosity": {
                "ascii": ["Lum_ref", "light_scale"],
                "unicode": "ℒᵤₘ",  # Custom for luminous intensity
                "display": "ℒᵤₘ",
            },
        }

        # Define _constants for each fundamental scale
        # Note: scales are already rounded in _solve_complete_system for optimal conditioning
        for dimension, scale_qty in self._fundamental_scales.items():
            # Convert to base SI units for clean definitions
            si_qty = scale_qty.to_base_units()
            magnitude = si_qty.magnitude
            si_units = str(si_qty.units)

            # Create _constant name following Pint pattern (uses already-rounded magnitude)
            const_name = self._generate_constant_name(magnitude, si_units, dimension)

            # Get aliases for this dimension
            aliases_info = self._dimension_aliases.get(
                dimension,
                {
                    "ascii": [f"Scale_{dimension}"],
                    "unicode": f"Scale_{dimension}",
                    "display": f"Scale_{dimension}",
                },
            )

            # Define the base technical constant
            # Scales are already rounded for optimal numerical conditioning
            definition = f"{const_name} = {magnitude} * {si_units}"
            self._pint_registry.define(definition)

            # Define all ASCII aliases
            ascii_aliases = aliases_info.get("ascii", [])
            for alias in ascii_aliases:
                alias_definition = f"{alias} = {const_name}"
                self._pint_registry.define(alias_definition)

            # Define Unicode alias
            unicode_alias = aliases_info.get("unicode")
            if unicode_alias:
                unicode_definition = f"{unicode_alias} = {const_name}"
                self._pint_registry.define(unicode_definition)

            # Store for later access
            self._model_constants[dimension] = {
                "constant_name": const_name,
                "ascii_aliases": ascii_aliases,
                "unicode_alias": unicode_alias,
                "display_alias": aliases_info.get(
                    "display", ascii_aliases[0] if ascii_aliases else const_name
                ),
                "definition": definition,
                "original_scale": scale_qty,
                "magnitude": magnitude,  # Already rounded in _solve_complete_system
                "si_units": si_units,
            }

    def _substitute_display_aliases(self, units_str: str) -> str:
        """
        Replace raw constant names with elegant display aliases in unit strings.

        Examples:
        "_6p31e41kg" → "ℳ"
        "_1000km" → "ℒ"
        "_631152000000000s" → "𝒯"
        """
        display_str = units_str

        # Replace each constant with its display alias
        for dimension, const_info in self._model_constants.items():
            const_name = const_info["constant_name"]
            display_alias = const_info["display_alias"]

            # Replace the constant name with display alias
            display_str = display_str.replace(const_name, display_alias)

        return display_str

    def get_unit_aliases(self) -> dict:
        """
        Get all available unit aliases for user reference.

        Returns
        -------
        dict
            Dictionary mapping dimensions to their available aliases.

        Examples
        --------
        >>> model.get_unit_aliases()
        {
            'length': {
                'ascii': ['L_ref', 'L_scale', 'L_model', 'length_scale'],
                'unicode': 'ℒ',
                'display': 'ℒ',
                'technical': '_1000km'
            },
            ...
        }
        """
        aliases = {}
        for dimension, const_info in self._model_constants.items():
            aliases[dimension] = {
                "ascii": const_info["ascii_aliases"],
                "unicode": const_info["unicode_alias"],
                "display": const_info["display_alias"],
                "technical": const_info["constant_name"],
            }
        return aliases

    def _round_scale_for_conditioning(self, scale: float, reference_mag: float = None) -> float:
        """
        Round scale to achieve optimal numerical conditioning based on unit_rounding_mode.

        The goal is to choose a scale such that reference_mag / scale falls in a target range:
        - 'powers_of_10': Target [1, 10] (default) - optimal precision
        - 'engineering': Target [1, 1000] - SI prefix friendly, avoids fractions

        Args:
            scale: The derived scale from dimensional analysis
            reference_mag: The reference quantity magnitude to condition (optional)

        Returns:
            Rounded scale value

        Examples:
            powers_of_10 mode (target result in [1, 10]):
                scale=500, ref=500 → 100 (gives 500/100 = 5.0)
                scale=6.37e6, ref=6.37e6 → 1e6 (gives 6.37e6/1e6 = 6.37)

            engineering mode (target result in [1, 1000]):
                scale=500, ref=500 → 1 (gives 500/1 = 500)
                scale=6.37e6, ref=6.37e6 → 1e6 (gives 6.37e6/1e6 = 6.37)
        """
        import math

        if scale == 0:
            return 0.0

        # If no reference magnitude, use old simple rounding
        if reference_mag is None:
            return self._round_to_nice_value(scale)

        sign = 1 if scale > 0 else -1
        abs_scale = abs(scale)
        abs_ref = abs(reference_mag)

        # Define target range based on mode
        if self.unit_rounding_mode == "engineering":
            # Engineering: target [1, 1000], use powers of 1000
            target_min, target_max = 1.0, 1000.0
            step_log = 3  # log10(1000)
        else:  # powers_of_10 (default)
            # Powers of 10: target [1, 10], use powers of 10
            target_min, target_max = 1.0, 10.0
            step_log = 1  # log10(10)

        # We want abs_ref / result_scale ∈ [target_min, target_max]
        # So result_scale ∈ [abs_ref/target_max, abs_ref/target_min]
        scale_min = abs_ref / target_max
        scale_max = abs_ref / target_min

        # Find powers of step (10 or 1000) in this range
        # Start with the range boundaries in log space
        if scale_min > 0:
            order_min = math.floor(math.log10(scale_min) / step_log)
            order_max = math.floor(math.log10(scale_max) / step_log)
        else:
            # Fallback to simple rounding
            return sign * self._round_to_nice_value(abs_scale)

        # Try each power in range, from largest to smallest
        # (largest scale gives smallest result, closer to target_min)
        for order in range(order_max, order_min - 1, -1):
            candidate = 10 ** (order * step_log)
            if scale_min <= candidate <= scale_max:
                result = sign * candidate
                # Clean up floating point errors for large values
                if abs(result) >= 1 and abs(result - round(result)) < 1e-10:
                    result = round(result)
                return result

        # Fallback: use the original scale rounded simply
        return sign * self._round_to_nice_value(abs_scale)

    def _round_to_nice_value(self, magnitude: float) -> float:
        """
        Simple rounding to nearest power of 10 or 1000 (fallback method).

        This is used when we don't have a reference magnitude to condition against.
        """
        import math

        if magnitude == 0:
            return 0.0

        abs_mag = abs(magnitude)

        if self.unit_rounding_mode == "engineering":
            # Round to nearest power of 1000
            order_1000 = round(math.log10(abs_mag) / 3)
            result = 10 ** (order_1000 * 3)
        else:  # powers_of_10
            # Round to nearest power of 10
            order = round(math.log10(abs_mag))
            result = 10**order

        # Clean up floating point errors for values >= 1
        if abs(result) >= 1 and abs(result - round(result)) < 1e-10:
            result = round(result)

        return result if magnitude > 0 else -result

    def _generate_constant_name(self, magnitude: float, si_units: str, dimension: str) -> str:
        """Generate Pint _constant names following _100km pattern."""
        # Round to nice value first to avoid floating point precision issues
        magnitude = self._round_to_nice_value(magnitude)

        # Simplify common SI units
        unit_shortcuts = {
            "meter": "m",
            "kilogram": "kg",
            "second": "s",
            "kelvin": "K",
            "pascal * second": "Pas",
            "pascal": "Pa",
        }

        unit_short = unit_shortcuts.get(si_units, si_units.replace(" ", "").replace("*", ""))

        # Format magnitude for readability - ensure valid Python identifiers
        # IMPORTANT: Avoid using recognizable unit names (like "km", "m", "kg") in constant names!
        # Pint tries to parse them and fails. Use separators to prevent parsing.
        # Example: "_1000_m" not "_1000m", "_1000_km" not "_1000km"
        if abs(magnitude) >= 1e15 or abs(magnitude) <= 1e-6:
            # Very large or very small: use scientific notation with safe formatting
            exp_str = f"{magnitude:.2e}"
            # Replace problematic characters: . → p, + → pos, - → neg, e → E
            formatted = (
                exp_str.replace(".", "p").replace("e+", "E").replace("e-", "Eneg").replace("e", "E")
            )
        elif magnitude >= 1000:
            # Large round numbers - use plain magnitude (no special km conversion!)
            formatted = f"{int(magnitude)}" if magnitude == int(magnitude) else f"{magnitude:.0f}"
        else:
            # Small numbers or decimals - ensure valid identifier
            # Now magnitude is already rounded, so this should be clean
            if magnitude == int(magnitude):
                formatted = f"{int(magnitude)}"
            else:
                formatted = f"{magnitude}".replace(".", "p").replace("-", "neg")

        # Add underscore separator to prevent Pint from parsing unit symbols
        return f"_{formatted}_{unit_short}"

    def _convert_to_user_time_unit(self, time_base_units, velocity_quantity):
        """
        Infer appropriate time unit from velocity reference quantity.

        This implements Stage 2 of the two-stage simplification:
        After rationalizing to SI base units, convert to user-friendly time units
        by inferring the appropriate scale from the velocity's unit system.

        Parameters
        ----------
        time_base_units : pint.Quantity
            Time in SI base units (seconds)
        velocity_quantity : pint.Quantity
            The velocity quantity used to derive time (contains unit hints)

        Returns
        -------
        pint.Quantity
            Time in user-appropriate units (year, megayear, day, etc.)

        Examples
        --------
        >>> # If velocity is in cm/year, time should be in years or megayears
        >>> time_sec = 1.26e14 * ureg.second
        >>> velocity = 5 * ureg.cm / ureg.year
        >>> result = model._convert_to_user_time_unit(time_sec, velocity)
        >>> # result: 40.0 megayear (not 1.26e14 second)
        """
        from .scaling import units as u

        velocity_units_str = str(velocity_quantity.units)

        # Infer time unit from velocity's time component
        if "year" in velocity_units_str.lower():
            # Geological time scale
            time_years = time_base_units.to("year").magnitude
            if abs(time_years) > 1e6:
                return time_base_units.to("megayear")
            elif abs(time_years) > 1e3:
                return time_base_units.to("kiloyear")
            else:
                return time_base_units.to("year")
        elif "day" in velocity_units_str.lower():
            # Daily time scale
            time_days = time_base_units.to("day").magnitude
            if abs(time_days) > 365:
                return time_base_units.to("year")
            else:
                return time_base_units.to("day")
        elif "hour" in velocity_units_str.lower() or "hr" in velocity_units_str.lower():
            # Hourly time scale
            return time_base_units.to("hour")
        elif "minute" in velocity_units_str.lower() or "min" in velocity_units_str.lower():
            # Minute time scale
            return time_base_units.to("minute")
        else:
            # Default: keep as seconds or convert to most appropriate
            time_seconds = time_base_units.magnitude
            if abs(time_seconds) > 31557600e6:  # > 1 Myr
                return time_base_units.to("megayear")
            elif abs(time_seconds) > 31557600:  # > 1 year
                return time_base_units.to("year")
            elif abs(time_seconds) > 86400:  # > 1 day
                return time_base_units.to("day")
            elif abs(time_seconds) > 3600:  # > 1 hour
                return time_base_units.to("hour")
            else:
                return time_base_units  # Keep as seconds

    def _choose_display_units(self, quantity, dimension_name="[unknown]"):
        """
        Choose magnitude-appropriate units for display.

        This implements the display-time unit selection strategy: choose units
        that give values between 0.1 and 1000 for better readability.

        Parameters
        ----------
        quantity : pint.Quantity
            Quantity to display in appropriate units
        dimension_name : str, optional
            Dimension name for context (e.g., '[length]', '[time]', '[mass]')

        Returns
        -------
        pint.Quantity
            Same quantity in magnitude-appropriate units

        Examples
        --------
        >>> # Length: 2e6 m → 2000 km
        >>> length = 2e6 * ureg.meter
        >>> display_length = model._choose_display_units(length, '[length]')
        >>> # display_length: 2000 kilometer

        >>> # Time: 1.26e14 s → 40 Myr
        >>> time = 1.26e14 * ureg.second
        >>> display_time = model._choose_display_units(time, '[time]')
        >>> # display_time: 40.0 megayear
        """
        from .scaling import units as u

        # Get base magnitude for comparison
        base_qty = quantity.to_base_units()
        base_magnitude = abs(base_qty.magnitude)

        # Define unit options for each dimension (ordered from small to large)
        unit_options = {
            "[length]": [
                "nanometer",
                "micrometer",
                "millimeter",
                "centimeter",
                "meter",
                "kilometer",
                "megameter",
                "earth_radius",
                "jupiter_radius",
                "solar_radius",
                "au",
                "light_year",
                "parsec",
            ],
            "[time]": [
                "microsecond",
                "millisecond",
                "second",
                "minute",
                "hour",
                "day",
                "year",
                "kiloyear",
                "megayear",
            ],
            "[mass]": [
                "microgram",
                "milligram",
                "gram",
                "kilogram",
                "tonne",
                "kilotonne",
                "megatonne",
                "earth_mass",
                "jupiter_mass",
                "solar_mass",
            ],
            "[temperature]": ["kelvin"],  # Temperature doesn't need magnitude scaling
            "[current]": ["microampere", "milliampere", "ampere", "kiloampere"],
            "[substance]": ["micromole", "millimole", "mole", "kilomole"],
            "[luminosity]": ["millicandela", "candela", "kilocandela"],
        }

        # Get unit options for this dimension
        options = unit_options.get(dimension_name, [])

        if not options:
            # If no options defined, return as-is
            return quantity

        # Try each unit option and find the one that gives good magnitude
        best_unit = None
        best_magnitude = None
        best_score = float("inf")

        for unit_name in options:
            try:
                converted = quantity.to(unit_name)
                magnitude = abs(converted.magnitude)

                # Score based on how far from ideal range [1, 1000]
                if 1 <= magnitude <= 1000:
                    # In ideal range - score by distance from geometric mean (31.6)
                    import math

                    score = abs(math.log10(magnitude) - 1.5)  # log10(31.6) ≈ 1.5
                elif magnitude < 1:
                    # Too small - penalize more for being further below 1
                    score = 10 * (1 - magnitude)
                else:
                    # Too large - penalize for being above 1000
                    score = 10 + math.log10(magnitude / 1000)

                if score < best_score:
                    best_score = score
                    best_unit = unit_name
                    best_magnitude = magnitude
            except Exception as e:
                # Unit conversion failed - either undefined unit or incompatible dimensions
                # Skip this option silently (don't pollute output with warnings about custom units)
                continue

        # Return in best unit if found, otherwise return original
        if best_unit is not None:
            return quantity.to(best_unit)
        else:
            return quantity

    def derive_fundamental_scalings(self):
        """
        Derive fundamental scaling units (length, time, mass, temperature) from reference quantities.

        This method analyzes the dimensional structure of reference quantities to automatically
        determine optimal fundamental scalings for the problem domain.

        Returns
        -------
        dict
            Dictionary of fundamental scalings with keys like '[length]', '[time]', '[mass]', '[temperature]'

        Examples
        --------
        >>> model.set_reference_quantities(
        ...     mantle_viscosity=1e21*uw.units.Pa*uw.units.s,
        ...     plate_velocity=5*uw.units.cm/uw.units.year,
        ...     mantle_temperature=1500*uw.units.K
        ... )
        >>> scalings = model.derive_fundamental_scalings()
        >>> scalings['[length]']  # Derived from plate_velocity
        >>> scalings['[time]']    # Derived from plate_velocity
        >>> scalings['[temperature]']  # Direct from mantle_temperature
        """
        ref_qty = self.get_reference_quantities()
        if not ref_qty:
            return {}

        # Check for over-determined systems before proceeding
        conflict_analysis = self._detect_scaling_conflicts(ref_qty)
        if conflict_analysis["has_conflicts"]:
            import warnings

            conflict_msg = "Over-determined dimensional system detected:\n\n"
            for i, conflict in enumerate(conflict_analysis["conflicts"], 1):
                conflict_msg += f"{i}. {conflict}\n"

            conflict_msg += "\nSuggested resolutions:\n"
            for i, resolution in enumerate(conflict_analysis["resolutions"], 1):
                conflict_msg += f"{i}. {resolution}\n"

            if conflict_analysis["redundant_quantities"]:
                conflict_msg += f"\nRedundant quantities to consider removing: {', '.join(conflict_analysis['redundant_quantities'])}\n"

            conflict_msg += "\nProceeding with derivation using the first quantity found for each dimension, but results may be inconsistent."

            warnings.warn(conflict_msg, UserWarning, stacklevel=2)

        # Import units (Pint) for dimensional analysis
        from .scaling import units as u

        scalings = {}
        derived_info = {}  # Track how each scaling was derived

        # Direct mappings for pure dimensions
        for name, info in ref_qty.items():
            try:
                # Recreate the quantity for dimensional analysis
                qty = u.Quantity(info["magnitude"], info["units"])
                dimensionality = qty.dimensionality

                # Direct temperature mapping
                if dimensionality == u.kelvin.dimensionality:
                    scalings["[temperature]"] = qty
                    derived_info["[temperature]"] = f"from {name}"

                # Direct length mapping
                elif dimensionality == u.meter.dimensionality:
                    scalings["[length]"] = qty
                    derived_info["[length]"] = f"from {name}"

                # Direct time mapping
                elif dimensionality == u.second.dimensionality:
                    scalings["[time]"] = qty
                    derived_info["[time]"] = f"from {name}"

                # Direct mass mapping
                elif dimensionality == u.kilogram.dimensionality:
                    scalings["[mass]"] = qty
                    derived_info["[mass]"] = f"from {name}"

                # Direct current mapping
                elif dimensionality == u.ampere.dimensionality:
                    scalings["[current]"] = qty
                    derived_info["[current]"] = f"from {name}"

                # Direct substance mapping
                elif dimensionality == u.mole.dimensionality:
                    scalings["[substance]"] = qty
                    derived_info["[substance]"] = f"from {name}"

                # Direct luminosity mapping
                elif dimensionality == u.candela.dimensionality:
                    scalings["[luminosity]"] = qty
                    derived_info["[luminosity]"] = f"from {name}"

            except Exception:
                continue

        # Derive composite scalings from compound quantities
        # Step 1: First pass - derive time from velocity if we have length
        for name, info in ref_qty.items():
            try:
                qty = u.Quantity(info["magnitude"], info["units"])
                dimensionality = qty.dimensionality

                # Velocity: length/time -> can derive time if we have length
                if dimensionality == (u.meter / u.second).dimensionality:
                    if "[time]" not in scalings and "[length]" in scalings:
                        # Derive time from length / velocity
                        time_raw = scalings["[length]"] / qty
                        # TWO-STAGE SIMPLIFICATION:
                        # Stage 1: Rationalize to SI base units to eliminate compound nonsense
                        time_base = time_raw.to_base_units()
                        # Stage 2: Convert to user-appropriate time unit (infer from velocity)
                        time_user = self._convert_to_user_time_unit(time_base, qty)
                        scalings["[time]"] = time_user
                        derived_info["[time]"] = f"from length_scale ÷ {name}"
                        break  # Only need one time derivation

            except Exception:
                continue

        # Step 2: Second pass - derive mass from viscosity or density if we have the necessary scales
        for name, info in ref_qty.items():
            try:
                qty = u.Quantity(info["magnitude"], info["units"])
                dimensionality = qty.dimensionality

                # Viscosity: pressure*time = mass/(length*time)
                # Can derive mass (if time and length known) OR time (if mass and length known)
                if dimensionality == (u.pascal * u.second).dimensionality:
                    if "[length]" in scalings and "[time]" in scalings and "[mass]" not in scalings:
                        # Derive mass from viscosity * length * time
                        mass_raw = qty * scalings["[length]"] * scalings["[time]"]
                        # TWO-STAGE SIMPLIFICATION:
                        # Stage 1: Rationalize to SI base units
                        mass_base = mass_raw.to_base_units()
                        # Stage 2: Keep in kilogram (standard mass unit)
                        scalings["[mass]"] = mass_base
                        derived_info["[mass]"] = f"from {name} × length_scale × time_scale"
                        break  # Only need one mass derivation
                    elif (
                        "[length]" in scalings and "[mass]" in scalings and "[time]" not in scalings
                    ):
                        # Derive time from mass / (length * viscosity)
                        # viscosity = Pa*s = kg/(m*s), so s = kg/(m * Pa*s)
                        time_raw = scalings["[mass]"] / (scalings["[length]"] * qty)
                        # Simplify to base units (seconds)
                        time_base = time_raw.to_base_units()
                        # Convert to user-friendly time unit
                        time_user = self._convert_to_user_time_unit(time_base, qty)
                        scalings["[time]"] = time_user
                        derived_info["[time]"] = f"from mass_scale ÷ (length_scale × {name})"
                        break  # Only need one time derivation

                # Density: mass/volume = mass/length^3
                # So mass = density * length^3
                elif dimensionality == (u.kilogram / u.meter**3).dimensionality:
                    if "[length]" in scalings and "[mass]" not in scalings:
                        # Derive mass from density * length^3
                        mass_raw = qty * scalings["[length]"] ** 3
                        # Simplify to base units (kilogram)
                        mass_base = mass_raw.to_base_units()
                        scalings["[mass]"] = mass_base
                        derived_info["[mass]"] = f"from {name} × length_scale³"
                        break  # Only need one mass derivation

            except Exception:
                continue

        # Step 3: Third pass - derive current, substance, and luminosity from compound quantities
        for name, info in ref_qty.items():
            try:
                qty = u.Quantity(info["magnitude"], info["units"])
                dimensionality = qty.dimensionality

                # Electric field: voltage/length = mass*length/(time^3*current*length) = mass/(time^3*current)
                # So current = mass/(time^3*electric_field)
                if dimensionality == (u.volt / u.meter).dimensionality:
                    if (
                        "[mass]" in scalings
                        and "[time]" in scalings
                        and "[current]" not in scalings
                    ):
                        # Derive current from mass / (time^3 * electric_field)
                        current_raw = scalings["[mass]"] / (scalings["[time]"] ** 3 * qty)
                        # Simplify to base units (ampere)
                        current_base = current_raw.to_base_units()
                        scalings["[current]"] = current_base
                        derived_info["[current]"] = f"from mass_scale ÷ (time_scale³ × {name})"
                        break  # Only need one current derivation

                # Concentration: substance/volume = substance/length^3
                # So substance = concentration * length^3
                elif dimensionality == (u.mole / u.meter**3).dimensionality:
                    if "[length]" in scalings and "[substance]" not in scalings:
                        # Derive substance from concentration * length^3
                        substance_raw = qty * scalings["[length]"] ** 3
                        # Simplify to base units (mole)
                        substance_base = substance_raw.to_base_units()
                        scalings["[substance]"] = substance_base
                        derived_info["[substance]"] = f"from {name} × length_scale³"
                        break  # Only need one substance derivation

                # Luminous flux density: luminosity/area = luminosity/length^2
                # So luminosity = flux_density * length^2
                elif dimensionality == (u.candela / u.meter**2).dimensionality:
                    if "[length]" in scalings and "[luminosity]" not in scalings:
                        # Derive luminosity from flux_density * length^2
                        luminosity_raw = qty * scalings["[length]"] ** 2
                        # Simplify to base units (candela)
                        luminosity_base = luminosity_raw.to_base_units()
                        scalings["[luminosity]"] = luminosity_base
                        derived_info["[luminosity]"] = f"from {name} × length_scale²"
                        break  # Only need one luminosity derivation

            except Exception:
                continue

        # Apply scale optimization for readability if requested
        if scalings and self.get_scaling_mode() == "readable":
            # Apply optimization to get nice round numbers
            original_scalings = scalings.copy()
            scalings = self._optimize_scales_for_readability(scalings)

            # Update derivation info to note optimization
            optimized_info = derived_info.copy()
            for dim_name in scalings:
                if dim_name in original_scalings and dim_name in optimized_info:
                    original_source = optimized_info[dim_name]
                    original_val = original_scalings[dim_name]
                    optimized_val = scalings[dim_name]
                    if hasattr(original_val, "magnitude") and hasattr(optimized_val, "magnitude"):
                        if abs(original_val.magnitude - optimized_val.magnitude) > 1e-10:
                            optimized_info[dim_name] = (
                                f"{original_source} (optimized: {original_val.magnitude:.3g} → {optimized_val.magnitude:.3g})"
                            )

            derived_info = optimized_info

        # Store derivation information for display
        if scalings:
            self.metadata["derived_scalings"] = {
                "fundamental_scalings": {k: str(v) for k, v in scalings.items()},
                "derivation_info": derived_info,
                "scaling_mode": self.get_scaling_mode(),
            }

        return scalings

    def get_fundamental_scales(self) -> dict:
        """
        Get fundamental scales in user-friendly format.

        Returns the derived fundamental scaling quantities (length, time, mass, temperature)
        that the model uses for dimensional analysis. These are the base scales from which
        all other quantities are converted to model units.

        IMPORTANT: Returns the ROUNDED scales stored in _fundamental_scales, not re-derived.
        The scales may have been rounded to nice values for O(1) numerical conditioning.

        Returns
        -------
        dict
            Dictionary mapping dimension names to their scaling quantities:
            - 'length': Length scale quantity (e.g., 1000 m, rounded from 500 m)
            - 'time': Time scale quantity (e.g., 1 Myr, rounded)
            - 'mass': Mass scale quantity (e.g., 1e11 kg, rounded)
            - 'temperature': Temperature scale quantity (e.g., 1000 K, rounded)
            - Plus any additional dimensions detected (current, substance, etc.)

        Examples
        --------
        >>> model.set_reference_quantities(
        ...     domain_depth=500*uw.units.m,  # Will round to 1000 m
        ...     plate_velocity=5*uw.units.cm/uw.units.year,
        ...     mantle_viscosity=1e21*uw.units.Pa*uw.units.s,
        ...     mantle_temperature=1500*uw.units.K
        ... )
        >>> scales = model.get_fundamental_scales()
        >>> scales['length']  # 1000 meter (rounded, not 500)
        """
        # Return the ROUNDED scales, not re-derived ones!
        # The _fundamental_scales dict contains rounded values for O(1) conditioning
        if not hasattr(self, "_fundamental_scales"):
            return {}

        # _fundamental_scales already has user-friendly keys ('length', 'time', etc.)
        # Just apply display unit formatting
        result = {}
        for dim_name, scale_qty in self._fundamental_scales.items():
            # Apply magnitude-based unit selection for display
            display_qty = self._choose_display_units(scale_qty, dim_name)
            result[dim_name] = display_qty

        return result

    def get_scale_for_dimensionality(self, dimensionality: dict):
        """
        Get appropriate reference scale for given dimensionality.

        First checks if user explicitly provided a reference quantity with this exact
        dimensionality (e.g., diffusivity=1e-6 m²/s). If found, uses that directly.
        Otherwise, computes from fundamental scales (length, time, mass, temperature).

        This design ensures that explicit user-provided scales take precedence over
        derived scales, which is important for physical accuracy. For example, thermal
        diffusivity (~1e-6 m²/s) is orders of magnitude different from L²/t derived
        from mantle convection length and time scales.

        Parameters
        ----------
        dimensionality : dict
            Pint dimensionality dictionary, e.g., {'[length]': 1, '[time]': -1}
            for velocity, {'[mass]': 1, '[length]': -1, '[time]': -2} for pressure

        Returns
        -------
        pint.Quantity
            Reference scale with appropriate dimensionality

        Raises
        ------
        ValueError
            If dimensionality requires scales not available in fundamental scales

        Examples
        --------
        >>> model.set_reference_quantities(domain_depth=uw.quantity(2900, "km"), ...)
        >>> velocity_dim = {'[length]': 1, '[time]': -1}
        >>> v_scale = model.get_scale_for_dimensionality(velocity_dim)
        >>> # v_scale = 2900 km / (time_scale) in m/s

        >>> pressure_dim = {'[mass]': 1, '[length]': -1, '[time]': -2}
        >>> p_scale = model.get_scale_for_dimensionality(pressure_dim)
        >>> # p_scale = M/(L·T²) in Pa

        >>> # Explicit diffusivity takes precedence over L²/t
        >>> model.set_reference_quantities(
        ...     length=uw.quantity(2900, "km"),
        ...     time=uw.quantity(1e15, "s"),
        ...     diffusivity=uw.quantity(1e-6, "m**2/s")  # Explicit!
        ... )
        >>> diff_dim = {'[length]': 2, '[time]': -1}
        >>> diff_scale = model.get_scale_for_dimensionality(diff_dim)
        >>> # diff_scale = 1e-6 m²/s (explicit), NOT L²/t = 8.41e-3 m²/s
        """
        if not hasattr(self, "_fundamental_scales"):
            raise ValueError("No reference quantities set. Use model.set_reference_quantities() first.")

        from .scaling import units as ureg

        # PRIORITY 1: Check if user explicitly provided a reference quantity
        # with this exact dimensionality (e.g., diffusivity, velocity, etc.)
        if hasattr(self, "_reference_quantities") and self._reference_quantities:
            # Convert the input dimensionality to a comparable form
            # Pint dimensionality can be dict or UnitsContainer - normalize it
            if hasattr(dimensionality, 'items'):
                target_dim = dict(dimensionality)
            else:
                target_dim = dict(dimensionality)

            for name, qty in self._reference_quantities.items():
                try:
                    qty_dim = dict(qty.dimensionality)
                    if qty_dim == target_dim:
                        # Found an exact match! Use the user's explicit value.
                        # IMPORTANT: Return Pint Quantity, not UWQuantity
                        # The non_dimensionalise() function needs a Pint Quantity
                        # for proper unit cancellation during division.
                        if hasattr(qty, '_pint_qty') and qty._pint_qty is not None:
                            # UWQuantity with Pint backing - extract and convert
                            return qty._pint_qty.to_base_units()
                        else:
                            # Already a Pint Quantity
                            return qty.to_base_units()
                except Exception:
                    continue

        # PRIORITY 2: Compute from fundamental scales (length, time, mass, temperature)
        # This is the fallback when no explicit reference was provided

        # Get fundamental scales (returns Pint quantities)
        scales = {}
        for dim_name, scale_qty in self._fundamental_scales.items():
            # Get the underlying Pint quantity
            if hasattr(scale_qty, '_pint_qty'):
                scales[dim_name] = scale_qty._pint_qty
            else:
                # Assume it's already a Pint quantity
                scales[dim_name] = scale_qty

        # Start with dimensionless value of 1
        result = 1.0 * ureg.dimensionless

        # Multiply by each fundamental scale raised to appropriate power
        for dim_key, power in dimensionality.items():
            # Map Pint dimension key to fundamental scale key
            # E.g., '[length]' -> 'length', '[time]' -> 'time'
            scale_key = dim_key.strip('[]')

            if scale_key in scales:
                result = result * (scales[scale_key] ** power)
            elif scale_key in _SI_BASE_UNITS:
                # No reference for this dimension (amount of substance always;
                # any other fundamental dimension the references do not fix, a
                # temperature with no temperature reference among them): its
                # scale is one SI base unit.
                # Raising here sent every caller to a raw-number fallback, so an
                # activation energy over the gas constant (J/mol over
                # J/(mol K)) never met the temperature reference: 1000 times
                # too large against 1000 K (#1284).
                result = result * (ureg.Quantity(1.0, _SI_BASE_UNITS[scale_key]) ** power)
            else:
                available = list(scales.keys())
                raise ValueError(
                    f"Cannot find scale for dimension '{scale_key}'. "
                    f"Available fundamental scales: {available}. "
                    f"Provide more reference quantities to derive this scale."
                )

        return result

    def get_model_base_units(self) -> dict:
        """
        Get model base units in compact, parseable SI prefix form.

        Returns a dictionary mapping dimension names to their compact SI unit representations.
        Uses Pint's to_compact() to automatically select readable SI prefixes (e.g., 'Mm' for
        megameters, 'Ps' for petaseconds).

        Returns
        -------
        dict
            Dictionary with dimension names as keys and compact SI unit strings as values

        Examples
        --------
        >>> model.set_reference_quantities(
        ...     mantle_depth=2900*uw.units.km,
        ...     plate_velocity=5*uw.units.cm/uw.units.year,
        ...     mantle_viscosity=1e21*uw.units.Pa*uw.units.s,
        ...     mantle_temperature=1500*uw.units.K
        ... )
        >>> base_units = model.get_model_base_units()
        >>> base_units['length']  # "2.9 megameter" (parseable)
        >>> base_units['time']    # "1.83 petasecond" (parseable)
        """
        scales = self.get_fundamental_scales()
        base_units = {}

        for dim_name, scale_qty in scales.items():
            if hasattr(scale_qty, "magnitude") and hasattr(scale_qty, "units"):
                # Convert to compact SI prefix form (e.g., Mm, Ps, etc.)
                try:
                    compact_qty = scale_qty.to_compact()
                    # Return as parseable string like "2.9 megameter"
                    base_units[dim_name] = str(compact_qty)
                except:
                    # Fallback to base units if compact fails
                    try:
                        base_qty = scale_qty.to_base_units()
                        base_units[dim_name] = str(base_qty)
                    except:
                        # Last fallback: original units
                        base_units[dim_name] = str(scale_qty)
            else:
                # Not a Pint quantity - return as-is
                base_units[dim_name] = str(scale_qty)

        return base_units

    def _format_scale_representations(self, scale_qty) -> str:
        """
        Format a scale quantity showing three representations:
        1. Derivation form (how it was derived)
        2. SI base units (simplified)
        3. Model base units (what 1.0 represents in the model)

        Parameters
        ----------
        scale_qty : pint.Quantity
            The scale quantity to format

        Returns
        -------
        str
            Formatted string with all three representations
        """
        if not hasattr(scale_qty, "magnitude") or not hasattr(scale_qty, "units"):
            return str(scale_qty)

        # 1. Derivation form (current complex units)
        magnitude = scale_qty.magnitude
        if magnitude >= 1e6 or magnitude <= 1e-6:
            derivation_str = f"{magnitude:.2e} {scale_qty.units}"
        else:
            derivation_str = f"{magnitude:.3g} {scale_qty.units}"

        # 2. SI base units (simplified)
        try:
            base_units_qty = scale_qty.to_base_units()
            base_magnitude = base_units_qty.magnitude
            base_units = str(base_units_qty.units)

            if base_magnitude >= 1e6 or base_magnitude <= 1e-6:
                si_str = f"{base_magnitude:.2e} {base_units}"
            else:
                si_str = f"{base_magnitude:.3g} {base_units}"
        except:
            si_str = "cannot simplify"

        # 3. Model base units (what 1.0 represents)
        try:
            # The scale quantity itself represents what "1.0" means in model units
            # So we format it in a clear way to show this
            if magnitude >= 1e6 or magnitude <= 1e-6:
                model_unit_str = f"1.0 model unit = {magnitude:.2e} {scale_qty.units}"
            else:
                model_unit_str = f"1.0 model unit = {magnitude:.3g} {scale_qty.units}"

            # If we can convert to base units, show that too
            if si_str != "cannot simplify":
                base_units_qty = scale_qty.to_base_units()
                base_magnitude = base_units_qty.magnitude
                base_units_str = str(base_units_qty.units)

                if base_magnitude >= 1e6 or base_magnitude <= 1e-6:
                    model_unit_str += f" (≡ {base_magnitude:.2e} {base_units_str})"
                else:
                    model_unit_str += f" (≡ {base_magnitude:.3g} {base_units_str})"

        except:
            model_unit_str = derivation_str

        # Format all three representations
        if si_str != "cannot simplify" and si_str != derivation_str:
            return f"{derivation_str}\n    → SI: {si_str}\n    → Model: {model_unit_str}"
        else:
            return f"{derivation_str}\n    → Model: {model_unit_str}"

    def get_scale_summary(self) -> str:
        """
        Get a human-readable summary of all fundamental scales.

        Returns a formatted string showing the fundamental scales derived from
        reference quantities, including how each scale was derived and what
        reference quantities it makes close to unity.

        Returns
        -------
        str
            Multi-line string with formatted scale summary

        Examples
        --------
        >>> model.set_reference_quantities(
        ...     mantle_depth=2900*uw.units.km,
        ...     plate_velocity=5*uw.units.cm/uw.units.year,
        ...     mantle_viscosity=1e21*uw.units.Pa*uw.units.s,
        ...     mantle_temperature=1500*uw.units.K
        ... )
        >>> print(model.get_scale_summary())
        Fundamental Scales Summary:

        Length Scale: 2900 kilometer
          - From: mantle_depth
          - Makes: mantle_depth ≈ 1.0 in model units

        Time Scale: 580 kilometer·year/centimeter
          - From: length_scale ÷ plate_velocity
          - Makes: plate_velocity ≈ 1.0 in model units

        Mass Scale: 1.68e+27 kg (equivalent)
          - From: mantle_viscosity × length_scale × time_scale
          - Makes: mantle_viscosity ≈ 1.0 in model units

        Temperature Scale: 1500 kelvin
          - From: mantle_temperature
          - Makes: mantle_temperature ≈ 1.0 in model units
        """
        scales = self.get_fundamental_scales()
        if not scales:
            return "No fundamental scales derived. Set reference quantities first."

        lines = ["Fundamental Scales Summary:", ""]

        # Define display order and nice names
        scale_order = [
            "length",
            "time",
            "mass",
            "temperature",
            "current",
            "substance",
            "luminosity",
        ]
        scale_titles = {
            "length": "Length Scale",
            "time": "Time Scale",
            "mass": "Mass Scale",
            "temperature": "Temperature Scale",
            "current": "Current Scale",
            "substance": "Substance Scale",
            "luminosity": "Luminosity Scale",
        }

        for scale_name in scale_order:
            if scale_name in scales:
                scale_qty = scales[scale_name]
                title = scale_titles[scale_name]

                # Use Pint's smart formatting capabilities
                compact_scale = scale_qty.to_compact()
                si_scale = scale_qty.to_base_units()
                friendly_scale = self._get_domain_friendly_scale(scale_qty)

                lines.append(f"{title}: {compact_scale}")
                if friendly_scale != compact_scale:
                    lines.append(f"    → Friendly: {friendly_scale}")
                lines.append(f"    → SI: {si_scale}")
                lines.append(f"    → Model: 1.0 model unit = {compact_scale} (≡ {si_scale})")

                # Show derivation source with user's terminology
                if hasattr(self, "_scale_sources") and scale_name in self._scale_sources:
                    source_info = self._scale_sources[scale_name]
                    lines.append(f"  - From: {source_info}")

                    # Show what this makes ~1.0 in model units
                    if not source_info.startswith("derived") and not source_info.startswith("from"):
                        lines.append(f"  - Makes: {source_info} ≈ 1.0 in model units")
                    else:
                        lines.append(f"  - {source_info.title()}")
                else:
                    lines.append("  - From: dimensional analysis")

                lines.append("")

        # Add any additional scales not in the standard order
        for scale_name, scale_qty in scales.items():
            if scale_name not in scale_order:
                compact_scale = scale_qty.to_compact()
                lines.append(f"{scale_name.title()} Scale: {compact_scale}")
                lines.append("")

        return "\n".join(lines).rstrip()

    def _get_domain_friendly_scale(self, qty):
        """Choose domain-appropriate units based on magnitude using Pint's capabilities."""
        magnitude = qty.to_base_units().magnitude
        dimensionality = qty.dimensionality

        # Use the SHARED underworld3 unit registry to avoid registry mismatch errors
        try:
            from .scaling import units as ureg
        except ImportError:
            import pint
            ureg = pint.UnitRegistry()

        try:
            if dimensionality == ureg.meter.dimensionality:
                # Length scales - choose appropriate geological/engineering units
                if magnitude > 1e6:  # > 1000 km
                    return qty.to("megameter")
                elif magnitude > 1e3:  # > 1 km
                    return qty.to("kilometer")
                elif magnitude > 1:  # > 1 m
                    return qty.to("meter")
                elif magnitude > 1e-3:  # > 1 mm
                    return qty.to("millimeter")
                else:
                    return qty.to("micrometer")

            elif dimensionality == ureg.second.dimensionality:
                # Time scales - choose appropriate geological/engineering units
                if magnitude > 3.15e13:  # > 1 Myr
                    return qty.to("megayear")
                elif magnitude > 3.15e7:  # > 1 year
                    return qty.to("year")
                elif magnitude > 86400:  # > 1 day
                    return qty.to("day")
                elif magnitude > 3600:  # > 1 hour
                    return qty.to("hour")
                elif magnitude > 60:  # > 1 minute
                    return qty.to("minute")
                else:
                    return qty.to("second")

            elif dimensionality == ureg.kilogram.dimensionality:
                # Mass scales
                if magnitude > 1e15:  # Very large masses
                    return qty.to("petagram")
                elif magnitude > 1e9:  # Large masses
                    return qty.to("gigagram")
                elif magnitude > 1e3:  # Engineering masses
                    return qty.to("megagram")
                else:
                    return qty.to("kilogram")

            elif dimensionality == ureg.kelvin.dimensionality:
                # Temperature - usually fine as is
                return qty.to("kelvin")

        except Exception:
            # Fallback to Pint's automatic compact formatting
            pass

        return qty.to_compact()

    def list_derived_scales(self) -> dict:
        """
        List which scales were derived vs. directly specified.

        Returns a dictionary categorizing fundamental scales by how they were obtained:
        either directly from reference quantities or derived from compound quantities.

        Returns
        -------
        dict
            Dictionary with keys:
            - 'direct': List of (dimension, source) tuples for directly specified scales
            - 'derived': List of (dimension, derivation) tuples for derived scales
            - 'missing': List of standard dimensions that couldn't be determined

        Examples
        --------
        >>> model.set_reference_quantities(
        ...     mantle_depth=2900*uw.units.km,
        ...     plate_velocity=5*uw.units.cm/uw.units.year,
        ...     mantle_viscosity=1e21*uw.units.Pa*uw.units.s,
        ...     mantle_temperature=1500*uw.units.K
        ... )
        >>> derivation = model.list_derived_scales()
        >>> derivation['direct']    # [('length', 'mantle_depth'), ('temperature', 'mantle_temperature')]
        >>> derivation['derived']   # [('time', 'length_scale ÷ plate_velocity'), ('mass', 'mantle_viscosity × length_scale × time_scale')]
        >>> derivation['missing']   # []
        """
        scales = self.get_fundamental_scales()
        derivation_info = self.metadata.get("derived_scalings", {}).get("derivation_info", {})

        # Standard dimensions we expect to see
        standard_dimensions = ["length", "time", "mass", "temperature"]
        extended_dimensions = ["current", "substance", "luminosity"]

        direct = []
        derived = []
        present_dimensions = set()

        # Categorize each scale found
        for dimension_name, scale_qty in scales.items():
            present_dimensions.add(dimension_name)
            internal_name = f"[{dimension_name}]"

            if internal_name in derivation_info:
                source = derivation_info[internal_name]

                # Check if it's a direct mapping (starts with "from " and no operators)
                if source.startswith("from ") and " × " not in source and " ÷ " not in source:
                    ref_quantity_name = source.replace("from ", "")
                    direct.append((dimension_name, ref_quantity_name))
                else:
                    # It's derived from compound quantities
                    derived.append((dimension_name, source))
            else:
                # No derivation info available (shouldn't happen with current implementation)
                direct.append((dimension_name, "unknown source"))

        # Find missing standard dimensions
        missing = [dim for dim in standard_dimensions if dim not in present_dimensions]

        # Find any additional dimensions beyond the standard set
        additional = [
            dim
            for dim in present_dimensions
            if dim not in standard_dimensions and dim not in extended_dimensions
        ]

        result = {"direct": direct, "derived": derived, "missing": missing}

        # Add additional dimensions if any were found
        if additional:
            result["additional"] = additional

        return result

    def validate_dimensional_completeness(self, required_dimensions=None) -> dict:
        """
        Validate if reference quantities provide complete dimensional coverage.

        Checks whether the current reference quantities span enough dimensions
        to derive fundamental scales for all required dimensions, and provides
        suggestions for completing under-determined systems.

        Parameters
        ----------
        required_dimensions : list, optional
            List of dimensions required (e.g., ['length', 'time', 'mass', 'temperature']).
            If None, uses the standard 4-dimension set.

        Returns
        -------
        dict
            Validation result containing:
            - 'status': 'complete', 'under_determined', or 'no_reference_quantities'
            - 'missing_dimensions': List of missing dimensions (if any)
            - 'suggestions': List of suggested reference quantities to add
            - 'derivable_dimensions': List of dimensions that can be derived
            - 'analysis': Human-readable analysis string

        Examples
        --------
        >>> # Under-determined system
        >>> model.set_reference_quantities(mantle_depth=2900*uw.units.km)
        >>> result = model.validate_dimensional_completeness()
        >>> result['status']  # 'under_determined'
        >>> result['missing_dimensions']  # ['time', 'mass', 'temperature']

        >>> # Complete system
        >>> model.set_reference_quantities(
        ...     mantle_depth=2900*uw.units.km,
        ...     plate_velocity=5*uw.units.cm/uw.units.year,
        ...     mantle_viscosity=1e21*uw.units.Pa*uw.units.s,
        ...     mantle_temperature=1500*uw.units.K
        ... )
        >>> result = model.validate_dimensional_completeness()
        >>> result['status']  # 'complete'
        """
        if required_dimensions is None:
            required_dimensions = ["length", "time", "mass", "temperature"]

        ref_qty = self.get_reference_quantities()
        if not ref_qty:
            return {
                "status": "no_reference_quantities",
                "missing_dimensions": required_dimensions,
                "suggestions": self._suggest_reference_quantities(required_dimensions),
                "derivable_dimensions": [],
                "analysis": "No reference quantities set. Please add reference quantities to enable dimensional analysis.",
            }

        # Get what dimensions we can actually derive
        scales = self.get_fundamental_scales()
        derivable_dimensions = list(scales.keys())

        # Find missing dimensions
        missing_dimensions = [dim for dim in required_dimensions if dim not in derivable_dimensions]

        if not missing_dimensions:
            status = "complete"
            analysis = f"✅ Dimensional system is complete. Can derive scales for: {', '.join(derivable_dimensions)}"
            suggestions = []
        else:
            status = "under_determined"
            analysis = (
                f"⚠️ System is under-determined. "
                f"Can derive: {', '.join(derivable_dimensions)}. "
                f"Missing: {', '.join(missing_dimensions)}"
            )
            suggestions = self._suggest_reference_quantities(missing_dimensions)

        return {
            "status": status,
            "missing_dimensions": missing_dimensions,
            "suggestions": suggestions,
            "derivable_dimensions": derivable_dimensions,
            "analysis": analysis,
        }

    def _suggest_reference_quantities(self, missing_dimensions) -> list:
        """
        Suggest specific reference quantities to complete missing dimensions.

        Parameters
        ----------
        missing_dimensions : list
            List of dimension names that are missing

        Returns
        -------
        list
            List of suggestion strings for each missing dimension
        """
        suggestions = {
            "length": [
                "Add a length scale: domain_size=1000*uw.units.km",
                "Or characteristic_length=100*uw.units.m",
                "Or layer_thickness=50*uw.units.km",
            ],
            "time": [
                "Add a time scale: characteristic_time=1*uw.units.Myr",
                "Or add velocity: plate_velocity=5*uw.units.cm/uw.units.year (with length scale)",
                "Or process_timescale=1000*uw.units.year",
            ],
            "mass": [
                "Add mass-related quantity: density=3300*uw.units.kg/uw.units.m**3",
                "Or viscosity: viscosity=1e21*uw.units.Pa*uw.units.s (with length & time)",
                "Or stress: stress=100*uw.units.MPa",
                "Or characteristic_mass=1e24*uw.units.kg",
            ],
            "temperature": [
                "Add temperature scale: characteristic_temperature=1500*uw.units.K",
                "Or temperature_difference=1000*uw.units.K",
                "Or melting_temperature=1600*uw.units.K",
            ],
            "current": [
                "Add electrical quantity: conductivity=1e-3*uw.units.S/uw.units.m",
                "Or current_density=1*uw.units.A/uw.units.m**2",
                "Or magnetic_field=1e-4*uw.units.T (with mass, length, time)",
            ],
            "substance": [
                "Add chemical quantity: concentration=1*uw.units.mol/uw.units.L",
                "Or molar_mass=0.1*uw.units.kg/uw.units.mol",
                "Or reaction_rate=1e-6*uw.units.mol/(uw.units.m**3*uw.units.s)",
            ],
            "luminosity": [
                "Add light quantity: luminous_flux=1000*uw.units.lm",
                "Or illuminance=500*uw.units.lx",
                "Note: Luminosity rarely needed for geophysical problems",
            ],
        }

        result = []
        for dimension in missing_dimensions:
            if dimension in suggestions:
                dim_suggestions = suggestions[dimension]
                result.append(f"For {dimension} dimension:")
                result.extend([f"  - {suggestion}" for suggestion in dim_suggestions])
            else:
                result.append(f"For {dimension} dimension: Add a quantity with {dimension} units")

        return result

    def _handle_conversion_failure(self, qty, qty_dimensionality):
        """
        Handle conversion failure with diagnostic error messages and suggestions.

        Parameters
        ----------
        qty : pint.Quantity
            The quantity that failed to convert
        qty_dimensionality : pint.util.UnitsContainer
            The dimensionality of the failed quantity

        Returns
        -------
        UWQuantity
            Dimensionless quantity with original magnitude (fallback)

        Raises
        ------
        ValueError
            With diagnostic information when strict error handling is enabled
        """
        from .function import quantity as create_quantity

        # Analyze what dimensions are needed vs. available
        needed_dimensions = set()
        if hasattr(qty_dimensionality, "_d"):
            for base_dim in qty_dimensionality._d.keys():
                # Convert Pint internal dimension to our naming
                if base_dim == "[length]":
                    needed_dimensions.add("length")
                elif base_dim == "[time]":
                    needed_dimensions.add("time")
                elif base_dim == "[mass]":
                    needed_dimensions.add("mass")
                elif base_dim == "[temperature]":
                    needed_dimensions.add("temperature")
                elif base_dim == "[current]":
                    needed_dimensions.add("current")
                elif base_dim == "[substance]":
                    needed_dimensions.add("substance")
                elif base_dim == "[luminosity]":
                    needed_dimensions.add("luminosity")

        # Get validation results
        validation = self.validate_dimensional_completeness(list(needed_dimensions))

        # Build diagnostic message
        missing_dims = validation.get("missing_dimensions", [])
        if missing_dims:
            error_msg = (
                f"Cannot convert {qty} to model units. "
                f"Missing fundamental scales for: {', '.join(missing_dims)}.\n\n"
                f"The quantity has dimensionality {qty_dimensionality} which requires "
                f"scales for: {', '.join(needed_dimensions)}.\n"
                f"Currently available: {', '.join(validation.get('derivable_dimensions', []))}.\n\n"
                f"Suggestions:\n" + "\n".join(validation.get("suggestions", []))
            )

            # For now, issue a warning instead of raising an error for backward compatibility
            import warnings

            warnings.warn(
                f"Dimensional analysis incomplete: {error_msg}\n"
                f"Returning dimensionless quantity with original magnitude {qty.magnitude}.",
                UserWarning,
                stacklevel=3,
            )

        # Return dimensionless fallback
        return create_quantity(float(qty.magnitude))

    def set_scaling_mode(self, mode="exact"):
        """
        Set the scaling mode for fundamental scales.

        Parameters
        ----------
        mode : {'exact', 'readable'}
            Scaling mode to use:
            - 'exact': Reference quantities scale to exactly 1.0 (default)
            - 'readable': Reference quantities scale to O(1) with nice round numbers

        Examples
        --------
        >>> # Default exact mode: reference quantities become exactly 1.0
        >>> model.set_scaling_mode('exact')
        >>> model.set_reference_quantities(mantle_depth=2900*uw.units.km)
        >>> model.to_model_units(2900*uw.units.km)  # → UWQuantity(1.0, 'model_length_units')

        >>> # Readable mode: reference quantities become O(1) with nice scales
        >>> model.set_scaling_mode('readable')
        >>> model.set_reference_quantities(mantle_depth=2900*uw.units.km)
        >>> model.to_model_units(2900*uw.units.km)  # → UWQuantity(2.9, 'model_length_units')
        >>> # Internal scale becomes 1000 km instead of 2900 km
        """
        if mode not in ["exact", "readable"]:
            raise ValueError(f"Scaling mode must be 'exact' or 'readable', got '{mode}'")

        self.metadata["scaling_mode"] = mode

        # Clear any cached scalings to force recomputation with new mode
        if "derived_scalings" in self.metadata:
            del self.metadata["derived_scalings"]

    def get_scaling_mode(self) -> str:
        """
        Get the current scaling mode.

        Returns
        -------
        str
            Current scaling mode: 'exact' or 'readable'
        """
        return self.metadata.get("scaling_mode", "exact")

    def _optimize_scales_for_readability(self, scalings):
        """
        Optimize scales to use nice round numbers while keeping reference quantities O(1).

        Parameters
        ----------
        scalings : dict
            Dictionary of fundamental scalings from derive_fundamental_scalings()

        Returns
        -------
        dict
            Optimized scalings with nice round numbers
        """
        optimized = {}

        for dim_name, scale_qty in scalings.items():
            if hasattr(scale_qty, "magnitude") and hasattr(scale_qty, "units"):
                # Find nearest "nice" scale
                nice_magnitude = self._find_nice_scale(scale_qty.magnitude)

                # Import units backend to create new quantity
                try:
                    from .scaling import units as u

                    nice_scale = u.Quantity(nice_magnitude, str(scale_qty.units))
                    optimized[dim_name] = nice_scale
                except:
                    # Fallback to original scale if optimization fails
                    optimized[dim_name] = scale_qty
            else:
                # Non-standard scale format, keep as-is
                optimized[dim_name] = scale_qty

        return optimized

    def _find_nice_scale(self, value):
        """
        Find nearest 'nice' number (powers of 10 times 1, 2, or 5).

        Parameters
        ----------
        value : float
            Original scale value

        Returns
        -------
        float
            Nearest nice scale value

        Examples
        --------
        >>> model._find_nice_scale(2900)   # → 1000 or 5000
        >>> model._find_nice_scale(0.38)   # → 0.5 or 0.2
        >>> model._find_nice_scale(15.7)   # → 10 or 20
        """
        import math

        if value == 0:
            return value

        # Get the order of magnitude
        log_val = math.log10(abs(value))
        power = math.floor(log_val)
        mantissa = 10 ** (log_val - power)

        # Choose from nice mantissas: 1, 2, 5
        nice_mantissas = [1, 2, 5, 10]  # Include 10 to handle edge cases

        # Find the closest nice mantissa
        best_mantissa = min(nice_mantissas, key=lambda x: abs(x - mantissa))

        # Handle the case where best choice is 10 (bump to next power)
        if best_mantissa == 10:
            best_mantissa = 1
            power += 1

        nice_value = best_mantissa * (10**power)

        # Preserve the sign
        return nice_value if value >= 0 else -nice_value

    def _detect_scaling_conflicts(self, ref_qty):
        """
        Detect conflicts in over-determined dimensional systems.

        Parameters
        ----------
        ref_qty : dict
            Reference quantities dictionary

        Returns
        -------
        dict
            Dictionary with keys:
            - 'has_conflicts': bool indicating if conflicts were found
            - 'conflicts': list of conflict descriptions
            - 'resolutions': list of suggested resolutions
            - 'redundant_quantities': list of quantity names that could be removed
        """
        # Import units (Pint) for dimensional analysis
        from .scaling import units as u

        conflicts = []
        resolutions = []
        redundant_quantities = []

        # Build a map of what dimensions each quantity provides
        quantity_dimensions = {}
        dimension_providers = {}

        for name, info in ref_qty.items():
            try:
                qty = u.Quantity(info["magnitude"], info["units"])
                dimensionality = qty.dimensionality
                quantity_dimensions[name] = dimensionality

                # Track which quantities can provide each base dimension
                if dimensionality == u.kelvin.dimensionality:
                    dimension_providers.setdefault("[temperature]", []).append(name)
                elif dimensionality == u.meter.dimensionality:
                    dimension_providers.setdefault("[length]", []).append(name)
                elif dimensionality == u.second.dimensionality:
                    dimension_providers.setdefault("[time]", []).append(name)
                elif dimensionality == u.kilogram.dimensionality:
                    dimension_providers.setdefault("[mass]", []).append(name)
                elif dimensionality == u.ampere.dimensionality:
                    dimension_providers.setdefault("[current]", []).append(name)
                elif dimensionality == u.mole.dimensionality:
                    dimension_providers.setdefault("[substance]", []).append(name)
                elif dimensionality == u.candela.dimensionality:
                    dimension_providers.setdefault("[luminosity]", []).append(name)

            except Exception:
                continue

        # Check for direct conflicts (multiple quantities of same dimension)
        for dimension, providers in dimension_providers.items():
            if len(providers) > 1:
                conflicts.append(
                    f"Multiple {dimension.strip('[]')} scales provided: {', '.join(providers)}"
                )
                resolutions.append(f"Remove all but one of: {', '.join(providers)}")
                redundant_quantities.extend(providers[1:])  # Keep first, mark others as redundant

        # Check for composite conflicts (e.g., length + time + velocity)
        # Look for velocity conflicts
        velocity_quantities = []
        length_quantities = []
        time_quantities = []

        for name, dimensionality in quantity_dimensions.items():
            if dimensionality == (u.meter / u.second).dimensionality:
                velocity_quantities.append(name)
            elif dimensionality == u.meter.dimensionality:
                length_quantities.append(name)
            elif dimensionality == u.second.dimensionality:
                time_quantities.append(name)

        # If we have length, time, AND velocity, that's over-determined
        if length_quantities and time_quantities and velocity_quantities:
            conflicts.append(
                f"Over-determined length/time/velocity system: length ({', '.join(length_quantities)}), "
                f"time ({', '.join(time_quantities)}), velocity ({', '.join(velocity_quantities)}). "
                f"Since velocity = length/time, providing all three over-determines the system."
            )
            resolutions.append(
                "Remove one of the three categories (length, time, or velocity) and let it be derived automatically."
            )
            # Suggest removing velocity as it's usually the most convenient to derive
            redundant_quantities.extend(velocity_quantities)

        # Check for viscosity conflicts (mass + length + time + viscosity)
        viscosity_quantities = []
        mass_quantities = []

        for name, dimensionality in quantity_dimensions.items():
            if dimensionality == (u.pascal * u.second).dimensionality:
                viscosity_quantities.append(name)
            elif dimensionality == u.kilogram.dimensionality:
                mass_quantities.append(name)

        if mass_quantities and length_quantities and time_quantities and viscosity_quantities:
            conflicts.append(
                f"Over-determined mass/viscosity system: mass ({', '.join(mass_quantities)}), "
                f"viscosity ({', '.join(viscosity_quantities)}), plus length and time scales. "
                f"Since viscosity involves mass/length/time, providing all over-determines the system."
            )
            resolutions.append(
                "Remove either the direct mass scale or the viscosity, and let mass be derived automatically."
            )
            # Suggest removing direct mass as viscosity derivation is more common in geophysics
            redundant_quantities.extend(mass_quantities)

        return {
            "has_conflicts": len(conflicts) > 0,
            "conflicts": conflicts,
            "resolutions": resolutions,
            "redundant_quantities": list(set(redundant_quantities)),  # Remove duplicates
        }

    def show_optimal_units(self):
        """
        Display the optimal units implied by this model's reference quantities.

        Shows fundamental scalings (length, time, mass, temperature) derived from
        reference quantities and suggests optimal units for various physical quantities.
        """
        scalings = self.derive_fundamental_scalings()

        if not scalings:
            try:
                from IPython.display import Markdown, display

                display(
                    Markdown(
                        "⚠️ **No reference quantities set**\n\nSet reference quantities first to see optimal units."
                    )
                )
            except ImportError:
                import underworld3 as uw

                uw.pprint(
                    "No reference quantities set. Use model.set_reference_quantities() first."
                )
            return

        try:
            from IPython.display import Markdown, display

            content = [f"## Optimal Units for Model: {self.name}"]
            content.append("*Derived from your reference quantities*")

            # Show fundamental scalings
            content.append("\n### Fundamental Scalings")
            derivation_info = self.metadata.get("derived_scalings", {}).get("derivation_info", {})

            fundamental_order = ["[length]", "[time]", "[mass]", "[temperature]"]
            for dim in fundamental_order:
                if dim in scalings:
                    value = scalings[dim]
                    source = derivation_info.get(dim, "direct")
                    content.append(f"- **{dim.strip('[]').title()}**: `{value}` _{source}_")

            # Derive optimal units for common quantities
            content.append("\n### Recommended Units for This Problem")
            content.append("*Designed to make your characteristic scales close to 1*")

            recommendations = []

            # Helper function to find optimal scale factor
            def find_optimal_scale_factor(quantity, base_unit_name, target_range=(1, 10)):
                """Find scale factor that brings quantity magnitude into target range."""
                try:
                    # Convert to base unit first
                    in_base = quantity.to(base_unit_name)
                    magnitude = in_base.magnitude

                    # Find power of 10 that brings magnitude into target range
                    import math

                    if magnitude == 0:
                        return 1, base_unit_name, magnitude

                    log_mag = math.log10(abs(magnitude))

                    # Find the power of 10 that brings us into target range
                    target_log = math.log10(target_range[0])  # Aim for lower end of range
                    power_adjustment = math.floor(log_mag - target_log)

                    scale_factor = 10**power_adjustment
                    scaled_magnitude = magnitude / scale_factor

                    # Format the optimal unit
                    if scale_factor == 1:
                        optimal_unit = base_unit_name
                    elif scale_factor == 1000:
                        # Common case: 1000*km becomes "1000*km"
                        optimal_unit = f"1000*{base_unit_name}"
                    elif scale_factor == 1e6:
                        optimal_unit = f"1e6*{base_unit_name}"
                    elif scale_factor == 0.01:
                        optimal_unit = f"0.01*{base_unit_name}"
                    else:
                        optimal_unit = f"{scale_factor}*{base_unit_name}"

                    return scale_factor, optimal_unit, scaled_magnitude
                except:
                    return 1, base_unit_name, quantity.magnitude

            # Length-based quantities with optimal scaling
            if "[length]" in scalings:
                length_scale = scalings["[length]"]
                scale_factor, optimal_unit, scaled_mag = find_optimal_scale_factor(
                    length_scale, "km"
                )

                recommendations.append(
                    (
                        "**Length/Distance**",
                        f"`{optimal_unit}`",
                        f"Your scale: {length_scale} → {scaled_mag:.1f} in optimal units",
                    )
                )

                # Show what this means for mesh dimensions
                mesh_example = f"*Mesh coordinates: 0 to {scaled_mag:.1f} (instead of 0 to {length_scale.to('km').magnitude:.0f} km)*"
                recommendations.append(("", "", mesh_example))

            # Time-based quantities with optimal scaling
            if "[time]" in scalings:
                time_scale = scalings["[time]"]
                # Try different time units to find best scaling
                try:
                    time_years = time_scale.to("year")
                    if time_years.magnitude >= 1000:
                        # Use Ma (million years) for geological time
                        scale_factor, optimal_unit, scaled_mag = find_optimal_scale_factor(
                            time_years, "Ma"
                        )
                        recommendations.append(
                            (
                                "**Time**",
                                f"`{optimal_unit}`",
                                f"Your scale: {time_scale} → {scaled_mag:.1f} Ma",
                            )
                        )
                    else:
                        scale_factor, optimal_unit, scaled_mag = find_optimal_scale_factor(
                            time_years, "year"
                        )
                        recommendations.append(
                            (
                                "**Time**",
                                f"`{optimal_unit}`",
                                f"Your scale: {time_scale} → {scaled_mag:.1f} years",
                            )
                        )
                except:
                    # Fallback to seconds
                    scale_factor, optimal_unit, scaled_mag = find_optimal_scale_factor(
                        time_scale, "s"
                    )
                    recommendations.append(
                        (
                            "**Time**",
                            f"`{optimal_unit}`",
                            f"Your scale: {time_scale} → {scaled_mag:.1f} seconds",
                        )
                    )

            # Velocity with optimal scaling
            if "[length]" in scalings and "[time]" in scalings:
                vel_scale = scalings["[length]"] / scalings["[time]"]
                try:
                    vel_cm_year = vel_scale.to("cm/year")
                    scale_factor, optimal_unit, scaled_mag = find_optimal_scale_factor(
                        vel_cm_year, "cm/year"
                    )
                    recommendations.append(
                        (
                            "**Velocity**",
                            f"`{optimal_unit}`",
                            f"Your scale: {vel_scale.to('cm/year'):.2f} cm/year → {scaled_mag:.1f} in optimal units",
                        )
                    )
                except:
                    # Fallback to m/s
                    vel_ms = vel_scale.to("m/s")
                    scale_factor, optimal_unit, scaled_mag = find_optimal_scale_factor(
                        vel_ms, "m/s"
                    )
                    recommendations.append(
                        (
                            "**Velocity**",
                            f"`{optimal_unit}`",
                            f"Your scale: {vel_ms:.2e} m/s → {scaled_mag:.1f} in optimal units",
                        )
                    )

            # Temperature (usually doesn't need scaling, but check)
            if "[temperature]" in scalings:
                temp_scale = scalings["[temperature]"]
                temp_k = temp_scale.to("K")
                if 100 <= temp_k.magnitude <= 10000:  # Reasonable range, no scaling needed
                    recommendations.append(
                        ("**Temperature**", "`K`", f"Your scale: {temp_k:.0f} (good as-is)")
                    )
                else:
                    scale_factor, optimal_unit, scaled_mag = find_optimal_scale_factor(temp_k, "K")
                    recommendations.append(
                        (
                            "**Temperature**",
                            f"`{optimal_unit}`",
                            f"Your scale: {temp_k:.0f} K → {scaled_mag:.1f} in optimal units",
                        )
                    )

            # Pressure/Stress with optimal scaling
            if "[mass]" in scalings and "[length]" in scalings and "[time]" in scalings:
                pressure_scale = scalings["[mass]"] / (
                    scalings["[length]"] * scalings["[time]"] ** 2
                )
                pressure_pa = pressure_scale.to("Pa")

                # Try GPa first for geological problems
                if pressure_pa.magnitude >= 1e6:
                    pressure_gpa = pressure_pa.to("GPa")
                    scale_factor, optimal_unit, scaled_mag = find_optimal_scale_factor(
                        pressure_gpa, "GPa"
                    )
                    recommendations.append(
                        (
                            "**Pressure/Stress**",
                            f"`{optimal_unit}`",
                            f"Your scale: {pressure_pa:.2e} Pa → {scaled_mag:.1f} GPa",
                        )
                    )
                else:
                    scale_factor, optimal_unit, scaled_mag = find_optimal_scale_factor(
                        pressure_pa, "Pa"
                    )
                    recommendations.append(
                        (
                            "**Pressure/Stress**",
                            f"`{optimal_unit}`",
                            f"Your scale: {pressure_pa:.2e} Pa → {scaled_mag:.1f} in optimal units",
                        )
                    )

            # Viscosity with optimal scaling
            if "[mass]" in scalings and "[length]" in scalings and "[time]" in scalings:
                visc_scale = scalings["[mass]"] / (scalings["[length]"] * scalings["[time]"])
                visc_pas = visc_scale.to("Pa*s")
                scale_factor, optimal_unit, scaled_mag = find_optimal_scale_factor(visc_pas, "Pa*s")
                recommendations.append(
                    (
                        "**Viscosity**",
                        f"`{optimal_unit}`",
                        f"Your scale: {visc_pas:.2e} Pa*s → {scaled_mag:.1f} in optimal units",
                    )
                )

            for quantity, unit, scale_info in recommendations:
                content.append(f"- {quantity}: {unit} _{scale_info}_")

            content.append(f"\n### Usage Example with Optimal Scaling")
            content.append("```python")
            content.append("# Create mesh with order-1 dimensions using optimal units:")

            # Find length and time recommendations for the example
            length_rec = None
            time_rec = None
            for quantity, unit, scale_info in recommendations:
                if "Length" in quantity:
                    length_rec = (unit.strip("`"), scale_info)
                elif "Time" in quantity:
                    time_rec = (unit.strip("`"), scale_info)

            if length_rec:
                optimal_length_unit, length_info = length_rec
                # Extract the scaled magnitude from the info
                if "→" in length_info:
                    scaled_mag = length_info.split("→")[1].split()[0]
                    content.append(
                        f"# With {optimal_length_unit}, your domain becomes {scaled_mag}"
                    )
                    content.append("mesh = uw.meshing.UnstructuredSimplexBox(")
                    content.append("    minCoords=(0.0, 0.0),")
                    content.append(
                        f"    maxCoords=({scaled_mag}, {scaled_mag}),  # Order-1 dimensions!"
                    )
                    content.append("    cellSize=0.1,  # Natural resolution")
                    content.append("    qdegree=2")
                    content.append(")")
                    content.append("")

            content.append("# Create variables with optimal units:")
            if recommendations:
                shown_count = 0
                for quantity, unit, scale_info in recommendations:
                    if quantity and "**" in quantity and shown_count < 3:
                        clean_quantity = quantity.replace("**", "").replace("*", "").lower()
                        clean_unit = unit.strip("`")
                        if clean_quantity == "length/distance":
                            content.append(
                                f'position = uw.discretisation.MeshVariable("pos", mesh, 2, units="{clean_unit}")'
                            )
                        elif clean_quantity == "velocity":
                            content.append(
                                f'velocity = uw.discretisation.MeshVariable("v", mesh, 2, units="{clean_unit}")'
                            )
                        elif clean_quantity == "temperature":
                            content.append(
                                f'temperature = uw.discretisation.MeshVariable("T", mesh, 1, units="{clean_unit}")'
                            )
                        shown_count += 1

            content.append("")
            content.append("# Initialize with natural order-1 values:")
            content.append("# No more awkward large numbers!")
            content.append("```")

            # Add explanation of benefits
            content.append(f"\n### Why This Scaling Matters")
            content.append("- **Order-1 mesh coordinates**: Easy to understand and work with")
            content.append("- **Natural numerical values**: Better for visualization and debugging")
            content.append("- **Optimal conditioning**: Better for solvers and numerical stability")
            content.append(
                "- **Clear physical intuition**: Dimensionless numbers close to 1 are easier to interpret"
            )

            display(Markdown("\n".join(content)))

        except ImportError:
            # Fallback for non-Jupyter environments
            import underworld3 as uw

            uw.pprint(f"Optimal Units for Model: {self.name}")
            uw.pprint("=" * 50)

            uw.pprint("Fundamental Scalings:")
            derivation_info = self.metadata.get("derived_scalings", {}).get("derivation_info", {})
            for dim in ["[length]", "[time]", "[mass]", "[temperature]"]:
                if dim in scalings:
                    value = scalings[dim]
                    source = derivation_info.get(dim, "direct")
                    uw.pprint(f"  {dim.strip('[]').title()}: {value} ({source})")

            uw.pprint("\nRecommended units based on your reference quantities:")
            uw.pprint("  Use model.show_optimal_units() in Jupyter for detailed recommendations")

    def scale_to_physical(self, coordinates, dimension="length"):
        """
        Convert dimensionless model coordinates to physical units.

        This method converts model-unit coordinate arrays (where the model domain
        is scaled to ~1.0) back to physical units using the model's fundamental scales.

        Parameters
        ----------
        coordinates : array-like
            Dimensionless coordinate array in model units
        dimension : str, default 'length'
            Fundamental dimension to use for scaling ('length', 'time', 'mass', 'temperature')

        Returns
        -------
        UWQuantity
            Coordinates in physical units with appropriate units

        Examples
        --------
        >>> model.set_reference_quantities(domain_length=1000*uw.units.km, ...)
        >>> mesh = uw.meshing.StructuredQuadBox(minCoords=(-3,-3), maxCoords=(3,3), ...)
        >>> # mesh.points are in model units (dimensionless, domain spans -3 to 3)
        >>> physical_coords = model.scale_to_physical(mesh.points)
        >>> # Result: coordinates in kilometers, spanning -3000 to 3000 km

        Raises
        ------
        ValueError
            If no reference quantities set or dimension not available
        """
        if not hasattr(self, "_pint_registry"):
            raise ValueError(
                "No reference quantities set. Use model.set_reference_quantities() first."
            )

        # Get fundamental scales
        scales = self.get_fundamental_scales()
        if dimension not in scales:
            raise ValueError(
                f"Dimension '{dimension}' not available. Available: {list(scales.keys())}"
            )

        # Get the scale for this dimension
        scale_qty = scales[dimension]

        # Import here to avoid circular imports
        from .function import quantity as create_quantity
        import numpy as np

        # Convert coordinates to numpy array for consistency
        coords = np.asarray(coordinates)

        # Scale: model_coordinates * scale = physical_coordinates
        physical_magnitude = coords * scale_qty.to_base_units().magnitude

        # Create UWQuantity with proper units
        scale_units = str(scale_qty.to_base_units().units)
        return create_quantity(physical_magnitude, units=scale_units)

    def to_model_units(self, quantity):
        """
        Safely coerce any quantity to model units using smart protocol pattern.

        This method is designed to be safe to call repeatedly and handles edge cases:
        1. Does nothing if model has no units (no reference quantities set)
        2. Does nothing if the quantity is already in model units
        3. Does nothing if the quantity is dimensionless
        4. Uses protocol pattern for extensible conversion

        Parameters
        ----------
        quantity : Any
            Quantity to convert (UWQuantity, Pint quantity, numeric, etc.)

        Returns
        -------
        UWQuantity or original quantity
            Converted quantity in model units, or original if no conversion needed
        """
        # 1) Do nothing if there are no units (no reference quantities set)
        if not hasattr(self, "_pint_registry"):
            return quantity

        # 2) Do nothing if quantity is already in model units
        # Check if it's a UWQuantity with model_units=True flag
        if hasattr(quantity, "_is_model_units") and getattr(quantity, "_is_model_units", False):
            return quantity

        # 3) Early check for dimensionless quantities - do nothing
        try:
            # Quick dimensionality check without full conversion
            if hasattr(quantity, "dimensionality"):
                dim_dict = dict(quantity.dimensionality)
                if not dim_dict:  # Empty = dimensionless
                    return quantity
            elif hasattr(quantity, "_has_pint_qty") and quantity._has_pint_qty:
                if hasattr(quantity, "_pint_qty"):
                    dim_dict = dict(quantity._pint_qty.dimensionality)
                    if not dim_dict:  # Empty = dimensionless
                        return quantity
        except Exception:
            pass  # Continue with full conversion attempt

        # Protocol pattern: Try hidden method first
        if hasattr(quantity, "_to_model_units_"):
            try:
                result = quantity._to_model_units_(self)
                if result is not None:
                    return result
                # If None returned, fall through to general approach
            except Exception as e:
                # If hidden method fails, fall through to general approach
                pass

        # General approach for any object
        result = self._convert_to_model_units_general(quantity)

        # If conversion failed (returns None), return original quantity
        if result is None:
            return quantity

        return result

    def _convert_to_model_units_general(self, quantity):
        """
        Convert any quantity to model units using Pint's native conversion.

        Returns None for dimensionless quantities gracefully.
        """
        from .function import quantity as create_quantity

        # NEW APPROACH: Use Pint's native .to() method instead of manual dimensional analysis
        # This avoids double-scaling issues and leverages Pint's unit conversion engine

        # IMPORTANT: The source quantity might be in a different Pint registry!
        # We need to reconstruct it in the MODEL's registry before converting.

        # First get magnitude and units from the input
        if (
            hasattr(quantity, "_pint_qty")
            and hasattr(quantity, "_has_pint_qty")
            and quantity._has_pint_qty
        ):
            source_magnitude = quantity._pint_qty.magnitude
            source_units = str(quantity._pint_qty.units)
        elif hasattr(quantity, "to_base_units") and hasattr(quantity, "magnitude"):
            # It's a bare Pint quantity
            source_magnitude = quantity.magnitude
            source_units = str(quantity.units)
        else:
            # Not a Pint quantity, can't convert
            return None

        # Reconstruct quantity in MODEL's registry
        try:
            source_unit_in_model_registry = self._pint_registry.parse_expression(source_units)
            pint_qty = source_magnitude * source_unit_in_model_registry
        except Exception as e:
            return None

        # Convert input to base SI units for dimension analysis if possible
        if hasattr(quantity, "to_base_units"):
            si_qty = quantity.to_base_units()
        else:
            si_qty = quantity

        # Check if dimensionless first (early return with None)
        try:
            # Get dimensionality using robust approach
            if (
                hasattr(si_qty, "_has_pint_qty")
                and si_qty._has_pint_qty
                and hasattr(si_qty, "_pint_qty")
            ):
                dimensionality = si_qty._pint_qty.dimensionality
                magnitude = si_qty._pint_qty.magnitude
            elif hasattr(si_qty, "dimensionality") and si_qty.dimensionality is not None:
                dimensionality = si_qty.dimensionality
                # For Pint quantities, use .magnitude directly (don't try float conversion)
                if hasattr(si_qty, "magnitude"):
                    magnitude = si_qty.magnitude
                elif hasattr(si_qty, "value"):
                    magnitude = si_qty.value
                else:
                    magnitude = float(si_qty)  # Only as last resort
            else:
                # Assume it's a plain number (dimensionless)
                return None

            # Check if dimensionless
            dim_dict = dict(dimensionality)
            if not dim_dict:  # Empty dimensionality dict = dimensionless
                return None

        except Exception as e:
            # If we can't get dimensionality, assume dimensionless
            return None

        # NEW APPROACH: Use Pint's native conversion
        try:
            # Build model unit expression from dimensional analysis
            model_units_parts = []

            for base_dim, power in dim_dict.items():
                dim_name = str(base_dim).strip("[]")

                if dim_name in self._model_constants:
                    const_info = self._model_constants[dim_name]
                    const_name = const_info["constant_name"]

                    # Build unit expression for Pint
                    if power == 1:
                        model_units_parts.append(const_name)
                    elif power == -1:
                        model_units_parts.append(f"{const_name}**-1")
                    else:
                        model_units_parts.append(f"{const_name}**{power}")
                else:
                    # Missing fundamental dimension - cannot convert
                    raise ValueError(f"Missing fundamental dimension: {dim_name}")

            # Construct model unit string
            if model_units_parts:
                model_units = "*".join(model_units_parts)

                # Use Pint's native .to() method - this handles the scaling correctly!
                # Use getattr to get the UNIT, not parse_expression which returns a QUANTITY
                target_unit = getattr(self._pint_registry, model_units)

                converted_pint = pint_qty.to(target_unit)

                # Create UWQuantity from the Pint result using _from_pint()
                # This preserves the Pint quantity without reconstructing it
                from .function.quantities import UWQuantity

                # Convert model units to UNCANCELLED compact SI prefix units
                # E.g., density: kg/m³ → Yg/Mm³ (not cancelled to kg/m³)
                try:
                    # Build compact unit expression from dimensional analysis
                    # This keeps the structure (length**-3 * mass) but uses compact SI
                    compact_parts = []

                    for base_dim, power in dim_dict.items():
                        dim_name = str(base_dim).strip("[]")

                        if dim_name in self._model_constants:
                            const_info = self._model_constants[dim_name]
                            const_name = const_info["constant_name"]

                            # Get the constant as a Pint quantity (1.0 * constant)
                            const_qty = 1.0 * getattr(self._pint_registry, const_name)

                            # Convert to BASE SI units first, then to compact form
                            # This converts custom constants like _1p00E21_kg to standard SI like Yg
                            base_const = const_qty.to_base_units()
                            compact_const = base_const.to_compact()
                            compact_unit_str = str(compact_const.units)

                            # Build unit expression part with power
                            if power == 1:
                                compact_parts.append(compact_unit_str)
                            elif power == -1:
                                compact_parts.append(f"({compact_unit_str})**-1")
                            else:
                                compact_parts.append(f"({compact_unit_str})**{power}")

                    # Build compound unit string (e.g., "Yg * Mm**-3")
                    if compact_parts:
                        compact_units_str = " * ".join(compact_parts)

                        # Parse compact unit in STANDARD Pint registry (not model registry)
                        # This ensures the result has no custom constants
                        from underworld3.scaling import units as standard_ureg

                        compact_target = standard_ureg.parse_expression(compact_units_str)

                        # Create new quantity with magnitude from model units and compact units
                        # No conversion needed - the scaling is already in the magnitude
                        magnitude = converted_pint.magnitude
                        result_pint = magnitude * compact_target

                        # Create UWQuantity with compact units (no model registry)
                        result = UWQuantity._from_pint(result_pint, model_registry=None)
                    else:
                        # Fallback: no dimensional parts (shouldn't happen)
                        result = UWQuantity._from_pint(
                            converted_pint, model_registry=self._pint_registry
                        )

                except Exception as e:
                    # If compact conversion fails, fall back to model units
                    result = UWQuantity._from_pint(
                        converted_pint, model_registry=self._pint_registry
                    )

                # Mark as model units and attach model instance
                result._is_model_units = True
                result._model_instance = self

                return result
            else:
                # Dimensionless quantity (shouldn't reach here due to early check, but handle gracefully)
                return None

        except Exception as e:
            # Any conversion failure - return None gracefully
            import traceback

            traceback.print_exc()
            return None

    def has_units_active(self):
        """
        Check if the units system is active (reference quantities have been set).

        Returns
        -------
        bool
            True if reference quantities have been set, False otherwise.
        """
        return hasattr(self, "_pint_registry") and hasattr(self, "_reference_quantities") and bool(self._reference_quantities)

    def to_model_magnitude(self, quantity, expected_dimension=None):
        """
        Convert quantity to model units and extract numerical magnitude.

        .. deprecated::
            This method is deprecated. Use ``uw.scaling.non_dimensionalise()`` instead
            for consistent unit conversion across the codebase. The global scaling
            function ensures all conversions use the same COEFFICIENTS dictionary
            that is synchronized with model reference quantities.

        This is a convenience method that combines to_model_units() with magnitude
        extraction for internal use. It handles the common pattern of converting
        user inputs (which may have units) to raw numerical values in model units
        for internal computations.

        Parameters
        ----------
        quantity : Any
            Quantity to convert (UWQuantity, Pint quantity, numeric, tuple, etc.)
        expected_dimension : str, optional
            Expected dimension like '[length]', '[time]', etc. If provided and
            the quantity is a plain number when units are active, a warning is
            issued to alert the user that they may have forgotten units.
            Common values: '[length]', '[time]', '[temperature]', '[mass]'

        Returns
        -------
        float, int, or array-like
            Raw numerical magnitude in model units (dimensionless)

        Examples
        --------
        >>> model.set_reference_quantities(length_scale=1000*uw.units.km)
        >>> coords_physical = [100*uw.units.km, 200*uw.units.km]
        >>> coords_model = model.to_model_magnitude(coords_physical)
        >>> coords_model
        [0.1, 0.2]  # In model units (dimensionless)

        >>> # Also works with plain numbers (pass-through)
        >>> model.to_model_magnitude([0.1, 0.2])
        [0.1, 0.2]

        >>> # With expected_dimension, warns on plain numbers when units active
        >>> model.to_model_magnitude(6370, expected_dimension='[length]')
        UserWarning: Plain number 6370 passed for [length] parameter when units
        are active. If you intended physical units, use uw.quantity(6370, 'km').
        Value is being interpreted as 6370 model units.

        >>> # Works with time
        >>> dt_physical = 1000 * uw.units.year
        >>> dt_model = model.to_model_magnitude(dt_physical)

        Notes
        -----
        This method is intended for internal use at API boundaries where user
        inputs need to be converted to model units for computations. The conversion
        respects dimensional analysis and reference quantities.

        When `expected_dimension` is provided, this acts as a "gatekeeper" to catch
        potential bugs where users forget to attach units to their values.
        """
        import numpy as np
        import warnings
        import sympy
        from .function.expressions import UWexpression

        # TODO: DEPRECATED - Use uw.scaling.non_dimensionalise() instead
        # This function uses a separate code path from the global scaling system
        # and should be phased out in favor of the canonical scaling function.
        warnings.warn(
            "model.to_model_magnitude() is deprecated. "
            "Use uw.scaling.non_dimensionalise() instead for consistent unit conversion.",
            DeprecationWarning,
            stacklevel=2
        )

        # Handle tuples/lists recursively (for coordinate inputs)
        if isinstance(quantity, (list, tuple)):
            converted = [self.to_model_magnitude(q, expected_dimension) for q in quantity]
            return type(quantity)(converted)

        # Handle UWexpression objects - use .data property for non-dimensional value
        if isinstance(quantity, UWexpression):
            if hasattr(quantity, 'data'):
                return float(quantity.data)
            # Fallback: try to evaluate the expression
            return float(quantity.value) if hasattr(quantity, 'value') else float(quantity)

        # Handle SymPy expressions containing UWexpression atoms
        # This catches cases like: outer_radius - inner_radius (which returns sympy.Add)
        if isinstance(quantity, sympy.Basic) and not isinstance(quantity, sympy.Number):
            # Find all UWexpression atoms and substitute their .data values
            atoms = quantity.atoms()
            substitutions = {}
            for atom in atoms:
                if isinstance(atom, UWexpression):
                    if hasattr(atom, 'data'):
                        substitutions[atom] = atom.data
                    elif hasattr(atom, 'value'):
                        substitutions[atom] = atom.value

            if substitutions:
                # Substitute and evaluate
                result = quantity.subs(substitutions)
                try:
                    return float(result)
                except (TypeError, ValueError):
                    # If still can't convert, pass through for further handling
                    pass

        # Gatekeeper: warn if plain number passed when units are active
        if expected_dimension is not None and self.has_units_active():
            if isinstance(quantity, (int, float)) and not isinstance(quantity, bool):
                warnings.warn(
                    f"Plain number {quantity} passed for {expected_dimension} parameter when units "
                    f"are active. If you intended physical units, use uw.quantity({quantity}, 'unit'). "
                    f"Value is being interpreted as {quantity} model units.",
                    UserWarning,
                    stacklevel=3  # Point to the mesh function caller
                )

        # Convert to model units first
        model_quantity = self.to_model_units(quantity)

        # Extract magnitude
        if hasattr(model_quantity, "_pint_qty"):
            # UWQuantity with Pint backend
            return model_quantity._pint_qty.magnitude
        elif hasattr(model_quantity, "magnitude"):
            # Direct Pint quantity
            return model_quantity.magnitude
        else:
            # Already a plain number or couldn't convert (pass through)
            return model_quantity

    def from_model_magnitude(self, magnitude, dimensions):
        """
        Convert numerical magnitude in model units back to physical quantity.

        .. deprecated::
            This method is deprecated. Use ``uw.scaling.dimensionalise()`` instead
            for consistent unit conversion across the codebase.

        This is the inverse of to_model_magnitude() - it takes a raw numerical value
        in model units and wraps it with appropriate physical units based on the
        dimensional specification.

        Parameters
        ----------
        magnitude : float, int, or array-like
            Numerical value(s) in model units (dimensionless)
        dimensions : str or Pint dimensionality
            Dimensional specification like '[length]', '[time]', '[length]/[time]', etc.
            Can also be a Pint dimensionality object from quantity.dimensionality

        Returns
        -------
        UWQuantity
            Physical quantity with appropriate units based on model reference scales

        Examples
        --------
        >>> model.set_reference_quantities(length_scale=1000*uw.units.km)
        >>> coords_model = np.array([0.1, 0.2])  # Model coordinates
        >>> coords_physical = model.from_model_magnitude(coords_model, '[length]')
        >>> coords_physical
        [100, 200] km  # Back to physical units

        >>> # Works with composite dimensions
        >>> velocity_model = 1.0  # Model velocity magnitude
        >>> velocity_physical = model.from_model_magnitude(velocity_model, '[length]/[time]')

        >>> # If no reference quantities, returns SI base units
        >>> model_no_refs = uw.Model()
        >>> result = model_no_refs.from_model_magnitude(100, '[length]')
        >>> result
        100 m  # SI base units when no scaling defined

        Notes
        -----
        This method is intended for converting internal model-unit values back to
        physical quantities when returning results to users. It ensures consistent
        unit handling across API boundaries.
        """
        from .function import quantity as create_quantity
        import numpy as np
        import warnings

        # TODO: DEPRECATED - Use uw.scaling.dimensionalise() instead
        warnings.warn(
            "model.from_model_magnitude() is deprecated. "
            "Use uw.scaling.dimensionalise() instead for consistent unit conversion.",
            DeprecationWarning,
            stacklevel=2
        )

        # If no reference quantities set, return with SI base units
        if not hasattr(self, "_pint_registry"):
            # Parse dimension string to SI unit string
            dimension_to_si = {
                "[length]": "m",
                "[time]": "s",
                "[mass]": "kg",
                "[temperature]": "K",
                "[current]": "A",
                "[substance]": "mol",
                "[luminosity]": "cd",
            }

            # Handle string dimensions
            if isinstance(dimensions, str):
                # Simple case: single dimension
                if dimensions in dimension_to_si:
                    return create_quantity(magnitude, units=dimension_to_si[dimensions])

                # Complex case: parse composite dimensions
                # Replace dimension placeholders with SI units
                si_str = (
                    dimensions.replace("[length]", "meter")
                    .replace("[time]", "second")
                    .replace("[mass]", "kilogram")
                    .replace("[temperature]", "kelvin")
                    .replace("[current]", "ampere")
                    .replace("[substance]", "mole")
                    .replace("[luminosity]", "candela")
                )

                try:
                    # Use Pint to parse the dimension string properly
                    u = __import__("underworld3").units
                    dummy = u(f"1 {si_str}")
                    si_units = str(dummy.to_base_units().units)
                    return create_quantity(magnitude, units=si_units)
                except:
                    # Fallback: return dimensionless
                    return create_quantity(magnitude)

            # For dimensionality objects without reference quantities
            return create_quantity(magnitude)

        # Have reference quantities - perform reverse scaling
        try:
            # Parse dimensions to get dimensionality dict
            if isinstance(dimensions, str):
                # Map dimension names to Pint base units for parsing
                u = self._pint_registry
                dimension_str = (
                    dimensions.replace("[length]", "meter")
                    .replace("[time]", "second")
                    .replace("[mass]", "kilogram")
                    .replace("[temperature]", "kelvin")
                    .replace("[current]", "ampere")
                    .replace("[substance]", "mole")
                    .replace("[luminosity]", "candela")
                )

                # Create quantity and extract dimensionality
                dummy_qty = u(dimension_str)
                dimensionality = dummy_qty.dimensionality
            elif hasattr(dimensions, "items"):
                # Already a dimensionality dict
                dimensionality = dimensions
            else:
                # Try to extract dimensionality from object
                if hasattr(dimensions, "dimensionality"):
                    dimensionality = dimensions.dimensionality
                else:
                    raise ValueError(f"Cannot parse dimensions: {dimensions}")

            # Convert dimensionality to dict
            dim_dict = dict(dimensionality)

            # Check if dimensionless
            if not dim_dict:
                return create_quantity(magnitude)

            # Apply reverse scaling: magnitude * (scale^power) for each dimension
            physical_magnitude = np.asarray(magnitude, dtype=float).copy()
            si_units_parts = []

            for base_dim, power in dim_dict.items():
                dim_name = str(base_dim).strip("[]")

                if dim_name in self._model_constants:
                    const_info = self._model_constants[dim_name]
                    const_magnitude = const_info["magnitude"]
                    si_units = const_info["si_units"]

                    # Reverse scaling: multiply by scale factor
                    physical_magnitude *= const_magnitude**power

                    # Build SI unit expression
                    if power == 1:
                        si_units_parts.append(si_units)
                    elif power == -1:
                        si_units_parts.append(f"{si_units}**-1")
                    else:
                        si_units_parts.append(f"{si_units}**{power}")
                else:
                    raise ValueError(f"Missing fundamental dimension: {dim_name}")

            # Construct unit string and create quantity
            if si_units_parts:
                physical_units = "*".join(si_units_parts)
                return create_quantity(physical_magnitude, units=physical_units)
            else:
                # Dimensionless
                return create_quantity(physical_magnitude)

        except Exception as e:
            # If conversion fails, return dimensionless with warning
            import warnings

            warnings.warn(
                f"Could not convert from model magnitude with dimensions {dimensions}: {e}\n"
                f"Returning dimensionless quantity.",
                UserWarning,
                stacklevel=2,
            )
            return create_quantity(magnitude)

    def to_dict(self) -> Dict[str, Any]:
        """
        Export model configuration to dictionary for serialization.

        Provides enhanced serialization with SymPy expression conversion
        and PETSc state capture for complete reproducibility.

        Returns
        -------
        dict
            Model configuration dictionary suitable for JSON/YAML export
        """
        # Convert materials with SymPy expression handling
        serialized_materials = {}
        for mat_name, properties in self.materials.items():
            serialized_props = {}
            for prop_name, value in properties.items():
                if isinstance(value, sympy.Basic):
                    serialized_props[prop_name] = {
                        "type": "sympy_expression",
                        "value": str(value),
                        "latex": sympy.latex(value) if hasattr(sympy, "latex") else None,
                    }
                else:
                    serialized_props[prop_name] = value
            serialized_materials[mat_name] = serialized_props

        config = {
            "model_name": self.name,
            "model_version": self.version,
            "state": self.state.value,
            "mesh_type": type(self.mesh).__name__ if self.mesh else None,
            "mesh_count": len(self._meshes),
            "variables": list(self._variables.keys()),
            "swarm_count": len(self._swarms),
            "solver_count": len(self._solvers),
            "materials": serialized_materials,
            "metadata": self.metadata,
            "petsc_state": self.petsc_state,
            "export_timestamp": datetime.now().isoformat(),
        }

        return config

    def export_configuration(self) -> Dict[str, Any]:
        """Alias for to_dict() for backward compatibility"""
        return self.to_dict()

    def from_dict(self, config: Dict[str, Any]):
        """
        Import model configuration from dictionary.

        Handles enhanced serialization format with SymPy expression reconstruction.
        Note: Only imports materials and metadata for now.
        Mesh/variables/swarms must be recreated.

        Parameters
        ----------
        config : dict
            Configuration dictionary from to_dict() or YAML export
        """
        # Import materials with SymPy expression reconstruction
        if "materials" in config:
            reconstructed_materials = {}
            for mat_name, properties in config["materials"].items():
                reconstructed_props = {}
                for prop_name, value in properties.items():
                    if isinstance(value, dict) and value.get("type") == "sympy_expression":
                        # Reconstruct SymPy expression from string
                        try:
                            reconstructed_props[prop_name] = sympy.sympify(value["value"])
                        except (ValueError, TypeError) as e:
                            print(
                                f"Warning: Could not reconstruct SymPy expression '{value['value']}': {e}"
                            )
                            reconstructed_props[prop_name] = value["value"]  # Fall back to string
                    else:
                        reconstructed_props[prop_name] = value
                reconstructed_materials[mat_name] = reconstructed_props
            self.materials = reconstructed_materials

        if "metadata" in config:
            self.metadata = config["metadata"]

        if "petsc_state" in config and config["petsc_state"]:
            self.petsc_state = config["petsc_state"]

        print(f"Model '{self.name}': Imported configuration")

    def to_yaml(self, file_path: Optional[str] = None) -> str:
        """
        Export model configuration to YAML format.

        Parameters
        ----------
        file_path : str, optional
            If provided, write YAML to this file path

        Returns
        -------
        str
            YAML string representation of model configuration
        """
        config = self.to_dict()
        yaml_str = yaml.dump(config, default_flow_style=False, sort_keys=False)

        if file_path:
            Path(file_path).write_text(yaml_str)
            print(f"Model '{self.name}': Exported to {file_path}")

        return yaml_str

    def from_yaml(self, yaml_content: str = None, file_path: str = None):
        """
        Import model configuration from YAML.

        Parameters
        ----------
        yaml_content : str, optional
            YAML string to parse
        file_path : str, optional
            Path to YAML file to load
        """
        if file_path:
            yaml_content = Path(file_path).read_text()
        elif yaml_content is None:
            raise ValueError("Must provide either yaml_content or file_path")

        config = yaml.safe_load(yaml_content)
        self.from_dict(config)

        if file_path:
            print(f"Model '{self.name}': Imported from {file_path}")

    @classmethod
    def from_yaml_file(cls, file_path: str) -> "Model":
        """
        Create a new Model instance from YAML file.

        Parameters
        ----------
        file_path : str
            Path to YAML configuration file

        Returns
        -------
        Model
            New model instance with loaded configuration
        """
        config = yaml.safe_load(Path(file_path).read_text())

        # Extract model-specific fields
        model_data = {
            "name": config.get("model_name", "imported_model"),
            "materials": config.get("materials", {}),
            "metadata": config.get("metadata", {}),
        }

        model = cls(**model_data)
        print(f"Model '{model.name}': Created from {file_path}")
        return model

    def capture_petsc_state(self) -> Dict[str, str]:
        """
        Capture current PETSc options database state.

        Returns all PETSc options currently set, enabling complete
        reproducibility of simulation parameters.

        Returns
        -------
        dict
            Dictionary of PETSc option names and values
        """
        try:
            import petsc4py.PETSc as PETSc

            # Get all currently set PETSc options
            options = {}
            opts = PETSc.Options()

            # PETSc doesn't provide a direct way to list all options,
            # but we can capture commonly used ones and any that were set
            # This is a simplified implementation - full implementation would
            # require more sophisticated PETSc option introspection

            common_options = [
                "ksp_type",
                "pc_type",
                "ksp_rtol",
                "ksp_atol",
                "ksp_max_it",
                "snes_type",
                "snes_rtol",
                "snes_atol",
                "snes_max_it",
                "ts_type",
                "ts_dt",
                "ts_max_time",
                "ts_max_steps",
                "mat_type",
                "vec_type",
                "dm_plex_box_faces",
            ]

            for option in common_options:
                try:
                    value = opts.getString(option, None)
                    if value is not None:
                        options[option] = value
                except:
                    pass  # Option not set or not accessible

            self.petsc_state = options
            print(f"Model '{self.name}': Captured {len(options)} PETSc options")
            return options

        except ImportError:
            print("Warning: petsc4py not available, cannot capture PETSc state")
            return {}

    def restore_petsc_state(self, petsc_options: Optional[Dict[str, str]] = None):
        """
        Restore PETSc options database from captured state.

        Parameters
        ----------
        petsc_options : dict, optional
            PETSc options to restore. If None, uses self.petsc_state
        """
        if petsc_options is None:
            petsc_options = self.petsc_state or {}

        if not petsc_options:
            print(f"Model '{self.name}': No PETSc state to restore")
            return

        try:
            import petsc4py.PETSc as PETSc

            opts = PETSc.Options()

            for option, value in petsc_options.items():
                opts[option] = value

            print(f"Model '{self.name}': Restored {len(petsc_options)} PETSc options")

        except ImportError:
            print("Warning: petsc4py not available, cannot restore PETSc state")

    def set_petsc_option(self, option: str, value: str):
        """
        Set a PETSc option and track it in model state.

        Parameters
        ----------
        option : str
            PETSc option name (without leading -)
        value : str
            Option value
        """
        try:
            import petsc4py.PETSc as PETSc

            opts = PETSc.Options()
            opts[option] = value

            # Track in model state
            if self.petsc_state is None:
                self.petsc_state = {}
            self.petsc_state[option] = value

            print(f"Model '{self.name}': Set PETSc option {option} = {value}")

        except ImportError:
            print("Warning: petsc4py not available, cannot set PETSc option")

    def describe(self, depth=2):
        """What this model holds, as data: its name, its scales as they were
        declared, its clock, and the meshes, swarms and solvers it
        orchestrates as children, each describing itself one level down."""
        from underworld3.utilities.describe import record
        facts = {}
        try:
            reference = self.get_reference_quantities() or {}
            if reference:
                facts["scales"] = {k: f"{v['magnitude']:.4g} {v['units']}" if isinstance(v, dict) else str(v)
                                   for k, v in reference.items()}
        except Exception:
            pass
        try:
            facts["time"] = str(self.tracker.time)
            facts["step"] = int(self.tracker.step)
        except Exception:
            pass
        facts["meshes"] = len(self._meshes)
        facts["variables"] = len(self._variables)
        facts["swarms"] = len(self._swarms)
        facts["solvers"] = len(self._solvers) + sum(
            1 for obj in list(getattr(self, "_part_objects", {}).values())
            if not any(obj is s for s in list(self._solvers.values())))
        if self.materials:
            facts["materials"] = list(self.materials.keys())
        children = []
        if depth > 0:
            held = list(self._meshes.values()) + list(self._swarms.values()) + list(self._solvers.values())
            for obj in list(getattr(self, "_part_objects", {}).values()):
                if not any(obj is h for h in held):
                    held.append(obj)
            for obj in held:
                if hasattr(obj, "describe"):
                    try:
                        children.append(obj.describe(depth=depth - 1))
                    except Exception:
                        continue
        summary = (f"{facts['meshes']} mesh(es), {facts['variables']} variable(s), "
                   f"{facts['swarms']} swarm(s), {facts['solvers']} solver(s)")
        return record("model", getattr(self, "name", None), summary, facts=facts, children=children)

    def view(self, verbose: int = 0, show_materials: bool = True, show_petsc: bool = False,
             format=None):
        """Show what the model holds: :meth:`describe` rendered for a
        notebook or a terminal, or in the ``format`` named. ``verbose``
        adds a level of contained objects per unit."""
        from underworld3.utilities.describe import view as _view
        description = self.describe(depth=1 + int(verbose))
        if not show_materials:
            (description.get("facts") or {}).pop("materials", None)
        _view(description, format=format, depth=1 + int(verbose))
        if show_petsc:
            try:
                self.mesh.dm.view()
            except Exception:
                pass


    def __repr__(self):
        """Override Pydantic's __repr__ for better user experience."""
        mesh_info = (
            f"mesh={type(self.mesh).__name__}" if self.mesh else f"meshes={len(self._meshes)}"
        )
        var_count = len(self._variables)
        swarm_count = len(self._swarms)

        # Add units information
        ref_qty = self.get_reference_quantities()
        units_info = f"units={'set' if ref_qty else 'not_set'}"

        return (
            f"Model('{self.name}', {mesh_info}, "
            f"{var_count} variables, {swarm_count} swarms, {units_info})"
        )

    def __str__(self):
        """String representation for print() calls."""
        return self.__repr__()



# Global default model for automatic registration
_default_model = None


def _backtrack_target(steps, here, note):
    """Which recorded step a backtrack landed on, or None.

    Searched BACKWARDS from where the note fired, because a step index can
    appear more than once in a run: after a rewind the same step is taken
    again, and the note refers to the most recent one, not the first.

    A rewind names its step. A bare restore does not, so it is matched on the
    clock the note recorded — the value it put the run's time back to.
    """
    if note.get("kind") == "rewind" and note.get("to_step") is not None:
        target = note["to_step"]
        for i in range(here, -1, -1):
            if steps[i].get("index") == target:
                return i
        return None

    clock = note.get("t")
    if isinstance(clock, dict):
        magnitude, units = clock.get("magnitude"), clock.get("units")
        for i in range(here, -1, -1):
            t1 = steps[i].get("t1")
            if (isinstance(t1, dict) and t1.get("units") == units
                    and magnitude is not None
                    and abs(t1.get("magnitude", 0.0) - magnitude)
                    <= 1e-9 * max(1.0, abs(magnitude))):
                return i
    elif clock is not None:
        for i in range(here, -1, -1):
            t1 = steps[i].get("t1")
            if not isinstance(t1, dict) and t1 is not None:
                try:
                    if abs(float(t1) - float(clock)) <= 1e-9 * max(1.0, abs(float(clock))):
                        return i
                except (TypeError, ValueError):
                    pass
    return None


def read_transcript(path):
    """Read a transcript file back as a list of runs.

    Each entry is ``{"run": <header>, "steps": [<step>, ...]}``, in the order
    the process produced them — an inversion driver that ran the forward model
    thirteen times leaves thirteen runs in one file.

    The file is JSON lines, so it is also readable with ``jq`` and survives a
    run that was killed part way: a truncated final line is dropped and
    everything before it is returned.

    Parameters
    ----------
    path : str
        A file written by a model with :attr:`Model.transcript_file` set.

    Returns
    -------
    list of dict
    """
    runs = []
    first = True
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if first:
                first = False
                if line.startswith("#"):
                    raise ValueError(
                        f"{path} is the TEXT transcript format, which is a report "
                        f"rather than a transcript — it converts the time column to "
                        f"one unit and drops each event's detail, so it cannot "
                        f"be read back. Write JSON lines instead: give the path "
                        f"a .jsonl suffix, or set model.transcript_format = 'jsonl'."
                    )
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                # A run killed mid-write leaves a partial last line. Everything
                # before it is intact, which is the point of one object per line.
                break
            kind = entry.get("kind")
            if kind == "run":
                runs.append({"run": entry, "steps": [], "notes": [], "ended": None})
                continue
            if kind == "run_end":
                if runs:
                    runs[-1]["ended"] = entry
                continue
            if kind == "part":
                if not runs:
                    runs.append({"run": None, "steps": [], "notes": [],
                                 "ended": None})
                runs[-1].setdefault("parts", []).append(entry)
                continue
            if not runs:
                runs.append({"run": None, "steps": [], "notes": [], "ended": None})
            if kind == "step":
                runs[-1]["steps"].append(entry)
            else:
                # A backtrack, or anything else that is not a step. Record WHERE
                # in the sequence it happened — a rewind means nothing without
                # the step it interrupted and the step it went back to.
                entry = dict(entry)
                here = len(runs[-1]["steps"]) - 1
                entry["after_position"] = here
                entry["to_position"] = _backtrack_target(
                    runs[-1]["steps"], here, entry)
                entry.setdefault(
                    "short",
                    f"rewind {entry.get('steps_undone', 1)}"
                    if kind == "rewind" else kind)
                runs[-1]["notes"].append(entry)
    return runs


def get_default_model():
    """
    Get or create the default model for this UW3 session.

    The default model automatically registers all meshes, swarms, variables,
    and solvers created during the session, enabling serialization and
    model orchestration without explicit user interaction.

    Returns
    -------
    Model
        The default model instance for this session

    Example
    -------
    >>> import underworld3 as uw
    >>> model = uw.get_default_model()
    >>> print(model)  # See all registered objects
    >>> config = model.to_dict()  # Serialize model
    """
    global _default_model
    if _default_model is None:
        _default_model = Model(name="default")
    return _default_model


def reset_default_model():
    """
    Reset the default model to a fresh instance.

    Useful for testing or starting a new simulation in an interactive session.
    All previously registered objects will be orphaned from the model registry.

    Also resets global state including strict units mode to default (ON).

    It does NOT switch the non-dimensional scaling flag off: after
    ``set_reference_quantities(...)`` and then ``reset_default_model()``,
    ``uw.is_nondimensional_scaling_active()`` is still True although the new
    model has no reference quantities. That is the maintainer's decision (#1001,
    2026-11-13), pinned by ``test_0816::test_flag_state_persistence``. To turn it
    off, call ``uw.use_nondimensional_scaling(False)`` after the reset (it is
    refused while the model has reference quantities). The test suite's
    ``conftest.py`` resets the flag between tests (#1045).

    Returns
    -------
    Model
        New default model instance

    Example
    -------
    >>> import underworld3 as uw
    >>> uw.reset_default_model()  # Start fresh
    """
    global _default_model
    _default_model = Model(name="default")

    # Reset strict units mode to default (ON)
    import underworld3 as uw
    uw.use_strict_units(True)

    return _default_model


# Example specialized model configuration classes


class ThermalConvectionConfig(BaseModel):
    """
    Configuration model for thermal convection simulations.

    Demonstrates how to create specialized parameter configurations
    that work with the enhanced Model infrastructure.
    """

    model_config = ConfigDict(extra="allow")  # Allow additional user-defined parameters

    # Mesh parameters
    mesh_type: str = Field(
        default="UnstructuredSimplexBox", description="Mesh generation function name"
    )
    cellsize: float = Field(default=0.1, gt=0, description="Characteristic cell size")
    qdegree: int = Field(default=2, ge=1, description="Quadrature degree")

    # Physical parameters
    rayleigh_number: float = Field(default=1e4, gt=0, description="Rayleigh number")
    viscosity: float = Field(default=1.0, gt=0, description="Reference viscosity")
    thermal_diffusivity: float = Field(default=1.0, gt=0, description="Thermal diffusivity")

    # Boundary conditions
    temperature_top: float = Field(default=0.0, description="Top boundary temperature")
    temperature_bottom: float = Field(default=1.0, description="Bottom boundary temperature")
    velocity_boundary: str = Field(default="slip", description="Velocity boundary condition type")

    # Solver parameters
    stokes_solver_type: str = Field(default="pcdksp", description="Stokes solver type")
    stokes_tolerance: float = Field(default=1e-6, gt=0, description="Stokes solver tolerance")
    advdiff_solver_type: str = Field(default="lu", description="Advection-diffusion solver type")

    # Time stepping
    dt: float = Field(default=0.01, gt=0, description="Time step size")
    max_time: float = Field(default=1.0, gt=0, description="Maximum simulation time")
    max_steps: int = Field(default=100, ge=1, description="Maximum time steps")

    def to_petsc_options(self) -> Dict[str, str]:
        """
        Convert configuration to PETSc options dictionary.

        Returns
        -------
        dict
            PETSc options suitable for setting via Model.set_petsc_option()
        """
        petsc_opts = {}

        # Stokes solver options
        if self.stokes_solver_type == "pcdksp":
            petsc_opts.update(
                {
                    "ksp_type": "fgmres",
                    "pc_type": "fieldsplit",
                    "pc_fieldsplit_type": "schur",
                    "ksp_rtol": str(self.stokes_tolerance),
                }
            )
        elif self.stokes_solver_type == "lu":
            petsc_opts.update(
                {
                    "ksp_type": "preonly",
                    "pc_type": "lu",
                }
            )

        # Advection-diffusion options
        if self.advdiff_solver_type == "lu":
            petsc_opts.update({"advdiff_ksp_type": "preonly", "advdiff_pc_type": "lu"})

        return petsc_opts

    def to_materials_dict(self) -> Dict[str, Dict[str, Any]]:
        """
        Convert configuration to materials dictionary format.

        Returns
        -------
        dict
            Materials dictionary suitable for Model.materials
        """
        return {
            "fluid": {
                "viscosity": self.viscosity,
                "rayleigh_number": self.rayleigh_number,
                "thermal_diffusivity": self.thermal_diffusivity,
            }
        }


# Convenience functions for backward compatibility
def create_model(name: Optional[str] = None) -> Model:
    """Create a new Model instance"""
    return Model(name)


def create_thermal_convection_model(
    config: ThermalConvectionConfig, name: str = "thermal_convection"
) -> Model:
    """
    Create a Model instance configured for thermal convection.

    Demonstrates integration between specialized configs and Model infrastructure.

    Parameters
    ----------
    config : ThermalConvectionConfig
        Configuration object with all simulation parameters
    name : str
        Model name

    Returns
    -------
    Model
        Configured model ready for thermal convection simulation
    """
    model = Model(name=name)

    # Set materials from config
    model.materials.update(config.to_materials_dict())

    # Set PETSc options from config
    petsc_options = config.to_petsc_options()
    for option, value in petsc_options.items():
        model.set_petsc_option(option, value)

    # Store config in metadata for reproducibility
    model.metadata["simulation_config"] = config.dict()
    model.metadata["config_type"] = "ThermalConvectionConfig"

    return model
