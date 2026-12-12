def _reaches_container(sym, target, UWexpression, _seen=None):
    """True if ``target`` is reachable anywhere inside ``sym``, walking THROUGH the
    stored contents of nested UWexpressions. A cycle hidden one wrapper down still
    recurses at ``.value``/unwrap time — and the depth-capped unwrap can hand back a
    silently garbled result (~2^50 scaling) instead of raising (issue #447). The
    visited set bounds the walk on legitimate (acyclic) expression DAGs and also
    catches cross-container cycles (a → b → a)."""
    if _seen is None:
        _seen = set()
    if not hasattr(sym, "atoms"):
        return False
    for atom in sym.atoms(UWexpression):
        if atom is target:
            return True
        if id(atom) in _seen:
            continue
        _seen.add(id(atom))
        inner = atom._sym
        if inner is not None and _reaches_container(inner, target, UWexpression, _seen):
            return True
    return False


class Stateful:
    """
    This is a mixin class for underworld objects that are stateful.
    The state of an object is incremented whenever it is modified.
    For example, heavy variables have states, and when a user modifies
    it within its `access()` context manager, its state is incremented
    at the conclusion of their modifications.
    """

    def __init__(self):
        self._state = 0
        super().__init__()

    def _increment(self):
        self._state += 1

    def _get_state(self):
        return self._state


## See this for source: https://stackoverflow.com/questions/28237955/same-name-for-classmethod-and-instancemethod
class class_or_instance_method(object):
    def __init__(self, f):
        self.f = f

    def __get__(self, instance, owner):
        if instance is not None:
            class_or_instance = instance
        else:
            class_or_instance = owner

        def newfunc(*args, **kwargs):
            return self.f(class_or_instance, *args, **kwargs)

        return newfunc


class SymbolicProperty:
    """
    Property descriptor that automatically unwraps symbolic objects.

    This descriptor provides a centralized way to handle symbolic objects in setters
    throughout Underworld3. It automatically unwraps objects that implement the
    _sympify_() protocol, eliminating the need for users to access `.sym` properties.

    Parameters
    ----------
    attr_name : str, optional
        The attribute name to store the value. If not provided, will be set
        automatically using __set_name__.
    matrix_wrap : bool, default False
        If True, automatically wraps scalar values in sympy.Matrix([value])
    allow_none : bool, default True
        If False, raises ValueError when attempting to set to None
    doc : str, optional
        Docstring for the property

    Examples
    --------
    Usage in a solver class::

        class MySolver:
            # Simple usage - auto-unwraps symbolic objects
            uw_function = SymbolicProperty()

            # With Matrix wrapping for solver compatibility
            source_term = SymbolicProperty(matrix_wrap=True)

            # Disallow None values
            required_field = SymbolicProperty(allow_none=False)

    Notes
    -----
    Objects implementing _sympify_() include:
    - UWexpression
    - UnitAwareDerivativeMatrix (from temperature.diff(y))
    - MeshVariable and SwarmVariable
    - Any custom object with _sympify_() method
    """

    def __init__(self, attr_name=None, matrix_wrap=False, allow_none=True, doc=None):
        self.attr_name = attr_name
        self.matrix_wrap = matrix_wrap
        self.allow_none = allow_none
        self.__doc__ = doc

    def __set_name__(self, owner, name):
        """Called when descriptor is assigned to a class attribute."""
        if self.attr_name is None:
            self.attr_name = f"_{name}"

    def __get__(self, obj, objtype=None):
        """Get the stored value."""
        if obj is None:
            return self
        return getattr(obj, self.attr_name, None)

    def __set__(self, obj, value):
        """Set the value, with automatic unwrapping."""
        # Auto-unwrap objects with _sympify_() protocol
        if value is not None and hasattr(value, "_sympify_"):
            value = value._sympify_()

        # Auto-wrap in Matrix if requested
        if self.matrix_wrap and value is not None:
            import sympy

            # Only wrap if not already a Matrix
            if not isinstance(value, sympy.matrices.MatrixBase):
                value = sympy.Matrix([value])

        # Mark solver as needing setup ONLY when property actually changes
        if hasattr(obj, "is_setup"):
            old_value = getattr(obj, self.attr_name, None)
            # Use 'is not' check first for speed
            if old_value is not value:
                # Check for mathematical inequality (handles SymPy expressions)
                if old_value != value:
                    obj.is_setup = False

        # Store the value
        setattr(obj, self.attr_name, value)

    def __delete__(self, obj):
        """Delete the stored value."""
        try:
            delattr(obj, self.attr_name)
        except AttributeError:
            pass



def _declares_dimension(units):
    """True when a parameter's declared units carry a physical dimension."""
    if not units:
        return False
    try:
        import underworld3 as _uw
        return bool(dict((1.0 * _uw.units(str(units))).dimensionality))
    except Exception:
        # Sanctioned fallback: an unparseable declaration is not treated as
        # dimensional, so it cannot trigger a refusal it cannot explain.
        return False


def _is_bare_number(value):
    """A plain finite nonzero number: int, float, numpy or sympy number. Zero and
    infinity are the same in any units, so they are not bare numbers here."""
    import numbers
    import sympy as _sympy
    if isinstance(value, bool):
        return False
    if isinstance(value, numbers.Number) or (
            isinstance(value, _sympy.Basic) and value.is_number):
        try:
            v = complex(value)
        except (TypeError, ValueError):
            return False
        return v != 0 and v == v and abs(v) != float("inf")
    return False


def _bare_number_message(name, units, value):
    return (f"'{name}' declares units of {units}, and the model has reference "
            f"quantities, so a bare number is ambiguous: {value} of what? Give it "
            f"units, e.g. uw.quantity({value}, \"{units}\"), or an expression with "
            "units (units ruling, 2026-11-13).")

class ExpressionDescriptor:
    """
    Unified descriptor for persistent UWexpression containers.

    Creates UWexpression objects ONCE and preserves their identity. The expression's
    .sym content references other expressions for lazy evaluation.

    Used for:
    - Solver templates (F0, F1, PF0) - read-only computed expressions
    - Solver parameters (bodyforce, penalty) - user-settable expressions
    - Constitutive model parameters (viscosity, diffusivity) - user-settable
    - Computed properties (stress, flux) - read-only

    Parameters
    ----------
    name : str or callable
        LaTeX name for the expression. If callable, called with (obj) to get name.
    value_fn : callable
        Function that returns the initial symbolic value. Called ONCE when created.
        Should return references to other expressions for lazy evaluation.
    description : str
        Description of the expression for documentation
    read_only : bool, default False
        If True, prevents user from setting .sym (for templates/computed properties)
    units : str, optional
        Expected units for validation (e.g., "Pa*s", "m/s")
    validator : callable, optional
        Custom validation function called when value is set
    category : str, optional
        Category for introspection: "parameter", "template", "computed"
    attr_name : str, optional
        Attribute name to store the expression. Auto-generated if not provided.

    Examples
    --------
    Define parameter and template expressions in a solver class::

        class MySolver:
            # Parameter (user can change)
            bodyforce = ExpressionDescriptor(
                r"\\mathbf{f}",
                lambda self: sympy.Matrix([[0] * self.mesh.dim]),
                "Body force",
                read_only=False,
                category="parameter"
            )

            # Template (read-only, references parameter)
            F0 = ExpressionDescriptor(
                r"f_0",
                lambda self: -self.bodyforce,  # References bodyforce expression!
                "Force term",
                read_only=True,
                category="template"
            )

    Notes
    -----
    - Expression container created ONCE on first access
    - Object identity preserved (same Python id)
    - value_fn evaluated ONCE to set .sym with expression references
    - Lazy evaluation happens automatically through expression references
    - For parameters: user can update .sym content
    - For templates: .sym is immutable, contains expression references
    """

    def __init__(
        self,
        name,
        value_fn,
        description,
        read_only=False,
        units=None,
        validator=None,
        category=None,
        attr_name=None,
    ):
        self.name = name
        self.value_fn = value_fn
        self.description = description
        self.read_only = read_only
        self.units = units
        self.validator = validator
        self.category = category
        self.attr_name = attr_name
        # Expose description as __doc__ for Sphinx autodoc
        self.__doc__ = description

    def __set_name__(self, owner, name):
        """Called when descriptor is assigned to a class attribute."""
        if self.attr_name is None:
            self.attr_name = f"_expr_{name}"
        # Store the public name for introspection
        self.public_name = name

    def __get__(self, obj, objtype=None):
        """Get the persistent expression, creating it if needed."""
        if obj is None:
            return self

        # Check if expression already exists
        expr = getattr(obj, self.attr_name, None)

        if expr is None:
            # Create the expression ONCE
            # Import here to avoid circular imports
            from underworld3.function import expression

            # Get the name (may be dynamic based on object state)
            if callable(self.name):
                name = self.name(obj)
            else:
                name = self.name

            # Evaluate value_fn ONCE to get initial .sym
            # This should return references to other expressions
            try:
                initial_value = self.value_fn(obj)
            except AttributeError:
                # During __init__, some attributes may not exist yet
                # Use a placeholder and will be updated on next access
                initial_value = 0

            # Create persistent expression with unique name generation. The
            # declared units go on the default only in a model with reference
            # quantities: in a model without units a default must be a plain
            # number, or it makes the expressions built on it dimensional (a
            # viscoplastic stress came back in pascal, #881).
            import underworld3 as _uw

            units_model = _uw.get_default_model().has_units()
            expr = expression(
                name,
                initial_value,
                self.description,
                units=self.units if units_model else None,
                _unique_name_generation=True,
            )
            # In a units model a dimensional parameter left at a bare-number
            # default has no meaning: it is refused when a solve or an evaluate
            # first reads it (_refuse_unset_dimensional_defaults). Assigning the
            # parameter clears the mark.
            # A default may be a bare number, or a unitless named expression
            # holding one (create_unique_symbol(..., 1, ...)).
            default_number = initial_value
            if (getattr(initial_value, "units", None) is None
                    and hasattr(initial_value, "_sym")):
                default_number = initial_value._sym
            if (units_model and _declares_dimension(self.units)
                    and _is_bare_number(default_number)):
                expr._unset_dimensional_default = (self.public_name, self.units,
                                                   default_number)

            # Store the expression container
            setattr(obj, self.attr_name, expr)

        return expr

    def __set__(self, obj, value):
        """
        Set the expression's symbolic content.

        For parameters (read_only=False): Updates .sym or copies unit metadata
        For templates (read_only=True): Raises error

        Special handling for UWQuantity:
        - If value is a pure UWQuantity (not UWexpression), copy unit metadata
          without changing the symbolic value to preserve lazy evaluation
        - Otherwise, update .sym as normal
        """
        if self.read_only:
            raise AttributeError(
                f"Cannot set '{self.public_name}' - it is a read-only template expression. "
                f"Modify the parameters it depends on instead."
            )

        # Get or create the expression
        expr = self.__get__(obj, type(obj))

        # A raw pint quantity is taken as a uw.quantity is (#1306)
        from ..function.quantities import from_raw_pint
        value = from_raw_pint(value)

        # A bare number for a parameter that declares a dimension, in a model
        # with reference quantities, is ambiguous and is refused (ruling,
        # 2026-11-13). Numbers inside expressions are not affected.
        import underworld3 as _uw
        from underworld3.function import functions_unit_system as _fus
        if (_is_bare_number(value) and _declares_dimension(self.units)
                and not _fus._internal_resampling_depth
                and _uw.get_default_model().has_units()):
            raise ValueError(_bare_number_message(self.public_name, self.units, value))
        # A function of a dimensional argument (exp(eta1), sin(x)) is refused here
        # too, not only at evaluate: a solve would otherwise run with it.
        if hasattr(value, "atoms") or hasattr(value, "sym"):
            _fus._refuse_dimensional_function_argument(value, where=f"'{self.public_name}'")
        expr._unset_dimensional_default = None

        # Import here to avoid circular dependency
        from ..function.quantities import UWQuantity
        from ..function.expressions import UWexpression

        # Special case: UWexpression assignment — store the expression itself
        # as a symbolic reference (not its inner ._sym value).
        # This preserves:
        #   - Symbolic display: parameter shows η₀ not "1e21 Pa.s"
        #   - Lazy evaluation: if user later changes expression value, parameter updates
        #   - Unit chain: container.units → value.units → value._sym.units (UWQuantity)
        # At unwrap/JIT time the chain is followed automatically.
        if isinstance(value, UWexpression):
            # Read-back write (p = Params.x; Params.x = p): __get__ returned THIS
            # container, so storing it would nest the expression inside itself and
            # every later .value walk recurses to stack death (issue #447). A
            # write-back of the same expression is a no-op.
            if value is expr:
                return
            # A cycle hidden inside the assigned expression's contents (wrapper
            # holding Params.x, or a → b → a across containers) recurses just the
            # same, or worse: the depth-capped unwrap silently returns a ~2^50-
            # scaled result. Reject loudly (#447).
            if _reaches_container(value._sym, expr, UWexpression):
                raise ValueError(
                    f"Assigning this expression to '{self.public_name}' would create "
                    f"a reference cycle: it contains '{self.public_name}' (possibly "
                    f"nested inside another expression). Snapshot the current value "
                    f"explicitly instead, e.g. use `param.sym` or `float(param.value)`."
                )
            # A validator sees a named expression too; it may refuse it, but the
            # expression itself is stored, so that it stays live.
            if self.validator is not None:
                self.validator(value)
            expr.sym = value  # Store symbolic reference, not inner value

        # Special case: Plain UWQuantity (not UWexpression) - has ._value and ._pint_qty
        # These are simple numbers with units, not symbolic expressions
        elif isinstance(value, UWQuantity):
            # TRANSPARENT CONTAINER PRINCIPLE: Store the entire UWQuantity in _sym
            # This allows UWexpression's .units, .dimensionality, etc. properties
            # to correctly derive values from the wrapped object.
            # If we only stored value._value (a float), units would be lost!
            expr.sym = value  # Store UWQuantity so .units derives correctly

        else:
            # Normal assignment: update symbolic value
            # Run validator if provided
            if self.validator is not None:
                value = self.validator(value)

            # Auto-unwrap if value has _sympify_
            if hasattr(value, "_sympify_"):
                value = value._sympify_()

            # Composite self-reference (Params.x = Params.x * 2): the container
            # appearing in its own new contents is the same cycle as above, one
            # level down. Snapshot semantics is the only meaning that terminates:
            # substitute the container's CURRENT contents in its place (#447).
            if hasattr(value, "atoms") and expr in value.atoms(UWexpression):
                import sympy as _sympy
                if isinstance(expr._sym, _sympy.MatrixBase):
                    # xreplace would substitute a Matrix INTO a matrix entry and
                    # store malformed nested-matrix sympy silently.
                    raise ValueError(
                        f"Cannot snapshot Matrix-valued '{self.public_name}' inside "
                        f"a composite self-assignment; assign a fresh Matrix built "
                        f"from `{self.public_name}.sym` instead."
                    )
                value = value.xreplace({expr: expr._sym})
            # Cycles one wrapper down (plain-sympy tree holding an expression
            # whose contents reach this container) survive the snapshot above —
            # reject them loudly too (#447).
            if _reaches_container(value, expr, UWexpression):
                raise ValueError(
                    f"Assigning this expression to '{self.public_name}' would create "
                    f"a reference cycle through a nested expression. Snapshot the "
                    f"current value explicitly (`param.sym` / `float(param.value)`)."
                )

            # Update the expression's .sym
            expr.sym = value

        # Mark solver/model as needing setup
        if hasattr(obj, "_reset"):
            # For constitutive model Parameters, call _reset() to invalidate setup
            obj._reset()
        elif hasattr(obj, "is_setup"):
            obj.is_setup = False


class Parameter(ExpressionDescriptor):
    """
    Expression descriptor for user-settable parameters.

    Thin wrapper around ExpressionDescriptor with read_only=False and category="parameter".

    Examples
    --------
    Define a user-settable parameter::

        class MySolver:
            bodyforce = Parameter(
                r"\\mathbf{f}",
                lambda self: sympy.Matrix([[0] * self.mesh.dim]),
                "Body force vector"
            )

    Parameters can be modified by the user::

        solver.bodyforce.sym = new_value
    """

    def __init__(self, name, value_fn, description, units=None, validator=None, **kwargs):
        super().__init__(
            name,
            value_fn,
            description,
            read_only=False,
            units=units,
            validator=validator,
            category="parameter",
            **kwargs,
        )


class Template(ExpressionDescriptor):
    """
    Expression descriptor for read-only template expressions.

    Thin wrapper around ExpressionDescriptor with read_only=True and category="template".

    Templates contain references to other expressions for lazy evaluation. When the owning
    object's `is_setup` flag is False (indicating parameters have changed), the template
    automatically re-evaluates its lambda and updates the expression's symbolic content.

    Examples
    --------
    Define a template that references a parameter::

        class MySolver:
            bodyforce = Parameter(r"\\mathbf{f}", ..., "Body force")

            F0 = Template(
                r"f_0",
                lambda self: -self.bodyforce,  # References bodyforce expression
                "Force term"
            )

    Templates are read-only but auto-update when parameters change::

        # Cannot set directly
        solver.F0.sym = value  # Raises AttributeError

        # But when parameters change:
        solver.bodyforce.sym = new_value  # Sets is_setup = False
        f0 = solver.F0  # Automatically re-evaluates and updates .sym in-place
    """

    def __init__(self, name, value_fn, description, **kwargs):
        super().__init__(name, value_fn, description, read_only=True, category="template", **kwargs)

    def __get__(self, obj, objtype=None):
        """
        Get the persistent expression, re-evaluating if parameters have changed.

        When obj.is_setup is False, re-evaluates the lambda and updates the existing
        expression's .sym in-place, preserving object identity while updating content.
        """
        if obj is None:
            return self

        # Get existing expression (or create if first access)
        expr = super().__get__(obj, objtype)

        # Check if we need to refresh the symbolic content
        # This happens when parameters have changed (is_setup = False)
        if hasattr(obj, "is_setup") and not obj.is_setup:
            try:
                # Re-evaluate the lambda to get updated symbolic content
                updated_value = self.value_fn(obj)

                # Update the expression's .sym IN PLACE (preserves object identity)
                expr._sym = updated_value

            except AttributeError:
                # During setup, some dependencies might not be ready yet
                # This is OK - will be evaluated again on next access
                pass

        return expr


# Backward compatibility aliases
ExpressionProperty = ExpressionDescriptor
TemplateExpression = Template
SymbolicInput = SymbolicProperty


class uw_object:
    """
    The UW (mixin) class adds common functionality that we wish to provide on all uw_objects
    such as the view methods (classmethod for generic information and instance method that can be over-ridden)
    to provide instance-specific information
    """

    _obj_count = 0  # a class variable to count the number of objects

    def __init__(self):
        super().__init__

        self._uw_id = uw_object._obj_count
        uw_object._obj_count += 1

    # to order of the following decorators matters python
    # see - https://stackoverflow.com/questions/128573/using-property-on-classmethods/64738850#64738850
    @classmethod
    def uw_object_counter(cls):
        """Number of uw_object instances created"""
        return uw_object._obj_count

    @property
    def instance_number(self):
        """Unique number of the uw_object instance"""
        return self._uw_id

    def __str__(self):
        s = super().__str__()
        return f"{self.__class__.__name__} instance {self.instance_number}, {s}"

    @staticmethod
    def _reset():
        """Reset the object counter"""
        uw_object._obj_count = 0

    @class_or_instance_method
    def _ipython_display_(self_or_cls):
        import inspect
        from .docstring_utils import render_docstring, in_jupyter
        if inspect.isclass(self_or_cls):
            rendered = render_docstring(self_or_cls.__doc__, target="auto")
            if in_jupyter():
                from IPython.display import Markdown, display
                display(Markdown(rendered))
            else:
                print(rendered)
            return
        if type(self_or_cls).describe is not uw_object.describe:
            from .describe import view as _view
            _view(self_or_cls)          # the description, without a subclass view's side effects
            return
        self_or_cls.view()

    # View is similar but we can give it arguments to force the
    # class documentation for an instance.

    @class_or_instance_method
    def view(self_or_cls, format=None, depth=None, class_documentation=False):
        """Show what this object is.

        An object that describes itself (:meth:`describe`) is rendered from
        that description: Markdown with mathematics in a notebook, plain
        text in a terminal, or the ``format`` named — ``"markdown"``,
        ``"text"``, ``"latex"``, ``"yaml"`` or ``"json"``. ``depth`` limits
        how many levels of contained objects are shown. On a class, or with
        ``class_documentation=True``, the class documentation is shown too.
        """
        import inspect
        from .docstring_utils import in_jupyter
        from .describe import view as _view
        if inspect.isclass(self_or_cls) or class_documentation:
            # the family: what this class solves, is given, and accepts,
            # with its documentation — the same record for a class and for
            # class_documentation=True on an instance
            cls = self_or_cls if inspect.isclass(self_or_cls) else type(self_or_cls)
            _view(cls.describe_class(), format=format, depth=depth)
            if inspect.isclass(self_or_cls):
                return
        if type(self_or_cls).describe is not uw_object.describe:
            from .describe import view as _view
            _view(self_or_cls, format=format, depth=depth)
            return
        # an object without a description of its own: the legacy viewer
        if in_jupyter():
            from IPython.display import Markdown, display
            display(Markdown(f"**Class**: {self_or_cls.__class__}"))
        else:
            print(f"Class: {self_or_cls.__class__}")
        self_or_cls._object_viewer()

    def describe(self, depth=4):
        """What this object is, as data: a record with ``kind``, ``name`` and
        ``summary``, and whatever else the object holds — ``facts``,
        ``terms``, ``forms``, ``conditions``, ``children`` — as
        :mod:`underworld3.utilities.describe` lays it out. Rendered by
        :meth:`view`; serialised by the run transcript. Subclasses override
        this; the base gives the class and its first line of documentation.
        """
        from .describe import record
        doc = (type(self).__doc__ or "").strip().split("\n")[0]
        return record(type(self).__name__.lower(), getattr(self, "name", None), doc)

    @classmethod
    def describe_class(cls, depth=4):
        """What this KIND of object is, as data, without an instance: the
        class, the first line of its documentation as the summary, and the
        documentation itself. A solver family adds the equation it solves,
        the terms it is given and the conditions it accepts; a constitutive
        model its parameters. ``view()`` on a class renders this, and the
        capabilities catalogue is built from it.
        """
        from .describe import record
        doc = (cls.__doc__ or "").strip()
        return record(f"{cls.__name__.lower()}_class", cls.__name__, doc.split("\n")[0],
                      documentation=doc or None)

    # placeholder
    def _object_viewer(self):
        from IPython.display import Latex, Markdown, display

        display(Markdown("# Details"))

        return
