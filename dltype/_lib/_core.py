"""A module to assist with using Annotated[torch.Tensor] in type hints."""

from __future__ import annotations

import inspect
import itertools
import warnings
from copy import copy
from functools import wraps
from types import EllipsisType
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Final,
    Literal,
    NamedTuple,
    ParamSpec,
    Protocol,
    TypeVar,
    Union,
    cast,
    get_args,
    get_origin,
    get_type_hints,
    runtime_checkable,
)

from dltype._lib import (
    _constants,
    _dependency_utilities,
    _dltype_context,
    _dtypes,
    _errors,
    _log_utils,
    _tensor_type_base,
)

if TYPE_CHECKING:
    from collections.abc import Callable

P = ParamSpec("P")
R = TypeVar("R")

_logger: Final = _log_utils.get_logger(__name__)


class DLTypeAnnotation(NamedTuple):
    """A class representing a type annotation for a tensor."""

    tensor_type_hint: type[_dtypes.DLtypeTensorT] | None
    dltype_annotation: _tensor_type_base.TensorTypeBase | None

    @classmethod
    def from_hint(  # noqa: PLR0911
        cls,
        hint: type | EllipsisType | None,
        name: str,
        *,
        optional: bool = False,
        stack_offset: int = 0,
    ) -> tuple[DLTypeAnnotation | None, ...]:
        """Create a new _DLTypeAnnotation from a type hint."""
        if isinstance(hint, EllipsisType):
            return (None,)

        if hint is None:
            warnings.warn(
                f"[{name}] is missing a DLType hint", category=UserWarning, stacklevel=4 + stack_offset
            )
            return (None,)

        _logger.debug("Creating DLType from hint %r", hint)
        n_expected_args = len(cls._fields)
        origin = get_origin(hint)
        args = get_args(hint)

        # Handle Optional[T] types (Union[T, None] or Union[T, NoneType])
        if origin is Union:
            # Get the non-None type from the Union
            non_none_types = [t for t in args if t not in {type(None), None}]

            # Only support Optional[T], not general Union types
            if len(non_none_types) != 1:
                msg = f"Only Optional tensor types are supported, not general Union types. Got: {hint}"
                raise TypeError(msg)

            # Recursively process the non-None type with optional=True
            return cls.from_hint(non_none_types[0], name, optional=True, stack_offset=stack_offset + 1)

        # tuple handling special case
        if origin is tuple:
            return tuple(
                itertools.chain(
                    *[cls.from_hint(inner_hint, name, stack_offset=stack_offset + 1) for inner_hint in args]
                )
            )

        # Only process Annotated types, warn if the annotated type is a tensor
        if origin is not Annotated:
            if (
                any(T in hint.mro() for T in _dtypes.SUPPORTED_TENSOR_TYPES)
                if hint and hasattr(hint, "mro") and hint is not type
                else False
            ):
                warnings.warn(
                    f"[{name}] is missing a DLType hint", category=UserWarning, stacklevel=4 + stack_offset
                )
            return (None,)

        # Ensure the annotation is a TensorTypeBase
        if len(args) < n_expected_args or not isinstance(
            args[1],
            _tensor_type_base.TensorTypeBase,
        ):
            warnings.warn(
                f"[{name}] has an invalid DLType hint", category=UserWarning, stacklevel=4 + stack_offset
            )
            return (None,)

        # Ensure the base type is a supported tensor type
        tensor_type, dltype_hint = args[0], args[1]
        if not any(T in tensor_type.mro() for T in _dtypes.SUPPORTED_TENSOR_TYPES):
            msg = f"Invalid base type=<{tensor_type}> in DLType hint, expected a subtype of {_dtypes.SUPPORTED_TENSOR_TYPES}"
            raise TypeError(msg)

        dltype_hint = copy(dltype_hint) if optional else dltype_hint
        dltype_hint.optional = optional
        return (cls(tensor_type_hint=tensor_type, dltype_annotation=dltype_hint),)


def _resolve_types(
    annotations: tuple[DLTypeAnnotation | None, ...] | None,
) -> tuple[_tensor_type_base.TensorTypeBase | None, ...] | None:
    if annotations is None or all(ann is None for ann in annotations):
        return None
    return tuple((ann.dltype_annotation if ann is not None else None for ann in annotations))


@runtime_checkable
class DLTypeScopeProvider(Protocol):
    """A protocol for classes that provide a scope for DLTypeDimensionExpression evaluation."""

    def get_dltype_scope(self) -> _dltype_context.EvaluatedDimensionT:
        """Get the current scope of variables for the DLTypeDimensionExpression evaluation."""
        ...


def _maybe_get_type_hints(
    existing_hints: dict[str, tuple[DLTypeAnnotation | None, ...]] | None,
    func: Callable[P, R],
    stack_offset: int = 0,
) -> dict[str, tuple[DLTypeAnnotation | None, ...]] | None:
    """Get the type hints for a function, or return an empty dict if not available."""
    if existing_hints is not None:
        return existing_hints
    try:
        return {
            name: DLTypeAnnotation.from_hint(hint, name, stack_offset=stack_offset)
            for name, hint in get_type_hints(func, include_extras=True).items()
        }
    except NameError:
        return None


def _maybe_get_signature(
    existing: inspect.Signature | None,
    func: Callable[P, R],
) -> inspect.Signature | None:
    """Get the signature of a function, or return an empty signature if not available."""
    if existing is not None:
        return existing
    try:
        return inspect.signature(func)
    except TypeError:
        return None


def _resolve_value(
    value: Any,  # noqa: ANN401
    type_hint: tuple[_tensor_type_base.TensorTypeBase | DLTypeAnnotation | None, ...],
) -> tuple[Any]:
    return cast("tuple[Any]", value) if len(type_hint) > 1 else (value,)


def _get_func_lineref(func: Callable[P, R]) -> str:
    return f"Function: {func.__name__}"


def dltyped(  # noqa: C901, PLR0915
    scope_provider: DLTypeScopeProvider | Literal["self"] | None = None,
    *,
    enabled: bool = not _constants.GLOBAL_DISABLE,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """
    Apply type checking to the decorated function.

    Args:
        scope_provider: An optional scope provider to use for type checking, if None, no scope provider is used, if 'self'
            is used, the first argument of the function is expected to be a DLTypeScopeProvider and the function must be a method.
        enabled: if set to false, perform no type checking.

    Returns:
        A wrapper function with type checking

    """

    def _inner_dltyped(func: Callable[P, R]) -> Callable[P, R]:  # noqa: C901
        if _dependency_utilities.is_torch_scripting() or not enabled:
            # jit script doesn't support annotated type hints at all, we have no choice but to skip the type checking
            return func

        # Handle regular functions
        signature = _maybe_get_signature(None, func)
        # assume that if signature is None, we are dealing with a function with a forward reference, which is almost certainly a classmethod or staticmethod
        # we can't check the signature in this case, so we just assume it's a method for now to avoid raising a false positive error
        # if it _isn't_ a method but we specified "self", later on when we check if the scope provider is a DLTypeScopeProvider, we'll raise an error
        is_method = (
            bool("self" in signature.parameters or "cls" in signature.parameters) if signature else True
        )
        if scope_provider == "self" and not is_method:
            msg = "Scope provider types can only be used with methods."
            raise TypeError(msg)
        return_key = "return"
        dltype_hints = _maybe_get_type_hints(None, func)

        # if we added dltype to a method where it will have no effect, warn the user
        if dltype_hints is not None and all(all(vv is None for vv in v) for v in dltype_hints.values()):
            warnings.warn(
                f"No DLType hints found for {_get_func_lineref(func)}, skipping type checking",
                UserWarning,
                stacklevel=2,
            )
            return func

        @wraps(func)
        @_dependency_utilities.torch_jit_unused
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:  # noqa: C901
            __tracebackhide__ = not _constants.DEBUG_MODE
            nonlocal signature
            nonlocal dltype_hints

            # Skip validation during compilation when requested through the context manager.
            if _dependency_utilities.should_skip_validation():
                return func(*args, **kwargs)

            dltype_hints = _maybe_get_type_hints(dltype_hints, func)
            signature = _maybe_get_signature(signature, func)
            if signature is None or dltype_hints is None:
                warnings.warn(
                    "Unable to determine signature of dltyped function, type checking will be skipped. (Inner classes with forward references are  not supported.)",
                    UserWarning,
                    stacklevel=2,
                )
                return func(*args, **kwargs)

            bound_args = signature.bind(*args, **kwargs)
            bound_args.apply_defaults()

            actual_args = bound_args.arguments

            ctx = _dltype_context.DLTypeContext()

            if scope_provider == "self" and isinstance(
                actual_args[str(scope_provider)],
                DLTypeScopeProvider,
            ):
                ctx.tensor_shape_map = actual_args[str(scope_provider)].get_dltype_scope()
                _logger.debug("Using self as scope provider %s", ctx.tensor_shape_map)
            elif scope_provider is not None and isinstance(
                scope_provider,
                DLTypeScopeProvider,
            ):
                ctx.tensor_shape_map = scope_provider.get_dltype_scope()
                _logger.debug("Using unbound scope provider %s", ctx.tensor_shape_map)
            elif scope_provider is not None:
                raise _errors.DLTypeScopeProviderError(
                    bad_scope_provider=scope_provider,
                )

            for name in dltype_hints:
                if name == return_key:
                    # special handling of the return value, we don't want to evaluate the function before the arguments are checked
                    continue

                if name in {"self", "cls"}:
                    # if we have an argument called self or cls with a type hint, we would skip a parameter incorrectly
                    # just disallow the behavior
                    msg = f"Invalid argument {name=} is not a supported argument name for dltype."
                    raise TypeError(msg)

                if maybe_annotation := dltype_hints.get(name):
                    tensor = actual_args[name]
                    ctx.add(
                        name,
                        _resolve_value(tensor, maybe_annotation),
                        _resolve_types(maybe_annotation),
                    )
                else:
                    _logger.debug("No DLType hint for %r", name)

            try:
                ctx.assert_context()
                retval = func(*args, **kwargs)
                if maybe_return_annotation := _resolve_types(dltype_hints.get(return_key)):
                    ctx.add(
                        return_key,
                        _resolve_value(retval, maybe_return_annotation),
                        maybe_return_annotation,
                    )
                    ctx.assert_context()
            except _errors.DLTypeError as e:
                # include the full function signature in the error message
                e.set_context(f"{func.__name__}{signature}")
                raise
            return retval

        return wrapper

    return _inner_dltyped


# Add this with your other TypeVar definitions
NT = TypeVar("NT", bound=NamedTuple)


def _make_validated_namedtuple_new(
    cls: type[NT],
    dltype_fields: dict[str, tuple[DLTypeAnnotation | None, ...]],
) -> Callable[..., NT]:
    """Create a NamedTuple constructor that validates DLType fields eagerly."""
    original_new = cls.__new__

    def validated_new(cls_inner: type[NT], *args: Any, **kwargs: Any) -> NT:  # noqa: ANN401 (these actually can be any type)
        """Create and validate a NamedTuple instance."""
        if _dependency_utilities.should_skip_validation():
            return original_new(cls_inner, *args, **kwargs)

        instance = original_new(cls_inner, *args, **kwargs)
        ctx = _dltype_context.DLTypeContext()
        for field_name, annotation in dltype_fields.items():
            field_index = cls._fields.index(field_name)
            value = instance[field_index]
            ctx.add(field_name, _resolve_value(value, annotation), _resolve_types(annotation))

        try:
            ctx.assert_context()
        except _errors.DLTypeError as e:
            e.set_context(cls.__name__)
            raise

        return instance

    return validated_new


def dltyped_namedtuple(
    *,
    enabled: bool = not _constants.GLOBAL_DISABLE,
) -> Callable[[type[NT]], type[NT]]:
    """
    Apply type checking to a NamedTuple class.

    Args:
        enabled: if set to false, perform no type checking.

    Returns:
        A modified NamedTuple class with type checking on construction

    """

    def _inner_dltyped_namedtuple(cls: type[NT]) -> type[NT]:
        if not enabled:
            return cls

        # NOTE: NamedTuple isn't actually a class, it's a factory function that returns a new class so we can't use issubclass here
        if not (
            isinstance(cls, type) and hasattr(cls, "_fields") and issubclass(cls, tuple)  # pyright: ignore[reportUnnecessaryIsInstance]
        ):
            msg = f"Expected a NamedTuple class, got {cls}"
            raise TypeError(msg)

        # Get the field annotations from the NamedTuple
        field_hints = get_type_hints(cls, include_extras=True)

        # Check for fields with DLType annotations
        dltype_fields: dict[str, tuple[DLTypeAnnotation | None, ...]] = {}
        for field_name in cls._fields:
            if field_name in field_hints:
                hint = field_hints[field_name]
                dltype_fields[field_name] = DLTypeAnnotation.from_hint(hint, field_name, stack_offset=-1)

        # If no fields need validation, return the original class
        if not dltype_fields:
            return cls

        # Patch __new__ in place (as dltyped_dataclass does with __init__) rather than subclassing, so the class
        # stays a plain NamedTuple (bases == (tuple,)) and torch.compile/torch.export can still recognize it.
        validated_new = _make_validated_namedtuple_new(cls, dltype_fields)
        # Older TorchDynamo versions re-compile this frame when a compiled graph rebuilds a returned NamedTuple, and
        # fail inlining the synthetic "namedtuple_<Name>" module of the generated __new__ it wraps.
        cls.__new__ = staticmethod(_dependency_utilities.exclude_from_torch_compile(validated_new))

        # Preserve existing behavior (the old subclass had a flat qualname and was exposed on its module), which keeps
        # locally-defined classes picklable.
        cls.__qualname__ = cls.__name__
        setattr(inspect.getmodule(cls), cls.__name__, cls)
        return cls

    return _inner_dltyped_namedtuple


DataclassT = TypeVar("DataclassT")


def dltyped_dataclass(
    *,
    enabled: bool = not _constants.GLOBAL_DISABLE,
) -> Callable[[type[DataclassT]], type[DataclassT]]:
    """
    Apply type checking to a dataclass.

    This will validate all fields with DLType annotations during object construction.
    Works with both regular and frozen dataclasses.

    Args:
        enabled: if set to false, perform no type checking.

    Returns:
        A modified dataclass with type checking on initialization

    """

    def _inner_dltyped_dataclass(cls: type[DataclassT]) -> type[DataclassT]:
        if _dependency_utilities.is_torch_scripting() or not enabled:
            return cls

        # check that we are a dataclass, raise an error if not
        if not hasattr(cls, "__dataclass_fields__"):
            msg = f"Class {cls.__name__} is not a dataclass, apply @dataclass below dltyped_dataclass."
            raise TypeError(msg)

        # Store original __init__ to ensure we run after the dataclass initialization
        original_init = cls.__init__
        # Get field annotations
        field_hints = get_type_hints(cls, include_extras=True)
        dltype_hints = {
            name: DLTypeAnnotation.from_hint(hint, name, stack_offset=-1)
            for name, hint in field_hints.items()
        }

        def validate_fields(self: DataclassT) -> None:
            # Validate fields with DLType annotations
            ctx = _dltype_context.DLTypeContext()

            for field_name in field_hints:
                annotation = dltype_hints.get(field_name)
                if annotation is not None:
                    # Get the field value
                    value = getattr(self, field_name, None)

                    # Add to validation context
                    ctx.add(field_name, _resolve_value(value, annotation), _resolve_types(annotation))

            # Assert that all fields are valid
            try:
                ctx.assert_context()
            except _errors.DLTypeError as e:
                e.set_context(cls.__name__)
                raise

        def new_init(self: DataclassT, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
            """A new __init__ method that validates the fields after initialization."""
            # First call the original __init__
            original_init(self, *args, **kwargs)
            if _dependency_utilities.should_skip_validation():
                return

            validate_fields(self)

        # Replace the __init__ method
        cls.__init__ = new_init

        return cls

    return _inner_dltyped_dataclass
