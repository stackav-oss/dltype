"""Utilities to handle optional dependencies in dltype."""

from __future__ import annotations

import typing
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Generator

Ret = typing.TypeVar("Ret")
P = typing.ParamSpec("P")


def _empty_wrapper(fn: Callable[P, Ret]) -> Callable[P, Ret]:
    """A no-op function used as a placeholder for optional dependencies."""
    return fn


# import these first and avoid runtime penalties if they are not available
try:
    import torch

    # re-export for compatibility
    torch_jit_unused = torch.jit.unused
except ImportError:
    torch_jit_unused = _empty_wrapper
    torch = None

if torch is not None:
    torch_major, torch_minor = (
        int(part) for part in torch.__version__.split("+", maxsplit=1)[0].split(".")[:2]
    )
    if (torch_major, torch_minor) >= (2, 3):
        from torch.compiler import (
            assume_constant_result,  # pyright: ignore[reportUnknownVariableType]
            is_compiling,
        )
    elif (torch_major, torch_minor) >= (2, 0):
        from torch._dynamo import (
            assume_constant_result,  # pyright: ignore[reportUnknownVariableType]
            is_compiling,  # pyright: ignore[reportDeprecated]
        )
    else:
        assume_constant_result = None
        is_compiling = None
else:
    assume_constant_result = None
    is_compiling = None

_skip_validation_during_compile: ContextVar[bool] = ContextVar(
    "dltype_skip_validation_during_compile", default=False
)


def is_torch_compiling() -> bool:
    """Check whether PyTorch is currently compiling a function."""
    if torch is None or is_compiling is None:
        return False
    return is_compiling()


def should_skip_validation() -> bool:
    """Check whether validation skipping is enabled for compilation."""
    return is_torch_compiling() and _is_validation_skip_enabled()


def exclude_from_torch_compile(fn: Callable[P, Ret]) -> Callable[P, Ret]:
    """
    Stop TorchDynamo from compiling the frame of `fn` when it is called at runtime (e.g. by reconstructed outputs).

    This does not prevent Dynamo from tracing through calls to `fn`. It is a best-effort no-op when the running torch
    version does not provide `skip_code`.
    """
    if torch is None or (torch_major, torch_minor) < (2, 0):
        return fn

    try:
        from torch._dynamo.eval_frame import skip_code
    except ImportError:  # pragma: no cover
        return fn

    skip_code(fn.__code__)
    return fn


def _decorate_with_assume_constant_result(fn: typing.Callable[P, Ret]) -> typing.Callable[P, Ret]:
    if assume_constant_result is None:
        return fn

    decorator = typing.cast("typing.Any", assume_constant_result)
    return typing.cast("typing.Callable[P, Ret]", decorator(fn))


# TODO: Raise the Torch dependencies to >=2.14.0 and remove this workaround once native
# ContextVar guards are available: https://github.com/pytorch/pytorch/pull/186965
# (issue: https://github.com/pytorch/pytorch/issues/186449).
# assume_constant_result bakes this ContextVar value into the trace without a cache
# guard, so validation stays skipped for that graph after the context manager exits.
@_decorate_with_assume_constant_result
def _is_validation_skip_enabled() -> bool:
    return _skip_validation_during_compile.get()


@contextmanager
def skip_validation_during_compile() -> Generator[None, None, None]:
    """Skip DLType validation while tracing calls made in this context."""
    token = _skip_validation_during_compile.set(True)
    try:
        yield
    finally:
        _skip_validation_during_compile.reset(token)


try:
    import numpy as np
except ImportError:
    np = None

try:
    import jax
except ImportError:
    jax = None


@cache
def is_torch_available() -> bool:
    """Check if the torch library is available."""
    return torch is not None


@cache
def is_numpy_available() -> bool:
    """Check if the numpy library is available."""
    return np is not None


@cache
def is_jax_available() -> bool:
    """Check if jax is available."""
    return jax is not None


@cache
def is_np_float128_available() -> bool:
    float_128_available = False
    if is_numpy_available():
        try:
            # Check if float128 is available (may not be supported on all platforms)
            _ = np.float128  # pyright: ignore[reportOptionalMemberAccess]
            float_128_available = True
        except AttributeError:
            pass
    return float_128_available


@cache
def is_np_longdouble_available() -> bool:
    longdouble_available = False
    if is_numpy_available():
        try:
            # Check if longdouble is available (may not be supported on all platforms)
            _ = np.longdouble  # pyright: ignore[reportOptionalMemberAccess]
            longdouble_available = True
        except AttributeError:
            pass
    return longdouble_available


def raise_for_missing_dependency() -> typing.NoReturn:
    """Raise an ImportError if neither torch nor numpy is available."""
    if not is_torch_available() and not is_numpy_available():
        msg = "Neither torch nor numpy is available. Please install one of them to use dltype."
        raise ImportError(msg)

    msg = "Improper use of raise_for_missing_dependency, should only be called when both dependencies are missing."
    raise AssertionError(msg)


def is_torch_scripting() -> bool:
    """Check if the torch library is in scripting mode."""
    if not is_torch_available():
        return False

    return torch.jit.is_scripting()  # pyright: ignore[reportOptionalMemberAccess, reportPrivateImportUsage]
