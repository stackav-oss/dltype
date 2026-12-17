"""Tests for torch.compile compatibility."""

from __future__ import annotations

import typing
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, NamedTuple, TypeVar, cast

import pytest
import torch

import dltype

if TYPE_CHECKING:
    from collections.abc import Callable

CompileTarget = TypeVar("CompileTarget")


def _compile_fullgraph(target: CompileTarget) -> CompileTarget:
    compile_function = typing.cast("typing.Any", torch).compile
    return cast("CompileTarget", compile_function(target, fullgraph=True, backend="eager"))


@dltype.dltyped_namedtuple()
class _TorchCompileNamedTuple(NamedTuple):
    xyz: Annotated[torch.Tensor, dltype.FloatTensor["batch features"]]


@dltype.dltyped_dataclass()
@dataclass
class _TorchCompileDataclass:
    xyz: Annotated[torch.Tensor, dltype.FloatTensor["batch features"]]


def _assert_compiled_matches_eager(
    eager_fn: Callable[[torch.Tensor], torch.Tensor],
    compiled_fn: Callable[[torch.Tensor], torch.Tensor],
) -> None:
    eager_input = torch.randn(2, 3, requires_grad=True)
    compiled_input = eager_input.detach().clone().requires_grad_()

    eager_output = eager_fn(eager_input)
    compiled_output = compiled_fn(compiled_input)
    eager_gradient = torch.autograd.grad(eager_output.sum(), eager_input)[0]
    compiled_gradient = torch.autograd.grad(compiled_output.sum(), compiled_input)[0]

    torch.testing.assert_close(compiled_output, eager_output)
    torch.testing.assert_close(compiled_gradient, eager_gradient)


def test_torch_compile_fullgraph_dltyped_function() -> None:
    @dltype.dltyped()
    def square(
        tensor: Annotated[torch.Tensor, dltype.FloatTensor["batch features"]],
    ) -> Annotated[torch.Tensor, dltype.FloatTensor["batch features"]]:
        return tensor.square()

    eager_tensor = torch.randn(2, 3, requires_grad=True)
    square(eager_tensor)
    with pytest.raises(dltype.DLTypeNDimsError):
        square(torch.randn(2, 3, 1))

    with dltype.skip_validation_during_compile():
        with pytest.raises(dltype.DLTypeNDimsError):
            square(torch.randn(2, 3, 1))

        compiled_square = _compile_fullgraph(square)
        _assert_compiled_matches_eager(square, compiled_square)


def test_torch_compile_fullgraph_dltyped_self_scope() -> None:
    class ScopedSquare(torch.nn.Module):
        def get_dltype_scope(self) -> dict[str, int]:
            return {"features": 3}

        @dltype.dltyped("self")
        def forward(
            self,
            tensor: Annotated[torch.Tensor, dltype.FloatTensor["batch features"]],
        ) -> Annotated[torch.Tensor, dltype.FloatTensor["batch features"]]:
            return tensor.square()

    eager_module = ScopedSquare()
    eager_module(torch.randn(2, 3))
    with pytest.raises(dltype.DLTypeShapeError):
        eager_module(torch.randn(2, 4))

    with dltype.skip_validation_during_compile():
        compiled_module = _compile_fullgraph(eager_module)
        _assert_compiled_matches_eager(eager_module, compiled_module)


def test_torch_compile_fullgraph_dltyped_namedtuple() -> None:
    def scale(tensor: torch.Tensor) -> torch.Tensor:
        return _TorchCompileNamedTuple(xyz=tensor).xyz * 2

    def wrap(tensor: torch.Tensor) -> _TorchCompileNamedTuple:
        return _TorchCompileNamedTuple(xyz=tensor)

    with dltype.skip_validation_during_compile():
        compiled_scale = _compile_fullgraph(scale)
        _assert_compiled_matches_eager(scale, compiled_scale)

        compiled_wrap = _compile_fullgraph(wrap)
        result = compiled_wrap(torch.randn(2, 3))

    assert type(result) is _TorchCompileNamedTuple


def test_dltyped_namedtuple_is_recognized_by_dynamo() -> None:
    # TorchDynamo only constructs NamedTuples directly if it recognizes the class, regression test for issue #52
    dynamo_utils = pytest.importorskip("torch._dynamo.utils")
    is_namedtuple_cls = getattr(dynamo_utils, "is_namedtuple_cls", None)
    if is_namedtuple_cls is None:
        pytest.skip("is_namedtuple_cls is not available in this torch version")

    assert is_namedtuple_cls(_TorchCompileNamedTuple)


def test_torch_compile_fullgraph_dltyped_namedtuple_positional_and_returned() -> None:
    def build(tensor: torch.Tensor) -> _TorchCompileNamedTuple:
        return _TorchCompileNamedTuple(tensor * 2)

    with dltype.skip_validation_during_compile():
        compiled_build = _compile_fullgraph(build)
        result = compiled_build(torch.ones(2, 3))

    assert type(result) is _TorchCompileNamedTuple
    torch.testing.assert_close(result.xyz, torch.full((2, 3), 2.0))

    # eager validation is unaffected by having been compiled
    with pytest.raises(dltype.DLTypeNDimsError):
        _TorchCompileNamedTuple(torch.ones(3))


def test_torch_compile_fullgraph_dltyped_dataclass() -> None:
    def scale(tensor: torch.Tensor) -> torch.Tensor:
        return _TorchCompileDataclass(xyz=tensor).xyz * 2

    with dltype.skip_validation_during_compile():
        compiled_scale = _compile_fullgraph(scale)
        _assert_compiled_matches_eager(scale, compiled_scale)
