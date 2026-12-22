"""A graph's expand, view or reshape size that does not fit the input is refused by name, never repaired.

The graph's sizes are read from the container. One that does not broadcast the input (expand) or does not hold its
element count (view, reshape) is a dimension frozen at the container's build-time value. The PyTorch branch of the
engine refuses it (`core/runtime/expand_size.py`, and torch's own view check); the library's graph dispatch used to
put the input's own extent in place of the graph's (`_meta_expand`) or guess which axis had changed
(`_resolve_view_shape`), so the Triton branch ran the very container the PyTorch branch refused. The rule now lives
once in `nbxtensor.shape` (`broadcast_strides`, `view_shape`), and `Tensor.expand`, `Tensor.view` and the dispatch
obey it. CPU only: layouts are metadata, no storage is read.
"""
from __future__ import annotations

import pytest

from nbxtensor.errors import ShapeRefused
from nbxtensor.shape import broadcast_strides, contiguous_strides, view_shape
from nbxtensor.tensor import Tensor
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor._impl.ops import dispatch


def _layout(*shape):
    """A metadata-only tensor: a layout over no storage (only views are taken, nothing is read)."""
    return Tensor(0, tuple(shape), contiguous_strides(shape), DType.float32, device="cpu")


# --- expand: the broadcast rule (aten::expand), the engine's expand_size.py rule

@pytest.mark.parametrize("shape,target,want", [
    ((1, 640, 1), (2, 640, 7), ((2, 640, 7), (0, 1, 0))),
    ((3, 1), (-1, 5), ((3, 5), (1, 0))),
    ((4,), (2, 3, 4), ((2, 3, 4), (0, 0, 1))),
    ((2, 3), (2, 3), ((2, 3), (3, 1))),
])
def test_a_size_that_broadcasts_is_expanded(shape, target, want):
    assert broadcast_strides(shape, contiguous_strides(shape), target) == want


@pytest.mark.parametrize("shape,target,named", [
    ((1, 640, 14), (1, 640, 23), "axis 2 holds 14 and the size asks 23"),
    ((2, 3), (3,), "the size has 1 axes for an input of 2"),
    ((3,), (-1, 3), "new axis 0 takes -1"),
])
def test_a_size_that_does_not_broadcast_is_refused_naming_the_axis(shape, target, named):
    with pytest.raises(ShapeRefused, match=named):
        broadcast_strides(shape, contiguous_strides(shape), target)


def test_the_graph_expand_takes_the_graph_size_and_never_the_input_extent():
    """Kokoro's predictor case: the graph says 23 frames, the run holds 14. The dispatch used to expand to 14."""
    x = _layout(1, 640, 14)
    with pytest.raises(ShapeRefused, match=r"\[1, 640, 14\].*\[1, 640, 23\]"):
        dispatch._meta_expand(x, [1, 640, 23])
    assert dispatch._meta_expand(_layout(1, 640, 1), [1, 640, 23]).shape == (1, 640, 23)


# --- view and reshape: the element count (ATen infer_size)

def test_a_view_shape_of_the_same_count_is_taken_and_one_minus_one_is_inferred():
    assert view_shape(24, (2, 3, 4)) == (2, 3, 4)
    assert view_shape(24, (-1, 4)) == (6, 4)


@pytest.mark.parametrize("count,shape,named", [
    (8960, (1, 640, 23), "view of 8960 elements to \\[1, 640, 23\\]: the shape holds 14720"),
    (24, (-1, -1), "more than one axis is -1"),
    (24, (-1, 5), "the other axes hold 5, which does not divide 24"),
    (24, (0, -1), "the other axes hold 0, which does not divide 24"),
])
def test_a_view_shape_of_another_count_is_refused_by_name(count, shape, named):
    with pytest.raises(ShapeRefused, match=named):
        view_shape(count, shape)


def test_tensor_view_no_longer_strides_blindly_over_another_count():
    """`Tensor.view` re-strided over the same pointer whatever the count: a frozen size read past its storage."""
    with pytest.raises(ShapeRefused):
        _layout(1, 640, 14).view(1, 640, 23)
    assert _layout(1, 640, 14).view(640, -1).shape == (640, 14)


@pytest.mark.parametrize("op", ["_meta_view", "_meta_reshape"])
def test_the_graph_view_and_reshape_take_the_graph_shape_and_never_guess_an_axis(op):
    """The dispatch used to infer the 'changed' axis (23 -> 14) and run the container PyTorch refuses."""
    with pytest.raises(ShapeRefused, match="the shape holds 14720"):
        getattr(dispatch, op)(_layout(1, 640, 14), [1, 640, 23])
    assert getattr(dispatch, op)(_layout(1, 640, 14), [640, 14]).shape == (640, 14)


def test_the_graph_view_of_a_strided_input_is_refused_before_it_is_copied(monkeypatch):
    """`Tensor.view` copies a non-contiguous input, then checks the count: the dispatch refuses first, copying nothing."""
    x = _layout(1, 14, 640).transpose(1, 2)
    assert not x.is_contiguous()
    monkeypatch.setattr(Tensor, "contiguous", lambda self: pytest.fail("the refused view copied its input"))
    with pytest.raises(ShapeRefused, match="the shape holds 14720"):
        dispatch._meta_view(x, [1, 640, 23])


def test_no_repair_of_a_graph_size_is_left_in_the_dispatch():
    """The repairs and their report-only instrument are gone, not kept behind a flag."""
    for name in ("_resolve_view_shape", "_report_invented_shape", "_meta_resolve_log", "_META_RESOLVE_DEBUG"):
        assert not hasattr(dispatch, name), name
