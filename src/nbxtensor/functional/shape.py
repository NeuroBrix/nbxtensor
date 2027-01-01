"""Shapes, views, joins and indexing by torch's names (`nbxtensor.reshape`, `permute`, `gather`, `scatter_add`, ...):
each one call of the op map. A view shares its input's memory where torch's does."""
from __future__ import annotations

from nbxtensor.functional._door import _op, _refuse

__all__ = ["atleast_1d", "atleast_2d", "broadcast_tensors", "chunk", "clone", "concat", "flatten", "flip", "gather",
           "gather_rows", "index_add", "index_select", "movedim", "narrow", "permute", "pixel_shuffle",
           "pixel_unshuffle", "repeat_interleave", "reshape", "roll", "scatter", "scatter_add", "scatter_reduce",
           "select", "select_scatter", "slice_scatter", "split", "squeeze", "t", "tensor_split", "transpose", "tril",
           "triu", "unbind", "unsqueeze"]


def reshape(input, shape):
    """`input`'s entries in `shape` (one axis may be -1), a view where the strides allow (op `reshape`)."""
    return _op("reshape")(input, shape)


def permute(input, dims):
    """`input` with its axes in the order `dims`, a view (op `permute`)."""
    return _op("permute")(input, dims)


def transpose(input, dim0, dim1):
    """`input` with axes `dim0` and `dim1` swapped, a view (op `transpose`)."""
    return _op("transpose")(input, dim0, dim1)


def t(input):
    """A matrix transposed (a 0-D or 1-D tensor as it is), a view (op `t`)."""
    return _op("t")(input)


def movedim(input, source, destination):
    """`input` with axis (or axes) `source` moved to `destination`, a view (op `movedim`)."""
    return _op("movedim")(input, source, destination)


def squeeze(input, dim=None):
    """`input` without its size-1 axes (only `dim` when given), a view (op `squeeze`)."""
    return _op("squeeze")(input, dim)


def unsqueeze(input, dim):
    """`input` with a size-1 axis inserted at `dim`, a view (op `unsqueeze`)."""
    return _op("unsqueeze")(input, dim)


def flatten(input, start_dim=0, end_dim=-1):
    """`input` with axes `start_dim`..`end_dim` merged into one (op `flatten`)."""
    return _op("flatten")(input, start_dim, end_dim)


def flip(input, dims):
    """`input` reversed along each axis of `dims` (op `flip`)."""
    return _op("flip")(input, dims)


def roll(input, shifts, dims=None):
    """`input` rolled by `shifts` along `dims` (of the flattened input when None), wrapping around (op `roll`)."""
    return _op("roll")(input, shifts, dims)


def narrow(input, dim, start, length):
    """`length` entries of `input` along `dim` from `start`, a view (op `narrow`)."""
    return _op("narrow")(input, dim, start, length)


def select(input, dim, index):
    """The slice of `input` at `index` along `dim`, that axis removed, a view (op `select`)."""
    return _op("select")(input, dim, index)


def chunk(input, chunks, dim=0):
    """`input` cut into `chunks` near-equal views along `dim` (the last may be smaller) (op `chunk`)."""
    return _op("chunk")(input, chunks, dim)


def split(tensor, split_size_or_sections, dim=0):
    """`tensor` cut along `dim` into views of `split_size_or_sections` entries each (an int; the last may be smaller),
    or of the listed sizes (ops `split` / `split_with_sizes`)."""
    if isinstance(split_size_or_sections, int):
        return _op("split")(tensor, split_size_or_sections, dim)
    return _op("split_with_sizes")(tensor, list(split_size_or_sections), dim)


def tensor_split(input, indices_or_sections, dim=0):
    """`input` cut along `dim` into `indices_or_sections` near-equal views (an int) or at the listed indices
    (op `tensor_split`)."""
    return _op("tensor_split")(input, indices_or_sections, dim)


def unbind(input, dim=0):
    """The slices of `input` along `dim`, that axis removed, as a tuple of views (op `unbind`)."""
    return _op("unbind")(input, dim)


def concat(tensors, dim=0, *, out=None):
    """`cat`'s other name: the tensors joined along `dim` (op `concat`)."""
    _refuse("concat", out=out)
    return _op("concat")(tensors, dim)


def atleast_1d(*tensors):
    """Each tensor with at least one axis (one tensor in: one out) (op `atleast_1d`)."""
    return _op("atleast_1d")(*tensors)


def atleast_2d(*tensors):
    """Each tensor with at least two axes (one tensor in: one out) (op `atleast_2d`)."""
    return _op("atleast_2d")(*tensors)


def broadcast_tensors(*tensors):
    """The tensors expanded to their common broadcast shape, views (op `broadcast_tensors`)."""
    return _op("broadcast_tensors")(*tensors)


def clone(input, *, memory_format=None):
    """A copy of `input` in new memory (op `clone`); a `memory_format` is refused."""
    _refuse("clone", memory_format=memory_format)
    return _op("clone")(input)


def tril(input, diagonal=0, *, out=None):
    """The lower triangle of the last two axes, from `diagonal` down; the rest zero (op `tril`)."""
    _refuse("tril", out=out)
    return _op("tril")(input, diagonal)


def triu(input, diagonal=0, *, out=None):
    """The upper triangle of the last two axes, from `diagonal` up; the rest zero (op `triu`)."""
    _refuse("triu", out=out)
    return _op("triu")(input, diagonal)


def repeat_interleave(input, repeats=None, dim=None, *, output_size=None):
    """Each entry of `input` repeated `repeats` times along `dim` (of the flattened input when None); with `input` alone
    (a 1-D count tensor) the indices 0, 1, ... each repeated by its count (op `repeat_interleave`)."""
    _refuse("repeat_interleave", output_size=output_size)
    if repeats is None:
        return _op("repeat_interleave")(input)
    return _op("repeat_interleave")(input, repeats, dim)


def pixel_shuffle(input, upscale_factor):
    """[*, C*r*r, H, W] rearranged to [*, C, H*r, W*r], r = `upscale_factor` (op `pixel_shuffle`). Any number of leading
    dimensions, none included, and no element at all are taken; fewer than three dimensions, a factor that is not a
    whole number of at least 1, or channels r*r does not divide are a ValueError."""
    return _op("pixel_shuffle")(input, upscale_factor)


def pixel_unshuffle(input, downscale_factor):
    """[*, C, H*r, W*r] rearranged to [*, C*r*r, H, W], r = `downscale_factor` (op `pixel_unshuffle`). Any number of
    leading dimensions, none included, and no element at all are taken; fewer than three dimensions, a factor that is
    not a whole number of at least 1, or a height or width r does not divide are a ValueError."""
    return _op("pixel_unshuffle")(input, downscale_factor)


def gather(input, dim, index, *, sparse_grad=False, out=None):
    """out[i][j] = input[index[i][j]][j] for dim 0, and so on: entries read along `dim` at `index` (op `gather`)."""
    _refuse("gather", sparse_grad=sparse_grad, out=out)
    return _op("gather")(input, dim, index)


def index_select(input, dim, index, *, out=None):
    """The slices of `input` along `dim` at the 1-D `index` (op `index_select`)."""
    _refuse("index_select", out=out)
    return _op("index_select")(input, dim, index)


def gather_rows(input, dim, index, *, out=None):
    """Select slices of `input` along `dim` at the 1-D `index` (op `index_select`)."""
    _refuse("gather_rows", out=out)
    return _op("index_select")(input, dim, index)


def index_add(input, dim, index, source, *, alpha=1, out=None):
    """A copy of `input` with alpha * `source`'s slices added at `index` along `dim` (op `index_add`)."""
    _refuse("index_add", out=out)
    return _op("index_add")(input, dim, index, source, alpha)


def scatter(input, dim, index, src=None, *, value=None, reduce=None):
    """A copy of `input` with `src`'s entries (or the number `value`) written at `index` along `dim` (ops `scatter`, `full`);
    `reduce` is refused (`scatter_reduce` is the name that reduces)."""
    _refuse("scatter", reduce=reduce)
    if (src is None) == (value is None):
        raise TypeError("nbxtensor.scatter: give exactly one of src (a tensor) and value (a number)")
    if value is not None:                     # torch's value form: the number written at every index
        src = _op("full")(tuple(index.shape), value, dtype=input.nbx_dtype, device=input._device)
    return _op("scatter")(input, dim, index, src)


def scatter_add(input, dim, index, src):
    """A copy of `input` with `src`'s entries added at `index` along `dim` (op `scatter_add`)."""
    return _op("scatter_add")(input, dim, index, src)


def scatter_reduce(input, dim, index, src, reduce, *, include_self=True):
    """A copy of `input` with `src`'s entries reduced into it at `index` along `dim`: "sum", "prod", "mean", "amax" or
    "amin", `input`'s own entries counted when `include_self` (op `scatter_reduce`)."""
    return _op("scatter_reduce")(input, dim, index, src, reduce, include_self)


def select_scatter(input, src, dim, index):
    """A copy of `input` with `src` written as its slice at `index` along `dim` (op `select_scatter`)."""
    return _op("select_scatter")(input, src, dim, index)


def slice_scatter(input, src, dim=0, start=None, end=None, step=1):
    """A copy of `input` with `src` written over its slice start:end:step along `dim` (op `slice_scatter`)."""
    return _op("slice_scatter")(input, src, dim, start, end, step)
