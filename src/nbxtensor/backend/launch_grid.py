"""The per-axis ceiling of a launch grid, and the cuts that keep a legitimate shape under it.

The ceiling is CUDA's: a grid has at most 2**31 - 1 blocks along x and 65535 along y and z (CUDA Programming Guide,
"Compute Capabilities", the technical specification table). HIP documents blocks x threads < 2**32 per axis and Metal a
32-bit thread position, both declared by their drivers (`Driver.grid_item_bits`); neither documents 65535. A cut is
exact on every backend, so it is made at the one number everywhere, and only the CUDA driver refuses past it
(`Driver.grid_axis_limits`).

`cuLaunchKernel` takes no grid offset: work past the ceiling is launched as several grids over narrowed views
(`axis_slices`), or as one grid of larger tiles (`block_within`, `tiles_within`) where the kernel takes its tile as a
constant. Under the ceiling every function here gives back what it was given: same tensors, same tile, one launch.
"""
from __future__ import annotations

from typing import Iterator, Tuple

__all__ = ["AXIS_LIMIT", "axis_spans", "axis_slices", "block_within", "tiles_within"]

#: The most blocks one launch may have along grid axis 1 or 2.
AXIS_LIMIT = 65535


def axis_spans(extent: int, per: int = 1, step: int = 1) -> Iterator[Tuple[int, int]]:
    """(start, length) of each launch covering `extent` items whose axis takes `per` blocks an item: one span while it
    fits `AXIS_LIMIT`, else spans of the most items that fit, a multiple of `step` each (the last one excepted).
    No span for no item."""
    extent, per = int(extent), int(per)
    if extent <= 0:
        return
    if extent * per <= AXIS_LIMIT:
        yield 0, extent
        return
    most = AXIS_LIMIT // per // step * step
    if most < 1:
        from nbxtensor.errors import LaunchTooWide
        raise LaunchTooWide(f"ZERO FALLBACK: {step} item(s) of {per} blocks each pass the {AXIS_LIMIT} blocks of a grid "
                            f"axis; no cut along this axis fits")
    for start in range(0, extent, most):
        yield start, min(most, extent - start)


def axis_slices(extent: int, *tensors, per: int = 1, dim: int = 0) -> Iterator[tuple]:
    """(length, *tensors) of each launch covering `extent` items of dimension `dim`, the tensors narrowed to the span.
    The tensors themselves while one launch holds them all; None, and a tensor broadcast along `dim` (one item, or a
    zero stride), are given back whole."""
    for start, length in axis_spans(extent, per):
        if length == extent:
            yield (length, *tensors)
            return
        yield (length, *(t if t is None or t.shape[dim] == 1 or t.stride(dim) == 0 else t.narrow(dim, start, length)
                         for t in tensors))


def block_within(extent: int, block: int) -> int:
    """`block`, doubled until `extent` elements take at most `AXIS_LIMIT` blocks of it."""
    block = int(block)
    while -(-int(extent) // block) > AXIS_LIMIT:
        block *= 2
    return block


def tiles_within(rows: int, block_rows: int, cols: int, block_cols: int) -> Tuple[int, int]:
    """The 2-D tile (block_rows, block_cols), doubled along the columns then the rows until the tiles of a
    `rows` x `cols` plane, numbered along ONE grid axis, are at most `AXIS_LIMIT`."""
    rows, cols, block_rows, block_cols = int(rows), int(cols), int(block_rows), int(block_cols)
    while -(-rows // block_rows) * -(-cols // block_cols) > AXIS_LIMIT:
        if block_cols < cols:
            block_cols *= 2
        else:
            block_rows *= 2
    return block_rows, block_cols
