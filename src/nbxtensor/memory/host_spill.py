"""The positions a decoding sequence spilled from the card's paged cache to host memory (point 10, the mid-decode
spill; reference GPU host + Mac 2026-11-10): the card keeps the newest positions, the oldest whole pages move here when the card may
hold no more, and each decode step's attention over them is computed here (ops/host_decode_partial.py), joined to the
card's as the reduce's last split.

Per layer, K and V in the attention's own layout [H_kv, positions, D], written ONCE per spilled page and kept in the
format the spill is made for: float32 (the default), float16, bfloat16 (its uint16 bits), or a quantised cache's codes
with the scales and zero points of their rows. A narrower format costs its own bytes a position, and each reader widens
one bounded slice at a time, never the sequence. `budget_bytes` (the serving layer's, from the profile and the user's cap:
an int, or a callable giving the bytes the spill may hold now - the share of one host budget the KV tier's parked pages
leave) bounds it, and a spill past it is refused by name. Grows by doubling up to the budget, never at max_len.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np

from nbxtensor._impl.ops.host_decode_partial import host_decode_partial, partial_of_slices
from nbxtensor.dtype.convert import bf16_bits, bf16_bits_to_f32, f32_to_bf16_bits
from nbxtensor.dtype.nbx_dtype import DType, parse_dtype

_FLOATS = {DType.float32: np.float32, DType.float16: np.float16, DType.bfloat16: np.uint16}
_CODES = {"int8": np.int8, "fp8": np.uint8, "int4_asymmetric": np.uint8}


def _rounded(x: np.ndarray, dtype) -> np.ndarray:
    """Float32 values at the precision of `dtype`, still float32: what a card's pool of that dtype would hold."""
    if dtype == DType.float16:
        return x.astype(np.float16).astype(np.float32)
    return bf16_bits_to_f32(f32_to_bf16_bits(x)) if dtype == DType.bfloat16 else x


class _Format:
    """How a spill keeps a row of K or V: float values of `dtype`, or the codes of `kv_quant` with one float32 scale a
    row and, for `int4_asymmetric`, one float32 zero point: what the card's pools hold, byte for byte (a float16 scale
    would move every value of the row)."""

    def __init__(self, dtype, kv_quant: str = "none"):
        try:
            self.dtype = parse_dtype(dtype)
        except KeyError:
            self.dtype = None
        if self.dtype not in _FLOATS:
            raise ValueError(f"ZERO FALLBACK: a host spill in {dtype!r}; it keeps float32, float16 or bfloat16")
        self.quant = "none"
        if kv_quant != "none":
            from nbxtensor._impl.ops.paged_kv_quant import validate_kv_quant_mode
            self.quant = validate_kv_quant_mode(kv_quant)
        self.name = self.dtype.name if self.quant == "none" else self.quant
        self.kept = _FLOATS[self.dtype] if self.quant == "none" else _CODES[self.quant]
        self.has_zp = self.quant == "int4_asymmetric"

    def row_bytes(self, dim: int) -> int:
        """Bytes of one row of `dim` values: one position of one KV head, K or V."""
        if self.has_zp and dim % 2:
            raise ValueError(f"ZERO FALLBACK: int4_asymmetric requires even head_dim, got {dim}")
        if self.quant == "none":
            return np.dtype(self.kept).itemsize * dim
        return dim // 2 + 4 + 4 if self.has_zp else dim + 4

    def width(self, kept_width: int) -> int:
        """The head width of rows kept `kept_width` elements wide."""
        return 2 * kept_width if self.has_zp else kept_width

    def parts(self, pages: np.ndarray, scales=None, zps=None) -> Tuple[np.ndarray, ...]:
        """(rows as kept, scales or None, zero points or None) of pages already in this format or of float pages."""
        pages = np.asarray(pages)
        if scales is not None:
            if self.quant == "none" or pages.dtype != self.kept or (zps is not None) != self.has_zp:
                raise ValueError(f"ZERO FALLBACK: {pages.dtype} codes with scales {'and' if zps is not None else 'without'}"
                                 f" zero points handed to a host spill that keeps {self.name}")
            scales = np.asarray(scales, np.float32)
            zps = None if zps is None else np.asarray(zps).astype(np.float32, copy=False)
            if any(a is not None and a.shape != pages.shape[:-1] for a in (scales, zps)):
                raise ValueError(f"HostSpill: scales {scales.shape} for codes {pages.shape}; one a row")
            return pages, scales, zps
        if zps is not None:
            raise ValueError("HostSpill: zero points without scales")
        if self.name == "bfloat16" and pages.dtype.kind != "f":
            return bf16_bits(pages), None, None
        if pages.dtype.kind != "f":
            raise ValueError(f"ZERO FALLBACK: {pages.dtype} pages without scales handed to a host spill that keeps "
                             f"{self.name}; it takes float pages, or its own format")
        return self.encode(pages)

    def encode(self, x: np.ndarray) -> Tuple[np.ndarray, ...]:
        """Float rows [..., D] as (rows as kept, scales or None, zero points or None)."""
        if self.quant != "none":
            from nbxtensor._impl.ops.paged_kv_quant import quantize_pages_numpy
            self.row_bytes(x.shape[-1])                           # an odd width of int4 is refused by name
            codes, scales, zps = quantize_pages_numpy(x, self.quant)
            return codes, scales, zps
        return (f32_to_bf16_bits(x) if self.dtype == DType.bfloat16 else x.astype(self.kept, copy=False)), None, None

    def decode(self, rows: np.ndarray, scales=None, zps=None) -> np.ndarray:
        """Rows as kept, widened to float32 [..., D]: the array itself when it is float32."""
        if self.quant != "none":
            from nbxtensor._impl.ops.paged_kv_quant import dequantize_pages_numpy
            return dequantize_pages_numpy(rows, scales, zps, self.quant, DType.float32)
        return bf16_bits_to_f32(rows) if self.dtype == DType.bfloat16 else rows.astype(np.float32, copy=False)

    def sample(self, kv_heads: int, n: int, k_dim: int, v_dim: int) -> Callable[[int, int], Tuple[np.ndarray, ...]]:
        """The reader of `n` drawn positions kept in this format (the pool's threshold measurement)."""
        rng = np.random.default_rng(0)
        k, v = (self.encode(rng.standard_normal((kv_heads, n, d)).astype(np.float32)) for d in (k_dim, v_dim))
        return lambda a, b: tuple(self.decode(*(None if x is None else x[:, a:b] for x in kept)) for kept in (k, v))


def spill_bytes_per_position(num_layers: int, kv_heads: int, k_dim: Union[int, Sequence[int]],
                             v_dim: Union[int, Sequence[int]], *, dtype=DType.float32, kv_quant: str = "none") -> int:
    """Host bytes one spilled position costs across every layer: K and V in the format the spill keeps. `k_dim` and
    `v_dim`: the head width every layer has, or one width per layer where layers differ. `dtype`: float32, float16 or
    bfloat16; `kv_quant`: `int8`, `fp8` (a byte a value and a float32 scale a row) or `int4_asymmetric` (half a byte a
    value, a float32 scale and a float32 zero point a row) in place of it. Any other is refused by name.

    Example::

        spill_bytes_per_position(2, 8, 512, 512)                  # 65536
        spill_bytes_per_position(2, 8, (256, 512), (256, 512))    # 49152
        spill_bytes_per_position(2, 8, 512, 512, dtype="float16")                # 32768
        spill_bytes_per_position(2, 8, 512, 512, kv_quant="int4_asymmetric")     # 8448
    """
    fmt = _Format(dtype, kv_quant)
    return int(kv_heads) * sum(fmt.row_bytes(w) for d in (k_dim, v_dim) for w in _per_layer(num_layers, d))


def _per_layer(num_layers: int, dim: Union[int, Sequence[int]]) -> List[int]:
    """`dim` as one width per layer; an integer, a 1-D integer ndarray or any non-text Sequence of `num_layers`
    integers. Anything else or a sequence of another length is refused by name."""
    n = int(num_layers)
    if isinstance(dim, (int, np.integer)) and not isinstance(dim, bool):
        return [int(dim)] * n
    if isinstance(dim, np.ndarray):
        if dim.ndim == 0:
            if np.issubdtype(dim.dtype, np.integer):
                return [int(dim.item())] * n
            raise TypeError(f"spill_bytes_per_position: expected integer widths, got ndarray of dtype {dim.dtype}")
        if dim.ndim != 1:
            raise ValueError(
                f"spill_bytes_per_position: expected an int or 1-D sequence of widths, got ndarray of shape {dim.shape}"
            )
        if not np.issubdtype(dim.dtype, np.integer):
            raise TypeError(f"spill_bytes_per_position: expected integer widths, got ndarray of dtype {dim.dtype}")
        if len(dim) != n:
            raise ValueError(f"spill_bytes_per_position: {len(dim)} widths for {num_layers} layers")
        return [int(d) for d in dim]
    if isinstance(dim, Sequence) and not isinstance(dim, (str, bytes, bytearray)):
        if len(dim) != n:
            raise ValueError(f"spill_bytes_per_position: {len(dim)} widths for {num_layers} layers")
        out = []
        for d in dim:
            if not (isinstance(d, (int, np.integer)) and not isinstance(d, bool)):
                raise TypeError(f"spill_bytes_per_position: expected integer widths, got {type(d).__name__}")
            out.append(int(d))
        return out
    raise TypeError(f"spill_bytes_per_position: expected an int or sequence of widths, got {type(dim).__name__}")


class HostSpill:
    """Holds the oldest spilled positions of a decoding sequence for every layer under a host budget. `k_dim`, `v_dim`:
    the widest head any layer has; a narrower layer is held at its own widths (`fit`). `dtype`, `kv_quant`: the format
    the positions are kept in (`spill_bytes_per_position`), the cache's own to keep its pages bit for bit."""

    def __init__(self, num_layers: int, kv_heads: int, k_dim: int, v_dim: int, budget_bytes, *, dtype=DType.float32,
                 kv_quant: str = "none"):
        self.format = _Format(dtype, kv_quant)
        self.dtype, self.kv_quant = self.format.dtype, self.format.quant
        self.num_layers, self.kv_heads, self.k_dim, self.v_dim = int(num_layers), int(kv_heads), int(k_dim), int(v_dim)
        self._budget = budget_bytes if callable(budget_bytes) else (lambda b=int(budget_bytes): b)
        self.clear()
        self._k_dims = [self.k_dim] * self.num_layers        # each layer's own widths (`fit`)
        self._v_dims = [self.v_dim] * self.num_layers

    def fit(self, layer: int, k_dim: int, v_dim: int) -> None:
        """Layer `layer`'s keys and values are `k_dim` and `v_dim` wide: `position_bytes` and `reach` count it so.
        Refused by name: wider than the spill was made for, or another width than the positions the layer holds."""
        now, new = (self._k_dims[layer], self._v_dims[layer]), (int(k_dim), int(v_dim))
        if new == now:
            return
        if new[0] > self.k_dim or new[1] > self.v_dim:
            raise RuntimeError(f"ZERO FALLBACK: layer {layer} spills heads {new} wide; the host spill was made for "
                               f"{(self.k_dim, self.v_dim)}")
        if self.held[layer]:
            raise RuntimeError(f"ZERO FALLBACK: layer {layer} spills heads {new} wide; the {self.held[layer]} positions "
                               f"it holds are {now}")
        self._k_dims[layer], self._v_dims[layer] = new
        for arrs in self._arrays():
            arrs[layer] = None

    def position_bytes(self) -> int:
        """Host bytes one spilled position costs across every layer, each at its own widths, in the format kept."""
        return spill_bytes_per_position(self.num_layers, self.kv_heads, self._k_dims, self._v_dims, dtype=self.dtype,
                                        kv_quant=self.kv_quant)

    @property
    def budget_bytes(self) -> int:
        return int(self._budget())

    def reach(self) -> int:
        """Positions the budget can hold now."""
        return self.budget_bytes // self.position_bytes()

    @property
    def length(self) -> int:
        return self.held[0]

    def nbytes(self) -> int:
        """Host bytes of every array the spill holds: K, V, scales and zero points, grown room included."""
        return sum(a.nbytes for arrs in self._arrays() for a in arrs if a is not None)

    def holds(self, dtype, kv_quant: str = "none") -> bool:
        """Whether a cache of `dtype` and `kv_quant` hands its pages over as they are (True), or widened to float32
        because that is what this spill keeps (False). Any other pair of formats is refused by name."""
        theirs = _Format(dtype, kv_quant)
        if theirs.name == self.format.name:
            return True
        if self.format.name == "float32":
            return False
        raise RuntimeError(f"ZERO FALLBACK: a cache in {theirs.name} spills to a host spill that keeps "
                           f"{self.format.name}; make the spill in the cache's format, or in float32")

    def append(self, layer: int, k_pages: np.ndarray, v_pages: np.ndarray, *, k_scales: Optional[np.ndarray] = None,
               v_scales: Optional[np.ndarray] = None, k_zps: Optional[np.ndarray] = None,
               v_zps: Optional[np.ndarray] = None) -> None:
        """Layer `layer`'s next spilled pages, in position order: [pages, H_kv, page_tokens, D] as the card pool holds
        them, laid out once here. Float pages are converted to the spill's format; pages already in it are kept bit for
        bit: `uint16` bits in bfloat16, and for a quantised spill the codes with their scales (and zero points)
        [pages, H_kv, page_tokens]. Anything else is refused by name, before anything is kept."""
        fmt, n = self.format, int(k_pages.shape[0]) * int(k_pages.shape[2])
        k_new = fmt.parts(k_pages, k_scales, k_zps)
        v_new = fmt.parts(v_pages, v_scales, v_zps)
        if k_pages.shape[:3] != v_pages.shape[:3] or k_pages.shape[1] != self.kv_heads:
            raise ValueError(f"HostSpill.append: keys {k_pages.shape} and values {v_pages.shape}; the same pages of "
                             f"{self.kv_heads} KV heads")
        self.fit(layer, fmt.width(k_new[0].shape[3]), fmt.width(v_new[0].shape[3]))
        end = self.held[layer] + n
        if end > self.reach():
            raise RuntimeError(f"ZERO FALLBACK: spilling to {end} positions in host memory; the host budget "
                               f"({self.budget_bytes / 2 ** 20:.0f} MB, {self.position_bytes()} bytes a position across "
                               f"{self.num_layers} layers) holds {self.reach()} - the request is past the cache's reach")
        cap = 0 if self.k[layer] is None else self.k[layer].shape[1]
        new_cap = min(max(end, 2 * cap), self.reach()) if end > cap else cap
        for arrs, pages in zip(self._arrays(), (k_new[0], v_new[0], k_new[1], v_new[1], k_new[2], v_new[2])):
            if pages is None:
                continue
            if end > cap:
                grown = np.zeros((self.kv_heads, new_cap, *pages.shape[3:]), pages.dtype)
                if arrs[layer] is not None:
                    grown[:, :self.held[layer]] = arrs[layer][:, :self.held[layer]]
                arrs[layer] = grown
            # [pages, H_kv, P, ...] -> [H_kv, pages * P, ...]
            arrs[layer][:, self.held[layer]:end] = pages.swapaxes(0, 1).reshape(self.kv_heads, n, *pages.shape[3:])
        self.held[layer] = end

    def _arrays(self) -> Tuple[List[Optional[np.ndarray]], ...]:
        """Every per-layer list of host arrays, positions on axis 1."""
        return self.k, self.v, self.k_scales, self.v_scales, self.k_zps, self.v_zps

    def _slice(self, layer: int, a: int, b: int) -> Tuple[Optional[np.ndarray], ...]:
        """Positions [a, b) of each of the layer's arrays as they are kept, in the order of `_arrays`."""
        return tuple(None if arrs[layer] is None else arrs[layer][:, a:b] for arrs in self._arrays())

    def _read(self, layer: int, a: int, b: int) -> Tuple[np.ndarray, np.ndarray]:
        """Positions [a, b) as float32 (k, v) [H_kv, b - a, D]: views of a float32 spill, else widened copies."""
        k, v, ks, vs, kz, vz = self._slice(layer, a, b)
        return self.format.decode(k, ks, kz), self.format.decode(v, vs, vz)

    def partial(self, layer: int, q: np.ndarray, groups: int, scale: float, first: int = 0):
        """The attention partial of query rows q [H, D] (float32, rounded as the card reads them) over this layer's
        spilled positions from `first` on (acc, m, l); none at or past it: the merge's neutral partial. Positions kept
        in another format than float32 are widened a slice at a time (`partial_of_slices`)."""
        k_dim, v_dim = self._k_dims[layer], self._v_dims[layer]
        if self.k[layer] is None:
            return host_decode_partial(q, np.zeros((self.kv_heads, 0, k_dim), np.float32),
                                       np.zeros((self.kv_heads, 0, v_dim), np.float32), 0, groups, scale)
        a = min(max(int(first), 0), self.held[layer])
        # the scores take, at once, at most what the budget leaves beside the spilled positions themselves
        left = max(0, self.budget_bytes - self.nbytes())
        if self.format.name == "float32":
            return host_decode_partial(q, self.k[layer][:, a:], self.v[layer][:, a:], self.held[layer] - a, groups,
                                       scale, scores_bytes=left)
        if q.shape != (self.kv_heads * groups, k_dim):
            raise ValueError(f"HostSpill.partial: q {q.shape} against {self.kv_heads} KV heads x {groups}, {k_dim} wide")
        return partial_of_slices(q, lambda x, y: self._read(layer, a + x, a + y), v_dim, self.held[layer] - a, groups,
                                 scale, left, f"host_decode_partial.{self.format.name}",
                                 lambda n: self.format.sample(self.kv_heads, n, k_dim, v_dim))

    def blocks(self, layer: int, positions: int, *, stored: bool = False):
        """This layer's spilled positions in order, as (k, v) float32 [H_kv, n, D] of at most `positions` positions
        each (views of a float32 spill, else that block alone widened) - what a prefill chunk hands back to the card
        block by block (memory/paged_kv.py: many query rows over every spilled position is the card's work; `partial` is
        the decode step's one row). `stored`: the block as it is kept instead, (k, v, k_scales, v_scales, k_zps, v_zps)
        views, None where the format has none; `append` takes them back bit for bit."""
        if int(positions) <= 0:
            raise ValueError(f"HostSpill.blocks: blocks of {positions} positions")
        for a in range(0, self.held[layer], int(positions)):
            b = min(a + int(positions), self.held[layer])
            yield self._slice(layer, a, b) if stored else self._read(layer, a, b)

    def turn_keys(self, layer: int, start: int, end: int, turn, shift: int, round_dtype) -> None:
        """Layer `layer`'s keys [start, end) turned by `shift` positions where they are: widened, turned
        (`turn.turn(keys, shift)`), rounded to `round_dtype` and kept again in the spill's format. The caller cuts a
        long interval: [start, end) is widened whole."""
        if not 0 <= start <= end <= self.held[layer]:
            raise RuntimeError(f"ZERO FALLBACK: turning positions {start} to {end} of the host spill; it holds "
                               f"{self.held[layer]}")
        k, _, ks, _, kz, _ = self._slice(layer, start, end)
        turned = _rounded(turn.turn(self.format.decode(k, ks, kz), shift), round_dtype)
        for kept, new in zip((k, ks, kz), self.format.encode(turned)):
            if new is not None:
                kept[...] = new

    def truncate(self, length: int) -> None:
        """Keep the first `length` spilled positions (a session's matched prefix)."""
        if length > self.length:
            raise RuntimeError(f"ZERO FALLBACK: truncating the host spill to {length} positions; it holds {self.length}")
        self.held = [min(h, int(length)) for h in self.held]

    def evict(self, start: int, count: int) -> None:
        """Drop the spilled positions `[start, start + count)` of every layer; the later ones move down, bit for bit
        (`PagedKVCache.evict` turns the keys)."""
        start, count = int(start), int(count)
        if start < 0 or count <= 0 or start + count > self.length:
            raise RuntimeError(f"ZERO FALLBACK: evicting positions {start} to {start + count} of the host spill; it "
                               f"holds {self.length}")
        for i, held in enumerate(self.held):
            for arrs in self._arrays():
                if arrs[i] is not None:                  # numpy copies overlapping slices as if through a copy
                    arrs[i][:, start:held - count] = arrs[i][:, start + count:held]
            self.held[i] = held - count

    def clear(self) -> None:
        self.k: List[Optional[np.ndarray]] = [None] * self.num_layers
        self.v: List[Optional[np.ndarray]] = [None] * self.num_layers
        self.k_scales: List[Optional[np.ndarray]] = [None] * self.num_layers     # [H_kv, positions], quantised only
        self.v_scales: List[Optional[np.ndarray]] = [None] * self.num_layers
        self.k_zps: List[Optional[np.ndarray]] = [None] * self.num_layers        # int4_asymmetric only
        self.v_zps: List[Optional[np.ndarray]] = [None] * self.num_layers
        self.held = [0] * self.num_layers                                        # positions each layer holds

__all__ = [
    "spill_bytes_per_position",
    "HostSpill",
]
