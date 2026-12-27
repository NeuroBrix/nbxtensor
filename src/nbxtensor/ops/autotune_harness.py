"""The kernel-level harness of a certification: a key's operands drawn, the launch that forms it, its float64
reference, and every candidate configuration launched, measured against the reference and timed.

A certifier asks, for one autotune key of one kernel, which configuration to serve. This module answers the tensor half:

- `synthesize(qual, tuner, key, rng, ...)`: (call, oracle_fn, output argument) - a callable that runs the kernel's own
  wrapper on operands of the key's shapes and dtypes (so the wrapper forms the key itself), and a LAZY callable that
  computes the reference of the same operands (`oracles.fp64`). A key is drawn at the size that forms it: a GEMM at a
  row count whose launch forms its bucket (`gemm_rows`), a padded-row class at the shortest row of the class, then at
  its fewest rows, where the caller's capacity cannot hold its top (`Room`), an element-wise class at its floor
  likewise.
- `key_operands(qual, tuner, key)`: the (shape, dtype) of every operand and of the output that `synthesize` draws, read
  from the same key fields, for a caller that prices a key before any draw.
- `LaunchUnderTest`: the intercepted launch, run once per candidate - its output poisoned (0xFF: NaN in every float
  dtype) before each, launched, synchronised, its deviation read on the reference's windows only - then timed.
- `launch_oracle`: the reference of THE LAUNCH the autotuner sees, from its own operands, for a kernel the screen
  row-windows (a product the wrapper streams in bands is proven band by band).
- `unit_runs`, `time_launch`, `witness_ms`, `candidate_configs`, `stored_config`, `config_dict`.

An operand is drawn at the KERNEL'S width through a bounded chunk (bf16 as its bits in a uint16 array, `Synth`): the
host holds the operand once, never a float32 copy beside it. The caller decides which keys, at which tolerance, under
which timing protocol, against which memory budget, and writes the result; this module never does.

Moved from the NeuroBrix certifier (2026-11-12).
"""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from nbxtensor.dtype import itemsize as _isz
from nbxtensor.dtype.convert import bf16_bits_to_f32, f32_to_bf16_bits
from nbxtensor.ops import autotune_certified as C
from nbxtensor.ops.autotune_bucket import LAYER_NORM_ROWS, REDUCE_ROWS, RMS_NORM_ROWS, SOFTMAX_ROWS, class_floor
from nbxtensor.ops.oracles import fp64 as F
from nbxtensor.errors import KeyTooLargeForClass
from nbxtensor._impl.kernel_identity import name_of as _name_of

__all__ = ["CONTRACT_HALF_FAMILIES", "NP_DTYPES", "INTEGRAL", "Synth", "ArgSpec", "draw", "spec", "upload",
           "KeyTooLargeForClass", "Room",
           "shortest_row", "gemm_rows", "key_operands", "synthesize", "launch_oracle", "LaunchUnderTest",
           "launch_and_measure", "unit_runs", "fused_moe_unit_runs", "time_launch", "witness_ms", "candidate_configs",
           "stored_config", "config_dict",
           "conv_widths", "gdr_drawn_at", "output_tolerance", "timer"]

#: The numpy array every dtype a key carries is drawn into: bf16 as its BITS (uint16), Triton's `int1` as a boolean.
#: Every name `autotune_certified` recognises must be drawable here, or a key carrying it is recognised and then
#: unsynthesisable (a batched GEMM's bias is a `uint8` attention mask on some models).
NP_DTYPES = {"fp16": np.float16, "bf16": np.uint16, "fp32": np.float32, "fp64": np.float64,
             "uint8": np.uint8, "uint16": np.uint16, "uint32": np.uint32, "uint64": np.uint64,
             "int1": np.bool_, "int8": np.int8, "int16": np.int16,
             "int32": np.int32, "int64": np.int64, "bool": np.bool_}

#: The integral dtypes: a mask or an index, drawn as zeros and ones.
INTEGRAL = {"uint8", "uint16", "uint32", "uint64", "int1", "int8", "int16", "int32", "int64", "bool"}

#: A key's dtype spelling where Tensor's differs (Triton's `int1` is a boolean tensor).
_SPEC_NBX = {"int1": "bool"}

#: The batch a batched GEMM key is drawn at.
_BMM_BATCH = 2

_HALF = ("fp16", "bf16", "fp32")


def _nbx(name: str):
    from nbxtensor.dtype.nbx_dtype import DType
    return {"fp16": DType.float16, "bf16": DType.bfloat16, "fp32": DType.float32}[name]


class Synth(np.ndarray):
    """An array that remembers the dtype name its values belong to (`key_dtype`). numpy has no bfloat16: a bf16
    operand is carried as its BITS, in a uint16 array at the kernel's own width, and its numbers are read through
    `oracles.fp64.values`, which decodes them exactly (a bf16 value is exact in float32 and float64)."""

    def __new__(cls, arr, key_dtype):
        obj = np.asarray(arr).view(cls)
        obj.key_dtype = key_dtype
        return obj

    def __array_finalize__(self, obj):
        if obj is not None:
            self.key_dtype = getattr(obj, "key_dtype", None)

    def astype(self, dtype, *args, **kwargs):
        # bf16 BITS cast to a float are integers, not values: refused by name, never read silently
        if getattr(self, "key_dtype", None) == "bf16" and np.dtype(dtype).kind == "f":
            raise TypeError("a bf16 operand is carried as its bits: read its numbers through "
                            "oracles.fp64.values(), not astype")
        return super().astype(dtype, *args, **kwargs)


class ArgSpec:
    """An operand known by its shape and dtype only (`synthesize(values=False)`)."""
    __slots__ = ("shape", "dtype_name")

    def __init__(self, shape, dtype_name):
        self.shape, self.dtype_name = tuple(int(v) for v in shape), dtype_name


def _known(dtype_name: str) -> None:
    if dtype_name not in NP_DTYPES:
        # no fallback: float32 for an unknown dtype would certify another key than the one asked for
        raise RuntimeError(
            f"certify: no synthesis for dtype {dtype_name!r}. A key carrying it cannot be proven until this table "
            f"knows it; defaulting to float32 would certify a different key than the one asked for.")


def draw(rng, shape, dtype_name, scale=0.1) -> Synth:
    """An operand of `shape` at the kernel's width: an integral one zeros and ones, a float one a normal sample times
    `scale`, drawn in float32 (float64 for fp64) through a 1 MB chunk and written at its width (bf16 rounded to
    nearest, ties to even). The generator fills sequentially, so the chunks are the whole draw's values, bit for bit."""
    _known(dtype_name)
    if dtype_name in INTEGRAL:
        a = rng.integers(0, 2, size=shape, dtype=np.int8)
        return Synth(a.astype(NP_DTYPES[dtype_name], copy=False), dtype_name)
    kind = np.float64 if dtype_name == "fp64" else np.float32
    out = np.empty(shape, dtype=NP_DTYPES[dtype_name])
    flat = out.reshape(-1)
    step = 1 << 18
    for i in range(0, flat.size, step):
        chunk = rng.standard_normal(min(step, flat.size - i), dtype=kind)
        chunk *= kind(scale)
        flat[i:i + step] = f32_to_bf16_bits(chunk) if dtype_name == "bf16" else chunk
    return Synth(out, dtype_name)


def spec(rng, shape, dtype_name, scale=0.1) -> ArgSpec:
    """`draw`'s signature, no draw: the same refusal of a dtype the table cannot build."""
    _known(dtype_name)
    return ArgSpec(shape, dtype_name)


def upload(a):
    """The Tensor the kernel receives, at the dtype the key names: a bf16 operand IS its bits (`from_numpy`'s
    dtype names the dtype the bits already are), an `ArgSpec` an empty tensor of its shape."""
    from nbxtensor.tensor import Tensor
    import nbxtensor.tensor as _nt
    from nbxtensor.dtype.nbx_dtype import DType
    if isinstance(a, ArgSpec):
        return _nt.empty(a.shape, dtype=_SPEC_NBX.get(a.dtype_name, a.dtype_name))
    if getattr(a, "key_dtype", None) == "bf16":
        return Tensor.from_numpy(np.ascontiguousarray(np.asarray(a)), dtype=DType.bfloat16)
    return Tensor.from_numpy(np.ascontiguousarray(np.asarray(a)))


def _upload_conv_weight(a, groups):
    """A convolution weight in the order the loader stores it on this arch (`launch_keys.conv_weight_layout`): a KRSC
    weight is timed and checked as the run reads it, the logical (K, C, R, S) tensor over channels-innermost memory."""
    from nbxtensor.ops import launch_keys as _lk
    from nbxtensor.tensor import Tensor
    import nbxtensor.tensor as _nt
    from nbxtensor.dtype.nbx_dtype import DType
    if not _lk.conv_weight_krsc(tuple(a.shape), groups, False, _lk.conv_weight_layout()):
        return upload(a)
    K, Cg, R, S = a.shape
    if isinstance(a, ArgSpec):
        return _nt.empty((K, R, S, Cg), dtype=_SPEC_NBX.get(a.dtype_name, a.dtype_name)).permute(0, 3, 1, 2)
    bits = np.ascontiguousarray(np.asarray(a).transpose(0, 2, 3, 1))
    if getattr(a, "key_dtype", None) == "bf16":
        return Tensor.from_numpy(bits, dtype=DType.bfloat16).permute(0, 3, 1, 2)
    return Tensor.from_numpy(bits).permute(0, 3, 1, 2)


# ---------------------------------------------------------------------------------------------------------------------
# the size a key is drawn at
# ---------------------------------------------------------------------------------------------------------------------

def shortest_row(feat: int) -> Optional[int]:
    """The shortest row length that forms the padded-row class `feat` (`launch_keys.softmax_feat_bucket`: every length
    of (feat/2, feat] forms it), or None when no shorter row does. Every configuration's tile, register budget and
    pruning are the padded row's, so it stands for the class as well as any."""
    from nbxtensor.ops.launch_keys import softmax_feat_bucket
    shortest = feat // 2 + 1 if feat > 1 else 1
    return shortest if softmax_feat_bucket(shortest) == feat else None


class Room:
    """The bytes a key may be drawn at on a discrete card: `card` the card's bytes, `usable` the share of it the caller
    plans against. Room() is unbounded (no card: a unified-memory device is bounded by the caller's own price)."""

    def __init__(self, card: Optional[int] = None, usable: Optional[int] = None):
        self.card = None if card is None else int(card)
        self.usable = self.card if usable is None else int(usable)

    def refuse(self, specs, what: str) -> None:
        """Refuse `specs` ((shape, dtype) of every operand AND the output) over the usable bytes."""
        if self.card is None:
            return
        asked = sum(int(np.prod(shape, dtype=np.int64)) * _isz.itemsize(_isz.from_autotune_key(dt))
                    for shape, dt in specs)
        if asked > self.usable:
            raise KeyTooLargeForClass(asked, self.card, what, usable=self.usable)

    def row_shape(self, rows: int, feat: int, in_dt, out_dt: str, what: str, reduced: bool = False,
                  ladder: Optional[str] = None) -> Tuple[int, int]:
        """The (rows, row length) a padded-row key is drawn at, the first that fits: the class's top; its shortest row
        (`shortest_row`) at the same rows; that row at the fewest rows of their class on `ladder`, the ladder the
        kernel's launch reads (`autotune_bucket.class_floor`; None: the rows are exact and stay). Nothing fitting is
        refused. `in_dt`: the dtype of the operand of that shape, or a tuple of them. A `reduced` row's output is one
        value."""
        if self.card is None:
            return rows, feat
        size = lambda dt: _isz.itemsize(_isz.from_autotune_key(dt))  # noqa: E731
        x, y = sum(size(dt) for dt in ((in_dt,) if isinstance(in_dt, str) else in_dt)), size(out_dt)
        asked = lambda count, length: count * (length * x + (1 if reduced else length) * y)  # noqa: E731
        if asked(rows, feat) <= self.usable:
            return rows, feat
        shortest = shortest_row(feat)
        if shortest is not None:
            for count in (rows,) if ladder is None else (rows, class_floor(ladder, rows)):
                if asked(count, shortest) <= self.usable:
                    return count, shortest
        raise KeyTooLargeForClass(asked(rows, feat), self.card, what, usable=self.usable)

    def ew_count(self, top: int, dt: str, what: str) -> int:
        """The elements an element-wise class is drawn at: its top where the copy's in and out fit, else its floor
        (`autotune_bucket.class_floor`, the fewest that form it); a floor that does not fit is refused."""
        if self.card is None:
            return top
        per = 2 * _isz.itemsize(_isz.from_autotune_key(dt))
        if top * per <= self.usable:
            return top
        floor = class_floor("elements", top)
        if floor * per > self.usable:
            raise KeyTooLargeForClass(floor * per, self.card, what)
        return floor


def gemm_rows(key: tuple, dts, unit_keyed: bool = False) -> int:
    """The row count a GEMM key is drawn at: the largest whose launch forms the key
    (`launch_keys.gemm_row_representative`), not the bucket's top - there the matrix unit may take the GEMM and the
    wrapper never reaches the autotuner. A key no row count forms is refused."""
    from nbxtensor.ops import launch_keys as LK
    from nbxtensor.dtype.nbx_dtype import DType
    a = _nbx(dts[0]) if dts and dts[0] in _HALF else DType.float16
    b = _nbx(dts[1]) if len(dts) > 1 and dts[1] in _HALF else a
    m = LK.gemm_row_representative(int(key[0]), a, b, unit_keyed)
    if m is None:
        raise ValueError(f"no row count forms the GEMM key {key}: the matrix unit takes every M of bucket {key[0]} "
                         f"- a census defect, the key should not exist")
    return m


def conv_widths(key: tuple, x_dt: str, w_dt: str) -> Tuple[int, int]:
    """The (input, output) widths a conv key is drawn at (`launch_keys.conv_width_representative`): a one-row conv's
    key holds its W bucket's top, where the matrix unit may take it; drawn there the FMA kernel the key names never
    ran. A key no width forms is refused."""
    from nbxtensor.ops import launch_keys as LK
    from nbxtensor.dtype.nbx_dtype import DType
    (n, _ci, h, w, co, oh, ow, kh, kw, _sh, sw, _ph, pw, _dh, dw, groups) = [int(v) for v in key[:16]]
    if not (h == 1 and oh == 1):
        return w, ow                                # a 2-D conv's key holds a width (and a batch) whose launch forms it
    x = _nbx(x_dt) if x_dt in _HALF else DType.float16
    wd = _nbx(w_dt) if w_dt in _HALF else x
    x, wd = LK.conv_dtypes(x, wd)
    rep = LK.conv_width_representative(n, h, w, co, oh, kw, sw, pw, dw, groups, x, wd, kh)
    if rep is None:
        raise ValueError(f"no width forms the conv key {key}: the matrix unit takes every width of its W bucket "
                         f"- a census defect, the key should not exist")
    return rep


# ---------------------------------------------------------------------------------------------------------------------
# what a key draws: its operands, read from the key's fields
# ---------------------------------------------------------------------------------------------------------------------
def _ops_mm(short, key, dts, out_dt, d):
    M, N, K = gemm_rows(key, dts, unit_keyed=True), int(key[1]), int(key[2])
    ins = [("a", (M, K), d(0)), ("b", (K, N), d(1))] + ([("bias", (N,), d(2))] if short == "matmul.addmm" else [])
    return {"family": "mm", "inputs": ins, "out": ((M, N), out_dt), "mnk": (M, N, K), "batch": 1,
            "row_windowed_launch": True}


def _bmm_given(key: tuple, dts) -> str:
    """The dtype the caller of a batched product without bias gives its first operand: the key's own, or the half its
    output is stored in when the wrapper widens that operand in memory for the launch (`launch_keys.bmm_dtypes`: an fp16
    product on hardware without native bf16 is keyed fp32 x fp16 -> fp16, which an fp32 operand never forms)."""
    widened = tuple(dts[:3]) == ("fp32", "fp16", "fp16") and not (len(key) > 5 and key[5] is True)
    return "fp16" if widened or not dts else dts[0]


def _ops_bmm(short, key, dts, out_dt, d):
    M, N, K = gemm_rows(key, dts), int(key[1]), int(key[2])
    B = _BMM_BATCH
    given = _bmm_given(key, dts)
    ins = [("a", (B, M, K), d(0)), ("b", (B, K, N), d(1))] + ([("a_given", (B, M, K), given)] if given != d(0) else [])
    if len(key) > 5 and isinstance(key[5], bool) and key[5]:
        ins.append(("bias", (B, M, N), d(3, d(0))))
    return {"family": "mm", "inputs": ins, "out": ((B, M, N), out_dt), "mnk": (M, N, K), "batch": B,
            "row_windowed_launch": False}


def _ops_flash(short, key, dts, out_dt, d):
    from nbxtensor._impl.ops.attention_wrappers import flash_route_heads
    tq, tk, hd = int(key[0]), int(key[1]), int(key[2])
    B, H = 1, flash_route_heads(tq, tk, hd, d(0), d(1), d(2))
    ins = [("q", (B, H, tq, hd), d(0)), ("k", (B, H, tk, hd), d(1)), ("v", (B, H, tk, hd), d(2))]
    if d(3) != d(0):
        ins.append(("mask", (B, H, tq, tk), d(3)))
    return {"family": "attention", "inputs": ins, "out": ((B, H, tq, hd), d(0)), "mnk": (tq, hd, 2 * tk),
            "batch": B * H, "row_windowed_launch": True}


def _ops_rows(short, key, dts, out_dt, d):
    """softmax, row reductions, row norms and group norm: rows of the padded row."""
    rows, feat = int(key[0]), int(key[1])
    ins = [("x", (rows, feat), d(0))]
    if short in ("layernorm.forward", "rmsnorm.forward"):
        ins += [("w", (feat,), d(1))] if bool(key[2]) else []
        ins += [("b", (feat,), d(2))] if short == "layernorm.forward" and bool(key[2]) and bool(key[3]) else []
    if short == "groupnorm.forward":
        ins += ([("w", (rows,), d(2))] if bool(key[2]) else []) + ([("b", (rows,), d(3))] if bool(key[3]) else [])
    family = "rownorm" if "norm" in short else "softmax"
    out = (rows,) if short in ("mean.forward", "sum.forward", "amax.forward") else (rows, feat)
    return {"family": family, "inputs": ins, "out": (out, out_dt), "mnk": (rows, feat, 1), "batch": 1,
            "row_windowed_launch": True}


def _ops_ew(short, key, dts, out_dt, d):
    n = int(key[0])
    return {"family": "elementwise", "inputs": [("x", (n,), d(0))], "out": ((n,), out_dt), "mnk": (n, 1, 1),
            "batch": 1, "row_windowed_launch": False}


def _ops_gemv(short, key, dts, out_dt, d):
    N, K = int(key[0]), int(key[1])
    ins = [("mat", (N, K), d(0)), ("vec", (K,), d(1))] + ([("bias", (N,), d(2))] if short == "addmv" else [])
    return {"family": "gemv", "inputs": ins, "out": ((N,), out_dt), "mnk": (1, N, K), "batch": 1,
            "row_windowed_launch": False}


def _ops_moe(short, key, dts, out_dt, d):
    N, K, nv, n_exp = int(key[0]), int(key[1]), int(key[2]), int(key[3])
    return {"family": "moe", "inputs": [("x", (nv, K), d(0)), ("w", (n_exp * N, K), d(0)), ("score", (nv,), d(0)),
                                        ("route", (nv,), "int64")],
            "out": ((nv, N), d(0)), "mnk": (nv, N, K), "experts": n_exp}


def _ops_conv(short, key, dts, out_dt, d):
    (n, ci, h, w, co, oh, ow, kh, kw, sh, sw, ph, pw, dh, dw, groups) = [int(v) for v in key[:16]]
    ci_g = ci // max(groups, 1)
    return {"family": "conv", "inputs": [("x", (n, ci, h, w), d(0)), ("w", (co, ci_g, kh, kw), d(1))],
            "out": ((n, co, oh, ow), out_dt), "geometry": (n, ci, h, w, co, oh, ow, ci_g, kh, kw, ph, pw)}


def _ops_depthwise(short, key, dts, out_dt, d):
    (c, h, w, oh, ow, kh, kw, sh, sw, ph, pw) = [int(v) for v in key[:11]]
    return {"family": "conv", "inputs": [("x", (1, c, h, w), d(0)), ("w", (c, 1, kh, kw), d(1))],
            "out": ((1, c, oh, ow), out_dt), "geometry": (1, c, h, w, c, oh, ow, 1, kh, kw, ph, pw)}


_ROWS = ("softmax.forward", "softmax.forward_looped", "layernorm.forward",
         "rmsnorm.forward", "mean.forward", "sum.forward", "amax.forward",
         "groupnorm.forward")
_KEY_OPERANDS = {"matmul": _ops_mm, "matmul.addmm": _ops_mm, "baddbmm": _ops_bmm,
                 "attention.flash_m8n8k4": _ops_flash, "attention.flash.forward": _ops_flash,
                 "elementwise.launch": _ops_ew, "gemv_vec": _ops_gemv, "addmv": _ops_gemv,
                 "fused_moe": _ops_moe, "conv2d.forward": _ops_conv,
                 "depthwise_conv2d": _ops_depthwise, **{k: _ops_rows for k in _ROWS}}


def key_operands(qual: str, tuner, key: tuple) -> Optional[Dict[str, Any]]:
    """The operands `synthesize` draws for `key`: {"family", "inputs": [(name, shape, dtype)], "out": (shape, dtype),
    and the geometry its reference is windowed on ("mnk", "batch", "row_windowed_launch"; "experts"; "geometry")}, read
    from the same key fields as the synthesis, so a price and the synthesis cannot disagree. None for a kernel this
    module does not price."""
    short = qual
    ops = _KEY_OPERANDS.get(short)
    if ops is None:
        return None
    dts = C.key_dtypes(key)
    d = lambda i, default="fp16": (dts[i] if len(dts) > i else default)   # noqa: E731
    return ops(short, key, dts, C.output_dtype(tuner, key), d)


# ---------------------------------------------------------------------------------------------------------------------
# the synthesis, per kernel family
# ---------------------------------------------------------------------------------------------------------------------
class _Key:
    """One key being synthesised: its fields, its dtypes, the generator, the room, whether values are drawn."""

    def __init__(self, qual, key, rng, room, values, filed, out_dt):
        self.key, self.rng, self.room, self.values = key, rng, room, values
        self.filed, self.out_dt = filed, out_dt
        self.dts, self.short = C.key_dtypes(key), qual

    def d(self, i: int, default):
        return self.dts[i] if len(self.dts) > i else default

    def arr(self, shape, dt):
        return (draw if self.values else spec)(self.rng, shape, dt)


def _mm(k):
    from nbxtensor._impl.ops import linalg_wrappers as LW
    M, N, K = gemm_rows(k.key, k.dts, unit_keyed=True), int(k.key[1]), int(k.key[2])
    addmm = k.short == "matmul.addmm"
    k.room.refuse([((M, K), k.d(0, "fp16")), ((K, N), k.d(1, "fp16")),
                   ((N,), k.dts[2] if len(k.dts) > 2 and addmm else k.out_dt), ((M, N), k.out_dt)], k.short)
    a = k.arr((M, K), k.d(0, "fp16"))
    b = k.arr((K, N), k.d(1, "fp16"))
    if not addmm:
        return ((lambda contract_half=False: LW.mm(upload(a), upload(b), contract_half=contract_half)),
                (F.matmul_oracle(a, b) if k.values else None), "c_ptr")
    bias = k.arr((N,), k.d(2, "fp16"))
    return ((lambda contract_half=False: LW.addmm(upload(bias), upload(a), upload(b), contract_half=contract_half)),
            (F.matmul_oracle(a, b, bias[None, :]) if k.values else None), "c_ptr")


def _ew(k):
    """The element-wise class's shared copy launched itself (no wrapper reaches it but `ew_meta`), filed under the
    class's top whatever is drawn; its reference is the draw itself (each element's result is its own)."""
    import triton
    from nbxtensor._impl.ops.elementwise_launch import ew_launch_kernel
    from nbxtensor.tensor import Tensor
    import nbxtensor.tensor as _nt
    top = int(k.filed[0])
    n = k.room.ew_count(int(k.key[0]), k.d(0, "fp32"), k.short)
    x = k.arr((n,), k.d(0, "fp32"))

    def run():
        xd = upload(x)
        y = _nt.empty_like(xd)
        ew_launch_kernel[lambda META: (triton.cdiv(n, META['BLOCK_SIZE']),)](xd, y, n, top)
        return y
    return run, ((lambda: np.asarray(x, dtype=np.float64)) if k.values else None), "y_ptr"


def _gemv(k):
    from nbxtensor._impl.ops import linalg_wrappers as LW
    N, K = int(k.key[0]), int(k.key[1])
    mat_dt, vec_dt = k.d(0, "fp16"), k.d(1, "fp32")
    addmv = k.short == "addmv"
    k.room.refuse([((N, K), mat_dt), ((K,), vec_dt), ((N,), k.out_dt)]
                  + ([((N,), k.d(2, k.out_dt))] if addmv else []), k.short)
    mat = k.arr((N, K), mat_dt)
    vec = k.arr((K,), vec_dt)
    if not addmv:
        return ((lambda contract_half=False: LW.mv_wrapper(upload(mat), upload(vec), contract_half=contract_half)),
                (F.gemv_oracle(mat, vec) if k.values else None), "C_ptr")
    bias = k.arr((N,), k.d(2, k.out_dt))
    return ((lambda contract_half=False: LW.addmv_wrapper(upload(bias), upload(mat), upload(vec),
                                                          contract_half=contract_half)),
            (F.gemv_oracle(mat, vec, bias) if k.values else None), "out_ptr")


def _bmm(k):
    from nbxtensor._impl.ops import linalg_wrappers as LW
    M, N, K = gemm_rows(k.key, k.dts), int(k.key[1]), int(k.key[2])
    has_bias = bool(k.key[5]) if len(k.key) > 5 and isinstance(k.key[5], bool) else False
    B, bias_dt = _BMM_BATCH, k.d(3, k.d(0, "fp16"))
    k.room.refuse([((B, M, K), k.d(0, "fp16")), ((B, K, N), k.d(1, "fp16")), ((B, M, N), k.out_dt)]
                  + ([((B, M, N), bias_dt)] if has_bias else []), k.short)
    a = k.arr((B, M, K), _bmm_given(k.key, k.dts))
    b = k.arr((B, K, N), k.d(1, "fp16"))
    if not has_bias:
        # fp16 by fp16 stored fp32 is an attention's raw scores (`launch_keys.bmm_out`, keep_range) wherever the
        # hardware's own store is fp16: said to the wrapper, or it forms the key of another product
        kept = {"keep_range": True} if tuple(k.dts[:3]) == ("fp16", "fp16", "fp32") else {}
        return ((lambda contract_half=False: LW.bmm(upload(a), upload(b), contract_half=contract_half, **kept)),
                (F.matmul_oracle(a, b) if k.values else None), "out_ptr")
    bias = k.arr((B, M, N), bias_dt)
    # baddbmm stores batch1's dtype: no width to decide, the keyword taken and unused
    return ((lambda contract_half=False: LW.baddbmm_wrapper(upload(bias), upload(a), upload(b))),
            (F.matmul_oracle(a, b, bias) if k.values else None), "out_ptr")


def _flash(k):
    """Through the attention wrapper itself (the matrix-unit route it takes for these dtypes and head dim), at the
    buckets' top lengths and the fewest heads that take the flash; a mask only where the key's bias dtype is not Q's.
    K is drawn (B, H, tk, hd), never transposed, and said so: where tk == hd its layout cannot be read from its shape."""
    from nbxtensor._impl.ops import attention_wrappers as AW
    tq, tk, hd = int(k.key[0]), int(k.key[1]), int(k.key[2])
    qd = k.d(0, "fp16")
    B, H = 1, AW.flash_route_heads(tq, tk, hd, qd, k.d(1, qd), k.d(2, qd))
    shapes = [((B, H, tq, hd), qd), ((B, H, tk, hd), k.d(1, qd)), ((B, H, tk, hd), k.d(2, qd)), ((B, H, tq, hd), qd)]
    masked = len(k.dts) > 3 and k.dts[3] != qd
    k.room.refuse(shapes + ([((B, H, tq, tk), k.dts[3])] if masked else []), k.short)
    q, kk, v = (k.arr(sh, dt) for sh, dt in shapes[:3])
    mask = k.arr((B, H, tq, tk), k.dts[3]) if masked else None
    scale = 1.0 / float(np.sqrt(hd))
    run = lambda contract_half=False: AW.scaled_dot_product_attention_wrapper(  # noqa: E731
        upload(q), upload(kk), upload(v), attn_mask=upload(mask) if masked else None, k_pre_transposed=False,
        contract_half=contract_half)
    return run, (F.attention_oracle(q, kk, v, mask, scale) if k.values else None), "Out"


def _row_reduce(k):
    from nbxtensor._impl.ops import reduction_wrappers as RW
    x_dt = k.d(0, "fp32")
    rows, feat = k.room.row_shape(int(k.key[0]), int(k.key[1]), x_dt, k.out_dt, k.short, reduced=True,
                                  ladder=REDUCE_ROWS)
    x = k.arr((rows, feat), x_dt)
    red = k.short.split(".", 1)[0]
    fn = {"mean": RW.mean_wrapper, "sum": RW.sum_wrapper, "amax": RW.amax_wrapper}[red]
    return (lambda: fn(upload(x), -1)), (F.row_reduce_oracle(x, red) if k.values else None), "output_ptr"


def _align_reference(route, n_exp: int, nb: int, bs: int, kernel: str) -> F.Exact:
    """The routing alignment's host sort (numpy's STABLE argsort), the reference each of its kernels is met EXACTLY
    against, on that kernel's own output: the chunks' counts (count), the chunks' bases per expert (scan), the blocks'
    experts (stage 2), the routed slots of the sorted ids (scatter; the other slots keep the harness's poison).
    The scan is judged on `base_ptr` only: its other outputs (the padded offsets, the padded per-expert counts and
    `num_post_pad`) are judged downstream, through stage 2's block experts and the scatter's slots, which read them."""
    from nbxtensor._impl.ops.moe_align import CHUNK
    be = max(1 << (n_exp - 1).bit_length(), 16)
    chunks = np.stack([np.bincount(route[c:c + CHUNK], minlength=be) for c in range(0, route.size, CHUNK)])
    if kernel == "count":
        return F.Exact(chunks.reshape(-1))
    if kernel == "scan":
        return F.Exact((np.cumsum(chunks, axis=0) - chunks).reshape(-1))
    counts = np.bincount(route, minlength=n_exp)
    padded = -(-counts // bs) * bs
    offsets = np.concatenate([[0], np.cumsum(padded)[:-1]])
    bound = min(nb * bs, nb + n_exp * (bs - 1))
    max_total = -(-bound // bs) * bs
    if kernel == "stage2":
        starts = np.arange(max_total // bs) * bs
        own = (starts[:, None] >= offsets[None, :]) & (starts[:, None] < (offsets + padded)[None, :])
        return F.Exact(np.where(own.any(axis=1), own.argmax(axis=1), -1))
    ref = np.full(max_total, -1, dtype=np.int64)
    order = np.argsort(route, kind="stable")
    for e in range(n_exp):
        ref[offsets[e]:offsets[e] + counts[e]] = order[counts[:e].sum():counts[:e + 1].sum()]
    return F.Exact(ref)


#: the alignment's kernels: (their key's block, experts and length class positions - None: the FMA kernel's block),
#: the output each is met on
_ALIGN_KEYS = {"count": ((None, 1, 2), "counts_ptr"), "scan": ((0, 2, 3), "base_ptr"),
               "stage2": ((0, 2, 3), "expert_ids_ptr"), "scatter": ((None, 0, 1), "sorted_ids_ptr")}


def _align(k):
    """The class's (token, expert) pairs at its floor, routed uniformly over the key's experts, through the library's
    own `moe_align_block_size` (a key that names no block at the FMA kernel's block)."""
    from nbxtensor._impl.ops.moe_wrappers import moe_align_block_size, MOE_BLOCK_M
    from nbxtensor.tensor import Tensor
    import nbxtensor.tensor as _nt
    from nbxtensor.memory.allocator import DeviceAllocator
    kernel = k.short.split(".", 1)[1]
    (at_bs, at_e, at_nb), out = _ALIGN_KEYS[kernel]
    bs = MOE_BLOCK_M if at_bs is None else int(k.key[at_bs])
    n_exp, nb = int(k.key[at_e]), class_floor("elements", int(k.key[at_nb]))
    route = k.rng.integers(0, n_exp, size=nb).astype(np.int64)

    def run():
        sids, eids, _npad = moe_align_block_size(Tensor.from_numpy(route), bs, n_exp, DeviceAllocator.get_device())
        return eids if kernel == "stage2" else sids
    oracle = (lambda: _align_reference(route, n_exp, nb, bs, kernel)) if k.values else None
    return run, oracle, out


_EXPERT_TABLES: List[Any] = []


def _expert_table(experts: List[Any]) -> Any:
    """The device-address table the MoE kernels read their experts' weights through, built as the runtime builds it
    (`memory.pointer_tables.build_ptr_tables`): on Metal a shader dereferences captured addresses held under a pinned
    scope, never a buffer's `data_ptr()`. The last few keys' tables are kept, their pins AND the expert tensors with
    them: a table holds bare addresses, so a caller's temporary list freed after the build left CUDA reading freed
    memory (every MoE config inf on Volta, the reference GPU host, 2026-11-12 19:10; Metal's pins hid it)."""
    from nbxtensor.memory.pointer_tables import build_ptr_tables
    from nbxtensor.memory.allocator import DeviceAllocator
    tables = build_ptr_tables(experts, experts, experts)
    _EXPERT_TABLES.append((tables, list(experts)))
    while len(_EXPERT_TABLES) > 8:
        _EXPERT_TABLES.pop(0)[0].release_pins()
    return tables.gate_ptrs[DeviceAllocator.get_device()]


def _fused_moe_run(x, ws, score, route, w_dt, N, K, mul, divide):
    from nbxtensor._impl.ops import moe_wrappers as MW
    from nbxtensor.tensor import Tensor
    import nbxtensor.tensor as _nt
    from nbxtensor.memory.allocator import DeviceAllocator
    nv, n_exp = int(x.shape[0]), len(ws)
    ptrs = _expert_table([upload(w) for w in ws])
    sids, eids, npad = MW.moe_align_block_size(Tensor.from_numpy(route), MW.MOE_BLOCK_M, n_exp,
                                               DeviceAllocator.get_device())
    out = _nt.zeros((nv, N), dtype=_nbx(w_dt))
    MW.invoke_fused_moe(upload(x), ptrs, out, upload(score), sids, eids, npad, N, K, 1, K, 1,
                        mul_routed_weight=mul, topk_divide=divide)
    return out


def _fused_moe(k):
    """The bucket's valid (token, expert) pairs at its top, one expert per token, the key's experts of [N, K] weights
    routed uniformly at random and aligned by the library's own `moe_align_block_size`, through `invoke_fused_moe`."""
    N, K, nv, n_exp = int(k.key[0]), int(k.key[1]), int(k.key[2]), int(k.key[3])
    mul, divide = bool(k.key[4]), bool(k.key[5])
    w_dt = k.d(0, "fp16")
    k.room.refuse([((nv, K), w_dt), ((n_exp * N, K), w_dt), ((nv, N), w_dt)], k.short)
    x = k.arr((nv, K), w_dt)
    ws = [k.arr((N, K), w_dt) for _ in range(n_exp)]
    score = k.arr((nv,), w_dt)
    route = k.rng.integers(0, n_exp, size=nv).astype(np.int64)
    return ((lambda: _fused_moe_run(x, ws, score, route, w_dt, N, K, mul, divide)),
            (F.moe_oracle(x, ws, score, route, mul) if k.values else None), "c_ptr")


def _moe_part_reduce(k):
    import triton
    from nbxtensor._impl.ops import moe_decode_vec as MV
    from nbxtensor.tensor import Tensor
    import nbxtensor.tensor as _nt
    n_out, top_k = int(k.key[0]), int(k.key[1])
    part = k.arr((top_k, n_out), "fp32")

    def run():
        out = _nt.empty((n_out,), dtype=_nbx("fp32"))
        MV.moe_part_reduce_kernel[lambda META: (triton.cdiv(n_out, META["BLOCK_N"]),)](upload(part), out, n_out,
                                                                                       TOP_K=top_k)
        return out
    return run, ((lambda: F.f64(part).sum(axis=0)) if k.values else None), "out_ptr"


def _moe_vec_run(gate, x, ids, rw, ws, k_in, n_out, top_k, bf):
    import triton
    from nbxtensor._impl.ops import moe_decode_vec as MV
    from nbxtensor.tensor import Tensor
    import nbxtensor.tensor as _nt
    tabs = [_expert_table(proj) for proj in [[upload(w) for w in proj] for proj in ws]]
    out = _nt.empty((top_k, n_out), dtype=_nbx("fp32"))
    grid = lambda META: (top_k, triton.cdiv(n_out, META["BLOCK_N"]))     # noqa: E731
    if gate:
        MV.moe_gateup_vec_half_kernel[grid](upload(x), upload(ids), tabs[0], tabs[1], out, k_in, n_out, 1, k_in,
                                            top_k, W_BF16=bf)
    else:
        MV.moe_down_split_vec_half_kernel[grid](upload(x), upload(ids), upload(rw), tabs[0], out, k_in, n_out, 1, k_in,
                                                top_k, W_BF16=bf)
    return out


def _moe_vec_reference(gate, x, ids, rw, ws, n_out, top_k):
    y = np.empty((top_k, n_out), dtype=np.float64)
    for p_, e in enumerate(ids):
        if gate:
            g, u = F.f64(x) @ F.f64(ws[0][e]).T, F.f64(x) @ F.f64(ws[1][e]).T
            y[p_] = g / (1.0 + np.exp(-g)) * u
        else:
            y[p_] = (F.f64(x)[p_] @ F.f64(ws[0][e]).T) * F.f64(rw)[p_]
    return y


def _moe_vec_half(k):
    """The one-token MoE band (`moe_wrappers.moe_decode_vec_half_pass`), each launch on its own: TOP_K experts (a
    permutation of as many) of [N, K] half weights, the routed rows fp32."""
    k_in, n_out, top_k, bf = int(k.key[0]), int(k.key[1]), int(k.key[2]), bool(k.key[3])
    w_dt = "bf16" if bf else "fp16"
    gate = k.short == "moe_decode_vec.gateup_vec_half"
    k.room.refuse([((top_k * (2 if gate else 1) * n_out, k_in), w_dt), ((top_k, n_out), "fp32")], k.short)
    ids = k.rng.permutation(top_k).astype(np.int64)
    x = k.arr((k_in,) if gate else (top_k, k_in), w_dt if gate else "fp32")
    rw = k.arr((top_k,), w_dt)
    ws = [[k.arr((n_out, k_in), w_dt) for _ in range(top_k)] for _ in range(2 if gate else 1)]
    oracle = (lambda: _moe_vec_reference(gate, x, ids, rw, ws, n_out, top_k)) if k.values else None
    return ((lambda: _moe_vec_run(gate, x, ids, rw, ws, k_in, n_out, top_k, bf)), oracle,
            ("h_ptr" if gate else "part_ptr"))


def _rounded_to(qs, dt: str) -> np.ndarray:
    """Q rounded to the cache's dtype on load, as the decode kernels do."""
    if dt == "fp16":
        return qs.astype(np.float16).astype(np.float64)
    if dt == "bf16":
        return bf16_bits_to_f32(f32_to_bf16_bits(qs.astype(np.float32))).astype(np.float64)
    return qs.astype(np.float32).astype(np.float64)


def _split_partials(sc, vs, T: int, split: int, seg: int) -> np.ndarray:
    """Each split's unnormalised partial output [G, split, Dv]: exp(scores - the split's max) @ its values."""
    out = np.zeros((sc.shape[0], split, vs.shape[1]), dtype=np.float64)
    for s_ in range(split):
        lo, hi = s_ * seg, min((s_ + 1) * seg, T)
        if lo >= hi:
            continue
        blk = sc[:, lo:hi]
        out[:, s_] = np.exp(blk - blk.max(axis=1, keepdims=True)) @ vs[lo:hi]
    return out


def _decode_vec_reference(q, kk, v, b, q_round, k_dt, T, D, Dv, G, scale):
    from nbxtensor._impl.ops.decode_attn_vec import decode_vec_splits
    split = decode_vec_splits(T)
    qs, ks, vs = F.f64(q).reshape(G, D), F.f64(kk).reshape(T, D), F.f64(v).reshape(T, Dv)
    if q_round is not None:
        qs = _rounded_to(qs, k_dt)
    sc = qs @ ks.T * scale + (F.f64(b)[None, :] if b is not None else 0.0)
    return _split_partials(sc, vs, T, split, -(-T // split))


def _decode_vec(k):
    """One KV head and its GQA group of query rows over the bucket's top of keys, through `_decode_attn_vec` (its
    split, the reduce after); the reference is each split's unnormalised partial output (`opart`)."""
    import math
    from nbxtensor._impl.ops import attention_wrappers as AW
    T, D, Dv, G, has_b = int(k.key[0]), int(k.key[1]), int(k.key[2]), int(k.key[3]), bool(k.key[4])
    q_dt, k_dt, v_dt = (k.dts + ["fp16"] * 3)[:3]
    b_dt = k.dts[3] if has_b and len(k.dts) > 3 else None
    k.room.refuse([((T, D), k_dt), ((T, Dv), v_dt)], k.short)
    q, kk, v = k.arr((1, G, 1, D), q_dt), k.arr((1, 1, T, D), k_dt), k.arr((1, 1, T, Dv), v_dt)
    b = k.arr((T,), b_dt) if has_b else None
    scale = 1.0 / math.sqrt(D)
    q_round = None if q_dt == k_dt else _nbx(k_dt)
    run = lambda: AW._decode_attn_vec(upload(q), upload(kk), upload(v), upload(b) if has_b else None,  # noqa: E731
                                      scale, 1, G, 1, T, D, q_round=q_round)
    oracle = (lambda: _decode_vec_reference(q, kk, v, b, q_round, k_dt, T, D, Dv, G, scale)) if k.values else None
    return run, oracle, "opart_ptr"


def _reduce_reference(opart, mpart, lpart, rows, dv):
    """The log-sum-exp combine of the splits' partial outputs, running maxima and sums (a split that saw only masked
    keys has max -inf and sum 0)."""
    o, m, l_ = F.f64(opart), F.f64(mpart), F.f64(lpart)
    top = np.max(np.where(np.isfinite(m), m, -np.inf), axis=1, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)
    c = np.where(np.isfinite(m), np.exp(m - top), 0.0)
    den = (l_ * c).sum(axis=1)
    num = (o * c[:, :, None]).sum(axis=1)
    return (num / np.where(den == 0.0, 1.0, den)[:, None]).reshape(rows, 1, dv)


def _decode_reduce(k):
    """The combine after both split decodes, through `decode_reduce`: a batch of query rows, each split's partial
    output, running max and sum of exponentials drawn, some splits dead."""
    from nbxtensor._impl.ops import attention_wrappers as AW
    from nbxtensor.tensor import Tensor
    import nbxtensor.tensor as _nt
    split, groups, dv = int(k.key[0]), int(k.key[1]), int(k.key[2])
    if groups != 1:
        raise ValueError(f"no launch forms the reduce key {k.key}: every decode views its partials at GROUPS 1")
    out_dt, rows = k.d(3, "fp16"), 64
    opart, mpart, lpart = k.arr((rows, split, dv), "fp32"), k.arr((rows, split), "fp32"), k.arr((rows, split), "fp32")
    if k.values:
        mpart, lpart = np.array(mpart, dtype=np.float32) * 10.0, np.abs(np.array(lpart, dtype=np.float32)) * 10.0 + 0.5
        dead = k.rng.random((rows, split)) < (0.1 if split > 1 else 0.0)
        mpart[dead], lpart[dead] = -np.inf, 0.0

    def run():
        out = _nt.empty((rows, 1, dv), dtype=_nbx(out_dt))
        AW.decode_reduce(upload(opart), upload(mpart), upload(lpart), out)
        return out
    return run, ((lambda: _reduce_reference(opart, mpart, lpart, rows, dv)) if k.values else None), "out_ptr"


def _paged_reference(q, kp, vp, order, q_dt, kv_dt, T, G, D, scale):
    from nbxtensor._impl.ops import paged_decode_attn as PD
    split = PD.paged_decode_splits(T)
    seg = -(-(-(-T // split)) // PD.PAGED_DECODE_SPLIT_ALIGN) * PD.PAGED_DECODE_SPLIT_ALIGN
    pages = len(order)
    ks = np.concatenate([F.f64(kp)[order[i], 0] for i in range(pages)])[:T]
    vs = np.concatenate([F.f64(vp)[order[i], 0] for i in range(pages)])[:T]
    qs = F.f64(q).reshape(G, D)
    if q_dt != kv_dt:
        qs = _rounded_to(qs, kv_dt)
    return _split_partials(qs @ ks.T * scale, vs, T, split, seg)


def _paged(k):
    """One sequence of the class's top (its splits' positions) over shuffled pages, one KV head and its group, through
    `paged_decode_attention`; the reference is each split's unnormalised partial output, the split the kernel cuts."""
    import math
    from nbxtensor._impl.ops import attention_wrappers as AW
    from nbxtensor._impl.ops import paged_decode_attn as PD
    from nbxtensor.tensor import Tensor
    import nbxtensor.tensor as _nt
    splits, pt, D, Dv, G = (int(x) for x in k.key[:5])
    T = splits * PD.PAGED_DECODE_SPLIT_POSITIONS
    if PD.paged_decode_splits(T) != splits:
        raise ValueError(f"no length forms the paged decode key {k.key}: {splits} splits is not a split count")
    q_dt, kv_dt = (k.dts + ["fp16"] * 2)[:2]
    pages = -(-T // pt)
    k.room.refuse([((pages * pt, D), kv_dt), ((pages * pt, Dv), kv_dt)], k.short)
    q = k.arr((1, G, 1, D), q_dt)
    kp, vp = k.arr((pages, 1, pt, D), kv_dt), k.arr((pages, 1, pt, Dv), kv_dt)
    order = k.rng.permutation(pages).astype(np.int32)
    scale = 1.0 / math.sqrt(D)
    run = lambda: AW.paged_decode_attention(  # noqa: E731
        upload(q), upload(kp), upload(vp), Tensor.from_numpy(order.reshape(1, pages)),
        Tensor.from_numpy(np.array([T], dtype=np.int32)), scale, T, q_round=_nbx(kv_dt))
    oracle = (lambda: _paged_reference(q, kp, vp, order, q_dt, kv_dt, T, G, D, scale)) if k.values else None
    return run, oracle, "opart_ptr"


def _group_norm(k):
    """N = 1, one channel per group, the groups the programs' bucket, the group's extent the padded class; the draw is
    uploaded once and the host keeps only the rows the reference reads (`oracles.fp64.oracle_rows`)."""
    from nbxtensor._impl.ops import norm_wrappers as NW
    x_dt = k.d(0, "fp32")
    rows, feat = k.room.row_shape(int(k.key[0]), int(k.key[1]), x_dt, x_dt, k.short, ladder="M")
    has_w, has_b = bool(k.key[2]), bool(k.key[3])
    x = k.arr((rows, feat), x_dt)
    w = k.arr((rows,), k.dts[2]) if has_w else None
    b = k.arr((rows,), k.dts[3]) if has_b else None
    xd, oracle = upload(x), (F.groupnorm_oracle(F.oracle_rows(x), w, b) if k.values else None)
    del x
    run = lambda: NW.group_norm_wrapper(xd.view(1, rows, feat), rows, upload(w) if has_w else None,  # noqa: E731
                                        upload(b) if has_b else None)[0].view(rows, feat)
    return run, oracle, "Y"


def _row_norm(k):
    """The row norms through their wrappers (`native_layer_norm`, `rms_norm`) at the wrappers' own epsilon."""
    from nbxtensor._impl.ops import norm_wrappers as NW
    has_w, ln = bool(k.key[2]), k.short == "layernorm.forward"
    has_b = ln and has_w and bool(k.key[3])
    x_dt = k.d(0, "fp32")
    rows, feat = k.room.row_shape(int(k.key[0]), int(k.key[1]), x_dt, k.out_dt, k.short,
                                  ladder=LAYER_NORM_ROWS if ln else RMS_NORM_ROWS)
    x = k.arr((rows, feat), x_dt)
    w = k.arr((feat,), k.dts[1]) if has_w else None
    b = k.arr((feat,), k.dts[2]) if has_b else None
    xd, oracle = upload(x), (F.rownorm_oracle(F.oracle_rows(x), w, b, ln) if k.values else None)
    del x
    if ln:
        return (lambda: NW.native_layer_norm(xd, [feat], upload(w) if has_w else None,
                                             upload(b) if has_b else None)[0]), oracle, "output_ptr"
    return (lambda: NW.rms_norm(xd, upload(w) if has_w else None)), oracle, "output_ptr"


def _residual_rms_norm(k):
    """The fused residual add + RMS norm through its wrapper (`fused_residual_rms_norm`) at the wrapper's own epsilon:
    x, residual, weight and output at the key's dtypes; the reference is the norm of their sum as the kernel forms it: the
    operands widened to float32 and added there (`F.sum_in_fp32`, on the rows the reference reads), whatever the dtypes
    and the saturating cast of the output, which only act after the norm."""
    from nbxtensor.dtype import parse_dtype
    from nbxtensor.fused_ops import fused_residual_rms_norm
    has_w, x_dt = bool(k.key[2]), k.d(0, "fp32")
    r_dt, w_dt, o_dt = k.d(1, x_dt), k.d(2, x_dt), k.d(3, x_dt)
    rows, feat = k.room.row_shape(int(k.key[0]), int(k.key[1]), (x_dt, r_dt, r_dt), o_dt, k.short,
                                  ladder=RMS_NORM_ROWS)
    x = k.arr((rows, feat), x_dt)
    r = k.arr((rows, feat), r_dt)
    w = k.arr((feat,), w_dt) if has_w else None
    oracle = None
    if k.values:
        oracle = F.rownorm_oracle(F.oracle_rows(x, added=r), w, None, False,
                                  round_to=w_dt if w_dt in ("fp16", "bf16") else None)
    xd, rd, wd = upload(x), upload(r), (upload(w) if has_w else None)
    del x, r
    return (lambda: fused_residual_rms_norm(xd, rd, wd, out_dtype=parse_dtype(o_dt))[0]), oracle, "out_ptr"


def _softmax(k):
    from nbxtensor._impl.ops import attention_wrappers as AW
    log = bool(k.key[2])
    rows, feat = k.room.row_shape(int(k.key[0]), int(k.key[1]), k.d(0, "fp32"), k.out_dt, k.short,
                                  ladder=SOFTMAX_ROWS)
    x = k.arr((rows, feat), k.d(0, "fp32"))
    fn = AW.log_softmax if log else AW.softmax
    xd, oracle = upload(x), (F.softmax_oracle(F.oracle_rows(x), log) if k.values else None)
    del x
    return (lambda: fn(xd, -1)), oracle, "output_ptr"


def _conv(k):
    from nbxtensor._impl.ops import conv_wrappers as CW
    (n, ci, h, w, co, oh, ow, kh, kw, sh, sw, ph, pw, dh, dw, groups) = [int(v) for v in k.key[:16]]
    x_dt, w_dt = k.d(0, "fp16"), k.d(1, "fp16")
    w, ow = conv_widths(k.key, x_dt, w_dt)
    k.room.refuse([((n, ci, h, w), x_dt), ((co, ci // max(groups, 1), kh, kw), w_dt), ((n, co, oh, ow), k.out_dt)],
                  k.short)
    x = k.arr((n, ci, h, w), x_dt)
    wt = k.arr((co, ci // max(groups, 1), kh, kw), w_dt)
    run = lambda contract_half=False: CW.conv2d_wrapper(  # noqa: E731
        upload(x), _upload_conv_weight(wt, groups), None, (sh, sw), (ph, pw), (dh, dw), False, 0, groups,
        contract_half=contract_half)
    return run, (F.conv_oracle(x, wt, (sh, sw), (ph, pw), (dh, dw), groups) if k.values else None), "output_pointer"


def _depthwise(k):
    from nbxtensor._impl.ops import conv_wrappers as CW
    (c, h, w, oh, ow, kh, kw, sh, sw, ph, pw) = [int(v) for v in k.key[:11]]
    x_dt, w_dt = k.d(0, "fp16"), k.d(1, "fp16")
    k.room.refuse([((1, c, h, w), x_dt), ((c, 1, kh, kw), w_dt), ((1, c, oh, ow), k.out_dt)], k.short)
    x = k.arr((1, c, h, w), x_dt)
    wt = k.arr((c, 1, kh, kw), w_dt)
    run = lambda contract_half=False: CW.conv2d_wrapper(  # noqa: E731
        upload(x), upload(wt), None, (sh, sw), (ph, pw), (1, 1), False, 0, c, contract_half=contract_half)
    return run, (F.conv_oracle(x, wt, (sh, sw), (ph, pw), (1, 1), c) if k.values else None), "out_ptr"


#: The attributes the routing kernel is certified at: the broadest of its variants (a sigmoid gate, a bias, the
#: renormalisation, a scale). Its key holds no attribute, so every variant of one geometry is served the configuration
#: proven here (`moe_route_census.json`).
_MOE_ROUTE_CERTIFIED_AT = dict(score_fn="sigmoid", n_group=1, topk_group=1, group_score="top2_sum",
                               fill=float("-inf"), renorm_eps=1e-20, scale=1.0)


def _moe_route(k):
    """One token row [1, H] routed over E experts of [E, H] at the key's dtypes, with a float32 bias, through the op's
    own wrapper (`ops.moe_route.moe_route`); measured on its float32 weights [1, top_k] against `moe_route_oracle`'s
    (the slots in the same descending order, the lower id first on a tie)."""
    E, Hd, top_k = int(k.key[0]), int(k.key[1]), int(k.key[2])
    x_dt, w_dt = k.d(0, "fp16"), k.d(1, "fp16")
    k.room.refuse([((1, Hd), x_dt), ((E, Hd), w_dt), ((E,), "fp32"), ((1, top_k), "int64"), ((1, top_k), "fp32")],
                  k.short)
    x, w, bias = k.arr((1, Hd), x_dt), k.arr((E, Hd), w_dt), k.arr((E,), "fp32")
    a = dict(_MOE_ROUTE_CERTIFIED_AT, top_k=top_k)

    def run():
        from nbxtensor._impl.ops.moe_route import moe_route
        return moe_route(upload(x), upload(w), choice_bias=upload(bias), **a)[1]
    oracle = (lambda: F.moe_route_oracle(x, w, bias, **a)()[1]) if k.values else None
    return run, oracle, "wt_ptr"


#: The attributes the gated delta rule's serial scan is certified at. Its key (dk, dv, dtypes) holds none of them, so
#: every call of one key is served the configuration proven here; each call the census's model makes is proven:
#: - BOTH STATE CALLS. The timed launch is the one with a state handed in (HAS_STATE=True: every later prefill chunk and
#:   every decode token, the frequent one); the call without one (HAS_STATE=False, s_in_ptr the state-out buffer, as the
#:   wrapper launches a request's first prefill, when the engine holds no state yet) is launched too at every candidate
#:   and judged against the oracle from zeros (`_gdr`'s variant "no state"). The census (8 rows: Apple M4 Pro 18g 4,
#:   Volta 16g 2, Volta 32g 2; one model, Qwen3.8-27B, container 92b6d6207b4d9a63) records no flag: both are launched.
#: - qk_l2norm True, eps 1e-6: the one census model's text config (qwen3_5_text) has 48 linear-attention layers of one
#:   gated delta net, whose vendor modeling (transformers `modeling_qwen3_5.py`) passes use_qk_l2norm_in_kernel=True at
#:   both its calls (the chunked prefill from no state, the recurrent decode from the state); the engine's fusion pass
#:   reads it from the graph's L2 norms. No census row launches qk_l2norm False: that variant is not drawn.
#: - The scale 1/sqrt(dk), the PyTorch branch's default.
_GDR_CERTIFIED_AT = dict(qk_l2norm=True, eps=1e-6)


def gdr_drawn_at(dk: int, dv: int, v_dt: str) -> Dict[str, int]:
    """The call a gated delta rule scan key (dk, dv, v's dtype) is drawn at: the heads (Hk, Hv) and the smallest batch
    of the op's census cell of those dimensions (`ops/gated_delta_rule_census.json`), at the cell's shortest measured
    prompt (the length is the kernel's loop bound, never its key; the grid is B x Hv x dv tiles, so the heads are the
    model's, never invented). A key no cell names is refused by name: the census lists every call the op takes."""
    from nbxtensor._impl.ops.gated_delta_rule import _gated_delta_rule_census
    cells = [c for c in _gated_delta_rule_census()["cells"]
             if c["dk"] == dk and c["dv"] == dv and c["dtype"] == _nbx(v_dt).name]
    if not cells:
        raise ValueError(f"gated_delta_rule_scan_kernel: no cell of the op's census for dk {dk}, dv {dv}, "
                         f"{_nbx(v_dt).name}; the heads and length a key is drawn at are its cell's: add the cell to "
                         f"ops/gated_delta_rule_census.json")
    c = min(cells, key=lambda c: c["B"])
    return dict(B=int(c["B"]), Hk=int(c["Hk"]), Hv=int(c["Hv"]), L=int(min(c["lengths"])))


def _ops_gdr(short, key, dts, out_dt, d):
    """The serial scan's key (dk, dv, then q, k, v, g, beta, the state in, the output, the state out): its operands at
    the call `gdr_drawn_at` names. Not in `_KEY_OPERANDS` yet: the engine's certifier prices a family it does not
    name as a convolution (its `price_key` reads a conv geometry), so this family's price is wired there first."""
    dk, dv = int(key[0]), int(key[1])
    at = gdr_drawn_at(dk, dv, d(2))
    B, L, Hk, Hv = at["B"], at["L"], at["Hk"], at["Hv"]
    ins = [("q", (B, L, Hk, dk), d(0)), ("k", (B, L, Hk, dk), d(1)), ("v", (B, L, Hv, dv), d(2)),
           ("g", (B, L, Hv), d(3)), ("beta", (B, L, Hv), d(4)), ("state", (B, Hv, dk, dv), d(5, "fp32"))]
    return {"family": "gated_delta_rule", "inputs": ins, "out": ((B, L, Hv, dv), d(6, d(2))),
            "state_out": ((B, Hv, dk, dv), d(7, "fp32")), "drawn_at": at}


def _signed(a: Synth, sign: float) -> Synth:
    """`a`'s magnitudes at the sign asked, at its own width (a bf16 value's magnitude is a bf16 value: exact)."""
    x = sign * np.abs(F.values(a).astype(np.float32))
    return Synth(f32_to_bf16_bits(x) if a.key_dtype == "bf16" else x.astype(a.dtype), a.key_dtype)


def _gdr(k):
    """The serial scan through the op's own wrapper (`gated_delta_rule_wrapper`, which forms the key) at the call
    `gdr_drawn_at` names and the attributes `_GDR_CERTIFIED_AT` holds: g a log-decay (at most zero: the kernel applies
    exp), beta at least zero, a state in. Measured on its output [B, L, Hv, dv] against `oracles.fp64.delta_rule_oracle`
    (the same recurrence in float64: the read after the write, q and k L2-normalised then q scaled), AND on its final
    state [B, Hv, dk, dv] (`s_out_ptr`, the next call's start, written at every key: the kernel's store of it is
    unconditional) against the same oracle's state, at the state's own dtype (the key's last, float32) and tolerance
    (`F.WithOutputs`): an output that is right while the state handed on is wrong breaks the NEXT call. Every candidate
    is also launched WITHOUT a state (variant "no state": HAS_STATE False, s_in_ptr the state-out buffer, as the wrapper
    launches a prompt's first call) and judged, output and state, against the oracle from zeros. A dtype the wrapper
    does not take is refused there, by name."""
    ops = _ops_gdr(k.short, k.key, k.dts, k.out_dt, lambda i, default="fp32": k.d(i, default))
    k.room.refuse([(shape, dt) for _, shape, dt in ops["inputs"]] + [ops["out"], ops["state_out"]], k.short)
    named = {name: k.arr(shape, dt) for name, shape, dt in ops["inputs"]}
    if k.values:
        named["g"], named["beta"] = _signed(named["g"], -1.0), _signed(named["beta"], 1.0)
    q, kk, v, g, beta = (named[n] for n in ("q", "k", "v", "g", "beta"))
    state = named["state"]
    a = dict(_GDR_CERTIFIED_AT, scale=float(q.shape[3]) ** -0.5)

    def run():
        from nbxtensor._impl.ops.gated_delta_rule import gated_delta_rule_wrapper
        return gated_delta_rule_wrapper(upload(q), upload(kk), upload(v), upload(g), upload(beta), upload(state),
                                        compute_dtype="float32", **a)[0]

    def oracle():
        o_ref, state_ref = F.delta_rule_oracle(q, kk, v, g, beta, state, **a)()
        o_zero, state_zero = F.delta_rule_oracle(q, kk, v, g, beta, None, **a)()
        state_dt = ops["state_out"][1]
        no_state = F.LaunchVariant({"HAS_STATE": False}, F.WithOutputs(o_zero, {"s_out_ptr": (state_dt, state_zero)}),
                                   alias={"s_in_ptr": "s_out_ptr"})
        return F.WithOutputs(o_ref, {"s_out_ptr": (state_dt, state_ref)}, variants={"no state": no_state})
    return run, (oracle if k.values else None), "o_ptr"


#: The chunked gated delta rule's three kernels, each by the index of the census cell's dtype among its key's dtype
#: tags (`launch_keys.gated_delta_rule_chunked_launches`): the prepare kernel's v, the state kernel's k (it reads no
#: v; q, k, v and beta share the cell's dtype), the output kernel's output (v's dtype). The main output each key is
#: filed and judged under is the screen's (`screen_oracle.ORACLES`).
_GDR_CHUNKED_CELL_DTYPE = {"gated_delta_rule_chunked.prepare": 1, "gated_delta_rule_chunked.state": 0,
                           "gated_delta_rule_chunked.output": -1}


def _gdr_chunked(k):
    """One kernel of the chunked gated delta rule through the op's own chunked wrapper
    (`gated_delta_rule_chunked_wrapper`, which forms the three keys), at the call `gdr_drawn_at` names for the key's
    dimensions and cell dtype and the attributes `_GDR_CERTIFIED_AT` holds: q, k, v and beta at the cell's dtype, g a
    float32 log-decay (at most zero), beta at least zero, a float32 state in (the call the census measures:
    tools/measure_the_chunked_gated_delta_rule.py). The kernel under test reads what the kernels before it wrote on
    the device, so its reference is its own STAGE in float64 from the launch's own operands (`launch_oracle`, the
    screen's `screen_oracle.ORACLES` entry: `oracles.fp64.delta_rule_prepare_oracle`, `_state_oracle`,
    `_output_oracle`), every buffer it writes judged; never a chain from the drawn inputs, which would charge it the
    rounding of the kernels before it. A launch whose operands cannot be read is refused by name (`oracle_fn`)."""
    from nbxtensor._impl.ops.gated_delta_rule_chunked import gated_delta_rule_chunked_workspace
    cell_dt = k.dts[_GDR_CHUNKED_CELL_DTYPE[k.short]]
    dk, dv = int(k.key[0]), int(k.key[1])
    at = gdr_drawn_at(dk, dv, cell_dt)
    B, L, Hk, Hv = at["B"], at["L"], at["Hk"], at["Hv"]
    ins = [("q", (B, L, Hk, dk), cell_dt), ("k", (B, L, Hk, dk), cell_dt), ("v", (B, L, Hv, dv), cell_dt),
           ("g", (B, L, Hv), "fp32"), ("beta", (B, L, Hv), cell_dt), ("state", (B, Hv, dk, dv), "fp32")]
    made = [((B, L, Hv, dv), cell_dt), ((B, Hv, dk, dv), "fp32")] + \
        [(shape, "fp32") for shape in gated_delta_rule_chunked_workspace(B, L, Hv, dk, dv).values()]
    k.room.refuse([(shape, dt) for _, shape, dt in ins] + made, k.short)
    named = {name: k.arr(shape, dt) for name, shape, dt in ins}
    if k.values:
        named["g"], named["beta"] = _signed(named["g"], -1.0), _signed(named["beta"], 1.0)
    a = dict(_GDR_CERTIFIED_AT, scale=float(dk) ** -0.5)

    def run():
        from nbxtensor._impl.ops.gated_delta_rule_chunked import gated_delta_rule_chunked_wrapper
        return gated_delta_rule_chunked_wrapper(*(upload(named[n]) for n in ("q", "k", "v", "g", "beta", "state")),
                                                compute_dtype=_nbx("fp32"), **a)[0]

    def oracle():
        raise RuntimeError(f"{k.short} at {k.key!r}: its reference is its stage from the launch's own operands "
                           f"(`launch_oracle`), and they could not be read: not certified")
    from nbxtensor._impl.ops import screen_oracle as _so
    return run, (oracle if k.values else None), _so.ORACLES[k.short][1]


def _gdr_stage_oracle(short: str, named: Dict[str, Any]):
    """The float64 reference of one chunked delta rule kernel's launch from its own operands (`screen_oracle`'s stage
    entry): its main output, every other buffer it writes (float32, `F.WithOutputs`) and, for the state kernel
    launched with a state, the same launch WITHOUT one (HAS_STATE off, its state in the state-out buffer, as the
    wrapper launches a prompt's first call: `F.LaunchVariant`), judged from zeros. None when an operand cannot be
    read."""
    from nbxtensor._impl.ops import screen_oracle as _so
    fn, main = _so.ORACLES[short]
    refs = fn(named)
    if refs is None or not isinstance(refs, dict):
        return refs

    def outputs(r):
        return F.WithOutputs(r[main], {n: ("fp32", ref) for n, ref in r.items() if n != main})
    if short != "gated_delta_rule_chunked.state" or not named.get("HAS_STATE"):
        return outputs(refs)
    zero = outputs(fn({**named, "HAS_STATE": False}))
    no_state = F.LaunchVariant({"HAS_STATE": False}, zero, alias={"s_in_ptr": "s_out_ptr"})
    return F.WithOutputs(refs[main], outputs(refs).also, variants={"no state": no_state})


#: The kernel families whose synthesised `call` launches a product wrapper that takes `contract_half` (its store width).
CONTRACT_HALF_FAMILIES = frozenset({"matmul", "matmul.addmm", "gemv_vec", "addmv", "baddbmm", "attention.flash_m8n8k4",
                                    "attention.flash.forward", "conv2d.forward", "depthwise_conv2d"})

_FAMILIES = {"matmul": _mm, "matmul.addmm": _mm, "elementwise.launch": _ew, "gemv_vec": _gemv,
             "addmv": _gemv, "baddbmm": _bmm, "attention.flash_m8n8k4": _flash,
             "attention.flash.forward": _flash, "mean.forward": _row_reduce,
             "sum.forward": _row_reduce, "amax.forward": _row_reduce,
             "moe_align.count": _align, "moe_align.scan": _align, "moe_align.stage2": _align,
             "moe_align.scatter": _align,
             "fused_moe": _fused_moe, "moe_decode_vec.part_reduce": _moe_part_reduce,
             "moe_decode_vec.gateup_vec_half": _moe_vec_half, "moe_decode_vec.down_split_vec_half": _moe_vec_half,
             "decode_attn_vec.split": _decode_vec, "flash_decode.reduce": _decode_reduce,
             "paged_decode_attn.split": _paged, "groupnorm.forward": _group_norm,
             "layernorm.forward": _row_norm, "rmsnorm.forward": _row_norm,
             "rmsnorm.residual_fused": _residual_rms_norm,
             "softmax.forward": _softmax, "softmax.forward_looped": _softmax,
             "conv2d.forward": _conv, "depthwise_conv2d": _depthwise, "moe_route": _moe_route,
             "gated_delta_rule.scan": _gdr, **{short: _gdr_chunked for short in _GDR_CHUNKED_CELL_DTYPE}}


def synthesize(qual: str, tuner, key: tuple, rng, room: Optional[Room] = None, values: bool = True,
               filed_key: Optional[tuple] = None,
               out_dt: Optional[str] = None) -> Optional[Tuple[Callable[[], Any], Optional[Callable[[], Any]], str]]:
    """(call, oracle_fn, output argument name) for `key` of the kernel `qual`, or None when this module has no
    synthesis for it. `call` runs the kernel's wrapper on operands drawn from `rng` at the key's shapes and dtypes;
    `call(contract_half=...)` passes the store width to the product wrapper it launches (the families of
    `CONTRACT_HALF_FAMILIES`; every other `call` takes the keyword and has no store it decides). The default, False, is
    the wrapper's conservative store: a certifier tries the store each key names, the argument per call, never a
    process-wide switch;
    `oracle_fn` computes their float64 reference LAZILY (only once the wrapper's key is known to be the one asked for).

    `room`: the capacity a discrete card's key is drawn within (`Room`; unbounded by default). `filed_key`: the key the
    result is filed under when `key` is the size it is drawn at (an element-wise class drawn at its floor). `out_dt`:
    the output's dtype where the caller sizes the key (`autotune_certified.output_dtype`). `values=False`: the
    arguments only - each operand allocated on the device with the key's shape and dtype (so its strides, alignment and
    integer specialisation are the real key's), nothing drawn on the host, no reference (None)."""
    family = _FAMILIES.get(qual)
    if family is None:
        return None
    built = family(_Key(qual, key, rng, room or Room(), values, filed_key or key, out_dt))
    if built is None or qual in CONTRACT_HALF_FAMILIES:
        return built
    run, oracle, out = built
    return (lambda contract_half=False: run()), oracle, out


# ---------------------------------------------------------------------------------------------------------------------
# the launch under test: every candidate configuration against the reference, then the clock
# ---------------------------------------------------------------------------------------------------------------------
def launch_oracle(qual: str, tuner, meta, out_tensor) -> Optional[Union[F.WithOutputs, F.RowWindowedOracle]]:
    """The float64 reference of THE LAUNCH THE AUTOTUNER SEES, from the kernel's own named operands
    (`screen_oracle.windowed_reference`, row-windowed on the launch's own rows) - or None for a launch this does not
    cover (a kernel the screen does not row-window, or an output that is not a 2-D matrix), whose synthesised reference
    then stands. A product the wrapper streams in bands is keyed on its whole shape: each band is proven against its
    own operands, never against windows cut from one whole-shape reference. A kernel of the chunked gated delta rule
    is its stage from its own operands, whole (`_gdr_stage_oracle`)."""
    from nbxtensor._impl.ops import screen_oracle as _so
    if qual in _GDR_CHUNKED_CELL_DTYPE:
        return _gdr_stage_oracle(qual, {**dict(getattr(tuner, "nargs", None) or {}), **dict(meta or {})})
    if qual not in _so.ROW_WINDOWABLE:
        return None
    try:
        shape = tuple(int(x) for x in out_tensor.shape)
    except Exception:                                    # noqa: BLE001
        return None
    if len(shape) != 2:
        return None
    m, n = shape
    named = {**dict(getattr(tuner, "nargs", None) or {}), **dict(meta or {})}
    k = int(named.get("K", 0) or 0)
    blocks, held = [], {}                                # held: what this key's windows all read whole, for this call only
    for r0, r1 in (F.row_windows(m, n, k) if k else None) or [(0, m)]:
        ref = _so.windowed_reference(tuner, meta, (r0, r1), held)
        if ref is None:
            raise RuntimeError(f"{qual}: the launch's operands could not be read for the oracle (rows {r0}-{r1} of {m})")
        blocks.append(((r0, r1), ref))
    return F.RowWindowedOracle(blocks, m)


def _sync() -> None:
    from nbxtensor.memory.allocator import DeviceAllocator
    DeviceAllocator.stream_synchronize(0)


def launch_and_measure(tuner, args, kwargs, cfg, out, oracle):
    """(the launch's return, its deviation): `args` launched at configuration `cfg`, synchronised, `out` measured
    against `oracle` (a later launch of a key inside one wrapper call, run at the configuration already chosen)."""
    run_kwargs = {**kwargs, **cfg.all_kwargs()}
    if getattr(cfg, "pre_hook", None):                # as Triton runs the configuration it chose: its own hook first
        cfg.pre_hook({**dict(zip(tuner.arg_names, args)), **run_kwargs})
    ret = tuner.fn.run(*args, **run_kwargs)
    _sync()
    return ret, F.deviation_against(out, oracle)


def output_tolerance(dtype: str, name: str, label: str) -> float:
    """The tolerance a further output of `dtype` is judged at: the device file in force's `autotune_screen_rtol` of that
    dtype (`launcher._screen_rtol`, the table the certifier reads the main output's from, `tolerance_for`); a dtype
    the file states none for is refused by name: a certification never invents a tolerance."""
    from nbxtensor.backend import launcher as L
    canon = {"fp16": "float16", "bf16": "bfloat16", "fp32": "float32", "fp64": "float64"}.get(dtype, dtype)
    tol = L._screen_rtol(canon)
    if tol is None:
        raise RuntimeError(f"{label}: the device file in force states no autotune_screen_rtol for {canon}, the dtype "
                           f"of output {name!r}: add it to the device file")
    return float(tol)


class LaunchUnderTest:
    """One intercepted launch of an autotuned kernel, as the autotuner receives it (`args`, `kwargs`), whose output is
    the argument `out_name`. Every run poisons the output first - every byte 0xFF, NaN in every float dtype, on the
    device - so a configuration that writes only part of it cannot inherit its predecessor's correct values.

    Every run also starts from the state the caller gave, as Triton's own sweep does (`Autotuner._bench`): the
    arguments the tuner names in `restore_value` are copied back from a snapshot taken here, the ones in
    `reset_to_zero` are zeroed, then the configuration's `pre_hook` runs (a tuner's own `pre_hook` replaces the
    zeroing, as in Triton). Before, the harness launched the kernel bare: a kernel that overwrites an input (the
    chunked gated delta rule's state kernel and its `u_ptr`) gave every candidate after the first the previous
    candidate's output as its input, and a kernel that accumulates added onto the previous candidate's sums.

    A kernel that writes several outputs (an oracle `F.WithOutputs`: the gated delta rule's output and final state) has
    each of the others poisoned and measured too, at its own dtype's tolerance (`output_tolerance`); a configuration
    any output refuses is excluded, naming that output.

    A key served at several calls (an oracle's `variants`, `F.LaunchVariant`: the gated delta rule without a state, a
    prompt's first call) has every configuration its main call accepts launched at each variant too, on poisoned
    outputs, and judged against the variant's reference: a configuration any variant refuses is excluded, naming the
    variant. The time is the main call's alone (the one the wrapper's call returns, `final`)."""

    def __init__(self, tuner, args, kwargs, out_name: str, label: str):
        from nbxtensor.backend import launcher as L
        idx = next((i for i, n in enumerate(tuner.arg_names) if n == out_name), None)
        if idx is None or idx >= len(args):
            raise RuntimeError(f"{label}: output argument {out_name!r} not among the kernel's arguments")
        if L._writable_buffers(args) is None:
            raise RuntimeError(f"{label}: a strided view among the arguments - not certifiable")
        self.tuner, self.args, self.kwargs, self.out = tuner, args, kwargs, args[idx]
        self._span = (int(self.out.data_ptr()), int(self.out.nbytes()))
        self._label, self._also_spans, self._out_name = label, [], out_name
        named = {**dict(zip(tuner.arg_names, args)), **kwargs}
        for which in ("restore_value", "reset_to_zero"):
            absent = [n for n in (getattr(tuner, which, None) or []) if n not in named]
            if absent:
                raise RuntimeError(f"{label}: {which} names {absent}, not among the launch's arguments")
        self._snapshot = {n: named[n].clone() for n in (getattr(tuner, "restore_value", None) or [])
                          if named[n] is not None}

    def _prepare(self, cfg) -> None:
        """The caller's state back before a run: `restore_value` copied back, `reset_to_zero` zeroed, then the hooks."""
        nargs = {**dict(zip(self.tuner.arg_names, self.args)), **self.kwargs, **cfg.all_kwargs()}
        for name, snap in self._snapshot.items():
            nargs[name].copy_(snap)
        if getattr(cfg, "pre_hook", None):
            cfg.pre_hook(nargs)
        if getattr(self.tuner, "user_defined_pre_hook", False):
            self.tuner.pre_hook(nargs)
        else:
            from nbxtensor.memory.allocator import DeviceAllocator
            for name in getattr(self.tuner, "reset_to_zero", None) or []:
                if nargs[name] is not None:                # contiguous: the constructor refused a strided view
                    DeviceAllocator.fill_device_bytes(int(nargs[name].data_ptr()), 0, int(nargs[name].nbytes()))

    def poison(self) -> None:
        from nbxtensor.memory.allocator import DeviceAllocator
        for ptr, nbytes in [self._span] + self._also_spans:
            DeviceAllocator.fill_device_bytes(ptr, 0xFF, nbytes)

    def _also(self, oracle, args=None) -> List[Tuple[str, Any, Any, float]]:
        """(argument name, its buffer, its reference, its tolerance) of every output the oracle names beside the main
        one (`F.WithOutputs`), in `args` (the launch's own by default); [] for a one-output oracle."""
        declared = getattr(oracle, "also", None)
        if not declared:
            return []
        named = dict(zip(self.tuner.arg_names, self.args if args is None else args))
        also = []
        for name, (dt, ref) in declared.items():
            if named.get(name) is None:
                raise RuntimeError(f"{self._label}: output argument {name!r} not among the kernel's arguments")
            also.append((name, named[name], ref, output_tolerance(dt, name, self._label)))
        return also

    def _variant_args(self, variant) -> tuple:
        """The launch's arguments with each of the variant's `alias` given the other argument's buffer."""
        idx = {n: i for i, n in enumerate(self.tuner.arg_names)}
        unknown = [n for pair in variant.alias.items() for n in pair if n not in idx or idx[n] >= len(self.args)]
        if unknown:
            raise RuntimeError(f"{self._label}: a variant aliases {unknown}, not among the launch's arguments")
        return tuple(self.args[idx[variant.alias[n]]] if n in variant.alias else a
                     for n, a in zip(self.tuner.arg_names, self.args))

    @staticmethod
    def _refused(outputs) -> Optional[Tuple[str, float, float]]:
        """(name, deviation, tolerance) of the first output [(name, buffer, reference, tolerance)] beyond its tolerance."""
        return next(((name, d, tol) for name, d, tol in
                     ((name, F.deviation_against(t, ref), tol) for name, t, ref, tol in outputs)
                     if not (d <= tol)), None)

    def _variant_refusal(self, cfg, name: str, variant, tolerance: float) -> Optional[dict]:
        """The configuration launched at one variant on poisoned outputs and judged: None when every output meets its
        tolerance, else the exclusion (naming the variant and the output)."""
        args = self._variant_args(variant)
        kwargs = {**self.kwargs, **variant.kwargs, **cfg.all_kwargs()}
        self.poison()
        from nbxtensor.backend import compile_bound as CB
        CB.precompile(self.tuner.fn, args, kwargs)
        self._prepare(cfg)
        self.tuner.fn.run(*args, **kwargs)
        _sync()
        idx = next(i for i, n in enumerate(self.tuner.arg_names) if n == self._out_name)
        refused = self._refused([(self._out_name, args[idx], variant.oracle, tolerance)] +
                                self._also(variant.oracle, args))
        if refused is None:
            return None
        return {"config": config_dict(cfg), "deviation": refused[1], "tolerance": refused[2], "output": refused[0],
                "variant": name}

    def launch(self, cfg):
        self._prepare(cfg)
        return self.tuner.fn.run(*self.args, **{**self.kwargs, **cfg.all_kwargs()})

    def final(self, cfg):
        """The launch the wrapper's call returns: the chosen configuration, on a poisoned output."""
        self.poison()
        return self.launch(cfg)

    def time(self, cfg, bench) -> float:
        return float(bench(lambda: self.launch(cfg)))

    def sweep(self, configs, oracle, tolerance: float):
        """Every configuration run once, measured, its run timed: (accepted [(cfg, deviation, run_s)], excluded
        [{config, deviation, tolerance}] beyond `tolerance`, unrun [{config, kind, error}] that could not run, each with
        its KIND: "compile did not end" (the profile's bound), "compiler refused" (Triton's own error), "launch
        refused" (the backend at launch). A compile worker that DIES is an error of this library: raised, never written
        into a certificate as a candidate that could not run (qa C16-1)."""
        results, excluded, unrun = [], [], []
        from nbxtensor.backend import compile_bound as CB
        also = self._also(oracle)
        variants = getattr(oracle, "variants", None) or {}
        self._also_spans = [(int(t.data_ptr()), int(t.nbytes())) for _n, t, _r, _tol in
                            also + [o for v in variants.values() for o in self._also(v.oracle, self._variant_args(v))]]
        from nbxtensor.backend import compile_pool
        compile_pool.settle(self.tuner.fn, self.args, [{**self.kwargs, **c.all_kwargs()} for c in configs])
        for cfg in configs:
            self.poison()
            try:
                CB.precompile(self.tuner.fn, self.args, {**self.kwargs, **cfg.all_kwargs()})    # bounded, in the worker
                t_one = time.time()
                self.launch(cfg)
                _sync()
                run_s = time.time() - t_one
                dev = F.deviation_against(self.out, oracle)
            except (CB.CompileWorkerDied, CB.CompileTargetUnknown):
                raise                                    # a fault of this library: never certified around
            except Exception as exc:                     # a config that cannot run: counted with its kind, never trusted
                kind = ("compile did not end" if isinstance(exc, CB.CompileUnbounded) else
                        "compiler refused" if isinstance(exc, CB.CompileRefused) else
                        "launch refused")
                unrun.append({"config": config_dict(cfg), "kind": kind, "error": f"{kind}: {exc}"[:300]})
                continue
            if not (dev <= tolerance):
                excluded.append({"config": config_dict(cfg), "deviation": dev, "tolerance": tolerance})
                continue
            refused = self._refused(also)
            if refused is not None:                      # the main output met, another not: excluded by its name
                excluded.append({"config": config_dict(cfg), "deviation": refused[1], "tolerance": refused[2],
                                 "output": refused[0]})
                continue
            wrong = None
            for name, variant in variants.items():      # every other call of the key this configuration is served at
                try:
                    wrong = self._variant_refusal(cfg, name, variant, tolerance)
                except CB.CompileWorkerDied:
                    raise
                except Exception as exc:                 # served at a call it cannot run: never certified for the key
                    wrong = {"config": config_dict(cfg), "kind": "variant could not run", "variant": name,
                             "error": f"variant {name}: {exc}"[:300]}
                if wrong is not None:
                    break
            if wrong is None:
                results.append((cfg, dev, run_s))
            else:
                (unrun if "kind" in wrong else excluded).append(wrong)
        return results, excluded, unrun

    def sweep_units(self, runs, oracle, tolerance: float, bench, excluded: list, unrun: list) -> list:
        """The matrix unit's tiles (`unit_runs`), each proven against the same reference and timed with the same bench:
        [(tile, deviation, ms)]; a refused or diverging tile is appended to `unrun` / `excluded`."""
        units = []
        for tile, run_unit in runs:
            self.poison()
            try:
                run_unit()
                _sync()
                udev = F.deviation_against(self.out, oracle)
            except Exception as exc:                 # a tile the backend refuses: counted, never trusted
                unrun.append({"unit_tile": tile, "error": str(exc)[:200]})
                continue
            if not (udev <= tolerance):
                excluded.append({"unit_tile": tile, "deviation": udev, "tolerance": tolerance})
                continue
            units.append((tile, udev, float(bench(run_unit))))
        return units


def fused_moe_unit_runs(tuner, args, kwargs) -> List[Tuple[Dict[str, Any], Any]]:
    """(tile, run) for each `matrix_unit.mm` tile of the profile for a `fused_moe_kernel` launch on experts of the
    unit's operand dtype: the routing the launch's alignment holds, read back and aligned again at the tile's rows,
    each run writing the launch's output through `invoke_fused_moe_m8n8k4` (the route `ops.moe_fused`'s grouped passes
    take when the certificate names the unit). Empty for any other launch."""
    if _name_of(tuner) != "fused_moe":
        return []
    from nbxtensor._impl.ops import moe_wrappers as MW
    from nbxtensor.tensor import Tensor
    import nbxtensor.tensor as _nt
    from nbxtensor.memory.allocator import DeviceAllocator
    named = dict(zip(tuner.arg_names, args))
    a = named["a_ptr"]
    tiles = MW.fused_moe_unit_tiles(a)
    if not tiles:
        return []
    route_t = Tensor.from_numpy(_routing_of(named))
    out = []
    for tile in tiles:
        s_, e_, n_ = MW.moe_align_block_size(route_t, tile["block_m"], int(named["NUM_EXPERTS"]),
                                             DeviceAllocator.get_device())
        out.append((tile, (lambda t=tile, s_=s_, e_=e_, n_=n_: MW.invoke_fused_moe_m8n8k4(
            a, named["expert_ptrs_ptr"], named["c_ptr"], named["topk_weights_ptr"], s_, e_, n_, int(named["N"]),
            int(named["K"]), int(named["stride_bk"]), int(named["stride_bn"]), int(kwargs["top_k"]), t,
            mul_routed_weight=bool(kwargs["MUL_ROUTED_WEIGHT"]), topk_divide=bool(kwargs.get("TOPK_DIVIDE", True))))))
    return out


def _routing_of(named) -> np.ndarray:
    """Each valid pair's expert, read back from a fused MoE launch's alignment (its blocks of MOE_BLOCK_M pairs)."""
    from nbxtensor._impl.ops.moe_wrappers import MOE_BLOCK_M
    nv = int(named["num_valid_tokens"])
    sids = np.asarray(named["sorted_token_ids_ptr"].numpy()).ravel()
    eids = np.asarray(named["expert_ids_ptr"].numpy()).ravel()
    npad = int(np.asarray(named["num_tokens_post_padded_ptr"].numpy()).ravel()[0])
    route = np.zeros(nv, dtype=np.int64)
    for b in range(npad // MOE_BLOCK_M):
        pairs = sids[b * MOE_BLOCK_M:(b + 1) * MOE_BLOCK_M]
        route[pairs[pairs < nv]] = int(eids[b])
    return route


def unit_runs(tuner, args, kwargs) -> List[Tuple[Dict[str, Any], Any]]:
    """(tile, run) for every matrix-unit candidate of this launch: a GEMM's (`linalg_wrappers.matrix_unit_runs`) and a
    fused MoE's (`fused_moe_unit_runs`); empty when the unit cannot take it."""
    from nbxtensor._impl.ops.linalg_wrappers import matrix_unit_runs
    return matrix_unit_runs(tuner, args, kwargs) + fused_moe_unit_runs(tuner, args, kwargs)


def timer() -> str:
    """How `time_launch` and `witness_ms` take a time (`launcher.timer`), for the certificate to state."""
    from nbxtensor.backend import launcher as L
    return L.timer()


def time_launch(fn, warmup: int, rep: int) -> float:
    """`fn` timed by the sweep's timer (`launcher.do_bench`, warm-up and repetitions in milliseconds): the median of its
    intervals, as a run's first tuning ranks, so that one interval something else disturbed does not move it."""
    from nbxtensor.backend import launcher as L
    return float(L.do_bench(fn, warmup=warmup, rep=rep, size_repetitions_by="kernel", return_mode="median"))


def witness_ms(M: int, N: int, K: int, dtype: str, warmup: int, rep: int) -> float:
    """A fixed-shape matmul timed by the sweep's own timer (`launcher.do_bench`): same shape, same inputs (a fixed
    seed), same timer every time, so a change in it is a change in the machine's regime."""
    from nbxtensor.backend import launcher as L
    from nbxtensor._impl.ops import linalg_wrappers as LW
    from nbxtensor.tensor import Tensor
    import nbxtensor.tensor as _nt
    npd = NP_DTYPES.get(dtype, np.float16)
    rng = np.random.default_rng(0)
    a = Tensor.from_numpy(np.ascontiguousarray((rng.standard_normal((M, K)) * 0.1).astype(npd)))
    b = Tensor.from_numpy(np.ascontiguousarray((rng.standard_normal((K, N)) * 0.1).astype(npd)))
    return float(L.do_bench(lambda: LW.mm(a, b), warmup=warmup, rep=rep, size_repetitions_by="kernel",
                               return_mode="median"))


def candidate_configs(tuner, kwargs) -> list:
    """The autotuner's own candidates for this launch, pruned by Triton's own pruning (the library's screen is not
    applied: the certification measures every candidate itself)."""
    from triton.runtime.autotuner import Autotuner
    from nbxtensor.ops.autotune_refusals import upstream_prune
    return list(upstream_prune(Autotuner.prune_configs)(tuner, kwargs))


def stored_config(d: Dict[str, Any]):
    """A configuration as a certified directory records it, back as a Triton config."""
    from nbxtensor.ops.autotune_cache import config_from_dict
    return config_from_dict(d)


def config_dict(cfg) -> Dict[str, Any]:
    """A Triton config as a certified directory records it."""
    from nbxtensor.ops.autotune_cache import config_to_dict
    return config_to_dict(cfg)
