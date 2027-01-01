"""An operand smaller than the answer, or strided, is read where it lies: an element-wise call holds its answer and
nothing of the answer's size beside it, with the exact element-wise bytes."""
import numpy as np
import pytest

from nbxtensor import Tensor
from nbxtensor._impl.ops import attention_wrappers as A
from nbxtensor._impl.ops import elementwise_wrappers as E
from nbxtensor._impl.ops import index_wrappers as I
from nbxtensor.backend import device_facts
from nbxtensor.dtype import DType
from nbxtensor.memory.allocator import AllocatorInterceptor, DeviceAllocator

ROWS, COLUMNS = 700, 900


@pytest.fixture
def card():
    try:
        there = DeviceAllocator.device_count() > 0
    except Exception:
        there = False
    if not there:
        pytest.skip("no accelerator on this machine")


class _Asked(AllocatorInterceptor):
    def __init__(self, sizes):
        self.sizes = sizes

    def malloc(self, direct, nbytes, dev_idx, pooled):
        if not self.unmeasured:                     # a cold key's sweep is not the call's
            self.sizes.append(int(nbytes))
        return direct(nbytes, dev_idx, pooled)


@pytest.fixture
def asked():
    """The bytes of every device allocation a call makes, the pooled ones of the native path included."""
    sizes = []
    watch = _Asked(sizes)
    DeviceAllocator.install_interceptor(watch)
    yield sizes
    DeviceAllocator.remove_interceptor(watch)


def _card(a):
    return Tensor.from_numpy(np.ascontiguousarray(a))


def _values(dtype, shape, seed, positive=False):
    rng = np.random.default_rng(seed)
    if dtype == np.bool_:
        return rng.random(shape) > 0.5
    if np.issubdtype(dtype, np.integer):
        low = 1 if positive else -9
        got = rng.integers(low, 9, shape).astype(dtype)
        return np.where(got == 0, dtype(1), got)
    got = rng.integers(1 if positive else -24, 24, shape).astype(dtype) / 8
    return np.where(got == 0, dtype(1), got).astype(dtype)


def _numpy_int_pow(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    dt = a.dtype
    x, y = np.broadcast_arrays(a, b)
    bits = dt.itemsize * 8
    one = dt.type(1)
    power = np.ones(x.shape, dtype=dt)
    square = x.astype(dt, copy=True)
    signed = np.issubdtype(dt, np.signedinteger)
    left = np.where(y < 0, dt.type(0), y).astype(dt, copy=True) if signed else y.astype(dt, copy=True)
    with np.errstate(over="ignore"):
        for _ in range(bits):
            if not np.any(left):
                break
            odd = (left & one) != 0
            power = np.where(odd, (power * square).astype(dt), power)
            square = (square * square).astype(dt)
            left = (left >> one).astype(dt)
    if signed:
        neg_one = dt.type(-1)
        zero = dt.type(0)
        inv = np.where(x == one, one, np.where(x == neg_one, np.where((y & one) != 0, neg_one, one), zero))
        power = np.where(y < 0, inv, power).astype(dt)
    return power


def _numpy_oracle(name: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    cmp_ops = {
        "eq": np.equal,
        "ne": np.not_equal,
        "lt": np.less,
        "le": np.less_equal,
        "gt": np.greater,
        "ge": np.greater_equal,
    }
    if name in cmp_ops:
        return cmp_ops[name](a, b)
    if name == "logical_and":
        return np.logical_and(a != 0, b != 0)
    if name == "logical_or":
        return np.logical_or(a != 0, b != 0)
    if name == "logical_xor":
        return np.logical_xor(a != 0, b != 0)
    if name == "maximum":
        return np.maximum(a, b)
    if name == "minimum":
        return np.minimum(a, b)
    if name == "floor_divide":
        return np.floor_divide(a, b).astype(a.dtype)
    if name == "remainder":
        return np.remainder(a, b).astype(a.dtype)
    if name == "truncated":
        q = (np.abs(a) // np.abs(b)).astype(a.dtype)
        return np.where((a < 0) ^ (b < 0), -q, q).astype(a.dtype)
    bit_ops = {
        "bitwise_and": np.bitwise_and,
        "bitwise_or": np.bitwise_or,
        "bitwise_left_shift": np.left_shift,
        "bitwise_right_shift": np.right_shift,
    }
    if name in bit_ops:
        return bit_ops[name](a, b).astype(a.dtype)
    if name == "pow":
        return _numpy_int_pow(a, b)
    raise ValueError(f"unsupported elementwise oracle op: {name}")


COMPARE = {"eq": E.eq, "ne": E.ne, "lt": E.lt, "le": E.le, "gt": E.gt, "ge": E.ge}
LOGICAL = {"logical_and": E.logical_and_wrapper, "logical_or": E.logical_or_wrapper,
           "logical_xor": E.logical_xor_wrapper}
NUMERIC = {"maximum": E.maximum_wrapper, "minimum": E.minimum_wrapper, "floor_divide": E.floor_divide_wrapper,
           "remainder": E.remainder_wrapper}
BITS = {"bitwise_and": E.bitwise_and_wrapper, "bitwise_or": E.bitwise_or_wrapper}
SHIFTS = {"bitwise_left_shift": E.bitwise_left_shift_wrapper, "bitwise_right_shift": E.bitwise_right_shift_wrapper}
CASES = ([(n, f, t) for n, f in COMPARE.items() for t in (np.int64, np.int32, np.float16, np.float32)]
         + [(n, f, t) for n, f in LOGICAL.items() for t in (np.bool_, np.int64, np.float32)]
         + [(n, f, t) for n, f in NUMERIC.items() for t in (np.int64, np.int32, np.float32)]
         + [(n, f, t) for n, f in BITS.items() for t in (np.int64, np.int32, np.bool_)]
         + [(n, f, t) for n, f in SHIFTS.items() for t in (np.int64, np.int32)]
         + [("truncated", lambda a, b: E.div(a, b, rounding_mode="trunc"), t) for t in (np.int64, np.int32)]
         + [("pow", E.pow_wrapper, t) for t in (np.int64, np.int8, np.uint8)])      # negative powers in the signed ones


def _laid(layout, row, column, whole):
    """The two operands of a layout as NumPy broadcasts them, and the first on the card as the call does."""
    if layout == "row_by_column":
        a, b = row, column
    elif layout == "column_by_row":
        a, b = column, row
    elif layout == "one_row":
        a, b = whole, row
    else:
        a, b = whole, whole[::-1].copy()
    return a, b, _card(a.T).transpose(0, 1) if layout == "transposed" else _card(a)


def _reference_python_scalar(name: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Independent pure-Python scalar oracle for all elementwise operations on a small broadcast sub-slice."""
    dt = a.dtype
    x, y = np.broadcast_arrays(a, b)
    out_dt = np.bool_ if (name in COMPARE or name in LOGICAL) else dt
    out = np.empty(x.shape, dtype=out_dt)
    is_int = np.issubdtype(dt, np.integer)
    bits = dt.itemsize * 8 if is_int else 0
    mask = (1 << bits) - 1 if is_int else 0
    signed = np.issubdtype(dt, np.signedinteger) if is_int else False
    sign_bit = (1 << (bits - 1)) if is_int else 0

    def _wrap(v: int) -> int:
        v &= mask
        if signed and (v & sign_bit):
            v -= 1 << bits
        return v

    for idx in np.ndindex(x.shape):
        xv = x[idx].item()
        yv = y[idx].item()
        if name == "eq":
            val = xv == yv
        elif name == "ne":
            val = xv != yv
        elif name == "lt":
            val = xv < yv
        elif name == "le":
            val = xv <= yv
        elif name == "gt":
            val = xv > yv
        elif name == "ge":
            val = xv >= yv
        elif name == "logical_and":
            val = bool(xv) and bool(yv)
        elif name == "logical_or":
            val = bool(xv) or bool(yv)
        elif name == "logical_xor":
            val = bool(xv) ^ bool(yv)
        elif name == "maximum":
            val = xv if xv >= yv else yv
        elif name == "minimum":
            val = xv if xv <= yv else yv
        elif name == "floor_divide":
            val = xv // yv
        elif name == "remainder":
            val = xv % yv
        elif name == "truncated":
            q = abs(xv) // abs(yv)
            val = -q if ((xv < 0) ^ (yv < 0)) else q
        elif name == "bitwise_and":
            val = xv & yv
        elif name == "bitwise_or":
            val = xv | yv
        elif name == "bitwise_left_shift":
            val = _wrap(xv << yv)
        elif name == "bitwise_right_shift":
            val = _wrap(xv >> yv)
        elif name == "pow":
            if signed and yv < 0:
                val = 1 if xv == 1 else ((-1 if (yv & 1) else 1) if xv == -1 else 0)
            else:
                val = _wrap(pow(xv, yv, 1 << bits))
        else:
            raise ValueError(name)
        out[idx] = np.dtype(out_dt).type(val)
    return out


def test_numpy_oracle_matches_torch_on_all_cases():
    """Verify the pure-NumPy elementwise oracle against an independent pure-Python scalar oracle on all cases."""
    checked = 0
    for name, _call, dtype in CASES:
        row, column = _values(dtype, (1, COLUMNS), 1), _values(dtype, (ROWS, 1), 2)
        whole = _values(dtype, (ROWS, COLUMNS), 3)
        for layout in ("row_by_column", "column_by_row", "one_row", "transposed"):
            if layout == "row_by_column":
                a, b = row, column
            elif layout == "column_by_row":
                a, b = column, row
            elif layout == "one_row":
                a, b = whole, row
            else:
                a, b = whole, whole[::-1].copy()
            if name in SHIFTS:
                b = np.abs(b)
            got = _numpy_oracle(name, a, b)
            assert got.shape == (ROWS, COLUMNS), (name, dtype.__name__, layout)
            sub_a = a[:min(4, a.shape[0]), :min(4, a.shape[1])]
            sub_b = b[:min(4, b.shape[0]), :min(4, b.shape[1])]
            ref_sub = _reference_python_scalar(name, sub_a, sub_b)
            assert got.dtype == ref_sub.dtype, (name, dtype.__name__, layout)
            assert np.array_equal(got[:ref_sub.shape[0], :ref_sub.shape[1]], ref_sub), (name, dtype.__name__, layout)
            checked += 1
    assert checked == len(CASES) * 4


@pytest.mark.parametrize("layout", ["row_by_column", "column_by_row", "one_row", "transposed"])
@pytest.mark.parametrize("name,call,dtype", CASES, ids=[f"{n}-{t.__name__}" for n, _, t in CASES])
def test_the_answer_is_torch_s_and_the_only_buffer_of_its_size(card, asked, name, call, dtype, layout):
    row, column = _values(dtype, (1, COLUMNS), 1), _values(dtype, (ROWS, 1), 2)
    whole = _values(dtype, (ROWS, COLUMNS), 3)
    a, b, x = _laid(layout, row, column, whole)
    if name in SHIFTS:                                      # an amount is never negative
        b = np.abs(b)
    y = _card(b)
    expected = _numpy_oracle(name, a, b)
    call(x, y)                                              # its first call reads its setting
    asked.clear()
    got = call(x, y)
    answer = got.numel() * got.itemsize if hasattr(got, "itemsize") else expected.nbytes
    assert sum(n >= ROWS * COLUMNS for n in asked) == 1, asked
    assert max(asked) <= max(answer, expected.nbytes) * 2
    assert np.array_equal(got.to("cpu").numpy(), expected)


@pytest.mark.parametrize("layout", ["row_by_column", "column_by_row", "one_row", "transposed"])
def test_a_double_power_read_in_place_has_the_flat_kernel_s_bytes(card, asked, layout):
    if not device_facts.kernels_carry_fp64():
        pytest.skip("this backend's kernels carry no float64")
    base = [_values(np.float64, s, i, positive=True) for i, s in enumerate(((1, COLUMNS), (ROWS, 1), (ROWS, COLUMNS)))]
    a, b, x = _laid(layout, *base)
    y = _card(b)
    flat = E.pow_wrapper(*(_card(np.broadcast_to(t, (ROWS, COLUMNS))) for t in (a, b))).to("cpu").numpy()
    E.pow_wrapper(x, y)
    asked.clear()
    got = E.pow_wrapper(x, y)
    assert sum(n >= ROWS * COLUMNS for n in asked) == 1, asked
    assert np.array_equal(got.to("cpu").numpy(), flat)
    assert np.allclose(flat, np.power(a, b), rtol=1e-15, atol=0)


@pytest.mark.parametrize("dtype", [np.int64, np.float16, np.float32])
def test_a_choice_and_a_fill_read_their_operands_in_place(card, asked, dtype):
    cond, row = _values(np.bool_, (ROWS, 1), 4), _values(dtype, (1, COLUMNS), 5)
    other, whole = _values(dtype, (ROWS, 1), 6), _values(dtype, (ROWS, COLUMNS), 7)
    c, x, y, w = _card(cond), _card(row), _card(other), _card(whole)
    I.where_wrapper(c, x, y), I.masked_fill(w, c, 3)
    asked.clear()
    chosen = I.where_wrapper(c, x, y)
    assert sum(n >= ROWS * COLUMNS for n in asked) == 1, asked
    asked.clear()
    filled = I.masked_fill(w, c, 3)
    assert sum(n >= ROWS * COLUMNS for n in asked) == 1, asked
    assert np.array_equal(chosen.to("cpu").numpy(), np.where(cond, row, other))
    assert np.array_equal(filled.to("cpu").numpy(), np.where(cond, dtype(3), whole))


def test_an_answer_past_two_to_the_thirty_two_entries_is_whole(card, asked):
    """70 000 x 70 000 booleans, 4.9 G entries: the rows on both sides of entries 2^30, 2^31 and 2^32, and the last ones.

    Cut to 32 bits, the count is 605 M: only the rows between that and 2^31 fall outside it."""
    n = 70000
    if DeviceAllocator.free_memory_mb(0) < 6500:
        pytest.skip("the answer alone is 4.9 GB")
    ids = np.arange(n, dtype=np.int64) // 7
    row = _card(ids[None])
    asked.clear()
    got = E.eq(row, _card(ids[:, None]))
    assert sum(size >= n * n for size in asked) == 1 and max(asked) < n * n * 1.01, asked
    around = [2 ** power // n + side for power in (30, 31, 32) for side in (-1, 1)]
    for start in (0, *around, n - 3):
        rows = got.narrow(0, start, 3).contiguous().to("cpu").numpy()
        assert np.array_equal(rows, ids[start:start + 3, None] == ids[None]), start


FLASH = ["unit", "certified", "simple"]


@pytest.fixture
def flash(monkeypatch):
    """`route(name)`: the flash route alone, on the kernel named, or a skip where this card has none."""
    from nbxtensor.ops import launch_keys as LK

    def route(name, dt):
        monkeypatch.setattr(LK, "sdpa_route", lambda *a, **k: ("flash", 0))
        if name == "unit":
            if LK.unit_flash(64, dt, dt, dt) is None:
                pytest.skip("no matrix unit flash here")
        else:
            monkeypatch.setattr(LK, "unit_flash", lambda *a, **k: None)
            monkeypatch.setattr(LK, "flash_tiles_certified", lambda *a, **k: name == "certified")
    return route


@pytest.mark.parametrize("kernel", FLASH)
@pytest.mark.parametrize("heads_share", [True, False])
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_a_boolean_mask_is_converted_by_slices_with_the_whole_bias_s_bytes(card, asked, flash, monkeypatch, kernel,
                                                                           heads_share, dtype):
    B, H, Tq, Tk, D = 2, 4, 700, 900, 64
    flash(kernel, DType[np.dtype(dtype).name])
    rng = np.random.default_rng(8)
    q, k, v = (_card(rng.standard_normal((B, H, t, D)).astype(dtype)) for t in (Tq, Tk, Tk))
    mask = rng.random((1, 1, Tq, Tk) if heads_share else (B, H, Tq, Tk)) > 0.4
    mask[..., 5, :] = False                                    # one query sees nothing
    m = _card(mask)
    call = lambda: A.scaled_dot_product_attention_wrapper(q, k, v, attn_mask=m, k_pre_transposed=False,
                                                          return_lse=True)
    whole, whole_lse = call()
    whole_bias = mask.size * np.dtype(dtype).itemsize
    made, real = [], A._prepare_attn_mask

    def spy(part, dt):
        made.append(int(part.shape[-2]))
        return real(part, dt)

    monkeypatch.setattr(A, "_prepare_attn_mask", spy)
    monkeypatch.setattr(A._ts, "sdpa_scores_bound", lambda *a, **k: whole_bias // 2)
    asked.clear()
    cut, cut_lse = call()
    assert len(made) > 2 and sum(made) == Tq and all(n % 128 == 0 for n in made[:-1])
    if not heads_share:
        assert max(asked) < whole_bias
    assert np.array_equal(cut.to("cpu").numpy(), whole.to("cpu").numpy())
    assert np.array_equal(cut_lse.to("cpu").numpy(), whole_lse.to("cpu").numpy())


class _Live(AllocatorInterceptor):
    """The bytes alive among the buffers allocated since it was installed, and the most there were."""

    def __init__(self):
        self.sizes, self.live, self.peak = {}, 0, 0

    def malloc(self, direct, nbytes, dev_idx, pooled):
        pointer = direct(nbytes, dev_idx, pooled)
        self.sizes[pointer] = int(nbytes)
        self.live += int(nbytes)
        self.peak = max(self.peak, self.live)
        return pointer

    def free(self, direct, pointer):
        self.live -= self.sizes.pop(pointer, 0)
        return direct(pointer)


@pytest.mark.parametrize("kernel", FLASH)
@pytest.mark.parametrize("bound", ["whole", "sliced"])
@pytest.mark.parametrize("mask", ["none", "bias", "shared", "each_head", "by_query", "padded_head", "strided_keys"])
def test_a_flash_attention_holds_the_bytes_it_declares(card, flash, monkeypatch, kernel, bound, mask):
    from nbxtensor import tuning
    from nbxtensor._impl.ops._cost import Spec
    from nbxtensor.ops import launch_keys as LK

    B, H, Tq, Tk, D = 2, 4, 640, 900, 64
    flash(kernel, DType.float16)
    if mask == "padded_head":
        monkeypatch.setattr(LK, "flash_headdim_detour", lambda d: d + 1 if d == D else d)
        if kernel == "unit" and LK.unit_flash(D + 1, *[DType.float16] * 3) is None:
            pytest.skip("no matrix unit flash at the padded head dim")
    rng = np.random.default_rng(9)
    made = lambda *shape: _card(rng.standard_normal(shape).astype(np.float16))
    q, k, v = made(B, H, Tq, D), made(B, H, Tk, D), made(B, H, Tk, D)
    if mask == "strided_keys":
        k, v = made(B, H, Tk + 50, D).narrow(2, 0, Tk), made(B, H, Tk + 50, D).narrow(2, 0, Tk)
    m = None
    if mask == "bias":
        m = made(1, 1, Tq, Tk)
    elif mask != "none":
        shape = {"each_head": (B, H, Tq, Tk), "by_query": (1, 1, Tq, 1)}.get(mask, (1, 1, Tq, Tk))
        m = _card(rng.random(shape) > 0.3)
    monkeypatch.setattr(A._ts, "sdpa_scores_bound", lambda *a, **kw: 2 ** 40 if bound == "whole" else 1)
    call = lambda: A.scaled_dot_product_attention_wrapper(q, k, v, attn_mask=m, k_pre_transposed=False)
    call()                                                  # its first call reads its settings and fills its caches
    named = lambda t: "bool" if t.nbx_dtype is DType.bool_ else t.nbx_dtype.name     # as the dtype table spells it
    spec = lambda t: Spec(tuple(t.shape), tuple(t.stride()), named(t))
    declared = tuning.flash_attention_cost(spec(q), spec(k), spec(v), 0, mask=m if m is None else spec(m))
    watch = _Live()
    DeviceAllocator.install_interceptor(watch)
    try:
        out = call()
    finally:
        DeviceAllocator.remove_interceptor(watch)
    assert out.numel() * 2 == sum(b.nbytes for b in declared.outputs)
    assert declared.peak_bytes <= watch.peak <= declared.peak_bytes + 4096, watch.sizes    # the one-entry buffers
