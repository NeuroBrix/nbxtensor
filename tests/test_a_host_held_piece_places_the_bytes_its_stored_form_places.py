"""A streamed piece held in host RAM (`io.safetensors.held_form`, `place_held`) gives the device the bytes its stored
form gives it (`place_in_arena` from the container's bytes): the host conversions are made once at the first read and
kept, and every later placement from host memory lands the same bytes, dtype, shape and strides. The held form and its
placement were the library's Triton loader's own until 2026-12-05 (moved here, bit for bit).

The target dtype of each weight is the application's rule, handed in per weight (`targets`); the oracle table below is
that rule written out pair by pair for this test.

What this test would do if the code were wrong: a held fp32 weight kept 4 bytes wide under a half compute, a bf16 weight
narrowed on the host instead of widened on the device, a KRSC weight placed in its stored order, an arena sized from the
held bytes instead of the target's, a weight placed with no target named - RED."""
import ctypes
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from nbxtensor.dtype.convert import bf16_bits_to_f16, f32_to_bf16_bits
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.io import safetensors as sf
from nbxtensor.memory.allocator import DeviceAllocator as DA

BF16, F16, F32 = DType.bfloat16, DType.float16, DType.float32
_NP = {F16: np.float16, F32: np.float32, BF16: None}

# (stored, compute) -> the dtype the weight takes in memory: the application's rule, pair by pair
TARGET = {
    (BF16, F16): F16, (BF16, BF16): BF16, (BF16, F32): BF16,
    (F16, F16): F16, (F16, BF16): BF16, (F16, F32): F16,
    (F32, F16): F16, (F32, BF16): BF16, (F32, F32): F32,
}
SHAPE = (4, 3, 2, 2)        # a (K, C, R, S) weight, so KRSC moves its bytes


@pytest.fixture(scope="module")
def io():
    pool = ThreadPoolExecutor(2)
    yield (2, pool)
    pool.shutdown()


def _stored(dtype) -> np.ndarray:
    """A weight's bytes as the container stores them; values that round differently in every narrowing."""
    v = np.random.default_rng(7).standard_normal(int(np.prod(SHAPE))).astype(np.float32) * 3.7
    if dtype == BF16:
        return f32_to_bf16_bits(v, out=np.empty(v.size, np.uint16)).view(np.uint8)
    return v.astype(_NP[dtype]).view(np.uint8)


class _HostDevice:
    """A device kept in host bytes, card-less: an arena hands out addresses, a copy writes there, the in-place
    widening is the library's own host conversion."""

    def __init__(self):
        self.mem, self.next = {}, 1 << 20

    def alloc(self, n):
        ptr, self.next = self.next, self.next + max(n, 1) + 256
        self.mem[ptr] = b"\0" * n
        return ptr

    def memcpy(self, dst, src, nbytes, kind=3):
        assert kind == 1, "a placement copies host to device only"
        self.mem[dst] = ctypes.string_at(src, nbytes)

    def half_in_place(self, ptr, count, device_idx):
        bits = np.frombuffer(self.mem[ptr], np.uint16)
        self.mem[ptr] = bf16_bits_to_f16(bits, out=np.empty(count, np.float16)).tobytes()


class _HostArenas:
    """`WeightArenas` over `_HostDevice`: what it reserved is kept to be read."""
    last = None

    def __init__(self):
        self.reserved, self.devices = {}, {}
        _HostArenas.last = self

    def reserve(self, device, nbytes):
        self.reserved[device] = self.reserved.get(device, 0) + nbytes

    def allocate(self):
        self.devices = {d: _HostArenas.dev for d in self.reserved}
        return self


@pytest.fixture
def host_device(monkeypatch):
    dev = _HostDevice()
    _HostArenas.dev = dev
    monkeypatch.setattr(sf.DeviceAllocator, "memcpy", staticmethod(dev.memcpy))
    monkeypatch.setattr(sf, "half_in_place", dev.half_in_place)
    monkeypatch.setattr(sf, "WeightArenas", _HostArenas, raising=False)
    return dev


CASES = [(s, c) for s in (BF16, F16, F32) for c in (F16, BF16, F32)]


@pytest.mark.parametrize("stored,compute", [(F32, F16), (F32, BF16), (F16, BF16), (BF16, BF16), (F16, F16),
                                            (F32, F32)])
def test_the_held_bytes_are_the_bytes_the_stored_form_places(stored, compute, io, host_device):
    """fp32 -> fp16, fp32 -> bf16, fp16 -> bf16 converted once on the host; bf16 kept and a dtype kept as read."""
    raw, target = _stored(stored), TARGET[(stored, compute)]
    held, held_dtype, held_np = sf.held_form(raw, SHAPE, stored, _NP[stored], target, io)
    placed = sf.place_in_arena(raw, SHAPE, stored, _NP[stored], target, False, host_device, 0, io)
    assert held_dtype == target and held_np is _NP[target]
    assert held.tobytes() == host_device.mem[placed.data_ptr()]
    if stored == target:
        assert held is raw          # kept as read, no copy


def test_a_bf16_weight_under_a_half_compute_is_held_as_stored(io, host_device):
    """bf16 under fp16 stays bf16 on the host: the placement widens it on the device."""
    raw = _stored(BF16)
    held, held_dtype, held_np = sf.held_form(raw, SHAPE, BF16, None, F16, io)
    assert held is raw and held_dtype == BF16 and held_np is None


@pytest.mark.parametrize("krsc", [False, True])
@pytest.mark.parametrize("stored,compute", CASES)
def test_a_held_piece_places_what_its_stored_bytes_place(stored, compute, krsc, io, host_device):
    raw, target = _stored(stored), TARGET[(stored, compute)]
    disk = sf.place_in_arena(raw, SHAPE, stored, _NP[stored], target, krsc, host_device, 0, io)
    h_raw, h_dtype, _ = sf.held_form(raw, SHAPE, stored, _NP[stored], target, io)
    b_raw, b_dtype, _ = sf.held_form(raw[:4 * {F16: 2, BF16: 2, F32: 4}[stored]].copy(), (2, 2), stored,
                                     _NP[stored], target, io)
    held = {"w": (h_raw, SHAPE, h_dtype), "b": (b_raw, (2, 2), b_dtype)}
    targets = {"w": target, "b": target}
    out = sf.place_held(held, 0, targets, {"w"} if krsc else None)
    w = out["w"]
    assert host_device.mem[w.data_ptr()] == host_device.mem[disk.data_ptr()]
    assert (w.dtype, tuple(w.shape), tuple(w.stride())) == (disk.dtype, tuple(disk.shape), tuple(disk.stride()))
    assert out["_arenas"] == _HostArenas.last.devices
    itemsize = {F16: 2, BF16: 2, F32: 4}[target]
    assert _HostArenas.last.reserved == {0: (int(np.prod(SHAPE)) + 4) * itemsize}


def test_a_held_weight_with_no_target_is_refused_by_name(io, host_device):
    raw = _stored(F16)
    with pytest.raises(RuntimeError, match="'w'"):
        sf.place_held({"w": (raw, SHAPE, F16)}, 0, {}, None)


def _device_bytes(t) -> bytes:
    n = t.nbytes()
    buf = np.empty(n, np.uint8)
    DA.memcpy(buf.ctypes.data, t.data_ptr(), n, kind=2)
    return buf.tobytes()


@pytest.mark.parametrize("krsc", [False, True])
@pytest.mark.parametrize("stored,compute", CASES)
def test_on_the_card_a_held_piece_places_what_its_stored_bytes_place(stored, compute, krsc, io):
    if DA.device_count() == 0:          # only a machine without an accelerator skips; any other error fails
        pytest.skip("no accelerator on this machine")
    from nbxtensor.memory import weight_arenas
    dev = DA.get_device()
    raw, target = _stored(stored), TARGET[(stored, compute)]
    arenas = weight_arenas()
    arenas.reserve(dev, int(np.prod(SHAPE)) * 4)
    arenas.allocate()
    disk = sf.place_in_arena(raw, SHAPE, stored, _NP[stored], target, krsc, arenas.devices[dev], dev, io)
    h_raw, h_dtype, _ = sf.held_form(raw, SHAPE, stored, _NP[stored], target, io)
    out = sf.place_held({"w": (h_raw, SHAPE, h_dtype)}, dev, {"w": target}, {"w"} if krsc else None)
    DA.sync_device()
    assert _device_bytes(out["w"]) == _device_bytes(disk)
    assert out["w"].dtype == disk.dtype and tuple(out["w"].stride()) == tuple(disk.stride())


def _foreign_dtypes():
    """Dtypes that are not an nbxtensor `DType`: Triton's (what `Tensor.dtype` gives a Triton caller, the bug of
    2026-12-31), numpy's, a safetensors code, None, and the plain int a `DType` compares equal to."""
    bad = [np.dtype("float16"), "BF16", None, int(BF16)]
    try:
        import triton.language as tl
    except ImportError:             # a machine without Triton still proves the others
        return bad
    return [tl.bfloat16, tl.float16, tl.float32] + bad


FOREIGN = _foreign_dtypes()
ROLES = ["stored", "target"]


def _refusal(where, role, bad, key=None):
    """The words a refusal names: the function, the role, the weight's key when it has one, the value and its type."""
    return (where, role, f"'{key}'" if key else where, repr(bad), type(bad).__qualname__)


@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize("bad", FOREIGN, ids=repr)
def test_a_placement_refuses_a_dtype_that_is_not_a_dtype_by_name(bad, role, io, host_device):
    """`place_in_arena` with a foreign stored or target dtype is refused before a byte is copied (it would have read
    the bytes through numpy's float64 default)."""
    raw = _stored(F16)
    stored, target = (bad, F16) if role == "stored" else (F16, bad)
    with pytest.raises(TypeError) as err:
        sf.place_in_arena(raw, SHAPE, stored, np.float16, target, False, host_device, 0, io)
    for word in _refusal("place_in_arena", f"{role} dtype", bad):
        assert word in str(err.value)
    assert host_device.mem == {}


@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize("bad", FOREIGN, ids=repr)
def test_a_held_form_refuses_a_dtype_that_is_not_a_dtype_by_name(bad, role, io, host_device):
    raw = _stored(F32)
    stored, target = (bad, F16) if role == "stored" else (F32, bad)
    with pytest.raises(TypeError) as err:
        sf.held_form(raw, SHAPE, stored, np.float32, target, io)
    for word in _refusal("held_form", f"{role} dtype", bad):
        assert word in str(err.value)


@pytest.mark.parametrize("role", ["held", "target"])
@pytest.mark.parametrize("bad", FOREIGN, ids=repr)
def test_a_held_piece_refuses_a_dtype_that_is_not_a_dtype_by_its_key(bad, role, io, host_device):
    """`place_held` names the weight and refuses before any arena is reserved; a good weight before it changes
    nothing."""
    raw = _stored(F16)
    held = {"good": (raw, SHAPE, F16), "w": (raw, SHAPE, bad if role == "held" else F16)}
    targets = {"good": F16, "w": F16 if role == "held" else bad}
    _HostArenas.last = None
    with pytest.raises(TypeError) as err:
        sf.place_held(held, 0, targets, None)
    for word in _refusal("place_held", f"{role} dtype", bad, key="w"):
        assert word in str(err.value)
    assert _HostArenas.last is None and host_device.mem == {}


@pytest.mark.parametrize("call", ["place_in_arena", "held_form", "place_held"])
def test_a_dtype_safetensors_does_not_store_is_refused_by_name(call, io, host_device):
    raw = _stored(F16)
    with pytest.raises(ValueError, match="complex64"):
        if call == "place_in_arena":
            sf.place_in_arena(raw, SHAPE, F16, np.float16, DType.complex64, False, host_device, 0, io)
        elif call == "held_form":
            sf.held_form(raw, SHAPE, F16, np.float16, DType.complex64, io)
        else:
            sf.place_held({"w": (raw, SHAPE, DType.complex64)}, 0, {"w": F16}, None)


@pytest.mark.parametrize("call", ["place_in_arena", "held_form"])
@pytest.mark.parametrize("stored,np_dtype", [(F16, None), (F16, np.float32), (BF16, np.uint16), (F32, "BF16")])
def test_a_numpy_dtype_that_is_not_the_stored_dtype_s_own_is_refused(call, stored, np_dtype, io, host_device):
    """None is bfloat16's numpy dtype only: a float16 weight read through none was read as float64."""
    raw = _stored(stored)
    with pytest.raises(TypeError, match="numpy dtype"):
        if call == "place_in_arena":
            sf.place_in_arena(raw, SHAPE, stored, np_dtype, stored, False, host_device, 0, io)
        else:
            sf.held_form(raw, SHAPE, stored, np_dtype, stored, io)
    assert host_device.mem == {}


def test_an_int64_and_an_empty_held_weight_are_placed_as_stored(io, host_device):
    """The other stored dtypes and a 0-element weight pass the guard and land their bytes."""
    ids = np.arange(5, dtype=np.int64) * 7
    held = {"ids": (ids.view(np.uint8), (5,), DType.int64), "none": (np.empty(0, np.uint8), (0,), F16)}
    out = sf.place_held(held, 0, {"ids": DType.int64, "none": F16}, None)
    assert host_device.mem[out["ids"].data_ptr()] == ids.tobytes()
    assert out["ids"].nbx_dtype == DType.int64 and tuple(out["none"].shape) == (0,)
