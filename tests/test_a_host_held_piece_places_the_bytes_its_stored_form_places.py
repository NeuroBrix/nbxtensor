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


# --- host tensors placed by the library's public door (`nbxtensor.io.place_host_tensors`) ---------------------------
# A tensor held on the host (read from an SSD, kept in RAM, page-locked or not) is placed with no host copy and lands
# the bytes `place_in_arena` lands from the same bytes read off the disk. RED if: a tensor's dtype read from
# `Tensor.dtype` (a Triton dtype) instead of `Tensor.nbx_dtype`, a strided tensor's bytes placed in their memory order,
# a contiguous tensor copied on the host, a 0-element tensor given arena room, a target spelled as a Triton dtype, a
# safetensors code or a numpy type refused, a None or unknown target let through.
import triton.language as tl

from nbxtensor import Tensor
from nbxtensor.io import place_host_tensors

I64, BOOL = DType.int64, DType.bool_
# stored -> (target, its spellings): a widening on the device, a narrowing on the host, a dtype kept as read
HOST_TARGET = {BF16: F16, F16: BF16, F32: F16, I64: I64, BOOL: BOOL}
SPELL = {
    "dtype": {F16: F16, BF16: BF16, I64: I64, BOOL: BOOL},
    "triton": {F16: tl.float16, BF16: tl.bfloat16, I64: tl.int64, BOOL: tl.int1},
    "code": {F16: "F16", BF16: "BF16", I64: "I64", BOOL: "BOOL"},
}
HSHAPE = (3, 4, 2, 2)       # stored (C, K, R, S): its transpose is the strided (K, C, R, S) weight


def _host_bytes(dtype, shape) -> np.ndarray:
    """The values a host tensor of `dtype` holds, as the numpy array of its bits (bf16 in uint16)."""
    n = int(np.prod(shape))
    v = np.random.default_rng(11).standard_normal(n).astype(np.float32) * 3.7
    if dtype == BF16:
        return f32_to_bf16_bits(v, out=np.empty(n, np.uint16)).reshape(shape)
    if dtype == I64:
        return (v * 1e6).astype(np.int64).reshape(shape)
    if dtype == BOOL:
        return (v > 0).reshape(shape)
    return v.astype(_NP[dtype]).reshape(shape)


def _pinned(bits: np.ndarray, dtype) -> "Tensor":
    """A page-locked host tensor holding `bits`, filled through its own memory (no device copy is faked here)."""
    t = Tensor.empty_host(bits.shape, dtype, pinned=True)
    t.bits().host_view().reshape(-1).view(np.uint8)[:] = np.ascontiguousarray(bits).reshape(-1).view(np.uint8)
    assert t.is_pinned
    return t


def _host_tensor(bits: np.ndarray, dtype, layout) -> "Tensor":
    if layout == "pinned":
        t = _pinned(bits, dtype)
    else:
        t = Tensor.from_numpy(bits, dtype if dtype == BF16 else None, device="cpu")
    if layout == "strided":
        t = t.transpose(0, 1)
    assert t.is_cpu and t.nbx_dtype == dtype and t.is_contiguous() == (layout != "strided")
    return t


def _disk_raw(bits: np.ndarray, layout) -> np.ndarray:
    """The bytes a safetensors file stores for the tensor `_host_tensor` builds: its values in row-major order."""
    return np.ascontiguousarray(bits.transpose(1, 0, 2, 3) if layout == "strided" else bits).reshape(-1).view(np.uint8)


@pytest.mark.parametrize("spelling", sorted(SPELL))
@pytest.mark.parametrize("layout", ["pageable", "pinned", "strided"])
@pytest.mark.parametrize("stored", [BF16, F16, F32, I64, BOOL])
def test_a_host_tensor_places_the_bytes_its_disk_bytes_place(stored, layout, spelling, io, host_device):
    bits = _host_bytes(stored, HSHAPE)
    t = _host_tensor(bits, stored, layout)
    target = HOST_TARGET[stored]
    krsc = {"w"} if stored in (BF16, F16, F32) else None
    disk = sf.place_in_arena(_disk_raw(bits, layout), tuple(t.shape), stored, None, target, bool(krsc),
                             host_device, 0, io)
    out = place_host_tensors({"w": t}, 0, {"w": SPELL[spelling][target]}, krsc, io)
    w = out["w"]
    assert host_device.mem[w.data_ptr()] == host_device.mem[disk.data_ptr()]
    assert w.nbx_dtype == target
    assert (tuple(w.shape), tuple(w.stride())) == (tuple(disk.shape), tuple(disk.stride()))
    assert out["_arenas"] == _HostArenas.last.devices
    assert _HostArenas.last.reserved == {0: int(np.prod(HSHAPE)) * {F16: 2, BF16: 2, I64: 8, BOOL: 1}[target]}


@pytest.mark.parametrize("layout", ["pageable", "pinned"])
def test_a_contiguous_host_tensor_is_read_in_place(layout, io, host_device, monkeypatch):
    """No host copy: the bytes `place_in_arena` reads are the tensor's own memory."""
    seen, real = {}, sf.place_in_arena
    monkeypatch.setattr(sf, "place_in_arena", lambda raw, *a: seen.setdefault("raw", raw) is raw and real(raw, *a))
    t = _host_tensor(_host_bytes(BF16, HSHAPE), BF16, layout)
    place_host_tensors({"w": t}, 0, {"w": BF16})
    assert seen["raw"].ctypes.data == t.data_ptr() and seen["raw"].nbytes == t.nbytes()


def test_a_strided_host_tensor_is_read_once_in_its_row_major_order(io, host_device, monkeypatch):
    seen, real = {}, sf.place_in_arena
    monkeypatch.setattr(sf, "place_in_arena", lambda raw, *a: seen.setdefault("raw", raw) is raw and real(raw, *a))
    bits = _host_bytes(F16, HSHAPE)
    t = _host_tensor(bits, F16, "strided")
    place_host_tensors({"w": t}, 0, {"w": F16})
    assert seen["raw"].ctypes.data != t.data_ptr()
    assert seen["raw"].tobytes() == _disk_raw(bits, "strided").tobytes()


def test_a_host_tensor_of_no_element_takes_no_arena_room(io, host_device):
    empty = Tensor.from_numpy(np.zeros((0, 4), np.float16), device="cpu")
    out = place_host_tensors({"e": empty}, 0, {"e": "F32"})
    assert _HostArenas.last.reserved == {} and out["e"].numel() == 0 and tuple(out["e"].shape) == (0, 4)
    assert out["e"].nbx_dtype == F32
    full = _host_tensor(_host_bytes(F16, HSHAPE), F16, "pageable")
    out = place_host_tensors({"e": empty, "w": full}, 0, {"e": F16, "w": F16})
    assert _HostArenas.last.reserved == {0: int(np.prod(HSHAPE)) * 2} and out["e"].numel() == 0


def test_a_host_tensor_is_read_at_its_library_dtype_not_its_kernel_dtype(host_device):
    """A complex64 tensor's kernel dtype (`Tensor.dtype`) is float32: read through it, its bytes would land as half as
    many float32 values. Read at its library dtype it is refused, the format storing no complex."""
    t = Tensor.from_numpy(np.ones(4, np.complex64), device="cpu")
    assert t.nbx_dtype == DType.complex64
    with pytest.raises(ValueError, match="place_host_tensors: stored dtype of 'z'.*complex64.*no safetensors code"):
        place_host_tensors({"z": t}, 0, {"z": F32})


class _CountingPool:
    """A thread pool that counts the parts of a host conversion handed to it."""
    def __init__(self):
        self.pool, self.parts = ThreadPoolExecutor(2), 0

    def submit(self, fn, *args):
        self.parts += 1
        return self.pool.submit(fn, *args)


def test_a_large_host_conversion_is_split_across_the_application_s_pool(host_device):
    n = 3 * (sf._CONVERT_PART // 4) + 7          # fp32 elements: more than one conversion part
    bits = np.random.default_rng(3).standard_normal(n).astype(np.float32)
    counting = _CountingPool()
    try:
        out = place_host_tensors({"w": Tensor.from_numpy(bits, device="cpu")}, 0, {"w": F16}, None, (2, counting))
    finally:
        counting.pool.shutdown()
    assert counting.parts > 1
    assert host_device.mem[out["w"].data_ptr()] == bits.astype(np.float16).tobytes()


def test_a_value_that_is_not_a_host_tensor_is_refused_by_name(host_device):
    with pytest.raises(ValueError, match="'w'.*ndarray"):
        place_host_tensors({"w": np.zeros(4, np.float16)}, 0, {"w": F16})
    t = _host_tensor(_host_bytes(F16, HSHAPE), F16, "pageable")
    with pytest.raises(RuntimeError, match="'w'"):
        place_host_tensors({"w": t}, 0, {})


@pytest.mark.parametrize("bad,match", [(None, "None"), (object(), "object"), ("Q9", "'Q9'"),
                                       (DType.complex64, "safetensors code")])
def test_a_target_that_is_no_dtype_of_the_format_is_refused_by_name(bad, match, host_device):
    t = _host_tensor(_host_bytes(F16, HSHAPE), F16, "pageable")
    with pytest.raises(ValueError, match=match) as e:
        place_host_tensors({"w": t}, 0, {"w": bad})
    assert "'w'" in str(e.value)


SPELLINGS = {F16: [F16, tl.float16, "F16", "float16", np.float16, np.dtype(np.float16)],
             BF16: [BF16, tl.bfloat16, "BF16", "bf16"],
             F32: [F32, tl.float32, "F32", np.float32]}


@pytest.mark.parametrize("stored,target", [(F32, F16), (F32, BF16), (BF16, F16), (F16, F16)])
def test_every_spelling_of_a_dtype_places_what_the_dtype_places(stored, target, io, host_device):
    """`place_in_arena`, `held_form` and `place_held` take any spelling `parse_dtype` reads, stored and target."""
    raw = _stored(stored)
    want = sf.place_in_arena(raw, SHAPE, stored, _NP[stored], target, False, host_device, 0, io)
    want_held = sf.held_form(raw, SHAPE, stored, _NP[stored], target, io)
    for s_spell in SPELLINGS[stored]:
        for t_spell in SPELLINGS[target]:
            got = sf.place_in_arena(raw, SHAPE, s_spell, None, t_spell, False, host_device, 0, io)
            assert host_device.mem[got.data_ptr()] == host_device.mem[want.data_ptr()] and got.nbx_dtype == target
            h_raw, h_dtype, h_np = sf.held_form(raw, SHAPE, s_spell, None, t_spell, io)
            assert (h_raw.tobytes(), h_dtype, h_np) == (want_held[0].tobytes(), want_held[1], want_held[2])
            out = sf.place_held({"w": (h_raw, SHAPE, h_spell_of(h_dtype))}, 0, {"w": t_spell}, None)
            assert host_device.mem[out["w"].data_ptr()] == host_device.mem[want.data_ptr()]


def h_spell_of(d):
    """The held dtype spelled as a Triton dtype, as an application holding Tensors reads it from `Tensor.dtype`."""
    return {F16: tl.float16, BF16: tl.bfloat16, F32: tl.float32}[d]


@pytest.mark.parametrize("bad,match", [(None, "None"), (object(), "object"), ("Q9", "'Q9'")])
def test_a_dtype_that_is_none_or_unknown_is_refused_by_name(bad, match, io, host_device):
    raw = _stored(F16)
    with pytest.raises(ValueError, match=match):
        sf.place_in_arena(raw, SHAPE, F16, None, bad, False, host_device, 0, io)
    with pytest.raises(ValueError, match=match):
        sf.held_form(raw, SHAPE, bad, None, F16, io)
    with pytest.raises(ValueError, match="'w'"):
        sf.place_held({"w": (raw, SHAPE, bad)}, 0, {"w": F16}, None)


@pytest.mark.parametrize("stored,target", [(F16, F32), (BF16, F16), (F32, BF16), (I64, I64), (BOOL, BOOL)])
def test_on_the_card_host_tensors_are_placed_with_their_exact_values(stored, target):
    """The real door on the real card (Metal on the reference Apple host): no mock, values read back exactly."""
    if DA.device_count() == 0:          # only a machine without an accelerator skips; any other error fails
        pytest.skip("no accelerator on this machine")
    dev = DA.get_device()
    bits = _host_bytes(stored, (8, 6))
    host = {"p": _host_tensor_2d(bits, stored, pinned=True), "q": _host_tensor_2d(bits, stored, pinned=False)}
    out = place_host_tensors(host, dev, {"p": target, "q": target.name})
    DA.sync_device()
    if stored == target:
        want = bits.tobytes()
    elif target == F32:
        want = bits.astype(np.float32).tobytes()
    elif target == F16:         # bf16 widened to f16 on the card, as the library's host conversion widens it
        want = bf16_bits_to_f16(bits.reshape(-1), out=np.empty(bits.size, np.float16)).tobytes()
    else:                       # f32 narrowed to bf16 on the host
        want = f32_to_bf16_bits(bits.reshape(-1), out=np.empty(bits.size, np.uint16)).tobytes()
    for k in ("p", "q"):
        assert out[k].nbx_dtype == target and tuple(out[k].shape) == (8, 6) and not out[k].is_cpu
        assert _device_bytes(out[k]) == want
    assert set(out["_arenas"]) == {dev}


def _host_tensor_2d(bits, dtype, pinned):
    return (Tensor.from_numpy(bits, dtype if dtype == BF16 else None, device="cpu").pin_host() if pinned else
            Tensor.from_numpy(bits, dtype if dtype == BF16 else None, device="cpu"))


@pytest.mark.parametrize("held", [F16, BF16])       # a card without native bf16 holds a bf16 weight at f16; one with it
def test_on_the_card_host_tensors_place_what_a_disk_load_of_the_same_file_places(held, tmp_path):
    """The same `.safetensors` file loaded by the disk door (`load_into_arenas`) and read on the host then placed by
    `place_host_tensors`: the device bytes and values are the same, a bf16 weight past the half range included."""
    if DA.device_count() == 0:          # only a machine without an accelerator skips; any other error fails
        pytest.skip("no accelerator on this machine")
    import json
    import struct
    from nbxtensor import memory as M
    from nbxtensor.io.reader import Reader
    dev = DA.get_device()
    rng = np.random.default_rng(4270)
    bf = f32_to_bf16_bits((rng.standard_normal(3000) * 9e4).astype(np.float32)).reshape(60, 50)
    arrays = {"a.bf16": ("BF16", bf), "b.f32": ("F32", rng.standard_normal((6, 70)).astype(np.float32)),
              "c.f16": ("F16", rng.standard_normal((5, 7)).astype(np.float16)),
              "d.conv": ("BF16", f32_to_bf16_bits(rng.standard_normal(48).astype(np.float32)).reshape(4, 3, 2, 2))}
    hdr, blob = {}, b""
    for k, (code, arr) in arrays.items():
        hdr[k] = {"dtype": code, "shape": list(arr.shape), "data_offsets": [len(blob), len(blob) + arr.nbytes]}
        blob += arr.tobytes()
    text = json.dumps(hdr).encode()
    path = tmp_path / "w.safetensors"
    path.write_bytes(struct.pack("<Q", len(text)) + text + blob)
    rule = {BF16: held, F32: F16}                   # the caller's held dtype per stored dtype, the rest as stored
    stored = {"BF16": BF16, "F32": F32, "F16": F16}
    targets = {k: rule.get(stored[c], stored[c]) for k, (c, _) in arrays.items()}
    m = M.weight_arenas()
    m.reserve(dev, 1 << 16)
    m.allocate()
    reader = Reader(2)
    disk = sf.load_into_arenas(str(path), hdr, 8 + len(text), reader=reader, arenas=m,
                               held_dtype=lambda s: rule.get(s, s), devices={}, default_device=dev,
                               chunk_bytes=4096, slots=2, krsc={"d.conv"})
    reader.close()
    data = np.fromfile(path, np.uint8)[8 + len(text):]          # the same file read on the host
    host = {k: Tensor.from_numpy(data[h["data_offsets"][0]:h["data_offsets"][1]].view(arrays[k][1].dtype)
                                 .reshape(arrays[k][1].shape), stored[h["dtype"]], device="cpu")
            for k, h in hdr.items()}
    out = place_host_tensors(host, dev, targets, krsc={"d.conv"})
    DA.sync_device()
    for k in arrays:
        assert out[k].nbx_dtype == disk[k].nbx_dtype == targets[k], k
        assert tuple(out[k].shape) == tuple(disk[k].shape) and tuple(out[k].stride()) == tuple(disk[k].stride()), k
        assert _device_bytes(out[k]) == _device_bytes(disk[k]), k
        assert out[k].numpy().tobytes() == disk[k].numpy().tobytes(), k
