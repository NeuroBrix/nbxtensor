"""The host conversions of one read (`nbxtensor.io.safetensors._convert_together` and the loads of `io.direct`): shared by
the work there is, not by the number of threads. A model of thousands of small weights loaded at 136 MB/s when each
weight was cut into one part per processor (80 parts of 40 KB: the threads waited for each other's lock); a small weight
is now one thread's, a large one is cut into parts of at least `_CONVERT_PART` bytes.

What each cell would do on wrong code: a part lost, doubled or written at another weight's place differs in bytes; one
part per worker whatever the size gives more parts than counted; a pool used for one part is counted; an error raised
before the other parts ended leaves a thread writing into memory the caller took back; a staged chunk past its slot is
refused by the ring, and two weights side by side in a slot at a wrong offset differ in bytes. A host read bounded by
the largest weight reads the small ones one at a time: nothing is left to share; a read past the caller's size, or a new
buffer per read, is counted."""
from __future__ import annotations

import json
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from _direct_card import HostCard
from nbxtensor.dtype.convert import bf16_bits_to_f16
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.io import Reader, direct, read_safetensors
from nbxtensor.io import safetensors as sf

PART = 1 << 12


class _Counting:
    """An executor that keeps the stored bytes of every part handed to it."""
    def __init__(self, pool):
        self.pool, self.parts = pool, []

    def submit(self, fn, batch):
        self.parts.append(sum(src.nbytes for _, src, _ in batch))
        return self.pool.submit(fn, batch)


@pytest.fixture
def small_part(monkeypatch):
    monkeypatch.setattr(sf, "_CONVERT_PART", PART)


def _weights(sizes):
    rng = np.random.default_rng(7)
    return [rng.integers(0, 1 << 16, n, dtype=np.uint16) for n in sizes]


def _run(sizes, workers):
    """The narrowing of weights of `sizes` elements together under `workers`: (the bytes held, the parts handed out)."""
    srcs, outs = _weights(sizes), [np.full(n, 7, np.float16) for n in sizes]
    with ThreadPoolExecutor(max(workers, 1)) as pool:
        counted = _Counting(pool)
        sf._convert_together([(sf._converter(DType.bfloat16, DType.float16), s, o) for s, o in zip(srcs, outs)],
                             (workers, counted))
    for s, o in zip(srcs, outs):
        assert o.tobytes() == bf16_bits_to_f16(s, saturate=True).tobytes()
    return counted.parts


@pytest.mark.parametrize("workers", [1, 2, 3, 5, 8, 80])
@pytest.mark.parametrize("sizes", [
    [PART // 2] * 9, [1] * 50, [0, 3, 0], [PART * 8 + 5], [PART * 8 + 5, 1, 17, PART // 2, 0, PART * 3 + 1, 2], [],
], ids=["one part each", "tiny", "with empty ones", "one large", "mixed", "none"])
def test_any_share_gives_the_bytes_of_one_call(small_part, sizes, workers):
    parts = _run(sizes, workers)
    if workers == 1:
        assert parts == [], "one worker converts in the calling thread"
    assert sum(parts) in (0, 2 * sum(sizes))


def test_a_small_weight_is_one_thread_s_and_a_large_one_is_cut_by_its_work(small_part):
    assert _run([PART // 2] * 9, 80) == [PART] * 9
    assert _run([PART * 4], 3) == [n * 2 for n in (5462, 5462, 5460)], "at most one part per worker"
    assert _run([PART + PART // 2], 80) == [PART] * 3, "never a part under the measured size"
    assert _run([PART // 2 - 1], 80) == [], "less than a part's work never leaves the calling thread"


def test_tiny_weights_share_a_part(small_part):
    parts = _run([PART // 16] * 64, 80)
    assert parts == [PART] * 8


def test_no_more_threads_than_the_library_measured_to_gain(small_part, monkeypatch):
    assert len(_run([PART * 64], 80)) == sf._CONVERT_THREADS
    monkeypatch.setattr(direct.os, "sched_getaffinity", lambda pid: set(range(80)), raising=False)
    assert direct._convert_workers() == sf._CONVERT_THREADS
    monkeypatch.setattr(direct.os, "sched_getaffinity", lambda pid: {4, 9, 11}, raising=False)
    assert direct._convert_workers() == 3, "the processors offered to the process bound the threads"


def test_an_error_is_raised_as_it_is_once_every_part_has_ended(small_part):
    """The first part fails at once while the others still write: the caller may free the buffers when the error reaches
    it, so no part may still run."""
    class Broken(Exception):
        pass
    error, running, lock = Broken("this weight"), [0], threading.Lock()

    def convert(src, out):
        if src[0] == 0:
            raise error
        with lock:
            running[0] += 1
        time.sleep(0.05)
        out[:] = src
        with lock:
            running[0] -= 1

    srcs = [np.full(PART // 2, i, np.uint16) for i in range(6)]
    outs = [np.zeros_like(s) for s in srcs]
    with ThreadPoolExecutor(3) as pool:
        with pytest.raises(Broken) as got:
            sf._convert_together([(convert, s, o) for s, o in zip(srcs, outs)], (3, pool))
        assert got.value is error
        assert running == [0]
        assert all((o == i).all() for i, o in enumerate(outs)), "a part was still running, or never ran"


def test_the_narrowing_is_the_same_on_every_pattern_with_and_without_a_destination():
    """All 65 536 patterns against the widening to float32 and numpy's own cast, saturated or not, NaN included, over a
    size that takes one block and one that takes several."""
    every = np.arange(1 << 16, dtype=np.uint16)
    with np.errstate(over="ignore", invalid="ignore"):
        plain = (every.astype(np.uint32) << 16).view(np.float32).astype(np.float16)
    held = np.clip(plain, np.float16(-65504), np.float16(65504))
    for repeat in (1, 5):
        bits = np.tile(every, repeat)
        for saturate, want in ((False, plain), (True, held)):
            want = np.tile(want, repeat).tobytes()
            assert bf16_bits_to_f16(bits, saturate=saturate).tobytes() == want
            out = np.empty(bits.shape, np.float16)
            assert bf16_bits_to_f16(bits, out=out, saturate=saturate) is out and out.tobytes() == want
            same = bits.copy()
            bf16_bits_to_f16(same, out=same.view(np.float16), saturate=saturate)
            assert same.tobytes() == want, "in its own bytes"


# ---- the loads

_MODEL = [("a", "F32", 5000), ("b", "BF16", 301), ("c", "F16", 77), ("d", "BF16", 9001), ("e", "F64", 33),
          ("f", "F32", 2), ("g", "BF16", 0), ("h", "F16", 4096), ("i", "BF16", 3)]
_HELD = {DType.float32: DType.bfloat16, DType.bfloat16: DType.float32, DType.float16: DType.float32,
         DType.float64: DType.float16}
_STORED = {"F32": DType.float32, "F16": DType.float16, "F64": DType.float64, "BF16": DType.bfloat16}


@pytest.fixture
def model(tmp_path):
    """A file whose weights are held in three dtypes of two widths, and each weight's held bytes made one call at a
    time."""
    rng, header, raws, want, at = np.random.default_rng(3), {}, [], {}, 0
    for name, code, n in _MODEL:
        a = rng.standard_normal(n) * 100
        raw = (rng.integers(0, 1 << 15, n, dtype=np.uint16) if code == "BF16"
               else a.astype({"F32": np.float32, "F16": np.float16, "F64": np.float64}[code])).tobytes()
        header[name] = {"dtype": code, "shape": [n], "data_offsets": [at, at + len(raw)]}
        at += len(raw)
        raws.append(raw)
        stored = _STORED[code]
        held = _HELD[stored]
        want[name] = sf.convert_into(raw, stored, held, np.empty(n * sf.itemsize(held), np.uint8)).tobytes()
    head = json.dumps(header).encode()
    path = tmp_path / "m.safetensors"
    path.write_bytes(struct.pack("<Q", len(head)) + head + b"".join(raws))
    return path, want


@pytest.mark.parametrize("workers", [1, 5])
@pytest.mark.parametrize("chunk", [4096, 1 << 14, 1 << 20])
@pytest.mark.parametrize("where", ["host", "staged", "unified"])
def test_a_load_that_converts_its_reads_together_holds_each_weight_s_bytes(model, monkeypatch, where, chunk, workers):
    path, want = model
    monkeypatch.setattr(sf, "_CONVERT_PART", 1 << 10)
    monkeypatch.setattr(direct, "_convert_workers", lambda: workers)
    card = None if where == "host" else HostCard(unified=where == "unified")
    reader = Reader(ceiling=2)
    try:
        got = read_safetensors(path, device="cpu" if card is None else "cuda:0", reader=reader, chunk_bytes=chunk,
                               slots=2, hold_as=_HELD.__getitem__, _card=card)
        for name, _, n in _MODEL:
            held = got[name]
            nbytes = n * sf.itemsize(held.dtype)
            assert direct._host_array(held.data_ptr(), nbytes).tobytes() == want[name], name
    finally:
        reader.close()


def test_a_staged_read_takes_one_slot_for_all_its_weights(model, monkeypatch):
    """One slot and one event per read, not per weight: a ring of two slots held a model of small weights to two weights
    in flight. Every weight starts in the slot on an element of its held dtype."""
    path, _ = model
    card, upload, odd = HostCard(unified=False), HostCard.upload, []

    def aligned(dst, src, nbytes):
        unit = next(sf.itemsize(h) for (p, h) in placed if p <= dst < p + max(1, sizes[p]))
        odd.extend([src] if src % unit else [])
        return upload(card, dst, src, nbytes)

    placed, sizes, alloc = [], {}, card.alloc
    held_of = {n * sf.itemsize(_HELD[_STORED[c]]): _HELD[_STORED[c]] for _, c, n in _MODEL}

    def recorded(nbytes):
        ptr, owner = alloc(nbytes)
        placed.append((ptr, held_of[nbytes]))
        sizes[ptr] = nbytes
        return ptr, owner

    monkeypatch.setattr(card, "upload", aligned)
    monkeypatch.setattr(card, "alloc", recorded)
    taken = []
    take = direct._Ring.take
    monkeypatch.setattr(direct._Ring, "take", lambda ring: taken.append(1) or take(ring))
    reader = Reader(ceiling=1)
    try:
        read_safetensors(path, device="cuda:0", reader=reader, chunk_bytes=1 << 20, slots=2,
                         hold_as=_HELD.__getitem__, _card=card)
    finally:
        reader.close()
    assert odd == [], "a weight starts off its element in the slot"
    layout = direct.ShardLayout(str(path))
    step = direct.read_bound(max(e.nbytes for e in layout.entries.values()), 1 << 20) // 2
    runs = direct.coalesce(layout, [k for k, e in layout.entries.items()], step)
    assert len(runs) < len([1 for *_, n in _MODEL if n]), "the model must hold a read of several weights"
    assert len(taken) == sum(-(-(r.end - r.begin) // step) for r in runs)


# ---- the reads of the tensors converted into host memory

MiB = 1 << 20


@pytest.mark.parametrize("bound, chunk, converted, want", [
    (3 * MiB, 64 * MiB, 1 << 40, 24 * MiB), (3 * MiB, 8 * MiB, 1 << 40, 8 * MiB), (3 * MiB, 64 * MiB, 5 * MiB, 5 * MiB),
    (3 * MiB, 64 * MiB, 5 * MiB + 1, 5 * MiB + 4096), (48 * MiB, 64 * MiB, 1 << 40, 48 * MiB),
    (4096, 1 << 14, 0, 4096), (4096, 5000, 1 << 40, 8192)])
def test_the_bound_of_a_converted_read(bound, chunk, converted, want):
    assert direct.convert_read_bound(bound, chunk, converted) == want


def _small_weights(tmp_path, count, extra=()):
    """`count` bfloat16 weights of 4096 bytes side by side, then the `extra` (name, code, elements)."""
    rng, header, raws, at = np.random.default_rng(5), {}, [], 0
    for name, code, n in [(f"w{i:03d}", "BF16", 2048) for i in range(count)] + list(extra):
        raw = rng.integers(0, 1 << 15, n, dtype=np.uint16).tobytes()
        header[name] = {"dtype": code, "shape": [n], "data_offsets": [at, at + len(raw)]}
        at += len(raw)
        raws.append(raw)
    head = json.dumps(header).encode()
    path = tmp_path / "s.safetensors"
    path.write_bytes(struct.pack("<Q", len(head)) + head + b"".join(raws))
    return path, dict(zip(header, raws))


class _Reads(Reader):
    """A reader that keeps the size of each read and where it landed."""
    def __init__(self):
        super().__init__(ceiling=1)
        self.sizes, self.at = [], []

    def read_bytes(self, fd, offset, nbytes, out=None):
        got = super().read_bytes(fd, offset, nbytes, out)
        self.sizes.append(nbytes)
        self.at.append(got.ctypes.data)
        return got


@pytest.mark.parametrize("where", ["host", "unified"])
def test_small_weights_converted_into_host_memory_are_read_several_at_a_time_into_one_buffer(tmp_path, monkeypatch,
                                                                                         where):
    """64 weights of 4 KiB with reads of 32 KiB offered: 8 reads of 8 weights into one buffer, each read one call of
    the shared conversion. At the bound of the largest weight they were 64 reads, one weight each."""
    path, raws = _small_weights(tmp_path, 64)
    calls, together = [], sf._convert_together
    monkeypatch.setattr(sf, "_convert_together", lambda jobs, io: calls.append(len(jobs)) or together(jobs, io))
    reader = _Reads()
    try:
        got = read_safetensors(path, device="cpu" if where == "host" else "cuda:0", reader=reader, chunk_bytes=1 << 15,
                               slots=2, hold_as=lambda d: DType.float16,
                               _card=None if where == "host" else HostCard(unified=True))
        for name, raw in raws.items():
            want = bf16_bits_to_f16(np.frombuffer(raw, np.uint16), saturate=True).tobytes()
            assert direct._host_array(got[name].data_ptr(), len(raw)).tobytes() == want, name
    finally:
        reader.close()
    assert reader.sizes == [1 << 15] * 8 and calls == [8] * 8
    assert len(set(reader.at)) == 1, "one buffer serves every read of the load"


def test_the_kept_weights_among_converted_ones_stay_at_the_load_s_bound(tmp_path):
    """On a unified card a weight kept as stored and alone in its run is read straight into its bytes: the larger reads
    of the converted ones do not take it into their buffer."""
    path, raws = _small_weights(tmp_path, 4, [("kept", "F16", 2048), ("last", "BF16", 2048)])
    reader = _Reads()
    try:
        got = read_safetensors(path, device="cuda:0", reader=reader, chunk_bytes=1 << 20, slots=2,
                               hold_as=lambda d: DType.float16, _card=HostCard(unified=True))
        assert got["kept"].data_ptr() in reader.at
        assert direct._host_array(got["kept"].data_ptr(), 4096).tobytes() == raws["kept"]
    finally:
        reader.close()
    assert sum(reader.sizes) <= 6 * 4096 + direct.MERGE_GAP


def test_the_narrowing_holds_one_index_buffer_whatever_the_size():
    """numpy turns 16-bit indexes into 64-bit ones in new memory at each call: four times the source, and pages the
    system hands out afresh. One buffer of `_LOOKUP_STEP` indexes serves the whole call."""
    import tracemalloc
    from nbxtensor.dtype import convert
    bits = np.arange(8 * convert._LOOKUP_STEP + 3, dtype=np.uint32).astype(np.uint16)
    out = np.empty(bits.shape, np.float16)
    bf16_bits_to_f16(bits[:1], saturate=True)                          # the table, built once
    tracemalloc.start()
    try:
        bf16_bits_to_f16(bits, out=out, saturate=True)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak <= 8 * convert._LOOKUP_STEP + (64 << 10), f"peak {peak}"


@pytest.mark.parametrize("shift", [-3, 3])
def test_a_narrowing_into_a_shifted_part_of_its_own_bytes_reads_each_pattern_before_it_is_overwritten(shift):
    from nbxtensor.dtype import convert
    n = 3 * convert._LOOKUP_STEP
    memory = np.random.default_rng(1).integers(0, 1 << 16, n + 6, dtype=np.uint16)
    src, dst = memory[3:3 + n], memory[3 + shift:3 + shift + n].view(np.float16)
    want = bf16_bits_to_f16(src.copy()).tobytes()
    bf16_bits_to_f16(src, out=dst)
    assert dst.tobytes() == want


# --- the price of a conversion's temporaries (`nbxtensor.io.convert_workspace_bytes`) -----------------------------

from nbxtensor import io as IO                                       # noqa: E402
from nbxtensor.dtype.itemsize import itemsize                        # noqa: E402

_PAIRS = [(DType.bfloat16, DType.float16), (DType.bfloat16, DType.float32), (DType.float16, DType.bfloat16),
          (DType.float32, DType.bfloat16), (DType.float64, DType.bfloat16), (DType.float32, DType.float16),
          (DType.float16, DType.float32), (DType.float64, DType.float32), (DType.int32, DType.int64),
          (DType.int64, DType.int32), (DType.int8, DType.float32)]
_TABLE = (1 << 16) * 2
#: what tracemalloc counts beside numpy's buffers in one call (frames, views, the `range`): measured 0.8 to 3.2 KB
_PY_SLACK = 8 << 10


def _raw(stored, n):
    return np.random.default_rng(3).integers(0, 256, n * itemsize(stored), dtype=np.uint8)


def _peak(stored, held, n, io=None):
    import tracemalloc
    raw, out = _raw(stored, n), np.empty(n * itemsize(held), np.uint8)
    with np.errstate(all="ignore"):
        sf.convert_into(raw[:itemsize(stored)], stored, held, out[:itemsize(held)])     # numpy's casts set up once
        tracemalloc.start()
        try:
            sf.convert_into(raw, stored, held, out, io)
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()


@pytest.mark.parametrize("n", [1, 1000, 300_000, (3 << 20) + 7])
@pytest.mark.parametrize("stored,held", _PAIRS)
def test_the_price_of_a_conversion_is_the_bytes_it_holds_in_one_thread(stored, held, n):
    """One thread: the door's figure is what tracemalloc sees the conversion hold, to the Python bookkeeping (the
    bfloat16 -> float16 table is counted by the door, already made here)."""
    want = IO.convert_workspace_bytes(stored, held, n * itemsize(stored), workers=1)
    table = _TABLE if (stored, held) == (DType.bfloat16, DType.float16) else 0
    peak = _peak(stored, held, n)
    assert want - table <= peak <= want - table + _PY_SLACK, (want, table, peak)


def test_the_price_of_each_pair_by_its_rule():
    """The figures of the card, pair by pair, for 1000 elements in one part."""
    n, intp = 1000, np.dtype(np.intp).itemsize
    price = lambda s, h: IO.convert_workspace_bytes(s, h, n * itemsize(s), workers=1)   # noqa: E731
    assert price(DType.bfloat16, DType.float16) == _TABLE + n * intp
    assert price(DType.bfloat16, DType.float32) == 4 * n
    assert price(DType.float32, DType.bfloat16) == 5 * n
    assert price(DType.float16, DType.bfloat16) == price(DType.float64, DType.bfloat16) == 4 * n + 5 * n
    for s, h in [(DType.float32, DType.float16), (DType.int32, DType.int64), (DType.int8, DType.float32)]:
        assert price(s, h) == 0
    big = 1 << 20                                                     # past one step: the step buffers stay one step
    assert IO.convert_workspace_bytes(DType.float32, DType.bfloat16, 4 * big, workers=1) == 5 * (1 << 18)
    assert IO.convert_workspace_bytes(DType.bfloat16, DType.float16, 2 * big, workers=1) == _TABLE + (1 << 16) * intp


def test_no_byte_and_a_weight_held_as_stored_cost_nothing():
    for s, h in _PAIRS:
        assert IO.convert_workspace_bytes(s, h, 0) == 0
    assert IO.convert_workspace_bytes(DType.bfloat16, DType.bfloat16, 1 << 30) == 0
    assert IO.convert_workspace_bytes("bool", "bool", 64) == 0


def test_names_are_the_dtypes_they_name():
    assert (IO.convert_workspace_bytes("bfloat16", "float16", 4096, workers=1)
            == IO.convert_workspace_bytes(DType.bfloat16, DType.float16, 4096, workers=1))


@pytest.mark.parametrize("args", [
    (DType.bfloat16, DType.int8, 64), (DType.int8, DType.bfloat16, 64), (DType.bool_, DType.bfloat16, 64),
    (DType.bfloat16, DType.float16, -2), (DType.bfloat16, DType.float16, 3), (DType.float32, DType.bfloat16, 6),
    ("no-such-dtype", DType.float16, 4), (DType.bfloat16, 7, 4), (DType.bfloat16, DType.float16, 4.0),
])
def test_what_the_conversion_refuses_the_price_refuses_by_name(args):
    with pytest.raises(ValueError, match="ZERO FALLBACK"):
        IO.convert_workspace_bytes(*args, workers=1)


@pytest.mark.parametrize("workers", [0, -1, True, 2.0])
def test_a_thread_count_that_is_none_is_refused(workers):
    with pytest.raises(ValueError, match="workers"):
        IO.convert_workspace_bytes(DType.bfloat16, DType.float16, 4096, workers=workers)


def test_a_small_weight_is_one_part_whatever_the_threads():
    nbytes = (2 << 20) * 2 - 2                                        # under two parts: one part, in the calling thread
    one = IO.convert_workspace_bytes(DType.bfloat16, DType.float32, nbytes, workers=1)
    assert one == 2 * nbytes
    for w in (2, 8, 80):
        assert IO.convert_workspace_bytes(DType.bfloat16, DType.float32, nbytes, workers=w) == one


def _parts_handed_out(stored, held, nbytes, workers):
    """The stored bytes of each part `convert_into` really hands its workers (the loader's executor, counted)."""
    raw, out = _raw(stored, nbytes // itemsize(stored)), np.empty(nbytes // itemsize(stored) * itemsize(held), np.uint8)
    with ThreadPoolExecutor(workers) as pool, np.errstate(all="ignore"):
        counted = _Counting(pool)
        sf.convert_into(raw, stored, held, out, (workers, counted))
    return counted.parts


@pytest.mark.parametrize("workers,parts", [(2, 2), (3, 3), (8, 8), (80, 8)])
@pytest.mark.parametrize("stored,held", [(DType.bfloat16, DType.float16), (DType.bfloat16, DType.float32),
                                         (DType.float16, DType.bfloat16), (DType.float32, DType.bfloat16)])
def test_a_large_weight_costs_every_part_at_once_never_more_than_eight(stored, held, workers, parts):
    """24 MiB: as many parts as threads, at most 8, all held at once; the parts priced are the parts handed out."""
    nbytes = 24 << 20
    handed = _parts_handed_out(stored, held, nbytes, workers)
    assert len(handed) == parts
    one = lambda b: IO.convert_workspace_bytes(stored, held, b, workers=1)              # noqa: E731
    table = _TABLE if (stored, held) == (DType.bfloat16, DType.float16) else 0
    want = sum(one(b) - table for b in handed) + table
    assert IO.convert_workspace_bytes(stored, held, nbytes, workers=workers) == want
    if (stored, held) == (DType.bfloat16, DType.float32):
        assert want == one(nbytes)       # a whole float32 per element: cutting changes nothing
    else:
        assert want > one(nbytes)        # each part holds its own step's buffers at the same time


def test_the_threaded_peak_never_passes_the_price():
    """8 threads over 24 MiB bfloat16 -> float32: what tracemalloc sees is at most the price (all parts at once), and
    more than one part's."""
    stored, held, nbytes = DType.bfloat16, DType.float32, 24 << 20
    want = IO.convert_workspace_bytes(stored, held, nbytes, workers=8)
    with ThreadPoolExecutor(8) as pool:
        peak = _peak(stored, held, nbytes // 2, (8, pool))
    assert want // 8 < peak <= want + 8 * _PY_SLACK, (want, peak)


def test_one_core_is_one_part_as_the_loader_runs_it(monkeypatch):
    """None: the loader's own threads (`direct._convert_workers`); one core leaves it no pool, so one part."""
    monkeypatch.setattr(direct, "_convert_workers", lambda: 1)
    with direct._convert_pool(True) as io:
        assert io is None
    nbytes, pair = 24 << 20, (DType.bfloat16, DType.float16)      # a pair whose price depends on the parts
    one_core = IO.convert_workspace_bytes(*pair, nbytes)
    assert one_core == IO.convert_workspace_bytes(*pair, nbytes, workers=1)
    assert _parts_handed_out(*pair, nbytes, 1) == []                # nothing handed out: one part, in the caller
    monkeypatch.setattr(direct, "_convert_workers", lambda: 8)
    eight = IO.convert_workspace_bytes(*pair, nbytes)
    assert eight == IO.convert_workspace_bytes(*pair, nbytes, workers=8) > one_core


def test_the_rounding_to_bfloat16_reuses_its_step_buffers_and_keeps_every_nan_quiet():
    from nbxtensor.dtype import convert
    n = 2 * convert._STEP + 5
    a = np.random.default_rng(5).standard_normal(n).astype(np.float32)
    a[[0, convert._STEP - 1, convert._STEP, n - 1]] = np.nan
    a[3] = -np.nan
    u = a.view(np.uint32).astype(np.uint64)
    want = (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF).astype(np.uint16)
    want[np.isnan(a)] = 0x7FC0
    assert convert.f32_to_bf16_bits(a).tobytes() == want.tobytes()
    out = np.full(n, 1, np.uint16)
    assert convert.f32_to_bf16_bits(a, out=out) is out and out.tobytes() == want.tobytes()
