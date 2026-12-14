"""Stand-ins for the direct reader's tests (`nbxtensor.io.direct`), card-free.

`HostCard`: a card kept in host bytes. Its uploads run LAZILY, in stream order, only when an event recorded after them
is waited (or the ring closes): a staging slot reused before the event of its last copies completed would have its
bytes read after they were overwritten, and the tensor would land wrong. Every call is logged in order (`log`), the
reads into its page-locked slots included (`RecordingReader`), so a test reads the order itself.

`write_safetensors(path, tensors, gaps=None)`: a safetensors file written by hand (bfloat16 included, which numpy cannot
name), each tensor's bytes after an optional gap of zero bytes, the header's JSON in the order given.

`EDGES`, `NANS`, `edge_bits()`: the bfloat16 patterns a narrowing to float16 must saturate (past 65504, +-inf) or keep
(a NaN), and the float16 each is held at; one table for the host rule's tests and the card's.
"""
import ctypes
import json
import struct

import numpy as np

from nbxtensor.dtype.convert import bf16_bits_to_f16

# bf16 patterns -> the float16 the loaders hold them at
EDGES = {
    0x477F: 65280.0,           # the largest bf16 below the fp16 bound: exact in fp16
    0x4780: 65504.0,           # 65536: past the bound, an fp16 infinity once converted -> held at the bound
    0x477F | 0x8000: -65280.0,
    0xC780: -65504.0,          # -65536
    0x7F7F: 65504.0,           # bf16's largest finite (3.39e38)
    0xFF7F: -65504.0,
    0x7F80: 65504.0,           # +inf
    0xFF80: -65504.0,          # -inf
    0x3F80: 1.0,
    0x0000: 0.0,
    0x8000: -0.0,
    0x3380: float(np.float16(2.0 ** -24)),   # fp16's smallest subnormal, exact
}
NANS = [0x7FC0, 0xFFC0, 0x7F81]


def edge_bits():
    """The EDGES patterns then the NANS, as bfloat16 bits."""
    return np.array(list(EDGES) + NANS, dtype=np.uint16)


class HostCard:
    def __init__(self, unified=False, index=0):
        self.index, self._unified = index, unified
        self.log, self.queue, self.events, self.waited = [], [], {}, set()
        self.slots, self.memory, self.freed = {}, {}, []
        self._ev = 0

    # the calls of `direct._Card`
    def unified(self):
        return self._unified

    def select(self):
        self.log.append(("select", self.index))

    def pinned(self, nbytes):
        buf = np.zeros(nbytes, np.uint8)
        self.slots[buf.ctypes.data] = buf
        self.log.append(("pinned", buf.ctypes.data, nbytes))
        return buf.ctypes.data

    def free_pinned(self, ptr):
        assert ptr in self.slots
        self.freed.append(ptr)
        self.log.append(("free", ptr))

    def upload(self, dst, src, nbytes):
        self.queue.append(("copy", dst, src, nbytes))
        self.log.append(("upload", self.slot_of(src), nbytes))

    def half_in_place(self, ptr, count):
        self.queue.append(("half", ptr, count))
        self.log.append(("half", count))

    def record(self):
        self._ev += 1
        self.events[self._ev] = len(self.queue)
        self.log.append(("record", self._ev))
        return self._ev

    def wait(self, event):
        assert event not in self.waited, f"event {event} waited twice"
        self.waited.add(event)
        self._run(self.events[event])
        self.log.append(("wait", event))

    def alloc(self, nbytes):
        buf = np.zeros(max(nbytes, 1), np.uint8)
        self.memory[buf.ctypes.data] = buf
        return buf.ctypes.data, buf

    # the stand-in's own
    def _run(self, upto):
        done = getattr(self, "_done", 0)
        for op in self.queue[done:upto]:
            if op[0] == "copy":
                ctypes.memmove(op[1], op[2], op[3])
            else:
                bits = np.ctypeslib.as_array((ctypes.c_uint16 * op[2]).from_address(op[1]))
                bf16_bits_to_f16(bits.copy(), out=bits.view(np.float16), saturate=True)
        self._done = max(done, upto)

    def slot_of(self, ptr):
        for base, buf in self.slots.items():
            if base <= ptr < base + buf.nbytes:
                return base
        return None


class RecordingReader:
    """The weight reader's calls the direct reader makes (`read_bytes`, `io`), each read logged on `card` with the
    staging slot it lands in (None for a host buffer of its own); `outs`: the address each read landed at (None for
    a buffer the reader made)."""

    def __init__(self, card=None, workers=2):
        from concurrent.futures import ThreadPoolExecutor
        self.card, self.reads, self.outs = card, [], []
        self._pool = ThreadPoolExecutor(workers)
        self.io = (workers, self._pool)

    def read_bytes(self, fd, offset, nbytes, out=None):
        from nbxtensor.io import safetensors as sf
        slot = None if (out is None or self.card is None) else self.card.slot_of(out.ctypes.data)
        self.reads.append((offset, nbytes, slot))
        self.outs.append(None if out is None else out.ctypes.data)
        if self.card is not None:
            self.card.log.append(("read", slot, nbytes))
        return sf.read_bytes(fd, offset, nbytes, self.io, out)

    def close(self):
        self._pool.shutdown()


def write_safetensors(path, tensors, gaps=None):
    """`tensors`: {key: (code, shape, bytes)}; `gaps`: {key: zero bytes before it}. Returns the data start."""
    gaps = gaps or {}
    header, blob = {}, b""
    for key, (code, shape, raw) in tensors.items():
        blob += b"\0" * gaps.get(key, 0)
        header[key] = {"dtype": code, "shape": list(shape), "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    text = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text + blob)
    return 8 + len(text)


def device_bytes(t):
    """The bytes of a stand-in card's (or a host) tensor."""
    return ctypes.string_at(t.data_ptr(), t.nbytes()) if t.nbytes() else b""
