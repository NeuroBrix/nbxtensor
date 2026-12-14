"""The direct reader's staging ring (`nbxtensor.io.direct._Ring`) to a card with memory of its own: `slots` page-locked
slots of the bound's size, taken in turn; before a slot is written again (a read straight into it, or a host conversion
into it) the event recorded after its last copies is waited; the read of the next chunk is issued before the previous
chunk's copies are waited (the overlap the ring is for); when the load returns every event was waited and every slot
given back, a load that raises after an upload included; a chunk larger than a slot is refused by name. The stand-in
card (`_direct_card.HostCard`) runs an upload only when an event after it is waited, so a slot
written early would also land wrong bytes.

What this test would do if the code were wrong: a slot taken without waiting its event, one event for several slots,
a ring that waits for each chunk before reading the next (no overlap), a slot or an event leaked - RED."""
import numpy as np
import pytest

from _direct_card import HostCard, RecordingReader, device_bytes, write_safetensors
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.io import read_safetensors


def _file(tmp_path, n=6, size=10_000):
    path = tmp_path / "ring.safetensors"
    rng = np.random.default_rng(3)
    tensors = {f"t{i}": rng.standard_normal(size).astype(np.float32) for i in range(n)}
    write_safetensors(path, {k: ("F32", v.shape, v.tobytes()) for k, v in tensors.items()})
    return path, tensors


def _staged(path, slots, hold_as=None, chunk=8192):
    card = HostCard()
    reader = RecordingReader(card)
    got = read_safetensors(path, device="cuda:0", reader=reader, chunk_bytes=chunk, slots=slots, hold_as=hold_as,
                           _card=card)
    reader.close()
    return got, card


def _writes_wait_for_their_slot(card):
    """Every write into a slot (a read into it, or the upload that follows a host conversion into it) comes after
    the wait of the event recorded after that slot's previous copies."""
    last_event, waited, pending = {}, set(), None
    for entry in card.log:
        if entry[0] == "read" and entry[1] is not None:
            slot = entry[1]
            assert slot not in last_event or last_event[slot] in waited, f"slot {slot} read into before its event"
            pending = slot
        elif entry[0] == "upload":
            slot = entry[1]
            if pending != slot:            # a host conversion wrote the slot just before this upload
                assert slot not in last_event or last_event[slot] in waited, f"slot {slot} converted into early"
            pending = slot
        elif entry[0] == "record":
            last_event[pending] = entry[1]
        elif entry[0] == "wait":
            waited.add(entry[1])
    return last_event


@pytest.mark.parametrize("slots", [1, 2, 3])
def test_a_slot_is_written_again_only_after_its_event(tmp_path, slots):
    path, tensors = _file(tmp_path)
    got, card = _staged(path, slots)
    _writes_wait_for_their_slot(card)
    assert len([e for e in card.log if e[0] == "pinned"]) == slots
    assert {k: device_bytes(t) for k, t in got.items()} == {k: v.tobytes() for k, v in tensors.items()}
    assert set(card.events) == card.waited and len(card.freed) == slots


def test_a_converted_chunk_waits_for_its_slot_too(tmp_path):
    """fp32 held as bf16 is converted on the host into the slot; the slot's event is waited before."""
    from nbxtensor.dtype.convert import f32_to_bf16_bits
    path, tensors = _file(tmp_path)
    got, card = _staged(path, 2, hold_as=lambda d: DType.bfloat16)
    _writes_wait_for_their_slot(card)
    assert {k: device_bytes(t) for k, t in got.items()} == {k: f32_to_bf16_bits(v).tobytes()
                                                            for k, v in tensors.items()}
    assert not any(e[0] == "read" and e[1] is not None for e in card.log)   # read into a host buffer, not a slot


def test_the_next_read_is_issued_before_the_previous_upload_is_waited(tmp_path):
    path, _ = _file(tmp_path)
    _, card = _staged(path, 2)
    reads = [i for i, e in enumerate(card.log) if e[0] == "read"]
    first_wait = next(i for i, e in enumerate(card.log) if e[0] == "wait")
    assert len(reads) > 2 and reads[1] < first_wait       # chunk 2 read while chunk 1's copies are in flight


def test_one_slot_serialises_the_ring(tmp_path):
    path, tensors = _file(tmp_path, n=3)
    got, card = _staged(path, 1)
    kinds = [e[0] for e in card.log if e[0] in ("read", "record", "wait")]
    # read, record; then every later read is preceded by the wait of the one slot's event
    for i, k in enumerate(kinds):
        if k == "read" and i > 1:
            assert kinds[i - 1] == "wait"
    assert {k: device_bytes(t) for k, t in got.items()} == {k: v.tobytes() for k, v in tensors.items()}


def test_a_failed_load_gives_its_slots_back(tmp_path):
    path, _ = _file(tmp_path, n=2)
    card = HostCard()

    class Failing(RecordingReader):
        def read_bytes(self, fd, offset, nbytes, out=None):
            if len(self.reads) == 2:
                raise OSError("the store went away")
            return super().read_bytes(fd, offset, nbytes, out)

    reader = Failing(card)
    with pytest.raises(OSError, match="the store went away"):
        read_safetensors(path, device="cuda:0", reader=reader, chunk_bytes=8192, slots=2, _card=card)
    reader.close()
    assert set(card.events) == card.waited and len(card.freed) == 2


@pytest.mark.parametrize("raising, code, held", [("half_in_place", "BF16", DType.float16),
                                                 ("upload", "BF16", DType.bfloat16),
                                                 ("upload", "F32", DType.bfloat16)],
                         ids=["narrowing", "upload-as-stored", "upload-converted-on-the-host"])
def test_a_raise_after_an_upload_still_records_the_slot_s_event(tmp_path, raising, code, held):
    """The narrowing (bfloat16 held as float16), or the second upload once queued, raises: the slot's event is still
    recorded, so the ring is freed only once that event was waited and every queued copy ran (a slot freed with a
    copy in flight would be read after it was given back). Both loops of the staged load: as stored, and converted on
    the host into the slot (float32 held as bfloat16)."""
    from nbxtensor.dtype.convert import f32_to_bf16_bits
    path = tmp_path / "w.safetensors"
    v = np.arange(64, dtype=np.float32)
    raw = f32_to_bf16_bits(v).tobytes() if code == "BF16" else v.tobytes()
    write_safetensors(path, {"a": (code, (64,), raw), "b": (code, (64,), raw)})

    class Raising(HostCard):
        def upload(self, dst, src, nbytes):
            super().upload(dst, src, nbytes)
            if raising == "upload" and sum(e[0] == "upload" for e in self.log) == 2:
                raise RuntimeError("the card refused")

        def half_in_place(self, ptr, count):
            if raising == "half_in_place":
                raise RuntimeError("the card refused")
            super().half_in_place(ptr, count)

    card = Raising()
    reader = RecordingReader(card)
    with pytest.raises(RuntimeError, match="the card refused"):
        read_safetensors(path, device="cuda:0", reader=reader, chunk_bytes=128, slots=2, _card=card,
                         hold_as=lambda d: held)
    reader.close()
    kinds = [e[0] for e in card.log]
    last_upload = len(kinds) - 1 - kinds[::-1].index("upload")
    assert "record" in kinds[last_upload:kinds.index("free")]
    assert set(card.events) == card.waited and card._done == len(card.queue) and len(card.freed) == 2


def test_a_view_past_a_slot_s_size_is_refused_by_name():
    from nbxtensor.errors import ReadRefused
    from nbxtensor.io.direct import _Ring
    card = HostCard()
    ring = _Ring(card, 1, 4096)
    try:
        assert ring.view(0, 4096).nbytes == 4096
        with pytest.raises(ReadRefused, match="4097 bytes into a 4096-byte staging slot"):
            ring.view(0, 4097)
    finally:
        ring.close()
