"""`read_pickled_tensors`: the tensors of a pickled tensor archive, read without executing the file. A file can
name any function of the machine and have it called when it is opened: here only a tensor's own names are known, so a file
that asks for another one is refused before that function is looked up."""
import io
import os
import pickle
import zipfile

import numpy as np
import pytest

from nbxtensor.dtype.convert import f32_to_bf16_bits
from nbxtensor.io import constant_array, read_pickled_tensors


class _Named:
    """What pickles as a call of `module.name(*args)`."""

    def __init__(self, module, name, *args):
        self.module, self.name, self.args = module, name, args


class _Class(_Named):
    """What pickles as the name alone."""


class _Kept:
    def __init__(self, *said):
        self.said = said


class _Ordered(dict):
    """What pickles as `collections.OrderedDict()` populated with its items."""


class _Writer(pickle._Pickler):
    """Pure-Python pickle writer emitting standard tensor archive records without any external ML framework."""

    def persistent_id(self, value):
        return value.said if isinstance(value, _Kept) else None

    def save(self, value, save_persistent_id=True):
        if isinstance(value, _Class):
            self.write(pickle.GLOBAL + f"{value.module}\n{value.name}\n".encode())
        elif isinstance(value, _Named):
            self.save(_Class(value.module, value.name))
            self.save(value.args)
            self.write(pickle.REDUCE)
        elif isinstance(value, _Ordered):
            self.save(_Named("collections", "OrderedDict"))
            self.write(pickle.MARK)
            for k, v in value.items():
                self.save(k)
                self.save(v)
            self.write(pickle.SETITEMS)
        else:
            super().save(value, save_persistent_id)


def _tensor(shape=(2, 3), strides=(3, 1), offset=0, elements=6, storage="FloatStorage", key="0", kind="storage", *more,
            view=()):
    return _Named("torch._utils", "_rebuild_tensor_v2", _Kept(kind, _Class("torch", storage), key, "cpu", elements, *view), offset,
                  shape, strides, False, _Named("collections", "OrderedDict"), *more)


def _typed_tensor(shape, strides, offset, nbytes, dtype_name, key="0", *more, view=()):
    return _Named("torch._utils", "_rebuild_tensor_v3",
                  _Kept("storage", _Class("torch.storage", "UntypedStorage"), key, "cpu", nbytes, *view),
                  offset, shape, strides, False, _Named("collections", "OrderedDict"),
                  _Class("torch", dtype_name), *more)


def _file(path, said, storages, order=b"little", compress=zipfile.ZIP_STORED, name="archive/data.pkl", protocol=2):
    out = io.BytesIO()
    _Writer(out, protocol).dump(said)
    with zipfile.ZipFile(path, "w", compress) as z:
        z.writestr(name, out.getvalue())
        z.writestr("archive/byteorder", order)
        for key, raw in storages.items():
            z.writestr(f"archive/data/{key}", raw)
    return path


SIX = np.arange(6, dtype=np.float32) / 7


def _array(c):
    return constant_array(c.raw, c.dtype, c.shape, c.dtype, True)[0]


def test_one_tensor_has_no_name_and_several_keep_theirs(tmp_path):
    alone = read_pickled_tensors(_file(tmp_path / "a.pt", _tensor(), {"0": SIX.tobytes()}))
    assert list(alone) == [""] and alone[""].dtype == "float32" and np.array_equal(_array(alone[""]), SIX.reshape(2, 3))
    whole = np.array([5, -1], dtype=np.int64)
    several = read_pickled_tensors(_file(tmp_path / "b.pt", {
        "w": _Named("torch._utils", "_rebuild_parameter", _tensor(), True, _Named("collections", "OrderedDict")),
        "n": _tensor((2,), (1,), 0, 2, "LongStorage", "1")}, {"0": SIX.tobytes(), "1": whole.tobytes()}))
    assert np.array_equal(_array(several["w"]), SIX.reshape(2, 3)) and np.array_equal(_array(several["n"]), whole)


def test_a_view_comes_back_as_its_own_elements_in_order(tmp_path):
    turned = read_pickled_tensors(_file(tmp_path / "t.pt", _tensor((3, 2), (1, 3)), {"0": SIX.tobytes()}))[""]
    assert np.array_equal(_array(turned), SIX.reshape(2, 3).T)
    second = read_pickled_tensors(_file(tmp_path / "s.pt", _tensor((3,), (1,), offset=3), {"0": SIX.tobytes()}))[""]
    assert np.array_equal(_array(second), SIX[3:])
    empty = read_pickled_tensors(_file(tmp_path / "e.pt", _tensor((0, 3), (3, 1)), {"0": SIX.tobytes()}))[""]
    assert (len(empty.raw), empty.shape) == (0, (0, 3))
    nothing = read_pickled_tensors(_file(tmp_path / "z.pt", _tensor((0, 3), (3, 1), elements=0), {"0": b""}))[""]
    assert (len(nothing.raw), nothing.shape, nothing.dtype) == (0, (0, 3), "float32")


@pytest.mark.parametrize("module, name", [("os", "system"), ("builtins", "eval"), ("torch.hub", "load"),
                                          ("torch", "load"), ("torch._utils", "_rebuild_tensor_v2.__globals__")])
def test_a_file_that_asks_for_anything_else_is_refused_and_nothing_is_run(tmp_path, monkeypatch, module, name):
    ran = []
    monkeypatch.setattr(os, "system", ran.append)
    path = _file(tmp_path / "bad.pt", {"w": _tensor(), "x": _Named(module, name, "true")}, {"0": SIX.tobytes()})
    with pytest.raises(ValueError, match=f"names {module}.{name}".replace(".", r"\.")):
        read_pickled_tensors(path)
    assert ran == []


@pytest.mark.parametrize("said, storages, why", [
    (_tensor((2, 4), (4, 1)), {"0": SIX.tobytes()}, "a tensor"),                      # past its storage
    (_tensor((2, 3), (3, 1), offset=1), {"0": SIX.tobytes()}, "a tensor"),
    (_tensor((2, 3), (3, 1), offset=-1), {"0": SIX.tobytes()}, "a tensor"),
    (_tensor((2, 3), (-3, 1), offset=3), {"0": SIX.tobytes()}, "a tensor"),
    (_tensor((2,), (3, 1)), {"0": SIX.tobytes()}, "a tensor"),
    (_tensor((1 << 40,), (0,)), {"0": SIX.tobytes()}, r"tensor\.clone"),                    # six numbers said to be a terabyte
    (_tensor(elements=7), {"0": SIX.tobytes()}, "24 bytes for a storage of 7 float32"),
    (_tensor(elements=6.0), {"0": SIX.tobytes()}, "a tensor's storage"),
    (_tensor(kind="module"), {"0": SIX.tobytes()}, "a tensor's storage"),
    (_tensor(storage="OtherStorage"), {"0": SIX.tobytes()}, r"torch\.OtherStorage"),
    (_tensor(), {}, "data/0"), ([1, 2], {}, "something else"), ({3: _tensor()}, {"0": SIX.tobytes()}, "something else")])
def test_a_description_that_does_not_fit_is_refused(tmp_path, said, storages, why):
    with pytest.raises(ValueError, match=f"x.pt is not a file of tensors.*{why}"):
        read_pickled_tensors(_file(tmp_path / "x.pt", said, storages))


def _described(path, description, raw=SIX.tobytes(), beside=()):
    with zipfile.ZipFile(path, "w") as z:
        for name in ("archive/data.pkl", *beside):
            z.writestr(name, description)
        z.writestr("archive/data/0", raw)
    return path


REBUILD = b"\x80\x02ctorch._utils\n_rebuild_tensor_v2\n"


@pytest.mark.parametrize("description, why", [
    (REBUILD + b"(N}X\x0c\x00\x00\x00__defaults__(K\x01K\x02tstb.", "changes what is no dictionary"),
    (b"(X\x04\x00\x00\x00trueios\nsystem\n.", "holds a INST"), (b"\x80\x02\x82\x01.", "holds a EXT1"),
    (b"\x80\x04\x8c\x08builtins\x8c\x04eval\x93\x8c\x031+1\x85R.", r"names builtins\.eval"),
    (b"\x80\x04\x8c\x02os\x8c\x12_rebuild_tensor_v2\x93.", r"names os\._rebuild_tensor_v2"),
    (b"\x80\x04N)\x93.", "by something else than its name"), (b"\x80\x02X\x01\x00\x00\x00a)R.", "calls what is no function"),
    (b"\x80\x02}))s.", "something else"), (REBUILD, "STOP"), (b"\x80\x02h\x07.", "7"), (b"\x80\x02t.", "empty")])
def test_an_instruction_no_tensor_needs_is_refused(tmp_path, description, why):
    with pytest.raises(ValueError, match=f"not a file of tensors.*{why}"):
        read_pickled_tensors(_described(tmp_path / "h.pt", description))


def test_a_few_bytes_never_ask_for_more_memory_than_the_file(tmp_path):
    """The place of a kept value is a number the file gives: Python's own reader makes a table as long as it says. A value
    kept twice inside itself thirty times over is never written out either."""
    import tracemalloc
    twice = b"\x80\x02)" + b"".join(b"q" + bytes([i]) + b"h" + bytes([i]) + b"\x86" for i in range(40))
    tracemalloc.start()
    for description in (b"\x80\x02Nr\xff\xff\xff\x7f.", twice + b".", twice + b"N\x93.", twice + b"R.", twice + b"Q."):
        with pytest.raises(ValueError, match="not a file of tensors"):
            read_pickled_tensors(_described(tmp_path / "h.pt", description))
    assert tracemalloc.get_traced_memory()[1] < 1 << 22
    tracemalloc.stop()


def test_what_a_file_repeats_is_counted_for_the_whole_file(tmp_path, monkeypatch):
    from nbxtensor.io import pickled
    raw = {"0": SIX.tobytes()}
    turned = _file(tmp_path / "x.pt", {str(i): _tensor((3, 2), (1, 3)) for i in range(50)}, raw)     # 24 bytes each
    monkeypatch.setattr(pickled, "_REPEATED", 50 * 24 - turned.stat().st_size)
    assert len(read_pickled_tensors(turned)) == 50
    monkeypatch.setattr(pickled, "_REPEATED", 50 * 24 - turned.stat().st_size - 1)
    with pytest.raises(ValueError, match=r"tensor\.clone\(\)"):
        read_pickled_tensors(turned)
    whole = _file(tmp_path / "w.pt", {**{str(i): _tensor() for i in range(200)}, "turned": _tensor((3, 2), (1, 3))}, raw)
    monkeypatch.setattr(pickled, "_REPEATED", 24 - whole.stat().st_size)          # those the storage holds in order take nothing
    assert len(read_pickled_tensors(whole)) == 201


def test_a_type_is_one_of_the_table_before_anything_reads_it(tmp_path):
    """A value kept inside itself thirty-six times over takes minutes to walk; a storage of bytes says no type."""
    twice = b"\x80\x02}q\x65)" + b"".join(b"q" + bytes([i]) + b"h" + bytes([i]) + b"\x86" for i in range(36)) + b"q\x64"
    storage = b"(X\x07\x00\x00\x00storagectorch\nByteStorage\nX\x01\x00\x00\x000X\x03\x00\x00\x00cpuK\x18tQ"
    kind = b"(X\x07\x00\x00\x00storageh\x64X\x01\x00\x00\x000X\x03\x00\x00\x00cpuK\x18tQ"
    for said in (b"ctorch._utils\n_rebuild_tensor_v3\n(" + storage + b"K\x00K\x01\x85K\x01\x85\x89Nh\x64tR.",
                 b"ctorch._utils\n_rebuild_tensor_v2\n(" + storage + b"K\x00K\x01\x85K\x01\x85\x89Nh\x64tR.",
                 b"ctorch._utils\n_rebuild_tensor_v2\n(" + storage + b"K\x00h\x64h\x64\x89NtR.",
                 b"ctorch._utils\n_rebuild_tensor_v2\n(" + kind + b"K\x00K\x01\x85K\x01\x85\x89NtR.", b"}h\x64Ns."):
        with pytest.raises(ValueError, match="not a file of tensors"):
            read_pickled_tensors(_described(tmp_path / "h.pt", twice + said))
    bare = _Kept("storage", _Class("torch.storage", "UntypedStorage"), "0", "cpu", 24)
    said = _Named("torch._utils", "_rebuild_tensor_v2", bare, 0, (24,), (1,), False, None)
    with pytest.raises(ValueError, match="something else than its type"):
        read_pickled_tensors(_file(tmp_path / "u.pt", said, {"0": SIX.tobytes()}))


def test_an_axis_of_one_has_no_step_and_an_empty_tensor_no_bytes(tmp_path):
    raw = {"0": SIX.tobytes()}
    one = read_pickled_tensors(_file(tmp_path / "a.pt", _tensor((1, 6), (1 << 62, 1)), raw))[""]
    assert np.array_equal(_array(one), SIX.reshape(1, 6))
    none = read_pickled_tensors(_file(tmp_path / "b.pt", _tensor((0, 1 << 62), (1, 1)), raw))[""]
    assert (len(none.raw), none.shape) == (0, (0, 1 << 62))


def test_elements_that_are_not_held_as_they_read_are_refused_with_the_remedy(tmp_path):
    raw = {"0": SIX.tobytes()}
    for said, why in ((_tensor((1 << 29, 1), (0, 1)), r"tensor\.clone\(\)"),
                      (_tensor((6,), (1,), 0, 6, "FloatStorage", "0", "storage", {"neg": True}), "neg view.*resolve_neg"),
                      (_tensor(view=(("0", 0, 3),)), "a tensor's storage")):
        with pytest.raises(ValueError, match=why):
            read_pickled_tensors(_file(tmp_path / "x.pt", said, raw))


def test_repeated_elements_are_written_out(tmp_path):
    read = read_pickled_tensors(_file(tmp_path / "x.pt", _tensor((3, 2, 2), (0, 2, 1), offset=1), {"0": SIX.tobytes()}))[""]
    assert np.array_equal(_array(read), np.broadcast_to(SIX[1:5].reshape(2, 2), (3, 2, 2)))


def test_every_type_a_storage_is_named_by(tmp_path):
    for storage, dtype, width in (
            ("FloatStorage", "float32", 4), ("DoubleStorage", "float64", 8), ("HalfStorage", "float16", 2),
            ("BFloat16Storage", "bfloat16", 2), ("LongStorage", "int64", 8), ("IntStorage", "int32", 4),
            ("ShortStorage", "int16", 2), ("CharStorage", "int8", 1), ("ByteStorage", "uint8", 1), ("BoolStorage", "bool", 1),
            ("ComplexFloatStorage", "complex64", 8), ("ComplexDoubleStorage", "complex128", 16)):
        raw = bytes(range(2 * width))
        read = read_pickled_tensors(_file(tmp_path / "s.pt", _tensor((2,), (1,), 0, 2, storage), {"0": raw}))[""]
        assert (bytes(read.raw), read.dtype) == (raw, dtype)
    old = _Named("torch._utils", "_rebuild_tensor", *_tensor().args[:4])
    assert np.array_equal(_array(read_pickled_tensors(_file(tmp_path / "o.pt", old, {"0": SIX.tobytes()}))[""]), SIX.reshape(2, 3))


def test_a_file_of_another_form_is_refused(tmp_path):
    raw = {"0": SIX.tobytes()}
    (tmp_path / "text.pt").write_bytes(b"not an archive")
    for path, why in ((tmp_path / "text.pt", "neither the zip archive nor the stream"),
                      (_described(tmp_path / "two.pt", b"\x80\x02N.", beside=("other/data.pkl",)), "2 data.pkl"), (_file(tmp_path / "o.pt", _tensor(), raw, order=b"big"), "byte order"),
                      (_file(tmp_path / "c.pt", _tensor(), raw, compress=zipfile.ZIP_DEFLATED), "compressed"),
                      (_file(tmp_path / "n.pt", _tensor(), raw, name="data.pkl"), "no data.pkl")):
        with pytest.raises(ValueError, match=why):
            read_pickled_tensors(path)


def test_torch_s_own_files_read_as_torch_reads_them(tmp_path):
    """Multi-tensor dict (views, half, bf16, bool, parameter, 0-d scalar), single tensor, and state_dict OrderedDict."""
    rng = np.random.default_rng(7)
    voice = rng.standard_normal((7, 1, 4)).astype(np.float32)
    half = voice.astype(np.float16)
    bf_bits = f32_to_bf16_bits(np.ascontiguousarray(voice))
    flag = (voice > 0).astype(np.bool_)
    one = np.array(3, dtype=np.int64)
    kept_desc = {
        "voice": _tensor((7, 1, 4), (4, 4, 1), 0, 28, "FloatStorage", "0"),
        "turned": _tensor((4, 1, 7), (1, 4, 4), 0, 28, "FloatStorage", "0"),
        "half": _tensor((7, 1, 4), (4, 4, 1), 0, 28, "HalfStorage", "1"),
        "bf": _tensor((7, 1, 4), (4, 4, 1), 0, 28, "BFloat16Storage", "2"),
        "flag": _tensor((7, 1, 4), (4, 4, 1), 0, 28, "BoolStorage", "3"),
        "parameter": _Named("torch._utils", "_rebuild_parameter",
                            _tensor((3, 1, 4), (4, 4, 1), 8, 28, "FloatStorage", "0"), True,
                            _Named("collections", "OrderedDict")),
        "one": _tensor((), (), 0, 1, "LongStorage", "4"),
    }
    storages = {"0": voice.tobytes(), "1": half.tobytes(), "2": bf_bits.tobytes(), "3": flag.tobytes(), "4": one.tobytes()}
    expected = {
        "voice": ((7, 1, 4), "float32", voice.tobytes()),
        "turned": ((4, 1, 7), "float32", np.ascontiguousarray(voice.transpose(2, 1, 0)).tobytes()),
        "half": ((7, 1, 4), "float16", half.tobytes()),
        "bf": ((7, 1, 4), "bfloat16", bf_bits.tobytes()),
        "flag": ((7, 1, 4), "bool", flag.tobytes()),
        "parameter": ((3, 1, 4), "float32", np.ascontiguousarray(voice[2:5]).tobytes()),
        "one": ((), "int64", one.tobytes()),
    }
    _file(tmp_path / "many.pt", kept_desc, storages)
    _file(tmp_path / "one.pt", _tensor((7, 1, 4), (4, 4, 1), 0, 28, "FloatStorage", "0"), {"0": voice.tobytes()})
    state = _Ordered([
        ("weight", _tensor((2, 3), (3, 1), 0, 6, "FloatStorage", "0")),
        ("bias", _tensor((2,), (1,), 0, 2, "FloatStorage", "1")),
    ])
    _file(tmp_path / "state.pt", state, {"0": np.zeros((2, 3), np.float32).tobytes(), "1": np.zeros(2, np.float32).tobytes()})
    read = read_pickled_tensors(tmp_path / "many.pt")
    assert list(read) == list(expected)
    for name, (shape, dtype, raw) in expected.items():
        assert (read[name].shape, read[name].dtype) == (shape, dtype), name
        assert bytes(read[name].raw) == raw, name
    assert np.array_equal(_array(read_pickled_tensors(tmp_path / "one.pt")[""]), voice)
    assert list(read_pickled_tensors(tmp_path / "state.pt")) == ["weight", "bias"]


def _older(path, machine={"little_endian": True}, version=1001, keys=("0",), count=6, magic=0x1950a86a20f9469cfc6c):
    with open(path, "wb") as f:
        for said in (magic, version, machine, _tensor(view=(None,)), list(keys)):
            _Writer(f, 2).dump(said)
        f.write(count.to_bytes(8, "little") + SIX.tobytes())
    return path


def _older_many(path, said, storages, counts):
    with open(path, "wb") as f:
        for item in (0x1950a86a20f9469cfc6c, 1001, {"little_endian": True}, said, list(storages)):
            _Writer(f, 2).dump(item)
        for key, raw in storages.items():
            f.write(counts[key].to_bytes(8, "little") + raw)
    return path


def test_the_older_stream_is_read_and_refused_by_the_same_rules(tmp_path):
    assert np.array_equal(_array(read_pickled_tensors(_older(tmp_path / "a.pt"))[""]), SIX.reshape(2, 3))
    for said, why in (({"machine": {"little_endian": False}}, "other byte order"), ({"version": 1000}, "another version"),
                      ({"keys": ("1",)}, "no tensor names"), ({"count": 5}, "20 bytes"), ({"count": 1 << 63}, "not a file of tensors"), ({"count": 1 << 60}, ""),
                      ({"keys": ()}, "'0'"), ({"magic": 7}, "neither"), ({"keys": (3,)}, "something else than its storages")):
        path = _older(tmp_path / "x.pt", **said)
        if said == {"count": 1 << 60}:                      # the file ends where it ends, whatever it says it holds
            assert len(read_pickled_tensors(path)[""].raw) == 24
            continue
        with pytest.raises(ValueError, match=why):
            read_pickled_tensors(path)


def test_torch_s_other_forms_read_as_torch_reads_them(tmp_path):
    """Protocols 2..5 ZIP archives, legacy stream format, uint16/uint64/complex/broadcast views, OrderedDict, and neg/conj refusal."""
    x = np.arange(24, dtype=np.float32).reshape(6, 4)
    u16 = np.array([1, 65535], dtype=np.uint16)
    u64 = np.array([[1, 2 ** 63 + 1]], dtype=np.uint64)
    cx = (x + 1j * (-x)).astype(np.complex64)
    same_base = np.arange(3.0, dtype=np.float32)

    def _desc(legacy=False):
        v = (None,) if legacy else ()
        return {
            "x": _tensor((6, 4), (4, 1), 0, 24, "FloatStorage", "0", view=v),
            "steps": _tensor((3, 2), (8, 1), 1, 24, "FloatStorage", "0", view=v),
            "u16": _typed_tensor((2,), (1,), 0, u16.nbytes, "uint16", "1", view=v),
            "u64": _typed_tensor((1, 2), (2, 1), 0, u64.nbytes, "uint64", "2", view=v),
            "c": _tensor((6, 4), (4, 1), 0, 24, "ComplexFloatStorage", "3", view=v),
            "same": _tensor((4, 3), (0, 1), 0, 3, "FloatStorage", "4", view=v),
        }

    storages = {"0": x.tobytes(), "1": u16.tobytes(), "2": u64.tobytes(), "3": cx.tobytes(), "4": same_base.tobytes()}
    counts = {"0": 24, "1": u16.nbytes, "2": u64.nbytes, "3": 24, "4": 3}
    expected = {
        "x": ((6, 4), "float32", x.tobytes()),
        "steps": ((3, 2), "float32", np.ascontiguousarray(x[::2, 1:3]).tobytes()),
        "u16": ((2,), "uint16", u16.tobytes()),
        "u64": ((1, 2), "uint64", u64.tobytes()),
        "c": ((6, 4), "complex64", cx.tobytes()),
        "same": ((4, 3), "float32", np.ascontiguousarray(np.broadcast_to(same_base, (4, 3))).tobytes()),
    }
    for proto in (2, 3, 4, 5):
        _file(tmp_path / "k.pt", _desc(False), storages, protocol=proto)
        read = read_pickled_tensors(tmp_path / "k.pt")
        for name, (shape, dtype, raw) in expected.items():
            assert (read[name].shape, read[name].dtype) == (shape, dtype), (proto, name)
            assert bytes(read[name].raw) == raw, (proto, name)
    _older_many(tmp_path / "k.pt", _desc(True), storages, counts)
    read = read_pickled_tensors(tmp_path / "k.pt")
    for name, (shape, dtype, raw) in expected.items():
        assert (read[name].shape, read[name].dtype) == (shape, dtype), ("legacy", name)
        assert bytes(read[name].raw) == raw, ("legacy", name)

    layer_keys = ["0.weight", "0.bias", "1.weight", "1.bias", "1.running_mean", "1.running_var", "1.num_batches_tracked"]
    layers = _Ordered([(k, _tensor((2,), (1,), 0, 2, "FloatStorage", "0")) for k in layer_keys])
    _file(tmp_path / "l.pt", layers, {"0": np.zeros(2, np.float32).tobytes()})
    assert list(read_pickled_tensors(tmp_path / "l.pt")) == layer_keys

    for marks in ({"neg": True}, {"conj": True}):
        view = _tensor((6,), (1,), 0, 6, "FloatStorage", "0", "storage", marks)
        _file(tmp_path / "v.pt", view, {"0": SIX.tobytes()})
        with pytest.raises(ValueError, match="view: save"):
            read_pickled_tensors(tmp_path / "v.pt")
