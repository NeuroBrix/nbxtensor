"""`read_pickled_tensors`: the tensors of a `torch.save` file, read without PyTorch and without running the file. A file can
name any function of the machine and have it called when it is opened: here only a tensor's own names are known, so a file
that asks for another one is refused before that function is looked up."""
import io
import os
import pickle
import zipfile

import numpy as np
import pytest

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


class _Writer(pickle._Pickler):
    """The description `torch.save` writes, without torch."""

    def persistent_id(self, value):
        return value.said if isinstance(value, _Kept) else None

    def save(self, value, save_persistent_id=True):
        if isinstance(value, _Class):
            self.write(pickle.GLOBAL + f"{value.module}\n{value.name}\n".encode())
        elif isinstance(value, _Named):
            self.save(_Class(value.module, value.name))
            self.save(value.args)
            self.write(pickle.REDUCE)
        else:
            super().save(value, save_persistent_id)


def _tensor(shape=(2, 3), strides=(3, 1), offset=0, elements=6, storage="FloatStorage", key="0", kind="storage"):
    return _Named("torch._utils", "_rebuild_tensor_v2", _Kept(kind, _Class("torch", storage), key, "cpu", elements), offset,
                  shape, strides, False, _Named("collections", "OrderedDict"))


def _file(path, said, storages, order=b"little", compress=zipfile.ZIP_STORED, name="archive/data.pkl"):
    out = io.BytesIO()
    _Writer(out, 2).dump(said)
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
    (_tensor((1 << 40,), (0,)), {"0": SIX.tobytes()}, "a tensor"),                    # six numbers said to be a terabyte
    (_tensor(elements=7), {"0": SIX.tobytes()}, "a tensor"),
    (_tensor(kind="module"), {"0": SIX.tobytes()}, "'module'"),
    (_tensor(storage="OtherStorage"), {"0": SIX.tobytes()}, r"torch\.OtherStorage"),
    (_tensor(), {}, "data/0"), ([1, 2], {}, "something else"), ({3: _tensor()}, {"0": SIX.tobytes()}, "something else")])
def test_a_description_that_does_not_fit_is_refused(tmp_path, said, storages, why):
    with pytest.raises(ValueError, match=f"x.pt is not a file of tensors.*{why}"):
        read_pickled_tensors(_file(tmp_path / "x.pt", said, storages))


def test_a_file_of_another_form_is_refused(tmp_path):
    raw = {"0": SIX.tobytes()}
    (tmp_path / "text.pt").write_bytes(b"not an archive")
    for path, why in ((tmp_path / "text.pt", "zip"), (_file(tmp_path / "o.pt", _tensor(), raw, order=b"big"), "byte order"),
                      (_file(tmp_path / "c.pt", _tensor(), raw, compress=zipfile.ZIP_DEFLATED), "compressed"),
                      (_file(tmp_path / "n.pt", _tensor(), raw, name="data.pkl"), "no data.pkl")):
        with pytest.raises(ValueError, match=why):
            read_pickled_tensors(path)


def test_torch_s_own_files_read_as_torch_reads_them(tmp_path):
    torch = pytest.importorskip("torch")
    voice = torch.randn(7, 1, 4)
    kept = {"voice": voice, "turned": voice.transpose(0, 2), "half": voice.half(), "bf": voice.bfloat16(),
            "flag": voice > 0, "parameter": torch.nn.Parameter(voice[2:5]), "one": torch.tensor(3)}
    torch.save(kept, tmp_path / "many.pt")
    torch.save(voice, tmp_path / "one.pt")
    torch.save(torch.nn.Linear(3, 2).state_dict(), tmp_path / "state.pt")
    read = read_pickled_tensors(tmp_path / "many.pt")
    assert list(read) == list(kept)
    for name, want in kept.items():
        want = want.detach().contiguous()
        raw = want.view(torch.uint8) if want.ndim else want[None].view(torch.uint8)
        assert (read[name].shape, "torch." + read[name].dtype) == (tuple(want.shape), str(want.dtype))
        assert bytes(read[name].raw) == raw.numpy().tobytes(), name
    assert np.array_equal(_array(read_pickled_tensors(tmp_path / "one.pt")[""]), voice.numpy())
    assert list(read_pickled_tensors(tmp_path / "state.pt")) == ["weight", "bias"]
