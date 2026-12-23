"""The tensors of a file `torch.save` wrote, read without running anything the file says.

Such a file describes its tensors in the pickle language, which can name any function of the machine and call it, and holds
each storage raw beside: a ZIP archive (`<folder>/data.pkl`, `<folder>/data/<key>`), or, before PyTorch 1.6 or on demand,
one stream. `read_pickled_tensors` does not open that language with Python's reader: it follows, one instruction after the
other, the few that write a tensor, a dictionary and a storage, and refuses any other instruction or name. The bytes come
back as `read_stored_constants` hands them, ready for `constant_array`.

    c = nbxtensor.io.read_pickled_tensors("voice.pt")[""]        # the file holds one tensor, which has no name
    array, held = nbxtensor.io.constant_array(c.raw, c.dtype, c.shape, "float32", False)
"""
from __future__ import annotations

import io
import math
import pickletools
import zipfile
from pathlib import Path
from typing import Any, BinaryIO, Callable, Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from nbxtensor.dtype import itemsize as _isz
from nbxtensor.io.constants import StoredConstant

__all__ = ["read_pickled_tensors"]

#: the class a file names a storage's elements by -> the dtype table's name; a storage of bytes says no type
_STORAGES = {"FloatStorage": "float32", "DoubleStorage": "float64", "HalfStorage": "float16", "BFloat16Storage": "bfloat16",
             "LongStorage": "int64", "IntStorage": "int32", "ShortStorage": "int16", "CharStorage": "int8",
             "ByteStorage": "uint8", "BoolStorage": "bool", "ComplexFloatStorage": "complex64",
             "ComplexDoubleStorage": "complex128"}
#: the types PyTorch has no storage class for, which a tensor names itself
_TYPES = ("uint16", "uint32", "uint64")
_KNOWN_TYPES = frozenset((*_STORAGES.values(), *_TYPES))
#: what a file's tensors may take past its own size when they repeat what it holds once (`tensor.expand`, several views of
#: one storage): a few bytes may say a terabyte
_REPEATED = 1 << 30
#: what the stream of the older form begins with, and the version it then states
_OLDER, _OLDER_VERSION = 0x1950a86a20f9469cfc6c, 1001


class _Kind(NamedTuple):
    """A class of storages, by the type of its elements."""
    dtype: Optional[str]


class _Storage(NamedTuple):
    dtype: Optional[str]                                    # None: bytes, typed by the tensor
    key: str
    elements: int

    @property
    def width(self) -> int:
        return 1 if self.dtype is None else _isz.itemsize(self.dtype)


class _Tensor(NamedTuple):
    storage: _Storage
    dtype: str
    offset: int
    shape: Tuple[int, ...]
    strides: Tuple[int, ...]


class _Name(NamedTuple):
    module: str
    name: str


def _tensor(storage, offset, shape, strides, _grad=False, _hooks=None, marks=None, dtype=None) -> _Tensor:
    dtype = storage.dtype if dtype is None else dtype
    if type(dtype) is not str or dtype not in _KNOWN_TYPES or not all(type(axes) is tuple and all(type(n) is int and n >= 0 for n in axes)
                                for axes in ((offset,), shape, strides)) or len(shape) != len(strides):
        raise ValueError("it describes a tensor by something else than its type, offset, shape and steps")
    if marks:
        raise ValueError(f"it holds a tensor to be read as its {' and '.join(marks)} view: save `tensor.resolve_neg()."
                         f"resolve_conj()`")
    return _Tensor(storage, dtype, offset, shape, strides)


def _typed_tensor(storage, offset, shape, strides, grad, hooks, dtype, marks=None) -> _Tensor:
    return _tensor(storage, offset, shape, strides, grad, hooks, marks, dtype)


#: the names a file may say -> what a call of each gives
_CALLED: Dict[_Name, Callable[..., Any]] = {
    _Name("torch._utils", "_rebuild_tensor"): _tensor, _Name("torch._utils", "_rebuild_tensor_v2"): _tensor,
    _Name("torch._utils", "_rebuild_tensor_v3"): _typed_tensor,
    _Name("torch._utils", "_rebuild_parameter"): lambda data, _grad, _hooks: data,
    _Name("collections", "OrderedDict"): lambda: {}}
#: and what each of the others stands for
_NAMED: Dict[_Name, Any] = {**{_Name("torch", name): _Kind(dtype) for name, dtype in _STORAGES.items()},
                            _Name("torch.storage", "UntypedStorage"): _Kind(None),
                            **{_Name("torch", name): name for name in _TYPES}}


def _named(module: Any, name: Any) -> Any:
    if type(module) is not str or type(name) is not str:
        raise ValueError("it names a function by something else than its name: nothing of the file is run")
    said = _Name(module, name)
    if not (said in _CALLED or said in _NAMED):
        raise ValueError(f"it names {module}.{name}, which is no part of a tensor: nothing of the file is run")
    return _NAMED.get(said, said)


def _storage(said: Any) -> _Storage:
    kind, dtype, key, _place, elements, *view = said
    if kind != "storage" or type(dtype) is not _Kind or type(key) is not str or type(elements) is not int or any(
            v is not None for v in view):
        raise ValueError("it holds something else than a tensor's storage beside its description")
    return _Storage(dtype.dtype, key, elements)


def _set_items(held: Any, said: List[Any]) -> None:
    if type(held) is not dict or not all(type(key) is str for key in said[::2]):
        raise ValueError("it holds something else than one tensor or a dictionary of tensors by their names")
    held.update(zip(said[::2], said[1::2], strict=True))


def _described(stream: BinaryIO) -> Any:
    """What the next description of `stream` says, by the instructions `torch.save` writes and no other."""
    stack: List[Any] = []
    marks: List[int] = []
    memo: Dict[int, Any] = {}

    def since_mark() -> List[Any]:
        at = marks.pop()
        found = stack[at:]
        del stack[at:]
        return found

    for op, arg, _at in pickletools.genops(stream):
        name = op.name
        if name in ("PROTO", "FRAME"):
            pass
        elif name in ("BININT", "BININT1", "BININT2", "LONG1", "BINFLOAT", "BINUNICODE", "SHORT_BINUNICODE"):
            stack.append(arg)
        elif name in _CONSTANTS:
            stack.append(_CONSTANTS[name]())
        elif name == "GLOBAL":
            stack.append(_named(*arg.split(" ", 1)))
        elif name == "STACK_GLOBAL":
            said, module = stack.pop(), stack.pop()
            stack.append(_named(module, said))
        elif name in ("BINPUT", "LONG_BINPUT", "MEMOIZE"):
            memo[len(memo) if arg is None else arg] = stack[-1]
        elif name in ("BINGET", "LONG_BINGET"):
            stack.append(memo[arg])
        elif name == "MARK":
            marks.append(len(stack))
        elif name == "TUPLE":
            stack.append(tuple(since_mark()))
        elif name in _TUPLES:
            stack[-_TUPLES[name]:] = [tuple(stack[-_TUPLES[name]:])]
        elif name == "SETITEM":
            value, key = stack.pop(), stack.pop()
            _set_items(stack[-1], [key, value])
        elif name == "SETITEMS":
            said = since_mark()
            _set_items(stack[-1], said)
        elif name in ("APPEND", "APPENDS"):
            said = [stack.pop()] if name == "APPEND" else since_mark()
            list.extend(stack[-1], said)
        elif name == "BINPERSID":
            stack.append(_storage(stack.pop()))
        elif name == "REDUCE":
            given, called = stack.pop(), stack.pop()
            if type(called) is not _Name:
                raise ValueError("it calls what is no function of a tensor: nothing of the file is run")
            stack.append(_CALLED[called](*given))
        elif name == "BUILD":                               # what a module notes beside its tensors, its versions: not read
            stack.pop()
            if type(stack[-1]) is not dict:
                raise ValueError("it changes what is no dictionary: nothing of the file is run")
        elif name == "STOP":
            return stack.pop()
        else:
            raise ValueError(f"its description holds a {name}, which torch.save writes for no tensor")
    raise ValueError("its description has no end")


_CONSTANTS: Dict[str, Callable[[], Any]] = {"NONE": lambda: None, "NEWTRUE": lambda: True, "NEWFALSE": lambda: False,
                                            "EMPTY_DICT": dict, "EMPTY_TUPLE": tuple, "EMPTY_LIST": list}
_TUPLES = {"TUPLE1": 1, "TUPLE2": 2, "TUPLE3": 3}


def _elements_of(t: _Tensor, raw: memoryview, room: int) -> StoredConstant:
    """The tensor's own elements, row-major, out of the bytes of a storage it may share or read by steps, `room` bytes at
    most where they are not already in that order there."""
    width, count = _isz.itemsize(t.dtype), math.prod(t.shape)
    held = len(raw) // width
    if len(raw) != t.storage.elements * t.storage.width:
        raise ValueError(f"it holds {len(raw)} bytes for a storage of {t.storage.elements} {t.storage.dtype or 'bytes'}")
    if not count:
        return StoredConstant(memoryview(b""), t.dtype, t.shape)
    steps = [0 if d == 1 else s for d, s in zip(t.shape, t.strides)]                    # an axis of one is never stepped
    if t.offset + sum((d - 1) * s for d, s in zip(t.shape, steps)) >= held:
        raise ValueError(f"it describes a tensor {list(t.shape)} by steps {list(t.strides)} from {t.offset} in a storage "
                         f"of {held} {t.dtype}")
    if steps == [0 if d == 1 else math.prod(t.shape[i + 1:]) for i, d in enumerate(t.shape)]:
        return StoredConstant(raw[t.offset * width:(t.offset + count) * width], t.dtype, t.shape)
    if count * width > room:
        raise ValueError(f"its tensors repeat what it holds past {_REPEATED} bytes more than its size: save `tensor.clone()`")
    elements = np.frombuffer(raw, dtype=np.dtype(f"V{width}"), count=held)[t.offset:]
    view = np.lib.stride_tricks.as_strided(elements, t.shape, [s * width for s in steps], writeable=False)
    return StoredConstant(memoryview(view.tobytes()), t.dtype, t.shape)


def _stored(archive: zipfile.ZipFile, name: str) -> bytes:
    info = archive.getinfo(name)
    if info.compress_type != zipfile.ZIP_STORED:       # what torch.save writes: a member is never larger than the file
        raise ValueError(f"its member {name!r} is compressed, which torch.save never does")
    return archive.read(info)


def _archived(archive: zipfile.ZipFile) -> Tuple[Any, Callable[[_Storage], bytes]]:
    names = archive.namelist()
    described = [n for n in names if n.endswith("/data.pkl") and n.count("/") == 1]
    if len(described) != 1:
        raise ValueError(f"it holds {len(described) or 'no'} data.pkl")
    folder = described[0][:-len("data.pkl")]
    if f"{folder}byteorder" in names and _stored(archive, f"{folder}byteorder") != b"little":
        raise ValueError("it was written on a machine of the other byte order")
    return _described(io.BytesIO(_stored(archive, described[0]))), lambda s: _stored(archive, f"{folder}data/{s.key}")


def _streamed(stream: io.BytesIO) -> Tuple[Any, Callable[[_Storage], bytes]]:
    """The older form: its mark, its version, the machine that wrote it, the description, the keys, then each storage
    behind its number of elements."""
    if stream.getbuffer()[:1] != b"\x80" or _described(stream) != _OLDER:
        raise ValueError("it is neither the zip archive nor the stream torch.save writes")
    version, machine, found, keys = (_described(stream) for _ in range(4))
    if version != _OLDER_VERSION or type(machine) is not dict or machine.get("little_endian") is not True:
        raise ValueError("it was written in another version of the stream, or on a machine of the other byte order")
    if type(keys) is not list or not all(type(key) is str for key in keys):
        raise ValueError("it lists something else than its storages")
    widths = {t.storage.key: t.storage.width for t in _tensors(found).values()}
    raw = {}
    for key in keys:
        if key not in widths:
            raise ValueError("it holds a storage no tensor names")
        elements = int.from_bytes(stream.read(8), "little")
        raw[key] = stream.read(elements * widths[key])       # what the memory holds already: never past the file's end
    return found, lambda s: raw[s.key]


def _tensors(found: Any) -> Dict[str, _Tensor]:
    tensors = {"": found} if type(found) is _Tensor else found
    if type(tensors) is not dict or not all(type(t) is _Tensor for t in tensors.values()):
        raise ValueError("it holds something else than one tensor or a dictionary of tensors by their names")
    return tensors


def read_pickled_tensors(path) -> Dict[str, StoredConstant]:
    """{name: StoredConstant} of the file `torch.save` wrote at `path`, in its archive or its older stream: a dictionary of
    tensors by their names, one tensor alone under the name "". A file of another form, one that names anything but a
    tensor, whose description does not fit its bytes, that negates its elements rather than hold them, or written
    on a machine of the other byte order, is refused by name; nothing it says is ever run."""
    room = Path(path).stat().st_size + _REPEATED
    try:
        if not zipfile.is_zipfile(path):
            return _read(*_streamed(io.BytesIO(Path(path).read_bytes())), room)
        with zipfile.ZipFile(path) as archive:
            return _read(*_archived(archive), room)
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError, EOFError, zipfile.BadZipFile) as said:
        raise ValueError(f"read_pickled_tensors: {path} is not a file of tensors this reader opens: {said}") from None


def _read(found: Any, stored: Callable[[_Storage], bytes], room: int) -> Dict[str, StoredConstant]:
    raw: Dict[str, memoryview] = {}
    out = {}
    for name, t in _tensors(found).items():
        if t.storage.key not in raw:
            raw[t.storage.key] = memoryview(stored(t.storage))
        out[name] = _elements_of(t, raw[t.storage.key], room)
        if out[name].raw.obj is not raw[t.storage.key].obj:
            room -= len(out[name].raw)
    return out
