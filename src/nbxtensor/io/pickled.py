"""The tensors of a file `torch.save` wrote, read without running anything the file says.

Such a file is a ZIP: `<folder>/data.pkl` describes the tensors in the pickle language, which can name any function of
the machine and call it, and `<folder>/data/<key>` holds each storage raw. `read_pickled_tensors` reads the description
with a reader that knows a tensor, a parameter, a dictionary and the storage types, and refuses every other name before
it is looked up. The bytes come back as `read_stored_constants` hands them, ready for `constant_array`.

    c = nbxtensor.io.read_pickled_tensors("voice.pt")[""]        # the file holds one tensor, which has no name
    array, held = nbxtensor.io.constant_array(c.raw, c.dtype, c.shape, "float32", False)
"""
from __future__ import annotations

import io
import math
import pickle
import zipfile
from collections import OrderedDict
from typing import Any, Dict, NamedTuple, Tuple

import numpy as np

from nbxtensor.dtype import itemsize as _isz
from nbxtensor.io.constants import StoredConstant

__all__ = ["read_pickled_tensors"]

#: the class a file names a storage's elements by -> the dtype table's name
_STORAGES = {"FloatStorage": "float32", "DoubleStorage": "float64", "HalfStorage": "float16", "BFloat16Storage": "bfloat16",
             "LongStorage": "int64", "IntStorage": "int32", "ShortStorage": "int16", "CharStorage": "int8",
             "ByteStorage": "uint8", "BoolStorage": "bool"}


class _Storage(NamedTuple):
    dtype: str
    key: str
    elements: int


class _Tensor(NamedTuple):
    storage: _Storage
    offset: int
    shape: Tuple[int, ...]
    strides: Tuple[int, ...]


def _tensor(storage, offset, shape, strides, *_) -> _Tensor:
    return _Tensor(storage, offset, tuple(shape), tuple(strides))


_KNOWN = {("torch._utils", "_rebuild_tensor"): _tensor, ("torch._utils", "_rebuild_tensor_v2"): _tensor,
          ("torch._utils", "_rebuild_parameter"): lambda data, *_: data, ("collections", "OrderedDict"): OrderedDict,
          **{("torch", name): dtype for name, dtype in _STORAGES.items()}}


class _Description(pickle.Unpickler):
    """The pickle language with the names above and no other."""

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in _KNOWN:
            raise ValueError(f"it names {module}.{name}, which is no part of a tensor: nothing of the file is run")
        return _KNOWN[(module, name)]

    def persistent_load(self, said: Any) -> _Storage:
        kind, dtype, key, _, elements = said
        if kind != "storage" or dtype not in _STORAGES.values():
            raise ValueError(f"it holds a {kind!r} of {dtype!r}, not a storage of a known type")
        return _Storage(dtype, str(key), int(elements))


def _bytes_of(t: _Tensor, archive: zipfile.ZipFile, folder: str) -> StoredConstant:
    """The tensor's own elements, row-major, out of a storage it may share or read by steps."""
    raw, width, count = _stored(archive, f"{folder}data/{t.storage.key}"), _isz.itemsize(t.storage.dtype), math.prod(t.shape)
    sizes = (t.offset, *t.shape, *t.strides)
    last = t.offset + sum((d - 1) * s for d, s in zip(t.shape, t.strides))
    if (len(t.shape) != len(t.strides) or not all(type(n) is int and n >= 0 for n in sizes)
            or len(raw) != t.storage.elements * width or count > t.storage.elements
            or (count and last >= t.storage.elements)):
        raise ValueError(f"it describes a tensor {list(t.shape)} by steps {list(t.strides)} from {t.offset} in a storage "
                         f"of {t.storage.elements} {t.storage.dtype} that takes {len(raw)} bytes")
    if not count:
        return StoredConstant(memoryview(b""), t.storage.dtype, t.shape)
    elements = np.frombuffer(raw, dtype=np.dtype(f"V{width}"), offset=t.offset * width)
    view = np.lib.stride_tricks.as_strided(elements, t.shape, [s * width for s in t.strides], writeable=False)
    return StoredConstant(memoryview(view.tobytes()), t.storage.dtype, t.shape)


def _stored(archive: zipfile.ZipFile, name: str) -> bytes:
    info = archive.getinfo(name)
    if info.compress_type != zipfile.ZIP_STORED:       # what torch.save writes: a member is never larger than the file
        raise ValueError(f"its member {name!r} is compressed, which torch.save never does")
    return archive.read(info)


def read_pickled_tensors(path) -> Dict[str, StoredConstant]:
    """{name: StoredConstant} of the file `torch.save` wrote at `path`: a dictionary of tensors by their names, one tensor
    alone under the name "". A file of another form, one that names anything but a tensor, whose description does not fit
    its bytes, or written on a machine of the other byte order, is refused by name; nothing it says is ever run."""
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            described = [n for n in names if n.endswith("/data.pkl") and n.count("/") == 1]
            if len(described) != 1:
                raise ValueError("it holds no data.pkl")
            folder = described[0][:-len("data.pkl")]
            if f"{folder}byteorder" in names and _stored(archive, f"{folder}byteorder") != b"little":
                raise ValueError("it was written on a machine of the other byte order")
            found = _Description(io.BytesIO(_stored(archive, described[0]))).load()
            tensors = {"": found} if isinstance(found, _Tensor) else found
            if not isinstance(tensors, dict) or not all(isinstance(k, str) and isinstance(t, _Tensor)
                                                        for k, t in tensors.items()):
                raise ValueError("it holds something else than one tensor or a dictionary of tensors by their names")
            return {k: _bytes_of(t, archive, folder) for k, t in tensors.items()}
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, EOFError, pickle.UnpicklingError,
            zipfile.BadZipFile) as said:
        raise ValueError(f"read_pickled_tensors: {path} is not a file of tensors this reader opens: {said}") from None
