"""DType and its tables: the dtype enum Tensor carries (its values frozen: new members are appended, never
renumbered), and the tables derived from the ONE dtype table (`dtypes.yml`): byte sizes, the spellings it parses (a
table name, a launch-key spelling, an alias such as torch's `half`, a safetensors header code such as `BF16`; a
`torch.` prefix read as text), the numpy names and the array-interface type strings, the floating and complex
kinds."""
from __future__ import annotations


from enum import IntEnum

__all__ = ["DType", "dtype_size", "parse_dtype"]

# ============================================================================
# DTYPE SYSTEM
# ============================================================================

class DType(IntEnum):
    """The element types a tensor can hold, as the library names them."""
    float16 = 0
    bfloat16 = 1
    float32 = 2
    float64 = 3
    int8 = 4
    int16 = 5
    int32 = 6
    int64 = 7
    uint8 = 8
    bool_ = 9
    complex64 = 10
    complex128 = 11


def _table_name(m: "DType") -> str:
    """A member's name in the dtype table (`bool_` is Python's keyword escape of `bool`)."""
    return "bool" if m is DType.bool_ else m.name


def _derive():
    """Every table of the enum, read from the one dtype table (`dtypes.yml`): widths, the spellings a caller may name
    a dtype by, the numpy names, the array-interface type strings, the floating and complex kinds."""
    from nbxtensor.dtype.itemsize import dtype_table
    entries = dtype_table()["dtypes"]
    sizes, names, numpy_names, typestr, floating, complex_ = {}, {}, {}, {}, set(), set()
    for m in DType:
        e = entries[_table_name(m)]
        sizes[m] = int(e["bits"]) // 8
        safetensors = [e["safetensors"]] if "safetensors" in e else []
        # the member's own name too (`DType.bool_.name`, the table's `bool`): a name the library writes parses back
        for spelling in [_table_name(m), m.name, *(e.get("autotune_keys") or ()), *(e.get("aliases") or ()),
                         *safetensors]:
            if names.setdefault(spelling, m) is not m:
                raise ValueError(f"dtypes.yml: the spelling {spelling!r} names both {names[spelling].name} "
                                 f"and {m.name}")
        if "numpy" in e:
            numpy_names[e["numpy"]] = m
        typestr[m] = e["typestr"]
        if e["kind"] == "float":
            floating.add(m)
        elif e["kind"] == "complex":
            complex_.add(m)
    return sizes, names, numpy_names, typestr, frozenset(floating), frozenset(complex_)


# Read once from the table: no width, spelling or type string is written here (R-NBXT 2, one fact once).
_DTYPE_SIZES, _DTYPE_FROM_STR, _NUMPY_DTYPE_MAP, _DTYPE_TYPESTR, _FLOATING_DTYPES, _COMPLEX_DTYPES = _derive()


def dtype_size(dtype: DType) -> int:
    """The bytes one element of `dtype` takes (the dtype table's width)."""
    return _DTYPE_SIZES[dtype]


class _UnknownDType(ValueError, KeyError):
    """A value no dtype spelling names: a ValueError, and a KeyError for the callers that caught the table's miss."""
    __str__ = BaseException.__str__     # KeyError's own would print the message quoted


class _NoDType(TypeError, KeyError):
    """None where a dtype is wanted: a TypeError, and a KeyError for the callers that caught the table's miss."""
    __str__ = BaseException.__str__


def parse_dtype(d) -> DType:
    """The DType `d` names: a DType as it is; a numpy dtype or scalar type (``np.dtype("float16")``, ``np.float16``)
    by its numpy name; anything else by its text (``str(d)``, a ``torch.`` prefix dropped), any spelling of the dtype
    table: a table name (``"bfloat16"``), a launch-key spelling (``"bf16"``, which is also the text of the kernel
    language's own dtype objects), an alias (``"half"``) or a safetensors header code (``"BF16"``). None is refused
    (TypeError) and a value no spelling names is refused by name, its text and its type (ValueError); both are also
    KeyError, the table miss callers caught before."""
    if isinstance(d, DType):
        return d
    if d is None:
        raise _NoDType("parse_dtype: expected a dtype, got None")
    import numpy as np
    if isinstance(d, np.dtype) or (isinstance(d, type) and issubclass(d, np.generic)):
        name = np.dtype(d).name
        if name not in _NUMPY_DTYPE_MAP:
            raise _UnknownDType(f"parse_dtype: the numpy dtype {np.dtype(d).str!r} ({name}) is no library dtype")
        return _NUMPY_DTYPE_MAP[name]
    s = (d if isinstance(d, str) else str(d)).replace('torch.', '')
    if s not in _DTYPE_FROM_STR:
        raise _UnknownDType(f"parse_dtype: unknown dtype {d!r} ({type(d).__qualname__})")
    return _DTYPE_FROM_STR[s]
