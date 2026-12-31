"""nbxtensor.dtype.nbx_dtype: the enum's tables come from the one dtype table, and are the tables the tensor carried
when they were written by hand (tensor.py before M2) - the derivation changes no width, name or type string."""
from nbxtensor.dtype import nbx_dtype as N

D = N.DType
HAND_SIZES = {D.float16: 2, D.bfloat16: 2, D.float32: 4, D.float64: 8, D.int8: 1, D.int16: 2, D.int32: 4,
              D.int64: 8, D.uint8: 1, D.bool_: 1, D.complex64: 8, D.complex128: 16}
HAND_NAMES = {'float16': D.float16, 'fp16': D.float16, 'half': D.float16, 'bfloat16': D.bfloat16, 'bf16': D.bfloat16,
              'float32': D.float32, 'fp32': D.float32, 'float': D.float32, 'float64': D.float64, 'fp64': D.float64,
              'double': D.float64, 'int8': D.int8, 'int16': D.int16, 'int32': D.int32, 'int': D.int32,
              'int64': D.int64, 'long': D.int64, 'uint8': D.uint8, 'byte': D.uint8, 'bool': D.bool_,
              'complex64': D.complex64, 'complex128': D.complex128}
HAND_NUMPY = {'float16': D.float16, 'float32': D.float32, 'float64': D.float64, 'int8': D.int8, 'int16': D.int16,
              'int32': D.int32, 'int64': D.int64, 'uint8': D.uint8, 'bool': D.bool_, 'complex64': D.complex64,
              'complex128': D.complex128}
HAND_TYPESTR = {D.float16: '<f2', D.bfloat16: '<V2', D.float32: '<f4', D.float64: '<f8', D.int8: '<i1',
                D.int16: '<i2', D.int32: '<i4', D.int64: '<i8', D.uint8: '<u1', D.bool_: '|b1', D.complex64: '<c8',
                D.complex128: '<c16'}


def test_the_enum_values_are_frozen():
    assert [m.value for m in D] == list(range(12))
    assert [m.name for m in D][:4] == ["float16", "bfloat16", "float32", "float64"]


def test_the_derived_tables_are_the_hand_written_ones():
    assert N._DTYPE_SIZES == HAND_SIZES
    assert all(N._DTYPE_FROM_STR[k] == v for k, v in HAND_NAMES.items())
    assert N._NUMPY_DTYPE_MAP == HAND_NUMPY
    assert N._DTYPE_TYPESTR == HAND_TYPESTR
    assert N._FLOATING_DTYPES == {D.float16, D.bfloat16, D.float32, D.float64}
    assert N._COMPLEX_DTYPES == {D.complex64, D.complex128}


def test_parse_reads_names_and_torch_spellings():
    assert N.parse_dtype("torch.bfloat16") is D.bfloat16
    assert N.parse_dtype("half") is D.float16 and N.parse_dtype(D.int8) is D.int8


def test_parse_reads_the_safetensors_codes_the_table_carries():
    import yaml
    from pathlib import Path
    table = yaml.safe_load((Path(N.__file__).parent / "dtypes.yml").read_text())
    codes = {e["safetensors"] for e in table["dtypes"].values() if "safetensors" in e}
    assert {"F16", "BF16", "F32", "F64", "I8", "I16", "I32", "I64", "U8", "BOOL"} <= set(codes)
    members = {e["safetensors"] for name, e in table["dtypes"].items()
               if "safetensors" in e and name in N._DTYPE_FROM_STR}
    for code in members:            # a code of a format dtype the enum does not carry (float8) stays unknown
        assert N.parse_dtype(code) is N.parse_dtype(next(n for n, e in table["dtypes"].items()
                                                         if e.get("safetensors") == code))
    assert all(N.parse_dtype(m.name) is m for m in D)       # the member names parse back (bool_)
    assert N.parse_dtype("BF16") is D.bfloat16 and N.parse_dtype("BOOL") is D.bool_
    assert N.parse_dtype("I64") is D.int64 and N.parse_dtype("F16") is D.float16


def test_parse_reads_numpy_dtypes_and_types():
    import numpy as np
    for np_type, member in [(np.float16, D.float16), (np.float32, D.float32), (np.int64, D.int64),
                            (np.uint8, D.uint8), (np.bool_, D.bool_), (np.complex64, D.complex64)]:
        assert N.parse_dtype(np_type) is member and N.parse_dtype(np.dtype(np_type)) is member


def test_parse_reads_triton_dtypes():
    import triton.language as tl
    assert N.parse_dtype(tl.bfloat16) is D.bfloat16 and N.parse_dtype(tl.float16) is D.float16
    assert N.parse_dtype(tl.float32) is D.float32 and N.parse_dtype(tl.int1) is D.bool_


def test_parse_refuses_by_name_and_stays_a_key_error():
    import numpy as np
    import pytest
    with pytest.raises(TypeError, match="got None") as e:
        N.parse_dtype(None)
    assert isinstance(e.value, KeyError)
    with pytest.raises(ValueError, match="V2") as e:
        N.parse_dtype(np.dtype("V2"))
    assert isinstance(e.value, KeyError)
    with pytest.raises(ValueError, match=r"unknown dtype 'Q9' \(str\)") as e:
        N.parse_dtype("Q9")
    assert isinstance(e.value, KeyError) and str(e.value).startswith("parse_dtype:")   # the message is not quoted
    with pytest.raises(KeyError):
        N.parse_dtype(object())
