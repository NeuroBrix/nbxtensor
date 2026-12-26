"""The native op plan cache keys a call by the store width its caller passed (`contract_half`) as well as its operands.

Under the dtype contract every product call of a calibrated component passes `contract_half=True`, so those calls must
record a plan on their first call and replay it on the next ones, exactly as the conservative calls do; and a plan
formed with the half store is never served to a call that asked for the conservative one (nor the other way).

Device-free: the native module is replaced by a stand-in whose lookups form the key the way `op_matmul_fast` and
`op_sdpa_fast` do (native/src/op_cache.rs: the operands' fields, then the store width, then the inputs' alias mask), and
the recorder registers under the key the Python side forms (`record_op_plan` appends the alias mask). A hit therefore
proves both sides put the width at the same place. The op map is a stand-in that returns which store it was told.

What it would do if the claim were wrong: a told call that skips the plan cache records nothing and never replays (red);
a key without the width serves the first plan to a call of the other width (red); a record that drops the argument
from the planned call records the conservative store for a told call (red)."""
import pytest

from nbxtensor.dtype.nbx_dtype import DType

F16 = DType.float16


class _Out:
    def __init__(self, name, contract_half):
        self.name, self.contract_half = name, contract_half


def _alias(ptrs):
    from nbxtensor.backend.launcher import _input_alias_mask
    return _input_alias_mask(ptrs)


class _Native:
    """The native fast lookups as op_cache.rs forms their keys, over a dict the stand-in recorder fills."""

    def __init__(self, base):
        self.NativeTensorBase = base
        self.plans, self.lookups = {}, []

    @staticmethod
    def _ptr(t):
        return int(t._data_ptr) + int(t._offset) * int(t._elem_size)

    def op_matmul_fast(self, tensor_cls, a, b, store_half, stream, gen):
        dt = (int(a._dtype) << 8) | (int(b._dtype) & 0xff)
        extra = (*a._shape, *b._shape, *b._strides, int(store_half), _alias([self._ptr(a), self._ptr(b)]))
        key = (3, a._device_idx, dt, extra)
        self.lookups.append(key)
        return self.plans.get(key)

    def op_sdpa_fast(self, tensor_cls, q, k, v, is_causal, scale_bits, store_half, stream, gen):
        extra = (is_causal, scale_bits, len(q._shape), *q._shape, len(k._shape), *k._shape, len(v._shape), *v._shape,
                 int(store_half), _alias([self._ptr(q), self._ptr(k), self._ptr(v)]))
        key = (4, q._device_idx, int(q._dtype), extra)
        self.lookups.append(key)
        return self.plans.get(key)


def _tensor(ptr, shape):
    import nbxtensor.tensor as nt
    strides, n = [], 1
    for d in reversed(shape):
        strides.insert(0, n)
        n *= d
    t = nt._make_contig_tensor(ptr, tuple(shape), tuple(strides), F16, "cuda", 0, n, 2, 2 * n)
    t._owns_data = False
    return t


@pytest.fixture
def fast(monkeypatch):
    """The fast paths of matmul and attention, live, over the stand-in native module and op map."""
    from nbxtensor.backend import launcher as L
    from nbxtensor.functional import linear as FL
    from nbxtensor.memory import allocator as A
    from nbxtensor.nn import functional as NF
    import nbxtensor.tensor as nt
    FL._init_fast()
    NF._init_fast()
    native = _Native(nt._NATIVE.NativeTensorBase)
    records = []

    def op(name):
        def run(*args, contract_half=False, **kwargs):
            return _Out(name, contract_half)
        return run

    def record(op_id, dev_idx, dt_id, shape_extra, in_tensors, fn):
        key = (op_id, dev_idx, dt_id, (*shape_extra, _alias([_Native._ptr(t) for t in in_tensors])))
        out = fn()
        records.append((key, out))
        native.plans[key] = out
        return out

    for mod, orig in ((FL, "_ORIG_LIN_OP"), (NF, "_ORIG_NN_OP")):
        monkeypatch.setattr(mod, "_op", op)
        monkeypatch.setattr(mod, orig, op)
        monkeypatch.setattr(mod, "_NATIVE", native)
    monkeypatch.setattr(L, "record_op_plan", record)
    monkeypatch.setattr(L, "_fast_op_stream", lambda: (0, None))
    monkeypatch.setattr(A.DeviceAllocator, "_pool_enabled", True)
    monkeypatch.setattr(A.DeviceAllocator, "_pool_enabled_init", True)
    monkeypatch.setattr(A.DeviceAllocator, "_interceptor", None)
    assert not A.DeviceAllocator._POOL.ranges
    return FL, NF, native, records


def _matmul(FL):
    a, b = _tensor(0xB00000, (64, 32)), _tensor(0xB10000, (32, 48))
    return lambda **kw: FL.matmul(a, b, **kw)


def _sdpa(NF):
    q, k, v = (_tensor(0xC00000 + i * 0x10000, (1, 2, 16, 64)) for i in range(3))
    return lambda **kw: NF.scaled_dot_product_attention(q, k, v, **kw)


@pytest.mark.parametrize("which", ["matmul", "scaled_dot_product_attention"])
def test_a_told_call_records_its_plan_then_replays_it(fast, which):
    FL, NF, native, records = fast
    call = _matmul(FL) if which == "matmul" else _sdpa(NF)
    first = call(contract_half=True)
    assert first.name == which and first.contract_half is True
    assert len(records) == 1 and len(native.lookups) == 1, "a told call is looked up, then recorded once"
    again = call(contract_half=True)
    assert again is first, "the second told call replays the plan the first one recorded"
    assert len(records) == 1 and len(native.lookups) == 2


@pytest.mark.parametrize("which", ["matmul", "scaled_dot_product_attention"])
@pytest.mark.parametrize("first_half", [True, False])
def test_a_plan_is_never_served_to_a_call_of_the_other_width(fast, which, first_half):
    FL, NF, native, records = fast
    call = _matmul(FL) if which == "matmul" else _sdpa(NF)
    one = call(contract_half=first_half)
    other = call(contract_half=not first_half)
    assert other is not one and other.contract_half is (not first_half), "the other width records its own plan"
    assert len(records) == 2 and records[0][0] != records[1][0]
    assert call(contract_half=first_half) is one and call(contract_half=not first_half) is other
    assert call() is (one if not first_half else other), "a call that says nothing is the conservative plan's"
    assert len(records) == 2


@pytest.mark.cardless
@pytest.mark.parametrize("rows", [1, 16, 31, 33])
def test_a_plan_is_never_served_to_a_second_operand_of_other_rows(fast, monkeypatch, rows):
    """The plan reads K rows of `b`. After a right call, a `b` at the same address with other rows is refused by the
    product's own shape rule: no lookup, no record. Both extents of `b` are in the key as well."""
    from nbxtensor._impl.ops import linalg_wrappers as W
    FL, NF, native, records = fast
    call = _matmul(FL)
    assert call() is call() and len(records) == 1
    assert records[0][0][3] == (64, 32, 32, 48, 48, 1, 0, 0)
    lookups = len(native.lookups)
    ops = {"matmul": W.matmul_wrapper}.__getitem__      # one object: the fast path asks whether the two names are one
    for name in ("_op", "_ORIG_LIN_OP"):
        monkeypatch.setattr(FL, name, ops)
    assert call() is records[0][1], "the right call still replays"
    with pytest.raises(ValueError, match=f"^mm: .*the contracted dimension differs, 32 against {rows} "):
        FL.matmul(_tensor(0xB00000, (64, 32)), _tensor(0xB10000, (rows, 48)))
    assert len(native.lookups) == lookups + 1 and len(records) == 1


def test_the_native_lookups_take_the_store_width():
    import inspect
    from nbxtensor import tensor as nt
    for fn in (nt._NATIVE.op_matmul_fast, nt._NATIVE.op_sdpa_fast):
        params = list(inspect.signature(fn).parameters)
        assert params[params.index("stream") - 1] == "store_half", params
