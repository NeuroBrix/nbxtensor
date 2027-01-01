"""A launch, an attention bias and an observed run keep no tensor past their use.

A voice generated frame by frame launches at a new length every step. A launch whose tile the class proof moved came back
with its tensors given by name: they entered the key and the constants of its fast entry, one entry a call, each keeping
its tensors alive. The causal and zero biases were kept one per length, for the life of the process. And the rows of a
small matmul refused an observed run, where the GEMV sweeps nothing and so leaves no tile to take.

What these tests would do if the code were wrong: a tensor still alive after its last reference is red at its weak
reference, a moved launch that is prepared again at its second call is red at the count of entries, a bias cache that
grows is red at 33, a plan's bias dropped while it records is red at the recording, and a rows launch that takes any tile
outside an observed run is red at the refusal."""
import gc
import weakref
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest
import triton
import triton.language as tl

from nbxtensor._impl.ops import elementwise_wrappers as ew
from nbxtensor._impl.ops import ew_proof
from nbxtensor._impl.ops import linalg_wrappers as lw
from nbxtensor._impl.ops.gemv_vec import gemv_vec_kernel
from nbxtensor.backend import launcher as L
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.ops import autotune_certified, launch_observer
from nbxtensor.tensor import Tensor

ASKED, PROVEN = 1024, 512


@triton.jit
def _scale(x_ptr, n, BLOCK_SIZE: tl.constexpr):
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tl.store(x_ptr + offs, tl.load(x_ptr + offs, mask=offs < n) * 2, mask=offs < n)


def _tensor(*shape):
    return Tensor.from_numpy(np.zeros(shape, np.float32), device="cpu")


def _watch(tensor):
    """A weak reference to the array under `tensor` (the tensor itself takes none)."""
    return weakref.ref(tensor._base)


class _Driver:
    """A driver that launches nothing and remembers the grid and the pointers it was handed."""
    wants_scratch_params = False
    launches = []

    @classmethod
    def launch(cls, function, grid, block, shared, stream, params, **_extra):
        cls.launches.append((grid, params))


@pytest.fixture
def seam(monkeypatch):
    """The launch seam with no card: the real binder, keys and entries over a compile that makes nothing. The tile
    `ASKED` is an element-wise class tile whose proof moves it to `PROVEN`."""
    prepared = []

    def prepare(kernel, args, kwargs):
        bound, spec, options = L.nbx_binder(kernel, args, kwargs)
        prepared.append(bound["BLOCK_SIZE"])
        L._binders.setdefault(id(kernel), (weakref.ref(kernel), {}, {}, None, {}))
        prep = L._Prepared(SimpleNamespace(), {"x_ptr": "*fp32", "n": "i32", "BLOCK_SIZE": "constexpr"}, 0, 4,
                           "_scale", (64, 1, 1))
        if bound["BLOCK_SIZE"] == ASKED:
            L._EW_PENDING = ({}, "key", prep, spec, options, {"tile": ASKED})
        return prep, bound

    def settle(kernel, grid, bound, spec, options, tiles):
        return (2, 1, 1), {**bound, "BLOCK_SIZE": PROVEN, **options, "num_warps": 4, "num_stages": 3}

    monkeypatch.setattr(L, "prepare", prepare)
    monkeypatch.setattr(ew_proof, "settle", settle)
    monkeypatch.setattr(L, "active_driver", lambda: _Driver)
    monkeypatch.setattr(L, "refuse_a_wide_grid", lambda *a: None)
    monkeypatch.setattr(L, "_stream", lambda: 0)
    monkeypatch.setattr(L._rt, "_cached_device_idx", lambda: 0)
    for name in ("_BUILD", "_RECORDER", "_OP_PLAN_RECORDER", "_EW_PENDING"):
        monkeypatch.setattr(L, name, None)
    monkeypatch.setattr(L._profile, "SESSION", None)
    monkeypatch.setattr(_Driver, "launches", [])
    L._binders.pop(id(_scale), None)
    yield prepared
    L._binders.pop(id(_scale), None)


def _holds_a_tensor(value):
    if hasattr(value, "_data_ptr"):
        return True
    return isinstance(value, (tuple, list)) and any(_holds_a_tensor(v) for v in value)


def test_a_launch_given_a_tensor_by_name_keeps_nothing_of_it(seam):
    x = _tensor(8)
    alive, at = _watch(x), int(x._data_ptr)
    L.launch(_scale, (1, 1, 1), x_ptr=x, n=8, BLOCK_SIZE=PROVEN)
    assert not L._fast_cache(_scale)
    assert _Driver.launches == [((1, 1, 1), [("ptr", at), _Driver.launches[0][1][1]])]
    _Driver.launches.clear()
    del x
    gc.collect()
    assert alive() is None


def test_a_launch_given_a_tensor_by_name_after_a_scalar_option_keeps_nothing_of_it(seam):
    """Passing a Tensor in kwargs AFTER scalar options must still skip fast-cache retention."""
    x = _tensor(8)
    alive, at = _watch(x), int(x._data_ptr)
    L.launch(_scale, (1, 1, 1), n=8, BLOCK_SIZE=PROVEN, x_ptr=x)
    assert not L._fast_cache(_scale)
    assert _Driver.launches == [((1, 1, 1), [("ptr", at), _Driver.launches[0][1][1]])]
    _Driver.launches.clear()
    del x
    gc.collect()
    assert alive() is None


def test_a_launch_moved_to_the_proven_tile_makes_one_entry_without_tensor_and_reuses_it(seam):
    watched = []
    for _ in range(3):
        x = _tensor(8)
        at = int(x._data_ptr)
        watched.append(_watch(x))
        L.launch(_scale, (1, 1, 1), x, 8, BLOCK_SIZE=ASKED, num_warps=8)
        assert _Driver.launches[-1][0] == (2, 1, 1) and _Driver.launches[-1][1][0] == ("ptr", at)
    entries = L._fast_cache(_scale)
    assert len(entries) == 1
    (key, (_prep, sources, spec, _names)), = entries.items()
    assert not _holds_a_tensor(key) and not any(_holds_a_tensor(v) for _fn, _idx, v in sources) and spec is None
    assert key[1] == 3 and dict(key[2]) == {"num_warps": 4, "num_stages": 3}     # its parameters positional, its options named
    assert seam == [ASKED, PROVEN, ASKED, ASKED]                                 # the moved launch is prepared once
    del x
    gc.collect()
    assert [w() for w in watched] == [None] * 3


@pytest.mark.parametrize("held, native", [("tensor", False), (None, False), (4096, True)])
def test_a_native_launch_keeps_an_address_by_name_never_an_object(monkeypatch, held, native):
    """A pointer that is no positional argument is a constant of the native entry: an address stays one, a tensor or
    nothing at all leaves the launch to the Python path."""
    monkeypatch.setattr(L, "_native_backend_ready", lambda backend: True)
    driver = type(next(iter(L._NATIVE_DRV_CLASSES)), (), {"backend": next(iter(L._NATIVE_BACKEND_CODE))})()
    prep = L._Prepared(SimpleNamespace(value=1), {"x_ptr": "*fp32"}, 0, 4, "k", (64, 1, 1))
    value = _tensor(4) if held == "tensor" else held
    spec = L._build_native_spec(prep, ((None, -1, value),), (), driver)
    assert (spec is not None) is native
    assert L._build_native_spec(prep, ((None, 0, None),), (_tensor(4),), driver) is not None


@pytest.fixture
def biases(monkeypatch):
    """The two bias caches, empty and this test's own, over biases made in host memory."""
    monkeypatch.setattr(ew, "_zero_bias_cache", OrderedDict())
    monkeypatch.setattr(ew, "_causal_bias_cache", OrderedDict())
    monkeypatch.setattr(L, "_RECORDER", None)
    monkeypatch.setattr(ew, "_gpu_backend", lambda: "cuda")
    monkeypatch.setattr(ew, "DeviceAllocator", SimpleNamespace(set_device=lambda i: None))
    monkeypatch.setattr(ew, "_nt", SimpleNamespace(zeros=lambda shape, dtype, device: _tensor(*shape)))
    monkeypatch.setattr(ew, "add", lambda a, b: a)
    monkeypatch.setattr(ew, "eq", lambda a, b: a)
    monkeypatch.setattr(ew, "_shp", SimpleNamespace(tril_wrapper=lambda a, diagonal: a))
    monkeypatch.setattr(ew, "_idx", SimpleNamespace(masked_fill=lambda a, m, v: a))


BIASES = [("_get_zero_bias", "_zero_bias_cache"), ("_get_causal_bias", "_causal_bias_cache")]


@pytest.mark.parametrize("make, cache", BIASES)
def test_eighty_lengths_keep_the_thirty_two_last_biases_and_free_the_others(biases, make, cache):
    watched = {}
    for s in range(10, 90):
        watched[s] = _watch(getattr(ew, make)(0, s, s, "fp32"))
        assert len(getattr(ew, cache)) <= 32
    gc.collect()
    assert [s for s, w in watched.items() if w() is not None] == list(range(58, 90))
    assert len(ew.cached_biases()) == 32
    ew.clear_bias_caches()
    gc.collect()
    assert ew.cached_biases() == [] and not any(w() is not None for w in watched.values())


@pytest.mark.parametrize("make, cache", BIASES)
def test_a_bias_read_again_stays_and_the_least_recently_read_leaves(biases, make, cache):
    get = getattr(ew, make)
    first = get(0, 10, 10, "fp32")
    for s in range(11, 42):
        get(0, s, s, "fp32")
    assert get(0, 10, 10, "fp32") is first
    get(0, 42, 42, "fp32")
    assert [k[1] for k in getattr(ew, cache)] == [*range(12, 42), 10, 42]


@pytest.mark.parametrize("make, cache", BIASES)
def test_no_bias_leaves_while_a_plan_records_and_the_bound_returns_after(biases, monkeypatch, make, cache):
    """A plan stores a bias's address and takes hold of the bias when its recording ends: none may leave before."""
    get = getattr(ew, make)
    monkeypatch.setattr(L, "_RECORDER", lambda *a: None)
    for s in range(10, 50):
        get(0, s, s, "fp32")
    assert len(getattr(ew, cache)) == 40
    monkeypatch.setattr(L, "_RECORDER", None)
    get(0, 50, 50, "fp32")
    assert [k[1] for k in getattr(ew, cache)] == list(range(19, 51))


def test_on_a_card_the_biases_of_a_growing_sequence_stay_bounded_and_right():
    if DeviceAllocator.device_count() == 0:
        pytest.skip("no accelerator on this machine")
    from nbxtensor.dtype.nbx_dtype import DType
    ew.clear_bias_caches()
    dev = int(DeviceAllocator.get_device())
    for s in range(10, 90):
        causal = ew._get_causal_bias(dev, s, s, DType.float32)
        zero = ew._get_zero_bias(dev, s, s, DType.float32)
        assert len(ew._causal_bias_cache) <= 32 and len(ew._zero_bias_cache) <= 32
    want = np.triu(np.full((89, 89), -np.inf, np.float32), 1)
    assert np.array_equal(causal.numpy(), want) and not zero.numpy().any()
    ew.clear_bias_caches()


@pytest.fixture
def rows(monkeypatch):
    """Three activation rows over a weight whose GEMV key nothing certifies; `launched` gets each launch of the seam."""
    launched = []
    monkeypatch.setattr(lw, "set_device", lambda t: None)
    monkeypatch.setattr(lw._core, "refuse_apart", lambda op, **operands: None)
    monkeypatch.setattr(autotune_certified, "apply", lambda *a, **k: False)
    monkeypatch.setattr(gemv_vec_kernel, "cache", {})
    # whatever ran before: the kernel's certified settings are not read again into the empty cache
    monkeypatch.setattr(gemv_vec_kernel, "_nbx_seeded", True, raising=False)
    monkeypatch.setattr(autotune_certified, "reseed_evicted", lambda *a, **k: False)
    monkeypatch.setattr(L, "launch", lambda kernel, grid, *a, **k: launched.append((kernel.__name__, grid, k)))
    mat, vecs = _tensor(96, 128), _tensor(3, 128)
    out = Tensor.from_numpy(np.zeros((3, 96), np.float32), device="cpu")
    return SimpleNamespace(args=(mat, vecs, out), launched=launched)


@pytest.fixture
def observer():
    """An observer in force, as a dry run installs it: it records the keys and launches nothing."""
    seen = SimpleNamespace(on=True, keys=[], runs=[])
    seen.active = lambda: seen.on
    seen.record = lambda tuned, key: seen.keys.append((tuned, key))
    seen.shadow_run = lambda *a, **k: seen.runs.append(a)
    launch_observer.set_launch_observer(seen)
    yield seen
    launch_observer.set_launch_observer(None)


def test_an_observed_run_records_the_gemv_key_of_three_rows_and_goes_on(rows, observer):
    lw.gemv_rows_wrapper(*rows.args)
    assert observer.keys and all(tuned is gemv_vec_kernel for tuned, _key in observer.keys)
    assert len({str(key) for _tuned, key in observer.keys}) == 1 and gemv_vec_kernel.cache == {}
    (name, grid, options), = rows.launched
    tile = gemv_vec_kernel.configs[0]
    assert name == "gemv_rows_kernel" and options["ROWS"] == 3
    assert (options["BLOCK_N"], options["BLOCK_K"]) == (tile.kwargs["BLOCK_N"], tile.kwargs["BLOCK_K"])
    assert tuple(grid)[0] == triton.cdiv(96, tile.kwargs["BLOCK_N"])


@pytest.mark.parametrize("installed", [False, True])
def test_outside_an_observed_run_rows_without_a_tile_are_refused(rows, monkeypatch, request, installed):
    if installed:
        request.getfixturevalue("observer").on = False
    monkeypatch.setattr(lw, "_launch_gemv", lambda *a, **k: None)        # a sweep that leaves nothing under its key
    with pytest.raises(RuntimeError, match="ZERO FALLBACK: the GEMV left no configuration"):
        lw.gemv_rows_wrapper(*rows.args)
    assert rows.launched == []
