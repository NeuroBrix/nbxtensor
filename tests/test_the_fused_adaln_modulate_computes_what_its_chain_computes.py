"""A fusion is an optimisation, never a change of meaning: `fused_adaln_modulate(x, scale, shift)` equals, bit for bit,
the chain `add(mul(x, add(1, scale)), shift)` with each op rounded to the stored dtype, for a modulation per batch and
one shared by every batch, in the half and the wide dtypes, and with x, scale and shift of different float dtypes (each
step rounded to the dtype its op promotes to). The device is the active backend's; nothing names a card."""
import numpy as np
import pytest

import nbxtensor as nbx
from nbxtensor import device as DEV
from nbxtensor.dtype.nbx_dtype import DType as D


def _device():
    from nbxtensor.memory.allocator import DeviceAllocator
    if DeviceAllocator.device_count() == 0:
        pytest.skip("no accelerator on this machine")


def _t(arr, dt):
    """A tensor on the active device, whatever the card is."""
    from nbxtensor.tensor import Tensor
    return Tensor.from_numpy(arr.astype(np.float32)).to_device(DEV.current()).to(dt)


def _chain(x, scale, shift):
    from nbxtensor._impl.ops import elementwise_wrappers as EW
    one = _t(np.ones(tuple(scale.shape), dtype=np.float32), x.nbx_dtype)
    return EW.add(EW.mul(x, EW.add(one, scale)), shift)


def _engine_chain(x, scale, shift):
    """The chain as the engine runs it: `scale + 1` with the Python scalar 1 (scale's dtype), then the promoting multiply
    and add of the element-wise ops."""
    from nbxtensor._impl.ops import elementwise_wrappers as EW
    return EW.add(EW.mul(x, EW.add(scale, 1)), shift)


def _lead(x_shape, mod_shape):
    """The shape the chain broadcasts a modulation row as: [B, 1.., C] for a per-batch row, [C] for a shared one."""
    return (mod_shape[0],) + (1,) * (len(x_shape) - 2) + (x_shape[-1],) if len(mod_shape) > 1 and mod_shape[0] > 1 else (x_shape[-1],)


@pytest.mark.parametrize("dt", [D.float16, D.float32, D.bfloat16])
@pytest.mark.parametrize("x_shape,mod_shape", [((2, 33, 96), (2, 96)), ((2, 33, 96), (2, 1, 96)), ((3, 7, 5, 64), (3, 1, 1, 64)),
                                               ((2, 33, 96), (96,)), ((2, 33, 96), (1, 96)), ((1, 1, 128), (1, 128)), ((4, 5, 1000), (4, 1000))])
def test_the_fused_modulation_is_its_chain_bit_for_bit(dt, x_shape, mod_shape):
    _device()
    rng = np.random.default_rng(sum(x_shape) + len(mod_shape))
    x = _t(rng.standard_normal(x_shape) * 2, dt)
    scale = _t(rng.standard_normal(mod_shape) * 0.5, dt)
    shift = _t(rng.standard_normal(mod_shape), dt)
    # the chain broadcasts a [B, C] row over the tokens: view it as [B, 1.., C]
    lead = _lead(x_shape, mod_shape)
    want = _chain(x, scale.reshape(lead), shift.reshape(lead))
    got = nbx.fused_adaln_modulate(x, scale, shift)
    assert got.nbx_dtype == want.nbx_dtype and tuple(got.shape) == tuple(want.shape)
    a, b = got.to(D.float32).numpy().reshape(-1), want.to(D.float32).numpy().reshape(-1)
    assert np.array_equal(a, b), (int((a != b).sum()), float(np.abs(a - b).max()))


@pytest.mark.parametrize("x_dt,scale_dt,shift_dt", [
    (D.float32, D.float16, D.float16),       # a layer norm kept in fp32 beside an fp16 modulation (Kokoro on a V100)
    (D.float16, D.float32, D.float32),
    (D.float32, D.float16, D.float32),
    (D.float16, D.float16, D.float32),
    (D.float32, D.bfloat16, D.bfloat16),
    (D.bfloat16, D.float32, D.float32),
    (D.bfloat16, D.bfloat16, D.float32),
    (D.bfloat16, D.float16, D.float16),      # two half formats meet in fp32
])
@pytest.mark.parametrize("x_shape,mod_shape", [((2, 33, 96), (2, 96)), ((2, 33, 96), (96,)), ((4, 5, 1000), (4, 1, 1000))])
def test_the_fused_modulation_of_mixed_float_dtypes_is_its_chain_bit_for_bit(x_dt, scale_dt, shift_dt, x_shape, mod_shape):
    _device()
    rng = np.random.default_rng(sum(x_shape) + len(mod_shape))
    x = _t(rng.standard_normal(x_shape) * 2, x_dt)
    scale = _t(rng.standard_normal(mod_shape) * 0.5, scale_dt)
    shift = _t(rng.standard_normal(mod_shape), shift_dt)
    lead = _lead(x_shape, mod_shape)
    want = _engine_chain(x, scale.reshape(lead), shift.reshape(lead))
    got = nbx.fused_adaln_modulate(x, scale, shift)
    assert got.nbx_dtype == want.nbx_dtype and tuple(got.shape) == tuple(want.shape)
    a, b = got.to(D.float32).numpy().reshape(-1), want.to(D.float32).numpy().reshape(-1)
    assert np.array_equal(a, b), (int((a != b).sum()), float(np.abs(a - b).max()))


def test_refusals_by_name(monkeypatch):
    _device()
    x = _t(np.zeros((2, 4, 8)), D.float32)
    ok = _t(np.zeros((2, 8)), D.float32)
    for bad_scale, named in [(_t(np.zeros((2, 7)), D.float32), "must be"), (_t(np.zeros((3, 8)), D.float32), "neither 1 nor"),
                             (_t(np.zeros((2, 4, 8)), D.float32), "must be"),
                             (_t(np.zeros((2, 1, 1, 8)), D.float32), "more dims than x_normed")]:
        with pytest.raises(ValueError, match=f"ZERO FALLBACK.*{named}"):
            nbx.fused_adaln_modulate(x, bad_scale, bad_scale)
    with pytest.raises(ValueError, match="ZERO FALLBACK.*float dtype"):
        nbx.fused_adaln_modulate(x, ok, _t(np.zeros((2, 8)), D.int32))
    from nbxtensor.backend import capabilities
    from nbxtensor.backend.device_facts import kernels_carry_fp64
    has_fp64 = kernels_carry_fp64()          # the backend's own fact, declared for this test only (restored after it)
    monkeypatch.setattr(capabilities, "_BACKEND_HAS_FP64", has_fp64)
    if has_fp64:                             # a backend with no float64 holds no float64 tensor to refuse
        with pytest.raises(ValueError, match="ZERO FALLBACK.*float64"):
            nbx.fused_adaln_modulate(x, ok, _t(np.zeros((2, 8)), D.float64))
    with pytest.raises(ValueError, match="ZERO FALLBACK.*differ"):
        nbx.fused_adaln_modulate(x, ok, _t(np.zeros((1, 8)), D.float32))


def test_the_op_is_public_and_documented():
    assert callable(nbx.fused_adaln_modulate)
    import pathlib
    api = (pathlib.Path(__file__).resolve().parent.parent / "docs" / "API.md").read_text(encoding="utf-8")
    assert "def fused_adaln_modulate(x_normed, scale, shift)" in api
