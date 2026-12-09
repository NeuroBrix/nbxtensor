GiB = 1024 ** 3

from types import SimpleNamespace
import pytest

def test_a_refused_attention_chunk_is_an_error_naming_its_key_never_a_smaller_retry(monkeypatch):
    """ZERO FALLBACK: the chunked SDPA's rows are the TilingEngine's, fixed before the launch.
    An allocation failure re-raises naming the key (op, shape, rows, bytes asked); there is no
    second launch at fewer rows (the 2026-09-02 halving retry is gone)."""
    from nbxtensor._impl.ops import wrappers as W
    from nbxtensor._impl.ops import attention_wrappers as _nbx_attention_wrappers
    from nbxtensor.errors import OutOfDeviceMemory

    class _T:
        def __init__(self, shape):
            self.shape = shape
            self._device_idx = 0
            self.nbx_dtype = None
        def __getitem__(self, _ix):
            return self
        def contiguous(self):
            return self

    launches = []

    def _refused(q_c, k, v, attn_mask=None, is_causal=False, scale=None, return_lse=False):   # nbxtensor 0.1.11 call shape
        launches.append(1)
        raise OutOfDeviceMemory("GPU malloc failed (injected)", requested=4 * GiB, device_idx=0)

    monkeypatch.setattr(W, "Tensor", SimpleNamespace(empty=lambda *a, **k: _T((2, 8, 4096, 64))))
    monkeypatch.setattr(_nbx_attention_wrappers, "_math_attention", _refused)
    monkeypatch.setattr(_nbx_attention_wrappers, "_sdpa_math_min_chunk_rows", lambda: 128)   # a halving retry would fire
    q, kv = _T((2, 8, 4096, 64)), _T((2, 8, 4096, 64))
    with pytest.raises(OutOfDeviceMemory) as e:
        _nbx_attention_wrappers._math_attention_chunked(q, kv, kv, None, False, 0.125, 1024)
    msg = str(e.value)
    assert "chunked SDPA: q [2, 8, 4096, 64]" in msg and "1024 rows a chunk" in msg, msg
    assert f"{2 * 8 * 1024 * 4096 * 4} bytes of fp32 scores asked" in msg, msg
    assert e.value.requested == 4 * GiB
    assert len(launches) == 1, f"{len(launches)} launches: a refused chunk was retried"


