"""A key is synthesised from the operands that form it. An fp16 batched product on hardware without native bf16 widens
its first operand in memory for the launch and stores fp16 (`launch_keys.bmm_dtypes`, `bmm_out`), so its key reads
fp32 x fp16 -> fp16 while its caller gives fp16 x fp16; drawn as the key reads, the wrapper formed another key (an fp32
store) and 298 keys of the V100 census were left unproven. A float64 sum or mean keeps float64, and is keyed so."""
import numpy as np
import pytest

from nbxtensor._impl.ops import linalg_wrappers as LW
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.ops import autotune_harness as H
from nbxtensor.ops import launch_keys as LK

F16, F32, F64 = DType.float16, DType.float32, DType.float64
NAMED = {"float16": F16, "float32": F32}
SHAPE = (12, 24, 40)                                                 # rows, columns, inner


def _given(monkeypatch, key):
    """The dtypes the synthesis of `key` hands `bmm`, or the biased wrapper."""
    seen = []
    monkeypatch.setattr(H, "upload", lambda a: a)
    monkeypatch.setattr(LW, "bmm", lambda a, b, contract_half: seen.append((a.dtype.name, b.dtype.name, contract_half)))
    monkeypatch.setattr(LW, "baddbmm_wrapper", lambda bias, a, b: seen.append((a.dtype.name, b.dtype.name, bias.dtype.name)))
    call, _oracle, _out = H.synthesize("baddbmm", None, key, np.random.default_rng(0), out_dt="fp16")
    call(contract_half=True)
    return seen[0]


@pytest.mark.parametrize("a,b,native,contract", [
    (F16, F16, False, True), (F32, F16, False, True), (F32, F32, False, True), (F16, F16, True, True), (F16, F32, False, False)])
def test_what_is_drawn_forms_the_key_again(monkeypatch, a, b, native, contract):
    M, N, K = SHAPE
    ((_, key),) = LK.bmm_launches(M, K, N, a, b, native, contract_half=contract)
    one, other, _ = _given(monkeypatch, key)
    again = {LK.bmm_launches(M, K, N, NAMED[one], NAMED[other], native, contract_half=c)[0][1] for c in (False, True)}
    assert key in again


def test_an_fp16_product_widened_in_memory_is_drawn_as_its_caller_gives_it(monkeypatch):
    ((_, key),) = LK.bmm_launches(12, 40, 24, F16, F16, False, contract_half=True)
    assert key[-4:] == ("fp32", "fp16", "fp16", "fp16")
    assert _given(monkeypatch, key) == ("float16", "float16", True)
    held = H.key_operands("baddbmm", None, key)["inputs"]            # both copies are on the card, and priced
    assert [(name, dt) for name, _, dt in held] == [("a", "fp32"), ("b", "fp16"), ("a_given", "fp16")]


def test_a_product_with_a_bias_and_one_stored_in_fp32_are_drawn_as_their_key_reads(monkeypatch):
    ((_, biased),) = LK.baddbmm_launches(12, 40, 24, F32, F16, F16)
    assert _given(monkeypatch, biased)[:2] == ("float32", "float16")
    ((_, wide),) = LK.bmm_launches(12, 40, 24, F32, F16, False)
    assert _given(monkeypatch, wide)[:2] == ("float32", "float16")
    assert [name for name, _, _ in H.key_operands("baddbmm", None, wide)["inputs"]] == ["a", "b"]


@pytest.mark.parametrize("kind,x,out", [("sum", F64, "fp64"), ("mean", F64, "fp64"), ("amax", F64, "fp64"), ("sum", F16, "fp32"),
                                        ("mean", F16, "fp32"), ("amax", F16, "fp16"), ("sum", DType.int64, "int64")])
def test_a_reduction_is_keyed_at_the_dtype_it_accumulates_in(kind, x, out):
    ((_, key),) = LK.row_reduce_launches(kind, 8, 32, x)
    assert key[-1] == out


@pytest.mark.parametrize("native", [False, True])
def test_the_scores_of_an_fp16_attention_are_drawn_as_the_attention_asks_them(monkeypatch, native):
    """An fp16 by fp16 product stored fp32 with native bf16 is an attention's raw scores: the synthesis tells `bmm`
    so (keep_range), or the wrapper stores fp16 and forms the key of a graph's product."""
    M, N, K = SHAPE
    ((_, key),) = LK.bmm_launches(M, K, N, F16, F16, native, keep_range=True)
    seen = []
    monkeypatch.setattr(H, "upload", lambda a: a)
    monkeypatch.setattr(LW, "bmm", lambda a, b, **said: seen.append((NAMED[a.dtype.name], NAMED[b.dtype.name], said)))
    call, _oracle, _out = H.synthesize("baddbmm", None, key, np.random.default_rng(0), out_dt="fp32")
    call()
    ((a, b, said),) = seen
    assert LK.bmm_launches(M, K, N, a, b, native, **said) == [(LK.BADDBMM, key)]
