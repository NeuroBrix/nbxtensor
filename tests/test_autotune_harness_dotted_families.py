"""Device-free CPU unit tests for dotted kernel-family dispatch in autotune_harness."""

import numpy as np
import pytest

from nbxtensor.ops import autotune_bucket as AB
from nbxtensor.ops import autotune_harness as H

_DUMMY_TUNER = type("DummyTuner", (), {"arg_names": [], "fn": None})()

_SAMPLE_KEYS = {
    "matmul": (16, 16, 16, "fp16", "fp16", "fp16"),
    "matmul.addmm": (16, 16, 16, "fp16", "fp16", "fp16", "fp16"),
    "elementwise.launch": (64, "fp32", "fp32"),
    "gemv_vec": (16, 32, "fp16", "fp16", "fp16"),
    "addmv": (16, 32, "fp16", "fp16", "fp16", "fp16"),
    "baddbmm": (16, 16, 16, "fp16", "fp16", "fp16", "fp16"),
    "attention.flash_m8n8k4": (2, 2, 16, 16, 32, False, "fp16", "fp16", "fp16", "fp16"),
    "attention.flash.forward": (2, 2, 16, 16, 32, False, "fp16", "fp16", "fp16", "fp16"),
    "mean.forward": (8, 32, "fp32", "fp32"),
    "sum.forward": (8, 32, "fp32", "fp32"),
    "amax.forward": (8, 32, "fp32", "fp32"),
    "moe_align.count": (16, 4, 64),
    "moe_align.scan": (16, 4, 4, 64),
    "moe_align.stage2": (16, 4, 4, 64),
    "moe_align.scatter": (4, 64),
    "fused_moe": (8, 16, 16, 4, 2, "fp16", "fp16", "fp16"),
    "moe_decode_vec.part_reduce": (16, 2, "fp16", "fp16"),
    "moe_decode_vec.gateup_vec_half": (16, 32, 4, 2, "fp16", "fp16"),
    "moe_decode_vec.down_split_vec_half": (16, 32, 4, 2, "fp16", "fp16"),
    "decode_attn_vec.split": (16, 32, 32, 4, False, "fp16", "fp16", "fp16"),
    "flash_decode.reduce": (4, 1, 32, "fp32", "fp16"),
    "paged_decode_attn.split": (2, 2, 32, 16, 4, 4, "fp16", "fp16", "fp16"),
    "groupnorm.forward": (2, 16, True, True, "fp32", "fp32", "fp32", "fp32"),
    "layernorm.forward": (8, 32, True, True, "fp32", "fp32", "fp32", "fp32"),
    "rmsnorm.forward": (8, 32, True, False, "fp32", "fp32", "fp32"),
    "rmsnorm.residual_fused": (8, 32, True, True, "fp16", "fp32", "fp16", "fp16", "fp32"),
    "softmax.forward": (8, 32, False, "fp32", "fp32"),
    "softmax.forward_looped": (8, 32, False, "fp32", "fp32"),
    "conv2d.forward": (1, 4, 8, 8, 4, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1, "fp16", "fp16", "fp16"),
    "depthwise_conv2d": (4, 8, 8, 8, 8, 3, 3, 1, 1, 1, 1, "fp16", "fp16", "fp16"),
    "moe_route": (8, 4, 2, "fp32"),
    "gated_delta_rule.scan": (8, 8, "fp16", "fp16", "fp16", "fp32", "fp32", "fp32", "fp16", "fp32"),
    "gated_delta_rule_chunked.prepare": (8, 8, "fp32", "fp32"),
    "gated_delta_rule_chunked.state": (8, 8, "fp32", "fp32"),
    "gated_delta_rule_chunked.output": (8, 8, "fp32", "fp32"),
}


def test_all_harness_families_covered_and_synthesize_dry_run(monkeypatch):
    assert set(_SAMPLE_KEYS) == set(H._FAMILIES), "sample key table must cover every H._FAMILIES entry"
    monkeypatch.setattr(H, "upload", lambda arr, **kwargs: arr)
    monkeypatch.setattr(H, "gdr_drawn_at", lambda dk, dv, v_dt: {"B": 2, "Hk": 2, "Hv": 4, "L": 24})
    rng = np.random.default_rng(0)
    for qual, key in _SAMPLE_KEYS.items():
        if qual in H._KEY_OPERANDS:
            ko = H.key_operands(qual, _DUMMY_TUNER, key)
            assert ko is not None and "inputs" in ko and "out" in ko, qual
        res = H.synthesize(qual, _DUMMY_TUNER, key, rng, values=False, out_dt="fp32")
        assert res is not None, qual
        run, oracle, out_name = res
        assert callable(run) and oracle is None and isinstance(out_name, str) and out_name, qual


@pytest.mark.parametrize("qual", ["mean.forward", "sum.forward", "amax.forward"])
def test_row_reduce_dotted_names_dispatch_and_oracle(qual):
    rng = np.random.default_rng(1)
    res = H.synthesize(qual, _DUMMY_TUNER, _SAMPLE_KEYS[qual], rng, values=True, out_dt="fp32")
    assert res is not None
    run, oracle, out_name = res
    assert callable(run) and callable(oracle) and out_name == "output_ptr"
    oracle()


class _Uploaded(Exception):
    """Carries the host array a synthesized run was about to upload."""


@pytest.mark.parametrize("room,drawn", [
    (64 * (512 * 2 + 4), (64, 512)),            # the class's top fits to the byte
    (64 * (512 * 2 + 4) - 1, (64, 257)),        # one byte less: its shortest row
    (64 * (257 * 2 + 4), (64, 257)),            # which fits to the byte
    (64 * (257 * 2 + 4) - 1, (49, 257)),        # one byte less: at the fewest rows of their class
    (49 * (257 * 2 + 4), (49, 257)),            # which fits to the byte
    (49 * (257 * 2 + 4) - 1, None),             # one byte less: refused
])
@pytest.mark.parametrize("qual", ["mean.forward", "sum.forward", "amax.forward"])
def test_a_row_reduce_that_widens_is_drawn_at_the_bytes_of_its_two_dtypes(qual, room, drawn, monkeypatch):
    """fp16 rows, one fp32 value a row: the room is counted with the operand's two bytes an element and the output's
    four a row, and the operand is drawn in the key's own dtype. The ladder is the test's own, and the only one it
    answers for: a class's fewest rows follow the profile of the machine otherwise."""
    ladders = {AB.REDUCE_ROWS: AB.parse_ladder([{"up_to": 32, "step": 8}, {"up_to": None, "per_octave": 2}])}
    monkeypatch.setattr(AB, "ladder_for", lambda dim, profile=None: ladders[dim])

    def upload(x, *a, **kw):
        raise _Uploaded(x)

    monkeypatch.setattr(H, "upload", upload)
    draw = lambda: H.synthesize(qual, _DUMMY_TUNER, (64, 512, "fp16", "fp32"), np.random.default_rng(3),  # noqa: E731
                                room=H.Room(1 << 30, room), out_dt="fp32")
    if drawn is None:
        with pytest.raises(H.KeyTooLargeForClass):
            draw()
        return
    run, oracle, _out = draw()
    with pytest.raises(_Uploaded) as seen:
        run()
    x = seen.value.args[0]
    assert (x.shape, x.dtype) == (drawn, np.dtype(np.float16))
    assert np.asarray(oracle()).size == drawn[0]


@pytest.mark.parametrize(
    "qual,expected_out",
    [
        ("moe_align.count", "counts_ptr"),
        ("moe_align.scan", "base_ptr"),
        ("moe_align.stage2", "expert_ids_ptr"),
        ("moe_align.scatter", "sorted_ids_ptr"),
    ],
)
def test_moe_align_dotted_names_dispatch_and_oracle(qual, expected_out):
    rng = np.random.default_rng(2)
    res = H.synthesize(qual, _DUMMY_TUNER, _SAMPLE_KEYS[qual], rng, values=True, out_dt="fp32")
    assert res is not None
    run, oracle, out_name = res
    assert callable(run) and callable(oracle) and out_name == expected_out
    oracle()
