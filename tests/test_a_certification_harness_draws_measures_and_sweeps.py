"""The certification harness (`ops.autotune_harness`) and its references (`ops.oracles.fp64`), moved from the
engine's certifier on 2026-11-12: what each piece promises, on its own.

- `Room` draws a padded-row key at the shortest row of its class where the top does not fit, then at the fewest rows of
  their class, an element-wise class at its floor, and refuses what nothing fits, before a value is drawn.
- `key_operands` names exactly the operands `synthesize` builds: the price a caller reads cannot drift from the draw.
- `LaunchUnderTest.sweep` poisons the output before every candidate: a configuration that writes nothing reads as NaN
  and is excluded, never credited with its predecessor's correct values; a configuration that raises is counted unrun;
  every candidate starts from the caller's state (`restore_value` copied back, `reset_to_zero` zeroed).
- `config_to_dict` / `config_from_dict` round-trip a Triton config; `matmul_oracle` windows rows above the cap.

Injections, each seen red then restored (2026-11-12): `Room.row_shape` returning the top unchanged; `key_operands`
drawing a GEMM at its bucket's top instead of `gemm_rows`; `LaunchUnderTest.sweep` without its `poison()`;
`row_windows` returning the whole product above the cap; `flash_route_heads` stepping its heads by four;
`LaunchUnderTest.launch` without its `_prepare` (2026-11-21); the row floor, its ladder, its order (2026-12-24).
"""
from __future__ import annotations

import numpy as np
import pytest

from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.ops import autotune_harness as H
from nbxtensor.ops import launch_keys as LK
from nbxtensor.ops.autotune_bucket import REDUCE_ROWS, SOFTMAX_ROWS, class_floor
from nbxtensor.ops.oracles import fp64 as F
from nbxtensor import errors as _errors


def test_a_padded_row_key_is_drawn_at_its_shortest_row_where_its_top_does_not_fit():
    room = H.Room(card=1 << 30, usable=(1 << 30) // 2)
    assert room.row_shape(1024, 256, "fp32", "fp32", "softmax") == (1024, 256)          # fits whole
    rows, feat = room.row_shape(100000, 1024, "fp32", "fp32", "softmax")                # 819 MB at the top
    assert feat == H.shortest_row(1024) == 513 and rows == 100000
    with pytest.raises(_errors.KeyTooLargeForClass) as err:
        room.row_shape(1 << 20, 1024, "fp32", "fp32", "softmax")                        # not even the shortest
    assert err.value.card == 1 << 30
    assert H.Room().row_shape(1 << 30, 1024, "fp32", "fp32", "softmax") == (1 << 30, 1024)   # unbounded


def _volta_profile(monkeypatch):
    """Binds the Volta device file as the profile in force: the elements ladder is a row of that file, so the test
    names it instead of reading whichever card the host has. Returns the file's `autotune.buckets.elements` rows."""
    import pathlib
    import yaml
    from nbxtensor._impl.ops import _configs
    import nbxtensor
    path = pathlib.Path(nbxtensor.__file__).parent / "backend" / "devices" / "nvidia" / "volta.yml"
    profile = yaml.safe_load(path.read_text())
    monkeypatch.setattr(_configs, "active_vendor_profile", lambda: profile)
    return profile["autotune"]["buckets"]["elements"]


def test_a_reduced_row_is_priced_with_one_output_value_a_row(monkeypatch):
    """8 rows of the class 2**30 in fp32: 32 GiB at the top, 16 GiB + 32 bytes at the shortest row, 32 bytes out."""
    _volta_profile(monkeypatch)
    room, small, reduced = H.Room(card=32 << 30), H.Room(card=16 << 30), dict(reduced=True, ladder=REDUCE_ROWS)
    assert room.row_shape(8, 1 << 30, "fp32", "fp32", "amax.forward", **reduced) == (8, (1 << 29) + 1)
    assert room.row_shape(8, 1 << 29, "fp32", "fp32", "amax.forward", **reduced) == (8, 1 << 29)         # its top fits
    assert small.row_shape(8, 1 << 30, "fp32", "fp32", "amax.forward", **reduced) == (1, (1 << 29) + 1)  # one row
    with pytest.raises(_errors.KeyTooLargeForClass) as err:                              # rows in no class: exact
        small.row_shape(8, 1 << 30, "fp32", "fp32", "amax.forward", reduced=True)
    assert err.value.asked == 8 * ((1 << 30) + 1) * 4
    with pytest.raises(_errors.KeyTooLargeForClass):                                     # a whole row out: 32 GiB + 64
        room.row_shape(8, 1 << 30, "fp32", "fp32", "softmax.forward")
    assert room.row_shape(8, 1 << 30, "fp32", "fp32", "softmax.forward", ladder=SOFTMAX_ROWS) == (1, (1 << 29) + 1)


def test_the_rows_come_down_to_their_class_floor_only_where_the_shortest_row_does_not_fit(monkeypatch):
    _volta_profile(monkeypatch)
    floor, short = class_floor(SOFTMAX_ROWS, 1 << 20), 513
    assert 1 < floor < 1 << 20
    row_shape = lambda usable: H.Room(card=1 << 40, usable=usable).row_shape(  # noqa: E731
        1 << 20, 1024, "fp32", "fp32", "softmax", ladder=SOFTMAX_ROWS)
    assert row_shape((1 << 20) * 1024 * 8) == (1 << 20, 1024)
    assert row_shape((1 << 20) * 1024 * 8 - 1) == row_shape((1 << 20) * short * 8) == (1 << 20, short)
    assert row_shape((1 << 20) * short * 8 - 1) == row_shape(floor * short * 8) == (floor, short)
    with pytest.raises(_errors.KeyTooLargeForClass) as err:                              # not even the floor
        row_shape(floor * short * 8 - 1)
    assert (err.value.asked, err.value.usable) == ((1 << 20) * 1024 * 8, floor * short * 8 - 1)
    # a row of one element has no shorter one: its rows still come down
    assert H.Room(card=floor * 8).row_shape(1 << 20, 1, "fp32", "fp32", "softmax", ladder=SOFTMAX_ROWS) == (floor, 1)


def _drawn(monkeypatch, qual, key, room):
    """The shape of the first operand `synthesize` draws for `key` in `room`, read before anything is allocated."""
    class _Stop(Exception):
        pass

    def first(rng, shape, dt):
        raise _Stop(tuple(int(n) for n in shape))

    monkeypatch.setattr(H, "spec", first)
    with pytest.raises(_Stop) as stop:
        H.synthesize(qual, None, key, None, room=room, values=False, out_dt=key[-1] if "group" not in qual else "fp32")
    return stop.value.args[0]


F32, F64, F16 = DType.float32, DType.float64, DType.float16

#: One key a family draws by rows: (kernel, the launches of (rows, row length), the rows and the length of a real
#: launch, the card in GiB it is drawn on, the bytes an element of the drawn shape costs, operands and output).
_BY_ROWS = [
    ("amax.forward", lambda r, n: LK.row_reduce_launches("amax", r, n, F32), (1, 1 << 31), 16, 4),
    ("amax.forward", lambda r, n: LK.row_reduce_launches("amax", r, n, F32), (1, 1 << 31), 32, 4),
    ("amax.forward", lambda r, n: LK.row_reduce_launches("amax", r, n, F64), (1, 1 << 29), 16, 8),
    ("sum.forward", lambda r, n: LK.row_reduce_launches("sum", r, n, F32), (3, 1 << 31), 16, 4),
    ("softmax.forward_looped", lambda r, n: LK.softmax_launches(r, n, False, F32, F32), (1, 1 << 30), 16, 8),
    ("layernorm.forward", lambda r, n: LK.layer_norm_launches(r, n, True, True, F32, F32, F32, F32),
     (1, LK.ROW_NORM_MAX_FEAT), 16, 8),
    ("rmsnorm.forward", lambda r, n: LK.rms_norm_launches(r, n, True, F32, F32, F32), (1, LK.ROW_NORM_MAX_FEAT), 16, 8),
    ("rmsnorm.residual_fused", lambda r, n: LK.residual_rms_norm_launches(r, n, True, F16, F32, F32, F32),
     (1, 1 << 30), 16, 14),
    ("groupnorm.forward", lambda r, n: LK.group_norm_launches(1, r, n, r, True, True, F32, F32, F32),
     (1, 1 << 30), 16, 8),
]

_ROW_IDS = [f"{qual}-{per}B-{gib}GiB" for qual, _, _, gib, per in _BY_ROWS]


@pytest.mark.parametrize("qual,launches,real,gib,per", _BY_ROWS, ids=_ROW_IDS)
def test_a_long_row_key_is_drawn_at_its_fewest_rows_and_forms_itself_again(monkeypatch, qual, launches, real, gib, per):
    """The rows a launch puts in a class are drawn at that class's floor on the ladder the launch reads, inside the
    card; a card that holds the class's top draws the top."""
    _volta_profile(monkeypatch)
    ((kernel, key),) = launches(*real)
    assert kernel == qual and key[0] > 1
    card = min(gib << 30, key[0] * (key[1] // 2 + 1) * per - 1)       # a short row's top would fit in the whole card
    rows, feat = _drawn(monkeypatch, qual, key, H.Room(card=card))
    assert (rows, feat) == (1, key[1] // 2 + 1) and rows * feat * per + 8 <= card
    assert launches(rows, feat) == [(kernel, key)]
    assert _drawn(monkeypatch, qual, key, H.Room(card=1 << 50)) == _drawn(monkeypatch, qual, key, H.Room()) == key[:2]
    with pytest.raises(_errors.KeyTooLargeForClass):
        H.synthesize(qual, None, key, None, room=H.Room(card=min(1 << 20, feat * per - 1)), values=False,
                     out_dt=key[-1] if "group" not in qual else "fp32")


def test_a_row_no_program_holds_leaves_the_layer_and_rms_norm_kernels():
    """Past `ROW_NORM_MAX_FEAT` the layer norm launches the group norm of one group whose channels are the row; the
    RMS norm sums its squares in chunks and launches element-wise classes alone."""
    top = LK.ROW_NORM_MAX_FEAT
    assert LK.layer_norm_launches(3, top, True, True, F32, F32, F32, F32)[0][0] == "layernorm.forward"
    assert LK.layer_norm_launches(3, top + 1, True, True, F32, F32, F32, F32) == LK.group_norm_launches(
        3, top + 1, 1, 1, True, True, F32, F32, F32)
    assert LK.rms_norm_launches(3, top, True, F32, F32, F32)[0][0] == "rmsnorm.forward"
    long = LK.rms_norm_launches(3, top + 1, True, F32, F32, F32)
    assert long == LK.elementwise_launches(3) + LK.elementwise_launches(3 * (top + 1))
    assert LK.rms_norm_launches(1, top + 1, True, F32, DType.float16, F32) == list(dict.fromkeys(
        LK.elementwise_launches(1) + LK.elementwise_launches(top + 1))), "a class is named once"
    assert LK.rms_norm_launches(0, top + 1, True, F32, F32, F32) == []


def test_the_long_fp64_key_keeps_its_top_on_the_card_that_holds_it(monkeypatch):
    """Its class's top asks a little over 16 GiB at its shortest row: the 32 GiB card holds it."""
    _volta_profile(monkeypatch)
    ((qual, key),) = LK.row_reduce_launches("amax", 1, 1 << 29, F64)
    rows, feat = _drawn(monkeypatch, qual, key, H.Room(card=32 << 30))
    assert rows == key[0] == 8 and LK.row_reduce_launches("amax", rows, feat, F64) == [(qual, key)]


@pytest.mark.parametrize("qual,launches,real,gib,per", _BY_ROWS, ids=_ROW_IDS)
def test_a_row_class_is_lowered_on_the_ladder_its_launch_reads(monkeypatch, qual, launches, real, gib, per):
    """Past the first rows the ladders part (Volta: 4 steps an octave for the reductions, 2 for the layer norm, the
    `M` steps for the group norm): the floor of one is another class of the other."""
    _volta_profile(monkeypatch)
    ((kernel, key),) = launches(1000, 1024)
    price = lambda r: r * (key[1] // 2 + 1) * per  # noqa: E731
    rows, feat = _drawn(monkeypatch, kernel, key, H.Room(card=price(key[0]) - 1))
    assert feat == 513 and rows < key[0] and launches(rows, feat) == [(kernel, key)]
    assert launches(rows - 1, feat) != [(kernel, key)]                                   # the fewest


def test_an_elementwise_class_is_drawn_at_its_floor_and_an_operand_set_over_the_share_is_refused(monkeypatch):
    rows = _volta_profile(monkeypatch)
    room = H.Room(card=1 << 30, usable=1 << 29)                       # 512 MiB: 64 Mi elements in and out
    assert room.ew_count(1 << 24, "fp32", "ew") == 1 << 24
    top = rows[-1]["step"]                  # the open row of volta.yml's elements ladder (68719476736): the class's label
    assert rows[-1]["up_to"] is None
    assert room.ew_count(top, "fp32", "ew") == class_floor("elements", top) < 1 << 26
    with pytest.raises(_errors.KeyTooLargeForClass):
        H.Room(card=1 << 20, usable=1 << 19).ew_count(top, "fp32", "ew")   # not even its floor
    room = H.Room(card=1 << 20, usable=1 << 19)
    room.refuse([((256, 256), "fp32")], "mm")                                            # 256 KiB of a 512 KiB share
    with pytest.raises(_errors.KeyTooLargeForClass) as err:
        room.refuse([((256, 256), "fp32"), ((256, 256), "fp32"), ((1,), "fp32")], "mm")
    assert err.value.usable == 1 << 19 and err.value.asked == 2 * 256 * 256 * 4 + 4


class _Tuner:
    arg_names = ["a_ptr", "b_ptr", "c_ptr", "M", "N", "K"]


def test_the_operands_priced_are_the_operands_drawn(monkeypatch):
    from nbxtensor.ops import autotune_certified as C
    from nbxtensor.ops import launch_keys as LK
    monkeypatch.setattr(C, "output_dtype", lambda tuner, key: "fp32")
    # the representative row count, not the bucket's top (the matrix unit may take the top on some cards)
    monkeypatch.setattr(LK, "gemm_row_representative", lambda bucket, a, b, unit_keyed: bucket - 1)
    key = (64, 48, 40, False, False, "fp32", "fp32", "fp32")
    ops = H.key_operands("matmul", _Tuner(), key)
    M = H.gemm_rows(key, ["fp32"] * 3, unit_keyed=True)
    assert M == 63 and ops["family"] == "mm" and ops["inputs"] == [("a", (M, 40), "fp32"), ("b", (40, 48), "fp32")]
    assert ops["out"] == ((M, 48), "fp32")
    assert H.key_operands("nothing.unknown", _Tuner(), key) is None


class _Cfg:
    def __init__(self, mode):
        self.kwargs, self.num_warps, self.num_stages, self.num_ctas, self.maxnreg = {"MODE": mode}, 4, 1, 1, None

    def all_kwargs(self):
        return {"MODE": self.kwargs["MODE"]}


class _Fn:
    compiles_nothing = True              # runs on the host: no Triton kernel to compile

    def __init__(self, good):
        self.good = good

    def run(self, a, out, MODE):
        if MODE == "raise":
            raise RuntimeError("the backend refuses this configuration")
        if MODE == "good":
            out.copy_(self.good)
        elif MODE == "wrong":
            out.copy_(self.good * 2.0)
        # "lazy": writes nothing at all


def test_every_candidate_runs_on_a_poisoned_output():
    from nbxtensor.tensor import Tensor
    want = np.arange(1, 65, dtype=np.float32).reshape(8, 8)
    good = Tensor.from_numpy(want)
    out = Tensor.from_numpy(np.zeros((8, 8), dtype=np.float32))
    tuner = type("T", (), {"arg_names": ["a", "out"], "fn": _Fn(good)})()
    launch = H.LaunchUnderTest(tuner, (good, out), {}, "out", "test")
    cfgs = [_Cfg("good"), _Cfg("lazy"), _Cfg("wrong"), _Cfg("raise")]
    accepted, excluded, unrun = launch.sweep(cfgs, want.astype(np.float64), 1e-6)
    assert [c.kwargs["MODE"] for c, _dev, _s in accepted] == ["good"]
    assert [e["config"]["kwargs"]["MODE"] for e in excluded] == ["lazy", "wrong"]
    assert excluded[0]["deviation"] == float("inf")                # NaN where the lazy one wrote nothing
    assert [u["config"]["kwargs"]["MODE"] for u in unrun] == ["raise"]
    launch.final(cfgs[0])
    assert np.array_equal(F.host_values(out), want)


class _OverwritesItsInput:
    """A kernel that reads `a` into `out`, then writes over `a` (the chunked gated delta rule's state kernel and its
    `u_ptr`, declared `restore_value`)."""
    compiles_nothing = True              # runs on the host: no Triton kernel to compile

    def __init__(self, other):
        self.other = other

    def run(self, a, out, MODE):
        out.copy_(a)
        a.copy_(self.other)


class _Accumulates:
    """A kernel that adds one into `acc` and writes the sum to `out` (an atomic accumulator, `reset_to_zero`)."""
    compiles_nothing = True              # runs on the host: no Triton kernel to compile

    def run(self, acc, out, MODE):
        from nbxtensor.tensor import Tensor
        acc.copy_(Tensor.from_numpy(F.host_values(acc).astype(np.float32) + 1.0))
        out.copy_(acc)


def test_every_candidate_starts_from_the_state_the_caller_gave():
    """`restore_value` copied back and `reset_to_zero` zeroed before every run, as Triton's sweep does (qa on the gated
    delta rule's cold call, 2026-11-19: the harness launched bare, so the second candidate read the first one's
    output). Injection: `LaunchUnderTest.launch` without its `_prepare` - the second candidate is excluded, red."""
    from nbxtensor.tensor import Tensor
    want = np.arange(1, 65, dtype=np.float32).reshape(8, 8)
    a = Tensor.from_numpy(want)
    out = Tensor.from_numpy(np.zeros((8, 8), dtype=np.float32))
    tuner = type("T", (), {"arg_names": ["a", "out"], "restore_value": ["a"],
                           "fn": _OverwritesItsInput(Tensor.from_numpy(want * -3.0))})()
    launch = H.LaunchUnderTest(tuner, (a, out), {}, "out", "test")
    accepted, excluded, unrun = launch.sweep([_Cfg("first"), _Cfg("second")], want.astype(np.float64), 1e-6)
    assert [c.kwargs["MODE"] for c, _d, _s in accepted] == ["first", "second"], excluded
    launch.final(_Cfg("first"))
    assert np.array_equal(F.host_values(out), want)

    acc = Tensor.from_numpy(np.full((8, 8), 5.0, dtype=np.float32))
    out2 = Tensor.from_numpy(np.zeros((8, 8), dtype=np.float32))
    tuner2 = type("T", (), {"arg_names": ["acc", "out"], "reset_to_zero": ["acc"], "fn": _Accumulates()})()
    launch2 = H.LaunchUnderTest(tuner2, (acc, out2), {}, "out", "test")
    accepted, excluded, unrun = launch2.sweep([_Cfg("first"), _Cfg("second")], np.ones((8, 8)), 1e-6)
    assert [c.kwargs["MODE"] for c, _d, _s in accepted] == ["first", "second"], excluded


def test_a_restore_naming_no_argument_of_the_launch_is_refused_by_name():
    from nbxtensor.tensor import Tensor
    t = Tensor.from_numpy(np.zeros((2, 2), dtype=np.float32))
    tuner = type("T", (), {"arg_names": ["a", "out"], "restore_value": ["u_ptr"], "fn": None})()
    with pytest.raises(RuntimeError, match="restore_value names \\['u_ptr'\\]"):
        H.LaunchUnderTest(tuner, (t, t), {}, "out", "test")


def test_a_configuration_round_trips_through_its_record():
    pytest.importorskip("triton")
    import triton
    cfg = triton.Config({"BLOCK_M": 64}, num_warps=8, num_stages=2)
    back = H.stored_config(H.config_dict(cfg))
    assert H.config_dict(back) == H.config_dict(cfg) and back.kwargs == {"BLOCK_M": 64}


def test_a_product_above_the_cap_is_referenced_on_its_first_middle_and_last_rows(monkeypatch):
    rng = np.random.default_rng(3)
    a, b = H.draw(rng, (90, 16), "fp32"), H.draw(rng, (16, 8), "fp32")
    whole = F.f64(a) @ F.f64(b)
    monkeypatch.setattr(F, "ORACLE_MAX_MACS", 3 * 10 * 16 * 8)
    ref = F.matmul_oracle(a, b)()
    assert isinstance(ref, F.RowWindowedOracle)
    assert [w for w, _ in ref.blocks] == [(0, 10), (40, 50), (80, 90)]
    assert F.oracle_deviation(whole, ref) <= 1e-12                   # a slice's BLAS path: round-off only
    assert F.oracle_deviation(whole + 1.0, ref) > 1e-3


def test_a_flash_key_is_drawn_at_the_fewest_heads_that_take_the_flash(monkeypatch):
    from nbxtensor._impl.ops import attention_wrappers as AW
    from nbxtensor.ops import launch_keys as LK
    calls = []

    def route(batch, heads, *a, **k):
        calls.append(heads)
        return ("flash" if heads >= 16 else "math", None)
    monkeypatch.setattr(LK, "sdpa_route", route)
    assert AW.flash_route_heads(4096, 4096, 64, "fp16", "fp16", "fp16") == 16
    assert calls == [1, 2, 4, 8, 16]


def test_a_matmul_of_vectors_is_routed_and_keyed_as_the_matrices_they_stand_for():
    """The convention of `nbxtensor.matmul`: a vector on the left is one row, a vector beside a stack one column."""
    routes = {(1, 1): "dot", (1, 2): "mm", (2, 1): "mv", (2, 2): "mm", (1, 3): "general", (3, 1): "batched",
              (4, 1): "batched", (1, 4): "general", (3, 3): "bmm", (3, 2): "batched", (2, 3): "general"}
    assert {ranks: LK.matmul_route(*ranks) for ranks in routes} == routes
    for ranks in ((0, 2), (2, 0), (0, 0), (0, 1), (1, 0)):
        with pytest.raises(ValueError):
            LK.matmul_route(*ranks)
    flags = (True, False)
    assert LK.matmul_launches((9,), (9,), F32, F32, *flags) == []
    for one, two in ((((9,), (9, 5)), ((1, 9), (9, 5))), (((9,), (2, 9, 5)), ((1, 9), (2, 9, 5))),
                     (((2, 7, 9), (9,)), ((2, 7, 9), (9, 1)))):
        keys = LK.matmul_launches(*one, F32, F32, *flags)
        assert keys and keys == LK.matmul_launches(*two, F32, F32, *flags)
