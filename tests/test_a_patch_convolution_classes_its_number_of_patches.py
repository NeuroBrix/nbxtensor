"""A patch embedding - a convolution whose every image is one patch, read by a kernel of its own size into one position -
counts the patches of the request in its batch. Its key classes them on the profile's `conv_patches` ladder, the multiples of
16 apart, at a count a launch can have. Any other convolution keeps its batch, and so does every convolution where the
profile states no such ladder.

Injections, each seen red: each criterion of the form removed (the rows of the input, either output extent, either kernel
extent, either padding, the groups); the split by 16 removed; the matrix unit's refusal removed, or asked with another count
or other columns; the ladder read from the profile's `default` where it is not stated; the census's key or the wrapper's left
exact; the wrapper's key passed as the true batch; a walk of lengths that forgets the ladder, or that ends every class at
its first length where the profile states none."""
from __future__ import annotations

import ast
import inspect
import pathlib

import pytest
import yaml

import nbxtensor
from nbxtensor import tuning
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.ops import autotune_bucket as B
from nbxtensor.ops import launch_keys as LK

DEVICES = pathlib.Path(nbxtensor.__file__).parent / "backend" / "devices"
VOLTA = DEVICES / "nvidia" / "volta.yml"
F32 = DType.float32


def _census(n, *, hw=(14, 14), k=(14, 14), stride=(14, 14), pad=(0, 0), dil=(1, 1), in_c=3, out_c=1536, groups=1):
    """The key the census writes for a batch of `n`."""
    ((_name, key),) = LK.conv2d_launches(n, in_c, *hw, out_c, *k, *stride, *pad, *dil, groups, F32, F32, None, 1 << 50)
    return key


@pytest.mark.parametrize("patches, top", [
    (1, 1), (15, 15), (16, 16), (17, 17), (33, 34), (255, 255), (256, 256), (257, 271), (272, 272),
    (2049, 2175), (2064, 2176), (2175, 2175), (2176, 2176), (4095, 4095), (4096, 4096),
    (4097, 4159), (4112, 4160), (8191, 8191), (8192, 8192), (8193, 8319), (8208, 8320), (16384, 16384),
    (16385, 17407), (16400, 17408),
])
def test_the_patches_go_to_their_class_on_their_side_of_16(patches, top):
    with tuning.bind_hardware_file(VOLTA):
        key = _census(patches)
        assert key[0] == top and key[1:7] == (3, 14, 14, 1536, 1, 1)
        assert _census(patches, hw=(2, 2), k=(2, 2), stride=(2, 2), in_c=1536, out_c=4096)[0] == top


def test_every_key_is_drawn_at_a_count_that_forms_it():
    with tuning.bind_hardware_file(VOLTA):
        for patches in [*range(1, 1200), *range(4000, 9000, 7), *range(16000, 40000, 101)]:
            key = _census(patches)
            assert key[0] >= patches and (key[0] % 16 == 0) == (patches % 16 == 0)
            assert _census(key[0]) == key


@pytest.mark.parametrize("call", [
    dict(hw=(15, 14), stride=(1, 1)),                       # two positions down
    dict(hw=(14, 15), stride=(1, 1)),                       # two across
    dict(hw=(15, 14)), dict(hw=(14, 15)),                   # one position, but a kernel smaller than its input
    dict(hw=(12, 14), pad=(1, 0)), dict(hw=(14, 12), pad=(0, 1)),
    dict(in_c=4, groups=2),
    dict(hw=(1, 14), k=(1, 14)),                            # one row: a sequence
], ids=str)
def test_any_other_convolution_keeps_its_batch(call):
    with tuning.bind_hardware_file(VOLTA):
        for n in (257, 2049, 2064, 4097):
            assert _census(n, **call)[0] == n


@pytest.mark.parametrize("geometry", [
    dict(pad_h=1), dict(pad_w=1), dict(out_h=2), dict(out_w=2), dict(kh=13), dict(kw=13), dict(groups=2), dict(in_h=1, kh=1),
], ids=str)
def test_each_criterion_of_the_form_is_read_alone(geometry):
    call = dict(n=2049, in_h=14, in_w=14, out_c=64, out_h=1, out_w=1, kh=14, kw=14, pad_h=0, pad_w=0, groups=1, x=F32, w=F32)
    with tuning.bind_hardware_file(VOLTA):
        assert LK.conv_patches_key(**call) == 2175
        assert LK.conv_patches_key(**{**call, **geometry}) == 2049


def test_the_unit_that_takes_the_top_leaves_the_largest_count_below(monkeypatch):
    asked = []

    def unit(x, w, M, N, kh, kw, unit=None):
        asked.append((M, N, kh, kw))
        return ("half",) if M >= 2160 else None
    monkeypatch.setattr(LK, "matrix_unit_conv_operands", unit)
    with tuning.bind_hardware_file(VOLTA):
        assert LK.conv_patches_key(2049, 14, 14, 1536, 1, 1, 14, 14, 0, 0, 1, F32, F32) == 2159
        assert asked[0] == (2175, 1536, 14, 14) and asked[-1] == (2159, 1536, 14, 14)
        assert _census(2064)[0] == 2144 and _census(2144)[0] == 2144       # 2160 and 2176 are taken


M4_PRO = DEVICES / "apple" / "apple_m4_pro.yml"                         # states its own, measured on its chip (2026-12-31)


@pytest.mark.parametrize("path", sorted(p for p in DEVICES.rglob("*.yml") if p not in (VOLTA, M4_PRO)), ids=lambda p: p.stem)
def test_a_profile_that_states_no_ladder_keeps_every_count_and_its_walk_of_lengths(path):
    profile = yaml.safe_load(path.read_text())
    counts = (17, 513, 2049, 4097, 20000)
    assert [B.bucket_of(B.CONV_PATCHES, n, profile) for n in counts] == list(counts)
    if ((profile.get("autotune") or {}).get("buckets") or {}).get("default"):
        assert any(B.class_end(n, profile) > n for n in range(2049, 2100))


def test_the_wrapper_hands_the_kernel_the_census_s_count_beside_the_true_one():
    from nbxtensor._impl.ops import conv2d, conv_wrappers as CW
    (kernel,) = [n for n in ast.parse(pathlib.Path(conv2d.__file__).read_text()).body
                 if isinstance(n, ast.FunctionDef) and n.name == "conv2d_forward_kernel"]
    tree = ast.parse(inspect.getsource(CW))
    (kept,) = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
               and ast.unparse(n.value.func).endswith(".conv_patches_key")]
    assert ast.unparse(kept.targets[0]) == "_n_key"
    assert [ast.unparse(a) for a in kept.value.args] == [
        "N", "in_h", "in_w", "out_c", "out_h", "out_w", "kh", "kw", "pad_h", "pad_w", "groups", "x_c.nbx_dtype",
        "w_c.nbx_dtype"]
    (call,) = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
               and ast.unparse(n.func) == "_launch_with_bias" and ast.unparse(n.args[0]) == "conv2d_forward_kernel"]
    passed = {a.arg: ast.unparse(v) for a, v in zip(kernel.args.args, call.args[2].elts)}
    assert (passed["batch_dim"], passed["batch_dim_key"]) == ("N", "_n_key")
    keys = [ast.literal_eval(k.value) for d in kernel.decorator_list if isinstance(d, ast.Call)
            for k in d.keywords if k.arg == "key"]
    assert keys[0][0] == "batch_dim_key" and "batch_dim" not in keys[0]
