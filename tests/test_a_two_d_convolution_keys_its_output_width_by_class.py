"""A 2-D convolution of `conv2d_forward_kernel` keys its OUTPUT width on the profile's `conv_out_width` ladder, the
multiples of 16 apart from the others (the kernel divides by that width, and the launcher compiles a multiple of 16 to
another program: classed together, the widths of a class lost 85 to 108 % on a V100, 2026-12-24). The key holds a width a
launch can have. A width stride or dilation over 1, a kernel over 3 columns and a depthwise convolution keep their exact
extents, and so does every convolution where the profile states no such ladder.

Injections, each seen red: the split by 16 removed; each of the three exact criteria removed, or moved by one; the input
width left where it was; the matrix unit's refusal removed; a one-row convolution classed on this ladder; the ladder read
from the profile's `default` where it is not stated; the depthwise key classed; the wrapper's key left exact;
the batch or the groups left out of what the unit is asked; the wrapper's two keys swapped, or the output's passed as the
true width."""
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
from nbxtensor.ops import autotune_harness as H
from nbxtensor.ops import launch_keys as LK

DEVICES = pathlib.Path(nbxtensor.__file__).parent / "backend" / "devices"
VOLTA = DEVICES / "nvidia" / "volta.yml"
APPLE = DEVICES / "apple" / "apple_m4_pro.yml"
F32 = DType.float32


def _census(in_w, *, h=64, k=(3, 3), stride=(1, 1), pad=(1, 1), dil=(1, 1), in_c=64, out_c=48, groups=1):
    """The (input, output) widths of the one key the census writes for this convolution, and the key."""
    ((_name, key),) = LK.conv2d_launches(1, in_c, h, in_w, out_c, *k, *stride, *pad, *dil, groups, F32, F32, None, 1 << 40)
    return (key[3], key[6]), key


@pytest.mark.parametrize("width, top", [
    (15, 15), (16, 16), (17, 17), (31, 31), (32, 32), (33, 34), (34, 34),                    # exact to 16, then 1 and 2
    (255, 255), (256, 256), (257, 271), (271, 271), (272, 272), (273, 287),                  # a step of 16
    (513, 543), (528, 544), (543, 543), (544, 544),                                          # of 32: 528 with 544
    (737, 767), (751, 767), (752, 768), (767, 767), (768, 768), (769, 799),
])
def test_the_output_width_goes_to_its_class_on_its_side_of_16(width, top):
    with tuning.bind_hardware_file(VOLTA):
        assert _census(width)[0] == (top, top)                                               # padding 1: as wide in as out
        assert _census(width + 2, pad=(1, 0))[0] == (top + 2, top)                           # none: the input follows
        assert _census(width, k=(3, 1), pad=(1, 0))[0] == (top, top)
        assert _census(width, stride=(2, 1))[0] == (top, top)                                # a height stride is no width one


def test_the_m4_pro_keeps_its_widths_exact_to_512_and_classes_them_as_volta_above():
    with tuning.bind_hardware_file(APPLE):
        assert all(_census(width)[0] == (width, width) for width in range(1, 513))
        above = [_census(width)[0] for width in range(513, 1200)]
        assert _census(737, stride=(1, 2))[0] == (737, 369) and _census(737, k=(3, 5), pad=(1, 2))[0] == (737, 737)
    with tuning.bind_hardware_file(VOLTA):
        assert above == [_census(width)[0] for width in range(513, 1200)]


@pytest.mark.parametrize("call", [
    dict(stride=(1, 2)), dict(stride=(2, 2)), dict(stride=(2, 2), pad=(0, 0)), dict(dil=(1, 2), pad=(1, 2)),
    dict(k=(3, 4)), dict(k=(3, 5), pad=(1, 2)), dict(k=(3, 7), pad=(1, 3)),
], ids=str)
@pytest.mark.parametrize("width", [513, 737, 752])
def test_a_width_stride_a_width_dilation_or_a_wide_kernel_keeps_the_exact_extents(call, width):
    with tuning.bind_hardware_file(VOLTA):
        k, s, p, d = (call.get(n, v)[1] for n, v in (("k", (3, 3)), ("stride", (1, 1)), ("pad", (1, 1)), ("dil", (1, 1))))
        assert _census(width, **call)[0] == (width, (width + 2 * p - d * (k - 1) - 1) // s + 1)


def test_a_depthwise_convolution_keeps_its_exact_extents():
    with tuning.bind_hardware_file(VOLTA):
        for width in (513, 737, 752):
            _widths, key = _census(width, in_c=64, out_c=64, groups=64)
            assert width in key and not {543, 767, 768} & set(key)


def test_a_one_row_convolution_keys_on_its_own_ladder():
    with tuning.bind_hardware_file(VOLTA):
        for width in (449, 737, 752):
            top = int(LK.bucket_of("W", width))
            assert _census(width, h=1, k=(1, 3), pad=(0, 1))[0] == (top, top)
        assert _census(737, h=3, pad=(0, 1))[0] == (767, 767)                                # three rows in, one out: 2-D


def test_every_key_is_drawn_at_a_width_that_forms_it_and_the_height_stays():
    with tuning.bind_hardware_file(VOLTA):
        for width in range(1, 1200):
            widths, key = _census(width)
            assert widths[1] >= width and (widths[1] % 16 == 0) == (width % 16 == 0)
            assert _census(widths[0]) == (widths, key) and key[2] == key[5] == 64
            assert H.conv_widths(key, "fp32", "fp32") == widths


def test_the_unit_that_takes_the_top_leaves_the_widest_width_below(monkeypatch):
    """The matrix unit takes a convolution from a number of output positions up: a class it takes at its top is keyed at
    the widest width the key's own kernel runs."""
    monkeypatch.setattr(LK, "matrix_unit_conv_operands",
                        lambda x, w, M, N, kh, kw, unit=None: ("half",) if M >= 760 * 64 else None)
    with tuning.bind_hardware_file(VOLTA):
        assert _census(737)[0] == (759, 759) and _census(759)[0] == (759, 759)
        assert _census(752)[0] == (752, 752)                                                 # 768 is taken, 752 is not


def test_the_unit_is_asked_with_the_rows_of_the_batch_and_the_columns_of_one_group(monkeypatch):
    asked = []
    monkeypatch.setattr(LK, "matrix_unit_conv_operands",
                        lambda x, w, M, N, kh, kw, unit=None: asked.append((M, N)))
    with tuning.bind_hardware_file(VOLTA):
        assert LK.conv2d_width_key(3, 64, 737, 48, 64, 737, 3, 3, 1, 1, 1, 2, F32, F32) == (767, 767)
    assert asked == [(3 * 64 * 767, 48 // 2)]


@pytest.mark.parametrize("path", sorted(p for p in DEVICES.rglob("*.yml") if p not in (VOLTA, APPLE)), ids=lambda p: p.stem)
def test_a_profile_that_states_no_ladder_keeps_every_extent(path):
    profile = yaml.safe_load(path.read_text())
    assert [B.bucket_of(B.CONV_OUT_WIDTH, w, profile) for w in (17, 513, 737, 752, 4097)] == [17, 513, 737, 752, 4097]


def test_the_wrapper_hands_the_kernel_the_census_s_widths():
    from nbxtensor._impl.ops import conv_wrappers as CW
    calls = {n.func.attr: n for n in ast.walk(ast.parse(inspect.getsource(CW))) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Attribute) and n.func.attr in ("conv2d_width_key", "conv_width_key")}
    assert sorted(calls) == ["conv2d_width_key", "conv_width_key"]                           # the plain one, the depthwise
    assert [ast.unparse(a) for a in calls["conv2d_width_key"].args] == [
        "N", "in_h", "in_w", "out_c", "out_h", "out_w", "kh", "kw", "stride_w", "pad_w", "dil_w", "groups",
        "x_c.nbx_dtype", "w_c.nbx_dtype"]


def test_the_wrapper_passes_the_two_widths_in_the_key_s_places_and_the_true_ones_in_theirs():
    from nbxtensor._impl.ops import conv2d, conv_wrappers as CW
    (kernel,) = [n for n in ast.parse(pathlib.Path(conv2d.__file__).read_text()).body
                 if isinstance(n, ast.FunctionDef) and n.name == "conv2d_forward_kernel"]
    tree = ast.parse(inspect.getsource(CW))
    (call,) = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
               and ast.unparse(n.func) == "_launch_with_bias" and ast.unparse(n.args[0]) == "conv2d_forward_kernel"]
    passed = {a.arg: ast.unparse(v) for a, v in zip(kernel.args.args, call.args[2].elts)}
    assert [passed[n] for n in ("in_width", "out_width", "in_width_key", "out_width_key")] == [
        "in_w", "out_w", "_in_w_key", "_out_w_key"]
    (kept,) = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
               and ast.unparse(n.value.func).endswith(".conv2d_width_key")]
    assert ast.unparse(kept.targets[0]) == "(_in_w_key, _out_w_key)"                         # as the function returns them
