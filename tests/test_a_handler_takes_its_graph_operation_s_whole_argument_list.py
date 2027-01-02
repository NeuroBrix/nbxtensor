"""A handler registered under a graph operation's name takes that operation's whole argument list, at its positions.

A graph writes every argument of its operations. A handler that takes fewer refuses the call; one that reads a position
under another meaning computes something else without a word: `aten::conv2d`'s seventh argument is `groups`, and the
handler it shared with `aten::convolution` read it as `transposed`.

`aten_schemas.txt` holds the argument names of every overload ATen dispatches under a name of the library's table (its
overload after the dot; the keyword-only ones after `|`). EVERY handler of the table is held to EVERY overload of its
operation: no list of operations is kept here. A position may be read under a parameter that names it otherwise
(`SYNONYMS`, or `NAMED` for one operation's own word) and under nothing else. `ANOTHER_LIST` holds the overloads that
do not fit their handler's parameters and are told apart by value: each has a cell below that computes or refuses it. And a parameter that is there but that no line of the handler reads drops its value just as
silently: each one is read, or is listed as without effect on the result.

`OWN` is the library's own operations: no graph operation carries those names. Of the operations the containers write,
three have no handler in the table and none here: `aten::nonzero`, `aten::polar`, `aten::histc`. `aten::multiply` and
`aten::_grouped_mm` are the application's to resolve before it asks.

The byte and value cells need a card.

Run: python -m pytest tests/test_a_handler_takes_its_graph_operation_s_whole_argument_list.py
The names are read from the operator list PyTorch publishes as text, `aten/src/ATen/native/native_functions.yaml` of its
release: PyTorch itself is never imported. Rewrite them after an upgrade, then write the printed digest in
`SCHEMAS_SHA256`: python tests/test_a_handler_takes_its_graph_operation_s_whole_argument_list.py native_functions.yaml
"""
import ast
import dis
import hashlib
import inspect
import os
import re
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

import nbxtensor
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.tensor import Tensor
from nbxtensor.tuning import resolve_op

SCHEMAS = Path(__file__).with_name("aten_schemas.txt")
#: the digest of the names read from the operator list of PyTorch 2.14.0
SCHEMAS_SHA256 = "96a9a345309403b609e71f6a793b841d17357606ca72bf9f3ebd6cbed9f4e8ed"

#: the operations no graph names: the library's fused, sampling and tiled ones, and its short names of a cast
OWN = set("""_scaled_dot_product_attention addmm_epilogue apply_token_bitmask bfloat16 bmm_epilogue conv_depthwise2d
depthwise_conv2d float fold fused_moe gated_delta_rule group_norm_apply group_norm_from_sums
group_norm_partial_sums group_norm_statistics half int interpolate long
mm_epilogue normalize outside_nucleus penalize_repeats pool_hidden rope_fused swiglu_fused tiled_conv2d
tiled_upsample_conv2d""".split())

#: an argument's name in a schema, and the parameter names that say the same thing
SYNONYMS = {"self": "x a input", "input": "x input_", "other": "b y", "mat1": "a", "mat2": "b", "min": "min_val",
            "max": "max_val", "pad": "pad_list", "padding": "pad_list", "query": "q", "key": "k", "value": "v src",
            "split_size": "size", "sizes": "split_sizes", "source": "src"}
#: one operation's own word for a position
NAMED = {("addmm", "self"): "bias", ("mv", "self"): "mat", ("where", "condition"): "cond", ("where", "self"): "x",
         ("where", "other"): "y", ("grid_sampler_2d", "input"): "inp", ("dot", "tensor"): "y",
         ("movedim", "destination"): "dst", ("native_group_norm", "group"): "num_groups",
         ("cudnn_batch_norm", "exponential_average_factor"): "momentum", ("cudnn_batch_norm", "epsilon"): "eps",
         ("isin", "element"): "elements", ("isin", "test_element"): "test_elements", ("scalar_tensor", "s"): "value",
         ("arange", "start"): "start_or_end", ("arange", "end"): "start_or_end end",
         ("uniform", "from"): "low", ("uniform", "to"): "high", ("std", "unbiased"): "correction",
         ("var", "unbiased"): "correction", ("tensor_split", "indices"): "sections",
         ("tensor_split", "tensor_indices_or_sections"): "sections"}
#: read by value, not by place: the overload, and the cell of this file that calls it
ANOTHER_LIST = {
    "_scaled_dot_product_flash_attention.quantized": "refused", "lstm.data": "refused", "view.dtype": "refused",
    "max.other": "computed", "min.other": "computed", "std": "computed", "var": "computed",
    "rms_norm": "computed",
    "_upsample_nearest_exact1d.vec": "computed", "_upsample_nearest_exact2d.vec": "computed",
    "upsample_bilinear2d.vec": "computed", "upsample_linear1d.vec": "computed", "upsample_nearest1d.vec": "computed",
    "upsample_nearest2d.vec": "computed", "upsample_nearest3d.vec": "computed"}
#: a catch-all may stand for these alone: the one list an operation is variadic over
VARIADIC = {"size", "tensors", "repeats", "self"}
#: ... and for the whole list of these, which route by value; each has a value cell below
ROUTED = {"normal", "repeat_interleave", "stft", "to"}
#: keywords whose value changes where or how a result is laid out, never what it holds
PLACEMENT = {"layout", "pin_memory", "memory_format", "non_blocking"}
#: a legal value of these leaves the result as it is: the training side, a choice of kernel, an order always given, a
#: size the input already says
WITHOUT_EFFECT = {"scale_grad_by_freq", "sparse", "padding_idx", "sparse_grad", "implicit", "cudnn_enabled", "cudnn_enable",
                  "compute_log_sumexp", "return_debug_mask", "sorted", "stable", "N", "C", "HxW", "enable_gqa"}


def _overloads(listing, ours):
    """{overload: (its positional names, its keyword-only names)} of the operations `ours`, from the text of PyTorch's
    operator list. An overload that writes into an `out` argument, or that names its dimensions, is no graph's; the
    functional form PyTorch generates from an in-place operation (`autogen`) takes the in-place one's list."""
    found = {}
    for entry in re.split(r"^- func: ", listing, flags=re.M)[1:]:
        overload, listed = re.match(r"([\w.]+)\((.*)\) -> ", entry).groups()
        generated = re.search(r"^  autogen: (.*)$", entry, re.M)
        positional, _, keywords = f", {listed},".partition(", *,")
        if "Dimname" in listed:
            continue
        names = tuple(re.findall(r" (\w+)(?:=(?:\[[^\]]*\]|[^,\[]*))?(?=,)", part) for part in (positional + ",", keywords))
        for said in (overload, *(generated.group(1).split(", ") if generated else ())):
            name, _, kind = said.partition(".")
            writes = "!)" in keywords or kind.split("_")[-1] == "out"
            if name in ours and not writes and not ("generator" in kind and "Generator" in listed):
                found[said] = names
    return found


def _written(found):
    return "".join(f"{op}: {' '.join(pos)}{' | ' + ' '.join(kw) if kw else ''}\n" for op, (pos, kw) in sorted(found.items()))


def _rows():
    for line in SCHEMAS.read_text().splitlines():
        op, _, listed = line.partition(": ")
        positional, _, keywords = listed.partition(" | ")
        yield op, positional.split(), keywords.split()


ROWS = list(_rows()) if __name__ != "__main__" else []


def _says(op, name):
    return {name, *SYNONYMS.get(name, "").split(), *NAMED.get((op, name), "").split()}


def misread(op, handler, positional, keywords):
    """What `handler` does not read of an overload of `op`, or reads under another meaning: [] when it takes it whole."""
    params = list(inspect.signature(handler).parameters.values())
    placed = [p.name for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    catch_all = any(p.kind is p.VAR_POSITIONAL for p in params)
    swallows = any(p.kind is p.VAR_KEYWORD for p in params)
    wrong = []
    for at, name in enumerate(positional):
        if at < len(placed):
            if placed[at] not in _says(op, name):
                wrong.append(f"{name} is read as {placed[at]}")
        elif not catch_all or not (op in ROUTED or name in VARIADIC):
            wrong.append(f"{name} has no place")
    source = inspect.getsource(handler) if swallows else ""
    for name in keywords:
        named = {p.name for p in params if p.kind in (p.KEYWORD_ONLY, p.POSITIONAL_OR_KEYWORD)} - set(placed[:len(positional)])
        if not _says(op, name) & named and not (swallows and (name in PLACEMENT or f"'{name}'" in source or f'"{name}"' in source)):
            wrong.append(f"{name} is dropped" if swallows else f"{name} is not taken")
    return wrong


@pytest.mark.parametrize("op, positional, keywords", [r for r in ROWS if r[0] not in ANOTHER_LIST],
                         ids=[r[0] for r in ROWS if r[0] not in ANOTHER_LIST])
def test_each_argument_is_read_under_its_own_name(op, positional, keywords):
    name = op.partition(".")[0]
    assert misread(name, resolve_op(name), positional, keywords) == []


def test_every_handler_is_held_to_a_schema_or_is_the_library_s_own():
    from nbxtensor._impl.ops.dispatch import list_kernels
    with_schema = {op.partition(".")[0] for op, _, _ in ROWS}
    assert set(list_kernels()) == with_schema | OWN and not with_schema & OWN


def test_an_overload_told_apart_by_value_does_not_fit_and_exists():
    rows = {op: (positional, keywords) for op, positional, keywords in ROWS}
    for op in ANOTHER_LIST:
        name = op.partition(".")[0]
        assert misread(name, resolve_op(name), *rows[op]) != [], f"{op} fits its handler: hold it to its schema"


#: entries of PyTorch 2.14.0's operator list, one of each form it writes: a default that is a list, keyword-only
#: arguments, an `out` overload, a generated functional form, named dimensions
LISTING = """\
- func: conv2d(Tensor input, Tensor weight, Tensor? bias=None, SymInt[2] stride=1, SymInt[2] padding=0, SymInt[2] dilation=1, SymInt groups=1) -> Tensor
- func: uniform_(Tensor(a!) self, float from=0, float to=1, *, Generator? generator=None) -> Tensor(a!)
  device_check: NoCheck   # TensorIterator
  autogen: uniform, uniform.out
- func: std.correction(Tensor self, int[1]? dim=None, *, Scalar? correction=None, bool keepdim=False) -> Tensor
- func: std.names_dim(Tensor self, Dimname[1] dim, bool unbiased=True, bool keepdim=False) -> Tensor
- func: max.dim_max(Tensor self, int dim, bool keepdim=False, *, Tensor(a!) max, Tensor(b!) max_values) -> (Tensor(a!) values, Tensor(b!) indices)
- func: addmm(Tensor self, Tensor mat1, Tensor mat2, *, Scalar beta=1, Scalar alpha=1) -> Tensor
"""


def test_the_names_are_torch_s():
    """The file is the text read from PyTorch's published operator list, to the byte; and the reader of that list gives
    its rows back from the entries above."""
    text = SCHEMAS.read_text()
    assert hashlib.sha256(text.encode()).hexdigest() == SCHEMAS_SHA256
    assert _written({op: (positional, keywords) for op, positional, keywords in ROWS}) == text
    read = _overloads(LISTING, {"conv2d", "uniform", "std", "max", "addmm"})
    assert sorted(read) == ["addmm", "conv2d", "std.correction", "uniform"]
    assert set(_written(read).splitlines()) <= set(text.splitlines())


def unread(handler):
    """The parameters `handler`'s own body never reads."""
    if handler.__name__ == "<lambda>":
        code = handler.__code__
        params = code.co_varnames[:code.co_argcount + code.co_kwonlyargcount]
        # from Python 3.13 one instruction may read two names: its argval is then the pair
        named = [i.argval if isinstance(i.argval, tuple) else (i.argval,) for i in dis.get_instructions(code)]
        read = {name for pair in named for name in pair} | set(code.co_cellvars)
    else:
        params = inspect.signature(handler).parameters
        body = ast.parse(textwrap.dedent(inspect.getsource(handler))).body[0].body
        read = {n.id for line in body for n in ast.walk(line) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    return [name for name in params if name not in read]


def _handlers():
    from nbxtensor._impl.ops.dispatch import list_kernels
    return sorted(list_kernels())


def test_every_parameter_a_handler_takes_is_read_by_its_body():
    dropped = {op: names for op in _handlers()
               if (names := [n for n in unread(resolve_op(op)) if n not in PLACEMENT | WITHOUT_EFFECT])}
    assert dropped == {}


def test_what_has_no_effect_is_only_what_some_handler_leaves_unread():
    assert WITHOUT_EFFECT <= {n for op in _handlers() for n in unread(resolve_op(op))}


@pytest.mark.parametrize("op, args, kwargs, named", [
    ("tiled_upsample_conv2d", (None, None, None, 1, 0, 1, True, 0, 1, 2), {}, "transposed"),
    ("lstm", (None, [], [], True, 2, 0.5, True), {}, "dropout"),
    ("elu", (None, 1.0, 1.5, 1.0), {}, "scale"),
    ("elu", (None, 1.0, 1.0, 1.5), {}, "input_scale"),
    ("stft", (None, 16, 4, 16, None, False, None, False, None), {}, "return_complex"),
    ("stft", (None, 16, 4, 16, None, False, None, True, True), {}, "align_to_window"),
    ("istft", (None, 16, 4, 16, None, True, False, None, None, True), {}, "return_complex"),
    ("istft", (None, 16, 4, 16, None, True, False, False, None, False), {}, "onesided"),
    ("_scaled_dot_product_flash_attention", (None, None, None, 0.1, 0.1, 0.1, 0.0, True, False), {}, "q_descale"),
    ("view", (None, DType.float32), {}, "dtype"),
    ("view", (None, "torch.float32"), {}, "dtype"),
    ("where", (None,), {}, "self"),
    ("where", (None, 1.0, 0.0), {}, "self"),
    ("round", (None,), {"decimals": 2}, "decimals"),
    ("scatter", (None, 0, None, 1.0), {"reduce": "add"}, "reduce"),
    ("is_contiguous", (None, "torch.channels_last"), {}, "memory_format"),
    ("rand", ([2],), {"generator": "g"}, "generator"),
    ("randn", ([2],), {"generator": "g"}, "generator"),
    ("rand_like", (None,), {"generator": "g"}, "generator"),
    ("randn_like", (None,), {"generator": "g"}, "generator"),
    ("normal", (0.0, 1.0, [2]), {"generator": "g"}, "generator"),
    ("uniform", (None, 0.0, 1.0), {"generator": "g"}, "generator"),
    ("bernoulli", (None,), {"generator": "g"}, "generator"),
    ("multinomial", (None, 1), {"generator": "g"}, "generator"),
])
def test_a_value_the_kernel_does_not_compute_is_refused_by_name(op, args, kwargs, named):
    with pytest.raises(ValueError, match="ZERO FALLBACK") as refused:
        resolve_op(op)(*args, **kwargs)
    assert f"aten::{op}'s {named} is" in str(refused.value)


@pytest.mark.parametrize("op, args, kwargs, read", [
    ("_scaled_dot_product_flash_attention", (0.0, True, False), {"scale": 0.5}, (None, True, 0.5)),
    ("_scaled_dot_product_flash_attention", (0.0,), {}, (None, False, None)),
    ("_scaled_dot_product_flash_attention_for_cpu", (0.0, True), {"attn_mask": "m", "scale": 0.5}, ("m", True, 0.5)),
    ("_scaled_dot_product_efficient_attention", ("m", False, 0.0, True), {"scale": 0.5}, ("m", True, 0.5)),
    ("_scaled_dot_product_efficient_attention", (None, False), {}, (None, False, None)),
    ("_scaled_dot_product_cudnn_attention", ("m", False, 0.0, True, False), {}, ("m", True, None)),
])
def test_each_fused_attention_reads_its_mask_its_causality_and_its_scale(monkeypatch, op, args, kwargs, read):
    from nbxtensor._impl.ops import attention_wrappers as attention
    seen = {}
    monkeypatch.setattr(attention, "scaled_dot_product_attention_wrapper",
                        lambda q, k, v, **given: seen.update(given, qkv=(q, k, v)) or "out")
    assert resolve_op(op)("q", "k", "v", *args, k_pre_transposed=True, contract_half=True, **kwargs) == "out"
    assert (seen["attn_mask"], seen["is_causal"], seen["scale"]) == read
    assert (seen["qkv"], seen["dropout_p"], seen["k_pre_transposed"], seen["contract_half"]) == (
        ("q", "k", "v"), 0.0, True, True)


card = pytest.mark.skipif(os.environ.get("CUDA_VISIBLE_DEVICES", None) == "", reason="needs a device")
R = np.random.default_rng(3)


def _f(*shape):
    return R.standard_normal(shape).astype(np.float32)


X, IDS = _f(2, 4, 12), np.array([[0, 2], [1, 0]], np.int64)
IMG, SIG, WIN = _f(1, 4, 8, 8), _f(1, 64), np.hanning(17)[:16].astype(np.float32)
LIKE = {"dtype": None, "layout": None, "device": None, "memory_format": None}

#: op, its arrays, the arguments after them (short form), then the same call written in full
SAME = [
    ("expand", [X[:, :1]], ([2, 4, 12],), {}, ([2, 4, 12],), {"implicit": False}),
    ("linalg_vector_norm", [X], (2.0, [1], True), {}, (2.0, [1], True), {"dtype": None}),
    ("elu", [X], (1.0,), {}, (1.0, 1, 1), {}),
    ("rsub", [X], (384,), {}, (384, 1), {}),
    ("embedding", [X[0], IDS], (), {}, (-1, False, False), {}),
    ("gather", [X[0], IDS], (), {}, (), {"sparse_grad": False}),
    ("conv2d", [IMG, _f(3, 4, 3, 3)], (None, [1, 1], [1, 1]), {}, (None, [1, 1], [1, 1], [1, 1], 1), {}),
    ("conv1d", [X, _f(3, 4, 3)], (), {}, (None, [1], [0], [1], 1), {}),
    ("conv_transpose1d", [X, _f(4, 3, 4)], (None, [2], [1]), {}, (None, [2], [1], [0], 1, [1]), {}),
    ("pad", [X], ([1, 2],), {}, ([1, 2], "constant", None), {}),
    ("softmax", [X], (-1,), {}, (-1, None), {}),
    ("add", [X, X], (), {}, (), {"alpha": 1}),
    ("sub", [X, X[::-1]], (), {}, (), {"alpha": 1}),
    ("addmm", [_f(7), _f(5, 6), _f(6, 7)], (), {}, (), {"alpha": 1, "beta": 1}),
    ("sum", [X], ([1], True), {}, ([1], True), {"dtype": None}),
    ("mean", [X], ([1], True), {}, ([1], True), {"dtype": None}),
    ("cumsum", [X], (1,), {}, (1,), {"dtype": None}),
    ("contiguous", [X], (), {}, (), {"memory_format": "torch.contiguous_format"}),
    ("clone", [X], (), {}, (), {"memory_format": None}),
    ("ones_like", [X], (), {}, (), LIKE),
    ("zeros_like", [X], (), {}, (), LIKE),
    ("_to_copy", [X], (), {"dtype": DType.float16}, (), {**LIKE, "dtype": DType.float16, "pin_memory": None,
                                                         "non_blocking": False}),
    ("to", [X], (DType.float16,), {}, (DType.float16, False, False, None), {}),
    ("std", [X], ([1],), {}, ([1], True, False), {}),
    ("sort", [X[0, 0]], (), {}, (-1, False), {}),
    ("layer_norm", [X], ([12],), {}, ([12], None, None, 1e-05, True), {}),
    ("avg_pool1d", [X], ([2], [2], [0], False), {}, ([2], [2], [0], False, True), {}),
    ("slice", [X], (1, 0, 2), {}, (1, 0, 2, 1), {}),
    ("scaled_dot_product_attention", [_f(1, 2, 5, 8), _f(1, 2, 5, 8), _f(1, 2, 5, 8)], (), {}, (None, 0.0, False),
     {"scale": None, "enable_gqa": False}),
]


def _run(op, arrays, args, kwargs):
    given = [Tensor.from_numpy(np.ascontiguousarray(a)) for a in arrays]
    if op == "gather":
        given.insert(1, 1)
    return resolve_op(op)(*given, *args, **kwargs)


def _numpy(out):
    return [np.asarray(o.contiguous().numpy()) for o in (out if isinstance(out, (tuple, list)) else [out])]


@card
@pytest.mark.parametrize("op, arrays, short, short_kw, written, written_kw", SAME, ids=[row[0] for row in SAME])
def test_the_written_call_gives_the_short_call_s_bytes(op, arrays, short, short_kw, written, written_kw):
    a, b = _numpy(_run(op, arrays, short, short_kw)), _numpy(_run(op, arrays, written, written_kw))
    assert [(x.shape, x.dtype, x.tobytes()) for x in a] == [(y.shape, y.dtype, y.tobytes()) for y in b]


@card
def test_an_argument_that_changes_the_value_is_computed():
    (doubled,) = _numpy(_run("rsub", [X], (3.0, 2), {}))
    assert np.allclose(doubled, 3.0 - 2 * X, atol=1e-6)
    half = Tensor.from_numpy(X).to(DType.float16)
    norm = resolve_op("linalg_vector_norm")(half, 2.0, [1], False, dtype="torch.float32")
    assert norm.nbx_dtype == DType.float32
    assert np.allclose(norm.numpy(), np.sqrt((X.astype(np.float16).astype(np.float32) ** 2).sum(1)), rtol=1e-5)
    for op, args in (("softmax", (-1, "torch.float32")), ("_safe_softmax", (-1, DType.float32)), ("_softmax", (-1, True))):
        soft = resolve_op(op)(half, *args)
        want = np.exp(X.astype(np.float16).astype(np.float64))
        assert soft.nbx_dtype == DType.float32
        assert np.allclose(soft.numpy(), want / want.sum(-1, keepdims=True), rtol=1e-5)
        across = resolve_op(op)(half, 0, *args[1:]).numpy()
        assert np.allclose(across, want / want.sum(0, keepdims=True), rtol=1e-5)
    each = _f(4, 1, 1, 1)
    (grouped,) = _numpy(_run("conv2d", [IMG, each], (None, [1, 1], [0, 0], [1, 1], 4), {}))
    assert np.allclose(grouped, IMG * each.reshape(1, 4, 1, 1), atol=1e-6), "each channel is read by its own filter"
    (filled,) = _numpy(_run("pad", [X], ([1, 0], "constant", 2.5), {}))
    assert (filled[..., 0] == 2.5).all() and np.array_equal(filled[..., 1:], X)


@card
def test_a_dtype_asked_beside_a_device_is_the_dtype_answered():
    asked = Tensor.from_numpy(np.array([True, False, True]))
    for out in (asked.to(asked.device, DType.float32), asked.to(asked.device, dtype=DType.float32),
                resolve_op("to")(asked, str(asked.device), DType.float32, False, False, None)):
        assert out.nbx_dtype == DType.float32 and out.numpy().tolist() == [1.0, 0.0, 1.0]
    assert asked.to(asked.device) is asked and asked.to(asked.device, dtype=None) is asked


@card
def test_a_normalized_transform_is_the_plain_one_over_the_square_root_of_its_size_and_inverts():
    def spectrum(normalized):
        out = resolve_op("stft")(Tensor.from_numpy(SIG), 16, 4, 16, Tensor.from_numpy(WIN), normalized, None, True, None)
        return out, np.asarray(out.view_as_real().contiguous().numpy())
    (plain, a), (scaled, b) = spectrum(False), spectrum(True)
    assert np.allclose(b, a / 4.0, atol=1e-6)
    back = [resolve_op("istft")(s, 16, 4, 16, Tensor.from_numpy(WIN), True, n, None, None, False).numpy()
            for s, n in ((plain, False), (scaled, True))]
    assert np.allclose(back[0], back[1], atol=1e-5)
    assert np.allclose(back[0][..., :40], SIG[..., 8:48], atol=1e-4)


def _t(array):
    return Tensor.from_numpy(np.ascontiguousarray(array))


def _n(out):
    return np.asarray(out.contiguous().numpy())


def _half(array):
    return array.astype(np.float16).astype(np.float32)


@card
def test_an_upsampling_given_one_list_of_scales_scales_each_axis_by_its_own():
    op = lambda name, *args: _n(resolve_op(name)(*args))  # noqa: E731
    tall = IMG.repeat(2, 2).repeat(3, 3)
    for name in ("upsample_nearest2d", "_upsample_nearest_exact2d"):
        assert np.array_equal(op(name, _t(IMG), None, [2.0, 3.0]), tall)
        assert np.array_equal(op(name, _t(IMG), [16, 24]), tall)
        assert np.array_equal(op(name, _t(IMG), [16, 24], 2.0, 3.0), tall)
    for name in ("upsample_nearest1d", "_upsample_nearest_exact1d"):
        assert np.array_equal(op(name, _t(X), None, [3.0]), X.repeat(3, 2))
        assert np.array_equal(op(name, _t(X), [36]), X.repeat(3, 2))
    # by no whole factor the exact form reads the entry under the middle of each output entry, the plain one its start
    at = lambda out, step, middle: np.minimum(((np.arange(out) + middle) * step).astype(int), 7)  # noqa: E731
    for name, middle in (("upsample_nearest2d", 0.0), ("_upsample_nearest_exact2d", 0.5)):
        want = IMG[:, :, at(12, 8 / 12, middle)][:, :, :, at(4, 2.0, middle)]
        assert np.array_equal(op(name, _t(IMG), None, [1.5, 0.5]), want)
        assert np.array_equal(op(name, _t(IMG), [12, 4]), want)
    cube = _f(1, 2, 2, 3, 4)
    assert np.array_equal(op("upsample_nearest3d", _t(cube), None, [1.0, 2.0, 3.0]), cube.repeat(2, 3).repeat(3, 4))
    assert np.array_equal(op("upsample_nearest3d", _t(cube), [2, 6, 12]), cube.repeat(2, 3).repeat(3, 4))


def _linear(array, axis, size, step, shift):
    """`array` read along `axis` at `size` points `step` apart, each between its two neighbours."""
    at = np.clip((np.arange(size) + shift) * step - shift, 0, array.shape[axis] - 1)
    low = np.floor(at).astype(int)
    high, part = np.minimum(low + 1, array.shape[axis] - 1), at - low
    part = part.reshape([-1 if a == axis else 1 for a in range(array.ndim)])
    return np.take(array, low, axis) * (1 - part) + np.take(array, high, axis) * part


@card
def test_a_linear_upsampling_steps_by_the_scale_it_is_given_and_aligns_the_corners_it_is_asked_to():
    two = resolve_op("upsample_bilinear2d")
    # 8 x 1.7 = 13.6 gives 13 entries, 1 / 1.7 apart: 8 / 13 is another step
    want = _linear(_linear(IMG, 2, 13, 1 / 1.7, 0.5), 3, 20, 1 / 2.5, 0.5)
    assert np.allclose(_n(two(_t(IMG), None, False, [1.7, 2.5])), want, atol=1e-5)
    assert np.allclose(_n(two(_t(IMG), [13, 20], False, 1.7, 2.5)), want, atol=1e-5)
    sized = _linear(_linear(IMG, 2, 13, 8 / 13, 0.5), 3, 20, 8 / 20, 0.5)
    assert np.allclose(_n(two(_t(IMG), [13, 20], False)), sized, atol=1e-5)
    corners = _linear(_linear(IMG, 2, 13, 7 / 12, 0), 3, 20, 7 / 19, 0)
    assert np.allclose(_n(two(_t(IMG), [13, 20], True)), corners, atol=1e-5)
    assert np.allclose(_n(two(_t(IMG), [1, 20], True)), _linear(IMG[:, :, :1], 3, 20, 7 / 19, 0), atol=1e-5)
    one = resolve_op("upsample_linear1d")
    assert np.allclose(_n(one(_t(X), None, False, [2.3])), _linear(X, 2, 27, 1 / 2.3, 0.5), atol=1e-5)
    assert np.allclose(_n(one(_t(X), [24], True)), _linear(X, 2, 24, 11 / 23, 0), atol=1e-5)
    assert np.allclose(_n(nbxtensor.nn.functional.interpolate(_t(IMG), scale_factor=(1.7, 2.5), mode="bilinear")), want, atol=1e-5)
    assert np.allclose(_n(nbxtensor.nn.functional.interpolate(_t(X), scale_factor=2.3, mode="linear")),
                       _linear(X, 2, 27, 1 / 2.3, 0.5), atol=1e-5)
    with pytest.raises(ValueError, match="aten::upsample_bilinear2d's output_size is None"):
        two(_t(IMG), None, False)
    with pytest.raises(ValueError, match="2 axes is given 3 scale factors"):
        two(_t(IMG), None, False, [1.0, 2.0, 3.0])


@card
def test_a_product_asked_in_another_dtype_is_accumulated_and_answered_in_it():
    a, b, c = _f(2, 5, 6), _f(2, 6, 7), _f(7)
    ha, hb, hc = (_t(v).to(DType.float16) for v in (a, b, c))
    want = _half(a) @ _half(b)
    for out, value in (
            (resolve_op("bmm")(ha, hb, DType.float32), want),
            (resolve_op("mm")(ha.select(0, 0), hb.select(0, 0), "torch.float32"), want[0]),
            (resolve_op("addmm")(hc, ha.select(0, 0), hb.select(0, 0), "torch.float32", beta=2, alpha=3), 3 * want[0] + 2 * _half(c)),
            (resolve_op("baddbmm")(hc.unsqueeze(0), ha, hb, "torch.float32", beta=2, alpha=3), 3 * want + 2 * _half(c))):
        assert out.nbx_dtype == DType.float32 and np.allclose(_n(out), value, atol=1e-5)
    assert resolve_op("bmm")(ha, hb).nbx_dtype == DType.float16


@card
def test_a_reduction_reads_which_of_its_lists_it_was_given():
    other = X[::-1].copy()
    assert np.array_equal(_n(resolve_op("max")(_t(X), _t(other))), np.maximum(X, other))
    assert np.array_equal(_n(resolve_op("min")(_t(X), _t(other))), np.minimum(X, other))
    for name, of in (("std", np.std), ("var", np.var)):
        op = resolve_op(name)
        for args, kwargs, value in (
                ((False,), {}, of(X)), ((True,), {}, of(X, ddof=1)), ((), {}, of(X, ddof=1)),
                (([1], False), {}, of(X, axis=1)), (([1], True, True), {}, of(X, axis=1, ddof=1, keepdims=True)),
                (([1],), {"correction": None}, of(X, axis=1, ddof=1)),
                (([],), {"correction": 0, "keepdim": True}, of(X, keepdims=True))):
            out = _n(op(_t(X), *args, **kwargs))
            assert out.shape == np.shape(value) and np.allclose(out, value, atol=1e-5), (name, args, kwargs)
    whole = np.array([[300, 2], [5, 7]], np.int32)
    out = resolve_op("prod")(_t(whole))
    assert out.nbx_dtype == DType.int64 and int(out.item()) == whole.prod()
    small = _t(X).to(DType.float16)
    for out, value in ((resolve_op("prod")(small, 1, True, dtype="torch.float32"), _half(X).prod(1, keepdims=True)),
                       (resolve_op("norm")(small, 2, [1], False, dtype="torch.float32"), np.sqrt((_half(X) ** 2).sum(1))),
                       (nbxtensor.prod(small, 1, dtype="float32"), _half(X).prod(1)),
                       (nbxtensor.norm(small, dim=1, dtype="float32"), np.sqrt((_half(X) ** 2).sum(1)))):
        assert out.nbx_dtype == DType.float32 and np.allclose(_n(out), value, rtol=1e-5, atol=1e-6)


@card
def test_a_log_softmax_and_a_group_norm_take_their_last_argument():
    want = _half(X) - np.log(np.exp(_half(X)).sum(-1, keepdims=True))
    half = _t(X).to(DType.float16)
    for out in (resolve_op("log_softmax")(half, -1, "torch.float32"), resolve_op("_log_softmax")(half, -1, True)):
        assert out.nbx_dtype == DType.float32 and np.allclose(_n(out), want, atol=1e-5)
    assert resolve_op("log_softmax")(half, -1, None).nbx_dtype == resolve_op("_log_softmax")(half, -1, False).nbx_dtype == DType.float16
    scale, shift = _f(4), _f(4)
    out = resolve_op("group_norm")(_t(IMG), 2, _t(scale), _t(shift), 1e-5, True)
    groups = IMG.reshape(1, 2, -1)
    normal = (groups - groups.mean(-1, keepdims=True)) / np.sqrt(groups.var(-1, keepdims=True) + 1e-5)
    assert np.allclose(_n(out), normal.reshape(IMG.shape) * scale.reshape(1, 4, 1, 1) + shift.reshape(1, 4, 1, 1), atol=1e-4)
    assert np.array_equal(_n(nbxtensor.nn.functional.group_norm(_t(IMG), 2, _t(scale), _t(shift))), _n(out))


@card
def test_an_rms_norm_reads_the_sizes_or_the_weight_that_stand_in_its_second_place():
    op, scale = resolve_op("rms_norm"), np.abs(_f(12)) + 0.5
    normal = X / np.sqrt((X ** 2).mean(-1, keepdims=True) + 1e-3)
    for out in (op(_t(X), [12], _t(scale), 1e-3), op(_t(X), 12, _t(scale), 1e-3), op(_t(X), _t(scale), 1e-3),
                op(_t(X), normalized_shape=[12], weight=_t(scale), eps=1e-3), op(_t(X), weight=_t(scale), eps=1e-3)):
        assert np.allclose(_n(out), normal * scale, atol=1e-5)
    tiny = np.finfo(np.float32).eps
    two = X / np.sqrt((X ** 2).mean((1, 2), keepdims=True) + tiny)
    assert np.allclose(_n(op(_t(X), [4, 12], None, None)), two, atol=1e-5)
    both = _f(4, 12)
    assert np.allclose(_n(op(_t(X), [4, 12], _t(both))), two * both, atol=1e-5)
    with pytest.raises(ValueError, match="normalized_shape"):
        op(_t(X), [4], None, None)


@card
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("smoothing", [0.0, 0.1])
def test_a_loss_leaves_out_the_class_it_is_told_to(weighted, smoothing):
    scores, target = _f(6, 5), np.array([4, 0, 2, 2, 1, 3], np.int64)
    weight = np.abs(_f(5)) + 0.1 if weighted else None
    w = np.ones(5) if weight is None else weight
    logp = scores - np.log(np.exp(scores).sum(1, keepdims=True))
    for ignored in (-100, 2):
        classes = target if ignored == 2 else np.where(target == 2, -100, target)
        kept = classes != ignored
        picked = np.where(kept, classes, 0)
        each = -logp[np.arange(6), picked] * w[picked] * kept
        given = (_t(scores), _t(classes), None if weight is None else _t(weight))
        share = (w[picked] * kept).sum()
        soft = (1 - smoothing) * each + smoothing / 5 * -(logp * w).sum(1) * kept
        for reduction, plain, smooth in ((0, each, soft), (1, each.sum() / share, soft.sum() / share), (2, each.sum(), soft.sum())):
            nll = resolve_op("nll_loss")(_t(logp.astype(np.float32)), *given[1:], reduction, ignored)
            assert np.allclose(_n(nll), plain, atol=1e-5)
            entropy = resolve_op("cross_entropy_loss")(*given, reduction, ignored, smoothing)
            assert _n(entropy).shape == np.shape(smooth) and np.allclose(_n(entropy), smooth, atol=1e-5)
    grid = resolve_op("cross_entropy_loss")(_t(scores.reshape(2, 3, 5).transpose(0, 2, 1)), _t(target.reshape(2, 3)),
                                            None if weight is None else _t(weight), 0, -100, 0.0)
    assert np.allclose(_n(grid), (-logp[np.arange(6), target] * w[target]).reshape(2, 3), atol=1e-5)
    with pytest.raises(ValueError, match="aten::cross_entropy_loss's target is"):
        resolve_op("cross_entropy_loss")(_t(scores), _t(scores))


@card
def test_a_count_adds_the_weights_it_is_given():
    bins, w = np.array([1, 3, 1, 0], np.int64), _f(4)
    for kind in (np.int64, np.int32):
        assert _n(resolve_op("bincount")(_t(bins.astype(kind)), None, 6)).tolist() == [1, 2, 0, 1, 0, 0]
    out = nbxtensor.bincount(_t(bins), _t(w), 6)
    assert out.nbx_dtype == DType.float32 and np.allclose(_n(out), np.bincount(bins, w, 6), atol=1e-6)


@card
def test_a_cut_reads_a_list_of_sizes_and_a_tensor_of_places():
    parts = lambda out: [_n(p).tolist() for p in out]  # noqa: E731
    row = _t(np.arange(7, dtype=np.float32))
    assert parts(resolve_op("split")(row, [2, 5])) == parts(resolve_op("split_with_sizes")(row, [2, 5])) == [[0, 1], [2, 3, 4, 5, 6]]
    assert parts(resolve_op("split")(row, 3)) == [[0, 1, 2], [3, 4, 5], [6]]
    cut = resolve_op("tensor_split")
    assert parts(cut(row, _t(np.array([2, 6], np.int64)))) == parts(cut(row, [2, 6])) == [[0, 1], [2, 3, 4, 5], [6]]
    assert parts(cut(row, _t(np.array([2], np.int64)).select(0, 0))) == parts(cut(row, 2)) == [[0, 1, 2, 3], [4, 5, 6]]


@card
def test_a_question_is_answered_by_its_value():
    contiguous, equal = resolve_op("is_contiguous"), resolve_op("equal")
    assert contiguous(_t(X)) is True and contiguous(_t(X).transpose(0, 1), "torch.contiguous_format") is False
    assert equal(_t(X), _t(X.copy())) is True and equal(_t(X), _t(X + 1)) is False
    assert equal(_t(X), _t(X.reshape(4, 2, 12))) is False and equal(_t(X[:0]), _t(X[:0])) is True


@card
def test_a_centred_transform_is_the_plain_one_of_the_padded_signal():
    op, window = resolve_op("stft"), (16, 4, 16, _t(WIN))
    spectrum = lambda out: _n(out.view_as_real())  # noqa: E731
    padded = np.pad(SIG, ((0, 0), (8, 8)), mode="reflect")
    want = spectrum(op(_t(padded), *window, False, True, True, None))
    assert np.array_equal(spectrum(op(_t(SIG), *window, True, "reflect", False, True, True, None)), want)
    assert np.array_equal(spectrum(op(_t(SIG[0]), *window, True, "reflect", False, True, True, None)), want[0])
    assert np.array_equal(spectrum(op(_t(SIG), *window, center=True, return_complex=True)), want)
    plain = spectrum(op(_t(SIG), *window, False, None, True))
    assert np.array_equal(spectrum(op(_t(SIG), *window, False, "reflect", False, True, True, None)), plain)


@card
def test_a_draw_follows_the_arguments_it_is_given():
    shaped = _t(np.zeros((64, 64), np.float32))
    assert (_n(resolve_op("bernoulli")(shaped, 1.0)) == 1).all() and (_n(resolve_op("bernoulli")(shaped)) == 0).all()
    assert (_n(resolve_op("bernoulli")(shaped, _t(np.ones((64, 64), np.float32)))) == 1).all()
    mean = np.arange(4096, dtype=np.float32) * 100
    drawn = _n(resolve_op("normal")(_t(mean), 2.0)) - mean
    assert drawn.shape == (4096,) and abs(drawn.std() - 2) < 0.2 and len(np.unique(drawn)) > 1000
    ways = _n(resolve_op("multinomial")(_t(np.ones((50, 6), np.float32)), 6))
    assert (np.sort(ways, 1) == np.arange(6)).all(), "without replacement, six draws of six are the six"
    again = _n(resolve_op("multinomial")(_t(np.array([0, 1, 0], np.float32)), 5, True))
    assert again.tolist() == [1] * 5


@card
def test_a_number_beside_a_tensor_and_a_repeat_of_no_axis():
    where, mask = resolve_op("where"), X > 0
    assert np.array_equal(_n(where(_t(mask), _t(X), 0.5)), np.where(mask, X, np.float32(0.5)))
    assert np.array_equal(_n(where(_t(mask), 0.5, _t(X))), np.where(mask, np.float32(0.5), X))
    whole = np.arange(X.size, dtype=np.int64).reshape(X.shape)
    out = where(_t(mask), _t(whole), 0.5)
    assert out.nbx_dtype == DType.float32 and np.array_equal(_n(out), np.where(mask, whole, 0.5).astype(np.float32))
    repeat = resolve_op("repeat_interleave")
    assert np.array_equal(_n(repeat(_t(IDS), 2)), IDS.repeat(2)) and np.array_equal(_n(repeat(_t(IDS), 2, 1)), IDS.repeat(2, 1))
    assert np.array_equal(_n(repeat(_t(IDS), _t(np.array([1, 0, 2, 1], np.int64)))), IDS.repeat([1, 0, 2, 1]))
    wide = np.arange(6, dtype=np.int64).reshape(2, 3)
    for dim in (1, -1):                                        # along the named axis, and not the first
        assert np.array_equal(_n(repeat(_t(wide), _t(np.array([2, 0, 1], np.int64)), dim)), wide.repeat([2, 0, 1], 1))


@card
def test_a_dtype_is_read_however_it_is_said():
    x = _t(X)
    for said in (DType.float16, "float16", "torch.float16", np.float16, np.dtype("float16"), x.to(DType.float16)):
        assert x.to(said).nbx_dtype == DType.float16
        if not isinstance(said, Tensor):
            assert x.to(x.device, said).nbx_dtype == resolve_op("to")(x, str(x.device), said, False).nbx_dtype == DType.float16
    assert resolve_op("to")(x, x.to(DType.float16), False, False, None).nbx_dtype == DType.float16
    with pytest.raises(TypeError, match="is not a dtype"):
        x.to(x.device, "cpu")


@card
def test_a_packed_sequence_is_refused_by_name():
    with pytest.raises(ValueError, match="aten::lstm's batch_sizes is"):
        resolve_op("lstm")(_t(X[0]), _t(np.array([2, 2], np.int64)), [_t(X), _t(X)], [], True, 1, 0.0, False, False)


def _complex(array):
    return resolve_op("complex")(_t(array.real.astype(np.float32)), _t(array.imag.astype(np.float32)))


def _c(out):
    pair = _n(out.view_as_real())
    return pair[..., 0] + 1j * pair[..., 1]


MODES = {0: "backward", 1: "ortho", 2: "forward"}     # ATen's scale of a forward transform, as numpy says it
BACK = {0: "forward", 1: "ortho", 2: "backward"}      # ... and of an inverse one


@card
@pytest.mark.parametrize("n", [8, 12])
@pytest.mark.parametrize("scale", [0, 1, 2])
def test_a_transform_is_scaled_as_asked_over_each_axis_asked(n, scale):
    real = _f(3, n, 6)
    spec = (_f(3, n, 6) + 1j * _f(3, n, 6)).astype(np.complex64)
    near = {"rtol": 0, "atol": 2e-4}
    for dims in ([1], [2], [0, 1], [2, 1]):
        r2c, c2c = resolve_op("_fft_r2c"), resolve_op("_fft_c2c")
        assert np.allclose(_c(r2c(_t(real), dims, scale, True)), np.fft.rfftn(real, axes=dims, norm=MODES[scale]), **near)
        assert np.allclose(_c(r2c(_t(real), dims, scale, False)), np.fft.fftn(real, axes=dims, norm=MODES[scale]), **near)
        assert np.allclose(_c(c2c(_complex(spec), dims, scale, True)), np.fft.fftn(spec, axes=dims, norm=MODES[scale]), **near)
        assert np.allclose(_c(c2c(_complex(spec), dims, scale, False)), np.fft.ifftn(spec, axes=dims, norm=BACK[scale]), **near)
        half = np.fft.rfftn(real, axes=dims)
        size = [real.shape[d] for d in dims]
        back = _n(resolve_op("_fft_c2r")(_complex(half), dims, scale, size[-1]))
        want = np.fft.irfftn(half, s=size, axes=dims, norm=BACK[scale])
        assert np.allclose(back, want, rtol=0, atol=1e-5 * np.abs(want).max())
    assert resolve_op("_fft_c2c")(_complex(spec), [], scale, True).shape == spec.shape


@card
@pytest.mark.parametrize("norm", [None, "backward", "ortho", "forward"])
@pytest.mark.parametrize("n", [None, 8, 9, 16])
def test_a_transform_cut_or_padded_to_a_length(n, norm):
    real = _f(3, 12)
    for dim in (-1, 0):
        assert np.allclose(_c(resolve_op("fft_rfft")(_t(real), n, dim, norm)), np.fft.rfft(real, n, dim, norm), rtol=0, atol=1e-4)
        half = np.fft.rfft(real, axis=dim)
        assert np.allclose(_n(resolve_op("fft_irfft")(_complex(half), n, dim, norm)), np.fft.irfft(half, n, dim, norm),
                           rtol=0, atol=2e-4)


@card
def test_a_transform_no_rule_scales_is_refused_by_name():
    with pytest.raises(ValueError, match="_fft_r2c: normalization='ortho'"):
        resolve_op("_fft_r2c")(_t(X), [2], "ortho", True)
    with pytest.raises(ValueError, match="fft_rfft: norm='root'"):
        resolve_op("fft_rfft")(_t(X), None, -1, "root")
    with pytest.raises(ValueError, match="_fft_c2r: 5 frequencies for a signal of 12; it has 7"):
        resolve_op("_fft_c2r")(_complex(np.ones((2, 5), np.complex64)), [1], 2, 12)


@card
def test_equal_keys_keep_their_order_when_sorted():
    ties = R.integers(0, 4, 20000).astype(np.float32)
    for descending in (False, True):
        values, places = resolve_op("sort")(_t(ties), -1, descending, True)
        assert np.array_equal(_n(places), np.argsort(-ties if descending else ties, kind="stable"))
        assert np.array_equal(_n(values), np.sort(ties)[::-1] if descending else np.sort(ties))


if __name__ == "__main__":
    from nbxtensor._impl.ops.dispatch import list_kernels
    names = _written(_overloads(Path(sys.argv[1]).read_text(), set(list_kernels())))
    SCHEMAS.write_text(names)
    print(hashlib.sha256(names.encode()).hexdigest())
