"""A handler registered under a graph operation's name takes that operation's whole argument list, at its positions.

A graph writes every argument of its operations. A handler that takes fewer refuses the call; one that reads a position
under another meaning computes something else without a word: `aten::conv2d`'s seventh argument is `groups`, and the
handler it shared with `aten::convolution` read it as `transposed`.

`HANDLED` is the audited list: each operation the containers use (its overload after the dot), its positional arguments
in the schema's order as `name`, or `name>parameter` where the handler names it otherwise (`*`: taken by a catch-all),
and after `|` its keyword-only arguments. The byte and value cells need a card.

Run: python -m pytest tests/test_a_handler_takes_its_graph_operation_s_whole_argument_list.py
"""
import inspect
import os

import numpy as np
import pytest

from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.tensor import Tensor
from nbxtensor.tuning import resolve_op

HANDLED = """
_fft_c2r: self>x dim normalization>norm last_dim_size
_fft_r2c: self>x dim normalization>norm onesided
_safe_softmax: self>x dim dtype
_scaled_dot_product_efficient_attention: query>* key>* value>* attn_bias>* compute_log_sumexp>* dropout_p>* is_causal>* | scale
_softmax: self>x dim half_to_float
_to_copy: self>x | device dtype layout memory_format non_blocking pin_memory
_unsafe_view: self>x size>shape
_upsample_nearest_exact2d: self>x output_size scales_h scales_w
_weight_norm: v g dim
_weight_norm_interface: v g dim
abs: self>x
add.Tensor: self>a other>b | alpha
add.Scalar: self>a other>b alpha
addmm: self>bias mat1>a mat2>b | alpha beta
alias: self>x
all.dim: self>x dim keepdim
angle: self>x
any: self>x
arange.start_step: start>start_or_end end step | device dtype layout pin_memory
arange.start: start>start_or_end end | device dtype layout pin_memory
arange: end>start_or_end | device dtype layout pin_memory
argmax: self>x dim keepdim
as_strided: self>x size stride storage_offset
atleast_2d: self>*
avg_pool1d: self>x kernel_size stride padding ceil_mode count_include_pad
avg_pool2d: self>x kernel_size stride padding ceil_mode count_include_pad divisor_override
baddbmm: self>input batch1 batch2 | alpha beta
batch_norm: input>x weight bias running_mean running_var training momentum eps cudnn_enabled
bitwise_and.Tensor: self>a other>b
bitwise_not: self>x
bitwise_or.Tensor: self>a other>b
bmm: self>a mat2>b
broadcast_tensors: tensors>*
cat: tensors dim
clamp.Tensor: self>x min>min_val max>max_val
clamp: self>x min>min_val max>max_val
clamp_min: self>x min>min_val
clip: self>x min>min_val max>max_val
clone: self>x | memory_format
complex: real imag
constant_pad_nd: self>x pad>pad_list value
contiguous: self>x | memory_format
conv1d: input>x weight bias stride padding dilation groups
conv2d: input>x weight bias stride padding dilation groups
conv_transpose1d: input>x weight bias stride padding output_padding groups dilation
convolution: input>x weight bias stride padding dilation transposed output_padding groups
copy: self>x src non_blocking>*
cos: self>x
cumsum: self>x dim | dtype
div.Tensor: self>a other>b
div.Scalar: self>a other>b
div.Scalar_mode: self>a other>b | rounding_mode
dropout: input>x p train
elu: self>x alpha scale input_scale
embedding: weight indices padding_idx scale_grad_by_freq sparse
empty_like: self>x | device dtype layout memory_format pin_memory
eq.Tensor: self>a other>b
eq.Scalar: self>a other>b
exp: self>x
expand: self>x size | implicit
expand_as: self>x other
fill.Tensor: self>x value
flatten.using_ints: self>x start_dim end_dim
floor: self>x
floor_divide: self>a other>b
floor_divide.Scalar: self>a other>b
full: size>* fill_value>* | device dtype layout pin_memory
full_like: self>x fill_value | device dtype layout memory_format pin_memory
gather: self>input dim index | sparse_grad
ge.Tensor: self>a other>b
ge.Scalar: self>a other>b
gelu: self>x | approximate
glu: self>x dim
grid_sampler_2d: input>inp grid interpolation_mode padding_mode align_corners
gt.Tensor: self>a other>b
gt.Scalar: self>a other>b
im2col: self>x kernel_size dilation padding stride
index.Tensor: self>x indices
index_add: self>x dim index source | alpha
index_put: self>x indices values accumulate
index_select: self>x dim index
isin.Tensor_Tensor: elements test_elements | assume_unique invert
isinf: self>x
istft: self>x n_fft hop_length win_length window center normalized onesided length return_complex
layer_norm: input>x normalized_shape weight bias eps cudnn_enable
le.Tensor: self>a other>b
leaky_relu: self>x negative_slope
lift_fresh: self>x
linalg_norm: self>x ord dim keepdim | dtype
linalg_vector_norm: self>x ord dim keepdim | dtype
linear: input weight bias
linspace: start end steps | device dtype layout pin_memory
log: self>x
logical_and: self>a other>b
logical_not: self>x
lstm.input: input>input_ hx params has_biases num_layers dropout train bidirectional batch_first
lt.Tensor: self>a other>b
lt.Scalar: self>a other>b
masked_fill.Scalar: self>x mask value
masked_scatter: self>x mask source
matmul: self>a other>b
max.dim: self>x dim keepdim
mean.dim: self>x dim keepdim | dtype
minimum: self>a other>b
mish: self>x
mm: self>a mat2>b
mul.Tensor: self>a other>b
mul.Scalar: self>a other>b
native_batch_norm: input>x weight bias running_mean running_var training momentum eps
native_group_norm: input weight bias N C HxW group>num_groups eps
native_layer_norm: input>x normalized_shape weight bias eps
ne.Scalar: self>a other>b
neg: self>x
new_ones: self>x size | device dtype layout pin_memory
new_zeros: self>x size | device dtype layout pin_memory
ones: size>* | device dtype layout pin_memory
ones_like: self>x | device dtype layout memory_format pin_memory
pad: self>x pad>pad_list mode value
permute: self>x dims
pixel_shuffle: self>x upscale_factor
pow.Tensor_Tensor: self>x exponent
pow.Tensor_Scalar: self>x exponent
pow.Scalar: self>x exponent
rand: size>* | device dtype layout pin_memory
randn_like: self>x | device dtype layout memory_format pin_memory
reciprocal: self>x
reflection_pad1d: self>x padding>pad_list
reflection_pad2d: self>x padding>pad_list
reflection_pad3d: self>x padding>pad_list
relu: self>x
remainder.Scalar: self>a other>b
repeat: self>x repeats>*
repeat_interleave.Tensor: repeats>* | output_size
replication_pad3d: self>x padding>pad_list
reshape: self>x shape
roll: self>x shifts dims
round: self>x
rsqrt: self>x
rsub.Scalar: self>a other>b alpha
scalar_tensor: s>value | device dtype layout pin_memory
scaled_dot_product_attention: query>q key>k value>v attn_mask dropout_p is_causal | enable_gqa scale
scatter.value: self>input dim index value>src
scatter.src: self>input dim index src
scatter_reduce.two: self>input dim index src reduce | include_self
select.int: self>x dim index
select_scatter: self>x src dim index
sigmoid: self>x
silu: self>x
sin: self>x
slice.Tensor: self>x dim start end step
slice_scatter: self>x src dim start end step
softmax.int: self>x dim dtype
softplus: self>x beta threshold
sort: self>x dim descending
sort.stable: self>x | descending dim stable
split.Tensor: self>x split_size>size dim
split_with_sizes: self>x split_sizes>sizes dim
sqrt: self>x
squeeze.dim: self>x dim
stack: tensors dim
std.dim: self>x dim unbiased>correction keepdim
stft: self>x n_fft hop_length win_length window normalized onesided return_complex align_to_window
sub.Tensor: self>a other>b | alpha
sub.Scalar: self>a other>b alpha
sum.dim_IntList: self>x dim keepdim | dtype
sum: self>x | dtype
t: self>x
tanh: self>x
to.device: self>x device>* dtype>* non_blocking>* copy>* memory_format>*
to.dtype: self>x dtype>* non_blocking>* copy>* memory_format>*
topk: self>x k dim largest sorted
transpose.int: self>x dim0 dim1
tril: self>x diagonal
triu: self>x diagonal
unbind.int: self>x dim
unfold: self>x dimension size step
unfold_backward: grad_in input_sizes dim size step
unsqueeze: self>x dim
upsample_linear1d.vec: input>x output_size align_corners scale_factors>scales
upsample_linear1d: self>x output_size align_corners scales
upsample_nearest1d.vec: input>x output_size scale_factors>scales
upsample_nearest1d: self>x output_size scales
upsample_nearest2d: self>x output_size scales_h scales_w
upsample_nearest3d: self>x output_size scales_d scales_h scales_w
view: self>x size>shape
view_as_complex: self>x
view_as_real: self>x
where.self: condition>cond self>x other>y
zeros: size>* | device dtype layout pin_memory
zeros_like: self>x | device dtype layout memory_format pin_memory
"""
ROWS = [line.split(": ", 1) for line in HANDLED.strip().splitlines()]


@pytest.mark.parametrize("op, listed", ROWS, ids=[op for op, _ in ROWS])
def test_each_position_is_read_under_its_own_name(op, listed):
    positional, _, keywords = listed.partition(" | ")
    handler = resolve_op(op.split(".")[0])
    params = list(inspect.signature(handler).parameters.values())
    takes_all = any(p.kind is p.VAR_POSITIONAL for p in params)
    placed = [p.name for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    names = positional.split()
    for at, name in enumerate(names):
        read_as = name.split(">")[-1]
        assert takes_all if read_as == "*" else at < len(placed) and placed[at] == read_as, (op, name, placed)
    inspect.signature(handler).bind(*names, **dict.fromkeys(keywords.split()))


@pytest.mark.parametrize("op, args, kwargs, named", [
    ("elu", (None, 1.0, 1.5, 1.0), {}, "scale"),
    ("elu", (None, 1.0, 1.0, 1.5), {}, "input_scale"),
    ("stft", (None, 16, 4, 16, None, False, None, False, None), {}, "return_complex"),
    ("stft", (None, 16, 4, 16, None, False, None, True, True), {}, "align_to_window"),
    ("istft", (None, 16, 4, 16, None, True, False, None, None, True), {}, "return_complex"),
    ("istft", (None, 16, 4, 16, None, True, False, False, None, False), {}, "onesided"),
    ("scaled_dot_product_attention", (None, None, None), {"enable_gqa": True}, "enable_gqa"),
])
def test_a_value_the_kernel_does_not_compute_is_refused_by_name(op, args, kwargs, named):
    with pytest.raises(ValueError, match="ZERO FALLBACK") as refused:
        resolve_op(op)(*args, **kwargs)
    assert f"aten::{op}'s {named} is" in str(refused.value)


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
