"""The functions of a network's layers (`nbxtensor.nn.functional.gelu`, `layer_norm`, `scaled_dot_product_attention`, ...): each
one call of the op map. `inplace=True`, a `generator`
and the legacy `size_average` / `reduce` arguments are refused by name, never ignored. The names also kept at the
top level with the same arguments (`conv2d`, `pad`, `pixel_shuffle`, ...) are the top-level functions themselves."""
from __future__ import annotations

import struct

from nbxtensor.functional._door import _dtype, _op, _refuse

_ORIG_NN_OP = _op
_FAST_INIT = False
_nt_mod = None
_launcher = None
_alloc = None
_NATIVE = None


def _init_fast():
    global _FAST_INIT, _nt_mod, _launcher, _alloc, _NATIVE
    from nbxtensor import tensor as nt_mod
    from nbxtensor.backend import launcher as launcher_mod
    from nbxtensor.memory import allocator as alloc_mod
    _nt_mod = nt_mod
    _launcher = launcher_mod
    _alloc = alloc_mod
    _NATIVE = nt_mod._NATIVE
    _FAST_INIT = True
from nbxtensor.functional.creation import conv3d, pad
from nbxtensor.functional.linear import conv1d, conv2d, conv_transpose1d, conv_transpose2d
from nbxtensor.functional.shape import pixel_shuffle, pixel_unshuffle

__all__ = ["adaptive_avg_pool2d", "add_inplace", "avg_pool1d", "avg_pool2d", "band_streamed_chain", "batch_norm", "celu",
           "conv1d", "conv2d", "conv3d", "conv3d_chunked", "conv_transpose1d", "conv_transpose2d", "dropout", "elu", "embedding",
           "fold", "fused_moe",
           "gated_delta_rule", "gated_delta_rule_dtypes", "gated_delta_rule_scan", "gated_delta_rule_shapes",
           "gelu", "glu", "group_norm", "group_norm_apply", "group_norm_from_sums",
           "group_norm_partial_sums", "group_norm_statistics",
           "interpolate", "l2_normalize", "layer_norm", "leaky_relu", "linear", "log_softmax", "lstm",
           "make_upsample_proxy_interceptor", "max_pool2d", "max_pool3d", "mish", "mse_loss", "nll_loss",
           "normalize", "pad", "pair", "pixel_shuffle", "pixel_unshuffle", "pool_hidden", "prelu", "relu",
           "resolve_chain_weights", "rms_norm", "safe_softmax", "scaled_dot_product_attention", "selu",
           "sigmoid", "silu", "softmax", "softplus", "tanh", "threshold", "tile_starts", "tile_window", "tiled_conv2d",
           "tiled_upsample_conv2d", "unfold"]

_REDUCTION = {"none": 0, "mean": 1, "sum": 2}


def _reduction(door: str, reduction: str, size_average, reduce) -> int:
    _refuse(door, size_average=size_average, reduce=reduce)
    if reduction not in _REDUCTION:
        raise ValueError(f"nbxtensor.nn.functional.{door}: reduction={reduction!r}; one of {sorted(_REDUCTION)}")
    return _REDUCTION[reduction]


# --- activations ---------------------------------------------------------------------------------------------------

def relu(input, inplace=False):
    """max(input, 0), element-wise (op `relu`). NaN stays NaN; relu(-0.0) is +0.0."""
    _refuse("nn.functional.relu", inplace=inplace)
    return _op("relu")(input)


def leaky_relu(input, negative_slope=0.01, inplace=False):
    """input where positive, negative_slope * input elsewhere (op `leaky_relu`). Takes a real floating tensor; an
    integer or bool one is a TypeError."""
    _refuse("nn.functional.leaky_relu", inplace=inplace)
    return _op("leaky_relu")(input, negative_slope)


def prelu(input, weight):
    """input where positive, weight * input elsewhere, `weight` one slope or one for each channel (op `prelu`)."""
    return _op("prelu")(input, weight)


def elu(input, alpha=1.0, inplace=False):
    """input where positive, alpha * (exp(input) - 1) elsewhere (op `elu`). Takes a real floating tensor; an integer or
    bool one is a TypeError."""
    _refuse("nn.functional.elu", inplace=inplace)
    return _op("elu")(input, alpha)


def celu(input, alpha=1.0, inplace=False):
    """max(0, input) + min(0, alpha * (exp(input / alpha) - 1)) (op `celu`). Takes a real floating tensor; an integer or
    bool one is a TypeError."""
    _refuse("nn.functional.celu", inplace=inplace)
    return _op("celu")(input, alpha)


def selu(input, inplace=False):
    """The scaled exponential linear unit, scale 1.0507009873554805 and alpha 1.6732632423543772 (op `selu`). Takes a
    real floating tensor; an integer or bool one is a TypeError."""
    _refuse("nn.functional.selu", inplace=inplace)
    return _op("selu")(input)


def gelu(input, approximate="none"):
    """The Gaussian error linear unit, exact ("none") or its tanh approximation ("tanh") (op `gelu`). Takes a real
    floating tensor; an integer or bool one is a TypeError."""
    return _op("gelu")(input, approximate)


def silu(input, inplace=False):
    """input * sigmoid(input) (op `silu`). Takes a real floating tensor; an integer or bool one is a TypeError."""
    _refuse("nn.functional.silu", inplace=inplace)
    return _op("silu")(input)


def mish(input, inplace=False):
    """input * tanh(softplus(input)) (op `mish`). Takes a real floating tensor; an integer or bool one is a
    TypeError."""
    _refuse("nn.functional.mish", inplace=inplace)
    return _op("mish")(input)


def sigmoid(input):
    """1 / (1 + exp(-input)) (op `sigmoid`). An integer or bool tensor is read in float32."""
    return _op("sigmoid")(input)


def tanh(input):
    """The hyperbolic tangent (op `tanh`). An integer or bool tensor is read in float32."""
    return _op("tanh")(input)


def softplus(input, beta=1.0, threshold=20.0):
    """log(1 + exp(beta * input)) / beta, input itself where beta * input > threshold (op `softplus`). Takes a real
    floating tensor; an integer or bool one is a TypeError."""
    return _op("softplus")(input, beta, threshold)


def threshold(input, threshold, value, inplace=False):
    """`value` where input <= threshold, input elsewhere, so a NaN stays NaN (op `threshold`)."""
    _refuse("nn.functional.threshold", inplace=inplace)
    return _op("threshold")(input, threshold, value)


def glu(input, dim=-1):
    """The gated linear unit: the first half of `input` along `dim` times sigmoid of the second half (op `glu`).
    An integer or bool input is a TypeError, an axis of odd length a ValueError, an axis out of range an IndexError."""
    return _op("glu")(input, dim)


def softmax(input, dim=None, _stacklevel=3, dtype=None):
    """exp(input) / sum(exp(input)) along `dim`, the input cast to `dtype` first when given (op `softmax`); `dim` is
    required (no axis is chosen for the caller)."""
    if dim is None:
        raise TypeError("nbxtensor.nn.functional.softmax: name the dim")
    if dtype is not None:
        input = input.to(_dtype(dtype))
    if not _FAST_INIT:
        _init_fast()
    if (
        _op is _ORIG_NN_OP
        and isinstance(input, _NATIVE.NativeTensorBase)
        and input._device != "cpu"                  # a host tensor goes to the op, whose own refusals come first
        and input.ndim > 0 and input._numel > 0 and input.is_floating_point()  # 0-d, empty, or non-float go to op
        and _alloc.DeviceAllocator._interceptor is None
        and _alloc.DeviceAllocator._pool_enabled
        and _alloc.DeviceAllocator._pool_enabled_init
        and _alloc._MALLOC_TRACE_FILE is None
        and not _alloc.DeviceAllocator._POOL.ranges
        and _launcher.native_replay_allowed()
    ):
        gen = _alloc.DeviceAllocator._device_generation.get(input._device_idx, 0)
        stream, rt = _launcher._fast_op_stream()
        res = _NATIVE.op_softmax_fast(_nt_mod.Tensor, input, int(dim), stream, gen)
        if res is not None:
            if rt is not None:
                rt.note_dispatch(0)
            return res
        norm_dim = dim + input.ndim if dim < 0 else dim
        return _launcher.record_op_plan(
            1, input._device_idx, int(input._dtype), tuple(input._shape) + (norm_dim,),
            [input], lambda: _op("softmax")(input, dim),
        )
    return _op("softmax")(input, dim)


def safe_softmax(input, dim=None, _stacklevel=3, dtype=None):
    """`softmax` along `dim`, but 0 where every entry along `dim` is -inf (a fully masked row), which softmax answers
    with NaN; the input is cast to `dtype` first when given (op `_safe_softmax`); `dim` is required."""
    if dim is None:
        raise TypeError("nbxtensor.nn.functional.safe_softmax: name the dim")
    if dtype is not None:
        input = input.to(_dtype(dtype))
    return _op("_safe_softmax")(input, dim)


def log_softmax(input, dim=None, _stacklevel=3, dtype=None):
    """log(softmax(input)) along `dim`, computed stably, the input cast to `dtype` first when given
    (op `log_softmax`)."""
    if dim is None:
        raise TypeError("nbxtensor.nn.functional.log_softmax: name the dim")
    if dtype is not None:
        input = input.to(_dtype(dtype))
    return _op("log_softmax")(input, dim)


def dropout(input, p=0.5, training=True, inplace=False):
    """Each entry zeroed with probability `p` and the rest scaled by 1 / (1 - p) when `training`; `input` itself
    otherwise (op `dropout`). `p` outside [0, 1] is a ValueError."""
    _refuse("nn.functional.dropout", inplace=inplace)
    return _op("dropout")(input, p, training)


# --- linear, embedding, normalisation ------------------------------------------------------------------------------

def linear(input, weight, bias=None, *, contract_half: bool = False):
    """input @ weight.T + bias (op `linear`). A half-precision product of at most 4 rows, none included, is stored at
    float32; `contract_half=True` asks for the input's own type on a taller one."""
    return _op("linear")(input, weight, bias, contract_half=contract_half)


def embedding(input, weight, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False):
    """The rows of `weight` at the indices `input` (op `embedding`); `max_norm` is refused. `padding_idx` only shapes
    gradients: the rows read are the same."""
    _refuse("nn.functional.embedding", max_norm=max_norm, scale_grad_by_freq=scale_grad_by_freq, sparse=sparse)
    if padding_idx is None:
        padding_idx = -1
    elif padding_idx < 0:
        padding_idx = weight.shape[0] + padding_idx
    return _op("embedding")(weight, input, padding_idx)


def layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-05):
    """`input` normalised over its last axes `normalized_shape` (an int or a sequence; zero mean, unit variance), then
    scaled by `weight` and shifted by `bias` (op `layer_norm`)."""
    return _op("layer_norm")(input, normalized_shape, weight, bias, eps)


def group_norm(input, num_groups, weight=None, bias=None, eps=1e-05):
    """`input` [N, C, *] normalised per sample over each of `num_groups` groups of channels, then scaled and shifted
    per channel (op `group_norm`). Channels `num_groups` does not divide are a ValueError."""
    return _op("group_norm")(input, num_groups, weight, bias, eps)


def batch_norm(input, running_mean, running_var, weight=None, bias=None, training=False, momentum=0.1, eps=1e-05):
    """`input` [N, C, *] normalised per channel by the running statistics (by the batch's own, and the running ones
    updated, when `training`), then scaled and shifted (op `batch_norm`). No element gives no element; under
    `training` it is a ValueError."""
    return _op("batch_norm")(input, weight, bias, running_mean, running_var, training, momentum, eps)


def rms_norm(input, normalized_shape, weight=None, eps=None, weight_dtype=None, epsilon=None, out_dtype=None):
    """`input` divided by the root mean square of its last axis, then scaled by `weight` (ops `rms_norm`, `ones`); `eps` None is
    the input dtype's machine epsilon. Normalising over more than the last axis is refused by name."""
    shape = (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
    if len(shape) != 1 or shape[0] != input.shape[-1]:
        raise NotImplementedError(f"nbxtensor.nn.functional.rms_norm: normalized_shape={tuple(shape)}; the library "
                                  f"normalises over the last axis only ({input.shape[-1]})")
    if eps is None:
        eps = epsilon
    if eps is None:
        from nbxtensor.dtype.itemsize import finfo
        eps = finfo(input.nbx_dtype).eps
    if weight is None:
        weight = _op("ones")(shape, dtype=input.nbx_dtype, device=input._device)
    if not _FAST_INIT:
        _init_fast()
    if (
        _op is _ORIG_NN_OP
        and weight_dtype is None
        and out_dtype is None
        and isinstance(input, _NATIVE.NativeTensorBase)
        and isinstance(weight, _NATIVE.NativeTensorBase)
        and _alloc.DeviceAllocator._interceptor is None
        and _alloc.DeviceAllocator._pool_enabled
        and _alloc.DeviceAllocator._pool_enabled_init
        and _alloc._MALLOC_TRACE_FILE is None
        and not _alloc.DeviceAllocator._POOL.ranges
        and _launcher.native_replay_allowed()
        and input._contig
        and weight._contig
        and input._device_idx == weight._device_idx
        and "cpu" not in (input._device, weight._device)     # a host tensor goes to the op, which refuses it by name
    ):
        eps_bits = struct.unpack("<q", struct.pack("<d", float(eps)))[0]
        gen = _alloc.DeviceAllocator._device_generation.get(input._device_idx, 0)
        stream, rt = _launcher._fast_op_stream()
        res = _NATIVE.op_rms_norm_fast(_nt_mod.Tensor, input, weight, eps_bits, stream, gen)
        if res is not None:
            if rt is not None:
                rt.note_dispatch(0)
            return res
        dt_key = (int(input._dtype) << 8) | (int(weight._dtype) & 0xff)
        shape_extra = (eps_bits, len(input._shape), *input._shape, len(weight._shape), *weight._shape)
        return _launcher.record_op_plan(
            6, input._device_idx, dt_key, shape_extra,
            [input, weight], lambda: _op("rms_norm")(input, weight, eps),
        )
    kw = {}
    if weight_dtype is not None:
        kw["weight_dtype"] = weight_dtype
    if out_dtype is not None:
        kw["out_dtype"] = out_dtype
    return _op("rms_norm")(input, weight, eps, **kw)


# --- pooling, resampling, patches ----------------------------------------------------------------------------------

def avg_pool1d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True):
    """The mean over each `kernel_size` window of [N, C, L] or [C, L] (op `avg_pool1d`).
    `ceil_mode` keeps a last window that starts inside
    the input or its left padding; a window that fits nowhere is a ValueError."""
    return _op("avg_pool1d")(input, kernel_size, stride, padding, ceil_mode, count_include_pad)


def avg_pool2d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True,
               divisor_override=None):
    """The mean over each `kernel_size` window of [N, C, H, W] (op `avg_pool2d`).
    `ceil_mode` keeps a last window that starts inside
    the input or its left padding; a window that fits nowhere is a ValueError.
    `count_include_pad` counts the padded entries of a window, never those past the padding."""
    return _op("avg_pool2d")(input, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override)


def adaptive_avg_pool2d(input, output_size):
    """The mean over the windows that cut [N, C, H, W] into `output_size` (op `adaptive_avg_pool2d`). An
    entry None of `output_size` keeps the input's extent; an input of another rank is a ValueError."""
    return _op("adaptive_avg_pool2d")(input, output_size)


def max_pool2d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False):
    """The largest entry of each window of [N, C, H, W], with the flat index of each when `return_indices`
    (ops `max_pool2d` / `max_pool2d_with_indices`).
    `ceil_mode` keeps a last window that starts inside
    the input or its left padding; a window that fits nowhere is a ValueError."""
    if return_indices:
        return _op("max_pool2d_with_indices")(input, kernel_size, stride, padding, dilation, ceil_mode)
    return _op("max_pool2d")(input, kernel_size, stride, padding, dilation, ceil_mode)


def max_pool3d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False):
    """The largest entry of each window of [N, C, D, H, W], with the flat index of each when `return_indices`
    (ops `max_pool3d` / `max_pool3d_with_indices`).
    `ceil_mode` keeps a last window that starts inside
    the input or its left padding; a window that fits nowhere is a ValueError."""
    if return_indices:
        return _op("max_pool3d_with_indices")(input, kernel_size, stride, padding, dilation, ceil_mode)
    return _op("max_pool3d")(input, kernel_size, stride, padding, dilation, ceil_mode)


def interpolate(input, size=None, scale_factor=None, mode="nearest", align_corners=None, recompute_scale_factor=None,
                antialias=False):
    """`input` resampled to `size` or by `scale_factor`, whole or fractional, in `mode`: "nearest" and "nearest-exact"
    ([N, C, L], [N, C, H, W], [N, C, D, H, W]), "linear" ([N, C, L]), "bilinear" ([N, C, H, W]) (op `interpolate`);
    `recompute_scale_factor` and `antialias` are refused."""
    _refuse("nn.functional.interpolate", recompute_scale_factor=recompute_scale_factor, antialias=antialias)
    return _op("interpolate")(input, size, scale_factor, mode, align_corners)


def unfold(input, kernel_size, dilation=1, padding=0, stride=1):
    """The sliding `kernel_size` blocks of [N, C, H, W] as columns [N, C * kh * kw, L] (op `im2col`)."""
    return _op("im2col")(input, kernel_size, dilation, padding, stride)


def fold(input, output_size, kernel_size, dilation=1, padding=0, stride=1):
    """Combine an array of sliding local blocks into a large containing tensor (op `fold`)."""
    return _op("fold")(input, output_size, kernel_size, dilation, padding, stride)


# --- attention and losses ------------------------------------------------------------------------------------------

def _attention_heads(query, key, value, enable_gqa):
    """Refuse the head counts of an attention that do not go together: as many key and value heads as query heads, or,
    under `enable_gqa`, a count the query heads are a whole multiple of."""
    heads, key_heads, value_heads = query.shape[-3], key.shape[-3], value.shape[-3]
    if heads == key_heads == value_heads:
        return
    name = f"scaled_dot_product_attention: {heads} query heads, {key_heads} key heads, {value_heads} value heads"
    if key_heads != value_heads:
        raise ValueError(f"{name}: the key and the value have the same heads")
    if not enable_gqa:
        raise ValueError(f"{name}: one key head serves several query heads only with enable_gqa=True")
    if key_heads == 0 or heads % key_heads:
        raise ValueError(f"{name}: the query heads are a whole multiple of the key heads")


def scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None,
                                 enable_gqa=False, *, k_pre_transposed: bool | None = None,
                                 contract_half: bool = False):
    """softmax(query @ key.T * scale + mask) @ value, `scale` 1 / sqrt(head size) when None (op
    `scaled_dot_product_attention`), over (batch, heads, length, head size). `enable_gqa`: True lets each key and value
    head serve a group of query heads, whose count is then a whole multiple of theirs; False refuses counts that
    differ. `attn_mask`: optional additive floating-point bias, or a boolean mask where True attends and False hides (converted to 0 / -inf;
    integer masks are refused). `contract_half`: the output product's store width the caller decided
    (False: conservative; the raw scores always are). `k_pre_transposed`: the layout of `key` the caller states, True for
    (..., head size, keys), False for (..., keys, head size); None says nothing, the layout is then read from the shapes
    and a square key as long as the query is refused."""
    if len(query.shape) == len(key.shape) == len(value.shape) == 4:
        _attention_heads(query, key, value, enable_gqa)
    contract_half = bool(contract_half)
    if k_pre_transposed is not None:
        k_pre_transposed = bool(k_pre_transposed)
    if not _FAST_INIT:
        _init_fast()
    if (
        _op is _ORIG_NN_OP
        and attn_mask is None
        and dropout_p == 0.0
        and not k_pre_transposed
        and isinstance(query, _NATIVE.NativeTensorBase)
        and isinstance(key, _NATIVE.NativeTensorBase)
        and isinstance(value, _NATIVE.NativeTensorBase)
        and _alloc.DeviceAllocator._interceptor is None
        and _alloc.DeviceAllocator._pool_enabled
        and _alloc.DeviceAllocator._pool_enabled_init
        and _alloc._MALLOC_TRACE_FILE is None
        and not _alloc.DeviceAllocator._POOL.ranges
        and _launcher.native_replay_allowed()
        and query._contig and key._contig and value._contig
        and query._device_idx == key._device_idx == value._device_idx
        and "cpu" not in (query._device, key._device, value._device)     # refused by name in the op
        and query._dtype == key._dtype == value._dtype
        # the plan key holds the shapes and not the layout: it serves the calls where nothing said and False are one
        and len(query._shape) == len(key._shape) == 4
        and query._shape[1] == key._shape[1]                            # the native path shares no key head
        and key._shape[-1] == query._shape[-1]
        and (k_pre_transposed is False or key._shape[-2] != key._shape[-1])
    ):
        causal_i = 1 if is_causal else 0
        scale_bits = 0 if scale is None else struct.unpack("<q", struct.pack("<d", float(scale)))[0]
        gen = _alloc.DeviceAllocator._device_generation.get(query._device_idx, 0)
        stream, rt = _launcher._fast_op_stream()
        # the store width is part of the plan key: a half-store plan is never served to a conservative call
        res = _NATIVE.op_sdpa_fast(
            _nt_mod.Tensor, query, key, value, causal_i, scale_bits, contract_half, stream, gen
        )
        if res is not None:
            if rt is not None:
                rt.note_dispatch(0)
            return res
        shape_extra = (
            causal_i,
            scale_bits,
            len(query._shape), *query._shape,
            len(key._shape), *key._shape,
            len(value._shape), *value._shape,
            int(contract_half),
        )
        return _launcher.record_op_plan(
            4, query._device_idx, int(query._dtype), shape_extra,
            [query, key, value],
            lambda: _op("scaled_dot_product_attention")(query, key, value, attn_mask, dropout_p, is_causal, scale,
                                                        enable_gqa=enable_gqa, k_pre_transposed=k_pre_transposed,
                                                        contract_half=contract_half),
        )
    return _op("scaled_dot_product_attention")(query, key, value, attn_mask, dropout_p, is_causal, scale,
                                               enable_gqa=enable_gqa, k_pre_transposed=k_pre_transposed,
                                               contract_half=contract_half)


def mse_loss(input, target, size_average=None, reduce=None, reduction="mean", weight=None):
    """The squared difference of `input` and `target`, averaged, summed or per entry by `reduction` (op `mse_loss`);
    `weight` is refused. The two are real floating tensors (an integer or bool one is a TypeError) whose shapes
    broadcast (a ValueError otherwise); the answer is in `input`'s dtype. Over no element: an empty tensor of the
    broadcast shape ("none"), 0.0 ("sum"), NaN ("mean")."""
    _refuse("nn.functional.mse_loss", weight=weight)
    return _op("mse_loss")(input, target, _reduction("mse_loss", reduction, size_average, reduce))


def nll_loss(input, target, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction="mean"):
    """The negative log-likelihood of the classes `target` under the log-probabilities `input`, [C], [N, C] or
    [N, C, *], `target` the same shape without C (a ValueError otherwise) (op `nll_loss`). Targets equal to
    `ignore_index` count for nothing; "none" answers in the shape of `target`. Over no element: an empty tensor
    ("none"), 0.0 ("sum"), NaN ("mean")."""
    return _op("nll_loss")(input, target, weight, _reduction("nll_loss", reduction, size_average, reduce),
                           ignore_index)


def normalize(input, p: float = 2.0, dim: int = 1, eps: float = 1e-12, *, out=None):
    """Normalize `input` along `dim` with Lp norm clamped below by `eps` (op `normalize`); a float16 or bfloat16 input
    is divided in float32 and answered in its own dtype."""
    _refuse("normalize", out=out)
    return _op("normalize")(input, p=p, dim=dim, eps=eps)


def lstm(input, hx, params, has_biases: bool = True, num_layers: int = 1, dropout: float = 0.0,
         train: bool = False, bidirectional: bool = False, batch_first: bool = False):
    """Run an LSTM layer sequence (op `lstm`): (output, h_n, c_n), all in `input`'s dtype. A batch of 0 gives empty
    results; a sequence of length 0, or `dropout` under `train`, is a ValueError."""
    return _op("lstm")(
        input,
        hx,
        params,
        has_biases=has_biases,
        num_layers=num_layers,
        dropout=dropout,
        train=train,
        bidirectional=bidirectional,
        batch_first=batch_first,
    )


def fused_moe(gate_scores, hidden_states, gate_weights, up_weights, down_weights, top_k: int, num_experts: int, *,
              activation: str = "silu", **kwargs):
    """Run a routed gated mixture-of-experts layer with activation in ("silu", "gelu", "gelu_tanh") (op `fused_moe`)."""
    return _op("fused_moe")(
        gate_scores,
        hidden_states,
        gate_weights,
        up_weights,
        down_weights,
        top_k,
        num_experts,
        activation=activation,
        **kwargs,
    )


def tiled_conv2d(input_tensor, weight, bias, sh_st, sw_st, pad_h, pad_w, dh, dw, groups, tile_factor, *,
                 contract_half: bool = False):
    """Run band-streaming 2D convolution (op `tiled_conv2d`); `contract_half` its store width (False: conservative)."""
    return _op("tiled_conv2d")(
        input_tensor, weight, bias, sh_st, sw_st, pad_h, pad_w, dh, dw, groups, tile_factor,
        contract_half=contract_half,
    )


def tiled_upsample_conv2d(proxy_or_tensor, weight, bias, stride, padding, dilation,
                          transposed, output_padding, groups, tile_factor, *, contract_half: bool = False):
    """Run fused band-streaming upsample and 2D convolution (op `tiled_upsample_conv2d`); `contract_half` its store
    width (False: conservative)."""
    return _op("tiled_upsample_conv2d")(
        proxy_or_tensor, weight, bias, stride, padding, dilation,
        transposed, output_padding, groups, tile_factor, contract_half=contract_half,
    )


def pool_hidden(hidden, mask, kind: str):
    """Pool hidden states according to `kind` and `mask` (op `pool_hidden`)."""
    return _op("pool_hidden")(hidden, mask, kind)


def gated_delta_rule(*args, **kwargs):
    """Run gated delta rule recurrence (op `gated_delta_rule`)."""
    return _op("gated_delta_rule")(*args, **kwargs)


def gated_delta_rule_shapes(q, k, v, g, beta, state=None) -> tuple:
    """Validate and return `(B, L, Hk, Hv, dk, dv)` for the serial scan (op `gated_delta_rule`)."""
    from nbxtensor._impl.ops.gated_delta_rule import gated_delta_rule_shapes as _shapes
    return _shapes(q, k, v, g, beta, state)


def gated_delta_rule_dtypes(q, k, v, g, beta, state, compute_dtype):
    """Validate and return the resolved compute `DType` for the serial scan (op `gated_delta_rule`)."""
    from nbxtensor._impl.ops.gated_delta_rule import gated_delta_rule_dtypes as _dtypes
    return _dtypes(q, k, v, g, beta, state, compute_dtype)


def gated_delta_rule_scan(
    q,
    k,
    v,
    g,
    beta,
    state=None,
    *,
    qk_l2norm: bool,
    eps: float,
    scale: float,
    compute_dtype,
):
    """Run the serial gated-delta-rule scan directly and return `(o, state_out)` (op `gated_delta_rule`)."""
    from nbxtensor._impl.ops.gated_delta_rule import gated_delta_rule_wrapper
    return gated_delta_rule_wrapper(
        q,
        k,
        v,
        g,
        beta,
        state,
        qk_l2norm=qk_l2norm,
        eps=eps,
        scale=scale,
        compute_dtype=compute_dtype,
    )


def group_norm_statistics(x, num_groups: int, eps: float):
    """Compute group normalization mean and reciprocal std (op `group_norm_statistics`)."""
    return _op("group_norm_statistics")(x, num_groups, eps)


def group_norm_partial_sums(x_slice, num_groups: int):
    """Sum, sum of squares and element count of each group over one slice of a group norm's input, for
    `group_norm_from_sums` (op `group_norm_partial_sums`)."""
    return _op("group_norm_partial_sums")(x_slice, num_groups)


def group_norm_from_sums(sum, sum_sq, count: int, eps: float):
    """Compute group normalization mean and reciprocal std from the lists of every slice's sums, added with the
    rounding compensated, and the total count (op `group_norm_from_sums`)."""
    return _op("group_norm_from_sums")(sum, sum_sq, count, eps)


def group_norm_apply(x, weight, bias, num_groups: int, mean, rstd):
    """Apply group normalization using precomputed `mean` and `rstd` (op `group_norm_apply`)."""
    return _op("group_norm_apply")(x, weight, bias, num_groups, mean, rstd)


def add_inplace(dst, src):
    """Add `src` into `dst` in place (no op: direct elementwise kernel wrapper)."""
    from nbxtensor._impl.ops.elementwise_wrappers import add_inplace_nbx
    return add_inplace_nbx(dst, src)


def l2_normalize(x):
    """L2-normalize a host NumPy array along its last axis (no op: host array helper)."""
    from nbxtensor._impl.ops.embedding_pool import l2_normalize as _fn
    return _fn(x)


def band_streamed_chain(*args, **kwargs):
    """Execute a band-streamed residual chain (no op: tiled chain executor)."""
    from nbxtensor._impl.ops.residual_chain import band_streamed_chain_nbx
    return band_streamed_chain_nbx(*args, **kwargs)


def resolve_chain_weights(*args, **kwargs):
    """Resolve weights for a band-streamed residual chain (no op: chain helper)."""
    from nbxtensor._impl.ops.residual_chain import resolve_chain_weights as _fn
    return _fn(*args, **kwargs)


def make_upsample_proxy_interceptor(*args, **kwargs):
    """Create a proxy interceptor for fused upsample-convolution (no op: proxy factory)."""
    from nbxtensor._impl.ops.fused_upsample_conv import make_upsample_proxy_interceptor as _fn
    return _fn(*args, **kwargs)


def pair(value):
    """Normalize a scalar or 2-tuple into a `(h, w)` pair (no op: tuple helper)."""
    from nbxtensor._impl.ops.fused_upsample_conv import pair as _fn
    return _fn(value)


def tile_starts(extent: int, tile: int, stride: int) -> list:
    """The start of every tile along an axis `extent` long: 0, stride, ... while a whole tile fits, then one flush with
    the far edge unless the grid ends there (no op: tile helper)."""
    from nbxtensor._impl.ops.tiles import tile_starts as _fn
    return _fn(extent, tile, stride)


def tile_window(*args, **kwargs):
    """Return a tile window slice (no op: tile helper)."""
    from nbxtensor._impl.ops.tiles import tile_window as _fn
    return _fn(*args, **kwargs)


def conv3d_chunked(*args, **kwargs):
    """Run chunked 3D convolution (no op: chunked conv3d wrapper)."""
    from nbxtensor._impl.ops.conv_wrappers import conv3d_chunked_wrapper
    return conv3d_chunked_wrapper(*args, **kwargs)
