"""The cases of the torch-named doors (SEP-c lot 4): one expression per case, evaluated with `M` = torch (and `F` =
torch.nn.functional) by the recorder of the goldens (tools/record_the_door_goldens.py, torch 2.14.0 on the
CPU), and with `M` = nbxtensor (`F` = nbxtensor.nn.functional) by the test. Inputs are drawn here, from a seed per case,
as NumPy arrays; each side turns them into its own tensors. Names that draw at random are checked by property in the
test, not here."""
import zlib

import numpy as np

# spec: (kind, shape[, lo, hi]); kinds: f32 normal, pos f32 in (0.1, 2), unit f32 in (-0.9, 0.9), prob f32 in (0, 1),
# i64 / i32 integers in [lo, hi), bool, c64 complex normal
CASES = [
    # pointwise, one tensor in
    ("abs", "M.abs(a)", {"a": ("f32", (3, 5))}),
    ("angle", "M.angle(a)", {"a": ("f32", (7,))}),
    ("bitwise_not", "M.bitwise_not(a)", {"a": ("i32", (9,), -50, 50)}),
    ("ceil", "M.ceil(a)", {"a": ("f32", (4, 4))}),
    ("cos", "M.cos(a)", {"a": ("f32", (4, 4))}),
    ("erf", "M.erf(a)", {"a": ("f32", (4, 4))}),
    ("exp", "M.exp(a)", {"a": ("f32", (4, 4))}),
    ("exp2", "M.exp2(a)", {"a": ("f32", (4, 4))}),
    ("floor", "M.floor(a)", {"a": ("f32", (4, 4))}),
    ("imag", "M.imag(a)", {"a": ("c64", (5,))}),
    ("real", "M.real(a)", {"a": ("c64", (5,))}),
    ("isfinite", "M.isfinite(M.div(a, b))", {"a": ("f32", (12,)), "b": ("i64", (12,), 0, 2)}),
    ("isinf", "M.isinf(M.div(a, b))", {"a": ("f32", (12,)), "b": ("i64", (12,), 0, 2)}),
    ("isnan", "M.isnan(M.sqrt(a))", {"a": ("f32", (12,))}),
    ("log", "M.log(a)", {"a": ("pos", (4, 4))}),
    ("log10", "M.log10(a)", {"a": ("pos", (4, 4))}),
    ("log2", "M.log2(a)", {"a": ("pos", (4, 4))}),
    ("logical_not", "M.logical_not(a)", {"a": ("i64", (10,), -1, 2)}),
    ("neg", "M.neg(a)", {"a": ("f32", (4, 4))}),
    ("reciprocal", "M.reciprocal(a)", {"a": ("pos", (4, 4))}),
    ("round", "M.round(M.mul(a, 4))", {"a": ("f32", (20,))}),
    ("rsqrt", "M.rsqrt(a)", {"a": ("pos", (4, 4))}),
    ("sigmoid", "M.sigmoid(a)", {"a": ("f32", (4, 4))}),
    ("sin", "M.sin(a)", {"a": ("f32", (4, 4))}),
    ("sqrt", "M.sqrt(a)", {"a": ("pos", (4, 4))}),
    ("tan", "M.tan(a)", {"a": ("unit", (4, 4))}),
    ("tanh", "M.tanh(a)", {"a": ("f32", (4, 4))}),
    ("trunc", "M.trunc(M.mul(a, 3))", {"a": ("f32", (12,))}),
    ("view_as_complex", "M.view_as_real(M.view_as_complex(a))", {"a": ("f32", (3, 2))}),
    ("view_as_real", "M.view_as_real(a)", {"a": ("c64", (4,))}),
    # pointwise, two in
    ("add", "M.add(a, b, alpha=2.5)", {"a": ("f32", (3, 4)), "b": ("f32", (3, 4))}),
    ("add_scalar", "M.add(a, 3)", {"a": ("f32", (3, 4))}),
    ("sub", "M.sub(a, b, alpha=0.5)", {"a": ("f32", (3, 4)), "b": ("f32", (4,))}),
    ("mul", "M.mul(a, b)", {"a": ("f32", (3, 4)), "b": ("f32", (3, 1))}),
    ("div", "M.div(a, b)", {"a": ("f32", (3, 4)), "b": ("pos", (3, 4))}),
    ("div_floor", "M.div(a, b, rounding_mode='floor')", {"a": ("f32", (3, 4)), "b": ("pos", (3, 4))}),
    ("div_trunc", "M.div(a, b, rounding_mode='trunc')", {"a": ("f32", (3, 4)), "b": ("pos", (3, 4))}),
    ("floor_divide", "M.floor_divide(a, b)", {"a": ("i64", (9,), -20, 20), "b": ("i64", (9,), 1, 5)}),
    ("remainder", "M.remainder(a, b)", {"a": ("i64", (9,), -20, 20), "b": ("i64", (9,), 1, 5)}),
    ("pow", "M.pow(a, b)", {"a": ("pos", (3, 4)), "b": ("unit", (3, 4))}),
    ("pow_scalar", "M.pow(a, 2)", {"a": ("f32", (3, 4))}),
    ("maximum", "M.maximum(a, b)", {"a": ("f32", (3, 4)), "b": ("f32", (3, 4))}),
    ("minimum", "M.minimum(a, b)", {"a": ("f32", (3, 4)), "b": ("f32", (3, 4))}),
    ("eq", "M.eq(a, b)", {"a": ("i64", (12,), 0, 3), "b": ("i64", (12,), 0, 3)}),
    ("ne", "M.ne(a, b)", {"a": ("i64", (12,), 0, 3), "b": ("i64", (12,), 0, 3)}),
    ("ge", "M.ge(a, b)", {"a": ("f32", (12,)), "b": ("f32", (12,))}),
    ("gt", "M.gt(a, b)", {"a": ("f32", (12,)), "b": ("f32", (12,))}),
    ("le", "M.le(a, b)", {"a": ("f32", (12,)), "b": ("f32", (12,))}),
    ("lt", "M.lt(a, b)", {"a": ("f32", (12,)), "b": ("f32", (12,))}),
    ("logical_and", "M.logical_and(a, b)", {"a": ("bool", (12,)), "b": ("bool", (12,))}),
    ("logical_or", "M.logical_or(a, b)", {"a": ("bool", (12,)), "b": ("bool", (12,))}),
    ("logical_xor", "M.logical_xor(a, b)", {"a": ("bool", (12,)), "b": ("bool", (12,))}),
    ("bitwise_and", "M.bitwise_and(a, b)", {"a": ("i32", (9,), 0, 255), "b": ("i32", (9,), 0, 255)}),
    ("bitwise_or", "M.bitwise_or(a, b)", {"a": ("i32", (9,), 0, 255), "b": ("i32", (9,), 0, 255)}),
    ("bitwise_left_shift", "M.bitwise_left_shift(a, b)", {"a": ("i32", (9,), 0, 255), "b": ("i32", (9,), 0, 8)}),
    ("bitwise_right_shift", "M.bitwise_right_shift(a, b)", {"a": ("i32", (9,), -255, 255), "b": ("i32", (9,), 0, 8)}),
    ("complex", "M.view_as_real(M.complex(a, b))", {"a": ("f32", (5,)), "b": ("f32", (5,))}),
    ("addcdiv", "M.addcdiv(a, b, c, value=0.5)", {"a": ("f32", (3, 4)), "b": ("f32", (3, 4)), "c": ("pos", (3, 4))}),
    ("addcmul", "M.addcmul(a, b, c, value=-2.0)", {"a": ("f32", (3, 4)), "b": ("f32", (3, 4)), "c": ("f32", (3, 4))}),
    ("lerp", "M.lerp(a, b, 0.3)", {"a": ("f32", (3, 4)), "b": ("f32", (3, 4))}),
    ("clamp", "M.clamp(a, -0.5, 0.7)", {"a": ("f32", (3, 4))}),
    ("clamp_min", "M.clamp(a, min=0.1)", {"a": ("f32", (3, 4))}),
    ("clamp_max", "M.clamp(a, max=0.1)", {"a": ("f32", (3, 4))}),
    ("clip", "M.clip(a, -1.0, 1.0)", {"a": ("f32", (3, 4))}),
    ("nan_to_num", "M.nan_to_num(M.div(a, b), nan=7.0)", {"a": ("f32", (12,)), "b": ("i64", (12,), 0, 2)}),
    ("isin", "M.isin(a, b)", {"a": ("i64", (10,), 0, 8), "b": ("i64", (4,), 0, 8)}),
    ("isin_invert", "M.isin(a, b, invert=True)", {"a": ("i64", (10,), 0, 8), "b": ("i64", (4,), 0, 8)}),
    ("bucketize", "M.bucketize(a, M.sort(b)[0])", {"a": ("f32", (10,)), "b": ("f32", (5,))}),
    ("bucketize_right", "M.bucketize(a, M.sort(b)[0], right=True)", {"a": ("f32", (10,)), "b": ("f32", (5,))}),
    # reductions
    ("sum", "M.sum(a)", {"a": ("f32", (4, 5))}),
    ("sum_dim", "M.sum(a, 1, keepdim=True)", {"a": ("f32", (4, 5))}),
    ("sum_dims", "M.sum(a, (0, 2))", {"a": ("f32", (3, 4, 5))}),
    ("mean", "M.mean(a, -1)", {"a": ("f32", (4, 5))}),
    ("prod", "M.prod(a, 1)", {"a": ("unit", (4, 5))}),
    ("amax", "M.amax(a, 0)", {"a": ("f32", (4, 5))}),
    ("amax_all", "M.amax(a)", {"a": ("f32", (4, 5))}),
    ("max_all", "M.max(a)", {"a": ("f32", (4, 5))}),
    ("max_dim", "tuple(M.max(a, 1))", {"a": ("f32", (4, 5))}),
    ("max_other", "M.max(a, b)", {"a": ("f32", (4, 5)), "b": ("f32", (4, 5))}),
    ("min_all", "M.min(a)", {"a": ("f32", (4, 5))}),
    ("min_dim", "tuple(M.min(a, 0, keepdim=True))", {"a": ("f32", (4, 5))}),
    ("argmax", "M.argmax(a)", {"a": ("f32", (4, 5))}),
    ("argmax_dim", "M.argmax(a, 1)", {"a": ("f32", (4, 5))}),
    ("argmin_dim", "M.argmin(a, 0, keepdim=True)", {"a": ("f32", (4, 5))}),
    ("all", "M.all(a)", {"a": ("bool", (4, 5))}),
    ("all_dim", "M.all(a, 1)", {"a": ("bool", (4, 5))}),
    ("any_dim", "M.any(a, 0)", {"a": ("bool", (4, 5))}),
    ("std", "M.std(a, 1)", {"a": ("f32", (4, 6))}),
    ("var_corr0", "M.var(a, 0, correction=0)", {"a": ("f32", (4, 6))}),
    ("norm", "M.norm(a)", {"a": ("f32", (4, 6))}),
    ("norm_dim", "M.norm(a, 2, 1)", {"a": ("f32", (4, 6))}),
    ("cumsum", "M.cumsum(a, 1)", {"a": ("f32", (4, 6))}),
    ("softmax", "M.softmax(a, -1)", {"a": ("f32", (4, 6))}),
    ("sort", "tuple(M.sort(a, 1, descending=True))", {"a": ("f32", (4, 6))}),
    ("bincount", "M.bincount(a, minlength=9)", {"a": ("i64", (20,), 0, 6)}),
    ("histc", "M.histc(a, 8, -1, 1)", {"a": ("f32", (4, 40))}),
    ("histc_own_range", "M.histc(a, bins=5)", {"a": ("f32", (4, 40))}),
    ("nonzero", "M.nonzero(a)", {"a": ("i64", (3, 4, 5), 0, 3)}),
    ("nonzero_1d", "M.nonzero(a)", {"a": ("bool", (40,))}),
    ("trace", "M.trace(a)", {"a": ("f32", (5, 5))}),
    ("numel", "M.numel(a)", {"a": ("f32", (3, 7))}),
    ("equal", "M.equal(a, a)", {"a": ("f32", (3, 7))}),
    ("is_nonzero", "M.is_nonzero(a)", {"a": ("pos", (1,))}),
    # products, convolutions
    ("matmul", "M.matmul(a, b)", {"a": ("f32", (2, 3, 4)), "b": ("f32", (4, 5))}),
    ("mm", "M.mm(a, b)", {"a": ("f32", (3, 4)), "b": ("f32", (4, 5))}),
    ("bmm", "M.bmm(a, b)", {"a": ("f32", (2, 3, 4)), "b": ("f32", (2, 4, 5))}),
    ("mv", "M.mv(a, b)", {"a": ("f32", (3, 4)), "b": ("f32", (4,))}),
    ("dot", "M.dot(a, b)", {"a": ("f32", (7,)), "b": ("f32", (7,))}),
    ("addmm", "M.addmm(c, a, b, beta=0.5, alpha=2.0)", {"c": ("f32", (3, 5)), "a": ("f32", (3, 4)), "b": ("f32", (4, 5))}),
    ("addmv", "M.addmv(c, a, b, beta=0.5, alpha=2.0)", {"c": ("f32", (3,)), "a": ("f32", (3, 4)), "b": ("f32", (4,))}),
    ("addr", "M.addr(c, a, b, beta=0.5, alpha=2.0)", {"c": ("f32", (3, 4)), "a": ("f32", (3,)), "b": ("f32", (4,))}),
    ("baddbmm", "M.baddbmm(c, a, b, beta=0.25, alpha=3.0)", {"c": ("f32", (2, 3, 5)), "a": ("f32", (2, 3, 4)), "b": ("f32", (2, 4, 5))}),
    ("conv1d", "M.conv1d(a, w, b, stride=2, padding=1)", {"a": ("f32", (2, 3, 11)), "w": ("f32", (4, 3, 3)), "b": ("f32", (4,))}),
    ("conv2d", "M.conv2d(a, w, None, 1, 1, 1, 2)", {"a": ("f32", (1, 4, 6, 6)), "w": ("f32", (6, 2, 3, 3))}),
    ("conv_transpose1d", "M.conv_transpose1d(a, w, b, stride=2, padding=1, output_padding=1)", {"a": ("f32", (2, 3, 7)), "w": ("f32", (3, 4, 3)), "b": ("f32", (4,))}),
    # shapes and indexing
    ("reshape", "M.reshape(a, (6, -1))", {"a": ("f32", (3, 4, 2))}),
    ("permute", "M.permute(a, (2, 0, 1))", {"a": ("f32", (3, 4, 2))}),
    ("transpose", "M.transpose(a, 0, 2)", {"a": ("f32", (3, 4, 2))}),
    ("t", "M.t(a)", {"a": ("f32", (3, 4))}),
    ("movedim", "M.movedim(a, 0, -1)", {"a": ("f32", (3, 4, 2))}),
    ("squeeze", "M.squeeze(a)", {"a": ("f32", (3, 1, 2, 1))}),
    ("squeeze_dim", "M.squeeze(a, 1)", {"a": ("f32", (3, 1, 2, 1))}),
    ("unsqueeze", "M.unsqueeze(a, 1)", {"a": ("f32", (3, 2))}),
    ("flatten", "M.flatten(a, 1)", {"a": ("f32", (3, 4, 2))}),
    ("flip", "M.flip(a, (0, 2))", {"a": ("f32", (3, 4, 2))}),
    ("roll", "M.roll(a, 2, 1)", {"a": ("f32", (3, 5))}),
    ("roll_flat", "M.roll(a, -3)", {"a": ("f32", (3, 5))}),
    ("narrow", "M.narrow(a, 1, 1, 3)", {"a": ("f32", (3, 5))}),
    ("select", "M.select(a, 0, 2)", {"a": ("f32", (3, 5))}),
    ("chunk", "tuple(M.chunk(a, 3, 1))", {"a": ("f32", (2, 7))}),
    ("split", "tuple(M.split(a, 3, 1))", {"a": ("f32", (2, 7))}),
    ("split_sizes", "tuple(M.split(a, [2, 5], 1))", {"a": ("f32", (2, 7))}),
    ("tensor_split", "tuple(M.tensor_split(a, 3, 1))", {"a": ("f32", (2, 7))}),
    ("unbind", "tuple(M.unbind(a, 1))", {"a": ("f32", (2, 3))}),
    ("concat", "M.concat([a, b], 1)", {"a": ("f32", (2, 3)), "b": ("f32", (2, 2))}),
    ("atleast_1d", "M.atleast_1d(M.sum(a))", {"a": ("f32", (3,))}),
    ("atleast_2d", "M.atleast_2d(a)", {"a": ("f32", (3,))}),
    ("broadcast_tensors", "tuple(M.broadcast_tensors(a, b))", {"a": ("f32", (3, 1)), "b": ("f32", (1, 4))}),
    ("clone", "M.clone(a)", {"a": ("f32", (3, 4))}),
    ("tril", "M.tril(a, -1)", {"a": ("f32", (4, 4))}),
    ("triu", "M.triu(a, 1)", {"a": ("f32", (4, 4))}),
    ("repeat_interleave", "M.repeat_interleave(a, 2, 0)", {"a": ("f32", (3, 2))}),
    ("repeat_interleave_counts", "M.repeat_interleave(a)", {"a": ("i64", (5,), 0, 4)}),
    ("pixel_shuffle", "M.pixel_shuffle(a, 2)", {"a": ("f32", (1, 8, 3, 3))}),
    ("pixel_unshuffle", "M.pixel_unshuffle(a, 2)", {"a": ("f32", (1, 2, 4, 6))}),
    ("gather", "M.gather(a, 1, i)", {"a": ("f32", (3, 5)), "i": ("i64", (3, 4), 0, 5)}),
    ("index_select", "M.index_select(a, 1, i)", {"a": ("f32", (3, 5)), "i": ("i64", (4,), 0, 5)}),
    ("index_add", "M.index_add(a, 0, i, s, alpha=2.0)", {"a": ("f32", (5, 3)), "i": ("i64", (2,), 0, 5), "s": ("f32", (2, 3))}),
    ("scatter", "M.scatter(a, 1, i, s)", {"a": ("f32", (3, 5)), "i": ("i64", (3, 1), 0, 5), "s": ("f32", (3, 1))}),
    ("scatter_value", "M.scatter(a, 1, i, value=-9.0)", {"a": ("f32", (3, 5)), "i": ("i64", (3, 2), 0, 5)}),
    ("scatter_add", "M.scatter_add(a, 1, i, s)", {"a": ("f32", (3, 5)), "i": ("i64", (3, 6), 0, 5), "s": ("f32", (3, 6))}),
    ("scatter_reduce", "M.scatter_reduce(a, 1, i, s, 'amax', include_self=False)", {"a": ("f32", (3, 5)), "i": ("i64", (3, 6), 0, 5), "s": ("f32", (3, 6))}),
    ("select_scatter", "M.select_scatter(a, s, 0, 1)", {"a": ("f32", (3, 5)), "s": ("f32", (5,))}),
    ("slice_scatter", "M.slice_scatter(a, s, 1, 1, 5, 2)", {"a": ("f32", (3, 5)), "s": ("f32", (3, 2))}),
    # creation by example
    ("zeros_like", "M.zeros_like(a)", {"a": ("f32", (3, 4))}),
    ("ones_like", "M.ones_like(a, dtype=D16)", {"a": ("f32", (3, 4))}),
    ("full_like", "M.full_like(a, 2.5)", {"a": ("f32", (3, 4))}),
    ("empty_like", "M.empty_like(a).shape", {"a": ("f32", (3, 4))}),
    # spectral
    ("stft", "M.view_as_real(M.stft(a, 16, 4, window=w, return_complex=True))", {"a": ("f32", (64,)), "w": ("pos", (16,))}),
    ("stft_nocenter", "M.view_as_real(M.stft(a, 16, 4, window=w, center=False, return_complex=True))", {"a": ("f32", (2, 64)), "w": ("pos", (16,))}),
    ("istft", "M.istft(M.stft(a, 16, 4, window=w, return_complex=True), 16, 4, window=w, length=64)", {"a": ("f32", (64,)), "w": ("pos", (16,))}),
    # draws whose inputs leave no chance: probabilities 0 or 1, one-hot weights
    ("bernoulli", "M.bernoulli(a)", {"a": ("binf", (4, 6))}),
    ("multinomial", "M.multinomial(a, 1)", {"a": ("onehot", (5, 7))}),
    # nn.functional
    ("F.relu", "F.relu(a)", {"a": ("f32", (4, 4))}),
    ("F.conv1d", "F.conv1d(a, w, None, 1, 2, 2)", {"a": ("f32", (1, 2, 9)), "w": ("f32", (3, 2, 3))}),
    ("F.conv3d", "F.conv3d(a, w, b, 1, 1)", {"a": ("f32", (1, 2, 4, 5, 5)), "w": ("f32", (3, 2, 3, 3, 3)), "b": ("f32", (3,))}),
    ("F.conv_transpose1d", "F.conv_transpose1d(a, w, None, 2)", {"a": ("f32", (1, 3, 5)), "w": ("f32", (3, 2, 4))}),
    ("F.pixel_unshuffle", "F.pixel_unshuffle(a, 2)", {"a": ("f32", (1, 1, 4, 4))}),
    ("F.leaky_relu", "F.leaky_relu(a, 0.2)", {"a": ("f32", (4, 4))}),
    ("F.prelu", "F.prelu(a, w)", {"a": ("f32", (2, 3, 4, 5)), "w": ("f32", (3,))}),
    ("F.elu", "F.elu(a, 0.7)", {"a": ("f32", (4, 4))}),
    ("F.celu", "F.celu(a, 1.5)", {"a": ("f32", (4, 4))}),
    ("F.selu", "F.selu(a)", {"a": ("f32", (4, 4))}),
    ("F.gelu", "F.gelu(a)", {"a": ("f32", (4, 4))}),
    ("F.gelu_tanh", "F.gelu(a, approximate='tanh')", {"a": ("f32", (4, 4))}),
    ("F.silu", "F.silu(a)", {"a": ("f32", (4, 4))}),
    ("F.mish", "F.mish(a)", {"a": ("f32", (4, 4))}),
    ("F.sigmoid", "F.sigmoid(a)", {"a": ("f32", (4, 4))}),
    ("F.tanh", "F.tanh(a)", {"a": ("f32", (4, 4))}),
    ("F.softplus", "F.softplus(a, 2.0, 1.0)", {"a": ("f32", (4, 4))}),
    ("F.threshold", "F.threshold(a, 0.1, -3.0)", {"a": ("f32", (4, 4))}),
    ("F.glu", "F.glu(a, 1)", {"a": ("f32", (3, 6))}),
    ("F.softmax", "F.softmax(a, dim=0)", {"a": ("f32", (3, 6))}),
    ("F.log_softmax", "F.log_softmax(a, dim=1)", {"a": ("f32", (3, 6))}),
    ("F.dropout_eval", "F.dropout(a, 0.5, training=False)", {"a": ("f32", (3, 6))}),
    ("F.linear", "F.linear(a, w, b)", {"a": ("f32", (2, 3, 4)), "w": ("f32", (5, 4)), "b": ("f32", (5,))}),
    ("F.embedding", "F.embedding(i, w)", {"i": ("i64", (2, 3), 0, 7), "w": ("f32", (7, 4))}),
    ("F.layer_norm", "F.layer_norm(a, (6,), w, b, 1e-5)", {"a": ("f32", (3, 6)), "w": ("f32", (6,)), "b": ("f32", (6,))}),
    ("F.group_norm", "F.group_norm(a, 2, w, b)", {"a": ("f32", (2, 4, 3, 3)), "w": ("f32", (4,)), "b": ("f32", (4,))}),
    ("F.batch_norm", "F.batch_norm(a, m, v, w, b)", {"a": ("f32", (2, 3, 4)), "m": ("f32", (3,)), "v": ("pos", (3,)), "w": ("f32", (3,)), "b": ("f32", (3,))}),
    ("F.rms_norm", "F.rms_norm(a, (6,), w, 1e-6)", {"a": ("f32", (3, 6)), "w": ("f32", (6,))}),
    ("F.rms_norm_defaults", "F.rms_norm(a, [6])", {"a": ("f32", (3, 6))}),
    ("F.avg_pool2d", "F.avg_pool2d(a, 2, 2, 1, count_include_pad=False)", {"a": ("f32", (1, 2, 5, 5))}),
    ("F.adaptive_avg_pool2d", "F.adaptive_avg_pool2d(a, (2, 3))", {"a": ("f32", (1, 2, 6, 6))}),
    ("F.max_pool2d", "F.max_pool2d(a, 3, 2, 1)", {"a": ("f32", (1, 2, 7, 7))}),
    ("F.max_pool2d_indices", "tuple(F.max_pool2d(a, 2, return_indices=True))", {"a": ("f32", (1, 2, 4, 4))}),
    ("F.max_pool3d", "F.max_pool3d(a, 2)", {"a": ("f32", (1, 2, 4, 4, 4))}),
    ("F.interpolate_nearest", "F.interpolate(a, scale_factor=2)", {"a": ("f32", (1, 2, 3, 3))}),
    ("F.interpolate_bilinear", "F.interpolate(a, size=(5, 7), mode='bilinear', align_corners=False)", {"a": ("f32", (1, 2, 3, 4))}),
    ("F.unfold", "F.unfold(a, 2, padding=1, stride=2)", {"a": ("f32", (1, 2, 5, 5))}),
    ("F.pad", "F.pad(a, (1, 2), value=0.5)", {"a": ("f32", (2, 3))}),
    ("F.conv2d", "F.conv2d(a, w)", {"a": ("f32", (1, 2, 5, 5)), "w": ("f32", (3, 2, 3, 3))}),
    ("F.pixel_shuffle", "F.pixel_shuffle(a, 2)", {"a": ("f32", (1, 4, 2, 2))}),
    ("F.sdpa", "F.scaled_dot_product_attention(q, k, v)", {"q": ("f32", (1, 2, 5, 8)), "k": ("f32", (1, 2, 6, 8)), "v": ("f32", (1, 2, 6, 8))}),
    ("F.sdpa_gqa", "F.scaled_dot_product_attention(q, k[:, :1], v[:, :1], enable_gqa=True)", {"q": ("f32", (1, 2, 5, 8)), "k": ("f32", (1, 2, 6, 8)), "v": ("f32", (1, 2, 6, 8))}),
    ("F.sdpa_causal", "F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=0.3)", {"q": ("f32", (1, 2, 5, 8)), "k": ("f32", (1, 2, 5, 8)), "v": ("f32", (1, 2, 5, 8))}),
    ("F.mse_loss", "F.mse_loss(a, b)", {"a": ("f32", (3, 4)), "b": ("f32", (3, 4))}),
    ("F.mse_loss_none", "F.mse_loss(a, b, reduction='none')", {"a": ("f32", (3, 4)), "b": ("f32", (3, 4))}),
    ("F.nll_loss", "F.nll_loss(F.log_softmax(a, dim=1), t)", {"a": ("f32", (4, 5)), "t": ("i64", (4,), 0, 5)}),
    ("F.nll_loss_sum", "F.nll_loss(F.log_softmax(a, dim=1), t, reduction='sum')", {"a": ("f32", (4, 5)), "t": ("i64", (4,), 0, 5)}),
]

#: the cases whose answers are exact on every backend (integers, booleans, moves of entries, one rounding torch shares):
#: a case is exact when its name, or its name before an "_" suffix, is listed
EXACT = {"abs", "bitwise_not", "bitwise_and", "bitwise_or", "bitwise_left_shift", "bitwise_right_shift", "ceil",
         "floor", "isfinite", "isinf", "isnan", "logical_not", "logical_and", "logical_or", "logical_xor", "neg",
         "round", "trunc", "eq", "ne", "ge", "gt", "le", "lt", "maximum", "minimum", "isin", "bucketize", "remainder",
         "floor_divide", "max", "min", "amax", "argmax", "argmin", "all", "any", "sort", "bincount", "histc",
         "nonzero", "numel", "equal",
         "is_nonzero", "reshape", "permute", "transpose", "t", "movedim", "squeeze", "unsqueeze", "flatten", "flip",
         "roll", "narrow", "select", "chunk", "split", "tensor_split", "unbind", "concat", "atleast_1d", "atleast_2d",
         "broadcast_tensors", "clone", "tril", "triu", "repeat_interleave", "pixel_shuffle", "pixel_unshuffle",
         "gather", "index_select", "scatter", "scatter_add", "scatter_reduce", "select_scatter", "slice_scatter",
         "zeros_like", "ones_like", "full_like", "empty_like", "clamp", "clip", "imag", "real", "view_as_complex",
         "view_as_real", "complex", "angle", "F.relu", "F.threshold", "F.max_pool2d", "F.max_pool3d", "F.unfold",
         "F.pad", "F.pixel_shuffle", "F.pixel_unshuffle", "F.embedding", "bernoulli", "multinomial", "F.dropout_eval", "F.interpolate_nearest"}


def draw(case_id: str, spec):
    """The NumPy array of `spec` for the case `case_id` (its own seed: a case's inputs never move with the list)."""
    rng = np.random.default_rng(zlib.crc32(f"{case_id}/{spec}".encode()))
    kind, shape = spec[0], spec[1]
    if kind == "f32":
        return rng.standard_normal(shape).astype(np.float32)
    if kind == "pos":
        return rng.uniform(0.1, 2.0, shape).astype(np.float32)
    if kind == "unit":
        return rng.uniform(-0.9, 0.9, shape).astype(np.float32)
    if kind == "prob":
        return rng.uniform(0.0, 1.0, shape).astype(np.float32)
    if kind == "i64":
        return rng.integers(spec[2], spec[3], shape, dtype=np.int64)
    if kind == "i32":
        return rng.integers(spec[2], spec[3], shape, dtype=np.int32)
    if kind == "bool":
        return rng.integers(0, 2, shape).astype(bool)
    if kind == "binf":
        return rng.integers(0, 2, shape).astype(np.float32)
    if kind == "onehot":
        out = np.zeros(shape, np.float32)
        out[np.arange(shape[0]), rng.integers(0, shape[1], shape[0])] = 1.0
        return out
    if kind == "c64":
        return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)
    raise ValueError(kind)


def inputs(case_id: str, specs: dict) -> dict:
    return {name: draw(f"{case_id}:{name}", spec) for name, spec in specs.items()}


def exact(case_id: str) -> bool:
    return case_id in EXACT or any(case_id.startswith(name + "_") for name in EXACT)


def encode(value):
    """An answer as JSON: a tensor as {dtype, shape, data} (floats as float32 values), a tuple of them, a number, a
    bool, a shape (a tuple of ints)."""
    if isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, tuple) and all(isinstance(v, int) for v in value):
        return {"shape_of": list(value)}
    if isinstance(value, (tuple, list)):
        return [encode(v) for v in value]
    arr = np.asarray(value)
    return {"dtype": str(arr.dtype), "shape": list(arr.shape), "data": arr.reshape(-1).tolist()}
