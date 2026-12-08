"""The gated delta rule's witness for its tests: the recurrence token by token in float64, written apart from the
library (the decay, the correction, the rank-one write, the read after the write). Its exact identities hold on it
because it sums term for term; the library's chunked reference sums over a chunk, so it meets this witness within a
few ulps of the magnitude, never bit for bit."""
import numpy as np


def recurrence(q, k, v, g, beta, state, *, qk_l2norm, eps, scale):
    """The witness: the gated delta rule token by token, in float64 (never the library's code)."""
    q, k, v, g, beta = (x.astype(np.float64) for x in (q, k, v, g, beta))
    B, L, Hk, dk = q.shape
    Hv, dv = v.shape[2], v.shape[3]
    q, k = np.repeat(q, Hv // Hk, axis=2), np.repeat(k, Hv // Hk, axis=2)
    if qk_l2norm:
        q = q / np.sqrt((q * q).sum(-1, keepdims=True) + eps)
        k = k / np.sqrt((k * k).sum(-1, keepdims=True) + eps)
    q = q * scale
    s = np.zeros((B, Hv, dk, dv)) if state is None else state.astype(np.float64).copy()
    out = np.empty((B, L, Hv, dv))
    for t in range(L):
        s *= np.exp(g[:, t])[:, :, None, None]
        u = (v[:, t] - np.einsum("bhkv,bhk->bhv", s, k[:, t])) * beta[:, t][:, :, None]
        s += np.einsum("bhk,bhv->bhkv", k[:, t], u)
        out[:, t] = np.einsum("bhkv,bhk->bhv", s, q[:, t])
    return out, s


#: How far the chunked float64 reference may sit from the term-for-term witness, in float64 ulps of the magnitude: the
#: chunked form sums over a chunk (and numpy's einsum may fuse a multiply into its add, one rounding fewer).
ULPS_BOUND = 4


def ulps_of_magnitude(got, want) -> float:
    """The largest deviation of `got` from `want`, in float64 ulps of `want`'s largest magnitude."""
    return float(np.abs(got - want).max() / (np.finfo(np.float64).eps * np.abs(want).max()))
