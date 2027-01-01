"""Run by `test_the_chunked_gated_delta_rule_is_its_oracle_on_the_interpreter` in a child process started with
TRITON_INTERPRET=1 (Triton's interpreter must be chosen before Triton is imported, so never in the test's process):
the three chunked kernels launched on NumPy CPU buffers, each pinned to ONE of its configurations (the interpreter has
no timer to tune with, and a pinned configuration is the one the case names), against the float64 oracle.

argv[1] is a JSON list of cases; one JSON line per case goes to stdout: the case and its deviations. A case:
    B, L, Hk, Hv, dk, dv, dtype ("float32" | "float16"), seed, nonzero (a non-zero start state), cfg (the index of the
    configuration each kernel is pinned to, modulo its count), cut (null, or the length after which the chunked form
    hands its state to a second chunked call), oracle_cut (null, or the length up to which the oracle runs, its state
    rounded to float32 then handed to the chunked form: the state a serial scan hands over), decay_max (optional, 0.1 when absent:
    the bound of the decay the draw uses).
"""
import json
import os
import sys


def _main():
    if os.environ.get("TRITON_INTERPRET") != "1":
        raise SystemExit("_chunked_interpreter_run.py: run me with TRITON_INTERPRET=1 (the test does)")

    import numpy as np

    from _delta_rule_draw import draw
    from nbxtensor._impl.ops import gated_delta_rule_chunked as C
    from nbxtensor.ops.oracles import fp64 as O

    KERNELS = ("gated_delta_rule_chunk_prepare_kernel", "gated_delta_rule_chunk_state_kernel",
               "gated_delta_rule_chunk_output_kernel")
    NUMPY = {"float32": np.float32, "float16": np.float16}


    class _InterpStorage:
        def __init__(self, arr):
            self._arr = arr

        def data_ptr(self):
            return self._arr.ctypes.data

        def cpu(self):
            return self

        def copy_(self, other):
            if other._arr is not self._arr:
                np.copyto(self._arr, other._arr)


    class _InterpBuffer:
        """Contiguous NumPy host buffer exposing the minimal protocol Triton's CPU interpreter expects."""

        def __init__(self, arr, dtype_name=None, offset=0, shape=None, strides=None):
            self._arr = np.ascontiguousarray(arr)
            self._dtype_name = dtype_name or str(self._arr.dtype)
            self._offset = offset
            self._shape = tuple(self._arr.shape) if shape is None else tuple(shape)
            self._strides = tuple(s // self._arr.itemsize for s in self._arr.strides) if strides is None else tuple(strides)
            self._storage = _InterpStorage(self._arr)

        @property
        def dtype(self):
            return self._dtype_name

        @property
        def shape(self):
            return self._shape

        def size(self, dim=None):
            return self._shape if dim is None else self._shape[dim]

        def stride(self, dim=None):
            return self._strides if dim is None else self._strides[dim]

        def storage_offset(self):
            return self._offset

        def data_ptr(self):
            return self._arr.ctypes.data + self._offset * self._arr.itemsize

        def untyped_storage(self):
            return self._storage

        def new_empty(self, *_a, **_k):
            return _InterpBuffer(self._arr, self._dtype_name)

        def set_(self, storage, offset, size, stride):
            self._arr = storage._arr
            self._storage = storage
            self._offset = offset
            self._shape = tuple(size)
            self._strides = tuple(stride)
            return self

        def numpy(self):
            return self._arr


    class Pinned:
        """A tuned kernel launched at one of its configurations, its grid formed from that configuration's tiles."""

        def __init__(self, tuner, cfg):
            self.fn, self.cfg = tuner.fn, cfg

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                meta = dict(kwargs, **self.cfg.kwargs)
                return self.fn[grid(meta) if callable(grid) else grid](*args, **meta)
            return launch


    TUNERS = {n: getattr(C, n) for n in KERNELS}


    def pin(index):
        for n, tuner in TUNERS.items():
            setattr(C, n, Pinned(tuner, tuner.configs[index % len(tuner.configs)]))


    def chunked(q, k, v, g, beta, s, dt, attrs):
        B, L, Hk, dk = q.shape
        Hv, dv = v.shape[2:]
        t = lambda a, d: _InterpBuffer(np.ascontiguousarray(a.astype(d)))
        out = _InterpBuffer(np.empty((B, L, Hv, dv), dtype=NUMPY[dt]))
        so = _InterpBuffer(np.empty((B, Hv, dk, dv), dtype=np.float32))
        ws = {n: _InterpBuffer(np.empty(sh, dtype=np.float32)) for n, sh in C.gated_delta_rule_chunked_workspace(B, L, Hv, dk, dv).items()}
        C.gated_delta_rule_chunked_launch(t(q, NUMPY[dt]), t(k, NUMPY[dt]), t(v, NUMPY[dt]), t(g, np.float32),
                                          t(beta, NUMPY[dt]), None if s is None else t(s, np.float32), out, so, ws, **attrs)
        return out.numpy().astype(np.float32), so.numpy()


    def run(case):
        B, L, Hk, Hv, dk, dv, dt = (case[n] for n in ("B", "L", "Hk", "Hv", "dk", "dv", "dtype"))
        attrs = dict(qk_l2norm=True, eps=1e-6, scale=dk ** -0.5)
        pin(case["cfg"])
        q, k, v, g, beta, s = draw(B, L, Hk, Hv, dk, dv, case["seed"], case["nonzero"], decay_max=case.get("decay_max", 0.1))
        # the oracle reads what the kernels read: q, k, v and beta at the case's dtype, g and the state float32
        q, k, v, beta = (a.astype(NUMPY[dt]).astype(np.float32) for a in (q, k, v, beta))
        ref_o, ref_s = O.delta_rule_oracle(q, k, v, g, beta, s, **attrs)()
        cut, ocut = case.get("cut"), case.get("oracle_cut")
        if ocut is not None:                        # the oracle runs [0, ocut), the chunked form from its float32 state
            _, mid = O.delta_rule_oracle(*(a[:, :ocut] for a in (q, k, v, g, beta)), s, **attrs)()
            out, so = chunked(*(a[:, ocut:] for a in (q, k, v, g, beta)), np.asarray(mid, np.float32), dt, attrs)
            ref_o = np.asarray(ref_o)[:, ocut:]
        elif cut is not None:                       # chunked over [0, cut), then chunked over [cut, L) from its state
            o1, s1 = chunked(*(a[:, :cut] for a in (q, k, v, g, beta)), s, dt, attrs)
            o2, so = chunked(*(a[:, cut:] for a in (q, k, v, g, beta)), s1, dt, attrs)
            out = np.concatenate([o1, o2], 1)
        else:
            out, so = chunked(q, k, v, g, beta, s, dt, attrs)
        return dict(case, out=float(O.oracle_deviation(out, ref_o)), state=float(O.oracle_deviation(so, ref_s)),
                    shape=list(out.shape))


    for c in json.loads(sys.argv[1]):
        print(json.dumps(run(c)), flush=True)


if __name__ == "__main__":
    _main()
