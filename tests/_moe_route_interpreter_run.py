"""Run by `test_the_moe_route_over_tokens_is_its_plain_reference_on_the_interpreter` in a child process started with
TRITON_INTERPRET=1 (Triton's interpreter must be chosen before Triton is imported, so never in the test's process):
the routing kernel launched through the op's own launch (`moe_route._launch`) on NumPy CPU buffers, pinned to ONE of
its configurations (the interpreter has no timer to tune with; the case names which).

argv[1] is a JSON list of cases; one JSON line per case goes to stdout: the indices and weights of the ONE launch over
every row, and whether each row launched ALONE gives the same bytes. A case: E, H, B (null: hidden [T, H]), T, dtype
("float32" | "float16" | "bfloat16"), seed, bias_mean (null: no bias), zero_rows (rows of hidden set to zero: every
logit 0, an exact tie), cfg, attrs (the op's attributes).
"""
import json
import os
import sys


def _main():
    if os.environ.get("TRITON_INTERPRET") != "1":
        raise SystemExit("_moe_route_interpreter_run.py: run me with TRITON_INTERPRET=1 (the test does)")

    import numpy as np

    from _moe_route_draw import draw
    from nbxtensor._impl.ops import moe_route as R
    from nbxtensor.dtype.convert import f32_to_bf16_bits

    TUNER = R.moe_route_kernel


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
        """NumPy host buffer (contiguous or strided view) exposing the protocol Triton's CPU interpreter expects."""

        def __init__(self, arr, dtype_name=None, offset=0, shape=None, strides=None, storage=None):
            self._arr = arr
            self._dtype_name = dtype_name or str(arr.dtype)
            self._offset = offset
            self._shape = tuple(arr.shape) if shape is None else tuple(shape)
            self._strides = tuple(s // arr.itemsize for s in arr.strides) if strides is None else tuple(strides)
            self._storage = _InterpStorage(arr) if storage is None else storage

        @property
        def dtype(self):
            return self._dtype_name

        @property
        def shape(self):
            return self._shape

        def dim(self):
            return len(self._shape)

        def size(self, dim=None):
            return self._shape if dim is None else self._shape[dim]

        def stride(self, dim=None):
            return self._strides if dim is None else self._strides[dim]

        def storage_offset(self):
            return self._offset

        def data_ptr(self):
            return self._storage.data_ptr() + self._offset * self._arr.itemsize

        def untyped_storage(self):
            return self._storage

        def new_empty(self, *_a, **_k):
            return _InterpBuffer(self._arr, self._dtype_name, storage=self._storage)

        def set_(self, storage, offset, size, stride):
            self._arr = storage._arr
            self._storage = storage
            self._offset = offset
            self._shape = tuple(size)
            self._strides = tuple(stride)
            return self

        def numpy(self):
            return self._arr


    def _as_buf(arr, dtype_name):
        if dtype_name == "bfloat16":
            bits = f32_to_bf16_bits(np.ascontiguousarray(arr, np.float32))
            return _InterpBuffer(np.ascontiguousarray(bits), "bfloat16")
        return _InterpBuffer(np.ascontiguousarray(arr, dtype=np.dtype(dtype_name)), dtype_name)


    def _as_view(arr, dtype_name, base_storage=None):
        base = np.ascontiguousarray(arr) if base_storage is None else base_storage._arr
        storage = _InterpStorage(base) if base_storage is None else base_storage
        offset = (arr.ctypes.data - base.ctypes.data) // arr.itemsize
        strides = tuple(s // arr.itemsize for s in arr.strides)
        return _InterpBuffer(base, dtype_name, offset=offset, shape=arr.shape, strides=strides, storage=storage)


    class Pinned:
        """The tuned kernel launched at one of its configurations."""

        def __init__(self, tuner, cfg):
            self.fn, self.cfg = tuner.fn, cfg

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                return self.fn[grid](*args, **dict(kwargs, **self.cfg.kwargs))
            return launch


    def route(hidden, w, b, case):
        """One launch over hidden's rows: (indices [rows, k], weights [rows, k]) as host arrays."""
        a, E, H = case["attrs"], case["E"], case["H"]
        B, T = (1,) + tuple(hidden.shape[:1]) if hidden.dim() == 2 else tuple(hidden.shape[:2])
        idx = _InterpBuffer(np.empty((B * T, a["top_k"]), dtype=np.int64))
        wt = _InterpBuffer(np.empty((B * T, a["top_k"]), dtype=np.float32))
        R._launch(hidden, w, b, idx, wt, B, T, H, E, **a)
        return idx.numpy(), wt.numpy()


    def run(case):
        R.moe_route_kernel = Pinned(TUNER, TUNER.configs[case["cfg"] % len(TUNER.configs)])
        B, T, E, H, dt = case["B"], case["T"], case["E"], case["H"], case["dtype"]
        x, w, b = draw((B or 1) * T, E, H, case["seed"], case["bias_mean"])
        x[case["zero_rows"]] = 0.0
        x_raw = f32_to_bf16_bits(np.ascontiguousarray(x, np.float32)) if dt == "bfloat16" else np.ascontiguousarray(x, np.dtype(dt))
        x_shaped = x_raw if B is None else x_raw.reshape(B, T, H)
        if case.get("pad"):       # a view with a batch stride wider than T rows: a slice of a longer buffer
            buf = np.zeros((B, T + case["pad"], H), dtype=x_raw.dtype)
            buf[:, :T] = x_shaped
            storage = _InterpStorage(buf)
            hidden = _as_view(buf[:, :T], dt, base_storage=storage)
            assert hidden.stride(0) != T * hidden.stride(1)
        else:
            hidden = _InterpBuffer(np.ascontiguousarray(x_shaped), dt)
        wd = _as_buf(w, dt)
        bd = None if b is None else _InterpBuffer(np.ascontiguousarray(b, np.float32))
        idx, wt = route(hidden, wd, bd, case)
        rows = x_raw.reshape(-1, H)
        alone = [route(_InterpBuffer(np.ascontiguousarray(rows[r:r + 1]), dt), wd, bd, case) for r in range(rows.shape[0])]
        same = [bool(np.array_equal(i[0], idx[r]) and wt[r].tobytes() == v[0].tobytes())
                for r, (i, v) in enumerate(alone)]
        return {"idx": idx.tolist(), "wt": wt.astype(np.float64).tolist(), "alone_same_bytes": same}


    for c in json.loads(sys.argv[1]):
        print(json.dumps(run(c)), flush=True)


if __name__ == "__main__":
    _main()
