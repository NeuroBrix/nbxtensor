# Rewritten by NeuroBrix (Copyright NeuroBrix, Apache-2.0); derived from FlagGems (Apache-2.0), original notice kept
# Change: rewritten as a pure Triton kernel with no PyTorch import.
# Original notice: the provenance statement in the docstring below, unchanged, and THIRD_PARTY_NOTICES.md.
"""Embedding lookup — pure @triton.jit kernel. Ported from FlagGems (Apache 2.0)."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl
from nbxtensor._impl.kernel_identity import kernel_identity

#: The contract this kernel enforces: the message the wrapper registers as the kernel's fault code (`backend/faults.fault_channel`).
EMBEDDING_OOB = "embedding: index out of range"


@kernel_identity("embedding")
@triton.jit
def embedding_kernel(
    output_ptr, indices_ptr, weight_ptr,
    V, fault_ptr,
    FAULT_CODE: tl.constexpr,
    N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Embedding forward: output[i] = weight[indices[i]].

    indices: [M] (flattened)
    weight: [V = num_embeddings, N]
    output: [M, N]

    An id outside [0, V) is a broken contract where torch's embedding
    raises, and the port read the weight row at that address, silently
    (D-GATHER-SCATTER-OOB-SILENT, promoted to correctness 2026-09-02).

    It is refused through the fault word (`backend/faults.fault_channel`), ARMED on every backend: each out-of-range lane stores its
    code, predicated on that lane, and the word is read at the next sync or device-to-host read. No `debug=True`
    and no `tl.device_assert`: Triton's debug mode also arms its integer-overflow sanitizer over the index
    arithmetic, a hot-path cost (2026-12-03). (The Metal backend discards a
    device assert's predicate, measured 2026-09-10: this kernel read 4 floats past a 24-float weight there before the
    word existed.)

    The address is also made LEGAL before it is used. That is not a
    fallback and it does not rescue the run — the run refuses at the
    next observation either way. It is there because the refusal is
    asynchronous on every backend, and a kernel must not corrupt memory in
    the interval before it arrives.
    """
    pid = tl.program_id(0).to(tl.int64)
    output_ptr += pid * N
    indices_ptr += pid

    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    row_idx = tl.load(indices_ptr)
    in_range = (row_idx >= 0) & (row_idx < V)
    if FAULT_CODE != 0:
        if not in_range:
            tl.store(fault_ptr, FAULT_CODE)

    weight_ptr += tl.where(in_range, row_idx, 0) * N
    embedding_weight = tl.load(weight_ptr + cols, mask & in_range, other=0.0)
    tl.store(output_ptr + cols, embedding_weight, mask)
