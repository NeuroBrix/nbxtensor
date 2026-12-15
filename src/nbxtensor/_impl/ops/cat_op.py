# Rewritten by NeuroBrix (Copyright NeuroBrix, Apache-2.0); derived from FlagGems (Apache-2.0), original notice kept
# Change: rewritten as a pure Triton kernel with no PyTorch import.
# Original notice: the provenance statement in the docstring below, unchanged, and THIRD_PARTY_NOTICES.md.
"""Concatenation - pure @triton.jit kernel.

Ported from FlagGems cat_copy_func_kernel_4 (Apache-2.0 license).
Copies up to 4 input tensors per launch into the correct position
in the output tensor along the cat dimension.
"""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl


from nbxtensor._impl.ops.ew_tile import synthetic, tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.kernel_identity import kernel_identity


def _cat_recipe_for(slots: str):
    """The synthetic recipe of the cat kernel with one input per letter of `slots` (see `_cat_recipe`)."""
    def recipe(S):
        return _cat_recipe(S, slots)
    recipe.count = f"total_elements_{slots[0]}"
    recipe.counts = tuple(f"total_elements_{c}" for c in slots[1:])     # each input's own count
    recipe.description = (f"cat{len(slots)}(total_elements_{slots[0]}, {len(slots)} live inputs over "
                          f"(pre, dim_size_in, dim_prod_post))")
    return recipe


def _cat_recipe(S, slots: str):
    """The synthetic launch of a cat kernel (`ops/ew_synthetic.py`): one input per letter of `slots`, every one live
    (the binary does not know how many of the slots its call site filled), input a of total_elements_a = the
    ladder's count elements, each other one of about as many, every total honouring its own specialization. Each
    input i is read as (pre, dim_size_in_i, dim_prod_post) (small, honouring their specialization; its last pre slab
    partial when its total is not a multiple) and is EXACTLY its total long; the inputs occupy consecutive slots of
    the output's cat dim (dim_offset_i the first slot free, 0 where the variant has a 'D' offset and nothing
    precedes it), so no two writes collide; dim_size_out covers the last. The output's extent is 1 + the largest
    output index any input's last element maps to (the map is increasing in the input's index). The grid is the call
    site's: cdiv(the largest total, tile) x the inputs."""
    from nbxtensor._impl.ops.elementwise_launch import per_tile
    post = S.int("dim_prod_post", 3)
    sizes = {c: S.int(f"dim_size_in_{c}", 2) for c in slots}
    offsets, free = {}, 0
    for c in slots:
        name = f"dim_offset_{c}"
        offsets[c] = 0 if free == 0 and S.attr(name) == "D" else S.int(name, free)
        free = offsets[c] + sizes[c]
    out_dim = S.int("dim_size_out", free)
    totals = {c: (S.n if c == "a" else S.int(f"total_elements_{c}", S.n)) for c in slots}

    def last(c):
        """The output index input c's last element is copied to."""
        i = totals[c] - 1
        return (i // (sizes[c] * post)) * out_dim * post + ((i // post) % sizes[c] + offsets[c]) * post + i % post

    args = {"dim_prod_post": post, "dim_size_out": out_dim,
            "out_ptr": S.buf("out_ptr", max(last(c) for c in slots) + 1)}
    for c in slots:
        args.update({f"dim_size_in_{c}": sizes[c], f"dim_offset_{c}": offsets[c],
                     f"total_elements_{c}": totals[c], f"in_ptr_{c}": S.buf(f"in_ptr_{c}", totals[c])})
    return args, (per_tile(max(totals.values())), len(slots))


_cat_recipe_4 = _cat_recipe_for("abcd")
_cat_recipe_8 = _cat_recipe_for("abcdefgh")
_cat_recipe_16 = _cat_recipe_for("abcdefghijklmnop")


@synthetic(_cat_recipe_4)
@tile_independent
@kernel_identity("cat.copy_4")
@triton.jit
def cat_copy_kernel_4(
    out_ptr,
    in_ptr_a,
    in_ptr_b,
    in_ptr_c,
    in_ptr_d,
    dim_size_in_a,
    dim_size_in_b,
    dim_size_in_c,
    dim_size_in_d,
    dim_size_out,
    dim_prod_post,
    dim_offset_a,
    dim_offset_b,
    dim_offset_c,
    dim_offset_d,
    total_elements_a,
    total_elements_b,
    total_elements_c,
    total_elements_d,
    BLOCK_X: tl.constexpr,
):
    """Copy up to 4 input tensors into their correct positions in the output.

    pid_x indexes blocks within a single input tensor.
    pid_y selects which of the 4 input tensors this program handles.

    The index remapping converts flat input indices to flat output indices
    by splitting into (pre_dim, cat_dim, post_dim) components and applying
    the cat dimension offset.
    """
    pid_x = tl.program_id(0).to(tl.int64)
    pid_y = tl.program_id(1).to(tl.int64)

    # Select the correct input tensor and its metadata
    if pid_y == 0:
        in_ptr = in_ptr_a
    elif pid_y == 1:
        in_ptr = in_ptr_b
    elif pid_y == 2:
        in_ptr = in_ptr_c
    else:
        in_ptr = in_ptr_d

    # The per-input scalars are selected OUTSIDE the pointer branches, by tl.where,
    # which unifies their types: Triton specialises a Python int as int32 when it
    # fits, int64 when it does not, and as a constexpr when it equals 1 - so one
    # input past 2^31 elements beside a small one made the if/elif branches
    # disagree (`Mismatched type for total_elements`, Open-Sora-v2 VAE decode,
    # 2026-09-25), and a `.to(tl.int64)` inside the branches broke on the
    # constexpr form ('int' object has no attribute 'to', Flex.1-alpha).
    dim_size_in = tl.where(pid_y == 0, dim_size_in_a, tl.where(pid_y == 1, dim_size_in_b, tl.where(pid_y == 2, dim_size_in_c, dim_size_in_d)))
    dim_offset = tl.where(pid_y == 0, dim_offset_a, tl.where(pid_y == 1, dim_offset_b, tl.where(pid_y == 2, dim_offset_c, dim_offset_d)))
    total_elements = tl.where(pid_y == 0, total_elements_a, tl.where(pid_y == 1, total_elements_b, tl.where(pid_y == 2, total_elements_c, total_elements_d)))

    block_start = pid_x * BLOCK_X
    offsets = tl.arange(0, BLOCK_X)
    mask = block_start + offsets < total_elements

    idx = block_start + offsets

    # An input element at flat index idx sits in slab pre_idx = idx // (dim_size_in * dim_prod_post) and at offset
    # rem = idx - pre_idx * slab inside it; rem is exactly dim_idx * dim_prod_post + post_idx, so the output index
    # is the slab's start in the output plus the input's own slot of the cat dim plus rem. One 64-bit division per
    # element instead of one division and two moduli (the 64-bit integer division is the cost of this copy on a card
    # whose memory could feed it faster); the same elements are stored at the same places.
    slab = dim_size_in * dim_prod_post
    pre_idx = idx // slab
    rem = idx - pre_idx * slab

    out_idx = (
        pre_idx * dim_size_out * dim_prod_post
        + dim_offset.to(tl.int64) * dim_prod_post
        + rem
    )

    data = tl.load(in_ptr + idx, mask=mask)
    tl.store(out_ptr + out_idx, data, mask=mask)


@synthetic(_cat_recipe_8)
@tile_independent
@kernel_identity("cat.copy_8")
@triton.jit
def cat_copy_kernel_8(
    out_ptr,
    in_ptr_a,
    in_ptr_b,
    in_ptr_c,
    in_ptr_d,
    in_ptr_e,
    in_ptr_f,
    in_ptr_g,
    in_ptr_h,
    dim_size_in_a,
    dim_size_in_b,
    dim_size_in_c,
    dim_size_in_d,
    dim_size_in_e,
    dim_size_in_f,
    dim_size_in_g,
    dim_size_in_h,
    dim_size_out,
    dim_prod_post,
    dim_offset_a,
    dim_offset_b,
    dim_offset_c,
    dim_offset_d,
    dim_offset_e,
    dim_offset_f,
    dim_offset_g,
    dim_offset_h,
    total_elements_a,
    total_elements_b,
    total_elements_c,
    total_elements_d,
    total_elements_e,
    total_elements_f,
    total_elements_g,
    total_elements_h,
    BLOCK_X: tl.constexpr,
):
    """`cat_copy_kernel_4` for up to 8 inputs in one launch: the same index law, program axis 1 selecting
    the input (`cat` picks the narrowest form that holds the inputs left)."""
    pid_x = tl.program_id(0).to(tl.int64)
    pid_y = tl.program_id(1).to(tl.int64)
    if pid_y == 0:
        in_ptr = in_ptr_a
    elif pid_y == 1:
        in_ptr = in_ptr_b
    elif pid_y == 2:
        in_ptr = in_ptr_c
    elif pid_y == 3:
        in_ptr = in_ptr_d
    elif pid_y == 4:
        in_ptr = in_ptr_e
    elif pid_y == 5:
        in_ptr = in_ptr_f
    elif pid_y == 6:
        in_ptr = in_ptr_g
    else:
        in_ptr = in_ptr_h
    # the per-input scalars chosen by tl.where, outside the pointer branches, as in the 4-slot kernel (their
    # widths unify there)
    dim_size_in = tl.where(pid_y == 0, dim_size_in_a,
                  tl.where(pid_y == 1, dim_size_in_b,
                  tl.where(pid_y == 2, dim_size_in_c,
                  tl.where(pid_y == 3, dim_size_in_d,
                  tl.where(pid_y == 4, dim_size_in_e,
                  tl.where(pid_y == 5, dim_size_in_f,
                  tl.where(pid_y == 6, dim_size_in_g,
                  dim_size_in_h)))))))
    dim_offset = tl.where(pid_y == 0, dim_offset_a,
                 tl.where(pid_y == 1, dim_offset_b,
                 tl.where(pid_y == 2, dim_offset_c,
                 tl.where(pid_y == 3, dim_offset_d,
                 tl.where(pid_y == 4, dim_offset_e,
                 tl.where(pid_y == 5, dim_offset_f,
                 tl.where(pid_y == 6, dim_offset_g,
                 dim_offset_h)))))))
    total_elements = tl.where(pid_y == 0, total_elements_a,
                     tl.where(pid_y == 1, total_elements_b,
                     tl.where(pid_y == 2, total_elements_c,
                     tl.where(pid_y == 3, total_elements_d,
                     tl.where(pid_y == 4, total_elements_e,
                     tl.where(pid_y == 5, total_elements_f,
                     tl.where(pid_y == 6, total_elements_g,
                     total_elements_h)))))))
    idx = pid_x * BLOCK_X + tl.arange(0, BLOCK_X)
    mask = idx < total_elements
    slab = dim_size_in * dim_prod_post
    pre_idx = idx // slab
    out_idx = (pre_idx * dim_size_out * dim_prod_post + dim_offset.to(tl.int64) * dim_prod_post
               + (idx - pre_idx * slab))
    tl.store(out_ptr + out_idx, tl.load(in_ptr + idx, mask=mask), mask=mask)


@synthetic(_cat_recipe_16)
@tile_independent
@kernel_identity("cat.copy_16")
@triton.jit
def cat_copy_kernel_16(
    out_ptr,
    in_ptr_a,
    in_ptr_b,
    in_ptr_c,
    in_ptr_d,
    in_ptr_e,
    in_ptr_f,
    in_ptr_g,
    in_ptr_h,
    in_ptr_i,
    in_ptr_j,
    in_ptr_k,
    in_ptr_l,
    in_ptr_m,
    in_ptr_n,
    in_ptr_o,
    in_ptr_p,
    dim_size_in_a,
    dim_size_in_b,
    dim_size_in_c,
    dim_size_in_d,
    dim_size_in_e,
    dim_size_in_f,
    dim_size_in_g,
    dim_size_in_h,
    dim_size_in_i,
    dim_size_in_j,
    dim_size_in_k,
    dim_size_in_l,
    dim_size_in_m,
    dim_size_in_n,
    dim_size_in_o,
    dim_size_in_p,
    dim_size_out,
    dim_prod_post,
    dim_offset_a,
    dim_offset_b,
    dim_offset_c,
    dim_offset_d,
    dim_offset_e,
    dim_offset_f,
    dim_offset_g,
    dim_offset_h,
    dim_offset_i,
    dim_offset_j,
    dim_offset_k,
    dim_offset_l,
    dim_offset_m,
    dim_offset_n,
    dim_offset_o,
    dim_offset_p,
    total_elements_a,
    total_elements_b,
    total_elements_c,
    total_elements_d,
    total_elements_e,
    total_elements_f,
    total_elements_g,
    total_elements_h,
    total_elements_i,
    total_elements_j,
    total_elements_k,
    total_elements_l,
    total_elements_m,
    total_elements_n,
    total_elements_o,
    total_elements_p,
    BLOCK_X: tl.constexpr,
):
    """`cat_copy_kernel_4` for up to 16 inputs in one launch: the same index law, program axis 1 selecting
    the input (`cat` picks the narrowest form that holds the inputs left)."""
    pid_x = tl.program_id(0).to(tl.int64)
    pid_y = tl.program_id(1).to(tl.int64)
    if pid_y == 0:
        in_ptr = in_ptr_a
    elif pid_y == 1:
        in_ptr = in_ptr_b
    elif pid_y == 2:
        in_ptr = in_ptr_c
    elif pid_y == 3:
        in_ptr = in_ptr_d
    elif pid_y == 4:
        in_ptr = in_ptr_e
    elif pid_y == 5:
        in_ptr = in_ptr_f
    elif pid_y == 6:
        in_ptr = in_ptr_g
    elif pid_y == 7:
        in_ptr = in_ptr_h
    elif pid_y == 8:
        in_ptr = in_ptr_i
    elif pid_y == 9:
        in_ptr = in_ptr_j
    elif pid_y == 10:
        in_ptr = in_ptr_k
    elif pid_y == 11:
        in_ptr = in_ptr_l
    elif pid_y == 12:
        in_ptr = in_ptr_m
    elif pid_y == 13:
        in_ptr = in_ptr_n
    elif pid_y == 14:
        in_ptr = in_ptr_o
    else:
        in_ptr = in_ptr_p
    # the per-input scalars chosen by tl.where, outside the pointer branches, as in the 4-slot kernel (their
    # widths unify there)
    dim_size_in = tl.where(pid_y == 0, dim_size_in_a,
                  tl.where(pid_y == 1, dim_size_in_b,
                  tl.where(pid_y == 2, dim_size_in_c,
                  tl.where(pid_y == 3, dim_size_in_d,
                  tl.where(pid_y == 4, dim_size_in_e,
                  tl.where(pid_y == 5, dim_size_in_f,
                  tl.where(pid_y == 6, dim_size_in_g,
                  tl.where(pid_y == 7, dim_size_in_h,
                  tl.where(pid_y == 8, dim_size_in_i,
                  tl.where(pid_y == 9, dim_size_in_j,
                  tl.where(pid_y == 10, dim_size_in_k,
                  tl.where(pid_y == 11, dim_size_in_l,
                  tl.where(pid_y == 12, dim_size_in_m,
                  tl.where(pid_y == 13, dim_size_in_n,
                  tl.where(pid_y == 14, dim_size_in_o,
                  dim_size_in_p)))))))))))))))
    dim_offset = tl.where(pid_y == 0, dim_offset_a,
                 tl.where(pid_y == 1, dim_offset_b,
                 tl.where(pid_y == 2, dim_offset_c,
                 tl.where(pid_y == 3, dim_offset_d,
                 tl.where(pid_y == 4, dim_offset_e,
                 tl.where(pid_y == 5, dim_offset_f,
                 tl.where(pid_y == 6, dim_offset_g,
                 tl.where(pid_y == 7, dim_offset_h,
                 tl.where(pid_y == 8, dim_offset_i,
                 tl.where(pid_y == 9, dim_offset_j,
                 tl.where(pid_y == 10, dim_offset_k,
                 tl.where(pid_y == 11, dim_offset_l,
                 tl.where(pid_y == 12, dim_offset_m,
                 tl.where(pid_y == 13, dim_offset_n,
                 tl.where(pid_y == 14, dim_offset_o,
                 dim_offset_p)))))))))))))))
    total_elements = tl.where(pid_y == 0, total_elements_a,
                     tl.where(pid_y == 1, total_elements_b,
                     tl.where(pid_y == 2, total_elements_c,
                     tl.where(pid_y == 3, total_elements_d,
                     tl.where(pid_y == 4, total_elements_e,
                     tl.where(pid_y == 5, total_elements_f,
                     tl.where(pid_y == 6, total_elements_g,
                     tl.where(pid_y == 7, total_elements_h,
                     tl.where(pid_y == 8, total_elements_i,
                     tl.where(pid_y == 9, total_elements_j,
                     tl.where(pid_y == 10, total_elements_k,
                     tl.where(pid_y == 11, total_elements_l,
                     tl.where(pid_y == 12, total_elements_m,
                     tl.where(pid_y == 13, total_elements_n,
                     tl.where(pid_y == 14, total_elements_o,
                     total_elements_p)))))))))))))))
    idx = pid_x * BLOCK_X + tl.arange(0, BLOCK_X)
    mask = idx < total_elements
    slab = dim_size_in * dim_prod_post
    pre_idx = idx // slab
    out_idx = (pre_idx * dim_size_out * dim_prod_post + dim_offset.to(tl.int64) * dim_prod_post
               + (idx - pre_idx * slab))
    tl.store(out_ptr + out_idx, tl.load(in_ptr + idx, mask=mask), mask=mask)
