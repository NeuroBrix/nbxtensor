"""The op map's `conv_transpose2d` ran the depthwise convolution (a wrong answer for any caller), and `fold` / `col2im`
had no kernel (a refusal). Each entry is held here, called directly, to torch 2.14's answer for the door cases that
reach it (tests/_lot4_door_goldens.json), and `fold` to its own definition: the inverse of `unfold` summed where
blocks overlap."""
import json
from pathlib import Path

import numpy as np
import pytest

import nbxtensor as nt
from nbxtensor.ops.dispatch import dispatch
from _lot4_door_cases import inputs, CASES

GOLD = json.loads((Path(__file__).parent / "_lot4_door_goldens.json").read_text())["cases"]
SPECS = {cid: specs for cid, _, specs in CASES}


def _torch(case_id):
    want = GOLD[case_id]["answer"]
    return np.asarray(want["data"], dtype=want["dtype"]).reshape(want["shape"])


def _args(case_id):
    return {k: nt.tensor(v) for k, v in inputs(case_id, SPECS[case_id]).items()}


@pytest.mark.parametrize("case_id, call", [
    ("conv_transpose2d", lambda t: dispatch("conv_transpose2d")(t["a"], t["w"], t["b"], 2, 1, 1)),
    ("F.conv_transpose2d_groups",
     lambda t: dispatch("conv_transpose2d")(t["a"], t["w"], None, (2, 1), (1, 0), (1, 0), 2, (1, 2))),
    ("F.fold", lambda t: dispatch("fold")(t["a"], (6, 7), 3, 1, 1, 1)),
    ("F.fold_strided", lambda t: dispatch("col2im")(t["a"], (7, 8), (2, 3), (2, 1), (1, 0), (2, 3))),
])
def test_the_entry_gives_torch_s_answer(case_id, call):
    got = call(_args(case_id)).numpy()
    want = _torch(case_id)
    assert got.shape == want.shape
    assert np.allclose(got, want, rtol=2e-5, atol=2e-6), f"largest difference {np.abs(got - want).max()}"


def test_fold_of_unfold_counts_each_pixel_once_per_block_holding_it():
    image = np.arange(30, dtype=np.float32).reshape(1, 1, 5, 6)
    cols = dispatch("im2col")(nt.tensor(image), (3, 3), (1, 1), (1, 1), (1, 1))
    got = dispatch("fold")(cols, (5, 6), 3, 1, 1, 1).numpy()
    ones = dispatch("im2col")(nt.tensor(np.ones_like(image)), (3, 3), (1, 1), (1, 1), (1, 1))
    count = dispatch("fold")(ones, (5, 6), 3, 1, 1, 1).numpy()
    assert np.array_equal(got, image * count)


def test_fold_refuses_a_block_count_its_size_cannot_hold():
    with pytest.raises(ValueError, match="blocks"):
        dispatch("fold")(nt.zeros(1, 9, 5), (4, 4), 3, 1, 0, 1)
