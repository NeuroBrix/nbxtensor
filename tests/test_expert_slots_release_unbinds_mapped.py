"""Card #3635: ExpertSlotStore.release() must unbind all in-place mapped expert pointers."""
from __future__ import annotations

from unittest.mock import patch

import nbxtensor.memory.expert_slots as es_mod
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.tensor import Tensor


class _FakeResidency:
    def __init__(self, n_slots: int) -> None:
        self.n_slots = n_slots
        self.hits = 0
        self.misses = 0
        self.cleared = False

    def clear(self) -> None:
        self.cleared = True


def _fake_host_triple(base_ptr: int):
    return tuple(
        Tensor.from_raw(base_ptr + i * 4096, (4, 4), DType.bfloat16, "cpu", owns_data=False)
        for i in range(3)
    )


def test_in_place_expert_slot_store_release_unbinds_all_mapped_pointers_across_five_cycles():
    bound_live = set()

    def fake_bind(ptr: int, nbytes: int) -> None:
        bound_live.add(int(ptr))

    def fake_unbind(ptr: int) -> None:
        bound_live.discard(int(ptr))

    with (
        patch.object(es_mod.DA, "set_device", return_value=None),
        patch.object(es_mod.DA, "bind_mapped", side_effect=fake_bind),
        patch.object(es_mod.DA, "unbind_mapped", side_effect=fake_unbind),
    ):
        for cycle in range(5):
            base = 0x7100000000 + cycle * 0x100000
            like = _fake_host_triple(base)
            residency = _FakeResidency(n_slots=4)
            store = es_mod.ExpertSlotStore(residency, device_idx=0, like=like, in_place=True)

            # Acquire 3 distinct experts across 2 layers (9 mapped pointers total).
            store._acquire_in_place(0, [0, 1], 4, lambda e, b=base: _fake_host_triple(b + (e + 1) * 0x4000))
            store._acquire_in_place(1, [2], 4, lambda e, b=base: _fake_host_triple(b + (e + 10) * 0x4000))
            assert len(store._bound) == 3
            assert len(bound_live) == 9

            store.release()
            assert len(store._bound) == 0
            assert len(bound_live) == 0, f"cycle {cycle}: leaked mapped pointers {bound_live}"
            assert residency.cleared is True
