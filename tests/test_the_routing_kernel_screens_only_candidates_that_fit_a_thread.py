"""The routing kernel screens only the candidates whose loop fits the registers of a thread.

Truly cold on a V100 at 256 experts, the three candidates holding 259 to 261 values a thread (BLOCK_H 64 over 2 warps,
128 over 2 and over 4) each reached the 120 s compile bound, and every softmax top-k case paid 386 s of screen; the nine
that fit compiled in 0.3 to 6.4 s."""
from pathlib import Path

import pytest
import yaml

import nbxtensor
import nbxtensor._impl.ops.wrappers as W
from nbxtensor._impl.ops import moe_route as M

VOLTA = Path(nbxtensor.__file__).resolve().parent / "backend" / "devices" / "nvidia" / "volta.yml"
#: the certified Volta table's winners (experts, BLOCK_H, warps), every dtype of its eight keys
CERTIFIED = [(160, 128, 8), (256, 128, 8), (256, 64, 8), (64, 32, 8), (64, 128, 4)]


def _facts(monkeypatch, memory):
    real = W._arch_param
    monkeypatch.setattr(W, "_arch_param",
                        lambda section, key, default: memory.get(key, default) if section == "memory"
                        else real(section, key, default))


@pytest.fixture
def volta(monkeypatch):
    memory = yaml.safe_load(VOLTA.read_text())["memory"]
    assert memory["max_registers_per_thread"] == 255 and memory["warp_size"] == 32
    _facts(monkeypatch, memory)


def _block_e(experts):
    return 1 << (experts - 1).bit_length()


def _kept(block_e):
    return {(c.kwargs["BLOCK_H"], c.num_warps) for c in M.prune_route_configs(list(M._MOE_ROUTE_CONFIGS), {},
                                                                             BLOCK_E=block_e)}


def test_at_256_experts_the_three_that_never_compiled_are_the_ones_removed(volta):
    every = {(c.kwargs["BLOCK_H"], c.num_warps) for c in M._MOE_ROUTE_CONFIGS}
    assert every - _kept(256) == {(64, 2), (128, 2), (128, 4)}


@pytest.mark.parametrize("experts, block_h, warps", CERTIFIED)
def test_every_certified_winner_is_still_a_candidate(volta, experts, block_h, warps):
    assert (block_h, warps) in _kept(_block_e(experts))


def test_a_profile_without_a_per_thread_bound_prunes_nothing(monkeypatch):
    _facts(monkeypatch, {"warp_size": 32})
    assert len(_kept(256)) == len(M._MOE_ROUTE_CONFIGS)


def test_a_key_no_candidate_fits_runs_the_lightest_candidate(volta):
    assert _kept(1 << 16) == {(16, 8)}


def test_the_routing_kernel_is_screened_through_the_rule():
    assert getattr(M.moe_route_kernel, "early_config_prune", None) is M.prune_route_configs
