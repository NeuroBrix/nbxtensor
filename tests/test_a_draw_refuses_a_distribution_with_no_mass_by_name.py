"""A seeded draw refuses, by name, a distribution it cannot sample (every logit masked to -inf, a NaN logit or a +inf
logit), instead of selecting a token from it. A refused distribution consumes no
draw of the stream, so the stream stays in step with the other engine's. A valid distribution that holds masked
(-inf) logits is drawn as before."""
from __future__ import annotations

import numpy as np
import pytest

from nbxtensor.errors import UnusableDistribution
from nbxtensor.random.seeded_draw import SeededDrawStream

NEG = -np.inf


@pytest.mark.parametrize("logits", [[NEG, NEG], [NEG, NEG, NEG, NEG], [0.5, np.nan, 1.0], [0.5, np.inf, 1.0]],
                         ids=["two_masked", "all_masked", "a_nan_logit", "a_pos_inf_logit"])
def test_draw_refuses_it_and_consumes_no_draw(logits):
    stream = SeededDrawStream(7)
    with pytest.raises(UnusableDistribution, match="not finite"):
        stream.draw(logits, temperature=1.0)
    assert stream.draws == 0


@pytest.mark.parametrize("logits", [[NEG, NEG, NEG], [0.5, np.nan, 1.0], [0.5, np.inf, 1.0]],
                         ids=["all_masked", "a_nan_logit", "a_pos_inf_logit"])
def test_draw_chattts_refuses_it_and_consumes_no_draw(logits):
    stream = SeededDrawStream(7)
    with pytest.raises(UnusableDistribution, match="not finite"):
        stream.draw_chattts(logits, temperature=1.0, top_p=1.0, top_k=0)
    assert stream.draws == 0


def test_a_refusal_is_a_value_error():
    assert issubclass(UnusableDistribution, ValueError)


def test_masked_logits_in_a_valid_distribution_are_drawn_as_before():
    logits = [NEG, 2.0, NEG, 1.0]
    for draw in ("draw", "draw_chattts"):
        stream = SeededDrawStream(11)
        kwargs = dict(temperature=1.0) if draw == "draw" else dict(temperature=1.0, top_p=1.0, top_k=0)
        picks = {getattr(stream, draw)(logits, **kwargs) for _ in range(64)}
        assert picks <= {1, 3} and stream.draws == 64, (draw, picks)


UNUSABLE = [[NEG, NEG], [0.5, np.nan, 1.0], [0.5, np.inf, 1.0]]
UNUSABLE_IDS = ["all_masked", "a_nan_logit", "a_pos_inf_logit"]


@pytest.mark.parametrize("logits", UNUSABLE, ids=UNUSABLE_IDS)
@pytest.mark.parametrize("temperature", [0.0, -1.0], ids=["zero", "negative"])
def test_a_greedy_draw_refuses_it_too(logits, temperature):
    for draw, kwargs in (("draw", {}), ("draw_chattts", dict(top_p=1.0, top_k=0))):
        stream = SeededDrawStream(7)
        with pytest.raises(UnusableDistribution, match="not finite"):
            getattr(stream, draw)(logits, temperature=temperature, **kwargs)
        assert stream.draws == 0, draw


@pytest.mark.parametrize("filters", [dict(top_k=1), dict(top_p=0.5), dict(top_k=2, top_p=0.9)],
                         ids=["top_k", "top_p", "both"])
def test_a_nan_logit_is_refused_before_a_filter_can_mask_it(filters):
    stream = SeededDrawStream(7)
    with pytest.raises(UnusableDistribution, match="not finite"):
        stream.draw([0.5, np.nan, 1.0], temperature=1.0, **filters)
    assert stream.draws == 0
    stream = SeededDrawStream(7)
    with pytest.raises(UnusableDistribution, match="not finite"):
        stream.draw_chattts([0.5, np.nan, 1.0, 0.2], temperature=1.0, top_p=filters.get("top_p", 1.0),
                            top_k=filters.get("top_k", 0), min_tokens_to_keep=1)
    assert stream.draws == 0


def test_a_temperature_that_overflows_a_logit_is_refused():
    stream = SeededDrawStream(7)
    with pytest.raises(UnusableDistribution, match="not finite"):
        stream.draw([1e300, 0.0], temperature=1e-10)
    assert stream.draws == 0


def test_masking_the_only_finite_logit_for_eos_is_refused():
    stream = SeededDrawStream(7)
    with pytest.raises(UnusableDistribution, match="not finite"):
        stream.draw_chattts([NEG, 2.0, NEG], temperature=1.0, top_p=1.0, top_k=0, eos_masked=True, eos_id=1)
    assert stream.draws == 0


def test_a_greedy_draw_of_a_valid_distribution_is_unchanged():
    logits = [NEG, 2.0, NEG, 3.0, 1.0]
    assert SeededDrawStream(3).draw(logits, temperature=0.0) == 3
    assert SeededDrawStream(3).draw_chattts(logits, temperature=0.0, top_p=1.0, top_k=0) == 3
