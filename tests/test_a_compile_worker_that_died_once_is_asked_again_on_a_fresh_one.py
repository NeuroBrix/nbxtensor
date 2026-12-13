"""A compile worker that dies on a candidate is asked once more on a fresh process; a second death is raised, never excluded.

A served first restore of granite-3.1-1b on --triton died on "double free or corruption (!prev)" (signal 6) in a compile
worker, in one of dozens of candidates of an fp32 baddbmm sweep; the same candidates compiled alone, three times in three
fresh processes, without a fault (2026-12-13): a heap fault in the compiler, not a property of the candidate. The worker
that dies is replaced by the pool at the next ask, so the candidate is asked again; the doctrine stays: a candidate whose
worker dies twice is a fault of this library (`CompileWorkerDied`), never a timeout and never an exclusion.

What this test does if the code is wrong:
1. a first death raises: the request that met a transient compiler fault fails: red;
2. a second death is retried again or excluded instead of raised: red;
3. a timeout is asked again (a candidate that does not end is excluded at once, as before): red;
4. the first death is not said (the retry is silent): red.
Device-free: the worker is a stand-in that answers from a script.
Run: python -m pytest tests/test_a_compile_worker_that_died_once_is_asked_again_on_a_fresh_one.py
"""
import logging

import pytest

from nbxtensor.backend import compile_bound as CB
from nbxtensor._impl.ops import ew_proof_child


class _Kernel:
    __name__ = "baddbmm_kernel"


class _Worker:
    """Answers each ask from `script` (code, text); counts the asks."""
    def __init__(self, *script):
        self.script, self.asked = list(script), 0

    def ask(self, job, timeout=None):
        self.asked += 1
        return self.script.pop(0)


def _ask(worker):
    CB._ask_worker("nowhere", _Kernel(), {"BLOCK_M": 32}, 5.0, worker)


def test_a_worker_that_died_once_is_asked_again_and_the_death_is_said(caplog):
    worker = _Worker((-6, "double free or corruption (!prev)"), (0, ""))
    with caplog.at_level(logging.WARNING, logger=CB.__name__):
        _ask(worker)
    assert worker.asked == 2
    assert "asking a fresh one once more" in caplog.text and "double free" in caplog.text


def test_a_worker_that_dies_twice_raises_the_second_death_and_is_not_asked_a_third_time():
    worker = _Worker((-6, "first"), (-6, "second"), (0, ""))
    with pytest.raises(CB.CompileWorkerDied, match="(?s)not a timeout, not an exclusion.*second"):
        _ask(worker)
    assert worker.asked == 2


def test_a_timeout_is_not_asked_again():
    worker = _Worker((ew_proof_child.TIMED_OUT, "timed out after 5 s"), (0, ""))
    with pytest.raises(CB.CompileUnbounded):
        _ask(worker)
    assert worker.asked == 1
