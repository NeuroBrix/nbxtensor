"""`nn.functional.scaled_dot_product_attention` passes on the layout of `key` its caller states: True, False or nothing.

A square key as long as the query reads the same in both layouts, so the operation refuses it when nothing is said. The
door therefore passes the value as it is, and its native plan, whose key holds the shapes and not the layout, serves only
the calls where nothing said and False mean the same thing.

What it would do if the claim were wrong: a door that turns False into nothing said has the right square call refused
(red); a plan recorded by a square call told False and served to the same shapes with nothing said answers instead of
refusing (red); a plan condition that is too narrow leaves the ordinary shapes without their replay (red)."""
import numpy as np
import pytest

from test_a_half_store_plan_is_keyed_by_its_width import _tensor, fast  # noqa: F401  (`fast` is a fixture)

SAID = [None, False, True]


@pytest.fixture
def door(fast, monkeypatch):  # noqa: F811
    """The door over the stand-in native plans of `fast`; the operation answers the layout it was told."""
    _, NF, native, records = fast
    told = []

    def op(name):
        def run(*args, **kwargs):
            told.append(kwargs["k_pre_transposed"])
            return object()
        return run

    monkeypatch.setattr(NF, "_op", op)
    monkeypatch.setattr(NF, "_ORIG_NN_OP", op)

    def call(q_shape, k_shape, **kw):
        q, k, v = (_tensor(0xC00000 + i * 0x10000, s) for i, s in enumerate((q_shape, k_shape, q_shape)))
        return NF.scaled_dot_product_attention(q, k, v, **kw)
    return call, told, native, records


@pytest.mark.cardless
@pytest.mark.parametrize("dropout", [0.0, 0.5])
@pytest.mark.parametrize("said", SAID)
@pytest.mark.parametrize("shape", [(1, 2, 16, 64), (1, 2, 64, 64)])
def test_the_operation_receives_the_layout_as_the_caller_said_it(door, shape, said, dropout):
    """The planned call (no dropout) and the direct one (a dropout never enters the plan)."""
    call, told, _, _ = door
    call(shape, shape, k_pre_transposed=said, dropout_p=dropout)
    assert told == [said]


@pytest.mark.cardless
def test_a_call_that_does_not_name_the_layout_says_nothing(door):
    call, told, _, _ = door
    call((1, 2, 64, 64), (1, 2, 64, 64))
    assert told == [None]


@pytest.mark.cardless
@pytest.mark.parametrize("dropout", [0.0, 0.5])
@pytest.mark.parametrize("said", [np.bool_(False), np.bool_(True)])
def test_a_numpy_boolean_is_the_boolean_it_holds(door, said, dropout):
    call, told, _, records = door
    square = (1, 2, 64, 64)
    call(square, square, k_pre_transposed=said, dropout_p=dropout)
    assert told[0] is bool(said) and len(records) == (not said and not dropout)


@pytest.mark.cardless
def test_a_key_told_transposed_is_never_planned(door):
    call, told, native, records = door
    call((1, 2, 16, 64), (1, 2, 16, 64), k_pre_transposed=True)
    assert told == [True] and not native.lookups and not records


@pytest.mark.cardless
@pytest.mark.parametrize("q_shape, k_shape", [((64,), (64,)), ((16, 64), (16, 64)), ((2, 16, 64), (2, 16, 64)),
                                              ((1, 2, 16, 64), (2, 16, 64))])
def test_operands_of_another_rank_go_to_the_operation(door, q_shape, k_shape):
    call, told, native, records = door
    call(q_shape, k_shape, k_pre_transposed=False)
    assert told == [False] and not native.lookups and not records


@pytest.mark.cardless
def test_a_square_key_is_planned_only_when_told_false(door):
    call, told, native, records = door
    square = (1, 2, 64, 64)
    planned = call(square, square, k_pre_transposed=False)
    assert call(square, square, k_pre_transposed=False) is planned and len(records) == 1
    looked = len(native.lookups)
    for said in (None, True):
        assert call(square, square, k_pre_transposed=said) is not planned
    assert told == [False, None, True]
    assert len(native.lookups) == looked and len(records) == 1, "neither looked up nor recorded"


@pytest.mark.cardless
def test_an_ordinary_key_keeps_one_plan_for_false_and_nothing_said(door):
    call, told, _, records = door
    shape = (1, 2, 16, 64)
    planned = call(shape, shape)
    assert call(shape, shape) is planned and call(shape, shape, k_pre_transposed=False) is planned
    assert told == [None] and len(records) == 1


@pytest.mark.cardless
@pytest.mark.parametrize("said", SAID)
def test_a_key_whose_last_axis_is_not_the_head_size_is_never_planned(door, said):
    call, told, native, records = door
    for _ in range(2):
        call((1, 2, 16, 64), (1, 2, 64, 16), k_pre_transposed=said)
    assert told == [said, said] and not native.lookups and not records


# --- on a card, against the formula in fp64 ------------------------------------------------------------------------

@pytest.fixture
def card():
    from nbxtensor import device as D
    from nbxtensor.backend import launcher as L
    try:
        device = D.Device.default()
    except Exception:
        pytest.skip("a device is required")
    if device.kind == "cpu":
        pytest.skip("a device is required")
    L.reset_caches()
    return device


def _operands(rows, head, seed=4167):
    rng = np.random.default_rng(seed)
    return [rng.normal(size=(2, 3, rows, head)).astype(np.float32) for _ in range(3)]


def _formula(q, k, v):
    q, k, v = (x.astype(np.float64) for x in (q, k, v))
    s = q @ np.swapaxes(k, -1, -2) / np.sqrt(q.shape[-1])
    e = np.exp(s - s.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True) @ v


def _run(card, q, k, v, **kw):
    import nbxtensor as nbx
    from nbxtensor.nn import functional as NF
    q, k, v = (nbx.tensor(np.ascontiguousarray(x), device=card) for x in (q, k, v))
    return NF.scaled_dot_product_attention(q, k, v, **kw).numpy()


def _close(got, want):
    assert np.abs(got - want).max() < 1e-5


def test_a_square_key_told_false_is_right(card):
    q, k, v = _operands(64, 64)
    for _ in range(3):
        _close(_run(card, q, k, v, k_pre_transposed=False), _formula(q, k, v))


def test_a_square_key_told_true_is_right_even_after_the_same_shapes_told_false(card):
    q, k, v = _operands(64, 64)
    _run(card, q, k, v, k_pre_transposed=False)
    for _ in range(3):
        _close(_run(card, q, np.swapaxes(k, -1, -2), v, k_pre_transposed=True), _formula(q, k, v))


def test_a_square_key_with_nothing_said_is_refused_before_and_after_the_same_shapes_told_false(card):
    q, k, v = _operands(64, 64)
    with pytest.raises(RuntimeError, match="K is square"):
        _run(card, q, k, v)
    for _ in range(2):
        _run(card, q, k, v, k_pre_transposed=False)
    with pytest.raises(RuntimeError, match="K is square"):
        _run(card, q, k, v)


@pytest.mark.parametrize("said", [None, False])
def test_an_ordinary_key_is_right_and_replays_its_plan(card, monkeypatch, said):
    from nbxtensor.backend import launcher as L
    q, k, v = _operands(48, 64)
    first = _run(card, q, k, v, k_pre_transposed=said)
    _close(first, _formula(q, k, v))
    _run(card, q, k, v, k_pre_transposed=said)
    monkeypatch.setattr(L, "record_op_plan", lambda *a, **kw: pytest.fail("a warm call replays its plan"))
    assert _run(card, q, k, v, k_pre_transposed=said).tobytes() == first.tobytes()


@pytest.mark.parametrize("said", [None, True])
def test_an_ordinary_transposed_key_is_right(card, said):
    q, k, v = _operands(48, 64)
    for _ in range(3):
        _close(_run(card, q, np.swapaxes(k, -1, -2), v, k_pre_transposed=said), _formula(q, k, v))
