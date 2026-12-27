"""The bucket of a request-dependent dimension in an autotune key.

the maintainer's decision (2026-09-21): request-dependent dimensions - a prefill's token count,
a decode's key length, a convolution's spatial extents and batch - are BUCKETED in the
launcher's key. The bucket selects the configuration; the kernel still runs the true size
with its masks. Without it a census can only cover the requests it is shown, a 57-token
prompt meets a key nobody certified, and zero miss at verification can never be true.

The ladder is DATA, on the vendor profile (`autotune.buckets`), chosen by measurement the
way the tile unit was (`tools/bucket_loss.py`, owed-proofs 2026-09-21): on Volta, both
memory classes, matmul M and the SDPA scores' batched GEMM - exact under 64 (the batched
GEMM's optimum moves with every size there: up to 16.7 % lost inside a 16-wide bucket),
then 16-step to 256, 32-step to 1024, 128-step to 8192, 512-step beyond: 0.0 % median and
maximum loss against the per-size optimum, where powers of two lost up to 26.9 %.

A profile that is BOUND but declares no ladder is REFUSED, not quietly bucketed at step 1.
Answering "exact" there is a silent degradation dressed as a default: it produces a key
explosion with no error, and it hid for a day that the ladder had been added to
nvidia/volta.yml alone while all twenty-six other profiles carried none (found 2026-09-22 by
the schema gate, not by a run). An UNBOUND profile - `{}`, no target matched, the census
behind its door before `install()` - is a different condition and still keys exact; that one
is covered by binding the shadow to its profile, not by a refusal here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

__all__ = [
    "Ladder",
    "NO_DEFAULT", "GEMM_ROWS", "SOFTMAX_ROWS", "LAYER_NORM_ROWS", "RMS_NORM_ROWS", "REDUCE_ROWS",
    "BATCHED_COLUMNS", "BATCHED_DEPTH", "ONE_DEEP_COLUMNS", "ATTENTION_ROWS", "ATTENTION_KEYS", "SPLITS", "CONV_OUT_WIDTH", "CONV_PATCHES",
    "PerOctave", "parse_ladder", "bucket", "ladder_for", "class_floor", "bucket_of", "class_end", "class_tops",
    "clear_ladder_cache",
]


@dataclass(frozen=True)
class PerOctave:
    """The step of a GEOMETRIC row: `n` classes an octave. From the row's lower bound `lo` (the previous row's bound),
    the octave [lo * 2**j, lo * 2**(j+1)] is cut in `n` equal steps of lo * 2**j / n, so a class is at most a 1/n
    octave wide whatever the size, and no class straddles two octaves. A fixed step past a few million cuts a
    request-scale dimension into a class per step forever: the GEMM row ladder's open 524 288 step made 1 020 classes
    of one MoE combine's rows (2.6 to 537 million) where a quarter-octave makes 32 (certification r5, 2026-12-21).

    `apart` splits each class of the row in two: the multiples of `apart`, and the other sizes. A tile that divides the
    size runs without a masked remainder, and the setting it chooses is not the one a masked size wants, however close
    the two sizes are (1 023 columns lose half their speed on the setting of 1 024). 1 splits nothing."""
    n: int
    apart: int = 1

    def at(self, lo: int, v: int) -> int:
        """The step of the octave from `lo` that holds `v` (> lo)."""
        start = lo
        while v > 2 * start:
            start *= 2
        return start // self.n


#: A ladder is a list of [upper_bound, step] rows in ascending bound order: a value v takes
#: the smallest multiple of the row's step >= v within the first row whose bound is >= v. A step of
#: 1 is "exact". The last row's bound may be null (open). A row may instead say `per_octave: n`
#: (`PerOctave`): its step grows with the octave the value lies in, from the previous row's bound. Such a row may add
#: `apart: m`: the multiples of m and the other sizes of each of its classes are two classes, each named by its largest.
Ladder = Sequence[Tuple[Optional[int], Union[int, PerOctave]]]


_EXACT: Ladder = ((None, 1),)
_PARSED: Dict[str, Ladder] = {}
_BY_ID: Dict[int, Tuple[Any, Ladder]] = {}

#: Dimensions that are NOT a tensor dimension and never take the profile's `default` ladder: an element-wise launch's
#: element count is classed by the launch-overhead and bandwidth regimes (four classes on volta and apple_m4_pro), and
#: answered by the dimension ladder it became 27 868 classes on apple_m4_pro (the reference Apple Silicon host's census, 2026-10-24 12:26) -
#: five days of certification for one launch tile. A profile without its own ladder for one of these is refused.
NO_DEFAULT = frozenset({"elements"})

#: The rows of one kernel family, each a dimension of its own: the profile's ladder of this name, where one was measured,
#: else its `M` ladder, else its `default`. How far one setting serves differs from a family to the next (on Volta a
#: LayerNorm keeps its setting over half an octave, a matrix product over an eighth), so a step measured on one says
#: nothing about another. `M` classes the rows no family names: the group norm, the MoE pairs.
GEMM_ROWS = "gemm_rows"                  # a matrix product: matmul, addmm, the batched GEMM
SOFTMAX_ROWS = "softmax_rows"            # softmax and log_softmax, fused or looped
LAYER_NORM_ROWS = "layer_norm_rows"
RMS_NORM_ROWS = "rms_norm_rows"          # the RMS norm, alone or with its residual sum
REDUCE_ROWS = "reduce_rows"              # sum, mean and amax over a row

#: The two other dimensions of the batched GEMM (`bmm`, `baddbmm`): the profile's ladder of this name, where one was
#: measured, else its `N` (columns) or `K` (depth) ladder, else its `default`. Both follow the request there (the frames
#: and the text of a speech model), so their classes multiply; matmul and addmm key their columns and depth exact.
BATCHED_COLUMNS = "batched_columns"
BATCHED_DEPTH = "batched_depth"

#: The columns of a batched GEMM that sums over ONE element in fp32 (`launch_keys.batched_product_classes`): the profile's
#: ladder of this name, where one was measured, else its `batched_columns` one, else what stands for that. Such a product is
#: an outer product, a column as cheap as it gets, and its columns are a waveform: they run far past the others'.
ONE_DEEP_COLUMNS = "one_deep_columns"

#: The two lengths of a flash attention (`launch_keys.flash_launches`, `unit_flash_launches`), its query rows and its keys:
#: the profile's ladder of this name, where one was measured, else its `M` (rows) or `N` (keys) ladder, else its `default`.
#: The decodes, one query row a program, keep `N` and `splits`.
ATTENTION_ROWS = "attention_rows"
ATTENTION_KEYS = "attention_keys"

#: The dimension a kernel family's own ladder stands in for, read where the profile declares none of that name; the
#: dimension named may stand for another in its turn.
_STANDS_FOR = {GEMM_ROWS: "M", SOFTMAX_ROWS: "M", LAYER_NORM_ROWS: "M", RMS_NORM_ROWS: "M", REDUCE_ROWS: "M",
               BATCHED_COLUMNS: "N", BATCHED_DEPTH: "K", ONE_DEEP_COLUMNS: BATCHED_COLUMNS,
               ATTENTION_ROWS: "M", ATTENTION_KEYS: "N"}

#: The splits a paged decode cuts its longest sequence into: the length class of its key (its grid stays the true
#: count). The profile's ladder of this name, else its `default`.
SPLITS = "splits"

#: The output width of a 2-D convolution (`launch_keys.conv2d_width_key`): the profile's ladder of this name, else EXACT,
#: never its `default`. A step no one measured on a device would serve a 2-D convolution a setting its width may lose a
#: third of its speed under.
CONV_OUT_WIDTH = "conv_out_width"

#: The patches a convolution embeds, one per image of its batch (`launch_keys.conv_patches_key`): the same contract,
#: the profile's ladder of this name, else EXACT, never its `default`.
CONV_PATCHES = "conv_patches"

#: The dimensions a profile that states no ladder of their name keys exact.
_EXACT_UNSTATED = frozenset({CONV_OUT_WIDTH, CONV_PATCHES})


def parse_ladder(rows: Any) -> Ladder:
    """Parsed once per distinct row list: the key of every launch reads the ladder (32 616
    parses in one chatterbox shadow, 2026-09-22)."""
    # the profile hands the same row list on every call: answered by its identity first (the `repr` key below, built
    # per call, was itself the cost - 2 of 40 decode-step samples of Qwen3-30B-A3B, 2026-10-28); the list is kept so
    # its id is never reused by another
    hit = _BY_ID.get(id(rows))
    if hit is not None and hit[0] is rows:
        return hit[1]
    memo = repr(rows)
    got = _PARSED.get(memo)
    if got is None:
        got = _PARSED[memo] = _parse_ladder(rows)
    _BY_ID[id(rows)] = (rows, got)
    return got


def _parse_ladder(rows: Any) -> Ladder:
    out: List[Tuple[Optional[int], Union[int, PerOctave]]] = []
    for r in rows or []:
        per = apart = None
        if isinstance(r, dict):
            bound, step, per = r.get("up_to"), r.get("step"), r.get("per_octave")
            apart = r.get("apart")
        else:
            bound, step = r[0], r[1]
        if per is not None:
            if step is not None:
                raise ValueError(f"ZERO FALLBACK: a bucket ladder row says a step OR per_octave, not both: {r!r}")
            if int(per) < 1:
                raise ValueError(f"ZERO FALLBACK: a geometric ladder row needs per_octave >= 1: {r!r}")
            if apart is not None and int(apart) < 2:
                raise ValueError(f"ZERO FALLBACK: `apart` names the multiple it sets apart, 2 or more: {r!r}")
            out.append((None if bound is None else int(bound), PerOctave(int(per), int(apart or 1))))
            continue
        if apart is not None:
            raise ValueError(f"ZERO FALLBACK: only a geometric ladder row (`per_octave`) sets multiples apart: {r!r}")
        if step is None or int(step) < 1:
            raise ValueError(f"ZERO FALLBACK: a bucket ladder row needs a step >= 1: {r!r}")
        out.append((None if bound is None else int(bound), int(step)))
    for i in range(1, len(out)):
        if out[i - 1][0] is None or (out[i][0] is not None and out[i][0] <= out[i - 1][0]):
            raise ValueError(f"ZERO FALLBACK: bucket ladder bounds must ascend and only the last may be open: {rows!r}")
    for i, (bound, step) in enumerate(out):
        if not isinstance(step, PerOctave):
            continue
        lo = out[i - 1][0] if i else None
        if lo is None or lo < 1:
            raise ValueError(f"ZERO FALLBACK: a geometric ladder row needs the previous row's bound as its first "
                             f"octave, and row {i} has none: {rows!r}")
        if lo % step.n:
            raise ValueError(f"ZERO FALLBACK: a geometric row from {lo} cannot cut its octaves in {step.n} whole "
                             f"steps ({lo} is not a multiple of {step.n}): {rows!r}")
        if bound is not None and (bound % lo or (bound // lo) & (bound // lo - 1)):
            raise ValueError(f"ZERO FALLBACK: a geometric row's bound must close an octave of {lo} "
                             f"(lo x a power of two), not {bound}: {rows!r}")
    return out


def _row_step(ladder: Ladder, i: int, v: int) -> int:
    """The step row `i` of `ladder` takes at value `v` (a value its row holds)."""
    step = ladder[i][1]
    if isinstance(step, PerOctave):
        return step.at(int(ladder[i - 1][0]), v)
    return step


def _span(value: int, ladder: Ladder) -> Tuple[int, int, int]:
    """(first, last, apart) of the row step that holds `value` (> 0): the sizes one class covers before `apart` splits
    it, and the multiple its row sets apart (1: none)."""
    v, prev, i = int(value), 0, 0
    for i, (bound, _step) in enumerate(ladder):
        if bound is None or v <= bound:
            break
        prev = bound
    step, kind = _row_step(ladder, i, v), ladder[i][1]
    last = -(-v // step) * step
    return max(prev + 1, last - step + 1), last, kind.apart if isinstance(kind, PerOctave) else 1


def bucket(value: int, ladder: Ladder) -> int:
    """The bucket's TOP for `value`: the smallest multiple of the row's step that is >= value. In a row that sets
    multiples apart, the largest size of that step on `value`'s own side."""
    v = int(value)
    if v <= 0:
        return v
    _first, last, apart = _span(v, ladder)
    if apart == 1:
        return last
    return last // apart * apart if v % apart == 0 else last - (last % apart == 0)


_LADDER_CACHE: Dict[Tuple[str, int, int], Tuple[Dict[str, Any], Ladder]] = {}


def clear_ladder_cache() -> None:
    """Clear the cached profile bucket ladders."""
    _LADDER_CACHE.clear()


def ladder_for(dim: str, profile: Optional[Dict[str, Any]] = None) -> Ladder:
    """The profile's ladder for `dim` ("M", "N", "gemm_rows", "batched_depth", "one_deep_columns", "attention_rows",
    "attention_keys", "splits", "conv_out_width", "conv_patches", "batch"), else the one of the dimension it stands for,
    else exact."""
    is_active = profile is None
    if is_active:
        from nbxtensor._impl.ops import _configs
        profile = _configs.active_vendor_profile()
    bound = bool(profile)
    spec = ((profile or {}).get("autotune") or {}).get("buckets") or {}
    if is_active and isinstance(spec, dict) and spec:
        ckey = (dim, id(spec), len(spec))
        cached = _LADDER_CACHE.get(ckey)
        if cached is not None and cached[0] is spec:
            return cached[1]
    else:
        ckey = None
    rows = spec.get(dim) if isinstance(spec, dict) else None
    general = _STANDS_FOR.get(dim)
    while rows is None and general is not None and isinstance(spec, dict):
        rows, general = spec.get(general), _STANDS_FOR.get(general)
    if rows is None and dim in NO_DEFAULT and bound:
        raise RuntimeError(
            f"ZERO FALLBACK: the bound hardware profile {(profile or {}).get('architecture') or '<unnamed>'!r} declares "
            f"no autotune.buckets.{dim} ladder, and {dim!r} never takes the `default` dimension ladder (an element "
            f"count's classes are its launch-overhead and bandwidth regimes, not dimension steps). Add the measured "
            f"ladder, with its source, to its vendor YAML (see nvidia/volta.yml).")
    if rows is None and dim in _EXACT_UNSTATED:
        return _EXACT
    if rows is None:
        rows = spec.get("default") if isinstance(spec, dict) else None
    if rows:
        lad = parse_ladder(rows)
        if ckey is not None:
            _LADDER_CACHE[ckey] = (spec, lad)
        return lad
    if bound:
        # ZERO FALLBACK: a real profile that forgot the ladder is a defect in the profile,
        # and keying exact would hide it behind a plausible-looking answer.
        raise RuntimeError(
            "ZERO FALLBACK: the bound hardware profile "
            f"{(profile or {}).get('architecture') or '<unnamed>'!r} declares no "
            f"autotune.buckets ladder, so dimension {dim!r} has no bucket.\n"
            "  Add `autotune.buckets.default` to its vendor YAML (see nvidia/volta.yml), "
            "or the census keys this dimension EXACTLY and every request length becomes "
            "its own key.\n"
            "  A step of 1 is a legitimate ladder and must be written down as one."
        )
    return _EXACT             # no target bound: the census's own door, unchanged


def class_floor(dim: str, top: int, profile: Optional[Dict[str, Any]] = None) -> int:
    """The fewest `dim` that form the class whose top is `top` (`bucket_of`'s inverse floor): the row holding `top`,
    one past the class below it (its top minus the row's step) or past the previous row's bound, on `top`'s own side
    of the multiples the row sets apart."""
    t = int(top)
    if t <= 0:
        return t
    first, _last, apart = _span(t, ladder_for(dim, profile))
    if apart == 1:
        return first
    return -(-first // apart) * apart if t % apart == 0 else first + (first % apart == 0)


def bucket_of(dim: str, value: int, profile: Optional[Dict[str, Any]] = None) -> int:
    """The bucket a dimension's value falls in, on that dimension's ladder (the profile's, else the active one)."""
    return bucket(value, ladder_for(dim, profile))


def class_end(length: int, profile: Optional[Dict[str, Any]] = None) -> int:
    """The last length such that every one from `length` to it is keyed as `length` is, on EVERY ladder a sequence length
    meets. A census walking a decode takes its next step one past it, and meets every class of every ladder wherever the
    walk starts and stops. Where a ladder sets multiples apart the two classes alternate: a multiple ends at itself, any
    other size just before the next multiple. The patches of an image (`CONV_PATCHES`) are one of these lengths where the
    profile states their ladder; keyed exact, they would end every class at its first length."""
    length = int(length)
    if length <= 0:
        return length
    ends = []
    for dim in ("M", "N", "K", *sorted(_STANDS_FOR), CONV_PATCHES):
        ladder = ladder_for(dim, profile)
        if dim == CONV_PATCHES and ladder is _EXACT:
            continue
        first, last, apart = _span(length, ladder)
        if apart > 1 and first < last:
            last = length if length % apart == 0 else min(last, length // apart * apart + apart - 1)
        ends.append(last)
    return min(ends)


def class_tops(dim: str, largest: int, profile: Optional[Dict[str, Any]] = None) -> Iterator[int]:
    """The top of every class of `dim` whose row step begins at or below `largest`, in ascending order: what a census
    walks when it must name every class a dimension up to `largest` can form (`launch_keys.elementwise_classes`)."""
    ladder = ladder_for(dim, profile)
    largest = max(1, int(largest))
    v = 1
    while v <= largest:
        _first, last, _apart = _span(v, ladder)
        tops = {bucket(size, ladder): size for size in (last, last - 1) if size >= v}
        yield from sorted(tops)
        v = last + 1
