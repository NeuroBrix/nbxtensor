"""A sweep candidate's first launch completes within a bound, or the candidate is refused by name and the sweep goes on.

One responsibility: bound the host's wait on a candidate's first completion. The alias gate on the M4 Pro (2026-12-05,
variant 231): a build with no certificate swept the MoE routing's align stages at runtime at n = 229 376; every
candidate's first launch was waited on in Metal's `waitUntilCompleted` with no bound at all (0 % CPU). The stage-3
candidates took 0.3 to 4.5 s per launch and 250 s for the stage; a candidate whose command buffer never completed would
have held the user's run for ever. The compile is already bounded (`compile_bound`); this bounds the run.

Contract.
  * `bound_s()`: the device file's `autotune.completion_bound_s` in seconds (a value of the device file, never chosen
    here); `null` is a class's explicit "unbounded". A file that states nothing takes its FAMILY profile's value: the
    file of the same vendor whose `compute_capability_matches` prefix covers it (`apple_silicon.yml`'s "apple-m" for
    "apple-m4-pro"), the profile that already serves every card with no file of its own. Only when no profile on
    that chain states it is the bound refused by name (`CompletionBoundUndeclared`): added at its source.
  * `wait(sync, bound, what)`: runs the blocking `sync` (the device's own synchronize) on a waiter thread and waits
    for it at most `bound` seconds. It returns when the work completed; the device's own error is raised as it is;
    work still running at the bound is `CandidateDidNotComplete`, naming `what` and the bound. The waiter is kept:
    the device cannot cancel work in flight.
  * `drain(refused, candidate)`: before the next candidate is timed, the work the refused one left must end (else the next
    candidate's time would be the refused one's). It is waited on once more within the same bound; work that still
    does not end is `DeviceDidNotDrain`, a named error that ends the run: never a hang, never an exclusion.
  * `forget_pending()`: drops the kept waiters (tests).
No device is imported here: `sync` is the caller's.
"""
from __future__ import annotations

import threading
from typing import Callable, List, Optional, Tuple

__all__ = [
    "CompletionBoundUndeclared", "CandidateDidNotComplete", "CandidateWaitedForTheDevice", "DeviceDidNotDrain",
    "bound_s", "timed_interval", "wait", "drain", "forget_pending",
]


class CompletionBoundUndeclared(RuntimeError):
    """The device file in force states no `autotune.completion_bound_s`: added at its source, never read as "no
    bound"."""


class CandidateDidNotComplete(RuntimeError):
    """A sweep candidate whose first launch did not complete within the device file's bound: refused, with its name."""

    def __init__(self, what: str, bound: float):
        super().__init__(f"{what}: its first launch did not complete within {bound:g} s (the device file's "
                         f"autotune.completion_bound_s)")
        self.what, self.bound_s = what, bound


class CandidateWaitedForTheDevice(CandidateDidNotComplete):
    """A candidate that waits for the device while it is launched: its time cannot be told from the host's."""

    def __init__(self, what: str, bound: float):
        RuntimeError.__init__(self, f"{what}: it waited for the device while it was submitted, {bound:g} s (the device "
                                    f"file's autotune.completion_bound_s); its time cannot be told from the host's")
        self.what, self.bound_s = what, bound


class DeviceDidNotDrain(RuntimeError):
    """The work a refused candidate left on the device did not end within the bound either: the device is held, the
    run ends with this name instead of waiting for ever."""


class _Waiter:
    """The blocking synchronize, run on a daemon thread so the host's wait on it can be bounded."""

    def __init__(self, sync: Callable[[], None], what: str):
        self.what, self.error = what, None
        self._thread = threading.Thread(target=self._run, args=(sync,), daemon=True, name=f"completion:{what}"[:60])
        self._thread.start()

    def _run(self, sync):
        try:
            sync()
        except BaseException as exc:            # the device's own error, raised in the caller's thread
            self.error = exc

    def ended_within(self, bound: float) -> bool:
        self._thread.join(bound)
        return not self._thread.is_alive()


_PENDING: List[_Waiter] = []


def _matches(profile: dict) -> List[str]:
    return [str(m).strip().lower() for m in (profile.get("compute_capability_matches") or [])]


def _family_profiles(profile: dict) -> List[dict]:
    """The same vendor's files whose prefix covers one of `profile`'s own (its family), broadest prefix last."""
    from nbxtensor.backend import device_files
    own, vendor, found = _matches(profile), profile.get("_vendor"), []
    for v, name, _path in device_files.names():
        if v != vendor or name == profile.get("_profile"):
            continue
        cand = device_files.describe(v, name)
        covering = [m for m in _matches(cand) if any(o.startswith(m) and o != m for o in own)]
        if covering:
            found.append((-max(len(m) for m in covering), name, cand))
    return [cand for _n, _name, cand in sorted(found, key=lambda t: (t[0], t[1]), reverse=True)]


def _stated(profile: dict, name: str):
    autotune = profile.get("autotune")
    return (True, autotune[name]) if isinstance(autotune, dict) and name in autotune else (False, None)


def _fact(name: str, use: str):
    """`autotune.<name>` of the device file in force, else of its family profile. With NO device file in force (a library
    user timing a kernel before binding a profile, a unit test) it is the library's generic entry's
    (`device_files.unbound`, sourced and uncertified): never a refusal, never a value in code."""
    from nbxtensor._impl.ops._configs import active_vendor_profile
    from nbxtensor.backend import device_files
    profile = active_vendor_profile()
    if not profile:
        stated, value = _stated(device_files.unbound(), name)
        if not stated:
            raise CompletionBoundUndeclared(f"ZERO FALLBACK: the library's generic device entry "
                                            f"{device_files.UNBOUND} states no autotune.{name}")
        return value
    for source in [profile] + _family_profiles(profile):
        stated, value = _stated(source, name)
        if stated:
            return value
    raise CompletionBoundUndeclared(
        f"ZERO FALLBACK: neither the device file in force ({profile.get('_vendor')}/{profile.get('_profile')}) nor its "
        f"family profile states autotune.{name} (backend/devices/<vendor>/<class>.yml): {use} is a value of the device "
        f"file, added at its source")


def bound_s() -> Optional[float]:
    """The completion bound in seconds of the device in force; `None` when its file states `null`."""
    value = _fact("completion_bound_s", "a sweep candidate's completion bound")
    return float(value) if value is not None else None


def timed_interval() -> Tuple[float, int]:
    """(what one timed interval lasts at least, in ms; the most launches it holds) on the device in force."""
    value = _fact("timed_interval", "the length of a timed interval")
    return float(value["ms"]), int(value["launches"])


def wait(sync: Callable[[], None], bound: Optional[float], what: str) -> None:
    """`sync` completed within `bound` seconds, or `CandidateDidNotComplete` (its waiter kept for `drain`)."""
    if bound is None:
        sync()
        return
    waiter = _Waiter(sync, what)
    if not waiter.ended_within(bound):
        _PENDING.append(waiter)
        raise CandidateDidNotComplete(what, bound)
    if waiter.error is not None:
        raise waiter.error


def drain(refused: CandidateDidNotComplete, candidate: str) -> None:
    """The refused candidate's work ended within one more bound, or `DeviceDidNotDrain` naming `candidate`."""
    while _PENDING:
        waiter = _PENDING[0]
        if not waiter.ended_within(refused.bound_s):
            raise DeviceDidNotDrain(
                f"{candidate}: refused after {refused.bound_s:g} s, its work still had not ended {refused.bound_s:g} s "
                f"later; the device is held by it, so the sweep cannot time another candidate (the run ends here "
                f"rather than wait for ever)")
        _PENDING.pop(0)


def forget_pending() -> None:
    """Drop the waits kept for `drain` (tests)."""
    _PENDING.clear()
