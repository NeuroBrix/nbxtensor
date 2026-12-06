"""The HSA runtime's agent questions the HIP runtime has no call for, through ctypes (`libhsa-runtime64`, ROCm on Linux).

One reader, `HsaAgents`: the GPU agents the runtime enumerates (`hsa_iterate_agents`, those whose
`HSA_AGENT_INFO_DEVICE` is `HSA_DEVICE_TYPE_GPU`) and, for the agent at one PCI location, its cache line
(`hsa_agent_get_info(HSA_AMD_AGENT_INFO_CACHELINE_SIZE)`). A HIP device is matched to its agent by its PCI location,
never by enumeration order (a HIP ordinal counts only the visible devices; the agents are all of them): the agent's
`HSA_AMD_AGENT_INFO_BDFID` packs bus, device and function as (bus << 8) | (device << 3) | function — how the HIP
runtime itself unpacks it (github.com/ROCm/clr, rocclr/device/rocm/rocdevice.cpp, deviceTopology_.pcie) — and
`HSA_AMD_AGENT_INFO_DOMAIN` gives its PCI domain.

Values as hsa.h and hsa_ext_amd.h state them (the copies Triton ships in backends/amd/include/hsa, checked 2026-12-06
against github.com/ROCm/ROCR-Runtime, runtime/hsa-runtime/inc/hsa_ext_amd.h): HSA_AGENT_INFO_DEVICE 17,
HSA_DEVICE_TYPE_GPU 1, HSA_STATUS_INFO_BREAK 1, HSA_AMD_AGENT_INFO_CACHELINE_SIZE 0xA001, HSA_AMD_AGENT_INFO_BDFID
0xA006, HSA_AMD_AGENT_INFO_DOMAIN 0xA00F (each uint32_t).

Every failure is `HsaUnavailable` with its reason (no library on this host — Windows HIP has none —, a call that
failed, no agent at that location): the caller refuses the ONE fact it was asked for, by name.
"""
from __future__ import annotations

import ctypes
from typing import List, Tuple

__all__ = ["HsaAgents", "HsaUnavailable"]

LIBRARIES = ("libhsa-runtime64.so.1", "libhsa-runtime64.so")
AGENT_INFO_DEVICE, DEVICE_TYPE_GPU, STATUS_INFO_BREAK = 17, 1, 1
AMD_AGENT_INFO_CACHELINE_SIZE, AMD_AGENT_INFO_BDFID, AMD_AGENT_INFO_DOMAIN = 0xA001, 0xA006, 0xA00F


class HsaUnavailable(RuntimeError):
    """The HSA runtime could not answer: the reason alone."""


class _Agent(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_uint64)]


_CALLBACK = ctypes.CFUNCTYPE(ctypes.c_int, _Agent, ctypes.c_void_p)


def _load():
    for name in LIBRARIES:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise HsaUnavailable(f"no HSA runtime library on this host ({', '.join(LIBRARIES)})")


class HsaAgents:
    """The HSA runtime's GPU agents; `lib`: the runtime library (a recording in a test), loaded when None."""

    def __init__(self, lib=None) -> None:
        self.lib = _load() if lib is None else lib

    def _check(self, rc: int, what: str) -> None:
        if rc != 0:
            raise HsaUnavailable(f"{what} failed (hsa_status_t {rc})")

    def _info(self, agent: _Agent, attribute: int) -> int:
        out = ctypes.c_uint32(0)
        self._check(self.lib.hsa_agent_get_info(agent, ctypes.c_int(attribute), ctypes.byref(out)),
                    f"hsa_agent_get_info({attribute:#x})")
        return int(out.value)

    def _gpus(self) -> List[_Agent]:
        found: List[_Agent] = []

        def visit(agent, _data):
            kind = ctypes.c_uint32(0)
            rc = self.lib.hsa_agent_get_info(agent, ctypes.c_int(AGENT_INFO_DEVICE), ctypes.byref(kind))
            if rc != 0:
                return rc
            if kind.value == DEVICE_TYPE_GPU:
                found.append(_Agent(agent.handle))
            return 0
        callback = _CALLBACK(visit)
        self._check(self.lib.hsa_iterate_agents(callback, None), "hsa_iterate_agents")
        return found

    def cacheline_size(self, location: Tuple[int, int, int]) -> int:
        """The cache line in bytes of the GPU agent at PCI `location` (domain, bus, device):
        hsa_agent_get_info(HSA_AMD_AGENT_INFO_CACHELINE_SIZE). The runtime is opened and closed around the question
        (hsa_init / hsa_shut_down are reference-counted: the HIP runtime's own stays open)."""
        domain, bus, device = (int(x) for x in location)
        self._check(self.lib.hsa_init(), "hsa_init")
        try:
            agent = self._at(domain, bus, device)
            return self._info(agent, AMD_AGENT_INFO_CACHELINE_SIZE)
        finally:
            self.lib.hsa_shut_down()

    def _at(self, domain: int, bus: int, device: int) -> _Agent:
        seen = []
        for agent in self._gpus():
            bdf, dom = self._info(agent, AMD_AGENT_INFO_BDFID), self._info(agent, AMD_AGENT_INFO_DOMAIN)
            where = (dom, (bdf >> 8) & 0xFF, (bdf >> 3) & 0x1F)
            if where == (domain, bus, device):
                return agent
            seen.append(where)
        raise HsaUnavailable(f"no GPU agent at PCI {domain:04x}:{bus:02x}:{device:02x} (agents at {seen})")

