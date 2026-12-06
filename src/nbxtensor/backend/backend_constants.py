"""The backend table: what each backend's driver call for a device fact is named, the facts a backend has no driver call
for (stated once per backend, with the document they come from), and how the library launches on each backend. Data
only, one place; `backend.device_facts` reads it (`read`, `launch_facts`), nothing else does.

A documented constant is never a per-chip value: it is the backend's, and a chip of that backend whose driver answers
the fact is read instead. Each constant names its document; one not yet checked against its document says
"UNVERIFIED: <what>" in its source until it is.
"""
from __future__ import annotations

#: the driver call behind each fact a backend reads, by backend (the source written beside the value)
FACT_SOURCES = {
    "cuda": {
        "unified_memory": "cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_INTEGRATED=18)",
        "shared_memory_per_block_bytes": "cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN=97)",
        "compute_units": "cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT=16)",
        "vmm_granularity_bytes": "cuMemGetAllocationGranularity(CU_MEM_ALLOC_GRANULARITY_MINIMUM)",
        "device_memory_budget_bytes": "nvmlDeviceGetMemoryInfo(total)",
    },
    # attribute ids as hip_runtime_api.h numbers them (the header Triton ships in backends/amd/include, checked
    # 2026-12-06: Integrated 16, MultiprocessorCount 63, MaxSharedMemoryPerBlock 74)
    "hip": {
        "unified_memory": "hipDeviceGetAttribute(hipDeviceAttributeIntegrated=16)",
        "shared_memory_per_block_bytes": "hipDeviceGetAttribute(hipDeviceAttributeMaxSharedMemoryPerBlock=74)",
        "compute_units": "hipDeviceGetAttribute(hipDeviceAttributeMultiprocessorCount=63)",
        "device_memory_budget_bytes": "hipMemGetInfo(total)",
    },
    "xpu": {
        "unified_memory": "zeDeviceGetProperties(ZE_DEVICE_PROPERTY_FLAG_INTEGRATED)",
        "shared_memory_per_block_bytes": "zeDeviceGetComputeProperties(maxSharedLocalMemory)",
        "compute_units": "zeDeviceGetProperties(numSlices * numSubslicesPerSlice)",
        "device_memory_budget_bytes": "zeDeviceGetMemoryProperties(sum of totalSize)",
        "state_page_granule_bytes": ("zeDeviceGetCacheProperties(ze_device_cache_line_size_ext_t.cacheLineSize, "
                                     "ZE_extension_device_cache_line_size)"),
    },
    "metal": {
        "unified_memory": "MTLDevice.hasUnifiedMemory",
        "shared_memory_per_block_bytes": "MTLDevice.maxThreadgroupMemoryLength",
        "device_memory_budget_bytes": "MTLDevice.recommendedMaxWorkingSetSize",
        "state_page_granule_bytes": ("MTLDevice.heapBufferSizeAndAlign(length, MTLResourceStorageModeShared).align, "
                                     "the same for every length 1 B..1 MiB"),
    },
}

#: facts a backend has no driver call for, stated once for the backend with their document. Level Zero's line is
#: read through its extension where the driver has it, and this is its answer only where the driver does not.
DOCUMENTED = {
    "cuda": {
        # The CUDA runtime's cudaDeviceAttr has no cache-line or transaction-size attribute (checked 2026-12-06
        # against the CUDA Runtime API reference, enum cudaDeviceAttr).
        "state_page_granule_bytes": {
            "value": 128,
            "source": ("documented:CUDA C++ Best Practices Guide, 10.2.1 Coalesced Access to Global Memory "
                       "(128-byte aligned segments; no cudaDeviceAttr states a line size)"),
        },
    },
    "hip": {
        "state_page_granule_bytes": {
            "value": 128,
            "source": ("documented:AMD CDNA 3 white paper, L2 cache line (UNVERIFIED: the 128-byte line is not stated "
                       "in the ROCm GPU architecture pages read 2026-12-06; HSA_AMD_AGENT_INFO_CACHELINE_SIZE=0xA001 "
                       "(hsa_ext_amd.h) answers it on Linux and is not read by nbxtensor yet: no HSA wrapper, and "
                       "no HSA on Windows)"),
        },
    },
    "xpu": {
        "state_page_granule_bytes": {
            "value": 64,
            "source": ("documented:oneAPI GPU Optimization Guide, Prefetch (a 64-byte cache line) and GPU Roofline "
                       "(DRAM to L2 by 64-byte lines), read 2026-12-06; the driver does not answer "
                       "ZE_extension_device_cache_line_size"),
        },
    },
}

#: how the library launches on each backend, a fact of the library and not of a chip
LAUNCH = {
    "cuda": {"async_release": {"value": False, "source": (
        "nbxtensor launches on one stream: kernels run in issue order (CUDA Programming Guide, Streams), so a "
        "released page is written again only after the reads already issued against it")}},
    "hip": {"async_release": {"value": False, "source": (
        "nbxtensor launches on one stream: kernels run in issue order (HIP Programming Guide, Streams)")}},
    "xpu": {"async_release": {"value": False, "source": (
        "nbxtensor launches on an in-order immediate command list (ZE_COMMAND_QUEUE_FLAG_IN_ORDER, "
        "backend/level_zero.py)")}},
    "metal": {"async_release": {"value": False, "source": (
        "nbxtensor's Metal launch drains its queue before every kernel (backend/triton_ext_driver.py; "
        "docs/BACKENDS.md)")}},
}
