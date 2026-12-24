"""The backend table: what each backend's driver call for a device fact is named, the facts a backend has no driver call
for (stated once per backend, with the vendor page they come from), the description key each fact answers, how the
library launches on each backend, and the library's own policies (`POLICIES`). Data only, one place;
`backend.device_facts` (`read`, `launch_facts`) and `backend.device_files` (`merged`) read it, nothing else does.

A documented constant is never a per-chip value and never a read fact: it is the backend's, its source is
`documented:<the vendor page's URL>`, `read` returns it apart (`documented`), and `device_files.merged` ranks it below
what the driver answers. A fact whose value differs from chip to chip is never documented here: it is read (the AMD
cache line, through HSA), and where it cannot be read an application's policy answers it, below the read.
"""
from __future__ import annotations

__all__ = [
    "FACT_SOURCES", "DOCUMENTED", "DESCRIPTION_KEYS", "LAUNCH_KEYS", "LAUNCH", "HOST_READS_DEVICE_ADDRESS",
    "POLICIES",
]

#: the driver call behind each fact a backend reads, by backend (the source written beside the value)
FACT_SOURCES = {
    "cuda": {
        "unified_memory": "cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_INTEGRATED=18)",
        "shared_memory_per_block_bytes": "cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN=97)",
        "compute_units": "cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT=16)",
        "vmm_granularity_bytes": "cuMemGetAllocationGranularity(CU_MEM_ALLOC_GRANULARITY_MINIMUM)",
        "device_memory_budget_bytes": "nvmlDeviceGetMemoryInfo(total)",
    },
    # attribute ids as hip_runtime_api.h numbers them (the header Triton ships in backends/amd/include, counted
    # 2026-12-06: Integrated 16, MultiprocessorCount 63, MaxSharedMemoryPerBlock 74,
    # VirtualMemoryManagementSupported 89)
    "hip": {
        "unified_memory": "hipDeviceGetAttribute(hipDeviceAttributeIntegrated=16)",
        "shared_memory_per_block_bytes": "hipDeviceGetAttribute(hipDeviceAttributeMaxSharedMemoryPerBlock=74)",
        "compute_units": "hipDeviceGetAttribute(hipDeviceAttributeMultiprocessorCount=63)",
        "vmm_granularity_bytes": "hipMemGetAllocationGranularity(hipMemAllocationGranularityMinimum)",
        "device_memory_budget_bytes": "hipMemGetInfo(total)",
        "state_page_granule_bytes": "hsa_agent_get_info(HSA_AMD_AGENT_INFO_CACHELINE_SIZE)",
    },
    "xpu": {
        "unified_memory": "zeDeviceGetProperties(ZE_DEVICE_PROPERTY_FLAG_INTEGRATED)",
        "shared_memory_per_block_bytes": "zeDeviceGetComputeProperties(maxSharedLocalMemory)",
        "compute_units": "zeDeviceGetProperties(numSlices * numSubslicesPerSlice)",
        "vmm_granularity_bytes": "zeVirtualMemQueryPageSize(size=1)",
        "device_memory_budget_bytes": "zeDeviceGetMemoryProperties(sum of totalSize)",
        "max_buffer_bytes": "zeDeviceGetProperties(maxMemAllocSize)",
        "state_page_granule_bytes": ("zeDeviceGetCacheProperties(ze_device_cache_line_size_ext_t.cacheLineSize, "
                                     "ZE_extension_device_cache_line_size)"),
    },
    "metal": {
        "unified_memory": "MTLDevice.hasUnifiedMemory",
        "shared_memory_per_block_bytes": "MTLDevice.maxThreadgroupMemoryLength",
        "device_memory_budget_bytes": "MTLDevice.recommendedMaxWorkingSetSize",
        "max_buffer_bytes": "MTLDevice.maxBufferLength",
        "state_page_granule_bytes": ("MTLDevice.heapBufferSizeAndAlign(length, MTLResourceStorageModeShared).align, "
                                     "the same for every length 1 B..1 MiB"),
    },
}

#: facts a backend has no driver call for, stated once for the backend with the vendor page they come from (ranked below
#: a read fact). Level Zero's line is read through its extension where the driver has it; this is its answer only where
#: the driver does not.
DOCUMENTED = {
    "cuda": {
        # no cudaDeviceAttr / CUdevice_attribute states a line or transaction size (the CUDA Runtime API reference,
        # enum cudaDeviceAttr, read 2026-12-06)
        "state_page_granule_bytes": {
            "value": 128,
            "source": ("documented:https://docs.nvidia.com/cuda/archive/12.2.2/cuda-c-programming-guide/index.html"
                       "#device-memory-accesses (device memory is accessed via 32-, 64- or 128-byte transactions, "
                       "naturally aligned: 128 bytes is the widest)"),
        },
    },
    "xpu": {
        "state_page_granule_bytes": {
            "value": 64,
            "source": ("documented:https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/"
                       "2025-2/prefetching.html (the hardware fetches the whole 64-byte cache line; the driver does "
                       "not answer ZE_extension_device_cache_line_size)"),
        },
    },
}

#: the device-description key each fact answers (`device_files.merged`); the facts not listed are the device's own
#: (its memory budget, its compute units, ...) and are read, never written into a description
DESCRIPTION_KEYS = {
    "state_page_granule_bytes": "memory.state_page_granule_bytes",
    "shared_memory_per_block_bytes": "memory.max_shared_memory_per_block",
}

#: the description key each launch fact answers (`device_files.merged`)
LAUNCH_KEYS = {"async_release": "memory.async_release"}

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

#: whether the host reads a device tensor at its device address, with no copy (`Tensor.host_view`): a fact of how
#: the library allocates on each backend, read by `device_facts.launch_facts`
HOST_READS_DEVICE_ADDRESS = {
    "cuda": {"value": False, "source": (
        "nbxtensor allocates device tensors with cudaMalloc / cuMemCreate: a device address, not mapped into the "
        "host's address space (CUDA Programming Guide, Device Memory)")},
    "hip": {"value": False, "source": (
        "nbxtensor allocates device tensors with hipMalloc: a device address (HIP Programming Guide, Memory "
        "Management)")},
    "xpu": {"value": False, "source": (
        "nbxtensor allocates device tensors with zeMemAllocDevice: device memory the host cannot read in place "
        "(Level Zero Specification, Memory)")},
    "metal": {"value": True, "source": (
        "nbxtensor allocates device tensors as MTLResourceStorageModeShared buffers: contents() is the address a "
        "kernel receives, one address valid from host and device (backend/metal_device.py; Apple, Choosing a "
        "Resource Storage Mode for Apple GPUs)")},
}
for _backend, _entry in HOST_READS_DEVICE_ADDRESS.items():
    LAUNCH[_backend]["host_reads_device_address"] = _entry

#: the library's own policies: {description key: policy} (`device_files._policy_value` forms, each with its `source`),
#: the last level of `device_files.merged`, below every stated, read, measured, launch and documented answer. A policy
#: is a conservative choice that is never wrong, only less fast; an application's policy for the same key replaces it.
POLICIES = {
    "autotune_screen_max_bytes": {"value": 33554432, "source": (
        "policy: the smallest screening size a device file states, volta.yml's 32 MiB (measured 2026-09-07); "
        "conservative: a smaller screen only screens fewer bytes, it never gives a wrong result")},
}
