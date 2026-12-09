// Copyright (c) 2026 Hocine Benkelaya - NeuroBrix / nbxtensor (Apache-2.0)

use crate::pool::{pool_release_aligned, pool_take_aligned};
use crate::tensor_base::{spawn_fast_tensor, NativeTensorBase};
use libloading::Library;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PySequence, PyString, PyTuple};
use std::ffi::c_void;
use std::ptr::null_mut;
use std::sync::OnceLock;

// Parameter tags matching launcher.py fast_launch_cache:
// 0 = Tensor (_data_ptr), 1 = raw ptr u64, 2 = i32, 3 = i64, 4 = f32, 5 = u1/bool, 6 = u64
const TAG_TENSOR_PTR: u8 = 0;
const TAG_RAW_PTR: u8 = 1;
const TAG_I32: u8 = 2;
const TAG_I64: u8 = 3;
const TAG_F32: u8 = 4;
const TAG_U1: u8 = 5;
const TAG_U64: u8 = 6;

const INLINE_CAP: usize = 48;

#[derive(Copy, Clone)]
pub struct LaunchDims {
    pub gx: u32,
    pub gy: u32,
    pub gz: u32,
    pub bx: u32,
    pub by: u32,
    pub bz: u32,
    pub shared: u32,
}

#[inline(always)]
pub(crate) fn compute_effective_ptr(data_ptr: u64, offset: i64, elem_size: i64) -> u64 {
    data_ptr.wrapping_add((offset as u64).wrapping_mul(elem_size as u64))
}

#[inline(always)]
fn extract_tensor_effective_ptr(
    obj: &Bound<'_, PyAny>,
    ptr_attr: &Bound<'_, PyString>,
    off_attr: &Bound<'_, PyString>,
    es_attr: &Bound<'_, PyString>,
) -> PyResult<u64> {
    if let Ok(tb) = obj.downcast::<NativeTensorBase>() {
        return Ok(tb.borrow().effective_data_ptr());
    }
    let ptr: u64 = obj.getattr(ptr_attr)?.extract()?;
    let off: i64 = if obj.hasattr(off_attr)? {
        obj.getattr(off_attr)?.extract()?
    } else {
        0
    };
    let es: i64 = if off != 0 {
        if !obj.hasattr(es_attr)? {
            return Err(PyValueError::new_err(
                "tensor view with non-zero _offset is missing _elem_size",
            ));
        }
        obj.getattr(es_attr)?.extract()?
    } else {
        0
    };
    Ok(compute_effective_ptr(ptr, off, es))
}

#[inline(always)]
fn pack_into(
    py: Python<'_>,
    tags: &Bound<'_, PyTuple>,
    sources: &Bound<'_, PyTuple>,
    const_vals: &Bound<'_, PyTuple>,
    args: &Bound<'_, PyTuple>,
    storage: &mut [u64],
    ptrs: &mut [*mut c_void],
) -> PyResult<usize> {
    let n = tags.len();
    let ptr_attr = intern!(py, "_data_ptr");
    let off_attr = intern!(py, "_offset");
    let es_attr = intern!(py, "_elem_size");
    for i in 0..n {
        let tag: u8 = tags.get_item(i)?.extract()?;
        let src: i32 = sources.get_item(i)?.extract()?;
        let obj = if src >= 0 {
            args.get_item(src as usize)?
        } else {
            const_vals.get_item(i)?
        };
        let val_u64: u64 = match tag {
            TAG_TENSOR_PTR => extract_tensor_effective_ptr(&obj, ptr_attr, off_attr, es_attr)?,
            TAG_RAW_PTR | TAG_U64 => obj.extract::<u64>()?,
            TAG_I32 => (obj.extract::<i32>()? as i64) as u64,
            TAG_I64 => obj.extract::<i64>()? as u64,
            TAG_F32 => obj.extract::<f32>()?.to_bits() as u64,
            TAG_U1 => u64::from(obj.extract::<bool>()?),
            other => {
                return Err(PyRuntimeError::new_err(format!(
                    "nbxtensor_native: unknown param tag {other}"
                )))
            }
        };
        storage[i] = val_u64;
        ptrs[i] = &mut storage[i] as *mut u64 as *mut c_void;
    }
    Ok(n)
}

type LaunchKernelFn = unsafe extern "C" fn(
    f: *mut c_void,
    gx: u32,
    gy: u32,
    gz: u32,
    bx: u32,
    by: u32,
    bz: u32,
    shared: u32,
    stream: *mut c_void,
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> i32;

static CUDA_LAUNCH: OnceLock<Result<(Library, LaunchKernelFn), String>> = OnceLock::new();
static HIP_LAUNCH: OnceLock<Result<(Library, LaunchKernelFn), String>> = OnceLock::new();

fn load_launch_symbol(candidates: &[&str], sym: &[u8]) -> Result<(Library, LaunchKernelFn), String> {
    let mut last_err = String::new();
    for name in candidates {
        match unsafe { Library::new(name) } {
            Ok(lib) => {
                let res = unsafe { lib.get::<LaunchKernelFn>(sym).map(|f| *f) };
                match res {
                    Ok(f) => return Ok((lib, f)),
                    Err(e) => last_err = e.to_string(),
                }
            }
            Err(e) => last_err = e.to_string(),
        }
    }
    Err(last_err)
}

fn get_cuda_launch() -> PyResult<LaunchKernelFn> {
    let res = CUDA_LAUNCH.get_or_init(|| {
        #[cfg(target_os = "windows")]
        let libs = ["nvcuda.dll"];
        #[cfg(not(target_os = "windows"))]
        let libs = ["libcuda.so.1", "libcuda.so"];
        load_launch_symbol(&libs, b"cuLaunchKernel\0")
    });
    match res {
        Ok((_, f)) => Ok(*f),
        Err(e) => Err(PyRuntimeError::new_err(format!("CUDA driver load failed: {e}"))),
    }
}

fn get_hip_launch() -> PyResult<LaunchKernelFn> {
    let res = HIP_LAUNCH.get_or_init(|| {
        #[cfg(target_os = "windows")]
        let libs = ["amdhip64.dll", "amdhip64_6.dll"];
        #[cfg(not(target_os = "windows"))]
        let libs = [
            "libamdhip64.so",
            "libamdhip64.so.7",
            "libamdhip64.so.6",
            "libamdhip64.so.5",
        ];
        load_launch_symbol(&libs, b"hipModuleLaunchKernel\0")
    });
    match res {
        Ok((_, f)) => Ok(*f),
        Err(e) => Err(PyRuntimeError::new_err(format!("ROCm HIP driver load failed: {e}"))),
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_module_kernel(
    py: Python<'_>,
    launch_fn: LaunchKernelFn,
    backend_name: &str,
    fn_handle: u64,
    gx: u32,
    gy: u32,
    gz: u32,
    bx: u32,
    by: u32,
    bz: u32,
    shared: u32,
    stream: u64,
    tags: &Bound<'_, PyTuple>,
    sources: &Bound<'_, PyTuple>,
    const_vals: &Bound<'_, PyTuple>,
    args: &Bound<'_, PyTuple>,
) -> PyResult<()> {
    let n = tags.len();
    let rc = if n <= INLINE_CAP {
        let mut storage = [0u64; INLINE_CAP];
        let mut ptrs = [null_mut::<c_void>(); INLINE_CAP];
        pack_into(py, tags, sources, const_vals, args, &mut storage[..n], &mut ptrs[..n])?;
        unsafe {
            launch_fn(
                fn_handle as *mut c_void,
                gx, gy, gz, bx, by, bz, shared,
                stream as *mut c_void,
                ptrs.as_mut_ptr(),
                null_mut(),
            )
        }
    } else {
        let mut storage = vec![0u64; n];
        let mut ptrs = vec![null_mut::<c_void>(); n];
        pack_into(py, tags, sources, const_vals, args, &mut storage, &mut ptrs)?;
        unsafe {
            launch_fn(
                fn_handle as *mut c_void,
                gx, gy, gz, bx, by, bz, shared,
                stream as *mut c_void,
                ptrs.as_mut_ptr(),
                null_mut(),
            )
        }
    };
    if rc != 0 {
        return Err(PyRuntimeError::new_err(format!(
            "{backend_name} launch failed with error code {rc}"
        )));
    }
    Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn cuda_launch(
    py: Python<'_>,
    fn_handle: u64,
    gx: u32,
    gy: u32,
    gz: u32,
    bx: u32,
    by: u32,
    bz: u32,
    shared: u32,
    stream: u64,
    tags: &Bound<'_, PyTuple>,
    sources: &Bound<'_, PyTuple>,
    const_vals: &Bound<'_, PyTuple>,
    args: &Bound<'_, PyTuple>,
) -> PyResult<()> {
    let f = get_cuda_launch()?;
    launch_module_kernel(
        py, f, "CUDA cuLaunchKernel", fn_handle, gx, gy, gz, bx, by, bz, shared, stream,
        tags, sources, const_vals, args,
    )
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn hip_launch(
    py: Python<'_>,
    fn_handle: u64,
    gx: u32,
    gy: u32,
    gz: u32,
    bx: u32,
    by: u32,
    bz: u32,
    shared: u32,
    stream: u64,
    tags: &Bound<'_, PyTuple>,
    sources: &Bound<'_, PyTuple>,
    const_vals: &Bound<'_, PyTuple>,
    args: &Bound<'_, PyTuple>,
) -> PyResult<()> {
    let f = get_hip_launch()?;
    launch_module_kernel(
        py, f, "ROCm hipModuleLaunchKernel", fn_handle, gx, gy, gz, bx, by, bz, shared, stream,
        tags, sources, const_vals, args,
    )
}

// --- Intel XPU Level Zero ---
#[repr(C)]
struct ZeGroupCount {
    group_count_x: u32,
    group_count_y: u32,
    group_count_z: u32,
}

type ZeSetGroupSizeFn = unsafe extern "C" fn(*mut c_void, u32, u32, u32) -> i32;
type ZeSetArgValueFn = unsafe extern "C" fn(*mut c_void, u32, usize, *const c_void) -> i32;
type ZeAppendLaunchFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *const ZeGroupCount,
    *mut c_void,
    u32,
    *mut *mut c_void,
) -> i32;

struct ZeSymbols {
    _lib: Library,
    set_group_size: ZeSetGroupSizeFn,
    set_arg_value: ZeSetArgValueFn,
    append_launch: ZeAppendLaunchFn,
}

unsafe impl Send for ZeSymbols {}
unsafe impl Sync for ZeSymbols {}

static ZE_SYMS: OnceLock<Result<ZeSymbols, String>> = OnceLock::new();

fn get_ze_syms() -> PyResult<&'static ZeSymbols> {
    let res = ZE_SYMS.get_or_init(|| {
        #[cfg(target_os = "windows")]
        let libs = ["ze_loader.dll"];
        #[cfg(not(target_os = "windows"))]
        let libs = ["libze_loader.so.1", "libze_loader.so"];
        let mut last_err = String::new();
        for name in libs {
            match unsafe { Library::new(name) } {
                Ok(lib) => unsafe {
                    let sgs = lib.get::<ZeSetGroupSizeFn>(b"zeKernelSetGroupSize\0").map(|s| *s);
                    let sav = lib.get::<ZeSetArgValueFn>(b"zeKernelSetArgumentValue\0").map(|s| *s);
                    let al = lib.get::<ZeAppendLaunchFn>(b"zeCommandListAppendLaunchKernel\0").map(|s| *s);
                    match (sgs, sav, al) {
                        (Ok(set_group_size), Ok(set_arg_value), Ok(append_launch)) => {
                            return Ok(ZeSymbols { _lib: lib, set_group_size, set_arg_value, append_launch });
                        }
                        (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => last_err = e.to_string(),
                    }
                },
                Err(e) => last_err = e.to_string(),
            }
        }
        Err(last_err)
    });
    match res {
        Ok(s) => Ok(s),
        Err(e) => Err(PyRuntimeError::new_err(format!("Level Zero load failed: {e}"))),
    }
}

#[allow(clippy::too_many_arguments)]
fn ze_execute_with_fns(
    set_group_size: ZeSetGroupSizeFn,
    set_arg_value: ZeSetArgValueFn,
    append_launch: ZeAppendLaunchFn,
    cmd_list: u64,
    kernel_handle: u64,
    dims: LaunchDims,
    arg_ptrs: &[*const c_void],
    tags: &[u8],
) -> PyResult<()> {
    if cmd_list == 0 {
        return Err(PyValueError::new_err(
            "Level Zero command list handle is null (0)",
        ));
    }
    let k = kernel_handle as *mut c_void;
    let rc_gs = unsafe { set_group_size(k, dims.bx, dims.by, dims.bz) };
    if rc_gs != 0 {
        return Err(PyRuntimeError::new_err(format!(
            "zeKernelSetGroupSize failed: {rc_gs}"
        )));
    }
    for (i, &arg_ptr) in arg_ptrs.iter().enumerate() {
        let tag = tags.get(i).copied().unwrap_or(TAG_RAW_PTR);
        let sz = match tag {
            TAG_I32 | TAG_F32 => 4usize,
            TAG_U1 => 1usize,
            _ => 8usize,
        };
        let rc_arg = unsafe { set_arg_value(k, i as u32, sz, arg_ptr) };
        if rc_arg != 0 {
            return Err(PyRuntimeError::new_err(format!(
                "zeKernelSetArgumentValue({i}) failed: {rc_arg}"
            )));
        }
    }
    if dims.shared > 0 {
        let rc_slm = unsafe {
            set_arg_value(
                k,
                arg_ptrs.len() as u32,
                dims.shared as usize,
                std::ptr::null(),
            )
        };
        if rc_slm != 0 {
            return Err(PyRuntimeError::new_err(format!(
                "zeKernelSetArgumentValue(shared local memory) failed: {rc_slm}"
            )));
        }
    }
    let gc = ZeGroupCount {
        group_count_x: dims.gx,
        group_count_y: dims.gy,
        group_count_z: dims.gz,
    };
    let rc_l = unsafe {
        append_launch(
            cmd_list as *mut c_void,
            k,
            &gc,
            null_mut(),
            0,
            null_mut(),
        )
    };
    if rc_l != 0 {
        return Err(PyRuntimeError::new_err(format!(
            "zeCommandListAppendLaunchKernel failed: {rc_l}"
        )));
    }
    Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn ze_launch(
    py: Python<'_>,
    cmd_list: u64,
    kernel_handle: u64,
    gx: u32,
    gy: u32,
    gz: u32,
    bx: u32,
    by: u32,
    bz: u32,
    shared: u32,
    tags: &Bound<'_, PyTuple>,
    sources: &Bound<'_, PyTuple>,
    const_vals: &Bound<'_, PyTuple>,
    args: &Bound<'_, PyTuple>,
) -> PyResult<()> {
    if cmd_list == 0 {
        return Err(PyValueError::new_err(
            "Level Zero command list handle is null (0)",
        ));
    }
    let ze = get_ze_syms()?;
    let n = tags.len();
    let dims = LaunchDims {
        gx,
        gy,
        gz,
        bx,
        by,
        bz,
        shared,
    };
    let mut inline_storage = [0u64; INLINE_CAP];
    let mut inline_ptrs = [null_mut::<c_void>(); INLINE_CAP];
    let mut inline_tags = [0u8; INLINE_CAP];
    let mut heap_storage: Vec<u64> = Vec::new();
    let mut heap_ptrs: Vec<*mut c_void> = Vec::new();
    let mut heap_tags: Vec<u8> = Vec::new();
    if n <= INLINE_CAP {
        pack_into(
            py,
            tags,
            sources,
            const_vals,
            args,
            &mut inline_storage[..n],
            &mut inline_ptrs[..n],
        )?;
        for (i, dst) in inline_tags[..n].iter_mut().enumerate() {
            *dst = tags.get_item(i)?.extract()?;
        }
        let const_ptrs: &[*const c_void] = unsafe {
            std::slice::from_raw_parts(inline_ptrs.as_ptr() as *const *const c_void, n)
        };
        ze_execute_with_fns(
            ze.set_group_size,
            ze.set_arg_value,
            ze.append_launch,
            cmd_list,
            kernel_handle,
            dims,
            const_ptrs,
            &inline_tags[..n],
        )
    } else {
        heap_storage.resize(n, 0);
        heap_ptrs.resize(n, null_mut());
        heap_tags.resize(n, 0);
        pack_into(py, tags, sources, const_vals, args, &mut heap_storage, &mut heap_ptrs)?;
        for (i, dst) in heap_tags.iter_mut().enumerate() {
            *dst = tags.get_item(i)?.extract()?;
        }
        let const_ptrs: &[*const c_void] = unsafe {
            std::slice::from_raw_parts(heap_ptrs.as_ptr() as *const *const c_void, n)
        };
        ze_execute_with_fns(
            ze.set_group_size,
            ze.set_arg_value,
            ze.append_launch,
            cmd_list,
            kernel_handle,
            dims,
            const_ptrs,
            &heap_tags,
        )
    }
}

type CudaMemcpyDtoDFn = unsafe extern "C" fn(dst: u64, src: u64, nbytes: usize, stream: *mut c_void) -> i32;
type HipMemcpyDtoDFn = unsafe extern "C" fn(dst: *mut c_void, src: *const c_void, nbytes: usize, stream: *mut c_void) -> i32;
type ZeAppendCopyFn = unsafe extern "C" fn(
    cmdlist: *mut c_void,
    dst: *mut c_void,
    src: *const c_void,
    size: usize,
    signal_event: *mut c_void,
    num_wait_events: u32,
    wait_events: *mut *mut c_void,
) -> i32;

static CUDA_MEMCPY_D2D: OnceLock<Result<(Library, CudaMemcpyDtoDFn), String>> = OnceLock::new();
static HIP_MEMCPY_D2D: OnceLock<Result<(Library, HipMemcpyDtoDFn), String>> = OnceLock::new();
static ZE_APPEND_COPY: OnceLock<Result<(Library, ZeAppendCopyFn), String>> = OnceLock::new();

fn get_cuda_memcpy_d2d() -> Result<CudaMemcpyDtoDFn, String> {
    let res = CUDA_MEMCPY_D2D.get_or_init(|| {
        #[cfg(target_os = "windows")]
        let libs = ["nvcuda.dll"];
        #[cfg(not(target_os = "windows"))]
        let libs = ["libcuda.so.1", "libcuda.so"];
        let mut last_err = String::new();
        for name in libs {
            match unsafe { Library::new(name) } {
                Ok(lib) => match unsafe { lib.get::<CudaMemcpyDtoDFn>(b"cuMemcpyDtoDAsync_v2\0").map(|f| *f) } {
                    Ok(f) => return Ok((lib, f)),
                    Err(e) => last_err = e.to_string(),
                },
                Err(e) => last_err = e.to_string(),
            }
        }
        Err(last_err)
    });
    res.as_ref().map(|(_, f)| *f).map_err(|e| e.clone())
}

fn get_hip_memcpy_d2d() -> Result<HipMemcpyDtoDFn, String> {
    let res = HIP_MEMCPY_D2D.get_or_init(|| {
        #[cfg(target_os = "windows")]
        let libs = ["amdhip64.dll", "amdhip64_6.dll"];
        #[cfg(not(target_os = "windows"))]
        let libs = [
            "libamdhip64.so",
            "libamdhip64.so.7",
            "libamdhip64.so.6",
            "libamdhip64.so.5",
        ];
        let mut last_err = String::new();
        for name in libs {
            match unsafe { Library::new(name) } {
                Ok(lib) => match unsafe { lib.get::<HipMemcpyDtoDFn>(b"hipMemcpyDtoDAsync\0").map(|f| *f) } {
                    Ok(f) => return Ok((lib, f)),
                    Err(e) => last_err = e.to_string(),
                },
                Err(e) => last_err = e.to_string(),
            }
        }
        Err(last_err)
    });
    res.as_ref().map(|(_, f)| *f).map_err(|e| e.clone())
}

fn get_ze_append_copy() -> Result<ZeAppendCopyFn, String> {
    let res = ZE_APPEND_COPY.get_or_init(|| {
        #[cfg(target_os = "windows")]
        let libs = ["ze_loader.dll"];
        #[cfg(not(target_os = "windows"))]
        let libs = ["libze_loader.so.1", "libze_loader.so"];
        let mut last_err = String::new();
        for name in libs {
            match unsafe { Library::new(name) } {
                Ok(lib) => match unsafe { lib.get::<ZeAppendCopyFn>(b"zeCommandListAppendMemoryCopy\0").map(|f| *f) } {
                    Ok(f) => return Ok((lib, f)),
                    Err(e) => last_err = e.to_string(),
                },
                Err(e) => last_err = e.to_string(),
            }
        }
        Err(last_err)
    });
    res.as_ref().map(|(_, f)| *f).map_err(|e| e.clone())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn op_cat_dim0_memcpy_fast(
    py: Python<'_>,
    tensor_cls: &Bound<'_, PyAny>,
    tensors: &Bound<'_, PySequence>,
    backend: u8,
    stream: u64,
    dev_str: String,
    gen: u64,
) -> PyResult<Option<Py<PyAny>>> {
    if backend == 2 && stream == 0 {
        return Err(PyValueError::new_err(
            "Level Zero command list handle is null (0)",
        ));
    }
    let count = tensors.len()?;
    if !(2..=8).contains(&count) {
        return Ok(None);
    }
    let mut srcs: Vec<(u64, usize)> = Vec::with_capacity(count);
    let mut dev_idx = -1i32;
    let mut dt_id = -1i64;
    let mut elem_size = 0i64;
    let mut out_dtype: Option<Py<PyAny>> = None;
    let mut out_shape: Vec<i64> = Vec::new();
    let mut dim0_sum = 0i64;

    for i in 0..count {
        let item = tensors.get_item(i)?;
        let Ok(tb) = item.downcast::<NativeTensorBase>() else {
            return Ok(None);
        };
        let t = tb.borrow();
        if !t._contig || t._data_ptr == 0 || t._numel <= 0 {
            return Ok(None);
        }
        let cur_dt = t._dtype.bind(py).extract::<i64>().unwrap_or(-1);
        let sb = t._shape.bind(py);
        let ndim = sb.len();
        if ndim == 0 {
            return Ok(None);
        }
        if i == 0 {
            dev_idx = t._device_idx;
            dt_id = cur_dt;
            elem_size = t._elem_size;
            out_dtype = Some(t._dtype.clone_ref(py));
            for d in 0..ndim {
                out_shape.push(sb.get_item(d)?.extract::<i64>()?);
            }
            dim0_sum = out_shape[0];
        } else {
            if t._device_idx != dev_idx || cur_dt != dt_id || ndim != out_shape.len() {
                return Ok(None);
            }
            for (d, &expected) in out_shape.iter().enumerate().skip(1) {
                if sb.get_item(d)?.extract::<i64>()? != expected {
                    return Ok(None);
                }
            }
            dim0_sum += sb.get_item(0)?.extract::<i64>()?;
        }
        srcs.push((t.effective_data_ptr(), t._nbytes as usize));
    }

    out_shape[0] = dim0_sum;
    let ndim = out_shape.len();
    let mut out_strides = vec![1i64; ndim];
    let mut stride = 1i64;
    for d in (0..ndim).rev() {
        out_strides[d] = stride;
        stride *= out_shape[d];
    }
    let out_numel = stride;
    let out_nbytes = out_numel * elem_size;
    let Some((pool, out_ptr, want)) = pool_take_aligned(dev_idx, out_nbytes as u64) else {
        return Ok(None);
    };

    let res: Result<(), String> = match backend {
        0 => match get_cuda_memcpy_d2d() {
            Ok(f) => {
                let mut dst_off = 0u64;
                let mut err = Ok(());
                for &(src_ptr, nb) in &srcs {
                    if nb > 0 {
                        let rc = unsafe { f(out_ptr + dst_off, src_ptr, nb, stream as *mut c_void) };
                        if rc != 0 {
                            err = Err(format!("cuMemcpyDtoDAsync_v2 failed: {rc}"));
                            break;
                        }
                        dst_off += nb as u64;
                    }
                }
                err
            }
            Err(e) => Err(e),
        },
        1 => match get_hip_memcpy_d2d() {
            Ok(f) => {
                let mut dst_off = 0u64;
                let mut err = Ok(());
                for &(src_ptr, nb) in &srcs {
                    if nb > 0 {
                        let rc = unsafe {
                            f(
                                (out_ptr + dst_off) as *mut c_void,
                                src_ptr as *const c_void,
                                nb,
                                stream as *mut c_void,
                            )
                        };
                        if rc != 0 {
                            err = Err(format!("hipMemcpyDtoDAsync failed: {rc}"));
                            break;
                        }
                        dst_off += nb as u64;
                    }
                }
                err
            }
            Err(e) => Err(e),
        },
        2 => match get_ze_append_copy() {
            Ok(f) => {
                let mut dst_off = 0u64;
                let mut err = Ok(());
                for &(src_ptr, nb) in &srcs {
                    if nb > 0 {
                        let rc = unsafe {
                            f(
                                stream as *mut c_void,
                                (out_ptr + dst_off) as *mut c_void,
                                src_ptr as *const c_void,
                                nb,
                                null_mut(),
                                0,
                                null_mut(),
                            )
                        };
                        if rc != 0 {
                            err = Err(format!("zeCommandListAppendMemoryCopy failed: {rc}"));
                            break;
                        }
                        dst_off += nb as u64;
                    }
                }
                err
            }
            Err(e) => Err(e),
        },
        _ => Err(format!("unsupported backend {backend} for op_cat_dim0_memcpy_fast")),
    };
    if let Err(e) = res {
        pool_release_aligned(&pool, out_ptr, want);
        return Err(PyRuntimeError::new_err(e));
    }

    let shape = PyTuple::new(py, &out_shape)?.unbind();
    let strides = PyTuple::new(py, &out_strides)?.unbind();
    let dev_py = PyString::new(py, &dev_str).unbind();
    let out_obj = spawn_fast_tensor(
        py,
        tensor_cls,
        out_ptr,
        Some((pool, want)),
        shape,
        strides,
        out_dtype.unwrap(),
        dev_py,
        dev_idx,
        gen,
        out_numel,
        elem_size,
        out_nbytes,
    )?;
    Ok(Some(out_obj))
}

// --- Apple Metal runtime availability ---
#[pyfunction]
pub fn metal_available() -> bool {
    #[cfg(target_os = "macos")]
    {
        unsafe { Library::new("/System/Library/Frameworks/Metal.framework/Metal").is_ok() }
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

#[pyfunction]
pub fn cuda_available() -> bool {
    get_cuda_launch().is_ok()
}

#[pyfunction]
pub fn hip_available() -> bool {
    get_hip_launch().is_ok()
}

#[inline]
pub(crate) fn tensor_sig_code(dt_id: u8, eff_ptr: u64, align_p: bool) -> u128 {
    let aligned = u128::from(align_p && ((eff_ptr & 15) == 0));
    12 + u128::from(dt_id & 0x1f) * 2 + aligned
}

#[pyfunction]
pub fn fast_arg_sig_u128(
    py: Python<'_>,
    args: &Bound<'_, PyTuple>,
    modes: &Bound<'_, PyBytes>,
) -> PyResult<Option<u128>> {
    // Mode per positional arg:
    // 0 = constexpr or unsupported -> return None (Python handles specialization)
    // 1 = fixed annotation / non-specialized -> constant code 1
    // 2 = specialized + aligned
    // 3 = specialized, unaligned
    let mode_bytes = modes.as_bytes();
    let n = args.len();
    if n > 21 || n > mode_bytes.len() {
        return Ok(None);
    }
    let ptr_attr = intern!(py, "_data_ptr");
    let off_attr = intern!(py, "_offset");
    let es_attr = intern!(py, "_elem_size");
    let dtype_attr = intern!(py, "_dtype");
    let val_attr = intern!(py, "value");
    let mut sig: u128 = 0;
    for (i, &mode) in mode_bytes.iter().enumerate().take(n) {
        if mode == 0 {
            return Ok(None);
        }
        let code: u128 = if mode == 1 {
            1
        } else {
            let align_p = mode == 2;
            let obj = args.get_item(i)?;
            if obj.is_none() {
                2
            } else if obj.is_instance_of::<pyo3::types::PyBool>() {
                3
            } else if obj.is_exact_instance_of::<pyo3::types::PyInt>() {
                let v: i128 = obj.extract()?;
                if v == 1 {
                    4
                } else {
                    let aligned = align_p && ((v & 15) == 0);
                    if (-2147483648..2147483647).contains(&v) {
                        if aligned { 5 } else { 6 }
                    } else if (i64::MIN as i128..i64::MAX as i128).contains(&v) {
                        if aligned { 7 } else { 8 }
                    } else if (0..=u64::MAX as i128).contains(&v) {
                        if aligned { 9 } else { 10 }
                    } else {
                        return Ok(None);
                    }
                }
            } else if obj.is_exact_instance_of::<pyo3::types::PyFloat>() {
                11
            } else if let Ok(tb) = obj.downcast::<NativeTensorBase>() {
                let b = tb.borrow();
                let eff_ptr = b.effective_data_ptr();
                let dt_obj = b._dtype.bind(py);
                let Ok(dt_id) = dt_obj
                    .extract::<u8>()
                    .or_else(|_| dt_obj.getattr(val_attr).and_then(|v| v.extract::<u8>()))
                else {
                    return Ok(None);
                };
                tensor_sig_code(dt_id, eff_ptr, align_p)
            } else if let (Ok(ptr_obj), Ok(dt_obj)) = (obj.getattr(ptr_attr), obj.getattr(dtype_attr)) {
                let ptr: u64 = ptr_obj.extract()?;
                let off: i64 = if obj.hasattr(off_attr)? {
                    obj.getattr(off_attr)?.extract()?
                } else {
                    0
                };
                let es: i64 = if off != 0 {
                    if !obj.hasattr(es_attr)? {
                        return Ok(None);
                    }
                    obj.getattr(es_attr)?.extract()?
                } else {
                    0
                };
                let eff_ptr = compute_effective_ptr(ptr, off, es);
                let Ok(dt_id) = dt_obj
                    .extract::<u8>()
                    .or_else(|_| dt_obj.getattr(val_attr).and_then(|v| v.extract::<u8>()))
                else {
                    return Ok(None);
                };
                tensor_sig_code(dt_id, eff_ptr, align_p)
            } else {
                return Ok(None);
            }
        };
        // Pack 6 bits per arg (0..63); 21 * 6 = 126 bits fits in u128.
        sig |= (code & 0x3f) << (i * 6);
    }
    Ok(Some(sig))
}

#[pyfunction]
pub fn ze_available() -> bool {
    get_ze_syms().is_ok()
}

pub(crate) fn launch_prebound_module_with_fn(
    f: LaunchKernelFn,
    backend_name: &str,
    fn_handle: u64,
    dims: LaunchDims,
    stream: u64,
    storage: &mut [u64],
) -> PyResult<()> {
    let n = storage.len();
    let mut ptrs = [null_mut::<c_void>(); INLINE_CAP];
    if n <= INLINE_CAP {
        for (dst, src) in ptrs[..n].iter_mut().zip(storage.iter_mut()) {
            *dst = src as *mut u64 as *mut c_void;
        }
        let rc = unsafe {
            f(
                fn_handle as *mut c_void,
                dims.gx, dims.gy, dims.gz, dims.bx, dims.by, dims.bz, dims.shared,
                stream as *mut c_void,
                ptrs.as_mut_ptr(),
                null_mut(),
            )
        };
        if rc != 0 {
            return Err(PyRuntimeError::new_err(format!("{backend_name} failed: {rc}")));
        }
        return Ok(());
    }
    let mut heap_ptrs: Vec<*mut c_void> = storage
        .iter_mut()
        .map(|s| s as *mut u64 as *mut c_void)
        .collect();
    let rc = unsafe {
        f(
            fn_handle as *mut c_void,
            dims.gx, dims.gy, dims.gz, dims.bx, dims.by, dims.bz, dims.shared,
            stream as *mut c_void,
            heap_ptrs.as_mut_ptr(),
            null_mut(),
        )
    };
    if rc != 0 {
        return Err(PyRuntimeError::new_err(format!("{backend_name} failed: {rc}")));
    }
    Ok(())
}

pub fn launch_prebound_cuda(
    fn_handle: u64,
    dims: LaunchDims,
    stream: u64,
    storage: &mut [u64],
) -> PyResult<()> {
    let f = get_cuda_launch()?;
    launch_prebound_module_with_fn(f, "CUDA cuLaunchKernel", fn_handle, dims, stream, storage)
}

pub fn launch_prebound_hip(
    fn_handle: u64,
    dims: LaunchDims,
    stream: u64,
    storage: &mut [u64],
) -> PyResult<()> {
    let f = get_hip_launch()?;
    launch_prebound_module_with_fn(f, "ROCm hipModuleLaunchKernel", fn_handle, dims, stream, storage)
}

pub fn launch_prebound_ze(
    cmd_list: u64,
    kernel_handle: u64,
    dims: LaunchDims,
    storage: &[u64],
    tags: &[u8],
) -> PyResult<()> {
    if cmd_list == 0 {
        return Err(PyValueError::new_err(
            "Level Zero command list handle is null (0)",
        ));
    }
    let ze = get_ze_syms()?;
    let n = storage.len();
    let mut inline_ptrs = [std::ptr::null::<c_void>(); INLINE_CAP];
    let heap_ptrs: Vec<*const c_void>;
    let ptr_slice: &[*const c_void] = if n <= INLINE_CAP {
        for (dst, val) in inline_ptrs[..n].iter_mut().zip(storage.iter()) {
            *dst = val as *const u64 as *const c_void;
        }
        &inline_ptrs[..n]
    } else {
        heap_ptrs = storage
            .iter()
            .map(|val| val as *const u64 as *const c_void)
            .collect();
        &heap_ptrs
    };
    ze_execute_with_fns(
        ze.set_group_size,
        ze.set_arg_value,
        ze.append_launch,
        cmd_list,
        kernel_handle,
        dims,
        ptr_slice,
        tags,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn effective_ptr_and_alignment_signature() {
        let base = 0x1000_0000u64;
        assert_eq!(compute_effective_ptr(base, 0, 2), base);
        assert_eq!(compute_effective_ptr(base, 1, 2), base + 2);
        assert_eq!(compute_effective_ptr(base, 8, 2), base + 16);

        let aligned = tensor_sig_code(1, compute_effective_ptr(base, 0, 2), true);
        let misaligned = tensor_sig_code(1, compute_effective_ptr(base, 1, 2), true);
        let realigned = tensor_sig_code(1, compute_effective_ptr(base, 8, 2), true);
        assert_ne!(aligned, misaligned);
        assert_eq!(aligned, realigned);
    }

    #[test]
    fn module_launch_kernel_params_pointer_table() {
        static CAPTURED: Mutex<Vec<u64>> = Mutex::new(Vec::new());
        unsafe extern "C" fn mock_launch(
            _f: *mut c_void,
            _gx: u32,
            _gy: u32,
            _gz: u32,
            _bx: u32,
            _by: u32,
            _bz: u32,
            _shared: u32,
            _stream: *mut c_void,
            kernel_params: *mut *mut c_void,
            _extra: *mut *mut c_void,
        ) -> i32 {
            let mut out = CAPTURED.lock().unwrap();
            out.clear();
            for i in 0..4 {
                let p = *kernel_params.add(i) as *const u64;
                out.push(*p);
            }
            0
        }
        let mut storage = [0x1122_3344_5566_7788u64, 42u64, 0x3F80_0000u64, 1u64];
        let dims = LaunchDims { gx: 2, gy: 1, gz: 1, bx: 64, by: 1, bz: 1, shared: 0 };
        launch_prebound_module_with_fn(mock_launch, "mock", 0xCAFE, dims, 0xBEEF, &mut storage).unwrap();
        assert_eq!(*CAPTURED.lock().unwrap(), storage);
    }

    #[test]
    fn ze_launch_argument_sizes_shared_slm_and_null_cmd_list_guard() {
        #[derive(Default)]
        struct ZeLog {
            group: (u32, u32, u32),
            args: Vec<(u32, usize, u64)>,
            launch_cmd_list: u64,
            grid: (u32, u32, u32),
        }
        static ZE_LOG: Mutex<Option<ZeLog>> = Mutex::new(None);
        unsafe extern "C" fn mock_gs(_k: *mut c_void, bx: u32, by: u32, bz: u32) -> i32 {
            let mut g = ZE_LOG.lock().unwrap();
            g.get_or_insert_with(ZeLog::default).group = (bx, by, bz);
            0
        }
        unsafe extern "C" fn mock_arg(_k: *mut c_void, idx: u32, sz: usize, val: *const c_void) -> i32 {
            let v = if val.is_null() { 0 } else { *(val as *const u64) };
            let mut g = ZE_LOG.lock().unwrap();
            g.get_or_insert_with(ZeLog::default).args.push((idx, sz, v));
            0
        }
        unsafe extern "C" fn mock_launch(
            cmd_list: *mut c_void,
            _k: *mut c_void,
            gc: *const ZeGroupCount,
            _ev: *mut c_void,
            _nw: u32,
            _we: *mut *mut c_void,
        ) -> i32 {
            let mut g = ZE_LOG.lock().unwrap();
            let log = g.get_or_insert_with(ZeLog::default);
            log.launch_cmd_list = cmd_list as u64;
            log.grid = ((*gc).group_count_x, (*gc).group_count_y, (*gc).group_count_z);
            0
        }

        let dims = LaunchDims { gx: 4, gy: 2, gz: 1, bx: 32, by: 1, bz: 1, shared: 4096 };
        let storage = [0xDEAD_0000u64, 128u64, 1u64];
        let tags = [TAG_TENSOR_PTR, TAG_I32, TAG_U1];
        let ptrs: Vec<*const c_void> = storage.iter().map(|v| v as *const u64 as *const c_void).collect();

        // Null command list must be refused before driver calls
        assert!(ze_execute_with_fns(mock_gs, mock_arg, mock_launch, 0, 0x1234, dims, &ptrs, &tags).is_err());

        *ZE_LOG.lock().unwrap() = Some(ZeLog::default());
        ze_execute_with_fns(mock_gs, mock_arg, mock_launch, 0xABCD, 0x1234, dims, &ptrs, &tags).unwrap();
        let log = ZE_LOG.lock().unwrap().take().unwrap();
        assert_eq!(log.launch_cmd_list, 0xABCD);
        assert_eq!(log.group, (32, 1, 1));
        assert_eq!(log.grid, (4, 2, 1));
        assert_eq!(
            log.args,
            vec![
                (0, 8, 0xDEAD_0000u64),
                (1, 4, 128u64),
                (2, 1, 1u64),
                (3, 4096, 0u64), // shared local memory trailing argument with NULL ptr
            ]
        );
    }
}
