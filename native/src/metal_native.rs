// Copyright (c) 2026 Hocine Benkelaya - NeuroBrix / nbxtensor (Apache-2.0)

#[cfg(target_os = "macos")]
use crate::pool::{pool_release_aligned, pool_take_aligned};
#[cfg(target_os = "macos")]
use crate::tensor_base::{spawn_fast_tensor, NativeTensorBase};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PySequence;
#[cfg(target_os = "macos")]
use pyo3::types::{PyString, PyTuple};
use std::collections::BTreeMap;
use std::sync::{OnceLock, RwLock};

static METAL_BUFFERS: OnceLock<RwLock<BTreeMap<u64, (u64, u64)>>> = OnceLock::new();

fn get_metal_buffers() -> &'static RwLock<BTreeMap<u64, (u64, u64)>> {
    METAL_BUFFERS.get_or_init(|| RwLock::new(BTreeMap::new()))
}

#[pyfunction]
pub fn metal_register_buffer(base: u64, size: u64, buf_id: u64) {
    get_metal_buffers().write().unwrap().insert(base, (size, buf_id));
}

#[pyfunction]
pub fn metal_unregister_buffer(base: u64) {
    get_metal_buffers().write().unwrap().remove(&base);
}

#[inline]
pub fn resolve_metal_ptr(addr: u64) -> Option<(u64, u64)> {
    let map = get_metal_buffers().read().unwrap();
    if let Some((&base, &(size, buf_id))) = map.range(..=addr).next_back() {
        let off = addr - base;
        if off < size {
            return Some((buf_id, off));
        }
    }
    None
}

const METAL_INLINE_CAP: usize = 32;

/// Refuses a Metal grid whose threads along one axis do not fit the 32-bit `uint` of `thread_position_in_grid`: the
/// dispatch would wrap them and run a fraction of the grid, a wrong result in silence (2**24 threadgroups of 256
/// threads ran no work-item, M4 Pro 2026-12-22). The Python seam refuses first (`launcher.grid_refusal`); this is the
/// native sink's own guard, reached by plan replays too. The bound is the width of the index type, `u32`.
pub fn refuse_a_wrapping_metal_grid(grid: [u64; 3], block: [u64; 3]) -> Result<(), String> {
    for axis in 0..3 {
        let items = (grid[axis] as u128) * (block[axis] as u128);
        if items > u32::MAX as u128 {
            return Err(format!(
                "ZERO FALLBACK: Metal grid axis {axis} has {} threadgroups of {} threads, {items} threads; a \
                 kernel indexes them in 32 bits, so the launch is refused, never wrapped",
                grid[axis], block[axis]
            ));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn dispatch_metal_from_ptrs(
    encoder_ptr: u64,
    pso_ptr: u64,
    shared: u64,
    ptrs: &[u64],
    scalars: Option<&[u8]>,
    gx: u64,
    gy: u64,
    gz: u64,
    bx: u64,
    by: u64,
    bz: u64,
) -> Result<(), String> {
    let n = ptrs.len();
    let mut inline_bufs = [(0u64, 0u64); METAL_INLINE_CAP];
    let mut heap_bufs: Vec<(u64, u64)> = if n > METAL_INLINE_CAP {
        Vec::with_capacity(n)
    } else {
        Vec::new()
    };
    {
        let map = get_metal_buffers().read().unwrap();
        for (i, &addr) in ptrs.iter().enumerate() {
            let Some((&base, &(size, buf_id))) = map.range(..=addr).next_back() else {
                return Err(format!("unregistered Metal pointer: {addr:#x}"));
            };
            let off = addr - base;
            if off >= size {
                return Err(format!("Metal pointer out of bounds: {addr:#x}"));
            }
            if n <= METAL_INLINE_CAP {
                inline_bufs[i] = (buf_id, off);
            } else {
                heap_bufs.push((buf_id, off));
            }
        }
    }
    let bufs_slice = if n <= METAL_INLINE_CAP {
        &inline_bufs[..n]
    } else {
        &heap_bufs[..]
    };
    #[cfg(target_os = "macos")]
    {
        imp::dispatch_fast(
            encoder_ptr,
            pso_ptr,
            shared,
            bufs_slice,
            scalars,
            &[],
            gx,
            gy,
            gz,
            bx,
            by,
            bz,
        )
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (encoder_ptr, pso_ptr, shared, bufs_slice, scalars, gx, gy, gz, bx, by, bz);
        Err("metal_dispatch_fast is macOS only".to_string())
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use libloading::Library;
    use std::ffi::{c_char, c_void};
    use std::sync::OnceLock;

    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct MTLSize {
        pub width: usize,
        pub height: usize,
        pub depth: usize,
    }

    type SelFn = unsafe extern "C" fn(*const c_char) -> *mut c_void;

    struct ObjcSyms {
        _lib: Library,
        msg_send: *const c_void,
        sel_set_pso: *mut c_void,
        sel_set_tg_mem: *mut c_void,
        sel_set_buf: *mut c_void,
        sel_set_bytes: *mut c_void,
        sel_dispatch: *mut c_void,
        sel_copy_buf: *mut c_void,
    }

    unsafe impl Send for ObjcSyms {}
    unsafe impl Sync for ObjcSyms {}

    static OBJC: OnceLock<Result<ObjcSyms, String>> = OnceLock::new();

    fn get_objc() -> Result<&'static ObjcSyms, String> {
        OBJC.get_or_init(|| unsafe {
            let lib = Library::new("/usr/lib/libobjc.A.dylib").map_err(|e| e.to_string())?;
            let sel_reg: SelFn = *lib
                .get::<SelFn>(b"sel_registerName\0")
                .map_err(|e| e.to_string())?;
            let msg_send: *const c_void = *lib
                .get::<*const c_void>(b"objc_msgSend\0")
                .map_err(|e| e.to_string())?;
            Ok(ObjcSyms {
                _lib: lib,
                msg_send,
                sel_set_pso: sel_reg(b"setComputePipelineState:\0".as_ptr() as *const c_char),
                sel_set_tg_mem: sel_reg(
                    b"setThreadgroupMemoryLength:atIndex:\0".as_ptr() as *const c_char
                ),
                sel_set_buf: sel_reg(b"setBuffer:offset:atIndex:\0".as_ptr() as *const c_char),
                sel_set_bytes: sel_reg(b"setBytes:length:atIndex:\0".as_ptr() as *const c_char),
                sel_dispatch: sel_reg(
                    b"dispatchThreadgroups:threadsPerThreadgroup:\0".as_ptr() as *const c_char,
                ),
                sel_copy_buf: sel_reg(
                    b"copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:\0".as_ptr()
                        as *const c_char,
                ),
            })
        })
        .as_ref()
        .map_err(|e| e.clone())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_fast(
        encoder_ptr: u64,
        pso_ptr: u64,
        shared: u64,
        bufs: &[(u64, u64)],
        scalars: Option<&[u8]>,
        trailing: &[(u64, u64)],
        gx: u64,
        gy: u64,
        gz: u64,
        bx: u64,
        by: u64,
        bz: u64,
    ) -> Result<(), String> {
        super::refuse_a_wrapping_metal_grid([gx, gy, gz], [bx, by, bz])?;
        let objc = get_objc()?;
        let enc = encoder_ptr as *mut c_void;
        let pso = pso_ptr as *mut c_void;
        unsafe {
            let f_pso: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
                std::mem::transmute(objc.msg_send);
            f_pso(enc, objc.sel_set_pso, pso);

            if shared > 0 {
                let f_tg: unsafe extern "C" fn(*mut c_void, *mut c_void, usize, usize) =
                    std::mem::transmute(objc.msg_send);
                f_tg(enc, objc.sel_set_tg_mem, shared as usize, 0);
            }

            let f_buf: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *mut c_void,
                usize,
                usize,
            ) = std::mem::transmute(objc.msg_send);
            let mut idx = 0usize;
            for &(b, off) in bufs {
                f_buf(enc, objc.sel_set_buf, b as *mut c_void, off as usize, idx);
                idx += 1;
            }
            if let Some(sc) = scalars {
                if !sc.is_empty() {
                    let f_bytes: unsafe extern "C" fn(
                        *mut c_void,
                        *mut c_void,
                        *const c_void,
                        usize,
                        usize,
                    ) = std::mem::transmute(objc.msg_send);
                    f_bytes(
                        enc,
                        objc.sel_set_bytes,
                        sc.as_ptr() as *const c_void,
                        sc.len(),
                        idx,
                    );
                    idx += 1;
                }
            }
            for &(b, off) in trailing {
                f_buf(enc, objc.sel_set_buf, b as *mut c_void, off as usize, idx);
                idx += 1;
            }

            let f_disp: unsafe extern "C" fn(*mut c_void, *mut c_void, MTLSize, MTLSize) =
                std::mem::transmute(objc.msg_send);
            f_disp(
                enc,
                objc.sel_dispatch,
                MTLSize {
                    width: gx as usize,
                    height: gy as usize,
                    depth: gz as usize,
                },
                MTLSize {
                    width: bx as usize,
                    height: by as usize,
                    depth: bz as usize,
                },
            );
        }
        Ok(())
    }

    pub fn cat_blit_fast(
        encoder_ptr: u64,
        dst_buf: u64,
        dst_base_off: u64,
        srcs: &[(u64, u64, u64)],
    ) -> Result<(), String> {
        let objc = get_objc()?;
        let enc = encoder_ptr as *mut c_void;
        let dst = dst_buf as *mut c_void;
        let mut dst_off = dst_base_off as usize;
        unsafe {
            let f_copy: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *mut c_void,
                usize,
                *mut c_void,
                usize,
                usize,
            ) = std::mem::transmute(objc.msg_send);
            for &(src_buf, src_off, nbytes) in srcs {
                let sz = nbytes as usize;
                if sz > 0 {
                    f_copy(
                        enc,
                        objc.sel_copy_buf,
                        src_buf as *mut c_void,
                        src_off as usize,
                        dst,
                        dst_off,
                        sz,
                    );
                    dst_off += sz;
                }
            }
        }
        Ok(())
    }
}

#[pyfunction]
#[pyo3(signature = (encoder_ptr, pso_ptr, shared, bufs, scalars, trailing, gx, gy, gz, bx, by, bz))]
#[allow(clippy::too_many_arguments)]
pub fn metal_dispatch_fast(
    encoder_ptr: u64,
    pso_ptr: u64,
    shared: u64,
    bufs: Vec<(u64, u64)>,
    scalars: Option<Vec<u8>>,
    trailing: Vec<(u64, u64)>,
    gx: u64,
    gy: u64,
    gz: u64,
    bx: u64,
    by: u64,
    bz: u64,
) -> PyResult<()> {
    #[cfg(target_os = "macos")]
    {
        imp::dispatch_fast(
            encoder_ptr,
            pso_ptr,
            shared,
            &bufs,
            scalars.as_deref(),
            &trailing,
            gx,
            gy,
            gz,
            bx,
            by,
            bz,
        )
        .map_err(PyRuntimeError::new_err)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (
            encoder_ptr, pso_ptr, shared, bufs, scalars, trailing, gx, gy, gz, bx, by, bz,
        );
        Err(PyRuntimeError::new_err("metal_dispatch_fast is macOS only"))
    }
}

#[pyfunction]
pub fn metal_cat_blit_fast(
    encoder_ptr: u64,
    dst_buf: u64,
    dst_base_off: u64,
    srcs: Vec<(u64, u64, u64)>,
) -> PyResult<()> {
    #[cfg(target_os = "macos")]
    {
        imp::cat_blit_fast(encoder_ptr, dst_buf, dst_base_off, &srcs)
            .map_err(PyRuntimeError::new_err)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (encoder_ptr, dst_buf, dst_base_off, srcs);
        Err(PyRuntimeError::new_err("metal_cat_blit_fast is macOS only"))
    }
}

#[pyfunction]
pub fn metal_op_cat_dim0_fast(
    py: Python<'_>,
    tensor_cls: &Bound<'_, PyAny>,
    tensors: &Bound<'_, PySequence>,
    encoder_ptr: u64,
    dev_str: String,
    gen: u64,
) -> PyResult<Option<Py<PyAny>>> {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (py, tensor_cls, tensors, encoder_ptr, dev_str, gen);
        Err(PyRuntimeError::new_err("metal_op_cat_dim0_fast is macOS only"))
    }
    #[cfg(target_os = "macos")]
    {
        let count = tensors.len()?;
        if !(2..=4).contains(&count) {
            return Ok(None);
        }
        let mut srcs: Vec<(u64, u64, u64)> = Vec::with_capacity(count);
        let mut dev_idx = -1i32;
        let mut dt_id = -1i64;
        let mut elem_size = 0i64;
        let mut out_dtype: Option<Py<PyAny>> = None;
        let mut out_shape: Vec<i64> = Vec::new();
        let mut dim0_sum = 0i64;

        {
            let map = get_metal_buffers().read().unwrap();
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
                let addr = t.effective_data_ptr();
                let Some((&base, &(size, buf_id))) = map.range(..=addr).next_back() else {
                    return Ok(None);
                };
                let off = addr - base;
                if off + (t._nbytes as u64) > size {
                    return Ok(None);
                }
                srcs.push((buf_id, off, t._nbytes as u64));
            }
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
        let Some((dst_buf, dst_off)) = resolve_metal_ptr(out_ptr) else {
            pool_release_aligned(&pool, out_ptr, want);
            return Ok(None);
        };

        if let Err(e) = imp::cat_blit_fast(encoder_ptr, dst_buf, dst_off, &srcs) {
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_buffer_registry_resolve_and_unregister() {
        metal_register_buffer(0x10_0000, 0x2000, 42);
        assert_eq!(resolve_metal_ptr(0x10_0000), Some((42, 0)));
        assert_eq!(resolve_metal_ptr(0x10_0800), Some((42, 0x800)));
        assert_eq!(resolve_metal_ptr(0x10_1FFF), Some((42, 0x1FFF)));
        assert_eq!(resolve_metal_ptr(0x10_2000), None);
        assert_eq!(resolve_metal_ptr(0x09_FFFF), None);
        metal_unregister_buffer(0x10_0000);
        assert_eq!(resolve_metal_ptr(0x10_0000), None);
    }

    #[test]
    fn a_metal_grid_past_32_bit_threads_on_an_axis_is_refused() {
        // the grid the measurement caught: 2**24 threadgroups of 256 threads, 2**32 threads, wrapped to 0
        let err = refuse_a_wrapping_metal_grid([1 << 24, 1, 1], [256, 1, 1]).unwrap_err();
        assert!(err.contains("axis 0") && err.contains("4294967296"), "{err}");
        // one thread short of the wrap launches; so does a grid that spreads the same threads over two axes
        assert!(refuse_a_wrapping_metal_grid([(1 << 24) - 1, 1, 1], [256, 1, 1]).is_ok());
        assert!(refuse_a_wrapping_metal_grid([1 << 23, 2, 1], [256, 1, 1]).is_ok());
        assert!(refuse_a_wrapping_metal_grid([1, 1 << 30, 1], [1, 8, 1]).is_err());
    }
}
