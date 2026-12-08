// Copyright (c) 2026 Hocine Benkelaya - NeuroBrix / nbxtensor (Apache-2.0)

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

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
