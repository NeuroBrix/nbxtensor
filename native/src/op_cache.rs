// Copyright (c) 2026 Hocine Benkelaya - NeuroBrix / nbxtensor (Apache-2.0)

use crate::backends::{launch_prebound_cuda, launch_prebound_hip, launch_prebound_ze, LaunchDims};
use crate::metal_native::dispatch_metal_from_ptrs;
use crate::pool::{pool_release_aligned, pool_take_aligned};
use crate::tensor_base::{spawn_fast_tensor, NativeTensorBase};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PySequence, PyString, PyTuple};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

const INLINE_CAP: usize = 48;

pub const OP_SOFTMAX: u8 = 1;
pub const OP_CAT: u8 = 2;
pub const OP_MATMUL: u8 = 3;
pub const OP_SDPA: u8 = 4;
pub const OP_CONTIG_STRIDED: u8 = 5;
pub const OP_RMS_NORM: u8 = 6;

#[derive(Hash, Eq, PartialEq, Clone)]
pub struct OpKey {
    pub op_id: u8,
    pub dev_idx: i32,
    pub dt_id: i64,
    pub align_mask: u8,
    pub shape_extra: Vec<i64>,
}

#[inline]
fn compute_align_mask(ptrs: &[u64]) -> u8 {
    let mut mask = 0u8;
    for (k, &p) in ptrs.iter().enumerate().take(8) {
        if (p & 15) == 0 {
            mask |= 1u8 << k;
        }
    }
    mask
}

/// Bit k is set when the k-th pair (i, j), i < j in row-major order, of the input pointers is the same address: the pattern
/// of buffers the inputs share (matmul(a, a), sdpa(q, k, k)). A plan is keyed on it, so a call on shared buffers and one on
/// distinct buffers each bind their own inputs. The Python recorder (`launcher._input_alias_mask`) computes the same value.
#[inline]
fn compute_alias_mask(ptrs: &[u64]) -> i64 {
    let mut mask = 0i64;
    let mut k = 0u32;
    for i in 0..ptrs.len() {
        for j in (i + 1)..ptrs.len() {
            if ptrs[i] == ptrs[j] {
                mask |= 1i64 << k;
            }
            k += 1;
        }
    }
    mask
}

/// The scratch slots of a plan: in range, non-empty, one per slot, never the output or an input slot.
fn validate_scratch(
    who: &str,
    scratch_slots: &[usize],
    scratch_bytes: &[u64],
    n_slots: usize,
    out_ptr_slot: usize,
    in_ptr_slots: &[usize],
) -> PyResult<()> {
    if scratch_slots.len() != scratch_bytes.len() {
        return Err(PyValueError::new_err(format!(
            "{who}: {} scratch slots but {} scratch sizes",
            scratch_slots.len(),
            scratch_bytes.len()
        )));
    }
    for (i, (&slot, &nbytes)) in scratch_slots.iter().zip(scratch_bytes.iter()).enumerate() {
        if slot >= n_slots
            || nbytes == 0
            || slot == out_ptr_slot
            || in_ptr_slots.contains(&slot)
            || scratch_slots[..i].contains(&slot)
        {
            return Err(PyValueError::new_err(format!(
                "{who}: scratch slot {slot} ({nbytes} bytes) is out of range, empty, repeated, or an input/output slot"
            )));
        }
    }
    Ok(())
}

pub struct CachedOpPlan {
    pub out_shape: Vec<i64>,
    pub out_strides: Vec<i64>,
    pub out_numel: i64,
    pub out_elem_size: i64,
    pub out_nbytes: i64,
    pub out_dtype: Py<PyAny>,
    pub dev_str: String,
    pub dev_idx: i32,
    pub backend: u8, // 0=CUDA, 1=HIP, 2=LevelZero, 3=Metal
    pub fn_handle: u64,
    pub gx: u32,
    pub gy: u32,
    pub gz: u32,
    pub bx: u32,
    pub by: u32,
    pub bz: u32,
    pub shared: u32,
    pub storage: Vec<u64>,
    pub tags: Vec<u8>,
    pub in_ptr_slots: Vec<usize>,
    pub out_ptr_slot: usize,
    pub pso_obj: Option<Py<PyAny>>,
    pub metal_scalars: Vec<u8>,
    /// Pointer slots whose buffer the recorded call allocated and freed inside itself (a kernel's scratch): each replay
    /// takes `scratch_bytes[i]` from the device pool for `scratch_slots[i]` and gives it back after the launch.
    pub scratch_slots: Vec<usize>,
    pub scratch_bytes: Vec<u64>,
}

static OP_CACHE: OnceLock<Mutex<HashMap<OpKey, Arc<CachedOpPlan>>>> = OnceLock::new();

fn get_op_cache() -> &'static Mutex<HashMap<OpKey, Arc<CachedOpPlan>>> {
    OP_CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

#[pyfunction]
pub fn clear_op_cache() {
    if let Some(m) = OP_CACHE.get() {
        m.lock().unwrap().clear();
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn register_op_plan(
    op_id: u8,
    dev_idx: i32,
    dt_id: i64,
    align_mask: u8,
    shape_extra: Vec<i64>,
    out_shape: Vec<i64>,
    out_strides: Vec<i64>,
    out_numel: i64,
    out_elem_size: i64,
    out_nbytes: i64,
    out_dtype: Py<PyAny>,
    dev_str: String,
    backend: u8,
    fn_handle: u64,
    gx: u32,
    gy: u32,
    gz: u32,
    bx: u32,
    by: u32,
    bz: u32,
    shared: u32,
    storage: Vec<u64>,
    tags: Vec<u8>,
    in_ptr_slots: Vec<usize>,
    out_ptr_slot: usize,
    scratch_slots: Vec<usize>,
    scratch_bytes: Vec<u64>,
) -> PyResult<()> {
    validate_scratch("register_op_plan", &scratch_slots, &scratch_bytes, storage.len(), out_ptr_slot, &in_ptr_slots)?;
    if backend > 2 {
        return Err(PyValueError::new_err(format!(
            "register_op_plan: invalid backend {backend} (expected 0..=2)"
        )));
    }
    if out_ptr_slot >= storage.len() {
        return Err(PyValueError::new_err(format!(
            "register_op_plan: out_ptr_slot {out_ptr_slot} out of range for storage len {}",
            storage.len()
        )));
    }
    for &slot in &in_ptr_slots {
        if slot >= storage.len() {
            return Err(PyValueError::new_err(format!(
                "register_op_plan: in_ptr_slot {slot} out of range for storage len {}",
                storage.len()
            )));
        }
    }
    let key = OpKey {
        op_id,
        dev_idx,
        dt_id,
        align_mask,
        shape_extra,
    };
    let plan = CachedOpPlan {
        out_shape,
        out_strides,
        out_numel,
        out_elem_size,
        out_nbytes,
        out_dtype,
        dev_str,
        dev_idx,
        backend,
        fn_handle,
        gx,
        gy,
        gz,
        bx,
        by,
        bz,
        shared,
        storage,
        tags,
        in_ptr_slots,
        out_ptr_slot,
        pso_obj: None,
        metal_scalars: Vec::new(),
        scratch_slots,
        scratch_bytes,
    };
    get_op_cache().lock().unwrap().insert(key, Arc::new(plan));
    Ok(())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn register_metal_op_plan(
    op_id: u8,
    dev_idx: i32,
    dt_id: i64,
    align_mask: u8,
    shape_extra: Vec<i64>,
    out_shape: Vec<i64>,
    out_strides: Vec<i64>,
    out_numel: i64,
    out_elem_size: i64,
    out_nbytes: i64,
    out_dtype: Py<PyAny>,
    dev_str: String,
    pso_obj: Py<PyAny>,
    pso_ptr: u64,
    gx: u32,
    gy: u32,
    gz: u32,
    bx: u32,
    by: u32,
    bz: u32,
    shared: u32,
    pointers: Vec<u64>,
    scalars: Vec<u8>,
    in_ptr_slots: Vec<usize>,
    out_ptr_slot: usize,
    scratch_slots: Vec<usize>,
    scratch_bytes: Vec<u64>,
) -> PyResult<()> {
    validate_scratch("register_metal_op_plan", &scratch_slots, &scratch_bytes, pointers.len(), out_ptr_slot, &in_ptr_slots)?;
    if out_ptr_slot >= pointers.len() {
        return Err(PyValueError::new_err(format!(
            "register_metal_op_plan: out_ptr_slot {out_ptr_slot} out of range for pointers len {}",
            pointers.len()
        )));
    }
    for &slot in &in_ptr_slots {
        if slot >= pointers.len() {
            return Err(PyValueError::new_err(format!(
                "register_metal_op_plan: in_ptr_slot {slot} out of range for pointers len {}",
                pointers.len()
            )));
        }
    }
    let key = OpKey {
        op_id,
        dev_idx,
        dt_id,
        align_mask,
        shape_extra,
    };
    let plan = CachedOpPlan {
        out_shape,
        out_strides,
        out_numel,
        out_elem_size,
        out_nbytes,
        out_dtype,
        dev_str,
        dev_idx,
        backend: 3,
        fn_handle: pso_ptr,
        gx,
        gy,
        gz,
        bx,
        by,
        bz,
        shared,
        storage: pointers,
        tags: Vec::new(),
        in_ptr_slots,
        out_ptr_slot,
        pso_obj: Some(pso_obj),
        metal_scalars: scalars,
        scratch_slots,
        scratch_bytes,
    };
    get_op_cache().lock().unwrap().insert(key, Arc::new(plan));
    Ok(())
}

#[inline]
fn bind_storage_slice(plan: &CachedOpPlan, in_ptrs: &[u64], out_ptr: u64, buf: &mut [u64]) {
    buf.copy_from_slice(&plan.storage);
    for (k, &slot) in plan.in_ptr_slots.iter().enumerate() {
        if k < in_ptrs.len() {
            buf[slot] = in_ptrs[k];
        }
    }
    buf[plan.out_ptr_slot] = out_ptr;
}

#[inline]
fn execute_prebound(
    py: Python<'_>,
    tensor_cls: &Bound<'_, PyAny>,
    plan: &CachedOpPlan,
    in_ptrs: &[u64],
    stream: u64,
    gen: u64,
) -> PyResult<Option<Py<PyAny>>> {
    let Some((pool, out_ptr, want)) = pool_take_aligned(plan.dev_idx, plan.out_nbytes as u64) else {
        return Ok(None);
    };
    let n = plan.storage.len();
    let mut inline_storage = [0u64; INLINE_CAP];
    let mut heap_storage: Vec<u64> = Vec::new();
    let local_storage: &mut [u64] = if n <= INLINE_CAP {
        bind_storage_slice(plan, in_ptrs, out_ptr, &mut inline_storage[..n]);
        &mut inline_storage[..n]
    } else {
        heap_storage.resize(n, 0);
        bind_storage_slice(plan, in_ptrs, out_ptr, &mut heap_storage);
        &mut heap_storage
    };
    // The kernel's scratch: taken from the same device pool as the output, bound to its slots, given back after the launch
    // (what the recorded call did with the tensors it freed on return). Refused as a whole when the pool cannot give one.
    let mut scratch: Vec<(u64, u64)> = Vec::with_capacity(plan.scratch_slots.len());
    for (&slot, &nbytes) in plan.scratch_slots.iter().zip(plan.scratch_bytes.iter()) {
        match pool_take_aligned(plan.dev_idx, nbytes) {
            Some((_, ptr, want)) => {
                local_storage[slot] = ptr;
                scratch.push((ptr, want));
            }
            None => {
                for &(p, w) in &scratch {
                    pool_release_aligned(&pool, p, w);
                }
                pool_release_aligned(&pool, out_ptr, want);
                return Ok(None);
            }
        }
    }
    let dims = LaunchDims {
        gx: plan.gx,
        gy: plan.gy,
        gz: plan.gz,
        bx: plan.bx,
        by: plan.by,
        bz: plan.bz,
        shared: plan.shared,
    };

    let res = match plan.backend {
        0 => launch_prebound_cuda(plan.fn_handle, dims, stream, local_storage),
        1 => launch_prebound_hip(plan.fn_handle, dims, stream, local_storage),
        2 => launch_prebound_ze(stream, plan.fn_handle, dims, local_storage, &plan.tags),
        3 => dispatch_metal_from_ptrs(
            stream,
            plan.fn_handle,
            plan.shared as u64,
            local_storage,
            if plan.metal_scalars.is_empty() {
                None
            } else {
                Some(&plan.metal_scalars)
            },
            plan.gx as u64,
            plan.gy as u64,
            plan.gz as u64,
            plan.bx as u64,
            plan.by as u64,
            plan.bz as u64,
        )
        .map_err(PyRuntimeError::new_err),
        other => Err(PyValueError::new_err(format!("unsupported backend {other}"))),
    };
    for &(p, w) in &scratch {
        pool_release_aligned(&pool, p, w);
    }
    if let Err(e) = res {
        pool_release_aligned(&pool, out_ptr, want);
        return Err(e);
    }

    let shape = PyTuple::new(py, &plan.out_shape)?.unbind();
    let strides = PyTuple::new(py, &plan.out_strides)?.unbind();
    let dev_str = PyString::new(py, &plan.dev_str).unbind();
    let out_obj = spawn_fast_tensor(
        py,
        tensor_cls,
        out_ptr,
        Some((pool, want)),
        shape,
        strides,
        plan.out_dtype.clone_ref(py),
        dev_str,
        plan.dev_idx,
        gen,
        plan.out_numel,
        plan.out_elem_size,
        plan.out_nbytes,
    )?;
    Ok(Some(out_obj))
}

#[pyfunction]
pub fn op_softmax_fast(
    py: Python<'_>,
    tensor_cls: &Bound<'_, PyAny>,
    x: &Bound<'_, NativeTensorBase>,
    dim: i64,
    stream: u64,
    gen: u64,
) -> PyResult<Option<Py<PyAny>>> {
    let xb = x.borrow();
    if !xb._contig || xb._data_ptr == 0 {
        return Ok(None);
    }
    let dt_id = xb._dtype.bind(py).extract::<i64>().unwrap_or(-1);
    let dev_idx = xb._device_idx;
    let in_ptr = xb.effective_data_ptr();
    let shape_b = xb._shape.bind(py);
    let ndim = shape_b.len();
    let norm_dim = if dim < 0 { dim + ndim as i64 } else { dim };
    let mut shape_extra = Vec::with_capacity(ndim + 1);
    for i in 0..ndim {
        shape_extra.push(shape_b.get_item(i)?.extract::<i64>()?);
    }
    shape_extra.push(norm_dim);
    drop(xb);

    let key = OpKey {
        op_id: OP_SOFTMAX,
        dev_idx,
        dt_id,
        align_mask: compute_align_mask(&[in_ptr]),
        shape_extra,
    };
    let plan_opt = get_op_cache().lock().unwrap().get(&key).cloned();
    let Some(plan) = plan_opt else {
        return Ok(None);
    };
    execute_prebound(py, tensor_cls, &plan, &[in_ptr], stream, gen)
}

/// The cached plan of a 2-D matmul. `store_half` is the output store width its caller passed (`contract_half`): it is part
/// of the key, so a half-store plan and a conservative-store plan of the same operands are two plans, never one for the other.
/// Every extent of both operands is in the key too: a plan reads `b` by the extents it was recorded at.
#[pyfunction]
pub fn op_matmul_fast(
    py: Python<'_>,
    tensor_cls: &Bound<'_, PyAny>,
    a: &Bound<'_, NativeTensorBase>,
    b: &Bound<'_, NativeTensorBase>,
    store_half: bool,
    stream: u64,
    gen: u64,
) -> PyResult<Option<Py<PyAny>>> {
    let ab = a.borrow();
    let bb = b.borrow();
    if !ab._contig || ab._data_ptr == 0 || bb._data_ptr == 0 || ab._device_idx != bb._device_idx {
        return Ok(None);
    }
    let a_shape_b = ab._shape.bind(py);
    let b_shape_b = bb._shape.bind(py);
    let b_strides_b = bb._strides.bind(py);
    if a_shape_b.len() != 2 || b_shape_b.len() != 2 {
        return Ok(None);
    }
    let dt_a = ab._dtype.bind(py).extract::<i64>().unwrap_or(-1);
    let dt_b = bb._dtype.bind(py).extract::<i64>().unwrap_or(-1);
    let dev_idx = ab._device_idx;
    let a_ptr = ab.effective_data_ptr();
    let b_ptr = bb.effective_data_ptr();
    let m = a_shape_b.get_item(0)?.extract::<i64>()?;
    let k = a_shape_b.get_item(1)?.extract::<i64>()?;
    let b_rows = b_shape_b.get_item(0)?.extract::<i64>()?;
    let n = b_shape_b.get_item(1)?.extract::<i64>()?;
    let sb0 = b_strides_b.get_item(0)?.extract::<i64>()?;
    let sb1 = b_strides_b.get_item(1)?.extract::<i64>()?;
    drop(ab);
    drop(bb);

    let key = OpKey {
        op_id: OP_MATMUL,
        dev_idx,
        dt_id: (dt_a << 8) | (dt_b & 0xff),
        align_mask: compute_align_mask(&[a_ptr, b_ptr]),
        shape_extra: vec![m, k, b_rows, n, sb0, sb1, store_half as i64, compute_alias_mask(&[a_ptr, b_ptr])],
    };
    let plan_opt = get_op_cache().lock().unwrap().get(&key).cloned();
    let Some(plan) = plan_opt else {
        return Ok(None);
    };
    execute_prebound(py, tensor_cls, &plan, &[a_ptr, b_ptr], stream, gen)
}

#[pyfunction]
pub fn op_cat_fast(
    py: Python<'_>,
    tensor_cls: &Bound<'_, PyAny>,
    tensors: &Bound<'_, PySequence>,
    dim: i64,
    stream: u64,
    gen: u64,
) -> PyResult<Option<Py<PyAny>>> {
    let count = tensors.len()?;
    if !(2..=4).contains(&count) {
        return Ok(None);
    }
    let mut in_ptrs = Vec::with_capacity(count);
    let mut shape_extra = Vec::with_capacity(count * 4 + 2);
    let mut dev_idx = -1i32;
    let mut dt_id = -1i64;
    shape_extra.push(dim);
    shape_extra.push(count as i64);
    for i in 0..count {
        let item = tensors.get_item(i)?;
        let Ok(tb) = item.downcast::<NativeTensorBase>() else {
            return Ok(None);
        };
        let t = tb.borrow();
        if !t._contig || t._data_ptr == 0 || t._numel == 0 {
            return Ok(None);
        }
        let cur_dt = t._dtype.bind(py).extract::<i64>().unwrap_or(-1);
        if i == 0 {
            dev_idx = t._device_idx;
            dt_id = cur_dt;
        } else if t._device_idx != dev_idx || cur_dt != dt_id {
            return Ok(None);
        }
        in_ptrs.push(t.effective_data_ptr());
        let sb = t._shape.bind(py);
        shape_extra.push(sb.len() as i64);
        for d in 0..sb.len() {
            shape_extra.push(sb.get_item(d)?.extract::<i64>()?);
        }
    }

    shape_extra.push(compute_alias_mask(&in_ptrs));
    let key = OpKey {
        op_id: OP_CAT,
        dev_idx,
        dt_id,
        align_mask: compute_align_mask(&in_ptrs),
        shape_extra,
    };
    let plan_opt = get_op_cache().lock().unwrap().get(&key).cloned();
    let Some(plan) = plan_opt else {
        return Ok(None);
    };
    execute_prebound(py, tensor_cls, &plan, &in_ptrs, stream, gen)
}

/// The cached plan of an attention call. `store_half` is the output product's store width its caller passed
/// (`contract_half`), part of the key like in `op_matmul_fast`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn op_sdpa_fast(
    py: Python<'_>,
    tensor_cls: &Bound<'_, PyAny>,
    q: &Bound<'_, NativeTensorBase>,
    k: &Bound<'_, NativeTensorBase>,
    v: &Bound<'_, NativeTensorBase>,
    is_causal: i64,
    scale_bits: i64,
    store_half: bool,
    stream: u64,
    gen: u64,
) -> PyResult<Option<Py<PyAny>>> {
    let qb = q.borrow();
    let kb = k.borrow();
    let vb = v.borrow();
    if !qb._contig
        || !kb._contig
        || !vb._contig
        || qb._data_ptr == 0
        || kb._data_ptr == 0
        || vb._data_ptr == 0
        || qb._numel <= 0
        || kb._numel <= 0
        || vb._numel <= 0
        || qb._device_idx != kb._device_idx
        || qb._device_idx != vb._device_idx
    {
        return Ok(None);
    }
    let dt_q = qb._dtype.bind(py).extract::<i64>().unwrap_or(-1);
    let dt_k = kb._dtype.bind(py).extract::<i64>().unwrap_or(-1);
    let dt_v = vb._dtype.bind(py).extract::<i64>().unwrap_or(-1);
    if dt_q != dt_k || dt_q != dt_v {
        return Ok(None);
    }
    let dev_idx = qb._device_idx;
    let q_ptr = qb.effective_data_ptr();
    let k_ptr = kb.effective_data_ptr();
    let v_ptr = vb.effective_data_ptr();
    let qs = qb._shape.bind(py);
    let ks = kb._shape.bind(py);
    let vs = vb._shape.bind(py);
    let mut shape_extra = Vec::with_capacity(6 + qs.len() + ks.len() + vs.len());
    shape_extra.push(is_causal);
    shape_extra.push(scale_bits);
    shape_extra.push(qs.len() as i64);
    for i in 0..qs.len() {
        shape_extra.push(qs.get_item(i)?.extract::<i64>()?);
    }
    shape_extra.push(ks.len() as i64);
    for i in 0..ks.len() {
        shape_extra.push(ks.get_item(i)?.extract::<i64>()?);
    }
    shape_extra.push(vs.len() as i64);
    for i in 0..vs.len() {
        shape_extra.push(vs.get_item(i)?.extract::<i64>()?);
    }
    drop(qb);
    drop(kb);
    drop(vb);
    shape_extra.push(store_half as i64);
    shape_extra.push(compute_alias_mask(&[q_ptr, k_ptr, v_ptr]));

    let key = OpKey {
        op_id: OP_SDPA,
        dev_idx,
        dt_id: dt_q,
        align_mask: compute_align_mask(&[q_ptr, k_ptr, v_ptr]),
        shape_extra,
    };
    let plan_opt = get_op_cache().lock().unwrap().get(&key).cloned();
    let Some(plan) = plan_opt else {
        return Ok(None);
    };
    execute_prebound(py, tensor_cls, &plan, &[q_ptr, k_ptr, v_ptr], stream, gen)
}

#[pyfunction]
pub fn op_contig_strided_fast(
    py: Python<'_>,
    tensor_cls: &Bound<'_, PyAny>,
    x: &Bound<'_, NativeTensorBase>,
    stream: u64,
    gen: u64,
) -> PyResult<Option<Py<PyAny>>> {
    let xb = x.borrow();
    if xb._contig || xb._data_ptr == 0 || xb._numel <= 0 {
        return Ok(None);
    }
    let dt_id = xb._dtype.bind(py).extract::<i64>().unwrap_or(-1);
    let dev_idx = xb._device_idx;
    let in_ptr = xb.effective_data_ptr();
    let sb = xb._shape.bind(py);
    let stb = xb._strides.bind(py);
    let ndim = sb.len();
    let mut shape_extra = Vec::with_capacity(1 + ndim * 2);
    shape_extra.push(ndim as i64);
    for i in 0..ndim {
        shape_extra.push(sb.get_item(i)?.extract::<i64>()?);
    }
    for i in 0..ndim {
        shape_extra.push(stb.get_item(i)?.extract::<i64>()?);
    }
    drop(xb);

    let key = OpKey {
        op_id: OP_CONTIG_STRIDED,
        dev_idx,
        dt_id,
        align_mask: compute_align_mask(&[in_ptr]),
        shape_extra,
    };
    let plan_opt = get_op_cache().lock().unwrap().get(&key).cloned();
    let Some(plan) = plan_opt else {
        return Ok(None);
    };
    execute_prebound(py, tensor_cls, &plan, &[in_ptr], stream, gen)
}

#[pyfunction]
pub fn op_rms_norm_fast(
    py: Python<'_>,
    tensor_cls: &Bound<'_, PyAny>,
    x: &Bound<'_, NativeTensorBase>,
    w: &Bound<'_, NativeTensorBase>,
    eps_bits: i64,
    stream: u64,
    gen: u64,
) -> PyResult<Option<Py<PyAny>>> {
    let xb = x.borrow();
    let wb = w.borrow();
    if !xb._contig
        || !wb._contig
        || xb._data_ptr == 0
        || wb._data_ptr == 0
        || xb._numel <= 0
        || wb._numel <= 0
        || xb._device_idx != wb._device_idx
    {
        return Ok(None);
    }
    let dt_x = xb._dtype.bind(py).extract::<i64>().unwrap_or(-1);
    let dt_w = wb._dtype.bind(py).extract::<i64>().unwrap_or(-1);
    let dev_idx = xb._device_idx;
    let x_ptr = xb.effective_data_ptr();
    let w_ptr = wb.effective_data_ptr();
    let xs = xb._shape.bind(py);
    let ws = wb._shape.bind(py);
    let mut shape_extra = Vec::with_capacity(3 + xs.len() + ws.len());
    shape_extra.push(eps_bits);
    shape_extra.push(xs.len() as i64);
    for i in 0..xs.len() {
        shape_extra.push(xs.get_item(i)?.extract::<i64>()?);
    }
    shape_extra.push(ws.len() as i64);
    for i in 0..ws.len() {
        shape_extra.push(ws.get_item(i)?.extract::<i64>()?);
    }
    drop(xb);
    drop(wb);

    shape_extra.push(compute_alias_mask(&[x_ptr, w_ptr]));
    let key = OpKey {
        op_id: OP_RMS_NORM,
        dev_idx,
        dt_id: (dt_x << 8) | (dt_w & 0xff),
        align_mask: compute_align_mask(&[x_ptr, w_ptr]),
        shape_extra,
    };
    let plan_opt = get_op_cache().lock().unwrap().get(&key).cloned();
    let Some(plan) = plan_opt else {
        return Ok(None);
    };
    execute_prebound(py, tensor_cls, &plan, &[x_ptr, w_ptr], stream, gen)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alias_mask_follows_the_pair_order_the_recorder_uses() {
        assert_eq!(compute_alias_mask(&[5]), 0);
        assert_eq!(compute_alias_mask(&[5, 6]), 0);
        assert_eq!(compute_alias_mask(&[5, 5]), 1);
        assert_eq!(compute_alias_mask(&[1, 2, 2]), 4);
        assert_eq!(compute_alias_mask(&[1, 1, 1]), 7);
        assert_eq!(compute_alias_mask(&[1, 2, 1]), 2);
    }

    #[test]
    fn op_key_lookup_and_clear() {
        clear_op_cache();
        let key = OpKey {
            op_id: OP_SOFTMAX,
            dev_idx: 99,
            dt_id: 0,
            align_mask: 1,
            shape_extra: vec![1024, 64, 1],
        };
        assert!(!get_op_cache().lock().unwrap().contains_key(&key));
        clear_op_cache();
    }
}
