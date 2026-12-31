// Copyright (c) 2026 Hocine Benkelaya - NeuroBrix / nbxtensor (Apache-2.0)

use crate::pool::{pool_release_aligned, pool_take_aligned, PoolState};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString, PyTuple};
use std::sync::{Arc, Mutex, OnceLock};

static FALLBACK_FREE_CB: OnceLock<Mutex<Option<Py<PyAny>>>> = OnceLock::new();
static DEAD_FREE_CB: OnceLock<Mutex<Option<Py<PyAny>>>> = OnceLock::new();
static TENSOR_NEW: OnceLock<(Py<PyAny>, Py<PyAny>)> = OnceLock::new();

fn get_tensor_new<'py>(py: Python<'py>, tensor_cls: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if let Some((cached_cls, cached_new)) = TENSOR_NEW.get() {
        if tensor_cls.is(cached_cls.bind(py)) {
            return Ok(cached_new.bind(py).clone());
        }
        return tensor_cls.getattr(intern!(py, "__new__"));
    }
    let new_fn = tensor_cls.getattr(intern!(py, "__new__"))?;
    let _ = TENSOR_NEW.set((tensor_cls.clone().unbind(), new_fn.clone().unbind()));
    Ok(new_fn)
}

/// The allocator's two answers to a dying owner, each called with (ptr, device index, generation, pinned): `free` for
/// a block no native pool issued, `dead_free` for one whose device context or runtime is gone.
#[pyfunction]
pub fn register_free_callbacks(free: Py<PyAny>, dead_free: Py<PyAny>) {
    for (slot, cb) in [(&FALLBACK_FREE_CB, free), (&DEAD_FREE_CB, dead_free)] {
        *slot.get_or_init(|| Mutex::new(None)).lock().unwrap() = Some(cb);
    }
}

#[pyclass(subclass)]
pub struct NativeTensorBase {
    #[pyo3(get, set)]
    pub _data_ptr: u64,
    #[pyo3(get, set)]
    pub _shape: Py<PyTuple>,
    #[pyo3(get, set)]
    pub _strides: Py<PyTuple>,
    #[pyo3(get, set)]
    pub _dtype: Py<PyAny>,
    #[pyo3(get, set)]
    pub _device: Py<PyString>,
    #[pyo3(get, set)]
    pub _offset: i64,
    #[pyo3(get, set)]
    pub _owns_data: bool,
    #[pyo3(get, set)]
    pub _device_idx: i32,
    #[pyo3(get, set)]
    pub _generation: u64,
    #[pyo3(get, set)]
    pub _base: Py<PyAny>,
    #[pyo3(get, set)]
    pub _pinned: bool,
    /// Whether this tensor is a view: a window a tensor operation opened on another tensor's storage. A tensor that
    /// was allocated, or that a loader laid over memory an arena or a file owns, is none, whatever its `_base` keeps
    /// alive.
    #[pyo3(get, set)]
    pub _is_view: bool,
    #[pyo3(get, set)]
    pub _numel: i64,
    #[pyo3(get, set)]
    pub _elem_size: i64,
    #[pyo3(get, set)]
    pub _nbytes: i64,
    #[pyo3(get, set)]
    pub _contig: bool,
    pub pool_owner: Option<(Arc<Mutex<PoolState>>, u64)>,
}

impl NativeTensorBase {
    #[inline]
    pub fn effective_data_ptr(&self) -> u64 {
        self._data_ptr
            .wrapping_add((self._offset as u64).wrapping_mul(self._elem_size as u64))
    }

    /// Hands this dying owner to the allocator. The slot's lock is let go before the call: what runs there may free
    /// another tensor, whose drop comes back here on the same thread.
    fn call_back(&self, slot: &OnceLock<Mutex<Option<Py<PyAny>>>>) {
        let Some(lock) = slot.get() else {
            return;
        };
        if unsafe { pyo3::ffi::Py_IsInitialized() == 0 } {
            return;
        }
        Python::with_gil(|py| {
            let Some(cb) = lock.lock().unwrap().as_ref().map(|cb| cb.clone_ref(py)) else {
                return;
            };
            let (ptr, dev_idx, pinned) = (self._data_ptr, self._device_idx, self._pinned);
            let dev_str = self._device.bind(py).to_str().unwrap_or("");
            if dev_str.is_empty() {
                eprintln!(
                    "[NBX-NATIVE-ERROR] NativeTensorBase::drop skipped owning tensor with empty _device (ptr={:#x}, dev_idx={}, pinned={})",
                    ptr, dev_idx, pinned
                );
                return;
            }
            if dev_str == "cpu" && !pinned {
                return;
            }
            let saved_err = PyErr::take(py);
            if let Err(e) = cb.call1(py, (ptr, dev_idx, self._generation, pinned)) {
                e.write_unraisable(py, None);
            }
            if let Some(err) = saved_err {
                err.restore(py);
            }
        });
    }
}

#[pymethods]
impl NativeTensorBase {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    pub fn py_new(
        py: Python<'_>,
        _args: &Bound<'_, PyTuple>,
        _kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Self {
        Self {
            _data_ptr: 0,
            _shape: PyTuple::empty(py).unbind(),
            _strides: PyTuple::empty(py).unbind(),
            _dtype: py.None(),
            _device: PyString::new(py, "").unbind(),
            _offset: 0,
            _owns_data: false,
            _device_idx: -1,
            _generation: 0,
            _base: py.None(),
            _pinned: false,
            _is_view: false,
            _numel: 0,
            _elem_size: 0,
            _nbytes: 0,
            _contig: true,
            pool_owner: None,
        }
    }
}

impl Drop for NativeTensorBase {
    fn drop(&mut self) {
        if !self._owns_data || self._data_ptr == 0 {
            return;
        }
        if let Some((pool, alloc_sz)) = self.pool_owner.take() {
            if !pool_release_aligned(&pool, self._data_ptr, alloc_sz) {
                // The address may be a live tensor's of the new generation: nothing is given back, and it is said
                // by the allocator's own rule for a dead generation.
                self.call_back(&DEAD_FREE_CB);
            }
            return;
        }
        self.call_back(&FALLBACK_FREE_CB);
    }
}

pub fn contiguous_strides_tuple(py: Python<'_>, shape: &Bound<'_, PyTuple>) -> PyResult<(Py<PyTuple>, i64)> {
    let n = shape.len();
    if n == 0 {
        return Ok((PyTuple::empty(py).unbind(), 1));
    }
    let mut dims = Vec::with_capacity(n);
    for i in 0..n {
        dims.push(shape.get_item(i)?.extract::<i64>()?);
    }
    let mut strides = vec![1i64; n];
    let mut acc = 1i64;
    for i in (0..n).rev() {
        strides[i] = acc;
        acc = acc.saturating_mul(dims[i]);
    }
    Ok((PyTuple::new(py, strides)?.unbind(), acc))
}

#[allow(clippy::too_many_arguments)]
pub fn spawn_fast_tensor<'py>(
    py: Python<'py>,
    tensor_cls: &Bound<'py, PyAny>,
    ptr: u64,
    pool_owner: Option<(Arc<Mutex<PoolState>>, u64)>,
    shape: Py<PyTuple>,
    strides: Py<PyTuple>,
    dtype: Py<PyAny>,
    device: Py<PyString>,
    dev_idx: i32,
    gen: u64,
    numel: i64,
    elem_size: i64,
    nbytes: i64,
) -> PyResult<Py<PyAny>> {
    let new_fn = match get_tensor_new(py, tensor_cls) {
        Ok(f) => f,
        Err(e) => {
            if let Some((pool, alloc_sz)) = pool_owner {
                pool_release_aligned(&pool, ptr, alloc_sz);
            }
            return Err(e);
        }
    };
    let obj = match new_fn.call1((tensor_cls,)) {
        Ok(o) => o,
        Err(e) => {
            if let Some((pool, alloc_sz)) = pool_owner {
                pool_release_aligned(&pool, ptr, alloc_sz);
            }
            return Err(e);
        }
    };
    let mut b = match obj.downcast::<NativeTensorBase>() {
        Ok(tb) => tb.borrow_mut(),
        Err(e) => {
            if let Some((pool, alloc_sz)) = pool_owner {
                pool_release_aligned(&pool, ptr, alloc_sz);
            }
            return Err(e.into());
        }
    };
    {
        b._data_ptr = ptr;
        b._shape = shape;
        b._strides = strides;
        b._dtype = dtype;
        b._device = device;
        b._offset = 0;
        b._owns_data = ptr != 0;
        b._device_idx = dev_idx;
        b._generation = gen;
        b._base = py.None();
        b._pinned = false;
        b._is_view = false;
        b._numel = numel;
        b._elem_size = elem_size;
        b._nbytes = nbytes;
        b._contig = true;
        b.pool_owner = pool_owner;
    }
    drop(b);
    Ok(obj.unbind())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn fast_empty(
    py: Python<'_>,
    tensor_cls: &Bound<'_, PyAny>,
    shape: &Bound<'_, PyTuple>,
    dtype: Py<PyAny>,
    dev_str: Py<PyString>,
    dev_idx: i32,
    elem_size: i64,
    gen: u64,
) -> PyResult<Option<Py<PyAny>>> {
    let (strides, numel) = contiguous_strides_tuple(py, shape)?;
    let nbytes = numel * elem_size;
    if nbytes == 0 {
        let obj = spawn_fast_tensor(
            py, tensor_cls, 0, None, shape.clone().unbind(), strides, dtype, dev_str, dev_idx, gen,
            numel, elem_size, 0,
        )?;
        return Ok(Some(obj));
    }
    let Some((pool, ptr, want)) = pool_take_aligned(dev_idx, nbytes as u64) else {
        return Ok(None);
    };
    let obj = spawn_fast_tensor(
        py, tensor_cls, ptr, Some((pool, want)), shape.clone().unbind(), strides, dtype, dev_str,
        dev_idx, gen, numel, elem_size, nbytes,
    )?;
    Ok(Some(obj))
}

#[pyfunction]
pub fn fast_empty_like(
    py: Python<'_>,
    tensor_cls: &Bound<'_, PyAny>,
    src: &Bound<'_, NativeTensorBase>,
    gen: u64,
) -> PyResult<Option<Py<PyAny>>> {
    let sb = src.borrow();
    let nbytes = sb._nbytes;
    let dev_idx = sb._device_idx;
    let elem_size = sb._elem_size;
    let numel = sb._numel;
    let shape = sb._shape.clone_ref(py);
    let dtype = sb._dtype.clone_ref(py);
    let dev_str = sb._device.clone_ref(py);
    let strides = if sb._contig {
        sb._strides.clone_ref(py)
    } else {
        contiguous_strides_tuple(py, shape.bind(py))?.0
    };
    drop(sb);

    if nbytes == 0 {
        let obj = spawn_fast_tensor(
            py, tensor_cls, 0, None, shape, strides, dtype, dev_str, dev_idx, gen, numel,
            elem_size, 0,
        )?;
        return Ok(Some(obj));
    }
    let Some((pool, ptr, want)) = pool_take_aligned(dev_idx, nbytes as u64) else {
        return Ok(None);
    };
    let obj = spawn_fast_tensor(
        py, tensor_cls, ptr, Some((pool, want)), shape, strides, dtype, dev_str, dev_idx, gen,
        numel, elem_size, nbytes,
    )?;
    Ok(Some(obj))
}
