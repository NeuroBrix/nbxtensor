// Copyright (c) 2026 Hocine Benkelaya - NeuroBrix / nbxtensor (Apache-2.0)

pub mod backends;
pub mod dtype_convert;
pub mod metal_native;
pub mod mt19937_native;
pub mod op_cache;
pub mod pool;
pub mod tensor_base;

use pyo3::prelude::*;

#[pymodule]
fn _nbxtensor_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("SOURCE_FINGERPRINT", env!("NBXTENSOR_NATIVE_SOURCE"))?; // build.rs; read by nbxtensor/_native_loader.py
    m.add("CRATE_VERSION", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<pool::NativeSegmentPool>()?;
    m.add_class::<tensor_base::NativeTensorBase>()?;
    m.add_function(wrap_pyfunction!(tensor_base::register_free_callbacks, m)?)?;
    m.add_function(wrap_pyfunction!(tensor_base::fast_empty, m)?)?;
    m.add_function(wrap_pyfunction!(tensor_base::fast_empty_like, m)?)?;
    m.add_function(wrap_pyfunction!(dtype_convert::bf16_to_f16_host_fast, m)?)?;
    m.add_function(wrap_pyfunction!(mt19937_native::mt19937_words, m)?)?;
    m.add_function(wrap_pyfunction!(mt19937_native::mt19937_uniform_f32, m)?)?;
    m.add_function(wrap_pyfunction!(mt19937_native::mt19937_normal_f32, m)?)?;
    m.add_function(wrap_pyfunction!(backends::cuda_launch, m)?)?;
    m.add_function(wrap_pyfunction!(backends::hip_launch, m)?)?;
    m.add_function(wrap_pyfunction!(backends::ze_launch, m)?)?;
    m.add_function(wrap_pyfunction!(backends::op_cat_dim0_memcpy_fast, m)?)?;
    m.add_function(wrap_pyfunction!(backends::cuda_available, m)?)?;
    m.add_function(wrap_pyfunction!(backends::hip_available, m)?)?;
    m.add_function(wrap_pyfunction!(backends::ze_available, m)?)?;
    m.add_function(wrap_pyfunction!(backends::metal_available, m)?)?;
    m.add_function(wrap_pyfunction!(backends::fast_arg_sig_u128, m)?)?;
    m.add_function(wrap_pyfunction!(metal_native::metal_dispatch_fast, m)?)?;
    m.add_function(wrap_pyfunction!(metal_native::metal_cat_blit_fast, m)?)?;
    m.add_function(wrap_pyfunction!(metal_native::metal_register_buffer, m)?)?;
    m.add_function(wrap_pyfunction!(metal_native::metal_unregister_buffer, m)?)?;
    m.add_function(wrap_pyfunction!(metal_native::metal_op_cat_dim0_fast, m)?)?;
    m.add_function(wrap_pyfunction!(op_cache::register_op_plan, m)?)?;
    m.add_function(wrap_pyfunction!(op_cache::register_metal_op_plan, m)?)?;
    m.add_function(wrap_pyfunction!(op_cache::clear_op_cache, m)?)?;
    m.add_function(wrap_pyfunction!(op_cache::op_softmax_fast, m)?)?;
    m.add_function(wrap_pyfunction!(op_cache::op_cat_fast, m)?)?;
    m.add_function(wrap_pyfunction!(op_cache::op_matmul_fast, m)?)?;
    m.add_function(wrap_pyfunction!(op_cache::op_sdpa_fast, m)?)?;
    m.add_function(wrap_pyfunction!(op_cache::op_contig_strided_fast, m)?)?;
    m.add_function(wrap_pyfunction!(op_cache::op_rms_norm_fast, m)?)?;
    Ok(())
}
