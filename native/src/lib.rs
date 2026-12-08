// Copyright (c) 2026 Hocine Benkelaya - NeuroBrix / nbxtensor (Apache-2.0)

pub mod backends;
pub mod pool;

use pyo3::prelude::*;

#[pymodule]
fn _nbxtensor_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<pool::NativeSegmentPool>()?;
    m.add_function(wrap_pyfunction!(backends::cuda_launch, m)?)?;
    m.add_function(wrap_pyfunction!(backends::hip_launch, m)?)?;
    m.add_function(wrap_pyfunction!(backends::ze_launch, m)?)?;
    m.add_function(wrap_pyfunction!(backends::cuda_available, m)?)?;
    m.add_function(wrap_pyfunction!(backends::hip_available, m)?)?;
    m.add_function(wrap_pyfunction!(backends::ze_available, m)?)?;
    m.add_function(wrap_pyfunction!(backends::metal_available, m)?)?;
    m.add_function(wrap_pyfunction!(backends::fast_arg_sig_u128, m)?)?;
    Ok(())
}
