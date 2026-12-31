// Copyright (c) 2026 Hocine Benkelaya - NeuroBrix / nbxtensor (Apache-2.0)
//! Host conversions between storage formats that Python hands over whole: one call, the interpreter's lock released
//! once around the whole loop, nothing allocated per call.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::OnceLock;

const PATTERNS: usize = 1 << 16;
type Table = [u16; PATTERNS];

/// The two bfloat16 -> float16 tables (128 KiB each), made at their first use and kept: `[as cast, saturated]`.
static BF16_TO_F16: [OnceLock<Box<Table>>; 2] = [OnceLock::new(), OnceLock::new()];

/// One bfloat16 pattern as float16, the IEEE 754 conversion (nearest, ties to even): past the range an infinity, or
/// +-65504 when `saturate` (an infinity included); a NaN stays a NaN, its sign and its payload's bits kept in place.
fn bf16_to_f16(bits: u16, saturate: bool) -> u16 {
    let sign = bits & 0x8000;
    let exponent = (bits >> 7) & 0xff; // biased by 127
    let fraction = bits & 0x7f;
    let magnitude = match exponent {
        0xff if fraction != 0 => 0x7c00 | (fraction << 3),
        // a normal half (biased by 15): seven fraction bits always fit its ten, so nothing is rounded
        113..=142 => ((exponent - 112) << 10) | (fraction << 3),
        143.. => 0x7bff + u16::from(!saturate),
        // a subnormal half counts in units of 2^-24, and the value is `significand * 2^(exponent - 110)` of them
        110..=112 => (0x80 | fraction) << (exponent - 110),
        // under 2^-25 (half the smallest subnormal) everything is a zero, bfloat16's own subnormals among it
        0..=101 => 0,
        _ => {
            let shift = 110 - exponent; // 1..=8
            let significand = 0x80 | fraction;
            let kept = significand >> shift;
            let rest = significand & ((1 << shift) - 1);
            let half = 1 << (shift - 1);
            kept + u16::from(rest > half || (rest == half && kept & 1 == 1))
        }
    };
    sign | magnitude
}

fn table(saturate: bool) -> &'static Table {
    BF16_TO_F16[usize::from(saturate)].get_or_init(|| {
        // filled on the heap: a thread's stack may hold no more than 512 KiB
        let filled: Vec<u16> = (0..=u16::MAX).map(|bits| bf16_to_f16(bits, saturate)).collect();
        filled.into_boxed_slice().try_into().expect("one entry per 16-bit pattern")
    })
}

/// `dst[i] = table[src[i]]` over `count` elements at any alignment. The two ranges may overlap: the walk goes away from
/// the bytes not read yet, as `memmove` does.
///
/// # Safety
/// `src` is readable and `dst` writable over `count` 2-byte elements, and no other thread writes them meanwhile.
unsafe fn narrow(src: *const u16, dst: *mut u16, count: usize, table: &Table) {
    let one = |i: usize| {
        let bits = src.add(i).read_unaligned();
        dst.add(i).write_unaligned(table[usize::from(bits)]);
    };
    if (dst as usize) <= (src as usize) {
        (0..count).for_each(one);
    } else {
        (0..count).rev().for_each(one);
    }
}

/// `count` bfloat16 patterns at `src_ptr` written as float16 at `dst_ptr`, the interpreter's lock released once for the
/// whole of it. The caller (`nbxtensor.dtype.convert`) holds both buffers and has checked their sizes.
#[pyfunction]
pub fn bf16_to_f16_host_fast(
    py: Python<'_>,
    src_ptr: usize,
    dst_ptr: usize,
    count: usize,
    saturate: bool,
) -> PyResult<()> {
    if count == 0 {
        return Ok(());
    }
    if src_ptr == 0 || dst_ptr == 0 {
        return Err(PyValueError::new_err(format!(
            "bf16_to_f16_host_fast: a null address for {count} elements (source {src_ptr:#x}, destination {dst_ptr:#x})"
        )));
    }
    py.allow_threads(|| unsafe { narrow(src_ptr as *const u16, dst_ptr as *mut u16, count, table(saturate)) });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The exact value of a finite half's magnitude (0x7c00 reads as 65536, the bound the rounding to infinity uses).
    fn half_value(magnitude: u16) -> f64 {
        let (e, f) = (i32::from(magnitude >> 10), f64::from(magnitude & 0x3ff));
        if e == 0 { f * 2f64.powi(-24) } else { (1024.0 + f) * 2f64.powi(e - 25) }
    }

    #[test]
    fn every_pattern_is_the_nearest_half_ties_to_even() {
        for bits in 0..=u16::MAX {
            let value = f32::from_bits(u32::from(bits) << 16);
            let (cast, held) = (bf16_to_f16(bits, false), bf16_to_f16(bits, true));
            assert_eq!((cast ^ bits) & 0x8000, 0, "{bits:#06x}: the sign");
            assert_eq!((held ^ bits) & 0x8000, 0, "{bits:#06x}: the sign, saturated");
            let (cast, held) = (cast & 0x7fff, held & 0x7fff);
            if value.is_nan() {
                assert_eq!(cast, 0x7c00 | ((bits & 0x7f) << 3), "{bits:#06x}");
                assert_eq!(held, cast, "{bits:#06x}: a NaN is not saturated");
                continue;
            }
            assert_eq!(held, cast.min(0x7bff), "{bits:#06x}");
            // the nearest of 0..=0x7c00 by exact distance, the even one of two at the same distance
            let v = f64::from(value).abs().min(65536.0);
            let (mut low, mut high) = (0u16, 0x7c00u16);
            while high - low > 1 {
                let middle = (low + high) / 2;
                if half_value(middle) <= v { low = middle } else { high = middle }
            }
            let (under, over) = (v - half_value(low), half_value(high) - v);
            let want = if under < over || (under == over && low & 1 == 0) { low } else { high };
            assert_eq!(cast, want, "{bits:#06x} = {value}");
        }
    }

    #[test]
    fn overlapping_and_odd_addresses_read_each_pattern_before_it_is_overwritten() {
        let n = 5000usize;
        let patterns: Vec<u8> = (0..2 * n).map(|i| (i * 131 % 251) as u8).collect();
        let want: Vec<u8> = patterns
            .chunks_exact(2)
            .flat_map(|b| bf16_to_f16(u16::from_ne_bytes([b[0], b[1]]), true).to_ne_bytes())
            .collect();
        for shift in -9isize..=9 {
            let mut memory = vec![0u8; 2 * n + 32];
            memory[16..16 + 2 * n].copy_from_slice(&patterns);
            let to = (16 + shift) as usize;
            unsafe {
                let base = memory.as_mut_ptr();
                narrow(base.add(16) as *const u16, base.add(to) as *mut u16, n, table(true));
            }
            assert_eq!(&memory[to..to + 2 * n], &want[..], "shift {shift}");
        }
    }
}
