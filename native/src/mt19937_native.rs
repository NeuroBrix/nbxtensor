// Copyright (c) 2026 Hocine Benkelaya - NeuroBrix / nbxtensor (Apache-2.0)
//! The seeded CPU draw of `nbxtensor.random.mt19937`: the generator's words and ATen's `NormalFill16<float>`, bit for
//! bit. One call per draw, the interpreter's lock released once around the whole of it, nothing allocated.
//!
//! ATen's AVX2 build contracts some products and sums of `avx_mathfun.h` into fused multiply-adds and leaves the others
//! as two roundings, so each fused one is written `F::fma` here and every other stays a plain `*`, `+` or `-`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

const N: usize = 624;
const M: usize = 397;
const LANES: usize = 8;
type Lanes = [f32; LANES];

/// The correctly rounded `a * b + c` of three float32 numbers.
trait Fma {
    fn fma(a: f32, b: f32, c: f32) -> f32;
}

/// The processor's own instruction. Only named where the instruction exists: elsewhere `mul_add` is a call to the C
/// library, whose result some hosts round twice.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
struct Hardware;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl Fma for Hardware {
    #[inline(always)]
    fn fma(a: f32, b: f32, c: f32) -> f32 {
        a.mul_add(b, c)
    }
}

/// Integer and float64 arithmetic alone, for a processor without the instruction.
#[cfg(any(test, not(target_arch = "aarch64")))]
struct Software;

#[cfg(any(test, not(target_arch = "aarch64")))]
impl Fma for Software {
    #[inline(always)]
    fn fma(a: f32, b: f32, c: f32) -> f32 {
        fma_f32_sw(a, b, c)
    }
}

/// `a * b + c` rounded once: the product is exact in float64, its sum with `c` is rounded to odd (TwoSum gives the
/// error), and a float64 rounded to odd narrows to float32 as the exact sum would. Never inlined: its branches, copied
/// at each of a block's fused operations, keep LLVM busy for more than ten minutes at `opt-level=3`.
#[cfg(any(test, not(target_arch = "aarch64")))]
#[inline(never)]
fn fma_f32_sw(a: f32, b: f32, c: f32) -> f32 {
    let (p, c) = (f64::from(a) * f64::from(b), f64::from(c));
    let s = p + c;
    let v = s - p;
    let error = (p - (s - v)) + (c - v);
    let bits = s.to_bits();
    if error == 0.0 || bits & 1 == 1 || s == 0.0 || !s.is_finite() {
        return s as f32;
    }
    f64::from_bits(if (error > 0.0) == (s > 0.0) { bits + 1 } else { bits - 1 }) as f32
}

/// `log256_ps` of one positive normal number. A radius' uniform is in `[2^-24, 1]`, so the branches the original has
/// for zero, a negative number and a subnormal have nothing to answer here.
#[inline(always)]
fn log_ps<F: Fma>(x: f32) -> f32 {
    let bits = x.to_bits();
    let x = f32::from_bits((bits & !0x7f80_0000) | 0x3f00_0000);
    let e = ((bits >> 23) as i32 - 0x7f) as f32 + 1.0;
    let low = x < 0.707_106_781_186_547_524_f64 as f32;
    let tmp = if low { x } else { 0.0 };
    let e = e - if low { 1.0 } else { 0.0 };
    let x = (x - 1.0) + tmp;
    let z = x * x;
    let mut y = 7.0376836292E-2_f64 as f32;
    y = F::fma(y, x, -1.1514610310E-1_f64 as f32);
    y = F::fma(y, x, 1.1676998740E-1_f64 as f32);
    y = F::fma(y, x, -1.2420140846E-1_f64 as f32);
    y = F::fma(y, x, 1.4249322787E-1_f64 as f32);
    y = F::fma(y, x, -1.6668057665E-1_f64 as f32);
    y = F::fma(y, x, 2.0000714765E-1_f64 as f32);
    y = F::fma(y, x, -2.4999993993E-1_f64 as f32);
    y = F::fma(y, x, 3.3333331174E-1_f64 as f32);
    y *= x;
    y = F::fma(y, z, e * (-2.12194440e-4_f64 as f32));
    y -= z * 0.5;
    F::fma(e, 0.693359375, x + y)
}

/// `sincos256_ps` of one number whose quadrant fits an i32 (an angle here is in `[0, 2 pi)`).
#[inline(always)]
fn sincos_ps<F: Fma>(x: f32) -> (f32, f32) {
    let bits = x.to_bits();
    let x = f32::from_bits(bits & 0x7fff_ffff);
    let y = x * (1.27323954473516_f64 as f32);
    // SAFETY: the quadrant is finite and fits an i32; the saturating `as` would only cost its range tests per lane
    let quadrant = (unsafe { y.to_int_unchecked::<i32>() } + 1) & !1;
    let y = quadrant as f32;
    let sign_sin = (bits & 0x8000_0000) ^ (((quadrant & 4) as u32) << 29);
    let sign_cos = ((!(quadrant - 2) & 4) as u32) << 29;

    let x = F::fma(y, -0.78515625, x);
    let x = F::fma(y, -2.4187564849853515625e-4_f64 as f32, x);
    let x = F::fma(y, -3.77489497744594108e-8_f64 as f32, x);
    let z = x * x;

    let mut yc = 2.443315711809948E-005_f64 as f32;
    yc = F::fma(yc, z, -1.388731625493765E-003_f64 as f32);
    yc = F::fma(yc, z, 4.166664568298827E-002_f64 as f32);
    yc *= z;
    yc = F::fma(yc, z, -(z * 0.5));
    yc += 1.0;

    let mut ys = -1.9515295891E-4_f64 as f32;
    ys = F::fma(ys, z, 8.3321608736E-3_f64 as f32);
    ys = F::fma(ys, z, -1.6666654611E-1_f64 as f32);
    ys *= z;
    ys = F::fma(ys, x, x);

    let (s, c) = if quadrant & 2 == 0 { (ys, yc) } else { (yc, ys) };
    (f32::from_bits(s.to_bits() ^ sign_sin), f32::from_bits(c.to_bits() ^ sign_cos))
}

/// One block of 16: the first eight uniforms are the radii, the last eight the angles; the cosines come first.
#[inline(always)]
fn box_muller<F: Fma>(radii: &Lanes, angles: &Lanes, cosines: &mut Lanes, sines: &mut Lanes) {
    const TWO_PI: f32 = (2.0 * std::f64::consts::PI) as f32;
    for i in 0..LANES {
        let radius = (-2.0 * log_ps::<F>(1.0 - radii[i])).sqrt();
        let (s, c) = sincos_ps::<F>(TWO_PI * angles[i]);
        cosines[i] = radius * c;
        sines[i] = radius * s;
    }
}

#[inline(always)]
fn fill_blocks<F: Fma>(stream: &mut Words<'_>, out: &mut [f32]) {
    for block in out.chunks_exact_mut(2 * LANES) {
        let (mut radii, mut angles) = ([0.0; LANES], [0.0; LANES]);
        stream.uniforms(&mut radii);
        stream.uniforms(&mut angles);
        let (mut cosines, mut sines) = ([0.0; LANES], [0.0; LANES]);
        box_muller::<F>(&radii, &angles, &mut cosines, &mut sines);
        block[..LANES].copy_from_slice(&cosines);
        block[LANES..].copy_from_slice(&sines);
    }
}

/// # Safety
/// The processor has AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fill_blocks_avx2(stream: &mut Words<'_>, out: &mut [f32]) {
    fill_blocks::<Hardware>(stream, out)
}

/// Fill `out`, whole blocks of 16, by the processor's fused multiply-add where it has one.
fn fill(stream: &mut Words<'_>, out: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    fill_blocks::<Hardware>(stream, out);
    #[cfg(not(target_arch = "aarch64"))]
    {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: both features were just found
            return unsafe { fill_blocks_avx2(stream, out) };
        }
        fill_blocks::<Software>(stream, out);
    }
}

/// The generator's state, and the next word to serve (`N`: the state is spent, the next word twists it).
struct Words<'a> {
    state: &'a mut [u32; N],
    next: usize,
}

impl Words<'_> {
    /// The reference twist, in place: entry `k` reads `k + 1` and `k + M` (mod `N`), the wrapped ones already rewritten.
    fn twist(&mut self) {
        let mt = &mut *self.state;
        let mix = |upper: u32, lower: u32| {
            let y = (upper & 0x8000_0000) | (lower & 0x7fff_ffff);
            (y >> 1) ^ ((y & 1).wrapping_neg() & 0x9908_b0df)
        };
        for k in 0..N - M {
            mt[k] = mt[k + M] ^ mix(mt[k], mt[k + 1]);
        }
        for k in N - M..N - 1 {
            mt[k] = mt[k + M - N] ^ mix(mt[k], mt[k + 1]);
        }
        mt[N - 1] = mt[M - 1] ^ mix(mt[N - 1], mt[0]);
        self.next = 0;
    }

    /// Walk `count` words in stream order, each tempered and handed to `take` with its rank.
    #[inline(always)]
    fn walk(&mut self, count: usize, mut take: impl FnMut(usize, u32)) {
        let mut done = 0;
        while done < count {
            if self.next >= N {
                self.twist();
            }
            let run = (count - done).min(N - self.next);
            for (i, &word) in self.state[self.next..self.next + run].iter().enumerate() {
                let mut y = word;
                y ^= y >> 11;
                y ^= (y << 7) & 0x9d2c_5680;
                y ^= (y << 15) & 0xefc6_0000;
                y ^= y >> 18;
                take(done + i, y);
            }
            self.next += run;
            done += run;
        }
    }

    /// ATen's `uniform_real_distribution<float>(0, 1)`: the 24 low bits of a word over 2^24, exact in float32.
    #[inline(always)]
    fn uniforms(&mut self, out: &mut [f32]) {
        self.walk(out.len(), |i, word| out[i] = (word & 0x00ff_ffff) as i32 as f32 * (1.0 / 16_777_216.0));
    }

    /// `out.len() >= 16` normals as ATen fills them: whole blocks of 16, then, for a length that is no multiple of 16,
    /// the last 16 values again from 16 fresh uniforms. `upfront` (float32): ATen drew one uniform per value before
    /// the first block, so those of the values past the last whole block are spent before the fresh ones.
    fn normals(&mut self, out: &mut [f32], upfront: bool) {
        let n = out.len();
        let rest = n % (2 * LANES);
        fill(self, &mut out[..n - rest]);
        if rest > 0 {
            if upfront {
                self.walk(rest, |_, _| ());
            }
            fill(self, &mut out[n - 2 * LANES..]);
        }
    }
}

/// Run `draw` over the generator at `state_ptr` (624 words, advanced in place) and the `count` elements at `out_ptr`
/// with the interpreter's lock released, and return the rank of the next word. The caller (`MT19937`) holds both buffers.
fn with_stream<T: Send>(
    py: Python<'_>,
    (state_ptr, next, out_ptr, count): (usize, usize, usize, usize),
    draw: impl FnOnce(&mut Words<'_>, &mut [T]) + Send,
) -> PyResult<usize> {
    if count == 0 {
        return Ok(next);
    }
    let misplaced = |ptr: usize, align: usize| ptr == 0 || ptr % align != 0;
    if misplaced(state_ptr, std::mem::align_of::<u32>()) || misplaced(out_ptr, std::mem::align_of::<T>()) || next > N {
        return Err(PyValueError::new_err(format!(
            "mt19937: {count} elements asked of the state at {state_ptr:#x}, word {next} of {N}, into {out_ptr:#x}: a \
             null or misaligned address, or a word past the state"
        )));
    }
    Ok(py.allow_threads(|| {
        // SAFETY: both addresses are aligned and not null, and the caller holds the buffers for the whole call
        let (state, out) = unsafe {
            (&mut *(state_ptr as *mut [u32; N]), std::slice::from_raw_parts_mut(out_ptr as *mut T, count))
        };
        let mut stream = Words { state, next };
        draw(&mut stream, out);
        stream.next
    }))
}

/// `count` tempered 32-bit words.
#[pyfunction]
pub fn mt19937_words(py: Python<'_>, state_ptr: usize, next: usize, out_ptr: usize, count: usize) -> PyResult<usize> {
    with_stream(py, (state_ptr, next, out_ptr, count), |stream, out: &mut [u32]| {
        stream.walk(count, |i, word| out[i] = word)
    })
}

/// `count` float32 uniforms of `[0, 1)`.
#[pyfunction]
pub fn mt19937_uniform_f32(
    py: Python<'_>,
    state_ptr: usize,
    next: usize,
    out_ptr: usize,
    count: usize,
) -> PyResult<usize> {
    with_stream(py, (state_ptr, next, out_ptr, count), |stream, out: &mut [f32]| stream.uniforms(out))
}

/// `count >= 16` float32 standard normals; `upfront` as `Words::normals` reads it.
#[pyfunction]
pub fn mt19937_normal_f32(
    py: Python<'_>,
    state_ptr: usize,
    next: usize,
    out_ptr: usize,
    count: usize,
    upfront: bool,
) -> PyResult<usize> {
    if count < 2 * LANES {
        return Err(PyValueError::new_err(format!("mt19937_normal_f32: {count} values, a block holds 16")));
    }
    with_stream(py, (state_ptr, next, out_ptr, count), |stream, out: &mut [f32]| stream.normals(out, upfront))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seeded(seed: u32) -> [u32; N] {
        let mut mt = [seed; N];
        for i in 1..N {
            mt[i] = 1_812_433_253u32.wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_add(i as u32);
        }
        mt
    }

    #[test]
    fn the_words_are_the_reference_generator_s() {
        // the 10 000th word of `std::mt19937` at its default seed, given by the C++ standard ([rand.predef])
        let mut state = seeded(5489);
        let mut last = 0;
        Words { state: &mut state, next: N }.walk(10_000, |_, word| last = word);
        assert_eq!(last, 4_123_659_995);
    }

    #[test]
    fn the_software_fma_rounds_once() {
        // (1 + 2^-12)^2 = 1 + 2^-11 + 2^-24: half a step past 1 + 2^-11, which the third operand tips either way
        let a = 1.0 + 2f32.powi(-12);
        let (low, high) = (1.0 + 2f32.powi(-11), 1.0 + 2f32.powi(-11) + 2f32.powi(-23));
        for (c, want) in [(0.0, low), (2f32.powi(-90), high), (-2f32.powi(-90), low)] {
            assert_eq!(fma_f32_sw(a, a, c).to_bits(), want.to_bits(), "c = {c:e}");
            assert_eq!(fma_f32_sw(-a, a, -c).to_bits(), (-want).to_bits(), "c = {c:e}, negated");
        }
        assert_eq!(fma_f32_sw(f32::MAX, 2.0, 0.0), f32::INFINITY);
        assert_eq!(fma_f32_sw(a, 0.0, 0.0).to_bits(), 0);
    }

    /// The draw by the processor's instruction, None on a processor without it.
    fn by_hardware(stream: &mut Words<'_>, out: &mut [f32]) -> Option<()> {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { fill_blocks_avx2(stream, out) };
            return Some(());
        }
        #[cfg(target_arch = "aarch64")]
        {
            fill_blocks::<Hardware>(stream, out);
            return Some(());
        }
        #[allow(unreachable_code)]
        {
            let _ = (stream, out);
            None
        }
    }

    #[test]
    fn hardware_and_software_give_the_same_bits() {
        for seed in [0, 7, u32::MAX] {
            let (mut a, mut b) = (vec![0f32; 640_000], vec![0f32; 640_000]);
            let (mut s, mut t) = (seeded(seed), seeded(seed));
            if by_hardware(&mut Words { state: &mut s, next: N }, &mut a).is_none() {
                return;
            }
            fill_blocks::<Software>(&mut Words { state: &mut t, next: N }, &mut b);
            assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "seed {seed}");
            assert!(a.iter().all(|x| x.is_finite()), "seed {seed}");
            assert_eq!(s, t, "seed {seed}: the state after the draw");
        }
    }
}
