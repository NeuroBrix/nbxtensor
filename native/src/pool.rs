// Copyright (c) 2026 Hocine Benkelaya - NeuroBrix / nbxtensor (Apache-2.0)

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, OnceLock};

pub const POOL_ALIGN: u64 = 512;

/// O(log N) free-block pool with LIFO exact-size buckets and segment-safe
/// address-adjacent coalescing.
pub struct PoolState {
    by_size: BTreeMap<u64, Vec<u64>>,
    by_addr: BTreeMap<u64, u64>,
    segments: Vec<(u64, u64)>,
    pub free_bytes: u64,
    /// The most free bytes a block's return ever left here (a segment's first arrival is served from at once).
    peak_free: u64,
    /// The blocks in use, address to bytes, whichever path took them: the count the allocator's figures are read from.
    served: HashMap<u64, u64>,
    /// The blocks served since the pool began, whichever path took them: those of exactly the size asked for, and those
    /// split from a larger one.
    hits: (u64, u64),
    /// The device context or runtime that issued these addresses is gone: nothing is given back to this pool again.
    retired: bool,
}

impl Default for PoolState {
    fn default() -> Self {
        Self::new()
    }
}

impl PoolState {
    pub fn new() -> Self {
        Self {
            by_size: BTreeMap::new(),
            by_addr: BTreeMap::new(),
            segments: Vec::new(),
            free_bytes: 0,
            peak_free: 0,
            served: HashMap::new(),
            hits: (0, 0),
            retired: false,
        }
    }

    fn same_segment(&self, start: u64, end: u64) -> bool {
        self.segments.iter().any(|&(b, e)| start >= b && end <= e)
    }

    fn insert_block(&mut self, ptr: u64, size: u64) {
        self.by_addr.insert(ptr, size);
        self.by_size.entry(size).or_default().push(ptr);
    }

    fn remove_block(&mut self, ptr: u64, size: u64) {
        self.by_addr.remove(&ptr);
        if let Some(vec) = self.by_size.get_mut(&size) {
            if let Some(pos) = vec.iter().rposition(|&p| p == ptr) {
                vec.swap_remove(pos);
            }
            if vec.is_empty() {
                self.by_size.remove(&size);
            }
        }
    }

    pub fn register_segment(&mut self, base: u64, size: u64) {
        if size > 0 {
            self.segments.push((base, base + size));
        }
    }

    pub fn take_raw(&mut self, size: u64) -> Option<u64> {
        if size == 0 {
            return None;
        }
        let found_size = *self.by_size.range(size..).next()?.0;
        let vec = self.by_size.get_mut(&found_size)?;
        let ptr = vec.pop()?;
        if vec.is_empty() {
            self.by_size.remove(&found_size);
        }
        self.by_addr.remove(&ptr);

        let rem = found_size - size;
        if rem > 0 {
            self.insert_block(ptr + size, rem);
            self.hits.1 += 1;
        } else {
            self.hits.0 += 1;
        }
        self.free_bytes -= size;
        self.served.insert(ptr, size);
        Some(ptr)
    }

    pub fn release_raw(&mut self, mut ptr: u64, mut size: u64) -> Result<(), String> {
        if self.retired {
            return Err(format!(
                "release of a block at {ptr:#x} whose device context or runtime is gone"
            ));
        }
        if size == 0 {
            return Err("cannot release zero-sized block".to_string());
        }
        let end = ptr
            .checked_add(size)
            .ok_or_else(|| format!("release address overflow: {ptr:#x} + {size:#x}"))?;
        if !self.same_segment(ptr, end) {
            return Err(format!(
                "release of unknown or out-of-segment block [{ptr:#x}, {end:#x})"
            ));
        }
        if let Some((&prev_ptr, &prev_size)) = self.by_addr.range(..=ptr).next_back() {
            if prev_ptr + prev_size > ptr {
                return Err(format!(
                    "double-free or overlapping release [{ptr:#x}, {end:#x}) against free block [{prev_ptr:#x}, {:#x})",
                    prev_ptr + prev_size
                ));
            }
        }
        if let Some((&next_ptr, &next_size)) = self.by_addr.range(ptr..).next() {
            if end > next_ptr {
                return Err(format!(
                    "double-free or overlapping release [{ptr:#x}, {end:#x}) against free block [{next_ptr:#x}, {:#x})",
                    next_ptr + next_size
                ));
            }
        }
        let (orig_ptr, orig_size) = (ptr, size);

        if let Some((&prev_ptr, &prev_size)) = self.by_addr.range(..ptr).next_back() {
            if prev_ptr + prev_size == ptr && self.same_segment(prev_ptr, ptr + size) {
                self.remove_block(prev_ptr, prev_size);
                ptr = prev_ptr;
                size += prev_size;
            }
        }

        if let Some((&next_ptr, &next_size)) = self.by_addr.range(ptr..).next() {
            if ptr + size == next_ptr && self.same_segment(ptr, next_ptr + next_size) {
                self.remove_block(next_ptr, next_size);
                size += next_size;
            }
        }

        self.insert_block(ptr, size);
        self.free_bytes += orig_size;
        if self.served.remove(&orig_ptr).is_some() {
            self.peak_free = self.peak_free.max(self.free_bytes);
        }
        Ok(())
    }

    pub fn block_count(&self) -> usize {
        self.by_addr.len()
    }

    pub fn free_segments(&self) -> Vec<(u64, u64)> {
        let mut out: Vec<(u64, u64)> = self
            .segments
            .iter()
            .filter_map(|&(b, e)| {
                let sz = e - b;
                if self.by_addr.get(&b) == Some(&sz) {
                    Some((b, sz))
                } else {
                    None
                }
            })
            .collect();
        out.sort_by_key(|a| std::cmp::Reverse(a.1));
        out
    }

    pub fn drop_segment(&mut self, ptr: u64) -> u64 {
        let Some(&(b, e)) = self.segments.iter().find(|&&(b, _)| b == ptr) else {
            return 0;
        };
        let seg_sz = e - b;
        if self.by_addr.get(&ptr) != Some(&seg_sz) {
            return 0;
        }
        self.remove_block(ptr, seg_sz);
        self.segments.retain(|&(sb, se)| !(sb == ptr && se == e));
        self.free_bytes = self.free_bytes.saturating_sub(seg_sz);
        seg_sz
    }

    /// The generation that issued this pool's addresses is over: a new one may hand the same addresses out, so no block
    /// of this one is served, nor taken back, again.
    pub fn retire(&mut self) {
        *self = Self {
            retired: true,
            ..Self::new()
        };
    }
}

static DEVICE_POOLS: OnceLock<Mutex<HashMap<i32, Arc<Mutex<PoolState>>>>> = OnceLock::new();

pub fn get_device_pool(dev: i32) -> Arc<Mutex<PoolState>> {
    let map = DEVICE_POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap();
    guard
        .entry(dev)
        .or_insert_with(|| Arc::new(Mutex::new(PoolState::new())))
        .clone()
}

/// The device's pool is retired; its next user finds a new one, empty.
fn retire_device_pool(dev: i32) {
    let old = DEVICE_POOLS.get().and_then(|map| map.lock().unwrap().remove(&dev));
    if let Some(pool) = old {
        pool.lock().unwrap().retire();
    }
}

#[inline]
pub fn align_size(nbytes: u64) -> u64 {
    nbytes.div_ceil(POOL_ALIGN) * POOL_ALIGN
}

#[inline]
pub fn pool_take_aligned(dev: i32, nbytes: u64) -> Option<(Arc<Mutex<PoolState>>, u64, u64)> {
    let want = align_size(nbytes);
    let pool = get_device_pool(dev);
    let ptr = pool.lock().unwrap().take_raw(want)?;
    Some((pool, ptr, want))
}

/// Gives a block back to the pool it was taken from; false, and nothing done, when that pool is retired.
#[inline]
pub fn pool_release_aligned(pool: &Arc<Mutex<PoolState>>, ptr: u64, size: u64) -> bool {
    let mut state = pool.lock().unwrap();
    if state.retired {
        return false;
    }
    if let Err(msg) = state.release_raw(ptr, size) {
        eprintln!("nbxtensor_native: pool_release_aligned refused: {msg}");
    }
    true
}

/// The pool of a device, by its name: every handle of one device reaches the pool of its current generation, never one
/// retired since the handle was made. A pool of no device (`dev` -1) is the handle's own.
#[pyclass]
pub struct NativeSegmentPool {
    dev: i32,
    own: Arc<Mutex<PoolState>>,
}

impl NativeSegmentPool {
    pub fn new_empty() -> Self {
        Self {
            dev: -1,
            own: Arc::default(),
        }
    }

    fn state(&self) -> Arc<Mutex<PoolState>> {
        if self.dev >= 0 {
            get_device_pool(self.dev)
        } else {
            self.own.clone()
        }
    }

    pub fn take_raw(&mut self, size: u64) -> Option<u64> {
        self.state().lock().unwrap().take_raw(size)
    }

    pub fn release_raw(&mut self, ptr: u64, size: u64) -> Result<(), String> {
        self.state().lock().unwrap().release_raw(ptr, size)
    }

    pub fn block_count_raw(&self) -> usize {
        self.state().lock().unwrap().block_count()
    }

    pub fn free_bytes_raw(&self) -> u64 {
        self.state().lock().unwrap().free_bytes
    }
}

#[pymethods]
impl NativeSegmentPool {
    #[new]
    #[pyo3(signature = (dev = -1))]
    pub fn py_new(dev: i32) -> Self {
        Self { dev, own: Arc::default() }
    }

    pub fn register_segment(&self, base: u64, size: u64) {
        self.state().lock().unwrap().register_segment(base, size);
    }

    pub fn take(&self, size: u64) -> Option<u64> {
        self.state().lock().unwrap().take_raw(size)
    }

    pub fn release(&self, ptr: u64, size: u64) -> PyResult<()> {
        self.state()
            .lock()
            .unwrap()
            .release_raw(ptr, size)
            .map_err(PyValueError::new_err)
    }

    #[getter]
    pub fn free_bytes(&self) -> u64 {
        self.state().lock().unwrap().free_bytes
    }

    /// The blocks the pool served since it began: (of exactly the size asked for, split from a larger one).
    #[getter]
    pub fn hits(&self) -> (u64, u64) {
        self.state().lock().unwrap().hits
    }

    /// The most bytes blocks given back ever left free in the pool.
    #[getter]
    pub fn peak_free_bytes(&self) -> u64 {
        self.state().lock().unwrap().peak_free
    }

    /// Every block in use, as (address, bytes): those a tensor took without a Python call included.
    pub fn served(&self) -> Vec<(u64, u64)> {
        self.state().lock().unwrap().served.iter().map(|(&p, &n)| (p, n)).collect()
    }

    /// The bytes of the block in use at `ptr`; none when no block in use starts there.
    pub fn served_size(&self, ptr: u64) -> Option<u64> {
        self.state().lock().unwrap().served.get(&ptr).copied()
    }

    pub fn block_count(&self) -> usize {
        self.state().lock().unwrap().block_count()
    }

    pub fn free_segments(&self) -> Vec<(u64, u64)> {
        self.state().lock().unwrap().free_segments()
    }

    pub fn drop_segment(&self, ptr: u64) -> u64 {
        self.state().lock().unwrap().drop_segment(ptr)
    }

    /// Everything the pool held is forgotten and a new generation starts on an empty one: a block taken before gives
    /// nothing back when its owner dies (its device's context, or its runtime, is gone).
    pub fn clear(&mut self) {
        if self.dev >= 0 {
            retire_device_pool(self.dev);
        } else {
            self.own.lock().unwrap().retire();
            self.own = Arc::default();
        }
    }

    #[getter]
    pub fn dev(&self) -> i32 {
        self.dev
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_best_fit_and_coalesce() {
        let mut pool = NativeSegmentPool::new_empty();
        pool.register_segment(0x1000, 0x1000);
        pool.release_raw(0x1000, 0x1000).unwrap();
        assert_eq!(pool.free_bytes_raw(), 0x1000);
        assert_eq!(pool.block_count_raw(), 1);

        let a = pool.take_raw(0x400).unwrap();
        let b = pool.take_raw(0x400).unwrap();
        assert_eq!(a, 0x1000);
        assert_eq!(b, 0x1400);
        assert_eq!(pool.free_bytes_raw(), 0x800);

        pool.release_raw(a, 0x400).unwrap();
        assert_eq!(pool.block_count_raw(), 2);
        pool.release_raw(b, 0x400).unwrap();
        assert_eq!(pool.block_count_raw(), 1);
        assert_eq!(pool.free_bytes_raw(), 0x1000);
    }

    #[test]
    fn does_not_coalesce_across_distinct_segments() {
        let mut pool = NativeSegmentPool::new_empty();
        pool.register_segment(0x1000, 0x400);
        pool.register_segment(0x1400, 0x400);
        pool.release_raw(0x1000, 0x400).unwrap();
        pool.release_raw(0x1400, 0x400).unwrap();
        assert_eq!(pool.block_count_raw(), 2);
        assert_eq!(pool.free_bytes_raw(), 0x800);
    }

    #[test]
    fn rejects_unknown_double_free_overlap_and_partial_drop() {
        let mut pool = NativeSegmentPool::new_empty();
        pool.register_segment(0x2000, 0x1000);
        pool.release_raw(0x2000, 0x1000).unwrap();

        // Unknown pointer outside registered segments
        assert!(pool.release_raw(0x5000, 0x400).is_err());
        // Double-free of already-free block
        assert!(pool.release_raw(0x2000, 0x400).is_err());

        let a = pool.take_raw(0x400).unwrap();
        assert_eq!(a, 0x2000);
        // Partial drop_segment must refuse when segment is not wholly free
        assert_eq!(pool.drop_segment(0x2000), 0);
        assert_eq!(pool.drop_segment(0x2400), 0);
        // Overlapping release extending into free [0x2400, 0x3000)
        assert!(pool.release_raw(0x2000, 0x800).is_err());
        // Valid release restores whole segment, then drop_segment succeeds
        pool.release_raw(0x2000, 0x400).unwrap();
        assert_eq!(pool.drop_segment(0x2000), 0x1000);
    }

    #[test]
    fn a_served_block_is_counted_until_it_is_given_back() {
        let mut pool = NativeSegmentPool::new_empty();
        pool.register_segment(0x1000, 0x1000);
        pool.release_raw(0x1000, 0x1000).unwrap();
        assert_eq!((pool.served(), pool.peak_free_bytes()), (vec![], 0));

        let a = pool.take_raw(0x400).unwrap();
        let b = pool.take_raw(0x800).unwrap();
        assert_eq!((pool.served_size(a), pool.served_size(b)), (Some(0x400), Some(0x800)));
        assert_eq!(pool.served().len(), 2);
        // A refused release leaves the block counted
        assert!(pool.release_raw(b, 0x1000).is_err());
        assert_eq!(pool.served_size(b), Some(0x800));

        // `b` merges with its free neighbour, `a` with both: each leaves the count under its own address
        pool.release_raw(b, 0x800).unwrap();
        assert_eq!((pool.served(), pool.peak_free_bytes()), (vec![(a, 0x400)], 0xc00));
        pool.release_raw(a, 0x400).unwrap();
        assert_eq!((pool.served(), pool.peak_free_bytes()), (vec![], 0x1000));
        pool.take_raw(0x400).unwrap();
        pool.clear();
        assert_eq!((pool.served(), pool.peak_free_bytes()), (vec![], 0));
    }

    #[test]
    fn a_hit_is_counted_by_the_pool_whichever_path_takes_it() {
        let dev = 97;
        let handle = NativeSegmentPool::py_new(dev);
        assert!(pool_take_aligned(dev, 0x400).is_none());
        assert_eq!(handle.hits(), (0, 0));
        handle.register_segment(0x4000, 0x1000);
        handle.release(0x4000, 0x1000).unwrap();
        let (pool, ptr, size) = pool_take_aligned(dev, 0x400).unwrap();
        assert_eq!(handle.hits(), (0, 1));
        assert!(pool_release_aligned(&pool, ptr, size));
        handle.take(0x1000).unwrap();
        assert_eq!(handle.hits(), (1, 1));
        retire_device_pool(dev);
        assert_eq!(handle.hits(), (0, 0));
        retire_device_pool(dev);
    }

    #[test]
    fn a_retired_device_pool_takes_nothing_back_and_the_new_one_keeps_its_live_block() {
        let dev = 98;
        let grow = || {
            let pool = get_device_pool(dev);
            let mut state = pool.lock().unwrap();
            state.register_segment(0x4000, 0x1000);
            state.release_raw(0x4000, 0x1000).unwrap();
        };
        grow();
        let (old, ptr, size) = pool_take_aligned(dev, 0x400).unwrap();
        retire_device_pool(dev);
        grow();
        let (new, live, _) = pool_take_aligned(dev, 0x400).unwrap();
        assert_eq!(live, ptr);
        assert!(!pool_release_aligned(&old, ptr, size));
        assert!(old.lock().unwrap().release_raw(ptr, size).unwrap_err().contains("is gone"));
        assert_ne!(pool_take_aligned(dev, 0x400).unwrap().1, live);
        assert!(pool_release_aligned(&new, live, size));
        retire_device_pool(dev);
    }
}
