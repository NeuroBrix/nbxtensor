// Copyright (c) 2026 Hocine Benkelaya - NeuroBrix / nbxtensor (Apache-2.0)

use pyo3::prelude::*;
use std::collections::BTreeMap;

/// O(log N) free-block pool with LIFO exact-size buckets and segment-safe
/// address-adjacent coalescing.
#[pyclass]
pub struct NativeSegmentPool {
    by_size: BTreeMap<u64, Vec<u64>>,
    by_addr: BTreeMap<u64, u64>,
    segments: Vec<(u64, u64)>,
    free_bytes: u64,
}

impl NativeSegmentPool {
    pub fn new_empty() -> Self {
        Self {
            by_size: BTreeMap::new(),
            by_addr: BTreeMap::new(),
            segments: Vec::new(),
            free_bytes: 0,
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
        }
        self.free_bytes -= size;
        Some(ptr)
    }

    pub fn release_raw(&mut self, mut ptr: u64, mut size: u64) {
        if size == 0 {
            return;
        }
        let orig_size = size;

        // Coalesce with left neighbor if contiguous within the same segment.
        if let Some((&prev_ptr, &prev_size)) = self.by_addr.range(..ptr).next_back() {
            if prev_ptr + prev_size == ptr && self.same_segment(prev_ptr, ptr + size) {
                self.remove_block(prev_ptr, prev_size);
                ptr = prev_ptr;
                size += prev_size;
            }
        }

        // Coalesce with right neighbor if contiguous within the same segment.
        if let Some((&next_ptr, &next_size)) = self.by_addr.range(ptr..).next() {
            if ptr + size == next_ptr && self.same_segment(ptr, next_ptr + next_size) {
                self.remove_block(next_ptr, next_size);
                size += next_size;
            }
        }

        self.insert_block(ptr, size);
        self.free_bytes += orig_size;
    }
}

#[pymethods]
impl NativeSegmentPool {
    #[new]
    pub fn py_new() -> Self {
        Self::new_empty()
    }

    pub fn register_segment(&mut self, base: u64, size: u64) {
        if size > 0 {
            self.segments.push((base, base + size));
        }
    }

    pub fn take(&mut self, size: u64) -> Option<u64> {
        self.take_raw(size)
    }

    pub fn release(&mut self, ptr: u64, size: u64) {
        self.release_raw(ptr, size);
    }

    #[getter]
    pub fn free_bytes(&self) -> u64 {
        self.free_bytes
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
        out.sort_by(|a, b| b.1.cmp(&a.1));
        out
    }

    pub fn drop_segment(&mut self, ptr: u64) -> u64 {
        if let Some(sz) = self.by_addr.get(&ptr).copied() {
            self.remove_block(ptr, sz);
            self.segments.retain(|&(b, e)| !(b == ptr && e == ptr + sz));
            self.free_bytes = self.free_bytes.saturating_sub(sz);
            sz
        } else {
            0
        }
    }

    pub fn clear(&mut self) {
        self.by_size.clear();
        self.by_addr.clear();
        self.segments.clear();
        self.free_bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_best_fit_and_coalesce() {
        let mut pool = NativeSegmentPool::new_empty();
        pool.register_segment(0x1000, 0x1000);
        pool.release_raw(0x1000, 0x1000);
        assert_eq!(pool.free_bytes, 0x1000);
        assert_eq!(pool.block_count(), 1);

        let a = pool.take_raw(0x400).unwrap();
        let b = pool.take_raw(0x400).unwrap();
        assert_eq!(a, 0x1000);
        assert_eq!(b, 0x1400);
        assert_eq!(pool.free_bytes, 0x800);

        pool.release_raw(a, 0x400);
        assert_eq!(pool.block_count(), 2);
        pool.release_raw(b, 0x400);
        // Both neighbors coalesce back into a single 0x1000 block.
        assert_eq!(pool.block_count(), 1);
        assert_eq!(pool.free_bytes, 0x1000);
    }

    #[test]
    fn does_not_coalesce_across_distinct_segments() {
        let mut pool = NativeSegmentPool::new_empty();
        pool.register_segment(0x1000, 0x400);
        pool.register_segment(0x1400, 0x400);
        pool.release_raw(0x1000, 0x400);
        pool.release_raw(0x1400, 0x400);
        assert_eq!(pool.block_count(), 2);
        assert_eq!(pool.free_bytes, 0x800);
    }
}
