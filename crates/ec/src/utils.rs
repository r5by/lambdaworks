/// Convert a linear index `idx` in [0, base^N) into N-dimensional coordinates
/// in row-major order, assuming each dimension has size `base`.
///
/// Mathematically, this is mixed-radix expansion with all radices = `base`.
pub fn index_to_coords<const N: usize>(mut idx: u64, base: u64) -> [u64; N] {
    let mut coords = [0u64; N];
    for i in 0..N {
        coords[i] = idx % base;
        idx /= base;
    }
    coords
}


/// Convert a linear index `idx` in [0, base^N] in a k-dimensianl coordinates
/// k is not decided during compile time
pub fn index_to_coords_dynamic(mut idx: u64, base: u64, k: usize) -> Vec<u64> {
    let mut coords = Vec::with_capacity(k);
    for i in 0..k {
        coords.push(idx % base);
        idx /= base;
    }
    coords
}