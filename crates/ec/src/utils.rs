/// Convert a linear index `idx` in [0, base^N) into N-dimensional coordinates
/// in row-major order, assuming each dimension has size `base`.
///
/// Mathematically, this is mixed-radix expansion with all radices = `base`.
pub fn index_to_coords<const N: usize>(mut idx: u64, base: u64) -> [u64; N] {
    let mut coords = [0u64; N];
    let mut i = 0;
    while i < N {
        coords[i] = idx % base;
        idx /= base;
        i += 1;
    }
    coords
}