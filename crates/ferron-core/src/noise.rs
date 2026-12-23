//! Random numbers that can be looked up in any order.

/// A random pair of `u32` for each key and counter. The same ones as `random_at` in the WGSL
/// of `ferron-gpu`.
///
/// Threads that run side by side can't share one generator like [`Rng`](crate::Rng). With this
/// they don't have to: a particle looks up its own number with the step as the counter.
///
/// Threefry-2x32 with 20 rounds (Salmon et al. 2011, "Parallel Random Numbers: As Easy as 1, 2,
/// 3").
pub fn random_at(key: [u32; 2], counter: [u32; 2]) -> [u32; 2] {
    const TURNS: [[u32; 4]; 2] = [[13, 15, 26, 6], [17, 29, 16, 24]];
    let keys = [key[0], key[1], 0x1BD1_1BDA ^ key[0] ^ key[1]];
    let mut a = counter[0].wrapping_add(key[0]);
    let mut b = counter[1].wrapping_add(key[1]);
    for group in 0..5 {
        for turn in TURNS[group % 2] {
            a = a.wrapping_add(b);
            b = b.rotate_left(turn) ^ a;
        }
        let next = group + 1;
        a = a.wrapping_add(keys[next % 3]);
        b = b.wrapping_add(keys[(next + 1) % 3]);
        b = b.wrapping_add(next as u32);
    }
    [a, b]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_the_published_numbers() {
        // `threefry2x32 20` in `tests/kat_vectors` of Random123, the reference implementation.
        for (counter, key, expected) in [
            ([0, 0], [0, 0], [0x6b20_0159, 0x99ba_4efe]),
            ([!0, !0], [!0, !0], [0x1cb9_96fc, 0xbb00_2be7]),
            (
                [0x243f_6a88, 0x85a3_08d3],
                [0x1319_8a2e, 0x0370_7344],
                [0xc492_3a9c, 0x483d_f7a0],
            ),
        ] {
            assert_eq!(random_at(key, counter), expected);
        }
    }
}
