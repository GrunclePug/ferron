
// How fast the third moments go back, and what the fourth ones start from.
struct Higher {
    w3: f32,
    w4: f32,
    w5: f32,
    a: f32,
    b: f32,
}

// With these, waves fade as they should up to the fourth order of their size, as long as the
// air is thin. Rates that no longer damp are left at 1.
fn higher(w: f32) -> Higher {
    var out: Higher;
    out.w3 = 8.0 * (2.0 - w) * (1.0 + 2.0 * w) / (8.0 + 14.0 * w - 7.0 * w * w);
    out.w4 = 8.0 * (2.0 - w) * (7.0 - 4.0 * w) / (56.0 - 50.0 * w + 9.0 * w * w);
    out.w5 = 24.0 * (2.0 - w) * (2.0 + 7.0 * w - 3.0 * w * w)
        / (48.0 + 152.0 * w - 130.0 * w * w + 29.0 * w * w * w);
    out.a = (4.0 + 2.0 * w - 3.0 * w * w) / (2.0 - 7.0 * w + 5.0 * w * w);
    out.b = (4.0 + 28.0 * w - 14.0 * w * w) / (6.0 - 21.0 * w + 15.0 * w * w);
    if w < 1.7 || w > 1.9999 {
        return Higher(1.0, 1.0, 1.0, 0.0, 0.0);
    }
    return out;
}

// Large third moments fade at once, which keeps rough air stable.
fn limited(rate: f32, moment: f32, rho: f32) -> f32 {
    let size = abs(moment);
    return rate + (1.0 - rate) * size / (0.01 * rho + size);
}

fn pair(one: f32, two: f32, together: f32, apart: f32, rho: f32) -> vec2<f32> {
    let sum = one + two;
    let split = one - two;
    let a = (1.0 - limited(together, sum, rho)) * sum;
    let b = (1.0 - limited(apart, split, rho)) * split;
    return 0.5 * vec2(a + b, a - b);
}
