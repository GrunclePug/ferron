// Light that a layer of short fibres sends back, by the formulas that Zeltner, Burley and Chiang (2022) fitted to light
// on its way through such a layer. Their code (https://github.com/tizian/ltc-sheen) and the formulas in
// MaterialX, which these numbers are from, are under the Apache License 2.0.

// The part of light from a direction that comes back.
fn velvet_part(cosine: f32, rough: f32) -> f32 {
    let y = rough;
    let s = y * (0.0206607 + 1.58491 * y) / (0.0379424 + y * (1.32227 + y));
    let m = y * (-0.193854 + y * (-1.14885 + y * (1.7932 - 0.95943 * y * y))) / (0.046391 + y);
    let o = y * (0.000654023 + (-0.0207818 + 0.119681 * y) * y) / (1.26264 + y * (-1.92021 + y));
    let x = (cosine - m) / s;
    return max(exp(-0.5 * x * x) / (s * 2.5066283) + o, 0.0);
}

// Where it goes: over the cosine there, for light from a direction with the cosine `from_up` to one with `to_up`, and
// `both` between the two.
fn velvet_way(from_up: f32, to_up: f32, both: f32, rough: f32) -> f32 {
    let x = clamp(from_up, 0.0, 1.0);
    let y = rough;
    let a = (2.58126 * x + 0.813703 * y) * y / (1.0 + 0.310327 * x * x + 2.60994 * x * y);
    let b = sqrt(1.0 - x) * (y - 1.0) * y * y * y
        / (0.0000254053 + 1.71228 * x - 1.71506 * x * y + 1.34174 * y * y);
    // `to` in the frame that turns with `from`.
    let along = (both - from_up * to_up) / sqrt(max(1.0 - x * x, 1e-6));
    let across2 = max(1.0 - to_up * to_up - along * along, 0.0);
    let u = a * along + b * to_up;
    let long2 = u * u + a * a * across2 + to_up * to_up;
    let turned = a / max(long2, 1e-9);
    return velvet_part(x, y) * turned * turned / 3.14159265;
}

// The fitted formulas aren't alike there and back, as light is. The mean of both ways is.
fn velvet(from_up: f32, to_up: f32, both: f32, rough: f32) -> f32 {
    return 0.5 * (velvet_way(from_up, to_up, both, rough) + velvet_way(to_up, from_up, both, rough));
}
