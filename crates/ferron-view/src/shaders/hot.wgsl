// The colours of something hot, from black for 0 over red and orange to nearly white for 1.
fn hot(part: f32) -> vec3<f32> {
    let p = clamp(part, 0.0, 1.0);
    return vec3(
        smoothstep(0.0, 0.62, p) * 1.05,
        0.92 * pow(smoothstep(0.22, 1.0, p), 1.25),
        0.10 * p * (1.0 - p) + 0.72 * pow(smoothstep(0.62, 1.05, p), 1.6),
    );
}
