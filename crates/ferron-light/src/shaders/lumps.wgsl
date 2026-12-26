// Even lumps, from which clouds are made. `air/clouds.rs` has the same.

// About the sines of so many turns: see `wave` in `air/clouds.rs`.
fn waves(turns: vec4<f32>) -> vec4<f32> {
    let x = 2.0 * (turns - floor(turns + 0.5));
    let y = 4.0 * x * (1.0 - abs(x));
    return y * (0.775 + 0.225 * abs(y));
}

// Lumps between random slopes on a grid (Perlin 2002), which turn with the age, each at its own speed (Perlin and
// Neyret 2001).
fn lumps(at: vec2<f32>, age: f32, seed: u32) -> f32 {
    let low = floor(at);
    let part = at - low;
    let soft = part * part * part * (part * (part * 6.0 - 15.0) + 10.0);
    const BY = vec2(0x8da6b343u, 0xd8163841u);
    let first = vec2<u32>(vec2<i32>(low)) * BY;
    let second = first + BY;
    var mixed = vec4(first.x, second.x, first.x, second.x) ^ vec4(first.yy, second.yy) ^ vec4(seed * 0x9e3779b9u);
    mixed = (mixed ^ (mixed >> vec4(15u))) * 0x85ebca6bu;
    mixed = (mixed ^ (mixed >> vec4(13u))) * 0xc2b2ae35u;
    let turns = vec4<f32>(mixed >> vec4(16u)) / 65536.0
        + age * (vec4<f32>(mixed & vec4(0xffffu)) / 65536.0 - 0.5);
    let four = (part.x - vec4(0.0, 1.0, 0.0, 1.0)) * waves(turns + 0.25)
        + (part.y - vec4(0.0, 0.0, 1.0, 1.0)) * waves(turns);
    let row = mix(four.xz, four.yw, soft.x);
    return mix(row.x, row.y, soft.y);
}
