// Noise for the clouds in disks.

fn smooth01(x: f32) -> f32 {
    let y = clamp(x, 0.0, 1.0);
    return y * y * (3.0 - 2.0 * y);
}

fn mixed(corners: vec4<u32>) -> vec4<f32> {
    var y = (corners ^ (corners >> vec4<u32>(15u))) * 0x2c1b3c6du;
    y = (y ^ (y >> vec4<u32>(12u))) * 0x297a2d39u;
    y = y ^ (y >> vec4<u32>(15u));
    return vec4<f32>(y >> vec4<u32>(8u)) / 16777216.0;
}

/// Smooth noise from -1 to 1 that comes around after `period` along the second axis.
fn noise(at: vec3<f32>, period: f32, seed: u32) -> f32 {
    let low = floor(at);
    let part = at - low;
    let t = part * part * (3.0 - 2.0 * part);
    // Both sides of the cell along each axis.
    let x = bitcast<vec2<u32>>(vec2<i32>(i32(low.x)) + vec2<i32>(0, 1)) * 0x8da6b343u;
    let z = bitcast<vec2<u32>>(vec2<i32>(i32(low.z)) + vec2<i32>(0, 1)) * 0xcb1ab31fu;
    let left = low.y - period * floor(low.y / period);
    let right = select(left + 1.0, 0.0, left + 1.0 >= period);
    let y = vec2<u32>(u32(left), u32(right)) * 0xd8163841u ^ vec2<u32>(seed * 0x9e3779b9u);
    let sides = x.xyxy ^ y.xxyy;
    let values = mix(mixed(sides ^ z.xxxx), mixed(sides ^ z.yyyy), t.z);
    let across = mix(values.xy, values.zw, t.y);
    return 2.0 * mix(across.x, across.y, t.x) - 1.0;
}
