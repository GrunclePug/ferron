// Noise for the clouds in disks.

fn smooth01(x: f32) -> f32 {
    let y = clamp(x, 0.0, 1.0);
    return y * y * (3.0 - 2.0 * y);
}

fn hash(at: vec3<i32>, seed: u32) -> f32 {
    var x = bitcast<vec3<u32>>(at) * vec3<u32>(0x8da6b343u, 0xd8163841u, 0xcb1ab31fu);
    var y = x.x ^ x.y ^ x.z ^ (seed * 0x9e3779b9u);
    y = (y ^ (y >> 15u)) * 0x2c1b3c6du;
    y = (y ^ (y >> 12u)) * 0x297a2d39u;
    y = y ^ (y >> 15u);
    return f32(y >> 8u) / 16777216.0;
}

/// Smooth noise from -1 to 1 that comes around after `period` along the second axis.
fn noise(at: vec3<f32>, period: i32, seed: u32) -> f32 {
    let low = vec3<i32>(floor(at));
    let part = at - floor(at);
    let t = part * part * (3.0 - 2.0 * part);
    var sum = 0.0;
    for (var corner = 0; corner < 8; corner++) {
        let up = vec3<i32>(corner & 1, (corner >> 1u) & 1, (corner >> 2u) & 1);
        let share = select(1.0 - t, t, up == vec3<i32>(1));
        var cell = low + up;
        cell.y = ((cell.y % period) + period) % period;
        sum += share.x * share.y * share.z * hash(cell, seed);
    }
    return 2.0 * sum - 1.0;
}
