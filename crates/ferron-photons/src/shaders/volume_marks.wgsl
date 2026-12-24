// Places where paths from the lamps stopped, and the grid that finds those near a point.

struct Mark {
    place: vec3<f32>,
    // Bits 0-7: thing (255 in fog), 8-15: straight pieces up to here, 16-23: the solid that
    // fills the place in fog (255 outside of all), 24-31: how many marks this one stands for, as
    // a power of two (`volume_thin.wgsl`).
    about: u32,
    normal: u32,
    // Towards the place before.
    back: u32,
    // The two parts of `Sum`.
    fixed: f32,
    turning: f32,
    light: Light,
}

// The solid whose inside counts, where several overlap.
fn filling(solids: u32) -> u32 {
    return select(countTrailingZeros(solids), 255u, solids == 0u);
}

fn cell_of(place: vec3<f32>) -> vec3<i32> {
    return vec3<i32>(floor(place / (2.0 * settings.radius)));
}

fn cell_key(cell: vec3<i32>) -> u32 {
    let c = vec3<u32>(cell);
    var h = c.x * 0x8da6b343u ^ c.y * 0xd8163841u ^ c.z * 0xcb1ab31fu;
    h = (h ^ (h >> 15u)) * 0x2c1b3c6du;
    return (h ^ (h >> 13u)) % settings.cells;
}

// Two numbers with 16 bits for a unit vector (the octahedral map).
fn pack_direction(v: vec3<f32>) -> u32 {
    let sum = abs(v.x) + abs(v.y) + abs(v.z);
    if sum == 0.0 {
        return 0u;
    }
    var flat = v.xy / sum;
    if v.z < 0.0 {
        flat = (1.0 - abs(flat.yx)) * select(vec2(-1.0), vec2(1.0), flat >= vec2(0.0));
    }
    return pack2x16snorm(flat);
}

fn unpack_direction(packed: u32) -> vec3<f32> {
    let flat = unpack2x16snorm(packed);
    let z = 1.0 - abs(flat.x) - abs(flat.y);
    let fold = max(-z, 0.0);
    return normalize(vec3(flat + select(vec2(fold), vec2(-fold), flat >= vec2(0.0)), z));
}
