// What the ray of each pixel sees, for a shader before this one that has `look`: the light of gas, and
// where on the sky the ray ends.

// Red, green and blue of the gas, and how much of what is behind gets through: exactly 0 for the
// hole, and never less than a trace of it for gas.
@group(0) @binding(2) var<storage, read_write> glow_out: array<vec4<f32>>;
// The direction of the sky, and by how much its light was redder or bluer there: the frequency at
// the sky over that at the eye. Zero where there is no sky.
@group(0) @binding(3) var<storage, read_write> sky_out: array<vec4<f32>>;
struct Seen {
    glow: vec4<f32>,
    sky: vec4<f32>,
};

@compute @workgroup_size(8, 8)
fn visible(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= s.size.xy) {
        return;
    }
    let seen = look(vec2<f32>(id.xy) + 0.5);
    let index = id.y * s.size.x + id.x;
    glow_out[index] = seen.glow;
    sky_out[index] = seen.sky;
}

/// About how much light is on a screen, and how much of what is behind it.
fn on_screen(light: vec4<f32>) -> vec2<f32> {
    let bright = dot(light.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    return vec2<f32>(bright / (1.0 + bright), light.a);
}

/// If a pixel is far from the middle between those on both sides of it: see refine.wgsl.
fn differs(own: vec4<f32>, one: vec4<f32>, other: vec4<f32>) -> bool {
    let off = abs(2.0 * on_screen(own) - on_screen(one) - on_screen(other));
    return max(off.x, 0.2 * off.y) > 0.03;
}

fn first(index: u32) -> vec4<f32> {
    return glow_out[index];
}

/// If the ray of a pixel went into the hole. Rays that end in gas let a little through.
fn fell(light: vec4<f32>) -> bool {
    return light.a == 0.0;
}

fn plain(light: vec4<f32>) -> vec4<f32> {
    return light;
}

fn light_through(point: vec2<f32>) -> vec4<f32> {
    return look(point).glow;
}

/// Red, green and blue of a black body, against the brightness of one with the temperature that
/// the exposure is for.
fn black_body(kelvin: f32) -> vec3<f32> {
    let at = (log(kelvin) - LOWEST_KELVIN) / RANGE_KELVIN;
    if at <= 0.0 {
        return vec3<f32>(0.0);
    }
    return s.steps.w * exp(row(FIRST_BLACK, ROWS_BLACK, at).rgb);
}
