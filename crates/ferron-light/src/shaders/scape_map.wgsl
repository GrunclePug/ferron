// The map of the sky for light, with clouds that have a depth.

@group(2) @binding(0) var<storage, read_write> map_out: array<vec4<f32>>;

@compute @workgroup_size(8, 8)
fn make_map(@builtin(global_invocation_id) id: vec3<u32>) {
    let side = world.sky_side;
    if any(id.xy >= vec2(side)) {
        return;
    }
    const N = 8u;
    let one = 1.0 / f32(side);
    var light = Light(0.0);
    for (var i = 0u; i < N * N; i++) {
        let place = (vec2<f32>(id.xy) + (vec2(f32(i % N), f32(i / N)) + 0.5) / f32(N)) * one;
        light += sky_fine(vec3(0.0), sky_direction(place), one / f32(N), 1.0, heavens.reach, false);
    }
    light /= f32(N * N);
    // The Moon by day, or the Sun behind the edge of the world, is smaller than a pixel.
    let other = heavens.other;
    if other.radius > 0.0 && all(vec2<u32>(on_sky(other.towards) * f32(side)) == id.xy) {
        let seen = sky_fine(vec3(0.0), other.towards, one, 1.0, 0.0, true)
            - sky_fine(vec3(0.0), other.towards, one, 1.0, 0.0, false);
        light += max(seen, Light(0.0)) * (1.0 - cos(other.radius)) * 0.5 * f32(side * side);
    }
    map_out[id.y * side + id.x] = light;
}
