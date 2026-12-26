// How much a rough surface with microfacets reflects of light from each direction, for shine_at.

@group(0) @binding(0) var table: texture_storage_2d<rgba16float, write>;

const COUNT = 1024u;

// A factor for the light reflected straight ahead, and what comes on top (Karis 2013).
fn sums(facing: f32, rough: f32) -> vec2<f32> {
    let alpha = max(rough * rough, 1e-4);
    let eye = vec3(sqrt(max(1.0 - facing * facing, 0.0)), 0.0, facing);
    let v = normalize(vec3(eye.xy * alpha, eye.z));
    let a = alpha * alpha;
    var sum = vec2(0.0);
    for (var i = 0u; i < COUNT; i++) {
        let dice = vec2((f32(i) + 0.5) / f32(COUNT), f32(reverseBits(i)) * 0x1p-32);
        let turn = 2.0 * 3.14159265 * dice.x;
        let z = (1.0 - dice.y) * (1.0 + v.z) - v.z;
        let out = sqrt(clamp(1.0 - z * z, 0.0, 1.0));
        let h = vec3(out * cos(turn), out * sin(turn), z) + v;
        let half = normalize(vec3(h.xy * alpha, max(h.z, 1e-6)));
        let cosine = dot(eye, half);
        let c = 2.0 * cosine * half.z - facing;
        if c <= 0.0 {
            continue;
        }
        // Both ways past the microfacets, over the one of the eye.
        let l = sqrt(a + (1.0 - a) * c * c);
        let e = sqrt(a + (1.0 - a) * facing * facing);
        let seen = c * (facing + e) / (c * e + facing * l);
        let f = pow(clamp(1.0 - cosine, 0.0, 1.0), 5.0);
        sum += seen * vec2(1.0 - f, f);
    }
    return sum / f32(COUNT);
}

@compute @workgroup_size(8, 8)
fn shine(@builtin(global_invocation_id) id: vec3<u32>) {
    let side = vec2<f32>(textureDimensions(table));
    let at = vec2<f32>(id.xy) / (side - 1.0);
    let here = sums(max(at.x, 1e-3), at.y);
    var mean = vec2(0.0);
    for (var i = 0u; i < 32u; i++) {
        let c = (f32(i) + 0.5) / 32.0;
        mean += sums(c, at.y) * 2.0 * c / 32.0;
    }
    textureStore(table, id.xy, vec4(here, mean));
}
