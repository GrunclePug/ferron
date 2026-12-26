// How much light surfaces reflect from each direction. All tables of `matter.wgsl` are in one picture: that of rough
// surfaces, that of velvet beside it, that of brushed metal below, and that of thin films in the last two rows.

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

// For `shine_at`.
@compute @workgroup_size(8, 8)
fn shine(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = vec2<f32>(id.xy) / (f32(SHINE) - 1.0);
    let here = sums(max(at.x, 1e-3), at.y);
    var mean = vec2(0.0);
    for (var i = 0u; i < 32u; i++) {
        let c = (f32(i) + 0.5) / 32.0;
        mean += sums(c, at.y) * 2.0 * c / 32.0;
    }
    textureStore(table, id.xy, vec4(here, mean));
}

// For `velvet_at`: velvet reflects the same part of light from everywhere towards one direction.
@compute @workgroup_size(8, 8)
fn fuzz(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = vec2<f32>(id.xy) / (f32(SHINE) - 1.0);
    let up = max(at.x, 1e-3);
    let flat = sqrt(1.0 - up * up);
    var sum = 0.0;
    for (var i = 0u; i < COUNT; i++) {
        let dice = vec2((f32(i) + 0.5) / f32(COUNT), f32(reverseBits(i)) * 0x1p-32);
        let to_up = sqrt(1.0 - dice.x);
        let both = up * to_up + flat * sqrt(dice.x) * cos(2.0 * 3.14159265 * dice.y);
        sum += velvet(up, to_up, both, at.y) * 3.14159265;
    }
    // It is the same on average for the formula of one way.
    var mean = 0.0;
    for (var i = 0u; i < 256u; i++) {
        let c = (f32(i) + 0.5) / 256.0;
        mean += min(velvet_part(c, at.y), 1.0) * 2.0 * c / 256.0;
    }
    textureStore(table, id.xy + vec2(SHINE, 0u), vec4(min(sum / f32(COUNT), 1.0), mean, 0.0, 0.0));
}

// For `brushed_at`. Tiles go through the strength of the brush, and rows of tiles through the angle to it.
@compute @workgroup_size(8, 8)
fn brush(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = vec2<f32>(id.xy % BRUSH_TILE) / f32(BRUSH_TILE - 1u);
    let tile = vec2<f32>(id.xy / BRUSH_TILE) / vec2<f32>(BRUSH_TILES - 1u);
    let up = max(at.x * at.x, 1e-3);
    let across = max(at.y * at.y, 1e-4);
    let along = mix(across, 1.0, tile.x * tile.x);
    let flat = sqrt(1.0 - up * up);
    let eye = vec3(flat * sqrt(tile.y), flat * sqrt(1.0 - tile.y), up);
    let v = normalize(vec3(eye.x * along, eye.y * across, eye.z));
    let e = length(vec3(eye.x * along, eye.y * across, eye.z));
    var sum = vec2(0.0);
    for (var i = 0u; i < COUNT; i++) {
        let dice = vec2((f32(i) + 0.5) / f32(COUNT), f32(reverseBits(i)) * 0x1p-32);
        let turn = 2.0 * 3.14159265 * dice.x;
        let z = (1.0 - dice.y) * (1.0 + v.z) - v.z;
        let out = sqrt(clamp(1.0 - z * z, 0.0, 1.0));
        let h = vec3(out * cos(turn), out * sin(turn), z) + v;
        let half = normalize(vec3(h.x * along, h.y * across, max(h.z, 1e-6)));
        let cosine = dot(eye, half);
        let to = 2.0 * cosine * half - eye;
        if to.z <= 0.0 {
            continue;
        }
        let l = length(vec3(to.x * along, to.y * across, to.z));
        let seen = to.z * (up + e) / (to.z * e + up * l);
        let f = pow(clamp(1.0 - cosine, 0.0, 1.0), 5.0);
        sum += seen * vec2(1.0 - f, f);
    }
    textureStore(table, id.xy + vec2(0u, SHINE), vec4(sum / f32(COUNT), 0.0, 0.0));
}

// For `film_waves`.
@compute @workgroup_size(8, 8)
fn film(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.y < 2u {
        var waves = FILM;
        textureStore(table, id.xy + vec2(0u, SHINE + BRUSH_TILES.y * BRUSH_TILE), waves[id.y * TABLES.x + id.x]);
    }
}
