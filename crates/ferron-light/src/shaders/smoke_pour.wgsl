// Smoke from a buffer into a texture, and the same at half the size. With its heat, this also finds how bright it is.

struct Pour {
    cells: vec3<u32>,
    stride: u32,
    heat: u32,          // which number of a cell says how hot it is, or NO_HEAT
    by_mass: u32,       // whether smoke is measured for each kilogram of air
    kelvins: vec2<f32>, // where that number is 0, and how many more for each 1
    // The logarithm of the luminance of black bodies in cd/m², over a thousand over their temperature.
    shine: array<vec4<f32>, 16>,
}

const NO_HEAT = 0xffffffffu;
// As in `smoke.rs` and `fire.wgsl`.
const SHINES = 64.0;
const SHINE_STEP = 0.025;
const SHINE_FIRST = 0.1;
const BRIGHT = 3e5;

@group(0) @binding(0) var<uniform> settings: Pour;
@group(0) @binding(1) var<storage, read> cells: array<f32>;
@group(0) @binding(2) var fine: texture_3d<f32>;
@group(0) @binding(3) var smoke_out: texture_storage_3d<rgba16float, write>;

fn shine_at(number: u32) -> f32 {
    return settings.shine[number / 4u][number % 4u];
}

// How bright a black body is, in cd/m².
fn shine_of(kelvins: f32) -> f32 {
    let at = (1000.0 / max(kelvins, 1.0) - SHINE_FIRST) / SHINE_STEP;
    if at > SHINES - 1.0 {
        // Nobody sees that.
        return 0.0;
    }
    let place = max(at, 0.0);
    let low = min(u32(place), u32(SHINES) - 2u);
    return exp(mix(shine_at(low), shine_at(low + 1u), place - f32(low)));
}

@compute @workgroup_size(4, 4, 4)
fn pour(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= settings.cells) {
        return;
    }
    let first = ((id.z * settings.cells.y + id.y) * settings.cells.x + id.x) * settings.stride;
    var much = cells[first];
    var kelvins = 0.0;
    if settings.heat != NO_HEAT {
        kelvins = clamp(settings.kelvins.x + settings.kelvins.y * cells[first + settings.heat], 1.0, 1e4);
        if settings.by_mass != 0u {
            much *= settings.kelvins.x / kelvins;
        }
    }
    // Neither below 0 nor broken.
    much = select(0.0, min(much, 6e4), much > 0.0);
    let hot = kelvins * 1e-3;
    let bright = min(much * shine_of(kelvins) / BRIGHT, 6e4 / max(hot, 1.0));
    textureStore(smoke_out, id, vec4(much, bright, bright * hot, 0.0));
}

// The mean of eight cells. What is left over at an odd end goes into the last ones.
@compute @workgroup_size(4, 4, 4)
fn halve(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = max(settings.cells / 2u, vec3(1u));
    if any(id >= size) {
        return;
    }
    let low = id * settings.cells / size;
    let high = max((id + 1u) * settings.cells / size, low + 1u);
    var sum = vec4(0.0);
    var count = 0.0;
    for (var z = low.z; z < high.z; z++) {
        for (var y = low.y; y < high.y; y++) {
            for (var x = low.x; x < high.x; x++) {
                sum += textureLoad(fine, vec3(x, y, z), 0);
                count += 1.0;
            }
        }
    }
    textureStore(smoke_out, id, sum / count);
}
