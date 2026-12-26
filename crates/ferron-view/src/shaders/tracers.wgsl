// Numbers in space that shine from within, the more the hotter, with a cut that shows a slice.
// After `hot.wgsl`.

struct Tracers {
    back: mat4x4<f32>,      // from the picture to the cells
    eye: vec3<f32>,
    cell: f32,
    half: vec3<f32>,        // of the size of all cells
    most: f32,              // what is as hot as can be
    light: vec3<f32>,       // where some light comes from
    cut_axis: u32,          // 3 for none
    cut_at: f32,
    cut_side: f32,          // 1 if what is above it is gone, or -1
    dense: f32,             // how much a unit of length hides where it is the hottest
    bright: f32,
    picture: vec2<f32>,
    _pad: vec2<f32>,
}

@group(0) @binding(0) var<uniform> tracers: Tracers;
@group(0) @binding(1) var volume: texture_3d<f32>;
@group(0) @binding(2) var smooth_sampler: sampler;

const MOST_STEPS = 700u;

@vertex
fn corner(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

// The slope, and the value.
fn sample_at(at: vec3<f32>) -> vec4<f32> {
    return textureSampleLevel(volume, smooth_sampler, 0.5 + 0.5 * at / tracers.half, 0.0) / tracers.most;
}

fn jitter(pixel: vec2<f32>) -> f32 {
    // Jimenez 2014, so that steps don't show as rings.
    return fract(52.982919 * fract(dot(pixel, vec2(0.06711056, 0.00583715))));
}

// What covers the picture goes into alpha.
@fragment
fn fill(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
    let on_screen = pixel.xy / tracers.picture * vec2(2.0, -2.0) + vec2(-1.0, 1.0);
    let near = tracers.back * vec4(on_screen, 1.0, 1.0);
    let along = normalize(near.xyz / near.w - tracers.eye);

    var low = -tracers.half;
    var high = tracers.half;
    let axis = tracers.cut_axis;
    if axis < 3u {
        let at = clamp(tracers.cut_at, low[axis], high[axis]);
        if tracers.cut_side > 0.0 {
            high[axis] = at;
        } else {
            low[axis] = at;
        }
    }
    let inverse = 1.0 / select(along, vec3(1e-9), abs(along) < vec3(1e-9));
    let a = (low - tracers.eye) * inverse;
    let b = (high - tracers.eye) * inverse;
    let first = min(a, b);
    let last = max(a, b);
    let start = max(max(first.x, max(first.y, first.z)), 0.0);
    let end = min(last.x, min(last.y, last.z));
    if end <= start {
        return vec4(0.0);
    }
    var colour = vec3(0.0);
    var clear = 1.0;
    // The cut, if the eye looks at it.
    if axis < 3u && tracers.cut_side * (tracers.eye[axis] - tracers.cut_at) > 0.0
        && first[axis] >= start - 1e-6 * (1.0 + start) {
        let here = sample_at(tracers.eye + along * start).a;
        let cover = smoothstep(0.02, 0.10, here);
        colour += cover * tracers.bright * hot(here);
        clear = 1.0 - cover;
    }
    let step = max(0.6 * tracers.cell, (end - start) / f32(MOST_STEPS));
    var far = start + step * jitter(pixel.xy);
    loop {
        if far > end || clear < 0.01 {
            break;
        }
        let here = sample_at(tracers.eye + along * far);
        let value = clamp(here.a, 0.0, 1.0);
        if value > 0.03 {
            let hidden = 1.0 - exp(-tracers.dense * value * value * step);
            // Where it gets less quickly there is an outside, and light on it shows its shape.
            let steep = length(here.xyz);
            let sun = max(dot(-here.xyz / max(steep, 1e-9), tracers.light), 0.0);
            let shape = mix(1.0, 0.30 + 1.0 * sun, smoothstep(0.02, 0.22, steep));
            colour += clear * hidden * tracers.bright * shape * hot(value);
            clear *= 1.0 - hidden;
        }
        far += step;
    }
    return vec4(colour, 1.0 - clear);
}
