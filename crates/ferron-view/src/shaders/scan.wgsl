// A scan in space: an outside like glass, what is hard in it, a cut that shows a slice, and a panel
// with an X-ray picture.

struct Scan {
    back: mat4x4<f32>,      // from the picture to the scan
    eye: vec3<f32>,
    cell: f32,
    half: vec3<f32>,        // of the size of the scan
    cover: f32,             // how much the outside hides
    skin: vec3<f32>,
    skin_level: f32,
    hard: vec3<f32>,
    hard_level: f32,
    light: vec3<f32>,       // where it comes from
    cut_axis: u32,          // 3 for none
    up: vec3<f32>,
    cut_at: f32,
    center: vec3<f32>,      // of the panel
    first: u32,
    right: vec3<f32>,
    columns: u32,
    down: vec3<f32>,
    rows: u32,
    cut_window: vec2<f32>,
    panel_window: vec2<f32>,
    picture: vec2<f32>,
    cut_side: f32,          // 1 if what is above it is gone, or -1
    _pad: f32,
}

@group(0) @binding(0) var<uniform> scan: Scan;
@group(0) @binding(1) var volume: texture_3d<f32>;
@group(0) @binding(2) var smooth_sampler: sampler;
@group(0) @binding(3) var<storage, read> panel: array<f32>;

const MOST_STEPS = 900u;
const FAR = 1e30;

@vertex
fn corner(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

// The slope, and the value.
fn sample_at(at: vec3<f32>) -> vec4<f32> {
    return textureSampleLevel(volume, smooth_sampler, 0.5 + 0.5 * at / scan.half, 0.0);
}

fn value_at(at: vec3<f32>) -> f32 {
    if any(abs(at) > scan.half)
        || (scan.cut_axis < 3u && scan.cut_side * (at[scan.cut_axis] - scan.cut_at) > 0.0) {
        return 0.0;
    }
    return sample_at(at).a;
}

fn jitter(pixel: vec2<f32>) -> f32 {
    // Jimenez 2014, so that steps don't show as rings.
    return fract(52.982919 * fract(dot(pixel, vec2(0.06711056, 0.00583715))));
}

fn surface(at: vec3<f32>, along: vec3<f32>, normal: vec3<f32>, own: vec3<f32>) -> vec3<f32> {
    // Hard things close by take light away.
    var open = 1.0;
    var far = 2.0 * scan.cell;
    for (var i = 0; i < 5; i++) {
        open -= 0.17 * smoothstep(0.7, 1.1, value_at(at + normal * far) / scan.hard_level);
        far *= 1.8;
    }
    var lit = 1.0;
    far = 3.0 * scan.cell;
    for (var i = 0; i < 16; i++) {
        let there = value_at(at + normal * scan.cell + scan.light * far);
        lit = min(lit, 1.0 - smoothstep(0.8, 1.1, there / scan.hard_level));
        far *= 1.28;
    }
    let sun = max(dot(normal, scan.light), 0.0) * lit;
    let sky = 0.5 + 0.5 * dot(normal, scan.up);
    let shine = pow(max(dot(reflect(along, normal), scan.light), 0.0), 30.0) * lit;
    return own * (1.5 * sun + open * mix(vec3(0.10, 0.09, 0.09), vec3(0.26, 0.31, 0.40), sky))
        + vec3(0.22 * shine);
}

// The picture on the panel, and how far it is.
fn panel_at(along: vec3<f32>) -> vec4<f32> {
    let nothing = vec4(0.0, 0.0, 0.0, FAR);
    let normal = cross(scan.right, scan.down);
    let far = dot(scan.center - scan.eye, normal) / dot(along, normal);
    if !(far > 0.0) {
        return nothing;
    }
    let place = scan.eye + far * along - scan.center;
    let at = vec2(
        dot(place, scan.right) / dot(scan.right, scan.right),
        dot(place, scan.down) / dot(scan.down, scan.down),
    ) + 0.5;
    if any(at < vec2(0.0)) || any(at > vec2(1.0)) {
        return nothing;
    }
    let size = vec2<f32>(f32(scan.columns), f32(scan.rows));
    let pixel = clamp(at * size - 0.5, vec2(0.0), size - 1.0);
    let low = vec2<u32>(pixel);
    let high = min(low + 1u, vec2(scan.columns, scan.rows) - 1u);
    let t = pixel - vec2<f32>(low);
    let a = scan.first + low.y * scan.columns;
    let b = scan.first + high.y * scan.columns;
    let seen = mix(mix(panel[a + low.x], panel[a + high.x], t.x),
        mix(panel[b + low.x], panel[b + high.x], t.x), t.y);
    let window = scan.panel_window;
    let grey = clamp((-log(max(seen, 1e-6)) - window.x) / (window.y - window.x), 0.0, 1.0);
    let edge = min(min(at.x, 1.0 - at.x) * length(scan.right),
        min(at.y, 1.0 - at.y) * length(scan.down));
    let rim = 1.0 - smoothstep(0.6, 1.2, edge / scan.cell);
    return vec4(grey * grey * vec3(0.55, 0.62, 0.72) + vec3(0.012, 0.016, 0.026) + 0.12 * rim, far);
}

@fragment
fn fill(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
    let on_screen = pixel.xy / scan.picture * vec2(2.0, -2.0) + vec2(-1.0, 1.0);
    let near = scan.back * vec4(on_screen, 1.0, 1.0);
    let along = normalize(near.xyz / near.w - scan.eye);
    let behind = panel_at(along);
    let ground = vec3(0.006, 0.008, 0.013) * (1.2 + on_screen.y);

    var low = -scan.half;
    var high = scan.half;
    if scan.cut_axis < 3u {
        let axis = scan.cut_axis;
        let at = clamp(scan.cut_at, low[axis], high[axis]);
        if scan.cut_side > 0.0 {
            high[axis] = at;
        } else {
            low[axis] = at;
        }
    }
    let inverse = 1.0 / select(along, vec3(1e-9), abs(along) < vec3(1e-9));
    let a = (low - scan.eye) * inverse;
    let b = (high - scan.eye) * inverse;
    let first = min(a, b);
    let last = max(a, b);
    let start = max(max(first.x, max(first.y, first.z)), 0.0);
    let end = min(last.x, min(last.y, last.z));
    var colour = vec3(0.0);
    var clear = 1.0;
    // A panel in front of everything is like glass.
    if behind.a < start {
        colour += 0.45 * behind.rgb;
        clear *= 0.8;
    }
    if end > start {
        // The cut, if the eye looks at it.
        let axis = scan.cut_axis;
        if axis < 3u && scan.cut_side * (scan.eye[axis] - scan.cut_at) > 0.0
            && first[axis] >= start - 1e-6 * (1.0 + start) {
            let here = sample_at(scan.eye + along * start).a;
            let window = scan.cut_window;
            let grey = clamp((here - window.x) / (window.y - window.x), 0.0, 1.0);
            if here > 0.9 * scan.skin_level {
                colour += clear * vec3(grey * grey);
                clear = 0.0;
            }
        }
        let step = max(0.7 * scan.cell, (end - start) / f32(MOST_STEPS));
        var far = start + step * jitter(pixel.xy);
        var before = far;
        var last_value = sample_at(scan.eye + along * start).a;
        var levels = vec2(scan.skin_level, scan.hard_level);
        loop {
            if far > end || clear < 0.02 {
                break;
            }
            let here = sample_at(scan.eye + along * far).a;
            for (var i = 0u; i < 2u; i++) {
                let level = levels[i];
                if (here > level) == (last_value > level) {
                    continue;
                }
                // Look for the surface between the last place and this one.
                var from_far = before;
                var to_far = far;
                for (var k = 0; k < 5; k++) {
                    let middle = 0.5 * (from_far + to_far);
                    if (sample_at(scan.eye + along * middle).a > level) == (here > level) {
                        to_far = middle;
                    } else {
                        from_far = middle;
                    }
                }
                let hit = scan.eye + along * to_far;
                let slope = sample_at(hit).xyz;
                var normal = -slope / max(length(slope), 1e-9);
                if dot(normal, along) > 0.0 {
                    normal = -normal;
                }
                if i == 1u {
                    if here > level {
                        colour += clear * surface(hit, along, normal, scan.hard);
                        clear = 0.0;
                    }
                    continue;
                }
                // Glass shows most where it is seen from the side.
                let edge = 1.0 - abs(dot(normal, along));
                let cover = clamp(scan.cover * (0.25 + 2.6 * edge * edge * edge), 0.0, 1.0);
                let sun = max(dot(normal, scan.light), 0.0);
                let shine = pow(max(dot(reflect(along, normal), scan.light), 0.0), 60.0);
                colour += clear * (cover * scan.skin * (0.35 + 0.9 * sun) + 0.10 * shine);
                clear *= 1.0 - cover;
            }
            last_value = here;
            before = far;
            far += step;
        }
    }
    if behind.a < FAR && behind.a >= start {
        colour += clear * behind.rgb;
        clear = 0.0;
    }
    return vec4(colour + clear * ground, 1.0);
}
