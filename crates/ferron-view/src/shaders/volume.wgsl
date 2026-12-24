// A field in space as a glowing fog, with sheets through it and with the things that stand in it.

struct Volume {
    // From the picture to the world.
    back: mat4x4<f32>,
    eye: vec3<f32>,
    spacing: f32,
    size: vec3<f32>,
    // How much the strongest values cover for each unit of length.
    density: f32,
    picture: vec2<f32>,
    // As in `fields.wgsl`.
    kind: u32,
    low: f32,
    background: vec3<f32>,
    high: f32,
    // Where sheets across each axis are, or below 0.
    sheets: vec3<f32>,
    // Whether things have the colour of the value in them.
    by_value: u32,
}

@group(0) @binding(0) var<uniform> volume: Volume;
@group(0) @binding(1) var field: texture_3d<f32>;
@group(0) @binding(2) var things: texture_3d<f32>;
@group(0) @binding(3) var smooth_sampler: sampler;
@group(0) @binding(4) var<storage, read> ramp: array<vec4<f32>>;

const MOST_STEPS: u32 = 700u;

@vertex
fn corner(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

// The value at a place in the world, and how full it is there.
fn sample_at(at: vec3<f32>) -> vec2<f32> {
    return textureSampleLevel(field, smooth_sampler, at / volume.size, 0.0).rg;
}

fn full_at(at: vec3<f32>) -> f32 {
    if any(at < vec3(0.0)) || any(at > volume.size) {
        return 0.0;
    }
    return sample_at(at).g;
}

// From 0 to 1 along the ramp.
fn on_ramp(value: f32) -> f32 {
    if volume.kind == 0u {
        let swing = value / volume.high;
        return 0.5 + 0.5 * swing / sqrt(1.0 + swing * swing);
    }
    let part = clamp((value - volume.low) / (volume.high - volume.low), 0.0, 1.0);
    return select(part, sqrt(part), volume.kind == 2u);
}

fn colour_at(at: f32) -> vec3<f32> {
    let place = clamp(at * 256.0 - 0.5, 0.0, 255.0);
    let low = u32(place);
    return mix(ramp[low].rgb, ramp[min(low + 1u, 255u)].rgb, fract(place));
}

// How strong a value looks, from 0 to 1.
fn strength(at: f32) -> f32 {
    return select(at, abs(2.0 * at - 1.0), volume.kind == 0u);
}

const LIGHT: vec3<f32> = vec3(0.38, 0.79, 0.48);

// A thing's surface with light on it.
fn surface(at: vec3<f32>, along: vec3<f32>, normal: vec3<f32>, own: vec3<f32>) -> vec3<f32> {
    // Things close by take light away.
    var open = 1.0;
    var far = 1.5 * volume.spacing;
    for (var i = 0; i < 4; i++) {
        open -= 0.2 * full_at(at + normal * far);
        far *= 1.9;
    }
    // Whether something is between it and the light.
    var lit = 1.0;
    far = 2.0 * volume.spacing;
    for (var i = 0; i < 14; i++) {
        lit = min(lit, 1.0 - full_at(at + normal * volume.spacing + LIGHT * far));
        far *= 1.32;
    }
    let sun = max(dot(normal, LIGHT), 0.0) * lit;
    let sky = 0.5 + 0.5 * normal.y;
    let shine = pow(max(dot(reflect(along, normal), LIGHT), 0.0), 24.0) * lit;
    let light = 0.85 * sun + open * mix(vec3(0.16, 0.15, 0.15), vec3(0.34, 0.38, 0.46), sky);
    return own * light + vec3(0.10 * shine);
}

fn jitter(pixel: vec2<f32>) -> f32 {
    // Jimenez 2014, so that steps don't show as rings.
    return fract(52.982919 * fract(dot(pixel, vec2(0.06711056, 0.00583715))));
}

@fragment
fn fill(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
    let on_screen = pixel.xy / volume.picture * vec2(2.0, -2.0) + vec2(-1.0, 1.0);
    let near = volume.back * vec4(on_screen, 1.0, 1.0);
    let along = normalize(near.xyz / near.w - volume.eye);
    let sky = volume.background * (1.0 + 0.6 * clamp(0.5 + on_screen.y * 0.5, 0.0, 1.0));

    // Where the ray goes in and out of the box.
    let inverse = 1.0 / select(along, vec3(1e-9), abs(along) < vec3(1e-9));
    let a = -volume.eye * inverse;
    let b = (volume.size - volume.eye) * inverse;
    let lowest = min(a, b);
    let highest = max(a, b);
    let start = max(max(lowest.x, max(lowest.y, lowest.z)), 0.0);
    let end = min(highest.x, min(highest.y, highest.z));
    if end <= start {
        return vec4(sky, 1.0);
    }
    let step = max(0.8 * volume.spacing, (end - start) / f32(MOST_STEPS));
    let sheets = (volume.sheets - volume.eye) * inverse;
    var far = start + step * jitter(pixel.xy);
    var last = start;
    var before = 0.0;
    var colour = vec3(0.0);
    var clear = 1.0;
    loop {
        if far > end || clear < 0.01 {
            break;
        }
        // Sheets between the last place and this one.
        for (var axis = 0; axis < 3; axis++) {
            if volume.sheets[axis] < 0.0 || sheets[axis] <= last || sheets[axis] > far {
                continue;
            }
            let there = sample_at(volume.eye + along * sheets[axis]);
            let place = on_ramp(there.x);
            let cover = mix(0.35, 0.94, sqrt(strength(place)));
            colour += clear * cover * colour_at(place);
            clear *= 1.0 - cover;
        }
        let at = volume.eye + along * far;
        let here = sample_at(at);
        if (here.g > 0.5) != (before > 0.5) {
            // Look for the surface between the last place and this one.
            var low = last;
            var high = far;
            for (var i = 0; i < 5; i++) {
                let middle = 0.5 * (low + high);
                if (full_at(volume.eye + along * middle) > 0.5) == (here.g > 0.5) {
                    high = middle;
                } else {
                    low = middle;
                }
            }
            let hit = volume.eye + along * high;
            let e = 0.9 * volume.spacing;
            let slope = vec3(
                full_at(hit + vec3(e, 0.0, 0.0)) - full_at(hit - vec3(e, 0.0, 0.0)),
                full_at(hit + vec3(0.0, e, 0.0)) - full_at(hit - vec3(0.0, e, 0.0)),
                full_at(hit + vec3(0.0, 0.0, e)) - full_at(hit - vec3(0.0, 0.0, e)),
            );
            var normal = -slope / max(length(slope), 1e-6);
            let inside = clamp(hit - 0.8 * volume.spacing * normal, vec3(0.0), volume.size);
            let thing = textureSampleLevel(things, smooth_sampler, inside / volume.size, 0.0);
            if dot(normal, along) > 0.0 {
                normal = -normal;
            }
            var own = thing.rgb;
            if volume.by_value == 1u {
                own = colour_at(on_ramp(sample_at(inside).x));
            }
            var cover = thing.a;
            if cover < 0.99 {
                // Glass shows most where it is seen from the side.
                let edge = 1.0 - abs(dot(normal, along));
                cover = clamp(cover * (0.35 + 1.5 * edge * edge * edge), 0.0, 1.0);
            }
            if here.g > 0.5 || thing.a < 0.99 {
                var seen = surface(hit, along, normal, own);
                if volume.by_value == 1u {
                    // Something that shows a number has to keep its colour.
                    seen = mix(seen, own, 0.45);
                }
                colour += clear * cover * seen;
                clear *= 1.0 - cover;
            }
        }
        before = here.g;
        if volume.density > 0.0 && here.g < 0.5 {
            let place = on_ramp(here.x);
            let strong = strength(place);
            if strong > 0.02 {
                let cover = 1.0 - exp(-volume.density * strong * strong * step);
                colour += clear * cover * colour_at(place);
                clear *= 1.0 - cover;
            }
        }
        last = far;
        far += step;
    }
    return vec4(colour + clear * sky, 1.0);
}
