// Water in a canal, seen from the side.

struct Canal {
    // The middle of the picture in the world, and half its size.
    centre: vec2<f32>,
    half: vec2<f32>,
    // How wide a pixel and a cell are.
    pixel: f32,
    spacing: f32,
    cells: u32,
    // How deep water is at least.
    dry: f32,
    // How fast water has to flow to have a strong colour, or 0.
    fast: f32,
    // How far up and down is stretched.
    tall: f32,
    _pad: vec2<f32>,
    water: vec4<f32>,
}

@group(0) @binding(0) var<uniform> canal: Canal;
// How high the surface is in each cell, and then how much flows.
@group(0) @binding(1) var<storage, read> levels: array<f32>;
@group(0) @binding(2) var<storage, read> ground: array<f32>;
@group(0) @binding(3) var<storage, read> ramp: array<vec4<f32>>;

@vertex
fn corner(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

fn wet(i: u32) -> bool {
    return levels[i] - ground[i] > canal.dry;
}

fn picture_at(at: vec2<f32>) -> vec3<f32> {
    let height = at.y / canal.tall;
    let up = clamp((at.y - canal.centre.y) / canal.half.y * 0.5 + 0.5, 0.0, 1.0);
    let sky = mix(vec3(0.030, 0.042, 0.066), vec3(0.008, 0.012, 0.024), up);
    let place = at.x / canal.spacing;
    if place < 0.0 || place >= f32(canal.cells) {
        return sky * 0.5;
    }
    let low = u32(max(place - 0.5, 0.0));
    let high = min(low + 1u, canal.cells - 1u);
    let part = clamp(place - 0.5 - f32(low), 0.0, 1.0);
    let bed = mix(ground[low], ground[high], part);
    // Next to dry land the surface goes on as it is.
    var a = levels[low];
    var b = levels[high];
    if !wet(low) {
        a = b;
    }
    if !wet(high) {
        b = a;
    }
    let level = mix(a, b, part);
    // How steep they are, for lines that are as wide everywhere.
    let bed_slope = (ground[high] - ground[low]) / canal.spacing * canal.tall;
    let level_slope = (b - a) / canal.spacing * canal.tall;
    let under = (bed - height) * canal.tall / sqrt(1.0 + bed_slope * bed_slope) / canal.pixel;
    let below = (level - height) * canal.tall / sqrt(1.0 + level_slope * level_slope) / canal.pixel;

    var colour = sky;
    if (wet(low) || wet(high)) && level > bed {
        // Light fades on its way down.
        let deep = max(level - height, 0.0) * canal.tall / canal.half.y;
        var body = canal.water.rgb * (0.30 + 0.95 * exp(-2.2 * deep));
        if canal.fast > 0.0 {
            let near = select(low, high, part > 0.5);
            let depth = max(levels[near] - ground[near], canal.dry);
            let swing = levels[canal.cells + near] / depth / canal.fast;
            let turned = 0.5 + 0.5 * swing / sqrt(1.0 + swing * swing);
            let strong = abs(2.0 * turned - 1.0);
            body = mix(body, ramp[u32(clamp(turned * 256.0, 0.0, 255.0))].rgb, 0.8 * strong);
        }
        let shine = exp(-max(below, 0.0) * 0.45);
        body += vec3(0.45, 0.62, 0.72) * shine * 0.8;
        colour = mix(colour, body, clamp(below + 0.5, 0.0, 1.0));
    }
    let deep = max(under, 0.0) * canal.pixel / canal.half.y;
    var soil = mix(vec3(0.115, 0.088, 0.062), vec3(0.030, 0.024, 0.021), 1.0 - exp(-3.0 * deep));
    soil += vec3(0.22, 0.17, 0.11) * exp(-max(under, 0.0) * 0.4);
    return mix(colour, soil, clamp(under + 0.5, 0.0, 1.0));
}

@fragment
fn fill(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
    let from_middle = vec2(pixel.x, -pixel.y) * canal.pixel + vec2(-canal.half.x, canal.half.y);
    return vec4(picture_at(canal.centre + from_middle), 1.0);
}
