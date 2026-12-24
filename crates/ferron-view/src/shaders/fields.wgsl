// A field on a flat grid, with what is in its cells.

struct Fields {
    // The middle of the picture in the world, and half its size.
    centre: vec2<f32>,
    half: vec2<f32>,
    // How wide a pixel and a cell are.
    pixel: f32,
    spacing: f32,
    size: vec2<u32>,
    // Where the values start.
    first: u32,
    // What the numbers mean: 0 for a swing around 0, 1 for something from low to high, 2 for a
    // strength of which the root shows.
    kind: u32,
    low: f32,
    high: f32,
    // How much the light from one side counts, and how far lines of equal values are apart.
    relief: f32,
    lines: f32,
    _pad: vec2<f32>,
    background: vec4<f32>,
}

@group(0) @binding(0) var<uniform> fields: Fields;
@group(0) @binding(1) var<storage, read> values: array<f32>;
// A look in the lowest byte, a second one in the next, and how much of the cell has the second
// in the third.
@group(0) @binding(2) var<storage, read> cells: array<u32>;
// Linear colours and how much they cover.
@group(0) @binding(3) var<storage, read> looks: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> ramp: array<vec4<f32>>;

@vertex
fn corner(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

fn index(at: vec2<i32>) -> u32 {
    let inside = vec2<u32>(clamp(at, vec2(0), vec2<i32>(fields.size) - 1));
    return inside.x + fields.size.x * inside.y;
}

// Weights of Catmull and Rom for four values in a row, and how they change.
fn weights(t: f32) -> array<vec2<f32>, 4> {
    let t2 = t * t;
    let t3 = t2 * t;
    return array<vec2<f32>, 4>(
        vec2(-0.5 * t + t2 - 0.5 * t3, -0.5 + 2.0 * t - 1.5 * t2),
        vec2(1.0 - 2.5 * t2 + 1.5 * t3, -5.0 * t + 4.5 * t2),
        vec2(0.5 * t + 2.0 * t2 - 1.5 * t3, 0.5 + 4.0 * t - 4.5 * t2),
        vec2(-0.5 * t2 + 0.5 * t3, -t + 1.5 * t2),
    );
}

// The value at a place in cells, and its slope for each cell.
fn smooth_value(place: vec2<f32>) -> vec3<f32> {
    let low = floor(place - 0.5);
    let part = place - 0.5 - low;
    let across = weights(part.x);
    let up = weights(part.y);
    var sum = vec3(0.0);
    for (var j = 0; j < 4; j++) {
        for (var i = 0; i < 4; i++) {
            let value = values[fields.first + index(vec2<i32>(low) + vec2(i - 1, j - 1))];
            let x = across[i];
            let y = up[j];
            sum += value * vec3(x.x * y.x, x.y * y.x, x.x * y.y);
        }
    }
    return sum;
}

// From 0 to 1 along the ramp.
fn on_ramp(value: f32) -> f32 {
    if fields.kind == 0u {
        let swing = value / fields.high;
        return 0.5 + 0.5 * swing / sqrt(1.0 + swing * swing);
    }
    let part = clamp((value - fields.low) / (fields.high - fields.low), 0.0, 1.0);
    return select(part, sqrt(part), fields.kind == 2u);
}

fn colour_at(at: f32) -> vec3<f32> {
    let place = clamp(at * 256.0 - 0.5, 0.0, 255.0);
    let low = u32(place);
    return mix(ramp[low].rgb, ramp[min(low + 1u, 255u)].rgb, fract(place));
}

// What the cells around a place hold: a colour times how much of it there is, and that. Then how
// much it covers.
struct Thing {
    colour: vec4<f32>,
    cover: f32,
}

fn thing_at(place: vec2<f32>) -> Thing {
    let low = floor(place - 0.5);
    let part = place - 0.5 - low;
    var thing: Thing;
    for (var corner = 0; corner < 4; corner++) {
        let side = vec2(corner & 1, corner >> 1u);
        let near = select(1.0 - part, part, side == vec2(1));
        let cell = cells[index(vec2<i32>(low) + side)];
        let share = f32(cell >> 16u & 0xffu) / 255.0;
        for (var i = 0u; i < 2u; i++) {
            let look = looks[cell >> (8u * i) & 0xffu];
            let much = near.x * near.y * select(1.0 - share, share, i == 1u);
            if look.a > 0.0 {
                thing.colour += much * vec4(look.rgb, 1.0);
                thing.cover += much * look.a;
            }
        }
    }
    return thing;
}

fn picture_at(world: vec2<f32>) -> vec3<f32> {
    let place = world / fields.spacing;
    if any(place < vec2(0.0)) || any(place >= vec2<f32>(fields.size)) {
        return fields.background.rgb;
    }
    let value = smooth_value(place);
    let at = on_ramp(value.x);
    var colour = colour_at(at);
    if fields.relief > 0.0 {
        // Light falls in from the upper left.
        let slope = value.yz / (fields.high - select(fields.low, 0.0, fields.kind == 0u));
        let light = dot(slope, vec2(0.55, -0.83)) * fields.relief;
        colour *= clamp(1.0 + light, 0.35, 2.2);
        colour += vec3(max(light - 0.35, 0.0) * 0.12);
    }
    if fields.lines > 0.0 {
        // How many pixels it is to the next line.
        let steep = length(value.yz) * fields.pixel / fields.spacing;
        let turns = value.x / fields.lines;
        let far = abs(turns - round(turns)) * fields.lines / max(steep, 1e-12);
        // None where lines would run into each other, or where nothing changes.
        let shown = clamp(1.0 - 6.0 * steep / fields.lines, 0.0, 1.0)
            * smoothstep(1e-5, 1e-4, steep / fields.lines);
        colour = mix(colour, colour * 0.45 + 0.02, clamp(1.4 - far, 0.0, 1.0) * shown);
    }
    let thing = thing_at(place);
    if thing.colour.a > 0.0 {
        // Edges are as sharp as the pixels allow, and lie where a cell is half full.
        let sharp = clamp(0.7 * fields.spacing / fields.pixel, 1.0, 4.0);
        let inside = clamp((thing.colour.a - 0.5) * sharp + 0.5, 0.0, 1.0);
        let own = thing.colour.rgb / thing.colour.a;
        let cover = thing.cover / thing.colour.a;
        colour = mix(colour, own, inside * cover);
        // A thin bright edge.
        let edge = 1.0 - abs(2.0 * inside - 1.0);
        colour += own * edge * (0.25 + 0.35 * (1.0 - cover));
    }
    return colour;
}

@fragment
fn fill(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
    let from_middle = vec2(pixel.x, -pixel.y) * fields.pixel + vec2(-fields.half.x, fields.half.y);
    let world = fields.centre + from_middle;
    // More than one sample if a pixel covers more than a cell.
    let many = u32(clamp(ceil(fields.pixel / fields.spacing - 0.2), 1.0, 4.0));
    var sum = vec3(0.0);
    for (var i = 0u; i < many * many; i++) {
        let part = (vec2(f32(i % many), f32(i / many)) + 0.5) / f32(many) - 0.5;
        sum += picture_at(world + part * fields.pixel);
    }
    return vec4(sum / f32(many * many), 1.0);
}
