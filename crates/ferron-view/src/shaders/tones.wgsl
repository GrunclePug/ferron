// Light on a flat grid in its colours: how strong each of a few tones is, with its crests, and what
// is in the cells.

struct Tones {
    // The middle of the picture in the world, and half its size.
    centre: vec2<f32>,
    half: vec2<f32>,
    // How wide a pixel and a cell are.
    pixel: f32,
    spacing: f32,
    size: vec2<u32>,
    // How many tones there are, and how many parts of a field each of them has.
    many: u32,
    parts: u32,
    // How much the crests show, from 0 to 1.
    crests: f32,
    _pad: f32,
    background: vec4<f32>,
    // Linear colours, and one over the size that looks strong.
    colours: array<vec4<f32>, 4>,
    // The cosine and the sine of the turns that each has made.
    turns: array<vec4<f32>, 4>,
}

@group(0) @binding(0) var<uniform> tones: Tones;
// The real parts of all cells and then the imaginary ones, for each part, for each tone.
@group(0) @binding(1) var<storage, read> values: array<f32>;
// A look in the lowest byte, a second one in the next, and how much of the cell has the second in the
// third.
@group(0) @binding(2) var<storage, read> cells: array<u32>;
// Linear colours and how much they cover.
@group(0) @binding(3) var<storage, read> looks: array<vec4<f32>>;

@vertex
fn corner(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

fn index(at: vec2<i32>) -> u32 {
    let inside = vec2<u32>(clamp(at, vec2(0), vec2<i32>(tones.size) - 1));
    return inside.x + tones.size.x * inside.y;
}

// Weights of Catmull and Rom for four values in a row.
fn weights(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return vec4(
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    );
}

// How bright the tones are at a place in cells.
fn shine_at(place: vec2<f32>) -> vec3<f32> {
    let low = floor(place - 0.5);
    let across = weights(place.x - 0.5 - low.x);
    let up = weights(place.y - 0.5 - low.y);
    let count = tones.size.x * tones.size.y;
    var colour = vec3(0.0);
    for (var k = 0u; k < tones.many; k++) {
        // The mean of the square, and the square right now.
        var mean = 0.0;
        var now = 0.0;
        for (var c = 0u; c < tones.parts; c++) {
            let first = 2u * (k * tones.parts + c) * count;
            var sum = vec2(0.0);
            for (var j = 0; j < 4; j++) {
                for (var i = 0; i < 4; i++) {
                    let at = first + index(vec2<i32>(low) + vec2(i - 1, j - 1));
                    sum += across[i] * up[j] * vec2(values[at], values[at + count]);
                }
            }
            let field = dot(sum, tones.turns[k].xy);
            mean += dot(sum, sum);
            // Only one of the two crests in each wave, or it would look half as long.
            now += select(0.0, field * field, field > 0.0 || c > 0u);
        }
        let own = tones.colours[k];
        let size = sqrt(mean) * own.w;
        let crest = now / max(mean, 1e-30);
        let bright = size * mix(1.0, 0.18 + 1.6 * crest * crest, tones.crests);
        colour += bright * own.rgb;
    }
    // More than a screen can show gets pale, but never another colour.
    let most = max(colour.r, max(colour.g, colour.b));
    let shown = colour / (1.0 + 0.8 * most);
    return shown + 0.25 * vec3(max(most - 1.0, 0.0) / (3.0 + most));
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
    let place = world / tones.spacing;
    if any(place < vec2(0.0)) || any(place >= vec2<f32>(tones.size)) {
        return tones.background.rgb;
    }
    var colour = tones.background.rgb;
    let thing = thing_at(place);
    if thing.colour.a > 0.0 {
        // Edges are as sharp as the pixels allow, and lie where a cell is half full.
        let sharp = clamp(0.7 * tones.spacing / tones.pixel, 1.0, 4.0);
        let inside = clamp((thing.colour.a - 0.5) * sharp + 0.5, 0.0, 1.0);
        let own = thing.colour.rgb / thing.colour.a;
        let cover = thing.cover / thing.colour.a;
        colour = mix(colour, own * cover, inside);
        let edge = 1.0 - abs(2.0 * inside - 1.0);
        colour += own * edge * 0.3;
    }
    // Light shines through things.
    return colour + shine_at(place);
}

@fragment
fn fill(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
    let from_middle = vec2(pixel.x, -pixel.y) * tones.pixel + vec2(-tones.half.x, tones.half.y);
    let world = tones.centre + from_middle;
    // More than one sample if a pixel covers more than a cell.
    let many = u32(clamp(ceil(tones.pixel / tones.spacing - 0.2), 1.0, 3.0));
    var sum = vec3(0.0);
    for (var i = 0u; i < many * many; i++) {
        let part = (vec2(f32(i % many), f32(i / many)) + 0.5) / f32(many) - 0.5;
        sum += picture_at(world + part * tones.pixel);
    }
    return vec4(sum / f32(many * many), 1.0);
}
