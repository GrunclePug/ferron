// Amplitudes on a grid: how strong they are as brightness, and their phase as a colour of the wheel.
// `flat_fill` looks straight at a flat grid, and `deep_fill` looks through one in space, where the wave
// is a glowing cloud.

struct Waves {
    // From the picture to the world.
    back: mat4x4<f32>,
    eye: vec3<f32>,
    spacing: f32,
    // The corner of the grid.
    corner: vec3<f32>,
    // A chance of 1 / this looks bright.
    bright: f32,
    size: vec3<u32>,
    // How many amplitudes each cell has. Their chances add up.
    parts: u32,
    picture: vec2<f32>,
    // How wide a pixel is in a flat world.
    pixel: f32,
    // How much a bright cloud hides for each unit of length.
    density: f32,
    background: vec3<f32>,
    // How far apart lines on the ground are, or 0.
    lines: f32,
    ground: vec3<f32>,
    // Added to all phases, in turns.
    turn: f32,
    // Where sheets across x are, and how many cells they have. The second one's come after those of
    // the first.
    sheets: vec2<f32>,
    // The power of the chance that brightness goes with.
    curve: f32,
    // The chance at the outermost skin, or 0 for no skins.
    skin: f32,
    sheet_cells: vec4<u32>,
    // Turns for each unit of length that are taken away from all phases.
    carrier: vec3<f32>,
    // The cloud ends at this z.
    cut: f32,
}

@group(0) @binding(0) var<uniform> waves: Waves;
@group(0) @binding(1) var<storage, read> wheel: array<vec4<f32>>;

@vertex
fn corner(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

// The colour of the phase at a place.
fn hue(value: vec2<f32>, at: vec3<f32>) -> vec3<f32> {
    let turns = atan2(value.y, value.x) / 6.2831853 + waves.turn - dot(waves.carrier, at);
    let place = fract(turns) * 256.0;
    let low = u32(place) & 255u;
    return mix(wheel[low].rgb, wheel[(low + 1u) & 255u].rgb, fract(place));
}

// How strong the light is for a chance.
fn strength(chance: f32) -> f32 {
    return pow(max(chance, 0.0) * waves.bright, waves.curve);
}

// Light of a colour that is this strong. Strong light gets white instead of clipped.
fn shine(colour: vec3<f32>, strong: f32) -> vec3<f32> {
    let much = strong / (1.0 + 0.4 * strong);
    return mix(colour, vec3(1.0), 0.6 * smoothstep(1.0, 8.0, strong)) * much;
}

// Flat.

@group(0) @binding(2) var<storage, read> values: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> ground: array<f32>;

// Weights of the four cells around a place that is `t` after the second (Catmull and Rom, 1974).
fn weights(t: f32) -> vec4<f32> {
    let a = t * t;
    let b = a * t;
    return 0.5 * vec4(-b + 2.0 * a - t, 3.0 * b - 5.0 * a + 2.0, -3.0 * b + 4.0 * a + t, b - a);
}

struct Here {
    values: array<vec2<f32>, 2>,
    ground: f32,
}

fn flat_at(at: vec2<f32>) -> Here {
    let place = (at - waves.corner.xy) / waves.spacing - 0.5;
    let low = floor(place);
    let across = weights(place.x - low.x);
    let up = weights(place.y - low.y);
    var here: Here;
    let size = vec2<i32>(waves.size.xy);
    let all = waves.size.x * waves.size.y;
    for (var j = 0; j < 4; j++) {
        for (var i = 0; i < 4; i++) {
            let cell = clamp(vec2<i32>(low) + vec2(i, j) - 1, vec2(0), size - 1);
            let index = u32(cell.y * size.x + cell.x);
            let weight = across[i] * up[j];
            here.values[0] += weight * values[index];
            if waves.parts > 1u {
                here.values[1] += weight * values[all + index];
            }
            here.ground += weight * ground[index];
        }
    }
    return here;
}

fn flat_colour(at: vec2<f32>) -> vec3<f32> {
    let from_corner = at - waves.corner.xy;
    let wide = vec2<f32>(waves.size.xy) * waves.spacing;
    if any(from_corner < vec2(0.0)) || any(from_corner > wide) {
        return waves.background;
    }
    let here = flat_at(at);
    // The ground fades out before the grid ends.
    let to_edge = min(from_corner, wide - from_corner);
    let edge = 0.06 * min(wide.x, wide.y);
    let solid = smoothstep(0.0, edge, min(to_edge.x, to_edge.y));
    var colour = mix(waves.background, waves.ground, solid * clamp(here.ground, 0.0, 1.0));
    if waves.lines > 0.0 && here.ground > 0.0 {
        // Lines where the ground is equally high, a pixel and a half wide.
        let e = waves.pixel;
        let slope = vec2(
            flat_at(at + vec2(e, 0.0)).ground - flat_at(at - vec2(e, 0.0)).ground,
            flat_at(at + vec2(0.0, e)).ground - flat_at(at - vec2(0.0, e)).ground,
        ) / (2.0 * waves.lines);
        let level = here.ground / waves.lines;
        let away = abs(level - round(level)) / max(length(slope), 1e-6);
        let line = clamp(1.25 - away, 0.0, 1.0) * f32(level > 0.5);
        colour += solid * line * 0.35 * waves.ground;
    }
    for (var i = 0u; i < waves.parts; i++) {
        let value = here.values[i];
        colour += shine(hue(value, vec3(at, 0.0)), strength(dot(value, value)));
    }
    return colour;
}

@fragment
fn flat_fill(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
    let from_middle = (pixel.xy - 0.5 * waves.picture) * vec2(1.0, -1.0) * waves.pixel;
    let at = waves.eye.xy + from_middle;
    // Several places in a pixel, or waves that are finer than pixels make patterns.
    let many = clamp(i32(ceil(waves.pixel / waves.spacing)), 1, 4);
    var sum = vec3(0.0);
    for (var j = 0; j < many; j++) {
        for (var i = 0; i < many; i++) {
            let within = (vec2(f32(i), f32(j)) + 0.5) / f32(many) - 0.5;
            sum += flat_colour(at + within * waves.pixel);
        }
    }
    return vec4(sum / f32(many * many), 1.0);
}

// In space.

@group(0) @binding(4) var first: texture_3d<f32>;
@group(0) @binding(5) var second: texture_3d<f32>;
@group(0) @binding(6) var smooth_sampler: sampler;
// Light and how much it hides, for each cell of both sheets.
@group(0) @binding(7) var<storage, read> sheets: array<vec4<f32>>;

fn sheet_cell(cell: vec2<i32>, size: vec2<i32>, start: u32) -> vec4<f32> {
    let inside = clamp(cell, vec2(0), size - 1);
    return sheets[start + u32(inside.y * size.x + inside.x)];
}

// What a sheet looks like at a place on it, from 0 to 1 along y and z.
fn sheet_at(number: u32, at: vec2<f32>) -> vec4<f32> {
    let start = select(0u, waves.sheet_cells.x * waves.sheet_cells.y, number == 1u);
    let cells = vec2<i32>(select(waves.sheet_cells.xy, waves.sheet_cells.zw, number == 1u));
    let place = at * vec2<f32>(cells) - 0.5;
    let low = vec2<i32>(floor(place));
    let t = fract(place);
    let a = mix(sheet_cell(low, cells, start), sheet_cell(low + vec2(1, 0), cells, start), t.x);
    let b = mix(
        sheet_cell(low + vec2(0, 1), cells, start),
        sheet_cell(low + vec2(1, 1), cells, start),
        t.x,
    );
    return mix(a, b, t.y);
}

fn jitter(pixel: vec2<f32>) -> f32 {
    // Jimenez 2014, so that steps don't show as rings.
    return fract(52.982919 * fract(dot(pixel, vec2(0.06711056, 0.00583715))));
}

const MOST_STEPS: u32 = 500u;
// The chance at a skin is this many times the one at the skin around it.
const SKINS: array<f32, 3> = array<f32, 3>(1.0, 8.0, 64.0);

// How the chance in space changes at a place, which is from 0 to 1.
fn slope(at: vec3<f32>) -> vec3<f32> {
    let cell = 1.0 / vec3<f32>(waves.size);
    var change: vec3<f32>;
    for (var axis = 0; axis < 3; axis++) {
        var off = vec3(0.0);
        off[axis] = cell[axis];
        change[axis] = textureSampleLevel(first, smooth_sampler, at + off, 0.0).b
            - textureSampleLevel(first, smooth_sampler, at - off, 0.0).b;
    }
    return change;
}

@fragment
fn deep_fill(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
    let on_screen = pixel.xy / waves.picture * vec2(2.0, -2.0) + vec2(-1.0, 1.0);
    let near = waves.back * vec4(on_screen, 1.0, 1.0);
    let along = normalize(near.xyz / near.w - waves.eye);
    let sky = waves.background * (1.0 + 0.6 * clamp(0.5 + on_screen.y * 0.5, 0.0, 1.0));

    let wide = vec3<f32>(waves.size) * waves.spacing;
    let from_corner = waves.eye - waves.corner;
    let inverse = 1.0 / select(along, vec3(1e-9), abs(along) < vec3(1e-9));
    let a = -from_corner * inverse;
    let room = vec3(wide.xy, min(wide.z, waves.cut - waves.corner.z));
    let b = (room - from_corner) * inverse;
    let lowest = min(a, b);
    let highest = max(a, b);
    let start = max(max(lowest.x, max(lowest.y, lowest.z)), 0.0);
    let end = min(highest.x, min(highest.y, highest.z));

    // Both sheets, the nearer one first.
    var order = array<u32, 2>(0u, 1u);
    let hits = (waves.sheets.xy - waves.eye.x) * inverse.x;
    if hits.y < hits.x {
        order = array<u32, 2>(1u, 0u);
    }
    var next = 0u;
    var colour = vec3(0.0);
    var clear = 1.0;
    let step = max(0.7 * waves.spacing, (end - start) / f32(MOST_STEPS));
    var far = start + step * jitter(pixel.xy);
    let inside = end > start;
    var before = 0.0;
    var earlier = 0.0;
    // How far apart the rays of two pixels are at a distance of 1.
    let beside = waves.back * vec4(on_screen + vec2(2.0 / waves.picture.x, 0.0), 1.0, 1.0);
    let apart = length(normalize(beside.xyz / beside.w - waves.eye) - along);
    loop {
        let done = !inside || far > end || clear < 0.01;
        // Sheets up to this place.
        while next < 2u {
            let number = order[next];
            let hit = hits[number];
            if hit > far && !done {
                break;
            }
            next += 1u;
            let at = (from_corner + along * hit).yz / wide.yz;
            let there = select(waves.sheet_cells.y, waves.sheet_cells.w, number == 1u) > 0u;
            if there && hit > 0.0 && all(at >= vec2(0.0)) && all(at <= vec2(1.0)) {
                let sheet = sheet_at(number, at);
                colour += clear * sheet.rgb;
                clear *= 1.0 - sheet.a;
            }
        }
        if done {
            break;
        }
        let at = (from_corner + along * far) / wide;
        let here = textureSampleLevel(first, smooth_sampler, at, 0.0);
        var strong = strength(here.b);
        let place = waves.eye + along * far;
        var light = shine(hue(here.rg, place), strong);
        if waves.parts > 1u {
            let other = textureSampleLevel(second, smooth_sampler, at, 0.0);
            light += shine(hue(other.rg, place), strength(other.b));
            strong += strength(other.b);
        }
        if strong > 1e-3 {
            let cover = 1.0 - exp(-waves.density * strong / (1.0 + strong) * step);
            // Weak light has the same colour, but hides less.
            colour += clear * cover * light / max(strong / (1.0 + strong), 1e-6);
            clear *= 1.0 - cover;
        }
        // Skins that the step went through, seen best from the side, as with a bubble.
        if waves.skin > 0.0 {
            for (var i = 0; i < 3; i++) {
                let level = waves.skin * SKINS[i];
                if (before < level) != (here.b < level) {
                    let part = (level - before) / (here.b - before);
                    let there = at - along * step * (1.0 - part) / wide;
                    let value = textureSampleLevel(first, smooth_sampler, there, 0.0).rg;
                    let out = slope(there);
                    let facing = abs(dot(out, along)) / max(length(out), 1e-20);
                    let edge = pow(1.0 - facing, 2.5);
                    let cover = 0.10 + 0.75 * edge;
                    let colour_here = hue(value, place - along * step * (1.0 - part));
                    colour += clear * cover * colour_here * (0.7 + 0.9 * edge);
                    clear *= 1.0 - cover;
                }
            }
            // The chance was highest one step ago. If the ray missed a skin by less than a pixel, the
            // skin's edge covers a part of the pixel.
            if before > earlier && before >= here.b && before < waves.skin * SKINS[2] {
                let bend = earlier - 2.0 * before + here.b;
                let peak = before - 0.125 * (here.b - earlier) * (here.b - earlier) / min(bend, -1e-20);
                let there = at - along * step / wide;
                let change = length(slope(there)) / (2.0 * waves.spacing);
                for (var i = 0; i < 3; i++) {
                    let level = waves.skin * SKINS[i];
                    let missed = (level - peak) / max(change * apart * far, 1e-20);
                    if before < level && missed < 1.0 {
                        let value = textureSampleLevel(first, smooth_sampler, there, 0.0).rg;
                        // Seen from the side, and through both sides of the skin.
                        let cover = 0.98 * min(1.0 - missed, 1.0);
                        colour += clear * cover * hue(value, place - along * step) * 1.6;
                        clear *= 1.0 - cover;
                    }
                }
            }
            earlier = before;
            before = here.b;
        }
        far += step;
    }
    // Light adds up along the way, so it is turned into what a screen can show.
    let sum = colour / (1.0 + 0.25 * max(colour.r, max(colour.g, colour.b)));
    return vec4(sum + clear * sky, 1.0);
}
