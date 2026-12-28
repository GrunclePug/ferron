// Diffraction at the opening of the camera, applied to the light of one pass. `volume/optics/opening.rs`
// says how it works, and has the same formulas in f64.

alias Light = vec4<f32>;

const MOST_BLADES: u32 = 12u;
// A dispatch can't have more groups than this along each side.
const GROUPS: u32 = 1024u;
const PI: f32 = 3.14159265;

struct Opening {
    // From light at the four wavelengths to X, Y and Z.
    to_x: Light,
    to_y: Light,
    to_z: Light,
    // Phase from the middle to a corner for each unit of the direction.
    waves: Light,
    // Half of the width and of the height of the picture, one unit ahead.
    edge: vec2<f32>,
    size: vec2<u32>,
    // 0 if it is round.
    blades: u32,
    // Length of a blade and its distance from the middle, and the area, if the corners are one unit away.
    long: f32,
    far: f32,
    area: f32,
    seed: u32,
    pass_number: u32,
    normals: array<vec4<f32>, MOST_BLADES>,
}

@group(0) @binding(0) var<uniform> opening: Opening;
// Sums of the squares of the brightness, see `BLOCK`.
@group(0) @binding(1) var<storage, read_write> sums: array<f32>;
// The film, and the light of this pass behind it.
@group(0) @binding(2) var<storage, read_write> film: array<vec4<f32>>;

// How many bright pixels each pixel looks at, and how many that send much of their light here.
const BRIGHT: u32 = 8u;
const NEAR: u32 = 4u;
// The chances for `NEAR`: part of those that go in all directions alike, and their radius. The rest goes
// along the spikes.
const ROUND: f32 = 0.5;
const ROUND_WIDTH: f32 = 1.3;

var<private> random_key: vec2<u32>;
var<private> random_count: u32;

fn random() -> vec2<f32> {
    random_count++;
    return fraction(random_at(random_key, vec2(opening.pass_number, random_count)));
}

fn light_at(pixel: u32) -> Light {
    let both = bitcast<vec4<u32>>(film[opening.size.x * opening.size.y + pixel / 2u]);
    let words = select(both.zw, both.xy, (pixel & 1u) == 0u);
    let roots = Light(unpack2x16float(words.x), unpack2x16float(words.y));
    return roots * roots;
}

// By this, pixels are chosen.
fn brightness(light: Light) -> f32 {
    let seen = dot(light, opening.to_y);
    return seen * seen;
}

// The numbers of a level lie in blocks of this many, and each one is the sum of its block up to there. The
// first level has the pixels in tiles of 8 by 8, and the next one the root of the sum of each tile. So a
// lamp that is far away gets a part of the choices too, and not only the one that covers most pixels. Above
// that, each level has the sum of each block of the one below.
const BLOCK: u32 = 64u;
const LEVELS: u32 = 4u;

fn tiles() -> vec2<u32> {
    return (opening.size + 7u) / 8u;
}

fn count_in(level: u32) -> u32 {
    let across = tiles();
    var count = across.x * across.y * BLOCK;
    for (var i = 0u; i < level; i++) {
        count = (count + BLOCK - 1u) / BLOCK;
    }
    return count;
}

// Which pixel a number of the first level is, and which number a pixel has.
fn place_of(number: u32) -> vec2<u32> {
    let tile = number / BLOCK;
    let within = number % BLOCK;
    let across = tiles().x;
    return 8u * vec2(tile % across, tile / across) + vec2(within % 8u, within / 8u);
}

fn number_of(place: vec2<u32>) -> u32 {
    let tile = place / 8u;
    let within = place % 8u;
    return (tile.y * tiles().x + tile.x) * BLOCK + within.y * 8u + within.x;
}

fn start_of(level: u32) -> u32 {
    var start = 0u;
    for (var i = 0u; i < level; i++) {
        start += count_in(i);
    }
    return start;
}

@compute @workgroup_size(64)
fn sum_pixels(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) index: u32) {
    let first = ((group.y * GROUPS + group.x) * 64u + index) * BLOCK;
    if first >= count_in(0u) {
        return;
    }
    var sum = 0.0;
    for (var i = first; i < first + BLOCK; i++) {
        let place = place_of(i);
        if all(place < opening.size) {
            sum += brightness(light_at(place.y * opening.size.x + place.x));
        }
        sums[i] = sum;
    }
}

fn sum_blocks(level: u32, block: u32) {
    let below = start_of(level - 1u);
    let last = count_in(level - 1u) - 1u;
    let start = start_of(level);
    let count = count_in(level);
    var sum = 0.0;
    for (var i = block * BLOCK; i < min((block + 1u) * BLOCK, count); i++) {
        let whole = sums[below + min(i * BLOCK + BLOCK - 1u, last)];
        sum += select(whole, sqrt(whole), level == 1u);
        sums[start + i] = sum;
    }
}

@compute @workgroup_size(64)
fn sum_second(@builtin(global_invocation_id) id: vec3<u32>) {
    sum_blocks(1u, id.x);
}

@compute @workgroup_size(64)
fn sum_third(@builtin(global_invocation_id) id: vec3<u32>) {
    sum_blocks(2u, id.x);
}

@compute @workgroup_size(64)
fn sum_fourth(@builtin(global_invocation_id) id: vec3<u32>) {
    sum_blocks(3u, id.x);
}

// A pixel by its part of the light in its tile, and the tile by its part of all. The looks of a pixel divide
// the tiles among them, so that each lamp gets its share.
fn find_bright(look: u32) -> vec2<u32> {
    let chances = random();
    var chance = (f32(look) + chances.x) / f32(BRIGHT);
    var block = 0u;
    for (var up = 0u; up < LEVELS; up++) {
        let level = LEVELS - 1u - up;
        let start = start_of(level);
        let first = block * BLOCK;
        var low = first;
        var high = min(low + BLOCK, count_in(level)) - 1u;
        chance = select(chance, chances.y, level == 0u);
        let wanted = chance * sums[start + high];
        // The first one that is larger.
        for (var round = 0u; round < 32u && low < high; round++) {
            let middle = (low + high) / 2u;
            if sums[start + middle] > wanted {
                high = middle;
            } else {
                low = middle + 1u;
            }
        }
        block = low;
        // What is left of the chance is as good as a new one.
        var before = 0.0;
        if low > first {
            before = sums[start + low - 1u];
        }
        chance = clamp((wanted - before) / max(sums[start + low] - before, 1e-30), 0.0, 1.0);
    }
    return place_of(block);
}

// The direction through a place in the picture in pixels, along its right and its upper edge.
fn direction_at(place: vec2<f32>) -> vec2<f32> {
    let on_plane = (place / vec2<f32>(opening.size) * 2.0 - 1.0) * vec2(opening.edge.x, -opening.edge.y);
    return on_plane / sqrt(1.0 + dot(on_plane, on_plane));
}

// J1(x) / x, by the polynomials 9.4.4 and 9.4.6 of Abramowitz and Stegun (1964).
fn bessel(x: f32) -> f32 {
    if x < 3.0 {
        let t = x * x / 9.0;
        return 0.5 + t * (-0.56249985 + t * (0.21093573 + t * (-0.03954289
            + t * (0.00443319 + t * (-0.00031761 + t * 0.00001109)))));
    }
    let t = 3.0 / x;
    let size = 0.79788456 + t * (0.00000156 + t * (0.01659667 + t * (0.00017105
        + t * (-0.00249511 + t * (0.00113653 - t * 0.00020033)))));
    let angle = x - 2.35619449 + t * (0.12499612 + t * (0.0000565 + t * (-0.00637879
        + t * (0.00074348 + t * (0.00079824 - t * 0.00029166)))));
    return size * cos(angle) / (x * sqrt(x));
}

// How much of the light has its fringes smoothed out, at a distance from the middle of the pattern. If
// several fringes lie within a pixel, single places in it would only make noise, with a colour for each
// wavelength. Close to the middle there is no such mean.
fn smoothed(far: Light) -> Light {
    let pixel = 2.0 * opening.edge.y / f32(opening.size.y);
    return smoothstep(Light(4.0), Light(7.0), opening.waves * pixel)
        * smoothstep(Light(64.0), Light(400.0), far);
}

// Part of the light at each wavelength that goes in a direction this far away.
fn pattern(apart: vec2<f32>) -> Light {
    let squares = opening.waves * opening.waves;
    let far = dot(apart, apart) * squares;
    if opening.blades == 0u {
        let x = sqrt(far);
        let part = Light(bessel(x.x), bessel(x.y), bessel(x.z), bessel(x.w));
        let away = max(x, Light(1.0));
        return squares / PI * mix(part * part, 1.0 / (PI * away * away * away), smoothed(far));
    }
    var re = Light(0.0);
    var im = Light(0.0);
    // The mean over the fringes is what the blades send without knowing of each other.
    var alone = Light(0.0);
    for (var blade = 0u; blade < opening.blades; blade++) {
        let normal = opening.normals[blade].xy;
        let across = dot(normal, apart) * opening.waves;
        let along = 0.5 * opening.long * dot(vec2(-normal.y, normal.x), apart) * opening.waves;
        let part = across * select(sin(along) / along, Light(1.0), abs(along) < Light(1e-3));
        re += part * sin(opening.far * across);
        im += part * cos(opening.far * across);
        alone += part * part;
    }
    let field = opening.long / far;
    let light = mix(re * re + im * im, alone, smoothed(far));
    let power = field * field * light / (4.0 * PI * PI * opening.area);
    return squares * select(power, Light(opening.area / (4.0 * PI * PI)), far < Light(1e-6));
}

// Widths of the chances along a spike and across it.
fn spike() -> vec2<f32> {
    let along = opening.long * f32(opening.blades) / (2.0 * opening.area * (1.0 - ROUND));
    return vec2(along, 2.0 / opening.long);
}

// How likely `go_near` goes this far, for each unit of the direction.
fn chance_near(apart: vec2<f32>) -> f32 {
    let squares = opening.waves * opening.waves;
    let far = 1.0 + dot(apart, apart) * squares / (ROUND_WIDTH * ROUND_WIDTH);
    let round = 1.0 / (2.0 * PI * ROUND_WIDTH * ROUND_WIDTH * far * sqrt(far));
    if opening.blades == 0u {
        return 0.25 * dot(squares, round);
    }
    let wide = spike();
    var spikes = Light(0.0);
    for (var blade = 0u; blade < opening.blades; blade++) {
        let normal = opening.normals[blade].xy;
        let across = dot(normal, apart) * opening.waves / wide.x;
        let along = dot(vec2(-normal.y, normal.x), apart) * opening.waves / wide.y;
        spikes += 1.0 / ((1.0 + across * across) * (1.0 + along * along));
    }
    spikes /= PI * PI * wide.x * wide.y * f32(opening.blades);
    return 0.25 * dot(squares, mix(spikes, round, ROUND));
}

// Somewhere that sends much of its light here, for one of the four wavelengths.
fn go_near() -> vec2<f32> {
    let pick = random();
    let chance = random();
    let waves = opening.waves[min(u32(pick.x * 4.0), 3u)];
    if opening.blades == 0u || pick.y < ROUND {
        let left = 1.0 - chance.x;
        let far = ROUND_WIDTH * sqrt(max(1.0 / (left * left) - 1.0, 0.0));
        let turn = 2.0 * PI * chance.y;
        return far / waves * vec2(cos(turn), sin(turn));
    }
    let blade = min(u32((pick.y - ROUND) / (1.0 - ROUND) * f32(opening.blades)), opening.blades - 1u);
    let normal = opening.normals[blade].xy;
    let way = spike() * tan(PI * (chance - 0.5)) / waves;
    return way.x * normal + way.y * vec2(-normal.y, normal.x);
}

// What comes from a place in the picture more than it would if it were as bright as here.
fn difference(own: Light, here: vec2<f32>, place: vec2<u32>, there: vec2<f32>, total: f32) -> Light {
    let light = light_at(place.y * opening.size.x + place.x);
    let apart = there - here;
    // Directions that a pixel takes there.
    let cosine = 1.0 - dot(there, there);
    let size = vec2<f32>(opening.size);
    let room = 4.0 * opening.edge.x * opening.edge.y / (size.x * size.y) * cosine * cosine;
    let tile = sums[number_of(place) | (BLOCK - 1u)];
    let bright = select(0.0, brightness(light) / (sqrt(tile) * total * room), tile > 0.0);
    let chance = f32(BRIGHT) * bright + f32(NEAR) * chance_near(apart);
    return (light - own) * pattern(apart) / chance;
}

@compute @workgroup_size(8, 8)
fn spread(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = opening.size;
    if any(id.xy >= size) {
        return;
    }
    let pixel = id.y * size.x + id.x;
    random_key = vec2(opening.seed ^ 0x5bd1e995u, pixel);
    random_count = 0u;
    let own = light_at(pixel);
    let here = direction_at(vec2<f32>(id.xy) + random());
    let total = sums[start_of(LEVELS - 1u) + count_in(LEVELS - 1u) - 1u];
    var sum = Light(0.0);
    for (var i = 0u; i < BRIGHT && total > 0.0; i++) {
        let place = find_bright(i);
        sum += difference(own, here, place, direction_at(vec2<f32>(place) + random()), total);
    }
    for (var i = 0u; i < NEAR; i++) {
        let there = here + go_near();
        let ahead = 1.0 - dot(there, there);
        if ahead <= 0.0 {
            continue;
        }
        let at = there / (sqrt(ahead) * opening.edge);
        if any(abs(at) >= vec2(1.0)) {
            continue;
        }
        let place = min(vec2<u32>((at * vec2(0.5, -0.5) + 0.5) * vec2<f32>(size)), size - 1u);
        sum += difference(own, here, place, there, total);
    }
    film[pixel] += vec4(dot(sum, opening.to_x), dot(sum, opening.to_y), dot(sum, opening.to_z), 0.0);
}
