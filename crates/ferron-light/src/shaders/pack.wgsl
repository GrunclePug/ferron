// Brings a picture to the card: turns its pixels into the numbers that shaders need, makes the smaller ones for things
// that are far away, and packs them into blocks of 4x4 pixels (BC7, BC5 and BC4), if the card can read those.

struct Job {
    size: vec2<u32>,    // of the picture
    side: u32,          // of the square that is made or read
    recipe: u32,
    row: u32,           // words in a row of blocks
}

@group(0) @binding(0) var<uniform> job: Job;
@group(0) @binding(1) var<storage, read> pixels: array<u32>;
@group(0) @binding(2) var larger: texture_2d<f32>;
@group(0) @binding(3) var made: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<storage, read_write> blocks: array<u32>;

// As `Recipe`.
const COLOUR = 0u;
const SURFACE = 1u;
const SOLID = 2u;
const FILM = 3u;
const BUMPS = 4u;
const BRUSH = 5u;

fn from_srgb(v: vec3<f32>) -> vec3<f32> {
    return select(pow((v + 0.055) / 1.055, vec3(2.4)), v / 12.92, v <= vec3(0.04045));
}

fn to_srgb(v: vec3<f32>) -> vec3<f32> {
    return select(1.055 * pow(v, vec3(1.0 / 2.4)) - 0.055, v * 12.92, v <= vec3(0.0031308));
}

// What a pixel of the picture means, so that the mean of two is right.
fn meaning(x: i32, y: i32) -> vec4<f32> {
    let size = vec2<i32>(job.size);
    let at = (vec2(x, y) + size) % size;
    let p = unpack4x8unorm(pixels[u32(at.y) * job.size.x + u32(at.x)]);
    // 128 is nothing.
    let signed = (p.xyz * 255.0 - 128.0) / 127.0;
    switch job.recipe {
        case COLOUR: { return vec4(from_srgb(p.xyz), 1.0); }
        case SURFACE: { return vec4(p.y, p.z, 0.0, 1.0); }
        case SOLID, FILM: { return vec4(p.w, 0.0, 0.0, 1.0); }
        case BUMPS: { return vec4(signed, 1.0); }
        default: { return vec4(signed.xy, p.z, 1.0); }
    }
}

// The largest square. A picture of another size is read between its pixels.
@compute @workgroup_size(8, 8)
fn start(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= vec2(job.side)) {
        return;
    }
    let place = (vec2<f32>(id.xy) + 0.5) * vec2<f32>(job.size) / f32(job.side) - 0.5;
    let low = vec2<i32>(floor(place));
    let part = place - floor(place);
    var p = mix(
        mix(meaning(low.x, low.y), meaning(low.x + 1, low.y), part.x),
        mix(meaning(low.x, low.y + 1), meaning(low.x + 1, low.y + 1), part.x),
        part.y,
    );
    switch job.recipe {
        case COLOUR: { p = clamp(p.xyz * OF_COLOUR, vec4(0.0), vec4(1.0)); }
        // The square of how rough it is says how wide it spreads light, so that has to have the right mean.
        case SURFACE: { p.x *= p.x; }
        case BUMPS: {
            let long = length(p.xyz);
            p = vec4(select(vec3(0.0, 0.0, 1.0), p.xyz / long, long > 1e-6), 1.0);
        }
        case BRUSH: {
            let long = length(p.xy);
            p = vec4(select(vec2(0.0), p.xy / long, long > 1e-6) * p.z, 0.0, 1.0);
        }
        default: {}
    }
    textureStore(made, id.xy, p);
}

// Half as many pixels along each side.
@compute @workgroup_size(8, 8)
fn half(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= vec2(job.side)) {
        return;
    }
    let at = 2u * id.xy;
    let sum = textureLoad(larger, at, 0) + textureLoad(larger, at + vec2(1u, 0u), 0)
        + textureLoad(larger, at + vec2(0u, 1u), 0) + textureLoad(larger, at + vec2(1u, 1u), 0);
    textureStore(made, id.xy, 0.25 * sum);
}

// The pixels of a block, from 0 to 255 as the card stores them.
var<private> block: array<vec4<f32>, 16>;

fn read_block(id: vec2<u32>) {
    for (var i = 0u; i < 16u; i++) {
        let at = min(4u * id + vec2(i % 4u, i / 4u), vec2(job.side - 1u));
        block[i] = textureLoad(larger, at, 0);
    }
}

// The card turns three of the channels into light by itself. The last one stays as it is. It gets the band that the
// eye sees least.
fn read_colours(id: vec2<u32>) {
    read_block(id);
    for (var i = 0u; i < 16u; i++) {
        block[i] = 255.0 * vec4(to_srgb(block[i].yzw), block[i].x);
    }
}

fn read_pairs(id: vec2<u32>) {
    read_block(id);
    for (var i = 0u; i < 16u; i++) {
        var p = block[i].xy;
        if job.recipe == BUMPS {
            p = normalize(block[i].xyz + vec3(0.0, 0.0, 1e-6)).xy;
        }
        if job.recipe == SURFACE {
            p.x = sqrt(p.x);
        } else {
            p = 0.5 * p + 0.5;
        }
        block[i] = vec4(255.0 * p, 0.0, 0.0);
    }
}

fn read_singles(id: vec2<u32>) {
    read_block(id);
    for (var i = 0u; i < 16u; i++) {
        var p = block[i].x;
        if job.recipe == SURFACE {
            p = sqrt(p);
        }
        if job.recipe == BUMPS {
            // Normals that point in many directions have a short average. From far away, that is a rougher surface
            // (Toksvig 2005): this is how much is added to the square of its roughness, as the root.
            let long = clamp(length(block[i].xyz), 1e-3, 1.0);
            p = sqrt(min((1.0 - long) / long, 1.0));
        }
        block[i] = vec4(255.0 * p, 0.0, 0.0, 0.0);
    }
}

// Which pixels of a block belong to the second line, for 64 ways to part it: two ways in each number, with the first
// pixel in the lowest bit.
const PARTS = array<u32, 32>(
    0x8888ccccu, 0xecc8eeeeu, 0xfeecc880u, 0xec80fec8u, 0xffecc800u, 0xe800fe80u, 0xff00ffe8u, 0xf000fff0u,
    0x008ef710u, 0x08ce7100u, 0x7310008cu, 0x8cce3100u, 0x3110088cu, 0x366c6666u, 0x0ff017e8u, 0x399c718eu,
    0xf0f0aaaau, 0x33cc5a5au, 0x55aa3c3cu, 0xa55a9696u, 0x13c873ceu, 0x3bdc324cu, 0xc33c6996u, 0x06609966u,
    0x04e40272u, 0x27204e40u, 0x936cc936u, 0x639c39c6u, 0x9cc69336u, 0xe718817eu, 0x0fccccf0u, 0xee227744u,
);
// The pixel of the second line whose number is stored without its highest bit, in 4 bits for each way.
const FIRSTS = array<u32, 8>(
    0xffffffffu, 0xffffffffu, 0xf882282fu, 0x22882282u, 0xff8286ffu, 0x6ff22282u, 0x22ff8626u, 0xf22fffffu,
);

// BC7. All pixels of a block, or of one of its two parts, are on a line through the space of colours. We know three of
// its eight kinds: one line with 16 steps (6), one with 4 for three of the channels and another for the fourth (5), and
// two with 4 steps each (7). The others have no fourth channel or gain little.

struct Line {
    head: vec4<f32>,
    tail: vec4<f32>,
}

// How good the best kind so far is, and the block with it.
var<private> best_off: f32;
var<private> best: vec4<u32>;

var<private> word: array<u32, 4>;
var<private> cursor: u32;

fn put(value: u32, bits: u32) {
    let i = cursor >> 5u;
    let at = cursor & 31u;
    word[i] |= value << at;
    if at + bits > 32u {
        word[i + 1u] |= value >> (32u - at);
    }
    cursor += bits;
}

fn open(kind: u32) {
    word = array(0u, 0u, 0u, 0u);
    cursor = 0u;
    put(1u << kind, kind + 1u);
}

// The direction in which numbers differ most, from the sums of their products (the power method).
fn main_way(xx: vec4<f32>, xy: vec3<f32>, yz: vec3<f32>, turns: u32) -> vec4<f32> {
    // Columns: xx, yy, zz, ww are in `xx`, then xy, xz, xw and yz, yw, zw.
    let all = mat4x4(
        vec4(xx.x, xy.x, xy.y, xy.z),
        vec4(xy.x, xx.y, yz.x, yz.y),
        vec4(xy.y, yz.x, xx.z, yz.z),
        vec4(xy.z, yz.y, yz.z, xx.w),
    );
    var way = all[0];
    var most = xx.x;
    for (var i = 1u; i < 4u; i++) {
        if xx[i] > most {
            most = xx[i];
            way = all[i];
        }
    }
    for (var i = 0u; i < turns; i++) {
        way = all * (way / max(max(max(abs(way.x), abs(way.y)), max(abs(way.z), abs(way.w))), 1e-9));
    }
    let long = length(way);
    return select(vec4(0.5), way / long, long > 1e-9);
}

// The line through the pixels in `mask`, for the channels in `used`.
fn line_through(mask: u32, used: vec4<f32>) -> Line {
    var sum = vec4(0.0);
    var count = 0.0;
    for (var i = 0u; i < 16u; i++) {
        if (mask >> i & 1u) == 1u {
            sum += block[i] * used;
            count += 1.0;
        }
    }
    let mean = sum / count;
    var xx = vec4(0.0);
    var xy = vec3(0.0);
    var yz = vec3(0.0);
    for (var i = 0u; i < 16u; i++) {
        if (mask >> i & 1u) == 1u {
            let d = block[i] * used - mean;
            xx += d * d;
            xy += d.x * d.yzw;
            yz += d.yyz * d.zww;
        }
    }
    let way = main_way(xx, xy, yz, 6u);
    var low = 1e9;
    var high = -1e9;
    for (var i = 0u; i < 16u; i++) {
        if (mask >> i & 1u) == 1u {
            let at = dot(block[i] * used - mean, way);
            low = min(low, at);
            high = max(high, at);
        }
    }
    return Line(clamp(mean + low * way, vec4(0.0), vec4(255.0)), clamp(mean + high * way, vec4(0.0), vec4(255.0)));
}

// Between the ends: how far each step goes, of 64.
const FOUR = array(0.0, 21.0, 43.0, 64.0);
const SIXTEEN = array(0.0, 4.0, 9.0, 13.0, 17.0, 21.0, 26.0, 30.0, 34.0, 38.0, 43.0, 47.0, 51.0, 55.0, 60.0, 64.0);

fn step_at(i: u32, last: u32) -> f32 {
    if last == 15u {
        return SIXTEEN[i] / 64.0;
    }
    return FOUR[i] / 64.0;
}

// The best step for each pixel, in 2 of the numbers, 4 bits each.
var<private> steps: array<u32, 2>;

fn step_of(i: u32) -> u32 {
    return steps[i >> 3u] >> (4u * (i & 7u)) & 15u;
}

// Choose the steps. Returns the sum of the squares of what is off.
fn choose_steps(line: Line, mask: u32, used: vec4<f32>, last: u32) -> f32 {
    let along = (line.tail - line.head) * used;
    let scale = f32(last) / max(dot(along, along), 1e-9);
    var off = 0.0;
    for (var i = 0u; i < 16u; i++) {
        if (mask >> i & 1u) == 0u {
            continue;
        }
        let head = (block[i] - line.head) * used;
        let near = u32(clamp(dot(head, along) * scale + 0.5, 0.0, f32(last)));
        let rest = head - along * step_at(near, last);
        off += dot(rest, rest);
        let at = 4u * (i & 7u);
        steps[i >> 3u] = (steps[i >> 3u] & ~(15u << at)) | near << at;
    }
    return off;
}

// The ends that fit best to the chosen steps, by least squares.
fn better_line(line: Line, mask: u32, last: u32) -> Line {
    var aa = 0.0;
    var ab = 0.0;
    var bb = 0.0;
    var a = vec4(0.0);
    var b = vec4(0.0);
    for (var i = 0u; i < 16u; i++) {
        if (mask >> i & 1u) == 1u {
            let t = step_at(step_of(i), last);
            aa += (1.0 - t) * (1.0 - t);
            ab += (1.0 - t) * t;
            bb += t * t;
            a += (1.0 - t) * block[i];
            b += t * block[i];
        }
    }
    let size = aa * bb - ab * ab;
    if size < 1e-3 {
        return line;
    }
    return Line(
        clamp((a * bb - b * ab) / size, vec4(0.0), vec4(255.0)),
        clamp((b * aa - a * ab) / size, vec4(0.0), vec4(255.0)),
    );
}

// An end with 7 bits for each channel, and one more bit for all.
fn end_of_8(v: vec4<f32>) -> vec4<u32> {
    let even = clamp(round(v / 2.0), vec4(0.0), vec4(127.0));
    let odd = clamp(round((v - 1.0) / 2.0), vec4(0.0), vec4(127.0));
    let off_even = v - 2.0 * even;
    let off_odd = v - 2.0 * odd - 1.0;
    return select(vec4<u32>(2.0 * odd + 1.0), vec4<u32>(2.0 * even), dot(off_even, off_even) <= dot(off_odd, off_odd));
}

fn one_line() {
    var line = line_through(0xffffu, vec4(1.0));
    var least = 1e30;
    var ends: array<vec4<u32>, 2>;
    var kept: array<u32, 2>;
    for (var turn = 0u; turn < 3u; turn++) {
        let head = end_of_8(line.head);
        let tail = end_of_8(line.tail);
        let off = choose_steps(Line(vec4<f32>(head), vec4<f32>(tail)), 0xffffu, vec4(1.0), 15u);
        if off < least {
            least = off;
            ends = array(head, tail);
            kept = steps;
        }
        line = better_line(line, 0xffffu, 15u);
    }
    if least >= best_off {
        return;
    }
    // The highest bit of the first step isn't stored, so it has to be 0.
    if (kept[0] & 8u) != 0u {
        kept = array(~kept[0], ~kept[1]);
        ends = array(ends[1], ends[0]);
    }
    open(6u);
    for (var c = 0u; c < 4u; c++) {
        put(ends[0][c] >> 1u, 7u);
        put(ends[1][c] >> 1u, 7u);
    }
    put(ends[0].x & 1u, 1u);
    put(ends[1].x & 1u, 1u);
    put(kept[0] & 7u, 3u);
    put(kept[0] >> 4u, 28u);
    put(kept[1], 32u);
    best_off = least;
    best = vec4(word[0], word[1], word[2], word[3]);
}

// Steps of 2 bits, the first without its highest one.
fn put_steps(kept: array<u32, 2>, firsts: u32) {
    for (var i = 0u; i < 16u; i++) {
        let one = kept[i >> 3u] >> (4u * (i & 7u)) & 3u;
        put(one, select(2u, 1u, (firsts >> i & 1u) == 1u));
    }
}

// One channel on its own, the others on a line.
fn line_and_one(alone: u32) {
    var one = vec4(0.0);
    one[alone] = 1.0;
    let rest = 1.0 - one;
    var line = line_through(0xffffu, rest);
    var least = 1e30;
    var ends: array<vec4<u32>, 2>;
    var kept: array<u32, 2>;
    for (var turn = 0u; turn < 2u; turn++) {
        // 7 bits, and the first of them once more at the end.
        let head = vec4<u32>(clamp(round(line.head * 127.0 / 255.0), vec4(0.0), vec4(127.0)));
        let tail = vec4<u32>(clamp(round(line.tail * 127.0 / 255.0), vec4(0.0), vec4(127.0)));
        let real = Line(vec4<f32>(head << vec4(1u) | head >> vec4(6u)), vec4<f32>(tail << vec4(1u) | tail >> vec4(6u)));
        let off = choose_steps(real, 0xffffu, rest, 3u);
        if off < least {
            least = off;
            ends = array(head, tail);
            kept = steps;
        }
        line = better_line(line, 0xffffu, 3u);
    }
    if least >= best_off {
        return;
    }
    line = line_through(0xffffu, one);
    var least_one = 1e30;
    var ends_one: vec2<u32>;
    var kept_one: array<u32, 2>;
    for (var turn = 0u; turn < 2u; turn++) {
        let head = round(line.head);
        let tail = round(line.tail);
        let off = choose_steps(Line(head, tail), 0xffffu, one, 3u);
        if off < least_one {
            least_one = off;
            ends_one = vec2(u32(head[alone]), u32(tail[alone]));
            kept_one = steps;
        }
        line = better_line(line, 0xffffu, 3u);
    }
    if least + least_one >= best_off {
        return;
    }
    if (kept[0] & 2u) != 0u {
        kept = array(~kept[0], ~kept[1]);
        ends = array(ends[1], ends[0]);
    }
    if (kept_one[0] & 2u) != 0u {
        kept_one = array(~kept_one[0], ~kept_one[1]);
        ends_one = ends_one.yx;
    }
    open(5u);
    // The channel that stands alone trades places with the last one.
    put((alone + 1u) % 4u, 2u);
    for (var c = 0u; c < 3u; c++) {
        let head = select(c, 3u, c == alone);
        put(ends[0][head], 7u);
        put(ends[1][head], 7u);
    }
    put(ends_one.x, 8u);
    put(ends_one.y, 8u);
    put_steps(kept, 1u);
    put_steps(kept_one, 1u);
    best_off = least + least_one;
    best = vec4(word[0], word[1], word[2], word[3]);
}

// An end with 5 bits for each channel and one more bit for all, and what the card makes of that.
fn end_of_6(v: vec4<f32>) -> vec4<u32> {
    let six = v * 63.0 / 255.0;
    let even = clamp(round(six / 2.0), vec4(0.0), vec4(31.0));
    let odd = clamp(round((six - 1.0) / 2.0), vec4(0.0), vec4(31.0));
    let off_even = six - 2.0 * even;
    let off_odd = six - 2.0 * odd - 1.0;
    return select(vec4<u32>(2.0 * odd + 1.0), vec4<u32>(2.0 * even), dot(off_even, off_even) <= dot(off_odd, off_odd));
}

fn wide_end(six: vec4<u32>) -> vec4<f32> {
    return vec4<f32>(six << vec4(2u) | six >> vec4(4u));
}

fn parts_of(way: u32) -> u32 {
    return PARTS[way >> 1u] >> (16u * (way & 1u)) & 0xffffu;
}

// What is off if the pixels with these sums were on the best line without steps.
fn beside_line(count: f32, sum: vec4<f32>, xx: vec4<f32>, xy: vec3<f32>, yz: vec3<f32>) -> f32 {
    let mean = sum / count;
    let own = xx - sum * mean;
    let own_xy = xy - sum.x * mean.yzw;
    let own_yz = yz - sum.yyz * mean.zww;
    let way = main_way(own, own_xy, own_yz, 2u);
    let along = dot(own, way * way) + 2.0 * (dot(own_xy, way.x * way.yzw) + dot(own_yz, way.yyz * way.zww));
    return max(dot(own, vec4(1.0)) - along, 0.0);
}

fn two_lines() {
    // The way to part the block for which both lines fit best.
    var all = vec4(0.0);
    var all_xx = vec4(0.0);
    var all_xy = vec3(0.0);
    var all_yz = vec3(0.0);
    for (var i = 0u; i < 16u; i++) {
        let p = block[i];
        all += p;
        all_xx += p * p;
        all_xy += p.x * p.yzw;
        all_yz += p.yyz * p.zww;
    }
    var least = 1e30;
    var way = 0u;
    for (var one = 0u; one < 64u; one++) {
        let mask = parts_of(one);
        var sum = vec4(0.0);
        var xx = vec4(0.0);
        var xy = vec3(0.0);
        var yz = vec3(0.0);
        for (var i = 0u; i < 16u; i++) {
            let p = block[i] * f32(mask >> i & 1u);
            sum += p;
            xx += p * p;
            xy += p.x * p.yzw;
            yz += p.yyz * p.zww;
        }
        let count = f32(countOneBits(mask));
        let off = beside_line(count, sum, xx, xy, yz)
            + beside_line(16.0 - count, all - sum, all_xx - xx, all_xy - xy, all_yz - yz);
        if off < least {
            least = off;
            way = one;
        }
    }
    if least >= best_off {
        return;
    }
    let mask = parts_of(way);
    var ends: array<vec4<u32>, 4>;
    var kept: array<u32, 2>;
    var off_all = 0.0;
    for (var part = 0u; part < 2u; part++) {
        let own = select(~mask & 0xffffu, mask, part == 1u);
        var line = line_through(own, vec4(1.0));
        var least_part = 1e30;
        for (var turn = 0u; turn < 3u; turn++) {
            let head = end_of_6(line.head);
            let tail = end_of_6(line.tail);
            let off = choose_steps(Line(wide_end(head), wide_end(tail)), own, vec4(1.0), 3u);
            if off < least_part {
                least_part = off;
                ends[2u * part] = head;
                ends[2u * part + 1u] = tail;
                kept = steps;
            }
            line = better_line(line, own, 3u);
        }
        steps = kept;
        off_all += least_part;
    }
    if off_all >= best_off {
        return;
    }
    let first = FIRSTS[way >> 3u] >> (4u * (way & 7u)) & 15u;
    for (var part = 0u; part < 2u; part++) {
        let at = first * part;
        if (kept[at >> 3u] >> (4u * (at & 7u)) & 2u) != 0u {
            let own = select(~mask & 0xffffu, mask, part == 1u);
            for (var i = 0u; i < 16u; i++) {
                if (own >> i & 1u) == 1u {
                    kept[i >> 3u] ^= 3u << (4u * (i & 7u));
                }
            }
            let head = ends[2u * part];
            ends[2u * part] = ends[2u * part + 1u];
            ends[2u * part + 1u] = head;
        }
    }
    open(7u);
    put(way, 6u);
    for (var c = 0u; c < 4u; c++) {
        for (var i = 0u; i < 4u; i++) {
            put(ends[i][c] >> 1u, 5u);
        }
    }
    for (var i = 0u; i < 4u; i++) {
        put(ends[i].x & 1u, 1u);
    }
    put_steps(kept, 1u | 1u << first);
    best_off = off_all;
    best = vec4(word[0], word[1], word[2], word[3]);
}

// Less than this isn't worth more work: 16 pixels with four channels that are off by half a step of 255.
const GOOD = 16.0;

@compute @workgroup_size(4, 4)
fn colours(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(4u * id.xy >= vec2(job.side + 3u)) {
        return;
    }
    read_colours(id.xy);
    best_off = 1e30;
    one_line();
    if best_off > GOOD {
        two_lines();
    }
    for (var alone = 0u; alone < 4u; alone++) {
        if best_off <= GOOD {
            break;
        }
        line_and_one(alone);
    }
    let at = id.y * job.row + 4u * id.x;
    blocks[at] = best.x;
    blocks[at + 1u] = best.y;
    blocks[at + 2u] = best.z;
    blocks[at + 3u] = best.w;
}

// BC4: one channel with 8 steps from end to end, or 6 and also 0 and 255.

struct Single {
    off: f32,
    words: vec2<u32>,
}

fn single_with(ends: vec2<f32>, channel: u32) -> Single {
    let eight = ends.x > ends.y;
    let last = select(5.0, 7.0, eight);
    let along = ends.y - ends.x;
    let scale = select(last / along, 0.0, along == 0.0);
    var made = Single(0.0, vec2(u32(ends.x) | u32(ends.y) << 8u, 0u));
    for (var i = 0u; i < 16u; i++) {
        let v = block[i][channel];
        let near = clamp(round((v - ends.x) * scale), 0.0, last);
        var off = abs(v - ends.x - along * near / last);
        // The ends come first, then what is between them.
        var code = select(u32(near) + 1u, select(0u, 1u, near == last), near == 0.0 || near == last);
        if !eight {
            if v < off {
                off = v;
                code = 6u;
            }
            if 255.0 - v < off {
                off = 255.0 - v;
                code = 7u;
            }
        }
        made.off += off * off;
        let at = 16u + 3u * i;
        if at < 32u {
            made.words.x |= code << at;
            if at > 29u {
                made.words.y |= code >> (32u - at);
            }
        } else {
            made.words.y |= code << (at - 32u);
        }
    }
    return made;
}

// The ends that fit best to the steps of a block.
fn better_ends(ends: vec2<f32>, channel: u32) -> vec2<f32> {
    let along = ends.y - ends.x;
    if along == 0.0 {
        return ends;
    }
    var aa = 0.0;
    var ab = 0.0;
    var bb = 0.0;
    var a = 0.0;
    var b = 0.0;
    for (var i = 0u; i < 16u; i++) {
        let v = block[i][channel];
        let t = clamp(round((v - ends.x) / along * 7.0), 0.0, 7.0) / 7.0;
        aa += (1.0 - t) * (1.0 - t);
        ab += (1.0 - t) * t;
        bb += t * t;
        a += (1.0 - t) * v;
        b += t * v;
    }
    let size = aa * bb - ab * ab;
    if size < 1e-3 {
        return ends;
    }
    return clamp(vec2(a * bb - b * ab, b * aa - a * ab) / size, vec2(0.0), vec2(255.0));
}

fn single(channel: u32) -> vec2<u32> {
    var low = 255.0;
    var high = 0.0;
    // Without those that are 0 or 255.
    var low_inner = 255.0;
    var high_inner = 0.0;
    for (var i = 0u; i < 16u; i++) {
        let v = block[i][channel];
        low = min(low, v);
        high = max(high, v);
        if v > 0.5 && v < 254.5 {
            low_inner = min(low_inner, v);
            high_inner = max(high_inner, v);
        }
    }
    // Equal ends would choose the other kind.
    var made = single_with(vec2(max(ceil(high), floor(low) + 1.0), floor(low)), channel);
    if high >= 255.0 && low >= 255.0 {
        made = single_with(vec2(255.0, 254.0), channel);
    }
    var ends = vec2(high, low);
    for (var turn = 0u; turn < 3u; turn++) {
        if made.off <= 0.01 {
            break;
        }
        let whole = round(ends);
        if whole.x > whole.y {
            let other = single_with(whole, channel);
            if other.off < made.off {
                made = other;
            }
        }
        ends = better_ends(ends, channel);
    }
    if made.off > 0.01 && (low < 0.5 || high > 254.5) {
        let other = single_with(round(vec2(min(low_inner, high_inner), high_inner)), channel);
        if other.off < made.off {
            made = other;
        }
    }
    return made.words;
}

@compute @workgroup_size(4, 4)
fn pairs(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(4u * id.xy >= vec2(job.side + 3u)) {
        return;
    }
    read_pairs(id.xy);
    let at = id.y * job.row + 4u * id.x;
    let first = single(0u);
    let second = single(1u);
    blocks[at] = first.x;
    blocks[at + 1u] = first.y;
    blocks[at + 2u] = second.x;
    blocks[at + 3u] = second.y;
}

@compute @workgroup_size(4, 4)
fn singles(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(4u * id.xy >= vec2(job.side + 3u)) {
        return;
    }
    read_singles(id.xy);
    let at = id.y * job.row + 2u * id.x;
    let made = single(0u);
    blocks[at] = made.x;
    blocks[at + 1u] = made.y;
}

// The same without packing, with a row of pixels in `row` words.

@compute @workgroup_size(4, 4)
fn plain_colours(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(4u * id.xy >= vec2(job.side + 3u)) {
        return;
    }
    read_colours(id.xy);
    for (var i = 0u; i < 16u; i++) {
        blocks[(4u * id.y + i / 4u) * job.row + 4u * id.x + i % 4u] = pack4x8unorm(block[i] / 255.0);
    }
}

@compute @workgroup_size(4, 4)
fn plain_pairs(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(4u * id.xy >= vec2(job.side + 3u)) {
        return;
    }
    read_pairs(id.xy);
    for (var i = 0u; i < 8u; i++) {
        let two = vec4(block[2u * i].xy, block[2u * i + 1u].xy);
        blocks[(4u * id.y + i / 2u) * job.row + 2u * id.x + i % 2u] = pack4x8unorm(two / 255.0);
    }
}

@compute @workgroup_size(4, 4)
fn plain_singles(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(4u * id.xy >= vec2(job.side + 3u)) {
        return;
    }
    read_singles(id.xy);
    for (var i = 0u; i < 4u; i++) {
        let four = vec4(block[4u * i].x, block[4u * i + 1u].x, block[4u * i + 2u].x, block[4u * i + 3u].x);
        blocks[(4u * id.y + i) * job.row + id.x] = pack4x8unorm(four / 255.0);
    }
}
