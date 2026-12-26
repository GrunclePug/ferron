// What both shaders of PET know about bodies, crystals and pairs. Before this comes `ferron_gpu::RANDOM`.

struct Body {
    x: vec4<f32>,       // rows of the matrix from space to the plain shape
    y: vec4<f32>,
    z: vec4<f32>,
    center: vec3<f32>,
    reach: f32,         // nothing of it is further from there
    shape: u32,
    matter: u32,
    _pad: vec2<u32>,
}

// Crystals touch each other in flat modules, and between these is nothing.
struct Ring {
    modules: vec2<u32>,     // on a circle, and circles
    crystals: vec2<u32>,    // in each module, around and along z
    size: vec3<f32>,        // of a crystal: across, along z and deep
    is_flat: u32,
    half_module: vec2<f32>,
    radius: f32,            // from the axis to the near sides of the modules
    outside: f32,           // no crystal is further from it
    half_long: f32,         // half of the length of the ring
    pitch: f32,             // from a circle of modules to the next
    // Shares of scattered pairs are counted in bins of lines: how wide and how long the bins go.
    line_wide: f32,
    line_long: f32,
}

struct Seen {
    a: u32,
    b: u32,
    late: f32,          // how much later a was hit than b [ns]
    part: u32,          // one of 8, by the number of the decay
    turned: bool,
}

const BALL = 0u;
const BLOCK = 1u;
const LIGHT = 0.299792458;
const TAU = 6.283185307;

// Times are kept in steps of this, from the middle of 16 bits.
const TICK = 8.0 / 65536.0;

// Bins of lines: how far they pass the axis, their angle, how far along them it was, and z.
const LINE_BINS = vec4<u32>(32u, 12u, 24u, 20u);

fn pack(seen: Seen) -> vec2<u32> {
    let ticks = u32(clamp(seen.late / TICK + 32768.5, 0.0, 65535.0));
    return vec2(
        seen.a | ((ticks & 0xFFFu) << 20u),
        seen.b | ((ticks >> 12u) << 20u) | (seen.part << 24u) | (u32(seen.turned) << 27u),
    );
}

fn unpack(words: vec2<u32>) -> Seen {
    let ticks = (words.x >> 20u) | (((words.y >> 20u) & 15u) << 12u);
    return Seen(words.x & 0xFFFFFu, words.y & 0xFFFFFu, (f32(ticks) - 32768.0) * TICK,
        (words.y >> 24u) & 7u, ((words.y >> 27u) & 1u) == 1u);
}

// Where a line is within a distance of 1 from the middle. The first is larger if it never is.
fn round_part(start: vec3<f32>, along: vec3<f32>) -> vec2<f32> {
    let a = dot(along, along);
    if a < 1e-30 {
        return select(vec2(1.0, -1.0), vec2(-1e30, 1e30), dot(start, start) <= 1.0);
    }
    let middle = -dot(start, along) / a;
    let off = start + middle * along;
    let d = (1.0 - dot(off, off)) / a;
    if d < 0.0 {
        return vec2(1.0, -1.0);
    }
    let half = sqrt(d);
    return vec2(middle - half, middle + half);
}

fn span_of(body: Body, start: vec3<f32>, along: vec3<f32>) -> vec2<f32> {
    let place = vec4(start, 1.0);
    let p = vec3(dot(body.x, place), dot(body.y, place), dot(body.z, place));
    let d = vec3(dot(body.x.xyz, along), dot(body.y.xyz, along), dot(body.z.xyz, along));
    if body.shape == BALL {
        return round_part(p, d);
    }
    let slope = 1.0 / select(d, vec3(1e-30), abs(d) < vec3(1e-30));
    let a = (-1.0 - p) * slope;
    let b = (1.0 - p) * slope;
    let low = min(a, b);
    let high = max(a, b);
    var span = vec2(max(low.x, low.y), min(high.x, high.y));
    if body.shape != BLOCK {
        span = round_part(vec3(p.xy, 0.0), vec3(d.xy, 0.0));
    }
    return vec2(max(span.x, low.z), min(span.y, high.z));
}

// Where a module looks from: outward and across.
fn module_ways(ring: Ring, number: u32) -> vec4<f32> {
    let angle = TAU * (f32(number) + 0.5) / f32(ring.modules.x);
    return vec4(cos(angle), sin(angle), -sin(angle), cos(angle));
}

// A place in a crystal: across from -1 to 1, along z from -1 to 1, and how deep.
fn in_crystal(ring: Ring, crystal: u32, place: vec2<f32>, deep: f32) -> vec3<f32> {
    let around = ring.modules.x * ring.crystals.x;
    let at = vec2(crystal % around, crystal / around);
    let ways = module_ways(ring, at.x / ring.crystals.x);
    let own = (vec2<f32>(at % ring.crystals) + 0.5 + 0.5 * place) * ring.size.xy - ring.half_module;
    let z = (f32(at.y / ring.crystals.y) + 0.5) * ring.pitch - ring.half_long + own.y;
    return vec3(ways.xy * (ring.radius + deep) + ways.zw * own.x, select(z, 0.0, ring.is_flat == 1u));
}

const NO_CRYSTAL = 0xFFFFFFFFu;

// The crystal at a place.
fn crystal_at(ring: Ring, place: vec3<f32>) -> u32 {
    let turn = atan2(place.y, place.x) / TAU;
    let own_module = min(u32(fract(turn + 1.0) * f32(ring.modules.x)), ring.modules.x - 1u);
    let ways = module_ways(ring, own_module);
    let deep = dot(ways.xy, place.xy) - ring.radius;
    let high = clamp((place.z + ring.half_long) / ring.pitch, 0.0, f32(ring.modules.y) - 0.001);
    let up = select((fract(high) - 0.5) * ring.pitch, 0.0, ring.is_flat == 1u);
    let off = vec2(dot(ways.zw, place.xy), up);
    if deep < 0.0 || deep > ring.size.z || any(abs(off) > ring.half_module) {
        return NO_CRYSTAL;
    }
    let own = min(vec2<u32>((off + ring.half_module) / ring.size.xy), ring.crystals - 1u);
    let at = vec2(own_module, u32(high)) * ring.crystals + own;
    return at.y * ring.modules.x * ring.crystals.x + at.x;
}

// The bin of a pair, in whole bins from the first, or -1 in one direction if it is outside of all.
fn line_bin(ring: Ring, seen: Seen) -> vec4<i32> {
    let a = in_crystal(ring, seen.a, vec2(0.0), 0.35 * ring.size.z);
    let b = in_crystal(ring, seen.b, vec2(0.0), 0.35 * ring.size.z);
    let middle = 0.5 * (a + b);
    var way = normalize(b.xy - a.xy);
    var along = 0.5 * LIGHT * seen.late;
    if way.y < 0.0 || (way.y == 0.0 && way.x < 0.0) {
        way = -way;
        along = -along;
    }
    let off = middle.x * way.y - middle.y * way.x;
    let turn = clamp(atan2(way.y, way.x) / (0.5 * TAU), 0.0, 0.99999);
    let place = vec4(
        0.5 + 0.5 * off / ring.line_wide,
        turn,
        0.5 + 0.5 * along / ring.line_long,
        0.5 + 0.5 * middle.z / ring.half_long,
    );
    if any(place < vec4(0.0)) || any(place >= vec4(1.0)) {
        return vec4(-1);
    }
    return vec4<i32>(place * vec4<f32>(LINE_BINS));
}

fn bin_number(bin: vec4<u32>) -> u32 {
    return ((bin.w * LINE_BINS.z + bin.z) * LINE_BINS.y + bin.y) * LINE_BINS.x + bin.x;
}
