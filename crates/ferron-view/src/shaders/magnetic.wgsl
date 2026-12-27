// Magnetised gas: a number as a colour, and the lines of the field, in a box or around a black hole.

struct Magnetic {
    // From the picture to the world and the other way.
    back: mat4x4<f32>,
    forth: mat4x4<f32>,
    eye: vec3<f32>,
    // How much the strongest values cover: for a unit of length in a box, and around a hole for a
    // length of a third of the radius.
    fog: f32,
    // A flat picture has -1 to 1 along both axes: the middle, and half its size.
    middle: vec2<f32>,
    half: vec2<f32>,
    size: vec3<f32>,
    // 0: a box. 1: a ball around a hole.
    kind: u32,
    cells: vec3<u32>,
    // Of a flat picture. 0: across the last axis of a box. 1: through the axis of a ball. 2: across
    // it.
    cut: u32,
    // Where a ball begins and ends, how much closer its cells are in the middle, and the radius of
    // the horizon.
    inner: f32,
    outer: f32,
    squeeze: f32,
    hole: f32,
    // The numbers at both ends of the map, or their logarithms.
    range: vec2<f32>,
    logarithms: u32,
    // Arrows as long as this are the strongest that can be told apart.
    strongest: f32,
    background: vec3<f32>,
    // How strong streaks are.
    streaks: f32,
    // How far they have moved, and the side of a pixel in a flat world.
    phase: f32,
    pixel: f32,
    // The width of threads in pixels.
    width: f32,
    unused: f32,
    picture: vec2<f32>,
    // Where the cut is: from 0 to 1 along the last axis, or an angle around the hole.
    place: f32,
    // The length of a part of a thread, or for each radius.
    part: f32,
    // Of weak and strong threads.
    weak: vec4<f32>,
    strong: vec4<f32>,
}

@group(0) @binding(0) var<uniform> magnetic: Magnetic;
// Four numbers for each cell: the one to show, and the parts of an arrow. Around a hole they are
// along the radius, along θ, and around.
@group(0) @binding(1) var<storage, read> values: array<vec4<f32>>;
@group(0) @binding(2) var loaded: texture_storage_3d<rgba16float, write>;
// The number from 0 to 1 along the map, and the arrow in the world, 1 long where it is strongest.
@group(0) @binding(3) var field: texture_3d<f32>;
@group(0) @binding(4) var smooth_edge: sampler;
@group(0) @binding(5) var<storage, read> map: array<vec4<f32>, 256>;
@group(0) @binding(6) var<storage, read> seeds: array<vec4<f32>>;
// Places on threads, and how strong the field is there.
@group(0) @binding(7) var<storage, read_write> traced: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> threads: array<vec4<f32>>;

const PI = 3.1415927;

// θ of a place from 0 to 1 along the second axis of a ball.
fn theta_of(y: f32) -> f32 {
    return PI * y + 0.5 * magnetic.squeeze * sin(2.0 * PI * y);
}

// A part along the radius, along θ and around, in the world, whose y is the axis of the hole.
fn turned(v: vec3<f32>, theta: f32, phi: f32) -> vec3<f32> {
    let out = v.x * sin(theta) + v.y * cos(theta);
    let up = v.x * cos(theta) - v.y * sin(theta);
    return vec3(out * cos(phi) - v.z * sin(phi), up, -out * sin(phi) - v.z * cos(phi));
}

@compute @workgroup_size(4, 4, 4)
fn load(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= magnetic.cells) {
        return;
    }
    let all = values[(id.z * magnetic.cells.y + id.y) * magnetic.cells.x + id.x];
    var value = all.x;
    if magnetic.logarithms == 1u {
        value = log2(max(value, 1e-30)) / log2(10.0);
    }
    value = clamp((value - magnetic.range.x) / (magnetic.range.y - magnetic.range.x), 0.0, 1.0);
    var arrow = all.yzw / magnetic.strongest;
    if magnetic.kind == 1u {
        let part = (vec3<f32>(id) + 0.5) / vec3<f32>(magnetic.cells);
        // With one cell around the axis, arrows are turned when they are read.
        let phi = select(2.0 * PI * part.z, 0.0, magnetic.cells.z == 1u);
        arrow = turned(arrow, theta_of(part.y), phi);
    }
    textureStore(loaded, id, vec4(value, arrow));
}

struct Spot {
    // From 0 to 1 along all axes of the grid.
    part: vec3<f32>,
    inside: bool,
    // The angle around a hole.
    phi: f32,
}

fn spot_of(at: vec3<f32>) -> Spot {
    if magnetic.kind == 0u {
        let part = at / magnetic.size;
        return Spot(part, all(part >= vec3(0.0)) && all(part <= vec3(1.0)), 0.0);
    }
    let r = max(length(at), 1e-6);
    let theta = acos(clamp(at.y / r, -1.0, 1.0));
    // The other way of `theta_of`, by Newton's method.
    var y = theta / PI;
    for (var n = 0; n < 4; n++) {
        y -= (theta_of(y) - theta) / (PI + PI * magnetic.squeeze * cos(2.0 * PI * y));
    }
    let phi = atan2(-at.z, at.x);
    let along = log(r / magnetic.inner) / log(magnetic.outer / magnetic.inner);
    return Spot(vec3(along, y, fract(phi / (2.0 * PI))), along >= 0.0 && along <= 1.0, phi);
}

fn arrow_in(spot: Spot, read: vec4<f32>) -> vec3<f32> {
    let v = read.yzw;
    if magnetic.kind == 0u || magnetic.cells.z > 1u {
        return v;
    }
    let s = sin(spot.phi);
    let c = cos(spot.phi);
    return vec3(v.x * c + v.z * s, v.y, v.z * c - v.x * s);
}

fn read_at(part: vec3<f32>) -> vec4<f32> {
    return textureSampleLevel(field, smooth_edge, part, 0.0);
}

fn arrow_at(at: vec3<f32>) -> vec3<f32> {
    let spot = spot_of(at);
    if !spot.inside {
        return vec3(0.0);
    }
    return arrow_in(spot, read_at(spot.part));
}

fn colour_of(value: f32) -> vec3<f32> {
    let part = clamp(value, 0.0, 1.0) * 255.0;
    let low = u32(min(part, 254.0));
    return mix(map[low].rgb, map[low + 1u].rgb, part - f32(low));
}

// Flat pictures.

struct Corner {
    @builtin(position) clip: vec4<f32>,
    @location(0) at: vec2<f32>,
}

@vertex
fn corner(@builtin(vertex_index) vertex: u32) -> Corner {
    let at = vec2(f32((vertex & 1u) << 2u) - 1.0, f32((vertex & 2u) << 1u) - 1.0);
    var out: Corner;
    out.clip = vec4(at, 0.0, 1.0);
    out.at = magnetic.middle + at * magnetic.half;
    return out;
}

// The place in the world of a place in the plane.
fn on_cut(at: vec2<f32>) -> vec3<f32> {
    if magnetic.cut == 0u {
        return vec3(at, magnetic.place * magnetic.size.z);
    }
    if magnetic.cut == 1u {
        return vec3(at.x * cos(magnetic.place), at.y, -at.x * sin(magnetic.place));
    }
    return vec3(at.x, 0.0, -at.y);
}

// The part of an arrow in the plane.
fn in_cut(v: vec3<f32>) -> vec2<f32> {
    if magnetic.cut == 0u {
        return v.xy;
    }
    if magnetic.cut == 1u {
        return vec2(v.x * cos(magnetic.place) - v.z * sin(magnetic.place), v.y);
    }
    return vec2(v.x, -v.z);
}

// A smooth curve through the four cells along two of the axes that are closest: cubic B-splines
// with four reads (Sigg and Hadwiger 2005).
fn smooth_value(part: vec3<f32>) -> f32 {
    let size = vec3<f32>(magnetic.cells);
    var a = 0;
    var b = 1;
    if magnetic.cut == 2u && magnetic.cells.z > 1u {
        b = 2;
    }
    let cell = vec2(part[a] * size[a], part[b] * size[b]);
    let base = floor(cell - 0.5);
    let f = cell - 0.5 - base;
    let g = 1.0 - f;
    let w0 = g * g * g / 6.0;
    let w1 = (4.0 - 6.0 * f * f + 3.0 * f * f * f) / 6.0;
    let w3 = f * f * f / 6.0;
    let w2 = 1.0 - w0 - w1 - w3;
    let low = base - 0.5 + w1 / (w0 + w1);
    let high = base + 1.5 + w3 / (w2 + w3);
    let share = w2 + w3;
    var sum = 0.0;
    for (var n = 0; n < 4; n++) {
        let right = (n & 1) == 1;
        let top = n > 1;
        var at = part;
        at[a] = select(low.x, high.x, right) / size[a];
        at[b] = select(low.y, high.y, top) / size[b];
        sum += select(1.0 - share.x, share.x, right) * select(1.0 - share.y, share.y, top)
            * read_at(at).x;
    }
    return sum;
}

// Random numbers for a point of a lattice (Jarzynski and Olano 2020).
fn random(at: vec2<i32>) -> f32 {
    var v = vec2<u32>(at) * 1664525u + 1013904223u;
    v.x += v.y * 1664525u;
    v.y += v.x * 1664525u;
    v ^= v >> vec2(16u);
    v.x += v.y * 1664525u;
    v.y += v.x * 1664525u;
    v ^= v >> vec2(16u);
    return f32(v.x >> 8u) / 16777216.0;
}

fn noise(at: vec2<f32>) -> f32 {
    let base = floor(at);
    let part = at - base;
    let i = vec2<i32>(base);
    let bottom = mix(random(i), random(i + vec2(1, 0)), part.x);
    let top = mix(random(i + vec2(0, 1)), random(i + vec2(1, 1)), part.x);
    return mix(bottom, top, part.y);
}

const REACH = 14;

// Noise smeared along the arrows (Cabral and Leedom 1993). With a phase, waves in the weights show
// which way they point.
fn streak(place: vec2<f32>, start: vec2<f32>) -> f32 {
    // Grains of about three pixels that stay where they are in the world.
    let grain = exp2(round(log2(2.6 * magnetic.pixel)));
    var sum = noise(place / grain) * 0.5;
    var weights = 0.5;
    for (var way = -1.0; way < 2.0; way += 2.0) {
        var at = place;
        var arrow = start;
        for (var i = 1; i <= REACH; i++) {
            let long = length(arrow);
            if long < 1e-5 {
                break;
            }
            at += way * arrow / long * magnetic.pixel * 1.6;
            let along = way * f32(i) / f32(REACH);
            let weight = (0.5 + 0.5 * cos(PI * along))
                * (0.5 + 0.5 * cos(2.0 * PI * (along - magnetic.phase)));
            sum += weight * noise(at / grain);
            weights += weight;
            arrow = in_cut(arrow_at(on_cut(at)));
        }
    }
    return smoothstep(0.32, 0.68, sum / weights);
}

// How much of a pixel is inside of an edge, for a distance outwards in the world.
fn covered(outside: f32) -> f32 {
    return clamp(0.5 - outside / magnetic.pixel, 0.0, 1.0);
}

@fragment
fn flat_picture(in: Corner) -> @location(0) vec4<f32> {
    let r = length(in.at);
    var inside = covered(max(magnetic.inner - r, r - magnetic.outer));
    if magnetic.kind == 0u {
        let out = max(-in.at, in.at - magnetic.size.xy);
        inside = covered(max(out.x, out.y));
    }
    if inside == 0.0 && (magnetic.kind == 0u || r > magnetic.outer) {
        return vec4(magnetic.background, 1.0);
    }
    let at = on_cut(in.at);
    let spot = spot_of(at);
    var colour = colour_of(smooth_value(clamp(spot.part, vec3(0.0), vec3(1.0))));
    if magnetic.streaks > 0.0 {
        let arrow = in_cut(arrow_in(spot, read_at(spot.part)));
        let grey = streak(in.at, arrow);
        // Weak fields show less.
        let share = magnetic.streaks * smoothstep(0.0, 0.12, length(arrow));
        colour *= mix(1.0, 0.4 + 1.05 * grey, share);
        colour += share * 0.014 * grey;
    }
    colour = mix(magnetic.background, colour, select(inside, 1.0, r < magnetic.inner));
    if magnetic.kind == 1u {
        // Black inside of the horizon, with a thin line around it.
        let line = covered(abs(r - magnetic.hole) - 0.7 * magnetic.pixel);
        colour = mix(colour, vec3(0.0), covered(r - magnetic.hole));
        colour = mix(colour, vec3(0.35), 0.8 * line);
    }
    return vec4(colour, 1.0);
}

// Pictures of space.

fn jitter(pixel: vec2<f32>) -> f32 {
    // Jimenez 2014, so that steps don't show as rings.
    return fract(52.982919 * fract(dot(pixel, vec2(0.06711056, 0.00583715))));
}

// Where a ray goes in and out of a ball, or a pair the wrong way around.
fn through(along: vec3<f32>, radius: f32) -> vec2<f32> {
    let half = -dot(magnetic.eye, along);
    let square = half * half - dot(magnetic.eye, magnetic.eye) + radius * radius;
    if square <= 0.0 {
        return vec2(1.0, -1.0);
    }
    return vec2(half - sqrt(square), half + sqrt(square));
}

const MOST_STEPS = 420;

@fragment
fn deep_picture(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
    let on_screen = pixel.xy / magnetic.picture * vec2(2.0, -2.0) + vec2(-1.0, 1.0);
    let near = magnetic.back * vec4(on_screen, 1.0, 1.0);
    let along = normalize(near.xyz / near.w - magnetic.eye);
    let sky = magnetic.background * (1.0 + 0.6 * clamp(0.5 + on_screen.y * 0.5, 0.0, 1.0));

    var ends = through(along, magnetic.outer);
    var hit = false;
    if magnetic.kind == 0u {
        let inverse = 1.0 / select(along, vec3(1e-9), abs(along) < vec3(1e-9));
        let a = -magnetic.eye * inverse;
        let b = (magnetic.size - magnetic.eye) * inverse;
        let lowest = min(a, b);
        let highest = max(a, b);
        ends = vec2(max(lowest.x, max(lowest.y, lowest.z)), min(highest.x, min(highest.y, highest.z)));
    } else {
        let hole = through(along, magnetic.hole);
        if hole.x < hole.y && hole.y > 0.0 {
            hit = true;
            ends.y = hole.x;
        }
    }
    ends.x = max(ends.x, 0.0);
    if ends.x >= ends.y {
        return vec4(select(sky, vec3(0.0), hit), 1.0);
    }
    let cell = magnetic.size.x / f32(magnetic.cells.x);
    let even = max(0.8 * cell, (ends.y - ends.x) / f32(MOST_STEPS));
    let first = jitter(pixel.xy);
    var far = ends.x;
    var colour = vec3(0.0);
    var clear = 1.0;
    for (var n = 0; n < MOST_STEPS; n++) {
        var step = even;
        var thick = magnetic.fog * even;
        if magnetic.kind == 1u {
            let r = max(length(magnetic.eye + along * far), magnetic.hole);
            step = 0.04 * r;
            thick = magnetic.fog * 0.12;
        }
        let at = far + step * select(0.5, first, n == 0);
        far += step * select(1.0, first, n == 0);
        if at > ends.y || clear < 0.01 {
            break;
        }
        let spot = spot_of(magnetic.eye + along * at);
        if !spot.inside {
            continue;
        }
        let value = read_at(spot.part).x;
        let cover = 1.0 - exp(-thick * value * value * value);
        colour += clear * cover * colour_of(value);
        clear *= 1.0 - cover;
    }
    return vec4(colour + clear * select(sky, vec3(0.0), hit), 1.0);
}

// Threads along the field.

// How many parts a thread has.
const PARTS = 256u;

@compute @workgroup_size(16)
fn trace(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&seeds) {
        return;
    }
    let middle = id.x * (PARTS + 1u) + PARTS / 2u;
    let seed = seeds[id.x].xyz;
    let own = arrow_at(seed);
    traced[middle] = vec4(seed, length(own));
    for (var way = -1; way < 2; way += 2) {
        var at = seed;
        var arrow = own;
        for (var n = 1; n <= i32(PARTS / 2u); n++) {
            let long = length(arrow);
            var strength = 0.0;
            if long > 1e-6 {
                var part = f32(way) * magnetic.part;
                if magnetic.kind == 1u {
                    part *= length(at);
                }
                // From the slope in the middle of the way.
                let ahead = arrow_at(at + 0.5 * part * arrow / long);
                let slope = length(ahead);
                if slope > 1e-6 {
                    let next = at + part * ahead / slope;
                    if spot_of(next).inside {
                        at = next;
                        strength = slope;
                    }
                }
            }
            arrow = arrow_at(at) * f32(strength > 0.0);
            traced[u32(i32(middle) + way * n)] = vec4(at, strength);
        }
    }
}

struct Thread {
    @builtin(position) clip: vec4<f32>,
    @location(0) at: vec3<f32>,
    @location(1) strength: f32,
    // As in `glow.wgsl`: how many pixels from the middle, times the depth, and the depth.
    @location(2) across: vec2<f32>,
}

@vertex
fn thread_corner(@builtin(vertex_index) vertex: u32, @builtin(instance_index) i: u32) -> Thread {
    let first = i / PARTS * (PARTS + 1u) + i % PARTS;
    let ends = array(threads[first], threads[first + 1u]);
    var out: Thread;
    out.clip = vec4(0.0, 0.0, 2.0, 1.0);
    var a = magnetic.forth * vec4(ends[0].xyz, 1.0);
    var b = magnetic.forth * vec4(ends[1].xyz, 1.0);
    if ends[0].w <= 0.0 || ends[1].w <= 0.0 || min(a.w, b.w) <= 1e-4 {
        return out;
    }
    let along = (b.xy / b.w - a.xy / a.w) * magnetic.picture;
    let long = length(along);
    let forward = select(vec2(1.0, 0.0), along / long, long > 1e-6);
    let end = vertex >> 1u;
    let place = select(a, b, end == 1u);
    let across = (f32(vertex & 1u) * 2.0 - 1.0) * (0.5 * max(magnetic.width, 1.0) + 1.0);
    let offset = vec2(-forward.y, forward.x) * across * 2.0 / magnetic.picture;
    out.clip = vec4(place.xy + offset * place.w, place.zw);
    out.at = ends[end].xyz;
    out.strength = ends[end].w;
    out.across = vec2(across, 1.0) * place.w;
    return out;
}

@fragment
fn thread(in: Thread) -> @location(0) vec4<f32> {
    if magnetic.kind == 1u {
        // Behind the hole.
        let way = in.at - magnetic.eye;
        let hole = through(normalize(way), magnetic.hole);
        if length(in.at) < magnetic.hole || (hole.x < hole.y && length(way) > hole.x) {
            discard;
        }
    }
    let wide = max(magnetic.width, 1.0);
    let cover = clamp(0.5 * wide + 0.5 - abs(in.across.x / in.across.y), 0.0, 1.0)
        * magnetic.width / wide;
    let strong = clamp(sqrt(in.strength), 0.0, 1.0);
    let colour = mix(magnetic.weak.rgb, magnetic.strong.rgb, strong) * (0.15 + 0.85 * strong);
    return vec4(cover * colour, 1.0);
}
