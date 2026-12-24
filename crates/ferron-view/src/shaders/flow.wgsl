// A flat flow: how fast it is, how it turns, or what it carries.

struct Flow {
    // From the picture, with -1 to 1 along both axes, to the world: the middle, and half its size.
    middle: vec2<f32>,
    half: vec2<f32>,
    cells: vec2<u32>,
    cell_size: f32,
    // 0: speed, 1: swirls, 2: pressure, 3: heat, 4: smoke, 5: dye.
    look: u32,
    // The numbers at both ends of the map.
    range: vec2<f32>,
    // How dark smoke is, and how bright fire is.
    thickness: f32,
    flame: f32,
    // Smoke, and fuel.
    colours: array<vec4<f32>, 2>,
    background: vec4<f32>,
    solid: vec4<f32>,
    // Kelvin far away, and at the end of the table of what glows.
    kelvin: vec2<f32>,
    // How strong the streaks are, and how far they have moved.
    streaks: f32,
    phase: f32,
    // Side of a pixel in the world.
    pixel: f32,
    // Whether there are speeds, what is carried, and distances.
    has_flow: u32,
    has_stuff: u32,
    has_distances: u32,
    // The colour of dust, and how long its trail is there.
    dust: vec4<f32>,
}

@group(0) @binding(0) var<uniform> flow: Flow;
@group(0) @binding(1) var<storage, read> speeds: array<f32>;
@group(0) @binding(2) var<storage, read> stuff: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> distances: array<f32>;
@group(0) @binding(4) var shown_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var around_out: texture_storage_2d<rgba16float, write>;
// The number to show, or smoke, heat, fuel and burnt air.
@group(0) @binding(6) var shown: texture_2d<f32>;
// Distance to the closest surface in cells, velocity, and how much is in the way of the light.
@group(0) @binding(7) var around: texture_2d<f32>;
@group(0) @binding(8) var smooth_edge: sampler;
@group(0) @binding(9) var<storage, read> map: array<vec4<f32>, 256>;
@group(0) @binding(10) var light_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(11) var light: texture_2d<f32>;

fn number(at: vec2<i32>) -> u32 {
    let inside = vec2<u32>(clamp(at, vec2(0), vec2<i32>(flow.cells) - 1));
    return inside.x + inside.y * flow.cells.x;
}

fn velocity(at: vec2<i32>) -> vec2<f32> {
    let i = 3u * number(at);
    return vec2(speeds[i], speeds[i + 1u]);
}

@compute @workgroup_size(8, 8)
fn gather(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= flow.cells) {
        return;
    }
    let at = vec2<i32>(id.xy);
    var value = vec4(0.0);
    var speed = vec2(0.0);
    if flow.has_flow == 1u {
        speed = velocity(at);
        if flow.look == 0u {
            value.x = length(speed);
        } else if flow.look == 1u {
            let x = velocity(at + vec2(1, 0)).y - velocity(at - vec2(1, 0)).y;
            let y = velocity(at + vec2(0, 1)).x - velocity(at - vec2(0, 1)).x;
            value.x = (x - y) / (2.0 * flow.cell_size);
        } else if flow.look == 2u {
            value.x = speeds[3u * number(at) + 2u];
        }
    }
    if flow.has_stuff == 1u && flow.look >= 3u {
        value = stuff[number(at)];
    }
    var distance = 1e4;
    if flow.has_distances == 1u {
        distance = clamp(distances[number(at)] / flow.cell_size, -1e4, 1e4);
    }
    textureStore(shown_out, at, value);
    textureStore(around_out, at, vec4(distance, speed, 0.0));
}

// How much a cell takes away from light that goes through a length of 1.
fn darkness(value: vec4<f32>) -> f32 {
    return flow.thickness * max(value.x + value.z, 0.0);
}

// Where the light comes from, in the plane.
const SUN = vec2(0.5, 0.866);

// What is in the way of the light to every cell.
@compute @workgroup_size(8, 8)
fn shade(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= flow.cells) {
        return;
    }
    let size = vec2<f32>(flow.cells);
    let start = vec2<f32>(id.xy) + 0.5;
    let stride = max(size.x, size.y) / 96.0;
    var sum = 0.0;
    for (var i = 0; i < 48; i++) {
        let at = start + SUN * (f32(i) + 0.5) * stride;
        if any(at < vec2(0.0)) || any(at > size) {
            break;
        }
        sum += darkness(textureSampleLevel(shown, smooth_edge, at / size, 0.0));
        let wall = textureSampleLevel(around, smooth_edge, at / size, 0.0).x;
        sum += 0.35 * clamp(0.5 - wall, 0.0, 1.0) / (stride * flow.cell_size);
    }
    textureStore(light_out, vec2<i32>(id.xy), vec4(sum * stride * flow.cell_size, 0.0, 0.0, 0.0));
}

struct Corner {
    @builtin(position) clip: vec4<f32>,
    @location(0) at: vec2<f32>,
}

@vertex
fn corner(@builtin(vertex_index) vertex: u32) -> Corner {
    let at = vec2(f32((vertex & 1u) << 2u) - 1.0, f32((vertex & 2u) << 1u) - 1.0);
    var out: Corner;
    out.clip = vec4(at, 0.0, 1.0);
    out.at = flow.middle + at * flow.half;
    return out;
}

// A smooth curve through the four cells along each axis that are closest: cubic B-splines with
// four reads (Sigg and Hadwiger 2005).
fn smooth_read(from_texture: texture_2d<f32>, cell: vec2<f32>) -> vec4<f32> {
    let size = vec2<f32>(flow.cells);
    let base = floor(cell - 0.5);
    let f = cell - 0.5 - base;
    let g = 1.0 - f;
    let w0 = g * g * g / 6.0;
    let w1 = (4.0 - 6.0 * f * f + 3.0 * f * f * f) / 6.0;
    let w3 = f * f * f / 6.0;
    let w2 = 1.0 - w0 - w1 - w3;
    let low = (base - 0.5 + w1 / (w0 + w1)) / size;
    let high = (base + 1.5 + w3 / (w2 + w3)) / size;
    let share = w2 + w3;
    let bottom = mix(textureSampleLevel(from_texture, smooth_edge, vec2(low.x, low.y), 0.0),
        textureSampleLevel(from_texture, smooth_edge, vec2(high.x, low.y), 0.0), share.x);
    let top = mix(textureSampleLevel(from_texture, smooth_edge, vec2(low.x, high.y), 0.0),
        textureSampleLevel(from_texture, smooth_edge, vec2(high.x, high.y), 0.0), share.x);
    return mix(bottom, top, share.y);
}

fn colour_of(value: f32) -> vec3<f32> {
    let part = clamp((value - flow.range.x) / (flow.range.y - flow.range.x), 0.0, 1.0) * 255.0;
    let low = u32(min(part, 254.0));
    return mix(map[low].rgb, map[low + 1u].rgb, part - f32(low));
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

// Noise smeared along the flow, which shows where it goes (Cabral and Leedom 1993). Waves in the
// weights that move along with the phase show which way.
fn streak(place: vec2<f32>) -> f32 {
    let size = vec2<f32>(flow.cells) * flow.cell_size;
    // Grains of about three pixels that stay where they are in the world.
    let grain = exp2(round(log2(2.6 * flow.pixel)));
    var sum = noise(place / grain) * 0.5;
    var weights = 0.5;
    for (var way = -1.0; way < 2.0; way += 2.0) {
        var at = place;
        for (var i = 1; i <= REACH; i++) {
            let speed = textureSampleLevel(around, smooth_edge, at / size, 0.0).yz;
            let fast = length(speed);
            if fast < 1e-9 {
                break;
            }
            at += way * speed / fast * flow.pixel * 1.6;
            let along = way * f32(i) / f32(REACH);
            let weight = (0.5 + 0.5 * cos(3.14159 * along))
                * (0.5 + 0.5 * cos(6.28318 * (along - flow.phase)));
            sum += weight * noise(at / grain);
            weights += weight;
        }
    }
    return smoothstep(0.32, 0.68, sum / weights);
}

// How much of a pixel is inside of an edge, for a distance outwards in the world.
fn covered(outside: f32) -> f32 {
    return clamp(0.5 - outside / flow.pixel, 0.0, 1.0);
}

struct Seen {
    // How much of the pixel is in the box.
    inside: f32,
    // The place in cells.
    cell: vec2<f32>,
    // Distance to what is solid.
    solid: f32,
}

fn look_at(place: vec2<f32>) -> Seen {
    var seen: Seen;
    let size = vec2<f32>(flow.cells) * flow.cell_size;
    let out = max(-place, place - size);
    seen.inside = covered(max(out.x, out.y));
    seen.cell = clamp(place, vec2(0.0), size) / flow.cell_size;
    seen.solid = 1e6;
    if flow.has_distances == 1u {
        seen.solid = textureSampleLevel(around, smooth_edge, seen.cell / vec2<f32>(flow.cells), 0.0).x * flow.cell_size;
    }
    return seen;
}

// What is solid, with a light border.
fn with_solids(colour: vec3<f32>, seen: Seen) -> vec3<f32> {
    let body = covered(seen.solid);
    let border = covered(seen.solid) * covered(-seen.solid - 2.0 * flow.pixel);
    let shaded = mix(flow.solid.rgb, flow.solid.rgb * 3.0 + 0.05, border);
    return mix(colour, shaded, body);
}

@fragment
fn fill_map(in: Corner) -> @location(0) vec4<f32> {
    let seen = look_at(in.at);
    if seen.inside == 0.0 {
        return vec4(flow.background.rgb, 1.0);
    }
    let value = smooth_read(shown, seen.cell);
    var colour = colour_of(select(value.x, value.y, flow.look == 3u));
    if flow.look == 5u {
        // Both dyes let the ground through where there is less of them.
        let dyes = clamp(value.xz, vec2(0.0), vec2(1.0));
        colour = flow.background.rgb * max(1.0 - dyes.x - dyes.y, 0.0)
            + flow.colours[0].rgb * dyes.x + flow.colours[1].rgb * dyes.y;
    }
    if flow.streaks > 0.0 {
        let grey = streak(seen.cell * flow.cell_size);
        colour *= mix(1.0, 0.45 + 0.95 * grey, flow.streaks);
        colour += flow.streaks * 0.012 * grey;
    }
    colour = with_solids(colour, seen);
    return vec4(mix(flow.background.rgb, colour, seen.inside), 1.0);
}

// Smoke in a flat world, as a sheet one unit thick that light shines on from above.
@fragment
fn fill_smoke(in: Corner) -> @location(0) vec4<f32> {
    let seen = look_at(in.at);
    let value = max(smooth_read(shown, seen.cell), vec4(0.0));
    var colour = flow.background.rgb;
    if seen.inside > 0.0 {
        colour = mix(colour, colour * 1.6 + 0.002, seen.inside);
        let through = exp(-darkness(value));
        let shadow = exp(-0.5 * textureSampleLevel(light, smooth_edge, seen.cell / vec2<f32>(flow.cells), 0.0).x);
        let part = value.z / max(value.x + value.z, 1e-9);
        let own = mix(flow.colours[0].rgb, flow.colours[1].rgb, part);
        colour = colour * through + own * (0.3 + 1.1 * shadow) * (1.0 - through);
        if flow.flame > 0.0 {
            let kelvin = flow.kelvin.x * (1.0 + value.y);
            let hot = clamp(kelvin / flow.kelvin.y, 0.0, 1.0) * 255.0;
            let low = u32(min(hot, 254.0));
            // Soot takes light away and glows as well as something black.
            colour += flow.flame * (1.0 - exp(-flow.thickness * value.x))
                * mix(map[low].rgb, map[low + 1u].rgb, hot - f32(low));
        }
    }
    return vec4(with_solids(colour, seen), 1.0);
}

// Dust that goes with the flow.
struct Grain {
    place: vec3<f32>,
    age: f32,
    velocity: vec3<f32>,
    starts: u32,
}

@group(0) @binding(12) var<storage, read> grains: array<Grain>;

struct Dust {
    @builtin(position) clip: vec4<f32>,
    // In pixels from the line in the middle of the grain, and how long that is.
    @location(0) at: vec2<f32>,
    @location(1) @interpolate(flat) long: f32,
    @location(2) @interpolate(flat) colour: vec4<f32>,
}

@vertex
fn dust_corner(@builtin(vertex_index) vertex: u32, @builtin(instance_index) i: u32) -> Dust {
    let grain = grains[i];
    var out: Dust;
    let end = vec2<f32>(flow.cells) * flow.cell_size;
    if grain.age <= 0.0 || any(grain.place.xy < vec2(0.0)) || any(grain.place.xy > end) {
        out.clip = vec4(-2.0, -2.0, 0.0, 1.0);
        return out;
    }
    let speed = length(grain.velocity.xy);
    let way = select(vec2(1.0, 0.0), grain.velocity.xy / speed, speed > 1e-9);
    // Its way in the last moment, but not from before it was there.
    out.long = speed * min(flow.dust.w, grain.age) / flow.pixel;
    let side = vec2(f32(vertex & 1u), f32(vertex >> 1u)) * 2.0 - 1.0;
    let half = vec2(0.5 * out.long + 2.0, 2.0) * side;
    out.at = half;
    let middle = grain.place.xy - way * 0.5 * out.long * flow.pixel;
    let at = middle + (way * half.x + vec2(-way.y, way.x) * half.y) * flow.pixel;
    out.clip = vec4((at - flow.middle) / flow.half, 0.0, 1.0);
    out.colour = vec4(flow.dust.rgb, clamp(grain.age / (4.0 * flow.dust.w), 0.0, 1.0));
    return out;
}

@fragment
fn fill_dust(in: Dust) -> @location(0) vec4<f32> {
    let off = vec2(max(abs(in.at.x) - 0.5 * in.long, 0.0), in.at.y);
    let part = clamp(1.4 - length(off), 0.0, 1.0);
    // The end is where it is now.
    let trail = 0.35 + 0.65 * clamp(in.at.x / max(in.long, 1.0) + 0.5, 0.0, 1.0);
    return vec4(in.colour.rgb, 0.8 * part * trail * in.colour.a);
}
