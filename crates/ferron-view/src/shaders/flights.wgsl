// Small things that fly along recorded ways, sensors that light up when something reaches them, and
// tracks that grow with time. All light adds up.

struct Flights {
    // From the coordinates of the ways to those of the camera.
    view: mat4x4<f32>,
    projection: mat4x4<f32>,
    size: vec2<f32>,        // of this part of the picture in pixels
    time: f32,
    tail: f32,              // how long ago the other end of a flying thing is
    begin: f32,             // times that have the first and the last colour
    end: f32,
    most: f32,              // what a sensor has that shines the brightest
    halo: f32,
    width: f32,             // of flying things in pixels
    bright: f32,
    room: u32,              // corners that a way can have
    first: u32,             // word where the sensors begin in their tallies
    mode: u32,              // colours of sensors: 0 by time, 1 by count
    dark: f32,              // how bright a sensor is that saw nothing
    first_wave: f32,        // wavelength of the first colour, and the step to the next
    wave_step: f32,
    grow: f32,              // how much wider a sensor gets that saw the most
}

struct Track {
    from_place: vec3<f32>,
    width: f32,             // in pixels
    to_place: vec3<f32>,
    from_time: f32,
    from_colour: vec3<f32>,
    to_time: f32,
    to_colour: vec3<f32>,
    _pad: f32,
}

struct Disc {
    place: vec3<f32>,
    radius: f32,
    normal: vec3<f32>,      // zero to face the camera
    number: u32,
}

@group(0) @binding(0) var<uniform> flights: Flights;
@group(0) @binding(1) var<storage, read> tracks: array<Track>;
// For each way a row with the number of its corners, a wavelength and two others, and then rows with
// the places and times of the corners.
@group(0) @binding(2) var<storage, read> ways: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> discs: array<Disc>;
// For each sensor how much it saw, and when the first came, as the bits of a float.
@group(0) @binding(4) var<storage, read> tallies: array<u32>;
@group(0) @binding(5) var<uniform> spectrum: array<vec4<f32>, 128>;

const NOWHERE = vec4<f32>(0.0, 0.0, 2.0, 1.0);

// ---- Lines ----

struct LineCorner {
    @builtin(position) clip: vec4<f32>,
    @location(0) colour: vec3<f32>,
    // Pixels from the middle of the line times the depth, and the depth: see `glow.wgsl`.
    @location(1) across: vec2<f32>,
    @location(2) @interpolate(flat) half: f32,
}

fn line_between(vertex: u32, from_place: vec3<f32>, to_place: vec3<f32>, width: f32,
                from_colour: vec3<f32>, to_colour: vec3<f32>) -> LineCorner {
    let to_clip = flights.projection * flights.view;
    var a = to_clip * vec4(from_place, 1.0);
    var b = to_clip * vec4(to_place, 1.0);
    var out: LineCorner;
    let near = 1e-4 * max(abs(a.w), abs(b.w));
    if max(a.w, b.w) <= near {
        out.clip = NOWHERE;
        return out;
    }
    if a.w < near {
        a = mix(a, b, (near - a.w) / (b.w - a.w));
    } else if b.w < near {
        b = mix(b, a, (near - b.w) / (a.w - b.w));
    }
    let along = (b.xy / b.w - a.xy / a.w) * flights.size;
    let long = length(along);
    let forward = select(vec2(1.0, 0.0), along / long, long > 1e-6);
    let side = f32(vertex & 1u) * 2.0 - 1.0;
    let wide = max(width, 1.0);
    out.half = wide * 0.5;
    let across = side * (out.half + 1.0);
    let end = (vertex >> 1u) == 1u;
    let place = select(a, b, end);
    // Half a width more at each end, so that short ones are dots.
    let offset = (vec2(-forward.y, forward.x) * across
        + forward * select(-0.5, 0.5, end) * wide) * 2.0 / flights.size;
    out.clip = vec4(place.xy + offset * place.w, place.zw);
    out.across = vec2(across, 1.0) * place.w;
    out.colour = select(from_colour, to_colour, end) * (width / wide);
    return out;
}

@vertex
fn track_corner(@builtin(vertex_index) vertex: u32, @builtin(instance_index) i: u32) -> LineCorner {
    let track = tracks[i];
    if track.from_time > flights.time {
        var out: LineCorner;
        out.clip = NOWHERE;
        return out;
    }
    let part = clamp((flights.time - track.from_time) / max(track.to_time - track.from_time, 1e-30), 0.0, 1.0);
    return line_between(vertex, track.from_place, mix(track.from_place, track.to_place, part),
        track.width, track.from_colour, mix(track.from_colour, track.to_colour, part));
}

fn colour_of(wavelength: f32) -> vec3<f32> {
    let at = clamp((wavelength - flights.first_wave) / flights.wave_step, 0.0, 126.99);
    let low = u32(at);
    return mix(spectrum[low].rgb, spectrum[low + 1u].rgb, at - f32(low));
}

@vertex
fn way_corner(@builtin(vertex_index) vertex: u32, @builtin(instance_index) i: u32) -> LineCorner {
    var out: LineCorner;
    out.clip = NOWHERE;
    let begin = i * (flights.room + 1u);
    let head = ways[begin];
    let corners = u32(head.x);
    let time = flights.time;
    if corners < 2u || time < ways[begin + 1u].w || time > ways[begin + corners].w {
        return out;
    }
    var next = 2u;
    while next < corners && ways[begin + next].w < time {
        next++;
    }
    let a = ways[begin + next - 1u];
    let b = ways[begin + next];
    let long = max(b.w - a.w, 1e-30);
    let now = mix(a.xyz, b.xyz, clamp((time - a.w) / long, 0.0, 1.0));
    let before = mix(a.xyz, b.xyz, clamp((time - flights.tail - a.w) / long, 0.0, 1.0));
    let colour = colour_of(head.y) * flights.bright;
    return line_between(vertex, before, now, flights.width, colour * 0.05, colour);
}

@fragment
fn line(in: LineCorner) -> @location(0) vec4<f32> {
    let cover = clamp(in.half + 0.5 - abs(in.across.x / in.across.y), 0.0, 1.0);
    return vec4(in.colour * cover, 1.0);
}

// ---- Sensors ----

struct DiscCorner {
    @builtin(position) clip: vec4<f32>,
    @location(0) at: vec2<f32>,       // 1 is the edge
    @location(1) @interpolate(flat) colour: vec3<f32>,
    @location(2) @interpolate(flat) lit: f32,
}

// From violet for the first over blue, green and yellow to red for the last.
fn hue(part: f32) -> vec3<f32> {
    let h = (0.78 - 0.78 * clamp(part, 0.0, 1.0)) * 6.0;
    let c = clamp(vec3(abs(h - 3.0) - 1.0, 2.0 - abs(h - 2.0), 2.0 - abs(h - 4.0)), vec3(0.0), vec3(1.0));
    return c * c * 0.95 + 0.05;
}

fn embers(part: f32) -> vec3<f32> {
    let p = clamp(part, 0.0, 1.0);
    return vec3(min(1.0, 2.2 * p), p * p * 1.1, 0.35 * p * (1.0 - p) * 2.0 + p * p * p * 0.9);
}

fn disc_corner_at(vertex: u32, i: u32, reach: f32) -> DiscCorner {
    let disc = discs[i];
    let at = flights.first + 2u * disc.number;
    let seen = f32(tallies[at]);
    let when = bitcast<f32>(tallies[at + 1u]);
    let lit = seen > 0.0 && when <= flights.time;
    var out: DiscCorner;
    if reach > 1.0 && !lit {
        out.clip = NOWHERE;
        return out;
    }
    let share = log(1.0 + seen) / log(1.0 + flights.most);
    let radius = disc.radius * (1.0 + select(0.0, flights.grow * share, lit));
    let side = (vec2(f32(vertex & 1u), f32(vertex >> 1u)) * 2.0 - 1.0) * reach;
    if dot(disc.normal, disc.normal) == 0.0 {
        // The size of a unit after the camera's matrix.
        let unit = length(flights.view[0].xyz);
        let middle = flights.view * vec4(disc.place, 1.0);
        out.clip = flights.projection * (middle + vec4(side * radius * unit, 0.0, 0.0));
    } else {
        let other = select(vec3(0.0, 0.0, 1.0), vec3(1.0, 0.0, 0.0), abs(disc.normal.z) > 0.9);
        let x = normalize(cross(other, disc.normal));
        let y = cross(disc.normal, x);
        out.clip = flights.projection * flights.view
            * vec4(disc.place + radius * (side.x * x + side.y * y), 1.0);
    }
    out.at = side;
    out.lit = select(0.0, 1.0, lit);
    if !lit {
        out.colour = vec3(0.5, 0.62, 0.8) * flights.dark;
        return out;
    }
    // A flash when it is hit.
    let flash = 1.0 + 3.0 * exp(-(flights.time - when) / max(3.0 * flights.tail, 1e-30));
    if flights.mode == 0u {
        let part = (when - flights.begin) / max(flights.end - flights.begin, 1e-30);
        out.colour = hue(part) * (0.35 + 1.3 * share) * flash;
    } else if flights.mode == 1u {
        out.colour = embers(0.12 + 0.88 * share) * 1.5 * flash;
    } else {
        let part = clamp(seen / flights.most, 0.0, 1.0);
        out.colour = mix(vec3(0.006, 0.012, 0.03), vec3(0.07, 0.20, 0.42), part * part);
    }
    return out;
}

@vertex
fn disc_corner(@builtin(vertex_index) vertex: u32, @builtin(instance_index) i: u32) -> DiscCorner {
    return disc_corner_at(vertex, i, 1.0);
}

@fragment
fn disc(in: DiscCorner) -> @location(0) vec4<f32> {
    let r = length(in.at);
    let cover = clamp((1.0 - r) / max(fwidth(r), 1e-6) + 0.5, 0.0, 1.0);
    // Dark ones are rings, and lit ones are round and full.
    let ring = smoothstep(0.55, 0.95, r);
    let shade = mix(0.25 + 0.75 * ring, 1.0 - 0.45 * r * r, in.lit);
    return vec4(in.colour * shade * cover, 1.0);
}

const REACH = 4.0;

@vertex
fn halo_corner(@builtin(vertex_index) vertex: u32, @builtin(instance_index) i: u32) -> DiscCorner {
    return disc_corner_at(vertex, i, REACH);
}

@fragment
fn halo(in: DiscCorner) -> @location(0) vec4<f32> {
    let away = max(length(in.at), 1.0);
    let strength = (1.0 / (away * away) - 1.0 / (REACH * REACH)) / (1.0 - 1.0 / (REACH * REACH));
    return vec4(in.colour * flights.halo * max(strength, 0.0), 1.0);
}

// ---- The ground of a part of the picture ----

@vertex
fn ground_corner(@builtin(vertex_index) vertex: u32) -> @builtin(position) vec4<f32> {
    return vec4(f32(vertex & 1u) * 2.0 - 1.0, f32(vertex >> 1u) * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn ground() -> @location(0) vec4<f32> {
    return vec4(0.0, 0.0, 0.0, 1.0);
}
