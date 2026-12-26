// Beams of light and flashes, added to a picture of solid things that can hide them.

struct Scene {
    camera: mat4x4<f32>,
    eye: vec3<f32>,
    // The height of the table that shines a little below a beam.
    table: f32,
}

struct Beam {
    from_place: vec3<f32>,
    // One standard deviation of the light across.
    wide: f32,
    to_place: vec3<f32>,
    strong: f32,
    colour: vec3<f32>,
    // For a short packet, its length as one standard deviation, or 0 for a beam that is always on.
    long: f32,
    // How far the middle of the packet is from the start.
    gone: f32,
}

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage, read> beams: array<Beam>;

fn turn(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

// Solid things, only for their depth. As in `solids.wgsl`, in space.
@vertex
fn solid(
    @location(0) core: vec3<f32>,
    @location(1) round: vec3<f32>,
    @location(4) position: vec3<f32>,
    @location(5) radius: f32,
    @location(6) rotation: vec4<f32>,
    @location(7) half: vec3<f32>,
) -> @builtin(position) vec4<f32> {
    return scene.camera * vec4(position + turn(rotation, core * half + round * radius), 1.0);
}

struct Corner {
    @builtin(position) clip: vec4<f32>,
    // Along and across, in units of the world.
    @location(0) at: vec2<f32>,
    @location(1) @interpolate(flat) beam: u32,
}

// How many standard deviations there is room for.
const ROOM: f32 = 6.0;

fn corner_of(vertex: u32, i: u32, on_table: bool) -> Corner {
    let beam = beams[i];
    var a = beam.from_place;
    var b = beam.to_place;
    let long = distance(a, b);
    let end = f32(vertex >> 1u);
    let side = f32(vertex & 1u) * 2.0 - 1.0;
    var out: Corner;
    out.beam = i;
    var place: vec3<f32>;
    let wide = beam.wide * ROOM;
    if on_table {
        // Its light on the table is as wide as it is high above it.
        let height = max(a.y - scene.table, beam.wide);
        let along = select(vec3(1.0, 0.0, 0.0), (b - a) / long, long > 1e-5);
        let across = normalize(cross(along, vec3(0.0, 1.0, 0.0)) + vec3(1e-9, 0.0, 0.0));
        let more = 3.0 * height;
        out.at = vec2(mix(-more, long + more, end), side * more);
        place = a + along * out.at.x + across * out.at.y;
        place.y = scene.table + 0.01 * height;
    } else if long > 1e-5 {
        let along = (b - a) / long;
        out.at = vec2(end * long, side * wide);
        place = a + along * out.at.x;
        let across = normalize(cross(along, scene.eye - place));
        place += across * out.at.y;
    } else {
        // A flash is round.
        let ahead = normalize(a - scene.eye);
        let right = normalize(cross(ahead, vec3(0.0, 1.0, 0.0)) + vec3(1e-9, 0.0, 0.0));
        let up = cross(right, ahead);
        out.at = vec2(end * 2.0 - 1.0, side) * wide;
        place = a + right * out.at.x + up * out.at.y;
    }
    out.clip = scene.camera * vec4(place, 1.0);
    return out;
}

@vertex
fn beam_corner(@builtin(vertex_index) vertex: u32, @builtin(instance_index) i: u32) -> Corner {
    return corner_of(vertex, i, false);
}

@vertex
fn table_corner(@builtin(vertex_index) vertex: u32, @builtin(instance_index) i: u32) -> Corner {
    return corner_of(vertex, i, true);
}

// How strong the packet is at a place along the beam.
fn packet(beam: Beam, along: f32, blur: f32) -> f32 {
    if beam.long <= 0.0 {
        return 1.0;
    }
    let square = beam.long * beam.long;
    let more = square + blur * blur;
    let off = along - beam.gone;
    return sqrt(square / more) * exp(-0.5 * off * off / more);
}

@fragment
fn fill_beam(in: Corner) -> @location(0) vec4<f32> {
    let beam = beams[in.beam];
    let round = distance(beam.from_place, beam.to_place) <= 1e-5;
    let away = select(abs(in.at.y), length(in.at), round) / beam.wide;
    // A bright core, and a little light around it that goes to 0 at the edge.
    let halo = max(1.0 - away / ROOM, 0.0);
    let light = exp(-0.5 * away * away) + 0.10 * halo * halo * halo;
    let strong = beam.strong * light * select(packet(beam, in.at.x, 0.0), 1.0, round);
    // Strong light looks white.
    let colour = mix(beam.colour, vec3(1.0), 0.55 * smoothstep(0.5, 1.6, strong));
    return vec4(colour * strong, 0.0);
}

// The part of a line of light that a place on the table sees.
fn seen(from_start: f32, long: f32, away: f32) -> f32 {
    return 0.5 * (from_start / length(vec2(from_start, away))
        + (long - from_start) / length(vec2(long - from_start, away)));
}

@fragment
fn fill_table(in: Corner) -> @location(0) vec4<f32> {
    let beam = beams[in.beam];
    let long = distance(beam.from_place, beam.to_place);
    let height = max(beam.from_place.y - scene.table, beam.wide);
    let away = length(vec2(in.at.y, height));
    var strong = 0.0;
    if long > 1e-5 {
        strong = max(seen(in.at.x, long, away), 0.0) * packet(beam, in.at.x, away);
    } else {
        strong = height / length(vec3(in.at, height));
    }
    let edge = max(1.0 - abs(in.at.y) / (3.0 * height), 0.0);
    let ends = clamp(min(in.at.x + 3.0 * height, long + 3.0 * height - in.at.x) / (2.0 * height), 0.0, 1.0);
    let falls = height * height / (away * away);
    return vec4(beam.colour * beam.strong * 0.12 * strong * falls * edge * ends, 0.0);
}
