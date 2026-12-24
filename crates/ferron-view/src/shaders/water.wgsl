// A block of water with waves on it, the ground below, and what floats on it.

struct Water {
    to_picture: mat4x4<f32>,
    eye: vec3<f32>,
    spacing: f32,
    size: vec2<u32>,
    // Of the picture in pixels.
    height: f32,
    // Whether there is ground in `ground`.
    has_ground: u32,
    // Where the block ends below, and how deep water is at least.
    base: f32,
    dry: f32,
    // How many times as tall as they are things are drawn.
    tall: f32,
    // How steep water gets before it turns white, or 0.
    foam: f32,
    // How quickly water takes away red, green and blue, for each unit of length.
    murky: vec3<f32>,
    // How far above the water sand reaches.
    shore: f32,
    // The colour of a lot of water.
    body: vec3<f32>,
    // How high a wave is that stands out.
    swell: f32,
}

struct Facet {
    corners: array<vec4<f32>, 3>,
    colour: vec4<f32>,
}

@group(0) @binding(0) var<uniform> water: Water;
@group(0) @binding(1) var<storage, read> levels: array<f32>;
@group(0) @binding(2) var<storage, read> ground: array<f32>;
@group(0) @binding(3) var<storage, read> facets: array<Facet>;

const SUN: vec3<f32> = vec3(-0.44, 0.50, -0.745);

struct Sent {
    @builtin(position) clip: vec4<f32>,
    // In the world, with heights as they are drawn.
    @location(0) at: vec3<f32>,
    @location(1) normal: vec3<f32>,
    // How deep the water is, or a colour.
    @location(2) extra: vec3<f32>,
}

fn index(at: vec2<i32>) -> u32 {
    let inside = vec2<u32>(clamp(at, vec2(0), vec2<i32>(water.size) - 1));
    return inside.x + water.size.x * inside.y;
}

fn bed(i: u32) -> f32 {
    if water.has_ground == 1u {
        return ground[i];
    }
    return water.base;
}

fn deep(i: u32) -> f32 {
    return levels[i] - bed(i);
}

// How high the surface is, as it would go on below dry land.
fn level(at: vec2<i32>) -> f32 {
    let i = index(at);
    if water.has_ground == 0u || deep(i) > water.dry {
        return levels[i];
    }
    var sum = 0.0;
    var count = 0.0;
    for (var side = 0; side < 9; side++) {
        let j = index(at + vec2(side % 3 - 1, side / 3 - 1));
        if deep(j) > water.dry {
            sum += levels[j];
            count += 1.0;
        }
    }
    // Far from any water it hides in the ground.
    return select(bed(i) - 0.02 * water.shore, sum / count, count > 0.0);
}

fn place(at: vec2<i32>, height: f32) -> vec3<f32> {
    let flat = (vec2<f32>(at) + 0.5) * water.spacing;
    return vec3(flat.x, height * water.tall, flat.y);
}

fn sent(at: vec3<f32>, normal: vec3<f32>, extra: vec3<f32>) -> Sent {
    var out: Sent;
    out.at = at;
    out.clip = water.to_picture * vec4(at, 1.0);
    out.normal = normal;
    out.extra = extra;
    return out;
}

// Rows of triangles. Each row is an instance.
fn node(vertex: u32, row: u32) -> vec2<i32> {
    return vec2(i32(vertex >> 1u), i32(row + (vertex & 1u)));
}

@vertex
fn surface_corner(@builtin(vertex_index) vertex: u32, @builtin(instance_index) row: u32) -> Sent {
    let at = node(vertex, row);
    let x = level(at + vec2(1, 0)) - level(at - vec2(1, 0));
    let z = level(at + vec2(0, 1)) - level(at - vec2(0, 1));
    let normal = vec3(-x * water.tall, 2.0 * water.spacing, -z * water.tall);
    let own = level(at);
    // How much the surface gathers light, like a lens.
    let bend = level(at + vec2(1, 0)) + level(at - vec2(1, 0)) + level(at + vec2(0, 1))
        + level(at - vec2(0, 1)) - 4.0 * own;
    return sent(place(at, own), normal, vec3(own - bed(index(at)), bend, own));
}

@vertex
fn ground_corner(@builtin(vertex_index) vertex: u32, @builtin(instance_index) row: u32) -> Sent {
    let at = node(vertex, row);
    let x = bed(index(at + vec2(1, 0))) - bed(index(at - vec2(1, 0)));
    let z = bed(index(at + vec2(0, 1))) - bed(index(at - vec2(0, 1)));
    let normal = vec3(-x * water.tall, 2.0 * water.spacing, -z * water.tall);
    return sent(place(at, bed(index(at))), normal, vec3(0.0));
}

// The four sides of the block. Each has two bands: water and ground.
@vertex
fn side_corner(@builtin(vertex_index) vertex: u32, @builtin(instance_index) band: u32) -> Sent {
    let side = band >> 1u;
    let last = vec2<i32>(water.size) - 1;
    let along = i32(vertex >> 1u);
    var at = vec2(min(along, last.x), 0);
    var normal = vec3(0.0, 0.0, -1.0);
    if side == 1u {
        at = vec2(min(along, last.x), last.y);
        normal = vec3(0.0, 0.0, 1.0);
    } else if side == 2u {
        at = vec2(0, min(along, last.y));
        normal = vec3(-1.0, 0.0, 0.0);
    } else if side == 3u {
        at = vec2(last.x, min(along, last.y));
        normal = vec3(1.0, 0.0, 0.0);
    }
    let bottom = max(bed(index(at)), water.base);
    let top = max(level(at), bottom);
    var height = select(top, bottom, (vertex & 1u) == 1u);
    if (band & 1u) == 1u {
        height = select(bottom, water.base, (vertex & 1u) == 1u);
    }
    return sent(place(at, height), normal, vec3(top, bottom, f32(band & 1u)));
}

@vertex
fn facet_corner(@builtin(vertex_index) vertex: u32) -> Sent {
    let facet = facets[vertex / 3u];
    let normal = cross(
        facet.corners[1].xyz - facet.corners[0].xyz,
        facet.corners[2].xyz - facet.corners[0].xyz,
    );
    return sent(facet.corners[vertex % 3u].xyz, normal, facet.colour.rgb);
}

fn sky(along: vec3<f32>) -> vec3<f32> {
    let up = clamp(along.y, 0.0, 1.0);
    let far = mix(vec3(0.50, 0.55, 0.60), vec3(0.075, 0.16, 0.34), pow(up, 0.42));
    let near = max(dot(along, SUN), 0.0);
    return far + vec3(1.0, 0.72, 0.42) * (0.22 * pow(near, 10.0));
}

fn hash(at: vec2<f32>) -> f32 {
    return fract(sin(dot(at, vec2(12.9898, 78.233))) * 43758.547);
}

// What land looks like at a height, for a slope.
fn soil(at: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    let height = at.y / water.tall;
    let sand = vec3(0.50, 0.40, 0.26);
    let grass = vec3(0.105, 0.17, 0.052);
    let rock = vec3(0.19, 0.175, 0.16);
    let high = height / max(water.shore, 1e-6);
    var own = mix(sand, grass, smoothstep(0.8, 1.6, high));
    own = mix(own, rock, smoothstep(5.0, 9.0, high));
    // Too steep for anything to grow.
    own = mix(own, rock, smoothstep(0.35, 0.6, 1.0 - normal.y));
    // Wet sand is darker.
    own *= mix(0.62, 1.0, smoothstep(0.0, 0.35, high));
    return own;
}

fn lit(own: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    let sun = max(dot(normal, SUN), 0.0);
    let open = 0.5 + 0.5 * normal.y;
    return own * (vec3(1.75, 1.55, 1.25) * sun + vec3(0.30, 0.36, 0.45) * open);
}

fn bed_at(flat: vec2<f32>) -> f32 {
    let at = flat / water.spacing - 0.5;
    let low = floor(at);
    let part = at - low;
    let i = vec2<i32>(low);
    return mix(
        mix(bed(index(i)), bed(index(i + vec2(1, 0))), part.x),
        mix(bed(index(i + vec2(0, 1))), bed(index(i + vec2(1, 1))), part.x),
        part.y,
    );
}

@fragment
fn fill_surface(in: Sent) -> @location(0) vec4<f32> {
    if water.has_ground == 1u && in.extra.x <= water.dry {
        discard;
    }
    let along = normalize(in.at - water.eye);
    var normal = normalize(in.normal);
    if dot(normal, along) > 0.0 {
        normal = normalize(normal - 1.02 * dot(normal, along) * along);
    }
    // Schlick, for water.
    let facing = max(-dot(normal, along), 0.0);
    let mirror = 0.02 + 0.98 * pow(1.0 - facing, 5.0);
    var bounced = reflect(along, normal);
    bounced.y = abs(bounced.y);
    // The sun is small, but a little haze is around it.
    let near = max(dot(bounced, SUN), 0.0);
    let shine = pow(near, 2600.0) * 5.0 + pow(near, 160.0) * 0.16;

    let down = refract(along, normal, 1.0 / 1.333);
    var below = water.body;
    if water.has_ground == 1u {
        // Where the ray meets the ground. The heights are the true ones here.
        let depth = in.at.y / water.tall;
        let sinks = max(-down.y, 0.15);
        var far = in.extra.x / sinks;
        for (var i = 0; i < 4; i++) {
            far = max(depth - bed_at(in.at.xz + down.xz * far), 0.0) / sinks;
        }
        let flat = in.at.xz + down.xz * far;
        let e = water.spacing;
        let slope = vec2(
            bed_at(flat + vec2(e, 0.0)) - bed_at(flat - vec2(e, 0.0)),
            bed_at(flat + vec2(0.0, e)) - bed_at(flat - vec2(0.0, e)),
        ) * water.tall;
        let floor_normal = normalize(vec3(-slope.x, 2.0 * e, -slope.y));
        let height = depth - far * sinks;
        let seen = lit(soil(vec3(flat.x, height * water.tall, flat.y), floor_normal), floor_normal);
        // Crests gather light on the ground, and troughs spread it.
        let gather = -in.extra.y / (water.spacing * water.spacing) * in.extra.x * 0.25;
        let caustic = clamp(1.0 / max(1.0 - gather, 0.35), 0.6, 2.4);
        let left = exp(-water.murky * (far + in.extra.x));
        below = seen * caustic * left + water.body * (1.0 - left);
    }
    // Light that comes through the crests of waves.
    let crest = clamp(in.extra.z / max(water.swell, 1e-6), -1.0, 1.5);
    below *= 1.0 + 0.35 * crest;
    below += water.body * max(dot(normal, SUN), 0.0) * 0.35;

    var colour = mix(below, sky(bounced), mirror) + vec3(1.0, 0.86, 0.66) * shine;
    if water.foam > 0.0 {
        var slope = -in.normal.xz / in.normal.y;
        var steep = length(slope);
        if water.has_ground == 1u {
            // A film that runs down a hill is as steep as the hill, but doesn't break.
            let at = in.at.xz;
            let e = water.spacing;
            slope -= water.tall * 0.5 / e * vec2(
                bed_at(at + vec2(e, 0.0)) - bed_at(at - vec2(e, 0.0)),
                bed_at(at + vec2(0.0, e)) - bed_at(at - vec2(0.0, e)),
            );
            steep = min(steep, length(slope));
        }
        steep /= water.tall;
        var white = smoothstep(water.foam, 2.5 * water.foam, steep);
        white *= 0.75 + 0.25 * hash(floor(in.at.xz / water.spacing * 2.0));
        colour = mix(colour, vec3(0.80, 0.86, 0.90), 0.85 * white);
    }
    return vec4(colour, 1.0);
}

@fragment
fn fill_ground(in: Sent) -> @location(0) vec4<f32> {
    let normal = normalize(in.normal);
    return vec4(lit(soil(in.at, normal), normal), 1.0);
}

@fragment
fn fill_side(in: Sent) -> @location(0) vec4<f32> {
    let height = in.at.y / water.tall;
    let light = 0.62 + 0.38 * max(dot(in.normal, normalize(vec3(-0.5, 0.0, 0.86))), 0.0);
    if in.extra.z > 0.5 {
        let deep = clamp((in.extra.y - height) / max(in.extra.y - water.base, 1e-6), 0.0, 1.0);
        let own = mix(vec3(0.20, 0.15, 0.10), vec3(0.055, 0.045, 0.040), sqrt(deep));
        return vec4(own * light, 1.0);
    }
    let down = max(in.extra.x - height, 0.0);
    let left = exp(-water.murky * down * 1.5);
    var own = water.body * (0.55 + 1.5 * left) + vec3(0.05, 0.13, 0.15) * left;
    let edge = down * water.tall / max(length(in.at - water.eye) / water.height, 1e-9);
    own += vec3(0.35, 0.50, 0.55) * exp(-0.35 * edge);
    return vec4(own * light, 1.0);
}

@fragment
fn fill_facet(in: Sent, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let along = normalize(in.at - water.eye);
    var normal = normalize(in.normal);
    if dot(normal, along) > 0.0 {
        normal = -normal;
    }
    return vec4(lit(in.extra, normal), 1.0);
}

struct Far {
    @builtin(position) clip: vec4<f32>,
    @location(0) at: vec2<f32>,
}

@vertex
fn sky_corner(@builtin(vertex_index) i: u32) -> Far {
    var out: Far;
    out.at = vec2(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0);
    // Behind everything.
    out.clip = vec4(out.at, 0.0, 1.0);
    return out;
}

@fragment
fn fill_sky(in: Far) -> @location(0) vec4<f32> {
    let up = 0.5 + 0.5 * in.at.y;
    let colour = mix(vec3(0.040, 0.050, 0.066), vec3(0.012, 0.018, 0.033), up);
    let away = length(in.at * vec2(0.8, 1.0) - vec2(0.0, 0.1));
    return vec4(colour * (1.25 - 0.45 * away), 1.0);
}
