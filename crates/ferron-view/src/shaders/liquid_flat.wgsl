// A liquid in 2D: the particles add up to how full each place is, and its surface is where that is
// a third.

@group(0) @binding(5) var field: texture_2d<f32>;

const EDGE: f32 = 0.35;
// Of a spot, in distances between particles.
const WIDE: f32 = 1.35;

struct Spot {
    @builtin(position) clip: vec4<f32>,
    @location(0) at: vec2<f32>,
    @location(1) @interpolate(flat) colour: vec3<f32>,
}

@vertex
fn spot_corner(
    @builtin(vertex_index) vertex: u32,
    @builtin(instance_index) index: u32,
) -> Spot {
    var out: Spot;
    let own = particle(index);
    if own.look >= LOOKS {
        out.clip = NOWHERE;
        return out;
    }
    out.at = side_of(vertex);
    let place = own.at + vec4(out.at * scene.spacing * WIDE, 0.0, 0.0);
    out.clip = scene.projection * scene.view * place;
    let white = 0.45 * smoothstep(0.0, 1.0, own.speed / scene.fast);
    out.colour = mix(scene.colours[own.look].rgb, vec3(0.8, 0.9, 1.0), white);
    return out;
}

@fragment
fn spot(in: Spot) -> @location(0) vec4<f32> {
    let inside = max(1.0 - dot(in.at, in.at), 0.0);
    // Adds up to 1 where the liquid is full.
    let share = 0.9549297 / (WIDE * WIDE) * inside * inside;
    return vec4(in.colour, 1.0) * share;
}

// How far it is to a thing, seen from the front.
fn away_from(thing: Thing, at: vec2<f32>) -> f32 {
    var form = thing;
    form.half.z = 1e6;
    return outside(form, turn_back(thing.rotation, vec3(at, 0.0) - thing.position));
}

fn nearest_thing(at: vec2<f32>) -> f32 {
    var nearest = 1e6;
    for (var i = 0u; i < scene.things; i++) {
        nearest = min(nearest, away_from(things[i], at));
    }
    return nearest;
}

@fragment
fn flat_picture(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
    let half = vec2(1.0, -1.0) / vec2(scene.projection[0][0], scene.projection[1][1]);
    let at = scene.eye.xy + (pixel.xy / scene.size * 2.0 - 1.0) * half;
    // Side of a pixel in the world.
    let unit = 2.0 * half.x / scene.size.x;

    var colour = scene.background;
    let here = vec2<i32>(pixel.xy);
    let last = vec2<i32>(scene.size) - 1;
    let sum = textureLoad(field, here, 0);
    let right = textureLoad(field, min(here + vec2(1, 0), last), 0).a;
    let left = textureLoad(field, max(here - vec2(1, 0), vec2(0)), 0).a;
    let below = textureLoad(field, min(here + vec2(0, 1), last), 0).a;
    let above = textureLoad(field, max(here - vec2(0, 1), vec2(0)), 0).a;
    let slope = length(vec2(right - left, below - above)) * 0.5;
    // Pixels from the surface.
    let deep = (sum.a - EDGE) / max(slope, 1e-3);
    let cover = clamp(deep + 0.5, 0.0, 1.0);
    if cover > 0.0 {
        let own = sum.rgb / max(sum.a, 1e-4);
        // There is no surface where the liquid touches a thing.
        let open = smoothstep(0.3, 1.0, nearest_thing(at) / scene.spacing);
        let rim = open * (1.0 - smoothstep(1.0, 3.0, deep));
        let body = own * (0.5 + 0.2 * smoothstep(1.0, EDGE, sum.a));
        colour = mix(colour, mix(body, mix(own, vec3(1.0), 0.25), rim), cover);
    }
    for (var i = 0u; i < scene.things; i++) {
        let thing = things[i];
        let away = away_from(thing, at) / unit;
        let border = clamp(away + thing.border / unit + 0.5, 0.0, 1.0);
        colour = mix(
            colour,
            thing.colour * mix(0.32, 1.0, border),
            clamp(0.5 - away, 0.0, 1.0),
        );
    }
    return vec4(colour, 1.0);
}
