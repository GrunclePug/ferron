// A liquid in 3D, in screen space: the nearest surface of the particles as balls, smoothed, and how
// much liquid there is behind it. Rays bend at the surface and go on to the things and the floor.

@group(0) @binding(5) var balls: texture_depth_2d;
@group(0) @binding(6) var surface: texture_2d<f32>;
@group(0) @binding(7) var amount: texture_2d<f32>;
@group(0) @binding(8) var shade_map: texture_2d<f32>;
@group(0) @binding(9) var smooth_sampler: sampler;
@group(0) @binding(10) var front: texture_2d<f32>;

// Radius of a ball, in distances between particles.
const BALL: f32 = 0.7;
// Of what it adds to the amount of liquid.
const WIDE: f32 = 1.5;

struct Spot {
    @builtin(position) clip: vec4<f32>,
    @location(0) at: vec2<f32>,
    @location(1) @interpolate(flat) dulls: vec3<f32>,
    // How far the middle of the ball is from the camera.
    @location(2) @interpolate(flat) away: f32,
}

fn corner_of(vertex: u32, index: u32, radius: f32) -> Spot {
    var out: Spot;
    let own = particle(index);
    if own.look >= LOOKS {
        out.clip = NOWHERE;
        return out;
    }
    out.at = side_of(vertex);
    let middle = scene.view * own.at;
    out.away = -middle.z;
    out.clip = scene.projection * (middle + vec4(out.at * radius, 0.0, 0.0));
    if out.away <= radius && scene.turned == 0u {
        // Behind the camera.
        out.clip = NOWHERE;
    }
    out.dulls = -log(max(scene.colours[own.look].rgb, vec3(1e-3))) / scene.deep;
    return out;
}

@vertex
fn ball_corner(
    @builtin(vertex_index) vertex: u32,
    @builtin(instance_index) index: u32,
) -> Spot {
    return corner_of(vertex, index, scene.spacing * BALL);
}

@fragment
fn ball(in: Spot) -> @builtin(frag_depth) f32 {
    let off = dot(in.at, in.at);
    if off >= 1.0 {
        discard;
    }
    let away = in.away - scene.spacing * BALL * sqrt(1.0 - off);
    // The projection has the near plane at 1.
    return scene.projection[3][2] / away;
}

@vertex
fn spot_corner(
    @builtin(vertex_index) vertex: u32,
    @builtin(instance_index) index: u32,
) -> Spot {
    return corner_of(vertex, index, scene.spacing * WIDE);
}

// How much it absorbs of each colour, and how much liquid there is.
@fragment
fn spot(in: Spot) -> @location(0) vec4<f32> {
    if in.away > textureLoad(front, vec2<i32>(in.clip.xy), 0).r {
        // Behind a thing.
        discard;
    }
    let inside = max(1.0 - dot(in.at, in.at), 0.0);
    // The volume of a particle, spread out.
    let share = 0.9549297 / (WIDE * WIDE) * inside * inside * scene.spacing;
    return vec4(in.dulls, 1.0) * share;
}

// From depths to distances along the camera, 0 where there is no liquid.
@fragment
fn unpack(@builtin(position) pixel: vec4<f32>) -> @location(0) f32 {
    let depth = textureLoad(balls, vec2<i32>(pixel.xy), 0);
    return select(0.0, scene.projection[3][2] / depth, depth > 0.0);
}

// How far the filter looks at most, in pixels.
const FURTHEST: i32 = 40;

// Narrow-range filter, after Truong and Yuksel (2018): what is much nearer or much further doesn't
// count, and what is in between may slope as it likes.
fn smoothed(pixel: vec2<i32>, along: vec2<i32>) -> f32 {
    let own = textureLoad(surface, pixel, 0).r;
    if own <= 0.0 {
        return 0.0;
    }
    let narrow = 3.0 * scene.spacing;
    let sigma = 1.1 * scene.spacing * scene.projection[1][1] * scene.size.y * 0.5 / own;
    let far = clamp(i32(ceil(2.5 * sigma)), 1, FURTHEST);
    let last = vec2<i32>(scene.size) - 1;
    var low = narrow;
    var high = narrow;
    var sum = own;
    var weights = 1.0;
    for (var i = 1; i <= far; i++) {
        let step = f32(i) / sigma;
        let weight = exp(-0.5 * step * step);
        var both = vec2(0.0);
        for (var side = 0; side < 2; side++) {
            let place = pixel + along * select(-i, i, side == 1);
            if any(place < vec2(0)) || any(place > last) {
                continue;
            }
            both[side] = textureLoad(surface, place, 0).r;
        }
        var used = 0;
        for (var side = 0; side < 2; side++) {
            if both[side] <= 0.0 || both[side] < own - low || both[side] > own + high {
                continue;
            }
            used++;
        }
        // Both sides or none, or the edge would pull the surface over.
        if used < 2 {
            continue;
        }
        for (var side = 0; side < 2; side++) {
            let other = both[side];
            low = max(low, own - other + narrow);
            high = max(high, other - own + narrow);
            sum += weight * other;
            weights += weight;
        }
    }
    return sum / weights;
}

@fragment
fn smooth_across(@builtin(position) pixel: vec4<f32>) -> @location(0) f32 {
    return smoothed(vec2<i32>(pixel.xy), vec2(1, 0));
}

@fragment
fn smooth_down(@builtin(position) pixel: vec4<f32>) -> @location(0) f32 {
    return smoothed(vec2<i32>(pixel.xy), vec2(0, 1));
}

// Pixels that the last round looks at to each side.
const NEXT: i32 = 4;

// Rows and columns that were smoothed one after the other don't agree where the surface folds. This
// evens that out.
@fragment
fn smooth_rest(@builtin(position) pixel: vec4<f32>) -> @location(0) f32 {
    let here = vec2<i32>(pixel.xy);
    let own = textureLoad(surface, here, 0).r;
    if own <= 0.0 {
        return 0.0;
    }
    let last = vec2<i32>(scene.size) - 1;
    var sum = 0.0;
    var weights = 0.0;
    for (var y = -NEXT; y <= NEXT; y++) {
        for (var x = -NEXT; x <= NEXT; x++) {
            let side = vec2(x, y);
            let one = textureLoad(surface, clamp(here + side, vec2(0), last), 0).r;
            let other = textureLoad(surface, clamp(here - side, vec2(0), last), 0).r;
            // Both sides or none, as above.
            let off = max(abs(one - own), abs(other - own)) / scene.spacing;
            if min(one, other) > 0.0 && off < 2.0 {
                let weight = exp(-0.15 * f32(x * x + y * y)) * (1.0 - 0.25 * off * off);
                sum += weight * one;
                weights += weight;
            }
        }
    }
    return sum / weights;
}

const FAR: f32 = 1e6;

struct Hit {
    // Along the ray.
    away: f32,
    normal: vec3<f32>,
    colour: vec3<f32>,
}

// Where a ray meets a thing, or `most` if it doesn't before that.
fn meet(thing: Thing, origin: vec3<f32>, way: vec3<f32>, most: f32) -> f32 {
    let start = turn_back(thing.rotation, origin - thing.position);
    let along = turn_back(thing.rotation, way);
    // Into the box around it, and out again.
    let inverse = 1.0 / (along + select(vec3(0.0), vec3(1e-9), abs(along) < vec3(1e-9)));
    let middle = -start * inverse;
    let wide = abs(inverse) * (thing.half + thing.radius);
    let into = middle - wide;
    let out = middle + wide;
    let first = max(max(into.x, into.y), into.z);
    let last = min(min(out.x, out.y), min(out.z, most));
    if first >= last || first <= 0.0 && thing.radius == 0.0 || last <= 0.0 {
        return most;
    }
    if thing.radius == 0.0 {
        return first;
    }
    var away = max(first, 0.0);
    for (var i = 0; i < 32; i++) {
        let left = outside(thing, start + along * away);
        if left < 1e-4 * scene.reach {
            return away;
        }
        away += left;
        if away >= last {
            break;
        }
    }
    return most;
}

fn normal_of(thing: Thing, at: vec3<f32>) -> vec3<f32> {
    let own = turn_back(thing.rotation, at - thing.position);
    let q = abs(own) - thing.half;
    var out = max(q, vec3(0.0));
    if thing.radius == 0.0 || dot(out, out) == 0.0 {
        let most = max(q.x, max(q.y, q.z));
        out = vec3<f32>(q == vec3(most));
    }
    return turn(thing.rotation, normalize(out * sign(own)));
}

// Whether the sun gets to a place, and in which colour.
fn sunlight(at: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    let origin = at + normal * scene.spacing * 0.05;
    for (var i = 0u; i < scene.things; i++) {
        if meet(things[i], origin, scene.towards_light, FAR) < FAR {
            return vec3(0.0);
        }
    }
    let place = (scene.light * vec4(at, 1.0)).xy;
    let uv = vec2(place.x, -place.y) * 0.5 + 0.5;
    if any(uv <= vec2(0.0)) || any(uv >= vec2(1.0)) {
        return vec3(1.0);
    }
    let passed = textureSampleLevel(shade_map, smooth_sampler, uv, 0.0);
    // Some is lost at the surface.
    return exp(-passed.rgb) * mix(1.0, 0.72, clamp(passed.a / scene.spacing, 0.0, 1.0));
}

fn shade(colour: vec3<f32>, at: vec3<f32>, normal: vec3<f32>) -> vec3<f32> {
    let facing = max(dot(normal, scene.towards_light), 0.0);
    var direct = vec3(0.0);
    if facing > 0.0 {
        direct = facing * sunlight(at, normal);
    }
    // As in `solids.wgsl`.
    return colour * (0.24 + 0.12 * normal.y + 0.8 * direct);
}

// How much of a pixel is on a line, for lines `apart` from each other.
fn lines(at: vec2<f32>, wide: vec2<f32>, apart: f32) -> f32 {
    let off = abs(fract(at / apart - 0.5) - 0.5) * apart / wide;
    let on = clamp(1.0 - off, vec2(0.0), vec2(1.0));
    // They would only flicker where they are close together.
    let shown = clamp(1.0 - 3.0 * wide / apart, vec2(0.0), vec2(1.0));
    return max(on.x * shown.x, on.y * shown.y);
}

// How many times as far as the things the floor goes on.
const FLOOR = 6.0;

struct Seen {
    away: f32,
    colour: vec3<f32>,
}

// How far the nearest thing is, along the camera or the light.
@fragment
fn nearest_thing(@builtin(position) pixel: vec4<f32>) -> @location(0) f32 {
    var origin = scene.eye;
    var straight = ray(pixel.xy);
    if scene.turned == 1u {
        // All rays of the light go the same way.
        let ahead = ray(scene.size / 2.0);
        origin += (straight - ahead);
        straight = ahead;
    }
    let long = length(straight);
    var nearest = FAR;
    for (var i = 0u; i < scene.things; i++) {
        nearest = meet(things[i], origin, straight / long, nearest);
    }
    return nearest / long;
}

// What a ray that comes from `before` away meets, up to `most`. The colour is only right if it is
// nearer than that.
fn look(origin: vec3<f32>, way: vec3<f32>, before: f32, most: f32) -> Seen {
    var nearest = most;
    var which = scene.things;
    for (var i = 0u; i < scene.things; i++) {
        let away = meet(things[i], origin, way, nearest);
        if away < nearest {
            nearest = away;
            which = i;
        }
    }
    var seen = Seen(nearest, scene.background);
    let down = (scene.floor - origin.y) / way.y;
    if down > 0.0 && down < nearest {
        let at = origin + way * down;
        let pixel = (before + down) * 2.0 / (scene.projection[1][1] * scene.size.y);
        let wide = pixel * (1.0 + abs(way.xz) / max(abs(way.y), 1e-3));
        let line = max(lines(at.xz, wide, scene.tile) * 0.4, lines(at.xz, wide, 5.0 * scene.tile));
        // The colours of the floor in `solids.wgsl`.
        let colour = mix(vec3(0.045, 0.052, 0.068), vec3(0.11, 0.125, 0.16), line);
        let shaded = shade(colour, at, vec3(0.0, 1.0, 0.0));
        let far = distance(at.xz, scene.centre.xz) / scene.reach;
        seen = Seen(down, mix(shaded, scene.background, smoothstep(0.8, FLOOR, far)));
    } else if which < scene.things {
        let at = origin + way * nearest;
        seen.colour = shade(things[which].colour, at, normal_of(things[which], at));
    }
    return seen;
}

// What a mirror shows of a room with a large lamp above.
fn mirrored(way: vec3<f32>) -> vec3<f32> {
    let up = way.y * 0.5 + 0.5;
    let room = mix(vec3(0.03, 0.04, 0.055), vec3(0.62, 0.74, 0.92), smoothstep(0.45, 1.0, up));
    let sun = max(dot(way, scene.towards_light), 0.0);
    return room + vec3(1.0, 0.96, 0.9) * (0.35 * pow(sun, 24.0) + 9.0 * pow(sun, 900.0));
}

// Along the ray through a pixel, one unit deep.
fn ray(pixel: vec2<f32>) -> vec3<f32> {
    let at = (pixel / scene.size * 2.0 - 1.0) * vec2(1.0, -1.0);
    let half = vec2(scene.projection[0][0], scene.projection[1][1]);
    let back = transpose(mat3x3(scene.view[0].xyz, scene.view[1].xyz, scene.view[2].xyz));
    return back * vec3(at / half, -1.0);
}

fn surface_at(pixel: vec2<i32>) -> f32 {
    let last = vec2<i32>(scene.size) - 1;
    if any(pixel < vec2(0)) || any(pixel > last) {
        return 0.0;
    }
    return textureLoad(surface, pixel, 0).r;
}

fn place_of(pixel: vec2<i32>, away: f32) -> vec3<f32> {
    return scene.eye + ray(vec2<f32>(pixel) + 0.5) * away;
}

// How the surface slopes along one direction of the picture: towards the side that is most alike.
fn slope(pixel: vec2<i32>, own: f32, along: vec2<i32>) -> vec3<f32> {
    let here = place_of(pixel, own);
    let next = surface_at(pixel + along);
    let last = surface_at(pixel - along);
    let on = select(FAR, abs(next - own), next > 0.0);
    let back = select(FAR, abs(last - own), last > 0.0);
    if on == FAR && back == FAR {
        return ray(vec2<f32>(pixel + along)) - ray(vec2<f32>(pixel));
    }
    if on < 2.0 * back && back < 2.0 * on {
        return place_of(pixel + along, next) - place_of(pixel - along, last);
    }
    if on <= back {
        return place_of(pixel + along, next) - here;
    }
    return here - place_of(pixel - along, last);
}

// Whether what is around a pixel is spray, from 0 to 1: there is hardly any liquid, or the surface
// goes on in no direction.
fn spray_around(pixel: vec2<i32>, own: f32) -> f32 {
    let far = 2.5 * scene.spacing * scene.projection[1][1] * scene.size.y * 0.5 / own;
    let last = vec2<i32>(scene.size) - 1;
    var most = textureLoad(amount, pixel, 0).a;
    var broken = 0.0;
    for (var i = 0u; i < 8u; i++) {
        let angle = f32(i) * 0.3926991;
        let side = vec2<i32>(round(vec2(cos(angle), sin(angle)) * far));
        let one = clamp(pixel + side, vec2(0), last);
        let other = clamp(pixel - side, vec2(0), last);
        most = max(most, max(textureLoad(amount, one, 0).a, textureLoad(amount, other, 0).a));
        let both = vec2(textureLoad(surface, one, 0).r, textureLoad(surface, other, 0).r);
        // Seen from the side, a flat surface has very different depths too.
        let bend = abs(both.x + both.y - 2.0 * own);
        if any(both <= vec2(0.0)) || bend > 2.0 * scene.spacing {
            let off = abs(both - own) > vec2(3.0 * scene.spacing);
            broken += dot(vec2<f32>(off), vec2(0.0625));
        }
    }
    let thin = 1.0 - smoothstep(0.3, 2.5, most / scene.spacing);
    return max(thin, smoothstep(0.7, 0.95, broken));
}

// How much slower light is in the liquid.
const SLOWER: f32 = 1.333;

@fragment
fn deep_picture(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
    let straight = ray(pixel.xy);
    let long = length(straight);
    let way = straight / long;
    let behind = look(scene.eye, way, 0.0, FAR);

    // The surface here or at the next pixels, for a smooth edge.
    var here = vec2<i32>(pixel.xy);
    var cover = 0.0;
    var own = surface_at(here);
    var best = here;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let near = here + vec2(x, y);
            let away = surface_at(near);
            if away > 0.0 {
                cover += f32((2 - abs(x)) * (2 - abs(y))) / 16.0;
                if own <= 0.0 {
                    own = away;
                    best = near;
                }
            }
        }
    }
    if cover == 0.0 || own * long >= behind.away {
        return vec4(behind.colour, 1.0);
    }
    here = best;
    let at = scene.eye + way * own * long;
    var normal = normalize(cross(slope(here, own, vec2(0, 1)), slope(here, own, vec2(1, 0))));
    if dot(normal, way) > 0.0 {
        normal = -normal;
    }

    // Edges are too rough to be mirrors.
    let facing = clamp(-dot(normal, way), 0.2, 1.0);
    let shine = 0.02 + 0.98 * pow(1.0 - facing, 5.0);

    // Through the liquid, as if its other side were parallel to this one.
    let passed = textureLoad(amount, here, 0);
    let thick = max(passed.a, 1e-6);
    let bent = refract(way, normal, 1.0 / SLOWER);
    var inside = look(at, bent, own * long, thick);
    let path = min(inside.away, thick);
    if inside.away >= thick {
        inside = look(at + bent * thick, way, own * long + thick, FAR);
    }
    let left = exp(-passed.rgb * path / thick);
    // Light that comes back from inside has the colour of what goes through a lot of it.
    let own_colour = exp(-passed.rgb / thick * scene.deep);
    let sun = 0.35 + 0.65 * max(dot(normal, scene.towards_light), 0.0);
    let glow = own_colour * scene.haze * sun * (1.0 - exp(-2.0 * path / scene.deep));
    var through = inside.colour * left + glow;
    // A particle on its own is a small drop.
    cover *= smoothstep(0.2, 0.4, thick / scene.spacing);
    // Spray scatters all colours.
    let spray = mix(own_colour, vec3(0.9), 0.65);
    through = mix(through, spray * sun, 0.45 * spray_around(here, own));

    let back = reflect(way, normal);
    let mirror = look(at + normal * scene.spacing * 0.1, back, own * long, FAR);
    let reflected = select(mirrored(back), mirror.colour, mirror.away < FAR);
    let colour = mix(through, reflected, shine);
    return vec4(mix(behind.colour, min(colour, vec3(1.0)), cover), 1.0);
}
