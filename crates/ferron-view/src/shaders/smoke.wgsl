// Smoke, fire and flows in a box, with the light that they take away, scatter and give off, and
// solid things among them.

struct Scene {
    // The place of the camera. The last part is 1 if rays spread out from there, 0 if they are
    // parallel.
    eye: vec4<f32>,
    // From the middle of the picture to its right and upper edge.
    right: vec4<f32>,
    up: vec4<f32>,
    ahead: vec4<f32>,
    // Cells along each axis, and what to show: 0 for smoke, 1 for heat, 2 for eddies.
    cells: vec4<u32>,
    // Towards the sun, a unit vector, and how bright white things are that face it.
    sun: vec4<f32>,
    // The light from everywhere else.
    sky: vec4<f32>,
    background: vec4<f32>,
    // Smoke, and fuel.
    colours: array<vec4<f32>, 2>,
    // The numbers at both ends of the map.
    range: vec2<f32>,
    thickness: f32,
    flame: f32,
    // Kelvin far away, and at the end of the table of what glows.
    kelvin: vec2<f32>,
    cell_size: f32,
    // The side of a pixel at a distance of 1, or everywhere for parallel rays.
    pixel: f32,
    // Height of the floor, and the distance of the lines on it; 0 for no floor.
    floor: vec2<f32>,
    // How bright the edges of the box are.
    edges: f32,
    things: u32,
}

// A box with round edges, a capsule if only one of the numbers in `half` isn't 0, or a ball.
struct Thing {
    place: vec3<f32>,
    round: f32,
    half: vec3<f32>,
    pad: f32,
    turn: vec4<f32>,
    colour: vec4<f32>,
}

// The fire in one of 8 x 8 x 8 parts of the box.
struct Glow {
    middle: vec3<f32>,
    pad: f32,
    // Light in each direction.
    light: vec3<f32>,
    pad2: f32,
}

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage, read> values: array<f32>;
@group(0) @binding(2) var<storage, read> map: array<vec4<f32>, 256>;
@group(0) @binding(3) var<storage, read> things: array<Thing>;
@group(0) @binding(4) var<storage, read_write> glows_out: array<Glow, 512>;
@group(0) @binding(5) var<storage, read> glows: array<Glow, 512>;
@group(0) @binding(6) var medium_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(7) var tint_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(8) var light_out: texture_storage_3d<rgba16float, write>;
// Light given off in a length of 1, and how much is taken away there.
@group(0) @binding(9) var medium: texture_3d<f32>;
// The part of what is taken away that goes on in another direction.
@group(0) @binding(10) var tint: texture_3d<f32>;
// Light from everywhere but the sun, and how much is in the way of the sun.
@group(0) @binding(11) var light: texture_3d<f32>;
@group(0) @binding(12) var between: sampler;

const PI = 3.14159265;

fn size() -> vec3<f32> {
    return vec3<f32>(scene.cells.xyz) * scene.cell_size;
}

fn number(at: vec3<i32>) -> u32 {
    let inside = vec3<u32>(clamp(at, vec3(0), vec3<i32>(scene.cells.xyz) - 1));
    return inside.x + scene.cells.x * (inside.y + scene.cells.y * inside.z);
}

fn velocity(at: vec3<i32>) -> vec3<f32> {
    let i = 4u * number(at);
    return vec3(values[i], values[i + 1u], values[i + 2u]);
}

fn colour_of(part: f32) -> vec3<f32> {
    let at = clamp(part, 0.0, 1.0) * 255.0;
    let low = u32(min(at, 254.0));
    return mix(map[low].rgb, map[low + 1u].rgb, at - f32(low));
}

// How strong an eddy is: the root of how much more the flow turns than it shears, which is zero
// along flat walls (Hunt, Wray and Moin 1988).
fn eddy(at: vec3<i32>) -> f32 {
    let x = velocity(at + vec3(1, 0, 0)) - velocity(at - vec3(1, 0, 0));
    let y = velocity(at + vec3(0, 1, 0)) - velocity(at - vec3(0, 1, 0));
    let z = velocity(at + vec3(0, 0, 1)) - velocity(at - vec3(0, 0, 1));
    let both = dot(vec3(x.x, y.y, z.z), vec3(x.x, y.y, z.z))
        + 2.0 * (x.y * y.x + x.z * z.x + y.z * z.y);
    return sqrt(max(-0.5 * both, 0.0)) / (2.0 * scene.cell_size);
}

@compute @workgroup_size(4, 4, 4)
fn fill(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= scene.cells.xyz) {
        return;
    }
    let at = vec3<i32>(id);
    let i = 4u * number(at);
    var glow = vec3(0.0);
    var own = scene.colours[0].rgb;
    var dark = 0.0;
    if scene.cells.w == 0u {
        let smoke = max(values[i], 0.0);
        let fuel = max(values[i + 2u], 0.0);
        dark = scene.thickness * (smoke + fuel);
        own = mix(own, scene.colours[1].rgb, fuel / max(smoke + fuel, 1e-9));
        if scene.flame > 0.0 {
            let kelvin = scene.kelvin.x * (1.0 + values[i + 1u]);
            // What takes light away also gives it off (Kirchhoff's law).
            glow = scene.flame * scene.thickness * smoke * colour_of(kelvin / scene.kelvin.y);
        }
    } else if scene.cells.w == 1u {
        let part = (values[i + 1u] - scene.range.x) / (scene.range.y - scene.range.x);
        // Only what is much hotter or colder than the middle shows.
        let off = smoothstep(0.35, 1.0, abs(2.0 * part - 1.0));
        dark = scene.thickness * off * off;
        own = colour_of(part);
    } else {
        dark = scene.thickness * smoothstep(1.0, 2.5, eddy(at) / scene.range.x);
        // The middle of an eddy hardly moves, but it has to show.
        own = colour_of(0.25 + 0.75 * length(velocity(at)) / scene.range.y);
    }
    // More than this looks the same, and could be too much for 16 bits.
    dark = min(dark, 40.0 / scene.cell_size);
    textureStore(medium_out, at, vec4(min(glow, vec3(6e4)), dark));
    textureStore(tint_out, at, vec4(own, 1.0));
}

@compute @workgroup_size(4, 4, 4)
fn gather(@builtin(global_invocation_id) id: vec3<u32>) {
    let wide = (scene.cells.xyz + 7u) / 8u;
    let first = id * wide;
    let end = min(first + wide, scene.cells.xyz);
    var sum = vec3(0.0);
    var middle = vec3(0.0);
    var weight = 0.0;
    for (var z = first.z; z < end.z; z++) {
        for (var y = first.y; y < end.y; y++) {
            for (var x = first.x; x < end.x; x++) {
                let glow = textureLoad(medium, vec3(x, y, z), 0).rgb;
                sum += glow;
                let bright = glow.r + glow.g + glow.b;
                middle += bright * (vec3(f32(x), f32(y), f32(z)) + 0.5);
                weight += bright;
            }
        }
    }
    var out: Glow;
    if weight > 0.0 {
        out.middle = middle / weight * scene.cell_size;
        out.light = sum * scene.cell_size * scene.cell_size * scene.cell_size;
    }
    glows_out[id.x + 8u * (id.y + 8u * id.z)] = out;
}

fn turn_back(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(-q.xyz, v);
    return v + q.w * t + cross(-q.xyz, t);
}

fn distance_to(i: u32, at: vec3<f32>) -> f32 {
    let own = turn_back(things[i].turn, at - things[i].place);
    let out = abs(own) - things[i].half;
    return length(max(out, vec3(0.0))) + min(max(out.x, max(out.y, out.z)), 0.0) - things[i].round;
}

// The distance to the closest thing, and which it is.
fn closest(at: vec3<f32>) -> vec2<f32> {
    var best = vec2(1e9, 0.0);
    for (var i = 0u; i < scene.things; i++) {
        let away = distance_to(i, at);
        if away < best.x {
            best = vec2(away, f32(i));
        }
    }
    return best;
}

// How much is in the way from a place in the box on.
fn in_the_way(start: vec3<f32>, way: vec3<f32>, steps: u32) -> f32 {
    let box = size();
    let stride = 1.1 * max(box.x, max(box.y, box.z)) / f32(steps);
    var sum = 0.0;
    for (var i = 0u; i < steps; i++) {
        let at = start + way * (f32(i) + 0.5) * stride;
        if any(at < vec3(0.0)) || any(at > box) {
            break;
        }
        sum += textureSampleLevel(medium, between, at / box, 0.0).a * stride;
        if scene.things > 0u {
            sum += 6.0 * clamp(0.5 - closest(at).x / stride, 0.0, 1.0);
        }
    }
    return sum;
}

// Light that comes from the fire and goes on in every direction alike.
fn from_fire(at: vec3<f32>) -> vec3<f32> {
    let box = size() / 8.0;
    // What a part of the box gives off comes from all of it.
    let spread = 0.08 * dot(box, box);
    var sum = vec3(0.0);
    for (var i = 0; i < 512; i++) {
        if glows[i].light.r > 0.0 {
            let off = glows[i].middle - at;
            sum += glows[i].light / (dot(off, off) + spread);
        }
    }
    return sum;
}

@compute @workgroup_size(4, 4, 4)
fn shine(@builtin(global_invocation_id) id: vec3<u32>) {
    let count = textureDimensions(light_out);
    if any(id >= count) {
        return;
    }
    let at = (vec3<f32>(id) + 0.5) / vec3<f32>(count) * size();
    let sun = in_the_way(at, scene.sun.xyz, 48u);
    let above = in_the_way(at, vec3(0.0, 1.0, 0.0), 24u);
    var around = scene.sky.rgb * (0.35 + 0.65 * exp(-0.6 * above));
    if scene.flame > 0.0 {
        around += from_fire(at) / (4.0 * PI);
    }
    textureStore(light_out, vec3<i32>(id), vec4(around, min(sun, 6e4)));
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
    out.at = at;
    return out;
}

// The part of the light that turns by an angle with this cosine (Henyey and Greenstein 1941).
fn turned(cosine: f32, forward: f32) -> f32 {
    let square = forward * forward;
    return (1.0 - square) / (4.0 * PI * pow(1.0 + square - 2.0 * forward * cosine, 1.5));
}

// The same after it was scattered any number of times, roughly: every time, less of it is left,
// but it gets further and cares less about where it came from (Wrenninge and others 2013).
fn scattered(cosine: f32, before: f32) -> f32 {
    var sum = 0.0;
    var part = 1.0;
    var reach = 1.0;
    var forward = 0.45;
    for (var i = 0; i < 4; i++) {
        sum += part * turned(cosine, forward) * exp(-reach * before);
        part *= 0.65;
        reach *= 0.4;
        forward *= 0.5;
    }
    return sum;
}

// Where a ray enters a box and leaves it again.
fn through_box(from_place: vec3<f32>, way: vec3<f32>) -> vec2<f32> {
    let slope = 1.0 / select(way, vec3(1e-9), abs(way) < vec3(1e-9));
    let a = -from_place * slope;
    let b = (size() - from_place) * slope;
    let low = min(a, b);
    let high = max(a, b);
    return vec2(max(max(low.x, low.y), max(low.z, 0.0)), min(high.x, min(high.y, high.z)));
}

// The part of the light of the sun that gets to a surface.
fn lit(at: vec3<f32>, normal: vec3<f32>) -> f32 {
    let way = scene.sun.xyz;
    var part = 1.0;
    if scene.things > 0u {
        var along = 0.02 * scene.cell_size;
        let start = at + normal * 0.05 * scene.cell_size;
        for (var i = 0; i < 40; i++) {
            let away = closest(start + way * along).x;
            part = min(part, 0.5 + 12.0 * away / along);
            if part <= 0.0 || away > 1e3 * scene.cell_size {
                break;
            }
            along += max(abs(away), 0.1 * scene.cell_size);
        }
        part = smoothstep(0.0, 1.0, clamp(part, 0.0, 1.0));
    }
    let box = through_box(at, way);
    if part > 0.0 && box.y > box.x {
        let stride = (box.y - box.x) / 32.0;
        var sum = 0.0;
        for (var i = 0; i < 32; i++) {
            let place = at + way * (box.x + (f32(i) + 0.5) * stride);
            sum += textureSampleLevel(medium, between, place / size(), 0.0).a;
        }
        part *= exp(-0.8 * sum * stride);
    }
    return part;
}

fn shade(colour: vec3<f32>, at: vec3<f32>, normal: vec3<f32>, way: vec3<f32>, gloss: f32) -> vec3<f32> {
    let sun = scene.sun.xyz;
    let facing = max(dot(normal, sun), 0.0);
    var direct = 0.0;
    var shine = 0.0;
    if facing > 0.0 {
        direct = facing * lit(at, normal);
        shine = gloss * direct * pow(max(dot(normal, normalize(sun - way)), 0.0), 60.0);
    }
    var open = 1.0;
    if scene.things > 0u {
        // Less light gets into corners.
        let reach = 0.08 * scene.cell_size * f32(scene.cells.y);
        open = 0.35 + 0.65 * clamp(closest(at + normal * reach).x / reach, 0.0, 1.0);
    }
    var sum = scene.sky.rgb * open * (0.75 + 0.25 * normal.y) + scene.sun.w * direct;
    if scene.flame > 0.0 {
        let box = size() / 8.0;
        let spread = 0.08 * dot(box, box);
        for (var i = 0; i < 512; i++) {
            if glows[i].light.r > 0.0 {
                let off = glows[i].middle - at;
                let square = dot(off, off) + spread;
                sum += glows[i].light * max(dot(normal, off), 0.0) / (PI * square * sqrt(square));
            }
        }
    }
    return colour * sum + shine * scene.sun.w;
}

// How much of a pixel is on a line, for lines `apart` from each other and a pixel this wide.
fn lines(at: vec2<f32>, apart: f32, wide: f32) -> f32 {
    let off = abs(fract(at / apart - 0.5) - 0.5) * apart / wide;
    let on = clamp(1.0 - off, vec2(0.0), vec2(1.0));
    return max(on.x, on.y) * clamp(1.0 - 3.0 * wide / apart, 0.0, 1.0);
}

struct Hit {
    colour: vec3<f32>,
    along: f32,
}

fn pixel_at(along: f32) -> f32 {
    return scene.pixel * mix(1.0, along, scene.eye.w);
}

// What a ray meets behind the smoke.
fn surface(from_place: vec3<f32>, way: vec3<f32>) -> Hit {
    var hit: Hit;
    hit.colour = scene.background.rgb;
    hit.along = 1e9;
    let box = size();
    if scene.floor.y > 0.0 && way.y < -1e-6 {
        let along = (scene.floor.x - from_place.y) / way.y;
        if along > 0.0 {
            let at = from_place + way * along;
            let wide = pixel_at(along) / max(-way.y, 0.08);
            let line = max(lines(at.xz, scene.floor.y, wide) * 0.4, lines(at.xz, 5.0 * scene.floor.y, wide));
            let own = mix(vec3(0.06, 0.066, 0.08), vec3(0.14, 0.155, 0.19), line);
            let far = distance(at.xz, 0.5 * box.xz) / length(box);
            let colour = shade(own, at, vec3(0.0, 1.0, 0.0), way, 0.0);
            hit.colour = mix(colour, scene.background.rgb, smoothstep(0.7, 4.0, far));
            hit.along = along;
        }
    }
    if scene.things == 0u {
        return hit;
    }
    // Walk along the ray, never further than to the closest thing.
    var along = 0.0;
    // The place where the ray gets closest to something, in pixels.
    var near = 1e9;
    var place = 0.0;
    for (var i = 0; i < 90 && along < hit.along; i++) {
        let away = closest(from_place + way * along).x;
        let pixels = away / pixel_at(along);
        if pixels < near {
            near = pixels;
            place = along;
        }
        if pixels < 0.05 || away > 1e6 {
            break;
        }
        along += away;
    }
    // An edge covers a part of a pixel.
    let covered = clamp(1.0 - near, 0.0, 1.0);
    if covered > 0.0 && place < hit.along {
        let at = from_place + way * place;
        let which = u32(closest(at).y);
        let step = vec2(1.0, -1.0) * max(0.5 * pixel_at(place), 1e-4 * scene.cell_size);
        let normal = normalize(step.xyy * distance_to(which, at + step.xyy)
            + step.yyx * distance_to(which, at + step.yyx)
            + step.yxy * distance_to(which, at + step.yxy)
            + step.xxx * distance_to(which, at + step.xxx));
        let colour = shade(things[which].colour.rgb, at, normal, way, 0.25);
        hit.colour = mix(hit.colour, colour, covered);
        if covered > 0.5 {
            hit.along = place;
        }
    }
    return hit;
}

// How bright the edges of the box are along a ray, and how far away.
fn edges(from_place: vec3<f32>, way: vec3<f32>, end: f32) -> f32 {
    let box = size();
    var sum = 0.0;
    for (var axis = 0; axis < 3; axis++) {
        let b = (axis + 1) % 3;
        let c = (axis + 2) % 3;
        // How close the ray gets to a line along the axis.
        let flat = vec2(way[b], way[c]);
        let square = max(dot(flat, flat), 1e-12);
        for (var i = 0; i < 4; i++) {
            let line = vec2(f32(i & 1) * box[b], f32(i >> 1u) * box[c]);
            let off = line - vec2(from_place[b], from_place[c]);
            let along = dot(off, flat) / square;
            let height = from_place[axis] + along * way[axis];
            let wide = pixel_at(along);
            if along > 0.0 && along < end + wide && height > -wide && height < box[axis] + wide {
                sum = max(sum, clamp(1.3 - distance(off, flat * along) / wide, 0.0, 1.0));
            }
        }
    }
    return sum * scene.edges;
}

@fragment
fn see(in: Corner) -> @location(0) vec4<f32> {
    let off = scene.right.xyz * in.at.x + scene.up.xyz * in.at.y;
    let from_place = scene.eye.xyz + off * (1.0 - scene.eye.w);
    let way = normalize(scene.ahead.xyz + off * scene.eye.w);
    let hit = surface(from_place, way);
    let box = through_box(from_place, way);
    let end = min(box.y, hit.along);
    var sum = vec3(0.0);
    var left = 1.0;
    if end > box.x {
        let steps = clamp(ceil((end - box.x) / (0.8 * scene.cell_size)), 1.0, 512.0);
        let stride = (end - box.x) / steps;
        // Start somewhere else in every pixel, or the steps show (Jimenez 2014).
        let start = fract(52.9829189 * fract(dot(in.clip.xy, vec2(0.06711056, 0.00583715))));
        let cosine = dot(way, scene.sun.xyz);
        for (var i = 0.0; i < steps; i += 1.0) {
            let at = (from_place + way * (box.x + (i + start) * stride)) / size();
            let here = textureSampleLevel(medium, between, at, 0.0);
            if here.a > 1e-5 {
                let own = textureSampleLevel(tint, between, at, 0.0).rgb;
                let around = textureSampleLevel(light, between, at, 0.0);
                let sun = PI * scene.sun.w * scattered(cosine, around.a);
                let part = 1.0 - exp(-here.a * stride);
                // The light that this step adds, with what it takes away from itself
                // (Hillaire 2015).
                sum += left * part * (own * (around.rgb + sun) + here.rgb / here.a);
                left *= 1.0 - part;
                if left < 0.002 {
                    break;
                }
            }
        }
    }
    var colour = sum + left * hit.colour;
    if scene.edges > 0.0 {
        colour += left * edges(from_place, way, hit.along) * vec3(0.55, 0.65, 0.85);
    }
    return vec4(colour, 1.0);
}
