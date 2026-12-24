// Matter in 3D. Its grains are drawn as balls into a picture of how far away they are, which is
// then smoothed as much as the material asks for and lit like a surface (van der Laan and others
// 2009, "Screen space fluid rendering with curvature flow"; the smoothing follows the idea of
// Truong and Yuksel 2018, "A narrow-range filter for screen-space fluid rendering").

@group(2) @binding(2) var thickness: texture_2d<f32>;
@group(2) @binding(3) var behind: texture_2d<f32>;
@group(2) @binding(4) var between: sampler;

@group(3) @binding(0) var shadows: texture_depth_2d;
@group(3) @binding(1) var nearer: sampler_comparison;

// Pixels for each unit of length, at a distance of 1.
fn scale() -> f32 {
    return scene.projection[1][1] * scene.size.y * 0.5;
}

// --- Grains

struct Grain {
    @builtin(position) clip: vec4<f32>,
    // 1 is the edge of the ball.
    @location(0) at: vec2<f32>,
    // How far from the camera its middle is.
    @location(1) @interpolate(flat) far: f32,
    @location(2) @interpolate(flat) radius: f32,
    @location(3) @interpolate(flat) tint: vec4<f32>,
}

fn nothing() -> Grain {
    var out: Grain;
    out.clip = vec4(0.0, 0.0, 2.0, 1.0);
    return out;
}

// Larger where the surface is smoothed, so that it has no holes.
fn drawn_radius(look: Look) -> f32 {
    return scene.radius * (1.1 + 0.4 * min(look.soft, 1.0));
}

fn side(vertex: u32) -> vec2<f32> {
    return vec2(f32(vertex & 1u), f32(vertex >> 1u)) * 2.0 - 1.0;
}

fn grain(vertex: u32, which: u32, is_clear: bool) -> Grain {
    let look = scene.looks[labels[which] & 15u];
    let middle = scene.view * vec4(place(which), 1.0);
    let far = -middle.z;
    let radius = max(drawn_radius(look), 0.75 * far / scale());
    if (look.clear > 0.0) != is_clear || far < 2.0 * radius {
        return nothing();
    }
    var out: Grain;
    out.at = side(vertex);
    out.clip = scene.projection * (middle + vec4(out.at * radius, 0.0, 0.0));
    out.far = far;
    out.radius = radius;
    out.tint = tint_of(which);
    return out;
}

@vertex
fn opaque_grain(@builtin(vertex_index) vertex: u32, @builtin(instance_index) which: u32) -> Grain {
    return grain(vertex, which, false);
}

@vertex
fn clear_grain(@builtin(vertex_index) vertex: u32, @builtin(instance_index) which: u32) -> Grain {
    return grain(vertex, which, true);
}

struct Ball {
    // How far away it is.
    @location(0) far: f32,
    @location(1) tint: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@fragment
fn fill_grain(in: Grain) -> Ball {
    let left = 1.0 - dot(in.at, in.at);
    if left <= 0.0 {
        discard;
    }
    let far = in.far - in.radius * sqrt(left);
    return Ball(far, in.tint, scene.projection[3].z / far);
}

// How much matter a ray goes through in this grain. Grains fill 0.52 of the space with balls of
// their own radius, so that what they add up to is the thickness of the matter.
@fragment
fn fill_thickness(in: Grain) -> @location(0) vec4<f32> {
    let left = 1.0 - dot(in.at, in.at);
    if left <= 0.0 {
        discard;
    }
    let larger = in.radius / scene.radius;
    let through = 2.0 * scene.radius * sqrt(left) / (0.5236 * larger * larger);
    return vec4(through, 0.0, 0.0, 0.0);
}

struct Shade {
    @builtin(position) clip: vec4<f32>,
    @location(0) at: vec2<f32>,
}

// Grains as discs that face the light.
@vertex
fn grain_shadow(@builtin(vertex_index) vertex: u32, @builtin(instance_index) which: u32) -> Shade {
    let look = scene.looks[labels[which] & 15u];
    var out: Shade;
    out.at = side(vertex);
    let middle = scene.light * vec4(place(which), 1.0);
    // At least one pixel of the shadow map.
    let radius = max(drawn_radius(look), 0.6 * scene.texel) / scene.reach;
    out.clip = middle + vec4(out.at * radius, 0.0, 0.0);
    if look.clear > 0.0 && look.milky < 0.3 {
        // The light goes through.
        out.clip = vec4(0.0, 0.0, 2.0, 1.0);
    }
    return out;
}

@fragment
fn cut_out(in: Shade) {
    if dot(in.at, in.at) > 1.0 {
        discard;
    }
}

// --- Smoothing

// Steps to each side.
const STEPS = 8;

// Furthest to look, in pixels.
const FURTHEST = 48.0;

// `first` is how far away the matter is, 0 where there is none, and `second` its tint. `reach` is
// the part of the whole width that this looks at.
fn smoothed(at: vec2<f32>, axis: vec2<f32>, reach: f32) -> f32 {
    let pixel = vec2<i32>(at);
    let far = textureLoad(first, pixel, 0).r;
    if far == 0.0 {
        return 0.0;
    }
    let material = material_of(textureLoad(second, pixel, 0));
    let all = min(scene.looks[material].soft * scene.radius * scale() / far, FURTHEST);
    let wide = all * reach;
    if wide < 1.0 {
        return far;
    }
    // What is this much nearer is something else in front, and what is further away behind.
    let limit = 5.0 * scene.radius;
    let last = vec2<i32>(scene.size) - 1;
    var sum = far;
    var weights = 1.0;
    for (var i = 1; i <= STEPS; i++) {
        let part = f32(i) / f32(STEPS);
        let away = vec2<i32>(round(axis * wide * part));
        let sides = array(pixel + away, pixel - away);
        var pair = 0.0;
        var both = true;
        for (var j = 0; j < 2; j++) {
            let other = sides[j];
            if any(other < vec2(0)) || any(other > last) {
                both = false;
                break;
            }
            let there = textureLoad(first, other, 0).r;
            if there == 0.0 || there > far + limit
                || material_of(textureLoad(second, other, 0)) != material {
                both = false;
                break;
            }
            pair += max(there, far - limit);
        }
        // Only one side would pull slopes to it.
        if both {
            let weight = exp(-2.5 * part * part);
            sum += weight * pair;
            weights += 2.0 * weight;
        }
    }
    return sum / weights;
}

@fragment
fn smooth_across(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4(smoothed(at.xy, vec2(1.0, 0.0), 1.0), 0.0, 0.0, 0.0);
}

@fragment
fn smooth_up(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4(smoothed(at.xy, vec2(0.0, 1.0), 1.0), 0.0, 0.0, 0.0);
}

// What is between the steps of the others would show as stripes. This reaches two of them far.
const BETWEEN = 2.0 / f32(STEPS);

@fragment
fn finish_across(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4(smoothed(at.xy, vec2(1.0, 0.0), BETWEEN), 0.0, 0.0, 0.0);
}

@fragment
fn finish_up(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4(smoothed(at.xy, vec2(0.0, 1.0), BETWEEN), 0.0, 0.0, 0.0);
}

// --- Light

// How much of the light gets to a place that is `above` a surface.
fn lit(above: vec3<f32>) -> f32 {
    let place = (scene.light * vec4(above, 1.0)).xyz;
    let uv = vec2(place.x, -place.y) * 0.5 + 0.5;
    if any(uv <= vec2(0.0)) || any(uv >= vec2(1.0)) || place.z >= 1.0 || place.z <= 0.0 {
        return 1.0;
    }
    let pixel = 1.0 / vec2<f32>(textureDimensions(shadows));
    var sum = 0.0;
    for (var y = -2; y <= 2; y++) {
        for (var x = -2; x <= 2; x++) {
            let near = uv + vec2(f32(x), f32(y)) * 1.5 * pixel;
            sum += textureSampleCompareLevel(shadows, nearer, near, place.z);
        }
    }
    return sum / 25.0;
}

// The same light as in `solids.wgsl`. `off` is how far above the surface to look for shadows.
fn shade(colour: vec3<f32>, at: vec3<f32>, normal: vec3<f32>, gloss: f32, off: f32) -> vec3<f32> {
    let light = scene.towards_light;
    let towards_eye = normalize(scene.back[3].xyz - at);
    let facing = dot(normal, light);
    var direct = 0.0;
    var shine = 0.0;
    if facing > 0.0 {
        let slant = 1.0 - facing;
        let above = at + normal * (scene.texel * (1.0 + 2.5 * slant) + off)
            + light * (scene.texel + off);
        direct = facing * lit(above);
        let halfway = normalize(light + towards_eye);
        shine = gloss * direct * pow(max(dot(normal, halfway), 0.0), 50.0);
    }
    // The sky is brighter than what is below.
    let around = 0.24 + 0.12 * normal.y;
    return colour * (around + 0.8 * direct) + shine;
}

// --- The surface of matter

// Where a pixel is that shows something `far` away, for the camera.
fn seen_at(at: vec2<f32>, far: f32) -> vec3<f32> {
    let on_picture = (at / scene.size * 2.0 - 1.0) * vec2(1.0, -1.0);
    return vec3(on_picture * far / vec2(scene.projection[0][0], scene.projection[1][1]), -far);
}

// From one pixel to the next, on the side where the surface goes on.
fn along(at: vec2<f32>, axis: vec2<f32>, here: vec3<f32>) -> vec3<f32> {
    let pixel = vec2<i32>(at);
    let last = vec2<i32>(scene.size) - 1;
    let step = vec2<i32>(axis);
    let after = textureLoad(first, min(pixel + step, last), 0).r;
    let before = textureLoad(first, max(pixel - step, vec2(0)), 0).r;
    let far = -here.z;
    let limit = 4.0 * scene.radius;
    let after_off = select(abs(after - far), 1e9, after == 0.0);
    let before_off = select(abs(before - far), 1e9, before == 0.0);
    if min(after_off, before_off) > limit {
        return vec3(axis * vec2(1.0, -1.0), 0.0) * far / scale();
    }
    if after_off < before_off {
        return seen_at(at + axis, after) - here;
    }
    return here - seen_at(at - axis, before);
}

struct Surface {
    // In the world.
    at: vec3<f32>,
    normal: vec3<f32>,
    colour: vec3<f32>,
    look: Look,
}

fn surface(at: vec2<f32>) -> Surface {
    let pixel = vec2<i32>(at);
    let far = textureLoad(first, pixel, 0).r;
    if far == 0.0 {
        discard;
    }
    let tint = textureLoad(second, pixel, 0);
    let here = seen_at(at, far);
    let right = along(at, vec2(1.0, 0.0), here);
    let down = along(at, vec2(0.0, 1.0), here);
    var out: Surface;
    out.look = scene.looks[material_of(tint)];
    out.colour = tint.rgb * tint.rgb;
    out.at = (scene.back * vec4(here, 1.0)).xyz;
    out.normal = (scene.back * vec4(normalize(cross(down, right)), 0.0)).xyz;
    return out;
}

@fragment
fn fill_matter(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let on = surface(at.xy);
    return vec4(shade(on.colour, on.at, on.normal, on.look.gloss, scene.radius), 1.0);
}

@fragment
fn fill_clear(@builtin(position) at: vec4<f32>) -> @location(0) vec4<f32> {
    let on = surface(at.xy);
    let deep = textureLoad(thickness, vec2<i32>(at.xy), 0).r;
    let towards_eye = normalize(scene.back[3].xyz - on.at);
    // Light bends at the surface, so it shows what is next to the place behind it.
    let sideways = (transpose(scene.back) * vec4(on.normal, 0.0)).xy * vec2(1.0, -1.0);
    let far = distance(scene.back[3].xyz, on.at);
    let bent = at.xy - sideways * 0.35 * min(deep, 3.0 * on.look.clear) * scale() / far;
    let through = textureSampleLevel(behind, between, bent / scene.size, 0.0).rgb;
    // What is left of each colour after the way through, and the light that something milky
    // sends back instead of letting it through.
    let passes = pow(max(on.colour, vec3(0.02)), vec3(deep / on.look.clear));
    let back = on.look.milky * (1.0 - exp(-4.0 * deep / on.look.clear));
    let own = shade(on.colour, on.at, on.normal, 0.0, scene.radius);
    var colour = mix(through * passes, own, back);
    // Reflections: the sky, and the light itself.
    let grazing = 1.0 - max(dot(on.normal, towards_eye), 0.0);
    let mirror = on.look.gloss * (0.03 + 0.97 * pow(grazing, 5.0));
    let up = reflect(-towards_eye, on.normal).y;
    let sky = mix(scene.background * 2.0, vec3(0.32, 0.38, 0.48), smoothstep(-0.2, 0.9, up));
    colour = mix(colour, sky, mirror);
    let halfway = normalize(scene.towards_light + towards_eye);
    let shine = pow(max(dot(on.normal, halfway), 0.0), 180.0);
    return vec4(colour + on.look.gloss * 0.8 * shine * lit(on.at + on.normal * 2.0 * scene.radius), 1.0);
}

// --- Solid things

struct Lit {
    @builtin(position) clip: vec4<f32>,
    @location(0) at: vec3<f32>,
    @location(1) normal: vec3<f32>,
    // Where on a ball this is, with a radius of 1.
    @location(2) on_ball: vec3<f32>,
    @location(3) @interpolate(flat) colour: vec3<f32>,
    // Whether to draw a stripe.
    @location(4) @interpolate(flat) stripe: f32,
}

fn corner_at(corner: Corner) -> vec3<f32> {
    let own = corner.core * corner.half + corner.round * corner.radius;
    return corner.position + turn(corner.rotation, own);
}

fn lit_corner(corner: Corner) -> Lit {
    var out: Lit;
    out.at = corner_at(corner);
    out.clip = scene.projection * scene.view * vec4(out.at, 1.0);
    var normal = corner.normal;
    if corner.radius == 0.0 {
        // Its mesh was stretched, which tilts slopes the other way.
        normal = normalize(normal / max(corner.half, vec3(1e-6)));
    }
    out.normal = turn(corner.rotation, normal);
    out.on_ball = corner.round;
    out.colour = corner.colour;
    out.stripe = select(0.0, 1.0, corner.radius > 0.0 && all(corner.half == vec3(0.0)));
    return out;
}

@vertex
fn solid(corner: Corner) -> Lit {
    return lit_corner(corner);
}

// Grains that touch the inside of a glass are drawn larger than they are, and would stick out of
// it. So the inside, whose near half faces away from the camera, is in front of everything that is
// less than this far before it, in radii of a grain.
const PANE: f32 = 3.0;

@vertex
fn inner_glass(corner: Corner) -> Lit {
    var out = lit_corner(corner);
    let far = out.clip.w;
    out.clip.z *= far / max(far - PANE * scene.radius, 0.5 * far);
    return out;
}

@vertex
fn solid_shadow(corner: Corner) -> @builtin(position) vec4<f32> {
    return scene.light * vec4(corner_at(corner), 1.0);
}

@fragment
fn fill_solid(in: Lit) -> @location(0) vec4<f32> {
    let across = abs(normalize(in.on_ball + vec3(1e-9)).y) - 0.22;
    let stripe = in.stripe * clamp(0.5 - across / max(fwidth(across), 1e-6), 0.0, 1.0);
    let colour = mix(in.colour, vec3(0.75), stripe * 0.8);
    var normal = normalize(in.normal);
    // Both sides of thin things have the same colour.
    if dot(normal, scene.back[3].xyz - in.at) < 0.0 {
        normal = -normal;
    }
    return vec4(shade(colour, in.at, normal, 0.25, 0.0), 1.0);
}

// Glass hides little of what is behind it, and more where one looks along it.
@fragment
fn fill_glass(in: Lit) -> @location(0) vec4<f32> {
    let towards_eye = normalize(scene.back[3].xyz - in.at);
    var normal = normalize(in.normal);
    if dot(normal, towards_eye) < 0.0 {
        normal = -normal;
    }
    let grazing = 1.0 - dot(normal, towards_eye);
    let mirror = 0.05 + 0.6 * pow(grazing, 3.0);
    // What faces down mirrors the dark floor, and the rest a bright room.
    let up = reflect(-towards_eye, normal).y;
    let room = in.colour * mix(0.15, 1.0, smoothstep(-0.8, 0.2, up));
    let halfway = normalize(scene.towards_light + towards_eye);
    let shine = 0.7 * pow(max(dot(normal, halfway), 0.0), 120.0);
    return vec4(room * mirror + shine, mirror);
}

// --- The floor, as in `solids.wgsl`

struct Floor {
    @builtin(position) clip: vec4<f32>,
    @location(0) at: vec3<f32>,
}

// How many times as far as the shadows the floor goes on.
const FLOOR = 6.0;

@vertex
fn floor_corner(@builtin(vertex_index) vertex: u32) -> Floor {
    var corners = array(
        vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
        vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0),
    );
    let at = scene.centre.xz + corners[vertex] * scene.reach * FLOOR;
    var out: Floor;
    out.at = vec3(at.x, scene.floor, at.y);
    out.clip = scene.projection * scene.view * vec4(out.at, 1.0);
    return out;
}

// How much of a pixel is on a line, for lines `apart` from each other.
fn lines(at: vec2<f32>, apart: f32) -> f32 {
    let place = at / apart;
    let wide = fwidth(place) * f32(scene.fine);
    let off = abs(fract(place - 0.5) - 0.5) / wide;
    let on = clamp(1.0 - off, vec2(0.0), vec2(1.0));
    // They would only flicker where they are close together.
    let shown = clamp(1.0 - 3.0 * wide, vec2(0.0), vec2(1.0));
    return max(on.x * shown.x, on.y * shown.y);
}

@fragment
fn fill_floor(in: Floor) -> @location(0) vec4<f32> {
    let line = max(lines(in.at.xz, scene.lines) * 0.4, lines(in.at.xz, 5.0 * scene.lines));
    let colour = mix(vec3(0.045, 0.052, 0.068), vec3(0.11, 0.125, 0.16), line);
    let shaded = shade(colour, in.at, vec3(0.0, 1.0, 0.0), 0.0, 0.0);
    let far = distance(in.at.xz, scene.centre.xz) / scene.reach;
    return vec4(mix(shaded, scene.background, smoothstep(0.8, FLOOR, far)), 1.0);
}
