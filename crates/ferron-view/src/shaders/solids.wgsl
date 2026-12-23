// Solid things: flat with a border in 2D, lit and with shadows in 3D.

struct Scene {
    camera: mat4x4<f32>,
    // From the world to the shadow map.
    light: mat4x4<f32>,
    eye: vec3<f32>,
    // 1 in 3D, 0 in 2D.
    deep: f32,
    towards_light: vec3<f32>,
    // Height of the floor.
    floor: f32,
    background: vec3<f32>,
    // How far from the centre things cast shadows.
    reach: f32,
    centre: vec3<f32>,
    // Side of a pixel of the shadow map in the world.
    texel: f32,
}

@group(0) @binding(0) var<uniform> scene: Scene;
@group(1) @binding(0) var shadows: texture_depth_2d;
@group(1) @binding(1) var nearer: sampler_comparison;

struct Corner {
    // `Vertex` in `solids.rs`.
    @location(0) core: vec3<f32>,
    @location(1) round: vec3<f32>,
    @location(2) normal: vec3<f32>,
    // In 2D: 0 on the outline, 1 on the inner side of the border, 2 inside.
    @location(3) part: f32,
    // `Solid` in `solids.rs`.
    @location(4) position: vec3<f32>,
    @location(5) radius: f32,
    @location(6) rotation: vec4<f32>,
    @location(7) half: vec3<f32>,
    @location(8) border: f32,
    @location(9) colour: vec3<f32>,
}

struct Lit {
    @builtin(position) clip: vec4<f32>,
    @location(0) at: vec3<f32>,
    @location(1) normal: vec3<f32>,
    // Where on a ball or a disc this is, with a radius of 1.
    @location(2) on_ball: vec3<f32>,
    @location(3) part: f32,
    @location(4) @interpolate(flat) colour: vec3<f32>,
    // Whether to draw a stripe.
    @location(5) @interpolate(flat) stripe: f32,
}

fn turn(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

// Where a corner is in the world.
fn place(corner: Corner) -> vec3<f32> {
    var half = corner.half;
    var radius = corner.radius;
    if corner.part > 0.0 && scene.deep == 0.0 {
        // On the inner side of the border.
        radius -= corner.border;
        if corner.radius > 0.0 {
            half = max(half + min(radius, 0.0), vec3(0.0));
            radius = max(radius, 0.0);
        }
    }
    let own = corner.core * half + corner.round * radius;
    return corner.position + turn(corner.rotation, own);
}

@vertex
fn solid(corner: Corner) -> Lit {
    var out: Lit;
    out.at = place(corner);
    out.clip = scene.camera * vec4(out.at, 1.0);
    var normal = corner.normal;
    if corner.radius == 0.0 {
        // Its mesh was stretched, which tilts slopes the other way.
        normal = normalize(normal / max(corner.half, vec3(1e-6)));
    }
    out.normal = turn(corner.rotation, normal);
    out.on_ball = corner.round;
    out.part = corner.part;
    out.colour = corner.colour;
    out.stripe = select(0.0, 1.0, corner.radius > 0.0 && all(corner.half == vec3(0.0)));
    return out;
}

@vertex
fn shadow(corner: Corner) -> @builtin(position) vec4<f32> {
    return scene.light * vec4(place(corner), 1.0);
}

// How much of the light gets to a place.
fn lit(at: vec3<f32>, normal: vec3<f32>) -> f32 {
    // Look a little above the surface, so that it doesn't shade itself.
    let slant = 1.0 - max(dot(normal, scene.towards_light), 0.0);
    let above = at + normal * scene.texel * (1.0 + 2.5 * slant) + scene.towards_light * scene.texel;
    let place = (scene.light * vec4(above, 1.0)).xyz;
    let uv = vec2(place.x, -place.y) * 0.5 + 0.5;
    if any(uv <= vec2(0.0)) || any(uv >= vec2(1.0)) || place.z >= 1.0 || place.z <= 0.0 {
        return 1.0;
    }
    let pixel = 1.0 / vec2<f32>(textureDimensions(shadows));
    var sum = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let near = uv + vec2(f32(x), f32(y)) * pixel;
            sum += textureSampleCompareLevel(shadows, nearer, near, place.z);
        }
    }
    return sum / 9.0;
}

fn shade(colour: vec3<f32>, at: vec3<f32>, normal: vec3<f32>, gloss: f32) -> vec3<f32> {
    let light = scene.towards_light;
    let towards_eye = normalize(scene.eye - at);
    let facing = dot(normal, light);
    var direct = 0.0;
    var shine = 0.0;
    if facing > 0.0 {
        direct = facing * lit(at, normal);
        let halfway = normalize(light + towards_eye);
        shine = gloss * direct * pow(max(dot(normal, halfway), 0.0), 50.0);
    }
    // The sky is brighter than what is below.
    let around = 0.24 + 0.12 * normal.y;
    return colour * (around + 0.8 * direct) + shine;
}

@fragment
fn fill_solid(in: Lit, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    var colour = in.colour;
    if scene.deep == 0.0 {
        // The stripe goes from the middle to the edge.
        let across = abs(in.on_ball.y) - 0.09;
        let stripe = in.stripe * select(0.0, clamp(0.5 - across / fwidth(across), 0.0, 1.0), in.on_ball.x > 0.0);
        let border = step(in.part, 1.0);
        return vec4(colour * mix(0.32, 1.0, max(border, stripe)), 1.0);
    }
    let across = abs(normalize(in.on_ball + vec3(1e-9)).y) - 0.22;
    let stripe = in.stripe * clamp(0.5 - across / max(fwidth(across), 1e-6), 0.0, 1.0);
    colour = mix(colour, vec3(0.75), stripe * 0.8);
    var normal = normalize(in.normal);
    // Both sides of thin things have the same colour.
    if dot(normal, scene.eye - in.at) < 0.0 {
        normal = -normal;
    }
    return vec4(shade(colour, in.at, normal, 0.25), 1.0);
}

struct Floor {
    @builtin(position) clip: vec4<f32>,
    @location(0) at: vec3<f32>,
}

// How many times as far as the shadows the floor goes on.
const FLOOR = 6.0;

@vertex
fn floor(@builtin(vertex_index) vertex: u32) -> Floor {
    var corners = array(
        vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
        vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0),
    );
    let at = scene.centre.xz + corners[vertex] * scene.reach * FLOOR;
    var out: Floor;
    out.at = vec3(at.x, scene.floor, at.y);
    out.clip = scene.camera * vec4(out.at, 1.0);
    return out;
}

// How much of a pixel is on a line, for lines `apart` from each other.
fn lines(at: vec2<f32>, apart: f32) -> f32 {
    let place = at / apart;
    let wide = fwidth(place);
    let off = abs(fract(place - 0.5) - 0.5) / wide;
    let on = clamp(1.0 - off, vec2(0.0), vec2(1.0));
    // They would only flicker where they are close together.
    let shown = clamp(1.0 - 3.0 * wide, vec2(0.0), vec2(1.0));
    return max(on.x * shown.x, on.y * shown.y);
}

@fragment
fn fill_floor(in: Floor) -> @location(0) vec4<f32> {
    let line = max(lines(in.at.xz, 1.0) * 0.4, lines(in.at.xz, 5.0));
    let colour = mix(vec3(0.045, 0.052, 0.068), vec3(0.11, 0.125, 0.16), line);
    let shaded = shade(colour, in.at, vec3(0.0, 1.0, 0.0), 0.0);
    let far = distance(in.at.xz, scene.centre.xz) / scene.reach;
    return vec4(mix(shaded, scene.background, smoothstep(0.8, FLOOR, far)), 1.0);
}
