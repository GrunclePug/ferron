// Names and small helpers that all shaders share.

// Light, or how much of it is left, in four bands of wavelengths.
alias Light = vec4<f32>;

const PI = 3.14159265358979;
const NONE = 0xffffffffu;
// Furthest that rays go, in metres.
const FAR = 1e6;

// PCG in four dimensions (Jarzynski and Olano 2020): four random numbers from 0 up to, but not
// including, 1. The last part of `dice` counts. Each line needs what the one before it made, or the
// numbers of one path are nearly the same.
fn roll(dice: ptr<function, vec4<u32>>) -> vec4<f32> {
    (*dice).w += 1u;
    var v = *dice * 1664525u + 1013904223u;
    v.x += v.y * v.w;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v.w += v.y * v.z;
    v ^= v >> vec4(16u);
    v.x += v.y * v.w;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v.w += v.y * v.z;
    return vec4<f32>(v >> vec4(8u)) * 0x1p-24;
}

fn square(x: f32) -> f32 {
    return x * x;
}

// How bright light looks.
fn bright(light: Light) -> f32 {
    return dot(light, SEEN_Y);
}

// Linear Rec. 709. Pure colours have parts below 0.
fn to_colour(light: Light) -> vec3<f32> {
    return vec3(dot(light, SEEN_RED), dot(light, SEEN_GREEN), dot(light, SEEN_BLUE));
}

// Two directions at right angles to a third (Duff and others 2017).
fn frame(n: vec3<f32>) -> mat3x3<f32> {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    return mat3x3(
        vec3(1.0 + s * n.x * n.x * a, s * b, -s * n.x),
        vec3(b, s + n.y * n.y * a, -n.y),
        n,
    );
}

// A direction around `n`, more often close to it: the chance is the cosine over pi.
fn around(n: vec3<f32>, dice: vec2<f32>) -> vec3<f32> {
    let turn = 2.0 * PI * dice.x;
    let out = sqrt(dice.y);
    return frame(n) * vec3(cos(turn) * out, sin(turn) * out, sqrt(max(1.0 - dice.y, 0.0)));
}

// From the 32 bits of `pack_direction` in `world.rs`.
fn unpack_direction(bits: u32) -> vec3<f32> {
    let p = unpack2x16snorm(bits);
    var v = vec3(p, 1.0 - abs(p.x) - abs(p.y));
    let under = max(-v.z, 0.0);
    v.x -= select(-under, under, v.x >= 0.0);
    v.y -= select(-under, under, v.y >= 0.0);
    return normalize(v);
}

fn pack_direction(v: vec3<f32>) -> u32 {
    let p = v.xy / (abs(v.x) + abs(v.y) + abs(v.z));
    let turned = (1.0 - abs(p.yx)) * select(vec2(-1.0), vec2(1.0), p >= vec2(0.0));
    return pack2x16snorm(select(p, turned, v.z < 0.0));
}

// A place a little off a surface, so that a ray from there doesn't meet the same surface again
// (Waechter and Binder 2019). `n` is on the side to which the ray goes, and `skin` comes from `skin_of`.
fn off(at: vec3<f32>, n: vec3<f32>, skin: f32) -> vec3<f32> {
    let steps = vec3<i32>(256.0 * n);
    let moved = bitcast<vec3<f32>>(bitcast<vec3<i32>>(at) + select(steps, -steps, at < vec3(0.0)));
    let near = select(moved, at + n * (1.0 / 65536.0), abs(at) < vec3(1.0 / 32.0));
    return select(near, at + n * skin, dot(near - at, n) < skin);
}

// How far rays can be wrong about where a triangle is. Its size counts, and how far it is from the origins
// of the world and of its form, with the few bits that numbers have there (after van Antwerpen 2023).
fn skin_of(at: vec3<f32>, n: vec3<f32>, corner: vec3<f32>, side: vec3<f32>, other: vec3<f32>, origin: vec3<f32>) -> f32 {
    let sides = max(abs(side), abs(other));
    let size = max(max(sides.x, sides.y), sides.z);
    return 2.4e-7 * dot(abs(n), size + abs(at) + abs(corner) + abs(origin));
}
