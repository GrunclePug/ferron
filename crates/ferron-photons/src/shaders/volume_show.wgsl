// The film as a picture: linear Rec. 709 with the white balance of the camera, and an outline
// around the chosen thing.

struct Show {
    // XYZ to Rec. 709, by columns.
    to_red: vec4<f32>,
    to_green: vec4<f32>,
    to_blue: vec4<f32>,
    size: vec2<f32>,
    passes: f32,
    paths: f32,
    chosen: u32,
    // Part of the film in a clear picture, or of `light` if that is a moment in slow motion.
    share: f32,
    // Grains of a laser: how many patterns lie on each other, and how much of the light has them.
    patterns: u32,
    strength: f32,
    // X, Y and Z of white light.
    white: vec3<f32>,
    slow: u32,
    // For the grains: directions that stay when the camera turns, half of the width and of the height of
    // the picture one unit ahead, and the waves.
    across: vec3<f32>,
    pad_b: u32,
    along: vec3<f32>,
    pad_c: u32,
    edge: vec2<f32>,
    pad_d: vec2<f32>,
    places: array<vec4<f32>, PLACES>,
}

@group(0) @binding(0) var<uniform> show: Show;
@group(0) @binding(1) var<storage, read> film: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> splats: array<u32>;
// A picture from a denoiser, as parts of white.
@group(0) @binding(3) var clear: texture_2d<f32>;
// The noisy one that it comes from, with one more than the number of the first thing in w.
@group(0) @binding(4) var light: texture_2d<f32>;

struct Corner {
    @builtin(position) place: vec4<f32>,
    @location(0) at: vec2<f32>,
}

@vertex
fn corner(@builtin(vertex_index) index: u32) -> Corner {
    let at = vec2(f32((index << 1u) & 2u), f32(index & 2u));
    return Corner(vec4(at * vec2(2.0, -2.0) + vec2(-1.0, 1.0), 0.0, 1.0), at);
}

fn pixel_at(at: vec2<i32>) -> u32 {
    let size = vec2<i32>(show.size);
    let inside = clamp(at, vec2(0), size - 1);
    return u32(inside.y * size.x + inside.x);
}

fn film_at(at: vec2<i32>) -> vec3<f32> {
    let pixel = pixel_at(at);
    var xyz = film[pixel].xyz;
    for (var i = 0u; i < 3u; i++) {
        let slot = 6u * pixel + 2u * i;
        xyz[i] += (f32(splats[slot + 1u]) * 65536.0 + f32(splats[slot]) / 65536.0);
    }
    return xyz / max(show.passes, 1.0);
}

fn colour_of(at: vec2<i32>) -> vec3<f32> {
    return on_screen(film_at(at));
}

fn on_screen(xyz: vec3<f32>) -> vec3<f32> {
    let colour = vec3(dot(show.to_red.xyz, xyz), dot(show.to_green.xyz, xyz), dot(show.to_blue.xyz, xyz));
    // Pure colours of the spectrum are outside of what a screen can show. Mix in grey of the
    // same brightness until none is negative.
    let least = min(colour.x, min(colour.y, colour.z));
    if least < 0.0 {
        let grey = max(xyz.y, 0.0);
        return max(mix(vec3(grey), colour, clamp(grey / max(grey - least, 1e-12), 0.0, 1.0)), vec3(0.0));
    }
    return colour;
}

@fragment
fn picture(in: Corner) -> @location(0) vec4<f32> {
    let at = in.at * show.size - 0.5;
    let low = floor(at);
    let part = at - low;
    let base = vec2<i32>(low);
    var colour = vec3(0.0);
    if all(part < vec2(0.01)) {
        colour = colour_of(base);
    } else {
        colour = mix(
            mix(colour_of(base), colour_of(base + vec2(1, 0)), part.x),
            mix(colour_of(base + vec2(0, 1)), colour_of(base + vec2(1, 1)), part.x),
            part.y,
        );
    }
    colour *= speckle(in.at, abs(vec2(dpdx(in.at.x), dpdy(in.at.y))));
    if show.chosen > 0u {
        let here = vec2<i32>(round(at));
        var inside = 0;
        for (var y = -1; y <= 1; y++) {
            for (var x = -1; x <= 1; x++) {
                inside += i32(u32(film[pixel_at(here + vec2(x, y))].w) == show.chosen);
            }
        }
        if inside > 0 && inside < 9 {
            colour = mix(colour, vec3(1.0, 0.55, 0.1), 0.85);
        }
    }
    return vec4(colour, 1.0);
}

// A picture between its pixels.
fn between_pixels(texture: texture_2d<f32>, place: vec2<f32>) -> vec3<f32> {
    let size = vec2<i32>(textureDimensions(texture));
    let at = place * vec2<f32>(size) - 0.5;
    let base = vec2<i32>(floor(at));
    let part = at - floor(at);
    var corners: array<vec3<f32>, 4>;
    for (var i = 0; i < 4; i++) {
        corners[i] = textureLoad(texture, clamp(base + vec2(i & 1, i >> 1u), vec2(0), size - 1), 0).rgb;
    }
    return mix(mix(corners[0], corners[1], part.x), mix(corners[2], corners[3], part.x), part.y);
}

// A pixel of the film for a clear picture. A path that comes to the disc of the Sun by chance makes
// its pixel white for thousands of passes. So a pixel can't be far brighter than all others around it
// and the clear picture, which knows of glints that are there in every pass.
fn calm_film_at(at: vec2<i32>, clear: f32) -> vec3<f32> {
    let xyz = film_at(at);
    var others = clear;
    for (var i = 0; i < 9; i++) {
        if i != 4 {
            others = max(others, film_at(at + vec2(i % 3, i / 3) - 1).y);
        }
    }
    return xyz * min(4.0 * others / max(xyz.y, 1e-20), 1.0);
}

// A clear picture of any size, mixed with the film, or in slow motion with the light that it was made
// from.
@fragment
fn clear_picture(in: Corner) -> @location(0) vec4<f32> {
    var xyz = show.white * between_pixels(clear, in.at);
    if show.slow != 0u {
        xyz = mix(xyz, show.white * between_pixels(light, in.at), show.share);
    } else if show.share > 0.0 {
        xyz = mix(xyz, calm_film_at(vec2<i32>(in.at * show.size), xyz.y), show.share);
    }
    var colour = on_screen(xyz) * speckle(in.at, abs(vec2(dpdx(in.at.x), dpdy(in.at.y))));
    if show.chosen > 0u {
        let size = vec2<i32>(textureDimensions(light));
        let here = vec2<i32>(in.at * vec2<f32>(size));
        var inside = 0;
        for (var y = -1; y <= 1; y++) {
            for (var x = -1; x <= 1; x++) {
                let there = clamp(here + vec2(x, y), vec2(0), size - 1);
                inside += i32(u32(textureLoad(light, there, 0).w) == show.chosen);
            }
        }
        if inside > 0 && inside < 9 {
            colour = mix(colour, vec3(1.0, 0.55, 0.1), 0.85);
        }
    }
    return vec4(colour, 1.0);
}
