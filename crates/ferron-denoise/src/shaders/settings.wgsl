// What all shaders share. Pictures and features lie in rows from the upper left.

struct Settings {
    // Size of the pictures that come in, of the one that goes out, and of the one that the network
    // sees. The last is a multiple of 32.
    input: vec2<u32>,
    output: vec2<u32>,
    padded: vec2<u32>,
    // How far the picture is shifted within its pixels, to the right and down, now and before.
    shift: vec2<f32>,
    shift_before: vec2<f32>,
    // Pixels that come in for each one that goes out.
    step: vec2<f32>,
    exposure: f32,
    // 1 if there is a picture before this one, else 0.
    before: f32,
    // The most that old pictures may count.
    keep: f32,
    // Depths that differ by less than this part are the same surface.
    same_depth: f32,
    // Size of the picture that came in before.
    input_before: vec2<u32>,
    pad: vec2<u32>,
}

// Pixels on each side of a group.
const SIDE: u32 = 16;

const LARGEST: f32 = 3.4028234e38;

// The place in the picture that came in, for a pixel of the one that goes out.
fn input_place(pixel: vec2<u32>) -> vec2<f32> {
    return (vec2<f32>(pixel) + 0.5) * settings.step + settings.shift;
}

fn catmull_rom(t: f32) -> vec4<f32> {
    return vec4(
        t * (-0.5 + t * (1.0 - 0.5 * t)),
        1.0 + t * t * (-2.5 + 1.5 * t),
        t * (0.5 + t * (2.0 - 1.5 * t)),
        t * t * (-0.5 + 0.5 * t),
    );
}

// The features of the network lie in planes, one for each word of four of them. Pixels next to each
// other are then next to each other in memory, too. Around each plane is an empty border: a vector of
// four pixels left and right, and a row above and below.
fn plane_row(size: vec2<u32>) -> u32 {
    return (size.x + 7) / 8 * 2 + 2;
}

// Vectors in a plane.
fn plane(size: vec2<u32>) -> u32 {
    return plane_row(size) * (size.y + 2);
}

// Where the vector with a pixel is in the first plane.
fn in_plane(size: vec2<u32>, pixel: vec2<u32>) -> u32 {
    return (pixel.y + 1) * plane_row(size) + 1 + pixel.x / 4;
}
