// Turns the film into a picture in linear light, with the glare that a bright Sun makes in every
// lens and eye.

struct Develop {
    // Width and height, and one over the number of samples.
    size: vec4<f32>,
    // Half of the picture's width and height at a distance of 1.
    half: vec4<f32>,
    // Where the Sun is, along the camera's right, up and back, and the size of its disc.
    sun: vec4<f32>,
    // Its light in the lens, for an angle of 1 radian.
    glare: vec4<f32>,
    // Where the Earth is when it covers the Sun, and how large it looks.
    earth: vec4<f32>,
    // The light that its air bends to here, in the same way.
    ring: vec4<f32>,
}

@group(0) @binding(0) var<uniform> develop: Develop;
@group(0) @binding(1) var<storage, read> film: array<vec4<f32>>;

@vertex
fn cover(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let corner = vec2<f32>(vec2(index & 1u, index >> 1u)) * 4.0 - 1.0;
    return vec4(corner, 0.0, 1.0);
}

@fragment
fn show(@builtin(position) place: vec4<f32>) -> @location(0) vec4<f32> {
    let pixel = vec2<u32>(place.xy);
    let seen = film[pixel.y * u32(develop.size.x) + pixel.x] * develop.size.z;
    let spot = place.xy / develop.size.xy * 2.0 - 1.0;
    let ray = normalize(vec3(spot.x * develop.half.x, -spot.y * develop.half.y, -1.0));
    let angle = max(atan2(length(cross(ray, develop.sun.xyz)), dot(ray, develop.sun.xyz)),
        develop.sun.w);
    var glare = develop.glare.rgb / (angle * angle);
    if develop.ring.w > 0.5 {
        // The mean over a ring of light, of one over the square of the distance.
        let size = develop.earth.w;
        let pixel = 2.0 * develop.half.y / develop.size.y;
        let away = atan2(length(cross(ray, develop.earth.xyz)), dot(ray, develop.earth.xyz));
        glare += develop.ring.rgb / max(abs(away * away - size * size), 4.0 * size * pixel);
    }
    return vec4(min(seen.rgb + glare, vec3(6.0e4)), seen.a);
}
