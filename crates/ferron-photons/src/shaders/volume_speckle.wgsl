// The grains that light of a laser has. `volume/optics/speckle.rs` says what they are.

const PLACES: u32 = 128u;
// The light of a pixel is the mean of this many places along each edge, which fill a `vec4`.
const PARTS: f32 = 4.0;
const STEPS: vec4<f32> = vec4(0.0, 1.0, 2.0, 3.0);

// The direction through a place in the picture, along the two that stay when the camera turns.
fn steady(at: vec2<f32>) -> vec2<f32> {
    let along = normalize(vec3((2.0 * at - 1.0) * vec2(show.edge.x, -show.edge.y), 1.0));
    return vec2(dot(along, show.across), dot(along, show.along));
}

// Waves at the places of a pixel, by its rows: `a` is the wave along one, and `b` down the first column.
fn everywhere(a: vec4<f32>, b: vec4<f32>) -> mat4x4<f32> {
    return mat4x4(a * b.x, a * b.y, a * b.z, a * b.w);
}

fn squares(field: mat4x4<f32>) -> f32 {
    return dot(field[0], field[0]) + dot(field[1], field[1]) + dot(field[2], field[2])
        + dot(field[3], field[3]);
}

// How much brighter than the mean a pixel is. It lies at `at` in the picture and is `pixel` large.
fn speckle(at: vec2<f32>, pixel: vec2<f32>) -> f32 {
    if show.patterns == 0u {
        return 1.0;
    }
    let part = pixel / PARTS;
    let first = at - 0.5 * (pixel - part);
    let here = steady(first);
    let right = steady(first + vec2(part.x, 0.0)) - here;
    let down = steady(first + vec2(0.0, part.y)) - here;
    // The field of each pattern, with its real and its imaginary part.
    var one: array<mat4x4<f32>, 2>;
    var other: array<mat4x4<f32>, 2>;
    for (var i = 0u; i < PLACES; i++) {
        let place = show.places[i];
        let across = dot(place.xy, here) + place.z + STEPS * dot(place.xy, right);
        let along = STEPS * dot(place.xy, down);
        let re = everywhere(cos(across), cos(along)) - everywhere(sin(across), sin(along));
        let im = everywhere(sin(across), cos(along)) + everywhere(cos(across), sin(along));
        one[0] += re;
        one[1] += im;
        // The same waves with another phase each.
        let turn = vec2(cos(place.w), sin(place.w));
        other[0] += turn.x * re - turn.y * im;
        other[1] += turn.x * im + turn.y * re;
    }
    var light = squares(one[0]) + squares(one[1]);
    // Two patterns share the light, or there is only one.
    if show.patterns == 2u {
        light = 0.5 * (light + squares(other[0]) + squares(other[1]));
    }
    return mix(1.0, light / (f32(PLACES) * PARTS * PARTS), show.strength);
}
