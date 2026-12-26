// What all ways to search have in common.

struct Met {
    distance: f32,      // -1 if nothing was met
    placed: u32,
    part: u32,
    across: vec2<f32>,  // how much the second and third corner of a triangle count
}

struct RayInForm {
    start: vec3<f32>,
    along: vec3<f32>,
}
