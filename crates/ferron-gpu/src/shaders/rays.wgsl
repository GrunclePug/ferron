// What all ways to search have in common.

struct Met {
    distance: f32,      // -1 if nothing was met
    placed: u32,
    part: u32,
    across: vec2<f32>,  // how much the second and third corner of a triangle count
}

// A copy of a form.
struct Placing {
    x: vec4<f32>,       // rows of the matrix from the world to the form
    y: vec4<f32>,
    z: vec4<f32>,
    root: u32,          // where its tree begins
    parts: u32,         // where its parts are in the order
    count: u32,
    triangles: u32,
}

@group(RAYS_GROUP) @binding(0) var<storage, read> rays_placings: array<Placing>;

struct RayInForm {
    start: vec3<f32>,
    along: vec3<f32>,
}

// The same ray in the coordinates of a form. Its distances stay the same.
fn ray_in_form(placed: u32, start: vec3<f32>, along: vec3<f32>) -> RayInForm {
    if RAYS_SINGLE {
        return RayInForm(start, along);
    }
    let to_form = rays_placings[placed];
    let place = vec4(start, 1.0);
    return RayInForm(
        vec3(dot(to_form.x, place), dot(to_form.y, place), dot(to_form.z, place)),
        vec3(dot(to_form.x.xyz, along), dot(to_form.y.xyz, along), dot(to_form.z.xyz, along)),
    );
}
