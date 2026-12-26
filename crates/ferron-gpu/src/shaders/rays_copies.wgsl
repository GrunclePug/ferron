// A copy of a form.
struct Placing {
    x: vec4<f32>,       // rows of the matrix from the world to the form
    y: vec4<f32>,
    z: vec4<f32>,
    root: u32,          // where its tree begins
    parts: u32,         // where its parts are in the order
    count: u32,
    flags: u32,         // the first bit for triangles, and its kinds from bit 8 on
}

@group(RAYS_GROUP) @binding(0) var<storage, read> rays_placings: array<Placing>;

fn rays_copies() -> u32 {
    return arrayLength(&rays_placings);
}

// The same ray in the coordinates of a form. Its distances stay the same.
fn ray_in_form(placed: u32, start: vec3<f32>, along: vec3<f32>) -> RayInForm {
    let to_form = rays_placings[placed];
    let place = vec4(start, 1.0);
    return RayInForm(
        vec3(dot(to_form.x, place), dot(to_form.y, place), dot(to_form.z, place)),
        vec3(dot(to_form.x.xyz, along), dot(to_form.y.xyz, along), dot(to_form.z.xyz, along)),
    );
}

fn rays_root(placed: u32) -> u32 {
    return rays_placings[placed].root;
}

fn rays_parts(placed: u32) -> u32 {
    return rays_placings[placed].parts;
}

fn rays_count(placed: u32) -> u32 {
    return rays_placings[placed].count;
}

fn rays_has_triangles(placed: u32) -> bool {
    return (rays_placings[placed].flags & 1u) == 1u;
}

fn rays_kinds(placed: u32) -> u32 {
    return rays_placings[placed].flags >> 8u;
}
