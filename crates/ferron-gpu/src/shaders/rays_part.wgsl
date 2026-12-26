// How far to look: to what was met already.
fn rays_reach(met: ptr<function, Met>, furthest: f32) -> f32 {
    return select(furthest, (*met).distance, (*met).distance >= 0.0);
}

// See if a ray meets a part before anything else. `at` is its place in the order, and `face` the same
// among the triangles.
fn rays_try(met: ptr<function, Met>, placed: u32, at: u32, face: u32, ray: RayInForm,
            nearest: f32, furthest: f32) {
    let reach = rays_reach(met, furthest);
    var found = Met(-1.0, placed, 0u, vec2(0.0));
    if rays_has_triangles(placed) {
        rays_triangle(&found, face, ray, nearest, reach);
    } else if RAYS_BOXES {
        found.part = rays_order[at];
        found.distance = meet(placed, found.part, ray.start, ray.along, nearest, reach);
    }
    if found.distance >= nearest && found.distance <= reach
        && ((*met).distance < 0.0 || found.distance < (*met).distance
            || placed < (*met).placed
            || (placed == (*met).placed && found.part < (*met).part)) {
        *met = found;
    }
}
