// A triangle, in the order of the tree.
struct Face {
    corner: vec3<f32>,
    number: u32,
    side: vec3<f32>,
    other_side: vec3<f32>,
}

@group(RAYS_GROUP) @binding(3) var<storage, read> rays_faces: array<Face>;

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
    if RAYS_TRIANGLES && (!RAYS_BOXES || rays_placings[placed].triangles == 1u) {
        // Moller and Trumbore 1997.
        let part = rays_faces[face];
        found.part = part.number;
        let across = cross(ray.along, part.other_side);
        let size = dot(part.side, across);
        if size != 0.0 {
            let start = ray.start - part.corner;
            let second = dot(start, across) / size;
            let turned = cross(start, part.side);
            let third = dot(ray.along, turned) / size;
            let distance = dot(part.other_side, turned) / size;
            if second >= 0.0 && third >= 0.0 && second + third <= 1.0
                && distance >= nearest && distance <= reach {
                found.distance = distance;
                found.across = vec2(second, third);
            }
        }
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
