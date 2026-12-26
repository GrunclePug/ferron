// A triangle, in the order of the tree.
struct Face {
    corner: vec3<f32>,
    number: u32,
    side: vec3<f32>,
    other_side: vec3<f32>,
}

@group(RAYS_GROUP) @binding(3) var<storage, read> rays_faces: array<Face>;

fn rays_triangle(found: ptr<function, Met>, face: u32, ray: RayInForm, nearest: f32, reach: f32) {
    // Moller and Trumbore 1997.
    let part = rays_faces[face];
    (*found).part = part.number;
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
            (*found).distance = distance;
            (*found).across = vec2(second, third);
        }
    }
}
