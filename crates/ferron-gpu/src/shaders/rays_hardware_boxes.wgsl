// Let the hardware search. It asks the shader where a ray meets the shape in a box. Copies carry their
// own number, because the hardware counts only those that are there.

fn rays_search(kinds: u32, start: vec3<f32>, along: vec3<f32>, nearest: f32, furthest: f32, any: bool) -> Met {
    var met = Met(-1.0, 0u, 0u, vec2(0.0));
    var query: ray_query;
    rayQueryInitialize(&query, rays_scene, RayDesc(RAY_FLAG_NONE, kinds, nearest, furthest, start, along));
    while rayQueryProceed(&query) {
        let near = rayQueryGetCandidateIntersection(&query);
        if near.kind != RAY_QUERY_INTERSECTION_AABB {
            continue;
        }
        let ray = ray_in_form(near.instance_custom_data, start, along);
        // A triangle can be closer than this, which one may only ask for at the end.
        let reach = select(furthest, met.distance, met.distance >= 0.0);
        let distance = meet(near.instance_custom_data, near.primitive_index, ray.start, ray.along, nearest, reach);
        if distance < nearest || distance > reach {
            continue;
        }
        if met.distance < 0.0 || distance < met.distance || near.instance_custom_data < met.placed
            || (near.instance_custom_data == met.placed && near.primitive_index < met.part) {
            met = Met(distance, near.instance_custom_data, near.primitive_index, vec2(0.0));
            rayQueryGenerateIntersection(&query, distance);
            if any {
                return met;
            }
        }
    }
    if RAYS_TRIANGLES {
        let best = rayQueryGetCommittedIntersection(&query);
        if best.kind == RAY_QUERY_INTERSECTION_TRIANGLE {
            return Met(best.t, best.instance_custom_data, best.primitive_index, best.barycentrics);
        }
    }
    return met;
}
