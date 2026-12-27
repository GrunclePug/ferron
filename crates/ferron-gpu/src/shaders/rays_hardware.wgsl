// Let the hardware search. It asks the shader where a ray meets the shape in a box. Copies carry their
// own number, because the hardware counts only those that are there.

@group(RAYS_GROUP) @binding(4) var rays_scene: acceleration_structure;

fn rays_search(kinds: u32, start: vec3<f32>, along: vec3<f32>, nearest: f32, furthest: f32, any: bool) -> Met {
    var met = Met(-1.0, 0u, 0u, vec2(0.0));
    var query: ray_query;
    if !RAYS_BOXES {
        // The hardware needs no answers from the shader, and may stop at the first triangle if any will do.
        let flags = select(RAY_FLAG_FORCE_OPAQUE, RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_TERMINATE_ON_FIRST_HIT, any);
        rayQueryInitialize(&query, rays_scene, RayDesc(flags, kinds, nearest, furthest, start, along));
        rayQueryProceed(&query);
        let best = rayQueryGetCommittedIntersection(&query);
        if best.kind == RAY_QUERY_INTERSECTION_TRIANGLE {
            met = Met(best.t, best.instance_custom_data, best.primitive_index, best.barycentrics);
        }
        return met;
    }
    rayQueryInitialize(&query, rays_scene, RayDesc(RAY_FLAG_NONE, kinds, nearest, furthest, start, along));
    while rayQueryProceed(&query) {
        let near = rayQueryGetCandidateIntersection(&query);
        if near.kind != RAY_QUERY_INTERSECTION_AABB {
            continue;
        }
        let ray = ray_in_form(near.instance_custom_data, start, along);
        var reach = select(furthest, met.distance, met.distance >= 0.0);
        if RAYS_TRIANGLES {
            let best = rayQueryGetCommittedIntersection(&query);
            if best.kind != RAY_QUERY_INTERSECTION_NONE {
                reach = min(reach, best.t);
            }
        }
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
