// Let the hardware search among triangles. `proof.rs` knows this text word by word and lets it go without the checks of
// `wgpu`, so it has to keep the rules by itself, whatever it is given:
//
// * All numbers of a ray are finite, and it doesn't end before it begins.
// * The best hit is only read once the search is over. The hardware has no questions about triangles that hide
//   everything, so it is over at once. If it did ask, there would be no answer.

fn rays_broken(v: vec3<f32>) -> bool {
    // By their bits, because compilers may believe that such numbers don't occur.
    let powers = bitcast<vec3<u32>>(v) & vec3<u32>(0x7f800000u);
    return powers.x == 0x7f800000u || powers.y == 0x7f800000u || powers.z == 0x7f800000u;
}

fn rays_search(kinds: u32, start: vec3<f32>, along: vec3<f32>, nearest: f32, furthest: f32, any: bool) -> Met {
    var met = Met(-1.0, 0u, 0u, vec2(0.0));
    if rays_broken(start) || rays_broken(along) || !(nearest >= 0.0 && nearest < 3.4e38 && nearest <= furthest) {
        return met;
    }
    // Everything hides what is behind it (1), and if any will do, stop at the first (4).
    var flags = 1u;
    if any {
        flags = 5u;
    }
    var query: ray_query;
    rayQueryInitialize(&query, rays_scene, RayDesc(flags, kinds, nearest, furthest, start, along));
    if rayQueryProceed(&query) {
        return met;
    }
    let best = rayQueryGetCommittedIntersection(&query);
    if best.kind == RAY_QUERY_INTERSECTION_TRIANGLE {
        met = Met(best.t, best.instance_custom_data, best.primitive_index, best.barycentrics);
    }
    return met;
}
