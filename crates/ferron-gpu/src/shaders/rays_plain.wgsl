// Try everything.

@group(RAYS_GROUP) @binding(2) var<storage, read> rays_order: array<u32>;

fn rays_search(kinds: u32, start: vec3<f32>, along: vec3<f32>, nearest: f32, furthest: f32, any: bool) -> Met {
    var met = Met(-1.0, 0u, 0u, vec2(0.0));
    let copies = rays_copies();
    for (var placed = 0u; placed < copies; placed++) {
        if (rays_kinds(placed) & kinds) == 0u {
            continue;
        }
        let ray = ray_in_form(placed, start, along);
        let first = copies + rays_parts(placed);
        let count = rays_count(placed);
        for (var i = 0u; i < count; i++) {
            rays_try(&met, placed, first + i, first - copies + i, ray, nearest, furthest);
            if any && met.distance >= 0.0 {
                return met;
            }
        }
    }
    return met;
}
