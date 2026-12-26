// One form that stays where it is.

fn rays_copies() -> u32 {
    return 1u;
}

fn ray_in_form(placed: u32, start: vec3<f32>, along: vec3<f32>) -> RayInForm {
    return RayInForm(start, along);
}

fn rays_root(placed: u32) -> u32 {
    return 2u;      // after the room for the tree over the copies
}

fn rays_parts(placed: u32) -> u32 {
    return 0u;
}

fn rays_count(placed: u32) -> u32 {
    return RAYS_COUNT;
}

fn rays_has_triangles(placed: u32) -> bool {
    return RAYS_TRIANGLES;
}

fn rays_kinds(placed: u32) -> u32 {
    return 0xffu;
}
