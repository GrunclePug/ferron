// What `volume_guides_optics.wgsl` has, for scenes without optics.

fn start_sheen() {
}

fn goes_through(
    hit: Hit, place: vec3<f32>, along: vec3<f32>, way: f32, solids: ptr<function, u32>, left: ptr<function, vec3<f32>>,
) -> bool {
    return false;
}

fn coat_colour(hit: Hit, place: vec3<f32>, along: vec3<f32>, way: f32, solids: u32, left: vec3<f32>) -> vec3<f32> {
    return vec3(-1.0);
}

fn dressed(found: Found, thing: u32, place: vec3<f32>, cosine: f32) -> Found {
    return found;
}

fn ends_ray(thing: u32) -> bool {
    return false;
}

fn with_sheen(found: Found) -> Found {
    return found;
}
