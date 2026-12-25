
fn first_met(start: vec3<f32>, along: vec3<f32>, nearest: f32, furthest: f32) -> Met {
    return rays_search(start, along, nearest, furthest, false);
}

fn anything_met(start: vec3<f32>, along: vec3<f32>, nearest: f32, furthest: f32) -> bool {
    return rays_search(start, along, nearest, furthest, true).distance >= 0.0;
}
