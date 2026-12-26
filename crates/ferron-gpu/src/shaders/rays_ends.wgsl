
fn first_met_of(kinds: u32, start: vec3<f32>, along: vec3<f32>, nearest: f32, furthest: f32) -> Met {
    return rays_search(kinds, start, along, nearest, furthest, false);
}

fn anything_met_of(kinds: u32, start: vec3<f32>, along: vec3<f32>, nearest: f32, furthest: f32) -> bool {
    return rays_search(kinds, start, along, nearest, furthest, true).distance >= 0.0;
}

fn first_met(start: vec3<f32>, along: vec3<f32>, nearest: f32, furthest: f32) -> Met {
    return first_met_of(0xffu, start, along, nearest, furthest);
}

fn anything_met(start: vec3<f32>, along: vec3<f32>, nearest: f32, furthest: f32) -> bool {
    return anything_met_of(0xffu, start, along, nearest, furthest);
}
