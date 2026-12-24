// Light without anything that isn't a number, below zero or beyond what 16 bits hold.
fn clean(light: vec3<f32>) -> vec3<f32> {
    return select(vec3(0.0), min(light, vec3(65504.0)), light > vec3(0.0));
}
