// Light without anything that isn't a number or below zero.
fn sound(light: vec3<f32>) -> vec3<f32> {
    return select(vec3(0.0), min(light, vec3(1e30)), light > vec3(0.0));
}

// The same with no more than 16 bits hold. It keeps its colour.
fn clean(light: vec3<f32>) -> vec3<f32> {
    let v = sound(light);
    return v * min(65504.0 / max(max(v.r, v.g), max(v.b, 1.0)), 1.0);
}
