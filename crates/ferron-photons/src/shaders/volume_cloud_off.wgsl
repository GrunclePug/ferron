// What `volume_cloud.wgsl` has, for scenes without clouds of small drops. Nothing calls these.

fn cloud_side(from_lamp: bool) {
}

fn cloud_lobe(lean: f32, along: vec3<f32>, out: vec3<f32>) -> Lobe {
    return DARK;
}

fn cloud_choose(lean: f32, along: vec3<f32>, chance: vec2<f32>) -> vec3<f32> {
    return along;
}

fn cloud_change(lean: f32, along: vec3<f32>, out: vec3<f32>) -> Change {
    return Change(Light(0.0), Light(0.0), Light(0.0), Light(0.0), Light(0.0));
}
