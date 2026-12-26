// What `volume_ice.wgsl` has, for scenes without ice in the air. Nothing calls this.

fn ice_lobe(lean: f32, along: vec3<f32>, out: vec3<f32>) -> Lobe {
    return DARK;
}
