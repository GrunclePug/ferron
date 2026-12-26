// Stands in for `volume_clock.wgsl` where nobody asks when light arrives. All of this is gone once
// the shader is compiled.

fn start_way(pixel: u32, so_far: f32, all: bool) {}

fn from_afar(lamp: u32) -> f32 {
    return 0.0;
}

fn tick(walk: Walk, length: f32) {}

fn tick_bent(walk: Walk, slowed: f32) {}

fn is_too_late() -> bool {
    return false;
}

fn weigh_kept(weight: f32) {}

fn way_in(v: Vertex, length: f32) -> Light {
    return Light(0.0);
}

fn way_to_lamp(v: Vertex, lamp: u32, at: Aim) -> Light {
    return Light(0.0);
}

fn way_to_sky(walk: Walk, place: vec3<f32>) -> Light {
    return Light(0.0);
}

fn way_of_mark(slot: u32) -> Light {
    return Light(0.0);
}

fn leave_way(slot: u32) {}

fn keep(light: Light, factor: Light, more: Light) -> Light {
    return light;
}

fn keep_splat(pixel: u32, light: Light, v: Vertex, distance: f32) -> Light {
    return light;
}

fn stop_way() {}
