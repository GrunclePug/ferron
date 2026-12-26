// What `volume_optics.wgsl` has, for scenes that don't need it. Nothing calls these.

fn start_polar(along: vec3<f32>, eye: bool) -> f32 {
    return 1.0;
}

fn place_optic(place: vec3<f32>) {
}

fn optic_of(thing: u32) -> u32 {
    return 0u;
}

fn optic_way(solids: u32, start: vec3<f32>, along: vec3<f32>, distance: f32) -> Light {
    return Light(1.0);
}

fn carry_polar(before: vec3<f32>, after: vec3<f32>) {
}

fn cross_optic(walk: ptr<function, Walk>, hit: Hit, eye: bool) -> bool {
    return false;
}

fn optic_shine(thing: u32, cosine: f32) -> Light {
    return Light(0.0);
}

fn polar_turn(v: Vertex, out: vec3<f32>, light: Light) -> Light {
    return Light(1.0);
}

fn polar_aim(v: Vertex, out: vec3<f32>, light: Light) -> Light {
    return Light(1.0);
}

fn polar_sky(along: vec3<f32>) -> Light {
    return Light(1.0);
}

fn cloud_side(from_lamp: bool) {
}

fn cloud_lobe(lean: f32, along: vec3<f32>, out: vec3<f32>) -> Lobe {
    return DARK;
}

fn cloud_choose(lean: f32, along: vec3<f32>, chance: vec2<f32>) -> vec3<f32> {
    return along;
}

fn ice_lobe(lean: f32, along: vec3<f32>, out: vec3<f32>) -> Lobe {
    return DARK;
}
