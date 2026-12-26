// What `volume_crystal.wgsl` has, for scenes without crystals.

fn is_crystal(thing: u32) -> bool {
    return false;
}

fn cross_crystal(walk: ptr<function, Walk>, hit: Hit, eye: bool) -> bool {
    return false;
}

fn crystal_left(solids: u32, along: vec3<f32>, distance: f32) -> Light {
    return Light(1.0);
}
