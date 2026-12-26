// What `volume_grating.wgsl` has, for scenes without gratings.

fn is_grating(thing: u32) -> bool {
    return false;
}

fn cross_grating(walk: ptr<function, Walk>, hit: Hit) -> bool {
    return false;
}
