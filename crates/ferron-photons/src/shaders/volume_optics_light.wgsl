// Polarisation of the paths from the lamps, where they stop.

// The marks of all paths are followed by their polarisations, each in the room of a mark.
fn leave_polar(slot: u32, back: vec3<f32>) {
    // The frame has to follow from the direction as the mark holds it.
    let along = -unpack_direction(pack_direction(back));
    let there = seen_from(polar, along, frame(along)[0]);
    marks[settings.paths * settings.slots + slot] = Mark(
        there.q.xyz, bitcast<u32>(there.q.w), bitcast<u32>(there.u.x), bitcast<u32>(there.u.y),
        there.u.z, there.u.w, there.v,
    );
}

// Part of the light that gets through the filter of the camera, over what it leaves of light without
// polarisation. `light` is what `lobe` gives for the turn towards the eye.
fn polar_show(v: Vertex, out: vec3<f32>, light: Light) -> Light {
    let turn = turned_polar(v, out, light);
    let before = polar;
    let strength = start_polar(-out, true);
    let eye = polar;
    polar = before;
    return strength * turn.light * joined(turn.polar, out, eye);
}
