// Polarisation of the paths from the lamps, where they stop.

// Numbers from -1 to 1 in 15 bits each. As the bits of an `f32`, this is always a usual number, so that no
// driver changes it on its way.
fn pack_two(x: f32, y: f32) -> u32 {
    let both = vec2<u32>(round(16384.0 + 16000.0 * clamp(vec2(x, y), vec2(-1.0), vec2(1.0))));
    return (both.y << 16u) | both.x;
}

// The marks of all paths are followed by their polarisations, two in the room of a mark.
fn leave_polar(slot: u32, back: vec3<f32>) {
    // The frame has to follow from the direction as the mark holds it.
    let along = -unpack_direction(pack_direction(back));
    let there = seen_from(polar, along, frame(along)[0]);
    let room = settings.paths * settings.slots + slot / 2u;
    let q = vec2(pack_two(there.q.x, there.q.y), pack_two(there.q.z, there.q.w));
    let u = vec2(pack_two(there.u.x, there.u.y), pack_two(there.u.z, there.u.w));
    let v = vec2(pack_two(there.v.x, there.v.y), pack_two(there.v.z, there.v.w));
    // Another path may write the other half at the same time.
    if (slot & 1u) == 0u {
        marks[room].place = bitcast<vec3<f32>>(vec3(q, u.x));
        marks[room].about = u.y;
        marks[room].normal = v.x;
        marks[room].back = v.y;
    } else {
        marks[room].fixed = bitcast<f32>(q.x);
        marks[room].turning = bitcast<f32>(q.y);
        marks[room].light = bitcast<vec4<f32>>(vec4(u, v));
    }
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
