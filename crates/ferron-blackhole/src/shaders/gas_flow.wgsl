// A hot thick flow: `HotFlow` in gas.rs. gas[0] is its density, heat, height and infall, gas[1]
// the constant for its field, and the last stable orbit, and gas[2] the lines of the field.

fn matter_at(place: Place) -> Matter {
    let r = place.radius;
    let z = place.direction.z;
    let part = z / (s.gas[0].z * max(place.wide, 1e-6));
    let density = s.gas[0].x * pow(r, -1.1) * exp(-0.5 * part * part);
    let velocity = sinking(place, s.gas[0].w, s.gas[1].y);
    let side = z / sqrt(z * z + 0.01);
    let along = vec4<f32>(
        0.0,
        s.gas[2].x * side + s.gas[2].y * z,
        -s.gas[2].y * place.wide / r,
        s.gas[2].z / r,
    );
    let strength = sqrt(s.gas[1].x * density / r);
    return Matter(
        density,
        s.gas[0].y * pow(r, -0.84),
        velocity,
        field_along(place, velocity, along, strength),
    );
}

fn stride_at(ray: Ray) -> f32 {
    return clamp(0.35 * s.gas[0].z, 0.03, 0.12);
}
