// How gas moves around the hole, as in gas.rs.

struct Matter {
    // Electrons in a cm³, and their temperature.
    density: f32,
    heat: f32,
    velocity: vec4<f32>,
    // Magnetic field in gauss, at right angles to the velocity.
    field: vec4<f32>,
};

/// The four-velocity of something that falls in with this energy and spin.
fn falling(place: Place, energy: f32, spin: f32) -> vec4<f32> {
    let a = s.hole.x;
    let r = place.radius;
    let turn = a * place.wide;
    let across = turn * energy - spin * place.wide;
    let part = r * r + across * across + a * a * place.direction.z * place.direction.z;
    let lead = energy * (r * r + a * a) - a * spin * place.wide * place.wide;
    let speed = sqrt(max(lead * lead - delta_at(r) * part, 0.0));
    let flow = part / (lead + speed);
    return vec4<f32>(
        lead + 2.0 * r * flow - turn * across,
        -speed,
        0.0,
        turn * flow - across,
    ) / sigma_at(r, place.direction.z);
}

/// Gas that circles, and `infall` of the way to a free fall. `last` is the last stable orbit.
fn sinking(place: Place, infall: f32, last: f32) -> vec4<f32> {
    let a = s.hole.x;
    let r = max(place.radius, last);
    let v = 1.0 / r;
    let turn = a * v * sqrt(v);
    let share = 1.0 / sqrt(1.0 - 3.0 * v + 2.0 * turn);
    let energy = (1.0 - 2.0 * v + turn) * share;
    let spin = sqrt(r) * (1.0 - 2.0 * turn + a * a * v * v) * share;
    return falling(place, energy + infall * (1.0 - energy), spin * (1.0 - infall));
}

/// The part of `along` that is at right angles to the velocity, with the length `strength`.
fn field_along(place: Place, velocity: vec4<f32>, along: vec4<f32>, strength: f32) -> vec4<f32> {
    let field = along + velocity * dot(lowered(place, velocity), along);
    let size = sqrt(max(dot(lowered(place, field), field), 1e-20));
    return field * (strength / size);
}

/// How fast things circle at a radius.
fn turning(radius: f32) -> f32 {
    return 1.0 / (radius * sqrt(radius) + s.hole.x);
}
