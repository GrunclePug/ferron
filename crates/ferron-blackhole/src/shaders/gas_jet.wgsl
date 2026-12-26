// The wall of a jet: `Jet` in gas.rs. gas[0] is its density, heat, field and opening, and gas[1]
// its thickness, speed and the radius where it stands still.

fn matter_at(place: Place) -> Matter {
    let a = s.hole.x;
    let r = place.radius;
    let z = place.direction.z;
    let wide = max(place.wide, 1e-4);
    // 1 - |cos θ| without the loss of digits near the axis.
    let open = wide * wide / (1.0 + abs(z));
    let sheet = pow(r, 0.75) * open;
    let part = (sheet / s.gas[0].w - 1.0) / s.gas[1].x;
    let still = s.gas[1].z;
    var speed = s.gas[1].y * (1.0 - still / r);
    if r <= still {
        speed = -sqrt(2.0 / r * (1.0 - r / still));
    }
    let side = select(-1.0, 1.0, z >= 0.0);
    let slope = -0.75 * open / (r * wide) * side;

    // Without spin around the axis: `streaming` in gas.rs.
    let sigma = sigma_at(r, z);
    let delta = delta_at(r);
    let out = sigma * speed;
    let square = r * r + a * a;
    let turn = a * place.wide;
    let aside = out * out * slope * slope;
    let rest = r * r + a * a * z * z + aside;
    let energy = sqrt((delta * rest + out * out) / (square * square - delta * turn * turn));
    let lead = energy * square;
    var flow = (lead + out) / delta;
    if out <= 0.0 {
        flow = (rest + energy * energy * turn * turn) / (lead - out);
    }
    let velocity = vec4<f32>(
        lead + 2.0 * r * flow - turn * turn * energy,
        out,
        out * slope,
        turn * (flow - energy),
    ) / sigma;
    let along = vec4<f32>(0.0, 1.0, slope, 0.0) * side;
    return Matter(
        s.gas[0].x * pow(0.1 * r, -1.5) * exp(-0.5 * part * part),
        s.gas[0].y,
        velocity,
        field_along(place, velocity, along, s.gas[0].z * pow(0.1 * r, -1.25)),
    );
}

fn stride_at(ray: Ray) -> f32 {
    let wide = length(ray.n.xy);
    let sheet = pow(ray.v, -0.75) * wide * wide / (1.0 + abs(ray.n.z));
    let off = abs(sheet / s.gas[0].w - 1.0);
    return clamp(0.3 * max(s.gas[1].x, 0.5 * off) * wide, 0.01, 0.12);
}
