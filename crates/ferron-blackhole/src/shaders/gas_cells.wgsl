// Gas in the cells of a simulation: `CellGas` in cells.rs. gas[0] is the inner edge, the outer
// edge, the logarithm of their ratio and how cells are squeezed, gas[1] the density of one in
// electrons in a cm³, the heat for energy over density, gauss, and the most magnetic gas, gas[2]
// both ratios of temperatures, and gas[3] the number of cells along each axis and of snapshots.

// Density, energy, speed and field of each cell, as in `Cell` in cells.rs.
@group(1) @binding(0) var<storage, read> cells: array<array<vec4<f32>, 2>>;
// The time of each snapshot.
@group(1) @binding(1) var<storage, read> snapshots: array<f32>;

fn matter_at(place: Place) -> Matter {
    let a = s.hole.x;
    var none: Matter;
    if place.radius <= s.gas[0].x || place.radius >= s.gas[0].y {
        return none;
    }
    let counts = vec4<i32>(s.gas[3]);
    // y for θ, from a table.
    let y = row(FIRST_SQUEEZE, ROWS_SQUEEZE, acos(clamp(place.direction.z, -1.0, 1.0)) / PI).x;
    let around = fract(atan2(place.direction.y, place.direction.x) / (2.0 * PI));
    let at = vec3<f32>(log(place.radius / s.gas[0].x) / s.gas[0].z, y, around)
        * vec3<f32>(counts.xyz) - 0.5;
    let lower = vec3<i32>(floor(at));
    let share = at - floor(at);

    // The snapshot before and the one after.
    var old = 0;
    var next = 0;
    var part = 0.0;
    if counts.w > 1 {
        var after = counts.w;
        for (var step = 0; step < counts.w; step++) {
            if snapshots[step] > place.time {
                after = step;
                break;
            }
        }
        old = max(after - 1, 0);
        next = min(after, counts.w - 1);
        if after > 0 && after < counts.w {
            part = (place.time - snapshots[old]) / (snapshots[next] - snapshots[old]);
        }
    }
    var one = vec4<f32>(0.0);
    var two = vec4<f32>(0.0);
    let one_snapshot = counts.x * counts.y * counts.z;
    for (var corner = 0; corner < 16; corner++) {
        let up = vec3<i32>(corner & 1, (corner >> 1u) & 1, (corner >> 2u) & 1);
        let later = (corner & 8) != 0;
        if later && part == 0.0 {
            break;
        }
        let parts = select(1.0 - share, share, up == vec3<i32>(1));
        let weight = parts.x * parts.y * parts.z * select(1.0 - part, part, later);
        let i = clamp(lower.x + up.x, 0, counts.x - 1);
        let j = clamp(lower.y + up.y, 0, counts.y - 1);
        let k = (lower.z + up.z + counts.z) % counts.z;
        let index = select(old, next, later) * one_snapshot + (k * counts.y + j) * counts.x + i;
        let cell = cells[index];
        one += cell[0] * weight;
        two += cell[1] * weight;
    }

    let pull = 2.0 * place.radius / sigma_at(place.radius, place.direction.z);
    let lapse = 1.0 / sqrt(1.0 + pull);
    let speed = vec4<f32>(0.0, one.z, one.w, two.x);
    let fast = sqrt(1.0 + dot(lowered(place, speed), speed));
    let velocity = speed + vec4<f32>(fast / lapse, -fast * lapse * pull, 0.0, 0.0);
    let b = vec4<f32>(0.0, two.yzw);
    let time = dot(lowered(place, b), velocity);
    let field = (b + velocity * time) / velocity.x;
    let square = max(dot(lowered(place, field), field), 0.0);
    if one.x <= 0.0 || square > s.gas[1].w * one.x {
        return none;
    }
    // Electrons are cooler where the gas is stronger than the field.
    let beta = 2.0 / 3.0 * one.y / max(0.5 * square, 1e-30);
    let strong = 1.0 - 1.0 / (1.0 + beta * beta);
    let ratio = mix(s.gas[2].x, s.gas[2].y, strong);
    let heat = s.gas[1].y * 2.0 / (2.0 + ratio) * one.y / one.x;
    return Matter(one.x * s.gas[1].x, heat, velocity, field * s.gas[1].z);
}

fn stride_at(ray: Ray) -> f32 {
    let radial = s.gas[0].z / s.gas[3].x;
    let wide = 1.0 - ray.n.z * ray.n.z;
    return clamp(min(radial, PI / s.gas[3].y * (1.0 - s.gas[0].w * wide)), 0.005, 0.1);
}
