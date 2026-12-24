// Which particles count, and where they are drawn. Needs `field`, `positions`, `velocities`.

fn belongs(label: u32) -> bool {
    let kind = label & field.kind_bits;
    return kind < 32u && ((field.kinds >> kind) & 1u) == 1u;
}

fn velocity_of(i: u32) -> vec3<f32> {
    if DIM == 2u {
        return vec3(velocities[2u * i], velocities[2u * i + 1u], 0.0);
    }
    return vec3(velocities[3u * i], velocities[3u * i + 1u], velocities[3u * i + 2u]);
}

// Drawing a particle ahead must not take it through a wall.
fn drawn_at(i: u32) -> vec3<f32> {
    var place: vec3<f32>;
    if DIM == 2u {
        place = vec3(positions[2u * i], positions[2u * i + 1u], 0.0);
    } else {
        place = vec3(positions[3u * i], positions[3u * i + 1u], positions[3u * i + 2u]);
    }
    if field.ahead == 0.0 {
        return place;
    }
    let ahead = place + field.ahead * velocity_of(i);
    return clamp(ahead, min(field.low_walls.xyz, place), max(field.high_walls.xyz, place));
}
