
// Without bodies that matter moves, all obstacles are where the program says.

const FREE: bool = false;

fn solid_at(i: u32) -> Obstacle {
    return around.obstacles[i];
}

fn hit(i: u32, solid: Obstacle, place: vec3<f32>, impulse: vec3<f32>) {
    push(i, impulse, cross(place - solid.place, impulse));
}
