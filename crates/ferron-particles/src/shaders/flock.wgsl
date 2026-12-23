// Boids. One step is half a drift, a change of velocity by what the neighbours do at that point,
// and the other half of the drift.

struct Flock {
    radius: f32,        // how far a particle sees
    space: f32,         // how far it stays away from others
    separation: f32,    // acceleration away from others
    alignment: f32,     // how fast it matches the others' velocity, per second
    cohesion: f32,      // acceleration towards the middle of the others, per unit of distance
    limit: f32,         // the largest acceleration
    speed: f32,         // the speed it wants to have
    catch_up: f32,      // how much of the difference to that speed is left after a step
    behind: f32,        // cosine of the angle to the heading beyond which it sees nobody
    time_step: f32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(1) var<uniform> flock: Flock;

@compute @workgroup_size(256)
fn drift(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < particle_count() {
        store(id.x, moved(load(id.x), flock.time_step * 0.5));
    }
}

@compute @workgroup_size(256)
fn interact(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= particle_count() {
        return;
    }
    let p = position_of(near[i]);
    var v = speed_of(i);
    let label = near[i].w;
    let edge = flock.behind * length(v);

    var push: Vec;
    var middle: Vec;
    var velocity: Vec;
    var friends = 0u;
    let home = grid_coord(grid, p);
    for (var k = 0u; k < RANGES; k++) {
        let cells = grid_range(grid, home, k);
        for (var j = starts[cells.first]; j < starts[cells.end]; j++) {
            let other = near[j];
            let offset = grid_offset(grid, p, position_of(other));
            let squared = dot(offset, offset);
            // Particles in exactly the same place have no direction to avoid each other in. This
            // also skips the particle itself.
            if squared < flock.radius * flock.radius && squared > 0.0 {
                let distance = sqrt(squared);
                if distance < flock.space {
                    push -= offset / distance * (flock.space / distance - 1.0);
                }
                if ((other.w ^ label) & 0xffu) == 0u && dot(offset, v) >= edge * distance {
                    middle += offset;
                    velocity += speed_of(j) - v;
                    friends++;
                }
            }
        }
    }

    var change = push * flock.separation;
    if friends > 0u {
        change += (middle * flock.cohesion + velocity * flock.alignment) / f32(friends);
    }
    let wanted = length(change);
    if wanted > flock.limit {
        change *= flock.limit / wanted;
    }
    v += change * flock.time_step;
    let speed = length(v);
    if speed > 0.0 {
        v *= mix(flock.speed, speed, flock.catch_up) / speed;
    }

    store(i, moved(Motion(p, v), flock.time_step * 0.5));
    labels[i] = label;
}
