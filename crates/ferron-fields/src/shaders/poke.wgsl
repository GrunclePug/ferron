// Pushes the values in a round patch up or down. Comes after `lattice.wgsl`.

struct Poke {
    // In cells, from the corner of the grid.
    at: vec3<f32>,
    radius: f32,
    first: u32,
    strength: f32,
}

@group(0) @binding(3) var<uniform> poke_: Poke;

@compute @workgroup_size(64)
fn poke(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= lattice.size) {
        return;
    }
    let i = index(id);
    var away = vec3<f32>(id) + 0.5 - poke_.at;
    if AXES == 2u {
        away.z = 0.0;
    }
    let far = dot(away, away) / (poke_.radius * poke_.radius);
    if far < 1.0 && !is_solid(mostly(cells[i])) {
        waves[poke_.first + i] += poke_.strength * (1.0 - far) * (1.0 - far);
    }
}
