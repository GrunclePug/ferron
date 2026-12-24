// Makes a round patch warmer.

struct Poke {
    // In cells, from the corner of the grid.
    at: vec3<f32>,
    radius: f32,
    size: vec3<u32>,
    warmer: f32,
}

@group(0) @binding(0) var<uniform> poke: Poke;
@group(0) @binding(1) var<storage, read_write> temperatures: array<f32>;

@compute @workgroup_size(64)
fn warm(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= poke.size) {
        return;
    }
    var away = vec3<f32>(id) + 0.5 - poke.at;
    if poke.size.z == 1u {
        away.z = 0.0;
    }
    let far = dot(away, away) / (poke.radius * poke.radius);
    if far < 1.0 {
        let i = id.x + poke.size.x * (id.y + poke.size.y * id.z);
        temperatures[i] += poke.warmer * (1.0 - far) * (1.0 - far);
    }
}
