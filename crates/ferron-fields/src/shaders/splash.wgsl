// Raises or lowers the water in a round patch, but not below the floor.

struct Poke {
    // In cells, from the corner of the grid.
    at: vec2<f32>,
    radius: f32,
    height: f32,
    size: vec2<u32>,
    _pad: vec2<u32>,
}

@group(0) @binding(0) var<uniform> poke: Poke;
@group(0) @binding(1) var<storage, read_write> levels: array<f32>;
@group(0) @binding(2) var<storage, read> ground: array<f32>;

@compute @workgroup_size(64)
fn splash(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= poke.size) {
        return;
    }
    var away = vec2<f32>(id.xy) + 0.5 - poke.at;
    if poke.size.y == 1u {
        away.y = 0.0;
    }
    let far = dot(away, away) / (poke.radius * poke.radius);
    let i = id.x + poke.size.x * id.y;
    // On dry land there is no water to push.
    if far < 1.0 && (poke.height > 0.0 || levels[i] > ground[i]) {
        levels[i] = max(levels[i] + poke.height * (1.0 - far) * (1.0 - far), ground[i]);
    }
}
