// Puts the balls on the grid.

struct Strays {
    groups: vec3<u32>,
    count: u32,
    balls: array<vec4<f32>>,
}

@group(0) @binding(0) var<uniform> field: Field;
@group(0) @binding(1) var<storage, read> strays: Strays;
@group(0) @binding(2) var<storage, read_write> balls: array<atomic<u32>>;

@compute @workgroup_size(64)
fn place_balls(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let slot = group.x + 256u * group.y;
    if slot >= strays.count {
        return;
    }
    let ball = strays.balls[slot];
    // The nodes around every cell that the surface of the ball goes through, and the ones beside
    // them, which the slopes there depend on.
    let first = vec3<i32>(ceil(ball.xyz - ball.w - 2.0));
    let side = u32(2.0 * ball.w + 5.0);
    let layers = select(side, 1u, DIM == 2u);
    for (var i = thread; i < min(side * side * layers, 1u << 30u); i += 64u) {
        var at = first + vec3<i32>(vec3(i % side, i / side % side, i / (side * side)));
        if DIM == 2u {
            at.z = 0;
        }
        if all(at >= vec3(0)) && all(at < vec3<i32>(field.nodes.xyz)) {
            let away = distance(vec3<f32>(at), ball.xyz) - ball.w;
            atomicMin(&balls[node_index(field, vec3<u32>(at))], u32((away + 16.0) * WHOLE));
        }
    }
}
