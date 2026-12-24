// The last word on every node.

@group(0) @binding(0) var<uniform> field: Field;
@group(0) @binding(1) var<storage, read> flags: array<u32>;
@group(0) @binding(2) var<storage, read> solids: array<Solid>;
@group(0) @binding(3) var<storage, read> near: array<u32>;
@group(0) @binding(4) var<storage, read> balls: array<u32>;
@group(0) @binding(5) var<storage, read_write> distances: array<f32>;

@compute @workgroup_size(64)
fn close(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let at = group * BRICK + in_brick(thread);
    if any(at >= field.nodes.xyz) {
        return;
    }
    let node = node_index(field, at);
    let brick = brick_index(field, group);
    let flag = flags[brick];
    if (flag & DONE) == 0u {
        distances[node] = select(field.cut, -field.cut, (flag & FULL) != 0u);
        return;
    }
    var here = distances[node];
    if balls[node] != 0xffffffffu {
        here = min(here, (f32(balls[node]) / WHOLE - 16.0) * field.step);
    }
    if (flag & EDGE) != 0u {
        let place = place_of(field, at);
        let low = place - field.low_walls.xyz;
        let high = field.high_walls.xyz - place;
        var out = min(min(low.x, high.x), min(low.y, high.y));
        if DIM == 3u {
            out = min(out, min(low.z, high.z));
        }
        // Matter ends a bit inside of what it lies against.
        here = max(here, -min(out, solid_distance(brick, place)) - field.overlap);
    }
    distances[node] = clamp(here, -field.cut, field.cut);
}
