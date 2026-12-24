// Every particle adds to the nodes around it.
//
// The weights are those of a quadratic B-spline. They always spread a particle equally wide, so
// a moving liquid looks the same wherever it is between the nodes. The sums are whole numbers,
// which don't depend on the order.

@group(0) @binding(0) var<uniform> field: Field;
@group(0) @binding(1) var<storage, read> positions: array<f32>;
@group(0) @binding(2) var<storage, read> velocities: array<f32>;
@group(0) @binding(3) var<storage, read> labels: array<u32>;
@group(0) @binding(4) var<storage, read_write> sums: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> flags: array<atomic<u32>>;

fn add(at: vec3<u32>, amount: f32) {
    if at.x < field.nodes.x {
        atomicAdd(&sums[node_index(field, at)], u32(amount + 0.5));
    }
}

fn add_row(at: vec3<u32>, amounts: vec3<f32>) {
    if at.y < field.nodes.y && at.z < field.nodes.z {
        add(at, amounts.x);
        add(at + vec3(1u, 0u, 0u), amounts.y);
        add(at + vec3(2u, 0u, 0u), amounts.z);
    }
}

fn add_layer(at: vec3<u32>, x: vec3<f32>, y: vec3<f32>) {
    add_row(at, x * y.x);
    add_row(at + vec3(0u, 1u, 0u), x * y.y);
    add_row(at + vec3(0u, 2u, 0u), x * y.z);
}

fn touch(at: vec3<u32>) {
    if all(at < field.bricks.xyz) {
        let brick = brick_index(field, at);
        // Most of the time another particle was first, and looking is cheaper than writing.
        if atomicLoad(&flags[brick]) == 0u {
            atomicStore(&flags[brick], TOUCHED);
        }
    }
}

@compute @workgroup_size(256)
fn splat(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= field.count || !belongs(labels[i]) {
        return;
    }
    let at = (drawn_at(i) - field.lower.xyz) / field.step;
    // Written so that a place that isn't a number fails, too.
    if !(all(at > vec3(-1.5)) && all(at < vec3<f32>(field.nodes.xyz) + 0.5)) {
        return;
    }
    let middle = floor(at + 0.5);
    let off = at - middle;
    let before = 0.5 - off;
    let after = 0.5 + off;
    let low = 0.5 * before * before;
    let own = 0.75 - off * off;
    let high = 0.5 * after * after;
    let x = vec3(low.x, own.x, high.x) * field.fullness * WHOLE;
    let y = vec3(low.y, own.y, high.y);
    // A number below 0 turns into a huge one, which is outside, too.
    let first = vec3<u32>(vec3<i32>(middle) - 1);
    if DIM == 2u {
        add_layer(vec3(first.xy, 0u), x, y);
    } else {
        add_layer(first, x * low.z, y);
        add_layer(first + vec3(0u, 0u, 1u), x * own.z, y);
        add_layer(first + vec3(0u, 0u, 2u), x * high.z, y);
    }

    let last = vec3<u32>(vec3<i32>(middle) + 1);
    var near = vec3<u32>(max(vec3<i32>(middle) - 1, vec3(0))) / BRICK;
    var far = last / BRICK;
    if DIM == 2u {
        near.z = 0u;
        far.z = 0u;
    }
    let more = near != far;
    touch(near);
    if more.x { touch(vec3(far.x, near.y, near.z)); }
    if more.y { touch(vec3(near.x, far.y, near.z)); }
    if more.x && more.y { touch(vec3(far.x, far.y, near.z)); }
    if more.z {
        touch(vec3(near.x, near.y, far.z));
        if more.x { touch(vec3(far.x, near.y, far.z)); }
        if more.y { touch(vec3(near.x, far.y, far.z)); }
        if more.x && more.y { touch(far); }
    }
}
