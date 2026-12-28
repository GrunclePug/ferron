// Next to the axis, several cells around it act as one: so few that none of them is too narrow for
// the time step.

@group(0) @binding(4) var<storage, read_write> flows: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> edges: array<i32>;

fn flow_place(at: vec3i, axis: u32) -> u32 {
    return 6u * index_of(vec3i(at.xy, at.z % CELLS.z)) + 2u * axis;
}

fn edge_place(at: vec3i, axis: u32) -> u32 {
    return 3u * index_of(vec3i(at.xy, at.z % CELLS.z)) + axis;
}

/// Give all of them the mean of what flows.
fn even_flows(at: vec3i, axis: u32, count: i32) {
    var a = vec4f(0.0);
    var b = vec2f(0.0);
    for (var k = 0; k < count; k += 1) {
        let origin = flow_place(at + vec3i(0, 0, k), axis);
        a += flows[origin];
        b += flows[origin + 1u].xy;
    }
    a /= f32(count);
    b /= f32(count);
    for (var k = 0; k < count; k += 1) {
        let to = flow_place(at + vec3i(0, 0, k), axis);
        flows[to] = a;
        flows[to + 1u] = vec4f(b, flows[to + 1u].zw);
    }
}

/// Between the ends, let the electric field along `axis` go evenly from one to the other.
fn even_edges(at: vec3i, axis: u32, count: i32) {
    let first = f32(edges[edge_place(at, axis)]);
    let next = f32(edges[edge_place(at + vec3i(0, 0, count), axis)]);
    for (var k = 1; k < count; k += 1) {
        let value = mix(first, next, f32(k) / f32(count));
        edges[edge_place(at + vec3i(0, 0, k), axis)] = i32(round(value));
    }
}

@compute @workgroup_size(64)
fn merge(@builtin(global_invocation_id) id: vec3u) {
    let at = vec3i(id);
    if at.x > CELLS.x || at.y > CELLS.y || at.z >= CELLS.z {
        return;
    }
    let own = merged_in(at.y);
    let face = max(own, merged_in(at.y - 1));
    if own > 1 && at.z % own == 0 {
        even_flows(at, 0u, own);
        let first = flow_place(at, 2u);
        let next = flow_place(at + vec3i(0, 0, own), 2u);
        for (var k = 1; k < own; k += 1) {
            let to = flow_place(at + vec3i(0, 0, k), 2u);
            let share = f32(k) / f32(own);
            flows[to] = mix(flows[first], flows[next], share);
            let b = mix(flows[first + 1u].xy, flows[next + 1u].xy, share);
            flows[to + 1u] = vec4f(b, flows[to + 1u].zw);
        }
        even_edges(at, 1u, own);
    }
    let pole = at.y == 0 || at.y == CELLS.y;
    if face > 1 && at.z % face == 0 {
        even_flows(at, 1u, face);
        if !pole {
            var sum = 0.0;
            for (var k = 0; k < face; k += 1) {
                sum += f32(edges[edge_place(at + vec3i(0, 0, k), 2u)]);
            }
            let value = i32(round(sum / f32(face)));
            for (var k = 0; k < face; k += 1) {
                edges[edge_place(at + vec3i(0, 0, k), 2u)] = value;
            }
            even_edges(at, 0u, face);
        }
    }
    if pole && at.z == 0 {
        // One point of the axis has one electric field along it, and none around it.
        var sum = 0.0;
        for (var n = 0; n < (CELLS.z + face - 1) / face; n += 1) {
            sum += f32(edges[edge_place(vec3i(at.xy, n * face), 0u)]);
        }
        let value = select(i32(round(sum * f32(face) / f32(CELLS.z))), 0, CELLS.z == 1);
        for (var k = 0; k < CELLS.z; k += 1) {
            edges[edge_place(vec3i(at.xy, k), 0u)] = value;
            edges[edge_place(vec3i(at.xy, k), 2u)] = 0;
        }
    }
}
