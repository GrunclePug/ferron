// The field through faces, from where it was at the start of the step.

@group(0) @binding(3) var<storage, read_write> faces: array<i32>;
@group(0) @binding(5) var<storage, read_write> edges: array<i32>;
@group(0) @binding(7) var<storage, read> clock: Clock;

fn edge(at: vec3i, axis: u32) -> i32 {
    return edges[3u * index_of(round_again(at)) + axis];
}

@compute @workgroup_size(64)
fn turn_faces(@builtin(global_invocation_id) id: vec3u) {
    let at = vec3i(id);
    if any(at > min(CELLS, CELLS * PADS)) {
        return;
    }
    let index = index_of(at);
    for (var k = 0u; k < 3u; k += 1u) {
        let a = (k + 1u) % 3u;
        let b = (k + 2u) % 3u;
        var sum = faces[3u * index + k];
        if at[a] < CELLS[a] && at[b] < CELLS[b] {
            if CELLS[a] > 1 {
                sum -= edge(at + unit(a), b) - edge(at, b);
            }
            if CELLS[b] > 1 {
                sum += edge(at + unit(b), a) - edge(at, a);
            }
            if TURNS && k == 2u {
                // The disk pulls the field along. This is mixed like what is on the edges, and kept
                // behind them.
                let by = rules.turning.x * rules.turning.y * GO * clock.step;
                let area = SPACING.x * SPACING.y / UNIT;
                let old = CARRY * f32(edges[3u * COUNT + index]);
                let pulled = i32(round(old + by * gas_in(index).field.x * area));
                edges[3u * COUNT + index] = pulled;
                sum += pulled;
            }
        }
        faces[3u * (TO * COUNT + index) + k] = sum;
    }
}
