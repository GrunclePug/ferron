// The electric field along the edges of cells, from that on the faces around them (Gardiner and
// Stone 2005), times their length and the time, as a whole number. Both faces that share an edge
// take the same one, so the field never begins or ends anywhere.

@group(0) @binding(3) var<storage, read> faces: array<i32>;
@group(0) @binding(4) var<storage, read> flows: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> edges: array<i32>;
@group(0) @binding(7) var<storage, read> clock: Clock;
@group(0) @binding(9) var<storage, read> drive: array<vec4f>;
@group(0) @binding(10) var<storage, read> inner: array<vec4f>;

/// The electric field along `axis` on a face across `across`.
fn on(at: vec3i, across: u32, axis: u32) -> f32 {
    let pair = flows[6u * index_of(at) + 2u * across + 1u];
    return select(pair.w, pair.z, across == (axis + 1u) % 3u);
}

/// How much more the electric field is on a face than in the middle of a cell next to it.
fn more(cell: vec3i, across: u32, end: i32, axis: u32) -> f32 {
    var face = cell;
    face[across] = end;
    return on(face, across, axis) - inner[index_of(cell)][axis];
}

/// The same for the cell that the gas on another face comes from.
fn upwind(mass: f32, up: vec3i, down: vec3i, across: u32, end: i32, axis: u32) -> f32 {
    if mass > 0.0 {
        return more(down, across, end, axis);
    }
    if mass < 0.0 {
        return more(up, across, end, axis);
    }
    return 0.5 * (more(down, across, end, axis) + more(up, across, end, axis));
}

fn mass_through(at: vec3i, across: u32) -> f32 {
    return flows[6u * index_of(at) + 2u * across].x;
}

fn strength(at: vec3i, k: u32) -> f32 {
    return f32(faces[3u * (SLOT * COUNT + index_of(at)) + k]) * UNIT / face_area(k);
}

/// How fast the ground moves next to a cell, along `way`.
fn drive_at(axis: u32, at: vec3i, way: u32) -> f32 {
    let a = (axis + 1u) % 3u;
    let b = (axis + 2u) % 3u;
    let i = (at[a] + CELLS[a]) % CELLS[a];
    let j = (at[b] + CELLS[b]) % CELLS[b];
    return rules.drag * drive[u32(j * CELLS[a] + i)][way];
}

fn corner(at: vec3i, axis: u32) -> f32 {
    let a = (axis + 1u) % 3u;
    let b = (axis + 2u) % 3u;
    let wide = CELLS[a] > 1;
    let deep = CELLS[b] > 1;
    if !wide && !deep {
        return 0.0;
    }
    var sum = 0.0;
    if !deep {
        sum = on(at, a, axis);
    } else if !wide {
        sum = on(at, b, axis);
    } else {
        for (var n = 0; n < 2; n += 1) {
            let low = 1 - n;
            let beside = at - low * unit(b);
            let other = at - low * unit(a);
            sum += on(beside, a, axis) + on(other, b, axis);
            if UPWIND {
                sum += upwind(mass_through(beside, a), beside, beside - unit(a), b, at[b], axis);
                sum += upwind(mass_through(other, b), other, other - unit(b), a, at[a], axis);
            }
        }
        sum *= 0.25;
    }
    if RESISTS {
        var current = 0.0;
        if wide {
            current += (strength(at, b) - strength(at - unit(a), b)) / SPACING[a];
        }
        if deep {
            current -= (strength(at, a) - strength(at - unit(b), a)) / SPACING[b];
        }
        sum += rules.resistance * current;
    }
    // On walls and rooted ground the field moves as they do.
    for (var n = 0; n < 2; n += 1) {
        let across = select(b, a, n == 0);
        let other = select(a, b, n == 0);
        let end = at[across];
        if CELLS[across] == 1 || (end != 0 && end != CELLS[across]) {
            continue;
        }
        let kind = border_of(across, u32(end != 0));
        if kind == EDGE_WALL {
            sum = 0.0;
        } else if kind == EDGE_ROOTED {
            var field = strength(at, across);
            var speed = drive_at(across, at, other);
            if CELLS[other] > 1 {
                let beside = at - unit(other);
                field = 0.5 * (field + strength(beside, across));
                speed = 0.5 * (speed + drive_at(across, beside, other));
            }
            sum = select(-1.0, 1.0, n == 0) * speed * field;
        }
    }
    return sum;
}

@compute @workgroup_size(64)
fn corners(@builtin(global_invocation_id) id: vec3u) {
    let at = vec3i(id);
    if any(at > min(CELLS, CELLS * PADS)) {
        return;
    }
    let index = 3u * index_of(at);
    for (var axis = 0u; axis < 3u; axis += 1u) {
        let now = GO * clock.step * corner(at, axis) * SPACING[axis] / UNIT;
        var before = 0.0;
        if CARRY > 0.0 {
            before = CARRY * f32(edges[index + axis]);
        }
        edges[index + axis] = i32(round(before + now));
    }
}
