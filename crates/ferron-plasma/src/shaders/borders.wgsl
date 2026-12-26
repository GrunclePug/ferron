// The cells around the grid, for one axis after the other.

@group(0) @binding(3) var<storage, read_write> faces: array<i32>;
@group(0) @binding(8) var<storage, read> fall: array<f32>;
@group(0) @binding(9) var<storage, read> drive: array<vec4f>;

fn face(at: vec3i, k: u32) -> i32 {
    return faces[3u * (SLOT * COUNT + index_of(at)) + k];
}

fn drive_in(at: vec3i) -> vec3f {
    let a = (AXIS + 1u) % 3u;
    let b = (AXIS + 2u) % 3u;
    let i = (at[a] + CELLS[a]) % CELLS[a];
    let j = (at[b] + CELLS[b]) % CELLS[b];
    return rules.drag * drive[u32(j * CELLS[a] + i)].xyz;
}

@compute @workgroup_size(8, 8)
fn border(@builtin(global_invocation_id) id: vec3u) {
    let count = CELLS[AXIS];
    let pad = PADS[AXIS];
    var at = vec3i(id);
    for (var k = 0u; k < 3u; k += 1u) {
        var most = 2 * pad;
        if k < AXIS {
            most = PADDED[k];
        } else if k > AXIS {
            // Those along later axes come later, but for the last faces, which have been moved.
            most = CELLS[k] + min(PADS[k], 1);
        }
        if at[k] >= most {
            return;
        }
        if k < AXIS {
            at[k] -= PADS[k];
        }
    }
    let upper = at[AXIS] >= pad;
    at[AXIS] += select(-pad, count - pad, upper);
    let kind = border_of(AXIS, u32(upper));
    if kind == EDGE_HELD {
        return;
    }
    let own = index_of(at);
    // Which cell of the grid it is like, and which face.
    let mirrored = select(-1 - at[AXIS], 2 * count - 1 - at[AXIS], upper);
    var origin = at;
    var signs = vec3f(1.0);
    origin[AXIS] = select(0, count - 1, upper);
    if kind == EDGE_WRAP {
        origin[AXIS] = (at[AXIS] + 4 * count) % count;
    } else if kind == EDGE_WALL || kind == EDGE_ROOTED {
        signs[AXIS] = -1.0;
        origin[AXIS] = mirrored;
    } else if kind == EDGE_AXIS {
        signs = vec3f(1.0, -1.0, -1.0);
        origin[AXIS] = mirrored;
        origin.z = (at.z + CELLS.z / 2) % CELLS.z;
    }
    let source = index_of(origin);
    // Below the ground the field goes on as it changes above it: this many times the change between
    // the last two cells.
    var last = at;
    last[AXIS] = select(0, count - 1, upper);
    var before = last;
    before[AXIS] += select(1, -1, upper);
    let far = abs(at[AXIS] - last[AXIS]);
    let to = 3u * (SLOT * COUNT + own);
    for (var k = 0u; k < 3u; k += 1u) {
        if k != AXIS {
            var along = i32(signs[k]) * face(origin, k);
            if kind == EDGE_ROOTED {
                along = face(last, k) + far * (face(last, k) - face(before, k));
            }
            faces[to + k] = along;
        }
    }
    // The face at the upper edge belongs to the grid.
    if at[AXIS] != count {
        var across = 0;
        if kind == EDGE_WRAP {
            across = face(origin, AXIS);
        } else if kind == EDGE_WALL {
            across = -face(origin + unit(AXIS), AXIS);
        } else if kind != EDGE_AXIS {
            var edge = at;
            edge[AXIS] = select(0, count, upper);
            across = face(edge, AXIS);
        }
        faces[to + AXIS] = across;
    }
    let near = gas_in(source);
    var q = near;
    q.speed *= signs;
    q.field *= signs;
    if kind == EDGE_ROOTED {
        // At the edge the gas moves with the ground.
        let field = gas_in(index_of(last)).field;
        q.field = field + f32(far) * (field - gas_in(index_of(before)).field);
        q.speed = 2.0 * drive_in(at) - near.speed;
        q.speed[AXIS] = -near.speed[AXIS];
        if FALLS {
            let less = (fall[own] - fall[source]) * near.density / near.pressure;
            let share = exp(-clamp(less, -2.0, 2.0));
            q.density *= share;
            q.pressure *= share;
        }
    } else if kind == EDGE_OUTLET {
        // As fast as the coordinates, at least, so that nothing comes in.
        let space = space_in(origin);
        let u = local(space, 0u, near.speed);
        q.speed.x = max(q.speed.x, sqrt(1.0 + dot(u, u)) * space.shift / space.lapse);
    }
    write_gas(own, q);
}
