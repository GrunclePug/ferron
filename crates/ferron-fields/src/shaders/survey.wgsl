// Finds out what touches each face, and which cells are far from all walls. Comes after
// `lattice.wgsl`, and after AROUND: the axes along which the cells lie that touch part a of the
// wave. An axis of 3 stands for none.

@group(0) @binding(3) var<storage, read_write> marks: array<atomic<u32>>;

@compute @workgroup_size(64)
fn touch(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= lattice.size) {
        return;
    }
    let i = index(id);
    let own = cells[i];
    var mark = mostly(own) << MATERIAL | u32(own >> 8u != 0u) << BLENDED
        | u32(is_solid(mostly(own))) << SOLID;
    for (var part = 0u; part < 3u; part++) {
        let around = AROUND[part];
        if around.x == 3u && around.y == 3u {
            continue;
        }
        var wall = false;
        var mixed = false;
        for (var corner = 0u; corner < 4u; corner++) {
            var at = id;
            var skip = false;
            for (var side = 0u; side < 2u; side++) {
                if (corner >> side & 1u) == 0u {
                    continue;
                }
                let axis = around[side];
                if axis == 3u {
                    skip = true;
                } else if at[axis] > 0u {
                    at[axis]--;
                } else if wraps(axis) {
                    at[axis] = lattice.size[axis] - 1u;
                } else {
                    // The wall around the grid.
                    wall = true;
                    skip = true;
                }
            }
            if skip {
                continue;
            }
            let cell = cells[index(at)];
            wall = wall || is_solid(mostly(cell));
            mixed = mixed || cell != own || cell >> 8u != 0u;
        }
        mark |= u32(wall) << part | u32(mixed) << (MIXED + part);
        if wall {
            waves[WALLED[part] * count() + i] = 0.0;
        }
    }
    atomicStore(&marks[i], mark);
}

@compute @workgroup_size(64)
fn look(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= lattice.size) {
        return;
    }
    let i = index(id);
    var found = 0u;
    for (var axis = 0u; axis < AXES; axis++) {
        let at = id[axis];
        if at < REACH || at + REACH >= lattice.size[axis] {
            continue;
        }
        var near = 0u;
        for (var j = 0u; j <= 2u * REACH; j++) {
            near |= atomicLoad(&marks[i + j * stride(axis) - REACH * stride(axis)]);
        }
        found |= u32((near & STOPS[axis]) == 0u) << (CLEAR + axis);
        // The face below and the one above.
        let next = atomicLoad(&marks[i]) | atomicLoad(&marks[i + stride(axis)]);
        found |= u32((next >> axis & 1u) != 0u) << BESIDE;
    }
    // Close to an edge of the grid, there may be a wall.
    let far = all(id.xy >= vec2(REACH)) && all(id.xy + REACH < lattice.size.xy)
        && (AXES == 2u || (id.z >= REACH && id.z + REACH < lattice.size.z));
    found |= u32(!far) << BESIDE;
    atomicOr(&marks[i], found);
}
