// A step of light in matter that is always the same: glass, metals and other things with poles.
// Comes after `maxwell.wgsl`.

@compute @workgroup_size(64)
fn push(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= lattice.size) {
        return;
    }
    let i = index(id);
    for (var c = 0u; c < 3u; c++) {
        if H_PART[c] == NONE {
            continue;
        }
        let a = (c + 1u) % 3u;
        let b = (c + 2u) % 3u;
        var curl = 0.0;
        if a < AXES && E_PART[b] != NONE {
            let slope = slope_of_faces(E_PART[b] * count(), i, id[a], a, b);
            curl += stretched(slope, id, a, 0u, 0u);
        }
        if b < AXES && E_PART[a] != NONE {
            let slope = slope_of_faces(E_PART[a] * count(), i, id[b], b, a);
            curl -= stretched(slope, id, b, 1u, 0u);
        }
        waves[H_PART[c] * count() + i] -= courant() * curl;
    }
}

@compute @workgroup_size(64)
fn pull(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= lattice.size) {
        return;
    }
    let i = index(id);
    let mark = marks[i];
    for (var c = 0u; c < 3u; c++) {
        if E_PART[c] == NONE || (mark >> c & 1u) != 0u {
            continue;
        }
        let node = node(id, i, mark, c);
        let here = E_PART[c] * count() + i;
        let electric = waves[here];
        var change = courant() * curl_of_magnetic(id, i, c, true);
        if POLES > 0u && node.share > 0.0 {
            for (var pole = 0u; pole < POLES; pole++) {
                let row = materials[ROWS * node.material + 1u + pole];
                if row.x == 0.0 {
                    continue;
                }
                let at = pole_at(pole, c, i);
                let now = current(row, node.share, electric, at);
                poles[at + count()] = now;
                poles[at] += now;
                change -= now;
            }
        }
        let loss = 0.5 * node.loss / node.permittivity;
        waves[here] = ((1.0 - loss) * electric + change / node.permittivity) / (1.0 + loss);
    }
}

// Twice the energy in a cell: electric, magnetic, and in the poles. Third the strongest electric
// field. The magnetic field is half a step behind, so this takes it before and after, and gives
// the sum that the method keeps.
fn measure(id: vec3<u32>, i: u32) -> vec4<f32> {
    let mark = marks[i];
    var sum = vec4(0.0);
    var strongest = 0.0;
    for (var c = 0u; c < 3u; c++) {
        if H_PART[c] != NONE {
            let a = (c + 1u) % 3u;
            let b = (c + 2u) % 3u;
            var curl = 0.0;
            if a < AXES && E_PART[b] != NONE {
                curl += slope_of_faces(E_PART[b] * count(), i, id[a], a, b);
            }
            if b < AXES && E_PART[a] != NONE {
                curl -= slope_of_faces(E_PART[a] * count(), i, id[b], b, a);
            }
            let magnetic = waves[H_PART[c] * count() + i];
            sum.y += magnetic * (magnetic - courant() * curl);
        }
        if E_PART[c] == NONE || (mark >> c & 1u) != 0u {
            continue;
        }
        let node = node(id, i, mark, c);
        let electric = waves[E_PART[c] * count() + i];
        strongest += electric * electric;
        sum.x += node.permittivity * electric * electric;
        if POLES > 0u && node.share > 0.0 {
            for (var pole = 0u; pole < POLES; pole++) {
                let row = materials[ROWS * node.material + 1u + pole];
                if row.x == 0.0 {
                    continue;
                }
                let at = pole_at(pole, c, i);
                let now = current(row, node.share, electric, at);
                let force = row.x * node.share;
                sum.w += (poles[at + count()] * now + row.z * poles[at] * poles[at]) / force;
            }
        }
    }
    return vec4(sum.xy, sqrt(strongest), sum.w);
}
