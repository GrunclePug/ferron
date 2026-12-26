// How much energy there is with rich matter. Comes after `rich.wgsl`.

// Twice the energy in the poles with a direction, in a cell.
fn slanted_energy(id: vec3<u32>, i: u32, magnetic: bool) -> f32 {
    let node = rich_part(cells[i]);
    if node.share == 0.0 {
        return 0.0;
    }
    let axes = axes_of(node.material, id);
    let along = in_the_middle(id, magnetic) * axes;
    var sum = 0.0;
    for (var k = 0u; k < select(SLANTS.x, SLANTS.y, magnetic); k++) {
        let row = slant_row(node.material, k, magnetic)[0];
        let next = slanted_next(k, magnetic, node, axes, along, i) * axes;
        let moved = slanted(k, magnetic, 1u, i) * axes;
        // What is half a step off counts before and after, as in `plain.wgsl`.
        var fast = next * (slanted(k, magnetic, 0u, i) * axes);
        var far = moved * moved;
        if magnetic {
            fast = next * next;
            far = moved * (moved + next);
        }
        for (var axis = 0u; axis < 3u; axis++) {
            if row[axis] > 0.0 {
                sum += (fast[axis] + row.w * far[axis]) / (row[axis] * node.share);
            }
        }
    }
    return sum;
}

// What `slanted_current` will be on a face in the next step.
fn slanted_change(id: vec3<u32>, c: u32) -> f32 {
    var sum = 0.0;
    for (var side = 0u; side < 2u; side++) {
        var at = Next(id, true);
        if side == 1u && c < AXES {
            at = next_to(id, c, false);
        }
        if !at.there {
            continue;
        }
        let i = index(at.at);
        let node = rich_part(cells[i]);
        if node.share == 0.0 {
            continue;
        }
        let axes = axes_of(node.material, at.at);
        let along = in_the_middle(at.at, true) * axes;
        for (var k = 0u; k < SLANTS.y; k++) {
            sum += 0.5 * slanted_next(k, true, node, axes, along, i)[c];
        }
    }
    return sum;
}

// Twice the energy in a cell: electric with what the light bends, magnetic, and in the poles. Third
// the strongest electric field. It doesn't count what a loss or a change of the matter took or gave,
// nor what is in the atoms: that is in `rich_levels.wgsl`.
fn measure(id: vec3<u32>, i: u32) -> vec4<f32> {
    let mark = marks[i];
    var sum = vec4(0.0);
    var strongest = 0.0;
    if SLANTS.x > 0u {
        sum.w += slanted_energy(id, i, false);
    }
    if SLANTS.y > 0u {
        sum.w += slanted_energy(id, i, true);
    }
    for (var c = 0u; c < 3u; c++) {
        if H_PART[c] != NONE {
            let magnetic = waves[H_PART[c] * count() + i];
            var change = -courant() * curl_of_electric(id, i, c, false);
            if MAGNETICS > 0u {
                let node = on_a_face(id, i, c);
                for (var pole = 0u; pole < MAGNETICS && node.share > 0.0; pole++) {
                    let row = row_of(node.material, MAGNETIC_ROW + pole);
                    if row.x == 0.0 {
                        continue;
                    }
                    let moved = poles[magnetic_at(pole, 1u, c, i)];
                    let force = row.x * node.share * magnetic - row.z * moved;
                    let next = ((1.0 - 0.5 * row.y) * poles[magnetic_at(pole, 0u, c, i)] + force)
                        / (1.0 + 0.5 * row.y);
                    sum.w += (next * next + row.z * moved * (moved + next)) / (row.x * node.share);
                    change -= next;
                }
            }
            if SLANTS.y > 0u {
                change -= slanted_change(id, c);
            }
            sum.y += magnetic * (magnetic + change);
        }
        if E_PART[c] == NONE || (mark >> c & 1u) != 0u {
            continue;
        }
        let node = rich_node(id, i, mark, c);
        let electric = waves[E_PART[c] * count() + i];
        let square = electric * electric;
        strongest += square;
        sum.x += permittivity_at(node, id, c, false) * square;
        if node.share == 0.0 {
            continue;
        }
        for (var pole = 0u; pole < POLES; pole++) {
            let row = row_of(node.material, 1u + pole);
            if row.x == 0.0 {
                continue;
            }
            let at = pole_at(pole, c, i);
            let now = current(row, node.share, electric, at);
            let force = row.x * node.share;
            sum.w += (poles[at + count()] * now + row.z * poles[at] * poles[at]) / force;
        }
        if BENDS {
            let row = node.share * row_of(node.material, BEND_ROW);
            var bright = square;
            if CROSSED {
                bright += beside(0u, true, id, c);
            }
            sum.x += 4.0 / 3.0 * row[c] * square * electric + 1.5 * row.w * square * bright;
            if LATE {
                let raman = row_of(node.material, BEND_ROW + 1u);
                if raman.x > 0.0 {
                    let far = poles[late_at(0u, c, i)];
                    let fast = poles[late_at(1u, c, i)];
                    let own = 0.5 * (far * far + fast * fast / raman.z) / f32(E_PARTS);
                    sum.w += node.share * raman.x * (far * square + own);
                }
            }
        }
    }
    return vec4(sum.xy, sqrt(strongest), sum.w);
}
