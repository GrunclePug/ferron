// A step of light in matter that does more than slow it down: atoms that give it energy, an index
// that grows with the light in it, matter that changes in time, and matter with a direction. Comes
// after `random.wgsl` and `maxwell.wgsl`, and after the names of the rows and places below, which say
// what this simulation needs. What it doesn't need costs nothing.
//
// The rows of a material, after those of `maxwell.wgsl`:
//   MAGNETIC_ROW  magnetic poles: strength, friction, stiffness
//   ATOMS_ROW     strength, friction, stiffness, noise
//                 how often in a step an atom is pumped, and falls from level 3, 2 and 1
//                 the inverse of the energy of all atoms, how many rest in level 1, the seed
//   BEND_ROW      polarisation by the square of the field along each axis, and by its third power
//                 strength, friction and stiffness of what follows the brightness late (Raman)
//   CHANGE_ROW    how much a change adds, and its signal: frequency, width, and if it is a burst
//                 how much later it comes for each cell along the axes, and its number
//   GRAIN_ROW     which way the axes of the matter point: how, and a place in cells
//                 the first axis, or none, and the third one
//   SLANT_ROW     poles that differ along the axes of the matter: three strengths and the stiffness
//                 friction. The electric ones come first.
//
// Places in `poles`, by values for each cell: all electric poles, then those of the names below.

// Steps since `moments` were written, and steps ever.
@group(0) @binding(14) var<uniform> clock: vec4<u32>;
// For each step and each signal of a change: its turns without the whole ones and the time since it
// began, before the step and after it.
@group(0) @binding(21) var<uniform> moments: array<vec4<f32>, MOMENTS>;

const TAU = 6.283185307179586;

fn row_of(material: u32, row: u32) -> vec4<f32> {
    return materials[ROWS * material + row];
}

fn is_rich(material: u32) -> bool {
    return row_of(material, 0u).z > 0.0;
}

fn state(first: u32, i: u32) -> u32 {
    return first * count() + i;
}

// The next cell along an axis, if there is one.
struct Next {
    at: vec3<u32>,
    there: bool,
}

fn next_to(id: vec3<u32>, axis: u32, up: bool) -> Next {
    var next = Next(id, true);
    let last = lattice.size[axis] - 1u;
    if up {
        next.at[axis] = select(id[axis] + 1u, 0u, id[axis] == last);
        next.there = id[axis] < last || wraps(axis);
    } else {
        next.at[axis] = select(id[axis] - 1u, last, id[axis] == 0u);
        next.there = id[axis] > 0u || wraps(axis);
    }
    return next;
}

// What the electric field meets on an edge, with no share of matter that isn't rich.
fn rich_node(id: vec3<u32>, i: u32, mark: u32, c: u32) -> Node {
    var node = node(id, i, mark, c);
    if !is_rich(node.material) {
        node.share = 0.0;
    }
    return node;
}

// How much of a cell is matter with poles or more, and which.
fn rich_part(cell: u32) -> Node {
    var node: Node;
    let share = f32(cell >> 16u & 0xffu) / 255.0;
    let first = cell & 0xffu;
    let second = cell >> 8u & 0xffu;
    if share < 1.0 && !is_solid(first) && is_rich(first) {
        node.material = first;
        node.share = 1.0 - share;
        if share > 0.0 && second == first {
            node.share = 1.0;
        }
    } else if share > 0.0 && !is_solid(second) && is_rich(second) {
        node.material = second;
        node.share = share;
    }
    return node;
}

// ---- Matter that changes in time ----

// What changes add to the permittivity at a place in cells, before the step or after it.
fn changed(material: u32, place: vec3<f32>, later: bool) -> f32 {
    var sum = 0.0;
    for (var k = 0u; k < CHANGES; k++) {
        let row = row_of(material, CHANGE_ROW + 2u * k);
        if row.x == 0.0 {
            continue;
        }
        let way = row_of(material, CHANGE_ROW + 2u * k + 1u);
        let delay = dot(way.xyz, place);
        let both = moments[clock[0] * CHANGING + u32(way.w)];
        let moment = select(both.xy, both.zw, later);
        let since = moment.y - delay;
        var envelope = smoothstep(0.0, row.z, since);
        if row.w > 0.0 {
            let far = since / row.z;
            envelope = exp(-far * far);
        }
        sum += row.x * envelope * sin(TAU * (moment.x - fract(row.y * delay)));
    }
    return sum;
}

fn permittivity_at(node: Node, id: vec3<u32>, c: u32, later: bool) -> f32 {
    if CHANGES == 0u || node.share == 0.0 {
        return node.permittivity;
    }
    var place = vec3<f32>(id);
    if c < AXES {
        place[c] += 0.5;
    }
    return node.permittivity + node.share * changed(node.material, place, later);
}

// ---- Matter that light changes ----

// How the polarisation grows with the field: by its square, by its third power, and a part that
// grows as fast as the field.
struct Bend {
    square: f32,
    cube: f32,
    same: f32,
}

fn bent(bend: Bend, electric: f32) -> f32 {
    return electric * (bend.same + electric * (bend.square + bend.cube * electric));
}

// The mean square of the other parts of a field around the edge along `c`. `first` is where that
// field starts, by values for each cell.
fn beside(first: u32, own: bool, id: vec3<u32>, c: u32) -> f32 {
    var sum = 0.0;
    for (var side = 1u; side < 3u; side++) {
        let a = (c + side) % 3u;
        if E_PART[a] == NONE {
            continue;
        }
        // It is on the edges along `a` around this one: up to half a cell off along both axes.
        for (var corner = 0u; corner < 4u; corner++) {
            var at = Next(id, true);
            if (corner & 1u) != 0u && a < AXES {
                at = next_to(at.at, a, false);
            }
            if (corner & 2u) != 0u && c < AXES {
                let next = next_to(at.at, c, true);
                at = Next(next.at, next.there && at.there);
            }
            if at.there {
                let i = index(at.at);
                var value = 0.0;
                if own {
                    value = waves[(first + E_PART[a]) * count() + i];
                } else {
                    value = poles[(first + E_PART[a] - E_FIRST) * count() + i];
                }
                sum += 0.25 * value * value;
            }
        }
    }
    return sum;
}

// The field for which it and all that it polarises add up to `sum`.
fn answer(sum: f32, permittivity: f32, bend: Bend, guess: f32) -> f32 {
    if !BENDS {
        return sum / permittivity;
    }
    // Newton's method. A field hardly changes in a step, so this gets as far as `f32` can.
    var electric = guess;
    for (var round = 0u; round < 4u; round++) {
        let off = sum - permittivity * electric - bent(bend, electric);
        electric += off / (permittivity + bend.same
            + electric * (2.0 * bend.square + 3.0 * bend.cube * electric));
    }
    return electric;
}

// How far what follows the brightness late has got, and how fast that changes.
fn late_at(slot: u32, c: u32, i: u32) -> u32 {
    return state(LATE_AT + slot * E_PARTS + E_PART[c] - E_FIRST, i);
}

// With CROSSED, what the field polarises by more than its first power, and a guess at the field.
fn crossed_at(slot: u32, c: u32, i: u32) -> u32 {
    return state(CROSSED_AT + slot * E_PARTS + E_PART[c] - E_FIRST, i);
}

// How matter bends the field that is there, or with `guess` the one that comes next.
fn bend_of(node: Node, id: vec3<u32>, i: u32, c: u32, guess: bool) -> Bend {
    var bend: Bend;
    if node.share == 0.0 {
        return bend;
    }
    let row = row_of(node.material, BEND_ROW);
    bend.square = node.share * row[c];
    bend.cube = node.share * row.w;
    if CROSSED {
        bend.same = bend.cube * beside(select(0u, CROSSED_AT + E_PARTS, guess), !guess, id, c);
    }
    if LATE {
        let strength = row_of(node.material, BEND_ROW + 1u).x;
        bend.same += node.share * strength * poles[late_at(0u, c, i)];
    }
    return bend;
}

// Let what is late follow the brightness.
fn follow_late(node: Node, electric: f32, id: vec3<u32>, i: u32, c: u32) {
    let raman = row_of(node.material, BEND_ROW + 1u);
    let far = late_at(0u, c, i);
    let fast = late_at(1u, c, i);
    var bright = electric * electric;
    if CROSSED {
        bright += beside(0u, true, id, c);
    }
    let now = ((1.0 - 0.5 * raman.y) * poles[fast] + raman.z * (bright - poles[far]))
        / (1.0 + 0.5 * raman.y);
    poles[fast] = now;
    poles[far] += now;
}

// ---- Atoms ----

const CURRENT = 0u;
const MOVED = 1u;
const LEVEL = 2u; // Level 1, and then 2 and 3.

fn atoms_at(slot: u32, c: u32, i: u32) -> u32 {
    return state(ATOMS_AT + slot * E_PARTS + E_PART[c] - E_FIRST, i);
}

fn has_atoms(node: Node) -> bool {
    return ATOMS && node.share > 0.0 && row_of(node.material, ATOMS_ROW).x > 0.0;
}

// The current that light makes in the atoms, or they in it. With more of them in level 2 than in
// level 1 it pushes the field on.
fn atoms_current(node: Node, electric: f32, c: u32, i: u32) -> f32 {
    let row = row_of(node.material, ATOMS_ROW);
    let last = row_of(node.material, ATOMS_ROW + 2u);
    let one = last.y + poles[atoms_at(LEVEL, c, i)];
    let two = poles[atoms_at(LEVEL + 1u, c, i)];
    let current = atoms_at(CURRENT, c, i);
    let moved = atoms_at(MOVED, c, i);
    var force = row.x * node.share * (one - two) * electric - row.z * poles[moved];
    if NOISE {
        let key = vec2(u32(last.z) << 16u | u32(last.w), clock[1]);
        let random = fraction(random_at(key, vec2(i, c))).x - 0.5;
        force += row.w * sqrt(node.share * max(two, 0.0)) * random;
    }
    let now = ((1.0 - 0.5 * row.y) * poles[current] + force) / (1.0 + 0.5 * row.y);
    poles[current] = now;
    poles[moved] += now;
    return now;
}

// Let atoms change their level. `work` is the energy they took from the field.
fn atoms_jump(node: Node, work: f32, c: u32, i: u32) {
    let rates = row_of(node.material, ATOMS_ROW + 1u);
    let last = row_of(node.material, ATOMS_ROW + 2u);
    let up = work * last.x / node.share;
    let at = vec3(
        atoms_at(LEVEL, c, i),
        atoms_at(LEVEL + 1u, c, i),
        atoms_at(LEVEL + 2u, c, i),
    );
    // Level 1 is counted from how it is at rest.
    let levels = vec3(last.y + poles[at.x], poles[at.y], poles[at.z]);
    let ground = 1.0 - levels.x - levels.y - levels.z;
    let three = ((1.0 - 0.5 * rates.y) * levels.z + rates.x * ground) / (1.0 + 0.5 * rates.y);
    var fell = 0.5 * rates.y * (levels.z + three);
    let two = ((1.0 - 0.5 * rates.z) * levels.y + fell + up) / (1.0 + 0.5 * rates.z);
    fell = 0.5 * rates.z * (levels.y + two);
    let one = ((1.0 - 0.5 * rates.w) * levels.x + fell - up) / (1.0 + 0.5 * rates.w);
    poles[at.x] = one - last.y;
    poles[at.y] = two;
    poles[at.z] = three;
}

// ---- Matter with a direction ----

// The axes of the matter in a cell, as the columns.
fn axes_of(material: u32, id: vec3<u32>) -> mat3x3<f32> {
    let kind = row_of(material, GRAIN_ROW);
    var first = row_of(material, GRAIN_ROW + 1u).xyz;
    var third = row_of(material, GRAIN_ROW + 2u).xyz;
    if kind.x > 0.0 {
        // Away from a line or from a point.
        var away = vec3<f32>(id) + 0.5 - kind.yzw;
        if AXES == 2u {
            away.z = 0.0;
        }
        away -= third * dot(away, third);
        let far = length(away);
        first = select(first, away / max(far, 1e-9), far > 1e-6);
        if kind.x > 1.0 {
            // Any two directions across it will do.
            let other = select(vec3(1.0, 0.0, 0.0), vec3(0.0, 0.0, 1.0), abs(first.z) < 0.9);
            third = normalize(cross(first, other));
        }
    }
    return mat3x3(first, cross(third, first), third);
}

fn slant_at(number: u32, magnetic: bool, slot: u32, part: u32, i: u32) -> u32 {
    var first = SLANTS_AT + 2u * number * E_PARTS;
    var parts = E_PARTS;
    if magnetic {
        first = SLANTS_AT + 2u * (SLANTS.x * E_PARTS + number * H_PARTS);
        parts = H_PARTS;
    }
    return state(first + slot * parts + part, i);
}

// The field in the middle of a cell, from the edges or the faces around it.
fn in_the_middle(id: vec3<u32>, magnetic: bool) -> vec3<f32> {
    var field = vec3(0.0);
    for (var c = 0u; c < 3u; c++) {
        let part = select(E_PART[c], H_PART[c], magnetic);
        if part == NONE {
            continue;
        }
        let sides = select(vec2((c + 1u) % 3u, (c + 2u) % 3u), vec2(c, 3u), magnetic);
        for (var corner = 0u; corner < 4u; corner++) {
            var at = Next(id, true);
            for (var side = 0u; side < 2u; side++) {
                if (corner >> side & 1u) != 0u && sides[side] < AXES {
                    let next = next_to(at.at, sides[side], true);
                    at = Next(next.at, next.there && at.there);
                }
            }
            if at.there {
                field[c] += 0.25 * waves[part * count() + index(at.at)];
            }
        }
    }
    return field;
}

// The current through pole `k` with a direction in a cell, or how far it has got.
fn slanted(k: u32, magnetic: bool, slot: u32, i: u32) -> vec3<f32> {
    var value = vec3(0.0);
    for (var c = 0u; c < 3u; c++) {
        let part = select(E_PART[c], H_PART[c], magnetic);
        if part != NONE {
            let first = select(E_FIRST, H_FIRST, magnetic);
            value[c] = poles[slant_at(k, magnetic, slot, part - first, i)];
        }
    }
    return value;
}

// The rows of a pole with a direction.
fn slant_row(material: u32, k: u32, magnetic: bool) -> array<vec4<f32>, 2> {
    let row = SLANT_ROW + 2u * (k + select(0u, SLANTS.x, magnetic));
    return array(row_of(material, row), row_of(material, row + 1u));
}

// How far all magnetic poles with a direction in a cell have got, along `c`.
fn turned(i: u32, c: u32) -> f32 {
    var sum = 0.0;
    for (var k = 0u; k < SLANTS.y; k++) {
        sum += poles[slant_at(k, true, 1u, H_PART[c] - H_FIRST, i)];
    }
    return sum;
}

// The same on the lower face of a cell, half from each side.
fn turned_on_face(id: vec3<u32>, c: u32) -> f32 {
    let own = turned(index(id), c);
    if c >= AXES {
        return own;
    }
    let next = next_to(id, c, false);
    if !next.there {
        return 0.5 * own;
    }
    return 0.5 * (own + turned(index(next.at), c));
}

// What the magnetic field in the matter of a cell has more than the mean of its faces. Through a
// surface goes the same flux on both sides, and not the same field.
fn own_field(id: vec3<u32>, i: u32) -> vec3<f32> {
    var more = vec3(0.0);
    for (var c = 0u; c < AXES; c++) {
        if H_PART[c] == NONE {
            continue;
        }
        more[c] = 0.5 * turned_on_face(id, c) - turned(i, c);
        let next = next_to(id, c, true);
        if next.there {
            more[c] += 0.5 * turned_on_face(next.at, c);
        }
    }
    return more;
}

// The current through it in the next step. `along` is the field along the axes of the matter.
fn slanted_next(
    k: u32,
    magnetic: bool,
    node: Node,
    axes: mat3x3<f32>,
    along: vec3<f32>,
    i: u32,
) -> vec3<f32> {
    let row = slant_row(node.material, k, magnetic);
    let friction = 0.5 * row[1].x;
    let force = axes * (row[0].xyz * along) * node.share;
    let current = slanted(k, magnetic, 0u, i);
    let moved = slanted(k, magnetic, 1u, i);
    return ((1.0 - friction) * current + force - row[0].w * moved) / (1.0 + friction);
}

// Let the poles with a direction in a cell follow the field in its middle.
fn turn(id: vec3<u32>, i: u32, magnetic: bool) {
    let node = rich_part(cells[i]);
    if node.share == 0.0 {
        return;
    }
    let axes = axes_of(node.material, id);
    var field = in_the_middle(id, magnetic);
    if magnetic {
        field += own_field(id, i);
    }
    let along = field * axes;
    for (var k = 0u; k < select(SLANTS.x, SLANTS.y, magnetic); k++) {
        if all(slant_row(node.material, k, magnetic)[0].xyz == vec3(0.0)) {
            continue;
        }
        let now = slanted_next(k, magnetic, node, axes, along, i);
        for (var c = 0u; c < 3u; c++) {
            let part = select(E_PART[c], H_PART[c], magnetic);
            if part != NONE {
                let own = part - select(E_FIRST, H_FIRST, magnetic);
                poles[slant_at(k, magnetic, 0u, own, i)] = now[c];
                // Cells around this one still need where the magnetic ones were, so those move in
                // `push`.
                if !magnetic {
                    poles[slant_at(k, magnetic, 1u, own, i)] += now[c];
                }
            }
        }
    }
}

@compute @workgroup_size(64)
fn turn_magnetic(@builtin(global_invocation_id) id: vec3<u32>) {
    if all(id < lattice.size) {
        turn(id, index(id), true);
    }
}

@compute @workgroup_size(64)
fn turn_electric(@builtin(global_invocation_id) id: vec3<u32>) {
    if all(id < lattice.size) {
        turn(id, index(id), false);
    }
}

// The current through these poles in the cells around an edge or a face.
fn slanted_current(id: vec3<u32>, c: u32, magnetic: bool) -> f32 {
    let many = select(SLANTS.x, SLANTS.y, magnetic);
    let sides = select(vec2((c + 1u) % 3u, (c + 2u) % 3u), vec2(c, 3u), magnetic);
    let part = select(E_PART[c] - E_FIRST, H_PART[c] - H_FIRST, magnetic);
    var sum = 0.0;
    for (var corner = 0u; corner < 4u; corner++) {
        var at = Next(id, true);
        for (var side = 0u; side < 2u; side++) {
            if (corner >> side & 1u) != 0u && sides[side] < AXES {
                let next = next_to(at.at, sides[side], false);
                at = Next(next.at, next.there && at.there);
            }
        }
        if at.there {
            for (var k = 0u; k < many; k++) {
                sum += 0.25 * poles[slant_at(k, magnetic, 0u, part, index(at.at))];
            }
        }
    }
    return sum;
}

// ---- The steps ----

fn magnetic_at(pole: u32, slot: u32, c: u32, i: u32) -> u32 {
    return state(MAGNETIC_AT + (2u * pole + slot) * H_PARTS + H_PART[c] - H_FIRST, i);
}

// Matter with magnetic poles on a face.
struct Face {
    material: u32,
    share: f32,
    // How much of the field that isn't in this matter belongs to a surface that the face lies on.
    // Through it goes the same flux on both sides, and so not the same field.
    beside: f32,
}

fn share_of(material: u32, next: Next) -> f32 {
    if !next.there {
        return 0.0;
    }
    let part = rich_part(cells[index(next.at)]);
    return select(0.0, part.share, part.material == material);
}

// From the cells on both sides of it.
fn on_a_face(id: vec3<u32>, i: u32, c: u32) -> Face {
    let here = rich_part(cells[i]);
    var face = Face(here.material, here.share, 0.0);
    if c >= AXES {
        return face;
    }
    let next = next_to(id, c, false);
    if !next.there {
        return face;
    }
    if here.share == 0.0 {
        face.material = rich_part(cells[index(next.at)]).material;
    }
    let below = share_of(face.material, next);
    face.share = 0.5 * (here.share + below);
    if face.share == 0.0 || face.share == 1.0 {
        return face;
    }
    // Which way the surface goes, from how the shares change.
    var across = vec3(0.0);
    across[c] = here.share - below;
    for (var side = 1u; side < 3u; side++) {
        let a = (c + side) % 3u;
        if a < AXES {
            for (var up = 0u; up < 2u; up++) {
                let one = next_to(id, a, up == 1u);
                let two = next_to(next.at, a, up == 1u);
                let both = share_of(face.material, one) + share_of(face.material, two);
                across[a] += (f32(up) - 0.5) * 0.5 * both;
            }
        }
    }
    let square = dot(across, across);
    if square > 0.0 {
        face.beside = (1.0 - face.share) * across[c] * across[c] / square;
    }
    return face;
}

// How far all magnetic poles on a face have got.
fn magnetised(c: u32, i: u32) -> f32 {
    var sum = 0.0;
    for (var pole = 0u; pole < MAGNETICS; pole++) {
        sum += poles[magnetic_at(pole, 1u, c, i)];
    }
    return sum;
}

// The current through a magnetic pole in the next step. `field` is the one in the matter, times its
// share.
fn magnetic_next(row: vec4<f32>, field: f32, pole: u32, c: u32, i: u32) -> f32 {
    let force = row.x * field - row.z * poles[magnetic_at(pole, 1u, c, i)];
    let current = poles[magnetic_at(pole, 0u, c, i)];
    return ((1.0 - 0.5 * row.y) * current + force) / (1.0 + 0.5 * row.y);
}

fn curl_of_electric(id: vec3<u32>, i: u32, c: u32, edges: bool) -> f32 {
    let a = (c + 1u) % 3u;
    let b = (c + 2u) % 3u;
    var curl = 0.0;
    if a < AXES && E_PART[b] != NONE {
        let slope = slope_of_faces(E_PART[b] * count(), i, id[a], a, b);
        if edges {
            curl += stretched(slope, id, a, 0u, 0u);
        } else {
            curl += slope;
        }
    }
    if b < AXES && E_PART[a] != NONE {
        let slope = slope_of_faces(E_PART[a] * count(), i, id[b], b, a);
        if edges {
            curl -= stretched(slope, id, b, 1u, 0u);
        } else {
            curl -= slope;
        }
    }
    return curl;
}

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
        let here = H_PART[c] * count() + i;
        var change = -courant() * curl_of_electric(id, i, c, true);
        if MAGNETICS > 0u {
            let face = on_a_face(id, i, c);
            if face.share > 0.0 {
                let field = face.share * waves[here] - face.beside * magnetised(c, i);
                for (var pole = 0u; pole < MAGNETICS; pole++) {
                    let row = row_of(face.material, MAGNETIC_ROW + pole);
                    if row.x == 0.0 {
                        continue;
                    }
                    let now = magnetic_next(row, field, pole, c, i);
                    poles[magnetic_at(pole, 0u, c, i)] = now;
                    poles[magnetic_at(pole, 1u, c, i)] += now;
                    change -= now;
                }
            }
        }
        if SLANTS.y > 0u {
            change -= slanted_current(id, c, true);
            for (var k = 0u; k < SLANTS.y; k++) {
                let own = H_PART[c] - H_FIRST;
                poles[slant_at(k, true, 1u, own, i)] += poles[slant_at(k, true, 0u, own, i)];
            }
        }
        waves[here] += change;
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
        let node = rich_node(id, i, mark, c);
        let here = E_PART[c] * count() + i;
        let electric = waves[here];
        var change = courant() * curl_of_magnetic(id, i, c, true);
        if SLANTS.x > 0u {
            change -= slanted_current(id, c, false);
        }
        if node.share > 0.0 {
            for (var pole = 0u; pole < POLES; pole++) {
                let row = row_of(node.material, 1u + pole);
                if row.x == 0.0 {
                    continue;
                }
                let at = pole_at(pole, c, i);
                let now = current(row, node.share, electric, at);
                poles[at + count()] = now;
                poles[at] += now;
                change -= now;
            }
            if has_atoms(node) {
                change -= atoms_current(node, electric, c, i);
            }
        }
        // All that there will be after the step, but for what the conductivity takes of the next
        // field.
        var sum = (permittivity_at(node, id, c, false) - 0.5 * node.loss) * electric + change;
        if CROSSED {
            sum += poles[crossed_at(0u, c, i)];
            poles[crossed_at(0u, c, i)] = sum;
        } else if BENDS {
            sum += bent(bend_of(node, id, i, c, false), electric);
        }
        if LATE && node.share > 0.0 {
            follow_late(node, electric, id, i, c);
        }
        var bend: Bend;
        if BENDS {
            bend = bend_of(node, id, i, c, false);
        }
        let permittivity = permittivity_at(node, id, c, true) + 0.5 * node.loss;
        let next = answer(sum, permittivity, bend, electric);
        if CROSSED {
            // The other parts of the field count too, and nobody knows yet what they will be. This
            // was with the old ones.
            poles[crossed_at(1u, c, i)] = next;
            continue;
        }
        waves[here] = next;
        if has_atoms(node) {
            let work = 0.5 * (electric + next) * poles[atoms_at(CURRENT, c, i)];
            atoms_jump(node, work, c, i);
        }
    }
}

// The rest of `pull` with CROSSED.
@compute @workgroup_size(64)
fn settle(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= lattice.size) {
        return;
    }
    let i = index(id);
    let mark = marks[i];
    for (var c = 0u; c < 3u; c++) {
        if E_PART[c] == NONE || (mark >> c & 1u) != 0u {
            continue;
        }
        let node = rich_node(id, i, mark, c);
        let here = E_PART[c] * count() + i;
        let electric = waves[here];
        let sum = poles[crossed_at(0u, c, i)];
        let bend = bend_of(node, id, i, c, true);
        let permittivity = permittivity_at(node, id, c, true) + 0.5 * node.loss;
        let next = answer(sum, permittivity, bend, poles[crossed_at(1u, c, i)]);
        waves[here] = next;
        poles[crossed_at(0u, c, i)] = sum - permittivity * next;
        if has_atoms(node) {
            let work = 0.5 * (electric + next) * poles[atoms_at(CURRENT, c, i)];
            atoms_jump(node, work, c, i);
        }
    }
}
