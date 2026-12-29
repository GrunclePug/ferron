// Walls and window panes go through cells, and the light on one side has nothing to do with that on the other.
// Each side then has a cell of its own. If every look at a cell had to find out on which side it is, that would
// take a ray. But walls and panes are flat. So a cell on a surface looks for up to two lines when it is new, and
// now and then after that, because doors close. Its other side is what is beyond one of them.

// Of a line, the direction to our side and how far it is from the middle of the cell, in cells. Never 0.
fn line_of(way: vec2<f32>, far: f32) -> u32 {
    let turn = u32(round(fract(atan2(way.y, way.x) / (2.0 * PI)) * 256.0)) & 255u;
    return turn | (u32(round(clamp((far + 0.75) / 1.5, 0.0, 1.0) * 254.0)) + 1u) << 8u;
}

fn is_inside(line: u32, place: vec2<f32>) -> bool {
    let turn = f32(line & 255u) / 256.0 * 2.0 * PI;
    return dot(vec2(cos(turn), sin(turn)), place) >= f32(line >> 8u) * (1.5 / 254.0) - (0.75 + 1.5 / 254.0);
}

// Whether a place, from the middle of a cell, is on its other side.
fn is_beyond(lines: u32, place: vec2<f32>) -> bool {
    if lines == 0u {
        return false;
    }
    return !is_inside(lines & 0xffffu, place) || lines > 0xffffu && !is_inside(lines >> 16u, place);
}

// The place in its cell, from the middle.
fn place_of(w: Where) -> vec2<f32> {
    let axis = (w.code >> 8u & 7u) % 3u;
    let part = vec3<f32>(vec3(w.anchor, w.anchor >> 10u, w.anchor >> 20u) & vec3(1023u)) / 1024.0;
    return vec2(part[(axis + 1u) % 3u], part[(axis + 2u) % 3u]) - 0.5;
}

// The cell of a place on a surface for what doesn't make any. All others know the lines of a cell from the end of the
// picture that found them, or it would depend on the order in which cells settle.
fn seek_on(w: Where) -> u32 {
    let c = seek(w);
    if c == NONE || !is_beyond(cells[c].lines, place_of(w)) {
        return c;
    }
    var other = w;
    other.code |= TURN;
    return seek(other);
}

fn touch_on(w: Where, wants: u32) -> u32 {
    var here = w;
    var h = hash_of(w);
    var c = seek_hash(h);
    if c != NONE && is_beyond(cells[c].lines, place_of(w)) {
        want(c, wants);
        here.code |= TURN;
        // It has to know where it begins.
        here.anchor = cells[c].lines;
        h = hash_of(here);
        c = seek_hash(h);
    }
    return claim(here, h, c, wants);
}

// Of the cells of a place and of one up to half a cell away, the second one, which hides their edges, unless there is a
// wall between the places. Lines go on beyond their cells.
fn same_side(here: Where, there: Where, both: vec2<u32>) -> u32 {
    if any(both == vec2(NONE)) {
        return both.x;
    }
    let axis = (here.code >> 8u & 7u) % 3u;
    let step = there.at - here.at;
    let far = vec2<f32>(vec2(step[(axis + 1u) % 3u], step[(axis + 2u) % 3u]));
    let lines = vec2(cells[both.x].lines, cells[both.y].lines);
    let is_same = is_beyond(lines.x, place_of(here)) == is_beyond(lines.x, place_of(there) + far)
        && is_beyond(lines.y, place_of(there)) == is_beyond(lines.y, place_of(here) - far);
    return select(both.x, both.y, is_same && (there.code == here.code || all(lines == vec2(0u))));
}

// So many places in a cell say where its lines are.
const PLACES = 12u;
const UNKNOWN = 0xffffffffu;

// One of them, from 0 to 1.
fn part_of(i: u32, shift: vec2<f32>) -> vec2<f32> {
    return fract(shift + f32(i) * vec2(0.7548776662, 0.5698402910));
}

// What is between a place in a cell and the one that wanted the cell: 0 for nothing, or a line.
fn line_at(c: u32, part: vec2<f32>) -> u32 {
    let note = notes[c];
    let thing = things[note.thing];
    let axes = columns(thing);
    let u = mat3x3(normalize(axes[0]), normalize(axes[1]), normalize(axes[2]));
    let size = size_of(note.code);
    let side = note.code >> 8u & 7u;
    let axis = side % 3u;
    let up = u[axis] * select(size, -size, side >= 3u);
    // A little above the surface, because it may be round.
    let eye = vec3(thing.x.w, thing.y.w, thing.z.w) + u * anchor_of(c) + 0.1 * up;
    let own = place_of(Where(note.at, note.code, note.thing, note.anchor));
    var low = vec3<f32>(note.at) - GRID;
    low[axis] += select(1.0, 0.0, side >= 3u);
    let corner = vec3(thing.x.w, thing.y.w, thing.z.w) + u * (low * size);
    let start = corner + size * (part.x * u[(axis + 1u) % 3u] + part.y * u[(axis + 2u) % 3u]);
    // First to the surface below, and then there from the place that wanted the cell. That way round, it
    // meets the near side of a thick wall.
    var from_there = start;
    var way = -up / size;
    var far = size;
    var is_down = true;
    var past = 0.0;
    for (var j = 0u; j < 8u; j++) {
        let met = first_met_of(ALL_KINDS, from_there, way, past, far);
        if met.distance < 0.0 {
            return select(0u, UNKNOWN, is_down);
        }
        if is_down {
            past = met.distance + 1e-3 * size;
            if met.placed == note.thing {
                is_down = false;
                way = start + met.distance * way + 0.1 * up - eye;
                from_there = eye;
                far = length(way);
                way /= max(far, 1e-6);
                past = 0.0;
            }
            continue;
        }
        past = met.distance + 1e-3 * size;
        if met.placed == note.thing {
            // Its own shape doesn't count.
            continue;
        }
        let wall = things[met.placed];
        let k = corners_of(wall, met.part);
        let across = cross(corners[k.y].at - corners[k.x].at, corners[k.z].at - corners[k.x].at)
            * mat3x3(cross(wall.y.xyz, wall.z.xyz), cross(wall.z.xyz, wall.x.xyz), cross(wall.x.xyz, wall.y.xyz));
        // Where its plane cuts the cell.
        let slope = normalize(across) * u;
        let long = vec2(slope[(axis + 1u) % 3u], slope[(axis + 2u) % 3u]);
        if length(long) < 0.5 {
            // A part of the same round wall, or something flat on it.
            continue;
        }
        let at = (from_there + met.distance * way - corner) / size * u;
        let place = vec2(at[(axis + 1u) % 3u], at[(axis + 2u) % 3u]) - 0.5;
        let direction = normalize(long) * select(-1.0, 1.0, dot(long, own - place) > 0.0);
        return line_of(direction, dot(direction, place));
    }
    return UNKNOWN;
}

// How many places are on another side of these lines than what is there says.
fn wrong_with(lines: u32, found: ptr<function, array<u32, PLACES>>, shift: vec2<f32>) -> u32 {
    var wrong = 0u;
    for (var i = 0u; i < PLACES; i++) {
        let there = (*found)[i];
        wrong += u32(there != UNKNOWN && (there != 0u) != is_beyond(lines, part_of(i, shift) - 0.5));
    }
    return wrong;
}

// The lines of a cell that has `old` ones, from what is at its places.
fn lines_from(found: array<u32, PLACES>, old: u32, shift: vec2<f32>) -> u32 {
    // A copy, because the other can't be read at places that aren't known before.
    var there = found;
    let hidden = wrong_with(0u, &there, shift);
    if hidden == 0u && old == 0u {
        return 0u;
    }
    if old != 0u && wrong_with(old, &there, shift) <= max(2u, hidden / 2u) {
        return old;
    }
    // The line that explains most, and another one for what that doesn't. The bars of a window and the edges of a stone
    // hide something, too, and would give other lines.
    var lines = 0u;
    var wrong = hidden;
    for (var number = 0u; number < 2u; number++) {
        let first = lines;
        for (var i = 0u; i < PLACES && wrong > 0u; i++) {
            if there[i] == UNKNOWN || there[i] <= 0xffu {
                continue;
            }
            let more = first | there[i] << (16u * number);
            let wrong_more = wrong_with(more, &there, shift);
            if wrong_more < wrong {
                wrong = wrong_more;
                lines = more;
            }
        }
        if lines == 0u {
            break;
        }
    }
    // Legs of tables and books don't part a cell in two.
    return select(0u, lines, 4u * wrong <= hidden);
}
