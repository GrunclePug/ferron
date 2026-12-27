// Cells, faces and edges in memory. The program puts these constants in front:
//
// CELLS, PADS, PADDED   cells along each axis, those around the grid, and both together
// SPACING               how far apart they are in the coordinates
// BORDERS               four bits for each end of each axis: `Border::number`
// UNIT                  how much field through a face the number 1 stands for
// HEAT                  ratio of the specific heats
// FAST, CURVED, SPIN    kind of gas and of space
// FULL, UPWIND          how faces and edges are solved
// RESISTS, FALLS, TURNS what else there is
// SLOPES, SLOT, TO, MIX, GO, CARRY  this part of a step
// AXIS                  the one that a shader is for

/// `Rules` in `gas.rs`.
struct Rules {
    least: vec2f,
    trust: f32,
    fastest: f32,
    magnetic: f32,
    resistance: f32,
    courant: f32,
    until: f32,
    turning: vec2f,
    /// The rate of the clock, if it always is the same.
    fixed: f32,
    /// How much of `drive` there is.
    drag: f32,
}

/// Gas and field at a place.
struct State {
    density: f32,
    pressure: f32,
    speed: vec3f,
    field: vec3f,
}

/// Gas that was found from what there is in a volume, and if its heat came from the entropy, because
/// there is too little of it to know it from the energy.
struct Recovered {
    gas: State,
    by_entropy: bool,
}

/// Mass and momentum, then energy, entropy and the field along the second and third axis, or how
/// much of these flows.
struct Eight {
    a: vec4f,
    b: vec4f,
}

/// Mass, momentum, energy and entropy in a unit of volume.
struct Stock {
    a: vec4f,
    b: vec2f,
}

const EDGE_WRAP = 0u;
const EDGE_OPEN = 1u;
const EDGE_WALL = 2u;
const EDGE_HELD = 3u;
const EDGE_ROOTED = 4u;
const EDGE_OUTLET = 5u;
const EDGE_AXIS = 6u;

@group(0) @binding(0) var<uniform> rules: Rules;

fn border_of(axis: u32, upper: u32) -> u32 {
    return (BORDERS >> (4u * (2u * axis + upper))) & 15u;
}

fn index_of(at: vec3i) -> u32 {
    let own = at + PADS;
    return u32((own.z * PADDED.y + own.y) * PADDED.x + own.x);
}

fn is_inside(at: vec3i) -> bool {
    return all(at >= vec3i(0)) && all(at < CELLS);
}

/// One step along an axis.
fn unit(axis: u32) -> vec3i {
    return vec3i(i32(axis == 0u), i32(axis == 1u), i32(axis == 2u));
}

/// The first place again after the last one, where the ends of an axis follow each other.
fn round_again(at: vec3i) -> vec3i {
    var place = at;
    for (var axis = 0u; axis < 3u; axis += 1u) {
        if at[axis] == CELLS[axis] && CELLS[axis] > 1 && border_of(axis, 0u) == EDGE_WRAP {
            place[axis] = 0;
        }
    }
    return place;
}

/// Its parts along an axis and the two after it.
fn turned(axis: u32, v: vec3f) -> vec3f {
    if axis == 0u {
        return v;
    }
    if axis == 1u {
        return v.yzx;
    }
    return v.zxy;
}

/// The other way.
fn turned_back(axis: u32, v: vec3f) -> vec3f {
    if axis == 0u {
        return v;
    }
    if axis == 1u {
        return v.zxy;
    }
    return v.yzx;
}
