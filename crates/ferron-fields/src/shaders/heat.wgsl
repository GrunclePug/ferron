// Heat that goes from cell to cell, and the stages of a step. Before this comes AXES.

struct Side {
    // 0: no heat goes through. 1: held at a temperature. 2: cooled.
    kind: u32,
    temperature: f32,
    transfer: f32,
    _pad: u32,
}

struct Stage {
    size: vec3<u32>,
    // Bit a: axis a wraps around.
    wraps: u32,
    spacing: f32,
    // How much of the last stage and of the one before that there is in this one. The rest is the
    // start.
    last: f32,
    older: f32,
    // The time that the rates of the last stage and of the start count for.
    step: f32,
    first: f32,
    // 0 for the first stage.
    number: u32,
    _pad: vec2<u32>,
    // Below and above on each axis.
    sides: array<Side, 6>,
}

struct Material {
    // 0: it conducts. 1: held at a temperature. 2: air at a temperature that carries heat off.
    kind: u32,
    // What it conducts, or its temperature.
    conductivity: f32,
    // Heat for each volume and degree, or what goes over from a surface for each degree.
    capacity: f32,
    power: f32,
}

@group(0) @binding(0) var<uniform> lattice: Stage;
@group(0) @binding(1) var<storage, read> cells: array<u32>;
@group(0) @binding(2) var<storage, read> materials: array<Material>;
// The last stage, and what this one replaces: the one before it.
@group(0) @binding(3) var<storage, read> now: array<f32>;
@group(0) @binding(4) var<storage, read_write> next: array<f32>;
// How it was at the start of the step, and how fast it changed then.
@group(0) @binding(5) var<storage, read_write> starts: array<vec2<f32>>;

const CONDUCTS: u32 = 0u;
const HELD: u32 = 1u;
const AIR: u32 = 2u;

fn index(at: vec3<u32>) -> u32 {
    return at.x + lattice.size.x * (at.y + lattice.size.y * at.z);
}

// What is in a cell. If a part of it doesn't conduct, what there is more of counts.
fn matter(cell: u32) -> Material {
    let first = materials[cell & 0xffu];
    let second = materials[cell >> 8u & 0xffu];
    let share = f32(cell >> 16u & 0xffu) / 255.0;
    if first.kind != CONDUCTS || second.kind != CONDUCTS || share == 0.0 {
        if share > 0.5 {
            return second;
        }
        return first;
    }
    return Material(
        CONDUCTS,
        mix(first.conductivity, second.conductivity, share),
        mix(first.capacity, second.capacity, share),
        mix(first.power, second.power, share),
    );
}

// The cell next to another one, or that one itself at the end of the grid.
fn beside(id: vec3<u32>, axis: u32, up: bool) -> vec3<u32> {
    var at = id;
    let last = lattice.size[axis] - 1u;
    let wraps = (lattice.wraps >> axis & 1u) != 0u;
    if up {
        if at[axis] < last {
            at[axis]++;
        } else if wraps {
            at[axis] = 0u;
        }
    } else if at[axis] > 0u {
        at[axis]--;
    } else if wraps {
        at[axis] = last;
    }
    return at;
}

// Slanted surfaces are stairs on a grid, and have too much area. This is how much of it counts.
fn slant(id: vec3<u32>) -> f32 {
    var out = vec3(0.0);
    for (var n = 0u; n < select(9u, 27u, AXES == 3u); n++) {
        let offset = vec3(n % 3u, n / 3u % 3u, select(1u, n / 9u, AXES == 3u));
        var at = id;
        for (var axis = 0u; axis < AXES; axis++) {
            if offset[axis] != 1u {
                at = beside(at, axis, offset[axis] == 2u);
            }
        }
        if matter(cells[index(at)]).kind == AIR {
            out += vec3<f32>(offset) - 1.0;
        }
    }
    let sum = abs(out.x) + abs(out.y) + abs(out.z);
    return select(1.0, length(out) / sum, sum > 0.0);
}

// The heat that comes in from the neighbours of a cell for each area and time, from those that
// conduct, and from the others.
fn incoming(id: vec3<u32>, i: u32, own: Material) -> vec2<f32> {
    let half = 0.5 * lattice.spacing / own.conductivity;
    let here = now[i];
    var sum = vec2(0.0);
    for (var axis = 0u; axis < AXES; axis++) {
        for (var side = 0u; side < 2u; side++) {
            let at = beside(id, axis, side == 1u);
            if all(at == id) && (lattice.wraps >> axis & 1u) == 0u {
                let edge = lattice.sides[2u * axis + side];
                if edge.kind == HELD {
                    sum.y += (edge.temperature - here) / half;
                } else if edge.kind == AIR && edge.transfer > 0.0 {
                    sum.y += (edge.temperature - here) / (half + 1.0 / edge.transfer);
                }
                continue;
            }
            let j = index(at);
            let other = matter(cells[j]);
            if other.kind == HELD {
                sum.y += (other.conductivity - here) / half;
            } else if other.kind == CONDUCTS {
                sum.x += (now[j] - here) / (half + 0.5 * lattice.spacing / other.conductivity);
            } else if other.capacity > 0.0 {
                let resistance = half + 1.0 / (other.capacity * slant(id));
                sum.y += (other.conductivity - here) / resistance;
            }
        }
    }
    return sum;
}

@compute @workgroup_size(64)
fn stage(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= lattice.size) {
        return;
    }
    let i = index(id);
    let own = matter(cells[i]);
    if own.kind != CONDUCTS {
        next[i] = own.conductivity;
        starts[i] = vec2(own.conductivity, 0.0);
        return;
    }
    let come = incoming(id, i, own);
    let rate = ((come.x + come.y) / lattice.spacing + own.power) / own.capacity;
    if lattice.number == 0u {
        starts[i] = vec2(now[i], rate);
        next[i] = now[i] + lattice.step * rate;
        return;
    }
    let begin = starts[i];
    // As differences from the start, which are smaller and lose fewer digits.
    next[i] = begin.x + lattice.last * (now[i] - begin.x) + lattice.older * (next[i] - begin.x)
        + lattice.step * rate + lattice.first * begin.y;
}

// For `totals.wgsl`: the heat in a cell, the power of its sources, its temperature, and the heat
// that leaves it through edges and to things that are held or carry it off. All but the third are
// by volume.
fn measure(id: vec3<u32>, i: u32) -> vec4<f32> {
    let own = matter(cells[i]);
    if own.kind != CONDUCTS {
        return vec4(0.0, 0.0, -1e30, 0.0);
    }
    let out = -incoming(id, i, own).y / lattice.spacing;
    return vec4(now[i] * own.capacity, own.power, now[i], out);
}
