// Light: the magnetic field and the electric one, in Yee's arrangement. Part c of the electric
// field lies on the edges of cells along axis c, and part c of the magnetic field on their faces
// across it. Comes after `slopes.wgsl`, and after E_PART and H_PART, which say where each part is
// in `waves`, or NONE.
//
// A material is its permittivity, how much of the field its conductivity takes in a step, and
// then its poles: strength, friction and stiffness.

// How far the current through each pole goes, and how fast that changes.
@group(0) @binding(7) var<storage, read_write> poles: array<f32>;

const ROWS: u32 = 1u + POLES;

// Light goes this many cells in a step.
fn courant() -> f32 {
    return lattice.below.w;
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

// What the electric field meets on an edge.
struct Node {
    permittivity: f32,
    loss: f32,
    // The material whose poles count, and how much of it there is.
    material: u32,
    share: f32,
}

// Averages of a few cells: the permittivity, its inverse, the loss, and how many there were.
struct Mix {
    sum: vec4<f32>,
    material: u32,
    share: f32,
}

fn add(mix: ptr<function, Mix>, material: u32, share: f32) {
    if share == 0.0 || is_solid(material) {
        return;
    }
    let row = materials[ROWS * material];
    (*mix).sum += share * vec4(row.x, 1.0 / row.x, row.y, 1.0);
    if POLES > 0u && row.z > 0.0 {
        if (*mix).share == 0.0 || (*mix).material == material {
            (*mix).material = material;
            (*mix).share += share;
        }
    }
}

// Add the cells around an edge along `c`. With a bit in `only`, just those that are below it along
// that one of the two axes across, if `far` has the bit too, or above it if not.
fn gather(mix: ptr<function, Mix>, id: vec3<u32>, c: u32, only: u32, far: u32) {
    for (var corner = 0u; corner < 4u; corner++) {
        if only != 0u && (corner & only) != (far & only) {
            continue;
        }
        var at = id;
        var skip = false;
        for (var side = 0u; side < 2u; side++) {
            if (corner >> side & 1u) == 0u {
                continue;
            }
            let axis = AROUND[c][side];
            if axis == 3u {
                skip = true;
            } else {
                at[axis] = select(at[axis] - 1u, lattice.size[axis] - 1u, at[axis] == 0u);
            }
        }
        if skip {
            continue;
        }
        let cell = cells[index(at)];
        let share = f32(cell >> 16u & 0xffu) / 255.0;
        add(mix, cell & 0xffu, 1.0 - share);
        add(mix, cell >> 8u & 0xffu, share);
    }
}

fn mean(id: vec3<u32>, c: u32, only: u32, far: u32) -> f32 {
    var mix: Mix;
    gather(&mix, id, c, only, far);
    return mix.sum.x / max(mix.sum.w, 1e-6);
}

fn node(id: vec3<u32>, i: u32, mark: u32, c: u32) -> Node {
    var node: Node;
    if (mark >> (MIXED + c) & 1u) == 0u {
        let row = materials[ROWS * (mark >> MATERIAL)];
        node.permittivity = row.x;
        node.loss = row.y;
        node.material = mark >> MATERIAL;
        node.share = 1.0;
        return node;
    }
    var mix: Mix;
    gather(&mix, id, c, 0u, 0u);
    let sum = mix.sum / mix.sum.w;
    node.permittivity = sum.x;
    node.loss = sum.z;
    node.material = mix.material;
    node.share = mix.share / mix.sum.w;
    if node.share > 0.0 {
        return node;
    }
    // Along a surface the permittivity is averaged, and through it its inverse (Farjadpour et
    // al. 2006). We leave out how the parts of the field mix on a surface that is neither.
    var across = vec3(0.0);
    if c < AXES {
        var above = id;
        var below = id;
        let last = lattice.size[c] - 1u;
        if id[c] < last {
            above[c]++;
        } else if wraps(c) {
            above[c] = 0u;
        }
        if id[c] > 0u {
            below[c]--;
        } else if wraps(c) {
            below[c] = last;
        }
        across.x = (mean(above, c, 0u, 0u) - mean(below, c, 0u, 0u)) * 0.5;
    }
    for (var side = 0u; side < 2u; side++) {
        if AROUND[c][side] != 3u {
            let bit = 1u << side;
            across[1u + side] = mean(id, c, bit, 0u) - mean(id, c, bit, bit);
        }
    }
    let square = dot(across, across);
    if square > 0.0 {
        let through = across.x * across.x / square;
        node.permittivity = 1.0 / (through * sum.y + (1.0 - through) / sum.x);
    }
    return node;
}

fn curl_of_magnetic(id: vec3<u32>, i: u32, c: u32, edges: bool) -> f32 {
    let a = (c + 1u) % 3u;
    let b = (c + 2u) % 3u;
    var curl = 0.0;
    if a < AXES && H_PART[b] != NONE {
        let slope = slope_of_middles(H_PART[b] * count(), i, id[a], a, c);
        if edges {
            curl += stretched(slope, id, a, 2u, 1u);
        } else {
            curl += slope;
        }
    }
    if b < AXES && H_PART[a] != NONE {
        let slope = slope_of_middles(H_PART[a] * count(), i, id[b], b, c);
        if edges {
            curl -= stretched(slope, id, b, 3u, 1u);
        } else {
            curl -= slope;
        }
    }
    return curl;
}

// Where the state of a pole is.
fn pole_at(pole: u32, c: u32, i: u32) -> u32 {
    return ((pole * E_PARTS + E_PART[c] - E_FIRST) * 2u) * count() + i;
}

// The current through a pole in this step.
fn current(row: vec4<f32>, share: f32, electric: f32, at: u32) -> f32 {
    let force = row.x * share * electric - row.z * poles[at];
    return ((1.0 - 0.5 * row.y) * poles[at + count()] + force) / (1.0 + 0.5 * row.y);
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

// Poynting's vector along an axis, on the lower face of a cell.
fn flow(id: vec3<u32>, i: u32, axis: u32) -> f32 {
    let b = (axis + 1u) % 3u;
    let c = (axis + 2u) % 3u;
    var sum = 0.0;
    if E_PART[b] != NONE && H_PART[c] != NONE {
        sum += waves[E_PART[b] * count() + i] * on_face(H_PART[c] * count(), id, axis);
    }
    if E_PART[c] != NONE && H_PART[b] != NONE {
        sum -= waves[E_PART[c] * count() + i] * on_face(H_PART[b] * count(), id, axis);
    }
    return sum;
}

fn brightness(i: u32) -> f32 {
    var sum = 0.0;
    for (var c = 0u; c < 3u; c++) {
        if E_PART[c] != NONE {
            let part = waves[E_PART[c] * count() + i];
            sum += part * part;
        }
    }
    return sum;
}
