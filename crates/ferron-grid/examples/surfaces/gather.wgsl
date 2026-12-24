// The other ways to find a surface. Every node looks at the particles around it.
//
// Needs the prelude of ferron-gpu, the grid of ferron-grid and METHOD in front.

const PLAIN: u32 = 0u;
const MEAN: u32 = 1u;
const FIXED: u32 = 2u;
const STRETCHED: u32 = 3u;

const PI: f32 = 3.14159265;

struct Task {
    lower: vec4<f32>,  // the first node, and the distance between nodes
    nodes: vec4<u32>,  // along each axis, and the number of particles
    spacing: f32,
    reach: f32,        // how far away a particle counts
    level: f32,        // what is added to the result, so that a pool has the right height
    around: f32,       // for the anisotropic kernels: how far the shape of the matter is looked at
}

@group(0) @binding(0) var<uniform> grid: GridParams;
@group(0) @binding(1) var<uniform> task: Task;
@group(0) @binding(2) var<storage, read> starts: array<u32>;
@group(0) @binding(3) var<storage, read> order: array<u32>;
@group(0) @binding(4) var<storage, read> positions: array<f32>;
@group(0) @binding(5) var<storage, read_write> sorted: array<vec4<f32>>;
// For the anisotropic kernels, three rows for each particle in the order of the simulation: a
// symmetric matrix that turns the way to it into widths, its determinant, and its place.
@group(0) @binding(6) var<storage, read_write> kernels: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> values: array<f32>;

@compute @workgroup_size(256)
fn rearrange(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < task.nodes.w {
        let i = 3u * order[id.x];
        sorted[id.x] = vec4(positions[i], positions[i + 1u], positions[i + 2u], 1.0);
    }
}

fn cubic(q: f32) -> f32 {
    // A cubic B-spline that ends at 1.
    let a = max(1.0 - q, 0.0);
    let b = max(0.5 - q, 0.0);
    return 16.0 / PI * (a * a * a - 4.0 * b * b * b);
}

@compute @workgroup_size(64)
fn gather(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id >= task.nodes.xyz) {
        return;
    }
    let node = id.x + task.nodes.x * (id.y + task.nodes.y * id.z);
    let place = task.lower.xyz + vec3<f32>(id) * task.lower.w;
    let home = grid_coord(grid, place);
    var ranges: array<CellRange, RANGES>;
    var near = 0u;
    for (var k = 0u; k < RANGES; k += 2u) {
        let cells = grid_range(grid, home, k);
        ranges[k] = CellRange(starts[cells.first], starts[cells.end]);
        near += ranges[k].end - ranges[k].first;
    }
    let far = task.spacing;
    let volume = task.spacing * task.spacing * task.spacing;
    if near == 0u {
        values[node] = far;
        return;
    }
    // Nothing but matter all around.
    let cell = 1.0 / (grid.scale.x * grid.scale.y * grid.scale.z);
    if f32(near) * volume > 0.93 * 27.0 * cell {
        values[node] = -far;
        return;
    }
    let reach = task.reach;
    var weights = 0.0;
    var mean = vec3(0.0);
    var slopes = vec3(0.0);
    var spread = mat3x3<f32>();
    for (var k = 0u; k < RANGES; k += 2u) {
        for (var j = ranges[k].first; j < ranges[k].end; j++) {
            if METHOD == STRETCHED {
                let i = 3u * order[j];
                let a = kernels[i];
                let b = kernels[i + 1u];
                let away = place - kernels[i + 2u].xyz;
                let q = vec3(
                    dot(vec3(a.x, a.y, a.z), away),
                    dot(vec3(a.y, a.w, b.x), away),
                    dot(vec3(a.z, b.x, b.y), away),
                );
                let square = dot(q, q);
                if square < 1.0 {
                    weights += b.z * cubic(sqrt(square));
                }
                continue;
            }
            let to = sorted[j].xyz - place;
            let part = 1.0 - dot(to, to) / (reach * reach);
            if part <= 0.0 {
                continue;
            }
            let weight = part * part * part;
            weights += weight;
            if METHOD != PLAIN {
                mean += weight * to;
            }
            if METHOD == FIXED {
                // The way to the particle, times how much its weight changes with the place.
                let slope = 6.0 * part * part / (reach * reach) * to;
                slopes += slope;
                spread += mat3x3(to * slope.x, to * slope.y, to * slope.z);
            }
        }
    }
    if METHOD == STRETCHED {
        values[node] = clamp((task.level - weights * volume) * far, -far, far);
        return;
    }
    if METHOD == PLAIN {
        let whole = 64.0 * PI / 315.0 * reach * reach * reach;
        values[node] = clamp((task.level - weights * volume / whole) * 2.0 * far, -far, far);
        return;
    }
    if weights < 1e-6 {
        values[node] = far;
        return;
    }
    mean /= weights;
    var radius = task.level * task.spacing;
    if METHOD == FIXED {
        // How fast the mean place moves with the node. In hollows it jumps, and there the
        // radius shrinks (Solenthaler et al. 2007).
        let moves = (spread - mat3x3(mean * slopes.x, mean * slopes.y, mean * slopes.z))
            * (1.0 / weights);
        // The largest eigenvalue of the symmetric part.
        let even = 0.5 * (moves + transpose(moves));
        let middle = (even[0].x + even[1].y + even[2].z) / 3.0;
        let rest = even - mat3x3(middle, 0.0, 0.0, 0.0, middle, 0.0, 0.0, 0.0, middle);
        let squares = dot(rest[0], rest[0]) + dot(rest[1], rest[1]) + dot(rest[2], rest[2]);
        let size = sqrt(squares / 6.0);
        var largest = middle;
        if size > 1e-9 {
            let turn = clamp(determinant(rest) / (2.0 * size * size * size), -1.0, 1.0);
            largest = middle + 2.0 * size * cos(acos(turn) / 3.0);
        }
        if largest >= 0.4 {
            let g = clamp((2.0 - largest) / 1.6, 0.0, 1.0);
            radius *= g * g * g - 3.0 * g * g + 3.0 * g;
        }
    }
    values[node] = clamp(length(mean) - radius, -far, far);
}

// Turns both axes `p` and `q` of a symmetric matrix so that they don't depend on each other.
fn untie(m: ptr<function, mat3x3<f32>>, v: ptr<function, mat3x3<f32>>, p: u32, q: u32) {
    let off = (*m)[p][q];
    if abs(off) < 1e-12 {
        return;
    }
    let theta = ((*m)[q][q] - (*m)[p][p]) / (2.0 * off);
    let t = select(-1.0, 1.0, theta >= 0.0) / (abs(theta) + sqrt(theta * theta + 1.0));
    let c = 1.0 / sqrt(t * t + 1.0);
    var turn = mat3x3(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    turn[p][p] = c;
    turn[q][q] = c;
    turn[q][p] = t * c;
    turn[p][q] = -t * c;
    *m = transpose(turn) * (*m) * turn;
    *v = (*v) * turn;
}

// The anisotropic kernel of every particle (Yu and Turk 2013).
@compute @workgroup_size(256)
fn stretch(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= task.nodes.w {
        return;
    }
    let place = sorted[i].xyz;
    let around = task.around;
    let home = grid_coord(grid, place);
    var weights = 0.0;
    var count = 0u;
    var mean = vec3(0.0);
    for (var k = 0u; k < RANGES; k += 2u) {
        let cells = grid_range(grid, home, k);
        for (var j = starts[cells.first]; j < starts[cells.end]; j++) {
            let to = sorted[j].xyz - place;
            let q = length(to) / around;
            if q < 1.0 {
                let weight = 1.0 - q * q * q;
                weights += weight;
                mean += weight * to;
                count += 1u;
            }
        }
    }
    mean /= weights;
    var spread = mat3x3<f32>();
    for (var k = 0u; k < RANGES; k += 2u) {
        let cells = grid_range(grid, home, k);
        for (var j = starts[cells.first]; j < starts[cells.end]; j++) {
            let to = sorted[j].xyz - place;
            let q = length(to) / around;
            if q < 1.0 {
                let off = to - mean;
                let weight = 1.0 - q * q * q;
                spread += weight * mat3x3(off * off.x, off * off.y, off * off.z);
            }
        }
    }
    var turn = mat3x3(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    var sizes = vec3(0.5);
    if count > 25u {
        // 1 deep inside, where the variance is 0.15 of the radius squared.
        spread *= 1.0 / (weights * 0.15 * around * around);
        for (var sweep = 0u; sweep < 5u; sweep++) {
            untie(&spread, &turn, 0u, 1u);
            untie(&spread, &turn, 0u, 2u);
            untie(&spread, &turn, 1u, 2u);
        }
        sizes = vec3(spread[0].x, spread[1].y, spread[2].z);
        sizes = max(sizes, vec3(max(sizes.x, max(sizes.y, sizes.z)) / 4.0));
    }
    let scales = 1.0 / (sizes * task.reach);
    let along = mat3x3(scales.x, 0.0, 0.0, 0.0, scales.y, 0.0, 0.0, 0.0, scales.z);
    let g = turn * along * transpose(turn);
    let own = 3u * order[i];
    kernels[own] = vec4(g[0].x, g[0].y, g[0].z, g[1].y);
    kernels[own + 1u] = vec4(g[1].z, g[2].z, scales.x * scales.y * scales.z, 0.0);
    kernels[own + 2u] = vec4(place + 0.9 * mean, 0.0);
}
