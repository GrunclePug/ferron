// Ways to add particles to a grid. All of them give the same sums, up to rounding.
//
// The grid is made of blocks of 64 nodes: 8 x 8 in 2D, 4 x 4 x 4 in 3D. A particle touches the 3
// nodes along each axis that start at its base node. The particles are sorted by that node.

const SIDE: u32 = 1u << BITS;
const HALO: u32 = SIDE + 2u;
const STENCIL: u32 = NEIGHBOURS;

struct Box {
    blocks: vec4<u32>,
    cell: f32,
    scale: f32, // whole numbers in a unit of mass or momentum
    count: u32,
    pad: u32,
}

@group(0) @binding(0) var<uniform> space: Box;
// Position and mass, momentum, and the matrix that turns an offset into more momentum.
@group(0) @binding(1) var<storage, read> particles: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> starts: array<u32>;
@group(0) @binding(3) var<storage, read> active_blocks: array<u32>;
@group(0) @binding(4) var<storage, read_write> parts: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> slots: array<u32>;
@group(0) @binding(6) var<storage, read_write> nodes: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> counters: array<atomic<i32>>;
@group(0) @binding(8) var<storage, read_write> results: array<vec4<f32>>;

const RECORD: u32 = 2u + DIM;

fn block_at(coord: UVec) -> u32 {
    var block = 0u;
    for (var axis = DIM; axis > 0u; axis--) {
        block = block * space.blocks[axis - 1u] + coord[axis - 1u];
    }
    return block;
}

fn block_place(block: u32) -> UVec {
    var rest = block;
    var coord: UVec;
    for (var axis = 0u; axis < DIM; axis++) {
        coord[axis] = rest % space.blocks[axis];
        rest /= space.blocks[axis];
    }
    return coord;
}

fn local_at(coord: UVec, side: u32) -> u32 {
    var index = 0u;
    for (var axis = DIM; axis > 0u; axis--) {
        index = index * side + coord[axis - 1u];
    }
    return index;
}

fn local_place(index: u32, side: u32) -> UVec {
    var rest = index;
    var coord: UVec;
    for (var axis = 0u; axis < DIM; axis++) {
        coord[axis] = rest % side;
        rest /= side;
    }
    return coord;
}

fn node_at(coord: UVec) -> u32 {
    return block_at(coord >> UVec(BITS)) * 64u + local_at(coord & UVec(SIDE - 1u), SIDE);
}

struct Particle {
    base: UVec,
    // Of its three nodes along each axis.
    weights: array<Vec, 3>,
    // Mass and momentum at its base node, and how the momentum changes along each axis.
    first: vec4<f32>,
    along: array<vec4<f32>, DIM>,
}

// Its place on the grid, in nodes.
fn place_of(p: u32) -> Vec {
    var x: Vec;
    for (var axis = 0u; axis < DIM; axis++) {
        x[axis] = particles[p * RECORD][axis] / space.cell;
    }
    return x;
}

fn load(p: u32) -> Particle {
    return load_from(p, UVec(place_of(p) - 0.5));
}

// The base comes from the sort where it is known. Worked out again it can be the next one, because
// a graphics card may round a division either way.
fn load_from(p: u32, base: UVec) -> Particle {
    let place = particles[p * RECORD];
    let moving = particles[p * RECORD + 1u];
    var out: Particle;
    out.base = base;
    let f = place_of(p) - Vec(base);
    out.weights = array<Vec, 3>(
        0.5 * (1.5 - f) * (1.5 - f),
        0.75 - (f - 1.0) * (f - 1.0),
        0.5 * (f - 0.5) * (f - 0.5),
    );
    out.first = vec4(moving.xyz, place.w);
    for (var axis = 0u; axis < DIM; axis++) {
        out.along[axis] = vec4(particles[p * RECORD + 2u + axis].xyz * space.cell, 0.0);
        out.first -= out.along[axis] * f[axis];
    }
    return out;
}

// What a particle gives to the node at `offset` from its base.
fn share(p: ptr<function, Particle>, offset: UVec) -> vec4<f32> {
    var weight = 1.0;
    var value = (*p).first;
    for (var axis = 0u; axis < DIM; axis++) {
        weight *= (*p).weights[offset[axis]][axis];
        value += (*p).along[axis] * f32(offset[axis]);
    }
    return value * weight;
}

// 1. Every particle adds to the grid with atomics, as whole numbers.

@compute @workgroup_size(64)
fn atomics(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= space.count {
        return;
    }
    var p = load(id.x);
    for (var k = 0u; k < STENCIL; k++) {
        let offset = local_place(k, 3u);
        let node = node_at(p.base + offset);
        let value = vec4<i32>(round(share(&p, offset) * space.scale));
        for (var c = 0u; c < 4u; c++) {
            if DIM == 3u || c != 2u {
                atomicAdd(&counters[node * 4u + c], value[c]);
            }
        }
    }
}

@compute @workgroup_size(64)
fn atomics_end(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let node = active_blocks[group.x] * 64u + thread;
    var value: vec4<f32>;
    for (var c = 0u; c < 4u; c++) {
        value[c] = f32(atomicExchange(&counters[node * 4u + c], 0)) / space.scale;
    }
    nodes[node] = value;
}

// 2. Every node looks at the particles around it.

@compute @workgroup_size(64)
fn gather(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let block = active_blocks[group.x];
    let place = block_place(block) * SIDE + local_place(thread, SIDE);
    var sum: vec4<f32>;
    for (var k = 0u; k < STENCIL; k++) {
        let offset = local_place(k, 3u);
        if any(place < offset) {
            continue;
        }
        let cell = node_at(place - offset);
        for (var i = starts[cell]; i < starts[cell + 1u]; i++) {
            var p = load_from(i, place - offset);
            sum += share(&p, offset);
        }
    }
    nodes[block * 64u + thread] = sum;
}

// 3. One thread for each cell adds up its particles for the nodes around it. Then every node adds
// up what the cells around it have for it.

@compute @workgroup_size(64)
fn cells(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let cell = active_blocks[group.x] * 64u + thread;
    let base = block_place(active_blocks[group.x]) * SIDE + local_place(thread, SIDE);
    var sums: array<vec4<f32>, STENCIL>;
    for (var i = starts[cell]; i < starts[cell + 1u]; i++) {
        var p = load_from(i, base);
        for (var k = 0u; k < STENCIL; k++) {
            sums[k] += share(&p, local_place(k, 3u));
        }
    }
    for (var k = 0u; k < STENCIL; k++) {
        parts[(group.x * 64u + thread) * STENCIL + k] = sums[k];
    }
}

@compute @workgroup_size(64)
fn cells_end(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let block = active_blocks[group.x];
    let place = block_place(block) * SIDE + local_place(thread, SIDE);
    var sum: vec4<f32>;
    for (var k = 0u; k < STENCIL; k++) {
        let offset = local_place(k, 3u);
        if any(place < offset) {
            continue;
        }
        let cell = node_at(place - offset);
        let slot = slots[cell / 64u];
        if slot != 0xffffffffu {
            sum += parts[(slot * 64u + cell % 64u) * STENCIL + k];
        }
    }
    nodes[block * 64u + thread] = sum;
}

// 4. The same, but the threads of a block add up their nodes in shared memory first. In round k
// every thread writes to the node at offset k from its cell, so no two write to the same one.

const HALO_NODES: u32 = select(HALO * HALO, HALO * HALO * HALO, DIM == 3u);
var<workgroup> halo: array<vec4<f32>, HALO_NODES>;

fn add_block(block: u32, thread: u32) {
    let cell = block * 64u + thread;
    let place = local_place(thread, SIDE);
    let base = block_place(block) * SIDE + place;
    var sums: array<vec4<f32>, STENCIL>;
    for (var i = starts[cell]; i < starts[cell + 1u]; i++) {
        var p = load_from(i, base);
        for (var k = 0u; k < STENCIL; k++) {
            sums[k] += share(&p, local_place(k, 3u));
        }
    }
    for (var k = 0u; k < STENCIL; k++) {
        halo[local_at(place + local_place(k, 3u), HALO)] += sums[k];
        workgroupBarrier();
    }
}

@compute @workgroup_size(64)
fn blocks(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    add_block(active_blocks[group.x], thread);
    for (var i = thread; i < HALO_NODES; i += 64u) {
        parts[group.x * HALO_NODES + i] = halo[i];
    }
}

// Every node adds up what its own block and the ones before it have for it.
@compute @workgroup_size(64)
fn blocks_end(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let block = active_blocks[group.x];
    let coord = block_place(block);
    let place = local_place(thread, SIDE);
    var sum: vec4<f32>;
    for (var k = 0u; k < (1u << DIM); k++) {
        var back: UVec;
        for (var axis = 0u; axis < DIM; axis++) {
            back[axis] = (k >> axis) & 1u;
        }
        if any((back == UVec(1u)) & ((place >= UVec(2u)) | (coord == UVec(0u)))) {
            continue;
        }
        let slot = slots[block_at(coord - back)];
        if slot != 0xffffffffu {
            sum += parts[slot * HALO_NODES + local_at(place + back * SIDE, HALO)];
        }
    }
    nodes[block * 64u + thread] = sum;
}

// 5. Like 4, but without room of its own for every cell: the threads take turns after every
// particle.

@compute @workgroup_size(64)
fn turns(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let cell = active_blocks[group.x] * 64u + thread;
    let place = local_place(thread, SIDE);
    let base = block_place(active_blocks[group.x]) * SIDE + place;
    let first = starts[cell];
    let last = starts[cell + 1u];
    atomicMax(&most, last - first);
    let rounds = workgroupUniformLoad(&most);
    for (var i = 0u; i < rounds; i++) {
        var p: Particle;
        let mine = first + i < last;
        if mine {
            p = load_from(first + i, base);
        }
        for (var k = 0u; k < STENCIL; k++) {
            if mine {
                let offset = local_place(k, 3u);
                halo[local_at(place + offset, HALO)] += share(&p, offset);
            }
            workgroupBarrier();
        }
    }
    for (var i = thread; i < HALO_NODES; i += 64u) {
        parts[group.x * HALO_NODES + i] = halo[i];
    }
}

var<workgroup> most: atomic<u32>;

// 6. The threads of a block share its particles and add to shared memory with atomics, as whole
// numbers.

var<workgroup> whole: array<atomic<i32>, HALO_NODES * 4u>;

@compute @workgroup_size(64)
fn shared_atomics(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let block = active_blocks[group.x];
    let coord = block_place(block) * SIDE;
    for (var i = starts[block * 64u] + thread; i < starts[block * 64u + 64u]; i += 64u) {
        var p = load(i);
        let place = p.base - coord;
        for (var k = 0u; k < STENCIL; k++) {
            let offset = local_place(k, 3u);
            let node = local_at(place + offset, HALO);
            let value = vec4<i32>(round(share(&p, offset) * space.scale));
            for (var c = 0u; c < 4u; c++) {
                if DIM == 3u || c != 2u {
                    atomicAdd(&whole[node * 4u + c], value[c]);
                }
            }
        }
    }
    workgroupBarrier();
    for (var i = thread; i < HALO_NODES; i += 64u) {
        var value: vec4<f32>;
        for (var c = 0u; c < 4u; c++) {
            value[c] = f32(atomicLoad(&whole[i * 4u + c]));
        }
        parts[group.x * HALO_NODES + i] = value / space.scale;
    }
}

// The way back: every particle reads its nodes from the grid.

@compute @workgroup_size(64)
fn read_nodes(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= space.count {
        return;
    }
    var p = load(id.x);
    var sum: vec4<f32>;
    var along: array<vec4<f32>, DIM>;
    for (var k = 0u; k < STENCIL; k++) {
        let offset = local_place(k, 3u);
        var weight = 1.0;
        for (var axis = 0u; axis < DIM; axis++) {
            weight *= p.weights[offset[axis]][axis];
        }
        let value = weight * nodes[node_at(p.base + offset)];
        sum += value;
        for (var axis = 0u; axis < DIM; axis++) {
            along[axis] += value * f32(offset[axis]);
        }
    }
    results[id.x * (DIM + 1u)] = sum;
    for (var axis = 0u; axis < DIM; axis++) {
        results[id.x * (DIM + 1u) + 1u + axis] = along[axis];
    }
}

// The same with the nodes of a block in shared memory.
@compute @workgroup_size(64)
fn read_shared(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let block = active_blocks[group.x];
    let coord = block_place(block) * SIDE;
    for (var i = thread; i < HALO_NODES; i += 64u) {
        halo[i] = nodes[node_at(coord + local_place(i, HALO))];
    }
    workgroupBarrier();
    for (var i = starts[block * 64u] + thread; i < starts[block * 64u + 64u]; i += 64u) {
        var p = load(i);
        let place = p.base - coord;
        var sum: vec4<f32>;
        var along: array<vec4<f32>, DIM>;
        for (var k = 0u; k < STENCIL; k++) {
            let offset = local_place(k, 3u);
            var weight = 1.0;
            for (var axis = 0u; axis < DIM; axis++) {
                weight *= p.weights[offset[axis]][axis];
            }
            let value = weight * halo[local_at(place + offset, HALO)];
            sum += value;
            for (var axis = 0u; axis < DIM; axis++) {
                along[axis] += value * f32(offset[axis]);
            }
        }
        results[i * (DIM + 1u)] = sum;
        for (var axis = 0u; axis < DIM; axis++) {
            results[i * (DIM + 1u) + 1u + axis] = along[axis];
        }
    }
}
