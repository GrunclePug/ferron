// Sums over how bright cells of smoke are, to choose one of them by that: `fire` in `fire.wgsl`.

const GROUP = 256u;

@group(0) @binding(0) var smoke: texture_3d<f32>;
@group(0) @binding(1) var<storage, read_write> fire: array<f32>;

var<workgroup> parts: array<f32, 256>;

// The sums within each group of cells, and those of the groups.
@compute @workgroup_size(256)
fn weigh(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) own: u32,
    @builtin(workgroup_id) group: vec3<u32>) {
    let size = textureDimensions(smoke);
    let count = size.x * size.y * size.z;
    let groups = (count + GROUP - 1u) / GROUP;
    parts[own] = 0.0;
    if id.x < count {
        parts[own] = textureLoad(smoke, vec3(id.x % size.x, id.x / size.x % size.y, id.x / (size.x * size.y)), 0).y;
    }
    // Each round adds the end of the half before to all of the next half.
    for (var round = 0u; round < 32u; round++) {
        let half = 1u << round;
        if half >= GROUP {
            break;
        }
        workgroupBarrier();
        if (own & half) != 0u {
            parts[own] += parts[(own & ~(2u * half - 1u)) + half - 1u];
        }
    }
    workgroupBarrier();
    if id.x < count {
        fire[1u + groups + id.x] = parts[own];
    }
    if own == GROUP - 1u {
        fire[1u + group.x] = parts[own];
    }
}

// The sums over all groups before the end of each, and that of all cells in front.
@compute @workgroup_size(1)
fn add_up() {
    let size = textureDimensions(smoke);
    let groups = (size.x * size.y * size.z + GROUP - 1u) / GROUP;
    var sum = 0.0;
    for (var i = 0u; i < groups; i++) {
        sum += fire[1u + i];
        fire[1u + i] = sum;
    }
    fire[0] = sum;
}
