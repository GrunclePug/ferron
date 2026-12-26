// How light pushes what is in a box: Maxwell's stress on its sides. Comes after `maxwell.wgsl`.

struct Cage {
    // The first cells in it, and those after the last.
    lower: vec3<u32>,
    permittivity: f32,
    upper: vec3<u32>,
    scale: f32,
}

@group(0) @binding(14) var<storage, read_write> clock: array<u32>;
@group(0) @binding(22) var<storage, read> cages: array<Cage>;
// The force, and the torque around the third axis.
@group(0) @binding(23) var<storage, read_write> forces: array<vec4<f32>>;

// The value in between two cells from four of them, which is right for a parabola.
const BETWEEN = array<f32, 4>(-0.0625, 0.5625, 0.5625, -0.0625);

// A part of a field in the middle of the lower face of a cell across `axis`. `middle` says along
// which axes that part sits in the middle of cells, and not on their lower faces.
fn seen(part: u32, middle: vec3<bool>, id: vec3<u32>, axis: u32) -> f32 {
    var many = vec3(1u);
    for (var a = 0u; a < AXES; a++) {
        many[a] = select(4u, 1u, middle[a] == (a != axis));
    }
    var sum = 0.0;
    for (var k = 0u; k < many.x * many.y * many.z; k++) {
        let digits = vec3(k % many.x, k / many.x % many.y, k / (many.x * many.y));
        var at = id;
        var weight = 1.0;
        for (var a = 0u; a < 3u; a++) {
            if many[a] == 1u {
                continue;
            }
            weight *= BETWEEN[digits[a]];
            // From two below on if the part is in the middles, and else from one below on.
            let size = lattice.size[a];
            let place = id[a] + digits[a] + size - select(1u, 2u, middle[a]);
            at[a] = select(clamp(place, size, 2u * size - 1u) - size, place % size, wraps(a));
        }
        sum += weight * waves[part * count() + index(at)];
    }
    return sum;
}

// The force on a face from the side to which `axis` points.
fn stress(id: vec3<u32>, axis: u32, permittivity: f32) -> vec3<f32> {
    var electric = vec3(0.0);
    var magnetic = vec3(0.0);
    for (var c = 0u; c < 3u; c++) {
        let own = vec3(c == 0u, c == 1u, c == 2u);
        if E_PART[c] != NONE {
            electric[c] = seen(E_PART[c], own, id, axis);
        }
        if H_PART[c] != NONE {
            magnetic[c] = seen(H_PART[c], !own, id, axis);
        }
    }
    var force = permittivity * electric[axis] * electric + magnetic[axis] * magnetic;
    force[axis] -= 0.5 * (permittivity * dot(electric, electric) + dot(magnetic, magnetic));
    return force;
}

const THREADS = 256u;
var<workgroup> shares: array<vec4<f32>, THREADS>;

@compute @workgroup_size(THREADS)
fn weigh(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) k: u32) {
    let cage = cages[group.x];
    let size = cage.upper - cage.lower;
    let middle = 0.5 * vec3<f32>(cage.upper + cage.lower);
    var sum = vec4(0.0);
    for (var axis = 0u; axis < AXES; axis++) {
        let b = (axis + 1u) % 3u;
        let c = (axis + 2u) % 3u;
        let many = size[b] * size[c];
        let each = (many + THREADS - 1u) / THREADS;
        for (var n = k * each; n < min((k + 1u) * each, many); n++) {
            var id: vec3<u32>;
            id[b] = cage.lower[b] + n % size[b];
            id[c] = cage.lower[c] + n / size[b];
            for (var end = 0u; end < 2u; end++) {
                id[axis] = select(cage.lower[axis], cage.upper[axis], end == 1u);
                let push = select(-1.0, 1.0, end == 1u) * stress(id, axis, cage.permittivity);
                var arm = vec3<f32>(id) + 0.5 - middle;
                arm[axis] -= 0.5;
                sum += vec4(push, arm.x * push.y - arm.y * push.x);
            }
        }
    }
    shares[k] = sum;
    workgroupBarrier();
    if k != 0u {
        return;
    }
    for (var n = 1u; n < THREADS; n++) {
        sum += shares[n];
    }
    let boxes = arrayLength(&cages);
    let samples = arrayLength(&forces) / boxes;
    forces[clock[1] % samples * boxes + group.x] = cage.scale * sum;
}
