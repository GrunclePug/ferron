// A ball for every particle that the smooth fields lost, such as a single drop.

@group(0) @binding(0) var<uniform> field: Field;
@group(0) @binding(1) var<storage, read> positions: array<f32>;
@group(0) @binding(2) var<storage, read> velocities: array<f32>;
@group(0) @binding(3) var<storage, read> labels: array<u32>;
@group(0) @binding(4) var<storage, read> flags: array<u32>;
@group(0) @binding(5) var<storage, read> distances: array<f32>;
@group(0) @binding(6) var<storage, read_write> strays: Strays;

struct Strays {
    groups: array<atomic<u32>, 3>,
    count: atomic<u32>,
    // Place in the grid, and radius. Both count in node distances.
    balls: array<vec4<f32>>,
}

// Where there is no distance, everything around is full.
fn distance_at(at: vec3<u32>) -> f32 {
    let inside = min(at, field.nodes.xyz - 1u);
    if (flags[brick_index(field, inside / BRICK)] & DONE) == 0u {
        return -field.cut;
    }
    return distances[node_index(field, inside)];
}

fn along_x(at: vec3<u32>, part: f32) -> f32 {
    return mix(distance_at(at), distance_at(at + vec3(1u, 0u, 0u)), part);
}

fn along_y(at: vec3<u32>, part: vec3<f32>) -> f32 {
    return mix(along_x(at, part.x), along_x(at + vec3(0u, 1u, 0u), part.x), part.y);
}

@compute @workgroup_size(256)
fn find_strays(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= field.count || !belongs(labels[i]) {
        return;
    }
    let at = (drawn_at(i) - field.lower.xyz) / field.step;
    if !(all(at >= vec3(0.0)) && all(at <= vec3<f32>(field.nodes.xyz - 1u))) {
        return;
    }
    let first = vec3<u32>(at);
    let part = at - floor(at);
    var here = along_y(first, part);
    if DIM == 3u {
        here = mix(here, along_y(first + vec3(0u, 0u, 1u), part), part.z);
    }
    let out = saturate((here / field.spacing + 0.35) / 0.45);
    if out > 0.0 {
        let slot = atomicAdd(&strays.count, 1u);
        if slot % 256u == 0u {
            atomicAdd(&strays.groups[1], 1u);
        }
        strays.balls[slot] = vec4(at, out * field.ball / field.step);
    }
}
