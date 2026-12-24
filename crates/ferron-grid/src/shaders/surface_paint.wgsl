// Colour and velocity of the matter at the nodes around the surface, or at those inside as well: the
// mean of the particles close by.

struct List {
    groups: vec3<u32>,
    count: u32,
}

@group(0) @binding(0) var<uniform> field: Field;
@group(0) @binding(1) var<uniform> paint: Paint;
@group(0) @binding(2) var<storage, read> lists: array<List, 4>;
@group(0) @binding(3) var<storage, read> bricks: array<u32>;
@group(0) @binding(4) var<storage, read> distances: array<f32>;
@group(0) @binding(5) var<storage, read> starts: array<u32>;
@group(0) @binding(6) var<storage, read> dabs: array<Dab>;
@group(0) @binding(7) var<storage, read_write> colours: array<u32>;
@group(0) @binding(8) var<storage, read_write> speeds: array<vec2<u32>>;
@group(0) @binding(9) var<storage, read> flags: array<u32>;

fn sign_at(at: vec3<u32>) -> u32 {
    return select(1u, 2u, distances[node_index(field, min(at, field.nodes.xyz - 1u))] < 0.0);
}

fn signs_in_row(at: vec3<u32>) -> u32 {
    return sign_at(vec3(max(at.x, 1u) - 1u, at.yz)) | sign_at(at) | sign_at(at + vec3(1u, 0u, 0u));
}

fn signs_in_layer(at: vec3<u32>) -> u32 {
    return signs_in_row(vec3(at.x, max(at.y, 1u) - 1u, at.z))
        | signs_in_row(at)
        | signs_in_row(at + vec3(0u, 1u, 0u));
}

// Whether the surface goes through one of the cells that this node is a corner of.
fn at_surface(at: vec3<u32>) -> bool {
    var signs = signs_in_layer(at);
    if DIM == 3u {
        signs |= signs_in_layer(vec3(at.xy, max(at.z, 1u) - 1u));
        signs |= signs_in_layer(at + vec3(0u, 0u, 1u));
    }
    return signs == 3u;
}

@compute @workgroup_size(64)
fn brush(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let slot = group.x + 256u * group.y;
    let all = paint.inside == 1u;
    if slot >= select(lists[DONE_LIST].count, field.bricks.w, all) {
        return;
    }
    let brick = select(bricks[DONE_LIST * field.bricks.w + slot], slot, all);
    let at = brick_at(field, brick) * BRICK + in_brick(thread);
    if any(at >= field.nodes.xyz) {
        return;
    }
    let within = all && distances[node_index(field, at)] < 0.0;
    // Bricks that aren't on the list are on one side of the surface.
    if !within && ((flags[brick] & DONE) == 0u || !at_surface(at)) {
        return;
    }
    let place = vec3<f32>(at);
    let home = vec3<u32>(place / paint.wide) + vec3(1u, 1u, DIM - 2u);
    var colour = vec3(0.0);
    var velocity = vec3(0.0);
    var total = 0.0;
    for (var k = 0u; k < NEIGHBOURS / 3u; k++) {
        // There is a cell beyond every one that has nodes.
        let row = cell_index(home + vec3(0u, k % 3u, k / 3u) - vec3(1u, 1u, DIM - 2u));
        let end = starts[row + 3u];
        for (var j = starts[row]; j < end; j++) {
            let away = dabs[j].place - place;
            let near = 1.0 - dot(away, away) / (paint.reach * paint.reach);
            if near > 0.0 {
                let weight = near * near * near;
                // The square roots are stored, for more of the 8 bits for dark colours.
                let root = unpack4x8unorm(dabs[j].colour).rgb;
                colour += weight * root * root;
                velocity += weight
                    * vec3(unpack2x16float(dabs[j].velocity), unpack2x16float(dabs[j].lift).x);
                total += weight;
            }
        }
    }
    let node = node_index(field, at);
    let scale = select(0.0, 1.0 / total, total > 0.0);
    if paint.colour == 1u {
        colours[node] = pack4x8unorm(vec4(sqrt(colour * scale), 1.0));
    }
    if paint.velocity == 1u {
        let mean = velocity * scale;
        speeds[node] = vec2(pack2x16float(mean.xy), pack2x16float(vec2(mean.z, 0.0)));
    }
}
