// Sorts the particles into cells, to find those around a node.

@group(0) @binding(0) var<uniform> field: Field;
@group(0) @binding(1) var<storage, read> positions: array<f32>;
@group(0) @binding(2) var<storage, read> velocities: array<f32>;
@group(0) @binding(3) var<storage, read> labels: array<u32>;
@group(0) @binding(4) var<uniform> paint: Paint;
@group(0) @binding(5) var<storage, read_write> keys: array<u32>;
@group(0) @binding(6) var<storage, read> order: array<u32>;
@group(0) @binding(7) var<storage, read> own_colours: array<u32>;
@group(0) @binding(8) var<storage, read_write> dabs: array<Dab>;

@compute @workgroup_size(256)
fn assign(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= paint.sorted {
        return;
    }
    // Sorting takes long if many have the same key, so those left out get some of their own.
    var key = paint.cells.w + i / 64u;
    if i < field.count && belongs(labels[i]) {
        let at = (drawn_at(i) - field.lower.xyz) / field.step;
        // One more cell on each side is for particles just beyond the grid.
        let cell = floor(at / paint.wide) + vec3(1.0, 1.0, f32(DIM - 2u));
        if all(cell >= vec3(0.0)) && all(cell < vec3<f32>(paint.cells.xyz)) {
            key = cell_index(vec3<u32>(cell));
        }
    }
    keys[i] = key;
}

@compute @workgroup_size(256)
fn collect(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = order[id.x];
    if id.x >= paint.sorted || i >= field.count {
        return;
    }
    let label = labels[i];
    var colour = 0u;
    if paint.has_own == 1u {
        colour = own_colours[label >> 8u];
    }
    if colour == 0u {
        colour = paint.colours[(label & field.kind_bits) / 4u][(label & field.kind_bits) % 4u];
    }
    let velocity = velocity_of(i);
    dabs[id.x] = Dab(
        (drawn_at(i) - field.lower.xyz) / field.step,
        colour,
        pack2x16float(velocity.xy),
        pack2x16float(vec2(velocity.z, 0.0)),
    );
}
