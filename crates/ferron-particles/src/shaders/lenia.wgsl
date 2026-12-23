// Particle Lenia. Every particle moves down the slope of its own energy: how much it is pushed by
// those that are too close, less how much it likes the density around it.

struct Lenia {
    radius: f32,      // particles further apart don't notice each other
    unit: f32,        // particles closer than this repel. All other lengths are in this unit
    ring: f32,        // the distance at which neighbours count the most
    width: f32,       // how wide the ring is
    weight: f32,      // how much a neighbour on the ring counts
    density: f32,     // the density they want
    tolerance: f32,   // how far from it they still care
    repulsion: f32,
    time_step: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(1) var<uniform> lenia: Lenia;

@compute @workgroup_size(256)
fn interact(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= particle_count() {
        return;
    }
    let p = position_of(near[i]);

    var density = 0.0;
    var slope: Vec;
    var push: Vec;
    let home = grid_coord(grid, p);
    for (var k = 0u; k < RANGES; k++) {
        let cells = grid_range(grid, home, k);
        for (var j = starts[cells.first]; j < starts[cells.end]; j++) {
            let offset = grid_offset(grid, p, position_of(near[j])) / lenia.unit;
            let squared = dot(offset, offset);
            if squared * lenia.unit * lenia.unit >= lenia.radius * lenia.radius {
                continue;
            }
            let distance = sqrt(squared);
            let away = (distance - lenia.ring) / lenia.width;
            // The particle counts itself, too.
            let part = lenia.weight * exp(-away * away);
            density += part;
            // Particles in exactly the same place have no direction to go in.
            if squared > 0.0 {
                let direction = offset / distance;
                slope += direction * (2.0 * away / lenia.width * part);
                push -= direction * max(1.0 - distance, 0.0);
            }
        }
    }

    let off = (density - lenia.density) / lenia.tolerance;
    let wish = -2.0 * off / lenia.tolerance * exp(-off * off);
    let velocity = (slope * wish + push * lenia.repulsion) * lenia.unit;
    store(i, moved(Motion(p, velocity), lenia.time_step));
    labels[i] = near[i].w;
}
