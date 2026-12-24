// Cells of particles, for colours and velocities.

struct Paint {
    cells: vec4<u32>,              // cells along each axis, and the first key for the others
    colours: array<vec4<u32>, 8>,  // one for each kind
    wide: f32,                     // node distances along a cell
    reach: f32,                    // how far away a particle still counts
    sorted: u32,                   // particles that are sorted, with those left out
    has_own: u32,                  // 1 if particles can have a colour of their own
    colour: u32,                   // 1 if somebody wants the colours
    velocity: u32,
    inside: u32,                   // 1 for all nodes in the matter, not only those at the surface
    pad: u32,
}

// What a particle leaves on the surface.
struct Dab {
    place: vec3<f32>, // in node distances
    colour: u32,
    velocity: u32,
    lift: u32,        // velocity along z
}

fn cell_index(at: vec3<u32>) -> u32 {
    return at.x + paint.cells.x * (at.y + paint.cells.y * at.z);
}
