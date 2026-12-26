// Fills the tables that `film_mirror` reads for rough surfaces whose film has another thickness at each
// place: a step of the thickness for each `y`, a step of the cosine for each `x`, and a thing for each `z`.
// `scene`, `tables` (which this one may write) and the films come from the shaders before it.

const COATED: f32 = 4.0;

@compute @workgroup_size(8, 8)
fn fill_mirrors(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = optic_of(id.z);
    if row == 0u || tables[row].x != COATED || tables[row + 3u].w == 0.0 {
        return;
    }
    let range = tables[row + 4u + 2u * u32(tables[row].y)];
    if id.y >= u32(range.z) || id.x >= MIRROR_STEPS {
        return;
    }
    // The formulas have no value for light along the surface, which reflects all of it.
    let cosine = max(f32(id.x) / f32(MIRROR_STEPS - 1u), 1e-4);
    let scale = range.x + f32(id.y) / range.y;
    let behind = Wave(scene.things[id.z].colour, scene.things[id.z].other);
    let change = film_change(row, cosine, scale, Light(1.0), behind, false).reflected;
    let at = u32(tables[row + 3u].w) + 4u * (id.y * MIRROR_STEPS + id.x);
    tables[at] = change.whole;
    tables[at + 1u] = change.cross;
    tables[at + 2u] = change.re;
    tables[at + 3u] = change.im;
}
