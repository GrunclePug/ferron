// The gas around a hole as `Cell` in `cells.rs` of `ferron-blackhole`: density, heat, `ũ` and
// `B^i = *F^it`, both along `r`, along `θ`, and along `φ` times `sin θ`.

@group(0) @binding(15) var<storage, read_write> cells: array<array<vec4f, 2>>;
@group(0) @binding(14) var<uniform> look: vec4u;

@compute @workgroup_size(64)
fn write_cells(@builtin(global_invocation_id) id: vec3u) {
    let at = vec3i(id);
    if !is_inside(at) {
        return;
    }
    let q = gas_in(index_of(at));
    let space = space_in(at);
    let by = vec3f(1.0, 1.0 / space.radius, 1.0 / space.radius);
    let speed = q.speed * by;
    let field = q.field * by / space.lapse;
    let one = u32(CELLS.x * CELLS.y * CELLS.z);
    let to = look.z * one + u32((at.z * CELLS.y + at.y) * CELLS.x + at.x);
    cells[to] = array<vec4f, 2>(
        vec4f(q.density, q.pressure / (HEAT - 1.0), speed.xy),
        vec4f(speed.z, field),
    );
}
