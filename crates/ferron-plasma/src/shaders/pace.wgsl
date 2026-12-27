// How long the next step is.

@group(0) @binding(7) var<storage, read_write> clock: Clock;
@group(0) @binding(11) var<storage, read_write> fastest: atomic<u32>;

var<workgroup> most: atomic<u32>;

@compute @workgroup_size(64)
fn measure(
    @builtin(global_invocation_id) id: vec3u,
    @builtin(local_invocation_index) local_index: u32,
) {
    let at = vec3i(id);
    if is_inside(at) {
        let q = gas_in(index_of(at));
        var rate = 0.0;
        for (var axis = 0u; axis < 3u; axis += 1u) {
            if CELLS[axis] > 1 {
                let ends = waves(
                    State(q.density, q.pressure, turned(axis, q.speed), turned(axis, q.field)),
                );
                rate += max(ends.y, -ends.x) / SPACING[axis];
                if RESISTS {
                    rate += 2.4 * rules.courant * rules.resistance
                        / (SPACING[axis] * SPACING[axis]);
                }
            }
        }
        // The larger of two numbers that aren't below 0 also has the larger bits.
        atomicMax(&most, bitcast<u32>(rate));
    }
    workgroupBarrier();
    if local_index == 0u {
        atomicMax(&fastest, atomicLoad(&most));
    }
}

@compute @workgroup_size(1)
fn tick() {
    var rate = rules.fixed;
    if rate <= 0.0 {
        rate = bitcast<f32>(atomicExchange(&fastest, 0u));
    }
    clock.rate = rate;
    let left = max((rules.until - clock.time) + clock.lost, 0.0);
    let step = min(rules.courant / rate, left);
    clock.step = step;
    // Kahan's way to add small numbers to a large one.
    let more = step - clock.lost;
    let time = clock.time + more;
    clock.lost = (time - clock.time) - more;
    clock.time = time;
    clock.steps += u32(step > 0.0);
}
