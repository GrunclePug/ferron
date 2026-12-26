// What a ray through the thin disk ends in, for the passes that find it and those that use it.
//
// The struct matches `GpuRayHit` in `src/gpu_tracer.rs`.

// 16-byte aligned RayHit record (native u32 flags to avoid float bitcast NaN/FTZ issues).
struct RayHit {
    r_hit: f32,
    phi_hit: f32,
    redshift_g: f32,
    flags: u32, // bits 0..2: status (0=Captured, 1=DiskHit, 2=Escaped, 3=BudgetExhausted),
                // bits 2..4: crossing order (clamped 0..3), bits 4..32: step count
};

const STATUS_CAPTURED: u32 = 0u;
const STATUS_DISK_HIT: u32 = 1u;
const STATUS_ESCAPED: u32 = 2u;
const STATUS_BUDGET_EXHAUSTED: u32 = 3u;

fn pack_flags(status: u32, order: u32, steps: u32) -> u32 {
    return (status & 3u) | ((min(order, 3u) & 3u) << 2u) | (min(steps, 0x0FFFFFFFu) << 4u);
}

fn hit_status(flags: u32) -> u32 {
    return flags & 3u;
}
