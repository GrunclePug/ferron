//! Runs single functions of the shaders, to compare them with the exact ones.

use ferron_gpu::{GpuContext, RANDOM};

use super::super::tracer::Grids;
use super::{Needs, Row};

/// What a shader makes of each input, with some rows at the start of the tables. `body` sets `out` from
/// `a` and `b`, two `vec4<f32>` each.
pub(super) fn run(needs: Needs, rows: &[Row], inputs: &[[Row; 2]], body: &str) -> Vec<[Row; 2]> {
    let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
    let entry = format!(
        "@group(0) @binding(20) var<storage, read> inputs: array<array<vec4<f32>, 2>>;\n\
         @group(0) @binding(21) var<storage, read_write> outputs: array<array<vec4<f32>, 2>>;\n\
         @compute @workgroup_size(64)\n\
         fn check(@builtin(global_invocation_id) id: vec3<u32>) {{\n    \
         if id.x >= arrayLength(&inputs) || arrayLength(&tables) == 0u {{\n        return;\n    }}\n    \
         let a = inputs[id.x][0];\n    let b = inputs[id.x][1];\n    \
         var out: array<vec4<f32>, 2>;\n{body}\n    outputs[id.x] = out;\n}}\n"
    );
    let source = [
        Grids::None.first_line(),
        &needs.first_lines(0),
        include_str!("../../shaders/volume_scene.wgsl"),
        RANDOM,
        include_str!("../../shaders/volume_matter.wgsl"),
        Grids::None.stain(),
        &needs.shader(),
        &entry,
    ]
    .concat();
    let pipeline = gpu.compute_pipeline(&source, "check");
    let words = 8 * inputs.len() as u32;
    let buffers = ["check-inputs", "check-outputs"].map(|label| gpu.storage_buffer(label, words));
    gpu.queue
        .write_buffer(&buffers[0], 0, bytemuck::cast_slice(inputs));
    let tables = gpu.storage_buffer("check-tables", 4 * rows.len().max(1) as u32);
    gpu.queue
        .write_buffer(&tables, 0, bytemuck::cast_slice(rows));
    let bound = [(2, &tables), (20, &buffers[0]), (21, &buffers[1])];
    let group = gpu.bind_group(&pipeline, &bound);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let mut pass = encoder.begin_compute_pass(&Default::default());
    pass.set_pipeline(&pipeline);
    pass.set_bind_group(0, &group, &[]);
    pass.dispatch_workgroups((inputs.len() as u32).div_ceil(64), 1, 1);
    drop(pass);
    gpu.queue.submit(Some(encoder.finish()));
    ferron_gpu::read_buffer(&gpu, &buffers[1], inputs.len()).expect("reads the numbers")
}

/// Largest difference between two lists of rows.
pub(super) fn worst(found: &[Row], right: &[[f64; 4]]) -> f64 {
    let pairs = found.iter().flatten().zip(right.iter().flatten());
    pairs
        .map(|(found, right)| (f64::from(*found) - right).abs())
        .fold(0.0, f64::max)
}
