//! Random numbers in WGSL against the ones on the CPU.

use ferron_core::random_at;
use ferron_gpu::{GpuContext, RANDOM, read_buffer};

#[test]
fn shaders_and_the_cpu_agree() {
    const COUNT: u32 = 4096;
    let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
    let source = [
        RANDOM,
        "@group(0) @binding(0) var<storage, read_write> out: array<u32>;
        @compute @workgroup_size(256)
        fn look_up(@builtin(global_invocation_id) id: vec3<u32>) {
            let i = id.x;
            let random = random_at(vec2(i * 0x9E3779B9u, 7u), vec2(i, ~i));
            let part = fraction(random);
            out[4u * i] = random.x;
            out[4u * i + 1u] = random.y;
            out[4u * i + 2u] = bitcast<u32>(part.x);
            out[4u * i + 3u] = bitcast<u32>(part.y);
        }",
    ]
    .concat();
    let pipeline = gpu.compute_pipeline(&source, "look_up");
    let out = gpu.storage_buffer("out", COUNT * 4);
    let group = gpu.bind_group(&pipeline, &[(0, &out)]);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(COUNT / 256, 1, 1);
    }
    gpu.queue.submit(Some(encoder.finish()));

    let got: Vec<[u32; 4]> = read_buffer(&gpu, &out, COUNT as usize).expect("read the numbers");
    for (i, got) in (0..COUNT).zip(got) {
        let [a, b] = random_at([i.wrapping_mul(0x9E37_79B9), 7], [i, !i]);
        let part = |x: u32| ((x >> 8) as f32 / 16_777_216.0).to_bits();
        assert_eq!(got, [a, b, part(a), part(b)], "number {i}");
    }
}
