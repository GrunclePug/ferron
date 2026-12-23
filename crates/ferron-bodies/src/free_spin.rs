//! Bodies that spin freely on the GPU, which Nexus leaves out. 3D only: on a plane a free body
//! just keeps its spin.

use ferron_gpu::{GpuContext, wgpu};

/// Bodies in a workgroup of the shader.
const THREADS: u32 = 64;

/// What to do before and after each step of Nexus.
pub struct FreeSpin {
    before: (wgpu::ComputePipeline, wgpu::BindGroup),
    after: (wgpu::ComputePipeline, wgpu::BindGroup),
    settings: wgpu::Buffer,
    /// How many small steps there are in a step.
    parts: f32,
    count: u32,
}

impl FreeSpin {
    /// `bodies` has the numbers of the `Body` in the shader for each of them. Their places and
    /// velocities are in the other buffers, in the same order.
    pub fn new(
        gpu: &GpuContext,
        bodies: &[[f32; 8]],
        parts: usize,
        poses: &wgpu::Buffer,
        velocities: &wgpu::Buffer,
    ) -> Self {
        let count = bodies.len() as u32;
        // Not empty, because a binding can't be.
        let own = gpu.storage_buffer("inertia", 8 * count.max(1));
        let spins = gpu.storage_buffer("spins", 8 * count.max(1));
        let settings = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spin settings"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        gpu.record_write(&mut encoder, &own, bodies);
        gpu.queue.submit(Some(encoder.finish()));

        let source = include_str!("shaders/spin.wgsl");
        let buffers = [&own, poses, velocities, &spins, &settings];
        let buffers: Vec<_> = (0..).zip(buffers).collect();
        let [before, after] = ["before_step", "after_step"].map(|entry| {
            let pipeline = gpu.compute_pipeline(source, entry);
            let group = gpu.bind_group(&pipeline, &buffers);
            (pipeline, group)
        });
        Self {
            before,
            after,
            settings,
            parts: parts.max(1) as f32,
            count,
        }
    }

    /// Record what comes before a step of `time` seconds.
    pub fn before(&self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, time: f32) {
        let settings = [time.to_bits(), self.parts.to_bits(), self.count, 0];
        gpu.record_write(encoder, &self.settings, &settings);
        self.encode(encoder, &self.before);
    }

    /// Record what comes after a step.
    pub fn after(&self, encoder: &mut wgpu::CommandEncoder) {
        self.encode(encoder, &self.after);
    }

    fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        (pipeline, group): &(wgpu::ComputePipeline, wgpu::BindGroup),
    ) {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups(self.count.div_ceil(THREADS), 1, 1);
    }
}
