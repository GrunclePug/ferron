//! Pictures that are exactly right in the end, for everything else to be compared with.

use bytemuck::{Pod, Zeroable};
use ferron_gpu::{GpuContext, read_buffer};
use glam::Vec3;

use crate::layout::Kind;
use crate::{Bands, Eye, LightError, Stage};

/// `Settings` in `reference.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Settings {
    eye: Vec3,
    pass_number: u32,
    right: Vec3,
    width: u32,
    up: Vec3,
    height: u32,
    ahead: Vec3,
    most: u32,
    spread: f32,
    seed: u32,
    first_row: u32,
    pad: u32,
}

const _: () = assert!(size_of::<Settings>() == 80);

/// Follows light backwards from the eye, one path for each pixel in a pass, with rays to the lamps from
/// each surface. It takes no shortcuts: with enough passes, the noise goes away and what is left is
/// right. Small lamps behind glass or in mirrors need very many.
pub struct Reference {
    pipeline: wgpu::ComputePipeline,
    version: u32,
    source: String,
    layout: wgpu::BindGroupLayout,
    settings: wgpu::Buffer,
    film: wgpu::Buffer,
    size: [u32; 2],
    eye: Eye,
    passes: u32,
    seed: u32,
    most: u32,
}

impl Reference {
    /// Prepare to make a picture of a world.
    ///
    /// # Errors
    ///
    /// If the picture doesn't fit into a buffer of the device.
    pub fn new(
        gpu: &GpuContext,
        stage: &Stage,
        size: [u32; 2],
        eye: Eye,
        seed: u32,
    ) -> Result<Self, LightError> {
        let bytes = u64::from(size[0]) * u64::from(size[1]) * 16;
        gpu.require_limits(&wgpu::Limits {
            max_buffer_size: bytes,
            max_storage_buffer_binding_size: bytes,
            ..wgpu::Limits::downlevel_defaults()
        })?;
        let layout = crate::layout::layout(
            gpu,
            "light-reference",
            &[(0, Kind::Uniform), (1, Kind::Write)],
        );
        let source = source(stage);
        Ok(Self {
            pipeline: pipeline(gpu, stage, &layout, &source),
            version: stage.version(),
            source,
            layout,
            settings: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("light-reference"),
                size: size_of::<Settings>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            film: gpu.storage_buffer("light-film", size[0] * size[1] * 4),
            size,
            eye,
            passes: 0,
            seed,
            most: 64,
        })
    }

    /// End paths after so many surfaces. 64 to begin with.
    pub fn set_most(&mut self, most: u32) {
        self.most = most;
    }

    /// Record a pass over some rows of the picture. A pass is whole after the last row.
    pub fn encode_rows(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        stage: &Stage,
        rows: std::ops::Range<u32>,
    ) {
        let [width, height] = self.size;
        let [right, up, ahead] = self.eye.axes(width as f32 / height as f32);
        gpu.record_write(
            encoder,
            &self.settings,
            &[Settings {
                eye: self.eye.at,
                pass_number: self.passes,
                right,
                width,
                up,
                height,
                ahead,
                most: self.most,
                spread: self.eye.spread(height),
                seed: self.seed,
                first_row: rows.start,
                pad: 0,
            }],
        );
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("light-reference"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.settings.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.film.as_entire_binding(),
                },
            ],
        });
        if self.version != stage.version() {
            let source = source(stage);
            if source != self.source {
                self.pipeline = pipeline(gpu, stage, &self.layout, &source);
                self.source = source;
            }
            self.version = stage.version();
        }
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        stage.bind(&mut pass);
        pass.dispatch_workgroups(width.div_ceil(8), rows.len().div_ceil(8) as u32, 1);
        drop(pass);
        if rows.end >= height {
            self.passes += 1;
        }
    }

    /// Follow light for some whole passes, and wait for them.
    ///
    /// # Errors
    ///
    /// If the device is lost.
    pub fn run(&mut self, gpu: &GpuContext, stage: &Stage, passes: u32) -> Result<(), LightError> {
        // Few enough rows at a time that the card can do something else in between.
        let step = (1_u32 << 20).div_ceil(self.size[0]).next_multiple_of(8);
        for _ in 0..passes {
            for first in (0..self.size[1]).step_by(step as usize) {
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                let last = (first + step).min(self.size[1]);
                self.encode_rows(gpu, &mut encoder, stage, first..last);
                gpu.queue.submit(Some(encoder.finish()));
            }
            gpu.wait_idle()?;
        }
        Ok(())
    }

    /// Passes so far.
    pub fn passes(&self) -> u32 {
        self.passes
    }

    /// The luminance in cd/m² of each pixel, with rows from the top.
    ///
    /// # Errors
    ///
    /// If the device is lost.
    pub fn read(&self, gpu: &GpuContext) -> Result<Vec<Bands>, LightError> {
        let count = self.size[0] as usize * self.size[1] as usize;
        let film: Vec<Bands> = read_buffer(gpu, &self.film, count)?;
        let share = 1.0 / self.passes.max(1) as f32;
        Ok(film.into_iter().map(|light| light * share).collect())
    }
}

fn source(stage: &Stage) -> String {
    stage.source() + include_str!("shaders/reference.wgsl")
}

fn pipeline(
    gpu: &GpuContext,
    stage: &Stage,
    layout: &wgpu::BindGroupLayout,
    source: &str,
) -> wgpu::ComputePipeline {
    let module = crate::layout::module(gpu, "light-reference", source.to_owned());
    stage.pipeline(gpu, layout, &module, "reference")
}
