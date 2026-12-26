//! What a radio picture looks like on a screen.
//!
//! The light of [`GasTracer`](crate::gas_tracer::GasTracer) can be blurred as by a telescope as
//! large as the Earth. Brightness then becomes a colour, and the way in which the light swings is
//! drawn as short lines, or as streaks in the picture as in the famous one of M87*. Radio waves have
//! no colours for an eye, so all of this is a choice.

use bytemuck::{Pod, Zeroable};
use ferron_gpu::GpuContext;

/// `struct Screen` in `shaders/radio_screen.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct Uniforms {
    size: [u32; 4],
    show: [f32; 4],
    lines: [f32; 4],
    faint: [f32; 4],
}

const _: () = assert!(size_of::<Uniforms>() == 64);

/// How polarisation is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lines {
    None,
    /// Short lines along the direction in which the light swings, longer for more of such light.
    Short,
    /// Streaks along the same direction.
    Streaks,
}

/// How a picture is drawn.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Drawing {
    /// Pixels of the picture.
    pub size: [u32; 2],
    /// Where its upper left corner goes on the target.
    pub at: [u32; 2],
    /// Pixels of the target that it is stretched over.
    pub screen: [u32; 2],
    /// Make all of the target black first.
    pub clear: bool,
    /// `I` that is drawn as white.
    pub white: f64,
    /// The brightness is drawn to this power: 1 as it is, and less to see faint light too.
    pub power: f64,
    /// Width of the beam at half its height, in pixels of the picture. 0 for a sharp picture.
    pub beam: f64,
    pub lines: Lines,
    /// How far short lines are apart, in pixels of the picture.
    pub apart: f64,
    /// Polarised light that gets a line of that length.
    pub longest: f64,
}

/// Draws radio pictures.
pub struct RadioScreen {
    across: wgpu::ComputePipeline,
    down: wgpu::ComputePipeline,
    paint: wgpu::RenderPipeline,
    settings: wgpu::Buffer,
    /// Between the blur along one axis and the other, and after both.
    between: Option<[wgpu::Buffer; 2]>,
}

impl RadioScreen {
    /// For targets of this format, which has to be one that takes linear light.
    pub fn new(gpu: &GpuContext, format: wgpu::TextureFormat) -> Self {
        let source = include_str!("shaders/radio_screen.wgsl");
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("radio-screen"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let paint = gpu
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("radio-screen"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("corner"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("paint"),
                    compilation_options: Default::default(),
                    targets: &[Some(format.into())],
                }),
                multiview_mask: None,
                cache: None,
            });
        Self {
            across: gpu.compute_pipeline(source, "across"),
            down: gpu.compute_pipeline(source, "down"),
            paint,
            settings: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("radio-screen-settings"),
                size: size_of::<Uniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            between: None,
        }
    }

    /// Record a picture of `light` (`I`, `Q`, `U` and `V` for each pixel) into `target`.
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        light: &wgpu::Buffer,
        target: &wgpu::TextureView,
        drawing: &Drawing,
    ) {
        let [width, height] = drawing.size;
        let sigma = drawing.beam / libm::sqrt(8.0 * std::f64::consts::LN_2);
        let kind = match drawing.lines {
            Lines::None => 0.0,
            Lines::Short => 1.0,
            Lines::Streaks => 2.0,
        };
        let grain = 2.2 * f64::from(height) / 720.0;
        let settings = Uniforms {
            size: [width, height, drawing.screen[0], drawing.screen[1]],
            show: [drawing.white, sigma, kind, drawing.apart].map(|part| part as f32),
            lines: [
                drawing.longest,
                grain,
                f64::from(drawing.at[0]),
                f64::from(drawing.at[1]),
            ]
            .map(|part| part as f32),
            faint: [drawing.power as f32, 0.0, 0.0, 0.0],
        };
        gpu.record_write(encoder, &self.settings, &[settings]);
        let mut shown = light;
        if sigma > 0.0 {
            let len = 4 * width * height;
            let fits = |old: &[wgpu::Buffer; 2]| old[0].size() == u64::from(len) * 4;
            if !self.between.as_ref().is_some_and(fits) {
                self.between =
                    Some(["radio-half", "radio-blurred"].map(|name| gpu.storage_buffer(name, len)));
            }
            let [half, all] = self.between.as_ref().expect("made above if missing");
            let steps = [(&self.across, light, half), (&self.down, half, all)];
            for (pipeline, from, to) in steps {
                let group = gpu.bind_group(pipeline, &[(0, &self.settings), (1, from), (2, to)]);
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
            }
            shown = all;
        }
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("radio-screen"),
            layout: &self.paint.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.settings.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: shown.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("radio-screen"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: if drawing.clear {
                        wgpu::LoadOp::Clear(wgpu::Color::BLACK)
                    } else {
                        wgpu::LoadOp::Load
                    },
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let [[left, top], [wide, high]] = [drawing.at, drawing.screen];
        pass.set_viewport(left as f32, top as f32, wide as f32, high as f32, 0.0, 1.0);
        pass.set_scissor_rect(left, top, wide, high);
        pass.set_pipeline(&self.paint);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }
}
