//! X-ray pictures and slices of a scan, as they hang on a wall or stand on a doctor's screen.

use bytemuck::{Pod, Zeroable};
use ferron_gpu::{GpuContext, wgpu};
use wgpu::util::DeviceExt as _;

use crate::camera::Picture;

/// How many steps [`Kinds::curves`] has.
pub const CURVE: usize = 64;

/// What light and heavy things do to two parts of the light, to tell them apart by colour.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kinds {
    /// The curves go from 0 to this, as -ln of the share of the softer light that arrives.
    pub reach: f32,
    /// The same for the harder light behind plastic, aluminium and iron.
    pub curves: [[f32; 3]; CURVE],
}

/// What the numbers in a film mean, and how they look.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Tone<'a> {
    /// The share of the light that arrives, from 1 to 0. Its -ln shows, dark where nothing is in the
    /// way.
    Light,
    /// The number itself, dark where it is low.
    Value,
    /// The number itself, in the colours of something hot.
    Hot,
    /// As [`Light`](Self::Light), but bright where nothing is in the way, orange behind plastic and
    /// food, green behind light metals and blue behind heavy ones.
    Kinds {
        /// How many `f32` come before the picture that harder light made.
        second: u32,
        kinds: &'a Kinds,
    },
}

/// A flat picture with one `f32` for each pixel.
#[derive(Clone, Copy, Debug)]
pub struct Film<'a> {
    pub values: &'a wgpu::Buffer,
    /// How many `f32` come before them.
    pub first: u32,
    /// From a pixel to the next one, and from a row to the next one.
    pub steps: [u32; 2],
    pub size: [u32; 2],
    /// Its upper left corner and its size, in parts of the picture.
    pub corner: [f32; 2],
    pub span: [f32; 2],
    pub tone: Tone<'a>,
    /// The numbers that are black and white, after the tone.
    pub window: [f32; 2],
}

/// `Film` in `films.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    corner: [f32; 2],
    span: [f32; 2],
    size: [u32; 2],
    steps: [u32; 2],
    window: [f32; 2],
    first: u32,
    second: u32,
    tone: u32,
    reach: f32,
    _pad: [u32; 2],
    curves: [[f32; 4]; CURVE],
}

const _: () = assert!(size_of::<Uniform>() == 64 + 16 * CURVE);

/// Draws films.
pub struct FilmRenderer {
    pipeline: wgpu::RenderPipeline,
}

impl FilmRenderer {
    /// Prepare to draw to textures of `format`.
    pub fn new(gpu: &GpuContext, format: wgpu::TextureFormat) -> Self {
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("films"),
                source: wgpu::ShaderSource::Wgsl(
                    concat!(
                        include_str!("shaders/hot.wgsl"),
                        include_str!("shaders/films.wgsl")
                    )
                    .into(),
                ),
            });
        let pipeline = gpu
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("films"),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("corner"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleStrip,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fill"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(format.into())],
                }),
                multiview_mask: None,
                cache: None,
            });
        Self { pipeline }
    }

    /// Record films next to each other. `background` is the linear sRGB colour behind them, or
    /// `None` to keep what is there.
    pub fn encode(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target: Picture<'_>,
        background: Option<[f64; 3]>,
        films: &[Film<'_>],
    ) {
        let load = background.map_or(wgpu::LoadOp::Load, |[r, g, b]| {
            wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a: 1.0 })
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("films"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        for film in films {
            let mut uniform = Uniform {
                corner: film.corner,
                span: film.span,
                size: film.size,
                steps: film.steps,
                window: film.window,
                first: film.first,
                second: film.first,
                tone: 0,
                reach: 1.0,
                _pad: [0; 2],
                curves: [[0.0; 4]; CURVE],
            };
            match film.tone {
                Tone::Light => {}
                Tone::Value => uniform.tone = 1,
                Tone::Hot => uniform.tone = 3,
                Tone::Kinds { second, kinds } => {
                    uniform.tone = 2;
                    uniform.second = second;
                    uniform.reach = kinds.reach;
                    uniform.curves = kinds.curves.map(|[a, b, c]| [a, b, c, 0.0]);
                }
            }
            let uniform = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("film"),
                    contents: bytemuck::bytes_of(&uniform),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("film"),
                layout: &self.pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: film.values.as_entire_binding(),
                    },
                ],
            });
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..4, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use ferron_gpu::read_rgba8_texture;

    use super::*;

    /// The pixels of a film with two columns and one row, 8 pixels wide.
    fn shown(gpu: &GpuContext, values: &[f32], tone: Tone, window: [f32; 2]) -> Vec<[u8; 4]> {
        let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 8,
                height: 8,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let values = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(values),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        FilmRenderer::new(gpu, target.format()).encode(
            gpu,
            &mut encoder,
            Picture {
                view: &target.create_view(&Default::default()),
                width: 8,
                height: 8,
            },
            Some([1.0, 0.0, 0.0]),
            &[Film {
                values: &values,
                first: 0,
                steps: [1, 2],
                size: [2, 1],
                corner: [0.0, 0.5],
                span: [1.0, 0.5],
                tone,
                window,
            }],
        );
        gpu.queue.submit(Some(encoder.finish()));
        read_rgba8_texture(gpu, &target, 8, 8)
            .unwrap()
            .as_chunks::<4>()
            .0
            .to_vec()
    }

    #[test]
    fn films_are_dark_where_light_arrives() {
        let gpu = GpuContext::new_headless(true).unwrap();
        let film = shown(&gpu, &[1.0, 0.1], Tone::Light, [0.0, 2.0]);
        // Nothing above the film.
        assert_eq!(film[3 * 8], [255, 0, 0, 255]);
        let [left, right] = [film[6 * 8], film[6 * 8 + 7]];
        assert!(left[1] < 12 && right[1] > 200, "{left:?} {right:?}");
        // The same as numbers is the other way around.
        let film = shown(&gpu, &[1.0, 0.1], Tone::Value, [0.0, 1.0]);
        let [left, right] = [film[6 * 8], film[6 * 8 + 7]];
        assert!(left[1] > 200 && right[1] < 110, "{left:?} {right:?}");
        // Something hot is white, and something warm is red.
        let film = shown(&gpu, &[1.0, 0.3], Tone::Hot, [0.0, 1.0]);
        let [left, right] = [film[6 * 8], film[6 * 8 + 7]];
        assert!(left[0] > 240 && left[1] > 230, "{left:?}");
        assert!(right[0] > 100 && right[1] < 90, "{right:?}");
    }

    #[test]
    fn colours_tell_plastic_from_iron() {
        let gpu = GpuContext::new_headless(true).unwrap();
        // Harder light is stopped less by a half, a third and a tenth.
        let kinds = Kinds {
            reach: 4.0,
            curves: std::array::from_fn(|i| {
                let soft = 4.0 * i as f32 / (CURVE - 1) as f32;
                [soft / 2.0, soft / 3.0, soft / 10.0]
            }),
        };
        let values = [1.0, 1.0, 0.5, 0.1].map(|thick| libm::expf(-thick));
        let film = shown(
            &gpu,
            &values,
            Tone::Kinds {
                second: 2,
                kinds: &kinds,
            },
            [0.0, 3.0],
        );
        let [plastic, iron] = [film[6 * 8], film[6 * 8 + 7]].map(|p| p.map(i32::from));
        assert!(plastic[0] > plastic[2] + 60, "{plastic:?}");
        assert!(iron[2] > iron[0] + 60, "{iron:?}");
    }
}
