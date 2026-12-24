//! Drawing things that shine in the dark: dots with a halo, and lines such as their trails.

use bytemuck::{Pod, Zeroable};
use ferron_gpu::GpuContext;
use wgpu::util::DeviceExt as _;

use crate::agx::AgxPresentPass;
use crate::camera::{Camera, DEPTH, Picture};

/// Light adds up here before it is turned into the colours of a screen.
const LIGHT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// `Dot` in `glow.wgsl`: a ball that shines.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Dot {
    pub place: [f32; 3],
    /// In the units of the world.
    pub radius: f32,
    /// Linear sRGB. Values far above 1 look white in the middle.
    pub colour: [f32; 3],
    /// The smallest radius it is drawn with, in pixels.
    pub smallest: f32,
}

/// `Line` in `glow.wgsl`: a straight line. Those that cross get brighter there.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Line {
    pub from: [f32; 3],
    /// In pixels.
    pub width: f32,
    pub to: [f32; 3],
    pub _pad: f32,
    /// Linear sRGB at the start.
    pub from_colour: [f32; 3],
    pub _pad2: f32,
    /// And at the end.
    pub to_colour: [f32; 3],
    pub _pad3: f32,
}

/// `Glow` in `glow.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    view: [[f32; 4]; 4],
    projection: [[f32; 4]; 4],
    size: [f32; 2],
    halo: f32,
    _pad: f32,
}

const _: () = assert!(size_of::<Dot>() == 32 && size_of::<Line>() == 64);
const _: () = assert!(std::mem::offset_of!(Dot, colour) == 16);
const _: () = assert!(std::mem::offset_of!(Line, from_colour) == 32);
const _: () = assert!(size_of::<Uniform>() == 144);

/// How bright a picture is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlowStyle {
    /// Linear sRGB colour behind everything.
    pub background: [f32; 3],
    /// How bright a halo is next to its dot, compared with the dot.
    pub halo: f32,
    /// Everything is this much brighter.
    pub exposure: f32,
}

/// Draws dots and lines. Dots hide what is behind them, and all other light adds up.
pub struct GlowRenderer {
    discs: wgpu::RenderPipeline,
    halos: wgpu::RenderPipeline,
    lines: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    present: AgxPresentPass,
    /// The light and the depth.
    textures: Option<[wgpu::Texture; 2]>,
}

impl GlowRenderer {
    /// Prepare to draw to textures of `format`.
    pub fn new(gpu: &GpuContext, format: wgpu::TextureFormat) -> Self {
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("glow.wgsl"),
                source: wgpu::ShaderSource::Wgsl(include_str!("shaders/glow.wgsl").into()),
            });
        let add = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let add = wgpu::BlendState {
            color: add,
            alpha: add,
        };
        let pipeline = |vertex, fragment, blend, hides| {
            gpu.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(fragment),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &shader,
                        entry_point: Some(vertex),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        buffers: &[],
                    },
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleStrip,
                        ..Default::default()
                    },
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: DEPTH,
                        depth_write_enabled: Some(hides),
                        // A halo is as deep as its dot, which it surrounds.
                        depth_compare: Some(wgpu::CompareFunction::Greater),
                        stencil: wgpu::StencilState::default(),
                        bias: wgpu::DepthBiasState::default(),
                    }),
                    multisample: wgpu::MultisampleState::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &shader,
                        entry_point: Some(fragment),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: LIGHT,
                            blend: Some(blend),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    multiview_mask: None,
                    cache: None,
                })
        };
        Self {
            discs: pipeline(
                "disc_corner",
                "disc",
                wgpu::BlendState::ALPHA_BLENDING,
                true,
            ),
            halos: pipeline("halo_corner", "halo", add, false),
            lines: pipeline("line_corner", "line", add, false),
            uniform: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("glow-uniform"),
                size: size_of::<Uniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            present: AgxPresentPass::new(gpu, format),
            textures: None,
        }
    }

    /// Record a picture.
    #[expect(clippy::too_many_arguments, reason = "each says something else")]
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target: Picture<'_>,
        camera: &Camera,
        style: &GlowStyle,
        dots: &[Dot],
        lines: &[Line],
    ) {
        let Picture {
            view,
            width,
            height,
        } = target;
        let uniform = Uniform {
            view: camera.view().to_cols_array_2d(),
            projection: camera
                .projection(width as f32 / height as f32)
                .to_cols_array_2d(),
            size: [width as f32, height as f32],
            halo: style.halo,
            _pad: 0.0,
        };
        gpu.record_write(encoder, &self.uniform, &[uniform]);
        let group = |pipeline: &wgpu::RenderPipeline, binding, contents: &[u8]| {
            let things = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("glow-things"),
                    contents,
                    usage: wgpu::BufferUsages::STORAGE,
                });
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("glow"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding,
                        resource: things.as_entire_binding(),
                    },
                ],
            })
        };
        if let Some([light, _]) = &self.textures
            && (light.width(), light.height()) != (width, height)
        {
            self.textures = None;
        }
        let [light, depth] = self
            .textures
            .get_or_insert_with(|| {
                let sampled = wgpu::TextureUsages::TEXTURE_BINDING;
                [
                    ("glow-light", LIGHT, sampled),
                    ("glow-depth", DEPTH, wgpu::TextureUsages::empty()),
                ]
                .map(|(label, format, usage)| {
                    gpu.device.create_texture(&wgpu::TextureDescriptor {
                        label: Some(label),
                        size: wgpu::Extent3d {
                            width,
                            height,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format,
                        usage: usage | wgpu::TextureUsages::RENDER_ATTACHMENT,
                        view_formats: &[],
                    })
                })
            })
            .each_ref()
            .map(|texture| texture.create_view(&wgpu::TextureViewDescriptor::default()));
        let [r, g, b] = style.background.map(f64::from);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("glow"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &light,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a: 1.0 }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if !dots.is_empty() {
            for pipeline in [&self.discs, &self.halos] {
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &group(pipeline, 1, bytemuck::cast_slice(dots)), &[]);
                pass.draw(0..4, 0..dots.len() as u32);
            }
        }
        if !lines.is_empty() {
            pass.set_pipeline(&self.lines);
            pass.set_bind_group(0, &group(&self.lines, 2, bytemuck::cast_slice(lines)), &[]);
            pass.draw(0..4, 0..lines.len() as u32);
        }
        drop(pass);
        let light = self.present.create_bind_group(gpu, &light);
        self.present
            .encode(gpu, encoder, &light, view, style.exposure, None);
    }
}

#[cfg(test)]
mod tests {
    use ferron_core::glam::{Vec2, Vec3};
    use ferron_gpu::read_rgba8_texture;

    use super::*;

    const SIZE: u32 = 64;

    fn draw(camera: &Camera, halo: f32, dots: &[Dot], lines: &[Line]) -> Vec<[u8; 4]> {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: SIZE,
                height: SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        GlowRenderer::new(&gpu, target.format()).encode(
            &gpu,
            &mut encoder,
            Picture {
                view: &target.create_view(&Default::default()),
                width: SIZE,
                height: SIZE,
            },
            camera,
            &GlowStyle {
                background: [0.0; 3],
                halo,
                exposure: 1.0,
            },
            dots,
            lines,
        );
        gpu.queue.submit(Some(encoder.finish()));
        read_rgba8_texture(&gpu, &target, SIZE, SIZE)
            .expect("read the picture")
            .as_chunks()
            .0
            .to_vec()
    }

    fn dot(place: Vec3, radius: f32, colour: [f32; 3]) -> Dot {
        Dot {
            place: place.to_array(),
            radius,
            colour,
            smallest: 0.0,
        }
    }

    fn line(from: Vec3, to: Vec3, width: f32) -> Line {
        Line {
            from: from.to_array(),
            width,
            to: to.to_array(),
            from_colour: [0.0, 2.0, 0.0],
            to_colour: [0.0, 2.0, 0.0],
            ..Zeroable::zeroed()
        }
    }

    /// 8 pixels for each unit.
    const FLAT: Camera = Camera::Flat {
        centre: Vec2::ZERO,
        height: 8.0,
    };

    fn bright(pixel: [u8; 4]) -> bool {
        pixel[..3].iter().any(|&part| part > 60)
    }

    #[test]
    fn dots_have_the_right_size() {
        let place = Vec3::new(-2.0, 1.0, 0.0);
        let pixels = draw(&FLAT, 0.0, &[dot(place, 1.0, [2.0; 3])], &[]);
        let count = pixels.iter().filter(|&&pixel| bright(pixel)).count();
        assert!((170..=230).contains(&count), "{count} pixels");
        assert!(bright(pixels[24 * 64 + 16]));

        let halo = draw(&FLAT, 0.5, &[dot(place, 1.0, [2.0; 3])], &[]);
        let more = halo.iter().filter(|&&pixel| bright(pixel)).count();
        assert!(more > 2 * count, "{more} pixels with a halo");

        // Too small to see, unless it has a smallest size.
        let mut tiny = dot(place, 1e-4, [2.0; 3]);
        tiny.smallest = 4.0;
        let pixels = draw(&FLAT, 0.0, &[tiny], &[]);
        let count = pixels.iter().filter(|&&pixel| bright(pixel)).count();
        assert!((38..=64).contains(&count), "{count} pixels");
    }

    #[test]
    fn lines_have_the_right_width() {
        let across = line(Vec3::new(-2.0, 0.0, 0.0), Vec3::new(2.0, 0.0, 0.0), 4.0);
        let pixels = draw(&FLAT, 0.0, &[], &[across]);
        let count = pixels.iter().filter(|&&pixel| bright(pixel)).count();
        assert!((120..=136).contains(&count), "{count} pixels");
        let up = line(Vec3::new(0.0, -2.0, 0.0), Vec3::new(0.0, 2.0, 0.0), 4.0);
        assert_eq!(
            count,
            draw(&FLAT, 0.0, &[], &[up])
                .iter()
                .filter(|&&pixel| bright(pixel))
                .count()
        );
    }

    #[test]
    fn dots_hide_what_is_behind_them() {
        let camera = Camera::Orbit {
            target: Vec3::ZERO,
            distance: 10.0,
            azimuth: 0.0,
            elevation: 0.0,
            fov: 1.0,
        };
        let ball = dot(Vec3::ZERO, 1.0, [2.0, 0.0, 0.0]);
        let green = |z: f32| {
            let line = line(Vec3::new(-3.0, 0.0, z), Vec3::new(3.0, 0.0, z), 3.0);
            let pixels = draw(&camera, 0.0, &[ball], &[line]);
            let [red, green, ..] = pixels[32 * 64 + 32];
            green > red / 2
        };
        assert!(green(2.0) && !green(-2.0));

        // One that starts behind the camera still shows the part in front of it, which is not at
        // the very top.
        let past = line(Vec3::new(0.0, -1.0, 30.0), Vec3::new(0.0, 1.0, -5.0), 3.0);
        let pixels = draw(&camera, 0.0, &[], &[past]);
        let count = pixels.iter().filter(|&&pixel| bright(pixel)).count();
        assert!((60..120).contains(&count), "{count} pixels");
    }
}
