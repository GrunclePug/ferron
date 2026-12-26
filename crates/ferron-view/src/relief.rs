//! Drawing numbers on a grid as hills and valleys, such as a surface that a fine needle felt or a
//! function that can be negative.

use bytemuck::{Pod, Zeroable};
use ferron_core::glam::Vec3;
use ferron_gpu::GpuContext;

use crate::camera::{Camera, DEPTH, Picture, SAMPLES, Samples};
use crate::fields::{bound, raw_ramp, written};
use crate::ramps::{RAMP, Ramp};
use crate::solids::LIGHT;

/// How a relief looks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReliefStyle<'a> {
    /// How high a value of 1 is.
    pub tall: f32,
    /// Colours from the lowest value to the highest.
    pub ramp: &'a Ramp,
    /// Those two values.
    pub range: [f32; 2],
    /// How much it shines like metal, from 0 to 1.
    pub gloss: f32,
    /// How far apart lines on it are, or 0 for none.
    pub lines: f32,
    /// How far from the middle it fades into the background.
    pub reach: f32,
    /// Linear sRGB colour behind it.
    pub background: [f32; 3],
}

/// The numbers of a relief.
#[derive(Clone, Copy, Debug)]
pub struct Heights<'a> {
    /// Row by row. From the front, x goes to the right, and later rows are further away.
    pub values: &'a [f32],
    /// How many there are in a row, and how many rows.
    pub size: [u32; 2],
    /// How far apart they are.
    pub spacing: f32,
    /// Where the place `size / 2` is, at a value of 0.
    pub centre: Vec3,
}

/// `Relief` in `relief.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    camera: [[f32; 4]; 4],
    eye: [f32; 3],
    tall: f32,
    towards_light: [f32; 3],
    spacing: f32,
    centre: [f32; 3],
    gloss: f32,
    background: [f32; 3],
    low: f32,
    size: [u32; 2],
    high: f32,
    lines: f32,
    reach: f32,
    _pad: [f32; 3],
}

const _: () = assert!(size_of::<Uniform>() == 160);
const _: () = assert!(std::mem::offset_of!(Uniform, reach) == 144);

/// Draws reliefs.
pub struct ReliefRenderer {
    pipeline: wgpu::RenderPipeline,
    format: wgpu::TextureFormat,
    uniform: wgpu::Buffer,
    ramp: wgpu::Buffer,
    heights: Option<wgpu::Buffer>,
    samples: Samples,
}

impl ReliefRenderer {
    /// Prepare to draw to textures of `format`.
    pub fn new(gpu: &GpuContext, format: wgpu::TextureFormat) -> Self {
        let shader = gpu
            .device
            .create_shader_module(wgpu::include_wgsl!("shaders/relief.wgsl"));
        let pipeline = gpu
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("relief"),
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
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: SAMPLES,
                    ..Default::default()
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fill"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(format.into())],
                }),
                multiview_mask: None,
                cache: None,
            });
        Self {
            pipeline,
            format,
            uniform: written(
                gpu,
                "relief",
                size_of::<Uniform>(),
                wgpu::BufferUsages::UNIFORM,
            ),
            ramp: written(gpu, "ramp", RAMP * 16, wgpu::BufferUsages::STORAGE),
            heights: None,
            samples: Samples::default(),
        }
    }

    /// Record a picture. The camera has to be one in space.
    ///
    /// # Panics
    ///
    /// If there isn't a value for each place.
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target: Picture<'_>,
        camera: &Camera,
        style: &ReliefStyle<'_>,
        heights: Heights<'_>,
    ) {
        let [wide, rows] = heights.size;
        assert_eq!(
            heights.values.len(),
            wide as usize * rows as usize,
            "one for each place"
        );
        let Picture {
            view,
            width,
            height,
        } = target;
        let seen = camera.view();
        let uniform = Uniform {
            camera: (camera.projection(width as f32 / height as f32) * seen).to_cols_array_2d(),
            eye: seen.inverse().transform_point3(Vec3::ZERO).to_array(),
            tall: style.tall,
            towards_light: LIGHT.normalize().to_array(),
            spacing: heights.spacing,
            centre: heights.centre.to_array(),
            gloss: style.gloss,
            background: style.background,
            low: style.range[0],
            size: heights.size,
            high: style.range[1],
            lines: style.lines,
            reach: style.reach,
            _pad: [0.0; 3],
        };
        gpu.record_write(encoder, &self.uniform, &[uniform]);
        gpu.record_write(encoder, &self.ramp, &raw_ramp(style.ramp));
        let bytes = size_of_val(heights.values);
        if self
            .heights
            .as_ref()
            .is_some_and(|old| old.size() != bytes as u64)
        {
            self.heights = None;
        }
        let values = self
            .heights
            .get_or_insert_with(|| written(gpu, "heights", bytes, wgpu::BufferUsages::STORAGE));
        gpu.record_write(encoder, values, heights.values);
        let group = bound(
            gpu,
            "relief",
            &self.pipeline.get_bind_group_layout(0),
            &[(0, &self.uniform), (1, values), (2, &self.ramp)],
        );
        let [colour, depth] = self.samples.views(gpu, self.format, width, height);
        let [r, g, b] = style.background.map(f64::from);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("relief"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &colour,
                depth_slice: None,
                resolve_target: Some(view),
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a: 1.0 }),
                    store: wgpu::StoreOp::Discard,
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
            ..wgpu::RenderPassDescriptor::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..2 * wide, 0..rows - 1);
    }
}

#[cfg(test)]
mod tests {
    use ferron_gpu::read_rgba8_texture;

    use super::*;

    const SIZE: u32 = 64;

    /// A square of 8 x 8 units from the front or from above.
    fn draw(elevation: f32, value: impl Fn(f32, f32) -> f32) -> Vec<[u8; 4]> {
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
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let ramp = std::array::from_fn(|i| {
            let part = (i as f32 + 0.5) / RAMP as f32;
            [part, 0.0, 1.0 - part]
        });
        let values: Vec<f32> = (0..64 * 64)
            .map(|i| {
                let [x, y] = [i % 64, i / 64].map(|cell| (cell as f32 - 32.0) / 8.0);
                value(x, y)
            })
            .collect();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        ReliefRenderer::new(&gpu, target.format()).encode(
            &gpu,
            &mut encoder,
            Picture {
                view: &target.create_view(&Default::default()),
                width: SIZE,
                height: SIZE,
            },
            &Camera::Orbit {
                target: Vec3::ZERO,
                distance: 60.0,
                azimuth: 0.0,
                elevation,
                fov: 0.15,
            },
            &ReliefStyle {
                tall: 2.0,
                ramp: &ramp,
                range: [-1.0, 1.0],
                gloss: 0.0,
                lines: 0.0,
                reach: 20.0,
                background: [0.0, 0.2, 0.0],
            },
            Heights {
                values: &values,
                size: [64; 2],
                spacing: 0.125,
                centre: Vec3::ZERO,
            },
        );
        gpu.queue.submit(Some(encoder.finish()));
        read_rgba8_texture(&gpu, &target, SIZE, SIZE)
            .expect("read the picture")
            .as_chunks()
            .0
            .to_vec()
    }

    /// 64 pixels show 9 units.
    fn pixel(pixels: &[[u8; 4]], x: f32, y: f32) -> [u8; 4] {
        let [column, row] = [x, -y].map(|at| ((at / 9.0 + 0.5) * 64.0) as usize);
        pixels[row * 64 + column]
    }

    #[test]
    fn hills_and_valleys_are_where_their_values_are() {
        let hill = |x: f32, y: f32| libm::expf(-((x - 2.0) * (x - 2.0) + (y - 1.5) * (y - 1.5)));
        let valley = |x: f32, y: f32| -libm::expf(-((x + 2.0) * (x + 2.0) + y * y));
        let above = draw(1.57, |x, y| hill(x, y) + valley(x, y));
        let [red, _, blue, _] = pixel(&above, 2.0, 1.5);
        assert!(red > 100 && blue < 20, "{red} {blue}");
        let [red, _, blue, _] = pixel(&above, -2.0, 0.0);
        assert!(blue > 60 && red < 20, "{red} {blue}");
        // From the front, the hill stands above the flat rest and is 2 high.
        let front = draw(0.0, hill);
        let sky = pixel(&front, -2.0, 1.0);
        assert_eq!(sky, pixel(&front, 2.0, 2.3));
        assert_ne!(sky, pixel(&front, 2.0, 1.8));
    }

    #[test]
    fn a_wall_takes_the_light_away() {
        // The light comes from the right and from the front.
        let flat = draw(1.57, |_, _| 0.0);
        let wall = draw(1.57, |x, _| if x > 1.0 && x < 2.0 { 1.0 } else { 0.0 });
        let sum = |pixels: &[[u8; 4]], x| {
            let [r, _, b, _] = pixel(pixels, x, 0.0);
            u32::from(r) + u32::from(b)
        };
        assert!(sum(&wall, 0.7) * 3 < sum(&flat, 0.7) * 2);
        assert!(sum(&wall, 3.0) * 10 > sum(&flat, 3.0) * 9);
    }
}
