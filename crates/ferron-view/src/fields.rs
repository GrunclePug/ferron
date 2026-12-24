//! Drawing a field on a flat grid straight from its GPU buffer: waves, heat, and what stands in
//! their way.

use bytemuck::{Pod, Zeroable};
use ferron_gpu::GpuContext;

use crate::camera::{Camera, Picture};
use crate::ramps::{RAMP, Ramp};

/// Most looks that a [`FieldRenderer`] knows.
pub const LOOKS: usize = 256;

/// What the numbers of a field mean.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scale {
    /// They swing around 0. This much already looks strong, and more still looks stronger.
    Swing(f32),
    /// They go from the first to the second.
    Between(f32, f32),
    /// They go from 0 to this, as the square of something. What shows is the root, or weak places
    /// would all look the same.
    Power(f32),
}

impl Scale {
    /// `kind`, `low` and `high` in the shaders.
    pub(crate) fn raw(self) -> (u32, f32, f32) {
        match self {
            Self::Swing(high) => (0, -high, high),
            Self::Between(low, high) => (1, low, high),
            Self::Power(high) => (2, 0.0, high),
        }
    }
}

/// How something that fills cells looks.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Look {
    /// Linear sRGB.
    pub colour: [f32; 3],
    /// How much it covers, from 0 for air to 1.
    pub cover: f32,
}

/// How a field looks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FieldStyle<'a> {
    /// What the numbers mean.
    pub scale: Scale,
    /// Colours from the lowest to the highest.
    pub ramp: &'a Ramp,
    /// How much the field looks like hills with light from one side. 0 for not at all.
    pub relief: f32,
    /// How far apart lines of equal values are, or 0 for none.
    pub lines: f32,
    /// How the things in the cells look, by their numbers. Those that are missing don't show.
    pub looks: &'a [Look],
    /// Linear sRGB colour around the grid.
    pub background: [f32; 3],
}

/// Where the numbers of a field are.
#[derive(Clone, Copy, Debug)]
pub struct FieldBuffers<'a> {
    /// One `f32` for each cell, with neighbours along x next to each other.
    pub values: &'a wgpu::Buffer,
    /// How many `f32` come before them.
    pub first: u32,
    /// One `u32` for each cell: the number of a look in the lowest byte, that of a second one in
    /// the next, and how much of the cell has the second one in the third, up to 255.
    pub cells: &'a wgpu::Buffer,
    /// How many cells there are along each axis. The first one starts at 0.
    pub size: [u32; 2],
    /// How wide a cell is.
    pub spacing: f32,
}

/// `Fields` in `fields.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    centre: [f32; 2],
    half: [f32; 2],
    pixel: f32,
    spacing: f32,
    size: [u32; 2],
    first: u32,
    kind: u32,
    low: f32,
    high: f32,
    relief: f32,
    lines: f32,
    _pad: [f32; 2],
    background: [f32; 4],
}

const _: () = assert!(size_of::<Uniform>() == 80);

/// Looks as the shaders want them.
pub(crate) fn raw_looks(looks: &[Look]) -> Vec<[f32; 4]> {
    let look = |i: usize| looks.get(i).copied().unwrap_or_default();
    (0..LOOKS)
        .map(|i| {
            let Look {
                colour: [r, g, b],
                cover,
            } = look(i);
            [r, g, b, cover]
        })
        .collect()
}

/// A ramp as the shaders want it.
pub(crate) fn raw_ramp(ramp: &Ramp) -> Vec<[f32; 4]> {
    ramp.iter().map(|[r, g, b]| [*r, *g, *b, 1.0]).collect()
}

/// A pipeline that covers the picture, with entry points `corner` and `fill`.
pub(crate) fn covering(
    gpu: &GpuContext,
    label: &'static str,
    source: &str,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let shader = gpu
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
    gpu.device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("corner"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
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
        })
}

/// Draw the triangle of a [`covering`] pipeline.
pub(crate) fn cover(
    encoder: &mut wgpu::CommandEncoder,
    label: &'static str,
    view: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    group: &wgpu::BindGroup,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.draw(0..3, 0..1);
}

/// Bind whole buffers to the numbers next to them.
pub(crate) fn bound(
    gpu: &GpuContext,
    label: &'static str,
    layout: &wgpu::BindGroupLayout,
    buffers: &[(u32, &wgpu::Buffer)],
) -> wgpu::BindGroup {
    let entries: Vec<_> = buffers
        .iter()
        .map(|&(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
}

/// A buffer that [`GpuContext::record_write`] can fill.
pub(crate) fn written(
    gpu: &GpuContext,
    label: &'static str,
    size: usize,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size as u64,
        usage: usage | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Draws fields on flat grids.
pub struct FieldRenderer {
    pipeline: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    looks: wgpu::Buffer,
    ramp: wgpu::Buffer,
}

impl FieldRenderer {
    /// Prepare to draw to textures of `format`.
    pub fn new(gpu: &GpuContext, format: wgpu::TextureFormat) -> Self {
        let storage = wgpu::BufferUsages::STORAGE;
        Self {
            pipeline: covering(gpu, "fields", include_str!("shaders/fields.wgsl"), format),
            uniform: written(
                gpu,
                "fields",
                size_of::<Uniform>(),
                wgpu::BufferUsages::UNIFORM,
            ),
            looks: written(gpu, "looks", LOOKS * 16, storage),
            ramp: written(gpu, "ramp", RAMP * 16, storage),
        }
    }

    /// Record a picture of a field. The camera has to be a flat one.
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target: Picture<'_>,
        camera: &Camera,
        style: &FieldStyle<'_>,
        field: FieldBuffers<'_>,
    ) {
        let Camera::Flat { centre, height } = *camera else {
            return;
        };
        let pixel = height / target.height as f32;
        let (kind, low, high) = style.scale.raw();
        let [r, g, b] = style.background;
        let uniform = Uniform {
            centre: centre.to_array(),
            half: [0.5 * pixel * target.width as f32, 0.5 * height],
            pixel,
            spacing: field.spacing,
            size: field.size,
            first: field.first,
            kind,
            low,
            high,
            relief: style.relief,
            lines: style.lines,
            _pad: [0.0; 2],
            background: [r, g, b, 1.0],
        };
        gpu.record_write(encoder, &self.uniform, &[uniform]);
        gpu.record_write(encoder, &self.looks, &raw_looks(style.looks));
        gpu.record_write(encoder, &self.ramp, &raw_ramp(style.ramp));
        let buffers = [
            (0, &self.uniform),
            (1, field.values),
            (2, field.cells),
            (3, &self.looks),
            (4, &self.ramp),
        ];
        let layout = self.pipeline.get_bind_group_layout(0);
        let group = bound(gpu, "fields", &layout, &buffers);
        cover(encoder, "fields", target.view, &self.pipeline, &group);
    }
}

#[cfg(test)]
mod tests {
    use ferron_core::glam::Vec2;
    use ferron_gpu::read_rgba8_texture;
    use wgpu::util::DeviceExt as _;

    use super::*;
    use crate::ramps;

    const SIZE: u32 = 64;

    /// 16 x 16 cells of 0.5 each on 64 x 64 pixels.
    fn draw(
        style: &FieldStyle<'_>,
        value: impl Fn(Vec2) -> f32,
        cell: impl Fn(u32) -> u32,
    ) -> Vec<[u8; 4]> {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let storage = |contents: &[u8]| {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents,
                    usage: wgpu::BufferUsages::STORAGE,
                })
        };
        // Something else comes first.
        let mut values = vec![1e9_f32; 5];
        values.extend((0..256).map(|i| {
            let at = Vec2::new((i % 16) as f32, (i / 16) as f32) + 0.5;
            value(at * 0.5)
        }));
        let cells: Vec<u32> = (0..256).map(cell).collect();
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
        FieldRenderer::new(&gpu, target.format()).encode(
            &gpu,
            &mut encoder,
            Picture {
                view: &target.create_view(&Default::default()),
                width: SIZE,
                height: SIZE,
            },
            // One cell of background on each side.
            &Camera::Flat {
                centre: Vec2::splat(4.0),
                height: 9.0,
            },
            style,
            FieldBuffers {
                values: &storage(bytemuck::cast_slice(&values)),
                first: 5,
                cells: &storage(bytemuck::cast_slice(&cells)),
                size: [16; 2],
                spacing: 0.5,
            },
        );
        gpu.queue.submit(Some(encoder.finish()));
        read_rgba8_texture(&gpu, &target, SIZE, SIZE)
            .expect("read the picture")
            .as_chunks()
            .0
            .to_vec()
    }

    /// What an sRGB texture makes of a linear colour.
    fn stored(colour: [f32; 3]) -> [u8; 3] {
        colour.map(|c| {
            let c = if c <= 0.003_130_8 {
                12.92 * c
            } else {
                1.055 * libm::powf(c, 1.0 / 2.4) - 0.055
            };
            (c * 255.0).round() as u8
        })
    }

    fn close(got: [u8; 4], expected: [u8; 3]) -> bool {
        got.iter().zip(expected).all(|(a, b)| a.abs_diff(b) <= 2)
    }

    #[test]
    fn values_have_their_colours() {
        let ramp = ramps::heat();
        let style = FieldStyle {
            scale: Scale::Between(-8.0, 8.0),
            ramp: &ramp,
            relief: 0.0,
            lines: 0.0,
            looks: &[],
            background: [0.0, 0.0, 1.0],
        };
        // A plane is drawn exactly, wherever the pixels are.
        let pixels = draw(&style, |at| at.x - 2.0 * at.y, |_| 0);
        for (column, row) in [(20, 20), (32, 40), (45, 11), (50, 50)] {
            let x = (column as f32 + 0.5) * 9.0 / 64.0 - 0.5;
            let y = 8.5 - (row as f32 + 0.5) * 9.0 / 64.0;
            let part = (x - 2.0 * y + 8.0) / 16.0;
            let at = (part.clamp(0.0, 1.0) * 256.0 - 0.5).clamp(0.0, 255.0);
            let (low, part) = (at as usize, at.fract());
            let expected = std::array::from_fn(|c| {
                ramp[low][c] * (1.0 - part) + ramp[(low + 1).min(255)][c] * part
            });
            let got = pixels[row * 64 + column];
            assert!(
                close(got, stored(expected)),
                "{got:?}, not {:?}",
                stored(expected)
            );
        }
        assert_eq!(pixels[64 * 32], [0, 0, 255, 255]);
    }

    #[test]
    fn things_cover_the_field() {
        let ramp = ramps::sound();
        let looks = [
            Look::default(),
            Look {
                colour: [1.0, 0.0, 0.0],
                cover: 1.0,
            },
        ];
        let style = FieldStyle {
            scale: Scale::Swing(1.0),
            ramp: &ramp,
            relief: 1.0,
            lines: 0.0,
            looks: &looks,
            background: [0.0; 3],
        };
        // The lower half is full, and the row above it is so by half.
        let cell = |i: u32| match i / 16 {
            0..=6 => 1,
            7 => 1 << 8 | 128 << 16,
            _ => 0,
        };
        let pixels = draw(&style, |_| 0.0, cell);
        let red = |row: usize| pixels[row * 64 + 30][0];
        assert!((40..60).all(|row| red(row) == 255));
        // The edge is where that row is half full, 7.5 cells or 3.75 above the lower end.
        let edge = ((8.5 - 3.75) * 64.0 / 9.0) as usize;
        assert!(
            red(edge + 2) > 250 && red(edge - 3) < 60,
            "{} {}",
            red(edge + 2),
            red(edge - 3)
        );
        // Still places are dark.
        assert!(pixels[10 * 64 + 30].iter().take(3).all(|c| *c < 40));
    }
}
