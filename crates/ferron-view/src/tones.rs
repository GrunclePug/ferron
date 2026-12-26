//! Drawing light on a flat grid in its colours, when it is known how strong each of a few tones is in
//! every cell.

use std::f64::consts::TAU;

use bytemuck::{Pod, Zeroable};
use ferron_gpu::GpuContext;

use crate::camera::{Camera, Picture};
use crate::fields::{LOOKS, Look, bound, cover, covering, raw_looks, written};

/// Most tones in a picture.
pub const TONES: usize = 4;

/// One of the colours of light.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Tone {
    /// Linear sRGB.
    pub colour: [f32; 3],
    /// An amplitude that looks strong.
    pub strong: f32,
    /// How many turns it has made so far. Whole ones don't matter.
    pub turns: f64,
}

/// How light looks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ToneStyle<'a> {
    /// The tones, in the order in which they are in the buffer. The first [`TONES`] count.
    pub tones: &'a [Tone],
    /// How much the crests of the waves show, from 0 for none to 1.
    pub crests: f32,
    /// How the things in the cells look, by their numbers. Those that are missing don't show.
    pub looks: &'a [Look],
    /// Linear sRGB colour of the dark.
    pub background: [f32; 3],
}

/// Where the tones are.
#[derive(Clone, Copy, Debug)]
pub struct ToneBuffers<'a> {
    /// For each tone, for each part of its field: the real parts of all cells and then the imaginary
    /// ones, one `f32` each, with neighbours along x next to each other.
    pub values: &'a wgpu::Buffer,
    /// How many parts of a field there are.
    pub parts: u32,
    /// What is in each cell, as in [`FieldBuffers`](crate::fields::FieldBuffers).
    pub cells: &'a wgpu::Buffer,
    /// How many cells there are along each axis. The first one starts at 0.
    pub size: [u32; 2],
    /// How wide a cell is.
    pub spacing: f32,
}

/// `Tones` in `tones.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    centre: [f32; 2],
    half: [f32; 2],
    pixel: f32,
    spacing: f32,
    size: [u32; 2],
    many: u32,
    parts: u32,
    crests: f32,
    _pad: f32,
    background: [f32; 4],
    colours: [[f32; 4]; TONES],
    turns: [[f32; 4]; TONES],
}

const _: () = assert!(size_of::<Uniform>() == 192);

/// Draws light in its colours.
pub struct ToneRenderer {
    pipeline: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    looks: wgpu::Buffer,
}

impl ToneRenderer {
    /// Prepare to draw to textures of `format`.
    pub fn new(gpu: &GpuContext, format: wgpu::TextureFormat) -> Self {
        let (uniform, storage) = (wgpu::BufferUsages::UNIFORM, wgpu::BufferUsages::STORAGE);
        Self {
            pipeline: covering(gpu, "tones", include_str!("shaders/tones.wgsl"), format),
            uniform: written(gpu, "tones", size_of::<Uniform>(), uniform),
            looks: written(gpu, "looks", LOOKS * 16, storage),
        }
    }

    /// Record a picture of the light. The camera has to be a flat one.
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target: Picture<'_>,
        camera: &Camera,
        style: &ToneStyle<'_>,
        light: ToneBuffers<'_>,
    ) {
        let Camera::Flat { centre, height } = *camera else {
            return;
        };
        let pixel = height / target.height as f32;
        let [r, g, b] = style.background;
        let tone = |i: usize| style.tones.get(i).copied().unwrap_or_default();
        let uniform = Uniform {
            centre: centre.to_array(),
            half: [0.5 * pixel * target.width as f32, 0.5 * height],
            pixel,
            spacing: light.spacing,
            size: light.size,
            many: style.tones.len().min(TONES) as u32,
            parts: light.parts,
            crests: style.crests,
            _pad: 0.0,
            background: [r, g, b, 1.0],
            colours: std::array::from_fn(|i| {
                let Tone { colour, strong, .. } = tone(i);
                let [r, g, b] = colour;
                [r, g, b, 1.0 / strong.max(f32::MIN_POSITIVE)]
            }),
            turns: std::array::from_fn(|i| {
                let turns = tone(i).turns;
                let (sin, cos) = libm::sincos(TAU * (turns - turns.floor()));
                [cos as f32, sin as f32, 0.0, 0.0]
            }),
        };
        gpu.record_write(encoder, &self.uniform, &[uniform]);
        gpu.record_write(encoder, &self.looks, &raw_looks(style.looks));
        let buffers = [
            (0, &self.uniform),
            (1, light.values),
            (2, light.cells),
            (3, &self.looks),
        ];
        let layout = self.pipeline.get_bind_group_layout(0);
        let group = bound(gpu, "tones", &layout, &buffers);
        cover(encoder, "tones", target.view, &self.pipeline, &group);
    }
}

#[cfg(test)]
mod tests {
    use ferron_core::glam::Vec2;
    use ferron_gpu::read_rgba8_texture;
    use wgpu::util::DeviceExt as _;

    use super::*;

    /// A red wave on the left half and a blue one on the right half: 32 x 32 cells on as many pixels.
    #[test]
    fn tones_have_their_colours() {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        const SIZE: u32 = 32;
        let storage = |contents: &[u8]| {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents,
                    usage: wgpu::BufferUsages::STORAGE,
                })
        };
        let mut values = vec![];
        for tone in 0..2 {
            for part in 0..2 {
                values.extend((0..SIZE * SIZE).map(|i| {
                    let x = i % SIZE;
                    let there = u32::from(x >= SIZE / 2) == tone;
                    // A crest every 8 cells along y.
                    let angle = TAU * f64::from(i / SIZE) / 8.0;
                    let value = [libm::cos(angle), libm::sin(angle)][part];
                    if there { value as f32 } else { 0.0 }
                }));
            }
        }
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
        let tone = |colour| Tone {
            colour,
            strong: 1.0,
            turns: 0.0,
        };
        let mut renderer = ToneRenderer::new(&gpu, target.format());
        let mut draw = |crests: f32| {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            renderer.encode(
                &gpu,
                &mut encoder,
                Picture {
                    view: &target.create_view(&Default::default()),
                    width: SIZE,
                    height: SIZE,
                },
                &Camera::Flat {
                    centre: Vec2::splat(16.0),
                    height: 32.0,
                },
                &ToneStyle {
                    tones: &[tone([1.0, 0.0, 0.0]), tone([0.0, 0.0, 1.0])],
                    crests,
                    looks: &[],
                    background: [0.0; 3],
                },
                ToneBuffers {
                    values: &storage(bytemuck::cast_slice(&values)),
                    parts: 1,
                    cells: &storage(bytemuck::cast_slice(&vec![0_u32; 1024])),
                    size: [SIZE; 2],
                    spacing: 1.0,
                },
            );
            gpu.queue.submit(Some(encoder.finish()));
            let bytes = read_rgba8_texture(&gpu, &target, SIZE, SIZE).expect("read the picture");
            move |x: usize, y: usize| {
                let first = 4 * (x + SIZE as usize * y);
                [bytes[first], bytes[first + 1], bytes[first + 2]]
            }
        };
        let even = draw(0.0);
        for y in 4..28 {
            let [left, right] = [even(6, y), even(26, y)];
            assert!(left[0] > 150 && left[1] < 5 && left[2] < 5, "{left:?}");
            assert!(right[2] > 150 && right[0] < 5, "{right:?}");
        }
        // Row 15 from below is a crest at 16 cells, and 4 further on there is none.
        let waves = draw(1.0);
        let [crest, valley] = [waves(6, 15), waves(6, 11)];
        assert!(crest[0] > valley[0] + 60, "{crest:?} {valley:?}");
    }
}
