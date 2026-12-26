//! Drawing a complex field on a flat grid, such as light seen across its way: its brightness, and its
//! phase as a hue. All hues meet in the middle of a vortex.

use bytemuck::{Pod, Zeroable};
use ferron_gpu::GpuContext;

use crate::camera::{Camera, Picture};
use crate::fields::{bound, cover, covering, raw_ramp, written};
use crate::palette::from_oklch;
use crate::ramps::{RAMP, Ramp};

/// How a complex field looks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhaseStyle<'a> {
    /// A brightness (the square of the size of the field) that looks strong.
    pub strong: f32,
    /// Colours for the brightness, from 0 to [`PhaseStyle::strong`].
    pub ramp: &'a Ramp,
    /// How much of the phase shows, from 0 for none to 1 for hues instead of the ramp.
    pub hues: f32,
    /// How much the brightness looks like hills with light from one side. 0 for not at all.
    pub relief: f32,
    /// Linear sRGB colour around the grid.
    pub background: [f32; 3],
}

/// Where the numbers of a complex field are.
#[derive(Clone, Copy, Debug)]
pub struct PhaseBuffers<'a> {
    /// The real and the imaginary part of each cell, one `f32` each, with neighbours along x next to
    /// each other.
    pub values: &'a wgpu::Buffer,
    /// How many cells there are along each axis. The first one starts at 0.
    pub size: [u32; 2],
    /// How wide a cell is.
    pub spacing: f32,
}

/// `Phases` in `phases.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    centre: [f32; 2],
    half: [f32; 2],
    pixel: f32,
    spacing: f32,
    size: [u32; 2],
    strong: f32,
    hues: f32,
    relief: f32,
    _pad: f32,
    background: [f32; 4],
}

const _: () = assert!(size_of::<Uniform>() == 64);

/// From black over deep blue and cyan to white, for a fluid of light.
pub fn icy() -> Ramp {
    std::array::from_fn(|i| {
        let at = (i as f64 + 0.5) / RAMP as f64;
        let hue = 0.76 - 0.19 * at;
        let chroma = 0.004 + 0.15 * libm::pow(4.0 * at * (1.0 - at), 0.7);
        from_oklch(0.1 + 0.88 * libm::pow(at, 0.9), chroma, hue)
    })
}

/// Draws complex fields on a grid.
pub struct PhaseRenderer {
    pipeline: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    ramp: wgpu::Buffer,
}

impl PhaseRenderer {
    /// Prepare to draw to textures of `format`.
    pub fn new(gpu: &GpuContext, format: wgpu::TextureFormat) -> Self {
        let (uniform, storage) = (wgpu::BufferUsages::UNIFORM, wgpu::BufferUsages::STORAGE);
        Self {
            pipeline: covering(gpu, "phases", include_str!("shaders/phases.wgsl"), format),
            uniform: written(gpu, "phases", size_of::<Uniform>(), uniform),
            ramp: written(gpu, "ramp", RAMP * 16, storage),
        }
    }

    /// Record a picture of the field. The camera has to be a flat one.
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target: Picture<'_>,
        camera: &Camera,
        style: &PhaseStyle<'_>,
        field: PhaseBuffers<'_>,
    ) {
        let Camera::Flat { centre, height } = *camera else {
            return;
        };
        let pixel = height / target.height as f32;
        let [r, g, b] = style.background;
        let uniform = Uniform {
            centre: centre.to_array(),
            half: [0.5 * pixel * target.width as f32, 0.5 * height],
            pixel,
            spacing: field.spacing,
            size: field.size,
            strong: 1.0 / style.strong.max(f32::MIN_POSITIVE),
            hues: style.hues,
            relief: style.relief,
            _pad: 0.0,
            background: [r, g, b, 1.0],
        };
        gpu.record_write(encoder, &self.uniform, &[uniform]);
        gpu.record_write(encoder, &self.ramp, &raw_ramp(style.ramp));
        let buffers = [(0, &self.uniform), (1, field.values), (2, &self.ramp)];
        let layout = self.pipeline.get_bind_group_layout(0);
        let group = bound(gpu, "phases", &layout, &buffers);
        cover(encoder, "phases", target.view, &self.pipeline, &group);
    }
}

#[cfg(test)]
mod tests {
    use ferron_core::glam::Vec2;
    use ferron_gpu::read_rgba8_texture;
    use wgpu::util::DeviceExt as _;

    use super::*;

    /// A vortex in the middle of 32 x 32 cells, on as many pixels: dark in its middle, with a hue for
    /// each side, and no seam where its phase jumps.
    #[test]
    fn a_vortex_has_all_hues_around_the_dark() {
        const SIZE: u32 = 32;
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let values: Vec<[f32; 2]> = (0..SIZE * SIZE)
            .map(|i| {
                let at = |i: u32| i as f32 + 0.5 - 16.0;
                let away = Vec2::new(at(i % SIZE), at(i / SIZE));
                (away / (away.length() + 2.0)).to_array()
            })
            .collect();
        let buffer = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&values),
                usage: wgpu::BufferUsages::STORAGE,
            });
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
        let mut renderer = PhaseRenderer::new(&gpu, target.format());
        let ramp = icy();
        let mut draw = |hues: f32| {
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
                &PhaseStyle {
                    strong: 1.0,
                    ramp: &ramp,
                    hues,
                    relief: 0.0,
                    background: [0.0; 3],
                },
                PhaseBuffers {
                    values: &buffer,
                    size: [SIZE; 2],
                    spacing: 1.0,
                },
            );
            gpu.queue.submit(Some(encoder.finish()));
            let bytes = read_rgba8_texture(&gpu, &target, SIZE, SIZE).expect("read the picture");
            move |x: usize, y: usize| -> [i32; 3] {
                let first = 4 * (x + SIZE as usize * y);
                std::array::from_fn(|i| i32::from(bytes[first + i]))
            }
        };
        let sum = |colour: [i32; 3]| colour.iter().sum::<i32>();
        let apart = |a: [i32; 3], b: [i32; 3]| (0..3).map(|i| (a[i] - b[i]).abs()).sum::<i32>();
        let bright = draw(0.0);
        let sides = [(28, 16), (16, 28), (4, 16), (16, 4)];
        for (x, y) in sides {
            assert!(sum(bright(x, y)) > sum(bright(16, 16)) + 200);
            assert!(apart(bright(x, y), bright(28, 16)) < 20);
        }
        let hues = draw(1.0);
        for (i, a) in sides.iter().enumerate() {
            for b in &sides[..i] {
                assert!(apart(hues(a.0, a.1), hues(b.0, b.1)) > 60, "{a:?} {b:?}");
            }
        }
        // On the left the phase jumps from half a turn to minus half a turn.
        let seam = apart(hues(4, 15), hues(4, 16));
        assert!(seam < 40, "{seam}");
    }

    #[test]
    fn icy_gets_brighter_all_the_way() {
        let bright = icy().map(|[r, g, b]| 0.2126 * r + 0.7152 * g + 0.0722 * b);
        assert!(bright.windows(2).all(|pair| pair[1] > pair[0]));
        assert!(bright[0] < 0.01 && bright[RAMP - 1] > 0.7);
    }
}
