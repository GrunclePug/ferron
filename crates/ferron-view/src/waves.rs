//! Drawing amplitudes straight from their GPU buffer: how strong they are as brightness, and their
//! phase as a colour of the wheel. On a flat grid from above, and in space as a glowing cloud.

use bytemuck::{Pod, Zeroable};
use ferron_core::glam::Vec3;
use ferron_gpu::GpuContext;

use crate::camera::{Camera, Picture};
use crate::fields::{bound, cover, covering, written};
use crate::palette::{fits, from_oklch};

/// How many colours the wheel for phases has.
const WHEEL: usize = 256;

/// How amplitudes look.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaveStyle {
    /// How bright a cell with a chance of 1 is. From 1 on, light gets white.
    pub bright: f32,
    /// The power of the chance that brightness goes with: 1 for the chance itself, and less to see
    /// weak and strong places in the same picture.
    pub curve: f32,
    /// How much a bright cloud in space hides for each unit of length.
    pub density: f32,
    /// Added to all phases, in turns.
    pub turn: f32,
    /// A flat wave, in turns for each unit of length, whose phase is taken away. Only what differs from
    /// it then has other colours, which keeps short waves in space from looking grey.
    pub carrier: Vec3,
    /// A cloud in space ends at this z, so that one can look into it. Infinite for all of it.
    pub cut: f32,
    /// Thin skins in space where the chance is this, 8 times this and 64 times this, or 0 for none. They
    /// show the form of a cloud.
    pub skin: f32,
    /// Linear sRGB of full ground.
    pub ground: [f32; 3],
    /// How far apart lines of equal ground are, or 0 for none. Flat worlds only.
    pub lines: f32,
    /// Linear sRGB colour behind everything.
    pub background: [f32; 3],
}

/// Where the amplitudes are.
#[derive(Clone, Copy, Debug)]
pub struct WaveBuffers<'a> {
    /// Two `f32` for each cell, with neighbours along x next to each other and z slowest.
    pub values: &'a wgpu::Buffer,
    /// How many amplitudes there are for each cell: 1, or 2 that can't interfere with each other. The
    /// second ones come after all first ones.
    pub parts: u32,
    /// One `f32` for each cell, from 0 for nothing to 1 for something solid. Flat worlds only.
    pub ground: Option<&'a wgpu::Buffer>,
    /// How many cells there are along each axis.
    pub size: [u32; 3],
    /// How wide a cell is.
    pub spacing: f32,
    /// Where the corner of the first cell is.
    pub corner: Vec3,
}

/// A sheet across x in space, as large as the grid, such as a screen or a wall.
#[derive(Clone, Copy, Debug)]
pub struct Sheet<'a> {
    /// Where it is.
    pub x: f32,
    /// How many cells it has along y and z.
    pub size: [u32; 2],
    /// Linear sRGB of the light that comes from each cell, and how much the cell hides. y goes faster.
    pub cells: &'a [[f32; 4]],
}

/// `Waves` in `waves.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    back: [[f32; 4]; 4],
    eye: [f32; 3],
    spacing: f32,
    corner: [f32; 3],
    bright: f32,
    size: [u32; 3],
    parts: u32,
    picture: [f32; 2],
    pixel: f32,
    density: f32,
    background: [f32; 3],
    lines: f32,
    ground: [f32; 3],
    turn: f32,
    sheets: [f32; 2],
    curve: f32,
    skin: f32,
    sheet_cells: [u32; 4],
    carrier: [f32; 3],
    cut: f32,
}

const _: () = assert!(size_of::<Uniform>() == 208);
const _: () = assert!(std::mem::offset_of!(Uniform, sheets) == 160);

/// `Load` in `waves_load.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Load {
    size: [u32; 3],
    first: u32,
}

/// The colour of each phase in linear sRGB, all equally light and as strong as a screen can show. It
/// begins with red for a positive real number.
pub fn phases() -> [[f32; 3]; WHEEL] {
    std::array::from_fn(|i| {
        let hue = 0.07 + i as f64 / WHEEL as f64;
        let mut chroma = 0.17;
        while !fits(0.72, chroma, hue) {
            chroma -= 0.002;
        }
        from_oklch(0.72, chroma, hue)
    })
}

/// Draws amplitudes.
pub struct WaveRenderer {
    format: wgpu::TextureFormat,
    uniform: wgpu::Buffer,
    wheel: wgpu::Buffer,
    /// For a flat world without ground.
    nothing: Option<wgpu::Buffer>,
    flat: Option<wgpu::RenderPipeline>,
    deep: Option<Deep>,
}

/// What only space needs.
struct Deep {
    copy: wgpu::ComputePipeline,
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    load: [wgpu::Buffer; 2],
    sheets: wgpu::Buffer,
    /// Made again if the size changes.
    textures: Option<[wgpu::Texture; 2]>,
}

fn pipeline(
    gpu: &GpuContext,
    label: &'static str,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    // Each has its own entry point for the colours.
    let source = include_str!("shaders/waves.wgsl").replace(label, "fill");
    covering(gpu, label, &source, format)
}

impl WaveRenderer {
    /// Prepare to draw to textures of `format`.
    pub fn new(gpu: &GpuContext, format: wgpu::TextureFormat) -> Self {
        let uniforms = wgpu::BufferUsages::UNIFORM;
        let wheel = written(gpu, "phases", WHEEL * 16, wgpu::BufferUsages::STORAGE);
        let colours = phases().map(|[r, g, b]| [r, g, b, 1.0_f32]);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        gpu.record_write(&mut encoder, &wheel, &colours);
        gpu.queue.submit(Some(encoder.finish()));
        Self {
            format,
            uniform: written(gpu, "waves", size_of::<Uniform>(), uniforms),
            wheel,
            nothing: None,
            flat: None,
            deep: None,
        }
    }

    /// Record a picture. In space, there can be up to two sheets.
    #[expect(clippy::too_many_arguments, reason = "each says something else")]
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target: Picture<'_>,
        camera: &Camera,
        style: &WaveStyle,
        wave: WaveBuffers<'_>,
        sheets: &[Sheet<'_>],
    ) {
        let view = camera.view();
        let projection = camera.projection(target.width as f32 / target.height as f32);
        let sheet = |i: usize| sheets.get(i);
        let cells = |i: usize| sheet(i).map_or([0; 2], |sheet| sheet.size);
        let [[a, b], [c, d]] = [cells(0), cells(1)];
        let place = |i: usize| sheet(i).map_or(0.0, |sheet| sheet.x);
        let flat = match *camera {
            Camera::Flat { centre, height } => Some((centre, height / target.height as f32)),
            Camera::Orbit { .. } => None,
        };
        let uniform = Uniform {
            back: (projection * view).inverse().to_cols_array_2d(),
            eye: match flat {
                Some((centre, _)) => centre.extend(0.0).to_array(),
                None => view.inverse().transform_point3(Vec3::ZERO).to_array(),
            },
            spacing: wave.spacing,
            corner: wave.corner.to_array(),
            bright: style.bright,
            size: wave.size,
            parts: wave.parts,
            picture: [target.width as f32, target.height as f32],
            pixel: flat.map_or(0.0, |(_, pixel)| pixel),
            density: style.density,
            background: style.background,
            lines: style.lines,
            ground: style.ground,
            turn: style.turn,
            sheets: [place(0), place(1)],
            curve: style.curve,
            skin: style.skin,
            sheet_cells: [a, b, c, d],
            carrier: style.carrier.to_array(),
            cut: style.cut.clamp(-1e9, 1e9),
        };
        gpu.record_write(encoder, &self.uniform, &[uniform]);
        if flat.is_some() {
            self.flat(gpu, encoder, target, wave);
        } else {
            self.deep(gpu, encoder, target, wave, sheets);
        }
    }

    fn flat(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target: Picture<'_>,
        wave: WaveBuffers<'_>,
    ) {
        let flat = self
            .flat
            .get_or_insert_with(|| pipeline(gpu, "flat_fill", self.format));
        let ground = if let Some(ground) = wave.ground {
            ground
        } else {
            let len = u64::from(wave.size[0] * wave.size[1]) * 4;
            if self.nothing.as_ref().is_some_and(|old| old.size() != len) {
                self.nothing = None;
            }
            // New buffers are full of zeros.
            self.nothing.get_or_insert_with(|| {
                written(gpu, "no ground", len as usize, wgpu::BufferUsages::STORAGE)
            })
        };
        let layout = flat.get_bind_group_layout(0);
        let buffers = [
            (0, &self.uniform),
            (1, &self.wheel),
            (2, wave.values),
            (3, ground),
        ];
        let group = bound(gpu, "waves", &layout, &buffers);
        cover(encoder, "waves", target.view, flat, &group);
    }

    fn deep(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target: Picture<'_>,
        wave: WaveBuffers<'_>,
        sheets: &[Sheet<'_>],
    ) {
        let deep = self.deep.get_or_insert_with(|| Deep::new(gpu, self.format));
        let cells: Vec<[f32; 4]> = sheets
            .iter()
            .flat_map(|sheet| sheet.cells)
            .copied()
            .collect();
        let bytes = size_of_val(cells.as_slice()).max(16);
        if deep.sheets.size() < bytes as u64 {
            deep.sheets = written(gpu, "sheets", bytes, wgpu::BufferUsages::STORAGE);
        }
        gpu.record_write(encoder, &deep.sheets, &cells);
        let views = deep.copy(gpu, encoder, wave);
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("waves"),
            layout: &deep.pipeline.get_bind_group_layout(0),
            entries: &[
                entry(0, self.uniform.as_entire_binding()),
                entry(1, self.wheel.as_entire_binding()),
                entry(4, wgpu::BindingResource::TextureView(&views[0])),
                entry(5, wgpu::BindingResource::TextureView(&views[1])),
                entry(6, wgpu::BindingResource::Sampler(&deep.sampler)),
                entry(7, deep.sheets.as_entire_binding()),
            ],
        });
        cover(encoder, "waves", target.view, &deep.pipeline, &group);
    }
}

impl Deep {
    fn new(gpu: &GpuContext, format: wgpu::TextureFormat) -> Self {
        let [storage, uniform] = [wgpu::BufferUsages::STORAGE, wgpu::BufferUsages::UNIFORM];
        Self {
            copy: gpu.compute_pipeline(include_str!("shaders/waves_load.wgsl"), "copy"),
            pipeline: pipeline(gpu, "deep_fill", format),
            sampler: gpu.device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("waves"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            load: [0, 1].map(|_| written(gpu, "waves-load", size_of::<Load>(), uniform)),
            sheets: written(gpu, "sheets", 16, storage),
            textures: None,
        }
    }

    /// Copy the amplitudes to textures. Without second ones, the first are bound twice.
    fn copy(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        wave: WaveBuffers<'_>,
    ) -> [wgpu::TextureView; 2] {
        let extent = |[x, y, z]: [u32; 3]| wgpu::Extent3d {
            width: x,
            height: y,
            depth_or_array_layers: z,
        };
        let sizes = [wave.size, if wave.parts > 1 { wave.size } else { [1; 3] }].map(extent);
        if let Some(textures) = &self.textures
            && textures.each_ref().map(wgpu::Texture::size) != sizes
        {
            self.textures = None;
        }
        let textures = self.textures.get_or_insert_with(|| {
            sizes.map(|size| {
                gpu.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("waves"),
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D3,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
            })
        });
        let views = textures
            .each_ref()
            .map(|texture| texture.create_view(&wgpu::TextureViewDescriptor::default()));
        let all: u32 = wave.size.iter().product();
        for part in 0..wave.parts.min(2) as usize {
            let load = Load {
                size: wave.size,
                first: part as u32 * all,
            };
            gpu.record_write(encoder, &self.load[part], &[load]);
            let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
            let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("waves-load"),
                layout: &self.copy.get_bind_group_layout(0),
                entries: &[
                    entry(0, self.load[part].as_entire_binding()),
                    entry(1, wave.values.as_entire_binding()),
                    entry(2, wgpu::BindingResource::TextureView(&views[part])),
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("waves-load"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.copy);
            pass.set_bind_group(0, &group, &[]);
            let [x, y, z] = wave.size.map(|cells| cells.div_ceil(4));
            pass.dispatch_workgroups(x, y, z);
        }
        views
    }
}

#[cfg(test)]
mod tests {
    use ferron_core::glam::Vec2;
    use ferron_gpu::read_rgba8_texture;
    use wgpu::util::DeviceExt as _;

    use super::*;

    const SIZE: u32 = 64;
    const STYLE: WaveStyle = WaveStyle {
        bright: 1.0,
        curve: 1.0,
        density: 0.0,
        turn: 0.0,
        carrier: Vec3::ZERO,
        cut: f32::INFINITY,
        skin: 0.0,
        ground: [0.5; 3],
        lines: 0.0,
        background: [0.0; 3],
    };

    struct Case<'a> {
        size: [u32; 3],
        parts: Vec<[f32; 2]>,
        ground: Option<Vec<f32>>,
        camera: Camera,
        style: WaveStyle,
        sheets: &'a [Sheet<'a>],
    }

    /// A picture of cells that are half as wide as a unit.
    fn draw(case: &Case<'_>) -> Vec<[u8; 4]> {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let storage = |contents: &[u8]| {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents,
                    usage: wgpu::BufferUsages::STORAGE,
                })
        };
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
        let cells = case.size.iter().product::<u32>() as usize;
        let ground = case
            .ground
            .as_ref()
            .map(|ground| storage(bytemuck::cast_slice(ground)));
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        WaveRenderer::new(&gpu, target.format()).encode(
            &gpu,
            &mut encoder,
            Picture {
                view: &target.create_view(&Default::default()),
                width: SIZE,
                height: SIZE,
            },
            &case.camera,
            &case.style,
            WaveBuffers {
                values: &storage(bytemuck::cast_slice(&case.parts)),
                parts: (case.parts.len() / cells) as u32,
                ground: ground.as_ref(),
                size: case.size,
                spacing: 0.5,
                corner: Vec3::new(-4.0, -4.0, -4.0),
            },
            case.sheets,
        );
        gpu.queue.submit(Some(encoder.finish()));
        read_rgba8_texture(&gpu, &target, SIZE, SIZE)
            .expect("read the picture")
            .as_chunks()
            .0
            .to_vec()
    }

    fn close(got: [u8; 4], expected: [f32; 3]) -> bool {
        let expected = expected.map(|c| (c * 255.0).round() as u8);
        got.iter().zip(expected).all(|(a, b)| a.abs_diff(b) <= 3)
    }

    #[test]
    fn phases_are_colours_and_chances_are_light() {
        // One cell of background on each side, and an amplitude that turns once from left to right.
        let place = |i: usize| (i as f32 + 0.5) / 16.0;
        let wave = |size: f32| -> Vec<[f32; 2]> {
            (0..256)
                .map(|i| {
                    let (sin, cos) = libm::sincosf(place(i % 16) * std::f32::consts::TAU);
                    [size * cos, size * sin]
                })
                .collect()
        };
        let wheel = phases();
        let mut two = wave(0.5);
        two.extend(wave(0.3));
        for (parts, strong) in [(wave(0.5), vec![0.25]), (two, vec![0.25, 0.09])] {
            let pixels = draw(&Case {
                size: [16, 16, 1],
                parts,
                ground: None,
                camera: Camera::Flat {
                    centre: Vec2::ZERO,
                    height: 9.0,
                },
                style: STYLE,
                sheets: &[],
            });
            assert_eq!(pixels[0][..3], [0; 3]);
            for column in [14, 25, 33, 47] {
                let x = ((column as f32 + 0.5) / 64.0 * 9.0 - 0.5) / 8.0;
                let colour = wheel[(x * 256.0) as usize % 256];
                let much: f32 = strong.iter().map(|s| s / (1.0 + 0.4 * s)).sum();
                let got = pixels[30 * 64 + column];
                let expected = colour.map(|c| c * much);
                assert!(close(got, expected), "{got:?} instead of {expected:?}");
            }
        }
    }

    #[test]
    fn ground_shows_below_the_wave() {
        let ground = (0..256).map(|i| if i % 16 < 8 { 1.0 } else { 0.0 });
        let pixels = draw(&Case {
            size: [16, 16, 1],
            parts: vec![[0.0; 2]; 256],
            ground: Some(ground.collect()),
            camera: Camera::Flat {
                centre: Vec2::ZERO,
                height: 8.0,
            },
            style: STYLE,
            sheets: &[],
        });
        assert!(close(pixels[32 * 64 + 10], [0.5; 3]) && close(pixels[32 * 64 + 50], [0.0; 3]));
    }

    /// The outline of a skin is where the chance is as high as asked for.
    #[test]
    fn skins_are_where_the_chance_is() {
        let parts = (0..16 * 16 * 16).map(|i| {
            let at = [i % 16, i / 16 % 16, i / 256].map(|cell| (cell as f32 - 7.5) * 0.5);
            let square: f32 = at.iter().map(|x| x * x).sum();
            [libm::expf(-0.25 * square), 0.0]
        });
        let level = 0.12_f32;
        let pixels = draw(&Case {
            size: [16; 3],
            parts: parts.collect(),
            ground: None,
            camera: Camera::Orbit {
                target: Vec3::ZERO,
                distance: 200.0,
                azimuth: 0.0,
                elevation: 0.0,
                fov: 0.04,
            },
            style: WaveStyle {
                bright: 1e-6,
                skin: level,
                ..STYLE
            },
            sheets: &[],
        });
        let row: Vec<u8> = (0..64).map(|column| pixels[32 * 64 + column][0]).collect();
        let edge = row
            .iter()
            .position(|red| *red > 0)
            .expect("a skin is there");
        // How far a pixel sees at the middle, and where the chance has the level.
        let wide = 2.0 * 200.0 * libm::tanf(0.02) / 64.0;
        let found = (32.0 - edge as f32) * wide;
        let expected = libm::sqrtf(-2.0 * libm::logf(level));
        println!("skin at {found:.2}, chance at {expected:.2}");
        assert!((found - expected).abs() < 1.5 * wide);
        assert!(row[edge + 1] > row[32], "{row:?}");
    }

    #[test]
    fn a_cloud_glows_and_sheets_stand_in_it() {
        let camera = |azimuth| Camera::Orbit {
            target: Vec3::ZERO,
            distance: 60.0,
            azimuth,
            elevation: 0.0,
            fov: 0.15,
        };
        let parts: Vec<[f32; 2]> = (0..16 * 16 * 16)
            .map(|i| {
                let at = [i % 16, i / 16 % 16, i / 256].map(|cell| (cell as f32 - 7.5) * 0.5);
                let square: f32 = at.iter().map(|x| x * x).sum();
                [libm::expf(-0.5 * square), 0.0]
            })
            .collect();
        let style = WaveStyle {
            density: 0.3,
            ..STYLE
        };
        let case = |azimuth, sheets| Case {
            size: [16; 3],
            parts: parts.clone(),
            ground: None,
            camera: camera(azimuth),
            style,
            sheets,
        };
        let pixels = draw(&case(0.0, &[]));
        let red = |column: usize| pixels[32 * 64 + column][0];
        assert!(
            red(32) > 40 && red(20) < red(32) && red(2) < 4,
            "{}",
            red(32)
        );
        // The same from both sides.
        assert!(red(20).abs_diff(red(43)) < 6);
        // Looking along x, the wall in front hides everything except behind its window.
        let mut wall = vec![[0.0, 0.0, 0.25, 1.0]; 64];
        for cell in [27, 28, 35, 36] {
            wall[cell] = [0.0; 4];
        }
        let sheets = [Sheet {
            x: 3.0,
            size: [8, 8],
            cells: &wall,
        }];
        let front = draw(&case(std::f32::consts::FRAC_PI_2, &sheets));
        // Bright places are made a little darker, to keep their colour.
        assert!(close(
            front[10 * 64 + 10],
            [0.0, 0.0, 0.25 / (1.0 + 0.25 * 0.25)]
        ));
        assert!(front[32 * 64 + 32][0] > 40, "{:?}", front[32 * 64 + 32]);
        // From behind, the cloud is in front of the wall.
        let behind = draw(&case(-std::f32::consts::FRAC_PI_2, &sheets));
        assert!(behind[32 * 64 + 32][0] > 40 && behind[10 * 64 + 10][2] > 55);
    }
}
