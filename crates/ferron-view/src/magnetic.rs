//! Drawing magnetised gas straight from its GPU buffer: a number as a colour, and the lines of the
//! field as streaks on a flat picture or as threads in space. In a box, or in a ball around a black
//! hole. Light goes straight here, also next to the hole.

use bytemuck::{Pod, Zeroable};
use ferron_core::glam::{Mat4, Vec3};
use ferron_gpu::GpuContext;
use wgpu::util::DeviceExt as _;

use crate::agx::AgxPresentPass;
use crate::camera::{Camera, Picture};
use crate::flow::{LIGHT, draw_whole, fitting, four, group, pipeline};
use crate::maps::{MAP_LEN, Map, around_dark, around_light, embers, rising};

/// How many parts a thread has. As in `magnetic.wgsl`.
const PARTS: u32 = 256;

/// Where the cells are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MagneticGrid {
    /// Cells of the same size, the first of which begins at zero.
    Box {
        /// How many there are along x, y and z. One along z is a flat world.
        cells: [u32; 3],
        /// How wide a cell is.
        spacing: f32,
    },
    /// Cells in even steps of the logarithm of the radius, of an angle from the axis, and around
    /// it, as in the `CellGrid` of `ferron-blackhole`. The axis is y in the world.
    Ball {
        /// How many there are along the radius, away from the axis, and around. One around is a
        /// world that is the same on all sides.
        cells: [u32; 3],
        /// Where the first cell begins.
        inner: f32,
        /// Where the last cell ends.
        outer: f32,
        /// How much closer together cells are in the middle than at the axis.
        squeeze: f32,
        /// Radius of the horizon.
        hole: f32,
    },
}

/// What a flat picture of something with depth shows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cut {
    /// A layer of a box, from 0 at the first to 1 at the last along z.
    Layer(f32),
    /// The plane through the axis of a ball that is turned by this angle.
    Axis(f32),
    /// The plane across the axis, from above.
    Equator,
}

/// The colours for the numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Colours {
    /// From nearly black over blue and green to yellow, for amounts.
    Rising,
    /// From nearly black over red to yellow, for heat and mass.
    Embers,
    /// Blue below the middle and orange above, which is dark.
    AroundDark,
    /// The same with a light middle.
    AroundLight,
}

/// What a picture looks like.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MagneticStyle<'a> {
    /// For the numbers.
    pub colours: Colours,
    /// The numbers with the first and the last colour, or their logarithms to base 10.
    pub range: [f32; 2],
    /// Whether colours go with the logarithm.
    pub logarithms: bool,
    /// Arrows with this length are the strongest that can be told apart.
    pub strongest: f32,
    /// Linear sRGB colour around the grid.
    pub background: [f32; 3],
    /// What a flat picture shows.
    pub cut: Cut,
    /// How strong the streaks along the field are on a flat picture, from 0 to 1.
    pub streaks: f32,
    /// How far they have moved, in lengths of a streak.
    pub phase: f32,
    /// How much the strongest numbers cover in space: for each unit of length in a box, and for a
    /// third of the radius around a hole.
    pub fog: f32,
    /// Where threads along the field start in space.
    pub seeds: &'a [[f32; 3]],
    /// The length of one of the 256 parts of a thread, or this times the radius around a hole.
    pub part: f32,
    /// The width of threads in pixels.
    pub width: f32,
    /// Linear sRGB colours of them where the field is weak and where it is strong.
    pub threads: [[f32; 3]; 2],
}

/// `Magnetic` in `magnetic.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct Uniform {
    back: [[f32; 4]; 4],
    forth: [[f32; 4]; 4],
    eye: [f32; 3],
    fog: f32,
    middle: [f32; 2],
    half: [f32; 2],
    size: [f32; 3],
    kind: u32,
    cells: [u32; 3],
    cut: u32,
    inner: f32,
    outer: f32,
    squeeze: f32,
    hole: f32,
    range: [f32; 2],
    logarithms: u32,
    strongest: f32,
    background: [f32; 3],
    streaks: f32,
    phase: f32,
    pixel: f32,
    width: f32,
    _pad: f32,
    picture: [f32; 2],
    place: f32,
    part: f32,
    weak: [f32; 4],
    strong: [f32; 4],
}

const _: () = assert!(size_of::<Uniform>() == 304);
const _: () = assert!(std::mem::offset_of!(Uniform, size) == 160);
const _: () = assert!(std::mem::offset_of!(Uniform, range) == 208);
const _: () = assert!(std::mem::offset_of!(Uniform, picture) == 256);

/// The numbers and arrows as a texture.
struct Loaded {
    cells: [u32; 3],
    view: wgpu::TextureView,
}

/// Draws magnetised gas. It covers all of the picture.
pub struct MagneticRenderer {
    load: wgpu::ComputePipeline,
    trace: wgpu::ComputePipeline,
    flat: wgpu::RenderPipeline,
    deep: wgpu::RenderPipeline,
    thread: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    colours: wgpu::Buffer,
    /// Which of the maps is in there.
    holds: Option<Colours>,
    maps: [Map; 4],
    /// For a box, and for a ball, where the last cell around touches the first one.
    samplers: [wgpu::Sampler; 2],
    present: AgxPresentPass,
    loaded: Option<Loaded>,
    light: Option<wgpu::Texture>,
    /// Places on threads, and for how many threads there is room.
    traced: Option<(wgpu::Buffer, u32)>,
}

impl MagneticRenderer {
    /// Prepare to draw to textures of `format`.
    pub fn new(gpu: &GpuContext, format: wgpu::TextureFormat) -> Self {
        let source = include_str!("shaders/magnetic.wgsl");
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("magnetic.wgsl"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let buffer = |label, size: usize, usage| {
            gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let sampler = |around| {
            gpu.device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("magnetic"),
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                address_mode_w: around,
                ..Default::default()
            })
        };
        let one = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        };
        let add = wgpu::ColorTargetState {
            format: LIGHT,
            blend: Some(wgpu::BlendState {
                color: one,
                alpha: one,
            }),
            write_mask: wgpu::ColorWrites::ALL,
        };
        Self {
            load: gpu.compute_pipeline(source, "load"),
            trace: gpu.compute_pipeline(source, "trace"),
            flat: pipeline(gpu, &shader, "corner", "flat_picture", format.into()),
            deep: pipeline(gpu, &shader, "corner", "deep_picture", LIGHT.into()),
            thread: pipeline(gpu, &shader, "thread_corner", "thread", add),
            uniform: buffer(
                "magnetic-uniform",
                size_of::<Uniform>(),
                wgpu::BufferUsages::UNIFORM,
            ),
            colours: buffer(
                "magnetic-colours",
                MAP_LEN * 16,
                wgpu::BufferUsages::STORAGE,
            ),
            holds: None,
            maps: [rising(), embers(), around_dark(), around_light()],
            samplers: [
                sampler(wgpu::AddressMode::ClampToEdge),
                sampler(wgpu::AddressMode::Repeat),
            ],
            present: AgxPresentPass::new(gpu, format),
            loaded: None,
            light: None,
            traced: None,
        }
    }

    /// Record a picture from a buffer with four `f32` for each cell: a number, and the parts of an
    /// arrow along the three axes of the grid. A flat camera shows a cut, and one in space shows
    /// fog and threads. No axis can have more than 2048 cells.
    #[expect(clippy::too_many_arguments, reason = "each says something else")]
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target: Picture<'_>,
        camera: &Camera,
        grid: MagneticGrid,
        values: &wgpu::Buffer,
        style: &MagneticStyle<'_>,
    ) {
        let uniform = uniform_of(&target, camera, grid, style);
        gpu.record_write(encoder, &self.uniform, &[uniform]);
        if self.holds != Some(style.colours) {
            gpu.record_write(encoder, &self.colours, &self.maps[style.colours as usize]);
            self.holds = Some(style.colours);
        }
        let field = self.load(gpu, encoder, uniform.cells, values);
        let field = wgpu::BindingResource::TextureView(&field);
        let sampler = &self.samplers[uniform.kind as usize];
        let entries = [
            (0, self.uniform.as_entire_binding()),
            (3, field.clone()),
            (4, wgpu::BindingResource::Sampler(sampler)),
            (5, self.colours.as_entire_binding()),
        ];
        if matches!(camera, Camera::Flat { .. }) {
            let layout = self.flat.get_bind_group_layout(0);
            let bound = group(gpu, &layout, &entries);
            draw_whole(encoder, &self.flat, &bound, target.view, "magnetic");
            return;
        }
        let threads = style.seeds.len() as u32;
        if threads > 0 {
            let seeds: Vec<[f32; 4]> = style.seeds.iter().map(|at| four(*at)).collect();
            let seeds = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("magnetic-seeds"),
                    contents: bytemuck::cast_slice(&seeds),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            if self.traced.as_ref().is_none_or(|(_, room)| *room < threads) {
                let size = 4 * threads * (PARTS + 1);
                self.traced = Some((gpu.storage_buffer("magnetic-threads", size), threads));
            }
            let (traced, _) = self.traced.as_ref().expect("made above if it was missing");
            let [uniform, field, sampler, _] = &entries;
            let bound = group(
                gpu,
                &self.trace.get_bind_group_layout(0),
                &[
                    uniform.clone(),
                    field.clone(),
                    sampler.clone(),
                    (6, seeds.as_entire_binding()),
                    (7, traced.as_entire_binding()),
                ],
            );
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.trace);
            pass.set_bind_group(0, &bound, &[]);
            pass.dispatch_workgroups(threads.div_ceil(16), 1, 1);
        }
        let light = fitting(&mut self.light, gpu, target.width, target.height);
        let layout = self.deep.get_bind_group_layout(0);
        let bound = group(gpu, &layout, &entries);
        let mut pass = draw_whole(encoder, &self.deep, &bound, &light, "magnetic-fog");
        if let (Some((traced, _)), true) = (&self.traced, threads > 0) {
            let bound = group(
                gpu,
                &self.thread.get_bind_group_layout(0),
                &[entries[0].clone(), (8, traced.as_entire_binding())],
            );
            pass.set_pipeline(&self.thread);
            pass.set_bind_group(0, &bound, &[]);
            pass.draw(0..4, 0..threads * PARTS);
        }
        drop(pass);
        let light = self.present.create_bind_group(gpu, &light);
        self.present
            .encode(gpu, encoder, &light, target.view, 1.0, None);
    }

    /// Copy the numbers to a texture, which the card can sample quickly.
    fn load(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        cells: [u32; 3],
        values: &wgpu::Buffer,
    ) -> wgpu::TextureView {
        if self.loaded.as_ref().is_some_and(|old| old.cells != cells) {
            self.loaded = None;
        }
        let Loaded { view, .. } = self.loaded.get_or_insert_with(|| {
            let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("magnetic-field"),
                size: wgpu::Extent3d {
                    width: cells[0],
                    height: cells[1],
                    depth_or_array_layers: cells[2],
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: LIGHT,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&Default::default());
            Loaded { cells, view }
        });
        let view = view.clone();
        let bound = group(
            gpu,
            &self.load.get_bind_group_layout(0),
            &[
                (0, self.uniform.as_entire_binding()),
                (1, values.as_entire_binding()),
                (2, wgpu::BindingResource::TextureView(&view)),
            ],
        );
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.load);
        pass.set_bind_group(0, &bound, &[]);
        let [x, y, z] = cells.map(|count| count.div_ceil(4));
        pass.dispatch_workgroups(x, y, z);
        view
    }
}

fn uniform_of(
    target: &Picture<'_>,
    camera: &Camera,
    grid: MagneticGrid,
    style: &MagneticStyle<'_>,
) -> Uniform {
    let picture = [target.width as f32, target.height as f32];
    let mut uniform = Uniform {
        fog: style.fog,
        range: style.range,
        logarithms: u32::from(style.logarithms),
        strongest: style.strongest,
        background: style.background,
        streaks: style.streaks,
        phase: style.phase,
        width: style.width,
        picture,
        part: style.part,
        weak: four(style.threads[0]),
        strong: four(style.threads[1]),
        ..Zeroable::zeroed()
    };
    match grid {
        MagneticGrid::Box { cells, spacing } => {
            uniform.cells = cells;
            uniform.size = cells.map(|count| count as f32 * spacing);
        }
        MagneticGrid::Ball {
            cells,
            inner,
            outer,
            squeeze,
            hole,
        } => {
            uniform.kind = 1;
            uniform.cells = cells;
            uniform.size = [outer; 3];
            (uniform.inner, uniform.outer) = (inner, outer);
            (uniform.squeeze, uniform.hole) = (squeeze, hole);
        }
    }
    (uniform.cut, uniform.place) = match style.cut {
        Cut::Layer(at) => (0, at),
        Cut::Axis(turn) => (1, turn),
        Cut::Equator => (2, 0.0),
    };
    if let Camera::Flat { centre, height } = *camera {
        uniform.middle = centre.to_array();
        uniform.half = [height * picture[0] / picture[1] / 2.0, height / 2.0];
        uniform.pixel = height / picture[1];
    }
    let view = camera.view();
    let forth: Mat4 = camera.projection(picture[0] / picture[1]) * view;
    uniform.forth = forth.to_cols_array_2d();
    uniform.back = forth.inverse().to_cols_array_2d();
    uniform.eye = view.inverse().transform_point3(Vec3::ZERO).to_array();
    uniform
}

#[cfg(test)]
mod tests {
    use ferron_core::glam::Vec2;

    use super::*;
    use crate::flow::tests::{SIZE, picture, storage};

    fn style(range: [f32; 2]) -> MagneticStyle<'static> {
        MagneticStyle {
            colours: Colours::Rising,
            range,
            logarithms: false,
            strongest: 1.0,
            background: [0.0, 0.0, 1.0],
            cut: Cut::Layer(0.5),
            streaks: 0.0,
            phase: 0.0,
            fog: 0.0,
            seeds: &[],
            part: 0.05,
            width: 1.5,
            threads: [[0.2, 0.4, 1.0], [1.0; 3]],
        }
    }

    fn draw(
        gpu: &GpuContext,
        camera: &Camera,
        grid: MagneticGrid,
        values: &[f32],
        style: &MagneticStyle<'_>,
    ) -> Vec<[u8; 4]> {
        let values = storage(gpu, values);
        picture(gpu, |encoder, to, format| {
            let mut renderer = MagneticRenderer::new(gpu, format);
            renderer.encode(gpu, encoder, to, camera, grid, &values, style);
        })
    }

    /// The pixel over a place in a flat world that is `height` tall around zero.
    fn at(pixels: &[[u8; 4]], height: f32, x: f32, y: f32) -> [u8; 4] {
        let scale = SIZE as f32 / height;
        let (column, row) = (32.0 + x * scale, 32.0 - y * scale);
        pixels[row as usize * SIZE as usize + column as usize]
    }

    /// Four numbers for each cell of a ball, from its radius, θ and φ.
    fn ball(
        cells: [u32; 3],
        ends: [f32; 2],
        squeeze: f32,
        of: impl Fn(f32, f32, f32) -> [f32; 4],
    ) -> Vec<f32> {
        let pi = std::f32::consts::PI;
        let mut all = vec![];
        for k in 0..cells[2] {
            for j in 0..cells[1] {
                for i in 0..cells[0] {
                    let part = |n: u32, axis: usize| (n as f32 + 0.5) / cells[axis] as f32;
                    let r = ends[0] * libm::powf(ends[1] / ends[0], part(i, 0));
                    let y = part(j, 1);
                    let theta = pi * y + 0.5 * squeeze * libm::sinf(2.0 * pi * y);
                    all.extend(of(r, theta, 2.0 * pi * part(k, 2)));
                }
            }
        }
        all
    }

    /// Gas on one side of the axis, above the middle, has to be there in all cuts.
    #[test]
    fn a_ball_is_the_right_way_around() {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let cells = [16, 24, 32];
        let grid = MagneticGrid::Ball {
            cells,
            inner: 1.0,
            outer: 8.0,
            squeeze: 0.5,
            hole: 1.2,
        };
        let camera = Camera::Flat {
            centre: Vec2::ZERO,
            height: 18.0,
        };
        // Around (x, y, z) = (3, 3, -3): φ goes from x towards -z.
        let values = ball(cells, [1.0, 8.0], 0.5, |r, theta, phi| {
            let out = r * libm::sinf(theta);
            let place = Vec3::new(
                out * libm::cosf(phi),
                r * libm::cosf(theta),
                -out * libm::sinf(phi),
            );
            let far = (place - Vec3::new(3.0, 3.0, -3.0)).length();
            [f32::from(u8::from(far < 2.5)), 0.0, 0.0, 0.0]
        });
        let quarter = std::f32::consts::FRAC_PI_4;
        let bright = |pixel: [u8; 4]| pixel[0] > 150 && pixel[1] > 150;
        for (cut, spot, others) in [
            (Cut::Axis(quarter), [4.2, 3.0], [-4.2, 3.0]),
            (Cut::Axis(quarter), [4.2, 3.0], [4.2, -3.0]),
            (Cut::Axis(5.0 * quarter), [-4.2, 3.0], [4.2, 3.0]),
        ] {
            let look = MagneticStyle {
                cut,
                ..style([0.0, 1.0])
            };
            let pixels = draw(&gpu, &camera, grid, &values, &look);
            let [spot, other] = [spot, others].map(|[x, y]| at(&pixels, 18.0, x, y));
            println!("{cut:?}: {spot:?} {other:?}");
            assert!(bright(spot) && !bright(other));
            // The hole, and what is around the ball.
            assert_eq!(at(&pixels, 18.0, 0.1, 0.1), [0, 0, 0, 255]);
            assert_eq!(at(&pixels, 18.0, 8.6, 0.0), [0, 0, 255, 255]);
        }
        // In space, from the side of the gas and from the other side of the hole.
        for azimuth in [3.0 * quarter, 7.0 * quarter] {
            let camera = Camera::Orbit {
                target: Vec3::ZERO,
                distance: 25.0,
                azimuth,
                elevation: 0.0,
                fov: 0.8,
            };
            let look = MagneticStyle {
                fog: 40.0,
                background: [0.0; 3],
                ..style([0.0, 1.0])
            };
            let pixels = draw(&gpu, &camera, grid, &values, &look);
            let lit = |above: bool| {
                let rows = if above { 0..SIZE / 2 } else { SIZE / 2..SIZE };
                rows.flat_map(|row| (0..SIZE).map(move |column| row * SIZE + column))
                    .filter(|i| pixels[*i as usize][1] > 90)
                    .count()
            };
            println!("from {azimuth}: {} above, {} below", lit(true), lit(false));
            assert!(lit(true) > 40 && lit(false) == 0);
        }
    }

    /// A field straight up is made of parts along the radius and along θ.
    #[test]
    fn threads_and_streaks_go_along_the_field() {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        for cells in [[24, 24, 1], [24, 24, 16]] {
            let grid = MagneticGrid::Ball {
                cells,
                inner: 1.0,
                outer: 8.0,
                squeeze: 0.3,
                hole: 1.2,
            };
            let values = ball(cells, [1.0, 8.0], 0.3, |_, theta, _| {
                [0.0, libm::cosf(theta), -libm::sinf(theta), 0.0]
            });
            let look = MagneticStyle {
                streaks: 1.0,
                cut: Cut::Axis(0.3),
                seeds: &[[3.0, 0.0, 0.0], [0.0, 0.0, 3.0]],
                background: [0.0; 3],
                width: 2.0,
                ..style([-1.0, 1.0])
            };
            let flat = Camera::Flat {
                centre: Vec2::ZERO,
                height: 12.0,
            };
            let pixels = draw(&gpu, &flat, grid, &values, &look);
            let (mut along, mut across) = (0, 0);
            for y in 12..52 {
                for x in 42..56 {
                    let grey = |x: usize, y: usize| i32::from(pixels[y * SIZE as usize + x][1]);
                    along += (grey(x, y + 1) - grey(x, y - 1)).abs();
                    across += (grey(x + 1, y) - grey(x - 1, y)).abs();
                }
            }
            println!("{cells:?}: {along} along, {across} across");
            assert!(2 * along < across);

            // Both threads are upright lines, one in front of the hole and one at its side.
            let camera = Camera::Orbit {
                target: Vec3::ZERO,
                distance: 60.0,
                azimuth: 0.0,
                elevation: 0.0,
                fov: 0.2,
            };
            let pixels = draw(&gpu, &camera, grid, &values, &look);
            for row in [14, 24, 40, 50] {
                let lit: Vec<usize> = (0..SIZE as usize)
                    .filter(|x| pixels[row * SIZE as usize + x][1] > 60)
                    .collect();
                let scale = SIZE as f32 / (2.0 * 60.0 * libm::tanf(0.1));
                let place = |x: f32| 32.0 + x * scale;
                println!(
                    "row {row}: {lit:?}, expected near {} and {}",
                    place(0.0),
                    place(3.0)
                );
                assert!(!lit.is_empty() && lit.len() <= 8);
                for x in lit {
                    let near = [0.0, 3.0].map(|at| (x as f32 + 0.5 - place(at)).abs());
                    assert!(near[0] < 2.0 || near[1] < 2.0);
                }
            }
        }
    }

    #[test]
    fn a_box_shows_the_layer_that_was_asked_for() {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let cells = [8, 8, 4];
        let grid = MagneticGrid::Box {
            cells,
            spacing: 0.25,
        };
        let mut values = vec![];
        for i in 0..8 * 8 * 4 {
            // 1, 10, 100 and 1000 from the first to the last layer, but only at the left.
            let layer = i / 64;
            let left = i % 8 < 4;
            values.extend([libm::powf(10.0, layer as f32) * f32::from(u8::from(left))]);
            values.extend([0.0; 3]);
        }
        let camera = Camera::Flat {
            centre: Vec2::ONE,
            height: 4.0,
        };
        let map = rising();
        for layer in 0..4 {
            let look = MagneticStyle {
                logarithms: true,
                cut: Cut::Layer((layer as f32 + 0.5) / 4.0),
                ..style([0.0, 3.0])
            };
            let pixels = draw(&gpu, &camera, grid, &values, &look);
            let [left, right] = [-0.5, 0.5].map(|x| at(&pixels, 4.0, x, 0.0));
            let wanted = map[layer * 85];
            let screen = |linear: f32| {
                let part = if linear <= 0.003_130_8 {
                    12.92 * linear
                } else {
                    1.055 * libm::powf(linear, 1.0 / 2.4) - 0.055
                };
                255.0 * part
            };
            println!("{layer}: {left:?} {right:?}");
            for k in 0..3 {
                assert!((f32::from(left[k]) - screen(wanted[k])).abs() < 3.0);
                assert!((f32::from(right[k]) - screen(map[0][k])).abs() < 3.0);
            }
        }
    }
}
