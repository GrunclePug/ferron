//! Drawing events: small things that fly along recorded ways, sensors that light up when something
//! reaches them, and tracks that grow. The ways and what the sensors saw can stay on the graphics card.

use bytemuck::{Pod, Zeroable};
use ferron_core::glam::Mat4;
use ferron_gpu::GpuContext;
use wgpu::util::DeviceExt as _;

use crate::agx::AgxPresentPass;
use crate::camera::{Camera, Picture};
use crate::spectrum::{cie_1931_xyz, xyz_to_rec709_soft};

/// Light adds up here before it is turned into the colours of a screen.
pub const LIGHT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Wavelengths with a colour \[nm\]: the first, and the step to the next.
const WAVES: [f64; 2] = [250.0, 4.0];

/// `Track` in `flights.wgsl`: a straight line that something draws between two times.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Track {
    pub from: [f32; 3],
    /// In pixels.
    pub width: f32,
    pub to: [f32; 3],
    pub from_time: f32,
    /// Linear sRGB.
    pub from_colour: [f32; 3],
    pub to_time: f32,
    pub to_colour: [f32; 3],
    pub _pad: f32,
}

impl Track {
    /// A line that is always there.
    pub fn still(from: [f32; 3], to: [f32; 3], width: f32, colour: [f32; 3]) -> Self {
        Self {
            from,
            width,
            to,
            from_time: f32::MIN,
            from_colour: colour,
            to_time: f32::MIN,
            to_colour: colour,
            _pad: 0.0,
        }
    }
}

/// `Disc` in `flights.wgsl`: a round sensor.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Disc {
    pub place: [f32; 3],
    pub radius: f32,
    /// Where it looks, or zero to face the camera.
    pub normal: [f32; 3],
    /// Which one it is in [`Sensors::tallies`].
    pub number: u32,
}

/// `Flights` in `flights.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    view: [[f32; 4]; 4],
    projection: [[f32; 4]; 4],
    size: [f32; 2],
    time: f32,
    tail: f32,
    begin: f32,
    end: f32,
    most: f32,
    halo: f32,
    width: f32,
    bright: f32,
    room: u32,
    first: u32,
    mode: u32,
    dark: f32,
    first_wave: f32,
    wave_step: f32,
    grow: f32,
    _pad: [f32; 3],
}

const _: () = assert!(size_of::<Track>() == 64 && size_of::<Disc>() == 32);
const _: () = assert!(std::mem::offset_of!(Track, from_colour) == 32);
const _: () = assert!(size_of::<Uniform>() == 208);

/// Recorded ways, in rows of four `f32`. Each way has a head with the number of its corners, its
/// wavelength \[nm\] and two numbers for others, and then room for `corners` rows with a place and a
/// time.
#[derive(Clone, Copy)]
pub struct Ways<'a> {
    pub buffer: &'a wgpu::Buffer,
    pub count: u32,
    pub corners: u32,
}

/// Sensors and what they saw.
#[derive(Clone, Copy)]
pub struct Sensors<'a> {
    /// [`Disc`]s, `count` of them.
    pub discs: &'a wgpu::Buffer,
    pub count: u32,
    /// Two words for each sensor: how much it saw, and when the first came, as the bits of an `f32`.
    pub tallies: &'a wgpu::Buffer,
    /// How many words come before them.
    pub first: u32,
}

/// What the colours of sensors say.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SensorColours {
    /// When the first came.
    Time,
    /// How much they saw.
    Count,
    /// How much they saw as a share of the most, in a calm blue and without flashes: for many sensors that
    /// see something all the time.
    Share,
}

/// How a picture looks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlightStyle {
    /// The moment to show.
    pub time: f32,
    /// How long ago the other end of a flying thing is.
    pub tail: f32,
    /// How wide flying things are in pixels, and how bright.
    pub width: f32,
    pub bright: f32,
    pub colours: SensorColours,
    /// Times that have the first and the last colour.
    pub times: [f32; 2],
    /// What a sensor saw that shines the brightest.
    pub most: f32,
    /// How bright the light around a lit sensor is.
    pub halo: f32,
    /// How bright a sensor is that saw nothing.
    pub dark: f32,
    /// How much wider a sensor gets that saw the most.
    pub grow: f32,
}

/// A part of the picture with a camera of its own.
#[derive(Clone, Copy)]
pub struct Part<'a> {
    pub camera: &'a Camera,
    /// From the coordinates of the things to those of the camera.
    pub place: Mat4,
    /// Its left upper corner and its size, as shares of the whole picture.
    pub corner: [f32; 2],
    pub size: [f32; 2],
    pub tracks: &'a [Track],
    pub ways: Option<Ways<'a>>,
    pub sensors: Option<Sensors<'a>>,
    pub style: FlightStyle,
}

/// Draws events. All light adds up, so nothing hides anything.
pub struct FlightRenderer {
    tracks: wgpu::RenderPipeline,
    ways: wgpu::RenderPipeline,
    discs: wgpu::RenderPipeline,
    halos: wgpu::RenderPipeline,
    ground: wgpu::RenderPipeline,
    spectrum: wgpu::Buffer,
    present: AgxPresentPass,
    light: Option<wgpu::Texture>,
}

impl FlightRenderer {
    /// Prepare to draw to textures of `format`.
    pub fn new(gpu: &GpuContext, format: wgpu::TextureFormat) -> Self {
        let shader = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("flights.wgsl"),
                source: wgpu::ShaderSource::Wgsl(include_str!("shaders/flights.wgsl").into()),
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
        let pipeline = |vertex, fragment, blend| {
            gpu.device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(vertex),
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
                    depth_stencil: None,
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
        // Ultraviolet light has no colour, so it gets the one of the shortest waves that have one, a
        // little fainter. All waves are drawn about as bright as each other.
        let spectrum: Vec<[f32; 4]> = (0..128)
            .map(|i| {
                let nm = WAVES[0] + WAVES[1] * f64::from(i);
                let [r, g, b] = xyz_to_rec709_soft(cie_1931_xyz(nm.clamp(420.0, 670.0)));
                let most = r.max(g).max(b).max(1e-9);
                let faint = if nm < 420.0 { 0.8 } else { 1.0 };
                let [r, g, b] = [r, g, b].map(|v| (v.max(0.0) / most * faint) as f32);
                [r + 0.04, g + 0.04, b + 0.04, 1.0]
            })
            .collect();
        Self {
            tracks: pipeline("track_corner", "line", add),
            ways: pipeline("way_corner", "line", add),
            discs: pipeline("disc_corner", "disc", add),
            halos: pipeline("halo_corner", "halo", add),
            ground: pipeline("ground_corner", "ground", wgpu::BlendState::REPLACE),
            spectrum: gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("colours of light"),
                    contents: bytemuck::cast_slice(&spectrum),
                    usage: wgpu::BufferUsages::UNIFORM,
                }),
            present: AgxPresentPass::new(gpu, format),
            light: None,
        }
    }

    /// Record a picture. Parts that come later cover the ones before.
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target: Picture<'_>,
        exposure: f32,
        parts: &[Part<'_>],
    ) {
        let light = self.light(gpu, [target.width, target.height]);
        let nothing = wgpu::LoadOp::Clear(wgpu::Color::BLACK);
        self.add(gpu, encoder, (target, exposure), parts, &light, nothing);
    }

    /// Record a picture on top of the light that something else has drawn to
    /// [`light`](Self::light) since the last one. All of that has to be there.
    pub fn encode_over(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target: Picture<'_>,
        exposure: f32,
        parts: &[Part<'_>],
    ) {
        let light = self.light(gpu, [target.width, target.height]);
        self.add(
            gpu,
            encoder,
            (target, exposure),
            parts,
            &light,
            wgpu::LoadOp::Load,
        );
    }

    /// Where the light is before it becomes a picture, as [`LIGHT`].
    pub fn light(&mut self, gpu: &GpuContext, [width, height]: [u32; 2]) -> wgpu::TextureView {
        self.light
            .take_if(|light| (light.width(), light.height()) != (width, height));
        self.light
            .get_or_insert_with(|| {
                gpu.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("light of flights"),
                    size: wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: LIGHT,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                })
            })
            .create_view(&wgpu::TextureViewDescriptor::default())
    }

    fn add(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        (target, exposure): (Picture<'_>, f32),
        parts: &[Part<'_>],
        light: &wgpu::TextureView,
        load: wgpu::LoadOp<wgpu::Color>,
    ) {
        let Picture {
            view,
            width,
            height,
        } = target;
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("flights"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: light,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        for (i, part) in parts.iter().enumerate() {
            let whole = [width as f32, height as f32];
            let corner = [0, 1].map(|i| (part.corner[i] * whole[i]).clamp(0.0, whole[i] - 1.0));
            let size = [0, 1].map(|i| (part.size[i] * whole[i]).clamp(1.0, whole[i] - corner[i]));
            pass.set_viewport(corner[0], corner[1], size[0], size[1], 0.0, 1.0);
            if i > 0 {
                pass.set_pipeline(&self.ground);
                pass.draw(0..4, 0..1);
            }
            self.draw(gpu, &mut pass, part, size, whole[1]);
        }
        drop(pass);
        let light = self.present.create_bind_group(gpu, light);
        self.present
            .encode(gpu, encoder, &light, view, exposure, None);
    }

    fn draw(
        &self,
        gpu: &GpuContext,
        pass: &mut wgpu::RenderPass<'_>,
        part: &Part<'_>,
        size: [f32; 2],
        height: f32,
    ) {
        let style = &part.style;
        let made = |label, contents: &[u8], usage| {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents,
                    usage,
                })
        };
        let uniform = Uniform {
            view: (part.camera.view() * part.place).to_cols_array_2d(),
            projection: part.camera.projection(size[0] / size[1]).to_cols_array_2d(),
            size,
            time: style.time,
            tail: style.tail,
            begin: style.times[0],
            end: style.times[1],
            most: style.most.max(1.0),
            halo: style.halo,
            // Widths are for a picture 720 pixels high.
            width: style.width * (height / 720.0).max(1.0),
            bright: style.bright,
            room: part.ways.map_or(0, |ways| ways.corners),
            first: part.sensors.map_or(0, |sensors| sensors.first),
            mode: match style.colours {
                SensorColours::Time => 0,
                SensorColours::Count => 1,
                SensorColours::Share => 2,
            },
            dark: style.dark,
            first_wave: WAVES[0] as f32,
            wave_step: WAVES[1] as f32,
            grow: style.grow,
            _pad: [0.0; 3],
        };
        let uniform = made(
            "flights",
            bytemuck::bytes_of(&uniform),
            wgpu::BufferUsages::UNIFORM,
        );
        let mut run =
            |pipeline: &wgpu::RenderPipeline, buffers: &[(u32, &wgpu::Buffer)], count: u32| {
                let entries: Vec<wgpu::BindGroupEntry<'_>> = [(0, &uniform)]
                    .iter()
                    .chain(buffers)
                    .map(|(binding, buffer)| wgpu::BindGroupEntry {
                        binding: *binding,
                        resource: buffer.as_entire_binding(),
                    })
                    .collect();
                let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("flights"),
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &entries,
                });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.draw(0..4, 0..count);
            };
        if let Some(sensors) = part.sensors {
            let buffers = [(3, sensors.discs), (4, sensors.tallies)];
            run(&self.discs, &buffers, sensors.count);
            if style.halo > 0.0 {
                run(&self.halos, &buffers, sensors.count);
            }
        }
        if !part.tracks.is_empty() {
            let tracks = made(
                "tracks",
                bytemuck::cast_slice(part.tracks),
                wgpu::BufferUsages::STORAGE,
            );
            run(&self.tracks, &[(1, &tracks)], part.tracks.len() as u32);
        }
        if let Some(ways) = part.ways {
            run(
                &self.ways,
                &[(2, ways.buffer), (5, &self.spectrum)],
                ways.count,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use ferron_core::glam::{Vec2, Vec3};
    use ferron_gpu::read_rgba8_texture;

    use super::*;

    const SIZE: u32 = 64;

    /// 8 pixels for each unit.
    const FLAT: Camera = Camera::Flat {
        centre: Vec2::ZERO,
        height: 8.0,
    };

    fn style(time: f32) -> FlightStyle {
        FlightStyle {
            time,
            tail: 1.0,
            width: 2.0,
            bright: 3.0,
            colours: SensorColours::Time,
            times: [0.0, 10.0],
            most: 10.0,
            halo: 0.0,
            dark: 0.0,
            grow: 0.0,
        }
    }

    /// The whole picture, with nothing in it yet.
    fn empty<'a>(time: f32) -> Part<'a> {
        Part {
            camera: &FLAT,
            place: Mat4::IDENTITY,
            corner: [0.0; 2],
            size: [1.0; 2],
            tracks: &[],
            ways: None,
            sensors: None,
            style: style(time),
        }
    }

    /// Which pixels are bright.
    fn draw(gpu: &GpuContext, part: Part<'_>) -> Vec<bool> {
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
        FlightRenderer::new(gpu, target.format()).encode(
            gpu,
            &mut encoder,
            Picture {
                view: &target.create_view(&Default::default()),
                width: SIZE,
                height: SIZE,
            },
            1.0,
            &[part],
        );
        gpu.queue.submit(Some(encoder.finish()));
        read_rgba8_texture(gpu, &target, SIZE, SIZE)
            .expect("read the picture")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| pixel[..3].iter().any(|&part| part > 60))
            .collect()
    }

    /// The mean place of bright pixels, in units of the world.
    fn middle(bright: &[bool]) -> Option<Vec2> {
        let places: Vec<Vec2> = (0..SIZE * SIZE)
            .filter(|i| bright[*i as usize])
            .map(|i| Vec2::new((i % SIZE) as f32 - 31.5, 31.5 - (i / SIZE) as f32) / 8.0)
            .collect();
        (!places.is_empty()).then(|| places.iter().sum::<Vec2>() / places.len() as f32)
    }

    fn stored(gpu: &GpuContext, contents: &[u8]) -> wgpu::Buffer {
        gpu.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents,
                usage: wgpu::BufferUsages::STORAGE,
            })
    }

    #[test]
    fn photons_are_where_their_ways_say() {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        // A way that turns, and one with no corners.
        let rows: [[f32; 4]; 8] = [
            [3.0, 500.0, 0.0, 0.0],
            [-3.0, 0.0, 0.0, 10.0],
            [1.0, 0.0, 0.0, 14.0],
            [1.0, 3.0, 0.0, 17.0],
            [0.0; 4],
            [0.0; 4],
            [0.0; 4],
            [0.0; 4],
        ];
        let buffer = stored(&gpu, bytemuck::cast_slice(&rows));
        let at = |time: f32| {
            let mut part = empty(time);
            part.ways = Some(Ways {
                buffer: &buffer,
                count: 2,
                corners: 3,
            });
            part.style.tail = 0.1;
            middle(&draw(&gpu, part))
        };
        assert!(at(9.0).is_none() && at(18.0).is_none());
        for (time, place) in [(12.0, Vec2::new(-1.0, 0.0)), (16.0, Vec2::new(1.0, 2.0))] {
            let found = at(time).expect("it flies");
            assert!((found - place).length() < 0.2, "{found} instead of {place}");
        }
    }

    #[test]
    fn sensors_light_up_when_something_comes() {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let disc = |x: f32, number| Disc {
            place: [x, 0.0, 0.0],
            radius: 1.0,
            normal: [0.0, 0.0, 1.0],
            number,
        };
        let discs = stored(&gpu, bytemuck::cast_slice(&[disc(-2.0, 1), disc(2.0, 0)]));
        let tallies = stored(
            &gpu,
            bytemuck::cast_slice(&[7_u32, 0, f32::INFINITY.to_bits(), 5, 3.0_f32.to_bits()]),
        );
        let at = |time: f32| {
            let mut part = empty(time);
            part.sensors = Some(Sensors {
                discs: &discs,
                count: 2,
                tallies: &tallies,
                first: 1,
            });
            let bright = draw(&gpu, part);
            (middle(&bright), bright.iter().filter(|b| **b).count())
        };
        assert_eq!(at(2.0).1, 0);
        let (place, count) = at(4.0);
        let place = place.expect("one is lit");
        assert!((place - Vec2::new(-2.0, 0.0)).length() < 0.1);
        assert!((180..=230).contains(&count), "{count} pixels");
    }

    #[test]
    fn tracks_grow_with_time() {
        let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
        let track = Track {
            from_time: 1.0,
            to_time: 5.0,
            ..Track::still(
                Vec3::new(-2.0, 0.0, 0.0).to_array(),
                Vec3::new(2.0, 0.0, 0.0).to_array(),
                4.0,
                [2.0; 3],
            )
        };
        let count = |time: f32| {
            let tracks = [track];
            let mut part = empty(time);
            part.tracks = &tracks;
            draw(&gpu, part).iter().filter(|b| **b).count()
        };
        assert_eq!(count(0.5), 0);
        let (half, whole, later) = (count(3.0), count(5.0), count(50.0));
        assert!((130..=170).contains(&whole), "{whole} pixels");
        assert!((60..=90).contains(&half), "{half} pixels");
        assert_eq!(whole, later);
    }
}
