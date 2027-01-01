//! From a noisy picture and what is known about it to a clear one.

use std::mem::swap;

use bytemuck::{Pod, Zeroable};
use ferron_gpu::{GpuContext, GpuError};

use crate::network::{Network, Shader, Tensors};
use crate::unroll::unroll;

const SETTINGS: &str = include_str!("shaders/settings.wgsl");
const LIGHT: &str = include_str!("shaders/light.wgsl");

/// Pixels on each side of a group in the shaders around the network.
const SIDE: u32 = 16;

/// The network sees multiples of this many pixels.
const BLOCK: u32 = 32;

/// `Settings` in `settings.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Settings {
    input: [u32; 2],
    output: [u32; 2],
    padded: [u32; 2],
    shift: [f32; 2],
    shift_before: [f32; 2],
    step: [f32; 2],
    exposure: f32,
    before: f32,
    keep: f32,
    same_depth: f32,
    input_before: [u32; 2],
    pad: [u32; 2],
}

const _: () = {
    assert!(size_of::<Settings>() == 80);
    assert!(std::mem::offset_of!(Settings, input_before) == 64);
};

/// What comes in for one picture. All textures have the size of the input, and
/// `ferron_photons::volume::Guides` draws all but the first.
#[derive(Clone, Copy)]
pub struct Frame<'a> {
    /// The noisy light, linear.
    pub light: &'a wgpu::TextureView,
    /// Whether the alpha of `light` is the part of it that may be noise, from 0 to 1. A lamp that one sees, or its
    /// image in a mirror, is there in every picture. DLSS mustn't take that for a ray that found something
    /// very bright by chance.
    pub knows_noise: bool,
    /// Part of the light that a matte surface reflects.
    pub diffuse: &'a wgpu::TextureView,
    /// The same for metals, mirrors and glossy coats, at the angle at which one looks and averaged
    /// over all directions that the light may come from.
    pub specular: &'a wgpu::TextureView,
    /// Normal in the world or as the camera sees it, and in `w` the roughness from 0 to 1.
    pub normal: &'a wgpu::TextureView,
    /// In `x` and `y` where the same place was in the picture before, minus where it is now, in
    /// pixels to the right and down, without the jitter. In `z` the depth along the direction of
    /// the camera, and in `w` how much deeper the place was before. Needs 32 bits for each.
    pub motion: &'a wgpu::TextureView,
    /// The first two of these for what a pane of glass mirrors, if that is known. It moves
    /// another way than what is behind the glass. Only DLSS uses it.
    pub mirrored_motion: Option<&'a wgpu::TextureView>,
    /// Where in its pixel the light was gathered, from `[0, 0]` at the upper left to `[1, 1]`. It
    /// should be somewhere else in each picture: see [`halton`].
    pub jitter: [f32; 2],
    /// The light times this is about 1 where it is as bright as a white page. It helps the network
    /// to tell dark from bright, and doesn't change how bright the picture gets.
    pub exposure: f32,
}

/// Places in a pixel that fill it evenly, one for each number of a picture.
pub fn halton(number: u32) -> [f32; 2] {
    [2, 3].map(|base| {
        // The digits of the number, mirrored at the point.
        let (mut rest, mut part, mut sum) = (number % 4096 + 1, 1.0, 0.0);
        while rest > 0 {
            part /= base as f32;
            sum += part * (rest % base) as f32;
            rest /= base;
        }
        sum
    })
}

/// The limits that a device needs for pictures of `output` pixels.
pub fn required_limits(output: [u32; 2]) -> wgpu::Limits {
    let defaults = wgpu::Limits::default();
    let padded = padded(output);
    // The coarsest that the light can be stored, and the finest that features are.
    let largest = Network::largest(padded).max(u64::from(padded[0]) * u64::from(padded[1]) * 16);
    wgpu::Limits {
        max_buffer_size: defaults.max_buffer_size.max(largest),
        max_storage_buffer_binding_size: defaults.max_storage_buffer_binding_size.max(largest),
        max_texture_dimension_2d: defaults
            .max_texture_dimension_2d
            .max(output[0])
            .max(output[1]),
        ..defaults
    }
}

fn padded(output: [u32; 2]) -> [u32; 2] {
    let [wide, high] = output.map(|size| size.max(1).next_multiple_of(BLOCK));
    // The coarsest level has to be two pixels wide.
    [wide.max(2 * BLOCK), high]
}

/// The shaders before and after the network.
struct Pipelines {
    surfaces: wgpu::ComputePipeline,
    embed: wgpu::ComputePipeline,
    gather_light: wgpu::ComputePipeline,
    /// To half the size, a quarter and so on.
    average: [wgpu::ComputePipeline; 4],
    /// From the coarsest to the last but one.
    filter: [wgpu::ComputePipeline; 4],
    finish: wgpu::ComputePipeline,
}

impl Pipelines {
    /// The shaders for these, in the order in which [`Pipelines::from_made`] takes them.
    fn shaders() -> Vec<Shader> {
        let level = |level: usize, entry: &'static str| {
            let source = format!(
                "const LEVEL: u32 = {level};\n{SETTINGS}{LIGHT}{}",
                include_str!("shaders/filter.wgsl"),
            );
            (unroll(&source), entry)
        };
        let surfaces = [SETTINGS, include_str!("shaders/surfaces.wgsl")].concat();
        let embed = [SETTINGS, LIGHT, include_str!("shaders/embed.wgsl")].concat();
        vec![
            (unroll(&surfaces), "surfaces_of"),
            (unroll(&embed), "embed"),
            level(0, "gather_light"),
            level(1, "average"),
            level(2, "average"),
            level(3, "average"),
            level(4, "average"),
            level(4, "filter_coarsest"),
            level(3, "filter_middle"),
            level(2, "filter_middle"),
            level(1, "filter_middle"),
            level(0, "finish"),
        ]
    }

    fn from_made(made: Vec<wgpu::ComputePipeline>) -> Self {
        let mut made = made.into_iter();
        let mut next = || made.next().expect("there is one for each shader");
        Self {
            surfaces: next(),
            embed: next(),
            gather_light: next(),
            average: std::array::from_fn(|_| next()),
            filter: std::array::from_fn(|_| next()),
            finish: next(),
        }
    }
}

/// Everything that depends on the size of the output.
struct Room {
    input: [u32; 2],
    output: [u32; 2],
    padded: [u32; 2],
    tensors: Tensors,
    /// The smallest depth around each pixel, now and before.
    nearest: [wgpu::Buffer; 2],
    surfaces: wgpu::Buffer,
    /// The last picture and what the network remembers, and the same moved to where it is now.
    history: wgpu::Buffer,
    moved_history: wgpu::Buffer,
    /// The light on each level, before and after its filter.
    light: Vec<wgpu::Buffer>,
    filtered: Vec<wgpu::Buffer>,
    picture: wgpu::Texture,
}

/// Turns noisy pictures into clear ones. See the [crate].
pub struct Denoiser {
    network: Network,
    pipelines: Pipelines,
    settings: wgpu::Buffer,
    room: Room,
    /// How far the last picture was shifted, and its size, if there is one.
    before: Option<([f32; 2], [u32; 2])>,
}

impl Denoiser {
    /// Prepare for pictures of `input` pixels that become `output` pixels large, which must be one
    /// to three times as many on each side.
    ///
    /// # Errors
    ///
    /// If the sizes don't fit, or the device has lower limits than [`required_limits`].
    pub fn new(gpu: &GpuContext, input: [u32; 2], output: [u32; 2]) -> Result<Self, GpuError> {
        check(gpu, input, output)?;
        let settings = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("denoise-settings"),
            size: size_of::<Settings>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // All together, because this takes the driver a while.
        let (mut network, mut shaders) = Network::read(gpu);
        let own = shaders.len();
        shaders.extend(Pipelines::shaders());
        let mut made = gpu.compute_pipelines(&shaders);
        let around = made.split_off(own);
        network.pipelines = made;
        Ok(Self {
            pipelines: Pipelines::from_made(around),
            room: Room::new(gpu, &network, &settings, input, output),
            network,
            settings,
            before: None,
        })
    }

    /// Change the sizes. Another size of the output forgets the pictures so far. The size of the
    /// input may change from one picture to the next, to follow what there is time for.
    ///
    /// # Errors
    ///
    /// The same as for [`Denoiser::new`]. Nothing changes then.
    pub fn resize(
        &mut self,
        gpu: &GpuContext,
        input: [u32; 2],
        output: [u32; 2],
    ) -> Result<(), GpuError> {
        check(gpu, input, output)?;
        if self.room.output != output {
            self.room = Room::new(gpu, &self.network, &self.settings, input, output);
            self.before = None;
        }
        self.room.input = input;
        Ok(())
    }

    /// Forget the pictures so far, after a cut to another camera or scene.
    pub fn cut(&mut self) {
        self.before = None;
    }

    /// Record the work for the next picture.
    pub fn encode(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, frame: &Frame) {
        let room = &mut self.room;
        // The picture lies the other way than the light was gathered.
        let shift = frame.jitter.map(|place| 0.5 - place);
        let step = [0, 1].map(|i| room.input[i] as f32 / room.output[i] as f32);
        let (shift_before, input_before) = self.before.unwrap_or(([0.0; 2], room.input));
        let settings = Settings {
            input: room.input,
            output: room.output,
            padded: room.padded,
            shift,
            shift_before,
            step,
            exposure: frame.exposure,
            before: if self.before.is_some() { 1.0 } else { 0.0 },
            keep: self.network.keep,
            same_depth: self.network.same_depth,
            input_before,
            pad: [0; 2],
        };
        gpu.record_write(encoder, &self.settings, &[settings]);
        if self.before.is_none() {
            encoder.clear_buffer(&room.history, 0, None);
            encoder.clear_buffer(&room.nearest[1], 0, None);
        }
        let [now, then] = &mut room.nearest;
        swap(now, then);
        let room = &self.room;

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("denoise"),
            timestamp_writes: None,
        });
        let run = |pass: &mut wgpu::ComputePass,
                   pipeline: &wgpu::ComputePipeline,
                   entries: &[(u32, wgpu::BindingResource)],
                   size: [u32; 2]| {
            let entries: Vec<_> = [(0, self.settings.as_entire_binding())]
                .iter()
                .chain(entries)
                .map(|(binding, resource)| wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: resource.clone(),
                })
                .collect();
            let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("denoise"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(size[0].div_ceil(SIDE), size[1].div_ceil(SIDE), 1);
        };
        let texture = wgpu::BindingResource::TextureView;
        let all = wgpu::Buffer::as_entire_binding;
        run(
            &mut pass,
            &self.pipelines.surfaces,
            &[
                (1, texture(frame.motion)),
                (2, all(&room.nearest[0])),
                (3, all(&room.nearest[1])),
                (4, all(&room.surfaces)),
            ],
            room.input,
        );
        run(
            &mut pass,
            &self.pipelines.embed,
            &[
                (1, texture(frame.light)),
                (2, texture(frame.diffuse)),
                (3, texture(frame.specular)),
                (4, texture(frame.normal)),
                (5, texture(frame.motion)),
                (6, all(&room.surfaces)),
                (7, all(&room.history)),
                (8, all(&room.moved_history)),
                (9, all(&self.network.embed)),
                (10, all(room.tensors.input(&self.network))),
            ],
            room.padded,
        );
        room.tensors.encode(&self.network, &mut pass);
        let head = |level| all(room.tensors.head(&self.network, level));
        run(
            &mut pass,
            &self.pipelines.gather_light,
            &[
                (1, head(0)),
                (3, all(&room.light[0])),
                (5, texture(frame.light)),
                (6, all(&room.moved_history)),
            ],
            room.padded,
        );
        for (level, pipeline) in (1..).zip(&self.pipelines.average) {
            let (from, to) = (&room.light[level - 1], &room.light[level]);
            let size = room.padded.map(|size| size >> level);
            run(&mut pass, pipeline, &[(2, all(from)), (3, all(to))], size);
        }
        for (level, pipeline) in (1..5).rev().zip(&self.pipelines.filter) {
            let mut entries = vec![
                (1, head(level)),
                (2, all(&room.light[level])),
                (3, all(&room.filtered[level - 1])),
            ];
            if level < 4 {
                entries.push((4, all(&room.filtered[level])));
            }
            let size = room.padded.map(|size| size >> level);
            run(&mut pass, pipeline, &entries, size);
        }
        let picture = room.picture.create_view(&Default::default());
        run(
            &mut pass,
            &self.pipelines.finish,
            &[
                (1, head(0)),
                (2, all(&room.light[0])),
                (4, all(&room.filtered[0])),
                (6, all(&room.moved_history)),
                (7, all(&room.history)),
                (8, texture(&picture)),
            ],
            room.output,
        );
        drop(pass);
        self.before = Some((shift, room.input));
    }

    /// The clear picture, `Rgba16Float` and linear like the light. The next one goes to the same
    /// texture, until [`Denoiser::resize`] makes a new one.
    pub fn picture(&self) -> &wgpu::Texture {
        &self.room.picture
    }

    /// Pixels that come in, and that go out.
    pub fn sizes(&self) -> [[u32; 2]; 2] {
        [self.room.input, self.room.output]
    }
}

fn check(gpu: &GpuContext, input: [u32; 2], output: [u32; 2]) -> Result<(), GpuError> {
    if (0..2).any(|i| input[i] == 0 || output[i] < input[i] || output[i] > 3 * input[i]) {
        return Err(GpuError::Unsupported(format!(
            "{} x {} pixels can become one to three times as large, not {} x {}",
            input[0], input[1], output[0], output[1],
        )));
    }
    gpu.require_limits(&required_limits(output))
}

impl Room {
    fn new(
        gpu: &GpuContext,
        network: &Network,
        settings: &wgpu::Buffer,
        input: [u32; 2],
        output: [u32; 2],
    ) -> Self {
        let padded = padded(output);
        let pixels = |[wide, high]: [u32; 2]| wide * high;
        let level = |level: u32, label: &str| {
            gpu.storage_buffer(label, 4 * pixels(padded.map(|size| size >> level)))
        };
        Self {
            input,
            output,
            padded,
            tensors: Tensors::new(gpu, network, settings, padded),
            // The input is never larger than the output.
            nearest: [0, 1].map(|_| gpu.storage_buffer("denoise-depth", pixels(output))),
            surfaces: gpu.storage_buffer("denoise-surfaces", 4 * pixels(output)),
            history: gpu.storage_buffer("denoise-history", 4 * pixels(output)),
            moved_history: gpu.storage_buffer("denoise-moved-history", 4 * pixels(output)),
            light: (0..5).map(|i| level(i, "denoise-light")).collect(),
            filtered: (1..5).map(|i| level(i, "denoise-filtered")).collect(),
            picture: gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("denoise-picture"),
                size: wgpu::Extent3d {
                    width: output[0],
                    height: output[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            }),
        }
    }
}
