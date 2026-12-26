//! Light in slow motion: a film that keeps when light arrived.

use bytemuck::{Pod, Zeroable};
use ferron_gpu::{GpuContext, GpuError};
use glam::Vec3;

use super::Grids;
use super::clock::{Clock, Moment, Pulse, Timed, Timing};
use super::live::light;
use super::tracer::{Look, Tracer, limits_with};

/// `struct Settings` in `shaders/volume_moment.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Row {
    scale: Vec3,
    slices: u32,
    size: [u32; 2],
    kind: u32,
    /// The middle and the length of the pulse, in slices.
    now: f32,
    pulse: f32,
    still: f32,
    passes: f32,
    part: f32,
}

const _: () = assert!(size_of::<Row>() == 48);

/// Gathers all light of a scene like a [`Tracer`], and sorts it by the time at which it arrives. One
/// film has every moment, so a program can go back and forth in time while the light gathers.
///
/// It takes 12 bytes for each slice of each pixel: 700 MB for 128 slices of 960x480 pixels.
pub struct SlowFilm {
    tracer: Tracer,
    slices: u32,
    pipeline: wgpu::ComputePipeline,
    settings: wgpu::Buffer,
    light: wgpu::Texture,
}

impl SlowFilm {
    /// Limits that a device needs for a film of `size` pixels with this many slices, and `paths` paths
    /// from the lamps in a pass.
    pub fn required_limits([width, height]: [u32; 2], paths: u32, slices: u32) -> wgpu::Limits {
        limits_with(width, height, paths, Timing::Slices(slices.max(1)))
    }

    /// Prepare a film.
    ///
    /// # Errors
    ///
    /// If the device has lower limits than [`SlowFilm::required_limits`].
    pub fn new(
        gpu: &GpuContext,
        size: [u32; 2],
        paths: u32,
        slices: u32,
        grids: Grids,
    ) -> Result<Self, GpuError> {
        let slices = slices.max(1);
        let tracer = Tracer::with_clock(gpu, size, paths, grids, Timing::Slices(slices))?;
        let light = light(gpu, tracer.size());
        Ok(Self {
            tracer,
            slices,
            pipeline: gpu.compute_pipeline(include_str!("../shaders/volume_moment.wgsl"), "moment"),
            settings: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("volume-moment"),
                size: size_of::<Row>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            light,
        })
    }

    /// Change the size of the film and the number of paths. It starts over if this changes anything.
    ///
    /// # Errors
    ///
    /// The same as for [`SlowFilm::new`]. Nothing changes then.
    pub fn resize(&mut self, gpu: &GpuContext, size: [u32; 2], paths: u32) -> Result<(), GpuError> {
        let before = self.tracer.size();
        self.tracer.resize(gpu, size[0], size[1], paths)?;
        if self.tracer.size() != before {
            self.light = light(gpu, self.tracer.size());
        }
        Ok(())
    }

    /// The tracer that fills the film: to change the scene, the eye and the settings, and for a
    /// [`super::Pacer`]. Its own film is the still picture.
    pub fn tracer(&mut self) -> &mut Tracer {
        &mut self.tracer
    }

    /// The film of the still picture.
    pub fn film(&self) -> &Tracer {
        &self.tracer
    }

    /// Number of slices.
    pub fn slices(&self) -> u32 {
        self.slices
    }

    /// Cut time in another way. The film starts over if this changes anything.
    pub fn set_clock(&mut self, clock: Clock) {
        self.tracer.set_clock(clock);
    }

    /// How time is cut.
    pub fn clock(&self) -> Clock {
        self.timed().clock
    }

    fn timed(&self) -> &Timed {
        self.tracer.timed().expect("`new` asks for a clock")
    }

    /// Record the picture of one moment into [`SlowFilm::light`].
    ///
    /// Of the `look`, only the light that is white counts here.
    pub fn encode_moment(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        moment: &Moment,
        look: &Look,
    ) {
        let (kind, length) = match moment.pulse {
            Pulse::Flash(length) => (0, length),
            Pulse::On => (1, 1.0),
        };
        let clock = self.clock();
        self.encode_kind(
            gpu,
            encoder,
            look,
            Row {
                kind,
                now: ((moment.now - clock.start) / clock.step) as f32,
                // Shorter than this, light would jump from slice to slice.
                pulse: ((length / clock.step) as f32).max(1.0),
                still: moment.still,
                ..Row::zeroed()
            },
        );
    }

    /// Record a picture of when most light arrives in each pixel: from red for the first slice to
    /// violet for the last one, as bright as the still picture. It goes into [`SlowFilm::light`].
    pub fn encode_arrival(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        look: &Look,
    ) {
        let row = Row {
            kind: 2,
            ..Row::zeroed()
        };
        self.encode_kind(gpu, encoder, look, row);
    }

    fn encode_kind(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        look: &Look,
        row: Row,
    ) {
        let timed = self.timed();
        let size = self.tracer.size();
        let passes = self.tracer.passes().max(1) as f32;
        let row = Row {
            scale: look.white().xyz().recip().as_vec3(),
            slices: self.slices,
            size,
            passes: passes.recip(),
            part: (passes * timed.unit()).recip(),
            ..row
        };
        gpu.record_write(encoder, &self.settings, &[row]);
        let [film, splats] = self.tracer.films();
        let view = self.light.create_view(&Default::default());
        let entries: Vec<_> = [&self.settings, film, splats]
            .into_iter()
            .chain(timed.slices.iter().flatten())
            .map(wgpu::Buffer::as_entire_binding)
            .chain([wgpu::BindingResource::TextureView(&view)])
            .zip(0..)
            .map(|(resource, binding)| wgpu::BindGroupEntry { binding, resource })
            .collect();
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("volume-moment"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("volume-moment"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(size[0].div_ceil(8), size[1].div_ceil(8), 1);
    }

    /// The last moment that was recorded, in the format of [`super::LiveFilm::light`].
    /// [`super::tracer::Developer::encode_slow`] shows it.
    pub fn light(&self) -> &wgpu::Texture {
        &self.light
    }

    /// Wait for the film and read it: mean X, Y and Z of each slice of each pixel. All slices of the
    /// first pixel come first. The sum over the slices of a pixel is what [`Tracer::read`] says, without
    /// light that comes before the first or after the last one.
    ///
    /// # Errors
    ///
    /// If the GPU can't be read.
    pub fn read(&self, gpu: &GpuContext) -> Result<Vec<[f32; 3]>, GpuError> {
        let [width, height] = self.tracer.size();
        let count = (width * height * self.slices) as usize;
        let timed = self.timed();
        let scale = 1.0 / (f64::from(self.tracer.passes().max(1)) * f64::from(timed.unit()));
        let mut found = vec![[0.0; 3]; count];
        for (axis, buffer) in timed.slices.iter().flatten().enumerate() {
            let numbers: Vec<u32> = ferron_gpu::read_buffer(gpu, buffer, count)?;
            for (xyz, number) in found.iter_mut().zip(numbers) {
                xyz[axis] = (f64::from(number) * scale) as f32;
            }
        }
        Ok(found)
    }
}
