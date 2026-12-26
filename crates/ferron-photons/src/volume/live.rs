//! Noisy pictures of something that moves, as a denoiser wants them.

use bytemuck::{Pod, Zeroable};
use ferron_gpu::{GpuContext, GpuError};
use glam::Vec3;

use super::clock::{Clock, Moment, Timing};
use super::scene::Eye;
use super::spectrum::Spectrum;
use super::tracer::{FILM_FORMAT, Grids, Look, TraceSettings, Tracer, limits_with};
use super::{Guides, Pacer};

/// `struct Settings` in `shaders/volume_live.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Row {
    scale: Vec3,
    width: u32,
}

const _: () = assert!(size_of::<Row>() == 16);

/// Pictures with one path from the eye for each pixel, and the [`Guides`] that belong to them.
/// A denoiser such as `ferron-denoise` makes clear pictures from these.
///
/// All pixels of a pass show the same four wavelengths, so the passes of a [`Tracer`] are right only
/// together, and the first one has a tint. Here each has the right colours by itself. For that,
/// things give back a little more or less at each of the four wavelengths than they should. After
/// several bounces the colours are off by about 2%. Glass spreads light into its colours only if it
/// has flat faces, as prisms have, and the rainbow has bands. [`Tracer`] has the right picture, if
/// there is time for one.
pub struct LiveFilm {
    tracer: Tracer,
    guides: Guides,
    /// The light that is white in the pictures.
    white: Option<Spectrum>,
    pipeline: wgpu::ComputePipeline,
    settings: wgpu::Buffer,
    light: wgpu::Texture,
    /// Whole pictures so far, and whether the next one has begun.
    pictures: u32,
    begun: bool,
    jitter: [f32; 2],
}

impl LiveFilm {
    /// Limits that a device needs for this.
    pub fn required_limits([width, height]: [u32; 2], paths: u32) -> wgpu::Limits {
        super::tracer::required_limits(width, height, paths)
            .or_better_values_from(&Guides::required_limits(width, height))
    }

    /// Prepare for pictures of `size` pixels, with `paths` paths from the lamps for each.
    ///
    /// # Errors
    ///
    /// If the device has lower limits than [`LiveFilm::required_limits`].
    pub fn new(gpu: &GpuContext, size: [u32; 2], paths: u32) -> Result<Self, GpuError> {
        Self::with_grids(gpu, size, paths, Grids::None)
    }

    /// The same for scenes with something on a grid, see [`Tracer::with_grids`].
    ///
    /// # Errors
    ///
    /// The same as for [`LiveFilm::new`].
    pub fn with_grids(
        gpu: &GpuContext,
        size: [u32; 2],
        paths: u32,
        grids: Grids,
    ) -> Result<Self, GpuError> {
        Self::with_timing(gpu, size, paths, grids, Timing::None)
    }

    /// Limits that a device needs for [`LiveFilm::of_moments`].
    pub fn required_limits_of_moments([width, height]: [u32; 2], paths: u32) -> wgpu::Limits {
        limits_with(width, height, paths, Timing::Moment)
            .or_better_values_from(&Guides::required_limits(width, height))
    }

    /// The same for pictures of light in slow motion. Each shows only the light of the [`Moment`] from
    /// [`LiveFilm::set_moment`]. Most paths come at another time, so there is more noise than usual. A
    /// [`super::SlowFilm`] wastes none, but starts over whenever something moves.
    ///
    /// # Errors
    ///
    /// If the device has lower limits than [`LiveFilm::required_limits_of_moments`].
    pub fn of_moments(
        gpu: &GpuContext,
        size: [u32; 2],
        paths: u32,
        grids: Grids,
    ) -> Result<Self, GpuError> {
        Self::with_timing(gpu, size, paths, grids, Timing::Moment)
    }

    fn with_timing(
        gpu: &GpuContext,
        size: [u32; 2],
        paths: u32,
        grids: Grids,
        timing: Timing,
    ) -> Result<Self, GpuError> {
        gpu.require_limits(&Guides::required_limits(size[0], size[1]))?;
        let tracer = Tracer::with_clock(gpu, size, paths, grids, timing)?;
        let size = tracer.size();
        Ok(Self {
            tracer,
            guides: Guides::prepare(gpu, size, grids)?,
            white: None,
            pipeline: gpu.compute_pipeline(include_str!("../shaders/volume_live.wgsl"), "live"),
            settings: gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("volume-live"),
                size: size_of::<Row>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            light: light(gpu, size),
            pictures: 0,
            begun: false,
            jitter: [0.5; 2],
        })
    }

    /// Change the size of the pictures and the number of paths. The next one starts over, but
    /// what moved since the one before is still known.
    ///
    /// # Errors
    ///
    /// The same as for [`LiveFilm::new`]. Nothing changes then.
    pub fn resize(&mut self, gpu: &GpuContext, size: [u32; 2], paths: u32) -> Result<(), GpuError> {
        gpu.require_limits(&Guides::required_limits(size[0], size[1]))?;
        let before = self.tracer.size();
        self.tracer.resize(gpu, size[0], size[1], paths)?;
        self.begun = false;
        if self.tracer.size() != before {
            self.light = light(gpu, self.tracer.size());
        }
        Ok(())
    }

    /// Whether the last picture is whole and the next one hasn't begun. Only then may the scene, the
    /// eye and the sizes change without wasting what was done.
    pub fn is_whole(&self) -> bool {
        !self.begun
    }

    /// To change the scene, the eye and the settings. The next picture starts over.
    pub fn tracer(&mut self) -> &mut Tracer {
        self.begun = false;
        &mut self.tracer
    }

    /// The moment that the next picture shows, and the clock that says when that is, of which only
    /// [`Clock::watch`] counts here. This is for [`LiveFilm::of_moments`], and does nothing for others.
    pub fn set_moment(&mut self, clock: Clock, moment: Moment) {
        self.begun = false;
        self.tracer.set_clock(clock);
        self.tracer.set_moment(moment);
    }

    /// Whether the pictures already show what this eye sees with these settings.
    pub fn shows(&self, eye: Eye, settings: TraceSettings) -> bool {
        self.tracer.shows(eye, settings)
    }

    /// The film of the last picture.
    pub(super) fn film(&self) -> &Tracer {
        &self.tracer
    }

    /// Forget the picture before, after a cut to another camera or scene.
    pub fn cut(&mut self) {
        self.guides.cut();
    }

    /// Record the next piece of work, and return whether the picture is whole with it. Submit the
    /// commands before the next call.
    ///
    /// Of the `look`, only the light that is white counts here.
    ///
    /// # Errors
    ///
    /// If the pictures have become larger than the device allows.
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        pacer: &mut Pacer,
        look: &Look,
    ) -> Result<bool, GpuError> {
        if !self.begun {
            let white = look.white();
            if self.white != Some(white) {
                self.tracer.set_white(Some(white));
                self.white = Some(white);
            }
            // Other wavelengths and another place in each pixel for each picture.
            self.jitter = [2, 3].map(|base| mirrored(base, self.pictures % 4096 + 1));
            self.tracer.set_jitter(Some(self.jitter));
            self.tracer.next_frame(self.pictures);
            self.begun = true;
        }
        if !pacer.encode(gpu, encoder, &mut self.tracer).whole {
            return Ok(false);
        }
        self.begun = false;
        self.pictures = self.pictures.wrapping_add(1);
        self.encode_light(gpu, encoder, look);
        let size = self.tracer.size();
        self.guides
            .encode_at(gpu, encoder, &mut self.tracer, size, Some(self.jitter))?;
        Ok(true)
    }

    /// Do the next piece of work and wait for it. Returns whether the picture is whole with it, and
    /// the milliseconds that it took.
    ///
    /// # Errors
    ///
    /// If the GPU can't be waited for, or for the same reason as [`LiveFilm::encode`].
    pub fn piece(
        &mut self,
        gpu: &GpuContext,
        pacer: &mut Pacer,
        look: &Look,
    ) -> Result<(bool, f64), GpuError> {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let whole = self.encode(gpu, &mut encoder, pacer, look)?;
        gpu.queue.submit(Some(encoder.finish()));
        Ok((whole, pacer.wait(gpu)?))
    }

    /// Follow light for one whole picture, and wait for each piece. Returns the milliseconds that
    /// they took together.
    ///
    /// # Errors
    ///
    /// The same as for [`LiveFilm::piece`].
    pub fn picture(
        &mut self,
        gpu: &GpuContext,
        pacer: &mut Pacer,
        look: &Look,
    ) -> Result<f64, GpuError> {
        let mut total = 0.0;
        loop {
            let (whole, time) = self.piece(gpu, pacer, look)?;
            total += time;
            if whole {
                return Ok(total);
            }
        }
    }

    /// Put the light of the pass into the texture.
    fn encode_light(&self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder, look: &Look) {
        let [width, height] = self.tracer.size();
        let row = Row {
            scale: look.white().xyz().recip().as_vec3(),
            width,
        };
        gpu.record_write(encoder, &self.settings, &[row]);
        let [film, splats] = self.tracer.films();
        let view = self.light.create_view(&Default::default());
        let entries = [
            self.settings.as_entire_binding(),
            film.as_entire_binding(),
            splats.as_entire_binding(),
            wgpu::BindingResource::TextureView(&view),
        ];
        let entries: Vec<_> = (0..)
            .zip(entries)
            .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
            .collect();
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("volume-live"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("volume-live"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
    }

    /// The light of the last picture, linear: CIE X, Y and Z, each as a part of what it is for white
    /// light with a brightness of one. In these, no colour of the spectrum is negative, as some
    /// are in Rec. 709. In `w` is one more than the number of the first thing, in the order of
    /// the shader. [`super::tracer::Developer::encode_clear`] shows pictures like this.
    pub fn light(&self) -> &wgpu::Texture {
        &self.light
    }

    /// What is seen in each pixel of the last picture.
    pub fn guides(&self) -> &Guides {
        &self.guides
    }

    /// Where in its pixels the last picture gathered light, from `[0, 0]` at the upper left to
    /// `[1, 1]`.
    pub fn jitter(&self) -> [f32; 2] {
        self.jitter
    }

    /// Width and height of the pictures.
    pub fn size(&self) -> [u32; 2] {
        self.tracer.size()
    }
}

/// The digits of a number in a base, mirrored at the point (van der Corput). One after the other,
/// these fill the numbers from 0 to 1 evenly.
fn mirrored(base: u32, mut number: u32) -> f32 {
    let (mut part, mut sum) = (1.0, 0.0);
    while number > 0 {
        part /= base as f32;
        sum += part * (number % base) as f32;
        number /= base;
    }
    sum
}

pub(super) fn light(gpu: &GpuContext, [width, height]: [u32; 2]) -> wgpu::Texture {
    gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("volume-light"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FILM_FORMAT,
        usage: wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}
