//! X-ray pictures on the graphics card.

use bytemuck::{Pod, Zeroable};
use ferron_gpu::{GpuContext, RANDOM, wgpu};

use crate::dice::Vec3;
use crate::{Body, Channel, RadiationError, Scatter, Shape, Space, Spectrum, View};

/// How pictures are taken.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct XraySettings {
    pub pixels: [u32; 2],
    /// The most views that one submission takes.
    pub views: u32,
    /// Rays for each pixel. With one it goes from the middle of the source to the middle of the pixel.
    pub samples: u32,
    /// How wide the spot is that the light comes from \[m\].
    pub spot: f64,
    /// Whether photons come one by one, as many as there are.
    pub noise: bool,
    pub seed: u32,
}

impl Default for XraySettings {
    fn default() -> Self {
        Self {
            pixels: [512, 512],
            views: 1,
            samples: 1,
            spot: 0.0,
            noise: false,
            seed: 1,
        }
    }
}

impl XraySettings {
    /// What a device needs for pictures with a number of channels.
    pub fn required_limits(&self, channels: usize) -> wgpu::Limits {
        let [width, height] = self.pixels.map(u64::from);
        limits_for(width * height * u64::from(self.views) * channels as u64)
    }
}

/// The limits of every device, and room for a buffer with so many words.
pub(crate) fn limits_for(words: u64) -> wgpu::Limits {
    let defaults = wgpu::Limits::default();
    wgpu::Limits {
        max_storage_buffer_binding_size: (4 * words).max(defaults.max_storage_buffer_binding_size),
        max_buffer_size: (4 * words).max(defaults.max_buffer_size),
        ..defaults
    }
}

/// `Settings` in `xray.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuSettings {
    width: u32,
    height: u32,
    views: u32,
    bodies: u32,
    matters: u32,
    bins: u32,
    channels: u32,
    seed: u32,
    first: u32,
    samples: u32,
    spot: f32,
    noise: f32,
    scatter: [u32; 2],
    _pad: [u32; 2],
}

const _: () = assert!(size_of::<GpuSettings>() == 64);

/// `View` in `xray.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuView {
    start: [f32; 4],
    corner: [f32; 4],
    right: [f32; 4],
    down: [f32; 4],
}

const _: () = assert!(size_of::<GpuView>() == 64);

/// `Body` in `xray.wgsl` and `pet_ring.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct GpuBody {
    to_shape: [[f32; 4]; 3],
    center: [f32; 3],
    reach: f32,
    shape: u32,
    matter: u32,
    _pad: [u32; 2],
}

const _: () = assert!(size_of::<GpuBody>() == 80);

impl GpuBody {
    pub(crate) fn new(body: &Body) -> Self {
        Self {
            to_shape: body.to_shape().map(|row| row.map(|v| v as f32)),
            center: body.center().map(|v| v as f32),
            reach: body.reach() as f32,
            shape: match body.shape {
                Shape::Ball => 0,
                Shape::Block => 1,
                Shape::Tube => 2,
            },
            matter: body.matter as u32,
            _pad: [0; 2],
        }
    }
}

/// As many kinds of matter as a picture can have, and as many channels.
const MOST_MATTERS: usize = 16;
const MOST_CHANNELS: usize = 4;

/// A bit for each is in the memory of a workgroup.
const MOST_BODIES: usize = 8192;

/// Takes X-ray pictures of a [`Space`].
pub struct Xrays {
    settings: XraySettings,
    /// How many pixels a workgroup takes.
    group_size: [u32; 2],
    counts: [u32; 4],
    pipeline: wgpu::ComputePipeline,
    settings_buffer: wgpu::Buffer,
    views: wgpu::Buffer,
    bodies: wgpu::Buffer,
    tables: wgpu::Buffer,
    scatter: (wgpu::Buffer, [u32; 2]),
    picture: wgpu::Buffer,
    group: wgpu::BindGroup,
}

impl Xrays {
    /// `spectrum` has the photons that fall on a pixel in the middle if nothing is in the way.
    ///
    /// # Errors
    ///
    /// If there is no light, there are more than 16 kinds of matter, 4 channels or 8192 bodies, or
    /// the device has no room.
    pub fn new(
        gpu: &GpuContext,
        space: &Space,
        spectrum: &Spectrum,
        channels: &[Channel],
        settings: XraySettings,
    ) -> Result<Self, RadiationError> {
        let wrong = |what| Err(RadiationError::Settings(what));
        if space.matters.len() > MOST_MATTERS
            || channels.is_empty()
            || channels.len() > MOST_CHANNELS
        {
            return wrong("a picture has up to 16 kinds of matter and 4 channels");
        }
        if space.bodies.len() > MOST_BODIES {
            return wrong("a picture has up to 8192 bodies");
        }
        if settings.pixels.contains(&0) || settings.views == 0 || settings.samples == 0 {
            return wrong("a picture needs pixels, views and samples");
        }
        // Before anything is multiplied in 32 bits.
        gpu.require_limits(&settings.required_limits(channels.len()))?;
        let bins: Vec<(f64, f64)> = spectrum.bins().filter(|(e, _)| *e > 1e-3).collect();
        let [width, height] = settings.pixels;
        let words = width * height * settings.views * channels.len() as u32;
        // A line of pixels fills its workgroups too.
        let group_size = match settings.pixels {
            [1, _] => [1, 64],
            [_, 1] => [64, 1],
            _ => [8, 8],
        };
        let [wide, high] = group_size;
        let source = format!(
            "{RANDOM}const WIDE = {wide}u;\nconst HIGH = {high}u;\n{}",
            include_str!("shaders/xray.wgsl")
        );
        let pipeline = gpu.compute_pipeline(&source, "expose");
        let settings_buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("x-ray settings"),
            size: size_of::<GpuSettings>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let views = gpu.storage_buffer("x-ray views", 16 * settings.views);
        let bodies = gpu.storage_buffer("x-ray bodies", 20 * space.bodies.len() as u32);
        let size = (space.matters.len() + 2 * channels.len()) * bins.len();
        let tables = gpu.storage_buffer("x-ray tables", size.max(4) as u32);
        let nothing = Scatter::none(channels.len());
        let scatter = gpu.storage_buffer("x-ray scatter", 4);
        let picture = gpu.storage_buffer("x-ray picture", words);
        let group = gpu.bind_group(
            &pipeline,
            &[
                (0, &settings_buffer),
                (1, &views),
                (2, &bodies),
                (3, &tables),
                (4, &scatter),
                (5, &picture),
            ],
        );
        let mut made = Self {
            counts: [
                space.bodies.len() as u32,
                space.matters.len() as u32,
                bins.len() as u32,
                channels.len() as u32,
            ],
            settings,
            group_size,
            pipeline,
            settings_buffer,
            views,
            bodies,
            tables,
            scatter: (scatter, [1, 1]),
            picture,
            group,
        };
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        made.light(gpu, &mut encoder, space, spectrum, channels)?;
        made.place(gpu, &mut encoder, space)?;
        made.scattered(gpu, &mut encoder, &nothing)?;
        gpu.queue.submit(Some(encoder.finish()));
        Ok(made)
    }

    /// Change the light, with as many bins that have photons as before.
    ///
    /// # Errors
    ///
    /// If there are other numbers of bins, channels or matters.
    pub fn light(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        space: &Space,
        spectrum: &Spectrum,
        channels: &[Channel],
    ) -> Result<(), RadiationError> {
        let bins: Vec<(f64, f64)> = spectrum.bins().filter(|(e, _)| *e > 1e-3).collect();
        if [space.matters.len(), bins.len(), channels.len()]
            != [self.counts[1], self.counts[2], self.counts[3]].map(|v| v as usize)
        {
            return Err(RadiationError::Settings(
                "the light has another number of bins, channels or matters",
            ));
        }
        let mut words: Vec<f32> = vec![];
        for matter in &space.matters {
            words.extend(
                bins.iter()
                    .map(|(energy, _)| matter.photon_rates(*energy).iter().sum::<f64>() as f32),
            );
        }
        for channel in channels {
            let open: f64 = bins.iter().map(|(e, n)| n * channel.signal(*e)).sum();
            if !(open > 0.0 && open.is_finite()) {
                return Err(RadiationError::Settings("a channel sees no light"));
            }
            for (energy, photons) in &bins {
                let share = channel.weight(*energy) / open;
                let stopped = photons * channel.stopped(*energy);
                words.push((stopped * share) as f32);
                words.push((stopped * share * share) as f32);
            }
        }
        gpu.record_write(encoder, &self.tables, &words);
        Ok(())
    }

    /// Change how many rays each pixel has, how wide the source is, whether there is noise, and the
    /// numbers behind it.
    pub fn tune(&mut self, samples: u32, spot: f64, noise: bool, seed: u32) {
        self.settings = XraySettings {
            samples: samples.max(1),
            spot,
            noise,
            seed,
            ..self.settings
        };
    }

    /// Move the bodies.
    ///
    /// # Errors
    ///
    /// If there are more or fewer than before.
    pub fn place(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        space: &Space,
    ) -> Result<(), RadiationError> {
        if space.bodies.len() != self.counts[0] as usize {
            return Err(RadiationError::Settings(
                "there are more or fewer bodies than before",
            ));
        }
        let rows: Vec<GpuBody> = space.bodies.iter().map(GpuBody::new).collect();
        gpu.record_write(encoder, &self.bodies, &rows);
        Ok(())
    }

    /// Add light that was turned on its way, as [`scatter`](crate::scatter) finds it.
    ///
    /// # Errors
    ///
    /// If it is for another number of channels.
    pub fn scattered(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        scatter: &Scatter,
    ) -> Result<(), RadiationError> {
        let cells = (scatter.cells[0] * scatter.cells[1]) as usize;
        if scatter.maps.len() != self.counts[3] as usize
            || scatter
                .maps
                .iter()
                .any(|map| map.len() != cells || cells == 0)
        {
            return Err(RadiationError::Settings(
                "scattered light is for other channels",
            ));
        }
        let words = scatter.maps.concat();
        if (4 * words.len()) as u64 > self.scatter.0.size() {
            self.scatter.0 = gpu.storage_buffer("x-ray scatter", words.len() as u32);
            self.group = gpu.bind_group(
                &self.pipeline,
                &[
                    (0, &self.settings_buffer),
                    (1, &self.views),
                    (2, &self.bodies),
                    (3, &self.tables),
                    (4, &self.scatter.0),
                    (5, &self.picture),
                ],
            );
        }
        gpu.record_write(encoder, &self.scatter.0, &words);
        self.scatter.1 = scatter.cells;
        Ok(())
    }

    /// Record pictures from up to [`XraySettings::views`] places. `first` is the number of the first,
    /// which chooses its random numbers.
    pub fn encode(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        views: &[View],
        first: u32,
    ) {
        let settings = &self.settings;
        let count = views.len().min(settings.views as usize);
        let [bodies, matters, bins, channels] = self.counts;
        gpu.record_write(
            encoder,
            &self.settings_buffer,
            &[GpuSettings {
                width: settings.pixels[0],
                height: settings.pixels[1],
                views: count as u32,
                bodies,
                matters,
                bins,
                channels,
                seed: settings.seed,
                first,
                samples: settings.samples,
                spot: settings.spot as f32,
                noise: f32::from(u8::from(settings.noise)),
                scatter: self.scatter.1,
                _pad: [0; 2],
            }],
        );
        let four = |v: Vec3| [v[0] as f32, v[1] as f32, v[2] as f32, 0.0];
        let rows: Vec<GpuView> = views[..count]
            .iter()
            .map(|view| GpuView {
                start: four(view.source),
                corner: four(view.pixel(settings.pixels, [0.0, 0.0])),
                right: four(view.right.map(|v| v / f64::from(settings.pixels[0]))),
                down: four(view.down.map(|v| v / f64::from(settings.pixels[1]))),
            })
            .collect();
        gpu.record_write(encoder, &self.views, &rows);
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.dispatch_workgroups(
            settings.pixels[0].div_ceil(self.group_size[0]),
            settings.pixels[1].div_ceil(self.group_size[1]),
            count as u32,
        );
    }

    pub fn settings(&self) -> &XraySettings {
        &self.settings
    }

    pub fn channels(&self) -> u32 {
        self.counts[3]
    }

    /// The share of the open beam's signal that arrives in each pixel, as floats: view by view, channel
    /// by channel, row by row.
    pub fn picture(&self) -> &wgpu::Buffer {
        &self.picture
    }
}
