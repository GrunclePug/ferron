//! X-ray pictures on the graphics card.

use bytemuck::{Pod, Zeroable};
use ferron_gpu::{GpuContext, RANDOM, wgpu};

use crate::dice::{Dice, Vec3, cross, dot, length, unit};
use crate::{
    Body, Cuts, Kind, Matter, Particle, RadiationError, Shape, Space, Spectrum, Step, Watcher,
    histories,
};

/// Where the X-rays come from, and the flat panel that they fall on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    pub source: Vec3,
    /// The middle of the panel.
    pub center: Vec3,
    /// From one side of the panel to the other, and from its top to its bottom \[m\].
    pub right: Vec3,
    pub down: Vec3,
}

impl View {
    /// A panel square to the middle ray, `size` wide and high.
    pub fn new(source: Vec3, center: Vec3, up: Vec3, size: [f64; 2]) -> Self {
        let along = unit(std::array::from_fn(|i| center[i] - source[i]));
        let right = unit(cross(along, up));
        let down = cross(along, right);
        Self {
            source,
            center,
            right: right.map(|v| v * size[0]),
            down: down.map(|v| v * size[1]),
        }
    }

    /// The scanner's view from an angle around z \[rad\]: how far the source and the panel are from the
    /// axis, and the size of the panel.
    pub fn around(angle: f64, [source, panel]: [f64; 2], size: [f64; 2]) -> Self {
        let (sin, cos) = libm::sincos(angle);
        Self {
            source: [source * cos, source * sin, 0.0],
            center: [-panel * cos, -panel * sin, 0.0],
            right: [-size[0] * sin, size[0] * cos, 0.0],
            down: [0.0, 0.0, -size[1]],
        }
    }

    /// The middle of a pixel, if there are `pixels`.
    pub fn pixel(&self, pixels: [u32; 2], [x, y]: [f64; 2]) -> Vec3 {
        let a = (x + 0.5) / f64::from(pixels[0]) - 0.5;
        let b = (y + 0.5) / f64::from(pixels[1]) - 0.5;
        std::array::from_fn(|i| self.center[i] + a * self.right[i] + b * self.down[i])
    }
}

/// What a panel makes of the photons that arrive.
#[derive(Clone, Debug)]
pub struct Channel {
    /// What stops them, and how thick it is \[m\].
    pub matter: Matter,
    pub thickness: f64,
    /// What they go through first, such as another channel and a filter.
    pub front: Vec<(Matter, f64)>,
    /// Count the photons with energies between these \[MeV\]. Without this, energies are added up.
    pub counts: Option<[f64; 2]>,
}

impl Channel {
    /// Half a millimetre of caesium iodide, as in the panels of hospitals.
    pub fn plate() -> Self {
        Self {
            matter: Matter::caesium_iodide(),
            thickness: 0.5e-3,
            front: vec![],
            counts: None,
        }
    }

    /// The two of a machine that tells light things from heavy ones: a thin one, then copper, and then
    /// a thick one for what gets through.
    pub fn pair() -> [Self; 2] {
        let thin = Self {
            thickness: 0.3e-3,
            ..Self::plate()
        };
        let thick = Self {
            thickness: 4e-3,
            front: vec![
                (thin.matter.clone(), thin.thickness),
                (Matter::copper(), 0.6e-3),
            ],
            ..Self::plate()
        };
        [thin, thick]
    }

    /// The signal of a photon, on average.
    pub fn signal(&self, energy: f64) -> f64 {
        self.weight(energy) * self.stopped(energy)
    }

    /// The signal of a photon that is stopped.
    pub fn weight(&self, energy: f64) -> f64 {
        match self.counts {
            Some([low, high]) if energy < low || energy >= high => 0.0,
            Some(_) => 1.0,
            None => energy,
        }
    }

    /// The share of the photons that it stops.
    pub fn stopped(&self, energy: f64) -> f64 {
        let all = |matter: &Matter| matter.photon_rates(energy).iter().sum::<f64>();
        let before: f64 = self.front.iter().map(|(matter, t)| all(matter) * t).sum();
        let stopped = 1.0 - libm::exp(-all(&self.matter) * self.thickness);
        libm::exp(-before) * stopped
    }
}

/// The light that isn't stopped or let through, but turned: for each channel a coarse map of it over
/// the signal of the open beam.
#[derive(Clone, Debug, PartialEq)]
pub struct Scatter {
    pub cells: [u32; 2],
    pub maps: Vec<Vec<f32>>,
}

impl Scatter {
    pub fn none(channels: usize) -> Self {
        Self {
            cells: [1, 1],
            maps: vec![vec![0.0]; channels],
        }
    }
}

struct Turned<'a> {
    view: &'a View,
    panel: u32,
    cells: [u32; 2],
    channels: &'a [Channel],
    /// Which way the photon went at first.
    first: Vec3,
    maps: Vec<Vec<f64>>,
}

impl Watcher for Turned<'_> {
    fn step(&mut self, step: &Step) {
        if step.kind != Kind::Photon {
            return;
        }
        let way: Vec3 = std::array::from_fn(|i| step.to[i] - step.from[i]);
        if step.track == 0 && step.from == self.view.source {
            self.first = unit(way);
        }
        // What was set free later comes from something that was hit.
        let turned = step.track != 0 || dot(unit(way), self.first) < 1.0 - 1e-12;
        if step.body == self.panel {
            let away: Vec3 = std::array::from_fn(|i| step.from[i] - self.view.center[i]);
            let normal = unit(cross(self.view.right, self.view.down));
            let place = [self.view.right, self.view.down]
                .map(|side| dot(away, side) / dot(side, side) + 0.5);
            let front = dot(away, normal).abs() < 1e-6 && dot(way, normal) > 0.0;
            if turned && front && place.iter().all(|v| (0.0..1.0).contains(v)) {
                let cell = (place[1] * f64::from(self.cells[1])) as usize * self.cells[0] as usize
                    + (place[0] * f64::from(self.cells[0])) as usize;
                for (map, channel) in self.maps.iter_mut().zip(self.channels) {
                    map[cell] += channel.signal(step.energy[0]);
                }
            }
        }
    }
}

/// Follow photons one by one through a space, and add up those that something turned before they got
/// to the panel. The first body has to be around the panel too.
///
/// # Errors
///
/// If the spectrum is empty or a photon has too little energy.
pub fn scatter(
    space: &Space,
    view: &View,
    spectrum: &Spectrum,
    channels: &[Channel],
    cells: [u32; 2],
    photons: u64,
    seed: u64,
) -> Result<Scatter, RadiationError> {
    let mut space = space.clone();
    let normal = unit(cross(view.right, view.down));
    let thick = 1e-3;
    let size = [length(view.right), length(view.down)];
    // A thin body of the matter of the first one shows where the panel is.
    let half = [0.5 * size[0], 0.5 * size[1], 0.5 * thick];
    let panel = Body::block(space.bodies[0].matter, half)
        .facing(view.right, view.down)
        .at(std::array::from_fn(|i| {
            view.center[i] + 0.5 * thick * normal[i]
        }));
    space.bodies.push(panel);
    let index = space.bodies.len() as u32 - 1;
    let mut sums: Vec<f64> = vec![];
    let bins: Vec<(f64, f64)> = spectrum.bins().filter(|(e, _)| *e > 0.005).collect();
    for (_, photons) in &bins {
        sums.push(sums.last().unwrap_or(&0.0) + photons);
    }
    let Some(&whole) = sums.last() else {
        return Err(RadiationError::Settings("there is no light"));
    };
    let away = |place: Vec3| -> f64 {
        let way: Vec3 = std::array::from_fn(|i| place[i] - view.source[i]);
        let far = length(way);
        dot(way, normal) / (far * far * far)
    };
    let most = away(view.center);
    let source = |_, dice: &mut Dice| {
        // Evenly over the solid angle: pixels far from the middle get less.
        let along = loop {
            let place = view.pixel([1, 1], [dice.roll() - 0.5, dice.roll() - 0.5]);
            if dice.roll() * most <= away(place) {
                break std::array::from_fn(|i| place[i] - view.source[i]);
            }
        };
        let wanted = dice.roll() * whole;
        let bin = sums
            .partition_point(|sum| *sum <= wanted)
            .min(bins.len() - 1);
        vec![Particle {
            kind: Kind::Photon,
            at: view.source,
            along,
            energy: bins[bin].0,
            time: 0.0,
        }]
    };
    let count = (cells[0] * cells[1]) as usize;
    let watcher = |_| Turned {
        view,
        panel: index,
        cells,
        channels,
        first: [0.0; 3],
        maps: vec![vec![0.0; count]; channels.len()],
    };
    let cuts = Cuts {
        // Electrons stay where they are set free.
        charged: 1.0,
        photon: 0.005,
        ..Default::default()
    };
    let mut maps = vec![vec![0.0; count]; channels.len()];
    for (own, _) in histories(&space, cuts, source, watcher, photons, 1000, seed)? {
        for (map, own) in maps.iter_mut().zip(own.maps) {
            for (sum, own) in map.iter_mut().zip(own) {
                *sum += own;
            }
        }
    }
    // What a cell in the middle of the open beam would get.
    let share: f64 = {
        let steps = 40;
        let sum: f64 = (0..steps * steps)
            .map(|i| {
                let place =
                    [i % steps, i / steps].map(|v| (f64::from(v) + 0.5) / f64::from(steps) - 0.5);
                away(view.pixel([1, 1], place)) / most
            })
            .sum();
        1.0 / (sum / f64::from(steps * steps) * count as f64)
    };
    let maps = maps
        .iter()
        .zip(channels)
        .map(|(map, channel)| {
            let open: f64 = bins
                .iter()
                .map(|(energy, n)| n / whole * channel.signal(*energy))
                .sum();
            let scale = 1.0 / (open * photons as f64 * share);
            map.iter().map(|v| (v * scale) as f32).collect()
        })
        .collect();
    Ok(Scatter { cells, maps })
}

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

/// `Body` in `xray.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuBody {
    to_shape: [[f32; 4]; 3],
    center: [f32; 3],
    reach: f32,
    shape: u32,
    matter: u32,
    _pad: [u32; 2],
}

const _: () = assert!(size_of::<GpuBody>() == 80);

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
        let rows: Vec<GpuBody> = space
            .bodies
            .iter()
            .map(|body| GpuBody {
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
            })
            .collect();
        gpu.record_write(encoder, &self.bodies, &rows);
        Ok(())
    }

    /// Add light that was turned on its way, as [`scatter`] finds it.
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
