//! Computed tomography: slices and volumes from X-ray pictures that were taken all around a thing.

use std::f64::consts::{PI, TAU};

use bytemuck::{Pod, Zeroable};
use ferron_gpu::{GpuContext, wgpu};

use crate::xray::limits_for;
use crate::{Channel, Matter, RadiationError, Space, Spectrum, View, XraySettings, Xrays};

/// How the rows of a picture are sharpened before they are spread back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    /// The exact one (Ramachandran and Lakshminarayanan 1971), with the most noise.
    Sharp,
    /// A little softer (Shepp and Logan 1974).
    Medium,
    /// The exact one, smeared over three pixels.
    Soft,
}

impl Kernel {
    /// Its values by the distance in pixels, for pixels of a width of 1.
    fn values(self, count: usize) -> Vec<f64> {
        let ramp = |n: i64| {
            if n == 0 {
                0.25
            } else if n % 2 == 0 {
                0.0
            } else {
                -1.0 / (PI * PI * (n * n) as f64)
            }
        };
        (0..count as i64)
            .map(|n| match self {
                Self::Sharp => ramp(n),
                Self::Medium => -2.0 / (PI * PI * (4 * n * n - 1) as f64),
                Self::Soft => 0.25 * ramp(n - 1) + 0.5 * ramp(n) + 0.25 * ramp(n + 1),
            })
            .collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScannerSettings {
    /// From the axis to the source and to the panel \[m\].
    pub distances: [f64; 2],
    /// Of the panel \[m\].
    pub panel: [f64; 2],
    pub pixels: [u32; 2],
    /// Pictures on a full turn.
    pub turn: u32,
    /// The most pictures that one submission takes.
    pub views: u32,
    /// Cells of the volume, and how wide they are \[m\]. Its middle is at 0.
    pub cells: [u32; 3],
    pub cell: f64,
    pub kernel: Kernel,
    /// Take the light for what water makes of it, so that thick things don't look thin.
    pub water: bool,
    pub samples: u32,
    pub spot: f64,
    pub noise: bool,
    pub seed: u32,
}

impl Default for ScannerSettings {
    fn default() -> Self {
        Self {
            distances: [0.57, 0.47],
            panel: [0.5, 0.5],
            pixels: [512, 512],
            turn: 720,
            views: 8,
            cells: [256; 3],
            cell: 1e-3,
            kernel: Kernel::Medium,
            water: true,
            samples: 1,
            spot: 0.0,
            noise: false,
            seed: 1,
        }
    }
}

impl ScannerSettings {
    /// What a device needs for this.
    pub fn required_limits(&self) -> wgpu::Limits {
        let [width, height] = self.pixels.map(u64::from);
        let cells: u64 = self.cells.iter().map(|v| u64::from(*v)).product();
        limits_for(cells.max(width * height * u64::from(self.views)))
    }
}

/// `Settings` in `ct.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct GpuSettings {
    cells: [u32; 3],
    views: u32,
    corner: [f32; 3],
    cell: f32,
    pixels: [u32; 2],
    pixel: [f32; 2],
    source: f32,
    share: f32,
    channels: u32,
    channel: u32,
    curve: f32,
    /// WGSL puts a vector of three at a multiple of 16 bytes.
    _pad: [u32; 7],
}

const _: () = assert!(size_of::<GpuSettings>() == 96);

const CURVE: usize = 256;
const MOST_COLUMNS: u32 = 2048;

/// What thick water makes of light, turned around: from -ln of the share of the signal that arrives to
/// what water would do with light of its mean energy only. The answer is how large the first is for
/// each step, and the second at each.
pub fn water_curve(spectrum: &Spectrum, channel: &Channel, count: usize) -> (f64, Vec<f64>) {
    let water = Matter::water();
    let parts: Vec<(f64, f64)> = spectrum
        .bins()
        .filter(|(e, _)| *e > 1e-3)
        .map(|(e, n)| (water.photon_rates(e).iter().sum(), n * channel.signal(e)))
        .collect();
    let open: f64 = parts.iter().map(|(_, s)| s).sum();
    let mean = parts.iter().map(|(rate, s)| rate * s).sum::<f64>() / open;
    let line = |thick: f64| {
        let left: f64 = parts
            .iter()
            .map(|(rate, s)| s * libm::exp(-rate * thick))
            .sum();
        -libm::log(left / open)
    };
    // Up to a share of e^-12.
    let step = 12.0 / (count - 1) as f64;
    let values = (0..count)
        .map(|i| {
            let wanted = step * i as f64;
            let (mut low, mut high) = (0.0, 4.0 * wanted / mean + 1e-3);
            for _ in 0..50 {
                let middle = 0.5 * (low + high);
                if line(middle) < wanted {
                    low = middle;
                } else {
                    high = middle;
                }
            }
            mean * 0.5 * (low + high)
        })
        .collect();
    (step, values)
}

/// A machine whose source and panel turn around a thing, and that shows what is inside.
pub struct Scanner {
    settings: ScannerSettings,
    xrays: Xrays,
    filter: (wgpu::ComputePipeline, wgpu::BindGroup),
    spread: (wgpu::ComputePipeline, wgpu::BindGroup),
    settings_buffer: wgpu::Buffer,
    angles: wgpu::Buffer,
    volume: wgpu::Buffer,
    curve: f64,
    done: u32,
}

impl Scanner {
    /// `spectrum` has the photons that fall on a pixel in the middle if nothing is in the way.
    ///
    /// # Errors
    ///
    /// If a setting makes no sense, the thing doesn't fit between the source and the panel, or the
    /// device has no room.
    pub fn new(
        gpu: &GpuContext,
        space: &Space,
        spectrum: &Spectrum,
        channel: &Channel,
        settings: ScannerSettings,
    ) -> Result<Self, RadiationError> {
        let wrong = |what| Err(RadiationError::Settings(what));
        if settings.pixels[0] > MOST_COLUMNS || settings.pixels[0] < 2 {
            return wrong("a scanner has 2 to 2048 columns of pixels");
        }
        let sizes = [settings.distances, settings.panel, [settings.cell; 2]];
        if !sizes
            .as_flattened()
            .iter()
            .all(|v| *v > 0.0 && v.is_finite())
            || settings.cells.contains(&0)
            || settings.turn == 0
        {
            return wrong("a scanner needs distances, a panel, cells and views");
        }
        if settings.distances[0] <= 0.75 * settings.cell * f64::from(settings.cells[0]) {
            return wrong("the source would be in the volume");
        }
        gpu.require_limits(&settings.required_limits())?;
        let xrays = Xrays::new(
            gpu,
            space,
            spectrum,
            std::slice::from_ref(channel),
            XraySettings {
                pixels: settings.pixels,
                views: settings.views,
                samples: settings.samples,
                spot: settings.spot,
                noise: settings.noise,
                seed: settings.seed,
            },
        )?;
        let cells = settings.cells.iter().product();
        let columns = settings.pixels[0] as usize;
        // Pixels are as wide as they look at the axis.
        let shrunk = settings.distances[0] / (settings.distances[0] + settings.distances[1]);
        let pixel = settings.panel[0] * shrunk / columns as f64;
        let mut words: Vec<f32> = settings
            .kernel
            .values(columns)
            .iter()
            // Half, because each line is seen from both of its ends.
            .map(|v| (0.5 * v / pixel) as f32)
            .collect();
        let (step, curve) = water_curve(spectrum, channel, CURVE);
        words.extend(curve.iter().map(|v| *v as f32));

        let settings_buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scanner settings"),
            size: size_of::<GpuSettings>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let tables = gpu.storage_buffer("scanner tables", words.len() as u32);
        let filtered = gpu.storage_buffer(
            "filtered rows",
            settings.pixels[0] * settings.pixels[1] * settings.views,
        );
        let angles = gpu.storage_buffer("scanner angles", 4 * settings.views);
        let volume = gpu.storage_buffer("scanned volume", cells);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        gpu.record_write(&mut encoder, &tables, &words);
        gpu.queue.submit(Some(encoder.finish()));

        let source = include_str!("shaders/ct.wgsl");
        let filter = gpu.compute_pipeline(source, "filter_rows");
        let spread = gpu.compute_pipeline(source, "spread_back");
        let filter_group = gpu.bind_group(
            &filter,
            &[
                (0, &settings_buffer),
                (1, xrays.picture()),
                (2, &tables),
                (3, &filtered),
            ],
        );
        let spread_group = gpu.bind_group(
            &spread,
            &[
                (0, &settings_buffer),
                (3, &filtered),
                (4, &angles),
                (5, &volume),
            ],
        );
        Ok(Self {
            xrays,
            filter: (filter, filter_group),
            spread: (spread, spread_group),
            settings_buffer,
            angles,
            volume,
            curve: if settings.water { 1.0 / step } else { 0.0 },
            done: 0,
            settings,
        })
    }

    /// Begin a new scan.
    pub fn restart(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.done = 0;
        encoder.clear_buffer(&self.volume, 0, None);
    }

    /// The angle of a view \[rad\].
    pub fn angle(&self, view: u32) -> f64 {
        TAU * f64::from(view) / f64::from(self.settings.turn)
    }

    /// Where the source and the panel are for a view.
    pub fn view(&self, view: u32) -> View {
        View::around(
            self.angle(view),
            self.settings.distances,
            self.settings.panel,
        )
    }

    /// Record the next pictures, up to `most` and [`ScannerSettings::views`], and add them to the
    /// volume. Says how many they are: 0 after a full turn.
    pub fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        most: u32,
    ) -> u32 {
        let settings = &self.settings;
        let count = most.min(settings.views).min(settings.turn - self.done);
        if count == 0 {
            return 0;
        }
        let views: Vec<View> = (self.done..self.done + count)
            .map(|i| self.view(i))
            .collect();
        self.xrays.encode(gpu, encoder, &views, self.done);
        let shrunk = settings.distances[0] / (settings.distances[0] + settings.distances[1]);
        let corner: [f64; 3] =
            std::array::from_fn(|i| -0.5 * f64::from(settings.cells[i] - 1) * settings.cell);
        gpu.record_write(
            encoder,
            &self.settings_buffer,
            &[GpuSettings {
                cells: settings.cells,
                views: count,
                corner: corner.map(|v| v as f32),
                cell: settings.cell as f32,
                pixels: settings.pixels,
                pixel: [0, 1]
                    .map(|i| (settings.panel[i] * shrunk / f64::from(settings.pixels[i])) as f32),
                source: settings.distances[0] as f32,
                share: (TAU / f64::from(settings.turn)) as f32,
                channels: 1,
                channel: 0,
                curve: self.curve as f32,
                _pad: [0; 7],
            }],
        );
        let angles: Vec<[f32; 4]> = (self.done..self.done + count)
            .map(|i| {
                let (sin, cos) = libm::sincos(self.angle(i));
                [cos as f32, sin as f32, 0.0, 0.0]
            })
            .collect();
        gpu.record_write(encoder, &self.angles, &angles);
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.filter.0);
            pass.set_bind_group(0, &self.filter.1, &[]);
            pass.dispatch_workgroups(settings.pixels[1], count, 1);
        }
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.spread.0);
        pass.set_bind_group(0, &self.spread.1, &[]);
        let [x, y, z] = settings.cells.map(|v| v.div_ceil(4));
        pass.dispatch_workgroups(x, y, z);
        drop(pass);
        self.done += count;
        count
    }

    /// How many pictures the volume is made of.
    pub fn done(&self) -> u32 {
        self.done
    }

    pub fn settings(&self) -> &ScannerSettings {
        &self.settings
    }

    /// The last pictures.
    pub fn xrays(&mut self) -> &mut Xrays {
        &mut self.xrays
    }

    /// What a metre stops \[1/m\] in each cell. x goes fastest, and z slowest.
    pub fn volume(&self) -> &wgpu::Buffer {
        &self.volume
    }
}
