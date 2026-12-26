//! The wave of one photon behind slits, gratings, lenses and discs, and the dots that photons make on
//! a screen one after the other.

use std::fmt::Write as _;

use anyhow::{Context, Result};
use egui::Color32;
use ferron_core::Rng;
use ferron_core::glam::Vec3;
use ferron_gpu::GpuContext;
use ferron_quantum::{Complex, Photon, PhotonSettings, Plate, Screen};
use ferron_view::camera::{Camera, Picture};
use ferron_view::waves::{Sheet, WaveBuffers, WaveRenderer, WaveStyle};

use super::{Choices, Fact, KNOWN, MEASURED, Mark, NIGHT, Plot, Stage, Tool, Touch};
use crate::studio::simulation::{Canvas, Target};

/// Steps in a second.
const STEPS: f64 = 120.0;
/// With more photons in a second than this, there is no time to see each one come.
const SINGLE: f64 = 4.0;
/// How long a photon is, in wavelengths.
const LENGTH: f64 = 4.0;
/// How far from the middle the screen reaches.
const WIDE: f64 = 31.0;
/// How many dots the strip beside a flat world shows.
const DOTS: usize = 6000;
/// Bars of the plot.
const BINS: usize = 124;

/// What the plate is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Form {
    Slits,
    Grating,
    Lens,
    Spot,
}

/// A number about the light, worked out once for each plate.
struct Known {
    name: &'static str,
    measured: String,
    formula: String,
}

/// A plate with light behind it, and a screen.
pub struct Behind {
    form: Form,
    /// For a photon that comes; the same without a length is for steady light.
    settings: PhotonSettings,
    now: Choices,
    /// Where the user covered the plate or opened it.
    painted: Vec<Option<bool>>,
    /// Whether the plate isn't what the choices say.
    stale: bool,
    values: Vec<[Complex; 2]>,
    plate: Plate,
    screen: Screen,
    knowns: Vec<Known>,
    /// For the bins, the chances if a mark tells everything, and what is added if it tells nothing.
    stripes: [Vec<f64>; 2],
    paths: Vec<Vec<Vec3>>,
    /// On the GPU: for a photon that comes, or for steady light.
    light: Option<Photon>,
    ground: Option<wgpu::Buffer>,
    renderer: WaveRenderer,
    format: wgpu::TextureFormat,
    rng: Rng,
    steps: u64,
    /// Photons in a second.
    rate: f64,
    owed: f64,
    /// When the photon that comes will be on the screen, in periods, and where.
    flight: Option<(f64, [f64; 2])>,
    /// The time for it, in periods since its middle was at the plate.
    time: f64,
    count: u64,
    /// The last dots: where on the screen, and a random place across the strip.
    dots: Vec<[f32; 3]>,
    next: usize,
    bins: Vec<u64>,
    /// For the screen in space, how many photons came to each cell.
    hits: Vec<f32>,
    sheets: [Vec<[f32; 4]>; 2],
}

pub fn slits(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    Behind::boxed(gpu, now, Form::Slits, false)
}

pub fn deep_slits(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    Behind::boxed(gpu, now, Form::Slits, true)
}

pub fn grating(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    Behind::boxed(gpu, now, Form::Grating, false)
}

pub fn lens(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    Behind::boxed(gpu, now, Form::Lens, false)
}

pub fn spot(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    Behind::boxed(gpu, now, Form::Spot, true)
}

/// How solid each cell of a flat world is, for a [`WaveRenderer`].
pub fn ground_buffer(gpu: &GpuContext, ground: &[f32]) -> wgpu::Buffer {
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ground"),
        size: size_of_val(ground) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    gpu.record_write(&mut encoder, &buffer, ground);
    gpu.queue.submit(Some(encoder.finish()));
    buffer
}

fn open(yes: bool) -> Complex {
    f64::from(u8::from(yes)).into()
}

impl Behind {
    fn boxed(gpu: &GpuContext, now: &Choices, form: Form, deep: bool) -> Result<Box<dyn Stage>> {
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        // The grid is twice as wide as what shows.
        let (size, wide) = if deep {
            ([now.cells / 2, now.cells, now.cells], 64.0)
        } else {
            ([now.cells / 2, now.cells, 1], 128.0)
        };
        let settings = PhotonSettings {
            before: if deep { 8.0 } else { 12.0 },
            length: Some(LENGTH),
            beam: match form {
                Form::Slits if deep => 9.0,
                Form::Spot => 12.0,
                Form::Slits => 26.0,
                // As wide as it gets, which is what the formulas are for.
                _ => f64::INFINITY,
            },
            ..PhotonSettings::new(size, wide / f64::from(now.cells))
        };
        let values = settings.plate(|_| [Complex::ZERO; 2]);
        let plate = Plate::new(settings.clone(), &values)?;
        let cells = settings.plate_cells();
        let mut behind = Self {
            form,
            screen: Screen::from_chances([1, 1], 1.0, &[1.0]),
            settings,
            now: *now,
            painted: vec![None; cells],
            stale: true,
            values,
            plate,
            knowns: vec![],
            stripes: [vec![], vec![]],
            paths: vec![],
            light: None,
            ground: None,
            renderer: WaveRenderer::new(gpu, format),
            format,
            rng: Rng::new(now.seed.into(), 15),
            steps: 0,
            rate: f64::from(now.knobs[0]),
            owed: 0.0,
            flight: None,
            time: 0.0,
            count: 0,
            dots: vec![],
            next: 0,
            bins: vec![0; BINS],
            hits: vec![0.0; if deep { cells } else { 0 }],
            sheets: [vec![], vec![]],
        };
        behind.renew(gpu)?;
        Ok(Box::new(behind))
    }

    fn deep(&self) -> bool {
        self.settings.size[2] > 1
    }

    /// Whether the plate and the screen in space have this cell.
    fn shows(&self, cell: usize) -> bool {
        let high = self.settings.size[1] as usize;
        let y = self.settings.along(1, cell % high);
        let z = self.settings.along(2, cell / high);
        y.abs() < 0.5 * WIDE && z.abs() < 0.5 * WIDE
    }

    /// How far behind the plate the screen is: where the grid ends.
    fn far(&self) -> f64 {
        f64::from(self.settings.size[0]) * self.settings.spacing - self.settings.before
    }

    /// How much light goes through a place of the plate, as factors for its first and second part.
    fn through(&self, [y, z]: [f64; 2]) -> [Complex; 2] {
        let knob = |i: usize| f64::from(self.now.knobs[i]);
        let none = Complex::ZERO;
        match self.form {
            Form::Slits => {
                let count = [2, 1, 5][self.now.pick];
                let [apart, width] = [knob(1), knob(2)];
                let place = y / apart + 0.5 * f64::from(count - 1);
                let near = place.round();
                let inside = near >= 0.0
                    && near < f64::from(count)
                    && (place - near).abs() * apart < 0.5 * width
                    && z.abs() < 7.0;
                if near.rem_euclid(2.0) == 0.0 {
                    [open(inside), none]
                } else {
                    [none, open(inside)]
                }
            }
            Form::Grating => {
                let apart = knob(1);
                let within = y.abs() < 20.0;
                let up = (y / apart).rem_euclid(1.0) < 0.5;
                if self.now.pick == 0 {
                    [open(within && up), none]
                } else {
                    // Ridges of glass that hold light back by half a period.
                    let sign = if up { -1.0 } else { 1.0 };
                    [open(within) * sign, none]
                }
            }
            Form::Lens => {
                let [width, focus] = [knob(1), knob(2)];
                // How much longer the way to the focus is than from the middle.
                let longer = libm::hypot(focus, y) - focus;
                let within = open(y.abs() < 0.5 * width);
                if self.now.pick == 0 {
                    [
                        within * Complex::turned(1.0, -std::f64::consts::TAU * longer),
                        none,
                    ]
                } else {
                    [within * open((longer + 0.25).rem_euclid(1.0) < 0.5), none]
                }
            }
            Form::Spot => {
                let radius = knob(1);
                // The middle of a cell, so that the axis has one.
                let middle = 0.5 * self.settings.spacing;
                let far = libm::hypot(y - middle, z - middle);
                let clear = match self.now.pick {
                    0 => far > radius,
                    1 => far < radius,
                    _ => far < radius && far > 0.6 * radius,
                };
                [open(clear), none]
            }
        }
    }

    /// Work out the light for the plate as it is now, and begin to count again.
    fn renew(&mut self, gpu: &GpuContext) -> Result<()> {
        self.stale = false;
        let tells = if self.form == Form::Slits {
            0.01 * f64::from(self.now.knobs[3])
        } else {
            0.0
        };
        self.settings.overlap = libm::sqrt((1.0 - tells * tells).max(0.0));
        let mut values = self.settings.plate(|at| self.through(at));
        for (value, painted) in values.iter_mut().zip(&self.painted) {
            if let Some(clear) = painted {
                *value = [open(*clear), Complex::ZERO];
            }
        }
        self.values = values;
        let mut settings = self.settings.clone();
        if self.rate > SINGLE {
            settings.length = None;
        }
        let single = settings.length.is_some();
        self.plate = Plate::new(settings, &self.values)?;

        let chances = self.chances(&self.plate);
        let size = [self.settings.size[1], self.settings.size[2]].map(|n| n as usize);
        self.screen = Screen::from_chances(size, self.settings.spacing, &chances);
        self.knowns = self.measure();
        // What a mark that tells everything leaves, and what comes on top without one.
        self.stripes = [vec![], vec![]];
        if self.form == Form::Slits && self.now.pick == 0 {
            let [plain, all] = [0.0, 1.0].map(|overlap| {
                let settings = PhotonSettings {
                    overlap,
                    ..self.plate.settings().clone()
                };
                let plate = Plate::new(settings, &self.values)?;
                Ok::<_, anyhow::Error>(self.expected(&self.chances(&plate)))
            });
            let [plain, mut stripes] = [plain?, all?];
            for (stripes, plain) in stripes.iter_mut().zip(&plain) {
                *stripes -= plain;
            }
            self.stripes = [plain, stripes];
        }

        let same = self.light.as_ref();
        if same.is_some_and(|light| light.settings().length.is_some() == single) {
            if let Some(light) = &mut self.light {
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                light.set_plate(gpu, &mut encoder, &self.plate);
                gpu.queue.submit(Some(encoder.finish()));
            }
        } else {
            let light = Photon::new(gpu, &self.plate).context("set up the light")?;
            self.light = Some(light);
        }
        if self.deep() {
            self.sheets[0] = self
                .values
                .iter()
                .enumerate()
                .map(|(cell, [a, b])| {
                    if !self.shows(cell) {
                        return [0.0; 4];
                    }
                    let shut = (1.0 - a.power() - b.power()).clamp(0.0, 1.0) as f32;
                    [0.07 * shut, 0.08 * shut, 0.10 * shut, 0.96 * shut]
                })
                .collect();
        } else {
            self.draw_plate(gpu);
            self.paths = self.mean_paths();
        }
        self.forget();
        Ok(())
    }

    /// The chance for a dot in each cell of the screen, as a sum over all colours.
    fn chances(&self, plate: &Plate) -> Vec<f64> {
        let mut chances = vec![0.0; self.settings.plate_cells()];
        for [colour, weight] in plate.colours() {
            for (sum, flow) in chances.iter_mut().zip(plate.flow(self.far(), colour)) {
                *sum += weight * flow.max(0.0);
            }
        }
        let high = self.settings.size[1] as usize;
        let wide = if self.deep() { 0.5 * WIDE } else { WIDE };
        for (cell, chance) in chances.iter_mut().enumerate() {
            let y = self.settings.along(1, cell % high);
            let z = self.settings.along(2, cell / high);
            if y.abs() > wide || (self.deep() && z.abs() > wide) {
                *chance = 0.0;
            }
        }
        chances
    }

    fn forget(&mut self) {
        self.count = 0;
        self.dots.clear();
        self.next = 0;
        self.bins.fill(0);
        self.hits.fill(0.0);
        self.flight = None;
        self.owed = 0.0;
        self.rng = Rng::new(self.now.seed.into(), 15);
    }

    /// The plate as solid ground of a flat world.
    fn draw_plate(&mut self, gpu: &GpuContext) {
        let [long, high] = [
            self.settings.size[0] as usize,
            self.settings.size[1] as usize,
        ];
        let mut ground = vec![0.0f32; long * high];
        let mut fill = |y: usize, from: f64, to: f64, how: f32| {
            let cell = |x: f64| (x + self.settings.before) / self.settings.spacing;
            let [from, to] = [cell(from), cell(to)];
            for x in from.floor().max(0.0) as usize..(to.ceil() as usize).min(long) {
                let part = (to.min(x as f64 + 1.0) - from.max(x as f64)).clamp(0.0, 1.0);
                ground[y * long + x] += how * part as f32;
            }
        };
        let knob = |i: usize| f64::from(self.now.knobs[i]);
        for (cell, [a, b]) in self.values.iter().enumerate() {
            let y = self.settings.along(1, cell);
            fill(
                cell,
                -0.7,
                0.0,
                (1.0 - a.power() - b.power()).clamp(0.0, 1.0) as f32,
            );
            // Glass, as thick as looks right.
            let glass = match self.form {
                Form::Lens if self.now.pick == 0 && a.power() > 0.0 => {
                    let half = 2.0 * y / knob(1);
                    0.4 + 3.6 * (1.0 - half * half)
                }
                Form::Grating if self.now.pick == 1 && a.power() > 0.0 => {
                    if a.re < 0.0 {
                        1.4
                    } else {
                        0.7
                    }
                }
                _ => 0.0,
            };
            if glass > 0.0 {
                fill(cell, -glass, 0.0, 0.35);
            }
        }
        self.ground = Some(ground_buffer(gpu, &ground));
    }

    /// Numbers about the light that don't need any dots.
    fn measure(&self) -> Vec<Known> {
        let far = self.far();
        let high = self.settings.size[1] as usize;
        let mut knowns = vec![];
        let mut add = |name, measured: String, formula: String| {
            knowns.push(Known {
                name,
                measured,
                formula,
            });
        };
        let knob = |i: usize| f64::from(self.now.knobs[i]);
        // Only a plate that nobody painted on has formulas.
        let pure = self.painted.iter().all(Option::is_none);
        match self.form {
            Form::Grating if pure => {
                // The light behind it gives an image of itself without any lens (Talbot, 1836).
                let apart = knob(1);
                let turns = 1.0 - libm::sqrt(1.0 - 1.0 / (apart * apart));
                let distance = 1.0 / turns;
                // How strong stripes as wide as the lines are, in the middle.
                let stripes = |x: f64| -> f64 {
                    let [light, _] = self.plate.slice(1, x, 1.0);
                    let cells = 0..high;
                    cells
                        .map(|cell| (self.settings.along(1, cell) / apart, light[cell].power()))
                        .filter(|(place, _)| place.abs() < 2.0)
                        .map(|(place, power)| power * libm::sin(std::f64::consts::TAU * place))
                        .sum()
                };
                if distance < 1.05 * far && self.now.pick == 0 {
                    let first = distance * 0.8;
                    let step = distance * 0.4 / 60.0;
                    let all: Vec<f64> = (0..=60)
                        .map(|i| stripes(first + step * f64::from(i)))
                        .collect();
                    let best = (1..60).max_by(|a, b| all[*a].total_cmp(&all[*b]));
                    if let Some(i) = best {
                        // The top of the parabola through three points.
                        let [a, b, c] = [all[i - 1], all[i], all[i + 1]];
                        let off = 0.5 * (a - c) / (a - 2.0 * b + c);
                        add(
                            "Image of itself after (λ)",
                            format!("{:.1}", first + step * (i as f64 + off)),
                            format!("{distance:.1}"),
                        );
                    }
                }
            }
            Form::Lens if pure && (knob(2) - far).abs() < 0.5 => {
                // How wide the spot is where it is half as bright.
                let [light, _] = self.plate.slice(1, far, 1.0);
                let power = |cell: usize| light[cell].power();
                let top = (0..high).map(power).fold(0.0, f64::max);
                let above = (1..high).filter_map(|cell| {
                    let [a, b] = [power(cell - 1), power(cell)].map(|p| p - 0.5 * top);
                    (a * b < 0.0).then(|| {
                        self.settings.along(1, cell - 1) + self.settings.spacing * a / (a - b)
                    })
                });
                let edges: Vec<f64> = above.filter(|y| y.abs() < 6.0).collect();
                if let [first, .., last] = edges[..] {
                    let sin = libm::sin(libm::atan(0.5 * knob(1) / far));
                    add(
                        "Width of the spot (λ)",
                        format!("{:.2}", last - first),
                        format!("{:.2}", 0.442_95 / sin),
                    );
                }
            }
            Form::Spot if pure => {
                let [light, _] = self.plate.slice(1, far, 1.0);
                let middle = light[(high / 2) * high + high / 2].power();
                let edge = |radius: f64| {
                    let way = libm::hypot(far, radius);
                    // The beam is weaker out there.
                    let wide = self.settings.beam;
                    let strong = far / way * libm::exp(-radius * radius / (wide * wide));
                    Complex::turned(strong, std::f64::consts::TAU * way)
                };
                let radius = knob(1);
                let straight = Complex::turned(1.0, std::f64::consts::TAU * far);
                let expected = match self.now.pick {
                    0 => edge(radius),
                    1 => straight - edge(radius),
                    _ => edge(0.6 * radius) - edge(radius),
                };
                add(
                    "Brightness in the middle",
                    format!("{middle:.3}"),
                    format!("{:.3}", expected.power()),
                );
            }
            _ => {}
        }
        knowns
    }

    /// The mean paths up to the screen.
    fn mean_paths(&self) -> Vec<Vec<Vec3>> {
        let places: Vec<f64> = (0..160)
            .map(|i| 0.3 + (self.far() - 0.3) * f64::from(i) / 159.0)
            .collect();
        let paths = self.plate.mean_paths(&places, 48).into_iter();
        let point = |[x, y]: [f64; 2]| Vec3::new(x as f32, y as f32, 0.0);
        paths
            .map(|path| path.into_iter().map(point).collect())
            .collect()
    }

    /// One photon arrives.
    fn arrive(&mut self, [y, z]: [f64; 2]) {
        self.count += 1;
        let bin = |at: f64, from: f64, to: f64| ((at - from) / (to - from) * BINS as f64) as usize;
        let bin = if self.form == Form::Spot {
            let middle = 0.5 * self.settings.spacing;
            bin(libm::hypot(y - middle, z - middle), 0.0, 0.5 * WIDE)
        } else {
            bin(y, -WIDE, WIDE)
        };
        if let Some(count) = self.bins.get_mut(bin) {
            *count += 1;
        }
        if self.deep() {
            let [high, deep] = [self.settings.size[1], self.settings.size[2]].map(|n| n as i32);
            let cell =
                |at: f64, cells: i32| at / self.settings.spacing + 0.5 * f64::from(cells) - 0.5;
            let [y, z] = [cell(y, high), cell(z, deep)];
            // A soft dot.
            for j in -1..=2 {
                for i in -1..=2 {
                    let [a, b] = [y.floor() as i32 + i, z.floor() as i32 + j];
                    if (0..high).contains(&a) && (0..deep).contains(&b) {
                        let [u, v] = [f64::from(a) - y, f64::from(b) - z];
                        let much = libm::exp(-1.6 * (u * u + v * v));
                        self.hits[(b * high + a) as usize] += much as f32;
                    }
                }
            }
        } else {
            let dot = [y as f32, z as f32, self.rng.next_f32()];
            if self.dots.len() < DOTS {
                self.dots.push(dot);
            } else {
                self.dots[self.next] = dot;
                self.next = (self.next + 1) % DOTS;
            }
        }
    }

    fn step(&mut self) {
        self.steps += 1;
        if self.rate > SINGLE {
            self.owed += self.rate / STEPS;
            let due = self.owed as u32;
            self.owed -= f64::from(due);
            for _ in 0..due {
                let at = self.screen.draw(&mut self.rng);
                self.arrive(at);
            }
            return;
        }
        let first = -(self.settings.before + 2.5 * LENGTH);
        let Some((end, at)) = self.flight else {
            // Its place along the way is as random as its place across.
            let [u, v] = [self.rng.next_f32(), self.rng.next_f32()].map(f64::from);
            let bell = libm::sqrt(-2.0 * libm::log(1.0 - u)) * libm::cos(std::f64::consts::TAU * v);
            let end = self.far() + LENGTH * bell.clamp(-2.0, 2.0);
            self.flight = Some((end, self.screen.draw(&mut self.rng)));
            self.time = first;
            return;
        };
        let whole = self.far() + 2.0 * LENGTH - first;
        let before = self.time;
        self.time += whole * 1.12 * self.rate / STEPS;
        if before < end && self.time >= end {
            self.arrive(at);
        }
        if self.time > first + 1.12 * whole {
            self.flight = None;
        }
    }

    /// The chance for a dot in each bin of the plot, as many as there would be.
    fn expected(&self, chances: &[f64]) -> Vec<f64> {
        let high = self.settings.size[1] as usize;
        let mut bins = vec![0.0; BINS];
        let middle = 0.5 * self.settings.spacing;
        // Bins may be finer than cells, so each cell gives to several places.
        const FINE: usize = 4;
        for (cell, chance) in chances.iter().enumerate() {
            if *chance == 0.0 {
                continue;
            }
            let y = self.settings.along(1, cell % high);
            let z = self.settings.along(2, cell / high);
            for i in 0..FINE {
                let within =
                    |i: usize| ((i as f64 + 0.5) / FINE as f64 - 0.5) * self.settings.spacing;
                if self.form == Form::Spot {
                    for j in 0..FINE {
                        let far = libm::hypot(y + within(i) - middle, z + within(j) - middle);
                        let bin = (far / (0.5 * WIDE) * BINS as f64) as usize;
                        if let Some(sum) = bins.get_mut(bin) {
                            *sum += chance / (FINE * FINE) as f64;
                        }
                    }
                } else {
                    let bin = ((y + within(i) + WIDE) / (2.0 * WIDE) * BINS as f64) as usize;
                    if let Some(sum) = bins.get_mut(bin) {
                        *sum += chance / FINE as f64;
                    }
                }
            }
        }
        bins
    }

    /// Where a bin is, and by what to divide what is in it.
    fn bin(&self, bin: usize) -> [f64; 2] {
        let part = (bin as f64 + 0.5) / BINS as f64;
        if self.form == Form::Spot {
            let far = 0.5 * WIDE * part;
            [far, far * BINS as f64 / WIDE]
        } else {
            [2.0 * WIDE * (part - 0.5), 1.0]
        }
    }

    /// How clear the stripes of the dots are, from 0 to 1, with its error. Marks only change how much
    /// of the stripes there is, so this is the share that makes the dots likeliest.
    fn clear(&self) -> Option<[f64; 2]> {
        let [plain, stripes] = &self.stripes;
        if self.count < 20 || plain.is_empty() {
            return None;
        }
        let total = |bins: &[f64]| bins.iter().sum::<f64>();
        let whole = [total(plain), total(stripes)];
        let count = self.count as f64;
        // The slope of the logarithm of the chance, which only falls.
        let slope = |clear: f64| -> f64 {
            let parts = self.bins.iter().zip(plain).zip(stripes);
            let sum: f64 = parts
                .filter(|((count, _), _)| **count > 0)
                .map(|((count, a), b)| *count as f64 * b / (a + clear * b).max(1e-12))
                .sum();
            sum - count * whole[1] / (whole[0] + clear * whole[1])
        };
        let [mut low, mut high] = [0.0, 1.0];
        for _ in 0..30 {
            let middle = 0.5 * (low + high);
            if slope(middle) > 0.0 {
                low = middle;
            } else {
                high = middle;
            }
        }
        let clear = 0.5 * (low + high);
        // How much each dot tells about it.
        let parts = plain.iter().zip(stripes);
        let tells: f64 = parts
            .map(|(a, b)| b * b / (a + clear * b).max(1e-3 * a).max(1e-12))
            .sum();
        Some([clear, libm::sqrt(whole[0] / (count * tells))])
    }
}

impl Stage for Behind {
    fn step_time(&self) -> f64 {
        1.0 / STEPS
    }

    fn time(&self) -> f64 {
        self.steps as f64 / STEPS
    }

    fn tune(&mut self, _gpu: &GpuContext, now: &Choices) -> Result<()> {
        let rate = f64::from(now.knobs[0]);
        let other = self.now.knobs[1..] != now.knobs[1..] || self.now.pick != now.pick;
        self.stale |= other || (rate > SINGLE) != (self.rate > SINGLE);
        self.rate = rate;
        self.now = *now;
        Ok(())
    }

    fn touch(&mut self, touch: Touch, tool: Tool, _now: &Choices) {
        if touch.last {
            return;
        }
        let hand = touch.at;
        let at = if self.deep() {
            hand.at - hand.along * (hand.at.x / hand.along.x)
        } else {
            hand.at
        };
        if !at.is_finite() {
            return;
        }
        let high = self.settings.size[1] as usize;
        for cell in 0..self.painted.len() {
            let y = self.settings.along(1, cell % high) as f32 - at.y;
            let z = if self.deep() {
                self.settings.along(2, cell / high) as f32 - at.z
            } else {
                0.0
            };
            if y * y + z * z < 1.0 {
                let clear = Some(tool == Tool::Remove);
                self.stale |= self.painted[cell] != clear;
                self.painted[cell] = clear;
            }
        }
    }

    fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        steps: u32,
    ) -> Result<()> {
        if self.stale {
            self.renew(gpu)?;
        }
        for _ in 0..steps {
            self.step();
        }
        if let Some(light) = &mut self.light {
            light.encode(gpu, encoder, self.time);
        }
        Ok(())
    }

    fn draw(&mut self, target: Target<'_>, canvas: &Canvas, camera: &Camera, now: &Choices) {
        let Target {
            gpu,
            encoder,
            view,
            format,
            ..
        } = target;
        if format != self.format {
            self.renderer = WaveRenderer::new(gpu, format);
            self.format = format;
        }
        let Some(light) = &self.light else {
            return;
        };
        let single = self.rate <= SINGLE;
        // Once it made its dot, there is no light any more.
        let gone = single && self.flight.is_none_or(|(end, _)| self.time >= end);
        let bright = match self.form {
            _ if self.deep() => 4.0,
            Form::Lens => 0.6,
            _ => 2.2,
        };
        let style = WaveStyle {
            bright: if gone { 0.0 } else { bright * now.bright },
            density: 0.8,
            turn: if single {
                0.0
            } else {
                -0.5 * self.time() as f32
            },
            // In space, waves this short would mix all colours along a line of sight.
            carrier: if self.deep() { Vec3::X } else { Vec3::ZERO },
            // The front half is away, to look into it.
            cut: 0.0,
            ground: [0.12, 0.14, 0.18],
            lines: 0.0,
            background: NIGHT,
        };
        let wide = |axis: usize| f64::from(self.settings.size[axis]) * self.settings.spacing;
        let depth = if self.deep() { -0.5 * wide(2) } else { 0.0 };
        let corner = [-self.settings.before, -0.5 * wide(1), depth].map(|x| x as f32);
        let waves = WaveBuffers {
            values: light.light(),
            parts: 2,
            ground: self.ground.as_ref(),
            size: self.settings.size,
            spacing: self.settings.spacing as f32,
            corner: Vec3::from_array(corner),
        };
        let picture = Picture {
            view,
            width: canvas.width,
            height: canvas.height,
        };
        let size = [self.settings.size[1], self.settings.size[2]];
        if self.deep() {
            // Bright enough to see single dots, and not all white with very many.
            let most = self.hits.iter().copied().fold(0.0, f32::max);
            let half = 0.6 + 0.3 * most;
            self.sheets[1] = self
                .hits
                .iter()
                .enumerate()
                .map(|(cell, hits)| {
                    if !self.shows(cell) {
                        return [0.0; 4];
                    }
                    let shine = 1.3 * hits / (hits + half);
                    [
                        0.012 + 0.55 * shine,
                        0.016 + 0.85 * shine,
                        0.024 + shine,
                        0.75,
                    ]
                })
                .collect();
        }
        let sheets = [
            Sheet {
                x: 0.0,
                size,
                cells: &self.sheets[0],
            },
            Sheet {
                x: self.far() as f32 - 0.01,
                size,
                cells: &self.sheets[1],
            },
        ];
        let sheets = if self.deep() { &sheets[..] } else { &[] };
        self.renderer
            .encode(gpu, encoder, picture, camera, &style, waves, sheets);
    }

    fn facts(&self, now: &Choices) -> Vec<Fact> {
        let mut facts = vec![Fact::new("Photons on the screen", self.count.to_string())];
        if self.settings.beam.is_finite() {
            let passes = format!("{:.3}", self.plate.passes());
            facts.push(Fact::new("Light through the plate", passes));
        }
        if self.form == Form::Slits && now.pick == 0 {
            let tells = 0.01 * f64::from(now.knobs[3]);
            let formula = libm::sqrt((1.0 - tells * tells).max(0.0));
            match self.clear() {
                Some([clear, error]) => {
                    facts.push(Fact::known(
                        "Visibility V of the dots",
                        format!("{clear:.3} ±{error:.3}"),
                        format!("{formula:.3}"),
                    ));
                    let square = clear * clear + tells * tells;
                    facts.push(Fact::known(
                        "V² + D², D from the mark",
                        format!("{square:.3} ±{:.3}", 2.0 * clear * error),
                        "1",
                    ));
                }
                None => facts.push(Fact::new("Visibility V", "needs 20 dots")),
            }
        }
        for known in &self.knowns {
            facts.push(Fact::known(
                known.name,
                known.measured.clone(),
                known.formula.clone(),
            ));
        }
        facts
    }

    fn marks(&self, now: &Choices) -> Vec<Mark> {
        let white = Color32::from_rgb(226, 234, 246);
        let far = self.far() as f32;
        let mut marks = vec![];
        if self.deep() {
            return marks;
        }
        if now.on {
            for path in &self.paths {
                marks.push(Mark::Line(
                    path.clone(),
                    1.0,
                    Color32::from_white_alpha(120),
                ));
            }
        }
        let wide = WIDE as f32;
        for x in [far, far + 8.0] {
            let line = [-wide, wide].map(|y| Vec3::new(x, y, 0.0)).to_vec();
            marks.push(Mark::Line(line, 1.0, Color32::from_gray(90)));
        }
        let dots = self.dots.iter();
        marks.push(Mark::Dots(
            dots.map(|[y, _, across]| Vec3::new(far + 0.4 + 7.2 * across, *y, 0.0))
                .collect(),
            1.1,
            Color32::from_rgb(205, 232, 255),
        ));
        // How many came, beside how many should have.
        let expected = self.expected(self.screen.chances());
        let most = expected.iter().copied().fold(1e-12, f64::max);
        let place = |bin: usize, part: f64| {
            let [y, _] = self.bin(bin);
            Vec3::new(far + 9.0 + (12.0 * part / most) as f32, y as f32, 0.0)
        };
        let curve = |parts: &[f64]| (0..BINS).map(|i| place(i, parts[i])).collect();
        if self.count >= 200 {
            let of = self.count as f64;
            let counted: Vec<f64> = self.bins.iter().map(|count| *count as f64 / of).collect();
            marks.push(Mark::Line(curve(&counted), 1.0, MEASURED));
        }
        marks.push(Mark::Line(curve(&expected), 1.5, KNOWN));
        for (at, text) in [(4.0, "Screen"), (15.0, "Dots and chances")] {
            let below = Vec3::new(far + at, -wide - 1.8, 0.0);
            marks.push(Mark::Label(below, text.to_owned(), white));
        }
        marks
    }

    fn plots(&self, _now: &Choices) -> Vec<Plot> {
        let of = self.count.max(1) as f64;
        let line = |value: &dyn Fn(usize) -> f64| -> Vec<[f32; 2]> {
            (0..BINS)
                .map(|bin| {
                    let [at, by] = self.bin(bin);
                    [at as f32, (value(bin) / by) as f32]
                })
                .collect()
        };
        let expected = self.expected(self.screen.chances());
        let curve = line(&|bin| expected[bin]);
        let top = curve.iter().map(|[_, y]| *y).fold(0.0, f32::max);
        let title = if self.form == Form::Spot {
            "DOTS BY THE DISTANCE FROM THE MIDDLE, AND CHANCES"
        } else {
            "DOTS ALONG THE SCREEN, AND THEIR CHANCES"
        };
        vec![Plot {
            title: title.to_owned(),
            bars: (
                line(&|bin| self.bins[bin] as f64 / of),
                (self.bin(1)[0] - self.bin(0)[0]) as f32,
            ),
            curves: vec![(curve, KNOWN)],
            range: Some([0.0, 1.35 * top]),
            ..Plot::default()
        }]
    }

    fn dump(&self, out: &mut String) {
        let _ = writeln!(out, "photons: {}", self.count);
        let _ = writeln!(out, "bins: {:?}", self.bins);
        let _ = writeln!(out, "through the plate: {:.6}", self.plate.passes());
        let open = self.values.iter().map(|[a, b]| a.power() + b.power());
        let _ = writeln!(out, "open cells: {:.2}", open.sum::<f64>());
    }
}
