//! Waves of matter: an electron at a hill, in a bowl, around a proton, behind slits, at a crystal, and
//! next to a magnet that it never touches.

use std::f64::consts::{PI, SQRT_2, TAU};
use std::fmt::Write as _;

use anyhow::{Context, Result};
use egui::Color32;
use ferron_core::Rng;
use ferron_core::glam::Vec3;
use ferron_gpu::{GpuContext, Later};
use ferron_quantum::{
    Complex, Drive, Magnet, Splitting, Totals, Touch as Bump, Tube, Wave, WaveSettings, known,
    nuclei,
};
use ferron_view::camera::{Camera, Picture};
use ferron_view::waves::{WaveBuffers, WaveRenderer, WaveStyle};

use super::photon::ground_buffer;
use super::scenes::Unit;
use super::strip::{BINS, Strip};
use super::{Choices, Fact, KNOWN, MEASURED, Mark, NIGHT, Plot, Stage, Tool, Touch};
use crate::studio::simulation::{Canvas, Target};

/// What there is besides the electron.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Form {
    Hill,
    Bowl,
    Hydrogen,
    Slits,
    Coil,
    Crystal,
}

/// What a unit of the solver is.
#[derive(Debug, Clone, Copy)]
struct Units {
    /// In nanometres.
    length: f64,
    /// In electronvolts.
    energy: f64,
}

/// Units in which the electron, its charge and Planck's constant are 1.
const ATOMS: Units = Units {
    length: 0.052_917_7,
    energy: 27.2114,
};

/// The same for time.
pub const FEMTOSECONDS: Unit = Unit {
    name: "fs",
    size: 0.024_188_8,
    decimals: 2,
};

/// An electron in a dot of gallium arsenide, where it moves as if it had 0.067 of its mass. The
/// levels of the dot are 3 meV apart.
const DOT: Units = Units {
    length: 19.47,
    energy: 0.003,
};

pub const PICOSECONDS: Unit = Unit {
    name: "ps",
    size: 0.2194,
    decimals: 2,
};

/// How often the electron goes around in a tesla, by how often it goes back and forth in the dot.
const TURNS_PER_TESLA: f64 = 0.576;

/// Hydrogen's lowest two levels, in hartrees.
const FIRST_JUMP: f64 = 0.375;
/// How far light pulls the electron between them: `128 sqrt(2) / 243`.
const PULL: f64 = 0.744_936;
/// An atomic unit of a field, in volts for each nanometre.
const FIELD: f64 = 514.22;

/// Where the wall with the slits is, and how thick it is.
const WALL: [f64; 2] = [-43.0, 5.0];
/// Where the screen is. Behind it the grid takes the electron in.
const SCREEN: f64 = 141.0;
/// How far the screen goes to both sides.
const REACH: f64 = 62.0;
/// How fast it flies at the slits.
const SPEED: f64 = 1.1;
/// The surface of the crystal.
const SURFACE: f64 = 45.0;

/// Points of a curve over time.
const HISTORY: usize = 600;

/// An electron on a grid, with what was measured on it.
pub struct Matter {
    form: Form,
    units: Units,
    wave: Wave,
    now: Choices,
    potential: Vec<f64>,
    ground: Option<wgpu::Buffer>,
    /// The highest chance by volume at the start.
    strongest: f64,
    renderer: WaveRenderer,
    format: wgpu::TextureFormat,
    rng: Rng,
    /// Time before this electron.
    before: f64,
    /// Electrons before it.
    earlier: u32,
    sums: Later<f32>,
    /// When the sums and the chances were copied.
    copied: [f64; 2],
    totals: Option<Totals>,
    first: Option<Totals>,
    field: Later<[f32; 2]>,
    caught: Later<f32>,
    /// What arrived first of these two.
    half: Option<Vec<[f32; 2]>>,
    seen: Seen,
    /// The same for the electron before.
    last: Option<Seen>,
    /// Whether the user has disturbed this one, or the one before.
    touched: [bool; 2],
    /// Time, what was measured, and what it should be.
    history: Vec<[f64; 3]>,
    /// Where a ball would be that follows Newton, and how fast it is.
    ball: [f64; 4],
    /// The same when the sums were copied, and for those that have come back.
    ball_copied: [f64; 4],
    /// How fast a magnetic field turned it.
    turned: f64,
    ball_then: [f64; 4],
    held: Option<Bump>,
    strip: Option<Strip>,
    /// Which way the mean place of hydrogen is off at the start.
    side: f64,
    /// The chance by volume at the outermost skin of hydrogen, or 0.
    skin: f32,
    /// Looks at the crystal so far, of which only some are worth the work.
    looks: u32,
    /// For each electron that this wave stands for, the chance at which it is found.
    waiting: Vec<f64>,
    sent: u64,
    /// The flux that this electron feels, by the one that turns a phase around once.
    flux: f64,
}

/// What the chances in all cells say.
#[derive(Debug, Clone, Default, PartialEq)]
struct Seen {
    /// The chance that it got through, or that it is still close to the hill.
    through: f64,
    near: f64,
    /// The chance for each part of the screen, or for each direction.
    parts: Vec<f64>,
    /// The chance that any end of the grid has taken it in.
    gone: f64,
    /// The highest chance to be inside of the coil.
    inside: f64,
}

pub fn hill(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    Matter::boxed(gpu, now, Form::Hill, false)
}

pub fn bowl(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    Matter::boxed(gpu, now, Form::Bowl, false)
}

pub fn deep_bowl(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    Matter::boxed(gpu, now, Form::Bowl, true)
}

pub fn hydrogen(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    Matter::boxed(gpu, now, Form::Hydrogen, true)
}

pub fn slits(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    Matter::boxed(gpu, now, Form::Slits, false)
}

pub fn coil(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    Matter::boxed(gpu, now, Form::Coil, false)
}

pub fn crystal(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    Matter::boxed(gpu, now, Form::Crystal, false)
}

/// A bell curve that moves. `wide` is a standard deviation of the chance along each axis.
fn packet(at: [f64; 3], wide: [f64; 3], momentum: [f64; 3], place: [f64; 3]) -> Complex {
    let mut size = 1.0;
    let mut turn = 0.0;
    for axis in 0..3 {
        let off = (place[axis] - at[axis]) / wide[axis];
        size *= libm::exp(-0.25 * off * off);
        turn += momentum[axis] * place[axis];
    }
    Complex::turned(size, turn)
}

/// How much further it is from one slit than from the other, in wavelengths.
fn further(y: f64, apart: f64) -> f64 {
    let far = SCREEN - WALL[0];
    let way = |side: f64| libm::hypot(far, y + 0.5 * side * apart);
    (way(1.0) - way(-1.0)) * SPEED / TAU
}

impl Matter {
    fn boxed(gpu: &GpuContext, now: &Choices, form: Form, deep: bool) -> Result<Box<dyn Stage>> {
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let settings = Self::settings(form, deep, now);
        let potential = Self::potential(&settings, form, now);
        let start = Self::start(&settings, form, now, 0.0);
        let strongest = Self::strongest(&settings, &start);
        let skin = if form == Form::Hydrogen {
            Self::around(&settings, &start, 0.85) as f32
        } else {
            0.0
        };
        let mut wave = Wave::new(gpu, settings, &start, &potential).context("set up the wave")?;
        wave.set_magnet(0.0);
        if form == Form::Hydrogen && now.pick == 3 {
            wave.set_drive(gpu, Some(Self::light(now)));
        }
        let mut matter = Self {
            form,
            units: if form == Form::Bowl { DOT } else { ATOMS },
            wave,
            now: *now,
            potential,
            ground: None,
            strongest,
            renderer: WaveRenderer::new(gpu, format),
            format,
            rng: Rng::new(now.seed.into(), 16),
            before: 0.0,
            earlier: 0,
            sums: Later::new(),
            copied: [0.0; 2],
            totals: None,
            first: None,
            field: Later::new(),
            caught: Later::new(),
            half: None,
            seen: Seen::default(),
            last: None,
            touched: [false; 2],
            history: vec![],
            ball: [0.0; 4],
            ball_copied: [0.0; 4],
            turned: 0.0,
            ball_then: [0.0; 4],
            held: None,
            strip: matches!(form, Form::Slits | Form::Coil).then(|| Strip::new([-REACH, REACH])),
            side: 1.0,
            skin,
            looks: 0,
            waiting: vec![],
            sent: 0,
            flux: 0.0,
        };
        if !deep {
            matter.ground = Some(ground_buffer(gpu, &matter.solid()));
        }
        matter.next(gpu, true)?;
        Ok(Box::new(matter))
    }

    /// The grid.
    fn settings(form: Form, deep: bool, now: &Choices) -> WaveSettings {
        let cells = now.cells;
        let (size, long) = match (form, deep) {
            (Form::Hill, _) => ([cells, cells / 2, 1], 256.0),
            (Form::Bowl, false) => ([cells, cells, 1], 16.0),
            (Form::Bowl, true) => ([cells; 3], 14.0),
            (Form::Hydrogen, _) => ([cells; 3], 64.0),
            (Form::Slits | Form::Coil, _) => ([cells, cells / 2, 1], 330.0),
            (Form::Crystal, _) => ([cells, cells, 1], 320.0),
        };
        let mut settings = WaveSettings::new(size, long / f64::from(cells));
        settings.splitting = match form {
            Form::Hill => Splitting::Chin,
            _ => Splitting::Strang,
        };
        // Short enough for the shortest waves, and for what each scene needs.
        let shortest = settings.highest_energy() * settings.axes() as f64;
        let most = if form == Form::Bowl { 0.01 } else { 0.25 };
        settings.time_step = (2.4 / shortest * f64::from(settings.splitting.motions())).min(most);
        match form {
            Form::Hill => settings.margins = [[24.0; 2], [16.0; 2], [0.0; 2]],
            Form::Slits | Form::Coil => settings.margins = [[24.0; 2], [20.0; 2], [0.0; 2]],
            Form::Crystal => settings.margins = [[24.0; 2], [24.0; 2], [0.0; 2]],
            Form::Bowl | Form::Hydrogen => {}
        }
        match form {
            // Both have a strength of 1 here, and `Wave::set_magnet` multiplies it.
            Form::Bowl => settings.magnet.field = [0.0, 0.0, 1.0],
            Form::Coil => {
                settings.magnet = Magnet {
                    tubes: vec![Tube {
                        at: [WALL[0] + 14.0, 0.0],
                        radius: 1.2,
                        flux: TAU,
                    }],
                    ..Magnet::default()
                }
            }
            _ => {}
        }
        settings
    }

    /// What pushes and pulls the electron.
    fn potential(settings: &WaveSettings, form: Form, now: &Choices) -> Vec<f64> {
        let knob = |i: usize| f64::from(now.knobs[i]);
        // Walls have edges as soft as a cell, so that they are the same on every grid.
        let soft = |inside: f64| 0.5 * (1.0 + libm::tanh(inside / settings.spacing.max(0.5)));
        match form {
            Form::Hill => {
                let [height, width] = [knob(1) / ATOMS.energy, knob(2) / ATOMS.length];
                settings.sample(|[x, _, _]| {
                    let cosh = libm::cosh((x / width).clamp(-300.0, 300.0));
                    height / (cosh * cosh)
                })
            }
            Form::Bowl => {
                let stretch = knob(1);
                settings.sample(|[x, y, z]| 0.5 * (x * x + stretch * stretch * y * y + z * z))
            }
            Form::Hydrogen => nuclei(settings, &[(1.0, [0; 3])]),
            Form::Slits | Form::Coil => {
                let [apart, width] = [knob(1), knob(2)].map(|x| x / ATOMS.length);
                settings.sample(|[x, y, _]| {
                    let wall = soft(0.5 * WALL[1] - (x - WALL[0]).abs());
                    let slit = |side: f64| soft(0.5 * width - (y - side * 0.5 * apart).abs());
                    let mut solid = wall * (1.0 - slit(-1.0)) * (1.0 - slit(1.0));
                    if form == Form::Coil {
                        // Around the coil, in the shadow of the wall.
                        let around = libm::hypot(x - WALL[0] - 14.0, y);
                        solid = solid.max(soft(7.0 - around));
                    }
                    4.0 * solid
                })
            }
            Form::Crystal => {
                let mut potential = vec![0.0; settings.cells()];
                let [wide, high, _] = settings.size.map(|n| n as usize);
                let cell = |at: f64, cells: usize| at / settings.spacing + 0.5 * cells as f64 - 0.5;
                let depth = knob(3) / ATOMS.energy;
                for [x, y] in Self::atoms(now) {
                    let [i, j] = [cell(x, wide), cell(y, high)];
                    let reach = (6.0 / settings.spacing).ceil();
                    let near = |at: f64, cells: usize| {
                        let last = (at + reach).clamp(0.0, cells as f64) as usize;
                        (at - reach).max(0.0) as usize..last
                    };
                    for row in near(j, high) {
                        for column in near(i, wide) {
                            let u = settings.along(0, column) - x;
                            let v = settings.along(1, row) - y;
                            potential[row * wide + column] -=
                                depth * libm::exp(-(u * u + v * v) / (2.0 * 1.3 * 1.3));
                        }
                    }
                }
                potential
            }
        }
    }

    /// Where the atoms of the crystal are.
    fn atoms(now: &Choices) -> Vec<[f64; 2]> {
        let apart = f64::from(now.knobs[1]) / ATOMS.length;
        let (sin, cos) = libm::sincos(f64::from(now.knobs[2]).to_radians());
        let along = (64.0 / apart) as i32;
        let mut atoms = vec![];
        for layer in 0..9 {
            for i in -along..=along {
                let t = (f64::from(i) + if layer % 2 == 1 { 0.5 } else { 0.0 }) * apart;
                let n = f64::from(layer) * 0.8 * apart;
                atoms.push([SURFACE + n * cos - t * sin, n * sin + t * cos]);
            }
        }
        atoms
    }

    /// The directions in which the crystal sends waves back that all rows agree on, as angles from
    /// the way back.
    fn directions(now: &Choices) -> Vec<(i32, f64)> {
        let apart = f64::from(now.knobs[1]) / ATOMS.length;
        let wave = libm::sqrt(2.0 * f64::from(now.knobs[0]) / ATOMS.energy);
        let (sin, cos) = libm::sincos(f64::from(now.knobs[2]).to_radians());
        let straight = -wave * sin;
        let orders = (-6_i32..=6).filter_map(|order| {
            let along = straight + f64::from(order) * TAU / apart;
            let left = wave * wave - along * along;
            // Out of the surface, and along it.
            (left > 0.0).then(|| {
                let out = libm::sqrt(left);
                let x = -out * cos - along * sin;
                let y = -out * sin + along * cos;
                (order, libm::atan2(y, -x))
            })
        });
        orders.collect()
    }

    /// Whether the electron starts in two halves.
    fn halves(form: Form, deep: bool, now: &Choices) -> bool {
        // They come first in space.
        form == Form::Bowl && now.pick == usize::from(!deep)
    }

    /// The wave at the start.
    fn start(settings: &WaveSettings, form: Form, now: &Choices, flux: f64) -> Vec<[f32; 2]> {
        let knob = |i: usize| f64::from(now.knobs[i]);
        let half = libm::sqrt(0.5);
        let deep = settings.size[2] > 1;
        let state = |at: [f64; 3]| -> Complex {
            match form {
                Form::Hill => {
                    let speed = libm::sqrt(2.0 * knob(0) / ATOMS.energy);
                    packet([-62.0, 0.0, 0.0], [11.0, 13.0, 1.0], [speed, 0.0, 0.0], at)
                }
                Form::Bowl => {
                    let far = knob(0) / DOT.length;
                    let push = if deep { 0.6 * far } else { 0.0 };
                    let one = |side: f64, wide: f64| {
                        let wide = [wide, wide, if deep { wide } else { 1.0 }];
                        packet([side * far, 0.0, 0.0], wide, [0.0, side * push, 0.0], at)
                    };
                    if Self::halves(form, deep, now) {
                        one(1.0, half) + one(-1.0, half)
                    } else if now.pick == 2 {
                        one(1.0, 0.5 * half)
                    } else {
                        one(1.0, half)
                    }
                }
                Form::Hydrogen => {
                    let state = |n, l, m| known::hydrogen(n, l, m, [at[0], at[2], at[1]]);
                    match now.pick {
                        0 => state(1, 0, 0) + state(2, 1, 0),
                        1 => state(2, 0, 0) + state(3, 1, 0),
                        2 => state(2, 1, 1) + state(3, 2, 2),
                        _ => state(1, 0, 0),
                    }
                }
                Form::Slits | Form::Coil => {
                    let wave = packet([-98.0, 0.0, 0.0], [12.0, 24.0, 1.0], [SPEED, 0.0, 0.0], at);
                    // What the vector potential of the coil does to a wave that hasn't come close.
                    let around = libm::atan2(-at[1], WALL[0] + 14.0 - at[0]);
                    wave * Complex::turned(1.0, flux * around)
                }
                Form::Crystal => {
                    let speed = libm::sqrt(2.0 * knob(0) / ATOMS.energy);
                    packet([-85.0, 0.0, 0.0], [12.0, 18.0, 1.0], [speed, 0.0, 0.0], at)
                }
            }
        };
        let values = settings.sample(state).into_iter();
        values.map(|c| [c.re as f32, c.im as f32]).collect()
    }

    /// The highest chance by volume of a wave that is there for sure.
    fn strongest(settings: &WaveSettings, field: &[[f32; 2]]) -> f64 {
        let powers = || field.iter().map(|[a, b]| f64::from(a * a + b * b));
        powers().fold(0.0, f64::max) / (powers().sum::<f64>() * settings.volume())
    }

    /// The chance by volume at the skin around the best places that hold this share of a wave.
    fn around(settings: &WaveSettings, field: &[[f32; 2]], share: f64) -> f64 {
        const PARTS: usize = 4000;
        // By the logarithm of the chance, from a millionth of the highest on.
        let strongest = Self::strongest(settings, field);
        let mut held = vec![0.0; PARTS];
        let powers = || field.iter().map(|[a, b]| f64::from(a * a + b * b));
        let all = powers().sum::<f64>();
        for power in powers() {
            let chance = power / (all * settings.volume());
            let deep = -libm::log10((chance / strongest).max(1e-30)) / 6.0;
            if let Some(part) = held.get_mut((deep.max(0.0) * PARTS as f64) as usize) {
                *part += power / all;
            }
        }
        let mut sum = 0.0;
        let outside = held.iter().position(|part| {
            sum += part;
            sum > share
        });
        let deep = outside.unwrap_or(PARTS) as f64 / PARTS as f64;
        strongest * libm::pow(10.0, -6.0 * deep)
    }

    /// The light that lifts the electron of hydrogen.
    fn light(now: &Choices) -> Drive {
        Drive {
            along: [0.0, 1.0, 0.0],
            force: f64::from(now.knobs[0]) / FIELD,
            frequency: FIRST_JUMP * (1.0 + 0.01 * f64::from(now.knobs[1])),
        }
    }

    /// What of the potential looks solid, from 0 to 1.
    fn solid(&self) -> Vec<f32> {
        let most = self
            .potential
            .iter()
            .fold(1e-9, |most: f64, v| most.max(v.abs()));
        let by = match self.form {
            // Up to where the electron can get.
            Form::Bowl => 1.0 / 40.0,
            _ => 1.0 / most,
        };
        let parts = self.potential.iter();
        parts.map(|v| (v.abs() * by).min(0.99) as f32).collect()
    }

    fn deep(&self) -> bool {
        self.wave.settings().size[2] > 1
    }

    /// Send the next electron.
    fn next(&mut self, gpu: &GpuContext, fresh: bool) -> Result<()> {
        if fresh {
            self.earlier = 0;
        } else {
            self.before += self.wave.time();
            self.earlier += 1;
            self.last = Some(std::mem::take(&mut self.seen));
            self.touched = [self.held.is_some(), self.touched[0]];
        }
        let settings = self.wave.settings().clone();
        if self.form == Form::Coil {
            let flux = f64::from(self.now.knobs[3]);
            if flux != self.flux {
                // What came before belongs to another magnet.
                self.last = None;
                if let Some(strip) = &mut self.strip {
                    strip.clear();
                }
                self.sent = 0;
            }
            self.flux = flux;
            self.wave.set_magnet(self.flux);
        }
        let start = Self::start(&settings, self.form, &self.now, self.flux);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        self.wave.restart(gpu, &mut encoder, &start)?;
        gpu.queue.submit(Some(encoder.finish()));
        if let Some((axis, ..)) = self.beat() {
            let cells = start.iter().enumerate();
            let mean = cells.map(|(i, [a, b])| settings.place(i)[axis] * f64::from(a * a + b * b));
            self.side = mean.sum::<f64>().signum();
        }
        self.looks = 0;
        self.first = None;
        self.totals = None;
        self.history.clear();
        // Copies that are still on their way belong to the old one.
        self.sums = Later::new();
        self.field = Later::new();
        self.caught = Later::new();
        self.half = None;
        self.seen = Seen::default();
        if self.strip.is_some() {
            let count = f64::from(self.now.knobs[0]).round() as usize;
            self.waiting = (0..count).map(|_| f64::from(self.rng.next_f32())).collect();
            self.sent += count as u64;
        }
        if self.form == Form::Bowl {
            let far = f64::from(self.now.knobs[0]) / DOT.length;
            let push = if self.deep() { 0.6 * far } else { 0.0 };
            self.ball = [far, 0.0, 0.0, push];
        }
        Ok(())
    }

    /// How long an electron is followed before the next one comes.
    fn round(&self) -> Option<f64> {
        let speed = |energy: f32| libm::sqrt(2.0 * f64::from(energy) / ATOMS.energy);
        match self.form {
            Form::Hill => Some(250.0 / speed(self.now.knobs[0])),
            Form::Slits | Form::Coil => Some(330.0 / SPEED),
            Form::Crystal => Some(400.0 / speed(self.now.knobs[0])),
            Form::Bowl | Form::Hydrogen => None,
        }
    }

    /// How fast the electron goes around in the magnetic field.
    fn turning(&self) -> f64 {
        TURNS_PER_TESLA * f64::from(self.now.knobs[2])
    }

    /// Move the ball by one step.
    fn roll(&mut self) {
        let stretch = f64::from(self.now.knobs[1]);
        let turning = self.turning();
        let held = self.held;
        let slope = |[x, y, u, v]: [f64; 4]| {
            let mut force = [-x + turning * v, -stretch * stretch * y - turning * u];
            if let Some(bump) = held {
                let off = [x - bump.at[0], y - bump.at[1]];
                let square = bump.width * bump.width;
                let much = bump.energy / square
                    * libm::exp(-(off[0] * off[0] + off[1] * off[1]) / (2.0 * square));
                force = [force[0] + much * off[0], force[1] + much * off[1]];
            }
            [u, v, force[0], force[1]]
        };
        // Runge and Kutta's method.
        let step = self.wave.settings().time_step;
        let go = |from: [f64; 4], by: [f64; 4], far: f64| {
            std::array::from_fn(|i| from[i] + far * step * by[i])
        };
        let a = slope(self.ball);
        let b = slope(go(self.ball, a, 0.5));
        let c = slope(go(self.ball, b, 0.5));
        let d = slope(go(self.ball, c, 1.0));
        for i in 0..4 {
            self.ball[i] += step / 6.0 * (a[i] + 2.0 * (b[i] + c[i]) + d[i]);
        }
    }

    /// Go through the chances in all cells.
    fn look(&mut self, field: &[[f32; 2]], caught: &[f32]) {
        let settings = self.wave.settings().clone();
        let volume = settings.volume();
        let [wide, high, _] = settings.size.map(|n| n as usize);
        let mut seen = Seen {
            parts: vec![0.0; BINS],
            inside: self.seen.inside,
            ..Seen::default()
        };
        const FINE: u32 = 8;
        let coil = [WALL[0] + 14.0, 0.0];
        let mut inside = 0.0;
        let strip = self.strip.as_ref();
        for row in 0..high {
            let y = settings.along(1, row);
            for column in 0..wide {
                let cell = row * wide + column;
                let x = settings.along(0, column);
                let taken = caught
                    .get(cell)
                    .map_or(0.0, |part| f64::from(*part) * volume);
                seen.gone += taken;
                match self.form {
                    Form::Hill => {
                        let [a, b] = field[cell];
                        let here = f64::from(a * a + b * b) * volume;
                        if x > 0.0 {
                            seen.through += here + taken;
                        }
                        if x.abs() < 15.0 {
                            seen.near += here;
                        }
                    }
                    Form::Slits | Form::Coil => {
                        if x > SCREEN {
                            seen.through += taken;
                            // It is taken in a little behind the screen, so go back the way that
                            // it came. Cells can be wider than parts of the screen.
                            let back = (SCREEN - WALL[0]) / (x - WALL[0]);
                            for i in 0..FINE {
                                let within = (f64::from(i) + 0.5) / f64::from(FINE) - 0.5;
                                let at = (y + within * settings.spacing) * back;
                                if let Some(bin) = strip.and_then(|strip| strip.bin(at)) {
                                    seen.parts[bin] += taken / f64::from(FINE);
                                }
                            }
                        }
                        let [u, v] = [x - coil[0], y - coil[1]];
                        if u * u + v * v < 13.0 {
                            let [a, b] = field[cell];
                            inside += f64::from(a * a + b * b) * volume;
                        }
                    }
                    _ => {}
                }
            }
        }
        seen.inside = seen.inside.max(inside);
        if self.form == Form::Crystal {
            // The best time to see what comes back is when most of it is on its way.
            seen.through = self.seen.through;
            seen.parts.clone_from(&self.seen.parts);
            self.looks += 1;
            if self.looks % 8 == 1 {
                let (back, parts) = Self::back(&settings, field);
                if back > seen.through {
                    seen.through = back;
                    seen.parts = parts;
                }
            }
        }
        self.find(&seen);
        self.seen = seen;
        if self.form == Form::Hill {
            let formula = self.through_hill();
            self.remember(self.copied[1], self.seen.through, formula);
        }
    }

    /// How much of the wave in front of the crystal goes back, and for each degree from -90 to 90 how
    /// much goes that way.
    fn back(settings: &WaveSettings, field: &[[f32; 2]]) -> (f64, Vec<f64>) {
        let cells = field.iter().enumerate();
        let before: Vec<Complex> = cells
            .map(|(cell, [a, b])| {
                // With a soft end, or it would look like waves of its own.
                let deep = (SURFACE - 6.0 - settings.place(cell)[0]) / 30.0;
                let keep = libm::sin(0.5 * PI * deep.clamp(0.0, 1.0));
                Complex::new(f64::from(*a), f64::from(*b)) * (keep * keep)
            })
            .collect();
        let mut parts = vec![0.0; 180];
        let mut back = 0.0;
        for (number, chance) in settings.momenta(&before).into_iter().enumerate() {
            let [x, y, _] = settings.momentum(number);
            if x < 0.0 {
                let angle = libm::atan2(y, -x).to_degrees() + 90.0;
                parts[(angle as usize).min(179)] += chance;
                back += chance;
            }
        }
        (back, parts)
    }

    /// Electrons that were found since the last look.
    fn find(&mut self, seen: &Seen) {
        let Some(strip) = &mut self.strip else {
            return;
        };
        let new: Vec<f64> = if self.seen.parts.is_empty() {
            seen.parts.clone()
        } else {
            let old = self.seen.parts.iter();
            seen.parts
                .iter()
                .zip(old)
                .map(|(a, b)| (a - b).max(0.0))
                .collect()
        };
        let screen: f64 = new.iter().sum();
        let any = (seen.gone - self.seen.gone).max(screen).max(1e-12);
        let rng = &mut self.rng;
        self.waiting.retain(|at| {
            if *at > seen.gone {
                return true;
            }
            // This one is found somewhere. The screen is only one of the places.
            let mut left = f64::from(rng.next_f32()) * any;
            for (bin, part) in new.iter().enumerate() {
                if left < *part {
                    let within = left / part - 0.5;
                    let y = strip.place(bin) + within * (strip.place(1) - strip.place(0));
                    strip.add(y, rng.next_f32());
                    break;
                }
                left -= part;
            }
            false
        });
    }

    fn remember(&mut self, time: f64, value: f64, formula: f64) {
        if self.history.len() >= HISTORY {
            self.history.remove(0);
        }
        self.history.push([time, value, formula]);
    }

    /// The chance to get through the hill: the mean of a formula over all speeds of the packet.
    fn through_hill(&self) -> f64 {
        let knob = |i: usize| f64::from(self.now.knobs[i]);
        let mean = libm::sqrt(2.0 * knob(0) / ATOMS.energy);
        let wide = 1.0 / (2.0 * 11.0);
        let [height, width] = [knob(1) / ATOMS.energy, knob(2) / ATOMS.length];
        let parts = (-200..=200).map(|i| {
            let off = f64::from(i) * 0.03;
            let speed = mean + off * wide;
            let weight = libm::exp(-0.5 * off * off);
            let through = if speed > 0.0 {
                known::through_hill(0.5 * speed * speed, height, width, 1.0)
            } else {
                0.0
            };
            [weight, weight * through]
        });
        let [all, through] = parts.fold([0.0; 2], |sum, part| [sum[0] + part[0], sum[1] + part[1]]);
        through / all
    }

    /// Which axis shows the beat of hydrogen, and how the mean place should move along it, as an
    /// amplitude and a frequency.
    fn beat(&self) -> Option<(usize, f64, f64)> {
        if self.form != Form::Hydrogen {
            return None;
        }
        // How far apart both states pull the electron, and their energies.
        let jump = |low, high| known::hydrogen_energy(high) - known::hydrogen_energy(low);
        match self.now.pick {
            0 => Some((1, PULL, jump(1, 2))),
            1 => Some((1, 1.769_47, jump(2, 3))),
            2 => Some((0, 2.123_37, jump(2, 3))),
            _ => None,
        }
    }

    /// The chance that light has lifted the electron, by the formula of Rabi.
    fn lifted(&self, time: f64) -> f64 {
        let light = Self::light(&self.now);
        let pull = light.force * PULL;
        let off = light.frequency - FIRST_JUMP;
        let fast = libm::sqrt(pull * pull + off * off);
        let sin = libm::sin(0.5 * fast * time);
        pull * pull / (fast * fast) * sin * sin
    }

    /// What the sums say about the curves.
    fn follow(&mut self, totals: Totals) {
        let time = self.copied[0];
        self.first.get_or_insert(totals);
        self.totals = Some(totals);
        if self.form == Form::Bowl {
            self.remember(time, totals.position[0] * self.units.length, 0.0);
        } else if let Some((axis, far, fast)) = self.beat() {
            let nanometres = self.units.length;
            let formula = self.side * far * libm::cos(fast * time) * nanometres;
            self.remember(time, totals.position[axis] * nanometres, formula);
        } else if self.form == Form::Hydrogen {
            let energy = totals.kinetic + totals.potential;
            let lifted = (energy - known::hydrogen_energy(1)) / FIRST_JUMP;
            self.remember(time, lifted, self.lifted(time));
        }
    }

    /// How long the beat takes: twice the mean time between passes through the middle.
    fn measured_beat(&self) -> Option<f64> {
        let mut passes = vec![];
        for pair in self.history.windows(2) {
            let [[t0, a, _], [t1, b, _]] = [pair[0], pair[1]];
            if a * b < 0.0 {
                passes.push(t0 + (t1 - t0) * a / (a - b));
            }
        }
        let (first, last) = (passes.first()?, passes.last()?);
        (passes.len() > 1).then(|| 2.0 * (last - first) / (passes.len() - 1) as f64)
    }

    /// By how many stripes the pattern on the screen has moved.
    fn moved(&self, parts: &[f64]) -> Option<f64> {
        let strip = self.strip.as_ref()?;
        let apart = f64::from(self.now.knobs[1]) / ATOMS.length;
        let mut sum = Complex::ZERO;
        for (bin, part) in parts.iter().enumerate() {
            let stripes = further(strip.place(bin), apart);
            // Three stripes to both sides, with a soft end.
            let window = libm::cos(0.5 * PI * (stripes / 3.0).clamp(-1.0, 1.0));
            sum += Complex::turned(part * window * window, -TAU * stripes);
        }
        (sum.power() > 1e-16).then(|| -libm::atan2(sum.im, sum.re) / TAU)
    }

    /// Where the first stripe beside the middle one is, and where it should be.
    fn side_stripe(&self, parts: &[f64]) -> Option<[f64; 2]> {
        let strip = self.strip.as_ref()?;
        let apart = f64::from(self.now.knobs[1]) / ATOMS.length;
        let [mut low, mut high] = [0.0, 400.0];
        for _ in 0..50 {
            let middle = 0.5 * (low + high);
            if further(middle, apart) < 1.0 {
                low = middle;
            } else {
                high = middle;
            }
        }
        // How far apart stripes are that agree best with what came, with a soft end to both sides.
        let agree = |by: f64| {
            let parts = parts.iter().enumerate();
            let waves = parts.map(|(bin, part)| {
                let stripes = further(strip.place(bin), apart);
                let window = libm::cos(0.25 * PI * stripes.clamp(-2.0, 2.0));
                Complex::turned(part * window * window, -TAU * stripes * by)
            });
            waves.fold(Complex::ZERO, |sum, wave| sum + wave).power()
        };
        let mut best = [0.0, 1.0];
        for i in 0..=120 {
            let by = 0.7 + 0.005 * f64::from(i);
            let much = agree(by);
            if much > best[0] {
                best = [much, by];
            }
        }
        Some([low / best[1], low])
    }
}

impl Stage for Matter {
    fn step_time(&self) -> f64 {
        self.wave.settings().time_step
    }

    fn time(&self) -> f64 {
        self.before + self.wave.time()
    }

    fn tune(&mut self, _gpu: &GpuContext, now: &Choices) -> Result<()> {
        self.now = *now;
        if self.form == Form::Bowl {
            // The solver has a field along z that turns a charge of 1 the other way.
            self.wave.set_magnet(self.turning());
            // A field that comes up makes a voltage around itself, which pushes the ball as it does the
            // wave.
            let more = 0.5 * (self.turning() - self.turned);
            let [x, y, u, v] = self.ball;
            self.ball = [x, y, u + more * y, v - more * x];
            self.turned = self.turning();
        }
        Ok(())
    }

    fn touch(&mut self, touch: Touch, tool: Tool, _now: &Choices) {
        if touch.last {
            self.held = None;
        } else {
            let hand = touch.at;
            let at = if self.deep() {
                // As far away as the middle.
                hand.at - hand.along * hand.at.dot(hand.along)
            } else {
                hand.at
            };
            let (width, energy) = match self.form {
                Form::Hill => (7.0, 0.35),
                Form::Bowl => (0.7, 9.0),
                Form::Hydrogen => (2.0, 0.4),
                Form::Slits | Form::Coil => (7.0, 1.5),
                Form::Crystal => (7.0, 1.5),
            };
            let sign = if tool == Tool::Pull { -1.0 } else { 1.0 };
            self.held = Some(Bump {
                at: at.to_array().map(f64::from),
                width,
                energy: sign * energy,
            });
            self.touched[0] = true;
        }
        self.wave.set_touch(self.held);
    }

    fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        steps: u32,
    ) -> Result<()> {
        if self.round().is_some_and(|round| self.wave.time() >= round) {
            self.next(gpu, false)?;
        }
        self.wave.encode(gpu, encoder, steps);
        if self.form == Form::Bowl {
            for _ in 0..steps {
                self.roll();
            }
        }
        Ok(())
    }

    fn listen(&mut self, gpu: &GpuContext, patient: bool) -> Result<()> {
        if let Some(sums) = self.sums.take(gpu, patient)? {
            let totals = self.wave.totals(&sums);
            self.ball_then = self.ball_copied;
            self.follow(totals);
        }
        if let Some(field) = self.field.take(gpu, patient)? {
            self.half = Some(field);
        }
        if self.half.is_some()
            && let Some(caught) = self.caught.take(gpu, patient)?
            && let Some(field) = self.half.take()
        {
            self.look(&field, &caught);
        }
        Ok(())
    }

    fn watch(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        self.wave.encode_totals(gpu, encoder);
        let len = (self.wave.sums().size() / 4) as usize;
        if self.sums.encode(gpu, encoder, self.wave.sums(), 0, len) {
            self.copied[0] = self.wave.time();
            self.ball_copied = self.ball;
        }
        let cells = self.wave.settings().cells();
        let needed = !matches!(self.form, Form::Bowl | Form::Hydrogen);
        if needed
            && self.half.is_none()
            && self.field.encode(gpu, encoder, self.wave.field(), 0, cells)
        {
            self.caught
                .encode(gpu, encoder, self.wave.caught(), 0, cells);
            self.copied[1] = self.wave.time();
        }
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
        let settings = self.wave.settings();
        let long = f64::from(settings.size[0]) * settings.spacing;
        let (bright, curve, ground, lines) = match self.form {
            Form::Hill => (1.6, 0.6, [0.16, 0.17, 0.21], 0.0),
            Form::Bowl => (1.6, 0.8, [0.05, 0.06, 0.09], 0.1),
            Form::Hydrogen => (25.0, 0.8, [0.0; 3], 0.0),
            Form::Slits | Form::Coil => (1.4, 0.45, [0.16, 0.17, 0.21], 0.0),
            Form::Crystal => (1.4, 0.5, [0.40, 0.20, 0.09], 0.0),
        };
        let style = WaveStyle {
            bright: (bright / self.strongest) as f32 * now.bright,
            curve,
            density: if self.form == Form::Hydrogen {
                0.25
            } else {
                (40.0 / long) as f32
            },
            turn: 0.0,
            carrier: Vec3::ZERO,
            cut: f32::INFINITY,
            skin: self.skin,
            ground,
            lines,
            background: NIGHT,
        };
        let corner = [0, 1, 2].map(|axis| {
            let cells = settings.size[axis];
            if cells > 1 {
                (-0.5 * f64::from(cells) * settings.spacing) as f32
            } else {
                0.0
            }
        });
        let waves = WaveBuffers {
            values: self.wave.field(),
            parts: 1,
            ground: self.ground.as_ref(),
            size: settings.size,
            spacing: settings.spacing as f32,
            corner: Vec3::from_array(corner),
        };
        let picture = Picture {
            view,
            width: canvas.width,
            height: canvas.height,
        };
        self.renderer
            .encode(gpu, encoder, picture, camera, &style, waves, &[]);
    }

    fn facts(&self, now: &Choices) -> Vec<Fact> {
        let mut facts = vec![];
        let Some(totals) = self.totals else {
            return facts;
        };
        let whole = totals.norm + totals.caught;
        let volts = |energy: f64| {
            let energy = energy * self.units.energy;
            if energy.abs() < 0.2 {
                format!("{:.3} meV", 1000.0 * energy)
            } else {
                format!("{energy:.4} eV")
            }
        };
        let start = self.first.unwrap_or(totals);
        let energy = totals.kinetic + totals.potential;
        let length = self.units.length;
        // A magnet or a pointer changes what the formulas are about.
        let clean = !self.touched[0];
        match self.form {
            Form::Hill => {
                let formula = format!("{:.4}", self.through_hill());
                if let Some(last) = &self.last {
                    let through = format!("{:.4}", last.through);
                    facts.push(if self.touched[1] {
                        Fact::new("Got through, last one", through)
                    } else {
                        Fact::known("Got through, last one", through, &formula)
                    });
                }
                let through = format!("{:.4}", self.seen.through);
                facts.push(if clean {
                    Fact::known("Gets through", through, formula)
                } else {
                    Fact::new("Gets through", through)
                });
                facts.push(Fact::new(
                    "Still at the hill",
                    format!("{:.4}", self.seen.near),
                ));
                let ball = if now.knobs[0] > now.knobs[1] {
                    "1"
                } else {
                    "0"
                };
                facts.push(Fact::new("A ball gets through", ball));
            }
            Form::Bowl => {
                if !Self::halves(self.form, self.deep(), now) {
                    for (axis, name) in ["Place x (nm)", "Place y (nm)"].into_iter().enumerate() {
                        facts.push(Fact::known(
                            name,
                            format!("{:.2}", totals.position[axis] * length),
                            format!("{:.2}", self.ball_then[axis] * length),
                        ));
                    }
                }
                let wide = format!("{:.3}", totals.spread[0] * length);
                let halves = Self::halves(self.form, self.deep(), now);
                facts.push(
                    if !halves && now.pick != 2 && clean && now.knobs[2] == 0.0 {
                        // A packet as wide as the lowest state never spreads.
                        let formula = format!("{:.3}", libm::sqrt(0.5) * length);
                        Fact::known("Width (nm)", wide, formula)
                    } else {
                        Fact::new("Width (nm)", wide)
                    },
                );
                if now.knobs[2] == 0.0 {
                    let started = start.kinetic + start.potential;
                    facts.push(Fact::known("Energy", volts(energy), volts(started)));
                }
            }
            Form::Hydrogen => {
                if self.beat().is_some() {
                    let levels = if now.pick == 0 { [1, 2] } else { [2, 3] };
                    let mean = levels.map(known::hydrogen_energy).iter().sum::<f64>() / 2.0;
                    let mean = format!("{:.3}", mean * self.units.energy);
                    let measured = format!("{:.3} eV", energy * self.units.energy);
                    facts.push(if clean {
                        Fact::known("Energy", measured, mean)
                    } else {
                        Fact::new("Energy", measured)
                    });
                }
                if let Some((_, _, fast)) = self.beat() {
                    let attoseconds = |time: f64| format!("{:.1}", time * 24.188_84);
                    let formula = attoseconds(TAU / fast);
                    facts.push(match self.measured_beat() {
                        Some(beat) => Fact::known("One beat (as)", attoseconds(beat), formula),
                        None => Fact::known("One beat (as)", "wait", formula),
                    });
                    let sizes = self.history.iter().map(|[_, x, _]| x.abs());
                    let (_, far, _) = self.beat().unwrap_or_default();
                    facts.push(Fact::known(
                        "Swings by (nm)",
                        format!("{:.4}", sizes.fold(0.0, f64::max)),
                        format!("{:.4}", far * length),
                    ));
                } else {
                    let [_, lifted, formula] = self.history.last().copied().unwrap_or_default();
                    facts.push(Fact::known(
                        "Chance to be lifted",
                        format!("{lifted:.3}"),
                        format!("{formula:.3}"),
                    ));
                    let light = Self::light(now);
                    let volts = format!("{:.2} eV", light.frequency * ATOMS.energy);
                    facts.push(Fact::new("One photon of the light", volts));
                }
            }
            Form::Slits | Form::Coil => {
                let strip = self.strip.as_ref();
                let dots = strip.map_or(0, |strip| strip.count);
                facts.push(Fact::new("Electrons sent", self.sent.to_string()));
                facts.push(Fact::new("On the screen", dots.to_string()));
                let parts = self.last.as_ref().map(|last| &last.parts);
                let clean = !self.touched[1];
                if self.form == Form::Coil {
                    // Below the coil the wave gets ahead, so the stripes go down.
                    let formula = self.flux.round() - self.flux;
                    let moved = parts.and_then(|parts| self.moved(parts));
                    // Half a turn to one side is half a turn to the other.
                    let near = |by: f64| by + (formula - by).round();
                    let moved = moved.map_or("wait".to_owned(), |by| format!("{:.3}", near(by)));
                    facts.push(Fact::known(
                        "Stripes moved by",
                        moved,
                        format!("{formula:.3}"),
                    ));
                    let inside = self
                        .last
                        .as_ref()
                        .map_or(self.seen.inside, |last| last.inside);
                    facts.push(Fact::known(
                        "Chance in the coil",
                        format!("{inside:.0e}"),
                        "0",
                    ));
                } else if let Some([at, formula]) = parts
                    .and_then(|parts| self.side_stripe(parts))
                    .filter(|_| clean)
                {
                    facts.push(Fact::known(
                        "First side stripe (nm)",
                        format!("{:.3}", at * length),
                        format!("{:.3}", formula * length),
                    ));
                }
            }
            Form::Crystal => {
                let seen = self.last.as_ref().unwrap_or(&self.seen);
                for (order, angle) in Self::directions(now).into_iter().take(5) {
                    // The middle of all that comes back within 7° of it.
                    let angle = angle.to_degrees();
                    let mut sum = [0.0; 2];
                    for (degree, part) in seen.parts.iter().enumerate() {
                        let at = degree as f64 - 89.5;
                        if (at - angle).abs() < 7.0 {
                            sum[0] += part;
                            sum[1] += part * at;
                        }
                    }
                    let measured = if sum[0] > 1e-4 {
                        format!("{:.1}°", sum[1] / sum[0])
                    } else {
                        "wait".to_owned()
                    };
                    let name = format!("Beam {order}");
                    facts.push(Fact::known(name, measured, format!("{angle:.1}°")));
                }
                facts.push(Fact::new("Comes back", format!("{:.3}", seen.through)));
                let short = PI * SQRT_2 / libm::sqrt(f64::from(now.knobs[0]) / ATOMS.energy);
                let short = format!("{:.3} nm", short * length);
                facts.push(Fact::new("Wavelength", short));
            }
        }
        facts.push(Fact::known("Total chance", format!("{whole:.6}"), "1"));
        facts
    }

    fn marks(&self, now: &Choices) -> Vec<Mark> {
        let white = Color32::from_rgb(226, 234, 246);
        let mut marks = vec![];
        if let Some(bump) = self.held {
            let at = Vec3::from_array(bump.at.map(|x| x as f32));
            marks.push(Mark::Ring(at, 16.0, KNOWN));
        }
        if self.deep() {
            return marks;
        }
        match self.form {
            Form::Hill => {
                for (x, chance) in [(-70.0, 1.0 - self.seen.through), (70.0, self.seen.through)] {
                    let text = format!("{:.1}% here", 100.0 * chance);
                    marks.push(Mark::Label(Vec3::new(x, -44.0, 0.0), text, white));
                }
            }
            Form::Bowl if !Self::halves(self.form, false, now) => {
                let ball = Vec3::new(self.ball_then[0] as f32, self.ball_then[1] as f32, 0.0);
                marks.push(Mark::Ring(ball, 7.0, KNOWN));
                if let Some(totals) = self.totals {
                    let mean = totals.position.map(|x| x as f32);
                    let mean = Vec3::new(mean[0], mean[1], 0.0);
                    marks.push(Mark::Dots(vec![mean], 2.5, MEASURED));
                }
            }
            Form::Slits | Form::Coil => {
                if let Some(strip) = &self.strip {
                    let parts = match &self.last {
                        Some(last) => &last.parts,
                        None => &self.seen.parts,
                    };
                    let all: f64 = parts.iter().sum();
                    let chances: Vec<f64> = if all > 1e-6 {
                        parts.iter().map(|part| part / all).collect()
                    } else {
                        vec![]
                    };
                    marks.extend(strip.marks(SCREEN as f32, &chances));
                }
                if self.form == Form::Coil {
                    let at = Vec3::new((WALL[0] + 14.0) as f32, 0.0, 0.0);
                    marks.push(Mark::Dots(vec![at], 4.0, KNOWN));
                    let text = format!("Coil {:.2}", self.flux);
                    marks.push(Mark::Label(at + Vec3::Y * 9.0, text, white));
                }
            }
            Form::Crystal => {
                let from = Vec3::new(SURFACE as f32 - 4.0, 0.0, 0.0);
                let faint = KNOWN.gamma_multiply(0.45);
                for (_, angle) in Self::directions(now) {
                    let (sin, cos) = libm::sincos(angle);
                    let towards = Vec3::new(-cos as f32, sin as f32, 0.0);
                    let line = vec![from + 40.0 * towards, from + 165.0 * towards];
                    marks.push(Mark::Line(line, 1.0, faint));
                }
            }
            _ => {}
        }
        marks
    }

    fn plots(&self, now: &Choices) -> Vec<Plot> {
        let line = |which: usize| -> Vec<[f32; 2]> {
            let points = self.history.iter();
            points
                .map(|point| [point[0] as f32, point[which] as f32])
                .collect()
        };
        let both = |title: &str, range: Option<[f32; 2]>| Plot {
            title: title.to_owned(),
            curves: vec![(line(2), KNOWN), (line(1), MEASURED)],
            range,
            ..Plot::default()
        };
        match self.form {
            Form::Hill => {
                let mut plot = both("CHANCE BEHIND THE HILL, AND ITS FORMULA AT THE END", None);
                plot.range = Some([0.0, 1.0]);
                plot.across = self.round().map(|round| [0.0, round as f32]);
                vec![plot]
            }
            Form::Bowl => {
                let places = line(1);
                // Two halves don't move on average, and what is left of that is rounding.
                let far = places.iter().map(|[_, x]| x.abs()).fold(1.0, f32::max);
                vec![Plot {
                    title: "MEAN PLACE X OVER TIME (NM)".to_owned(),
                    curves: vec![(places, MEASURED)],
                    range: Some([-1.05 * far, 1.05 * far]),
                    ..Plot::default()
                }]
            }
            Form::Hydrogen if now.pick == 3 => {
                vec![both(
                    "CHANCE TO BE LIFTED, AND RABI'S FORMULA",
                    Some([-0.05, 1.1]),
                )]
            }
            Form::Hydrogen => vec![both("MEAN PLACE OVER TIME (NM)", None)],
            Form::Slits | Form::Coil => {
                let title = "ELECTRONS ALONG THE SCREEN, AND THE CHANCES";
                let parts = self
                    .last
                    .as_ref()
                    .map_or(&self.seen.parts, |last| &last.parts);
                let all: f64 = parts.iter().sum::<f64>().max(1e-12);
                let chances: Vec<f64> = parts.iter().map(|part| part / all).collect();
                let strip = self.strip.as_ref();
                strip
                    .map(|strip| strip.plot(title, &chances, |_| 1.0))
                    .into_iter()
                    .collect()
            }
            Form::Crystal => {
                let seen = self.last.as_ref().unwrap_or(&self.seen);
                let parts = seen.parts.iter().enumerate();
                let bar = |(degree, part): (usize, &f64)| [degree as f32 - 89.5, *part as f32];
                let bars: Vec<[f32; 2]> = parts.map(bar).collect();
                let top = bars.iter().map(|[_, y]| *y).fold(1e-6, f32::max);
                let lines = Self::directions(now).into_iter().map(|(_, angle)| {
                    let x = angle.to_degrees() as f32;
                    (vec![[x, 0.0], [x, top]], KNOWN)
                });
                vec![Plot {
                    title: "WHAT COMES BACK, BY ANGLE FROM -90° TO 90°".to_owned(),
                    curves: lines.collect(),
                    bars: (bars, 1.0),
                    across: Some([-90.0, 90.0]),
                    range: Some([0.0, 1.1 * top]),
                    ..Plot::default()
                }]
            }
        }
    }

    fn dump(&self, out: &mut String) {
        let _ = writeln!(
            out,
            "electron: {}, steps: {}",
            self.earlier,
            self.wave.steps()
        );
        if let Some(totals) = &self.totals {
            let _ = writeln!(out, "chance: {:.4} + {:.4}", totals.norm, totals.caught);
            let place = totals.position;
            let _ = writeln!(
                out,
                "place: {:.3} {:.3} {:.3}",
                place[0], place[1], place[2]
            );
        }
        if let Some(strip) = &self.strip {
            let _ = writeln!(out, "electrons: {} of {}", strip.count, self.sent);
        }
        let _ = writeln!(out, "touched: {:?}", self.touched);
    }
}
