//! Atoms on copper that keep electrons in, as the needle of a microscope feels them.

use anyhow::Result;
use egui::Color32;
use ferron_core::glam::Vec3;
use ferron_gpu::GpuContext;
use ferron_quantum::Corral;
use ferron_view::camera::{Camera, Picture};
use ferron_view::ramps::Ramp;
use ferron_view::relief::{Heights, ReliefRenderer, ReliefStyle};

use super::atoms::{FINE, closer};
use super::{Choices, Fact, KNOWN, MEASURED, Mark, NIGHT, Plot, Stage, Tool, Touch};
use crate::studio::simulation::{Canvas, Target};

/// How wide the picture is, in nanometres.
const WIDE: f64 = 19.0;
/// How far apart atoms are around the corrals, in nanometres.
const APART: f64 = 0.93;
/// How high the electrons' waves are drawn, in nanometres. In truth they are a hundredth of that.
const TALL: f32 = 0.9;
/// How high atoms are drawn in the same scale, and how wide.
const ATOM: [f64; 2] = [1.35, 0.27];

/// Energies of the spectrum, in electron volts.
const ENERGIES: [f64; 2] = [0.004, 0.8];
const LINES: usize = 200;

/// Where Bessel's function of order 0 is 0: the standing waves of a round box that are not 0 in its
/// middle.
const ZEROS: [f64; 6] = [
    2.404_825_6,
    5.520_078_1,
    8.653_727_9,
    11.791_534_4,
    14.930_917_7,
    18.071_064_0,
];
/// Planck's constant over 2 pi, squared, by twice the mass of an electron, in eV Å².
const MOTION: f64 = 3.809_982_1;

/// Copper with atoms on it.
pub struct Fence {
    corral: Corral,
    cells: u32,
    /// Three times as fine as the places that were worked out.
    heights: Vec<f32>,
    side: usize,
    /// The energy and the atoms that the heights are for.
    shown: Option<f64>,
    /// How many electrons there are below the needle for each energy.
    spectrum: Vec<[f64; 2]>,
    /// Where the needle is, in nanometres.
    needle: [f64; 2],
    stale: bool,
    held: Option<usize>,
    /// Whether the atoms are still those of the round corral.
    round: bool,
    now: Choices,
    time: f64,
    ramp: Ramp,
    renderer: ReliefRenderer,
    format: wgpu::TextureFormat,
}

/// Atoms along a closed line, each as far from the next one.
fn around(line: impl Fn(f64) -> [f64; 2]) -> Vec<[f64; 2]> {
    const FINE: usize = 2000;
    let points: Vec<[f64; 2]> = (0..=FINE).map(|i| line(i as f64 / FINE as f64)).collect();
    let far = |a: [f64; 2], b: [f64; 2]| libm::hypot(a[0] - b[0], a[1] - b[1]);
    let all: f64 = points.windows(2).map(|w| far(w[0], w[1])).sum();
    let count = (all / APART).round().max(1.0);
    let mut atoms = vec![];
    let mut way = 0.0;
    for pair in points.windows(2) {
        if way >= atoms.len() as f64 * all / count && (atoms.len() as f64) < count {
            atoms.push(pair[0]);
        }
        way += far(pair[0], pair[1]);
    }
    atoms
}

/// The atoms that a scene starts with, in nanometres.
fn atoms(pick: usize) -> Vec<[f64; 2]> {
    let turn = std::f64::consts::TAU;
    let oval = |wide: f64, high: f64| {
        around(move |t| {
            let (sin, cos) = libm::sincos(turn * t);
            [wide * cos, high * sin]
        })
    };
    match pick {
        0 => {
            let atoms = Corral::round().atoms.into_iter();
            atoms.map(|at| at.map(|x| 0.1 * x)).collect()
        }
        // Half as far between its two centres as it is wide.
        1 => oval(7.6, 7.6 * libm::sqrt(0.75)),
        2 => around(|t| {
            let side = (3.0 * t).min(2.999_999);
            let corner = |i: f64| {
                let (sin, cos) = libm::sincos(turn * (0.25 + i / 3.0));
                [8.2 * cos, 8.2 * sin - 1.6]
            };
            let [a, b] = [corner(side.floor()), corner(side.floor() + 1.0)];
            [0, 1].map(|i| a[i] + (b[i] - a[i]) * (side - side.floor()))
        }),
        _ => vec![[0.0, 0.0]],
    }
}

/// From dark over copper to iron.
fn copper() -> Ramp {
    const STOPS: [(f32, [f32; 3]); 6] = [
        (0.0, [0.006, 0.010, 0.040]),
        (0.22, [0.050, 0.020, 0.060]),
        (0.42, [0.330, 0.090, 0.035]),
        (0.60, [0.750, 0.300, 0.110]),
        (0.78, [0.950, 0.660, 0.380]),
        (1.0, [0.780, 0.860, 0.950]),
    ];
    std::array::from_fn(|i| {
        let at = i as f32 / 255.0;
        let next = STOPS
            .iter()
            .position(|(stop, _)| *stop >= at)
            .unwrap_or(STOPS.len() - 1)
            .max(1);
        let [(low, a), (high, b)] = [STOPS[next - 1], STOPS[next]];
        let t = (at - low) / (high - low);
        std::array::from_fn(|c| a[c] + (b[c] - a[c]) * t)
    })
}

impl Fence {
    pub fn boxed(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let atoms = atoms(now.pick);
        let mut fence = Self {
            corral: Corral::copper(atoms.iter().map(|at| at.map(|x| 10.0 * x)).collect()),
            cells: now.cells,
            heights: vec![],
            side: 0,
            shown: None,
            spectrum: vec![],
            needle: if now.pick == 3 { [2.0, 0.0] } else { [0.0; 2] },
            stale: true,
            held: None,
            round: now.pick == 0,
            now: *now,
            time: 0.0,
            ramp: copper(),
            renderer: ReliefRenderer::new(gpu, format),
            format,
        };
        fence.bring_up_to_date();
        Ok(Box::new(fence))
    }

    /// The energy of the electrons that show, in electron volts.
    fn energy(&self) -> f64 {
        if self.now.on {
            // Up and down, from the usual one on.
            let turn = std::f64::consts::TAU * self.time / 18.0;
            0.35 + 0.27 * libm::sin(turn + 0.34)
        } else {
            f64::from(self.now.knobs[0])
        }
    }

    fn bring_up_to_date(&mut self) {
        let energy = self.energy();
        if self
            .shown
            .is_none_or(|shown| (shown - energy).abs() > 1e-9 || self.stale)
        {
            self.corral.energy = energy;
            let cells = self.cells as usize;
            let step = WIDE / cells as f64;
            let along = |cell: usize| (cell as f64 - 0.5 * cells as f64) * step;
            let places: Vec<[f64; 2]> = (0..cells * cells)
                .map(|i| [along(i % cells) * 10.0, along(i / cells) * 10.0])
                .collect();
            let density = self.corral.density(&places);
            let waves: Vec<f32> = density.iter().map(|value| (value - 1.0) as f32).collect();
            (self.heights, self.side) = closer(&waves, cells, cells / 2);
            let step = step / FINE as f64;
            let half = self.side / 2;
            let along = |cell: usize| (cell as f64 - half as f64) * step;
            // The atoms themselves, which the needle feels as hills.
            let reach = (4.0 * ATOM[1] / step).ceil() as i32;
            for atom in &self.corral.atoms {
                let [x, y] = atom.map(|x| 0.1 * x);
                let cell = |at: f64| (at / step).round() as i32 + half as i32;
                for row in cell(y) - reach..=cell(y) + reach {
                    for column in cell(x) - reach..=cell(x) + reach {
                        let inside = 0..self.side as i32;
                        if !inside.contains(&row) || !inside.contains(&column) {
                            continue;
                        }
                        let [row, column] = [row, column].map(|i| i as usize);
                        let away = libm::hypot(along(column) - x, along(row) - y) / ATOM[1];
                        let much = libm::exp(-0.5 * away * away) as f32;
                        let height = &mut self.heights[row * self.side + column];
                        *height += much * (ATOM[0] as f32 - *height);
                    }
                }
            }
            self.shown = Some(energy);
        }
        // The spectrum takes longer, so it waits until nothing is held.
        if self.stale && self.held.is_none() {
            let mut corral = self.corral.clone();
            let [low, high] = ENERGIES;
            self.spectrum = (0..LINES)
                .map(|i| {
                    corral.energy = low + (high - low) * i as f64 / (LINES - 1) as f64;
                    let below = corral.density(&[self.needle.map(|x| 10.0 * x)]);
                    [corral.energy, below[0]]
                })
                .collect();
            self.stale = false;
        }
    }

    /// Energies at which there are more electrons below the needle than close to them.
    fn levels(&self) -> Vec<f64> {
        let peak = |w: &[[f64; 2]]| {
            let [[_, a], [middle, b], [next, c]] = [w[0], w[1], w[2]];
            (b > a && b >= c && b > 1.0)
                .then_some(middle + (next - middle) * 0.5 * (a - c) / (a - 2.0 * b + c))
        };
        self.spectrum.windows(3).filter_map(peak).collect()
    }

    /// The levels of a round box with walls that nothing gets through.
    fn box_levels(&self) -> Vec<f64> {
        let by = MOTION / self.corral.mass;
        let level = |zero: &f64| {
            let wave = zero / Corral::RADIUS;
            by * wave * wave
        };
        ZEROS.iter().map(level).collect()
    }

    /// The place on the copper that a pointer is at, in nanometres.
    fn place(touch: &Touch) -> Option<[f64; 2]> {
        let hand = touch.at;
        let far = -hand.at.y / hand.along.y;
        if !far.is_finite() || far <= 0.0 {
            return None;
        }
        let at = hand.at + hand.along * far;
        let place = [f64::from(at.x), f64::from(-at.z)];
        let half = 0.46 * WIDE;
        (libm::hypot(place[0], place[1]) < half).then_some(place)
    }
}

impl Stage for Fence {
    fn step_time(&self) -> f64 {
        1.0 / 60.0
    }

    fn time(&self) -> f64 {
        self.time
    }

    fn tune(&mut self, _gpu: &GpuContext, now: &Choices) -> Result<()> {
        self.now = *now;
        self.bring_up_to_date();
        Ok(())
    }

    fn touch(&mut self, touch: Touch, tool: Tool, _now: &Choices) {
        let place = Self::place(&touch);
        if let Some(place) = place {
            let near = |atoms: &[[f64; 2]]| {
                let far =
                    |at: &[f64; 2]| libm::hypot(0.1 * at[0] - place[0], 0.1 * at[1] - place[1]);
                let atoms = atoms.iter().enumerate().map(|(i, at)| (far(at), i));
                let closest = atoms.min_by(|a, b| a.0.total_cmp(&b.0));
                closest.filter(|(far, _)| *far < 0.9).map(|(_, i)| i)
            };
            let there = place.map(|x| 10.0 * x);
            match tool {
                Tool::Look => {
                    self.needle = place;
                    self.stale = true;
                }
                Tool::Add if touch.first && self.corral.atoms.len() < 120 => {
                    self.corral.atoms.push(there);
                    self.held = Some(self.corral.atoms.len() - 1);
                    self.round = false;
                }
                Tool::Remove if touch.first => {
                    if let Some(atom) = near(&self.corral.atoms) {
                        self.corral.atoms.remove(atom);
                        self.round = false;
                        self.stale = true;
                    }
                }
                Tool::Move if touch.first => self.held = near(&self.corral.atoms),
                _ => {}
            }
            if let Some(atom) = self.held
                && self.corral.atoms[atom] != there
            {
                self.corral.atoms[atom] = there;
                self.round = false;
                self.stale = true;
            }
        }
        if touch.last {
            self.held = None;
        }
    }

    fn encode(
        &mut self,
        _gpu: &GpuContext,
        _encoder: &mut wgpu::CommandEncoder,
        steps: u32,
    ) -> Result<()> {
        self.time += f64::from(steps) * self.step_time();
        self.bring_up_to_date();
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
            self.renderer = ReliefRenderer::new(gpu, format);
            self.format = format;
        }
        let picture = Picture {
            view,
            width: canvas.width,
            height: canvas.height,
        };
        let style = ReliefStyle {
            tall: TALL,
            ramp: &self.ramp,
            range: [-1.0 / now.bright, 1.4 / now.bright],
            gloss: 0.75,
            lines: 0.0,
            reach: (0.5 * WIDE) as f32,
            background: NIGHT,
        };
        let spacing = (WIDE / f64::from(self.cells)) as f32 / FINE as f32;
        let heights = Heights {
            values: &self.heights,
            size: [self.side as u32; 2],
            spacing,
            centre: Vec3::new(0.5 * spacing, 0.0, -0.5 * spacing),
        };
        self.renderer
            .encode(gpu, encoder, picture, camera, &style, heights);
    }

    fn facts(&self, _now: &Choices) -> Vec<Fact> {
        let wave = 0.1 * std::f64::consts::TAU / self.corral.wave().max(1e-9);
        let mut facts = vec![
            Fact::new("Atoms", self.corral.atoms.len().to_string()),
            Fact::new("Energy", format!("{:.3} eV", self.corral.energy)),
            Fact::new("Wavelength", format!("{wave:.2} nm")),
        ];
        let levels = self.levels();
        if self.round && self.needle == [0.0; 2] {
            for (i, formula) in self.box_levels().into_iter().take(5).enumerate() {
                // The one that is there and belongs to it.
                let level = levels
                    .iter()
                    .find(|x| (0.85..1.25).contains(&(*x / formula)));
                let level = level.map_or("-".to_owned(), |level| format!("{level:.3} eV"));
                let name = format!("Level {}", i + 1);
                facts.push(Fact::known(name, level, format!("{formula:.3}")));
            }
        } else {
            for (i, level) in levels.iter().take(5).enumerate() {
                facts.push(Fact::new(
                    format!("Peak {}", i + 1),
                    format!("{level:.3} eV"),
                ));
            }
        }
        facts
    }

    fn marks(&self, _now: &Choices) -> Vec<Mark> {
        // The needle, from above.
        let [x, y] = self.needle.map(|x| x as f32);
        let low = Vec3::new(x, 1.0, -y);
        let white = Color32::from_rgb(226, 234, 246);
        let mut marks = vec![
            Mark::Line(vec![low, low + Vec3::Y * 2.6], 1.5, MEASURED),
            Mark::Dots(vec![low], 3.0, MEASURED),
            Mark::Label(low + Vec3::Y * 3.0, "Needle".to_owned(), white),
        ];
        if let Some(atom) = self.held {
            let [x, y] = self.corral.atoms[atom].map(|x| 0.1 * x as f32);
            marks.push(Mark::Ring(Vec3::new(x, 0.8, -y), 12.0, KNOWN));
        }
        marks
    }

    fn plots(&self, _now: &Choices) -> Vec<Plot> {
        let points = self.spectrum.iter().map(|at| at.map(|x| x as f32));
        let points: Vec<[f32; 2]> = points.collect();
        // The lowest levels are far higher than all others.
        let top = points.iter().map(|[_, y]| *y).fold(1.0, f32::max).min(5.0);
        let line = |x: f64, colour| (vec![[x as f32, 0.0], [x as f32, 1.1 * top]], colour);
        let mut curves = vec![];
        if self.round && self.needle == [0.0; 2] {
            let levels = self.box_levels().into_iter();
            curves.extend(levels.map(|level| line(level, KNOWN.gamma_multiply(0.6))));
        }
        curves.push(line(self.corral.energy, Color32::from_gray(120)));
        curves.push((points, MEASURED));
        vec![Plot {
            title: "ELECTRONS BELOW THE NEEDLE, FROM 0 TO 0.8 EV".to_owned(),
            curves,
            across: Some([0.0, ENERGIES[1] as f32]),
            range: Some([0.0, 1.1 * top]),
            ..Plot::default()
        }]
    }

    fn dump(&self, out: &mut String) {
        use std::fmt::Write as _;
        let _ = writeln!(out, "atoms: {}", self.corral.atoms.len());
        let _ = writeln!(out, "needle: {:.2} {:.2}", self.needle[0], self.needle[1]);
        for level in self.levels() {
            let _ = writeln!(out, "level: {level:.4}");
        }
    }
}
