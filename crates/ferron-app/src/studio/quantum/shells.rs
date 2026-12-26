//! An atom in the light of a laser, which sends out one photon after the other.
//!
//! What glows around it is how likely the atom was to send a photon when light that is there now
//! left, given all photons that it sent before. So it is dark behind each photon.

use std::collections::VecDeque;
use std::f64::consts::TAU;
use std::fmt::Write as _;

use anyhow::Result;
use egui::{Color32, Painter, Pos2, Rect};
use ferron_core::Rng;
use ferron_core::glam::Vec3;
use ferron_gpu::GpuContext;
use ferron_quantum::{AtomSettings, Complex, Delays, LightState, Run, known};
use ferron_view::camera::{Camera, Picture};
use ferron_view::waves::{WaveBuffers, WaveRenderer, WaveStyle};

use super::photon::ground_buffer;
use super::scenes::Unit;
use super::{Choices, Fact, KNOWN, MEASURED, Mark, NIGHT, Plot, Stage, Tool, Touch, insets};
use crate::studio::simulation::{Canvas, Target};

/// Where the detectors are, as a sphere around the atom.
const FAR: f64 = 10.0;
/// How far light gets in the life of an excited atom. In truth that is metres.
const SPEED: f64 = 2.2;
/// The colour right after a photon, and how much further around the wheel it gets in the life of an
/// atom. Real phases go around millions of times.
const COLOURS: [f64; 2] = [0.62, 0.17];
/// How thick the slice is that shows. Behind a whole sphere, dark places would be hidden.
const THICK: f64 = 1.5;
const STEP: f64 = 0.02;
/// Dots that show.
const DOTS: usize = 4000;
/// Parts of the histogram, up to this time.
const BINS: usize = 60;
const LATEST: f64 = 6.0;

/// The mean life of excited sodium (Kimble, Dagenais and Mandel, 1977, used it).
pub const NANOSECONDS: Unit = Unit {
    name: "ns",
    size: 16.2,
    decimals: 0,
};

/// What never changes about a cell: how far it is from the atom in steps of light, and the size of the
/// wave there.
#[derive(Clone, Copy)]
struct Cell {
    steps: u16,
    size: f32,
}

pub struct Shells {
    now: Choices,
    atom: Run,
    rng: Rng,
    time: f64,
    /// The wave that left the atom, from now back: the square of its size is how likely the atom was to
    /// be excited, and its phase says how long ago the photon before was.
    before: VecDeque<[f32; 2]>,
    /// When the last photon left.
    left: f64,
    cells: Vec<Cell>,
    values: Vec<[f32; 2]>,
    buffer: wgpu::Buffer,
    /// Photons on their way: when they get to the detectors, and where.
    flying: VecDeque<(f64, Vec3)>,
    dots: VecDeque<Vec3>,
    /// The same for the photons that are only counted.
    counted: VecDeque<Vec3>,
    /// The last one, and when it came.
    flash: Option<(f64, Vec3)>,
    /// The same atom again, for counting. It goes on faster.
    other: Run,
    other_rng: Rng,
    other_time: f64,
    /// Steps that it owes.
    owed: f64,
    delays: Delays,
    renderer: WaveRenderer,
    format: wgpu::TextureFormat,
}

fn settings(now: &Choices) -> AtomSettings {
    AtomSettings {
        drive: f64::from(now.knobs[0]),
        detuning: f64::from(now.knobs[1]),
        decay: 1.0,
        ..AtomSettings::new(1, 0.0, STEP)
    }
}

/// A direction in which an atom that swings up and down sends a photon.
fn direction(rng: &mut Rng) -> Vec3 {
    let mut any = || f64::from(rng.next_f32());
    loop {
        let up = 2.0 * any() - 1.0;
        // Most of them go to the side, and none straight up.
        if any() < 1.0 - up * up {
            let (sin, cos) = libm::sincos(TAU * any());
            let flat = libm::sqrt(1.0 - up * up);
            return Vec3::new((flat * cos) as f32, up as f32, (flat * sin) as f32);
        }
    }
}

impl Shells {
    pub fn boxed(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let size = now.cells;
        let spacing = 2.0 * FAR / f64::from(size);
        let along = |cell: u32| (f64::from(cell) + 0.5) * spacing - FAR;
        let deep = Self::deep(size);
        let mut cells = Vec::with_capacity((size * size * deep) as usize);
        for z in 0..deep {
            for y in 0..size {
                for x in 0..size {
                    let at = [
                        along(x),
                        along(y),
                        along(z) + FAR - f64::from(deep) * spacing,
                    ];
                    let far = libm::sqrt(at.iter().map(|x| x * x).sum());
                    // An atom that swings up and down sends nothing up.
                    let flat = libm::hypot(at[0], at[2]) / far;
                    // Without how it gets weaker with the distance, and with soft ends.
                    let ends = ((far - 0.5) / 1.0).clamp(0.0, 1.0)
                        * ((FAR - far) / (1.5 * spacing)).clamp(0.0, 1.0)
                        * ((at[2] + THICK) / spacing).clamp(0.0, 1.0);
                    cells.push(Cell {
                        steps: (far / (SPEED * STEP)).round() as u16,
                        size: (flat * ends) as f32,
                    });
                }
            }
        }
        let steps = (2.0 * FAR / (SPEED * STEP)).ceil() as usize;
        let values = vec![[0.0; 2]; cells.len()];
        let floats = vec![0.0_f32; 2 * cells.len()];
        let mut rng = Rng::new(now.seed.into(), 18);
        let mut other_rng = Rng::new(now.seed.into(), 19);
        let ground = [Complex::ONE, Complex::ZERO];
        let run = |rng: &mut Rng| Run::new(settings(now), LightState::Number(0), ground, rng);
        let mut shells = Self {
            now: *now,
            atom: run(&mut rng)?,
            other: run(&mut other_rng)?,
            rng,
            other_rng,
            time: 0.0,
            before: vec![[0.0; 2]; steps].into(),
            left: 0.0,
            cells,
            values,
            buffer: ground_buffer(gpu, &floats),
            flying: VecDeque::new(),
            dots: VecDeque::new(),
            counted: VecDeque::new(),
            flash: None,
            other_time: 0.0,
            owed: 0.0,
            delays: Delays::new(BINS, LATEST / BINS as f64),
            renderer: WaveRenderer::new(gpu, format),
            format,
        };
        // The laser has been on for a while, so there is light everywhere.
        for _ in 0..(1.2 * FAR / (SPEED * STEP)) as u32 {
            shells.follow();
        }
        shells.dots.clear();
        Ok(Box::new(shells))
    }

    /// Go on by a step with the atom in the middle.
    fn follow(&mut self) {
        let side = self.atom.advance(&mut self.rng).side;
        self.time += STEP;
        self.before.pop_back();
        if side {
            self.left = self.time;
            let to = direction(&mut self.rng);
            self.flying.push_back((self.time + FAR / SPEED, to));
        }
        let [colour, faster] = COLOURS;
        let size = libm::sqrt(self.atom.facts().excited);
        let turns = colour + faster * (self.time - self.left);
        let wave = Complex::turned(size, TAU * turns);
        self.before.push_front([wave.re as f32, wave.im as f32]);
        while let Some((_, to)) = self.flying.pop_front_if(|(when, _)| *when <= self.time) {
            self.flash = Some((self.time, to));
            self.dots.push_back(to);
        }
    }

    /// How many cells deep the slice is.
    fn deep(size: u32) -> u32 {
        (size / 8).max(1)
    }

    /// How often the atom sends a photon in its mean life.
    fn often(&self) -> f64 {
        let settings = settings(&self.now);
        known::mostly_excited(settings.drive, settings.decay, settings.detuning)
    }
}

impl Stage for Shells {
    fn step_time(&self) -> f64 {
        STEP
    }

    fn time(&self) -> f64 {
        self.time
    }

    fn tune(&mut self, _gpu: &GpuContext, now: &Choices) -> Result<()> {
        let other = self.now.knobs[..2] != now.knobs[..2];
        self.now = *now;
        if other {
            self.atom.set(settings(now))?;
            self.other.set(settings(now))?;
            self.delays = Delays::new(BINS, LATEST / BINS as f64);
            self.other_time = 0.0;
        }
        Ok(())
    }

    fn touch(&mut self, touch: Touch, _tool: Tool, _now: &Choices) {
        if touch.first {
            self.atom.look(&mut self.rng);
        }
    }

    fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        steps: u32,
    ) -> Result<()> {
        for _ in 0..steps {
            self.follow();
            // As many more photons as asked for.
            self.owed += f64::from(self.now.knobs[2]) * STEP / (self.often() * STEP).max(1e-6);
        }
        // No picture may wait for the counting for long.
        let more = self.owed.min(60_000.0);
        for _ in 0..more as u64 {
            self.other_time += STEP;
            if self.other.advance(&mut self.other_rng).side {
                let detector = usize::from(self.other_rng.next_f32() < 0.5);
                self.delays.click(self.other_time, detector);
                let to = direction(&mut self.other_rng);
                self.counted.push_back(to);
            }
        }
        self.delays.until(self.other_time);
        for dots in [&mut self.dots, &mut self.counted] {
            dots.drain(..dots.len().saturating_sub(DOTS));
        }
        self.owed = (self.owed - more.floor()).min(1.0);
        // The mean over a cell, or sharp edges would have steps.
        let spacing = 2.0 * FAR / f64::from(self.now.cells);
        let near = (0.6 * spacing / (SPEED * STEP)) as usize;
        let before = self.before.make_contiguous();
        let mean = |i: usize| -> [f32; 2] {
            let part = &before[i.saturating_sub(near)..(i + near + 1).min(before.len())];
            [0, 1].map(|c| part.iter().map(|wave| wave[c]).sum::<f32>() / part.len() as f32)
        };
        let waves: Vec<[f32; 2]> = (0..before.len()).map(mean).collect();
        for (value, cell) in self.values.iter_mut().zip(&self.cells) {
            let wave = waves.get(usize::from(cell.steps)).copied();
            *value = wave.unwrap_or_default().map(|x| x * cell.size);
        }
        gpu.record_write(encoder, &self.buffer, &self.values);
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
        let style = WaveStyle {
            bright: 2.2 * now.bright,
            curve: 1.0,
            density: 1.2,
            turn: 0.0,
            carrier: Vec3::ZERO,
            cut: 0.0,
            skin: 0.0,
            ground: [0.0; 3],
            lines: 0.0,
            background: NIGHT,
        };
        let size = self.now.cells;
        let deep = Self::deep(size);
        let spacing = (2.0 * FAR) as f32 / size as f32;
        let far = -FAR as f32;
        let waves = WaveBuffers {
            values: &self.buffer,
            parts: 1,
            ground: None,
            size: [size, size, deep],
            spacing,
            corner: Vec3::new(far, far, -(deep as f32) * spacing),
        };
        let picture = Picture {
            view,
            width: canvas.width,
            height: canvas.height,
        };
        self.renderer
            .encode(gpu, encoder, picture, camera, &style, waves, &[]);
    }

    fn facts(&self, _now: &Choices) -> Vec<Fact> {
        let clicks: u64 = self.delays.clicks().iter().sum();
        let mut facts = vec![
            Fact::new("Atom excited", format!("{:.3}", self.atom.facts().excited)),
            Fact::new("Photons counted", clicks.to_string()),
        ];
        let often = clicks as f64 / self.other_time.max(STEP);
        let error = libm::sqrt(clicks as f64) / self.other_time.max(STEP);
        facts.push(Fact::known(
            "Photons in 16.2 ns",
            format!("{often:.4} ± {error:.4}"),
            format!("{:.4}", self.often()),
        ));
        if let Some([time, value, error]) = self.delays.values().first() {
            // The mean over the first part, not its middle.
            let within = (0..20).map(|i| {
                let time = time * (f64::from(i) + 0.5) / 10.0;
                known::after_a_photon(f64::from(self.now.knobs[0]), 1.0, time)
            });
            let name = "Pairs within 1.6 ns";
            let value = format!("{value:.3} ± {error:.3}");
            facts.push(if self.now.knobs[1] == 0.0 {
                let formula = within.sum::<f64>() / 20.0;
                Fact::known(name, value, format!("{formula:.3}"))
            } else {
                Fact::new(name, value)
            });
        }
        facts
    }

    fn marks(&self, _now: &Choices) -> Vec<Mark> {
        let white = Color32::from_rgb(226, 234, 246);
        let far = FAR as f32;
        let on = |dots: &VecDeque<Vec3>| dots.iter().map(|to| *to * far).collect();
        let mut marks = vec![
            Mark::Dots(
                on(&self.counted),
                0.8,
                Color32::from_rgba_unmultiplied(150, 170, 200, 90),
            ),
            Mark::Dots(on(&self.dots), 2.2, Color32::from_rgb(205, 232, 255)),
            Mark::Dots(vec![Vec3::ZERO], 4.0, KNOWN),
            Mark::Label(Vec3::Y * 1.1, "Atom".to_owned(), white),
        ];
        if let Some((when, to)) = self.flash {
            let old = (self.time - when) as f32;
            if old < 0.8 {
                let faint = 1.0 - old / 0.8;
                let ring = MEASURED.gamma_multiply(faint);
                marks.push(Mark::Ring(to * far, 4.0 + 14.0 * old, ring));
            }
        }
        marks
    }

    fn plots(&self, _now: &Choices) -> Vec<Plot> {
        let counted = self.delays.values();
        let points = counted
            .iter()
            .map(|point| (point.map(|x| x as f32), MEASURED));
        let mut curves = vec![];
        if self.now.knobs[1] == 0.0 {
            let place = |i: i32| {
                let time = LATEST * f64::from(i) / 200.0;
                let formula = known::after_a_photon(f64::from(self.now.knobs[0]), 1.0, time);
                [time as f32, formula as f32]
            };
            curves.push(((0..=200).map(place).collect(), KNOWN));
        }
        vec![Plot {
            title: "PAIRS BY THE TIME BETWEEN THEM, UP TO 97 NS".to_owned(),
            curves,
            points: points.collect(),
            across: Some([0.0, LATEST as f32]),
            range: Some([0.0, 2.0]),
            ..Plot::default()
        }]
    }

    fn paint(&self, painter: &Painter, area: Rect, _now: &Choices) {
        if area.height() < 260.0 {
            return;
        }
        let radius = 46.0;
        let middle = Pos2::new(area.left() + 12.0 + radius, area.bottom() - radius - 26.0);
        insets::arrow(painter, middle, radius, self.atom.facts().arrow);
    }

    fn dump(&self, out: &mut String) {
        let _ = writeln!(
            out,
            "excited: {:.5}, dots: {}, flying: {}, counted: {:?}",
            self.atom.facts().excited,
            self.dots.len(),
            self.flying.len(),
            self.delays.clicks()
        );
    }
}
