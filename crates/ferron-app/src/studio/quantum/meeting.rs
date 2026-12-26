//! Two cold atoms on a line, which meet. They have one wave together, and its picture is a plane:
//! across is where the first one is, and up is where the second one is.

use std::f64::consts::PI;
use std::fmt::Write as _;

use anyhow::{Context, Result};
use egui::Color32;
use ferron_core::Rng;
use ferron_core::glam::Vec3;
use ferron_gpu::{GpuContext, Later};
use ferron_quantum::{
    Complex, Splitting, Totals, Wave, WaveSettings, each_alone, known, look_at_first,
    schmidt_number,
};
use ferron_view::camera::{Camera, Picture};
use ferron_view::waves::{WaveBuffers, WaveRenderer, WaveStyle};

use super::photon::ground_buffer;
use super::scenes::Unit;
use super::{Choices, Fact, KNOWN, MEASURED, Mark, NIGHT, Plot, Stage, Tool, Touch};
use crate::studio::simulation::{Canvas, Target};

/// The atoms are rubidium 87, and a length of 1 is a micrometre. With Planck's constant that makes all
/// other units.
pub const MILLISECONDS: Unit = Unit {
    name: "ms",
    size: 1.368_483,
    decimals: 2,
};
/// A speed of 1 in millimetres a second.
const SPEED: f64 = 0.730_736;
/// An energy of 1 in nanokelvins.
const ENERGY: f64 = 5.581_53;

/// How long the line is that both are on.
const LONG: f64 = 64.0;
/// Where they start, to both sides of the middle.
const FAR: f64 = 14.0;
/// How far one flies before the next two come.
const FLIGHT: f64 = 40.0;
/// How wide a packet is that flies freely: one standard deviation.
const WIDE: f64 = 2.2;
/// How close they have to be to feel each other. Real atoms only do from much closer, which gives
/// the same two ways: past each other, and back.
const CLOSE: f64 = 0.5;

/// The most cells on each side for which it is worth to count states. The wave has no shorter waves.
const FINE: u32 = 256;
/// Time from one count of the states to the next.
const OFTEN: f64 = 0.06;

/// Points of a curve over time.
const HISTORY: usize = 600;

const FIRST: Color32 = Color32::from_rgb(255, 128, 170);
const SECOND: Color32 = Color32::from_rgb(120, 220, 150);

/// Two atoms, and what was measured on them.
pub struct Meeting {
    wave: Wave,
    now: Choices,
    ground: wgpu::Buffer,
    /// The highest chance by area at the start.
    strongest: f64,
    renderer: WaveRenderer,
    format: wgpu::TextureFormat,
    rng: Rng,
    /// Time before the last start of the solver, since these two set off, and before them.
    before: [f64; 2],
    /// Pairs before this one.
    earlier: u32,
    sums: Later<f32>,
    totals: Option<Totals>,
    /// The energy after the start or the last look.
    energy: Option<f64>,
    field: Later<[f32; 2]>,
    /// When it was copied.
    copied: f64,
    /// How likely each one is at each place.
    alone: [Vec<f64>; 2],
    /// The chance that they have changed sides.
    passed: f64,
    /// How many states each one is in.
    states: f64,
    /// When they were counted last.
    counted: Option<f64>,
    /// Whether the user wants to know where the first one is.
    asked: bool,
    /// Where it was seen, and when.
    seen: Option<[f64; 2]>,
    looks: u32,
    /// The formulas after no meeting, after one, and so on.
    formulas: Vec<[f64; 2]>,
    /// Time, how many states there are, and how many there should be.
    history: Vec<[f64; 3]>,
}

pub fn meeting(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let settings = settings(now);
    let start = start(&settings, now);
    let powers = || start.iter().map(|[a, b]| f64::from(a * a + b * b));
    let strongest = powers().fold(0.0, f64::max) / (powers().sum::<f64>() * settings.volume());
    // What looks solid is where they push each other.
    let ridge = settings.sample(|[x, y, _]| (0.99 * push(x - y)) as f32);
    let potential = potential(&settings, now);
    let wave = Wave::new(gpu, settings, &start, &potential).context("set up the wave")?;
    Ok(Box::new(Meeting {
        wave,
        now: *now,
        ground: ground_buffer(gpu, &ridge),
        strongest,
        renderer: WaveRenderer::new(gpu, format),
        format,
        rng: Rng::new(now.seed.into(), 17),
        before: [0.0; 2],
        earlier: 0,
        sums: Later::new(),
        totals: None,
        energy: None,
        field: Later::new(),
        copied: 0.0,
        alone: [vec![], vec![]],
        passed: 0.0,
        states: 1.0,
        counted: None,
        asked: false,
        seen: None,
        looks: 0,
        formulas: vec![],
        history: vec![],
    }))
}

/// Whether both are in a bowl, and come back.
fn bowl(now: &Choices) -> bool {
    now.pick == 1
}

/// How fast they are when they meet.
fn speed(now: &Choices) -> f64 {
    f64::from(now.knobs[0]) / SPEED
}

/// How often one goes back and forth in the bowl, as an angle by time.
fn swing(now: &Choices) -> f64 {
    speed(now) / FAR
}

/// How wide a packet is at the start. In the bowl it is one that keeps its width.
fn wide(now: &Choices) -> f64 {
    if bowl(now) {
        libm::sqrt(0.5 / swing(now))
    } else {
        WIDE
    }
}

/// How much they push each other at a distance, from 0 to 1.
fn push(apart: f64) -> f64 {
    let cosh = libm::cosh((apart / CLOSE).clamp(-300.0, 300.0));
    1.0 / (cosh * cosh)
}

fn settings(now: &Choices) -> WaveSettings {
    let mut settings = WaveSettings::new([now.cells, now.cells, 1], LONG / f64::from(now.cells));
    settings.splitting = Splitting::Chin;
    let shortest = 2.0 * settings.highest_energy();
    settings.time_step = 2.4 / shortest * f64::from(settings.splitting.motions());
    settings
}

fn potential(settings: &WaveSettings, now: &Choices) -> Vec<f64> {
    let height = f64::from(now.knobs[1]) / ENERGY;
    let steep = if bowl(now) { swing(now) } else { 0.0 };
    settings.sample(|[x, y, _]| 0.5 * steep * steep * (x * x + y * y) + height * push(x - y))
}

/// The wave of both at the start: the first on the left, and the second on the right.
fn start(settings: &WaveSettings, now: &Choices) -> Vec<[f32; 2]> {
    let wide = wide(now);
    let speed = if bowl(now) { 0.0 } else { speed(now) };
    let values = settings.sample(|[x, y, _]| {
        let [u, v] = [(x + FAR) / wide, (y - FAR) / wide];
        Complex::turned(libm::exp(-0.25 * (u * u + v * v)), speed * (x - y))
    });
    values
        .into_iter()
        .map(|c| [c.re as f32, c.im as f32])
        .collect()
}

impl Meeting {
    /// Time since these two set off.
    fn since(&self) -> f64 {
        self.before[0] + self.wave.time()
    }

    /// How often they should have met by a time.
    fn meetings(&self, time: f64) -> usize {
        if bowl(&self.now) {
            (time * swing(&self.now) / PI + 0.5) as usize
        } else {
            usize::from(time * speed(&self.now) > FAR)
        }
    }

    /// The chance that they have changed sides, and how many states each one is in, by formula.
    fn formula(&self, time: f64) -> [f64; 2] {
        let last = self.formulas.last().copied().unwrap_or([0.0, 1.0]);
        let now = self.formulas.get(self.meetings(time));
        now.copied().unwrap_or(last)
    }

    /// Work the formulas out up to the meetings until now.
    fn expect(&mut self, time: f64) {
        let height = f64::from(self.now.knobs[1]) / ENERGY;
        while self.formulas.len() <= self.meetings(time) {
            // Both together are like one particle with half the mass, at a hill that stands still.
            // A bowl makes those parts of a packet faster that are still on their way to the middle.
            let more = if bowl(&self.now) {
                0.25 * swing(&self.now)
            } else {
                0.0
            };
            let passes = |speed: f64| known::through_hill(speed * speed + more, height, CLOSE, 0.5);
            let meetings = self.formulas.len() as u32;
            let [fast, wide] = [speed(&self.now), wide(&self.now)];
            self.formulas
                .push(known::after_meetings(passes, fast, wide, meetings));
        }
    }

    /// Send the next two.
    fn next(&mut self, gpu: &GpuContext) -> Result<()> {
        self.before = [0.0, self.time()];
        self.earlier += 1;
        self.seen = None;
        self.history.clear();
        let start = start(self.wave.settings(), &self.now);
        self.go_on(gpu, &start)
    }

    /// Go on with another wave.
    fn go_on(&mut self, gpu: &GpuContext, field: &[[f32; 2]]) -> Result<()> {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        self.wave.restart(gpu, &mut encoder, field)?;
        gpu.queue.submit(Some(encoder.finish()));
        // Copies that are still on their way belong to the old one.
        self.sums = Later::new();
        self.field = Later::new();
        self.energy = None;
        self.counted = None;
        Ok(())
    }

    /// Find out where the first one is, as well as a camera can.
    fn look(&mut self, gpu: &GpuContext) -> Result<()> {
        let settings = self.wave.settings();
        let (cells, spacing) = (settings.size[0] as usize, settings.spacing);
        let mut field: Vec<Complex> = self.wave.read_field(gpu)?.iter().map(complex).collect();
        let blur = f64::from(self.now.knobs[2]) / spacing;
        let seen = look_at_first(&mut field, cells, blur, &mut self.rng);
        // `Wave::restart` scales the rest up to a whole wave.
        let most = field
            .iter()
            .map(|value| value.power())
            .fold(1e-300, f64::max);
        let scale = 1.0 / libm::sqrt(most);
        let field: Vec<[f32; 2]> = field
            .iter()
            .map(|value| [(value.re * scale) as f32, (value.im * scale) as f32])
            .collect();
        self.before[0] = self.since();
        self.seen = Some([(seen - 0.5 * cells as f64) * spacing, self.before[0]]);
        self.looks += 1;
        self.go_on(gpu, &field)
    }

    /// Go through the wave.
    fn count(&mut self, field: &[[f32; 2]]) {
        let settings = self.wave.settings();
        let cells = settings.size[0] as usize;
        // Every cell for a small grid, and fewer for a large one.
        let apart = (settings.size[0] / FINE).max(1) as usize;
        let rows = field.chunks_exact(cells).step_by(apart);
        let some: Vec<Complex> = rows
            .flat_map(|row| row.iter().step_by(apart).map(complex))
            .collect();
        let wide = cells / apart;
        self.alone = each_alone(&some, wide);
        let [mut all, mut passed] = [0.0; 2];
        for (j, row) in some.chunks_exact(wide).enumerate() {
            for (i, value) in row.iter().enumerate() {
                let chance = value.power();
                all += chance;
                passed += match i.cmp(&j) {
                    std::cmp::Ordering::Less => 0.0,
                    std::cmp::Ordering::Equal => 0.5 * chance,
                    std::cmp::Ordering::Greater => chance,
                };
            }
        }
        self.passed = passed / all;
        if self.counted.is_none_or(|last| self.copied - last >= OFTEN) {
            self.counted = Some(self.copied);
            self.states = schmidt_number(&some, wide);
            let [_, formula] = self.formula(self.copied);
            if self.history.len() >= HISTORY {
                self.history.remove(0);
            }
            self.history.push([self.copied, self.states, formula]);
        }
    }

    /// Where a cell of the lists in `alone` is.
    fn place(&self, cell: usize) -> f64 {
        LONG * ((cell as f64 + 0.5) / self.alone[0].len().max(1) as f64 - 0.5)
    }
}

fn complex(value: &[f32; 2]) -> Complex {
    Complex::new(f64::from(value[0]), f64::from(value[1]))
}

impl Stage for Meeting {
    fn step_time(&self) -> f64 {
        self.wave.settings().time_step
    }

    fn time(&self) -> f64 {
        self.before[1] + self.since()
    }

    fn tune(&mut self, _gpu: &GpuContext, now: &Choices) -> Result<()> {
        self.now = *now;
        Ok(())
    }

    fn touch(&mut self, touch: Touch, _tool: Tool, _now: &Choices) {
        self.asked |= touch.first;
    }

    fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        steps: u32,
    ) -> Result<()> {
        if !bowl(&self.now) && self.since() * speed(&self.now) > FLIGHT {
            self.next(gpu)?;
        }
        if std::mem::take(&mut self.asked) {
            self.look(gpu)?;
        }
        self.wave.encode(gpu, encoder, steps);
        Ok(())
    }

    fn listen(&mut self, gpu: &GpuContext, patient: bool) -> Result<()> {
        if let Some(sums) = self.sums.take(gpu, patient)? {
            let totals = self.wave.totals(&sums);
            self.energy.get_or_insert(totals.kinetic + totals.potential);
            self.totals = Some(totals);
        }
        if let Some(field) = self.field.take(gpu, patient)? {
            self.expect(self.copied);
            self.count(&field);
        }
        Ok(())
    }

    fn watch(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        self.wave.encode_totals(gpu, encoder);
        let len = (self.wave.sums().size() / 4) as usize;
        self.sums.encode(gpu, encoder, self.wave.sums(), 0, len);
        let cells = self.wave.settings().cells();
        if self.field.encode(gpu, encoder, self.wave.field(), 0, cells) {
            self.copied = self.since();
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
        let style = WaveStyle {
            bright: (1.8 / self.strongest) as f32 * now.bright,
            curve: 0.55,
            density: (40.0 / LONG) as f32,
            turn: 0.0,
            carrier: Vec3::ZERO,
            cut: f32::INFINITY,
            skin: 0.0,
            ground: [0.16, 0.17, 0.21],
            lines: 0.0,
            background: NIGHT,
        };
        let waves = WaveBuffers {
            values: self.wave.field(),
            parts: 1,
            ground: Some(&self.ground),
            size: settings.size,
            spacing: settings.spacing as f32,
            corner: Vec3::new(-0.5 * LONG as f32, -0.5 * LONG as f32, 0.0),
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
        let mut facts = vec![];
        let Some(totals) = self.totals else {
            return facts;
        };
        let [passed, states] = self.formula(self.copied);
        // A look takes one of the two ways away, and nothing is as the formulas say after that.
        let known = |name: &str, value: String, formula: String| {
            if self.seen.is_none() {
                Fact::known(name, value, formula)
            } else {
                Fact::new(name, value)
            }
        };
        facts.push(known(
            "Changed sides",
            format!("{:.4}", self.passed),
            format!("{passed:.4}"),
        ));
        facts.push(known(
            "States each is in",
            format!("{:.4}", self.states),
            format!("{states:.4}"),
        ));
        if let Some([at, _]) = self.seen {
            facts.push(Fact::new("First was seen at (µm)", format!("{at:.1}")));
        }
        for (axis, name) in ["First is at (µm)", "Second is at (µm)"]
            .into_iter()
            .enumerate()
        {
            let [at, wide] = [totals.position[axis], totals.spread[axis]];
            facts.push(Fact::new(name, format!("{at:.1} ± {wide:.1}")));
        }
        let kelvin = |energy: f64| format!("{:.2}", energy * ENERGY);
        let energy = totals.kinetic + totals.potential;
        facts.push(Fact::known(
            "Energy (nK)",
            kelvin(energy),
            kelvin(self.energy.unwrap_or(energy)),
        ));
        facts.push(Fact::known(
            "Total chance",
            format!("{:.6}", totals.norm + totals.caught),
            "1",
        ));
        facts
    }

    fn marks(&self, _now: &Choices) -> Vec<Mark> {
        let white = Color32::from_rgb(226, 234, 246);
        let half = (0.5 * LONG) as f32;
        let mut marks = vec![];
        let edge = Color32::from_gray(70);
        for [x, y] in [[1.0, 0.0], [0.0, 1.0]] {
            let ends = [-half, half].map(|t| {
                let [u, v] = [
                    if x > 0.0 { t } else { -half },
                    if y > 0.0 { t } else { -half },
                ];
                Vec3::new(u, v, 0.0)
            });
            marks.push(Mark::Line(ends.to_vec(), 1.0, edge));
        }
        // How likely each one is along its own axis, whatever the other one does.
        let chances = self.alone.iter().flatten().copied();
        let most = chances.fold(1e-12, f64::max);
        for (list, colour, up) in [
            (&self.alone[0], FIRST, false),
            (&self.alone[1], SECOND, true),
        ] {
            let line = list.iter().enumerate().map(|(cell, chance)| {
                let along = self.place(cell) as f32;
                let away = -half - 0.6 - (6.0 * chance / most) as f32;
                if up {
                    Vec3::new(away, along, 0.0)
                } else {
                    Vec3::new(along, away, 0.0)
                }
            });
            marks.push(Mark::Line(line.collect(), 1.6, colour));
        }
        let mut label = |x: f32, y: f32, text: &str, colour| {
            marks.push(Mark::Label(Vec3::new(x, y, 0.0), text.to_owned(), colour));
        };
        label(0.0, -half - 10.5, "Where the first atom is", FIRST);
        label(-half - 7.0, -half - 3.5, "Where the second is", SECOND);
        label(half - 7.0, half - 4.5, "Both in one place", white);
        let share = |part: f64| format!("{:.1}%", 100.0 * part);
        let text = format!("As at the start: {}", share(1.0 - self.passed));
        label(-0.5 * half, half - 4.5, &text, white);
        let text = format!("Changed sides: {}", share(self.passed));
        label(0.5 * half, -half + 2.0, &text, white);
        if let Some([at, when]) = self.seen
            && self.since() - when < 1.5
        {
            let at = at as f32;
            let line = [-half, half].map(|y| Vec3::new(at, y, 0.0));
            marks.push(Mark::Line(line.to_vec(), 1.5, FIRST));
            let text = "The first was seen here".to_owned();
            marks.push(Mark::Label(Vec3::new(at, half + 1.0, 0.0), text, FIRST));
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
        let mut curves = vec![(line(1), MEASURED)];
        if self.seen.is_none() {
            curves.insert(0, (line(2), KNOWN));
        }
        let states = self.history.iter().map(|[_, states, _]| *states);
        let most = states.fold(0.0, f64::max) as f32;
        let round = FLIGHT / speed(now);
        let alone = [0, 1].map(|which| {
            let chances = self.alone[which].iter().enumerate();
            let points = chances.map(|(cell, chance)| [self.place(cell) as f32, *chance as f32]);
            (points.collect(), [FIRST, SECOND][which])
        });
        vec![
            Plot {
                title: "STATES EACH ONE IS IN, OVER TIME".to_owned(),
                curves,
                range: Some([0.9, 1.1 * most.max(2.2)]),
                across: (!bowl(now)).then_some([0.0, round as f32]),
                ..Plot::default()
            },
            Plot {
                title: "BOTH ON THEIR LINE, THE FIRST AND THE SECOND".to_owned(),
                curves: alone.to_vec(),
                ..Plot::default()
            },
        ]
    }

    fn dump(&self, out: &mut String) {
        let _ = writeln!(out, "pair: {}, steps: {}", self.earlier, self.wave.steps());
        let _ = writeln!(out, "sides: {:.4}, states: {:.4}", self.passed, self.states);
        if let Some(totals) = &self.totals {
            let [x, y, _] = totals.position;
            let _ = writeln!(out, "places: {x:.3} {y:.3}");
        }
        let _ = writeln!(out, "looks: {}, seen: {:.2?}", self.looks, self.seen);
    }
}
