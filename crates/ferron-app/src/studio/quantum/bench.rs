//! An optical table that the user can change: photons go through it one after the other, and what the
//! detectors count is next to what they should.

use std::fmt::Write as _;

use anyhow::Result;
use egui::Color32;
use ferron_core::Rng;
use ferron_core::glam::Vec3;
use ferron_gpu::GpuContext;
use ferron_quantum::{
    Beams, Chances, Counts, Kind, Pair, Part, Setting, Table, When, bell, bomb, boson_sampler,
    delayed_choice, dip, eraser, ghz, many_bombs, one_photon, teleport,
};
use ferron_view::beams::{Beam, BeamRenderer};
use ferron_view::camera::{Camera, Picture};
use ferron_view::solids::{SolidRenderer, SolidStyle};
use ferron_view::waves::phases;

use super::models::{HIGH, Models, ahead};
use super::studies::{BARS, Measure, Study, letters};
use super::{Choices, Fact, KNOWN, MEASURED, Mark, Plot, Stage, Tool, Touch, choose};
use crate::studio::simulation::{Canvas, Target};
use crate::studio::widgets::{labeled_slider, section_label};

/// Steps in a second.
const STEPS: f64 = 120.0;
/// With more pulses in a second than this, single ones can't be seen, and beams are drawn as a whole.
const SINGLE: f64 = 4.0;
/// Points of a sweep.
const POINTS: usize = 25;
/// How long a detector shines after a click, in steps.
const FLASH: f64 = 22.0;

/// What can be put on the table.
const PALETTE: [(&str, Kind); 16] = [
    ("Photon", Kind::Photon { angle: 0.0 }),
    (
        "Laser",
        Kind::Laser {
            mean: 1.0,
            angle: 0.0,
        },
    ),
    (
        "Hot lamp",
        Kind::Lamp {
            mean: 1.0,
            angle: 0.0,
        },
    ),
    (
        "Pair",
        Kind::Crystal {
            pair: Pair::Same(0.0),
            apart: 4,
            gain: 0.0,
        },
    ),
    ("Mirror", Kind::Mirror),
    ("Splitter", Kind::Splitter { reflects: 0.5 }),
    ("Polarising splitter", Kind::PolarisingSplitter),
    ("Phase", Kind::Phase { angle: 90.0 }),
    ("Delay", Kind::Delay { length: 1.0 }),
    ("Polariser", Kind::Polariser { angle: 45.0 }),
    ("Half-wave plate", Kind::HalfWave { angle: 22.5 }),
    ("Quarter-wave plate", Kind::QuarterWave { angle: 45.0 }),
    ("Grey glass", Kind::Filter { passes: 0.5 }),
    (
        "Detector",
        Kind::Detector {
            efficiency: 0.9,
            dark: 0.0,
        },
    ),
    ("Bomb", Kind::Bomb { live: true }),
    ("Stop", Kind::Stop),
];

const LETTERS: [&str; 14] = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N",
];

/// A pulse on its way.
#[derive(Clone)]
struct Pulse {
    setting: Setting,
    clicks: u32,
    beams: Beams,
    others: Vec<usize>,
    /// How far light has gone, in distances between holes.
    gone: f64,
    /// Whether one click tells where all light is.
    single: bool,
}

/// One value of a knob, with what was counted there.
struct Point {
    value: f64,
    chances: Chances,
    counts: Counts,
}

/// The table, and everything that was counted on it.
pub struct Bench {
    study: Option<Study>,
    table: Table,
    chances: Option<Chances>,
    /// Why there aren't any.
    trouble: Option<String>,
    counts: Counts,
    rng: Rng,
    steps: u64,
    /// Pulses in a second.
    rate: f64,
    /// Pulses that are due but not sent yet, as a part of one.
    owed: f64,
    pulse: Option<Pulse>,
    /// The setting whose beams show if there are too many pulses for single ones, and until which
    /// step.
    shown: (Beams, Vec<usize>, u64),
    /// When each part has clicked, in steps.
    clicked: Vec<Option<u64>>,
    /// The main number after some pulses: how many, the value and its error.
    history: Vec<[f64; 3]>,
    sweep: Vec<Point>,
    /// How many pulses the sweep got.
    swept: usize,
    /// Whether to go through the values of the sweep instead of staying at one.
    sweeping: bool,
    /// The part that the user has hold of, or did last.
    chosen: Option<usize>,
    dragging: bool,
    /// Which of the [`PALETTE`] to put on the table.
    palette: usize,
    solids: SolidRenderer,
    beams: BeamRenderer,
    models: Models,
    wheel: Vec<[f32; 3]>,
    /// How the last plate of the teleportation hears about the clicks, while it doesn't.
    news: Option<(Kind, When)>,
    format: wgpu::TextureFormat,
}

/// The ready tables.
pub fn fringe(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let table = with_phase(one_photon(), 60.0);
    Ok(Bench::boxed(gpu, now, table, Some(Study::Fringe)))
}

pub fn choice(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let table = delayed_choice();
    Ok(Bench::boxed(gpu, now, table, Some(Study::Choice)))
}

pub fn erase(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let table = with_phase(eraser(), 90.0);
    Ok(Bench::boxed(gpu, now, table, Some(Study::Eraser)))
}

/// Set the phase between the two ways, in degrees.
fn with_phase(mut table: Table, angle: f64) -> Table {
    if let Some(part) = table.named("phase") {
        table.parts[part].kind.set(0, angle);
    }
    table
}

pub fn meet(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    Ok(Bench::boxed(gpu, now, dip(), Some(Study::Dip)))
}

pub fn pairs(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let mut table = bell();
    if now.pick == 1
        && let Some(source) = table.named("source")
    {
        table.parts[source].kind = Kind::Crystal {
            pair: Pair::Plain,
            apart: 4,
            gain: 0.0,
        };
    }
    Ok(Bench::boxed(gpu, now, table, Some(Study::Bell)))
}

pub fn touchy(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let rounds = now.knobs[1] as u8;
    let (table, study) = if rounds < 2 {
        (bomb(), Study::Bomb)
    } else {
        (many_bombs(rounds), Study::ManyBombs)
    };
    Ok(Bench::boxed(gpu, now, table, Some(study)))
}

pub fn three(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    Ok(Bench::boxed(gpu, now, ghz(), Some(Study::Three)))
}

pub fn beam(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let table = teleport(f64::from(now.knobs[1]));
    Ok(Bench::boxed(gpu, now, table, Some(Study::Teleport)))
}

pub fn sampler(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let table = boson_sampler();
    Ok(Bench::boxed(gpu, now, table, Some(Study::Sampler)))
}

pub fn empty(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let mut table = Table::new([20, 12]);
    let laser = Kind::Laser {
        mean: 1.0,
        angle: 45.0,
    };
    let detector = Kind::Detector {
        efficiency: 0.9,
        dark: 0.0,
    };
    table.put(Part::new([2, 5], laser));
    table.put(Part::new([9, 5], Kind::PolarisingSplitter).turned(2));
    table.put(Part::new([16, 5], detector).named("A"));
    table.put(Part::new([9, 9], detector).named("B"));
    Ok(Bench::boxed(gpu, now, table, None))
}

impl Bench {
    fn boxed(
        gpu: &GpuContext,
        now: &Choices,
        table: Table,
        study: Option<Study>,
    ) -> Box<dyn Stage> {
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let mut bench = Self {
            study,
            table,
            chances: None,
            trouble: None,
            counts: Counts::default(),
            rng: Rng::new(now.seed.into(), 14),
            steps: 0,
            rate: f64::from(now.knobs[0]),
            // The first one starts right away.
            owed: 1.0,
            pulse: None,
            shown: (Beams::default(), vec![], 0),
            clicked: vec![],
            history: vec![],
            sweep: vec![],
            swept: 0,
            sweeping: false,
            chosen: None,
            dragging: false,
            palette: 4,
            solids: SolidRenderer::new(gpu, format),
            beams: BeamRenderer::new(gpu, format),
            models: Models::new(gpu),
            wheel: phases().to_vec(),
            news: None,
            format,
        };
        bench.changed();
        Box::new(bench)
    }

    /// Work everything out again after a change of the table.
    fn changed(&mut self) {
        self.counts = Counts::default();
        self.history.clear();
        self.pulse = None;
        self.clicked = vec![None; self.table.parts.len()];
        self.shown.2 = 0;
        match self.table.chances() {
            Ok(chances) => {
                self.chances = Some(chances);
                self.trouble = None;
            }
            Err(trouble) => {
                self.chances = None;
                self.trouble = Some(trouble.to_string());
            }
        }
        self.sweep.clear();
        self.swept = 0;
        self.start_sweep();
    }

    /// Prepare the points of a sweep.
    fn start_sweep(&mut self) {
        let Some(sweep) = self.study.and_then(Study::sweep) else {
            return;
        };
        let Some(part) = self.table.named(sweep.part) else {
            return;
        };
        if self.chances.is_none() {
            return;
        }
        let mut table = self.table.clone();
        for i in 0..POINTS {
            let [low, high] = sweep.range;
            let value = low + (high - low) * i as f64 / (POINTS - 1) as f64;
            table.parts[part].kind.set(0, value);
            let Ok(chances) = table.chances() else {
                self.sweep.clear();
                return;
            };
            self.sweep.push(Point {
                value,
                chances,
                counts: Counts::default(),
            });
        }
    }

    /// The middle of a hole, as high as light goes.
    fn place(&self, [x, y]: [i32; 2]) -> Vec3 {
        let [wide, high] = self.table.size.map(|n| (n - 1) as f32 * 0.5);
        Vec3::new(x as f32 - wide, HIGH, high - y as f32)
    }

    /// The hole under a pointer.
    fn hole(&self, touch: &Touch) -> Option<[i32; 2]> {
        let hand = touch.at;
        // Where the line of sight comes to the height of the parts.
        let far = (HIGH * 0.7 - hand.at.y) / hand.along.y;
        if !far.is_finite() || far <= 0.0 {
            return None;
        }
        let at = hand.at + hand.along * far;
        let [wide, high] = self.table.size.map(|n| (n - 1) as f32 * 0.5);
        let hole = [(at.x + wide).round() as i32, (high - at.z).round() as i32];
        self.table.has(hole).then_some(hole)
    }

    /// The part closest to a hole, if one is close.
    fn near(&self, hole: [i32; 2]) -> Option<usize> {
        let away = |part: &Part| (0..2).map(|i| (part.at[i] - hole[i]).pow(2)).sum::<i32>();
        let parts = self.table.parts.iter().enumerate();
        parts
            .map(|(i, part)| (away(part), i))
            .min()
            .filter(|(away, _)| *away <= 2)
            .map(|(_, i)| i)
    }

    fn remove(&mut self, part: usize) {
        // Others may listen to its clicks.
        let listens = |other: &Part| match &other.other {
            Some((_, When::Clicks { watched, .. })) => watched.contains(&part),
            _ => false,
        };
        for other in &mut self.table.parts {
            if listens(other) {
                other.other = None;
            }
        }
        self.table.remove(part);
        self.chosen = None;
        self.changed();
    }

    /// The parts that have their other setting for these coins and clicks.
    fn others(&self, setting: Setting, clicks: u32) -> Vec<usize> {
        let mut others = self.table.tossed(setting);
        let Some(chances) = &self.chances else {
            return others;
        };
        for (i, part) in self.table.parts.iter().enumerate() {
            if let Some((_, When::Clicks { watched, sets })) = &part.other {
                let seen = clicks & chances.bits(watched);
                if sets.iter().any(|set| chances.bits(set) == seen) {
                    others.push(i);
                }
            }
        }
        others
    }

    /// Whether a single photon is all the light there is.
    fn single(&self) -> bool {
        let sources = || self.table.parts.iter().filter(|part| part.kind.shines());
        sources().count() == 1 && sources().all(|part| matches!(part.kind, Kind::Photon { .. }))
    }

    /// One step of the clock.
    fn step(&mut self) {
        self.steps += 1;
        if self.chances.is_none() {
            return;
        }
        if self.rate <= SINGLE {
            self.fly();
            return;
        }
        self.pulse = None;
        self.owed += self.rate / STEPS;
        let due = self.owed as u32;
        self.owed -= f64::from(due);
        let mut last = None;
        self.go_through(due);
        if let Some(chances) = &self.chances {
            for _ in 0..due {
                let run = chances.draw(&mut self.rng);
                self.counts.add(run);
                last = Some(run);
            }
        }
        if let Some((setting, clicks)) = last {
            self.click(clicks);
            if self.steps >= self.shown.2 {
                let others = self.others(setting, clicks);
                self.shown = (self.table.beams(&others), others, self.steps + 90);
            }
        }
        if due > 0 {
            self.remember();
        }
    }

    /// Send pulses through the table with all values of the sweep, as many for each.
    fn go_through(&mut self, pulses: u32) {
        if !self.sweeping || self.sweep.is_empty() {
            return;
        }
        for _ in 0..pulses {
            let point = &mut self.sweep[self.swept % POINTS];
            point.counts.add(point.chances.draw(&mut self.rng));
            self.swept += 1;
        }
    }

    /// Follow a single pulse.
    fn fly(&mut self) {
        if let Some(mut pulse) = self.pulse.take() {
            let longest = pulse.beams.longest();
            // The next pulse starts after the last light has arrived.
            let before = pulse.gone;
            pulse.gone += (longest + 3.0) * self.rate / STEPS;
            let arrived = |after: f64| before < after && pulse.gone >= after;
            if let Some(chances) = &self.chances {
                for landing in &pulse.beams.landings {
                    let bit = chances.bits(&[landing.part]);
                    if pulse.clicks & bit != 0 && arrived(landing.after) {
                        self.clicked[landing.part] = Some(self.steps);
                    }
                }
                // Clicks without any light.
                let landed = |part: &usize| pulse.beams.landings.iter().any(|l| l.part == *part);
                for part in &chances.detectors {
                    let bit = chances.bits(&[*part]);
                    if pulse.clicks & bit != 0 && !landed(part) && arrived(longest) {
                        self.clicked[*part] = Some(self.steps);
                    }
                }
            }
            if arrived(longest) {
                self.counts.add((pulse.setting, pulse.clicks));
                self.go_through(1);
                self.remember();
            }
            if pulse.gone < longest + 3.0 {
                self.pulse = Some(pulse);
                return;
            }
        }
        let Some(chances) = &self.chances else {
            return;
        };
        let (setting, clicks) = chances.draw(&mut self.rng);
        let others = self.others(setting, clicks);
        self.pulse = Some(Pulse {
            setting,
            clicks,
            beams: self.table.beams(&others),
            others,
            gone: 0.0,
            single: self.single(),
        });
    }

    fn click(&mut self, clicks: u32) {
        if let Some(chances) = &self.chances {
            for (bit, part) in chances.detectors.iter().enumerate() {
                if clicks >> bit & 1 == 1 {
                    self.clicked[*part] = Some(self.steps);
                }
            }
        }
    }

    /// Keep the main number for the plot, less and less often.
    fn remember(&mut self) {
        let total = self.counts.total() as f64;
        let last = self.history.last().map_or(0.0, |last| last[0]);
        if total < last * 1.12 + 1.0 {
            return;
        }
        if let Some(measures) = self.counted()
            && let Some(Measure { share, .. }) = measures.first()
        {
            self.history.push([total, share.value, share.error]);
        }
    }

    fn counted(&self) -> Option<Vec<Measure>> {
        let chances = self.chances.as_ref()?;
        let runs = |setting| self.counts.runs(setting).collect();
        self.study?.measures(&self.table, chances, &runs)
    }

    fn exact(&self) -> Option<Vec<Measure>> {
        let chances = self.chances.as_ref()?;
        let runs = |setting| chances.runs(setting).collect();
        self.study?.measures(&self.table, chances, &runs)
    }

    /// Light on the table, as the renderer wants it.
    fn lights(&self, bright: f32) -> Vec<Beam> {
        let mut lights = vec![];
        let (beams, gone) = match &self.pulse {
            Some(pulse) => (&pulse.beams, Some(pulse.gone)),
            None => (&self.shown.0, None),
        };
        // Where a click has shown a single photon, there is no light anywhere else.
        let found = self.pulse.as_ref().is_some_and(|pulse| {
            pulse.single
                && pulse.beams.landings.iter().any(|landing| {
                    let bits = self.chances.as_ref().map_or(0, |c| c.bits(&[landing.part]));
                    pulse.clicks & bits != 0 && pulse.gone > landing.after
                })
        });
        for (segment, glow) in beams.segments.iter().zip(&beams.glows) {
            let photons = glow.photons as f32;
            if gone.is_some() && photons > 2e-3 {
                // All ways that light can go, very faint, so that the eye finds them.
                lights.push(Beam {
                    from: self.place(segment.from).to_array(),
                    to: self.place(segment.to).to_array(),
                    wide: 0.03,
                    strong: 0.07,
                    colour: [0.45, 0.55, 0.75],
                    ..Beam::default()
                });
            }
            if photons < 2e-3 || found || self.chances.is_none() {
                continue;
            }
            let turns = glow.phase as f32 / std::f32::consts::TAU;
            let hue = self.wheel[(turns.rem_euclid(1.0) * 255.0) as usize];
            let sure = glow.sure as f32;
            let colour = hue.map(|c| 0.55 * (1.0 - sure) + c * sure);
            let [from, to] = [segment.from, segment.to].map(|hole| self.place(hole).to_array());
            // The eye sees less of a difference than there is.
            let strong = bright * libm::powf(photons.min(4.0), 0.6);
            lights.push(Beam {
                from,
                wide: 0.05,
                to,
                strong: if gone.is_some() {
                    1.5 * strong
                } else {
                    0.55 * strong
                },
                colour,
                long: if gone.is_some() { 0.55 } else { 0.0 },
                gone: gone.map_or(0.0, |gone| {
                    // Slanted ways are longer than they are high and wide.
                    (gone - segment.start) as f32
                }),
                _pad: [0.0; 3],
            });
        }
        for (part, clicked) in self.clicked.iter().enumerate() {
            let Some(shine) = self.shine(*clicked) else {
                continue;
            };
            let at = self.place(self.table.parts[part].at).to_array();
            let bomb = matches!(self.table.parts[part].kind, Kind::Bomb { .. });
            lights.push(Beam {
                from: at,
                to: at,
                wide: if bomb { 0.5 } else { 0.22 },
                strong: shine * if bomb { 2.5 } else { 0.8 },
                colour: if bomb {
                    [1.0, 0.35, 0.08]
                } else {
                    [0.35, 1.0, 0.5]
                },
                ..Beam::default()
            });
        }
        lights
    }

    /// How much a detector still shines after its last click.
    fn shine(&self, clicked: Option<u64>) -> Option<f32> {
        let since = (self.steps - clicked?) as f64;
        (since < FLASH).then_some((1.0 - since / FLASH) as f32)
    }

    /// The way that light goes through a part, or into it.
    fn through(&self, beams: &Beams, part: usize) -> Vec3 {
        let at = self.table.parts[part].at;
        let segment = beams.segments.iter().find(|segment| segment.to == at);
        segment.map_or(Vec3::X, |segment| ahead(2 * segment.direction))
    }

    /// The part whose settings show in the panel.
    fn chosen(&self) -> Option<usize> {
        let main = self.study.and_then(Study::sweep);
        self.chosen
            .or_else(|| self.table.named(main?.part))
            .filter(|part| *part < self.table.parts.len())
    }
}

/// What a part is called.
fn name(kind: &Kind) -> &'static str {
    match kind {
        Kind::Gap => "Nothing",
        Kind::Photon { .. } => "Photon source",
        Kind::Laser { .. } => "Laser",
        Kind::Lamp { .. } => "Hot lamp",
        Kind::Crystal { .. } => "Pair source",
        Kind::Mirror => "Mirror",
        Kind::Splitter { .. } => "Beam splitter",
        Kind::PolarisingSplitter => "Polarising splitter",
        Kind::Phase { .. } => "Phase plate",
        Kind::Delay { .. } => "Delay",
        Kind::Polariser { .. } => "Polariser",
        Kind::HalfWave { .. } => "Half-wave plate",
        Kind::QuarterWave { .. } => "Quarter-wave plate",
        Kind::Filter { .. } => "Grey glass",
        Kind::Detector { .. } => "Detector",
        Kind::Bomb { .. } => "Bomb",
        Kind::Stop => "Stop",
    }
}

impl Stage for Bench {
    fn step_time(&self) -> f64 {
        1.0 / STEPS
    }

    fn time(&self) -> f64 {
        self.steps as f64 / STEPS
    }

    fn tune(&mut self, _gpu: &GpuContext, now: &Choices) -> Result<()> {
        self.rate = f64::from(now.knobs[0]);
        if self.study == Some(Study::Teleport) {
            if let Some(plate) = self.table.named("news")
                && self.news.is_some() == now.on
            {
                std::mem::swap(&mut self.news, &mut self.table.parts[plate].other);
                self.changed();
            }
        } else {
            self.sweeping = now.on;
        }
        Ok(())
    }

    /// What the user built stays.
    fn reseed(&mut self, seed: u32) -> bool {
        self.rng = Rng::new(seed.into(), 14);
        self.changed();
        true
    }

    fn touch(&mut self, touch: Touch, tool: Tool, _now: &Choices) {
        if touch.last {
            self.dragging = false;
            return;
        }
        let Some(hole) = self.hole(&touch) else {
            return;
        };
        if !touch.first {
            if let Some(part) = self.chosen
                && self.dragging
                && self.table.part_at(hole).is_none()
            {
                self.table.parts[part].at = hole;
                self.changed();
            }
            return;
        }
        let near = self.near(hole);
        match tool {
            Tool::Move | Tool::Pull | Tool::Look => {
                self.chosen = near;
                self.dragging = near.is_some();
            }
            Tool::Turn => {
                self.chosen = near;
                if let Some(part) = near {
                    let part = &mut self.table.parts[part];
                    // Light only goes in eight directions.
                    let by = if part.kind.shines() { 2 } else { 1 };
                    part.turn = (part.turn + by) % 16;
                    self.changed();
                }
            }
            Tool::Remove => {
                if let Some(part) = near {
                    self.remove(part);
                }
            }
            Tool::Add => {
                let (_, kind) = PALETTE[self.palette];
                let mut part = Part::new(hole, kind);
                if matches!(
                    kind,
                    Kind::Mirror | Kind::Splitter { .. } | Kind::PolarisingSplitter
                ) {
                    part.turn = 2;
                }
                if matches!(kind, Kind::Detector { .. }) {
                    let free = LETTERS.iter().find(|name| self.table.named(name).is_none());
                    part.name = free.copied().unwrap_or("");
                }
                if self.table.part_at(hole).is_none() {
                    self.chosen = Some(self.table.put(part));
                    self.dragging = true;
                    self.changed();
                } else {
                    self.chosen = near;
                }
            }
        }
    }

    fn encode(
        &mut self,
        _gpu: &GpuContext,
        _encoder: &mut wgpu::CommandEncoder,
        steps: u32,
    ) -> Result<()> {
        for _ in 0..steps {
            self.step();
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
            self.solids = SolidRenderer::new(gpu, format);
            self.beams = BeamRenderer::new(gpu, format);
            self.format = format;
        }
        if self.shown.0.segments.is_empty() || self.shown.2 == 0 {
            let others = self.table.tossed(0);
            self.shown = (self.table.beams(&others), others, 1);
        }
        let (beams, others) = match &self.pulse {
            Some(pulse) => (&pulse.beams, &pulse.others),
            None => (&self.shown.0, &self.shown.1),
        };
        let kinds = self.table.kinds(others);
        let things: Vec<_> = self
            .table
            .parts
            .iter()
            .enumerate()
            .map(|(i, part)| {
                let lit = self.shine(self.clicked[i]).unwrap_or(0.0);
                let place = self.place(part.at);
                (kinds[i], part.turn, place, self.through(beams, i), lit)
            })
            .collect();
        self.models.clear();
        self.models.table(self.table.size);
        for (kind, turn, at, along, lit) in things {
            self.models.part(&kind, turn, at, along, lit);
        }
        let lights = self.lights(now.bright);
        let picture = Picture {
            view,
            width: canvas.width,
            height: canvas.height,
        };
        let batches = self.models.batches();
        let style = SolidStyle {
            background: [0.010, 0.013, 0.02],
            floor: None,
            stage: (
                Vec3::ZERO,
                0.55 * self.table.size[0].max(self.table.size[1]) as f32,
            ),
        };
        self.solids
            .encode(gpu, encoder, picture, camera, &style, &batches);
        self.beams
            .encode(gpu, encoder, picture, camera, Some(0.0), &batches, &lights);
    }

    fn facts(&self, _now: &Choices) -> Vec<Fact> {
        let mut facts = vec![Fact::new("Pulses", self.counts.total().to_string())];
        if let Some(trouble) = &self.trouble {
            facts.push(Fact::new(trouble.clone(), ""));
            return facts;
        }
        let Some(chances) = &self.chances else {
            return facts;
        };
        let counts = |share: ferron_quantum::Share| {
            if share.of > 0.0 {
                format!("{:.3} ±{:.3}", share.value, share.error)
            } else {
                "nothing yet".to_owned()
            }
        };
        if let (Some(counted), Some(exact)) = (self.counted(), self.exact()) {
            if self.study == Some(Study::Sampler) {
                let of = self.counts.total().max(1) as f64;
                let off = |setting| {
                    let mut left: Vec<f64> = chances.runs(setting).map(|(_, c)| c).collect();
                    for (clicks, count) in self.counts.runs(setting) {
                        left[clicks as usize] -= count / of;
                    }
                    left.iter().map(|part| 0.5 * part.abs()).sum::<f64>()
                };
                facts.push(Fact::known(
                    "Distance from exact",
                    format!("{:.4}", off(0)),
                    "0",
                ));
            }
            let shown = if self.study == Some(Study::Sampler) {
                6
            } else {
                5
            };
            for (counted, exact) in counted.iter().zip(&exact).take(shown) {
                facts.push(Fact::known(
                    counted.name.clone(),
                    counts(counted.share),
                    format!("{:.4}", exact.share.value),
                ));
            }
            return facts;
        }
        // A table of the user's own: how often each detector clicks, and all pairs together.
        let total = self.counts.total().max(1) as f64;
        let settings = 0..chances.settings;
        for (bit, part) in chances.detectors.iter().enumerate().take(8) {
            let name = match self.table.parts[*part].name {
                "" => name(&self.table.parts[*part].kind),
                name => name,
            };
            let sum = |runs: &dyn Fn(Setting) -> Vec<(u32, f64)>| -> f64 {
                let all = settings.clone().flat_map(runs);
                all.filter(|(c, _)| c >> bit & 1 == 1).map(|(_, w)| w).sum()
            };
            let counted = sum(&|s| self.counts.runs(s).collect()) / total;
            let exact = sum(&|s| chances.runs(s).collect()) / f64::from(chances.settings);
            facts.push(Fact::known(
                format!("{name} clicks"),
                // Without a sign for a zero.
                format!("{:.4}", counted + 0.0),
                format!("{:.4}", exact + 0.0),
            ));
        }
        facts
    }

    fn marks(&self, _now: &Choices) -> Vec<Mark> {
        let mut marks = vec![];
        let Some(chances) = &self.chances else {
            return marks;
        };
        let white = Color32::from_rgb(226, 234, 246);
        let total = self.counts.total();
        for (bit, part) in chances.detectors.iter().enumerate() {
            let Part { name, at, kind, .. } = &self.table.parts[*part];
            let clicks: f64 = (0..chances.settings)
                .flat_map(|setting| self.counts.runs(setting))
                .filter(|(clicks, _)| clicks >> bit & 1 == 1)
                .map(|(_, count)| count)
                .fold(0.0, |sum, count| sum + count);
            let name = if matches!(kind, Kind::Bomb { .. }) {
                "Bomb"
            } else {
                name
            };
            let text = if total > 0 {
                format!("{name} {clicks}")
            } else {
                (*name).to_owned()
            };
            let above = self.place(*at) + Vec3::Y * 0.75;
            marks.push(Mark::Label(above, text, white));
        }
        if let Some(part) = self.chosen
            && let Some(part) = self.table.parts.get(part)
        {
            marks.push(Mark::Ring(self.place(part.at), 17.0, KNOWN));
        }
        marks
    }

    fn plots(&self, now: &Choices) -> Vec<Plot> {
        let Some(study) = self.study else {
            return vec![];
        };
        if study == Study::Sampler {
            let (Some(counted), Some(exact)) = (self.counted(), self.exact()) else {
                return vec![];
            };
            let at = |i: usize| i as f32 + 0.5;
            let bars = counted.iter().enumerate();
            let points = exact.iter().enumerate();
            return vec![Plot {
                title: format!("THE {BARS} LIKELIEST RESULTS, AND THEIR EXACT CHANCES"),
                bars: (
                    bars.map(|(i, m)| [at(i), m.share.value as f32]).collect(),
                    1.0,
                ),
                points: points
                    .map(|(i, m)| ([at(i), m.share.value as f32, 0.0], KNOWN))
                    .collect(),
                ..Plot::default()
            }];
        }
        if let (Some(sweep), false) = (study.sweep(), self.sweep.is_empty()) {
            let mut plot = Plot {
                title: sweep.title.to_owned(),
                range: Some([0.0, if study == Study::Dip { 0.55 } else { 1.0 }]),
                ..Plot::default()
            };
            let colours = [
                KNOWN,
                Color32::from_rgb(130, 226, 150),
                Color32::from_rgb(226, 140, 226),
            ];
            let of = |point: &Point, counted: bool| {
                let runs = |setting| -> Vec<(u32, f64)> {
                    if counted {
                        point.counts.runs(setting).collect()
                    } else {
                        point.chances.runs(setting).collect()
                    }
                };
                study.measures(&self.table, &point.chances, &runs)
            };
            let many = sweep.shown.len() > 1;
            for (&shown, colour) in sweep.shown.iter().zip(colours) {
                let mut curve = vec![];
                for point in &self.sweep {
                    if let Some(measures) = of(point, false) {
                        curve.push([point.value as f32, measures[shown].share.value as f32]);
                    }
                    if now.on
                        && let Some(measures) = of(point, true)
                        && measures[shown].share.of > 0.0
                    {
                        let share = measures[shown].share;
                        let at = [point.value, share.value, share.error].map(|x| x as f32);
                        plot.points.push((at, if many { colour } else { MEASURED }));
                    }
                }
                // The points are far enough apart to see corners between them.
                plot.curves.push((smooth(&curve), colour));
            }
            // Where the knob is now, with all its counts.
            if let Some(part) = self.table.named(sweep.part)
                && let Some((_, value)) = self.table.parts[part].kind.knobs().first()
                && let Some(measures) = self.counted()
                && measures[sweep.shown[0]].share.of > 0.0
                && !now.on
            {
                let share = measures[sweep.shown[0]].share;
                let at = [*value, share.value, share.error].map(|x| x as f32);
                plot.points.push((at, MEASURED));
            }
            return vec![plot];
        }
        let exact = self.exact().and_then(|all| all.into_iter().next());
        let (Some(exact), Some(last)) = (exact, self.history.last()) else {
            return vec![];
        };
        if last[0] < 2.0 {
            return vec![];
        }
        let log = |pulses: f64| libm::log10(pulses) as f32;
        let across = [0.0, log(last[0]).max(1.0)];
        let line = |value: f32| across.map(|x| [x, value]).to_vec();
        let mut curves = vec![(line(exact.share.value as f32), KNOWN)];
        let limits = study.limits().iter();
        curves.extend(limits.map(|limit| (line(*limit), Color32::from_gray(120))));
        let title = match study {
            Study::Bell => "S BY PULSES ×10 EACH. GREY: MOST WITHOUT QUANTUM",
            Study::Three => "SUM BY PULSES ×10 EACH. GREY: MOST WITHOUT QUANTUM",
            _ => "THE FIRST NUMBER BY PULSES, ×10 EACH",
        };
        let top = if study == Study::Bell {
            // What the four numbers could add up to at all.
            4.0
        } else if exact.share.value > 1.0 {
            1.35 * exact.share.value
        } else {
            1.0
        };
        vec![Plot {
            title: title.to_owned(),
            curves,
            points: self
                .history
                .iter()
                .map(|[pulses, value, error]| {
                    ([log(*pulses), *value as f32, *error as f32], MEASURED)
                })
                .collect(),
            across: Some(across),
            range: Some([0.0, top as f32]),
            ..Plot::default()
        }]
    }

    fn controls(&mut self, ui: &mut egui::Ui, tool: Tool, _now: &Choices) {
        if tool == Tool::Add {
            section_label(ui, "PART TO ADD");
            choose(ui, PALETTE.iter().map(|(name, _)| *name), &mut self.palette);
        }
        let Some(part) = self.chosen() else {
            return;
        };
        let kind = self.table.parts[part].kind;
        section_label(ui, &name(&kind).to_uppercase());
        let mut changed = false;
        for (i, (knob, mut value)) in kind.knobs().into_iter().enumerate() {
            let [low, high] = knob.range;
            if labeled_slider(ui, knob.name, &mut value, low..=high, false) {
                self.table.parts[part].kind.set(i, value);
                changed = true;
            }
        }
        if let Kind::Crystal { pair, .. } = kind {
            let all = [Pair::Same(0.0), Pair::Opposite(180.0), Pair::Plain];
            let mut picked = all.iter().position(|other| *other == pair).unwrap_or(0);
            let names = ["Same", "Opposite", "Not entangled"].into_iter();
            if choose(ui, names, &mut picked)
                && let Kind::Crystal { pair, .. } = &mut self.table.parts[part].kind
            {
                *pair = all[picked];
                changed = true;
            }
        }
        section_label(ui, "ALL PHOTONS");
        let moved = labeled_slider(ui, "Alike", &mut self.table.alike, 0.0..=1.0, false);
        let long = labeled_slider(
            ui,
            "Photon length",
            &mut self.table.coherence,
            0.01..=5.0,
            true,
        );
        if changed || moved || long {
            self.changed();
        }
    }

    fn dump(&self, out: &mut String) {
        for part in &self.table.parts {
            let _ = writeln!(out, "part: {:?} {} {:?}", part.at, part.turn, part.kind);
        }
        if let Some(trouble) = &self.trouble {
            let _ = writeln!(out, "trouble: {trouble}");
        }
        let _ = writeln!(out, "pulses: {}", self.counts.total());
        if let Some(chances) = &self.chances {
            for setting in 0..chances.settings {
                for (clicks, count) in self.counts.runs(setting) {
                    let names = letters(&self.table, chances, clicks);
                    let _ = writeln!(out, "clicks: {setting} {names} {count}");
                }
            }
        }
    }
}

/// More points between those of a curve, by the polynomials of Catmull and Rom.
fn smooth(points: &[[f32; 2]]) -> Vec<[f32; 2]> {
    let mut all = vec![];
    for i in 0..points.len().saturating_sub(1) {
        let at = |j: isize| {
            let j = (i as isize + j).clamp(0, points.len() as isize - 1);
            points[j as usize]
        };
        let [a, b, c, d] = [at(-1), at(0), at(1), at(2)];
        for step in 0..5 {
            let t = step as f32 / 5.0;
            let value = |k: usize| {
                b[k] + 0.5
                    * t
                    * (c[k] - a[k]
                        + t * (2.0 * a[k] - 5.0 * b[k] + 4.0 * c[k] - d[k]
                            + t * (3.0 * (b[k] - c[k]) + d[k] - a[k])))
            };
            all.push([b[0] + t * (c[0] - b[0]), value(1)]);
        }
    }
    all.extend(points.last());
    all
}
