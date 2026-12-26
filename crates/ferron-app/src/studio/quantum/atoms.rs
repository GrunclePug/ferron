//! Light between two mirrors, alone or with an atom, as Wigner's picture of all its amplitudes.

use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::fmt::Write as _;

use anyhow::Result;
use egui::{Color32, Painter, Pos2, Rect, Vec2};
use ferron_core::Rng;
use ferron_core::glam::Vec3;
use ferron_gpu::GpuContext;
use ferron_quantum::{AtomFacts, AtomSettings, Complex, Light, LightState, Mixture, Run, known};
use ferron_view::camera::{Camera, Picture};
use ferron_view::ramps::{Ramp, swinging};
use ferron_view::relief::{Heights, ReliefRenderer, ReliefStyle};

use super::scenes::Unit;
use super::{Choices, Fact, KNOWN, MEASURED, Mark, NIGHT, Plot, Stage, Tool, Touch, insets};
use crate::studio::simulation::{Canvas, Target};

/// How far the picture goes to each side in the world.
pub const HALF: f64 = 5.5;
/// How high a value of 1 is.
const TALL: f64 = 2.6;
/// Places of the picture between two of Wigner's function.
pub const FINE: usize = 3;
/// Points of a curve over time, and the least time between two of them.
const HISTORY: usize = 1400;
const APART: f64 = 0.039;
/// How often a detector's phase goes around in a time of 1.
const SWEEP: f64 = 0.12;

/// Times by the coupling of rubidium with 50 electron shells filled below its own to one photon between
/// mirrors: their energy goes back and forth 47,000 times a second (Brune and others, 1996).
pub const MICROSECONDS: Unit = Unit {
    name: "µs",
    size: 6.773,
    decimals: 1,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Form {
    /// An atom and a few photons.
    Swing,
    /// An atom and the light of a laser.
    Revival,
    /// Light in two states at once.
    Cat,
    Squeezed,
}

/// All that can happen at once, or one of it.
enum What {
    All(Box<Mixture>),
    One(Box<Run>),
}

impl What {
    fn light(&self) -> Light {
        match self {
            Self::All(all) => all.light(),
            Self::One(run) => run.light(),
        }
    }

    fn facts(&self) -> AtomFacts {
        match self {
            Self::All(all) => all.facts(),
            Self::One(run) => run.facts(),
        }
    }

    fn settings(&self) -> &AtomSettings {
        match self {
            Self::All(all) => all.settings(),
            Self::One(run) => run.settings(),
        }
    }

    fn set(&mut self, settings: AtomSettings) -> Result<()> {
        match self {
            Self::All(all) => all.set(settings)?,
            Self::One(run) => run.set(settings)?,
        }
        Ok(())
    }

    fn push(&mut self, by: Complex) {
        match self {
            Self::All(all) => all.push(by),
            Self::One(run) => run.push(by),
        }
    }

    fn look(&mut self, rng: &mut Rng) -> bool {
        match self {
            Self::All(all) => all.look(rng),
            Self::One(run) => run.look(rng),
        }
    }
}

pub struct Mirrors {
    form: Form,
    now: Choices,
    what: What,
    rng: Rng,
    time: f64,
    /// How much of the light is left after what leaked out.
    left: f64,
    /// Photons that got out through a mirror and to the side, in a single run.
    lost: [usize; 2],
    /// Chances for the numbers of photons at the start.
    start: Vec<f64>,
    /// Whether nobody pushed the light or looked at the atom.
    clean: bool,
    /// Whether nothing got lost so far.
    whole: bool,
    /// What the last look at the atom found.
    found: Option<bool>,
    /// Where the pointer was, as an amplitude.
    held: Option<[f64; 2]>,
    /// Time, what was measured, and what it should be.
    history: Vec<[f64; 3]>,
    /// When the swings were back for the first time.
    returned: Option<f64>,
    /// The same for what a detector with this phase saw: the phase and the amplitude.
    seen: Vec<[f64; 2]>,
    next: usize,
    /// Looks of the detector that are due.
    owed: f64,
    /// Wigner's function in the middle, and how much of it is negative.
    middle: f64,
    negative: f64,
    chances: Vec<f64>,
    facts: AtomFacts,
    light: Light,
    heights: Vec<f32>,
    side: usize,
    spacing: f64,
    ramp: Ramp,
    renderer: ReliefRenderer,
    format: wgpu::TextureFormat,
}

pub fn swing(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    Mirrors::boxed(gpu, now, Form::Swing)
}

pub fn revival(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    Mirrors::boxed(gpu, now, Form::Revival)
}

pub fn cat(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    Mirrors::boxed(gpu, now, Form::Cat)
}

pub fn squeezed(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    Mirrors::boxed(gpu, now, Form::Squeezed)
}

/// Weights of the four places around one that is `t` after the second (Catmull and Rom, 1974).
fn weights(t: f32) -> [f32; 4] {
    let a = t * t;
    let b = a * t;
    [
        0.5 * (-b + 2.0 * a - t),
        0.5 * (3.0 * b - 5.0 * a + 2.0),
        0.5 * (-3.0 * b + 4.0 * a + t),
        0.5 * (b - a),
    ]
}

/// The middle of a square of numbers, `half` places to each side, with `FINE` places for each.
pub fn closer(values: &[f32], cells: usize, half: usize) -> (Vec<f32>, usize) {
    let side = 2 * half * FINE + 1;
    let from = cells / 2 - half;
    let places: Vec<(usize, [f32; 4])> = (0..side)
        .map(|i| (from + i / FINE, weights((i % FINE) as f32 / FINE as f32)))
        .collect();
    let near = |line: &dyn Fn(usize) -> f32, (low, weights): &(usize, [f32; 4])| -> f32 {
        let part = |(i, weight): (usize, &f32)| {
            let place = (low + i).saturating_sub(1).min(cells - 1);
            weight * line(place)
        };
        weights.iter().enumerate().map(part).sum()
    };
    let mut rows = Vec::with_capacity(cells * side);
    for row in values.chunks_exact(cells) {
        rows.extend(places.iter().map(|place| near(&|i| row[i], place)));
    }
    let mut all = Vec::with_capacity(side * side);
    for place in &places {
        all.extend((0..side).map(|column| near(&|i| rows[i * side + column], place)));
    }
    (all, side)
}

impl Mirrors {
    fn boxed(gpu: &GpuContext, now: &Choices, form: Form) -> Result<Box<dyn Stage>> {
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let mut rng = Rng::new(now.seed.into(), 17);
        let (what, start) = Self::begin(form, now, &mut rng)?;
        let mut mirrors = Self {
            form,
            now: *now,
            facts: what.facts(),
            light: what.light(),
            what,
            rng,
            time: 0.0,
            left: 1.0,
            lost: [0; 2],
            start,
            clean: true,
            whole: true,
            found: None,
            held: None,
            history: vec![],
            returned: None,
            seen: vec![],
            next: 0,
            owed: 0.0,
            middle: 0.0,
            negative: 0.0,
            chances: vec![],
            heights: vec![],
            side: 0,
            spacing: 1.0,
            // Blue below 0, where no chance can be.
            ramp: swinging(0.70, 0.165),
            renderer: ReliefRenderer::new(gpu, format),
            format,
        };
        mirrors.picture();
        Ok(Box::new(mirrors))
    }

    fn settings(form: Form, now: &Choices) -> AtomSettings {
        let knob = |i: usize| f64::from(now.knobs[i]);
        let levels = match form {
            Form::Swing => 24,
            Form::Cat => 40,
            Form::Revival | Form::Squeezed => 64,
        };
        let atom = matches!(form, Form::Swing | Form::Revival);
        AtomSettings {
            detuning: if form == Form::Swing { knob(3) } else { 0.0 },
            leak: knob(1),
            decay: if atom { knob(2) } else { 0.0 },
            ..AtomSettings::new(levels, if atom { 1.0 } else { 0.0 }, 0.02)
        }
    }

    /// How far the picture goes as an amplitude.
    fn reach(&self) -> f64 {
        match self.form {
            Form::Swing => 4.0,
            Form::Revival => 6.8,
            Form::Cat => 4.6,
            Form::Squeezed => 5.2,
        }
    }

    /// The light at the start: its middle, how much it is squeezed, and the quiet direction.
    fn squeezing(now: &Choices) -> (f64, f64, f64) {
        // Tenths of a decade of the noise's power.
        let squeeze = f64::from(now.knobs[0]) * std::f64::consts::LN_10 / 20.0;
        match now.pick {
            0 => (0.0, squeeze, 0.0),
            1 => (2.2, squeeze, 0.0),
            _ => (2.2, squeeze, FRAC_PI_2),
        }
    }

    fn begin(form: Form, now: &Choices, rng: &mut Rng) -> Result<(What, Vec<f64>)> {
        let first = f64::from(now.knobs[0]);
        let light = match form {
            Form::Swing => LightState::Number(first.round() as usize),
            Form::Revival => LightState::Laser(libm::sqrt(first).into()),
            Form::Cat => match now.pick {
                0 => LightState::Cat {
                    middle: first.into(),
                    phase: 0.0,
                },
                1 => LightState::Cat {
                    middle: first.into(),
                    phase: PI,
                },
                _ => LightState::Number(5),
            },
            Form::Squeezed => {
                let (middle, squeeze, angle) = Self::squeezing(now);
                LightState::Squeezed {
                    middle: middle.into(),
                    squeeze,
                    angle,
                }
            }
        };
        let atom = match form {
            Form::Swing | Form::Revival => [Complex::ZERO, Complex::ONE],
            Form::Cat | Form::Squeezed => [Complex::ONE, Complex::ZERO],
        };
        let settings = Self::settings(form, now);
        let start = Light::new(settings.levels, light).chances();
        let what = if now.on {
            What::One(Box::new(Run::new(settings, light, atom, rng)?))
        } else {
            What::All(Box::new(Mixture::new(settings, light, atom)?))
        };
        Ok((what, start))
    }

    fn has_atom(&self) -> bool {
        matches!(self.form, Form::Swing | Form::Revival)
    }

    /// What the curve of the scene should be now, if there is a formula for it.
    fn formula(&self) -> Option<f64> {
        if !self.clean {
            return None;
        }
        match self.form {
            Form::Swing | Form::Revival => self.whole.then(|| {
                let settings = self.what.settings();
                known::still_excited_in(
                    &self.start,
                    settings.coupling,
                    settings.detuning,
                    self.time,
                )
            }),
            Form::Cat if self.now.on => {
                // Each photon that leaves turns even into odd.
                let odd = self.now.pick != 0;
                let turned = self.lost[0] % 2 == 1;
                Some(if odd == turned { 1.0 } else { -1.0 })
            }
            Form::Cat if self.now.pick == 2 => {
                let turn = 1.0 - 2.0 * self.left;
                Some(turn * turn * turn * turn * turn)
            }
            Form::Cat => {
                let photons = f64::from(self.now.knobs[0]) * f64::from(self.now.knobs[0]);
                let sign = if self.now.pick == 0 { 1.0 } else { -1.0 };
                // How much both states of the cat look alike, and what is left of their stripes.
                let alike = libm::exp(-2.0 * photons * self.left);
                let stripes = libm::exp(-2.0 * photons * (1.0 - self.left));
                Some((alike + sign * stripes) / (1.0 + sign * libm::exp(-2.0 * photons)))
            }
            Form::Squeezed => None,
        }
    }

    /// The middle and the spread that a detector with a phase should find.
    fn expected(&self, angle: f64) -> [f64; 2] {
        let (middle, squeeze, quiet) = Self::squeezing(&self.now);
        let (sin, cos) = libm::sincos(angle - quiet);
        let spread = cos * cos * libm::exp(-2.0 * squeeze) + sin * sin * libm::exp(2.0 * squeeze);
        let spread = self.left * spread + 1.0 - self.left;
        let mean = middle * libm::sqrt(self.left) * libm::cos(angle);
        [mean, 0.5 * libm::sqrt(spread)]
    }

    /// Bring everything that shows up to date.
    fn picture(&mut self) {
        self.light = self.what.light();
        self.facts = self.what.facts();
        self.chances = self.light.chances();
        let wigner = self.light.wigner(self.now.cells as usize);
        self.middle = f64::from(wigner.values[wigner.cells * wigner.cells / 2 + wigner.cells / 2]);
        self.negative = wigner.negative();
        let half = ((self.reach() / wigner.spacing).ceil() as usize).min(wigner.cells / 2 - 1);
        (self.heights, self.side) = closer(&wigner.values, wigner.cells, half);
        self.spacing = wigner.spacing / FINE as f64 * HALF / self.reach();
    }

    fn remember(&mut self) {
        if self
            .history
            .last()
            .is_some_and(|last| self.time < last[0] + APART)
        {
            return;
        }
        let measured = match self.form {
            Form::Swing | Form::Revival => self.what.facts().excited,
            Form::Cat => {
                let chances = self.what.light().chances();
                let sign = |n: usize| if n.is_multiple_of(2) { 1.0 } else { -1.0 };
                let parts = chances.iter().enumerate();
                parts.map(|(n, chance)| sign(n) * chance).sum()
            }
            Form::Squeezed => return,
        };
        if self.history.len() >= HISTORY && self.form != Form::Cat {
            // Swings that are drawn too coarsely look like others, so the oldest go.
            self.history.remove(0);
        } else if self.history.len() >= HISTORY {
            // Half as fine, twice as long.
            let mut keep = false;
            self.history.retain(|_| {
                keep = !keep;
                keep
            });
        }
        let formula = self.formula().unwrap_or(f64::NAN);
        self.history.push([self.time, measured, formula]);
        if self.form == Form::Revival && self.returned.is_none() {
            self.returned = self.back();
        }
    }

    /// When the swings were strongest again, after they were gone.
    fn back(&self) -> Option<f64> {
        let [_, expected] = known::collapse_and_revival(f64::from(self.now.knobs[0]), 1.0);
        if self.time < 1.3 * expected {
            return None;
        }
        let near = self.history.iter();
        let near = near.filter(|[time, ..]| (0.7..1.3).contains(&(time / expected)));
        let sums = near.fold([0.0; 2], |[much, sum], [time, excited, _]| {
            let swing = 2.0 * excited - 1.0;
            let swing = swing * swing * swing * swing;
            [much + swing, sum + swing * time]
        });
        (sums[0] > 1e-6).then(|| sums[1] / sums[0])
    }

    /// The amplitude under the pointer.
    fn amplitude(&self, touch: &Touch) -> Option<[f64; 2]> {
        let hand = touch.at;
        let far = -hand.at.y / hand.along.y;
        if !far.is_finite() || far <= 0.0 {
            return None;
        }
        let at = hand.at + hand.along * far;
        let by = self.reach() / HALF;
        Some([f64::from(at.x) * by, f64::from(-at.z) * by])
    }

    /// The phase of the detector now.
    fn phase(&self) -> f64 {
        (self.time * SWEEP).fract() * TAU
    }

    /// Two numbers from a bell curve (Box and Muller, 1958).
    fn bell(&mut self) -> f64 {
        let size = f64::from(1.0 - self.rng.next_f32()).max(1e-12);
        let turn = f64::from(self.rng.next_f32());
        libm::sqrt(-2.0 * libm::log(size)) * libm::cos(TAU * turn)
    }
}

impl Stage for Mirrors {
    fn step_time(&self) -> f64 {
        self.what.settings().time_step
    }

    fn time(&self) -> f64 {
        self.time
    }

    fn tune(&mut self, _gpu: &GpuContext, now: &Choices) -> Result<()> {
        let other = self.now.on != now.on;
        let cells = self.now.cells != now.cells;
        self.now = *now;
        if other {
            // A single run can't come from a mixture, so both start over.
            let (what, start) = Self::begin(self.form, now, &mut self.rng)?;
            (self.what, self.start) = (what, start);
            (self.time, self.left, self.lost) = (0.0, 1.0, [0; 2]);
            (self.clean, self.whole, self.found) = (true, true, None);
            self.history.clear();
            self.returned = None;
            self.seen.clear();
        } else {
            self.what.set(Self::settings(self.form, now))?;
        }
        if other || cells {
            self.picture();
        }
        Ok(())
    }

    fn touch(&mut self, touch: Touch, tool: Tool, _now: &Choices) {
        if tool == Tool::Look {
            if touch.first {
                self.found = Some(self.what.look(&mut self.rng));
                self.clean = false;
                self.picture();
            }
            return;
        }
        let Some(at) = self.amplitude(&touch) else {
            return;
        };
        if let Some(before) = self.held.filter(|_| !touch.first) {
            let by = [at[0] - before[0], at[1] - before[1]];
            // There is no room for light that is much stronger.
            let room = 0.35 * self.what.settings().levels as f64;
            let after = self.facts.amplitude + Complex::new(by[0], by[1]);
            let far = libm::hypot(by[0], by[1]);
            let fits = self.facts.photons < room || after.power() < self.facts.amplitude.power();
            if far > 0.0 && fits {
                let by = Complex::new(by[0], by[1]) * (1.0_f64.min(0.6 / far));
                self.what.push(by);
                self.clean = false;
                self.picture();
            }
        }
        self.held = (!touch.last).then_some(at);
    }

    fn encode(
        &mut self,
        _gpu: &GpuContext,
        _encoder: &mut wgpu::CommandEncoder,
        steps: u32,
    ) -> Result<()> {
        let settings = *self.what.settings();
        for _ in 0..steps {
            match &mut self.what {
                What::All(all) => all.advance(1),
                What::One(run) => {
                    let escaped = run.advance(&mut self.rng);
                    self.lost[0] += escaped.mirror;
                    self.lost[1] += usize::from(escaped.side);
                }
            }
            self.time += settings.time_step;
            self.left *= libm::exp(-settings.leak * settings.time_step);
            self.whole &= settings.leak == 0.0 && settings.decay == 0.0;
            self.remember();
            if self.form == Form::Squeezed {
                self.owed += f64::from(self.now.knobs[2]) * settings.time_step;
            }
        }
        if steps > 0 {
            self.picture();
        }
        // Looks at the end of the step, spread over the phases that went by.
        while self.owed >= 1.0 {
            self.owed -= 1.0;
            let back = f64::from(self.rng.next_f32()) * f64::from(steps) * settings.time_step;
            let angle = self.phase() - back * SWEEP * TAU;
            let (mean, spread) = self.light.along(angle);
            let middle = (mean * Complex::turned(1.0, -angle)).re;
            let value = middle + libm::sqrt(spread.max(0.0)) * self.bell();
            let look = [angle.rem_euclid(TAU), value];
            if self.seen.len() < 3000 {
                self.seen.push(look);
            } else {
                self.seen[self.next] = look;
                self.next = (self.next + 1) % self.seen.len();
            }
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
            self.renderer = ReliefRenderer::new(gpu, format);
            self.format = format;
        }
        let picture = Picture {
            view,
            width: canvas.width,
            height: canvas.height,
        };
        let most = 0.9 / now.bright;
        let style = ReliefStyle {
            tall: TALL as f32,
            ramp: &self.ramp,
            range: [-most, most],
            gloss: 0.45,
            lines: (HALF / self.reach()) as f32,
            reach: HALF as f32,
            background: NIGHT,
        };
        let spacing = self.spacing as f32;
        let heights = Heights {
            values: &self.heights,
            size: [self.side as u32; 2],
            spacing,
            // The light without photons is in the middle of the picture.
            centre: Vec3::new(0.5 * spacing, 0.0, -0.5 * spacing),
        };
        self.renderer
            .encode(gpu, encoder, picture, camera, &style, heights);
    }

    fn facts(&self, now: &Choices) -> Vec<Fact> {
        let mut facts = vec![];
        let atom = &self.facts;
        let known = |name: &str, value: f64, formula: Option<f64>| {
            // Without a sign for a zero.
            let show = |x: f64| format!("{:.4}", if x.abs() < 5e-5 { 0.0 } else { x });
            match formula {
                Some(formula) => Fact::known(name, show(value), show(formula)),
                None => Fact::new(name, show(value)),
            }
        };
        match self.form {
            Form::Swing | Form::Revival => {
                let formula = self.formula();
                facts.push(known("Atom excited", atom.excited, formula));
                let start: f64 = {
                    let parts = self.start.iter().enumerate();
                    parts.map(|(n, chance)| n as f64 * chance).sum()
                };
                let photons = formula.map(|excited| start + 1.0 - excited);
                facts.push(known("Photons", atom.photons, photons));
                let [x, y, z] = atom.arrow;
                let long = libm::sqrt(x * x + y * y + z * z);
                facts.push(Fact::new("Atom's arrow, length", format!("{long:.3}")));
                if self.form == Form::Revival {
                    let [_, again] = known::collapse_and_revival(f64::from(now.knobs[0]), 1.0);
                    let back = self.returned.filter(|_| self.clean);
                    facts.push(Fact::known(
                        "Swings are back (µs)",
                        back.map_or("wait".to_owned(), |back| {
                            format!("{:.1}", back * MICROSECONDS.size)
                        }),
                        format!("{:.1}", again * MICROSECONDS.size),
                    ));
                }
                if let Some(found) = self.found {
                    let found = if found { "excited" } else { "ground" };
                    facts.push(Fact::new("Last look at the atom", found));
                }
            }
            Form::Cat => {
                facts.push(known("In the middle", self.middle, self.formula()));
                facts.push(known("Photons", atom.photons, None));
                let left = format!("{:.1} %", 100.0 * self.left);
                facts.push(Fact::new("Light that is left", left));
            }
            Form::Squeezed => {
                let (_, squeeze, quiet) = Self::squeezing(now);
                let decibel = |spread: f64| 10.0 * libm::log10(4.0 * spread);
                for (name, turn) in [("Least noise (dB)", 0.0), ("Most noise (dB)", FRAC_PI_2)] {
                    let (_, spread) = self.light.along(quiet + turn);
                    let [_, width] = self.expected(quiet + turn);
                    let value = format!("{:.2}", decibel(spread));
                    facts.push(if self.clean {
                        let formula = decibel(width * width);
                        Fact::known(name, value, format!("{formula:.2}"))
                    } else {
                        Fact::new(name, value)
                    });
                }
                let (middle, ..) = Self::squeezing(now);
                let sinh = libm::sinh(squeeze);
                let photons = self.left * (middle * middle + sinh * sinh);
                let formula = self.clean.then_some(photons);
                facts.push(known("Photons", atom.photons, formula));
                facts.push(Fact::new("Looks", self.seen.len().to_string()));
            }
        }
        if self.form != Form::Squeezed {
            facts.push(Fact::new("Below zero", format!("{:.4}", self.negative)));
        }
        if now.on {
            facts.push(Fact::new("Photons that left", self.lost[0].to_string()));
            if self.has_atom() {
                facts.push(Fact::new("To the side", self.lost[1].to_string()));
            }
        }
        let total = format!("{:.6}", atom.total);
        facts.push(Fact::known("Total chance", total, "1"));
        facts
    }

    fn marks(&self, _now: &Choices) -> Vec<Mark> {
        let white = Color32::from_rgb(226, 234, 246);
        let mut marks = vec![];
        if self.form == Form::Squeezed {
            let (sin, cos) = libm::sincos(self.phase());
            let end = 0.97 * Vec3::new(cos as f32, 0.0, -sin as f32) * HALF as f32;
            let up = Vec3::Y * 0.02;
            marks.push(Mark::Line(vec![up - end, up + end], 1.5, KNOWN));
            marks.push(Mark::Label(end * 1.06, "Detector".to_owned(), white));
        }
        if let Some([x, y]) = self.held {
            let by = HALF / self.reach();
            let at = Vec3::new((x * by) as f32, 0.0, (-y * by) as f32);
            marks.push(Mark::Ring(at, 12.0, KNOWN));
        }
        marks
    }

    fn plots(&self, _now: &Choices) -> Vec<Plot> {
        let line = |which: usize| -> Vec<[f32; 2]> {
            let points = self.history.iter().filter(|point| point[which].is_finite());
            points
                .map(|point| [point[0] as f32, point[which] as f32])
                .collect()
        };
        let over_time = |title: &str, range: [f32; 2], across: Option<[f32; 2]>| Plot {
            title: title.to_owned(),
            curves: vec![(line(2), KNOWN), (line(1), MEASURED)],
            range: Some(range),
            across,
            ..Plot::default()
        };
        vec![match self.form {
            Form::Swing => over_time("ATOM EXCITED, OVER TIME", [-0.05, 1.05], None),
            Form::Revival => {
                let [_, again] = known::collapse_and_revival(f64::from(self.now.knobs[0]), 1.0);
                let from = self.history.first().map_or(0.0, |first| first[0]);
                let end = self.time.max(from + 1.4 * again);
                let across = Some([from, end].map(|time| time as f32));
                over_time("ATOM EXCITED, OVER TIME", [-0.05, 1.05], across)
            }
            Form::Cat => over_time("HEIGHT IN THE MIDDLE, OVER TIME", [-1.1, 1.1], None),
            Form::Squeezed => {
                let reach = 5.0;
                let edge = |side: f64| -> Vec<[f32; 2]> {
                    let place = |i: i32| {
                        let angle = f64::from(i) / 90.0 * TAU;
                        let [mean, width] = self.expected(angle);
                        [angle as f32, (mean + side * width) as f32]
                    };
                    (0..=90).map(place).collect()
                };
                let looks = self.seen.iter();
                let looks =
                    looks.map(|[angle, value]| ([*angle as f32, *value as f32, 0.0], MEASURED));
                let curves = if self.clean {
                    vec![(edge(-1.0), KNOWN), (edge(1.0), KNOWN)]
                } else {
                    vec![]
                };
                Plot {
                    title: "WHAT A DETECTOR SEES, BY ITS PHASE".to_owned(),
                    points: looks.collect(),
                    curves,
                    across: Some([0.0, TAU as f32]),
                    range: Some([-reach, reach]),
                    ..Plot::default()
                }
            }
        }]
    }

    fn paint(&self, painter: &Painter, area: Rect, _now: &Choices) {
        if area.height() < 260.0 {
            return;
        }
        let mut left = area.left() + 12.0;
        if self.has_atom() {
            let radius = 46.0;
            let middle = Pos2::new(left + radius, area.bottom() - radius - 26.0);
            insets::arrow(painter, middle, radius, self.facts.arrow);
            left += 2.0 * radius + 34.0;
        }
        let bars = Rect::from_min_size(
            Pos2::new(left, area.bottom() - 112.0),
            Vec2::new(190.0, 76.0),
        );
        insets::photons(painter, bars, &self.chances);
    }

    fn dump(&self, out: &mut String) {
        let facts = &self.facts;
        let _ = writeln!(
            out,
            "excited: {:.5}, photons: {:.5}, total: {:.6}",
            facts.excited, facts.photons, facts.total
        );
        let _ = writeln!(
            out,
            "middle: {:.4}, below zero: {:.4}, lost: {:?}",
            self.middle, self.negative, self.lost
        );
        let _ = writeln!(
            out,
            "clean: {}, found: {:?}, looks: {}",
            self.clean,
            self.found,
            self.seen.len()
        );
    }
}
