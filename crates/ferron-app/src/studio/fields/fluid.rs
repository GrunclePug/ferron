//! Fluids of light: a wide beam in hot rubidium, seen across its way. The way ahead takes the place of
//! time, and since the vapour bends bright light apart, the light moves as a superfluid does.

use std::f32::consts::TAU;

use anyhow::Result;
use egui::Color32;
use ferron_core::glam::Vec2;
use ferron_fields::known::{Fluid, Waterfall, Whirls};
use ferron_fields::{Dent, Paraxial, ParaxialSettings, ParaxialTotals};
use ferron_gpu::{GpuContext, Later};
use ferron_view::camera::{Camera, Picture};
use ferron_view::phases::{self, PhaseBuffers, PhaseRenderer, PhaseStyle};
use ferron_view::ramps::Ramp;

use super::{Choices, Fact, KNOWN, MEASURED, Mark, Plot, Stage, Tool, Touch};
use crate::studio::simulation::{Canvas, Target};

/// The radians of light for each micrometre, at rubidium's line of 780 nm.
const WAVE: f32 = TAU / 0.78;

/// How far the fluid needs to get back to its brightness, in micrometres. The brightness there is 1.
pub const HEALING: f32 = 16.0;

/// Pictures between two copies of the light.
const RARELY: u64 = 6;

/// Behind everything.
const BACKGROUND: [f32; 3] = [0.002, 0.0025, 0.004];

/// The speed of sound: how far to the side for each unit of length ahead.
fn sound() -> f32 {
    1.0 / (WAVE * HEALING)
}

/// How far ahead sound needs to go one [`HEALING`] to the side.
fn unit() -> f32 {
    HEALING / sound()
}

/// The fluid with a brightness of 1.
pub fn still() -> Fluid {
    Fluid {
        wave: WAVE.into(),
        bend: -f64::from(sound() * sound()),
        bright: 1.0,
    }
}

/// Light that comes back in at the other ends.
pub fn vapour([wide, high]: [f32; 2], cells: u32) -> ParaxialSettings {
    let spacing = wide / cells as f32;
    let size = [cells, (high / spacing).round() as u32];
    ParaxialSettings {
        bend: -sound() * sound(),
        open: [false; 2],
        ..ParaxialSettings::new(size, spacing, WAVE)
    }
}

/// How the light looks.
#[derive(Debug, Clone, Copy)]
struct Look {
    /// A brightness that looks strong.
    strong: f32,
    relief: f32,
    /// How wide and how deep the dent is that the pointer makes.
    brush: f32,
    depth: f32,
}

impl Default for Look {
    fn default() -> Self {
        Self {
            strong: 1.75,
            relief: 2.0,
            brush: 40.0,
            depth: 1.5,
        }
    }
}

/// What came back from the GPU.
#[derive(Debug, Default)]
struct Shot {
    totals: ParaxialTotals,
    /// How far ahead that was.
    totals_at: f64,
    /// The light, if the scene wants it.
    light: Vec<[f32; 2]>,
    light_at: f64,
}

/// What is special about a scene.
trait Plan {
    /// The dents for the next `ahead`.
    fn dents(&mut self, _light: &Paraxial, _ahead: f32, _now: &Choices) -> Vec<Dent> {
        vec![]
    }

    /// What the pointer does, if that isn't what it does elsewhere.
    fn touch(&mut self, _at: Vec2) -> bool {
        false
    }

    /// How long the glass with the vapour is. Where it ends, the picture begins again where light comes
    /// in.
    fn cell(&self) -> f64 {
        f64::INFINITY
    }

    /// The picture begins again.
    fn restart(&mut self) {}

    /// Something came back: totals, or the light itself if `light`.
    fn see(&mut self, _settings: &ParaxialSettings, _shot: &Shot, _light: bool) {}

    fn facts(&self, light: &Paraxial, now: &Choices) -> Vec<Fact>;

    fn marks(&self, _light: &Paraxial) -> Vec<Mark> {
        vec![]
    }

    fn plot(&self) -> Option<Plot> {
        None
    }
}

/// Light across its way, with a plan.
struct Sheet {
    light: Paraxial,
    /// The light as it comes in.
    start: Vec<[f32; 2]>,
    plan: Box<dyn Plan>,
    look: Look,
    shot: Shot,
    totals: Later<f32>,
    totals_at: f64,
    /// Whether the plan wants the light itself.
    reads: bool,
    copy: Later<f32>,
    copy_at: f64,
    frames: u64,
    /// The choices of the last [`Stage::tune`].
    now: Option<Choices>,
    /// Where the pointer is and where it was, for the next steps only.
    finger: Option<[Vec2; 2]>,
    /// Whether it did something, so that formulas don't hold any more.
    changed: bool,
    ramp: Ramp,
    /// Created by the first draw.
    renderer: Option<PhaseRenderer>,
}

impl Sheet {
    /// A stage whose light starts as `start` says for each place.
    fn stage(
        gpu: &GpuContext,
        light: Paraxial,
        plan: Box<dyn Plan>,
        look: Look,
        reads: bool,
        start: impl Fn([f64; 2]) -> [f64; 2],
    ) -> Result<Box<dyn Stage>> {
        let [wide, high] = light.settings().size;
        let spacing = f64::from(light.settings().spacing);
        let at = |i: u32| (f64::from(i) + 0.5) * spacing;
        let values: Vec<[f32; 2]> = (0..high)
            .flat_map(|y| (0..wide).map(move |x| [x, y]))
            .map(|place| start(place.map(at)).map(|part| part as f32))
            .collect();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        light.encode_values(gpu, &mut encoder, &values)?;
        gpu.queue.submit(Some(encoder.finish()));
        Ok(Box::new(Self {
            light,
            start: values,
            plan,
            look,
            shot: Shot::default(),
            totals: Later::default(),
            totals_at: 0.0,
            reads,
            copy: Later::default(),
            copy_at: 0.0,
            frames: 0,
            now: None,
            finger: None,
            changed: false,
            ramp: phases::icy(),
            renderer: None,
        }))
    }
}

impl Stage for Sheet {
    fn clock(&self) -> &'static str {
        "Way ahead"
    }

    fn step_time(&self) -> f64 {
        self.light.settings().step.into()
    }

    fn time(&self) -> f64 {
        self.light.ahead()
    }

    fn steps(&self) -> u64 {
        self.light.steps()
    }

    fn tune(&mut self, _gpu: &GpuContext, now: &Choices) -> Result<()> {
        self.now = Some(*now);
        Ok(())
    }

    fn touch(&mut self, touch: Touch, _tool: Tool, _now: &Choices) -> Result<()> {
        let [from, to] = [touch.from, touch.to].map(|hand| hand.at.truncate());
        if !self.plan.touch(to) {
            self.finger = Some(match self.finger {
                Some([first, _]) => [first, to],
                None => [from, to],
            });
            self.changed = true;
        }
        Ok(())
    }

    fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        steps: u32,
    ) -> Result<()> {
        if steps == 0 {
            return Ok(());
        }
        if self.light.ahead() >= self.plan.cell() {
            self.light.encode_start(encoder);
            self.light.encode_values(gpu, encoder, &self.start)?;
            self.plan.restart();
        }
        let ahead = steps as f32 * self.light.settings().step;
        let mut dents = match &self.now {
            Some(now) => self.plan.dents(&self.light, ahead, now),
            None => vec![],
        };
        if let Some([from, to]) = self.finger.take() {
            dents.push(Dent {
                at: from,
                along: Vec2::ZERO,
                slope: (to - from) / ahead,
                width: self.look.brush,
                depth: -self.look.depth * sound() * sound(),
            });
        }
        self.light.set_dents(&dents);
        self.light.encode(gpu, encoder, steps);
        Ok(())
    }

    fn listen(&mut self, gpu: &GpuContext, patient: bool) -> Result<()> {
        // What is older than the last start is of no use.
        let fresh = |at: f64| at <= self.light.ahead();
        if let Some(values) = self.totals.take(gpu, patient)?
            && fresh(self.totals_at)
        {
            self.shot.totals = self.light.totals_from(std::array::from_fn(|i| values[i]));
            self.shot.totals_at = self.totals_at;
            self.plan.see(self.light.settings(), &self.shot, false);
        }
        if let Some(values) = self.copy.take(gpu, patient)?
            && fresh(self.copy_at)
        {
            self.shot.light = values.as_chunks::<2>().0.to_vec();
            self.shot.light_at = self.copy_at;
            self.plan.see(self.light.settings(), &self.shot, true);
        }
        Ok(())
    }

    fn watch(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        let ahead = self.light.ahead();
        self.light.encode_totals(gpu, encoder);
        if self.totals.encode(gpu, encoder, self.light.totals(), 0, 8) {
            self.totals_at = ahead;
        }
        if self.reads && self.frames.is_multiple_of(RARELY) {
            let count = 2 * self.light.settings().size.iter().product::<u32>() as usize;
            if self
                .copy
                .encode(gpu, encoder, self.light.values(), 0, count)
            {
                self.copy_at = ahead;
            }
        }
        self.frames += 1;
    }

    fn draw(&mut self, target: Target<'_>, canvas: &Canvas, camera: &Camera, now: &Choices) {
        let settings = self.light.settings();
        self.renderer
            .get_or_insert_with(|| PhaseRenderer::new(target.gpu, target.format))
            .encode(
                target.gpu,
                target.encoder,
                Picture {
                    view: target.view,
                    width: canvas.width,
                    height: canvas.height,
                },
                camera,
                &PhaseStyle {
                    strong: self.look.strong / now.bright,
                    ramp: &self.ramp,
                    hues: if now.mean { 1.0 } else { 0.0 },
                    relief: self.look.relief,
                    background: BACKGROUND,
                },
                PhaseBuffers {
                    values: self.light.values(),
                    size: settings.size,
                    spacing: settings.spacing,
                },
            );
    }

    fn facts(&self, now: &Choices) -> Vec<Fact> {
        let mut facts = self.plan.facts(&self.light, now);
        if self.changed {
            for fact in &mut facts {
                fact.known = None;
            }
        }
        facts
    }

    fn marks(&self, _now: &Choices) -> Vec<Mark> {
        self.plan.marks(&self.light)
    }

    fn plot(&self, _now: &Choices) -> Option<Plot> {
        self.plan.plot()
    }
}

/// A vortex: where it is, and whether it turns left.
pub type Whirl = (Vec2, bool);

/// All vortices that are surrounded by light.
pub fn whirls(settings: &ParaxialSettings, light: &[[f32; 2]]) -> Vec<Whirl> {
    let [wide, high] = settings.size.map(|cells| cells as usize);
    let at = |x: usize, y: usize| Vec2::from_array(light[x % wide + wide * (y % high)]);
    let far = (2.0 * HEALING / settings.spacing).round() as usize;
    let mut found = vec![];
    for y in 0..high {
        for x in 0..wide {
            let [a, b, c, d] = [at(x, y), at(x + 1, y), at(x + 1, y + 1), at(x, y + 1)];
            // Both parts have to change their sign in between.
            let (least, most) = (a.min(b).min(c).min(d), a.max(b).max(c).max(d));
            if least.max_element() > 0.0 || most.min_element() < 0.0 {
                continue;
            }
            let turn: f32 = [(a, b), (b, c), (c, d), (d, a)]
                .map(|(from, to)| libm::atan2f(from.perp_dot(to), from.dot(to)))
                .iter()
                .sum();
            let around = [(far, 0), (wide - far, 0), (0, far), (0, high - far)]
                .map(|(i, j)| at(x + i, y + j).length_squared());
            if turn.abs() < 0.5 * TAU || around.iter().sum::<f32>() < 0.8 {
                continue;
            }
            // The light is almost flat there, and 0 at the middle of the vortex.
            let along = 0.5 * (b - a + c - d);
            let up = 0.5 * (d - a + c - b);
            let middle = 0.25 * (a + b + c + d);
            let below = along.perp_dot(up);
            let away = Vec2::new(-middle.perp_dot(up), -along.perp_dot(middle)) / below;
            let away = if away.is_finite() { away } else { Vec2::ZERO };
            let place = Vec2::new(x as f32, y as f32)
                + 1.0
                + away.clamp(Vec2::splat(-0.5), Vec2::splat(0.5));
            found.push((place * settings.spacing, turn > 0.0));
        }
    }
    found
}

/// A circle to paint.
fn ring(at: Vec2, radius: f32, colour: Color32) -> Mark {
    let points = (0..=32).map(|i| {
        let way = Vec2::from_angle(TAU * i as f32 / 32.0);
        (at + radius * way).extend(0.0)
    });
    Mark::Line(points.collect(), colour)
}

/// A slope as a part of that of sound.
fn of_sound(slope: f32) -> String {
    format!("{:.2} × sound", slope / sound())
}

/// The size of the picture with something that stirs.
pub const STIR: [f32; 2] = [256.0 * HEALING, 128.0 * HEALING];

/// How far from the middle it goes around, and how high the index of the thing is, compared with what
/// the light itself does. Light keeps out of it.
const AROUND: f32 = 34.0 * HEALING;
const HARD: f32 = 3.0;

/// How fast light goes around a hard disc that is large before vortices come off, as a part of the
/// speed of sound (Rica 2001).
const LETS_GO: f32 = 0.3697;

/// Speeds are measured in steps of this part of sound.
const NOTCH: f32 = 0.05;

/// Something that light can't get into goes around in it.
struct Stir {
    faster: bool,
    /// How much of it there is, up to 1.
    there: f32,
    slope: f32,
    way: Vec2,
    finger: Option<Vec2>,
    /// How much it is held back, for each speed so far: the sum, and how many are in it.
    held: Vec<[f32; 2]>,
    now: f32,
    whirls: Vec<Whirl>,
    /// How fast it was when the first vortex came.
    first: Option<f32>,
}

impl Stir {
    fn start() -> Vec2 {
        0.5 * Vec2::from_array(STIR) - Vec2::new(0.0, AROUND)
    }

    /// The mean for each speed, where there is enough.
    fn curve(&self) -> Vec<[f32; 2]> {
        let each = self.held.iter().enumerate();
        each.filter(|(_, [_, many])| *many >= 8.0)
            .map(|(i, [sum, many])| [(i as f32 + 0.5) * NOTCH, sum / many])
            .collect()
    }
}

pub fn stir(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let light = Paraxial::new(gpu, vapour(STIR, now.cells))?;
    let plan = Stir {
        faster: now.pick == 1,
        there: 0.0,
        slope: 0.0,
        way: Vec2::X,
        finger: None,
        held: vec![[0.0; 2]; 40],
        now: 0.0,
        whirls: vec![],
        first: None,
    };
    Sheet::stage(gpu, light, Box::new(plan), Look::default(), true, |_| {
        [1.0, 0.0]
    })
}

impl Plan for Stir {
    fn dents(&mut self, light: &Paraxial, ahead: f32, now: &Choices) -> Vec<Dent> {
        let place = light
            .dents()
            .first()
            .map_or_else(Self::start, |dent| dent.at);
        let units = ahead / unit();
        // It comes slowly and starts slowly, or it would knock.
        self.there = (self.there + units / 40.0).min(1.0);
        if self.faster {
            self.slope = (self.slope + units * sound() / 400.0).min(1.5 * sound());
        } else {
            let part = 1.0 - libm::expf(-units / 12.0);
            self.slope += part * (now.knobs[0] * sound() - self.slope);
        }
        let to = self.finger.take().unwrap_or_else(|| {
            let middle = 0.5 * Vec2::from_array(STIR);
            let lead = (self.slope * ahead / AROUND).max(0.02);
            middle
                + Vec2::from_angle(lead)
                    .rotate(place - middle)
                    .normalize_or(Vec2::X)
                    * AROUND
        });
        let far = (to - place).length();
        self.way = (to - place).normalize_or(self.way);
        vec![Dent {
            at: place,
            along: Vec2::ZERO,
            slope: self.way * self.slope.min(far / ahead),
            width: now.knobs[1],
            depth: -HARD * sound() * sound() * self.there,
        }]
    }

    fn touch(&mut self, at: Vec2) -> bool {
        self.finger = Some(at);
        true
    }

    fn see(&mut self, settings: &ParaxialSettings, shot: &Shot, light: bool) {
        if light {
            self.whirls = whirls(settings, &shot.light);
            if self.first.is_none() && !self.whirls.is_empty() {
                self.first = Some(self.slope);
            }
            return;
        }
        let held = -shot.totals.push.dot(self.way) / (sound() * sound() * HEALING);
        // It swings with each vortex that comes off.
        self.now += 0.1 * (held - self.now);
        let notch = (self.slope / sound() / NOTCH) as usize;
        if let Some([sum, many]) = self.held.get_mut(notch) {
            *sum += held;
            *many += 1.0;
        }
    }

    fn facts(&self, _light: &Paraxial, now: &Choices) -> Vec<Fact> {
        let left = self.whirls.iter().filter(|(_, left)| *left).count();
        let right = self.whirls.len() - left;
        let speed = self.slope / sound();
        let radius = now.knobs[1] / HEALING * libm::sqrtf(libm::logf(HARD));
        let drag = self.now / (speed * speed * radius);
        let first = self.first.filter(|_| self.faster);
        vec![
            Fact::new("Speed", of_sound(self.slope)),
            Fact::known(
                "First vortex at",
                first.map_or("-".to_owned(), of_sound),
                of_sound(LETS_GO * sound()),
            ),
            Fact::new(
                "Drag coefficient",
                if speed > 0.1 {
                    format!("{drag:.2}")
                } else {
                    "-".to_owned()
                },
            ),
            Fact::new("Vortices", format!("{left} + {right}")),
        ]
    }

    fn marks(&self, light: &Paraxial) -> Vec<Mark> {
        let each = light.dents().iter();
        each.map(|dent| {
            let radius = dent.width * libm::sqrtf(libm::logf(HARD));
            ring(dent.at, radius, KNOWN)
        })
        .collect()
    }

    fn plot(&self) -> Option<Plot> {
        let curve = self.curve();
        let high = curve.iter().map(|at| at[1]).fold(1.0, f32::max);
        Some(Plot {
            title: "HOW MUCH IT IS HELD BACK, BY SPEED",
            curves: vec![
                (vec![[0.0, 0.0], [1.6, 0.0]], Color32::from_gray(70)),
                (vec![[LETS_GO, 0.0], [LETS_GO, high]], KNOWN),
                (curve, MEASURED),
            ],
            range: Some([-0.05 * high, high]),
        })
    }
}

/// The size of the picture with vortices that take turns.
pub const FROGS: [f32; 2] = [128.0 * HEALING, 64.0 * HEALING];

/// Two pairs of vortices, of which one goes through the other, over and over (Love 1893).
struct Frogs {
    /// Where the vortices should be if they had no width, and how far ahead that is.
    known: Whirls,
    known_at: f64,
    /// How far ahead one pair is in the other, by the formula and as it was seen.
    turns: Vec<f64>,
    seen: Vec<f64>,
    /// How far the one that turns left in the first pair is before that in the second, and when.
    before: Option<[f64; 2]>,
    /// Where the vortices have been.
    paths: Vec<Vec<Vec2>>,
}

/// How far `b` is to the right of `a` in a picture whose ends fit together.
fn to_right(a: f64, b: f64) -> f64 {
    let wide = f64::from(FROGS[0]);
    (b - a) - wide * ((b - a) / wide).round()
}

impl Frogs {
    /// How far ahead the pairs pass each other, for vortices without a width.
    fn passes(start: &Whirls) -> Vec<f64> {
        let step = 4.0 * f64::from(unit());
        let mut now = start.clone();
        let mut turns = vec![];
        let mut before = to_right(now.all[0].0[0], now.all[2].0[0]);
        for i in 1..=1000 {
            now = now.after(WAVE.into(), step, 1);
            let after = to_right(now.all[0].0[0], now.all[2].0[0]);
            // Not if they are on opposite sides of the picture.
            if before * after < 0.0 && after.abs() < 0.25 * f64::from(FROGS[0]) {
                turns.push(step * (f64::from(i) - after / (after - before)));
            }
            before = after;
        }
        turns
    }

    /// How far it is on average from one time to the next.
    fn between(turns: &[f64]) -> Option<f64> {
        let (first, last) = (turns.first()?, turns.last()?);
        (turns.len() > 1).then(|| (last - first) / (turns.len() - 1) as f64)
    }
}

pub fn frogs(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let [wide, apart] = [now.knobs[0], now.knobs[1]].map(f64::from);
    let [x, y] = [0.2 * f64::from(FROGS[0]), 0.5 * f64::from(FROGS[1])];
    let pair = |x: f64| [([x, y + 0.5 * wide], 1.0), ([x, y - 0.5 * wide], -1.0)];
    let known = Whirls {
        size: FROGS.map(f64::from),
        all: [pair(x), pair(x + apart)].concat(),
    };
    let light = Paraxial::new(gpu, vapour(FROGS, now.cells))?;
    let start = known.clone();
    let plan = Frogs {
        turns: Frogs::passes(&known),
        known,
        known_at: 0.0,
        seen: vec![],
        before: None,
        paths: vec![vec![]; 4],
    };
    let look = Look {
        brush: 2.0 * HEALING,
        ..Look::default()
    };
    Sheet::stage(gpu, light, Box::new(plan), look, true, |at| {
        start.field(&still(), at)
    })
}

impl Plan for Frogs {
    fn see(&mut self, settings: &ParaxialSettings, shot: &Shot, light: bool) {
        if !light {
            return;
        }
        let ahead = shot.light_at - self.known_at;
        if ahead > 0.0 {
            let steps = (ahead / f64::from(2.0 * unit())).ceil() as u32;
            self.known = self.known.after(WAVE.into(), ahead, steps);
            for (at, _) in &mut self.known.all {
                *at = std::array::from_fn(|axis| at[axis].rem_euclid(self.known.size[axis]));
            }
            self.known_at = shot.light_at;
        }
        // The ones closest to where they were, or to where they should be at first.
        let mut free = whirls(settings, &shot.light);
        for (path, (known, turn)) in self.paths.iter_mut().zip(&self.known.all) {
            let last = path.last().copied();
            let last = last.unwrap_or(Vec2::new(known[0] as f32, known[1] as f32));
            let far = |at: Vec2| {
                let away = at - last;
                (away - Vec2::from(FROGS) * (away / Vec2::from(FROGS)).round()).length()
            };
            let near = (0..free.len())
                .filter(|&i| free[i].1 == (*turn > 0.0))
                .min_by(|&a, &b| far(free[a].0).total_cmp(&far(free[b].0)));
            if let Some(i) = near.filter(|&i| far(free[i].0) < 6.0 * HEALING) {
                path.push(free.swap_remove(i).0);
            }
        }
        if let (Some(a), Some(b)) = (self.paths[0].last(), self.paths[2].last()) {
            let after = to_right(a.x.into(), b.x.into());
            if let Some([at, before]) = self.before
                && before * after < 0.0
                && after.abs() < 0.25 * f64::from(FROGS[0])
            {
                let part = before / (before - after);
                self.seen.push(at + part * (shot.light_at - at));
            }
            self.before = Some([shot.light_at, after]);
        }
    }

    fn facts(&self, _light: &Paraxial, _now: &Choices) -> Vec<Fact> {
        let length =
            |far: Option<f64>| far.map_or("-".to_owned(), |far| format!("{:.1} cm", far * 1e-4));
        vec![
            Fact::known(
                "First one goes through after",
                length(self.seen.first().copied()),
                length(self.turns.first().copied()),
            ),
            Fact::known(
                "Then every",
                length(Self::between(&self.seen)),
                length(Self::between(&self.turns)),
            ),
            Fact::new("Turns so far", self.seen.len().to_string()),
        ]
    }

    fn marks(&self, _light: &Paraxial) -> Vec<Mark> {
        let mut marks = vec![];
        for (i, path) in self.paths.iter().enumerate() {
            // The two pairs have a colour each.
            let colour = if i < 2 {
                Color32::from_rgb(225, 240, 255)
            } else {
                Color32::from_rgb(255, 128, 170)
            };
            let mut line: Vec<Vec2> = vec![];
            for at in path.iter().skip(path.len().saturating_sub(400)) {
                if line
                    .last()
                    .is_some_and(|last| (*last - *at).length() > 0.5 * FROGS[1])
                {
                    let points = std::mem::take(&mut line);
                    marks.push(Mark::Line(
                        points.iter().map(|at| at.extend(0.0)).collect(),
                        colour,
                    ));
                }
                line.push(*at);
            }
            marks.push(Mark::Line(
                line.iter().map(|at| at.extend(0.0)).collect(),
                colour,
            ));
        }
        for (at, _) in &self.known.all {
            let at = Vec2::new(at[0] as f32, at[1] as f32);
            marks.push(ring(at, 2.0 * HEALING, KNOWN));
        }
        if let Some((at, _)) = self.known.all.first() {
            let at = Vec2::new(at[0] as f32, at[1] as f32 + 2.0 * HEALING);
            marks.push(Mark::Label(
                at.extend(0.0),
                "If they had no width".to_owned(),
            ));
        }
        marks
    }
}

/// The size of the picture with dark lines.
pub const SNAKE: [f32; 2] = [128.0 * HEALING, 64.0 * HEALING];

/// Where the dark lines are, as parts of the height.
const LINES: [f64; 2] = [0.25, 0.75];

/// How far they bend at first, in healing lengths.
const BENT: f64 = 0.02;

/// Dark lines across the light that bend and break into vortices.
struct Snake {
    /// The radians of the bends for each unit of length.
    ripple: f64,
    /// How far ahead, and the logarithm of how far the lines bend, in healing lengths.
    bends: Vec<[f64; 2]>,
    /// How fast they grew, for each unit of length ahead.
    grew: Option<f64>,
    whirls: usize,
}

impl Snake {
    /// How fast the bends grow, for each unit of length ahead, where they are still small.
    fn growth(&self) -> Option<f64> {
        // Before the first number other shapes die out, and after the second the lines are broken.
        let early = 5.0 * f64::from(unit());
        let small = |at: &&[f64; 2]| at[0] > early && at[1] < libm::log(0.35);
        let each: Vec<_> = self.bends.iter().filter(small).collect();
        let (first, last) = (each.first()?, each.last()?);
        let ahead = last[0] - first[0];
        (ahead > 3.0 * f64::from(unit())).then(|| (last[1] - first[1]) / ahead)
    }
}

pub fn snake(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let light = Paraxial::new(gpu, vapour(SNAKE, now.cells))?;
    let [wide, high] = SNAKE.map(f64::from);
    // Whole bends only, so that the ends fit together.
    let many = (wide / f64::from(now.knobs[0])).round().max(1.0);
    let ripple = f64::from(TAU) * many / wide;
    let plan = Snake {
        ripple,
        bends: vec![],
        grew: None,
        whirls: 0,
    };
    let fluid = still();
    let healing = f64::from(HEALING);
    let mut random = ferron_core::Rng::new(now.seed.into(), 7);
    let mut rough = || -> Vec<[f64; 3]> {
        (1..=30)
            .map(|n| {
                let [turn, size] = [random.next_f32(), random.next_f32()].map(f64::from);
                [
                    f64::from(TAU) * f64::from(n) / wide,
                    f64::from(TAU) * turn,
                    6e-4 * size,
                ]
            })
            .collect()
    };
    let rough = LINES.map(|_| rough());
    let look = Look {
        brush: 2.0 * HEALING,
        ..Look::default()
    };
    Sheet::stage(gpu, light, Box::new(plan), look, true, move |[x, y]| {
        let far: [f64; 2] = std::array::from_fn(|i| {
            let each = rough[i].iter();
            let more: f64 = each
                .map(|[wave, turn, size]| size * libm::cos(wave * x + turn))
                .sum();
            y - LINES[i] * high - healing * (BENT * libm::cos(ripple * x) + more)
        });
        let size = fluid.dark_line(far[0], 0.0)[0] * fluid.dark_line(-far[1], 0.0)[0];
        [size, 0.0]
    })
}

impl Plan for Snake {
    fn cell(&self) -> f64 {
        85.0 * f64::from(unit())
    }

    fn restart(&mut self) {
        self.bends.clear();
    }

    fn see(&mut self, settings: &ParaxialSettings, shot: &Shot, light: bool) {
        if !light {
            return;
        }
        self.whirls = whirls(settings, &shot.light).len();
        let [wide, high] = settings.size.map(|cells| cells as usize);
        let spacing = f64::from(settings.spacing);
        let healing = f64::from(HEALING);
        // The light around the first line, weighed with the shape of one that is bent a little.
        let mut sums = [0.0; 2];
        let middle = LINES[0] * f64::from(SNAKE[1]);
        let near = (4.0 * healing / spacing) as usize;
        let row = (middle / spacing) as usize;
        for y in row - near..(row + near).min(high) {
            let away = ((y as f64 + 0.5) * spacing - middle) / healing;
            let shape = libm::pow(libm::cosh(away), -2.0);
            for x in 0..wide {
                let bend = 2.0 * libm::cos(self.ripple * (x as f64 + 0.5) * spacing);
                let light = shot.light[x + wide * y].map(f64::from);
                sums = std::array::from_fn(|i| sums[i] + bend * shape * light[i]);
            }
        }
        // The square of the shape adds up to 4/3 of a healing length.
        let scale = spacing / healing * 0.75 / wide as f64;
        let bend = scale * libm::hypot(sums[0], sums[1]);
        self.bends.push([shot.light_at, libm::log(bend.max(1e-9))]);
        self.grew = self.growth().or(self.grew);
    }

    fn facts(&self, _light: &Paraxial, _now: &Choices) -> Vec<Fact> {
        let growth = |growth: f64| format!("{:.3} /mm", growth * 1e3);
        vec![
            Fact::new(
                "One bend",
                format!("{:.0} µm", f64::from(TAU) / self.ripple),
            ),
            Fact::known(
                "Bends grow by",
                self.grew.map_or("-".to_owned(), growth),
                growth(still().snake(self.ripple)),
            ),
            Fact::new(
                "Shorter ones don't grow than",
                format!("{:.0} µm", TAU * HEALING),
            ),
            Fact::new("Vortices", self.whirls.to_string()),
        ]
    }
}

/// The size of the picture with an edge that light falls over, and where that is.
pub const FALL: [f32; 2] = [256.0 * HEALING, 128.0 * HEALING];
const EDGE: f32 = 0.42 * FALL[0];

/// The other edge, where light gets slow again. It is moved a little so that the ends fit together.
const END: f32 = 0.93 * FALL[0];

/// Stones fall into it this often and at these places behind the edge, in units of the fluid.
const STONES: f32 = 90.0;
const HIT: [f32; 2] = [-26.0, 26.0];

/// Light that gets faster than its sound, as space does at the edge of a black hole.
struct Fall {
    fall: Waterfall,
    /// The flow and the speed of sound along x, divided by that of sound before the edge.
    flow: Vec<[f32; 2]>,
    sound: Vec<[f32; 2]>,
}

impl Fall {
    /// The mean of a curve between two places, in healing lengths behind the edge.
    fn mean(curve: &[[f32; 2]], from: f32, to: f32) -> Option<f32> {
        let inside = |at: &&[f32; 2]| (from..to).contains(&((at[0] - EDGE) / HEALING));
        let each: Vec<f32> = curve.iter().filter(inside).map(|at| at[1]).collect();
        (!each.is_empty()).then(|| each.iter().sum::<f32>() / each.len() as f32)
    }
}

pub fn horizon(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let settings = vapour(FALL, now.cells);
    let light = Paraxial::new(gpu, settings.clone())?;
    let fall = Waterfall {
        before: still(),
        mach: now.knobs[0].into(),
    };
    let wave = f64::from(WAVE);
    let (slow, fast) = (fall.mach * f64::from(sound()), fall.slope_behind());
    let angle = |[re, im]: [f64; 2]| libm::atan2(im, re);
    let [wide, edge] = [f64::from(FALL[0]), f64::from(EDGE)];
    // The second edge is the first one seen in a mirror, with light that goes the other way. In between,
    // both have to turn the same.
    let field = move |x: f64, end: f64| {
        let middle = 0.5 * (edge + end);
        let first = fall.field(middle - edge);
        let second = fall.field(end - middle);
        let turn = angle(first) + angle(second);
        if x < middle {
            return fall.field(x - edge);
        }
        let [re, im] = fall.field(end - x);
        let (sin, cos) = libm::sincos(turn);
        [re * cos + im * sin, re * sin - im * cos]
    };
    // What is missing where the picture ends, for an end that is moved to the right.
    let end = f64::from(END);
    let missing = angle(field(0.0, end)) - angle(field(wide, end));
    let turns = missing.rem_euclid(f64::from(TAU));
    let end = end + turns / (wave * (fast - slow));
    let [across, up] = settings.size;
    let spacing = f64::from(settings.spacing);
    let index: Vec<f32> = (0..up)
        .flat_map(|_| 0..across)
        .map(|x| {
            // How much of the cell is between the edges.
            let from = f64::from(x) * spacing;
            let inside = (from + spacing).min(end) - from.max(edge);
            (fall.depth() * (inside / spacing).clamp(0.0, 1.0)) as f32
        })
        .collect();
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    light.encode_index(gpu, &mut encoder, &index)?;
    gpu.queue.submit(Some(encoder.finish()));
    let plan = Fall {
        fall,
        flow: vec![],
        sound: vec![],
    };
    let look = Look {
        brush: 2.5 * HEALING,
        depth: 1.0,
        relief: 7.0,
        strong: 1.45,
    };
    Sheet::stage(gpu, light, Box::new(plan), look, true, move |[x, _]| {
        field(x, end)
    })
}

impl Plan for Fall {
    /// The second edge isn't in the picture. Waves get stronger there, and come back after a while.
    fn cell(&self) -> f64 {
        f64::from(2.0 * STONES + 5.0) * f64::from(unit())
    }

    fn dents(&mut self, light: &Paraxial, _ahead: f32, _now: &Choices) -> Vec<Dent> {
        let units = light.ahead() as f32 / unit();
        // A soft hit that is over soon.
        let since = (units - 10.0).rem_euclid(STONES);
        let size = libm::sinf(0.25 * TAU * since);
        if units < 10.0 || since > 2.0 {
            return vec![];
        }
        let stone = HIT.map(|away| Dent {
            at: Vec2::new(EDGE + away * HEALING, 0.5 * FALL[1]),
            along: Vec2::ZERO,
            slope: Vec2::ZERO,
            width: 3.0 * HEALING,
            depth: -2.5 * size.abs() * sound() * sound(),
        });
        stone.to_vec()
    }

    fn see(&mut self, settings: &ParaxialSettings, shot: &Shot, light: bool) {
        if !light {
            return;
        }
        let [wide, high] = settings.size.map(|cells| cells as usize);
        let spacing = settings.spacing;
        (self.flow, self.sound) = (0..wide - 1)
            .map(|x| {
                let (mut bright, mut turn) = (0.0, 0.0);
                for y in 0..high {
                    let at = |x: usize| Vec2::from_array(shot.light[x + wide * y]);
                    let (here, next) = (at(x), at(x + 1));
                    bright += here.dot(next);
                    turn += here.perp_dot(next);
                }
                let place = (x as f32 + 1.0) * spacing;
                let slope = libm::atan2f(turn, bright) / (spacing * WAVE);
                let sound_there = libm::sqrtf(bright.max(0.0) / high as f32);
                ([place, slope / sound()], [place, sound_there])
            })
            .unzip();
    }

    fn facts(&self, _light: &Paraxial, _now: &Choices) -> Vec<Fact> {
        let show = |speed: Option<f32>| speed.map_or("-".to_owned(), |speed| format!("{speed:.2}"));
        let [before, behind] = [(-60.0, -8.0), (8.0, 100.0)].map(|(from, to)| {
            [&self.flow, &self.sound].map(|curve| show(Self::mean(curve, from, to)))
        });
        let fast = (self.fall.slope_behind() / self.fall.before.sound()) as f32;
        let mach = self.fall.mach as f32;
        let [slow_flow, slow_sound] = before;
        let [fast_flow, fast_sound] = behind;
        vec![
            Fact::known("Flow before the edge", slow_flow, show(Some(mach))),
            Fact::known("Sound there", slow_sound, show(Some(1.0))),
            Fact::known("Flow behind it", fast_flow, show(Some(fast))),
            Fact::known("Sound there", fast_sound, show(Some(mach))),
        ]
    }

    fn marks(&self, _light: &Paraxial) -> Vec<Mark> {
        let line = [0.0, FALL[1]].map(|y| Vec2::new(EDGE, y).extend(0.0));
        let label = |x: f32, text: &str| {
            Mark::Label(Vec2::new(x, 0.09 * FALL[1]).extend(0.0), text.to_owned())
        };
        vec![
            Mark::Line(line.to_vec(), KNOWN),
            label(EDGE - 60.0 * HEALING, "Slower than sound"),
            label(EDGE + 6.0 * HEALING, "Faster than sound: nothing gets back"),
        ]
    }

    fn plot(&self) -> Option<Plot> {
        Some(Plot {
            title: "FLOW (BLUE) AND SOUND, FROM LEFT TO RIGHT",
            curves: vec![(self.sound.clone(), KNOWN), (self.flow.clone(), MEASURED)],
            range: Some([0.0, 2.2]),
        })
    }
}
