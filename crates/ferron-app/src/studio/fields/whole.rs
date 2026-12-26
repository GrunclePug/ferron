//! Whole beams of light, from where they come in to where they leave: one that pulls itself together,
//! and a fluid of light with its vortices.
//!
//! The light runs through the matter again each time that something changes, and the picture of the last
//! run stays until it has got there.

use std::f32::consts::TAU;

use anyhow::Result;
use egui::Color32;
use ferron_core::glam::{Vec2, Vec3};
use ferron_core::{D3, Rng};
use ferron_fields::known::{Whirls, beam_width, collapse};
use ferron_fields::{Dent, Paraxial, ParaxialSettings};
use ferron_gpu::{GpuContext, Later};
use ferron_view::camera::{Camera, Picture};
use ferron_view::fields::Scale;
use ferron_view::phases;
use ferron_view::ramps::{self, Ramp};
use ferron_view::volumes::{VolumeBuffers, VolumeRenderer, VolumeStyle};

use super::fluid::{HEALING, Whirl, still, vapour, whirls};
use super::grid::Space as _;
use super::{Choices, Fact, KNOWN, Mark, Plot, Stage, Tool, Touch};
use crate::studio::simulation::{Canvas, Target};

/// The box in the picture: across the beam, and along it. That way is drawn much shorter than it is.
pub const BOX: [f32; 3] = [1.0, 1.0, 2.0];

/// Behind everything.
const BACKGROUND: [f32; 3] = [0.002, 0.0025, 0.004];

/// What is special about a scene.
trait Plan {
    /// The settings and the dents for the next run.
    fn start(&mut self, now: &Choices) -> (ParaxialSettings, Vec<Dent>);

    /// The light as it comes in, for each cell.
    fn light(&mut self, now: &Choices) -> Vec<[f32; 2]>;

    /// The pointer is at a place across the beam, `depth` of the whole way behind the start.
    fn touch(&mut self, at: Vec2, depth: f32);

    /// The light at the end of a run.
    fn see(&mut self, light: &Paraxial, end: &[[f32; 2]]);

    fn facts(&self, now: &Choices) -> Vec<Fact>;

    /// Lines over the picture, with the way ahead from 0 to 1.
    fn marks(&self) -> Vec<Mark> {
        vec![]
    }
}

/// How it looks.
struct Look {
    scale: Scale,
    density: f32,
    ramp: Ramp,
}

/// A beam with all of its way.
struct Whole {
    light: Paraxial,
    plan: Box<dyn Plan>,
    look: Look,
    /// Slices along the way, and steps from one to the next.
    many: u32,
    every: u32,
    /// Cells across each slice.
    across: u32,
    /// The choices of this run, and whether it has to start (over).
    now: Option<Choices>,
    stale: bool,
    end: Later<f32>,
    /// Whether the end of this run was copied.
    copied: bool,
    /// Nothing stands in the light that has to be drawn.
    nothing: wgpu::Buffer,
    renderer: Option<VolumeRenderer>,
}

impl Whole {
    /// `settings` and a way of `long` through the matter.
    fn stage(
        gpu: &GpuContext,
        mut settings: ParaxialSettings,
        long: f32,
        plan: Box<dyn Plan>,
        look: Look,
    ) -> Result<Box<dyn Stage>> {
        // More than this is slow to draw.
        let skip = settings.size[0].div_ceil(128);
        let across = settings.size[0] / skip;
        let many = (across as f32 * BOX[2] / BOX[0]) as u32;
        // Whole steps for each slice.
        let every = (long / (many - 1) as f32 / settings.usual_step()).ceil() as u32;
        settings.step = long / ((many - 1) * every) as f32;
        let mut light = Paraxial::new(gpu, settings)?;
        light.set_slices(gpu, every, many, skip);
        Ok(Box::new(Self {
            light,
            plan,
            look,
            many,
            every,
            across,
            now: None,
            stale: true,
            end: Later::default(),
            copied: false,
            nothing: gpu.storage_buffer("nothing", across * across * many),
            renderer: None,
        }))
    }

    /// How many steps a run has.
    fn whole(&self) -> u64 {
        u64::from(self.many - 1) * u64::from(self.every)
    }

    fn done(&self) -> bool {
        self.light.steps() >= self.whole()
    }
}

impl Stage for Whole {
    fn clock(&self) -> &'static str {
        "Light is at"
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
        let same = |old: Choices| {
            // These only change the picture.
            let looks = Choices {
                bright: now.bright,
                sheet: now.sheet,
                speed: now.speed,
                tool: now.tool,
                ..old
            };
            looks == *now
        };
        self.stale |= !self.now.is_some_and(same);
        self.now = Some(*now);
        Ok(())
    }

    fn touch(&mut self, touch: Touch, _tool: Tool, now: &Choices) -> Result<()> {
        if let Some(at) = D3::touched(touch.to, 2, now.sheet * BOX[2]) {
            let wide = self.light.settings().size[0] as f32 * self.light.settings().spacing;
            self.plan.touch(at.truncate() / BOX[0] * wide, now.sheet);
            self.stale = true;
        }
        Ok(())
    }

    fn encode(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        steps: u32,
    ) -> Result<()> {
        let Some(now) = &self.now else {
            return Ok(());
        };
        if self.stale && (self.done() || self.light.steps() == 0) && steps > 0 {
            if self.light.steps() == 0
                && let Scale::Between(nothing, _) = self.look.scale
            {
                // Where light hasn't been yet, there is nothing to see.
                let count = self.across * self.across * self.many;
                gpu.record_write(encoder, self.light.slices(), &vec![nothing; count as usize]);
            }
            let (mut settings, dents) = self.plan.start(now);
            settings.step = self.light.settings().step;
            self.light.set_settings(settings)?;
            self.light.set_dents(&dents);
            let values = self.plan.light(now);
            self.light.encode_values(gpu, encoder, &values)?;
            self.light.encode_start(encoder);
            self.stale = false;
            self.copied = false;
        }
        let left = self.whole() - self.light.steps().min(self.whole());
        self.light.encode(gpu, encoder, steps.min(left as u32));
        Ok(())
    }

    fn listen(&mut self, gpu: &GpuContext, patient: bool) -> Result<()> {
        if let Some(values) = self.end.take(gpu, patient)? {
            self.plan.see(&self.light, values.as_chunks::<2>().0);
        }
        Ok(())
    }

    fn watch(&mut self, gpu: &GpuContext, encoder: &mut wgpu::CommandEncoder) {
        if self.done() && !self.copied {
            let count = 2 * self.light.settings().size.iter().product::<u32>() as usize;
            self.copied = self.end.encode(gpu, encoder, self.light.values(), 0, count);
        }
    }

    fn draw(&mut self, target: Target<'_>, canvas: &Canvas, camera: &Camera, now: &Choices) {
        let across = self.across;
        let spacing = BOX[0] / across as f32;
        // At the very end there would be nothing left to see of it.
        let sheet = (now.sheet * BOX[2]).clamp(0.5 * spacing, BOX[2] - 0.5 * spacing);
        let scale = match self.look.scale {
            Scale::Power(high) => Scale::Power(high / now.bright),
            Scale::Between(low, high) => Scale::Between(low, low + (high - low) / now.bright),
            other => other,
        };
        self.renderer
            .get_or_insert_with(|| VolumeRenderer::new(target.gpu, target.format))
            .encode(
                target.gpu,
                target.encoder,
                Picture {
                    view: target.view,
                    width: canvas.width,
                    height: canvas.height,
                },
                camera,
                &VolumeStyle {
                    scale,
                    ramp: &self.look.ramp,
                    density: self.look.density,
                    sheets: [None, None, Some(sheet)],
                    looks: &[],
                    by_value: false,
                    background: BACKGROUND,
                },
                VolumeBuffers {
                    values: self.light.slices(),
                    first: 0,
                    cells: &self.nothing,
                    size: [across, across, self.many],
                    spacing,
                },
            );
    }

    fn facts(&self, now: &Choices) -> Vec<Fact> {
        self.plan.facts(now)
    }

    fn marks(&self, _now: &Choices) -> Vec<Mark> {
        let mut marks = D3::outline(Vec3::from_array(BOX));
        let stretch = Vec3::from_array(BOX);
        let moved = |at: Vec3| at * stretch;
        marks.extend(self.plan.marks().into_iter().map(|mark| match mark {
            Mark::Label(at, text) => Mark::Label(moved(at), text),
            Mark::Dot(at) => Mark::Dot(moved(at)),
            Mark::Line(all, colour) => Mark::Line(all.into_iter().map(moved).collect(), colour),
        }));
        marks
    }

    fn plot(&self, _now: &Choices) -> Option<Plot> {
        None
    }
}

/// Light in quartz glass, with 800 nm in air: its radians for each micrometre.
const GLASS_INDEX: f32 = 1.453;
const GLASS_WAVE: f32 = TAU * GLASS_INDEX / 0.8;

/// By how much the index grows for each watt on a square metre (Milam 1998).
const GLASS_BEND: f64 = 2.7e-20;

/// How wide the beam is at first and how wide the glass is, in micrometres.
const WAIST: f32 = 25.0;
const GLASS: f32 = 160.0;

/// The most that light can change the index. In nature, very bright light tears electrons off, and those
/// make the index smaller.
const MOST: f32 = 8e-4;

/// How long the glass is: this many times the way in which a weak beam gets wider by the root of 2.
const LONG: f32 = 2.0;

/// A strong beam that pulls itself together.
struct Focus {
    settings: ParaxialSettings,
    at: Vec2,
    /// The power as a part of what the light needs to collapse, in the run that was measured.
    power: f32,
    width: Option<f64>,
    brightest: f32,
}

/// What a beam in the glass needs to collapse, in megawatts.
fn critical() -> f64 {
    // Lengths are in micrometres in the formula, which wants to know by what part the index grows.
    let [_, gauss] = collapse(GLASS_WAVE.into(), 1.0);
    gauss * 1e-12 * f64::from(GLASS_INDEX) / GLASS_BEND * 1e-6
}

pub fn focus(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let settings = ParaxialSettings::new([now.cells; 2], GLASS / now.cells as f32, GLASS_WAVE);
    let long = LONG * GLASS_WAVE * WAIST * WAIST / 2.0;
    let plan = Focus {
        settings: settings.clone(),
        at: Vec2::splat(0.5 * GLASS),
        power: 0.0,
        width: None,
        brightest: 0.0,
    };
    let look = Look {
        scale: Scale::Power(8.0),
        density: 40.0,
        ramp: ramps::heat(),
    };
    Whole::stage(gpu, settings, long, Box::new(plan), look)
}

impl Plan for Focus {
    fn start(&mut self, now: &Choices) -> (ParaxialSettings, Vec<Dent>) {
        // The light is always as bright, and the glass bends as if it had this power.
        self.power = now.knobs[0];
        let [_, gauss] = collapse(GLASS_WAVE.into(), 1.0);
        let power = TAU / 4.0 * WAIST * WAIST;
        let bend = self.power * gauss as f32 / power;
        self.settings.bend = bend;
        self.settings.full = MOST / bend;
        (self.settings.clone(), vec![])
    }

    fn light(&mut self, now: &Choices) -> Vec<[f32; 2]> {
        let rough = now.knobs[1] / 100.0;
        let mut random = Rng::new(now.seed.into(), 3);
        // Spots of all kinds: waves of light that come in at small angles.
        let waves: Vec<[f32; 4]> = (0..60)
            .map(|_| {
                let far = 7.0 / WAIST * random.next_f32().sqrt();
                let way = far * Vec2::from_angle(TAU * random.next_f32());
                let turn = TAU * random.next_f32();
                [way.x, way.y, turn, 1.0 / libm::sqrtf(30.0)]
            })
            .collect();
        painted(&self.settings, |[x, y]| {
            let at = Vec2::new(x as f32, y as f32) - self.at;
            let size = libm::expf(-at.length_squared() / (WAIST * WAIST));
            let mut sum = Vec2::X;
            for [x, y, turn, much] in &waves {
                sum += rough * much * Vec2::from_angle(at.x * x + at.y * y + turn);
            }
            (size * sum).to_array().map(f64::from)
        })
    }

    fn touch(&mut self, at: Vec2, _depth: f32) {
        self.at = at.clamp(Vec2::splat(0.2 * GLASS), Vec2::splat(0.8 * GLASS));
    }

    fn see(&mut self, light: &Paraxial, end: &[[f32; 2]]) {
        let wide = light.settings().size[0] as usize;
        let spacing = f64::from(light.settings().spacing);
        // The power, where its middle is, and the mean square of how far it is from there.
        let mut sums = [0.0; 4];
        self.brightest = 0.0;
        for (i, value) in end.iter().enumerate() {
            let bright = value[0] * value[0] + value[1] * value[1];
            self.brightest = self.brightest.max(bright);
            let [x, y] = [i % wide, i / wide].map(|i| (i as f64 + 0.5) * spacing);
            let bright = f64::from(bright);
            let each = [1.0, x, y, x * x + y * y];
            sums = std::array::from_fn(|i| sums[i] + bright * each[i]);
        }
        let [power, x, y, square] = sums;
        let (x, y) = (x / power, y / power);
        self.width = Some(libm::sqrt(
            (2.0 * (square / power - x * x - y * y)).max(0.0),
        ));
    }

    fn facts(&self, now: &Choices) -> Vec<Fact> {
        let part = now.knobs[0];
        // Townes' power counts here, which is a little less.
        let [townes, gauss] = collapse(GLASS_WAVE.into(), 1.0);
        let [wave, waist] = [GLASS_WAVE, WAIST].map(f64::from);
        let long = f64::from(LONG) * wave * waist * waist / 2.0;
        let power = f64::from(self.power) * gauss;
        let known = beam_width(wave, 1.0, waist, power, long);
        let width = |far: f64| format!("{far:.0} µm");
        let measured = self.width.map_or("-".to_owned(), width);
        let mut facts = vec![
            Fact::known(
                "Power",
                format!("{:.1} MW", f64::from(part) * critical()),
                format!("> {:.1} MW", critical()),
            ),
            if power < townes && now.knobs[1] < 2.0 {
                Fact::known("Radius at the end", measured, width(known))
            } else {
                Fact::new("Radius at the end", measured)
            },
        ];
        facts.push(Fact::new(
            "Brightest there, to the start",
            format!("{:.1} ×", self.brightest),
        ));
        facts
    }
}

/// How wide the box with the fluid is, in healing lengths.
const TANK: f32 = 64.0;

/// How long it is with a rod, and with vortices that go around each other, in units of the fluid.
const BEHIND: f32 = 76.0;
const TWISTED: f32 = 190.0;

/// How high the index of the rod is, compared with what the light itself does.
const HARD: f32 = 3.0;

/// How far ahead sound needs to go one [`HEALING`] to the side.
fn unit() -> f32 {
    HEALING / still().sound() as f32
}

/// A wide beam, of which the box shows a part.
fn part_of_a_beam(cells: u32) -> ParaxialSettings {
    ParaxialSettings {
        open: [true; 2],
        margin: 5.0 * HEALING,
        rest: 1.0,
        ..vapour([TANK * HEALING; 2], cells)
    }
}

/// What is dark shows.
fn dark() -> Look {
    Look {
        scale: Scale::Between(1.0, 0.0),
        density: 30.0,
        ramp: phases::icy(),
    }
}

/// The light for each cell, from its place.
fn painted(settings: &ParaxialSettings, light: impl Fn([f64; 2]) -> [f64; 2]) -> Vec<[f32; 2]> {
    let [wide, high] = settings.size;
    let place = |i: u32| (f64::from(i) + 0.5) * f64::from(settings.spacing);
    (0..high)
        .flat_map(|y| (0..wide).map(move |x| [x, y]))
        .map(|at| light(at.map(place)).map(|part| part as f32))
        .collect()
}

/// A fluid of light with a rod in it that leans.
struct Tank {
    settings: ParaxialSettings,
    /// Where the rod is in the middle of the way.
    at: Vec2,
    slope: f32,
    size: f32,
    /// How many vortices there are at the end.
    whirls: usize,
}

pub fn tank(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let settings = part_of_a_beam(now.cells);
    let plan = Tank {
        settings: settings.clone(),
        at: Vec2::splat(0.5 * TANK * HEALING),
        slope: 0.0,
        size: 0.0,
        whirls: 0,
    };
    Whole::stage(gpu, settings, BEHIND * unit(), Box::new(plan), dark())
}

impl Tank {
    fn rod(&self) -> Dent {
        let sound = still().sound() as f32;
        let slope = Vec2::new(self.slope * sound, 0.0);
        Dent {
            at: self.at - 0.5 * BEHIND * unit() * slope,
            along: Vec2::ZERO,
            slope,
            width: self.size,
            depth: -HARD * sound * sound,
        }
    }
}

impl Plan for Tank {
    fn start(&mut self, now: &Choices) -> (ParaxialSettings, Vec<Dent>) {
        [self.slope, self.size, ..] = now.knobs;
        (self.settings.clone(), vec![self.rod()])
    }

    fn light(&mut self, _now: &Choices) -> Vec<[f32; 2]> {
        let rod = self.rod();
        painted(&self.settings, |[x, y]| {
            // The hole that the rod needs is there already.
            let away = Vec2::new(x as f32, y as f32) - rod.at;
            let part = away.length_squared() / (rod.width * rod.width);
            let bright = (1.0 - HARD * libm::expf(-part)).max(0.0);
            [libm::sqrt(bright.into()), 0.0]
        })
    }

    fn touch(&mut self, at: Vec2, depth: f32) {
        let wide = TANK * HEALING;
        // The rod goes through the pointer.
        let middle = at - (depth - 0.5) * BEHIND * unit() * self.rod().slope;
        self.at = middle.clamp(Vec2::splat(0.2 * wide), Vec2::splat(0.8 * wide));
    }

    fn see(&mut self, light: &Paraxial, end: &[[f32; 2]]) {
        self.whirls = whirls(light.settings(), end).len();
    }

    fn facts(&self, _now: &Choices) -> Vec<Fact> {
        let radius = self.rod().width * libm::sqrtf(libm::logf(HARD));
        vec![
            Fact::new("The rod leans by", format!("{:.2} × sound", self.slope)),
            Fact::new("It is thick", format!("{:.0} µm", 2.0 * radius)),
            Fact::new("Vortices at the end", self.whirls.to_string()),
        ]
    }

    fn marks(&self) -> Vec<Mark> {
        let wide = TANK * HEALING;
        let rod = self.rod();
        let radius = rod.width * libm::sqrtf(libm::logf(HARD));
        let circle = |depth: f32| -> Vec<Vec3> {
            let middle = rod.at + depth * BEHIND * unit() * rod.slope;
            (0..=32)
                .map(|i| {
                    let way = Vec2::from_angle(TAU * i as f32 / 32.0);
                    ((middle + radius * way) / wide).extend(depth)
                })
                .collect()
        };
        let [first, last] = [0.0, 1.0].map(circle);
        let colour: Color32 = KNOWN.gamma_multiply(0.7);
        let side = |i: usize| Mark::Line(vec![first[i], last[i]], colour);
        vec![
            side(8),
            side(24),
            Mark::Line(first.clone(), colour),
            Mark::Line(last.clone(), colour),
        ]
    }
}

/// Vortices that all turn the same way go around each other, and their lines make a braid.
struct Braid {
    settings: ParaxialSettings,
    /// Where the middle is, how many there are, and how far each is from the middle.
    at: Vec2,
    many: u32,
    radius: f32,
    /// How often they went around, if they had no width and as it was seen.
    known: f64,
    turned: Option<f64>,
}

pub fn braid(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let settings = part_of_a_beam(now.cells);
    let plan = Braid {
        settings: settings.clone(),
        at: Vec2::splat(0.5 * TANK * HEALING),
        many: 0,
        radius: 0.0,
        known: 0.0,
        turned: None,
    };
    Whole::stage(gpu, settings, TWISTED * unit(), Box::new(plan), dark())
}

impl Braid {
    /// Those in the braid turn left, and as many turn right at the edges, so that the ends fit
    /// together.
    fn all(&self) -> Whirls {
        let wide = f64::from(TANK * HEALING);
        let on_circle = |i: u32, from: Vec2, radius: f32| {
            let way = Vec2::from_angle(TAU * i as f32 / self.many as f32 + 0.4);
            (from + radius * way).to_array().map(f64::from)
        };
        let middle = Vec2::splat(0.5 * wide as f32);
        let braid = (0..self.many).map(|i| (on_circle(i, self.at, self.radius), 1.0));
        let others = (0..self.many).map(|i| (on_circle(i, middle, 0.47 * wide as f32), -1.0));
        Whirls {
            size: [wide; 2],
            all: braid.chain(others).collect(),
        }
    }

    /// Where the first ones point to from their middle, in turns.
    fn points(all: &[[f64; 2]]) -> f64 {
        let many = all.len() as f64;
        let middle: [f64; 2] =
            std::array::from_fn(|axis| all.iter().map(|at| at[axis]).sum::<f64>() / many);
        // The angle of the whole pattern, which is the same again after a part of a turn.
        let sum = all.iter().fold([0.0; 2], |[x, y], at| {
            let angle = many * libm::atan2(at[1] - middle[1], at[0] - middle[0]);
            [x + libm::cos(angle), y + libm::sin(angle)]
        });
        libm::atan2(sum[1], sum[0]) / many / f64::from(TAU)
    }
}

impl Plan for Braid {
    fn start(&mut self, now: &Choices) -> (ParaxialSettings, Vec<Dent>) {
        self.many = now.knobs[0] as u32;
        self.radius = now.knobs[1];
        // How often they go around, in steps that are short enough to follow them.
        let mut all = self.all();
        let part = |all: &Whirls| {
            let braid: Vec<_> = all.all[..self.many as usize]
                .iter()
                .map(|(at, _)| *at)
                .collect();
            Self::points(&braid)
        };
        let mut before = part(&all);
        self.known = 0.0;
        for _ in 0..400 {
            all = all.after(still().wave, f64::from(TWISTED * unit()) / 400.0, 1);
            let after = part(&all);
            let turn = (after - before) * f64::from(self.many);
            self.known += (turn - turn.round()) / f64::from(self.many);
            before = after;
        }
        self.turned = None;
        (self.settings.clone(), vec![])
    }

    fn light(&mut self, _now: &Choices) -> Vec<[f32; 2]> {
        let all = self.all();
        painted(&self.settings, |at| all.field(&still(), at))
    }

    fn touch(&mut self, at: Vec2, _depth: f32) {
        let wide = TANK * HEALING;
        self.at = at.clamp(Vec2::splat(0.3 * wide), Vec2::splat(0.7 * wide));
    }

    fn see(&mut self, light: &Paraxial, end: &[[f32; 2]]) {
        let mut left: Vec<Whirl> = whirls(light.settings(), end);
        left.retain(|(_, left)| *left);
        if left.len() != self.many as usize {
            return;
        }
        let places: Vec<_> = left
            .iter()
            .map(|(at, _)| at.to_array().map(f64::from))
            .collect();
        let first: Vec<_> = self.all().all[..left.len()]
            .iter()
            .map(|(at, _)| *at)
            .collect();
        // The pattern looks the same after a part of a turn, so the closest to the formula counts.
        let many = f64::from(self.many);
        let turned = Self::points(&places) - Self::points(&first);
        self.turned = Some(turned + ((self.known - turned) * many).round() / many);
    }

    fn facts(&self, _now: &Choices) -> Vec<Fact> {
        let show = |turns: f64| format!("{turns:.2}");
        vec![
            Fact::known(
                "Turns to the end",
                self.turned.map_or("-".to_owned(), show),
                show(self.known),
            ),
            Fact::new(
                "How long it is",
                format!("{:.0} cm", TWISTED * unit() * 1e-4),
            ),
        ]
    }
}
