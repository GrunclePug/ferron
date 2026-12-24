//! Scenes with water that is seen from above: a tsunami, rain on a pond and a boat.

use std::f32::consts::TAU;

use anyhow::Result;
use ferron_core::Rng;
use ferron_core::glam::{Vec2, Vec3};
use ferron_fields::{
    Deep, DeepSettings, Envelope, Floor, Hull, Shallow, ShallowSettings, Shore, Signal, known,
};
use ferron_gpu::GpuContext;
use ferron_view::water::{Facet, WaterStyle};

use super::measure::{peak_at, peaks};
use super::water::{Look, Plan, Pool, Shot, Start, Water};
use super::{Choices, Fact, KNOWN, MEASURED, Mark, Plot, Stage};

/// How long and wide the sea with the island is, and how deep.
const OCEAN: [f32; 2] = [40_000.0, 25_000.0];
const SEABED: f32 = 300.0;

/// Where its island is, and a harbour on the coast.
const ISLAND: Vec2 = Vec2::new(16_000.0, 12_500.0);
const HARBOUR: f32 = 12_500.0;

/// What the ground is like.
struct Land {
    /// Where its headlands are, in radians.
    turns: [f32; 4],
}

impl Land {
    fn new(seed: u32) -> Self {
        let mut rng = Rng::new(seed.into(), 1);
        Self {
            turns: std::array::from_fn(|_| rng.next_f32() * TAU),
        }
    }

    fn height(&self, at: Vec2) -> f32 {
        let [a, b, c, d] = self.turns;
        // Two hills, and valleys between their ridges. Around them the ground is flat.
        let hill = |middle: Vec2, wide: f32| {
            let from = at - middle;
            let around = libm::atan2f(from.y, from.x);
            let round =
                1.0 + 0.09 * libm::sinf(3.0 * around + a) + 0.05 * libm::sinf(7.0 * around + b);
            let far = from.length() / (wide * round);
            let inside = (1.0 - far * far).max(0.0);
            inside * inside
        };
        let second = ISLAND + 3200.0 * Vec2::new(libm::cosf(a), libm::sinf(a));
        let island = 520.0 * hill(ISLAND, 7800.0) + 170.0 * hill(second, 4500.0);
        // The coast has a bay in its middle.
        let bay = (at.y - HARBOUR) / 3500.0;
        let coast = 33_000.0
            + 1800.0 * libm::expf(-bay * bay)
            + 500.0 * libm::sinf(at.y / 2100.0 + c)
            + 250.0 * libm::sinf(at.y / 900.0 + d);
        let inland = (at.x - coast) / 1000.0;
        let coast = if inland < 0.0 {
            45.0 * inland
        } else {
            12.0 * inland + 3.0 * inland * inland
        };
        // The higher of the two, with a soft edge between them.
        let coast = (coast + SEABED).max(0.0);
        let square = |value: f32| value * value;
        let sum = square(square(island)) + square(square(coast));
        sum.sqrt().sqrt() - SEABED
    }
}

/// A long wave that comes to an island and to the coast behind it.
pub fn tsunami(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let [height, long, ..] = now.knobs;
    let spacing = OCEAN[0] / now.cells as f32;
    let size = [now.cells, (OCEAN[1] / spacing).round() as u32];
    let land = Land::new(now.seed);
    let floor = Floor::sea(size, spacing, |at| land.height(at));
    let mut settings = ShallowSettings {
        roughness: 0.03,
        dry: 0.02,
        ..ShallowSettings::new(&floor, SEABED + 2.0 * height)
    };
    let speed = libm::sqrtf(settings.gravity * SEABED);
    let length = 1000.0 * long / speed / 3.0;
    settings.shores = [
        [
            Shore::Swell {
                height,
                signal: Signal {
                    frequency: 0.0,
                    phase: 0.25,
                    start: 2.5 * length,
                    envelope: Envelope::Burst {
                        length,
                        again: None,
                    },
                },
            },
            Shore::Wall,
        ],
        // A wave that goes along them keeps its height.
        [Shore::Wall; 2],
    ];
    let crest = 3.0 * libm::sqrtf(settings.gravity * (SEABED + height)) - 2.0 * speed;
    // The first water in front of the harbour that is a few metres deep.
    let row = (HARBOUR / spacing) as usize;
    let along = &floor.heights()[row * size[0] as usize..][..size[0] as usize];
    let harbour = along.iter().rposition(|&ground| ground < -6.0).unwrap_or(0);
    let water = Shallow::new(gpu, settings, floor, |_| 0.0)?;
    Ok(Pool::stage(Start {
        water: Water::Shallow(water),
        plan: Box::new(Tsunami {
            harbour: row * size[0] as usize + harbour,
            height,
            speed: crest,
            crests: vec![],
            gone: false,
            levels: vec![],
            highest: [0.0; 2],
            flooded: 0.0,
        }),
        look: Look::Sea(WaterStyle {
            body: [0.004, 0.045, 0.085],
            murky: [0.055, 0.020, 0.015],
            tall: 10.0,
            base: -SEABED - 60.0,
            foam: 0.03,
            swell: 0.4 * height,
            shore: 14.0,
        }),
        brush: 1200.0,
        push: 25.0,
        land: [50.0, -40.0],
    }))
}

struct Tsunami {
    /// The cell where its water level is read.
    harbour: usize,
    /// How high the wave is in the open sea.
    height: f32,
    /// How fast the crest should go there.
    speed: f32,
    /// Times and places of the crest there, until it leaves.
    crests: Vec<[f32; 2]>,
    gone: bool,
    /// Times and levels in the harbour.
    levels: Vec<[f32; 2]>,
    /// How high the water has got on the island and on the coast.
    highest: [f32; 2],
    /// How much land is under water, in square kilometres.
    flooded: f32,
}

impl Tsunami {
    /// How fast the crest went, from first to last.
    fn measured(&self) -> Option<f32> {
        let (first, last) = (self.crests.first()?, self.crests.last()?);
        (last[1] - first[1] > 2000.0).then(|| (last[1] - first[1]) / (last[0] - first[0]))
    }
}

impl Plan for Tsunami {
    fn see(&mut self, water: &Water, shot: &Shot) {
        let Water::Shallow(shallow) = water else {
            return;
        };
        let (floor, time) = (shallow.floor(), shot.time as f32);
        let (wide, spacing) = (floor.size()[0] as usize, floor.spacing());
        let mut flooded = 0;
        for (i, (&level, &ground)) in shot.levels.iter().zip(floor.heights()).enumerate() {
            // Less than this is spray.
            if ground > 0.0 && level - ground > 0.2 {
                flooded += 1;
                let coast = usize::from((i % wide) as f32 * spacing > 25_000.0);
                self.highest[coast] = self.highest[coast].max(level);
            }
        }
        self.flooded = flooded as f32 * spacing * spacing * 1e-6;
        self.levels.push([time, shot.levels[self.harbour]]);
        // Along the edge of the picture, far from the island, until it gets less deep.
        let row = &shot.levels[wide * (1500.0 / spacing) as usize..][..wide];
        let open = &row[..(25_000.0 / spacing) as usize];
        let top = (0..open.len()).max_by(|&a, &b| open[a].total_cmp(&open[b]));
        if let Some(top) = top
            && open[top] > 0.1
            && top > 3
            && !self.gone
        {
            let [at, _] = peak_at(open, top);
            let at = (at + 0.5) * spacing;
            // What comes later was thrown back by the coast.
            self.gone = at > 22_000.0;
            self.crests.push([time, at]);
        }
    }

    fn facts(&self, _now: &Choices) -> Vec<Fact> {
        let speed = |value: f32| format!("{:.0} km/h", value * 3.6);
        let height = |value: f32| format!("{value:.1} m");
        let measured = self.measured().map_or_else(|| "-".to_owned(), speed);
        vec![
            Fact::known("The wave goes", measured, speed(self.speed)),
            Fact::new("Highest on the island", height(self.highest[0])),
            Fact::new("Highest on the coast", height(self.highest[1])),
            Fact::new("Land under water", format!("{:.1} km²", self.flooded)),
        ]
    }

    fn marks(&self, water: &Water, tall: f32) -> Vec<Mark> {
        let wide = water.size()[0] as usize;
        let cell = Vec2::new((self.harbour % wide) as f32, (self.harbour / wide) as f32);
        let at = (cell + 0.5) * water.spacing();
        let level = self.levels.last().map_or(0.0, |&[_, level]| level);
        let at = Vec3::new(at.x, level * tall, at.y);
        vec![Mark::Dot(at), Mark::Label(at, "Harbour".to_owned())]
    }

    fn plot(&self) -> Option<Plot> {
        // At least as high as the wave, so that ripples before it stay small.
        let ends = [-0.5 * self.height, self.height];
        let range = self.levels.iter().fold(ends, |[low, high], &[_, level]| {
            [low.min(level), high.max(level)]
        });
        Some(Plot {
            title: "WATER IN THE HARBOUR",
            curves: vec![(self.levels.clone(), MEASURED)],
            range: Some(range),
        })
    }
}

/// How long and wide the piece of a pond is.
const POND: f32 = 2.0;

/// Rain on a pond, or a finger that is dipped into it again and again.
pub fn pond(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let settings = DeepSettings {
        depth: 0.5,
        time_step: 1.0 / 240.0,
        ..DeepSettings::new([now.cells; 2], POND / now.cells as f32)
    };
    let settings = DeepSettings {
        time_step: settings.time_step.min(settings.longest_time_step()),
        ..settings
    };
    let deep = Deep::new(gpu, settings)?;
    let finger = now.pick == 1;
    Ok(Pool::stage(Start {
        water: Water::Deep(deep),
        plan: Box::new(Pond {
            finger,
            rng: Rng::new(now.seed.into(), 2),
            next: 0.0,
            knobs: [0.0; 2],
            fallen: 0,
            rough: 0.0,
            long: None,
            row: vec![],
        }),
        look: Look::Sea(WaterStyle {
            body: [0.010, 0.060, 0.065],
            murky: [8.0, 4.0, 4.0],
            tall: 2.0,
            base: -0.12,
            foam: 0.0,
            swell: 0.004,
            shore: 1.0,
        }),
        brush: 0.03,
        push: 0.02,
        land: [0.0; 2],
    }))
}

struct Pond {
    /// Whether it is the finger and not the rain.
    finger: bool,
    rng: Rng,
    /// When the next drop falls.
    next: f64,
    /// Drops in a second, and how often the finger goes in in a second.
    knobs: [f32; 2],
    /// Drops so far.
    fallen: u64,
    /// How high waves are, as the root of the mean square.
    rough: f32,
    /// From crest to crest.
    long: Option<f32>,
    /// The surface from the finger to one side.
    row: Vec<[f32; 2]>,
}

impl Pond {
    /// How long waves are that go up and down this often.
    fn wave(settings: &DeepSettings, frequency: f32) -> f64 {
        let turns = |wave: f64| {
            let turning = known::water_wave(
                settings.gravity.into(),
                settings.tension.into(),
                settings.depth.into(),
                wave,
            );
            turning / f64::from(TAU)
        };
        let [mut long, mut short] = [1e-3, 1e5];
        for _ in 0..100 {
            let middle = 0.5 * (long + short);
            if turns(middle) < frequency.into() {
                long = middle;
            } else {
                short = middle;
            }
        }
        f64::from(TAU) / long
    }
}

impl Plan for Pond {
    fn tune(&mut self, _water: &mut Water, now: &Choices) -> Result<()> {
        if self.knobs[0] == 0.0 {
            // It hasn't rained for a while.
            self.next = 0.0;
        }
        self.knobs = [now.knobs[0], now.knobs[1]];
        Ok(())
    }

    fn act(&mut self, water: &mut Water) -> Result<u32> {
        let Water::Deep(water) = water else {
            return Ok(u32::MAX);
        };
        let [rain, often] = self.knobs;
        let (time, step) = (water.time(), f64::from(water.settings().time_step));
        if self.finger {
            // It pushes as a sine does, and softly at first.
            let turns = time * f64::from(often);
            let push = libm::sin(turns * f64::from(TAU)) * (0.5 * turns).min(1.0) * step;
            water.hit(Vec2::splat(0.5 * POND), 0.012, 9.0 * push as f32);
            return Ok(1);
        }
        if rain == 0.0 {
            return Ok(u32::MAX);
        }
        if self.next == 0.0 {
            self.next = time;
        }
        while self.next <= time {
            let at = Vec2::from_array(std::array::from_fn(|_| self.rng.next_f32())) * POND;
            let size = 0.6 + 0.8 * self.rng.next_f32();
            // The hole that a drop leaves is much wider than the drop.
            water.drop(at, 0.010 * size, -0.010 * size);
            self.fallen += 1;
            // The time between drops of steady rain has no memory.
            let wait = -libm::log(1.0 - f64::from(self.rng.next_f32()));
            self.next += (wait / f64::from(rain)).max(1e-9);
        }
        let steps = ((self.next - time) / step).ceil();
        Ok(steps.clamp(1.0, 1e6) as u32)
    }

    fn see(&mut self, water: &Water, shot: &Shot) {
        let square: f32 = shot.levels.iter().map(|level| level * level).sum();
        self.rough = (square / shot.levels.len() as f32).sqrt();
        if !self.finger {
            return;
        }
        let wide = water.size()[0] as usize;
        let spacing = water.spacing();
        // From the middle to the strip that takes in waves.
        let Water::Deep(deep) = water else {
            return;
        };
        let end = wide - (deep.settings().margin / spacing) as usize;
        let row = &shot.levels[wide * (wide / 2)..][..wide];
        let place = |i: f32| (i + 0.5) * spacing - 0.5 * POND;
        self.row = (wide / 2..end).map(|i| [place(i as f32), row[i]]).collect();
        let usual = Self::wave(deep.settings(), self.knobs[1]) as f32;
        // Close to the finger they are a little different.
        let first = wide / 2 + (1.5 * usual / spacing) as usize;
        self.long = row.get(first..end).and_then(|far| {
            let crests = peaks(far, 0.1);
            let (first, last) = (crests.first()?, crests.last()?);
            let count = crests.len() - 1;
            (count > 0).then(|| (last - first) / count as f32 * spacing)
        });
    }

    fn facts(&self, now: &Choices) -> Vec<Fact> {
        if !self.finger {
            return vec![
                Fact::new("Drops so far", self.fallen.to_string()),
                Fact::new("Mean height", format!("{:.2} mm", 1000.0 * self.rough)),
            ];
        }
        let settings = DeepSettings {
            depth: 0.5,
            ..DeepSettings::new([1; 2], 1.0)
        };
        let often = now.knobs[1];
        let known = Self::wave(&settings, often) as f32;
        let long = |value: f32| format!("{:.2} cm", 100.0 * value);
        let speed = |value: f32| format!("{:.1} cm/s", 100.0 * value * often);
        let or_nothing = |show: &dyn Fn(f32) -> String| self.long.map_or("-".to_owned(), show);
        vec![
            Fact::known("Crest to crest", or_nothing(&long), long(known)),
            Fact::known("Crests go", or_nothing(&speed), speed(known)),
        ]
    }

    fn plot(&self) -> Option<Plot> {
        self.finger.then(|| Plot {
            title: "THE SURFACE, FROM THE FINGER TO THE SIDE",
            curves: vec![(self.row.clone(), MEASURED)],
            range: None,
        })
    }
}

/// How long and wide the piece of the sea with the boat is.
const SEA: f32 = 192.0;

/// How long the boat is, and half its width.
const LONG: f32 = 7.0;
const HALF: f32 = 1.1;

/// A boat, and what it leaves behind.
pub fn boat(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let settings = DeepSettings {
        depth: now.knobs[2],
        ..DeepSettings::new([now.cells; 2], SEA / now.cells as f32)
    };
    let deep = Deep::new(gpu, settings)?;
    Ok(Pool::stage(Start {
        water: Water::Deep(deep),
        plan: Box::new(Boat {
            speed: 0.0,
            turn: 0.0,
            heading: 0.0,
            stepped: 0,
            angle: 0.0,
            straight: 0.0,
            long: None,
            strongest: None,
            lies: [0.0; 3],
        }),
        look: Look::Sea(WaterStyle {
            body: [0.004, 0.040, 0.075],
            murky: [0.4, 0.15, 0.12],
            tall: 1.5,
            base: -9.0,
            foam: 0.28,
            swell: 0.35,
            shore: 1.0,
        }),
        brush: 2.0,
        push: 0.8,
        land: [0.0; 2],
    }))
}

struct Boat {
    speed: f32,
    /// In radians for each second.
    turn: f32,
    /// In radians, from x towards z.
    heading: f32,
    /// The step that it turned for last.
    stepped: u64,
    /// That of the edge of its wake, from the formula.
    angle: f64,
    /// When it began to go straight on, as fast as now.
    straight: f64,
    /// From crest to crest behind it.
    long: Option<f32>,
    /// The angle at which waves are highest.
    strongest: Option<f32>,
    /// How high the water is in its middle, and how much higher ahead and to the right.
    lies: [f32; 3],
}

impl Boat {
    fn ahead(&self) -> Vec2 {
        let (sin, cos) = libm::sincosf(self.heading);
        Vec2::new(cos, sin)
    }

    /// How far behind it the wake is as it should be, some time after it began to go straight on.
    fn settled(&self, time: f64) -> f32 {
        // The energy of the waves behind it is half as fast as it is.
        (0.5 * f64::from(self.speed) * (time - self.straight)) as f32
    }

    /// From crest to crest of waves that are as fast as the boat, if there are any.
    fn wave(&self, settings: &DeepSettings) -> Option<f32> {
        let [gravity, depth] = [settings.gravity, settings.depth].map(f64::from);
        let speed = f64::from(self.speed);
        let faster = |wave: f64| known::water_wave(gravity, 0.0, depth, wave) / wave > speed;
        if self.speed <= 0.0 || !faster(1e-4) {
            return None;
        }
        let [mut long, mut short] = [1e-4, 1e4];
        for _ in 0..100 {
            let middle = 0.5 * (long + short);
            if faster(middle) {
                long = middle;
            } else {
                short = middle;
            }
        }
        Some((f64::from(TAU) / long) as f32)
    }
}

impl Plan for Boat {
    fn tune(&mut self, water: &mut Water, now: &Choices) -> Result<()> {
        let time = water.time();
        let Water::Deep(water) = water else {
            return Ok(());
        };
        let [speed, turn, depth, _] = now.knobs;
        let turn = turn.to_radians();
        let deep = water.settings().depth;
        if self.speed != speed || self.turn != turn || deep != depth {
            self.straight = time;
        }
        (self.speed, self.turn) = (speed, turn);
        let gravity = water.settings().gravity.into();
        self.angle = known::wake_angle(gravity, depth.into(), speed.into());
        water.set_settings(DeepSettings {
            depth,
            ..water.settings().clone()
        })?;
        Ok(())
    }

    fn act(&mut self, water: &mut Water) -> Result<u32> {
        let Water::Deep(water) = water else {
            return Ok(u32::MAX);
        };
        let step = water.settings().time_step;
        let since = water.steps() - self.stepped;
        self.stepped = water.steps();
        self.heading += self.turn * step * since as f32;
        let ahead = self.ahead();
        // The boat stays, and the water goes.
        water.set_settings(DeepSettings {
            current: -self.speed * ahead,
            ..water.settings().clone()
        })?;
        water.set_hulls(&[Hull {
            at: Vec2::splat(0.5 * SEA),
            velocity: Vec2::ZERO,
            heading: ahead,
            length: 0.8 * LONG,
            width: 0.8 * HALF,
            volume: 4.0,
        }]);
        Ok(if self.turn == 0.0 { u32::MAX } else { 1 })
    }

    fn see(&mut self, water: &Water, shot: &Shot) {
        let Water::Deep(deep) = water else {
            return;
        };
        let (wide, spacing) = (water.size()[0] as usize, water.spacing());
        let ahead = self.ahead();
        let side = ahead.perp();
        // The surface so far ahead of the boat and to its side.
        let level = |forth: f32, off: f32| {
            let at = Vec2::splat(0.5 * SEA) + forth * ahead + off * side;
            let at = (at / spacing - 0.5).clamp(Vec2::ZERO, Vec2::splat(wide as f32 - 1.001));
            let low = at.floor();
            let part = at - low;
            let cell =
                |x: usize, z: usize| shot.levels[low.x as usize + x + wide * (low.y as usize + z)];
            let row = |z| cell(0, z) * (1.0 - part.x) + cell(1, z) * part.x;
            row(0) * (1.0 - part.y) + row(1) * part.y
        };
        let mean = |a: f32, b: f32| 0.5 * (a + b);
        let [bow, stern] = [0.4, -0.4].map(|part| level(part * LONG, 0.0));
        let [left, right] = [-HALF, HALF].map(|off| level(0.0, off));
        self.lies = [
            mean(mean(bow, stern), mean(left, right)),
            (bow - stern) / (0.8 * LONG),
            (right - left) / (2.0 * HALF),
        ];
        let settings = deep.settings();
        let long = self.wave(settings).unwrap_or(16.0);
        let last = (0.5 * SEA - settings.margin).min(self.settled(shot.time));
        // The first wave is still that of the hull.
        let first = 1.2 * long;
        (self.long, self.strongest) = (None, None);
        if self.turn != 0.0 || last < first + 1.3 * long {
            return;
        }
        let fine = 0.02 * long;
        let behind: Vec<f32> = (0..((last - first) / fine) as usize)
            .map(|i| level(-first - i as f32 * fine, 0.0))
            .collect();
        let crests = peaks(&behind, 0.2);
        if let (Some(from), Some(to)) = (crests.first(), crests.last())
            && crests.len() > 1
        {
            self.long = Some((to - from) / (crests.len() - 1) as f32 * fine);
        }
        // The highest crest at each distance, and the line from the boat that is closest to them.
        let sums = behind.iter().enumerate().fold([0.0; 2], |[a, b], (i, _)| {
            let far = first + i as f32 * fine;
            let across: Vec<f32> = (0..(0.6 * far / spacing) as usize)
                .map(|j| level(-far, j as f32 * spacing).abs())
                .collect();
            let top = (0..across.len()).max_by(|&a, &b| across[a].total_cmp(&across[b]));
            let off = top.map_or(0.0, |top| peak_at(&across, top)[0] * spacing);
            [a + off * far, b + far * far]
        });
        self.strongest = Some(libm::atanf(sums[0] / sums[1]).to_degrees());
    }

    fn facts(&self, now: &Choices) -> Vec<Fact> {
        let settings = DeepSettings {
            depth: now.knobs[2],
            ..DeepSettings::new([1; 2], 1.0)
        };
        let metres = |value: f32| format!("{value:.1} m");
        let degrees = |value: f32| format!("{value:.1}°");
        let nothing = || "-".to_owned();
        let behind = self.long.map_or_else(nothing, metres);
        let edge = format!("< {}", degrees(self.angle.to_degrees() as f32));
        vec![
            match self.wave(&settings) {
                Some(known) => Fact::known("Waves behind it", behind, metres(known)),
                None => Fact::new("Waves behind it", "none"),
            },
            Fact::known(
                "Highest waves at",
                self.strongest.map_or_else(nothing, degrees),
                edge,
            ),
        ]
    }

    fn marks(&self, water: &Water, _tall: f32) -> Vec<Mark> {
        let Water::Deep(deep) = water else {
            return vec![];
        };
        let far = (0.5 * SEA - deep.settings().margin).min(self.settled(water.time()));
        if self.turn != 0.0 || self.speed <= 0.0 || far < 1.5 * LONG {
            return vec![];
        }
        let start = Vec2::splat(0.5 * SEA) + 0.4 * LONG * self.ahead();
        [-1.0, 1.0]
            .map(|way| {
                let (sin, cos) = libm::sincosf(way * self.angle as f32);
                let along = Vec2::new(cos, sin).rotate(-self.ahead());
                let ends = [start, start + far / cos.max(0.2) * along];
                Mark::Line(ends.map(|at| Vec3::new(at.x, 0.0, at.y)).to_vec(), KNOWN)
            })
            .to_vec()
    }

    fn facets(&self, _water: &Water, tall: f32) -> Vec<Facet> {
        let ahead = self.ahead().extend(0.0);
        let ahead = Vec3::new(ahead.x, 0.0, ahead.y);
        let right = Vec3::new(-ahead.z, 0.0, ahead.x);
        let [high, pitch, roll] = self.lies;
        let middle = Vec3::new(0.5 * SEA, high * tall, 0.5 * SEA);
        let place = |[x, y, z]: [f32; 3]| {
            let up = y + tall * (pitch * x + roll * z);
            middle + ahead * x + right * z + Vec3::Y * up
        };
        hull()
            .into_iter()
            .map(|(corners, colour)| Facet {
                corners: corners.map(|corner| place(corner).extend(0.0).to_array()),
                colour,
            })
            .collect()
    }
}

/// The triangles of the boat: ahead, up and to the right of its middle.
fn hull() -> Vec<([[f32; 3]; 3], [f32; 4])> {
    const RED: [f32; 4] = [0.50, 0.035, 0.025, 0.0];
    const DECK: [f32; 4] = [0.45, 0.27, 0.13, 0.0];
    const WHITE: [f32; 4] = [0.75, 0.76, 0.74, 0.0];
    const DARK: [f32; 4] = [0.03, 0.05, 0.07, 0.0];
    let mut triangles = vec![];
    let mut quad = |[a, b, c, d]: [[f32; 3]; 4], colour| {
        triangles.push(([a, b, c], colour));
        triangles.push(([a, c, d], colour));
    };
    // Ribs from stern to bow: where, half the width at the top and below, and how high.
    let ribs: [[f32; 4]; 6] = [
        [-0.5, 0.80, 0.62, 0.75],
        [-0.25, 0.96, 0.74, 0.75],
        [0.0, 1.0, 0.74, 0.80],
        [0.22, 0.88, 0.56, 0.92],
        [0.40, 0.52, 0.25, 1.08],
        [0.5, 0.03, 0.02, 1.22],
    ];
    let top = |[x, wide, _, high]: [f32; 4], side: f32| [x * LONG, high, side * wide * HALF];
    let low = |[x, _, wide, _]: [f32; 4], side: f32| [x * LONG * 0.94, -0.6, side * wide * HALF];
    for pair in ribs.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        for side in [-1.0, 1.0] {
            quad(
                [low(a, side), low(b, side), top(b, side), top(a, side)],
                RED,
            );
        }
        let down = |at: [f32; 3]| [at[0], at[1] - 0.15, at[2] * 0.96];
        quad(
            [top(a, -1.0), top(b, -1.0), top(b, 1.0), top(a, 1.0)].map(down),
            DECK,
        );
    }
    let stern = ribs[0];
    quad(
        [
            low(stern, -1.0),
            low(stern, 1.0),
            top(stern, 1.0),
            top(stern, -1.0),
        ],
        RED,
    );
    // A cabin with windows around it.
    for ([back, front], [below, above], wide, colour) in [
        ([-1.6, 0.9], [0.6, 1.35], 0.72, WHITE),
        ([-1.5, 0.75], [1.35, 1.8], 0.66, DARK),
        ([-1.7, 0.9], [1.8, 1.92], 0.76, WHITE),
    ] {
        let corner = |x: f32, y: f32, side: f32| [x, y, side * wide];
        for side in [-1.0, 1.0] {
            quad(
                [
                    corner(back, below, side),
                    corner(front, below, side),
                    corner(front, above, side),
                    corner(back, above, side),
                ],
                colour,
            );
        }
        for x in [back, front] {
            quad(
                [
                    corner(x, below, -1.0),
                    corner(x, below, 1.0),
                    corner(x, above, 1.0),
                    corner(x, above, -1.0),
                ],
                colour,
            );
        }
        quad(
            [
                corner(back, above, -1.0),
                corner(front, above, -1.0),
                corner(front, above, 1.0),
                corner(back, above, 1.0),
            ],
            colour,
        );
    }
    triangles
}
