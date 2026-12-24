//! Scenes with water that is seen from the side: a flood, a beach and a group of waves.

use std::f64::consts::TAU;

use anyhow::Result;
use ferron_core::glam::Vec3;
use ferron_fields::{Deep, DeepSettings, Floor, Shallow, ShallowSettings, Shore, Signal, known};
use ferron_gpu::GpuContext;

use super::water::{Look, Plan, Pool, Shot, Start, Water};
use super::{Choices, Fact, KNOWN, MEASURED, Mark, Stage};

const GRAVITY: f64 = 9.81;

const WATER: [f32; 3] = [0.035, 0.17, 0.36];

fn metres(value: f64) -> String {
    format!("{value:.1} m")
}

fn speed(value: f64) -> String {
    format!("{value:.2} m/s")
}

/// Record these values for all cells of a canal: how high the water is and how much flows.
fn begin(gpu: &GpuContext, water: &Shallow, levels: &[f32], flows: &[f32]) -> Result<()> {
    let still = vec![0.0; levels.len()];
    let values = [levels, flows, &still].concat();
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    water.encode_values(gpu, &mut encoder, &values)?;
    gpu.queue.submit(Some(encoder.finish()));
    Ok(())
}

/// How long the canal with the dam is.
pub const FLOOD: f32 = 400.0;

/// Where the dam was.
const DAM: f64 = 160.0;

/// Water behind a dam that is suddenly gone.
pub fn flood(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let [deep, low, ..] = now.knobs;
    let low = low.min(0.95 * deep);
    let floor = Floor::canal(now.cells, FLOOD / now.cells as f32, |_| 0.0);
    // Some room for waves that the pointer makes.
    let settings = ShallowSettings::new(&floor, 1.3 * deep);
    let water = Shallow::new(gpu, settings, floor, |at| {
        if at.x < DAM as f32 { deep } else { low }
    })?;
    Ok(Pool::stage(Start {
        water: Water::Shallow(water),
        plan: Box::new(Flood {
            deep: deep.into(),
            low: low.into(),
            seen: None,
        }),
        look: Look::Canal {
            colour: WATER,
            tall: 10.0,
            fast: 8.0,
        },
        brush: 12.0,
        push: 2.0,
        land: [0.0; 2],
    }))
}

struct Flood {
    deep: f64,
    low: f64,
    seen: Option<Flooded>,
}

/// What the flood is like at some time.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Flooded {
    time: f64,
    /// How far it has come.
    reach: f64,
    /// How deep the water is where the dam was, and how much flows there.
    depth: f64,
    flow: f64,
    volume: f64,
}

impl Flood {
    /// The depth that counts as flooded: a little more than there was.
    fn risen(&self) -> f64 {
        self.low + 0.05 * (self.deep - self.low)
    }

    /// Where the water should be this deep, as far from the dam as it gets.
    fn reach(&self, time: f64) -> f64 {
        let [mut near, mut far] = [0.0, 3.0 * libm::sqrt(GRAVITY * self.deep) * time];
        for _ in 0..60 {
            let middle = 0.5 * (near + far);
            let [depth, _] = known::dam_break(GRAVITY, self.deep, self.low, middle, time);
            if depth > self.risen() {
                near = middle;
            } else {
                far = middle;
            }
        }
        DAM + near
    }

    /// Whether no wave has come to an end of the canal yet.
    fn undisturbed(&self, time: f64) -> bool {
        let back = libm::sqrt(GRAVITY * self.deep) * time;
        let front = if self.low > 0.0 {
            self.reach(time)
        } else {
            DAM + 2.0 * back
        };
        time > 0.0 && back < DAM && front < f64::from(FLOOD)
    }

    fn volume(&self) -> f64 {
        self.deep * DAM + self.low * (f64::from(FLOOD) - DAM)
    }
}

impl Plan for Flood {
    fn see(&mut self, water: &Water, shot: &Shot) {
        let spacing = f64::from(water.spacing());
        let depths = || shot.levels.iter().map(|&depth| f64::from(depth));
        let Water::Shallow(shallow) = water else {
            return;
        };
        let ground = shallow.floor().heights().iter().map(|&h| f64::from(h));
        let volume = depths()
            .zip(ground)
            .map(|(level, h)| level - h)
            .sum::<f64>();
        let risen = self.risen();
        let reach = depths().rposition(|depth| depth > risen).unwrap_or(0);
        // Between this cell and the next one, on the line between their values.
        let [here, next] = [0, 1].map(|i| {
            let last = shot.levels.len() - 1;
            f64::from(shot.levels[(reach + i).min(last)])
        });
        let part = if here > next {
            ((here - risen) / (here - next)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let dam = (DAM / spacing) as usize;
        let at_dam = |values: &[f32]| 0.5 * f64::from(values[dam - 1] + values[dam]);
        self.seen = Some(Flooded {
            time: shot.time,
            reach: (reach as f64 + 0.5 + part) * spacing,
            depth: at_dam(&shot.levels),
            flow: at_dam(&shot.flows),
            volume: volume * spacing,
        });
    }

    fn facts(&self, _now: &Choices) -> Vec<Fact> {
        let Some(seen) = self.seen else {
            return vec![];
        };
        let flow = |value: f64| format!("{value:.1} m²/s");
        let volume = |value: f64| format!("{value:.0} m²");
        let mut facts = if self.undisturbed(seen.time) {
            let [depth, speed] = known::dam_break(GRAVITY, self.deep, self.low, 0.0, seen.time);
            vec![
                Fact::known(
                    "Flooded up to",
                    metres(seen.reach),
                    metres(self.reach(seen.time)),
                ),
                Fact::known(
                    "Depth at the dam",
                    format!("{:.2} m", seen.depth),
                    format!("{depth:.2} m"),
                ),
                Fact::known("Flows there", flow(seen.flow), flow(depth * speed)),
            ]
        } else {
            vec![
                Fact::new("Flooded up to", metres(seen.reach)),
                Fact::new("Depth at the dam", format!("{:.2} m", seen.depth)),
                Fact::new("Flows there", flow(seen.flow)),
            ]
        };
        facts.push(Fact::known(
            "All water",
            volume(seen.volume),
            volume(self.volume()),
        ));
        facts
    }

    fn marks(&self, water: &Water, tall: f32) -> Vec<Mark> {
        let high = |x: f64, y: f64| Vec3::new(x as f32, y as f32 * tall, 0.0);
        let mut marks = vec![Mark::Label(
            high(DAM, 1.02 * self.deep),
            "Dam until 0 s".to_owned(),
        )];
        let time = water.time();
        if self.undisturbed(time) {
            let points = (0..=400).map(|i| {
                let x = f64::from(i) / 400.0 * f64::from(FLOOD);
                let [depth, _] = known::dam_break(GRAVITY, self.deep, self.low, x - DAM, time);
                high(x, depth)
            });
            marks.push(Mark::Line(points.collect(), KNOWN));
        }
        marks
    }
}

/// How long the canal with the beach is.
pub const BEACH: f32 = 200.0;

/// Where the water ends when it is still, and how deep it is before the beach.
const WATERLINE: f64 = 150.0;
const BAY: f64 = 5.0;

/// A wave that runs up a beach.
pub fn beach(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let [height, gentle, ..] = now.knobs.map(f64::from);
    let swell = now.pick == 1;
    let floor = Floor::canal(now.cells, BEACH / now.cells as f32, |x| {
        ((f64::from(x) - WATERLINE) / gentle).clamp(-BAY, 8.0) as f32
    });
    let mut settings = ShallowSettings::new(&floor, (BAY + 2.0 * height) as f32);
    settings.shores[0][0] = if swell {
        Shore::Swell {
            height: 0.5 * height as f32,
            signal: Signal::tone(0.1),
        }
    } else {
        Shore::Open
    };
    let water = Shallow::new(gpu, settings, floor, |_| 0.0)?;
    if !swell {
        // The front of the wave is just before the beach.
        let sharp = libm::sqrt(0.75 * height / BAY) / BAY;
        let top = WATERLINE - BAY * gentle - libm::acosh(libm::sqrt(20.0)) / sharp;
        let wave = |x: f32| {
            let high = 1.0 / libm::cosh(sharp * (f64::from(x) - top));
            height * high * high
        };
        let floor = water.floor();
        let places = floor.places().zip(floor.heights());
        let (levels, flows): (Vec<_>, Vec<_>) = places
            .map(|(at, &ground)| {
                if ground > 0.0 {
                    return (ground, 0.0);
                }
                // All of it goes towards the beach.
                let depth = wave(at.x) - f64::from(ground);
                let still = libm::sqrt(GRAVITY * -f64::from(ground));
                let speed = 2.0 * (libm::sqrt(GRAVITY * depth) - still);
                (wave(at.x) as f32, (speed * depth) as f32)
            })
            .unzip();
        begin(gpu, &water, &levels, &flows)?;
    }
    Ok(Pool::stage(Start {
        water: Water::Shallow(water),
        plan: Box::new(Beach {
            slope: 1.0 / gentle,
            known: known::run_up(BAY, height, 1.0 / gentle).filter(|_| !swell),
            now: 0.0,
            highest: 0.0,
        }),
        look: Look::Canal {
            colour: WATER,
            tall: 5.0,
            fast: 2.0,
        },
        brush: 5.0,
        push: 0.8,
        land: [0.0; 2],
    }))
}

struct Beach {
    slope: f64,
    /// How high the wave should get, if there is a formula for it.
    known: Option<f64>,
    /// How high the water is on the beach, and how high it has been at most.
    now: f64,
    highest: f64,
}

impl Plan for Beach {
    fn see(&mut self, water: &Water, shot: &Shot) {
        let Water::Shallow(shallow) = water else {
            return;
        };
        let ground = shallow.floor().heights();
        // A film of water doesn't count.
        let wet = |(level, ground): (&f32, &f32)| level - ground > 2e-3 * BAY as f32;
        let last = shot.levels.iter().zip(ground).rposition(wet);
        self.now = last.map_or(-BAY, |last| f64::from(shot.levels[last]));
        self.highest = self.highest.max(self.now);
    }

    fn facts(&self, _now: &Choices) -> Vec<Fact> {
        let height = |value: f64| format!("{value:.2} m");
        let highest = "Highest so far";
        vec![
            Fact::new("Water on the beach", height(self.now)),
            match self.known {
                Some(known) => Fact::known(highest, height(self.highest), height(known)),
                None => Fact::new(highest, height(self.highest)),
            },
        ]
    }

    fn marks(&self, _water: &Water, tall: f32) -> Vec<Mark> {
        let line = |height: f64, colour| {
            let at = WATERLINE + height / self.slope;
            let ends = [at - 6.0, at + 14.0];
            let ends = ends.map(|x| Vec3::new(x as f32, height as f32 * tall, 0.0));
            Mark::Line(ends.to_vec(), colour)
        };
        let mut marks = vec![line(self.highest, MEASURED)];
        marks.extend(self.known.map(|known| line(known, KNOWN)));
        marks
    }
}

/// How long the canal with the group of waves is.
pub const GROUP: f32 = 200.0;

/// Some waves in the middle of still water.
pub fn group(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let [long, depth, ..] = now.knobs.map(f64::from);
    let length = f64::from(GROUP);
    // A whole number of waves fits into the canal, whose ends meet.
    let count = (length / long).round();
    let wave = count * TAU / length;
    let settings = DeepSettings {
        depth: depth as f32,
        open: [false; 2],
        ..DeepSettings::new([now.cells, 1], GROUP / now.cells as f32)
    };
    let [gravity, tension] = [settings.gravity, settings.tension].map(f64::from);
    let turning = |wave| known::water_wave(gravity, tension, depth, wave);
    // Many waves of almost the same length, all of which go up x.
    let start = 0.25 * length;
    let wide = 2.0 * TAU / wave;
    let height = 0.02 * TAU / wave;
    let parts: Vec<_> = (1..now.cells / 2)
        .filter_map(|n| {
            let own = f64::from(n) * TAU / length;
            let off = (own - wave) * wide;
            let weight = libm::exp(-0.5 * off * off);
            (weight > 1e-9).then_some((own, weight))
        })
        .collect();
    let all: f64 = parts.iter().map(|(_, weight)| weight).sum();
    let values: Vec<[f32; 2]> = (0..now.cells)
        .map(|i| {
            let at = (f64::from(i) + 0.5) * f64::from(settings.spacing) - start;
            let mut sums = [0.0; 2];
            for (own, weight) in &parts {
                let (sin, cos) = libm::sincos(own * at);
                sums[0] += weight * cos;
                sums[1] += weight * sin * (gravity + tension * own * own) / turning(*own);
            }
            sums.map(|sum| (sum * height / all) as f32)
        })
        .collect();
    let deep = Deep::new(gpu, settings)?;
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    deep.encode_values(gpu, &mut encoder, &values)?;
    gpu.queue.submit(Some(encoder.finish()));
    Ok(Pool::stage(Start {
        water: Water::Deep(deep),
        plan: Box::new(Group {
            wave,
            start,
            crest: turning(wave) / wave,
            group: known::water_group(gravity, tension, depth, wave),
            seen: vec![],
        }),
        look: Look::Canal {
            colour: WATER,
            // So that they all look as high.
            tall: (0.05 * length / height) as f32,
            fast: 0.0,
        },
        brush: 0.15 * long as f32,
        push: height as f32,
        land: [0.0; 2],
    }))
}

struct Group {
    /// Radians for each unit of length.
    wave: f64,
    /// Where it started.
    start: f64,
    /// How fast crests and the group should go.
    crest: f64,
    group: f64,
    /// The time, how far the crest in its middle has gone, and how far the group has.
    seen: Vec<[f64; 3]>,
}

impl Group {
    /// How fast the crest and the group went, from first to last.
    fn speeds(&self) -> Option<[f64; 2]> {
        let (first, last) = (self.seen.first()?, self.seen.last()?);
        let time = last[0] - first[0];
        (time > 1.0).then(|| [1, 2].map(|i| (last[i] - first[i]) / time))
    }
}

/// `value` plus as many times `period` as bring it closest to `near`.
fn unwound(value: f64, period: f64, near: f64) -> f64 {
    value + ((near - value) / period).round() * period
}

impl Plan for Group {
    fn see(&mut self, water: &Water, shot: &Shot) {
        let spacing = f64::from(water.spacing());
        let length = f64::from(GROUP);
        let [mut crest, mut middle] = [[0.0; 2]; 2];
        for (i, &level) in shot.levels.iter().enumerate() {
            let (level, at) = (f64::from(level), (i as f64 + 0.5) * spacing);
            let (sin, cos) = libm::sincos(self.wave * at);
            crest = [crest[0] + level * cos, crest[1] + level * sin];
            // The canal is a ring.
            let (sin, cos) = libm::sincos(TAU * at / length);
            let square = level * level;
            middle = [middle[0] + square * cos, middle[1] + square * sin];
        }
        let angle = |[x, y]: [f64; 2]| libm::atan2(y, x) / TAU;
        let long = TAU / self.wave;
        let [_, crest_before, group_before] = self.seen.last().copied().unwrap_or_default();
        self.seen.push([
            shot.time,
            unwound(angle(crest) * long - self.start, long, crest_before),
            unwound(angle(middle) * length - self.start, length, group_before),
        ]);
    }

    fn facts(&self, _now: &Choices) -> Vec<Fact> {
        let shown = |i: usize| {
            self.speeds()
                .map_or_else(|| "-".to_owned(), |speeds| speed(speeds[i]))
        };
        vec![
            Fact::new("Crest to crest", metres(TAU / self.wave)),
            Fact::known("Crests go", shown(0), speed(self.crest)),
            Fact::known("The group goes", shown(1), speed(self.group)),
        ]
    }

    fn marks(&self, _water: &Water, _tall: f32) -> Vec<Mark> {
        let length = f64::from(GROUP);
        let Some([time, crest, group]) = self.seen.last() else {
            return vec![];
        };
        let post = |gone: f64, [low, high]: [f32; 2], colour| {
            let x = (self.start + gone).rem_euclid(length) as f32;
            let ends = [low, high].map(|y| Vec3::new(x, y, 0.0));
            Mark::Line(ends.to_vec(), colour)
        };
        let label = |gone: f64, y: f32, text: &str| {
            let x = (self.start + gone).rem_euclid(length) as f32;
            Mark::Label(Vec3::new(x, y, 0.0), text.to_owned())
        };
        vec![
            post(self.group * time, [16.0, 25.0], KNOWN),
            post(*group, [16.0, 25.0], MEASURED),
            label(*group, 25.0, "Middle of the group"),
            post(self.crest * time, [16.0, 33.0], KNOWN),
            post(*crest, [16.0, 33.0], MEASURED),
            label(*crest, 33.0, "The same crest"),
        ]
    }
}
