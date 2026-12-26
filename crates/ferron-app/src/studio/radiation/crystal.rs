//! A crystal that flashes when a gamma ray leaves energy in it.

use std::fmt::Write as _;
use std::sync::Arc;

use anyhow::Result;
use egui::{Align2, Color32, FontId, Painter};
use ferron_core::glam::{DVec3, Mat4, Vec3};
use ferron_gpu::{GpuContext, Later, Pace, Way};
use ferron_radiation::{
    Body, Cuts, Dice, Fate, Finish, Flight, Kind, Light, LightSettings, Matter, Particle, Scenery,
    Sensor, Space, Sparks, Step, Tally, Thing, Watcher, compton_edge, histories,
};
use ferron_view::camera::Picture;
use ferron_view::flights::{Disc, FlightRenderer, FlightStyle, Part, Sensors, Track, Ways};

use super::coming::Coming;
use super::plot::Plot;
use super::{Choices, Facts, Show, colour, energy, many, slowed, small, stored};
use crate::studio::simulation::{Canvas, Target};
use crate::studio::view::View;
use crate::studio::widgets::{checkbox, chip, exact_slider, section_label, short};

/// Half the size of the crystal, which is as wide as long: 3 inches \[m\].
const HALF: f64 = 1.5 * 0.0254;
/// With its shell of aluminium.
const SHELL: f64 = HALF + 1e-3;
/// Where the source is in front of it \[m\].
const AWAY: f64 = 0.1;

/// Sensors on its back: the distance from one to the next, and their size \[m\].
const SPACING: f64 = 0.0088;
const SIZE: f64 = 0.0080;
/// The share of light they see. Good ones made of silicon see that much.
const SEES: f64 = 0.4;

/// Gamma rays with energies that are known well \[MeV\].
const KNOWN: [(&str, f64); 4] = [
    ("Caesium-137", 0.661_66),
    ("Potassium-40", 1.460_82),
    ("Cobalt-60", 1.332_49),
    ("Annihilation", 0.510_999),
];

const BINS: usize = 180;
/// Gamma rays for the diagram that are followed together. In a window, ten times as many.
const TOGETHER: u64 = 400;
/// Enough of them.
const ENOUGH: u64 = 3_000_000;

/// \[ns\]
const END: f64 = 1000.0;
const HOLD: f64 = 1.0;
/// Parts of that time in which photons are counted.
const TIMES: usize = 200;

struct Site {
    space: Arc<Space>,
    scenery: Scenery,
    sensors: Vec<[f64; 3]>,
    settings: LightSettings,
    wires: Vec<Track>,
}

fn nothing() -> Result<Matter> {
    Ok(Matter::new("almost nothing", 1e-12, &[(1, 1.0)], 0.0)?)
}

impl Site {
    fn new() -> Result<Self> {
        let along = [1.0, 0.0, 0.0];
        let space = Space::new(
            vec![nothing()?, Matter::aluminium(), Matter::sodium_iodide()],
            vec![
                Body::block(0, [0.5; 3]),
                Body::tube(1, SHELL, SHELL).pointed(along),
                Body::tube(2, HALF, HALF).pointed(along),
            ],
        )?;
        let mut sensors = vec![];
        for row in -4..=4 {
            for column in -4..=4 {
                let [y, z] = [row, column].map(|i| SPACING * f64::from(i));
                if libm::hypot(y, z) + 0.72 * SIZE < HALF {
                    sensors.push([HALF - 0.6e-3, y, z]);
                }
            }
        }
        // The same numbers for matter as in the space above.
        let mut things = vec![Thing {
            body: Body::tube(2, HALF, HALF).pointed(along),
            outside: None,
            finish: 0,
        }];
        things.extend(sensors.iter().map(|at| Thing {
            body: Body::block(2, [0.4e-3, 0.5 * SIZE, 0.5 * SIZE]).at(*at),
            outside: Some(2),
            finish: 1,
        }));
        Ok(Self {
            scenery: Scenery {
                matters: space.matters.clone(),
                things,
                finishes: vec![
                    // White powder is packed around such crystals.
                    Finish::Matte(0.96),
                    Finish::Sensor(Sensor {
                        sees: vec![[250.0, SEES], [750.0, SEES]],
                        shine: 0.0,
                        blur: 0.0,
                    }),
                ],
                flat: false,
            },
            space: Arc::new(space),
            sensors,
            settings: LightSettings {
                bins: TIMES as u32,
                width: (END / TIMES as f64) as f32,
                events: 2000,
                ways: 32_000,
                corners: 40,
                piece: 1 << 18,
                ..LightSettings::default()
            },
            wires: wires(),
        })
    }

    fn cuts() -> Cuts {
        Cuts {
            charged: 0.03,
            hit: 0.06,
            ..Cuts::default()
        }
    }

    /// A gamma ray from the source that could hit the crystal.
    fn gamma(energy: f64, dice: &mut Dice) -> Particle {
        let least = AWAY / libm::hypot(AWAY, SHELL);
        let cos = least + (1.0 - least) * dice.roll();
        Particle {
            kind: Kind::Photon,
            at: [-SHELL - AWAY, 0.0, 0.0],
            along: dice.turned([1.0, 0.0, 0.0], cos, false),
            energy,
            time: 0.0,
        }
    }
}

fn wires() -> Vec<Track> {
    let mut lines = vec![];
    let mut line = |a: [f64; 3], b: [f64; 3], bright: f32| {
        let grey = [0.5, 0.65, 1.0].map(|v| v * bright);
        lines.push(Track::still(small(a), small(b), 1.0, grey));
    };
    let place = |x: f64, i: u32, count: u32| {
        let (sin, cos) = libm::sincos(std::f64::consts::TAU * f64::from(i) / f64::from(count));
        [x, HALF * cos, HALF * sin]
    };
    for x in [-HALF, HALF] {
        for i in 0..72 {
            line(place(x, i, 72), place(x, i + 1, 72), 0.14);
        }
    }
    for i in 0..12 {
        line(place(-HALF, i, 12), place(HALF, i, 12), 0.05);
    }
    lines
}

/// Collects the light, the tracks, and the energy that stays in the crystal.
struct Seen<'a> {
    sparks: Sparks<'a>,
    tracks: Vec<Track>,
    kept: f64,
    places: Vec<([f64; 3], f64)>,
}

impl Watcher for Seen<'_> {
    fn step(&mut self, step: &Step) {
        self.sparks.step(step);
        if step.body == 2 {
            self.kept += step.kept;
            self.places.push((step.to, step.kept));
        }
        let photon = step.kind == Kind::Photon;
        // The gamma ray itself, but not each of the X-rays.
        if photon && step.energy[0] < 0.04 {
            return;
        }
        let strength = if photon { 1.6 } else { 2.5 };
        let own = colour(step.kind).map(|v| v * strength);
        self.tracks.push(Track {
            from: small(step.from),
            width: if photon { 1.6 } else { 2.6 },
            to: small(step.to),
            from_time: step.time[0] as f32,
            from_colour: own,
            to_time: step.time[1] as f32,
            to_colour: own,
            _pad: 0.0,
        });
    }
}

/// Adds up what stays in the crystal.
struct Kept(f64);

impl Watcher for Kept {
    fn step(&mut self, step: &Step) {
        if step.body == 2 {
            self.0 += step.kept;
        }
    }
}

struct Event {
    tracks: Vec<Track>,
    photons: u64,
    mean: f64,
    kept: f64,
    /// Where most of the light is \[m\].
    middle: DVec3,
}

struct Stage {
    renderer: FlightRenderer,
    light: Light,
    pace: Pace,
    later: Later<u32>,
    discs: wgpu::Buffer,
    /// What each sensor saw until now.
    until: wgpu::Buffer,
}

impl Stage {
    fn new(
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        format: wgpu::TextureFormat,
        site: &Site,
    ) -> Result<Self> {
        let discs: Vec<Disc> = site
            .sensors
            .iter()
            .enumerate()
            .map(|(number, at)| Disc {
                place: small(*at),
                radius: 0.5 * SIZE as f32,
                normal: [-1.0, 0.0, 0.0],
                number: number as u32,
            })
            .collect();
        Ok(Self {
            renderer: FlightRenderer::new(gpu, format),
            light: Light::new(gpu, Way::best(gpu), &site.scenery, site.settings)?,
            pace: Pace::new(gpu, 8.0, 1, 1 << 13, 1 << 16),
            later: Later::new(),
            discs: stored(gpu, encoder, &discs),
            until: gpu.storage_buffer("seen until now", 2 * site.sensors.len() as u32),
        })
    }
}

/// What many gamma rays left in the crystal.
struct Spectrum {
    /// For which energy.
    energy: f64,
    counts: Vec<u64>,
    /// Those that left something, and those that left everything.
    seen: u64,
    full: u64,
    done: u64,
}

pub struct Crystal {
    site: Option<Site>,
    stage: Option<Stage>,
    event: Option<Event>,
    tally: Option<Tally>,
    spectrum: Option<Spectrum>,
    /// The next gamma rays for it, by energy and how many there were before.
    coming: Coming<(u64, u64), Vec<f64>>,
    /// The share of all light that the sensors saw in the last flash.
    share: f64,
    time: f64,
    held: f64,
}

impl Crystal {
    pub fn new() -> Self {
        Self {
            site: None,
            stage: None,
            event: None,
            tally: None,
            spectrum: None,
            coming: Coming::new(),
            share: 0.3,
            time: 0.0,
            held: 0.0,
        }
    }
}

/// How exactly light says how much energy it was: the standard deviation as a share.
fn blur(kept: f64, share: f64) -> f64 {
    let flash = Matter::sodium_iodide().flash;
    let (photons, uneven) = flash.map_or((1.0, 0.0), |flash| (flash.photons, flash.uneven));
    (1.0 / (kept * photons * share).max(1.0) + uneven * uneven).sqrt()
}

impl Spectrum {
    fn new(energy: f64) -> Self {
        Self {
            energy,
            counts: vec![0; BINS],
            seen: 0,
            full: 0,
            done: 0,
        }
    }

    /// The energy at the right edge.
    fn last(&self) -> f64 {
        1.2 * self.energy
    }

    /// Add what gamma rays left. Each time has to come after the ones before.
    fn add(&mut self, found: &[f64], seed: u64, share: f64) {
        let mut dice = Dice::new(seed, 7 + self.done);
        for &kept in found {
            if kept <= 1e-6 {
                continue;
            }
            self.seen += 1;
            self.full += u64::from(kept > self.energy - 1e-3);
            let light = kept * (1.0 + blur(kept, share) * dice.normal());
            let bin = light / self.last() * BINS as f64;
            if bin >= 0.0 && bin < BINS as f64 {
                self.counts[bin as usize] += 1;
            }
        }
        self.done += found.len() as u64;
    }
}

/// What each of some gamma rays leaves in the crystal \[MeV\]. `first` is the number of the first.
fn leave(space: &Space, energy: f64, first: u64, count: u64, seed: u64) -> Result<Vec<f64>> {
    let found = histories(
        space,
        Site::cuts(),
        |_, dice| vec![Site::gamma(energy, dice)],
        |_| Kept(0.0),
        count,
        1,
        seed ^ (first + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15),
    )?;
    Ok(found.into_iter().map(|(kept, _)| kept.0).collect())
}

impl Show for Crystal {
    fn restart(&mut self) {
        self.event = None;
        self.tally = None;
        self.time = 0.0;
        self.held = 0.0;
    }

    fn step(&mut self, now: &mut Choices, dt: f64) {
        if self.tally.is_none() {
            return;
        }
        self.time = (self.time + dt * now.speed).min(END);
        if self.time >= END {
            self.held += dt;
        }
        if self.held > HOLD && now.again {
            now.seed = now.seed.wrapping_add(1);
            self.restart();
        }
    }

    fn paint(&self, now: &Choices, painter: &Painter, canvas: &Canvas, view: &View) {
        let grey = Color32::from_rgba_unmultiplied(190, 202, 222, 170);
        let source = Vec3::new((-SHELL - AWAY) as f32, 0.0, 0.0);
        if let Some(at) = view.on_canvas(canvas, source) {
            let text = format!("Gamma of {}\n{:.0} ns", energy(now.energy), self.time);
            let font = FontId::proportional(11.0);
            painter.circle_filled(at, 3.0, Color32::from_rgb(120, 230, 120));
            painter.text(
                at + egui::Vec2::new(0.0, 10.0),
                Align2::CENTER_TOP,
                text,
                font,
                grey,
            );
        }
        let canvas = [canvas.width, canvas.height];
        if let Some(tally) = &self.tally {
            // All sensors together.
            let mut values = vec![0.0; TIMES];
            for sensor in tally.bins.chunks(TIMES) {
                for (sum, count) in values.iter_mut().zip(sensor) {
                    *sum += f64::from(*count);
                }
            }
            let slow = Matter::sodium_iodide().flash.map_or(1.0, |f| f.times[0]);
            let seen: f64 = values.iter().sum();
            let step = END / TIMES as f64;
            // The formula of a crystal that fades, for the light that is seen.
            let fades = |t: f64| seen / slow * step * libm::exp(-t / slow);
            let plot = Plot::new(canvas, 1, [0.0, END], 1.25 * fades(0.0));
            let places = [0.0, 500.0, 1000.0].map(|t| (t, format!("{t:.0} ns")));
            plot.frame(painter, "Photons seen, 5 ns by 5 ns", &places);
            let now = (self.time / step) as usize;
            for value in values.iter_mut().skip(now) {
                *value = 0.0;
            }
            plot.columns(painter, &values, Color32::from_rgb(150, 110, 230));
            let curve = (0..=50).map(|i| f64::from(i) * END / 50.0);
            let orange = Color32::from_rgb(255, 170, 80);
            plot.curve(painter, curve.map(|t| [t, fades(t)]), orange);
        }
        let Some(spectrum) = &self.spectrum else {
            return;
        };
        let values: Vec<f64> = spectrum.counts.iter().map(|n| *n as f64).collect();
        let most = values[BINS / 20..].iter().copied().fold(1.0, f64::max);
        let plot = Plot::new(canvas, 0, [0.0, spectrum.last()], 1.15 * most);
        let places =
            [0.0, 0.5, 1.0].map(|v| (v * spectrum.energy, energy_short(v * spectrum.energy)));
        plot.frame(painter, "How much light, gamma by gamma", &places);
        plot.columns(painter, &values, Color32::from_rgb(70, 130, 215));
        let edge = compton_edge(spectrum.energy);
        plot.mark(
            painter,
            edge,
            "Compton edge",
            Color32::from_rgb(255, 170, 80),
        );
        plot.mark(
            painter,
            spectrum.energy,
            "all of it",
            Color32::from_rgb(120, 230, 120),
        );
        if let Some(event) = &self.event {
            let kept = event.kept / spectrum.energy;
            if kept < 0.99 {
                plot.mark(
                    painter,
                    event.kept,
                    "this one",
                    Color32::from_rgb(230, 230, 240),
                );
            }
        }
    }

    fn controls(&mut self, now: &mut Choices, ui: &mut egui::Ui) {
        let before = *now;
        section_label(ui, "GAMMA RAYS OF");
        ui.horizontal_wrapped(|ui| {
            for (name, energy) in KNOWN {
                if chip(ui, name, (now.energy - energy).abs() < 1e-6) {
                    now.energy = energy;
                }
            }
        });
        exact_slider(ui, "Energy", &mut now.energy, 0.05..=3.0, true, energy);
        if *now != before {
            self.restart();
        }
        section_label(ui, "VIEW");
        exact_slider(ui, "Time (ns/s)", &mut now.speed, 0.2..=500.0, true, short);
        checkbox(ui, &mut now.again, "Go On by Itself");
    }

    fn facts(&self, now: &Choices) -> Facts {
        let mut facts: Facts = vec![];
        if let Some(event) = &self.event {
            facts.push(("Stays in the crystal", energy(event.kept)));
            facts.push(("Photons made", many(event.photons as f64)));
            facts.push(("On average", many(event.mean)));
        }
        if let (Some(event), Some(tally), Some(site)) = (&self.event, &self.tally, &self.site) {
            let seen = f64::from(tally.fates[Fate::Seen as usize]);
            facts.push((
                "Seen",
                format!("{} ({:.0}%)", many(seen), 100.0 * self.share),
            ));
            // Where the light is on average says where the flash was.
            let mut middle = [0.0; 2];
            for (at, count) in site.sensors.iter().zip(&tally.seen) {
                middle[0] += at[1] * f64::from(*count) / seen.max(1.0);
                middle[1] += at[2] * f64::from(*count) / seen.max(1.0);
            }
            let show = |[y, z]: [f64; 2]| format!("{:+.0}, {:+.0} mm", y * 1e3, z * 1e3);
            facts.push(("Flash at", show([event.middle.y, event.middle.z])));
            facts.push(("Middle of what was seen", show(middle)));
            let lost =
                event.photons as f64 - tally.fates.iter().map(|n| f64::from(*n)).sum::<f64>();
            facts.push(("Photons lost", many(lost)));
        }
        if let Some(spectrum) = &self.spectrum {
            facts.push(("Gammas in the diagram", many(spectrum.done as f64)));
            let full = spectrum.full as f64 / spectrum.seen.max(1) as f64;
            facts.push(("Leave everything", format!("{:.1}%", 100.0 * full)));
            if let Some(measured) = heath(now.energy) {
                facts.push(("Measured (Heath 1964)", format!("{:.1}%", 100.0 * measured)));
            }
            let wide = 2.354_82 * blur(now.energy, self.share);
            facts.push(("Width of the peak", format!("{:.1}%", 100.0 * wide)));
        }
        facts
    }

    fn note(&self, now: &Choices) -> String {
        format!(
            "Real: every photon of the flash, its times and its way between white walls. For the eye: \
             {}, colours of sensors by how much they saw.",
            slowed(now.speed)
        )
    }

    fn draw(
        &mut self,
        now: &Choices,
        target: Target<'_>,
        canvas: &Canvas,
        view: &View,
        moving: bool,
    ) -> Result<()> {
        let Target {
            gpu,
            encoder,
            view: picture,
            format,
            patient,
            ..
        } = target;
        if self.site.is_none() {
            self.site = Some(Site::new()?);
        }
        let Some(site) = &self.site else {
            return Ok(());
        };
        if self.stage.is_none() {
            self.stage = Some(Stage::new(gpu, encoder, format, site)?);
        }
        let Some(stage) = &mut self.stage else {
            return Ok(());
        };
        if self.event.is_none() {
            // The next one that leaves something.
            for history in 0..10_000 {
                let seeds = [u64::from(now.seed), history];
                let mut dice = Dice::new(seeds[0], 2 * history + 1);
                let mut seen = Seen {
                    sparks: Sparks::new(&site.space, site.settings.band, 1.0, seeds[0]),
                    tracks: vec![],
                    kept: 0.0,
                    places: vec![],
                };
                let gamma = Site::gamma(now.energy, &mut dice);
                Flight::run(&site.space, Site::cuts(), &[gamma], seeds, &mut seen)?;
                if seen.kept < 0.1 * now.energy {
                    continue;
                }
                stage.light.start(gpu, encoder, &seen.sparks.sources)?;
                stage.later = Later::new();
                let middle = seen
                    .places
                    .iter()
                    .map(|(at, kept)| DVec3::from(*at) * (kept / seen.kept))
                    .sum();
                self.event = Some(Event {
                    photons: seen.sparks.photons(),
                    mean: seen.sparks.mean.iter().sum(),
                    tracks: seen.tracks,
                    kept: seen.kept,
                    middle,
                });
                break;
            }
        }
        let Some(event) = &self.event else {
            return Ok(());
        };
        let [all, done] = stage.light.progress();
        if done < all && moving {
            if patient {
                while stage.light.encode(gpu, encoder, u32::MAX) > 0 {}
            } else {
                stage.pace.start(encoder);
                let count = stage.light.encode(gpu, encoder, stage.pace.size(0));
                stage.pace.stop(encoder, 0, count);
            }
        } else if self.tally.is_none() && moving {
            let tallies = stage.light.tallies();
            let words = (tallies.size() / 4) as usize;
            if let Some(words) = stage.later.take(gpu, patient)? {
                let tally = stage.light.tally(&words);
                let seen = f64::from(tally.fates[Fate::Seen as usize]);
                self.share = (seen / event.photons.max(1) as f64).max(1e-3);
                self.tally = Some(tally);
            } else {
                stage.later.encode(gpu, encoder, tallies, 0, words);
            }
        }
        if moving && self.tally.is_some() {
            self.spectrum
                .take_if(|spectrum| spectrum.energy != now.energy);
            let spectrum = self
                .spectrum
                .get_or_insert_with(|| Spectrum::new(now.energy));
            let (seed, first, energy) = (u64::from(now.seed), spectrum.done, spectrum.energy);
            let count = if patient { TOGETHER } else { 10 * TOGETHER };
            if first < ENOUGH {
                let space = Arc::clone(&site.space);
                let work = move || leave(&space, energy, first, count, seed);
                let key = (energy.to_bits(), first);
                if let Some(found) = self.coming.take(key, patient, work)? {
                    spectrum.add(&found, seed, self.share);
                }
            }
        }

        // Sensors fill up while the crystal shines.
        let seen = self.tally.iter().flat_map(|tally| &tally.seen);
        let most = seen.max().map_or(1.0, |most| f64::from((*most).max(1)));
        let until: Vec<[u32; 2]> = match &self.tally {
            Some(tally) => (0..site.sensors.len())
                .map(|i| {
                    // By the square of what it sees in all, or the white walls make all look the same.
                    let part = f64::from(seen_until(tally, i, self.time)) / most;
                    let level = libm::pow(LEVELS, 0.8 * part * part) - 1.0;
                    [libm::ceil(level) as u32, tally.first[i].to_bits()]
                })
                .collect(),
            None => vec![[0; 2]; site.sensors.len()],
        };
        gpu.record_write(encoder, &stage.until, &until);
        let mut tracks = site.wires.clone();
        tracks.extend(&event.tracks);
        let ready = self.tally.is_some();
        let fine = (canvas.height as f32 / 720.0).max(0.8);
        let part = Part {
            camera: &view.camera,
            place: Mat4::IDENTITY,
            corner: [0.0; 2],
            size: [1.0; 2],
            tracks: &tracks,
            ways: ready.then(|| Ways {
                buffer: stage.light.ways(),
                count: site.settings.ways,
                corners: site.settings.corners,
            }),
            sensors: Some(Sensors {
                discs: &stage.discs,
                count: site.sensors.len() as u32,
                tallies: &stage.until,
                first: 0,
            }),
            style: FlightStyle {
                time: if ready { self.time as f32 } else { -1.0 },
                tail: 0.12,
                width: 1.3 * fine,
                bright: 0.8,
                colours: now.colours,
                times: [0.0, END as f32],
                most: LEVELS as f32,
                halo: 0.02,
                dark: 0.06,
                grow: 0.0,
            },
        };
        let picture = Picture {
            view: picture,
            width: canvas.width,
            height: canvas.height,
        };
        stage.renderer.encode(gpu, encoder, picture, 1.0, &[part]);
        Ok(())
    }

    fn dump(&self, out: &mut String) {
        // Writing to a String cannot fail.
        let _ = writeln!(out, "time: {:.3} ns", self.time);
        if let Some(tally) = &self.tally {
            let _ = writeln!(out, "fates: {:?}", tally.fates);
        }
        if let Some(spectrum) = &self.spectrum {
            let _ = writeln!(out, "in the diagram: {} {}", spectrum.seen, spectrum.full);
        }
    }
}

/// Of brightness, for the sensors.
const LEVELS: f64 = 1e4;

/// How many photons a sensor saw until a time \[ns\].
fn seen_until(tally: &Tally, sensor: usize, time: f64) -> u32 {
    let bins = &tally.bins[sensor * TIMES..(sensor + 1) * TIMES];
    let last = ((time / END * TIMES as f64) as usize).min(TIMES);
    bins[..last].iter().sum()
}

/// The share of gamma rays that leave everything among those that leave something, as measured for such a
/// crystal: energies \[MeV\] and shares.
fn heath(energy: f64) -> Option<f64> {
    let known = [
        (0.320, 0.820),
        (0.478, 0.668),
        (0.662, 0.536),
        (0.835, 0.474),
        (1.115, 0.395),
    ];
    let near = |(own, _): &&(f64, f64)| (own / energy - 1.0).abs() < 0.01;
    known.iter().find(near).map(|(_, share)| *share)
}

fn energy_short(value: f64) -> String {
    if value < 1.0 {
        format!("{:.0} keV", value * 1e3)
    } else {
        format!("{value:.2} MeV")
    }
}
