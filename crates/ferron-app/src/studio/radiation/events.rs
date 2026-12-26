//! Particles in large detectors: the light they make on their way, and the sensors that see it.

use std::f64::consts::{PI, TAU};
use std::fmt::Write as _;
use std::sync::Arc;

use anyhow::Result;
use egui::{Align2, Color32, FontId, Painter, Pos2};
use ferron_core::glam::{DVec3, Mat4, Vec2, Vec3, Vec4};
use ferron_gpu::{GpuContext, Later, Pace, Way};
use ferron_radiation::{
    Cuts, Detector, Fate, Flight, Kind, Ledger, Light, LightSettings, Matter, Motion, Order,
    Particle, Shower, Source, Space, Sparks, Step, Tally, Tank, Watcher, cherenkov_cosine,
    ice_array, range,
};
use ferron_view::camera::{Camera, Picture};
use ferron_view::flights::{
    Disc, FlightRenderer, FlightStyle, Part, SensorColours, Sensors, Track, Ways,
};

use super::coming::Coming;
use super::{Choices, Facts, Show, colour, energy, many, name, slowed, small, stored};
use crate::studio::simulation::{Canvas, Target};
use crate::studio::view::{Hand, View};
use crate::studio::widgets::{checkbox, chip, exact_slider, section_label, short};

/// Which detector it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Place {
    Tank,
    /// A slice through the tank.
    FlatTank,
    Ice,
}

/// The sensors in the ice are this much wider, and see that much squared less.
const LARGER: f64 = 5.0;

/// Most pieces of tracks in the picture.
const TRACKS: usize = 24_000;

/// Seconds that the last picture of an event stays.
const HOLD: f64 = 1.6;

/// The detector, and how to look at it.
struct Site {
    place: Place,
    detector: Detector,
    space: Space,
    tank: Tank,
    cuts: Cuts,
    light: LightSettings,
    /// Lines that are always there.
    wires: Vec<Track>,
}

impl Site {
    fn new(place: Place) -> Result<Self> {
        let tank = Tank::large();
        let detector = match place {
            Place::Tank => tank.detector(Matter::water(), false),
            Place::FlatTank => tank.detector(Matter::water(), true),
            Place::Ice => ice_array(Matter::ice(0.04, 0.008), LARGER),
        };
        let fine = Cuts {
            charged: 0.25,
            photon: 0.3,
            hit: 0.3,
            light: 0.3,
            ..Cuts::default()
        };
        let share = match place {
            // No more of the light than the sensors would see at best.
            Place::Ice => 0.1315 * 0.5 * 0.9 * 0.85 / (LARGER * LARGER) * 1.001,
            _ => 1.0,
        };
        let plain = LightSettings {
            share,
            band: [300.0, 700.0],
            piece: 1 << 19,
            ..LightSettings::default()
        };
        Ok(Self {
            place,
            space: detector.space()?,
            wires: wires(place, &tank, &detector),
            detector,
            tank,
            cuts: match place {
                Place::Ice => Cuts {
                    hit: 1.0,
                    light: 1.0,
                    shower: 200.0,
                    ..fine
                },
                _ => fine,
            },
            light: match place {
                Place::Tank => LightSettings {
                    ways: 60_000,
                    corners: 12,
                    ..plain
                },
                Place::FlatTank => LightSettings {
                    ways: 14_000,
                    corners: 12,
                    ..plain
                },
                Place::Ice => LightSettings {
                    ways: 60_000,
                    corners: 40,
                    order: Order::Rounds { events: 16 },
                    ..plain
                },
            },
        })
    }

    /// From the coordinates of physics, where z is up, to those of the picture.
    fn to_picture(&self) -> Mat4 {
        match self.place {
            Place::FlatTank => Mat4::IDENTITY,
            _ => Mat4::from_cols(Vec4::X, Vec4::NEG_Z, Vec4::Y, Vec4::W),
        }
    }

    /// How far things are apart in it \[m\].
    fn size(&self) -> f64 {
        match self.place {
            Place::Ice => 800.0,
            _ => self.tank.radius,
        }
    }

    fn discs(&self) -> Vec<Disc> {
        self.detector
            .sensors
            .iter()
            .enumerate()
            .map(|(number, at)| Disc {
                place: small(*at),
                radius: match self.place {
                    Place::Ice => 3.2,
                    _ => self.tank.size[0] as f32,
                },
                normal: match self.place {
                    Place::Tank if at[2].abs() >= self.tank.half_height => {
                        [0.0, 0.0, -at[2].signum() as f32]
                    }
                    Place::Tank => small([-at[0], -at[1], 0.0].map(|v| v / self.tank.radius)),
                    _ => [0.0; 3],
                },
                number: number as u32,
            })
            .collect()
    }

    /// Where a place on the walls is when they lie rolled out flat, seen from inside, with the side that
    /// a particle flies to in the middle.
    fn unrolled(&self, at: [f64; 3], heading: f64) -> Vec2 {
        let (radius, half) = (self.tank.radius, self.tank.half_height);
        let (sin, cos) = libm::sincos(heading);
        let (ahead, left) = (at[0] * cos + at[1] * sin, at[1] * cos - at[0] * sin);
        let [across, up] = if at[2].abs() >= half {
            [-left, at[2].signum() * (half + radius + 0.5 - ahead)]
        } else {
            [-radius * libm::atan2(left, ahead), at[2]]
        };
        Vec2::new(across as f32, up as f32)
    }

    fn unrolled_discs(&self, heading: f64) -> Vec<Disc> {
        self.detector
            .sensors
            .iter()
            .enumerate()
            .map(|(number, at)| Disc {
                place: self.unrolled(*at, heading).extend(0.0).to_array(),
                radius: 0.34,
                normal: [0.0; 3],
                number: number as u32,
            })
            .collect()
    }

    /// Where a line through the scene points at: the far wall, or the place nearest to the middle.
    fn target(&self, hand: Hand) -> Option<[f64; 3]> {
        let back = self.to_picture().inverse();
        let from = back.transform_point3(hand.at).as_dvec3();
        let along = back.transform_vector3(hand.along).as_dvec3();
        if self.place == Place::Ice {
            return Some((from - along * from.dot(along)).to_array());
        }
        let wall = self.detector.scenery.things[0].body;
        let [_, far] = wall.crossed(from.to_array(), along.to_array())?;
        (far > 0.0).then(|| (from + along * far).to_array())
    }
}

/// Lines that show how large something is.
fn wires(place: Place, tank: &Tank, detector: &Detector) -> Vec<Track> {
    let line = |a: [f64; 3], b: [f64; 3], bright: f32| {
        Track::still(
            small(a),
            small(b),
            1.0,
            [0.55, 0.7, 1.0].map(|v| v * bright),
        )
    };
    let circle = |z: f64, bright: f32| {
        (0..96).map(move |i| {
            let [a, b] = [i, i + 1].map(|i| {
                let (sin, cos) = libm::sincos(TAU * f64::from(i) / 96.0);
                [tank.radius * cos, tank.radius * sin, z]
            });
            line(a, b, bright)
        })
    };
    match place {
        Place::Tank => circle(tank.half_height, 0.05)
            .chain(circle(-tank.half_height, 0.05))
            .collect(),
        Place::FlatTank => circle(0.0, 0.12).collect(),
        Place::Ice => detector
            .sensors
            .as_chunks::<60>()
            .0
            .iter()
            .map(|string| line(string[0], string[59], 0.028))
            .collect(),
    }
}

/// The outlines of the walls when they lie flat.
fn outlines(tank: &Tank) -> Vec<Track> {
    let grey = [0.03, 0.04, 0.055];
    let line = |a: [f64; 2], b: [f64; 2]| {
        Track::still(
            small([a[0], a[1], 0.0]),
            small([b[0], b[1], 0.0]),
            1.0,
            grey,
        )
    };
    let (radius, half) = (tank.radius, tank.half_height + 0.35);
    let wide = PI * radius;
    let mut lines = vec![
        line([-wide, -half], [wide, -half]),
        line([-wide, half], [wide, half]),
        line([-wide, -half], [-wide, half]),
        line([wide, -half], [wide, half]),
    ];
    for side in [-1.0, 1.0] {
        let middle = side * (tank.half_height + 0.5 + radius);
        lines.extend((0..64).map(|i| {
            let [a, b] = [i, i + 1].map(|i| {
                let (sin, cos) = libm::sincos(TAU * f64::from(i) / 64.0);
                [(radius + 0.2) * cos, middle + (radius + 0.2) * sin]
            });
            line(a, b)
        }));
    }
    lines
}

/// Collects the light, and lines for the picture.
struct Seen<'a> {
    sparks: Sparks<'a>,
    tracks: Vec<Track>,
    /// How far the first particle went \[m\], and its end.
    far: f64,
    /// Whether the first one is still on its way, or its number.
    first: Option<u32>,
}

impl Watcher for Seen<'_> {
    fn step(&mut self, step: &Step) {
        self.sparks.step(step);
        let reach = (DVec3::from(step.to) - DVec3::from(step.from)).length();
        let first = *self.first.get_or_insert(step.track);
        if step.track == first {
            self.far += reach;
        }
        if self.tracks.len() < TRACKS && reach > 0.0 {
            let strength = match step.kind {
                Kind::Photon => 0.12,
                _ if step.track == first => 0.9,
                _ => 0.7,
            };
            let colour = colour(step.kind).map(|v| v * strength);
            self.tracks.push(Track {
                from: small(step.from),
                width: if step.track == first { 2.0 } else { 1.1 },
                to: small(step.to),
                from_time: step.time[0] as f32,
                from_colour: colour,
                to_time: step.time[1] as f32,
                to_colour: colour,
                _pad: 0.0,
            });
        }
    }

    fn shower(&mut self, shower: &Shower) {
        self.sparks.shower(shower);
        // The way that most of its light comes from.
        let matter = &self.sparks.space().matters[0];
        let far = 8.0 * matter.shower_length();
        let Particle {
            at, along, time, ..
        } = shower.start;
        if self.tracks.len() < TRACKS {
            let strength = 0.25 * libm::log10(shower.start.energy / 100.0) as f32;
            self.tracks.push(Track {
                from: small(at),
                width: 2.0,
                to: small(std::array::from_fn(|i| at[i] + far * along[i])),
                from_time: time as f32,
                from_colour: colour(Kind::Electron).map(|v| v * strength),
                to_time: (time + far / ferron_radiation::LIGHT) as f32,
                to_colour: [0.0; 3],
                _pad: 0.0,
            });
        }
    }
}

/// What the sensors saw.
struct Answer {
    tally: Tally,
    /// Times that get the first and the last colour \[ns\].
    times: [f32; 2],
    /// Photons in the brightest sensors.
    most: f32,
    hit: usize,
    /// Of the light with the way of the particle \[deg\].
    angle: f64,
}

/// One particle and all that comes of it.
struct Event {
    /// Taken when the photons start.
    sources: Vec<Source>,
    tracks: Vec<Track>,
    photons: u64,
    mean: f64,
    far: f64,
    ledger: Ledger,
    along: DVec3,
    /// The middle of its light \[m\].
    middle: DVec3,
    /// The mean direction of what makes it.
    heading: DVec3,
    /// The last one flies until then \[ns\].
    end: f64,
}

impl Event {
    fn new(site: &Site, now: &Choices) -> Result<Self> {
        let mut seen = Seen {
            sparks: Sparks::new(
                &site.space,
                site.light.band,
                site.light.share,
                u64::from(now.seed),
            ),
            tracks: vec![],
            far: 0.0,
            first: None,
        };
        let particle = Particle {
            kind: now.particle,
            at: now.start,
            along: now.along,
            energy: now.energy,
            time: 0.0,
        };
        let whole = now.energy > site.cuts.shower
            && matches!(now.particle, Kind::Electron | Kind::Positron | Kind::Photon);
        let ledger = if whole {
            seen.shower(&Shower {
                start: Particle {
                    along: DVec3::from(now.along).normalize().to_array(),
                    ..particle
                },
                body: 0,
            });
            Ledger {
                started: now.energy,
                showers: now.energy,
                ..Ledger::default()
            }
        } else {
            let seeds = [u64::from(now.seed), 0];
            Flight::run(&site.space, site.cuts, &[particle], seeds, &mut seen)?
        };
        let photons = seen.sparks.photons();
        let (mut middle, mut heading) = (DVec3::ZERO, DVec3::ZERO);
        for source in &seen.sparks.sources {
            let share = f64::from(source.count()) / photons.max(1) as f64;
            middle += DVec3::from(source.middle()) * share;
            heading += DVec3::from(source.heading()) * share;
        }
        Ok(Self {
            photons,
            mean: seen.sparks.mean[0],
            tracks: seen.tracks,
            far: seen.far,
            ledger,
            along: DVec3::from(now.along).normalize(),
            middle,
            heading: heading.normalize_or_zero(),
            end: match site.place {
                Place::Ice => 2.0 * site.size() / ferron_radiation::LIGHT + 1800.0,
                _ => 210.0,
            },
            sources: seen.sparks.sources,
        })
    }

    fn answer(&self, site: &Site, tally: Tally) -> Answer {
        let mut times: Vec<f32> = tally
            .first
            .iter()
            .copied()
            .filter(|t| t.is_finite())
            .collect();
        times.sort_unstable_by(f32::total_cmp);
        let at = |share: f64| {
            let last = times.len().saturating_sub(1);
            times.get((share * last as f64) as usize).copied()
        };
        let mut seen: Vec<u32> = tally.seen.iter().copied().filter(|n| *n > 0).collect();
        seen.sort_unstable();
        let most = seen.get(seen.len() * 98 / 100).copied().unwrap_or(1);
        // Where most light of the ring is, seen from the middle of the light: around the peak, and again
        // around what comes out, so that scattered light far from it doesn't count.
        let lit: Vec<[f64; 2]> = site
            .detector
            .sensors
            .iter()
            .zip(&tally.seen)
            .filter(|(_, count)| **count > 0)
            .map(|(sensor, count)| {
                let way = (DVec3::from(*sensor) - self.middle).normalize();
                let cos = way.dot(self.heading).clamp(-1.0, 1.0);
                [libm::acos(cos).to_degrees(), f64::from(*count)]
            })
            .collect();
        let mut angle = 40.0;
        for wide in [15.0, 10.0, 8.0, 8.0, 8.0, 8.0] {
            let near = |a: &&[f64; 2]| (a[0] - angle).abs() < wide;
            let [sum, all] = lit
                .iter()
                .filter(near)
                .fold([0.0, 1e-30], |[sum, all], [a, n]| [sum + a * n, all + n]);
            angle = sum / all;
        }
        Answer {
            times: [at(0.02).unwrap_or(0.0), at(0.9).unwrap_or(1.0)],
            most: most as f32,
            hit: seen.len(),
            angle,
            tally,
        }
    }
}

/// What is on the graphics card.
struct Stage {
    renderer: FlightRenderer,
    light: Light,
    pace: Pace,
    later: Later<u32>,
    discs: wgpu::Buffer,
    /// The same rolled out flat.
    unrolled: Option<wgpu::Buffer>,
}

impl Stage {
    fn new(
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        format: wgpu::TextureFormat,
        site: &Site,
    ) -> Result<Self> {
        Ok(Self {
            renderer: FlightRenderer::new(gpu, format),
            light: Light::new(gpu, Way::best(gpu), &site.detector.scenery, site.light)?,
            pace: Pace::new(gpu, 8.0, 1, 1 << 15, 1 << 17),
            later: Later::new(),
            discs: stored(gpu, encoder, &site.discs()),
            unrolled: None,
        })
    }
}

/// Events in a detector.
pub struct Events {
    place: Place,
    site: Option<Arc<Site>>,
    stage: Option<Stage>,
    event: Option<Event>,
    coming: Coming<Choices, Event>,
    answer: Option<Answer>,
    /// \[ns\] since the particle started.
    time: f64,
    /// Seconds since the last photon was gone.
    held: f64,
}

impl Events {
    pub fn new(place: Place) -> Self {
        Self {
            place,
            site: None,
            stage: None,
            event: None,
            coming: Coming::new(),
            answer: None,
            time: 0.0,
            held: 0.0,
        }
    }

    /// What can fly, and with which energies \[MeV\].
    fn range(&self) -> [f64; 2] {
        match self.place {
            Place::Ice => [1e5, 3e8],
            _ => [5.0, 2e4],
        }
    }
}

impl Show for Events {
    fn restart(&mut self) {
        self.event = None;
        self.answer = None;
        self.time = 0.0;
        self.held = 0.0;
    }

    fn step(&mut self, now: &mut Choices, dt: f64) {
        // Time begins when the graphics card has followed all photons.
        let (Some(event), Some(_)) = (&self.event, &self.answer) else {
            return;
        };
        self.time = (self.time + dt * now.speed).min(event.end);
        if self.time >= event.end {
            self.held += dt;
        }
        if self.held > HOLD && now.again {
            now.seed = now.seed.wrapping_add(1);
            self.restart();
        }
    }

    fn aim(&mut self, now: &mut Choices, [from, to]: [Hand; 2]) -> bool {
        let Some(site) = &self.site else {
            return false;
        };
        let along = if self.place == Place::FlatTank {
            let along = (to.at - from.at).as_dvec3();
            let inside = from.at.as_dvec3().length() < site.tank.radius - 0.5;
            if along.length() < 0.3 || !inside {
                return false;
            }
            now.start = from.at.as_dvec3().to_array();
            along
        } else {
            let Some(target) = site.target(to) else {
                return false;
            };
            DVec3::from(target) - DVec3::from(now.start)
        };
        let along = along.normalize_or_zero();
        now.along = along.to_array();
        along != DVec3::ZERO
    }

    fn paint(&self, now: &Choices, painter: &Painter, canvas: &Canvas, view: &View) {
        let Some(site) = &self.site else {
            return;
        };
        let grey = Color32::from_rgba_unmultiplied(190, 202, 222, 170);
        let clock = if self.answer.is_some() {
            format!("{:.0} ns", self.time)
        } else {
            "following photons".to_owned()
        };
        let start = site
            .to_picture()
            .transform_point3(Vec3::from(small(now.start)));
        if let Some(at) = view.on_canvas(canvas, start) {
            let text = format!("{} of {}\n{clock}", name(now.particle), energy(now.energy));
            painter.text(
                at + egui::Vec2::new(-10.0, 0.0),
                Align2::RIGHT_CENTER,
                text,
                FontId::proportional(11.0),
                grey,
            );
        }
        if now.unrolled {
            let (corner, size) = inset(canvas);
            painter.text(
                Pos2::new(corner[0], corner[1] + size + 2.0),
                Align2::LEFT_TOP,
                "The walls rolled out flat",
                FontId::proportional(10.0),
                grey,
            );
        }
    }

    fn controls(&mut self, now: &mut Choices, ui: &mut egui::Ui) {
        let before = *now;
        section_label(ui, "PARTICLE");
        ui.horizontal_wrapped(|ui| {
            for kind in [Kind::Muon, Kind::Electron, Kind::Photon] {
                if chip(ui, name(kind), now.particle == kind) {
                    now.particle = kind;
                }
            }
        });
        let [least, most] = self.range();
        exact_slider(ui, "Energy", &mut now.energy, least..=most, true, energy);
        if *now != before {
            self.restart();
        }
        section_label(ui, "VIEW");
        let (slow, fast) = if self.place == Place::Ice {
            (20.0, 4000.0)
        } else {
            (1.0, 100.0)
        };
        exact_slider(ui, "Time (ns/s)", &mut now.speed, slow..=fast, true, short);
        ui.horizontal_wrapped(|ui| {
            for (label, colours) in [
                ("Colours by Time", SensorColours::Time),
                ("By Photons Seen", SensorColours::Count),
            ] {
                if chip(ui, label, now.colours == colours) {
                    now.colours = colours;
                }
            }
        });
        if self.place == Place::Tank {
            checkbox(ui, &mut now.unrolled, "Walls Rolled Out");
        }
        checkbox(ui, &mut now.again, "Go On by Itself");
    }

    fn facts(&self, now: &Choices) -> Facts {
        let (Some(site), Some(event)) = (&self.site, &self.event) else {
            return vec![];
        };
        let water = &site.space.matters[0];
        let mut facts: Facts = vec![];
        if now.particle == Kind::Muon {
            let far = event.far;
            let far = if far < 100.0 {
                format!("{far:.2} m")
            } else {
                format!("{far:.0} m")
            };
            facts.push(("Its way", far));
            if self.place != Place::Ice {
                let far = range(water, Kind::Muon, now.energy);
                facts.push(("Range by formula", format!("{far:.2} m")));
            }
        }
        facts.push((
            "Photons made",
            many(event.photons as f64 / site.light.share),
        ));
        facts.push(("On average (Frank, Tamm)", many(event.mean)));
        let Some(answer) = &self.answer else {
            return facts;
        };
        let part = |fate: Fate| f64::from(answer.tally.fates[fate as usize]);
        let share = |fates: &[Fate]| {
            let sum: f64 = fates.iter().map(|fate| part(*fate)).sum();
            format!("{:.1}%", 100.0 * sum / (event.photons as f64).max(1.0))
        };
        if site.light.share < 1.0 {
            facts.push(("Followed", many(event.photons as f64)));
        }
        facts.push(("Seen", many(part(Fate::Seen))));
        facts.push((
            "By sensors",
            format!("{} of {}", answer.hit, site.detector.sensors.len()),
        ));
        if self.place != Place::Ice {
            facts.push(("Swallowed by water", share(&[Fate::Absorbed])));
            facts.push(("By walls and glass", share(&[Fate::Stopped, Fate::Missed])));
            facts.push(("Ring at", format!("{:.1}°", answer.angle)));
            // 400 nm is in the middle of what the sensors see.
            let beta = match now.particle {
                Kind::Photon => 1.0,
                kind => Motion::new(kind, now.energy).beta2.sqrt(),
            };
            if let Some(cos) = cherenkov_cosine(water, beta, 400.0) {
                let angle = libm::acos(cos).to_degrees();
                facts.push(("cos θ = 1/(nβ) at the start", format!("{angle:.1}°")));
            }
        } else {
            facts.push(("Swallowed by ice", share(&[Fate::Absorbed])));
            facts.push(("Left", share(&[Fate::Left])));
        }
        let lost = event.photons as f64
            - answer
                .tally
                .fates
                .iter()
                .map(|n| f64::from(*n))
                .sum::<f64>();
        facts.push(("Photons lost", many(lost)));
        let off = event.ledger.off().abs() / event.ledger.started.max(1e-300);
        facts.push(("Energy missing", format!("{off:.0e}")));
        facts
    }

    fn note(&self, now: &Choices) -> String {
        let drawn = match (&self.event, &self.site) {
            (Some(event), Some(site)) => {
                let all = event.photons as f64 / site.light.share;
                let drawn = f64::from(site.light.ways).min(event.photons as f64);
                format!(
                    "1 of {} photons is drawn",
                    many((all / drawn.max(1.0)).max(1.0))
                )
            }
            _ => "few photons are drawn".to_owned(),
        };
        let large = if self.place == Place::Ice {
            ", sensors far too large"
        } else {
            ""
        };
        format!(
            "Real: every track, photon, place and time. For the eye: {}, {drawn}{large}, colours of \
             sensors say {}.",
            slowed(now.speed),
            match now.colours {
                SensorColours::Time => "when light came",
                SensorColours::Count | SensorColours::Share => "how much they saw",
            }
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
            self.site = Some(Arc::new(Site::new(self.place)?));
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
            let (key, own) = (now.event(), site.clone());
            let work = move || Event::new(&own, &key);
            if let Some(event) = self.coming.take(key, patient, work)? {
                stage.light.start(gpu, encoder, &event.sources)?;
                stage.later = Later::new();
                stage.unrolled = (self.place == Place::Tank).then(|| {
                    let heading = libm::atan2(event.along.y, event.along.x);
                    stored(gpu, encoder, &site.unrolled_discs(heading))
                });
                self.event = Some(event);
                self.answer = None;
            }
        }
        let [all, done] = stage.light.progress();
        if self.event.is_none() {
            // Nothing to follow yet.
        } else if done < all && moving {
            if patient {
                while stage.light.encode(gpu, encoder, u32::MAX) > 0 {}
            } else {
                stage.pace.start(encoder);
                let count = stage.light.encode(gpu, encoder, stage.pace.size(0));
                stage.pace.stop(encoder, 0, count);
            }
        } else if let (Some(event), None, true) = (&self.event, &self.answer, moving) {
            let tallies = stage.light.tallies();
            let words = (tallies.size() / 4) as usize;
            if let Some(words) = stage.later.take(gpu, patient)? {
                self.answer = Some(event.answer(site, stage.light.tally(&words)));
            } else {
                stage.later.encode(gpu, encoder, tallies, 0, words);
            }
        }

        let (times, most) = match &self.answer {
            Some(answer) => (answer.times, answer.most),
            None => ([0.0, 1.0], 1.0),
        };
        let ready = self.answer.is_some();
        let time = if ready { self.time } else { -1.0 };
        let ice = self.place == Place::Ice;
        // As bright in a large picture as in a small one.
        let fine = canvas.height as f32 / 720.0;
        let style = FlightStyle {
            time: time as f32,
            tail: if ice { 60.0 } else { 2.2 },
            width: if ice { 1.5 } else { 1.15 } * fine.max(0.8),
            bright: match self.place {
                Place::Tank => 0.10,
                Place::FlatTank => 0.2,
                Place::Ice => 1.6,
            },
            colours: now.colours,
            times,
            most,
            halo: if ice { 0.12 } else { 0.10 },
            dark: match self.place {
                Place::Tank => 0.035,
                Place::FlatTank => 0.2,
                Place::Ice => 0.1,
            },
            grow: if ice { 4.0 } else { 0.0 },
        };
        let mut tracks = site.wires.clone();
        tracks.extend(self.event.iter().flat_map(|event| &event.tracks));
        let count = site.detector.sensors.len() as u32;
        let sensors = |discs| Sensors {
            discs,
            count,
            tallies: stage.light.tallies(),
            first: 8,
        };
        let mut parts = vec![Part {
            camera: &view.camera,
            place: site.to_picture(),
            corner: [0.0; 2],
            size: [1.0; 2],
            tracks: &tracks,
            ways: ready.then(|| Ways {
                buffer: stage.light.ways(),
                count: site.light.ways,
                corners: site.light.corners,
            }),
            sensors: Some(sensors(&stage.discs)),
            style,
        }];
        let flat = Camera::Flat {
            centre: Vec2::ZERO,
            height: 2.02 * (PI * site.tank.radius) as f32,
        };
        let lines = outlines(&site.tank);
        if let (Some(discs), true) = (&stage.unrolled, now.unrolled) {
            let (corner, size) = inset(canvas);
            let whole = [canvas.width as f32, canvas.height as f32];
            parts.push(Part {
                camera: &flat,
                place: Mat4::IDENTITY,
                corner: std::array::from_fn(|i| corner[i] / whole[i]),
                size: whole.map(|whole| size / whole),
                tracks: &lines,
                ways: None,
                sensors: Some(sensors(discs)),
                style: FlightStyle {
                    halo: 0.0,
                    dark: 0.05,
                    ..style
                },
            });
        }
        let picture = Picture {
            view: picture,
            width: canvas.width,
            height: canvas.height,
        };
        stage.renderer.encode(gpu, encoder, picture, 1.0, &parts);
        Ok(())
    }

    fn dump(&self, out: &mut String) {
        // Writing to a String cannot fail.
        let _ = writeln!(out, "time: {:.3} ns", self.time);
        if let Some(event) = &self.event {
            let _ = writeln!(out, "tracks: {}", event.tracks.len());
            let _ = writeln!(out, "photons: {}", event.photons);
        }
        if let Some(answer) = &self.answer {
            let _ = writeln!(out, "fates: {:?}", answer.tally.fates);
        }
    }
}

/// The upper left corner of the walls that are rolled out flat, and how large they are in pixels.
fn inset(canvas: &Canvas) -> ([f32; 2], f32) {
    ([14.0, 58.0], 0.40 * canvas.height as f32)
}
