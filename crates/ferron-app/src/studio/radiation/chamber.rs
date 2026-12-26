//! A bubble chamber: liquid hydrogen that boils where charged particles come through, in a magnetic
//! field that bends their ways.

use std::fmt::Write as _;

use anyhow::Result;
use egui::{Align2, Color32, FontId, Painter};
use ferron_core::glam::{DVec2, DVec3, Mat4, Vec3};
use ferron_radiation::{
    Body, Cuts, Dice, Flight, Kind, Ledger, Matter, Motion, Particle, Space, Step, Watcher, range,
};
use ferron_view::camera::{Camera, Picture};
use ferron_view::flights::{FlightRenderer, FlightStyle, Part, SensorColours, Track};

use super::{Choices, Facts, Show, colour, energy, many, name, slowed};
use crate::studio::simulation::{Canvas, Target};
use crate::studio::view::{Hand, View};
use crate::studio::widgets::{checkbox, chip, exact_slider, labeled_slider, section_label, short};

/// Half of its size \[m\].
const HALF: [f64; 2] = [1.0, 0.56];

/// Where the plate of lead is, and half of its size \[m\].
const PLATE: [f64; 2] = [-0.45, 0.0];
const PLATE_HALF: [f64; 2] = [0.004, 0.34];

/// Bubbles in a centimetre along something with the speed of light, and the most there can be.
/// Slower things leave more, as one over the square of their speed.
const BUBBLES: [f64; 2] = [9.0, 45.0];

/// Seconds that the last picture stays.
const HOLD: f64 = 4.0;

/// The way over which the bend at the start is measured \[m\].
const BEND: f64 = 0.25;

/// What a particle of the beam did.
#[derive(Debug, Clone, Copy, Default)]
struct Beam {
    /// \[m\]
    far: f64,
    /// Its direction at the start, and after [`BEND`], with the way until then.
    first: Option<DVec3>,
    bent: Option<(DVec3, f64)>,
    /// How far the field turns it until then \[rad\], by its momentum in each step.
    turn: f64,
    /// Energy it has at the end of its last step \[MeV\].
    left: f64,
    end: DVec3,
}

/// Collects bubbles.
struct Seen {
    /// \[T\]
    field: f64,
    dice: Dice,
    lines: Vec<Track>,
    beam: Vec<Beam>,
    /// For each track how much later it is than in the picture, and when it ended \[ns\].
    clocks: Vec<[f64; 2]>,
    /// How many tracks began in the beam.
    end: f64,
}

impl Watcher for Seen {
    fn step(&mut self, step: &Step) {
        let [track, parent] = [step.track, step.parent].map(|i| i as usize);
        if self.clocks.len() <= track {
            // A particle that has stopped may wait very long until it decays. Nobody wants to.
            let [offset, end] = if parent == track {
                [0.0, step.time[0]]
            } else {
                self.clocks[parent]
            };
            let wait = (step.time[0] - end).max(0.0);
            self.clocks.resize(track + 1, [offset + wait, step.time[0]]);
        }
        self.clocks[track][1] = step.time[1];
        let offset = self.clocks[track][0];
        let times = step.time.map(|t| t - offset);
        let [from, to] = [step.from, step.to].map(DVec3::from);
        let reach = (to - from).length();
        if reach == 0.0 {
            return;
        }
        self.end = self.end.max(times[1]);
        if parent == track {
            let own = &mut self.beam;
            if own.last().is_none_or(|_| step.time[0] == 0.0) {
                own.push(Beam::default());
            }
            if let Some(beam) = own.last_mut() {
                let along = (to - from) / reach;
                beam.first.get_or_insert(along);
                if beam.bent.is_none() {
                    let energy = 0.5 * (step.energy[0] + step.energy[1]);
                    let radius = radius(step.kind, energy, self.field);
                    if beam.far >= BEND {
                        beam.turn += 0.5 * reach / radius;
                        beam.bent = Some((along, beam.far + 0.5 * reach));
                    } else {
                        // The first direction is that of half a step.
                        let share = if beam.far == 0.0 { 0.5 } else { 1.0 };
                        beam.turn += share * reach / radius;
                    }
                }
                beam.far += reach;
                beam.left = step.energy[1];
                beam.end = to;
            }
        }
        let own = colour(step.kind);
        if step.kind == Kind::Photon {
            let faint = own.map(|v| v * 0.12);
            self.lines.push(line(from, to, times, 1.0, faint));
            return;
        }
        // Bubbles look white. A little of the colour of the particle says which one it is.
        let own = own.map(|v| 0.16 * v + 0.12);
        let beta2 = Motion::new(step.kind, 0.5 * (step.energy[0] + step.energy[1]))
            .beta2
            .max(1e-4);
        let mean = (BUBBLES[0] / beta2).min(BUBBLES[1]) * 100.0 * reach;
        for _ in 0..self.dice.count(mean) {
            let share = self.dice.roll();
            let aside = 1.5e-4 * DVec3::new(self.dice.normal(), self.dice.normal(), 0.0);
            let at = from.lerp(to, share) + aside;
            let time = times[0] + share * (times[1] - times[0]);
            let size = 0.8 + 0.5 * self.dice.roll();
            self.lines.push(line(at, at, [time; 2], size as f32, own));
        }
    }
}

/// Of the circle on which a field \[T\] sends a particle \[m\].
fn radius(kind: Kind, energy: f64, field: f64) -> f64 {
    let bends = ferron_radiation::LIGHT * field.abs();
    1e-3 * Motion::new(kind, energy).momentum / bends.max(1e-9)
}

fn line(from: DVec3, to: DVec3, times: [f64; 2], width: f32, colour: [f32; 3]) -> Track {
    Track {
        from: from.as_vec3().to_array(),
        width,
        to: to.as_vec3().to_array(),
        from_time: times[0] as f32,
        from_colour: colour,
        to_time: times[1] as f32,
        to_colour: colour,
        _pad: 0.0,
    }
}

/// Everything that a few particles did.
struct Shot {
    lines: Vec<Track>,
    beam: Vec<Beam>,
    ledger: Ledger,
    tracks: usize,
    /// \[ns\]
    end: f64,
}

fn space(now: &Choices) -> Result<Space> {
    let block = |matter, [x, y]: [f64; 2]| Body::block(matter, [x, y, 0.3]);
    let mut bodies = vec![block(0, HALF)];
    if now.plate {
        bodies.push(block(1, PLATE_HALF).at([PLATE[0], PLATE[1], 0.0]));
    }
    let matters = vec![Matter::liquid_hydrogen(), Matter::lead()];
    Ok(Space::new(matters, bodies)?
        .flat()
        .with_field([0.0, 0.0, now.field]))
}

impl Shot {
    fn new(now: &Choices) -> Result<Self> {
        let space = space(now)?;
        let mut dice = Dice::new(u64::from(now.seed), 1);
        let along = DVec3::from(now.along).normalize();
        let aside = DVec3::new(-along.y, along.x, 0.0);
        let particles: Vec<Particle> = (0..now.count)
            .map(|i| {
                // Next to each other, but not in line.
                let middle = 0.5 * f64::from(now.count - 1);
                let row = f64::from(i) - middle
                    + if now.count > 1 {
                        0.5 * dice.roll()
                    } else {
                        0.0
                    };
                Particle {
                    kind: now.particle,
                    at: (DVec3::from(now.start) + aside * row * 0.1).to_array(),
                    along: along.to_array(),
                    energy: now.energy,
                    time: 0.0,
                }
            })
            .filter(|p| p.at[0].abs() <= HALF[0] && p.at[1].abs() < HALF[1])
            .collect();
        let cuts = Cuts {
            charged: 0.05,
            hit: 0.15,
            photon: 0.02,
            light: 0.05,
            longest: 0.006,
            ..Cuts::default()
        };
        let mut seen = Seen {
            field: now.field,
            dice,
            lines: vec![],
            beam: vec![],
            clocks: vec![],
            end: 0.0,
        };
        let ledger = Flight::run(
            &space,
            cuts,
            &particles,
            [u64::from(now.seed), 0],
            &mut seen,
        )?;
        Ok(Self {
            lines: seen.lines,
            beam: seen.beam,
            tracks: seen.clocks.len(),
            end: seen.end,
            ledger,
        })
    }

    /// The mean way of those that stop in the hydrogen, and how many do.
    fn way(&self) -> (f64, usize) {
        let inside =
            |beam: &&Beam| beam.end.x.abs() < HALF[0] - 1e-6 && beam.end.y.abs() < HALF[1] - 1e-6;
        let stopped: Vec<f64> = self.beam.iter().filter(inside).map(|b| b.far).collect();
        (
            stopped.iter().sum::<f64>() / stopped.len().max(1) as f64,
            stopped.len(),
        )
    }

    /// The mean radius of the bend at the start \[m\], as it is in the picture and by the momentum.
    fn radius(&self) -> Option<[f64; 2]> {
        let [mut far, mut seen, mut expected] = [0.0; 3];
        for beam in &self.beam {
            if let (Some(from), Some((to, way))) = (beam.first, beam.bent) {
                far += way;
                seen += libm::atan2(from.cross(to).z, from.dot(to));
                expected += beam.turn;
            }
        }
        (expected > 0.01 * self.beam.len() as f64).then(|| [far / seen.abs(), far / expected])
    }
}

/// Shots into the chamber.
pub struct Chamber {
    shot: Option<Shot>,
    renderer: Option<FlightRenderer>,
    /// \[ns\] since the particles came in, without the time that they wait for a decay.
    time: f64,
    held: f64,
}

impl Chamber {
    pub fn new() -> Self {
        Self {
            shot: None,
            renderer: None,
            time: 0.0,
            held: 0.0,
        }
    }
}

impl Show for Chamber {
    fn restart(&mut self) {
        self.shot = None;
        self.time = 0.0;
        self.held = 0.0;
    }

    fn step(&mut self, now: &mut Choices, dt: f64) {
        let Some(shot) = &self.shot else {
            return;
        };
        self.time = (self.time + dt * now.speed).min(shot.end);
        if self.time >= shot.end {
            self.held += dt;
        }
        if self.held > HOLD && now.again {
            now.seed = now.seed.wrapping_add(1);
            self.restart();
        }
    }

    fn aim(&mut self, now: &mut Choices, [from, to]: [Hand; 2]) -> bool {
        let (from, to) = (from.at.as_dvec3(), to.at.as_dvec3());
        let along = (to - from).truncate();
        if along.length() < 0.01 || from.x.abs() > HALF[0] || from.y.abs() > HALF[1] {
            return false;
        }
        now.start = [from.x, from.y, 0.0];
        now.along = along.normalize().extend(0.0).to_array();
        now.count = 1;
        true
    }

    fn paint(&self, now: &Choices, painter: &Painter, canvas: &Canvas, view: &View) {
        let label = |at: DVec2, anchor, text: String| {
            if let Some(at) = view.on_canvas(canvas, at.as_vec2().extend(0.0)) {
                let grey = Color32::from_rgba_unmultiplied(190, 202, 222, 170);
                painter.text(at, anchor, text, FontId::proportional(11.0), grey);
            }
        };
        label(
            DVec2::new(-HALF[0], HALF[1] + 0.012),
            Align2::LEFT_BOTTOM,
            format!(
                "Liquid hydrogen, 2 m wide, {:.1} T towards you · {} of {} · {:.1} ns",
                now.field,
                name(now.particle),
                energy(now.energy),
                self.time
            ),
        );
        if now.plate {
            label(
                DVec2::new(PLATE[0], PLATE_HALF[1] + 0.012),
                Align2::CENTER_BOTTOM,
                "8 mm of lead".to_owned(),
            );
        }
        // A line of 10 cm.
        let ends = [0.0, 0.1].map(|x| {
            let at = Vec3::new((HALF[0] - 0.14 + x) as f32, (-HALF[1] + 0.03) as f32, 0.0);
            view.on_canvas(canvas, at)
        });
        if let [Some(a), Some(b)] = ends {
            let grey = Color32::from_rgba_unmultiplied(190, 202, 222, 150);
            painter.line_segment([a, b], egui::Stroke::new(1.0, grey));
            let middle = a + (b - a) / 2.0 - egui::Vec2::new(0.0, 2.0);
            let font = FontId::proportional(10.0);
            painter.text(middle, Align2::CENTER_BOTTOM, "10 cm", font, grey);
        }
    }

    fn controls(&mut self, now: &mut Choices, ui: &mut egui::Ui) {
        let before = *now;
        section_label(ui, "PARTICLES");
        ui.horizontal_wrapped(|ui| {
            for kind in [
                Kind::Pion,
                Kind::AntiPion,
                Kind::AntiMuon,
                Kind::Electron,
                Kind::Positron,
                Kind::Proton,
                Kind::Photon,
            ] {
                if chip(ui, name(kind), now.particle == kind) {
                    now.particle = kind;
                }
            }
        });
        exact_slider(ui, "Energy", &mut now.energy, 1.0..=3000.0, true, energy);
        labeled_slider(ui, "How Many", &mut now.count, 1..=10, false);
        labeled_slider(ui, "Field (T)", &mut now.field, -3.0..=3.0, false);
        checkbox(ui, &mut now.plate, "Plate of Lead");
        if *now != before {
            self.restart();
        }
        section_label(ui, "VIEW");
        exact_slider(ui, "Time (ns/s)", &mut now.speed, 0.1..=20.0, true, short);
        checkbox(ui, &mut now.again, "Go On by Itself");
    }

    fn facts(&self, now: &Choices) -> Facts {
        let Some(shot) = &self.shot else {
            return vec![];
        };
        let mut facts: Facts = vec![];
        if now.particle != Kind::Photon {
            if let Some([seen, expected]) = shot.radius() {
                facts.push(("Bends with a radius of", format!("{seen:.3} m")));
                facts.push(("r = p/(qB)", format!("{expected:.3} m")));
            }
            let (far, stopped) = shot.way();
            if stopped > 0 && !now.plate {
                facts.push(("Way until it stops", format!("{far:.3} m")));
                let far = range(&Matter::liquid_hydrogen(), now.particle, now.energy);
                facts.push(("Range by formula", format!("{far:.3} m")));
            }
        }
        facts.push(("Tracks", format!("{}", shot.tracks)));
        facts.push(("Bubbles", many(shot.lines.len() as f64)));
        let kept: f64 = shot.ledger.kept.iter().sum();
        facts.push(("Energy brought", energy(shot.ledger.started)));
        facts.push(("Stays here", energy(kept)));
        facts.push((
            "Taken away",
            energy(shot.ledger.escaped + shot.ledger.unseen),
        ));
        let off = shot.ledger.off().abs() / shot.ledger.started.max(1e-300);
        facts.push(("Energy missing", format!("{off:.0e}")));
        facts
    }

    fn note(&self, now: &Choices) -> String {
        format!(
            "Real: ways, losses, decays. For the eye: {}, waits before decays left out, size and \
             colours of bubbles, gammas (green) can't be seen.",
            slowed(now.speed)
        )
    }

    fn draw(
        &mut self,
        now: &Choices,
        target: Target<'_>,
        canvas: &Canvas,
        view: &View,
        _moving: bool,
    ) -> Result<()> {
        if self.shot.is_none() {
            self.shot = Some(Shot::new(now)?);
        }
        let Some(shot) = &self.shot else {
            return Ok(());
        };
        let Camera::Flat { height, .. } = view.camera else {
            return Ok(());
        };
        let pixels = canvas.height as f32 / height;
        // Half a millimetre, or as small as can be seen.
        let bubble = (5e-4 * pixels).max(1.0);
        let mut tracks = outlines(now, pixels);
        tracks.extend(shot.lines.iter().map(|line| Track {
            width: line.width * bubble,
            ..*line
        }));
        let part = Part {
            camera: &view.camera,
            place: Mat4::IDENTITY,
            corner: [0.0; 2],
            size: [1.0; 2],
            tracks: &tracks,
            ways: None,
            sensors: None,
            style: FlightStyle {
                time: self.time as f32,
                tail: 1.0,
                width: 1.0,
                bright: 1.0,
                colours: SensorColours::Time,
                times: [0.0, 1.0],
                most: 1.0,
                halo: 0.0,
                dark: 0.0,
                grow: 0.0,
            },
        };
        let renderer = self
            .renderer
            .get_or_insert_with(|| FlightRenderer::new(target.gpu, target.format));
        let picture = Picture {
            view: target.view,
            width: canvas.width,
            height: canvas.height,
        };
        renderer.encode(target.gpu, target.encoder, picture, 1.0, &[part]);
        Ok(())
    }

    fn dump(&self, out: &mut String) {
        // Writing to a String cannot fail.
        let _ = writeln!(out, "time: {:.3} ns", self.time);
        if let Some(shot) = &self.shot {
            let _ = writeln!(out, "bubbles: {}", shot.lines.len());
        }
    }
}

/// The border of the chamber, and the plate.
fn outlines(now: &Choices, pixels: f32) -> Vec<Track> {
    let [x, y] = HALF.map(|v| v as f32);
    let corners = [[-x, -y], [x, -y], [x, y], [-x, y]];
    let grey = [0.05, 0.065, 0.09];
    let mut lines: Vec<Track> = (0..4)
        .map(|i| {
            let [a, b] = [corners[i], corners[(i + 1) % 4]].map(|[x, y]| [x, y, 0.0]);
            Track::still(a, b, 1.0, grey)
        })
        .collect();
    if now.plate {
        let [x, y, wide, high] =
            [PLATE[0], PLATE[1], PLATE_HALF[0], PLATE_HALF[1]].map(|v| v as f32);
        let width = 2.0 * wide * pixels;
        // The line is half its width longer at each end.
        let high = high - wide;
        lines.push(Track::still(
            [x, y - high, 0.0],
            [x, y + high, 0.0],
            width,
            [0.10, 0.12, 0.16],
        ));
    }
    lines
}
