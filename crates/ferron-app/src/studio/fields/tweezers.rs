//! Light that holds things: tweezers made of a narrow beam.

use std::collections::VecDeque;

use anyhow::Result;
use ferron_core::D2;
use ferron_core::glam::{Vec2, Vec3};
use ferron_fields::known::FlatWaves;
use ferron_fields::{
    Beam, Cage, Envelope, Map, Matter, Maxwell, MaxwellSettings, MaxwellSource, Shape, Signal,
};
use ferron_gpu::GpuContext;
use ferron_view::fields::Scale;

use super::grid::{AIR, Field, GLASS, Grid, Plan, Reads, Seen, Start, Style};
use super::light::{room, style};
use super::{Choices, Fact, KNOWN, MEASURED, Mark, Plot, Stage, Tool};

/// The size of the picture in micrometres.
pub const DISH: [f32; 2] = [16.0, 9.0];

/// Light from an infrared laser, as long as it is in water. Everything here is measured against
/// water: light goes a micrometre in it in a unit of time.
const WATER: f32 = 1.33;
const WAVE: f32 = 1.064 / WATER;

/// The indices of glass, of polystyrene and of air in a bubble.
const BEADS: [f32; 3] = [1.45, 1.57, 1.0];

/// Where the beam starts, and how close to that and to the edges things may come.
const FLOOR: f32 = 0.7;
const NEAR: f32 = 1.6;

/// Where the beam and the bead are at first.
const HOLDS: Vec2 = Vec2::new(6.4, 5.4);
const BEGINS: Vec2 = Vec2::new(5.9, 6.0);

/// The force of light, in piconewtons for each micrometre of a rod, that a milliwatt for each
/// micrometre of it has if all of it is stopped: the index of water divided by the speed of light.
const PUSH: f64 = 1.33 * 1000.0 / 299.792;

/// Milliseconds for the bead in a unit of time of the light.
///
/// They have nothing to do with each other, as long as the light is done before the bead has moved. In
/// nature that is always so. Here the bead has to stay far slower than light: a bead or a beam that
/// moves changes the push by about its speed against light, times what all of the light could push.
/// At a hundredth that is half a piconewton.
const BEAD_CLOCK: f64 = 0.05;

/// How fast the beam moves at most, against light. If it was much faster, the light on its way would
/// be left behind, and the beam bent.
const BEAM_SPEED: f32 = 0.02;

/// How much water there is around the bead in the box on which its push is measured.
const AROUND: f32 = 0.45;

/// How fast a bead sinks through water that is pushed with a piconewton for each micrometre of its
/// width, in micrometres for each millisecond: as a ball does after Stokes.
const SINKS: f64 = 1.0 / (3.0 * std::f64::consts::PI * 1.0);

/// A rod in a beam that comes from below.
struct Tweezers {
    /// The dish without the bead.
    empty: Map<D2>,
    signal: Signal,
    radius: f32,
    index: f32,
    /// How wide the beam starts for each micrometre up to where it is narrowest.
    opens: f32,
    /// Milliwatts for each micrometre of the rod.
    power: f64,
    /// Where the beam is narrowest, and where the user wants that.
    held: Vec2,
    goal: Vec2,
    /// Where it was lately: times, and places from the left.
    before: VecDeque<(f64, f32)>,
    bead: Vec2,
    waves: FlatWaves,
    /// Whether the beam isn't yet where it should be.
    moved: bool,
    /// The middle of the box on which its push is measured, and since when it has been there.
    caged: Vec2,
    since: f64,
    /// The time of the light when the bead moved last.
    last: f64,
    /// Piconewtons for each micrometre, to the side and up, and what the waves of the beam say.
    push: [f64; 2],
    known: [f64; 2],
    /// How far off the middle the bead was, and how it was pushed to the side.
    track: VecDeque<[f32; 2]>,
    curve: Vec<[f32; 2]>,
}

pub fn tweezers(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let empty = room(DISH, now.cells);
    let index = BEADS[now.pick] / WATER;
    let mut settings =
        MaxwellSettings::new(vec![Matter::empty(), Matter::glass(index)], empty.spacing());
    // Whole turns of the light, for the mean of the force.
    let samples = (WAVE / settings.time_step).ceil() as u32;
    settings.time_step = WAVE / samples as f32;
    let [_, radius, opens, _] = now.knobs;
    let mut plan = Tweezers {
        empty: empty.clone(),
        signal: Signal {
            envelope: Envelope::Steady { rise: 4.0 * WAVE },
            ..Signal::tone(1.0 / WAVE)
        },
        radius,
        index,
        opens,
        power: f64::from(now.knobs[0]),
        held: HOLDS,
        goal: HOLDS,
        before: VecDeque::new(),
        bead: BEGINS,
        waves: FlatWaves::new(1.0, None),
        moved: true,
        caged: BEGINS,
        since: 14.0,
        last: 0.0,
        push: [0.0; 2],
        known: [0.0; 2],
        track: VecDeque::new(),
        curve: vec![],
    };
    plan.follow();
    let mut light = Maxwell::new(gpu, settings, plan.map())?;
    light.set_cages(gpu, &[plan.cage()], samples);
    light.set_average(gpu, Some(6.0 * WAVE));
    Ok(Grid::stage(
        gpu,
        Start {
            field: Field::Light(light),
            plan: Box::new(plan),
            style: Style {
                scale: Scale::Swing(1.6),
                strong: 1.5,
                looks: vec![AIR, GLASS],
                ..style()
            },
            reads: Reads {
                cages: [samples, 1],
                ..Reads::default()
            },
        },
    ))
}

impl Tweezers {
    fn map(&self) -> Map<D2> {
        let mut map = self.empty.clone();
        map.fill(
            1,
            &Shape::Ball {
                centre: self.bead,
                radius: self.radius,
            },
        );
        map
    }

    fn cage(&self) -> Cage<D2> {
        let half = Vec2::splat(self.radius + AROUND);
        Cage {
            lower: self.caged - half,
            upper: self.caged + half,
        }
    }

    fn focus(&self) -> f32 {
        self.held.y - FLOOR
    }

    /// Let the formula follow the beam.
    fn follow(&mut self) {
        let focus = f64::from(self.focus() / WAVE);
        self.waves = FlatWaves::new(f64::from(self.opens) * focus, Some(focus));
        self.draw();
    }

    /// What the waves of the beam say about the force on a bead at a place.
    fn known(&self, at: Vec2) -> [f64; 2] {
        // The beam goes up.
        let from = (at - Vec2::new(self.held.x, FLOOR)) / WAVE;
        let place = [f64::from(from.y), f64::from(-from.x)];
        let radius = f64::from(self.radius / WAVE);
        let [ahead, aside] = self.waves.push(place, radius, f64::from(self.index));
        let scale = self.power * PUSH / self.waves.power();
        [-aside * scale, ahead * scale]
    }

    /// Draw the curve of the force again.
    fn draw(&mut self) {
        self.curve = (-24..=24)
            .map(|i| {
                let off = i as f32 / 12.0;
                let at = Vec2::new(self.held.x + off, self.bead.y);
                [off, self.known(at)[0] as f32]
            })
            .collect();
    }

    /// The amplitude that the beam starts with for a power of 1.
    fn amplitude(&self) -> f32 {
        // The power for an amplitude of 1, in waves.
        1.0 / (self.waves.power() as f32 * WAVE).sqrt()
    }
}

impl Plan<D2> for Tweezers {
    fn tune(&mut self, _gpu: &GpuContext, _field: &mut Field<D2>, now: &Choices) -> Result<()> {
        self.power = f64::from(now.knobs[0]);
        self.draw();
        Ok(())
    }

    fn before(
        &mut self,
        gpu: &GpuContext,
        field: &mut Field<D2>,
        seen: &Seen,
        _now: &Choices,
    ) -> Result<bool> {
        let time = field.time();
        let Field::Light(light) = field else {
            return Ok(false);
        };
        let passed = time - std::mem::replace(&mut self.last, time);
        if self.held != self.goal && passed > 0.0 {
            let high = self.held.y;
            self.held = self
                .held
                .move_towards(self.goal, BEAM_SPEED * passed as f32);
            self.moved = true;
            if self.held.y != high {
                self.follow();
            }
        }
        if self.moved {
            self.moved = false;
            let beam = Beam {
                at: Vec2::new(self.held.x, FLOOR),
                towards: Vec2::Y,
                width: self.opens * self.focus(),
                focus: Some(self.focus()),
                amplitude: self.amplitude(),
                signal: self.signal,
            };
            light.set_sources(
                gpu,
                &[MaxwellSource::Beam {
                    beam,
                    electric: Vec3::Z,
                }],
            );
        }
        if passed <= 0.0 {
            return Ok(false);
        }
        self.before.push_back((time, self.held.x));
        // Whole turns of the light since the box is where it is, and since the light is there at all.
        let [aside, up] = [0, 1].map(|part| seen.forces.of(part));
        if aside.is_empty() || f64::from(aside[0][0]) < self.since {
            return Ok(false);
        }
        // The beam has a power of 1 in there.
        let scale = self.power * PUSH;
        self.push = [aside, up].map(|all| {
            let sum: f64 = all.iter().map(|[_, push]| f64::from(*push)).sum();
            sum / all.len() as f64 * scale
        });
        // The light at the bead left a while ago, and the beam has moved since.
        let left = time - f64::from(self.bead.y - FLOOR);
        while self.before.len() > 1 && self.before[1].0 <= left {
            self.before.pop_front();
        }
        let since = self.before.front().map_or(0.0, |(_, x)| self.held.x - x);
        let off = self.bead + since * Vec2::X;
        self.known = self.known(off);
        let long = passed * BEAD_CLOCK * SINKS;
        let way = Vec2::from_array(self.push.map(|push| (push * long) as f32));
        // It can't go further than light can follow.
        let way = way.clamp_length_max(4.0 * self.empty.spacing());
        let edge = Vec2::splat(NEAR);
        let bead = (self.bead + way).clamp(edge, Vec2::from_array(DISH) - edge);
        self.track
            .push_back([off.x - self.held.x, self.push[0] as f32]);
        if self.track.len() > 240 {
            self.track.pop_front();
        }
        let up = bead.y - self.bead.y;
        self.bead = bead;
        if up.abs() > 0.002 {
            self.draw();
        }
        light.set_map(self.map())?;
        if (self.bead - self.caged).abs().max_element() > 0.6 * AROUND {
            self.caged = self.bead;
            self.since = time;
            light.set_cages(gpu, &[self.cage()], seen.forces.kept());
        }
        Ok(true)
    }

    fn touch(&mut self, at: Vec2, tool: Tool) -> bool {
        if tool == Tool::Push {
            self.goal = at.clamp(Vec2::new(3.0, 3.4), Vec2::new(DISH[0] - 3.0, 7.2));
        }
        true
    }

    fn facts(&self, field: &Field<D2>, _seen: &Seen, _now: &Choices) -> Vec<Fact> {
        let there = self.last > self.since && self.push != [0.0; 2];
        let push = |push: f64| {
            if there {
                format!("{push:.2} pN")
            } else {
                "-".to_owned()
            }
        };
        let off = self.bead - self.held;
        vec![
            Fact::new(
                "Time for the bead",
                format!("{:.0} ms", field.time() * BEAD_CLOCK),
            ),
            Fact::known(
                "Pushed to the right",
                push(self.push[0]),
                push(self.known[0]),
            ),
            Fact::known("Pushed up", push(self.push[1]), push(self.known[1])),
            Fact::new("Off the middle", format!("{:.2}, {:.2} µm", off.x, off.y)),
        ]
    }

    fn marks(&self, _field: &Field<D2>, _seen: &Seen, _now: &Choices) -> Vec<Mark> {
        vec![
            Mark::Dot(self.held.extend(0.0)),
            Mark::Label(self.held.extend(0.0), "Beam".to_owned()),
        ]
    }

    fn plot(&self, _seen: &Seen, _now: &Choices) -> Option<Plot> {
        Some(Plot {
            title: "PUSH TO THE RIGHT, BY PLACE IN THE BEAM",
            curves: vec![
                (self.curve.clone(), KNOWN),
                (self.track.iter().copied().collect(), MEASURED),
            ],
            range: None,
        })
    }
}
