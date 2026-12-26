//! Light that is led along paths, in the plane.

use std::f64::consts::TAU;

use anyhow::Result;
use ferron_core::D2;
use ferron_core::glam::{Vec2, Vec3};
use ferron_fields::{
    Beam, Gate, Matter, Maxwell, MaxwellSettings, MaxwellSource, Shape, Signal, known,
};
use ferron_gpu::GpuContext;
use ferron_view::fields::{Look, Scale};

use super::grid::{AIR, Field, GLASS, Grid, Plan, Reads, Seen, Start, Style};
use super::light::{micrometres, percent, retune, room, style};
use super::measure::{drift, steady};
use super::{Choices, Fact, Mark, Stage};

/// Light that goes along x into something narrow.
fn feed(at: Vec2, width: f32, amplitude: f32, signal: Signal) -> MaxwellSource<D2> {
    MaxwellSource::Beam {
        beam: Beam {
            at,
            towards: Vec2::X,
            width,
            focus: None,
            amplitude,
            signal,
        },
        electric: Vec3::Z,
    }
}

/// What part of the energy that goes through one gate goes through another.
fn share(seen: &Seen, gate: usize, whole: usize) -> f32 {
    steady(&seen.flows.of(gate)) / steady(&seen.flows.of(whole)).max(f32::MIN_POSITIVE)
}

/// The size of the crystal's picture. The unit of length is the distance between two rods.
pub const CRYSTAL_ROOM: [f32; 2] = [32.0, 18.0];

/// Where light turns the corner, and where the crystal begins.
const CORNER: Vec2 = Vec2::new(17.5, 5.5);
const CRYSTAL_FROM: f32 = 4.0;

/// Light on its way around a corner, between rods that it can't pass.
struct Crystal {
    signal: Signal,
}

pub fn crystal(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let [frequency, radius, ..] = now.knobs;
    let mut map = room(CRYSTAL_ROOM, now.cells);
    let mut shapes = vec![];
    if now.pick == 0 {
        for x in 4..25 {
            for y in 0..16 {
                let centre = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                let empty = centre.y == CORNER.y && centre.x <= CORNER.x
                    || centre.x == CORNER.x && centre.y >= CORNER.y;
                if !empty {
                    shapes.push(Shape::Ball { centre, radius });
                }
            }
        }
    } else {
        // A strip so narrow that only one kind of wave fits in it, with the same corner.
        let half = 0.2;
        shapes.push(Shape::Block {
            lower: Vec2::new(CRYSTAL_FROM, CORNER.y - half),
            upper: CORNER + Vec2::splat(half),
        });
        shapes.push(Shape::Block {
            lower: CORNER - Vec2::splat(half),
            upper: Vec2::new(CORNER.x + half, 16.0),
        });
    }
    // One at a time, so that each only looks at the cells around it.
    for shape in &shapes {
        map.fill(1, shape);
    }
    let settings = MaxwellSettings::new(vec![Matter::empty(), Matter::glass(3.4)], map.spacing());
    let mut light = Maxwell::new(gpu, settings, map.clone())?;
    let gates = [
        Gate {
            at: Vec2::new(12.0, CORNER.y),
            axis: 0,
            width: 3.0,
        },
        Gate {
            at: Vec2::new(CORNER.x, 11.0),
            axis: 1,
            width: 3.0,
        },
    ];
    let samples = (16.0 / frequency / light.settings().time_step) as u32;
    light.set_meters(gpu, &gates, samples);
    light.set_average(gpu, Some(16.0 / frequency));
    Ok(Grid::stage(
        gpu,
        Start {
            field: Field::Light(light),
            plan: Box::new(Crystal {
                signal: Signal::tone(frequency),
            }),
            style: Style {
                looks: vec![
                    AIR,
                    Look {
                        cover: 0.55,
                        ..GLASS
                    },
                ],
                push: 2.0,
                brush: 0.3,
                ..style()
            },
            reads: Reads {
                gates: [samples, 2],
                ..Reads::default()
            },
        },
    ))
}

impl Plan<D2> for Crystal {
    fn tune(&mut self, gpu: &GpuContext, field: &mut Field<D2>, now: &Choices) -> Result<()> {
        let time = field.time();
        if let Field::Light(light) = field {
            retune(&mut self.signal, now.knobs[0], time);
            let at = Vec2::new(1.5, CORNER.y);
            light.set_sources(gpu, &[feed(at, 0.8, 1.5, self.signal)]);
        }
        Ok(())
    }

    fn facts(&self, _field: &Field<D2>, seen: &Seen, now: &Choices) -> Vec<Fact> {
        // Rods as far apart as this are what the crystal needs for light of 1.55 µm.
        let apart = 1.55 * now.knobs[0];
        // The gates see what goes on less what comes back, so in the end only what gets lost
        // between them makes a difference. Before that, they also see how the way fills up.
        let [first, last] = [0, 1].map(|gate| seen.flows.of(gate));
        let most = 0.03 * steady(&first);
        let settled = drift(&first).abs() < most && drift(&last).abs() < most;
        let leaks = if settled {
            percent(1.0 - share(seen, 1, 0))
        } else {
            "settling".to_owned()
        };
        vec![
            Fact::new("Leaks out at the corner", leaks),
            Fact::new("Rods apart, for 1.55 µm", micrometres(apart)),
        ]
    }

    fn marks(&self, _field: &Field<D2>, _seen: &Seen, _now: &Choices) -> Vec<Mark> {
        vec![]
    }
}

/// The size of the picture with the disc, in micrometres.
pub const DISC_ROOM: [f32; 2] = [14.0, 7.875];

/// How many waves go around the disc at 1.55 µm.
const AROUND: u32 = 18;
const DISC_INDEX: f32 = 3.0;

/// The radius for that.
fn disc_radius() -> f64 {
    known::gallery(f64::from(DISC_INDEX), AROUND) * 1.55 / TAU
}

/// Light that runs around in a disc if its wave fits.
struct Disc {
    signal: Signal,
}

pub fn disc(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    const STRIP: f32 = 0.22;
    let [wave, gap, ..] = now.knobs;
    let [wide, high] = DISC_ROOM;
    let centre = Vec2::new(5.9, 0.5 * high);
    let radius = disc_radius() as f32;
    let mut map = room(DISC_ROOM, now.cells);
    map.fill(1, &Shape::Ball { centre, radius });
    let aside = radius + gap + 0.5 * STRIP;
    for side in [-aside, aside] {
        let y = centre.y + side;
        map.fill(
            1,
            &Shape::Block {
                lower: Vec2::new(0.0, y - 0.5 * STRIP),
                upper: Vec2::new(wide, y + 0.5 * STRIP),
            },
        );
    }
    let matter = vec![Matter::empty(), Matter::glass(DISC_INDEX)];
    let settings = MaxwellSettings::new(matter, map.spacing());
    let mut light = Maxwell::new(gpu, settings, map.clone())?;
    let gate = |x: f32, side: f32| Gate {
        at: Vec2::new(x, centre.y + side),
        axis: 0,
        width: 1.4,
    };
    let gates = [gate(2.0, -aside), gate(10.5, -aside), gate(2.0, aside)];
    let samples = (16.0 * wave / light.settings().time_step) as u32;
    light.set_meters(gpu, &gates, samples);
    light.set_average(gpu, Some(16.0 * wave));
    Ok(Grid::stage(
        gpu,
        Start {
            field: Field::Light(light),
            plan: Box::new(Disc {
                signal: Signal::tone(1.0 / wave),
            }),
            style: Style {
                scale: Scale::Swing(1.2),
                strong: 2.0,
                looks: vec![AIR, GLASS],
                push: 2.0,
                brush: 0.12,
                ..style()
            },
            reads: Reads {
                gates: [samples, 3],
                ..Reads::default()
            },
        },
    ))
}

impl Plan<D2> for Disc {
    fn tune(&mut self, gpu: &GpuContext, field: &mut Field<D2>, now: &Choices) -> Result<()> {
        let time = field.time();
        if let Field::Light(light) = field {
            let [wave, gap, ..] = now.knobs;
            retune(&mut self.signal, 1.0 / wave, time);
            let [_, high] = DISC_ROOM;
            let y = 0.5 * high - (disc_radius() as f32 + gap + 0.11);
            light.set_sources(gpu, &[feed(Vec2::new(0.6, y), 0.2, 1.5, self.signal)]);
        }
        Ok(())
    }

    fn facts(&self, _field: &Field<D2>, seen: &Seen, now: &Choices) -> Vec<Fact> {
        let wave = f64::from(now.knobs[0]);
        let around = TAU * disc_radius();
        let fits = (AROUND - 4..AROUND + 5)
            .map(|count| around / known::gallery(f64::from(DISC_INDEX), count))
            .min_by(|a, b| (a - wave).abs().total_cmp(&(b - wave).abs()))
            .unwrap_or(wave);
        vec![
            Fact::new("Stays on its line", percent(share(seen, 1, 0))),
            Fact::new("Changes to the other", percent(-share(seen, 2, 0))),
            Fact::new("Nearest wave that fits", format!("{fits:.3} µm")),
        ]
    }
}
