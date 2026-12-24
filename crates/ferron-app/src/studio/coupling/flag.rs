//! A flag in the wind, in 2D and in 3D.
//!
//! Lengths are those of the flag, and in a second the usual wind blows past it once. The numbers
//! are those of Huang, Shin and Sung (2007) and Huang and Sung (2010), whose results
//! `docs/benchmarks.md` compares with ours.

use std::collections::VecDeque;
use std::f32::consts::PI;

use anyhow::{Context, Result};
use ferron_core::glam::Vec3;
use ferron_core::{D2, D3, Dim};
use ferron_coupling::Sails;
use ferron_fluids::air::{Air, AirSettings, Side};
use ferron_gpu::{GpuContext, read_buffer};
use ferron_grid::GridSettings;
use ferron_particles::{Bond, Particles, Pull, Springs, Start};
use ferron_view::camera::{Camera, Picture};
use ferron_view::flow::FlowLook;
use ferron_view::solids::{Batch, Mesh, Shape, Solid, SolidRenderer, SolidStyle};

use super::{BACKGROUND, Brushes, Choices, Facts, Stage, dim2};
use crate::studio::simulation::Target;
use crate::studio::view::Hand;

/// Cells that the usual wind goes in a step.
const SPEED: f32 = 0.04;

/// Viscosity, so that the Reynolds number is 200 in the usual wind.
const VISCOSITY: f32 = 1.0 / 200.0;

/// Steps of the air in one of the scene.
const PARTS: u32 = 4;

/// Particles of the flag for each cell of the air along it.
const FINE: u32 = 2;

/// From the wind's side of the box to the pole.
const POLE: f32 = 1.1;

/// How long the swings are watched.
const WATCHED: f32 = 8.0;

/// The stripes of the flag in 3D.
const STRIPES: [[f32; 3]; 3] = [[0.85, 0.52, 0.06], [0.75, 0.20, 0.03], [0.24, 0.03, 0.05]];

/// How large the box is.
pub fn size<D: Dim>() -> Vec3 {
    if D::AXES == 2 {
        Vec3::new(6.0, 3.5, 0.0)
    } else {
        Vec3::new(4.5, 2.0, 2.4)
    }
}

/// The middle of the flag.
pub fn middle<D: Dim>() -> Vec3 {
    let size = size::<D>();
    Vec3::new(POLE + 0.5, 0.5 * size.y, 0.5 * size.z)
}

/// The axis along which the flag swings.
fn sideways<D: Dim>() -> usize {
    D::AXES - 1
}

pub struct Flag<D: Dim> {
    air: Air<D>,
    cloth: Particles<Springs<D>>,
    sails: Sails<D>,
    wind: f32,
    /// Particles along the flag, and rows of them.
    count: [u32; 2],
    /// Where its particles are, by their numbers.
    places: Vec<Vec3>,
    /// When and how far to the side its end was.
    swings: VecDeque<[f32; 2]>,
    steps: u64,
    /// Where a hand pulls it to.
    held: Option<Vec3>,
}

/// Air with this much wind, for a flag with `cells` cells along it.
fn air<D: Dim>(cells: u32, wind: f32) -> AirSettings<D> {
    let size = size::<D>();
    let cell = 1.0 / cells as f32;
    let count = D::per_axis(|axis| libm::roundf(size[axis] / cell) as u32);
    let mut settings = AirSettings::<D>::new(count, cell, SPEED * cell, VISCOSITY);
    settings.sides = D::per_axis(|axis| match axis {
        0 => [
            Side::Wind {
                velocity: blowing::<D>(wind),
                duct: false,
            },
            Side::Open,
        ],
        _ => [Side::Slip; 2],
    });
    settings.outside_push = true;
    settings
}

fn blowing<D: Dim>(wind: f32) -> D::Vec {
    D::vec(|axis| if axis == 0 { wind } else { 0.0 })
}

/// The flag at rest, a bit to the side, and what it is made of.
fn cloth<D: Dim>(cells: u32) -> (Start<D>, [u32; 2]) {
    let flat = D::AXES == 2;
    // Mass, bending and stretching, by the density and speed of the air.
    let [mass, bending, stretching] = if flat {
        [1.5, 0.0015, 500.0]
    } else {
        [1.0, 0.0001, 100.0]
    };
    let parts = FINE * cells;
    let spacing = 1.0 / parts as f32;
    let rows = if flat { 0 } else { parts };
    let count = [parts + 1, rows + 1];
    let number = |along: u32, row: u32| row * count[0] + along;
    let (aside, ahead) = libm::sincosf(0.1 * PI);
    let middle = middle::<D>();
    let mut start = Start::<D>::default();
    // An edge has half of what is around it.
    let part = mass * if flat { spacing } else { spacing * spacing };
    for row in 0..=rows {
        for along in 0..=parts {
            let way = along as f32 * spacing;
            let mut place = middle.with_x(POLE + way * ahead);
            if !flat {
                place.y += row as f32 * spacing - 0.5;
            }
            // Not quite in the middle, where it could stay.
            place[sideways::<D>()] += 0.005 + way * aside;
            start.positions.push(D::vec(|axis| place[axis]));
            start.velocities.push(D::vec(|_| 0.0));
            start.species.push(0);
            let end = if along == parts { 0.5 } else { 1.0 };
            let side = if rows > 0 && (row == 0 || row == rows) {
                0.5
            } else {
                1.0
            };
            start.masses.push(match along {
                0 => f32::INFINITY,
                _ => part * end * side,
            });
        }
    }
    let stiffness = stretching * if flat { 1.0 / spacing } else { 1.0 };
    let mut tie = |a: (u32, u32), b: (u32, u32), part: f32, long: f32| {
        if a.0.max(b.0) <= parts && a.1.max(b.1) <= rows {
            start.bonds.push(Bond {
                ends: [number(a.0, a.1), number(b.0, b.1)],
                length: long * spacing,
                stiffness: part * stiffness,
            });
        }
    };
    let slant = std::f32::consts::SQRT_2;
    for row in 0..=rows {
        for along in 0..=parts {
            tie((along, row), (along + 1, row), 1.0, 1.0);
            tie((along, row), (along, row + 1), 1.0, 1.0);
            tie((along, row), (along + 1, row + 1), 0.3, slant);
            tie((along + 1, row), (along, row + 1), 0.3, slant);
        }
    }
    let bending = bending * if flat { 1.0 } else { spacing };
    let mut lines: Vec<Vec<u32>> = (0..=rows)
        .map(|row| (0..=parts).map(|along| number(along, row)).collect())
        .collect();
    if !flat {
        lines.extend((0..=parts).map(|along| (0..=rows).map(|row| number(along, row)).collect()));
    }
    for line in lines {
        start = start.stiffened(&line, spacing, bending);
    }
    (start, count)
}

pub fn stage<D: Drawn>(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let settings = air::<D>(now.detail, now.strength);
    let wind = blowing::<D>(now.strength);
    let (start, count) = cloth::<D>(now.detail);
    let size = size::<D>();
    let mut rules = Springs::<D> {
        grid: GridSettings {
            lower: D::vec(|_| 0.0),
            size: D::vec(|axis| size[axis]),
            wrap: D::per_axis(|_| false),
            radius: 0.25,
        },
        stiffness: 1.0,
        contact: 0.0,
        damping: 0.0,
        stretch: f32::INFINITY,
        // In 2D the flag hangs down, along the wind.
        gravity: D::vec(|axis| if D::AXES == 2 && axis == 0 { 0.5 } else { 0.0 }),
        half_life: f32::INFINITY,
        pull: None,
        time_step: 1.0,
    };
    let small = settings.time_step / rules.longest_time_step(&start);
    rules.time_step = settings.time_step / libm::ceilf(1.5 * small);
    let air = Air::new(gpu, settings, 0, |_| (wind, 0.0)).context("make the wind")?;
    let cloth = Particles::new(gpu, rules, &start).context("make the flag")?;
    let sails = Sails::new(gpu, &cloth, &start.masses, &air).context("put it in the wind")?;
    Ok(Box::new(Flag {
        air,
        cloth,
        sails,
        wind: now.strength,
        count,
        places: start.positions.iter().map(|at| wide::<D>(*at)).collect(),
        swings: VecDeque::new(),
        steps: 0,
        held: None,
    }))
}

fn wide<D: Dim>(v: D::Vec) -> Vec3 {
    Vec3::from_array(std::array::from_fn(|axis| {
        if axis < D::AXES { v[axis] } else { 0.0 }
    }))
}

/// The highest, the lowest and the time between two swings, once there are some.
fn swing(swings: &VecDeque<[f32; 2]>) -> Option<[f32; 3]> {
    let ups: Vec<f32> = swings
        .iter()
        .zip(swings.iter().skip(1))
        .filter(|([_, before], [_, after])| *before < 0.0 && *after >= 0.0)
        .map(|([from, before], [to, after])| from - before * (to - from) / (after - before))
        .collect();
    let (first, last) = (ups.first()?, ups.last()?);
    if ups.len() < 2 {
        return None;
    }
    let places = swings.iter().map(|[_, place]| *place);
    let high = places.clone().fold(f32::MIN, f32::max);
    let low = places.fold(f32::MAX, f32::min);
    Some([high, low, (last - first) / (ups.len() - 1) as f32])
}

impl<D: Drawn> Flag<D> {
    fn go_on(&mut self, gpu: &GpuContext, steps: u32, now: &Choices) -> Result<()> {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        if self.wind != now.strength {
            self.wind = now.strength;
            let settings = air::<D>(now.detail, now.strength);
            self.air.change(gpu, &mut encoder, settings)?;
        }
        let parts = steps * PARTS;
        self.sails
            .encode(gpu, &mut encoder, &mut self.cloth, &mut self.air, parts)?;
        self.air.encode_flow(&mut encoder);
        gpu.queue.submit(Some(encoder.finish()));
        self.steps += u64::from(steps);

        let count = self.places.len();
        let places: Vec<D::Vec> = read_buffer(gpu, self.cloth.positions(), count)?;
        let labels: Vec<u32> = read_buffer(gpu, self.cloth.labels(), count)?;
        for (label, place) in labels.iter().zip(&places) {
            self.places[(label >> 8) as usize] = wide::<D>(*place);
        }
        let [along, rows] = self.count;
        let end = self.places[(rows / 2 * along + along - 1) as usize];
        let aside = end[sideways::<D>()] - middle::<D>()[sideways::<D>()];
        let time = self.steps as f32 * self.step_time();
        self.swings.push_back([time, aside]);
        while self
            .swings
            .front()
            .is_some_and(|[t, _]| *t < time - WATCHED)
        {
            self.swings.pop_front();
        }
        Ok(())
    }

    /// The particle that is closest to a hand.
    fn touched(&self, hand: Hand) -> Option<Vec3> {
        let away = |at: &Vec3| {
            let way = *at - hand.at;
            (way - hand.along * way.dot(hand.along)).length()
        };
        let closest = self
            .places
            .iter()
            .min_by(|a, b| away(a).total_cmp(&away(b)))?;
        (away(closest) < 0.15).then_some(*closest)
    }
}

impl<D: Drawn> Stage for Flag<D> {
    fn step_time(&self) -> f32 {
        self.air.settings().time_step * PARTS as f32
    }

    fn step(&mut self, gpu: &GpuContext, steps: u32, now: &Choices) -> Result<()> {
        let mut rules = self.cloth.rules().clone();
        rules.pull = self.held.map(|to| Pull {
            at: D::vec(|axis| to[axis]),
            along: D::vec(|_| 0.0),
            velocity: D::vec(|_| 0.0),
            reach: 0.3,
            strength: 400.0,
            drag: 20.0,
        });
        self.cloth.set_rules(gpu, rules)?;
        self.go_on(gpu, steps, now)
    }

    fn grab(&mut self, hand: Hand) -> Option<Vec3> {
        self.held = self.touched(hand);
        self.held
    }

    fn pull(&mut self, to: Vec3) {
        self.held = Some(to);
    }

    fn release(&mut self) {
        self.held = None;
    }

    fn draw(
        &mut self,
        brushes: &mut Brushes,
        target: &mut Target<'_>,
        picture: Picture<'_>,
        camera: &Camera,
    ) -> Result<()> {
        D::draw(self, brushes, target, picture, camera);
        Ok(())
    }

    fn facts(&self) -> Facts {
        let [along, rows] = self.count;
        let mut facts = vec![
            ("Cloth", format!("{along} × {rows}")),
            ("Reynolds number", format!("{:.0}", self.wind / VISCOSITY)),
        ];
        // Always there, so that nothing in the panel moves when they are known.
        let found = swing(&self.swings);
        let show = |value: Option<f32>| value.map_or("-".to_string(), |v| format!("{v:.2}"));
        facts.push((
            "Its end swings by",
            show(found.map(|[high, low, _]| high - low)),
        ));
        facts.push((
            "Seconds for a swing",
            show(found.map(|[.., period]| period)),
        ));
        facts
    }
}

/// How a flag looks in 2D and in 3D.
pub trait Drawn: Dim {
    fn draw(
        flag: &Flag<Self>,
        brushes: &mut Brushes,
        target: &mut Target<'_>,
        picture: Picture<'_>,
        camera: &Camera,
    );
}

impl Drawn for D2 {
    fn draw(
        flag: &Flag<Self>,
        brushes: &mut Brushes,
        target: &mut Target<'_>,
        picture: Picture<'_>,
        camera: &Camera,
    ) {
        let settings = flag.air.settings();
        let (cells, cell) = (settings.cells, settings.cell_size);
        let piece = |ends: &[Vec3], radius: f32| {
            let way = ends[ends.len() - 1] - ends[0];
            let (sin, cos) = libm::sincosf(libm::atan2f(way.y, way.x) / 2.0);
            Solid {
                position: ((ends[0] + ends[ends.len() - 1]) / 2.0).to_array(),
                radius,
                rotation: [0.0, 0.0, sin, cos],
                half: [way.length() / 2.0, 0.0, 0.0],
                border: 0.0,
                colour: [1.0; 3],
                _pad: 0.0,
            }
        };
        // The picture only knows how far away each cell is, so a thinner line would have gaps.
        let thick = 0.012_f32.max(0.6 * cell);
        let mut solids: Vec<Solid> = flag
            .places
            .windows(2)
            .map(|ends| piece(ends, thick))
            .collect();
        solids.push(piece(&flag.places[..1], 0.03));
        let around = dim2::distances(cells, cell, &solids);
        dim2::draw_flow(
            brushes,
            target,
            picture,
            camera,
            (cells, cell, flag.air.flow()),
            &around,
            FlowLook::Swirl { most: 9.0 },
            (flag.steps as f32 * flag.step_time() * 1.5) % 1.0,
        );
    }
}

impl Drawn for D3 {
    fn draw(
        flag: &Flag<Self>,
        brushes: &mut Brushes,
        target: &mut Target<'_>,
        picture: Picture<'_>,
        camera: &Camera,
    ) {
        let (gpu, format) = (target.gpu, target.format);
        let [along, rows] = flag.count;
        let corners: Vec<[f32; 3]> = flag.places.iter().map(|at| at.to_array()).collect();
        let bands = STRIPES.len() as u32;
        let shapes: Vec<(Shape, Solid)> = (0..bands)
            .map(|band| {
                // The rows of a stripe, from the lowest up.
                let [low, high] = [band, band + 1].map(|i| i * (rows - 1) / bands);
                let own = &corners[(low * along) as usize..((high + 1) * along) as usize];
                let triangles: Vec<[u32; 3]> = (0..high - low)
                    .flat_map(|row| (0..along - 1).map(move |i| row * along + i))
                    .flat_map(|i| [[i, i + 1, i + along + 1], [i, i + along + 1, i + along]])
                    .collect();
                let mesh = Mesh::smooth(own, &triangles);
                let colour = STRIPES[(bands - 1 - band) as usize];
                (
                    Shape::new(gpu, &mesh),
                    upright(Vec3::ZERO, Vec3::ONE, 0.0, colour),
                )
            })
            .chain([{
                // The pole stands on the floor.
                let top = middle::<D3>().y + 0.58;
                let middle = middle::<D3>().with_x(POLE).with_y(0.5 * top);
                let half = Vec3::Y * 0.5 * top;
                let pole = upright(middle, half, 0.02, [0.35, 0.36, 0.38]);
                (Shape::new(gpu, &Mesh::capsule()), pole)
            }])
            .collect();
        let batches: Vec<Batch<'_>> = shapes
            .iter()
            .map(|(shape, solid)| Batch {
                shape,
                solids: std::slice::from_ref(solid),
            })
            .collect();
        brushes
            .solids
            .get_or_insert_with(|| SolidRenderer::new(gpu, format))
            .encode(
                gpu,
                target.encoder,
                picture,
                camera,
                &SolidStyle {
                    background: BACKGROUND,
                    floor: Some(0.0),
                    stage: (middle::<D3>(), 1.6),
                },
                &batches,
            );
    }
}

/// Something that isn't turned.
fn upright(middle: Vec3, half: Vec3, radius: f32, colour: [f32; 3]) -> Solid {
    Solid {
        position: middle.to_array(),
        radius,
        rotation: [0.0, 0.0, 0.0, 1.0],
        half: half.to_array(),
        border: 0.0,
        colour,
        _pad: 0.0,
    }
}
