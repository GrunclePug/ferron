//! Scenes with heat, in SI units and degrees Celsius.

use anyhow::Result;
use ferron_core::glam::{Vec2, Vec3};
use ferron_core::{D3, Dim};
use ferron_fields::{Heat, HeatSettings, HeatTotals, Map, Shape, Substance};
use ferron_gpu::GpuContext;
use ferron_view::fields::{Look, Scale};

use super::grid::{AIR, Field, Grid, Plan, Reads, Seen, Start, Style};
use super::light::room;
use super::{Choices, Fact, KNOWN, MEASURED, Plot, Stage};

/// The room around everything.
const ROOM: f32 = 20.0;

/// The materials, by their numbers in the map. The air is 0.
const ALUMINIUM: u8 = 1;
const COPPER: u8 = 2;
const CHIP: u8 = 3;
const BOARD: u8 = 4;

fn materials(power: f32, transfer: f32) -> Vec<Substance> {
    let all = [
        Substance::Coolant {
            temperature: ROOM,
            transfer,
        },
        Substance::ALUMINIUM,
        Substance::COPPER,
        Substance::SILICON.with_power(power),
        // Glass fibre and resin.
        Substance::conductor(0.3, 2.0e6),
    ];
    [all, all].concat()
}

/// How many materials there are. In space, those from this number on are the same again, but don't
/// show.
const HIDDEN: u8 = 5;

/// Things have the colour of their temperature. In the plane a bit of their own shows too.
fn looks(cover: f32) -> Vec<Look> {
    let tint = |colour| Look { colour, cover };
    vec![
        AIR,
        tint([0.7, 0.75, 0.85]),
        tint([0.9, 0.45, 0.2]),
        tint([0.3, 0.3, 0.4]),
        tint([0.05, 0.3, 0.12]),
    ]
}

/// What comes in and goes out, how warm the chip gets, and how warm it should.
struct Sink {
    /// By how much the hottest place gets warmer than the air for each unit of power.
    resistance: f64,
    /// The unit of power: in the plane it is for each metre of depth.
    unit: &'static str,
    /// The volume of the chip on the grid.
    chip: f32,
}

/// Straight fins on a plate, for each unit of depth.
struct Fins {
    count: f64,
    thick: f64,
    long: f64,
    /// How much of the plate the air gets to.
    bare: f64,
    conductivity: f64,
    /// To the air, for each area and degree.
    transfer: f64,
}

impl Fins {
    /// The degrees between the plate and the air for each unit of power (Harper and Brown 1922).
    fn resistance(&self) -> f64 {
        // How far heat gets into a fin before the air has taken most of it, and as if the end of
        // a fin were insulated, and the fin longer by half its thickness.
        let fade = libm::sqrt(2.0 * self.transfer / (self.conductivity * self.thick));
        let long = self.long + 0.5 * self.thick;
        let useful = libm::tanh(fade * long) / (fade * long);
        let area = self.count * 2.0 * long * useful + self.bare;
        1.0 / (self.transfer * area)
    }
}

/// The size of the picture of a slice through a cooler, in metres.
pub const SLICE: [f32; 2] = [0.16, 0.09];

pub fn slice(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let [_, _, count, _] = now.knobs;
    let mut map = room(SLICE, now.cells);
    let block = |x: f32, y: f32, x2: f32, y2: f32| Shape::Block {
        lower: Vec2::new(x, y),
        upper: Vec2::new(x2, y2),
    };
    // From below: a board, a chip, a copper plate, and fins.
    let middle = 0.065;
    let [wide, thick, long] = [0.09, 0.0015, 0.04];
    let left = middle - 0.5 * wide;
    map.fill(BOARD, &block(0.0, 0.008, SLICE[0], 0.012));
    map.fill(CHIP, &block(middle - 0.012, 0.012, middle + 0.012, 0.015));
    map.fill(COPPER, &block(left, 0.015, left + wide, 0.022));
    for i in 0..count as u32 {
        let x = left + (wide - thick) * i as f32 / (count - 1.0);
        map.fill(ALUMINIUM, &block(x, 0.022, x + thick, 0.022 + long));
    }
    let transfer = now.knobs[1];
    let fins = Fins {
        count: count.into(),
        thick: thick.into(),
        long: long.into(),
        // From above between the fins, from the sides, and from below around the chip.
        bare: f64::from(wide - count * thick) + 2.0 * 0.007 + f64::from(wide) - 0.024,
        conductivity: 237.0,
        transfer: transfer.into(),
    };
    // The plate is like a fin itself, which is warmed in the middle and cooled everywhere.
    let (half, chip) = (0.5 * f64::from(wide), 0.012);
    let [plate_thick, copper, silicon] = [0.007, 401.0, 148.0];
    let taken = 1.0 / (fins.resistance() * 2.0 * half);
    let fade = libm::sqrt(taken / (copper * plate_thick));
    let part = 1.0 - libm::sinh(fade * (half - chip)) / libm::sinh(fade * half);
    let spread = part / (taken * 2.0 * chip);
    // On top of that is what it takes to get through the chip and into the plate.
    let through = (0.5 * 0.003 / silicon + plate_thick / 3.0 / copper) / (2.0 * chip);
    sink(gpu, map, now, spread + through, "W/m")
}

/// The size of the box around a cooler, in metres.
pub const COOLER: [f32; 3] = [0.09, 0.056, 0.078];

pub fn cooler(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let [wide, high, deep] = COOLER;
    let spacing = wide / now.cells as f32;
    let along = |length: f32| (length / spacing).round() as u32;
    let mut map = Map::<D3>::new([now.cells, along(high), along(deep)], spacing);
    let middle = Vec3::new(0.5 * wide, 0.0, 0.5 * deep);
    // Something on the board that is so high, wide and deep, and begins at `y`.
    let block = |y: f32, size: [f32; 3]| {
        let [x2, y2, z2] = size;
        Shape::Block {
            lower: middle + Vec3::new(-0.5 * x2, y, -0.5 * z2),
            upper: middle + Vec3::new(0.5 * x2, y + y2, 0.5 * z2),
        }
    };
    // With 15 fins, everything begins and ends at an even number of millimetres.
    let [side, thick, long] = [0.058, 0.002, 0.03];
    let [chip, plate] = [0.018, 0.006];
    map.fill(BOARD, &block(0.002, [0.082, 0.002, 0.07]));
    map.fill(CHIP, &block(0.004, [chip, 0.002, chip]));
    map.fill(COPPER, &block(0.006, [side, plate, side]));
    let count = now.knobs[2] as u32;
    for i in 0..count {
        let x = middle.x + (side - thick) * (i as f32 / (count - 1) as f32 - 0.5);
        let half = 0.5 * Vec3::new(thick, 0.0, side);
        let at = Vec3::new(x, 0.006 + plate, middle.z);
        map.fill(
            ALUMINIUM,
            &Shape::Block {
                lower: at - half,
                upper: at + half + Vec3::Y * long,
            },
        );
    }
    let fins = Fins {
        count: count.into(),
        thick: thick.into(),
        long: long.into(),
        // The same as in the plane, but with four sides.
        bare: f64::from(side - count as f32 * thick + 4.0 * plate + side - chip * chip / side),
        conductivity: 237.0,
        transfer: now.knobs[1].into(),
    };
    if now.pick == 0 {
        // Cut open: the half in front is there, but doesn't show.
        for z in map.size()[2] / 2..map.size()[2] {
            for y in 0..map.size()[1] {
                for x in 0..map.size()[0] {
                    let at = [x, y, z];
                    let material = map.material(map.index(at));
                    if material != 0 {
                        let centre = map.centre(at);
                        let half = Vec3::splat(0.5 * spacing);
                        let (lower, upper) = (centre - half, centre + half);
                        map.fill(material + HIDDEN, &Shape::Block { lower, upper });
                    }
                }
            }
        }
    }
    // How heat spreads in the plate from a small chip is as Lee, Song, Au and Moran (1995) have it,
    // for a round chip and a round plate with the same areas.
    let root = std::f64::consts::PI.sqrt();
    let copper = 401.0;
    let [side, chip, plate] = [side, chip, plate].map(f64::from);
    let sink = fins.resistance() / side;
    let (part, thick, wide) = (chip / side, plate * root / side, side / root);
    let fade = std::f64::consts::PI + 1.0 / (root * part);
    let cooled = fade * std::f64::consts::PI * copper * wide * sink;
    let tanh = libm::tanh(fade * thick);
    let shape = (tanh + cooled) / (1.0 + cooled * tanh);
    let spread = (part * thick + (1.0 - part) * shape) / (root * copper * chip);
    let known = sink + spread + 0.5 * 0.002 / (148.0 * chip * chip);
    self::sink(gpu, map, now, known, "W")
}

/// How much of the space the chip fills. A grid with wide cells doesn't get it quite right.
fn chip_volume<D: Dim>(map: &Map<D>) -> f32 {
    let parts = map.cells().iter().map(|cell| {
        let kinds = [*cell, cell >> 8].map(|material| material as u8 % HIDDEN);
        let mut second = (cell >> 16 & 0xff) as f32 / 255.0;
        if kinds.contains(&0) {
            // Next to air, cells are one or the other.
            second = second.round();
        }
        let part = |i: usize, share: f32| if kinds[i] == CHIP { share } else { 0.0 };
        part(0, 1.0 - second) + part(1, second)
    });
    parts.sum::<f32>() * libm::powf(map.spacing(), D::AXES as f32)
}

fn sink<D: super::grid::Space>(
    gpu: &GpuContext,
    map: Map<D>,
    now: &Choices,
    resistance: f64,
    unit: &'static str,
) -> Result<Box<dyn Stage>> {
    let flat = D::AXES == 2;
    let brush = 0.02 * map.upper()[0];
    let chip = chip_volume(&map);
    let mut settings = HeatSettings::new(materials(now.knobs[0] / chip, now.knobs[1]), 0.1);
    settings.temperature = ROOM;
    let heat = Heat::new(gpu, settings, map)?;
    Ok(Grid::stage(
        gpu,
        Start {
            field: Field::Heat(heat),
            reads: Reads {
                totals: true,
                ..Reads::default()
            },
            plan: Box::new(Sink {
                resistance,
                unit,
                chip,
            }),
            style: Style {
                // In space things that are as cold as the room should still show.
                scale: if flat {
                    Scale::Between(ROOM, 90.0)
                } else {
                    Scale::Between(5.0, 66.0)
                },
                lines: if flat { 5.0 } else { 0.0 },
                density: 0.0,
                sheet: 2,
                by_value: true,
                looks: looks(if flat { 0.12 } else { 1.0 }),
                push: 60.0,
                brush,
                draws: ALUMINIUM,
                ..Style::default()
            },
        },
    ))
}

impl Sink {
    fn totals<D: Dim>(field: &Field<D>, seen: &Seen) -> Option<HeatTotals> {
        match field {
            Field::Heat(heat) => Some(heat.totals_from(seen.totals?)),
            _ => None,
        }
    }
}

impl<D: Dim> Plan<D> for Sink {
    fn tune(&mut self, _gpu: &GpuContext, field: &mut Field<D>, now: &Choices) -> Result<()> {
        if let Field::Heat(heat) = field {
            let mut settings = heat.settings().clone();
            settings.substances = materials(now.knobs[0] / self.chip, now.knobs[1]);
            if settings != *heat.settings() {
                heat.set_settings(settings)?;
            }
        }
        Ok(())
    }

    fn facts(&self, field: &Field<D>, seen: &Seen, now: &Choices) -> Vec<Fact> {
        let Some(totals) = Self::totals(field, seen) else {
            return vec![];
        };
        let power = |power: f64| format!("{power:.1} {}", self.unit);
        let known = f64::from(ROOM) + f64::from(now.knobs[0]) * self.resistance;
        vec![
            Fact::known(
                "Hottest",
                format!("{:.1} °C", totals.hottest),
                format!("{known:.1} °C"),
            ),
            Fact::new("Power of the chip", power(totals.input)),
            Fact::new("Carried off by the air", power(totals.output)),
        ]
    }

    fn plot(&self, seen: &Seen, now: &Choices) -> Option<Plot> {
        let curve: Vec<_> = seen.history.iter().map(|at| at.map(|v| v as f32)).collect();
        let [first, last] = [curve.first()?, curve.last()?];
        let known = ROOM + now.knobs[0] * self.resistance as f32;
        let most = curve.iter().fold(known, |most, [_, y]| most.max(*y));
        let mut curves = vec![(curve.clone(), MEASURED)];
        if !seen.changed {
            curves.insert(0, (vec![[first[0], known], [last[0], known]], KNOWN));
        }
        Some(Plot {
            title: "HOTTEST PLACE OVER TIME",
            curves,
            range: Some([ROOM, most]),
        })
    }
}
