//! A camp fire that can be lit anywhere: its wood, and the air above it with smoke and flames. The flames are smoke
//! that is hot enough to shine, so their light on the walls flickers as they do.

use std::f32::consts::TAU;
use std::fmt;

use anyhow::{Context, Result};
use ferron_bodies::dim3::rapier::prelude::ColliderHandle;
use ferron_core::{D3, Dim};
use ferron_coupling::Soot;
use ferron_fluids::smoke::{self, Border, Form, Shape, SmokeSettings, Source};
use ferron_gpu::GpuContext;
use ferron_light::craft::{self, Assembly, Kit, Model, Stone, globe};
use ferron_light::glam::{Affine3A, Quat, Vec3};
use ferron_light::{Bands, Cells, Haze, LightError, Matter, Mesh, Smoke, Stage, ThingId, World};

use super::solids::Solids;
use crate::studio::worker::Worker;

/// Metres of a cell, and cells on each side. If there is a ceiling, there are fewer upwards.
const CELL: f32 = 1.0 / 30.0;
const CELLS: [u32; 3] = [48, 72, 48];
/// Metres from its middle to the outside of its stones.
const WIDE: f32 = 0.5;
/// The fewest upwards.
const LOW: u32 = 24;
/// The highest speed to expect, in metres per second.
const FAST: f32 = 6.0;
/// Seconds of a step of the air.
const STEP: f32 = 1.9 * CELL / FAST;
/// Kelvins of the air around it.
const COLD: f32 = 293.0;
/// What the soot takes away from light on a metre, as in fires of wood: they take 0.8 per metre of all their own
/// heat (Hägglund and Persson 1976), and about five times as much of light.
const SOOT: Soot = Soot {
    thickness: 60.0,
    white: 0.25,
};
/// How much less it takes of the heat of flames than of light. It takes the more the shorter the waves are.
const HEAT: f32 = 0.2;
/// Half of the thickness of a log, and half of its length.
const LOG: f32 = 0.035;
const LONG: f32 = 0.19;
/// Steps that a fire has burned when it appears, so that nobody sees it catch.
const BEFORE: u32 = 90;
/// Most steps for a picture.
const MOST: u64 = 6;

/// Logs that lean against each other: where each one is, with its length along Z.
fn logs() -> impl Iterator<Item = (Vec3, Quat)> {
    (0..5).map(|i| {
        let around = i as f32 * TAU / 5.0 + 0.3;
        let (sin, cos) = libm::sincosf(around);
        let out = Vec3::new(cos, 0.0, sin);
        let along = (Vec3::Y * 0.7 - out).normalize();
        let turn = Quat::from_rotation_arc(Vec3::Z, along);
        (out * 0.17 + Vec3::Y * 0.13, turn)
    })
}

/// A ball that isn't quite round, like a stone or a piece of coal.
fn lump(radius: f32, seed: u8) -> Mesh {
    let turn = 1.7 * f32::from(seed);
    globe(radius).moved(|p| {
        let q = p / radius;
        let bump = libm::sinf(2.3 * q.x + turn)
            + libm::sinf(2.9 * q.y + 2.0 * turn)
            + libm::sinf(2.6 * q.z + 3.0 * turn);
        p * (1.0 + 0.09 * bump) * Vec3::new(1.15, 0.85, 0.95)
    })
}

/// What a fire is made of besides the air.
pub struct Wood(Model);

impl Wood {
    pub fn new(world: &mut World) -> Result<Self, LightError> {
        let mut kit = Kit::default();
        std::mem::swap(&mut kit.world, world);
        let made = Self::make(&mut kit);
        std::mem::swap(&mut kit.world, world);
        Ok(Self(made?))
    }

    fn make(kit: &mut Kit) -> Result<Model, LightError> {
        let bark = kit.skin(craft::bark(3, 512))?;
        // It has burned for a while.
        let bark = kit.like(bark, |matter| Matter {
            colour: matter.colour * 0.45,
            ..matter
        });
        let cut = kit.plain(Matter::matte(Bands::of_colour([0.12, 0.08, 0.055])));
        let stone = kit.skin(craft::stone(5, Stone::Granite, 512))?;
        let ash = kit.plain(Matter::matte(Bands::of_colour([0.16, 0.15, 0.145])));
        let coal = kit.plain(Matter::matte(Bands([0.04; 4])));
        let embers = [1_010.0, 1_120.0, 1_240.0].map(|kelvins| kit.plain(Matter::hot(kelvins)));
        let mut all = Assembly::new();
        for (i, (middle, turn)) in (0..).zip(logs()) {
            // The ones of the fireplace are thicker, and lie on the ground.
            let size = LOG / 0.047;
            let log = craft::logs(1, 0.104, 2.0 * LONG / size, bark, cut, i);
            let place = Affine3A::from_scale_rotation_translation(Vec3::splat(size), turn, middle);
            let down = Affine3A::from_translation(Vec3::NEG_Y * 0.047);
            all.include(log, place * down);
        }
        for i in 0..11 {
            let (sin, cos) = libm::sincosf(f32::from(i) * TAU / 11.0);
            let size = 0.06 + 0.018 * libm::sinf(f32::from(i) * 2.4);
            let place = Vec3::new(0.42 * cos, 0.55 * size, 0.42 * sin);
            all.add(
                stone,
                lump(size, i).placed(Affine3A::from_translation(place)),
            );
        }
        let flat = Affine3A::from_scale(Vec3::new(0.3, 0.02, 0.3));
        all.add(ash, lump(1.0, 40).placed(flat));
        // A heap of coal, whose hottest pieces are in the middle, as in the seeds of a sunflower.
        for i in 0..80 {
            let part = f32::from(i) / 80.0;
            let far = 0.2 * part.sqrt();
            let (sin, cos) = libm::sincosf(f32::from(i) * 2.4);
            let size = 0.017 + 0.006 * libm::sinf(f32::from(i) * 5.1);
            let high = 0.02 + 0.045 * (1.0 - part);
            let skin = match (part, i % 5) {
                (0.75.., _) | (_, 4) => coal,
                (0.5.., _) | (_, 3) => embers[0],
                (0.25.., _) | (_, 1) => embers[1],
                _ => embers[2],
            };
            let place = Affine3A::from_translation(Vec3::new(far * cos, high, far * sin));
            all.add(skin, lump(size, i).placed(place));
        }
        kit.model(all)
    }

    /// Put it on the ground.
    fn put(&self, world: &mut World, at: Vec3) -> Vec<ThingId> {
        let mut kit = Kit::default();
        std::mem::swap(&mut kit.world, world);
        let things = kit.put(&self.0, Affine3A::from_translation(at));
        std::mem::swap(&mut kit.world, world);
        things
    }
}

/// A fire that burns.
pub struct Camp {
    /// The middle of the ground under it.
    pub at: Vec3,
    /// Cells of its air upwards, and whether there is a ceiling above.
    rows: u32,
    is_inside: bool,
    /// Seconds since it was lit.
    pub seconds: f32,
    /// Which fire of the visit it is.
    number: u32,
    things: Vec<ThingId>,
    solid: Vec<ColliderHandle>,
    /// Its smoke, whose cells only the graphics card has.
    pub smoke: Smoke,
}

fn cells(rows: u32) -> [u32; 3] {
    [CELLS[0], rows, CELLS[2]]
}

fn smoke(at: Vec3, rows: u32) -> Smoke {
    let soot = Haze::soot();
    let much = SOOT.thickness / (soot.sends + soot.takes).luminance();
    let kind = Haze {
        sends: soot.sends * much,
        takes: soot.takes * much,
        ..soot
    };
    let side = 0.5 * CELL * CELLS[0] as f32;
    let corner = at - Vec3::new(side, 0.0, side);
    Smoke {
        most: 1.0,
        ..Smoke::new(kind, corner, CELL, cells(rows), vec![])
    }
}

impl Camp {
    /// Light a fire where someone looks, or closer to them, if there is level ground and enough room.
    pub fn light(
        world: &mut World,
        solids: &mut Solids,
        wood: &Wood,
        (eye, ahead): (Vec3, Vec3),
        number: u32,
    ) -> Option<Self> {
        let far = solids.look(eye, ahead, 6.0).map_or(6.0, |seen| seen.far);
        // On the level, someone needs room as well.
        let least = 1.2 / Vec3::new(ahead.x, 0.0, ahead.z).length().max(0.2);
        let ways = (0..16).map(|i| far - 0.1 - 0.3 * i as f32);
        let found = ways
            .take_while(|way| *way > least)
            .find_map(|way| Self::room_at(solids, eye + ahead * way));
        let (at, above) = found?;
        let tall = CELL * CELLS[1] as f32;
        // A whole number of times 8, so that the pressure is found quickly.
        let rows = CELLS[1].min((above / CELL) as u32) / 8 * 8;
        let things = wood.put(world, at);
        Some(Self {
            at,
            smoke: smoke(at, rows),
            rows,
            is_inside: above < tall + 0.4,
            seconds: 0.0,
            number,
            solid: solids.add_fixed(world, &things),
            things,
        })
    }

    /// The ground below a place that has room for a fire, and metres of free air above it.
    fn room_at(solids: &Solids, mut at: Vec3) -> Option<(Vec3, f32)> {
        let far = |from: Vec3, along: Vec3, most: f32| {
            solids.look(from, along, most).map_or(most, |seen| seen.far)
        };
        let half = 0.5 * CELL * CELLS[0] as f32;
        // As far away from walls as its air is wide.
        for side in [Vec3::X, Vec3::Z, Vec3::NEG_X, Vec3::NEG_Z] {
            at -= side * (half - far(at, side, half));
        }
        at.y -= solids.look(at, Vec3::NEG_Y, 12.0)?.far;
        let around = |i: u8| {
            let (sin, cos) = libm::sincosf(f32::from(i) * TAU / 12.0);
            Vec3::new(cos, 0.0, sin)
        };
        let is_level = (0..12).map(around).all(|side| {
            let down = far(at + Vec3::Y * 0.2 + side * WIDE, Vec3::NEG_Y, 1.0);
            (down - 0.2).abs() < 0.05
        });
        let is_free = is_level && solids.is_clear(at + Vec3::Y * 0.06, WIDE, 0.6);
        let above = far(at + Vec3::Y * 0.05, Vec3::Y, CELL * CELLS[1] as f32 + 0.5) + 0.05;
        (is_free && above > CELL * LOW as f32).then_some((at, above))
    }

    /// Take it away.
    pub fn put_out(self, world: &mut World, solids: &mut Solids) {
        solids.remove_fixed(&self.solid);
        for thing in self.things {
            world.remove_thing(thing);
        }
        world.set_smoke(None);
    }

    fn settings(&self) -> SmokeSettings<D3> {
        let mut settings = SmokeSettings::<D3>::new(cells(self.rows), CELL, STEP);
        settings.stuff_rounds = 3;
        settings.pressure_rounds = 3;
        settings.density = 1.2;
        let wall = Border::Wall {
            heat: None,
            sticky: false,
        };
        let top = if self.is_inside { wall } else { Border::Open };
        settings.sides = D3::per_axis(|axis| {
            if axis == 1 {
                [wall, top]
            } else {
                [Border::Open; 2]
            }
        });
        settings.gravity = Vec3::NEG_Y * 9.81;
        settings.viscosity = 1.5e-5;
        settings.spread = [2e-5; 3];
        settings.thin = true;
        settings.fire = Some(smoke::Fire {
            ignition: 0.4,
            speed: 8.0,
            air: 5.0,
            heat: 30.0,
            smoke: 4.0,
        });
        settings.smoke_glow = HEAT * SOOT.glow(settings.density);
        // Soot burns from about 900 K.
        settings.smoke_burns = [2.0, 80.0];
        settings.fading = 0.25;
        // Gas comes out of the wood, more in some places than in others.
        let middle = 0.5 * CELL * CELLS[0] as f32;
        settings.sources = (0..6)
            .map(|i: u8| {
                let (sin, cos) = libm::sincosf(f32::from(i) * TAU / 5.0 + 0.9);
                let out = if i == 5 { 0.0 } else { 0.12 };
                let much = 0.8 + 0.35 * libm::sinf(f32::from(i) * 2.0);
                Source {
                    centre: Vec3::new(middle + out * cos, 0.14, middle + out * sin),
                    radius: 0.12,
                    smoke: 0.0,
                    heat: 2.0 * much,
                    fuel: 0.65 * much,
                    push: Vec3::ZERO,
                }
            })
            .collect();
        settings
    }
}

impl fmt::Display for Camp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let what = if self.is_inside { "inside" } else { "outside" };
        write!(
            f,
            "at {:.3} {what}, {} cells high, for {:.3} s",
            self.at, self.rows, self.seconds
        )
    }
}

/// The air of a fire on the graphics card.
struct Air {
    number: u32,
    air: smoke::Smoke<D3>,
    /// The step that it should have come to, or nothing if nobody has seen it yet.
    step: Option<u64>,
}

impl Air {
    fn new(gpu: &GpuContext, settings: SmokeSettings<D3>, number: u32) -> Result<Self> {
        let middle = 0.5 * CELL * CELLS[0] as f32 * Vec3::new(1.0, 0.0, 1.0);
        // It begins with some fuel that burns already, and a breath of air, or it would stay the same all around.
        let start = |at: Vec3| {
            let breath = 0.05 * libm::sinf(3.0 * at.y + 1.0);
            let across = 0.05 * libm::sinf(4.0 * at.y + 2.0);
            let near = (at - middle).length() < 0.25;
            let stuff = if near { [0.0, 2.0, 0.3] } else { [0.0; 3] };
            (Vec3::new(breath, 0.0, across), stuff)
        };
        let mut air = smoke::Smoke::new(gpu, settings, 0, start).context("light the fire")?;
        let shapes: Vec<Shape<D3>> = logs()
            .map(|(place, turn)| Shape {
                form: Form::Capsule {
                    half: LONG - LOG,
                    radius: LOG,
                },
                place: middle + place,
                // Theirs is along Y.
                turn: (turn * Quat::from_rotation_arc(Vec3::Y, Vec3::Z)).to_array(),
                body: 0,
            })
            .collect();
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        air.set_shapes(gpu, &mut encoder, &shapes);
        air.encode(&mut encoder, BEFORE);
        gpu.queue.submit(Some(encoder.finish()));
        Ok(Self {
            number,
            air,
            step: None,
        })
    }
}

/// The flames of a visit. The first ones need shaders, which another thread makes.
#[derive(Default)]
pub struct Flames {
    burning: Option<Air>,
    new: Worker<Air>,
}

impl Flames {
    /// Get the air for a fire. Returns whether it is there. If it is `patient`, it waits.
    pub fn make(&mut self, gpu: &GpuContext, camp: Option<&Camp>, patient: bool) -> Result<bool> {
        let Some(camp) = camp else {
            self.burning = None;
            return Ok(false);
        };
        let is_this = |air: &Air| air.number == camp.number;
        if !self.burning.as_ref().is_some_and(is_this) {
            if !self.new.is_busy() {
                let (gpu, settings, number) = (gpu.clone(), camp.settings(), camp.number);
                self.new = Worker::new(move || Air::new(&gpu, settings, number));
            }
            self.burning = self.new.take(patient)?;
        }
        Ok(self.burning.as_ref().is_some_and(is_this))
    }

    /// Let that air move on to now, and bring it into the light. Call it after the stage knows its smoke. Returns
    /// whether the fire is a new one.
    pub fn follow(
        &mut self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        stage: &mut Stage,
        camp: Option<&Camp>,
    ) -> Result<bool> {
        let is_this = |air: &&mut Air| camp.is_some_and(|camp| camp.number == air.number);
        let (Some(burning), Some(camp)) = (self.burning.as_mut().filter(is_this), camp) else {
            return Ok(false);
        };
        let now = (camp.seconds / STEP) as u64;
        let before = burning.step.replace(now);
        let steps = now.saturating_sub(before.unwrap_or(now));
        if steps == 0 && before.is_some() {
            return Ok(false);
        }
        if steps > 0 {
            // On a slow computer, it burns slower instead of getting even later.
            burning.air.encode(encoder, steps.min(MOST) as u32);
        }
        let cells = Cells {
            stride: 4,
            heat: Some(1),
            kelvins: [COLD; 2],
            by_mass: true,
        };
        stage.pour_smoke(gpu, encoder, burning.air.stuff(), cells)?;
        Ok(before.is_none())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flames_are_as_hot_as_those_of_wood() {
        let gpu = GpuContext::new_headless(false).unwrap();
        let mut world = World::new();
        let camp = Camp {
            at: Vec3::ZERO,
            rows: CELLS[1],
            is_inside: false,
            seconds: 0.0,
            number: 1,
            things: vec![],
            solid: vec![],
            smoke: smoke(Vec3::ZERO, CELLS[1]),
        };
        world.set_smoke(Some(camp.smoke.clone()));
        let mut air = Air::new(&gpu, camp.settings(), 1).unwrap().air;
        for _ in 0..4 {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            air.encode(&mut encoder, 45);
            gpu.queue.submit(Some(encoder.finish()));
            let stuff = air.read_stuff(&gpu).unwrap();
            let kelvins = |cell: &[f32; 4]| COLD * (1.0 + cell[1]);
            let place = |i: usize| {
                let [wide, tall] = [CELLS[0] as usize, CELLS[1] as usize];
                [i % wide, i / wide % tall, i / wide / tall]
            };
            let hottest = stuff.iter().map(kelvins).fold(0.0, f32::max);
            let volume = |cell: &[f32; 4]| cell[0] / (1.0 + cell[1]);
            // Along the lines through the middle, row by row.
            for y in (4..72).step_by(6) {
                let line = stuff.iter().enumerate().filter(|(i, _)| {
                    let [_, h, d] = place(*i);
                    h == y && d == 24
                });
                let line: Vec<_> = line
                    .map(|(_, cell)| {
                        (
                            kelvins(cell),
                            volume(cell) * SOOT.thickness,
                            cell[3],
                            cell[2],
                        )
                    })
                    .collect();
                let hot = line.iter().map(|l| l.0).fold(0.0, f32::max);
                let k = line.iter().map(|l| l.1).fold(0.0, f32::max);
                let depth: f32 = line.iter().map(|l| l.1 * CELL).sum();
                let wide = line.iter().filter(|l| l.0 > 1000.0).count();
                let fuel = line.iter().map(|l| l.3).fold(0.0, f32::max);
                println!(
                    "{:.2} m: {hot:5.0} K, {k:.2}/m, depth {depth:.3}, {:.2} m hot, fuel {fuel:.3}",
                    y as f32 * CELL,
                    wide as f32 * CELL
                );
            }
            println!("{hottest} K");
        }
    }
}
