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
use ferron_light::glam::{Affine3A, Quat, Vec3};
use ferron_light::{
    Bands, Cells, Haze, LightError, Matter, MatterId, Mesh, MeshId, Smoke, Stage, Thing, ThingId,
    World,
};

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
/// How the smoke takes light away: that much on a metre where it is thickest.
const SOOT: Soot = Soot {
    thickness: 6.0,
    white: 0.25,
};
/// Half of the thickness of a log.
const LOG: f32 = 0.035;
/// How bright embers with 1,200 K are, in cd/m².
const EMBERS: f32 = 140.0;
/// Steps that a fire has burned when it appears, so that nobody sees it catch.
const BEFORE: u32 = 90;
/// Most steps for a picture.
const MOST: u64 = 6;

/// What a fire is made of besides the air.
pub struct Wood {
    log: (MeshId, MatterId),
    stone: (MeshId, MatterId),
    embers: (MeshId, MatterId),
}

/// Logs that lean against each other: their middles, half of their length and how they are turned.
fn logs() -> impl Iterator<Item = (Vec3, f32, Quat)> {
    (0..5).map(|i| {
        let around = i as f32 * TAU / 5.0 + 0.3;
        let (sin, cos) = libm::sincosf(around);
        let out = Vec3::new(cos, 0.0, sin);
        let along = (Vec3::Y * 0.7 - out).normalize();
        let turn = Quat::from_rotation_arc(Vec3::Y, along);
        (out * 0.17 + Vec3::Y * 0.13, 0.19, turn)
    })
}

impl Wood {
    pub fn new(world: &mut World) -> Result<Self, LightError> {
        let embers = Mesh::ball(1.0, 24);
        Ok(Self {
            log: (
                world.add_mesh(Mesh::cylinder(LOG, 0.38, 10))?,
                world.add_matter(Matter::matte(Bands::of_colour([0.09, 0.055, 0.035]))),
            ),
            stone: (
                world.add_mesh(Mesh::ball(1.0, 14))?,
                world.add_matter(Matter::matte(Bands::of_colour([0.3, 0.29, 0.28]))),
            ),
            embers: (
                world.add_mesh(embers)?,
                world.add_matter(Matter::glowing(Bands::of_heat(1_200.0), EMBERS)),
            ),
        })
    }

    /// Put it on the ground.
    fn put(&self, world: &mut World, at: Vec3) -> Vec<ThingId> {
        let mut things = vec![];
        let mut add = |(mesh, matter): (MeshId, MatterId), size: Vec3, turn: Quat, middle: Vec3| {
            things.push(world.add_thing(Thing {
                mesh,
                matter,
                place: Affine3A::from_scale_rotation_translation(size, turn, at + middle),
            }));
        };
        for (middle, _, turn) in logs() {
            add(self.log, Vec3::ONE, turn, middle);
        }
        for i in 0..11 {
            let (sin, cos) = libm::sincosf(i as f32 * TAU / 11.0);
            // No two are the same.
            let size = 0.055 + 0.018 * libm::sinf(i as f32 * 2.4);
            let shape = Vec3::new(1.15, 0.8, 0.95) * size;
            let middle = Vec3::new(0.42 * cos, 0.6 * size, 0.42 * sin);
            add(self.stone, shape, Quat::from_rotation_y(i as f32), middle);
        }
        let shape = Vec3::new(0.17, 0.035, 0.17);
        add(self.embers, shape, Quat::IDENTITY, Vec3::Y * 0.005);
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
        let is_free = (0..12).map(around).all(|side| {
            let low = far(at + Vec3::Y * 0.2, side, WIDE);
            let down = far(at + Vec3::Y * 0.2 + side * WIDE, Vec3::NEG_Y, 1.0);
            low >= WIDE && (down - 0.2).abs() < 0.05
        });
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

    fn cells(&self) -> [u32; 3] {
        [CELLS[0], self.rows, CELLS[2]]
    }

    /// Its smoke, whose cells only the graphics card has.
    pub fn smoke(&self) -> Smoke {
        let soot = Haze::soot();
        let much = SOOT.thickness / (soot.sends + soot.takes).luminance();
        let kind = Haze {
            sends: soot.sends * much,
            takes: soot.takes * much,
            ..soot
        };
        let side = 0.5 * CELL * CELLS[0] as f32;
        Smoke {
            most: 1.0,
            ..Smoke::new(
                kind,
                self.at - Vec3::new(side, 0.0, side),
                CELL,
                self.cells(),
                vec![],
            )
        }
    }

    fn settings(&self) -> SmokeSettings<D3> {
        let mut settings = SmokeSettings::<D3>::new(self.cells(), CELL, STEP);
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
            smoke: 1.6,
        });
        settings.smoke_glow = SOOT.glow(settings.density);
        settings.fading = 0.25;
        settings.sources = vec![Source {
            centre: Vec3::new(0.8, 0.16, 0.8),
            radius: 0.2,
            smoke: 0.0,
            heat: 1.5,
            fuel: 0.5,
            push: Vec3::ZERO,
        }];
        settings
    }
}

impl fmt::Display for Camp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [_, rows, _] = self.cells();
        let what = if self.is_inside { "inside" } else { "outside" };
        write!(
            f,
            "at {:.3} {what}, {rows} cells high, for {:.3} s",
            self.at, self.seconds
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
        let middle = settings.sources[0].centre * Vec3::new(1.0, 0.0, 1.0);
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
            .map(|(place, half, turn)| Shape {
                form: Form::Capsule {
                    half: half - LOG,
                    radius: LOG,
                },
                place: middle + place,
                turn: turn.to_array(),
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
