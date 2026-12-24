//! What light falls on around smoke and fire, for pictures of light that is followed.

use std::f32::consts::TAU;

use ferron_core::D3;
use ferron_core::glam::{Quat, Vec3};
use ferron_coupling::Soot;
use ferron_fluids::smoke::{Form, Shape, SmokeSettings};
use ferron_photons::volume::presets::{facing, matte};
use ferron_photons::volume::scene::{Colours, Matter, Rgb, Scene, Sky, Sun, Thing};
use ferron_photons::volume::shape::Shape as LightShape;
use ferron_photons::volume::spectrum::Metal;
use ferron_photons::volume::tracer::{Look, Method, TraceSettings};

use super::plume::Plan;

/// White smoke, which scatters most of the light that it takes away.
const WHITE: Soot = Soot {
    thickness: 22.0,
    white: 0.9,
};

/// The smoke of a wood fire, which makes its flames bright.
const DARK: Soot = Soot {
    thickness: 6.0,
    white: 0.25,
};

/// How bright a black body is at the temperature of a candle. As in a photograph at night, the
/// flames are far too bright, so that one can see what is around them.
const BRIGHTNESS: f32 = 400_000.0;

/// The lowest corner of the smoke. It reaches a bit into the floor. If both ended at the same height,
/// light that starts on the floor wouldn't know whether it is in the smoke.
const CORNER: Vec3 = Vec3::new(0.0, -0.002, 0.0);

/// Half of the side of the floor in metres. From there its edge looks like the horizon.
const FAR: f32 = 4000.0;

/// A scene for light, and how to look at it.
pub struct Lit {
    pub scene: Scene,
    pub settings: TraceSettings,
    pub look: Look,
}

/// The scene around some smoke, with the solid things in it. There is none if what the grid carries
/// isn't smoke, but a dye or only heat.
pub fn lit(plan: Plan, smoke: &SmokeSettings<D3>, shapes: &[Shape<D3>]) -> Option<Lit> {
    let [x, _, z] = smoke.cells.map(|n| 0.5 * smoke.cell_size * n as f32);
    let middle = Vec3::new(x, 0.0, z);
    let mut lit = match plan {
        Plan::Plume => evening(smoke, middle),
        Plan::Fire => night(smoke, middle),
        Plan::Waves | Plan::Convection | Plan::Rings => return None,
    };
    lit.scene.things.extend(shapes.iter().map(solid));
    Some(lit)
}

/// A solid thing in the smoke: a copper ball, or a log.
fn solid(shape: &Shape<D3>) -> Thing {
    let (form, matter) = match shape.form {
        Form::Ball { radius } => {
            let copper = Matter::Metal {
                metal: Metal::Copper,
                roughness: 0.25,
            };
            (LightShape::Ball(radius), copper)
        }
        Form::Block { half, .. } => (LightShape::block(half), matte([0.5; 3])),
        // Its flat ends are half as far out as the round ones.
        Form::Capsule { half, radius } => (
            LightShape::bar(8, radius, half + 0.5 * radius),
            matte([0.16, 0.09, 0.05]),
        ),
    };
    Thing::new(form, matter, shape.place).turned(Quat::from_array(shape.turn))
}

fn settings(bounces: u32) -> TraceSettings {
    TraceSettings {
        method: Method::Plain { aim: true },
        bounces,
        ..TraceSettings::default()
    }
}

/// Smoke from a hot plate, in the light of a low sun.
fn evening(smoke: &SmokeSettings<D3>, middle: Vec3) -> Lit {
    let light: Rgb = [0.1, 0.103, 0.112];
    let slabs = Matter::Matte {
        colour: light,
        squares: Some((0.5, light.map(|part| 0.85 * part))),
    };
    let ground = LightShape::block(Vec3::new(FAR, 0.3, FAR));
    // It is less than two cells high, and the air doesn't know of it.
    let plate = LightShape::cylinder(0.26, 0.012);
    Lit {
        scene: Scene {
            things: vec![
                WHITE.thing(smoke, CORNER, 0.0),
                Thing::new(ground, slabs, 0.3 * Vec3::NEG_Y),
                Thing::new(plate, matte([0.04; 3]), middle + 0.012 * Vec3::Y),
            ],
            sun: Some(Sun {
                toward: Vec3::new(0.95, 0.5, 0.1),
                colours: Colours::Glow(4800.0),
                strength: 9.0,
                // Larger than the real one, for softer shadows.
                radius: 0.8,
            }),
            sky: Sky::Day {
                low: [0.13, 0.17, 0.26],
                high: [0.016, 0.033, 0.08],
            },
            ..Scene::default()
        },
        // Light is scattered many times in white smoke.
        settings: settings(12),
        look: Look {
            exposure: 1.0,
            white: Some(5600.0),
            chosen: None,
        },
    }
}

/// A fire in a clearing at night. Nothing else gives light but a bit of sky.
fn night(smoke: &SmokeSettings<D3>, middle: Vec3) -> Lit {
    let ground = LightShape::Sheet([FAR; 2]);
    let mut things = vec![
        DARK.thing(smoke, CORNER, BRIGHTNESS),
        Thing::new(ground, matte([0.24, 0.2, 0.15]), Vec3::ZERO).turned(facing(Vec3::Y)),
    ];
    let around = |way: f32, far: f32| {
        let (sin, cos) = libm::sincosf(way);
        middle + far * Vec3::new(cos, 0.0, sin)
    };
    // Stones in a ring.
    for i in 0..12 {
        // No two are the same.
        let size = 0.062 + 0.018 * libm::sinf(i as f32 * 2.4);
        let place = around(i as f32 * TAU / 12.0 + 0.1, 0.44) + 0.6 * size * Vec3::Y;
        let stone = matte([0.38, 0.36, 0.34]);
        things.push(Thing::new(LightShape::Ball(size), stone, place));
    }
    // Trunks to sit on.
    for (way, far) in [(2.5, 1.25), (4.1, 1.35), (5.6, 1.3)] {
        let (sin, cos) = libm::sincosf(way);
        let along = Quat::from_rotation_arc(Vec3::Y, Vec3::new(-sin, 0.0, cos));
        let trunk = LightShape::cylinder(0.14, 0.5);
        let place = around(way, far) + 0.14 * Vec3::Y;
        things.push(Thing::new(trunk, matte([0.36, 0.25, 0.16]), place).turned(along));
    }
    // Trees, farther away than where the camera starts, and higher than it can see.
    for i in 0..14 {
        let i = i as f32;
        let [size, far] = [
            0.13 + 0.05 * libm::sinf(i * 3.9),
            5.0 + 0.9 * libm::sinf(i * 2.6),
        ];
        let place = around(i * TAU / 14.0 + 0.35 * libm::sinf(i * 1.7), far);
        let tree = LightShape::cylinder(size, 4.0);
        let bark = matte([0.27, 0.19, 0.13]);
        things.push(Thing::new(tree, bark, place + 4.0 * Vec3::Y));
    }
    Lit {
        scene: Scene {
            things,
            // It looks blue, because eyes get used to the fire.
            sky: Sky::Day {
                low: [0.015, 0.0075, 0.004],
                high: [0.004, 0.002, 0.001],
            },
            ..Scene::default()
        },
        settings: settings(6),
        look: Look {
            exposure: 1.0,
            white: Some(2200.0),
            chosen: None,
        },
    }
}
