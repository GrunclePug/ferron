//! A fire whose light falls on what is around it. The smoke in it glows as it should for its heat,
//! loses that much heat, and every path of light goes through it.

use std::f32::consts::{PI, TAU};

use anyhow::{Context, Result};
use ferron_core::glam::{Quat, Vec3};
use ferron_core::{D3, Dim};
use ferron_coupling::Soot;
use ferron_fluids::smoke::{Border, Fire, Form, Shape, Smoke, SmokeSettings, Source};
use ferron_gpu::{GpuContext, read_buffer};
use ferron_photons::volume::presets::{facing, matte};
use ferron_photons::volume::scene::{Eye, Scene, Sky, Thing};
use ferron_photons::volume::shape::Shape as LightShape;
use ferron_photons::volume::tracer::{Look, Method, TraceSettings};
use ferron_view::camera::{Camera, Picture};

use super::{Brushes, Choices, Facts, Stage};
use crate::studio::follow::Shown;
use crate::studio::simulation::Target;

/// The box of the smoke in metres. The fire is in the middle of its floor, at zero.
const SIZE: Vec3 = Vec3::new(1.6, 2.4, 1.6);

/// The highest speed to expect, in metres per second.
const FAST: f32 = 6.0;

/// Air that is this much hotter than usual is twice as hot.
const KELVIN: f64 = 293.0;

/// How the smoke of the fire takes light away and gives it off.
const SOOT: Soot = Soot {
    thickness: 6.0,
    white: 0.25,
};

/// How bright a black body is at the temperature of a candle. As in a photograph at night, the
/// flame is far too bright, so that the camp around it can be seen.
const BRIGHTNESS: f32 = 60_000.0;

/// The temperature in kelvin of the light that looks white. Eyes get used to a fire.
const WHITE: f32 = 2100.0;

const LOOK: Look = Look {
    exposure: 1.0,
    white: Some(WHITE),
    chosen: None,
};

/// Steps between two looks at how much light the fire gives off.
const LOOK_EVERY: u32 = 40;

struct Camp {
    smoke: Smoke<D3>,
    scene: Scene,
    /// Whether the fire has moved since the last picture.
    moved: bool,
    looked: u32,
    /// Watts of light, and the highest temperature in kelvin.
    found: Option<[f64; 2]>,
}

fn settings(now: &Choices) -> SmokeSettings<D3> {
    let cell = SIZE.y / now.detail as f32;
    let cells = D3::per_axis(|axis| libm::roundf(SIZE[axis] / cell) as u32);
    // As far as smoke can go in four rounds.
    let mut settings = SmokeSettings::<D3>::new(cells, cell, 0.62 * cell / FAST);
    settings.stuff_rounds = 4;
    settings.pressure_rounds = 3;
    settings.density = 1.2;
    let floor = Border::Wall {
        heat: None,
        sticky: false,
    };
    settings.sides =
        D3::per_axis(|axis| [if axis == 1 { floor } else { Border::Open }, Border::Open]);
    settings.gravity = Vec3::NEG_Y * 9.81;
    settings.viscosity = 1.5e-5;
    settings.spread = [2e-5; 3];
    settings.thin = true;
    settings.fire = Some(Fire {
        ignition: 0.4,
        speed: 8.0,
        air: 5.0,
        heat: 30.0,
        smoke: 1.6,
    });
    settings.smoke_glow = SOOT.glow(settings.density);
    settings.fading = 0.25;
    settings.sources = vec![Source {
        centre: Vec3::new(0.5 * SIZE.x, 0.16, 0.5 * SIZE.z),
        radius: 0.2,
        smoke: 0.0,
        heat: 1.5,
        fuel: 0.5 * now.strength,
        push: Vec3::ZERO,
    }];
    settings
}

/// Logs that lean against each other: their middles, half of their length and how they are turned.
fn logs() -> Vec<(Vec3, f32, Quat)> {
    (0..5)
        .map(|i| {
            let around = i as f32 * TAU / 5.0 + 0.3;
            let (sin, cos) = libm::sincosf(around);
            let out = Vec3::new(cos, 0.0, sin);
            let along = (Vec3::Y * 0.7 - out).normalize();
            let turn = Quat::from_rotation_arc(Vec3::Y, along);
            (out * 0.17 + Vec3::Y * 0.13, 0.19, turn)
        })
        .collect()
}

const LOG: f32 = 0.035;

/// What the light falls on, and the smoke.
fn scene(smoke: &SmokeSettings<D3>) -> Scene {
    let corner = Vec3::new(-0.5 * SIZE.x, 0.0, -0.5 * SIZE.z);
    let mut things = vec![
        SOOT.thing(smoke, corner, BRIGHTNESS),
        Thing::new(
            LightShape::Sheet([12.0; 2]),
            matte([0.26, 0.21, 0.15]),
            Vec3::ZERO,
        )
        .turned(facing(Vec3::Y)),
    ];
    for (middle, half, turn) in logs() {
        let log = LightShape::bar(8, LOG, half);
        things.push(Thing::new(log, matte([0.16, 0.09, 0.05]), middle).turned(turn));
    }
    // Stones in a ring.
    for i in 0..11 {
        let (sin, cos) = libm::sincosf(i as f32 * TAU / 11.0);
        // No two are the same.
        let size = 0.055 + 0.018 * libm::sinf(i as f32 * 2.4);
        let place = Vec3::new(0.42 * cos, 0.6 * size, 0.42 * sin);
        things.push(Thing::new(
            LightShape::Ball(size),
            matte([0.35, 0.34, 0.33]),
            place,
        ));
    }
    // A bench made of a trunk, a tent and a pale rock behind the fire.
    let lying = Quat::from_rotation_y(-0.5) * Quat::from_rotation_x(PI / 2.0);
    things.push(
        Thing::new(
            LightShape::bar(14, 0.13, 0.55),
            matte([0.30, 0.18, 0.10]),
            Vec3::new(-1.15, 0.13, 0.15),
        )
        .turned(lying),
    );
    let ridge = Quat::from_rotation_y(0.9) * Quat::from_rotation_x(PI / 2.0);
    things.push(
        Thing::new(
            LightShape::bar(3, 0.75, 0.8),
            matte([0.62, 0.42, 0.14]),
            Vec3::new(0.95, 0.375, -1.7),
        )
        .turned(ridge),
    );
    things.push(Thing::new(
        LightShape::Ball(0.45),
        matte([0.55, 0.53, 0.5]),
        Vec3::new(-1.0, 0.12, -1.5),
    ));
    Scene {
        things,
        sky: Sky::Even(0.004),
        ..Scene::default()
    }
}

pub fn stage(gpu: &GpuContext, now: &Choices) -> Result<Box<dyn Stage>> {
    let settings = settings(now);
    let scene = scene(&settings);
    // A breath of air, or it would stay the same all around.
    let start = |at: Vec3| {
        let breath = 0.05 * libm::sinf(3.0 * at.y + 1.0);
        let across = 0.05 * libm::sinf(4.0 * at.y + 2.0);
        (Vec3::new(breath, 0.0, across), [0.0; 3])
    };
    let mut smoke = Smoke::new(gpu, settings, 0, start).context("light the fire")?;
    let middle = Vec3::new(0.5 * SIZE.x, 0.0, 0.5 * SIZE.z);
    let shapes: Vec<Shape<D3>> = logs()
        .into_iter()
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
    smoke.set_shapes(gpu, &mut encoder, &shapes);
    gpu.queue.submit(Some(encoder.finish()));
    Ok(Box::new(Camp {
        smoke,
        scene,
        moved: true,
        looked: LOOK_EVERY,
        found: None,
    }))
}

/// Watts of light that smoke gives off, less what it gets from around it, and how hot it is in
/// kelvin.
fn light(settings: &SmokeSettings<D3>, cells: &[[f32; 4]]) -> [f64; 2] {
    let size = f64::from(settings.cell_size);
    let (mut loss, mut hottest) = (0.0, 0.0_f64);
    for [smoke, heat, ..] in cells {
        let warm = 1.0 + f64::from(heat.max(0.0));
        hottest = hottest.max(warm);
        let square = warm * warm;
        loss += f64::from(*smoke) * (square * square - 1.0) / warm;
    }
    // See `Soot::glow`: the heat that air as heavy as usual loses, and how much there is of it.
    let glow = f64::from(settings.smoke_glow) * loss;
    let watts = glow * KELVIN * 1006.0 * f64::from(settings.density) * size * size * size;
    [watts, KELVIN * hottest]
}

impl Stage for Camp {
    fn step_time(&self) -> f32 {
        self.smoke.settings().time_step
    }

    fn step(&mut self, gpu: &GpuContext, steps: u32, now: &Choices) -> Result<()> {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let settings = settings(now);
        if settings != *self.smoke.settings() {
            self.smoke.change(gpu, &mut encoder, settings)?;
        }
        self.smoke.encode(&mut encoder, steps);
        gpu.queue.submit(Some(encoder.finish()));
        self.moved = true;
        self.looked += steps;
        if self.looked >= LOOK_EVERY {
            self.looked = 0;
            let settings = self.smoke.settings();
            let count: u32 = settings.cells.iter().product();
            let cells = read_buffer(gpu, self.smoke.stuff(), count as usize)?;
            self.found = Some(light(settings, &cells));
        }
        Ok(())
    }

    fn draw(
        &mut self,
        brushes: &mut Brushes,
        target: &mut Target<'_>,
        picture: Picture<'_>,
        camera: &Camera,
    ) -> Result<()> {
        let Camera::Orbit { fov, .. } = *camera else {
            return Ok(());
        };
        let shown = Shown {
            scene: &self.scene,
            hand_over: &|gpu, tracer| {
                tracer.set_gas(gpu, self.smoke.stuff());
                Ok(())
            },
            eye: Eye::from_view(camera.view(), fov),
            settings: TraceSettings {
                method: Method::Plain { aim: true },
                bounces: 6,
                ..TraceSettings::default()
            },
            look: LOOK,
            moved: std::mem::take(&mut self.moved),
        };
        let canvas = [picture.width, picture.height];
        brushes
            .light
            .draw(target, canvas, &shown)
            .context("light up the camp")
    }

    fn has_grain(&self) -> bool {
        true
    }

    fn facts(&self) -> Facts {
        let [watts, kelvin] = self.found.unwrap_or_default();
        let time = self.smoke.steps() as f32 * self.step_time();
        vec![
            ("Time", format!("{time:.2} s")),
            ("Light and heat it sends", format!("{:.1} kW", watts / 1e3)),
            ("Hottest place", format!("{kelvin:.0} K")),
        ]
    }
}
