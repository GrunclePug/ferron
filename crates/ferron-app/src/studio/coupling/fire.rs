//! A fire whose light falls on what is around it. The smoke in it glows as it should for its heat,
//! loses that much heat, and every path of light goes through it.

use std::f32::consts::{PI, TAU};

use anyhow::{Context, Result};
use ferron_core::glam::{Quat, Vec3};
use ferron_core::{D3, Dim};
use ferron_coupling::Soot;
use ferron_fluids::smoke::{Border, Fire, Form, Shape, Smoke, SmokeSettings, Source};
use ferron_gpu::{GpuContext, read_buffer};
use ferron_photons::volume::Pacer;
use ferron_photons::volume::presets::{facing, matte};
use ferron_photons::volume::scene::{Eye, Scene, Sky, Thing};
use ferron_photons::volume::shape::Shape as LightShape;
use ferron_photons::volume::tracer::{Developer, Look, Method, TraceSettings, Tracer};
use ferron_view::camera::{Camera, Picture};

use super::{Brushes, Choices, Facts, Stage};
use crate::studio::clear::{ClearView, Shot};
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

/// Passes for each picture while the fire moves.
const PASSES: u32 = 8;

/// After this many nothing changes that could be seen.
const ENOUGH: u32 = 4096;

/// Milliseconds that the graphics card may take for a piece of a pass, and for a picture.
const PIECE: f64 = 8.0;
const PICTURE: [f64; 2] = [5.0, 14.0];

/// Steps between two looks at how much light the fire gives off.
const LOOK_EVERY: u32 = 40;

/// What the camera sees.
struct Shown {
    size: [u32; 2],
    eye: Eye,
    settings: TraceSettings,
}

struct Camp {
    smoke: Smoke<D3>,
    scene: Scene,
    /// Whether clear pictures are of this camp already, and not of another one.
    clear: bool,
    tracer: Tracer,
    pacer: Pacer,
    developer: Option<Developer>,
    /// Pixels of the canvas along the side of one of the film.
    coarse: u32,
    /// Whether the fire has moved since the last picture, and since the film started.
    moved: bool,
    old_film: bool,
    pictures: u32,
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
    let mut tracer = Tracer::new(gpu, 1, 1, 64)?;
    tracer.set_scene(&scene).context("build the camp")?;
    tracer.set_gas(gpu, smoke.stuff());
    Ok(Box::new(Camp {
        smoke,
        scene,
        clear: false,
        tracer,
        pacer: Pacer::new(gpu, PIECE),
        developer: None,
        coarse: 2,
        moved: true,
        old_film: true,
        pictures: 0,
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

impl Camp {
    /// Make a clear picture. Returns whether the fire stands still and more of them would show
    /// nothing new.
    fn reconstruct(
        &mut self,
        clear: &mut ClearView,
        target: &mut Target<'_>,
        shown: &Shown,
        moved: bool,
    ) -> Result<bool> {
        let new = !std::mem::replace(&mut self.clear, true);
        let moving = moved || new || !clear.shows(shown.size, shown.eye, shown.settings);
        if !moving && clear.is_done() {
            return Ok(true);
        }
        if new {
            clear.cut();
        }
        let shot = Shot {
            canvas: shown.size,
            moving,
            patient: target.patient,
            lamps: false,
        };
        let tracer = clear.begin(target.gpu, shot)?;
        if new {
            tracer.set_scene(&self.scene).context("build the camp")?;
            tracer.set_gas(target.gpu, self.smoke.stuff());
        }
        tracer.set_eye(shown.eye);
        tracer.set_settings(shown.settings);
        clear.go_on(target, &mut self.pacer, &LOOK, f64::INFINITY)?;
        Ok(false)
    }

    /// Follow some light for the film. With `hurry`, it is small while the fire moves.
    fn expose(&mut self, target: &Target<'_>, shown: &Shown, hurry: bool) -> Result<()> {
        let tracer = &mut self.tracer;
        let old = std::mem::take(&mut self.old_film) || !tracer.shows(shown.eye, shown.settings);
        // A fire that stands still gets a picture with every pixel, which becomes clearer.
        let coarse = if old && hurry { self.coarse } else { 1 };
        let size = shown.size.map(|side| side.div_ceil(coarse));
        if old || tracer.size() != size {
            tracer.resize(target.gpu, size[0], size[1], 64)?;
            tracer.set_eye(shown.eye);
            tracer.set_settings(shown.settings);
            self.pictures += 1;
            tracer.next_frame(self.pictures * PASSES);
        }
        let mut time = 0.0;
        let mut passes = 0;
        while passes < PASSES
            && tracer.passes() < ENOUGH
            && (old || target.patient || time < PICTURE[1])
        {
            time += self.pacer.pass(target.gpu, tracer)?;
            passes += 1;
        }
        if old && hurry && !target.patient {
            // As many pixels as there is time for.
            self.coarse = match time {
                time if time > PICTURE[1] => (self.coarse + 1).min(6),
                time if time < PICTURE[0] => (self.coarse - 1).max(1),
                _ => self.coarse,
            };
        }
        Ok(())
    }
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
        let (gpu, format) = (target.gpu, target.format);
        let Camera::Orbit { fov, .. } = *camera else {
            return Ok(());
        };
        let shown = Shown {
            size: [picture.width, picture.height],
            eye: Eye::from_view(camera.view(), fov),
            settings: TraceSettings {
                method: Method::Plain { aim: true },
                bounces: 6,
                ..TraceSettings::default()
            },
        };
        let moved = std::mem::take(&mut self.moved);
        self.old_film |= moved;
        let clear = if brushes.raw {
            None
        } else {
            brushes.clear.get(gpu, target.patient)?
        };
        let done = match clear {
            Some(clear) => self.reconstruct(clear, target, &shown, moved)?,
            None => true,
        };
        if done {
            // A film that has clear pictures before it doesn't have to be quick.
            let hurry = brushes.clear.view().is_none() || brushes.raw;
            self.expose(target, &shown, hurry)?;
        }
        let developer = self
            .developer
            .get_or_insert_with(|| Developer::new(gpu, format));
        match brushes.clear.view().filter(|_| !brushes.raw) {
            Some(clear) => {
                let film = done.then_some(&self.tracer);
                clear.show(target, developer, film, &LOOK, shown.size);
            }
            None => developer.encode(
                gpu,
                target.encoder,
                &self.tracer,
                &LOOK,
                target.view,
                shown.size,
            ),
        }
        Ok(())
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
