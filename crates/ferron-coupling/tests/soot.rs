//! Hot smoke loses as much heat as light takes away.

#![cfg(feature = "light")]

use ferron_core::glam::Vec3;
use ferron_core::{D3, Dim};
use ferron_coupling::Soot;
use ferron_fluids::smoke::{Border, Smoke, SmokeSettings};
use ferron_gpu::GpuContext;
use ferron_photons::volume::Tracer;
use ferron_photons::volume::scene::{Eye, Scene, Sky};

const CELLS: u32 = 8;
const CELL: f32 = 0.05;
/// In kilograms for each cubic metre.
const DENSITY: f32 = 1.2;
const KELVIN: f64 = 293.0;

/// Even smoke of 1 and this heat. With `thin`, hot air may leave.
fn smoke(gpu: &GpuContext, soot: Soot, heat: f32, time_step: f32, thin: bool) -> Smoke<D3> {
    let mut settings = SmokeSettings::<D3>::new([CELLS; 3], CELL, time_step);
    settings.density = DENSITY;
    settings.smoke_glow = soot.glow(DENSITY);
    settings.thin = thin;
    if thin {
        settings.sides[1][1] = Border::Open;
    }
    Smoke::new(gpu, settings, 0, |_| (D3::vec(|_| 0.0), [1.0, heat, 0.0])).expect("fine settings")
}

/// How bright the smoke is through the middle of its box.
fn light(gpu: &GpuContext, soot: Soot, smoke: &Smoke<D3>) -> f64 {
    let half = 0.5 * CELL * CELLS as f32;
    let mut tracer = Tracer::new(gpu, 8, 8, 64).expect("fits the limits");
    let scene = Scene {
        things: vec![soot.thing(smoke.settings(), Vec3::splat(-half), 1.0)],
        sky: Sky::Even(0.0),
        ..Default::default()
    };
    tracer.set_scene(&scene).expect("a scene that can be drawn");
    // Almost without perspective.
    tracer.set_eye(Eye::looking(Vec3::new(0.0, 0.0, 40.0), Vec3::ZERO, 0.002));
    tracer.set_gas(gpu, smoke.stuff());
    for _ in 0..4 {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        tracer.encode(gpu, &mut encoder);
        gpu.queue.submit(Some(encoder.finish()));
    }
    let film = tracer.read(gpu).expect("reads the film");
    film.iter().map(|xyz| f64::from(xyz[1])).sum::<f64>() / film.len() as f64
}

/// What the picture says about how well the smoke absorbs, and so glows, gives the heat that a
/// cubic metre sends out in a second. That has to be what the smoke loses.
#[test]
fn the_heat_that_is_lost_is_the_light_that_is_seen() {
    let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
    let way = f64::from(CELL * CELLS as f32);
    for (soot, kelvin, thin) in [
        (
            Soot {
                thickness: 1.5,
                white: 0.0,
            },
            1800.0,
            false,
        ),
        (
            Soot {
                thickness: 1.5,
                white: 0.0,
            },
            1300.0,
            true,
        ),
        // So little that light is scattered once at most.
        (
            Soot {
                thickness: 0.04,
                white: 0.4,
            },
            2200.0,
            false,
        ),
    ] {
        let heat = (kelvin / KELVIN - 1.0) as f32;
        let time_step = 1e-4;
        let mut smoke = smoke(&gpu, soot, heat, time_step, thin);
        // Nothing gets through this much smoke, so it is a black body with the same temperature.
        let black = Soot {
            thickness: 1e4,
            white: 0.0,
        };
        let part = light(&gpu, soot, &smoke) / light(&gpu, black, &smoke);
        let absorbs = -libm::log(1.0 - part) / way;
        let fourth = |t: f64| t * t * t * t;
        let sends = 4.0 * absorbs * 5.670_374_419e-8 * (fourth(kelvin) - fourth(KELVIN));

        let steps = 20;
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        smoke.encode(&mut encoder, steps);
        gpu.queue.submit(Some(encoder.finish()));
        let middle = (CELLS / 2 * (CELLS * CELLS + CELLS + 1)) as usize;
        let after = smoke.read_stuff(&gpu).expect("the device works")[middle][1];
        let lost = f64::from(heat - after) * KELVIN;
        let air = f64::from(DENSITY) / if thin { kelvin / KELVIN } else { 1.0 };
        let time = f64::from(steps) * f64::from(time_step);
        let loses = lost * 1006.0 * air / time;
        println!(
            "{kelvin} K, thin: {thin}: light takes {:.2} kW from a cubic metre, and the smoke \
             loses {:.2} kW ({lost:.2} K)",
            sends / 1e3,
            loses / 1e3
        );
        assert!((loses / sends - 1.0).abs() < 0.02);
    }
}
