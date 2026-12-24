//! Thick and thin liquids between plates, down a slope and in eddies.

use std::f64::consts::{PI, TAU};

use ferron_core::glam::Vec2;
use ferron_fluids::liquid::{Fill, LiquidSettings, Solid, Substance};
use ferron_fluids::{D2, D3, Dim};

use crate::common::{PLAIN, Run, energy, mean};

/// The speed at `height` between plates `gap` apart, `time` after a pull of `gravity` along them
/// sets in.
fn between_plates(gravity: f64, viscosity: f64, gap: f64, height: f64, time: f64) -> f64 {
    let mut speed = gravity / (2.0 * viscosity) * height * (gap - height);
    for k in (1..40).step_by(2) {
        let k = f64::from(k) * PI / gap;
        speed -= 4.0 * gravity / (viscosity * gap * k * k * k)
            * libm::sin(k * height)
            * libm::exp(-k * k * viscosity * time);
    }
    speed
}

/// Pull a liquid along two plates, or along one with an open surface, and compare its speeds with
/// the formula. The error is the root of the mean square, as a part of the highest speed. `weight` is
/// the gravity across the plate that keeps an open surface flat. `step` is how far the liquid goes
/// in one, in distances between particles.
fn plates<D: Dim>(across: u32, weight: Option<f32>, step: f64) -> f64 {
    let open = weight.is_some();
    let gap = 0.1_f32;
    let spacing = gap / across as f32;
    let viscosity = 0.002_f64;
    let speed = 0.05_f64;
    // An open surface is the middle of a gap twice as wide.
    let wide = f64::from(gap) * if open { 2.0 } else { 1.0 };
    let gravity = 8.0 * viscosity * speed / (wide * wide);
    let long = 8.0 * spacing;
    let corner = D::vec(|_| 0.0);
    let layer = |height: f32| D::vec(|axis| if axis == 1 { height } else { long });
    let at = |height: f32| D::vec(|axis| if axis == 1 { height } else { 0.0 });
    let liquid = Substance {
        viscosity: (viscosity * 1000.0) as f32,
        ..PLAIN
    };
    let mut settings = LiquidSettings::<D>::new(corner, layer(1.2 * gap), spacing, vec![liquid]);
    settings.wrap = D::per_axis(|axis| axis != 1);
    settings.time_step = (step * f64::from(spacing) / speed) as f32;
    settings.gravity = D::vec(|axis| match axis {
        0 => gravity as f32,
        1 => -weight.unwrap_or(0.0),
        _ => 0.0,
    });
    let mut fill = Fill::<D>::default();
    fill.block(spacing, corner, layer(gap), 0);
    let mut plates = Fill::<D>::default();
    plates.block(spacing, at(-spacing), layer(spacing), 0);
    if !open {
        plates.block(spacing, at(gap), layer(spacing), 0);
    }
    let thick = settings.thick();
    let time_step = f64::from(settings.time_step);
    let mut run = Run::new(settings, &fill, &[Solid::new(plates.positions)]);
    let steps = libm::round(wide * wide / (PI * PI * viscosity) * 1.5 / time_step);
    run.pass(steps * time_step);
    let formula = |height| between_plates(gravity, viscosity, wide, height, steps * time_step);
    let peak = formula(wide / 2.0);
    let errors = run
        .state()
        .iter()
        .map(|p| libm::pow((p.velocity[0] - formula(p.position[1])) / peak, 2.0))
        .collect::<Vec<_>>();
    let error = libm::sqrt(mean(errors));
    println!(
        "{}D, {across} particles across, {}, {} viscosity: off by {:.1}%",
        D::AXES,
        weight.map_or("two plates".into(), |g| format!("open, held by {g} m/s^2")),
        if thick { "implicit" } else { "explicit" },
        100.0 * error
    );
    error
}

#[test]
fn liquid_between_plates_flows_like_the_formula() {
    for (across, step) in [(10, 0.01), (10, 0.2), (20, 0.2)] {
        let error = plates::<D2>(across, None, step);
        assert!(error < 0.05, "{across}, {step}: {error}");
    }
    let error = plates::<D3>(10, None, 0.2);
    assert!(error < 0.07, "3D: {error}");
}

#[test]
#[ignore = "makes a table for docs/design.md"]
fn table_of_plates() {
    for across in [10, 20, 40] {
        plates::<D2>(across, None, 0.2);
        for weight in [0.25, 1.0, 4.0] {
            plates::<D2>(across, Some(weight), 0.05);
        }
    }
    for across in [10, 20] {
        plates::<D3>(across, None, 0.2);
    }
}

#[test]
fn liquid_runs_down_a_slope_like_the_formula() {
    // A wave on the surface must not get far in a step.
    let error = plates::<D2>(10, Some(0.25), 0.05);
    assert!(error < 0.05, "{error}");
}

/// Eddies that turn against each other in a space that wraps around, for which there is an exact
/// solution (Taylor and Green 1937). Returns the root of the mean square error of the velocities
/// when they should be half as fast, as a part of what they are then.
fn eddies(across: u32, step: f32) -> f64 {
    let spacing = 1.0 / across as f32;
    // A Reynolds number of 100.
    let viscosity = 0.01;
    let mut settings = LiquidSettings::<D2>::new(
        Vec2::ZERO,
        Vec2::ONE,
        spacing,
        vec![Substance {
            viscosity: viscosity * 1000.0,
            ..PLAIN
        }],
    );
    settings.wrap = D2::per_axis(|_| true);
    settings.gravity = Vec2::ZERO;
    settings.time_step = step * settings.good_time_step(1.0);
    let flow = |x: f64, y: f64| {
        let (sin_x, cos_x) = libm::sincos(TAU * x);
        let (sin_y, cos_y) = libm::sincos(TAU * y);
        [-cos_x * sin_y, sin_x * cos_y]
    };
    let mut fill = Fill::<D2>::default();
    fill.block(spacing, Vec2::ZERO, Vec2::ONE, 0);
    for (place, velocity) in fill.positions.iter().zip(&mut fill.velocities) {
        let [u, v] = flow(f64::from(place.x), f64::from(place.y));
        *velocity = Vec2::new(u as f32, v as f32);
    }
    let decay = 2.0 * TAU * TAU * f64::from(viscosity);
    let time_step = f64::from(settings.time_step);
    let steps = libm::round(libm::log(2.0) / decay / time_step);
    let mut run = Run::new(settings, &fill, &[]);
    run.pass(steps * time_step);
    let left = libm::exp(-decay * steps * time_step);
    let state = run.state();
    let errors = state.iter().map(|p| {
        let [u, v] = flow(p.position[0], p.position[1]);
        let off = [p.velocity[0] / left - u, p.velocity[1] / left - v];
        2.0 * (off[0] * off[0] + off[1] * off[1])
    });
    let error = libm::sqrt(mean(errors));
    println!(
        "eddies in a box {across} particles wide, step {step}: {:.3} of the speed left instead of \
         {left:.3}, off by {:.1}%",
        libm::sqrt(4.0 * energy(&state)),
        100.0 * error
    );
    error
}

#[test]
fn eddies_get_more_exact_with_smaller_particles_and_steps() {
    let [coarse, fine] = [12, 24].map(|across| eddies(across, 1.0));
    assert!(fine < 0.45 && fine < 0.8 * coarse, "{coarse}, {fine}");
}

#[test]
#[ignore = "makes a table for docs/design.md"]
fn table_of_eddies() {
    for (across, step) in [
        (24, 1.0),
        (24, 0.5),
        (48, 1.0),
        (48, 0.5),
        (96, 1.0),
        (96, 0.5),
        (48, 1.5),
        (96, 1.5),
        (48, 2.0),
        (96, 2.0),
    ] {
        eddies(across, step);
    }
}
