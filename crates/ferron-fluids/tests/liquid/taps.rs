//! Liquid that comes and goes.

use ferron_core::glam::Vec2;
use ferron_fluids::D2;
use ferron_fluids::liquid::{Drain, Fill, LiquidSettings, PARKED, Solid, Tap};

use crate::common::{PLAIN, Run};

#[test]
fn a_tap_lets_in_what_it_says_and_a_drain_takes_it_away() {
    let spacing = 0.02_f32;
    let (corner, size) = (Vec2::ZERO, Vec2::new(0.6, 0.6));
    let mut settings = LiquidSettings::<D2>::new(corner, size, spacing, vec![PLAIN]);
    settings.taps = vec![Tap {
        at: Vec2::new(0.1, 0.5),
        velocity: Vec2::new(1.0, 0.0),
        radius: 0.05,
        kind: 0,
    }];
    let mut fill = Fill::<D2>::default();
    for _ in 0..1000 {
        fill.push(Vec2::ZERO, PARKED);
    }
    let tank = Solid::tank(corner, size, spacing);
    let mut run = Run::new(settings.clone(), &fill, &[tank]);
    let volume = f64::from(settings.particle_volume());
    run.pass(0.5);
    let wet = run.wet().len();
    let flow = wet as f64 * volume / 0.5;
    println!("{wet} particles, {flow:.4} m^2/s, the opening lets in 0.1");
    assert!((flow / 0.1 - 1.0).abs() < 0.05, "{flow}");

    // Without the tap, and with a drain at the bottom.
    settings.taps.clear();
    settings.drains = vec![Drain {
        lower: Vec2::ZERO,
        size: Vec2::new(0.6, 0.06),
    }];
    run.liquid
        .set_settings(settings.clone())
        .expect("the settings are fine");
    run.pass(1.0);
    let left = run.wet().len();
    println!("{left} particles left");
    assert!(left < 5, "{left}");
    assert_eq!(run.state().len(), 1000);

    // Both at once keep running for ever.
    settings.taps = vec![Tap {
        at: Vec2::new(0.1, 0.5),
        velocity: Vec2::new(1.0, 0.0),
        radius: 0.05,
        kind: 0,
    }];
    run.liquid
        .set_settings(settings)
        .expect("the settings are fine");
    run.pass(1.0);
    let first = run.wet().len();
    run.pass(0.5);
    let then = run.wet().len();
    println!("{first} particles on their way, and {then} later");
    assert!(first > 50 && then.abs_diff(first) < 50, "{first}, {then}");
}
