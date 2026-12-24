//! Liquid that comes and goes, and a hand that moves it.

use ferron_core::glam::Vec2;
use ferron_fluids::D2;
use ferron_fluids::liquid::{Drain, Fill, Hand, LiquidSettings, PARKED, Solid, Tap};

use crate::common::{PLAIN, Run, mean};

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

/// Without gravity or anything else, a hand that sweeps through liquid drags it along, and one that
/// pulls gathers it.
#[test]
fn a_hand_moves_the_liquid() {
    let spacing = 0.02_f32;
    let (corner, size) = (Vec2::ZERO, Vec2::new(1.0, 1.0));
    let mut settings = LiquidSettings::<D2>::new(corner, size, spacing, vec![PLAIN]);
    settings.gravity = Vec2::ZERO;
    let still = Hand {
        at: Vec2::new(0.5, 0.5),
        along: Vec2::ZERO,
        velocity: Vec2::ZERO,
        radius: 0.2,
        grip: 0.0,
        pull: 0.0,
    };
    let mut fill = Fill::<D2>::default();
    fill.block(spacing, Vec2::new(0.4, 0.4), Vec2::new(0.2, 0.2), 0);
    let mut end = |hand| {
        settings.hand = Some(hand);
        let mut run = Run::new(settings.clone(), &fill, &[]);
        run.pass(0.1);
        run.state()
    };

    let dragged = end(Hand {
        velocity: Vec2::new(0.4, 0.0),
        grip: 50.0,
        ..still
    });
    let speed = mean(dragged.iter().map(|p| p.velocity[0]));
    println!("a hand at 0.4 m/s takes the liquid along at {speed:.3} m/s");
    assert!((0.3..0.41).contains(&speed), "{speed}");

    // It has no room to come closer, but what is pushed away goes.
    let wide = |state: &[crate::common::Particle]| {
        mean(state.iter().map(|p| {
            let [x, y, _] = p.position;
            libm::hypot(x - 0.5, y - 0.5)
        }))
    };
    let [pulled, left, pushed] = [20.0, 0.0, -20.0].map(|pull| wide(&end(Hand { pull, ..still })));
    println!(
        "{pulled:.4} m from the hand if it pulls, {left:.4} m if not, {pushed:.4} m if it pushes"
    );
    assert!(
        pulled < left && left < 0.8 * pushed,
        "{pulled}, {left}, {pushed}"
    );
    assert!(pulled > 0.9 * left, "the liquid got denser");
}
