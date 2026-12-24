//! What has to stay the same whatever a liquid does.

use ferron_core::Rng;
use ferron_fluids::liquid::{Fill, LiquidSettings, Pressure, Solid, Substance};
use ferron_fluids::{D2, D3, Dim};

use crate::common::{Particle, Run, energy};

/// The sum of the velocities, and that of how much they turn around the origin.
fn momentum(state: &[Particle], density: impl Fn(&Particle) -> f64) -> ([f64; 3], [f64; 3]) {
    let (mut straight, mut turning) = ([0.0; 3], [0.0; 3]);
    for particle in state {
        let ([x, y, z], [u, v, w]) = (particle.position, particle.velocity);
        let mass = density(particle);
        for (sum, part) in straight.iter_mut().zip([u, v, w]) {
            *sum += mass * part;
        }
        for (sum, part) in turning
            .iter_mut()
            .zip([y * w - z * v, z * u - x * w, x * v - y * u])
        {
            *sum += mass * part;
        }
    }
    (straight, turning)
}

/// Two drops of different liquids that hit each other off centre, far from anything else.
fn collision<D: Dim>(pressure: Pressure) -> (LiquidSettings<D>, Fill<D>) {
    let spacing = 0.002;
    let radius = 0.012;
    let corner = D::vec(|_| -0.04);
    let space = D::vec(|_| 0.08);
    let mut settings = LiquidSettings::<D>::new(
        corner,
        space,
        spacing,
        vec![Substance::WATER, Substance::OIL],
    );
    settings.gravity = D::vec(|_| 0.0);
    settings.time_step = settings.good_time_step(1.0);
    settings.pressure = pressure;
    let mut fill = Fill::<D>::default();
    let side = |sign: f32| D::vec(|axis| [0.015, 0.004, 0.002][axis] * sign);
    fill.ball(spacing, side(-1.0), radius, 0);
    let first = fill.len();
    fill.ball(spacing, side(1.0), radius, 1);
    fill.moving(0, D::vec(|axis| if axis == 0 { 0.5 } else { 0.0 }));
    fill.moving(first, D::vec(|axis| if axis == 0 { -0.7 } else { 0.1 }));
    // Out of the pattern, so that no errors cancel out.
    let mut rng = Rng::new(3, 0);
    for place in &mut fill.positions {
        *place = *place + D::vec(|_| (rng.next_f32() - 0.5) * 0.2 * spacing);
    }
    (settings, fill)
}

fn keeps_momentum<D: Dim>() {
    let (settings, fill) = collision::<D>(Pressure::DivergenceFree {
        tolerance: 1e-4,
        most: 30,
    });
    let liquids = settings.liquids.clone();
    let density = |p: &Particle| f64::from(liquids[p.kind as usize].density);
    let mut run = Run::new(settings, &fill, &[]);
    let before = run.state();
    let (start, start_turn) = momentum(&before, density);
    // The momentum of each drop is the scale for errors.
    let scale: f64 = before
        .iter()
        .map(|p| density(p) * p.velocity[0].abs())
        .sum();
    run.pass(0.03);
    let after = run.state();
    let (end, end_turn) = momentum(&after, density);
    let off = |a: [f64; 3], b: [f64; 3]| {
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
    };
    let straight = off(start, end) / scale;
    let turning = off(start_turn, end_turn) / (scale * 0.012);
    let lost = 1.0 - energy(&after) / energy(&before);
    println!(
        "{}D: momentum off by {straight:.1e}, turning by {turning:.1e}, {:.0}% of the energy lost",
        D::AXES,
        100.0 * lost
    );
    assert!(straight < 1e-5, "{straight}");
    assert!(turning < 5e-3, "{turning}");
    assert!((0.0..0.9).contains(&lost), "{lost}");
}

#[test]
fn drops_that_collide_keep_their_momentum() {
    keeps_momentum::<D2>();
    keeps_momentum::<D3>();
}

fn bits(state: &[Particle]) -> Vec<u64> {
    state
        .iter()
        .flat_map(|p| p.position.iter().chain(&p.velocity).chain([&p.pressure]))
        .map(|x| x.to_bits())
        .collect()
}

/// The same start gives the same bits, however the steps are divided into submissions.
#[test]
fn every_run_is_the_same() {
    for pressure in [
        Pressure::DivergenceFree {
            tolerance: 1e-4,
            most: 10,
        },
        Pressure::PositionBased { rounds: 3 },
    ] {
        let (settings, fill) = collision::<D3>(pressure);
        let corner = settings.lower;
        let tank = Solid::tank(corner, settings.size, settings.spacing);
        let runs = [&[20][..], &[20], &[7, 1, 12]].map(|parts| {
            let mut run = Run::new(settings.clone(), &fill, std::slice::from_ref(&tank));
            for steps in parts {
                run.step(*steps);
            }
            bits(&run.state())
        });
        assert!(
            runs[0] == runs[1],
            "{pressure:?}: a second run is different"
        );
        assert!(runs[0] == runs[2], "{pressure:?}: submissions matter");
    }
}
