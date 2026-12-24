//! Drops that surface tension holds together.

use std::f64::consts::TAU;

use ferron_core::Rng;
use ferron_core::glam::Vec2;
use ferron_fluids::liquid::{Fill, LiquidSettings, Solid, Substance};
use ferron_fluids::{D2, D3, Dim};

use crate::common::{Particle, Run, energy, mean};

const RADIUS: f32 = 0.01;

/// Drops in a row, far from each other, whose particles start a little out of their pattern. Each
/// of them ends up with a different order inside.
pub fn row<D: Dim>(across: u32, drops: u32) -> (LiquidSettings<D>, Fill<D>) {
    let spacing = RADIUS / across as f32;
    let corner = D::vec(|_| -2.0 * RADIUS);
    let size = D::vec(|axis| 4.0 * RADIUS * if axis == 0 { drops as f32 } else { 1.0 });
    let mut settings = LiquidSettings::<D>::new(corner, size, spacing, vec![Substance::WATER]);
    settings.gravity = D::vec(|_| 0.0);
    settings.time_step = settings.good_time_step(0.1);
    let mut fill = Fill::<D>::default();
    let mut rng = Rng::new(5, 0);
    for drop in 0..drops {
        let first = fill.len();
        fill.ball(spacing, middle::<D>(drop), RADIUS, 0);
        for place in &mut fill.positions[first..] {
            *place = *place + D::vec(|_| (rng.next_f32() - 0.5) * 0.3 * spacing);
        }
    }
    (settings, fill)
}

fn middle<D: Dim>(drop: u32) -> D::Vec {
    D::vec(|axis| {
        if axis == 0 {
            4.0 * RADIUS * drop as f32
        } else {
            0.0
        }
    })
}

/// How much longer a drop is along x than along y: the logarithm of the ratio of its squared widths.
fn lean(state: &[Particle]) -> f64 {
    let spread = |axis: usize| {
        let middle = mean(state.iter().map(|p| p.position[axis]));
        mean(
            state
                .iter()
                .map(|p| libm::pow(p.position[axis] - middle, 2.0)),
        )
    };
    libm::log(spread(0) / spread(1))
}

/// Stretch drops and let them swing back and forth. Returns the tension that follows from the
/// period of each, for a real one of 1.
fn wobble<D: Dim>(across: u32, drops: u32) -> Vec<f64> {
    let (settings, mut fill) = row::<D>(across, drops);
    let water = settings.liquids[0];
    let radius = f64::from(RADIUS);
    let pull = f64::from(water.tension) / (f64::from(water.density) * radius * radius * radius);
    // Lamb (1932), article 275, and for a cylinder Rayleigh (1879).
    let rate = libm::sqrt(pull * if D::AXES == 2 { 6.0 } else { 8.0 });
    let exact = TAU / rate;

    // As thick as oil, they come to rest first.
    let mut calm = settings.clone();
    calm.liquids[0].viscosity = 0.3;
    let mut run = Run::new(calm, &fill, &[]);
    run.pass(0.5 * exact);
    let state = run.state();
    println!(
        "{}D: energy at rest {:.1e} of that of the wobble",
        D::AXES,
        energy(&state) / (0.25 * libm::pow(0.1 * radius * rate, 2.0))
    );
    let each = fill.len() / drops as usize;
    for (number, particle) in state.iter().enumerate() {
        let place = D::vec(|axis| particle.position[axis] as f32);
        let arm = place - middle::<D>((number / each) as u32);
        fill.positions[number] = place;
        fill.velocities[number] = D::vec(|axis| {
            let stretch = match (axis, D::AXES) {
                (0, _) => 1.0,
                (_, 2) => -1.0,
                _ => -0.5,
            };
            arm[axis] * stretch * 0.1 * rate as f32
        });
    }

    let mut run = Run::new(settings, &fill, &[]);
    let time_step = f64::from(run.liquid.settings().time_step);
    let at_once = libm::ceil(exact / 40.0 / time_step) as u32;
    let mut leans = vec![vec![]; drops as usize];
    for _ in 0..90 {
        for (leans, drop) in leans.iter_mut().zip(run.state().chunks(each)) {
            leans.push(lean(drop));
        }
        run.step(at_once);
    }
    leans
        .iter()
        .map(|leans| {
            // Halfway through the first period, and once more a whole period later.
            let turns: Vec<f64> = leans
                .windows(2)
                .enumerate()
                .skip(5)
                .filter(|(_, pair)| pair[0] * pair[1] < 0.0)
                .map(|(i, pair)| i as f64 + pair[0] / (pair[0] - pair[1]))
                .collect();
            let period = turns.get(2).map_or(f64::NAN, |last| last - turns[0]);
            libm::pow(exact / (period * f64::from(at_once) * time_step), 2.0)
        })
        .collect()
}

/// The mean over several drops and how far they are from it.
fn spread(tensions: &[f64]) -> (f64, f64) {
    let middle = mean(tensions.iter().copied());
    let off = mean(tensions.iter().map(|t| (t - middle) * (t - middle)));
    (middle, libm::sqrt(off))
}

fn drops<D: Dim>(across: u32, drops: u32) -> f64 {
    let (tension, off) = spread(&wobble::<D>(across, drops));
    println!(
        "{}D, {across} particles in a radius: tension {tension:.2} +- {off:.2} of the real one",
        D::AXES
    );
    tension
}

/// Which order the particles of a drop have changes its pace by several percent, so this needs a few
/// of them.
#[test]
fn drops_wobble_at_the_right_pace() {
    let tension = drops::<D2>(10, 6);
    assert!((tension - 1.0).abs() < 0.35, "{tension}");
}

#[test]
#[ignore = "makes a table for docs/design.md"]
fn table_of_drops() {
    for across in [10, 16, 24] {
        drops::<D2>(across, 8);
    }
    for across in [10, 16] {
        drops::<D3>(across, 4);
    }
}

/// A puddle on a flat floor without gravity is a part of a circle. Its height and area say at which
/// angle it meets the floor.
fn puddle(degrees: f64) -> f64 {
    let spacing = 0.001_f32;
    let liquid = Substance {
        viscosity: 0.02,
        ..Substance::WATER
    };
    let corner = Vec2::new(-0.03, 0.0);
    let size = Vec2::new(0.06, 0.03);
    let mut settings = LiquidSettings::<D2>::new(corner, size, spacing, vec![liquid]);
    settings.gravity = Vec2::ZERO;
    settings.time_step = settings.good_time_step(0.1);
    let mut fill = Fill::<D2>::default();
    fill.block(spacing, Vec2::new(-0.012, 0.0), Vec2::new(0.024, 0.012), 0);
    let mut floor = Fill::<D2>::default();
    floor.block(
        spacing,
        Vec2::new(-0.03, -spacing),
        Vec2::new(0.06, spacing),
        0,
    );
    let mut floor = Solid::<D2>::new(floor.positions);
    floor.contact_angle = degrees.to_radians() as f32;
    let mut run = Run::new(settings, &fill, &[floor]);
    run.pass(0.3);
    let state = run.state();
    let area = state.len() as f64 * f64::from(spacing) * f64::from(spacing);
    let height = mean(state.iter().map(|p| p.position[1]));
    // How high the middle of such a part is.
    let middle = |angle: f64| {
        let (sin, cos) = libm::sincos(angle);
        let part = angle - sin * cos;
        libm::sqrt(area / part) * (2.0 * sin * sin * sin / (3.0 * part) - cos)
    };
    let (mut low, mut high) = (0.05_f64, 3.1_f64);
    for _ in 0..40 {
        let half = 0.5 * (low + high);
        if middle(half) < height {
            low = half;
        } else {
            high = half;
        }
    }
    println!(
        "asked for {degrees} degrees, got {:.0}, energy {:.1e}",
        low.to_degrees(),
        energy(&state)
    );
    low.to_degrees()
}

#[test]
fn a_puddle_meets_the_floor_at_the_contact_angle() {
    for degrees in [60.0, 90.0, 120.0] {
        let angle = puddle(degrees);
        assert!((angle - degrees).abs() < 20.0, "{degrees}: {angle}");
    }
}

#[test]
#[ignore = "makes a table for docs/design.md"]
fn table_of_angles() {
    for degrees in [30.0, 45.0, 60.0, 75.0, 90.0, 105.0, 120.0, 135.0, 150.0] {
        puddle(degrees);
    }
}
