//! How well different ways of moving between particles and grid follow known motions, on the
//! processor. `make materials-accuracy` runs it.

use std::f64::consts::{PI, TAU};

use ferron_core::{D2, Rng};
use ferron_materials::glam::{DMat3, DVec3};
use ferron_materials::plain::{Plain, Transfer};
use ferron_materials::{Contact, Law, Material, MatterSettings, Obstacle, Piece, Shape, Start};

const WAYS: [(&str, Transfer); 5] = [
    ("smooth", Transfer::Smooth),
    ("ASFLIP, 0.95", Transfer::Lively(0.95)),
    ("ASFLIP, 0.995", Transfer::Lively(0.995)),
    ("compact", Transfer::Compact),
    ("cell centres", Transfer::Centres),
];

const YOUNG: f32 = 1.0e5;
const POISSON: f32 = 0.3;
const DENSITY: f32 = 1000.0;

fn rubber() -> Material {
    Material {
        density: DENSITY,
        law: Law::Elastic {
            stiffness: YOUNG,
            squeeze: POISSON,
            breaks_at: f32::INFINITY,
        },
    }
}

fn settings(transfer: Transfer, cell: f32, cells: [u32; 2], walls: bool) -> MatterSettings<D2> {
    let materials = vec![rubber()];
    MatterSettings {
        lower: [0.0; 2].into(),
        cell,
        cells,
        walls: [walls.then_some([Contact::SLIPPERY; 2]); 2],
        gravity: [0.0; 2].into(),
        // Cell centres are not stable with the steps that the others can take.
        time_step: if transfer == Transfer::Centres {
            0.3
        } else {
            0.8
        } * MatterSettings::<D2>::longest_time_step(&materials, cell),
        materials,
    }
}

fn piece(lower: [f32; 2], upper: [f32; 2], cell: f32) -> Piece<D2> {
    Piece {
        material: 0,
        lower: lower.into(),
        upper: upper.into(),
        spacing: cell / 2.0,
        velocity: [0.0; 2].into(),
        jitter: 0.0,
    }
}

/// Where a curve crosses 0 on its way up or down.
fn crossings(curve: &[(f64, f64)]) -> Vec<f64> {
    curve
        .windows(2)
        .filter(|pair| (pair[0].1 > 0.0) != (pair[1].1 > 0.0))
        .map(|pair| {
            let [(t, a), (u, b)] = [pair[0], pair[1]];
            t + (u - t) * a / (a - b)
        })
        .collect()
}

/// A standing pressure wave. Returns the error of its period, and how much of its energy is left
/// after ten periods.
fn wave(transfer: Transfer, cells_in_wave: u32) -> (f64, f64) {
    let cell = 1.0 / cells_in_wave as f32;
    let settings = settings(transfer, cell, [cells_in_wave, 8], false);
    let mut start = Start::default();
    let all = piece([0.0; 2], [1.0, 8.0 * cell], cell);
    start.fill(&all, &mut Rng::new(1, 0), |_| true);
    let mut matter = Plain::new(&settings, &start, transfer).expect("the settings make sense");
    for grain in &mut matter.grains {
        grain.velocity.x = 1.0e-3 * libm::sin(TAU * grain.place.x);
        grain.rate.x_axis.x = 1.0e-3 * TAU * libm::cos(TAU * grain.place.x);
    }
    let shapes: Vec<f64> = matter
        .grains
        .iter()
        .map(|grain| libm::sin(TAU * grain.place.x))
        .collect();
    let speed = f64::from(rubber().wave_speed());
    let step = f64::from(settings.time_step);
    let steps = (10.0 / speed / step) as usize;
    let first = matter.totals();
    let mut curve = vec![];
    for i in 0..steps {
        let sum: f64 = matter
            .grains
            .iter()
            .zip(&shapes)
            .map(|(grain, shape)| grain.velocity.x * shape)
            .sum();
        // Leapfrog: velocities are half a step behind.
        curve.push((i as f64 * step, sum));
        matter.step();
    }
    let last = matter.totals();
    let zeros = crossings(&curve);
    let period = 2.0 * (zeros[zeros.len() - 1] - zeros[0]) / (zeros.len() - 1) as f64;
    let left = (last.motion + last.strain) / (first.motion + first.strain);
    (period * speed - 1.0, left)
}

/// A bar that is held at one end and bends under its weight. Returns the error of its period and
/// of its mean deflection, and how much of the swing is left after three periods.
fn beam(transfer: Transfer, cells_across: u32) -> (f64, f64, f64) {
    let (long, thick) = (0.3_f32, 0.05_f32);
    let cell = thick / cells_across as f32;
    let held = 4.0 * thick;
    let across = |width: f32| (width / cell).round() as u32;
    let mut settings = settings(
        transfer,
        cell,
        [across(held + long + 0.05), across(0.4)],
        true,
    );
    settings.gravity.y = -0.1;
    let mut start = Start::default();
    let bar = piece([held, 0.2], [held + long, 0.2 + thick], cell);
    // The part in the clamp is made of the same.
    let bar = Piece {
        lower: [held - 2.0 * thick, 0.2].into(),
        ..bar
    };
    start.fill(&bar, &mut Rng::new(1, 0), |_| true);
    let mut matter = Plain::new(&settings, &start, transfer).expect("the settings make sense");
    let half = 0.5 * held;
    let clamp = Shape::Block {
        half: [half, 0.15].into(),
    };
    matter.set_obstacles(&[Obstacle::resting(
        clamp,
        [half + 0.01 * cell, 0.2 + 0.5 * thick].into(),
        Contact::Stick,
    )]);
    let tip: Vec<usize> = (0..start.len())
        .filter(|i| start.positions[*i].x > held + long - cell)
        .collect();
    let height = |matter: &Plain<D2>| {
        tip.iter().map(|i| matter.grains[*i].place.y).sum::<f64>() / tip.len() as f64
    };
    // Euler and Bernoulli's bar, stiffer because it can't get wider when it is squeezed.
    let ratio = f64::from(POISSON);
    let modulus = f64::from(YOUNG) / (1.0 - ratio * ratio);
    let (long, thick) = (f64::from(long), f64::from(thick));
    let mass = f64::from(DENSITY) * thick;
    let bends = modulus * thick * thick * thick / 12.0;
    let slow = 3.516_015 / (long * long) * libm::sqrt(bends / mass);
    let sag = mass * 0.1 * libm::pow(long, 4.0) / (8.0 * bends);
    // It also shears, which matters when it isn't very thin (Timoshenko). The parts of the period
    // add up as squares, by Dunkerley's rule, with a little more for the turning of the ends.
    let shears = 5.0 / 6.0 * f64::from(YOUNG) / (2.0 * (1.0 + ratio)) * thick;
    let sag = sag + mass * 0.1 * long * long / (2.0 * shears);
    let shaking = 0.25 * TAU / long * libm::sqrt(shears / mass);
    let turning = 4.65 * thick * thick / (12.0 * long * long);
    let known = slow / libm::sqrt(1.0 + slow * slow / (shaking * shaking) + turning);
    let step = f64::from(settings.time_step);
    let rest = height(&matter);
    let mut curve = vec![];
    for i in 0..(2.3 * TAU / known / step) as usize {
        curve.push((i as f64 * step, height(&matter) - rest));
        matter.step();
    }
    // Speeds are easier to follow than places, because they swing around 0.
    let speeds: Vec<(f64, f64)> = curve
        .windows(9)
        .map(|w| {
            (
                0.5 * (w[0].0 + w[8].0),
                (w[8].1 - w[0].1) / (w[8].0 - w[0].0),
            )
        })
        .collect();
    let mut turns = crossings(&speeds);
    // Only the slow swing counts, not the small ones on top.
    let mut kept = vec![0.0];
    for turn in turns.drain(..) {
        if turn - kept[kept.len() - 1] > 0.3 * TAU / known {
            kept.push(turn);
        }
    }
    let at = |time: f64| curve[((time / step) as usize).min(curve.len() - 1)].1;
    let count = kept.len() - 1;
    let period = 2.0 * kept[count] / count as f64;
    let swings: Vec<f64> = kept
        .windows(2)
        .map(|pair| (at(pair[1]) - at(pair[0])).abs())
        .collect();
    let mean = 0.5 * (at(kept[1]) + at(kept[2]));
    let last = swings[swings.len().min(6) - 1] / swings[0];
    (period * known / TAU - 1.0, -mean / sag - 1.0, last)
}

/// A free square that spins ten times. Returns how much of its energy and of its angular momentum
/// is left.
fn spin(transfer: Transfer) -> (f64, f64) {
    let cell = 1.0 / 32.0;
    let settings = settings(transfer, cell, [32, 32], true);
    let mut start = Start::default();
    let square = piece([0.3; 2], [0.7; 2], cell);
    start.fill(&square, &mut Rng::new(1, 0), |_| true);
    let mut matter = Plain::new(&settings, &start, transfer).expect("the settings make sense");
    // So slow that it hardly stretches.
    let rate = 1.0;
    let middle = DVec3::new(0.5, 0.5, 0.0);
    for grain in &mut matter.grains {
        grain.velocity = DVec3::Z.cross(grain.place - middle) * rate;
        grain.rate = DMat3::from_cols(DVec3::Y, -DVec3::X, DVec3::ZERO) * rate;
    }
    let first = matter.totals();
    for _ in 0..(TAU / rate / f64::from(settings.time_step)) as usize {
        matter.step();
    }
    let last = matter.totals();
    (last.motion / first.motion, last.spin.z / first.spin.z)
}

fn main() {
    let percent = |value: f64| format!("{:+.2}%", value * 100.0);
    println!("A standing pressure wave: its period, and the energy left after ten.\n");
    println!("| | Cells in a wave | Period | Energy left |\n| --- | --- | --- | --- |");
    std::thread::scope(|scope| {
        let waves: Vec<_> = WAYS
            .iter()
            .flat_map(|way| [16, 32, 64].map(|cells| (way, cells)))
            .map(|((name, way), cells)| (name, cells, scope.spawn(move || wave(*way, cells))))
            .collect();
        let beams: Vec<_> = WAYS
            .iter()
            .flat_map(|way| [2, 4, 8].map(|cells| (way, cells)))
            .map(|((name, way), cells)| (name, cells, scope.spawn(move || beam(*way, cells))))
            .collect();
        let spins: Vec<_> = WAYS
            .iter()
            .map(|(name, way)| (name, scope.spawn(move || spin(*way))))
            .collect();
        for (name, cells, wave) in waves {
            let (period, left) = wave.join().expect("no panic");
            println!(
                "| {name} | {cells} | {} | {:.1}% |",
                percent(period),
                left * 100.0
            );
        }
        println!("\nA bar that swings under its weight, six times as long as thick.\n");
        println!("| | Cells across | Period | Deflection | Third swing by the first |");
        println!("| --- | --- | --- | --- | --- |");
        for (name, cells, beam) in beams {
            let (period, sag, left) = beam.join().expect("no panic");
            println!(
                "| {name} | {cells} | {} | {} | {:.1}% |",
                percent(period),
                percent(sag),
                left * 100.0
            );
        }
        println!(
            "\nA square, 13 cells wide, after it turned around once in {:.1} s.\n",
            2.0 * PI
        );
        println!("| | Energy left | Angular momentum left |\n| --- | --- | --- |");
        for (name, spin) in spins {
            let (energy, momentum) = spin.join().expect("no panic");
            println!(
                "| {name} | {:.2}% | {:.3}% |",
                energy * 100.0,
                momentum * 100.0
            );
        }
    });
}
