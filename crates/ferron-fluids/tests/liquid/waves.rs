//! Water that moves under its own weight.

use ferron_core::glam::Vec2;
use ferron_fluids::D2;
use ferron_fluids::liquid::{Fill, LiquidSettings, Pressure, Solid};

use crate::common::{PLAIN, Run, energy, mean};

/// How long water takes to slosh from one side of a tank to the other and back, divided by what the
/// formula says. The surface moves at `fast` at the most.
fn slosh(spacing: f32, step: f32, depth: f32, fast: f32) -> f64 {
    let width = 1.0_f32;
    let corner = Vec2::ZERO;
    let space = Vec2::new(width, depth + 0.25);
    let mut settings = LiquidSettings::<D2>::new(corner, space, spacing, vec![PLAIN]);
    settings.time_step *= step;
    let mut fill = Fill::<D2>::default();
    fill.block(spacing, corner, Vec2::new(width, depth), 0);
    // The velocities of a standing wave at the moment when the surface is flat.
    let wave = std::f32::consts::PI / width;
    let speed = fast / libm::sinhf(wave * depth);
    for (place, velocity) in fill.positions.iter().zip(&mut fill.velocities) {
        let (sin, cos) = libm::sincosf(wave * place.x);
        *velocity = Vec2::new(
            -libm::coshf(wave * place.y) * sin,
            libm::sinhf(wave * place.y) * cos,
        ) * speed;
    }
    let mut run = Run::new(settings, &fill, &[Solid::tank(corner, space, spacing)]);

    // How far the middle of the water is to the left, at each moment.
    let time_step = f64::from(run.liquid.settings().time_step);
    let at_once = 5;
    let mut lean = vec![];
    while f64::from(lean.len() as u32 * at_once) * time_step < 3.0 {
        lean.push(0.5 - mean(run.state().iter().map(|p| p.position[0])));
        run.step(at_once);
    }
    let mut crossings = vec![];
    for (i, pair) in lean.windows(2).enumerate() {
        if pair[0] * pair[1] < 0.0 {
            let part = pair[0] / (pair[0] - pair[1]);
            crossings.push((i as f64 + part) * f64::from(at_once) * time_step);
        }
    }
    let waves = crossings.len() - 1;
    let period = 2.0 * (crossings[waves] - crossings[0]) / waves as f64;
    let (wave, depth) = (std::f64::consts::PI, f64::from(depth));
    let exact = std::f64::consts::TAU / libm::sqrt(9.81 * wave * libm::tanh(wave * depth));
    println!(
        "spacing {spacing}, step {step}, {depth:.1} m deep, {fast} m/s: {period:.3} s, formula \
         {exact:.3} s, off by {:.1}%",
        100.0 * (period / exact - 1.0)
    );
    period / exact
}

#[test]
fn water_sloshes_at_the_right_pace() {
    let period = slosh(0.05, 1.0, 0.5, 0.15);
    assert!((period - 1.0).abs() < 0.06, "{period}");
}

#[test]
#[ignore = "makes a table for docs/design.md"]
fn table_of_sloshing() {
    for (spacing, step, depth, fast) in [
        (0.05, 1.0, 0.5, 0.15),
        (0.025, 1.0, 0.5, 0.15),
        (0.025, 0.5, 0.5, 0.15),
        (0.025, 2.0, 0.5, 0.15),
        (0.0125, 1.0, 0.5, 0.15),
        (0.025, 1.0, 0.2, 0.15),
        (0.025, 1.0, 0.7, 0.15),
        (0.025, 1.0, 0.5, 0.05),
        (0.025, 1.0, 0.5, 0.5),
    ] {
        slosh(spacing, step, depth, fast);
    }
}

/// How far a column of water has come after it is let go, and how high it still is, from Martin and
/// Moyce (1952): a column 2.25 inches wide and twice as high, tables 2 and 6. The numbers are read
/// from figure 6 of Landet et al. (2018), which draws them.
const FRONT: [[f64; 2]; 15] = [
    [0.41, 1.11],
    [0.84, 1.22],
    [1.19, 1.44],
    [1.43, 1.67],
    [1.63, 1.89],
    [1.83, 2.11],
    [1.98, 2.33],
    [2.20, 2.56],
    [2.32, 2.78],
    [2.51, 3.00],
    [2.65, 3.22],
    [2.83, 3.44],
    [2.98, 3.67],
    [3.11, 3.89],
    [3.33, 4.11],
];
const HEIGHT: [[f64; 2]; 12] = [
    [0.56, 0.94],
    [0.77, 0.89],
    [0.93, 0.83],
    [1.08, 0.78],
    [1.28, 0.72],
    [1.46, 0.67],
    [1.66, 0.61],
    [1.84, 0.56],
    [2.00, 0.50],
    [2.21, 0.44],
    [2.45, 0.39],
    [2.70, 0.33],
];

/// Let go of a column this many particles wide. Returns by how much its front and its height differ
/// from the experiment on average, in widths and heights of the column, and how much of the energy is
/// left.
fn dam_break(across: u32, pressure: Pressure, step: f32) -> [f64; 3] {
    let wide = 0.05715_f32;
    let spacing = wide / across as f32;
    let corner = Vec2::ZERO;
    let space = Vec2::new(5.0 * wide, 2.5 * wide);
    let mut settings = LiquidSettings::<D2>::new(corner, space, spacing, vec![PLAIN]);
    settings.time_step *= step;
    settings.pressure = pressure;
    let time_step = f64::from(settings.time_step);
    let mut fill = Fill::default();
    fill.block(spacing, corner, Vec2::new(wide, 2.0 * wide), 0);
    let mut run = Run::new(settings, &fill, &[Solid::tank(corner, space, spacing)]);

    let wide = f64::from(wide);
    let half = f64::from(spacing) / 2.0;
    let rate = libm::sqrt(9.81 / wide);
    // Time, front, height and energy.
    let mut track = vec![];
    let mut time = 0.0;
    while time * rate * libm::sqrt(2.0) < 4.0 {
        let state = run.state();
        let mut across: Vec<f64> = state.iter().map(|p| p.position[0]).collect();
        across.sort_by(f64::total_cmp);
        let front = (across[across.len() - 1] + half) / wide;
        let top = state
            .iter()
            .filter(|p| p.position[0] < 3.0 * half)
            .map(|p| p.position[1] + half)
            .fold(0.0, f64::max)
            / (2.0 * wide);
        let height = mean(state.iter().map(|p| p.position[1]));
        track.push([time * rate, front, top, energy(&state) + 9.81 * height]);
        run.step(5);
        time += 5.0 * time_step;
    }
    let at = |time: f64, column: usize| {
        let i = track
            .partition_point(|row| row[0] < time)
            .clamp(1, track.len() - 1);
        let (a, b) = (track[i - 1], track[i]);
        a[column] + (b[column] - a[column]) * (time - a[0]) / (b[0] - a[0])
    };
    let mut off = [vec![], vec![]];
    for [time, front] in FRONT {
        let ours = at(time / libm::sqrt(2.0), 1);
        off[0].push((ours - front).abs());
    }
    for [time, height] in HEIGHT {
        let ours = at(time, 2);
        off[1].push((ours - height).abs());
    }
    let [front, height] = off.map(mean);
    let last = track[track.len() - 1];
    println!(
        "{across} particles across, step {step}, {pressure:?}: front off by {front:.3}, height by \
         {height:.3}, {:.1}% of the energy lost",
        100.0 * (1.0 - last[3] / track[0][3])
    );
    [front, height, last[3] / track[0][3]]
}

const DEFAULT: Pressure = Pressure::DivergenceFree {
    tolerance: 1e-4,
    most: 30,
};

#[test]
fn a_dam_breaks_like_in_the_experiment() {
    let [front, height, energy] = dam_break(12, DEFAULT, 1.0);
    // The front is ahead all the time, because the water is let go at once and not by a gate.
    assert!(front < 0.35, "{front}");
    assert!(height < 0.03, "{height}");
    assert!((0.85..1.0).contains(&energy), "{energy}");
}

#[test]
#[ignore = "makes a table for docs/design.md"]
fn table_of_dam_breaks() {
    for across in [8, 16, 32] {
        for step in [1.0, 1.5, 2.0] {
            dam_break(across, DEFAULT, step);
        }
    }
    for rounds in [3, 10, 30] {
        for step in [1.0, 2.0] {
            dam_break(16, Pressure::PositionBased { rounds }, step);
        }
    }
}
