//! A liquid that has nowhere to go.

use ferron_core::Rng;
use ferron_core::glam::Vec2;
use ferron_fluids::liquid::{Fill, LiquidSettings, Solid, Substance};
use ferron_fluids::{D2, D3, Dim};

use crate::common::{PLAIN, Run, energy, mean};

/// Let water stand in a tank, and check that it does.
fn stands<D: Dim>(layers: u32, wide: u32, seconds: f64) {
    let spacing = 0.02;
    let corner = D::vec(|_| 0.0);
    let cells = D::vec(|axis| {
        if axis == 1 {
            layers as f32
        } else {
            wide as f32
        }
    });
    let space = cells * spacing + D::vec(|axis| if axis == 1 { 5.0 * spacing } else { 0.0 });
    let settings = LiquidSettings::<D>::new(corner, space, spacing, vec![PLAIN]);
    let step = f64::from(settings.time_step);
    let mut fill = Fill::default();
    fill.block(spacing, corner, cells * spacing, 0);
    let mut run = Run::new(settings, &fill, &[Solid::tank(corner, space, spacing)]);
    run.pass(seconds);

    // Over some time, because every single step is a little off.
    let spacing = f64::from(spacing);
    let mut pressures = vec![vec![]; layers.div_ceil(5) as usize];
    let mut force = vec![];
    let mut level = vec![];
    let mut moving = vec![];
    for _ in 0..10 {
        run.step(10);
        let loads = run
            .liquid
            .read_loads(&run.gpu)
            .expect("the loads can be read");
        force.push(f64::from(-loads[0].impulse.y) / (10.0 * step));
        let state = run.state();
        let top = 2.0 * mean(state.iter().map(|p| p.position[1]));
        level.push(top);
        moving.push(energy(&state));
        for particle in &state {
            // Particles at a wall carry its share of the pressure, too.
            let gap = 2.5 * spacing;
            let inside = (0..D::AXES).all(|axis| {
                let x = particle.position[axis];
                x > gap && (axis == 1 || x < f64::from(wide) * spacing - gap)
            });
            let depth = top - particle.position[1];
            if inside && depth > gap {
                let part = (particle.position[1] / spacing / 5.0) as usize;
                pressures[part].push([particle.pressure / 9810.0, depth]);
            }
        }
    }
    let axes = D::AXES;
    for (part, pairs) in pressures.iter().enumerate().filter(|(_, p)| !p.is_empty()) {
        let pressure = mean(pairs.iter().map(|p| p[0]));
        let depth = mean(pairs.iter().map(|p| p[1]));
        println!("{axes}D: at a depth of {depth:.3} m the pressure is right for {pressure:.3} m");
        let off = (pressure - depth).abs() / spacing;
        assert!(off < 0.6, "{axes}D, part {part}: {off} particles");
    }
    let weight = fill.len() as f64 * f64::from(run.liquid.settings().particle_volume()) * 9810.0;
    let load = mean(force) / weight;
    let sunk = f64::from(layers) - mean(level) / spacing;
    let moving = mean(moving) / (9.81 * f64::from(layers) * spacing);
    println!(
        "{axes}D: the floor carries {load:.4} of the weight, the surface sank by {sunk:.2} \
         particles, energy {moving:.1e}"
    );
    assert!((load - 1.0).abs() < 0.005, "{axes}D: {load}");
    assert!((-0.1..0.6).contains(&sunk), "{axes}D: {sunk}");
    assert!(moving < 3e-4, "{axes}D: {moving}");
}

#[test]
fn water_in_a_glass_stands_still() {
    stands::<D2>(15, 20, 1.0);
}

#[test]
fn water_in_a_tank_stands_still() {
    stands::<D3>(10, 10, 0.7);
}

/// A tall column is where solvers fail that stop too early: it sinks into itself, a little faster with
/// every step.
#[test]
fn a_deep_column_does_not_sink() {
    let spacing = 0.0125_f32;
    let size = Vec2::new(10.0, 60.0) * spacing;
    let space = Vec2::new(size.x, 1.5 * size.y);
    let settings = LiquidSettings::<D2>::new(Vec2::ZERO, space, spacing, vec![PLAIN]);
    let mut fill = Fill::<D2>::default();
    fill.block(spacing, Vec2::ZERO, size, 0);
    let mut run = Run::new(settings, &fill, &[Solid::tank(Vec2::ZERO, space, spacing)]);
    run.step(300);
    let state = run.state();
    let height = 2.0 * mean(state.iter().map(|p| p.position[1])) / f64::from(size.y);
    let lowest = state.iter().map(|p| p.position[1]).fold(1.0, f64::min);
    let moving = energy(&state) / (9.81 * f64::from(size.y));
    println!("height {height:.4}, lowest particle at {lowest:.4} m, energy {moving:.1e}");
    assert!((height - 1.0).abs() < 0.02, "{height}");
    assert!(lowest > 0.0, "{lowest}");
    assert!(moving < 1.5e-3, "{moving}");
}

/// Oil and water that are all mixed up. The oil comes up. A few drops of it stay stuck for long.
#[test]
fn oil_and_water_separate() {
    let spacing = 0.01_f32;
    let corner = Vec2::ZERO;
    let size = Vec2::new(0.1, 0.16);
    let oil = Substance {
        density: 600.0,
        ..Substance::OIL
    };
    let settings = LiquidSettings::<D2>::new(corner, size, spacing, vec![Substance::WATER, oil]);
    let mut fill = Fill::<D2>::default();
    let mut rng = Rng::new(1, 0);
    fill.shape(spacing, corner, Vec2::new(0.1, 0.12), |_| {
        Some(rng.below(2))
    });
    let mut run = Run::new(settings, &fill, &[Solid::tank(corner, size, spacing)]);
    let water = fill.kinds.iter().filter(|kind| **kind == 0).count() as f64 * 1e-3;
    run.pass(4.0);
    let state = run.state();
    let height = |kind: u32| {
        let of_kind = state.iter().filter(|p| p.kind == kind);
        mean(of_kind.map(|p| p.position[1]))
    };
    // Where the middles would be with a sharp border.
    let [low, high] = [water / 2.0, (water + 0.12) / 2.0];
    let part = (height(1) - height(0)) / (high - low);
    println!(
        "water at {:.3} m of {low:.3}, oil at {:.3} m of {high:.3}: {:.0}% separated",
        height(0),
        height(1),
        100.0 * part
    );
    assert!(part > 0.7, "{part}");
}
