//! Solids in a liquid, and what it does to them.

use ferron_core::glam::{Vec2, Vec3};
use ferron_fluids::liquid::{Fill, LiquidSettings, Motion, Solid};
use ferron_fluids::{D2, D3, Dim};

use crate::common::{PLAIN, Run, mean};

/// Archimedes: water lifts a block with the weight of the water that would be in its place.
fn lifts<D: Dim>(wide: f32) -> f64 {
    let spacing = 0.02;
    let corner = D::vec(|_| 0.0);
    let size = D::vec(|_| 0.4);
    let block = D::vec(|_| wide);
    let middle = D::vec(|_| 0.2);
    let mut settings = LiquidSettings::<D>::new(corner, size, spacing, vec![PLAIN]);
    settings.time_step = settings.good_time_step(2.0);
    let mut fill = Fill::<D>::default();
    fill.shape(spacing, corner, size, |place| {
        let inside = (0..D::AXES).all(|axis| (place[axis] - middle[axis]).abs() < wide / 2.0);
        (!inside && place[1] < 0.36).then_some(0)
    });
    let solids = [
        Solid::tank(corner, size, spacing),
        Solid::block(block, spacing).at(middle),
    ];
    let mut run = Run::new(settings, &fill, &solids);
    run.pass(0.6);
    let time = 100.0 * f64::from(run.liquid.settings().time_step);
    let mut lift = 0.0;
    let mut side: f64 = 0.0;
    let mut turn: f64 = 0.0;
    for _ in 0..10 {
        run.step(10);
        let load = run
            .liquid
            .read_loads(&run.gpu)
            .expect("the loads can be read")[1];
        lift += f64::from(load.impulse.y) / time;
        side += f64::from(load.impulse.x) / time;
        turn += f64::from(load.turning.length()) / time;
    }
    let weight = 9810.0 * libm::pow(f64::from(wide), D::AXES as f64);
    println!(
        "{}D, a block {wide} wide: lifted with {:.3} of the weight of the water, to the side {:.3}, turning {:.3}",
        D::AXES,
        lift / weight,
        side / weight,
        turn / (weight * f64::from(wide))
    );
    lift / weight
}

#[test]
fn a_block_is_lifted_by_the_weight_of_the_water() {
    for lift in [lifts::<D2>(0.16), lifts::<D3>(0.16)] {
        assert!((lift - 1.0).abs() < 0.1, "{lift}");
    }
}

/// A wall that sweeps through a tank takes all water with it.
#[test]
fn a_moving_wall_pushes_the_water() {
    let spacing = 0.02_f32;
    let corner = Vec2::ZERO;
    let size = Vec2::new(1.0, 0.6);
    let settings = LiquidSettings::<D2>::new(corner, size, spacing, vec![PLAIN]);
    let mut fill = Fill::<D2>::default();
    fill.block(spacing, Vec2::new(0.1, 0.0), Vec2::new(0.9, 0.2), 0);
    let wall = Solid::<D2>::block(Vec2::new(0.06, 0.58), spacing).moving(Motion {
        place: Vec2::new(0.05, 0.3),
        velocity: Vec2::new(0.5, 0.0),
        ..Motion::default()
    });
    let mut run = Run::new(settings, &fill, &[Solid::tank(corner, size, spacing), wall]);
    run.pass(0.8);
    let wall = run.liquid.solids()[1].motion.place;
    let state = run.state();
    let behind = state
        .iter()
        .filter(|p| p.position[0] < f64::from(wall.x))
        .count();
    let out = state
        .iter()
        .filter(|p| p.position[0] > 1.0 || p.position[1] < 0.0 || p.position[1] > 0.6)
        .count();
    println!(
        "wall at {wall}, {behind} of {} behind it, {out} outside, mean {:.3}",
        state.len(),
        mean(state.iter().map(|p| p.position[0]))
    );
    assert!((wall.x - 0.45).abs() < 1e-2, "{wall}");
    assert!(
        behind + out <= state.len() / 100,
        "{behind} behind, {out} outside"
    );
}

/// What the liquid loses, the solids get.
#[test]
fn forces_on_solids_match_the_liquid() {
    let spacing = 0.02_f32;
    let corner = Vec3::ZERO;
    let size = Vec3::new(0.4, 0.4, 0.2);
    let settings = LiquidSettings::<D3>::new(corner, size, spacing, vec![PLAIN]);
    let mut fill = Fill::<D3>::default();
    fill.block(spacing, corner, Vec3::new(0.14, 0.3, 0.2), 0);
    let ball = Solid::<D3>::ball(0.05, spacing)
        .at(Vec3::new(0.26, 0.05, 0.1))
        .moving(Motion {
            place: Vec3::new(0.26, 0.05, 0.1),
            spin: Vec3::new(0.0, 0.0, 5.0),
            ..Motion::default()
        });
    let mut run = Run::new(settings, &fill, &[Solid::tank(corner, size, spacing), ball]);
    let sum = |state: &[crate::common::Particle]| -> [f64; 3] {
        let mass = 1000.0 * libm::pow(0.02, 3.0);
        std::array::from_fn(|axis| state.iter().map(|p| p.velocity[axis] * mass).sum())
    };
    let step = f64::from(run.liquid.settings().time_step);
    let before = sum(&run.state());
    let mut given = [0.0; 3];
    for _ in 0..10 {
        run.step(10);
        for load in run
            .liquid
            .read_loads(&run.gpu)
            .expect("the loads can be read")
        {
            for (given, part) in given.iter_mut().zip(load.impulse.to_array()) {
                *given += f64::from(part);
            }
        }
    }
    let after = sum(&run.state());
    let weight = fill.len() as f64 * 1000.0 * libm::pow(0.02, 3.0) * 9.81;
    let fall = weight * 100.0 * step;
    for axis in 0..3 {
        let expected = before[axis] - if axis == 1 { fall } else { 0.0 };
        let off = (after[axis] + given[axis] - expected).abs() / fall;
        println!(
            "axis {axis}: the liquid has {:.4}, the solids got {:.4}, off by {off:.1e}",
            after[axis], given[axis]
        );
        assert!(off < 2e-3, "axis {axis}: {off}");
    }
}

/// Throw a drop at walls. It would go five times as far in a step as particles are apart.
/// Returns how far the furthest one got into the walls, in distances between particles.
fn thrown<D: Dim>(velocity: [f32; 3]) -> f64 {
    let spacing = 0.02;
    let corner = D::vec(|_| 0.0);
    let size = D::vec(|_| 0.4);
    let mut settings = LiquidSettings::<D>::new(corner, size, spacing, vec![PLAIN]);
    settings.time_step = settings.good_time_step(1.0);
    let mut fill = Fill::<D>::default();
    fill.ball(spacing, size * 0.5, 0.08, 0);
    fill.moving(0, D::vec(|axis| velocity[axis]));
    let mut run = Run::new(settings, &fill, &[Solid::tank(corner, size, spacing)]);
    let mut furthest = f64::MIN;
    for _ in 0..30 {
        run.step(3);
        for p in run.state() {
            for x in &p.position[..D::AXES] {
                furthest = furthest.max(-x).max(x - 0.4);
            }
        }
    }
    let furthest = furthest / f64::from(spacing);
    println!(
        "{}D, thrown with {velocity:?}: {furthest:.2} particles into the wall",
        D::AXES
    );
    furthest
}

#[test]
fn nothing_gets_through_a_wall() {
    // At a wall, along an edge and into a corner.
    for velocity in [
        [12.0, 0.0, 0.0],
        [0.0, 12.0, 0.0],
        [8.0, -9.0, 0.5],
        [3.0, 9.0, 1.0],
        [9.0, 8.0, 7.0],
        [-9.0, 2.0, 9.0],
    ] {
        for furthest in [thrown::<D2>(velocity), thrown::<D3>(velocity)] {
            assert!(furthest < 0.5, "{furthest}");
        }
    }
}
