//! Solids that the liquid moves.

use ferron_core::glam::{Mat3, Vec3};
use ferron_fluids::liquid::{
    Fill, Free, Liquid, LiquidError, LiquidSettings, Motion, Pressure, Solid, Substance,
};
use ferron_fluids::{D2, D3, Dim};

use crate::common::{PLAIN, Particle, Run, device, mean};

/// The inertia of a box with this mass, or in 2D of one that is as deep as wanted.
fn inertia<D: Dim>(size: D::Vec, mass: f32) -> Mat3 {
    let side = |axis: usize| {
        if axis < D::AXES {
            size[axis] * size[axis]
        } else {
            0.0
        }
    };
    Mat3::from_diagonal(Vec3::new(
        side(1) + side(2),
        side(0) + side(2),
        side(0) + side(1),
    )) * (mass / 12.0)
}

fn mass<D: Dim>(size: D::Vec, density: f32) -> f32 {
    (0..D::AXES).map(|axis| size[axis]).product::<f32>() * density
}

/// Let a block of this density float for a while, `above` where Archimedes says it should at first.
/// Returns how much higher than that it is on average in the last part of the time, and the highest
/// it ever was, as parts of its height.
fn floats<D: Dim>(liquid: Substance, density: f32, above: f32, seconds: f64) -> [f64; 2] {
    let spacing = 0.02_f32;
    let corner = D::vec(|_| 0.0);
    let size = D::vec(|axis| if axis == 1 { 0.6 } else { 0.4 });
    let depth = 0.2;
    let block = D::vec(|axis| if axis == 1 { 0.12 } else { 0.2 });
    let draught = 0.12 * density / 1000.0;
    // The water in the place of the block is on the outside now.
    let share = libm::powf(0.5, (D::AXES - 1) as f32);
    let level = depth + draught * share;
    let rest = level - draught + 0.06;
    let middle = D::vec(|axis| if axis == 1 { rest + above } else { 0.2 });

    let mut settings = LiquidSettings::<D>::new(corner, size, spacing, vec![liquid]);
    settings.time_step = settings.good_time_step(2.0);
    let mut fill = Fill::<D>::default();
    fill.shape(
        spacing,
        corner,
        D::vec(|a| if a == 1 { depth } else { 0.4 }),
        |place| {
            let inside =
                (0..D::AXES).all(|a| (place[a] - middle[a]).abs() < (block[a] + spacing) / 2.0);
            (!inside).then_some(0)
        },
    );
    let level = (fill.len() as f32 * libm::powf(spacing, D::AXES as f32)
        / 0.4
        / if D::AXES == 3 { 0.4 } else { 1.0 })
        + draught * share;
    let rest = f64::from(level - draught + 0.06);
    let mass = mass::<D>(block, density);
    let gravity = D::vec(|axis| if axis == 1 { -9.81 } else { 0.0 });
    let free = Free::new(mass, inertia::<D>(block, mass), gravity);
    let solids = [
        Solid::open_tank(corner, size, spacing),
        Solid::block(block, spacing).at(middle).floating(free),
    ];
    let mut run = Run::new(settings, &fill, &solids);
    let mut heights = vec![];
    for _ in 0..60 {
        run.pass(seconds / 60.0);
        let motion = run
            .liquid
            .read_motions(&run.gpu)
            .expect("motions can be read")[1];
        let height = (f64::from(motion.place[1]) - rest) / 0.12;
        if std::env::var_os("SHOW").is_some() {
            println!("{height:.3} {:.3}", motion.velocity[1]);
        }
        heights.push(height);
    }
    let most = heights.iter().copied().fold(f64::MIN, f64::max);
    let rest = mean(heights[30..].iter().copied());
    println!(
        "{}D, density {density}, viscosity {}, from {above} m: {rest:+.3} of its height above Archimedes' place, at most {most:+.3}",
        D::AXES,
        liquid.viscosity
    );
    [rest, most]
}

/// Much lighter things than this get thrown around if the liquid and the solid take turns.
#[test]
fn light_and_heavy_blocks_float_where_archimedes_says() {
    let found = std::thread::scope(|scope| {
        [
            scope.spawn(|| floats::<D2>(PLAIN, 500.0, 0.0, 1.5)),
            scope.spawn(|| floats::<D2>(PLAIN, 100.0, 0.0, 1.5)),
            scope.spawn(|| floats::<D2>(PLAIN, 10.0, 0.0, 1.5)),
            scope.spawn(|| floats::<D3>(PLAIN, 300.0, 0.0, 1.0)),
            scope.spawn(|| floats::<D3>(PLAIN, 20.0, 0.0, 1.0)),
        ]
        .map(|run| run.join().expect("the run ends"))
    });
    for [rest, most] in found {
        assert!(rest.abs() < 0.12, "{rest}");
        assert!(most < 0.3, "{most}");
    }
}

/// Water doesn't bounce.
#[test]
fn what_falls_on_water_stays_there() {
    let found = std::thread::scope(|scope| {
        [
            scope.spawn(|| floats::<D2>(PLAIN, 50.0, 0.12, 1.0)),
            scope.spawn(|| floats::<D3>(PLAIN, 50.0, 0.12, 0.8)),
        ]
        .map(|run| run.join().expect("the run ends"))
    });
    for [rest, most] in found {
        assert!(rest.abs() < 0.15, "{rest}");
        assert!(most < 1.0, "{most}");
    }
}

/// Lava is so thick that it hardly lets go of a light block that wants to rise. If the drag came a
/// step late, it would be thrown out instead.
#[test]
fn lava_holds_a_light_block() {
    let lava = Substance {
        viscosity: 200.0,
        ..PLAIN
    };
    let found = std::thread::scope(|scope| {
        [
            scope.spawn(move || floats::<D2>(lava, 50.0, -0.04, 0.3)),
            scope.spawn(move || floats::<D3>(lava, 50.0, -0.04, 0.2)),
        ]
        .map(|run| run.join().expect("the run ends"))
    });
    for [rest, most] in found {
        assert!(rest > -0.35 && most < 0.0, "{rest}, {most}");
    }
}

/// A lump of water that flies at a light block without gravity.
fn hit<D: Dim>(parts: &[u32]) -> (Run<D>, f32) {
    let spacing = 0.02;
    let (corner, size) = (D::vec(|_| 0.0), D::vec(|_| 0.6));
    let mut settings = LiquidSettings::<D>::new(corner, size, spacing, vec![PLAIN]);
    settings.gravity = D::vec(|_| 0.0);
    settings.time_step = settings.good_time_step(2.0);
    let mut fill = Fill::<D>::default();
    fill.block(
        spacing,
        D::vec(|_| 0.2),
        D::vec(|axis| [0.1, 0.16, 0.16][axis]),
        0,
    );
    let toss = D::vec(|axis| [1.5, 0.0, 0.0][axis]);
    fill.velocities.fill(toss);
    let block = D::vec(|axis| [0.06, 0.2, 0.12][axis]);
    let mass = mass::<D>(block, 100.0);
    let free = Free {
        middle: D::vec(|axis| [0.01, 0.02, 0.0][axis]),
        ..Free::new(mass, inertia::<D>(block, mass), D::vec(|_| 0.0))
    };
    let start = Motion {
        place: D::vec(|axis| [0.38, 0.32, 0.3][axis]),
        spin: Vec3::new(0.0, 0.0, -2.0),
        ..Motion::default()
    };
    let mut run = Run::new(
        settings,
        &fill,
        &[Solid::block(block, spacing).moving(start).floating(free)],
    );
    for steps in parts {
        run.step(*steps);
    }
    (run, mass)
}

/// Momentum and what turns around the origin, of the water and of the block. In 2D the inertia is
/// that of a sheet, so only the last number of the second one counts.
fn momentum<D: Dim>(run: &Run<D>, state: &[Particle], mass: f32) -> [[f64; 3]; 2] {
    let particle = 1000.0 * libm::pow(0.02, D::AXES as f64);
    let motion = run
        .liquid
        .read_motions(&run.gpu)
        .expect("motions can be read")[0];
    let wide = |v: D::Vec| -> [f64; 3] {
        std::array::from_fn(|axis| {
            if axis < D::AXES {
                f64::from(v[axis])
            } else {
                0.0
            }
        })
    };
    let cross = |a: [f64; 3], b: [f64; 3]| {
        std::array::from_fn(|i| {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            a[j] * b[k] - a[k] * b[j]
        })
    };
    let block = D::vec(|axis| [0.06, 0.2, 0.12][axis]);
    let spin = motion.spin;
    let arm = motion.turn * Vec3::new(0.01, 0.02, 0.0);
    let turning = motion.turn * (inertia::<D>(block, mass) * (motion.turn.inverse() * spin));
    let place = wide(motion.place);
    let centre = std::array::from_fn(|axis| place[axis] + f64::from(arm[axis]));
    let speed = wide(motion.velocity);
    let around = spin.cross(arm);
    let own = std::array::from_fn(|axis| (speed[axis] + f64::from(around[axis])) * f64::from(mass));
    let turned: [f64; 3] = cross(centre, own);
    let mut sums = [
        own,
        std::array::from_fn(|axis| turned[axis] + f64::from(turning[axis])),
    ];
    for p in state {
        let push = p.velocity.map(|v| v * particle);
        let turn: [f64; 3] = cross(p.position, push);
        for axis in 0..3 {
            sums[0][axis] += push[axis];
            sums[1][axis] += turn[axis];
        }
    }
    sums
}

fn keeps_momentum<D: Dim>() {
    let (run, mass) = hit::<D>(&[0]);
    let before = momentum(&run, &run.state(), mass);
    let (run, mass) = hit::<D>(&[60]);
    let after = momentum(&run, &run.state(), mass);
    let motion = run
        .liquid
        .read_motions(&run.gpu)
        .expect("motions can be read")[0];
    let all = before[0][0];
    println!(
        "{}D: {all:.4} kg m/s at first, off by {:?}, turning off by {:?}, the block moves at {:.3?}",
        D::AXES,
        [0, 1, 2].map(|axis| (after[0][axis] - before[0][axis]) / all),
        [0, 1, 2].map(|axis| (after[1][axis] - before[1][axis]) / all),
        motion.velocity[0]
    );
    // It is hit, or this shows nothing.
    assert!(motion.velocity[0] > 0.5, "{motion:?}");
    for axis in 0..3 {
        let off = (after[0][axis] - before[0][axis]) / all;
        assert!(off.abs() < 1e-4, "axis {axis}: {off}");
    }
    // Pressure pulls straight from one particle to the next, so it turns nothing by itself.
    let off = (after[1][2] - before[1][2]) / all;
    assert!(off.abs() < 1e-2, "turning: {off}");
}

#[test]
fn a_block_that_is_hit_takes_what_the_water_loses() {
    keeps_momentum::<D2>();
    keeps_momentum::<D3>();
}

#[test]
fn every_run_with_free_solids_is_the_same() {
    let runs = [&[30][..], &[30], &[11, 1, 18]].map(|parts| {
        let (run, _) = hit::<D3>(parts);
        let motion = run
            .liquid
            .read_motions(&run.gpu)
            .expect("motions can be read")[0];
        (format!("{:?}", run.state()), format!("{motion:?}"))
    });
    assert!(runs[0] == runs[1], "the same steps twice");
    assert!(runs[0] == runs[2], "divided in another way");
}

/// Without any liquid nearby, its centre of mass falls like everything does.
#[test]
fn a_solid_in_the_air_falls_and_turns() {
    let spacing = 0.05;
    let size = Vec3::splat(4.0);
    let settings = LiquidSettings::<D3>::new(Vec3::ZERO, size, spacing, vec![PLAIN]);
    let step = settings.time_step;
    let mut fill = Fill::<D3>::default();
    fill.block(spacing, Vec3::ZERO, Vec3::splat(0.1), 0);
    let middle = Vec3::new(0.1, 0.0, 0.05);
    let spin = Vec3::new(0.5, 2.0, -1.0);
    let start = Motion::<D3> {
        place: Vec3::new(2.0, 3.0, 2.0),
        velocity: Vec3::new(0.5, 1.0, 0.0),
        spin,
        ..Motion::default()
    };
    let free = Free {
        middle,
        ..Free::new(2.0, Mat3::from_diagonal(Vec3::splat(0.3)), Vec3::Y * -9.81)
    };
    let ball = Solid::ball(0.2, spacing).moving(start).floating(free);
    let mut run = Run::new(settings, &fill, &[ball]);
    run.step(200);
    let motion = run
        .liquid
        .read_motions(&run.gpu)
        .expect("motions can be read")[0];
    let time = 200.0 * step;
    let speed = start.velocity + spin.cross(middle);
    let fall = -9.81 * time * (time + step) / 2.0;
    let expected = start.place + middle + speed * time + Vec3::Y * fall;
    let found = motion.place + motion.turn * middle;
    println!(
        "falls to {found:?} in {time} s, expected {expected:?}, spin {:?}",
        motion.spin
    );
    assert!(found.distance(expected) < 1e-3);
    assert!(motion.spin.distance(spin) < 1e-4);
    let turned = Motion::<D3> {
        spin,
        ..Motion::default()
    }
    .after(time)
    .turn;
    assert!(
        motion.turn.dot(turned).abs() > 1.0 - 1e-6,
        "{:?} {turned:?}",
        motion.turn
    );
}

#[test]
fn only_pressures_move_solids() {
    let gpu = device();
    let (corner, size) = (Vec3::ZERO, Vec3::splat(0.4));
    let mut settings = LiquidSettings::<D3>::new(corner, size, 0.02, vec![PLAIN]);
    let mut fill = Fill::<D3>::default();
    fill.block(0.02, corner, Vec3::splat(0.1), 0);
    let free = Free::new(1.0, Mat3::IDENTITY, Vec3::ZERO);
    let ball = Solid::ball(0.05, 0.02).at(Vec3::splat(0.3));
    let floating = ball.clone().floating(free);
    settings.pressure = Pressure::PositionBased { rounds: 3 };
    let found = Liquid::new(
        &gpu,
        settings.clone(),
        &fill,
        std::slice::from_ref(&floating),
    );
    assert!(matches!(found.err(), Some(LiquidError::Free)));
    let mut liquid = Liquid::new(&gpu, settings.clone(), &fill, &[ball]).expect("it stands still");
    assert!(matches!(
        liquid.set_free(0, Some(free)),
        Err(LiquidError::Free)
    ));
    assert!(matches!(
        liquid.set_free(1, None),
        Err(LiquidError::Solid(1))
    ));

    let good = LiquidSettings::<D3>::new(corner, size, 0.02, vec![PLAIN]);
    let mut liquid = Liquid::new(&gpu, good, &fill, &[floating]).expect("this one can move it");
    assert!(matches!(
        liquid.set_settings(settings),
        Err(LiquidError::Free)
    ));
    let heavy = Free {
        inverse_mass: Vec3::splat(-1.0),
        ..free
    };
    assert!(matches!(
        liquid.set_free(0, Some(heavy)),
        Err(LiquidError::Setting { .. })
    ));
    let broken = Free {
        middle: Vec3::splat(f32::NAN),
        ..free
    };
    assert!(liquid.set_free(0, Some(broken)).is_err());
}
