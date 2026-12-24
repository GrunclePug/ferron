//! Shallow water against a plain version and against formulas.

use std::f64::consts::TAU;

use ferron_core::glam::Vec2;
use ferron_fields::{
    Envelope, FieldError, Floor, Flow, Shallow, ShallowSettings, Shore, Signal, known,
};
use ferron_gpu::GpuContext;

use crate::common::{close, lavapipe, noise, read, submit, worst};

fn run(gpu: &GpuContext, water: &mut Shallow, steps: u32) {
    submit(gpu, |encoder| water.encode(gpu, encoder, steps));
}

/// The first-order method in one dimension, with nothing to save work: exact differences of full
/// fluxes, and walls at both ends.
fn plain(settings: &ShallowSettings, ground: &[f64], levels: &[f64], steps: u32) -> [Vec<f64>; 2] {
    let g = f64::from(settings.gravity);
    let ratio = f64::from(settings.time_step) / 0.5;
    let mut depth: Vec<f64> = levels.iter().zip(ground).map(|(a, b)| a - b).collect();
    let mut flow = vec![0.0; depth.len()];
    let cells = depth.len();
    for _ in 0..steps {
        let state = |i: usize| {
            let speed = if depth[i] > 0.0 {
                flow[i] / depth[i]
            } else {
                0.0
            };
            (depth[i], speed, ground[i])
        };
        // Mass, and the momentum that the cells below and above get.
        let faces: Vec<[f64; 3]> = (0..=cells)
            .map(|i| {
                let below = if i > 0 {
                    state(i - 1)
                } else {
                    let (h, u, b) = state(0);
                    (h, -u, b)
                };
                let above = if i < cells {
                    state(i)
                } else {
                    let (h, u, b) = state(cells - 1);
                    (h, -u, b)
                };
                let floor = below.2.max(above.2);
                let a = (below.0 + below.2 - floor).max(0.0);
                let b = (above.0 + above.2 - floor).max(0.0);
                let weights = |h: f64, all: f64| g / 2.0 * (all * all - h * h);
                if a + b == 0.0 {
                    return [0.0, weights(a, below.0), weights(b, above.0)];
                }
                let [ca, cb] = [a, b].map(|h| libm::sqrt(g * h));
                let mean = (libm::sqrt(a) * below.1 + libm::sqrt(b) * above.1)
                    / (libm::sqrt(a) + libm::sqrt(b));
                let wave = libm::sqrt(g * (a + b) / 2.0);
                let slowest = (below.1 - ca).min(mean - wave).min(0.0);
                let fastest = (above.1 + cb).max(mean + wave).max(0.0);
                let mix = |fa: f64, fb: f64, ua: f64, ub: f64| {
                    (fastest * fa - slowest * fb + slowest * fastest * (ub - ua))
                        / (fastest - slowest)
                };
                let push = |h: f64, u: f64| h * u * u + g * h * h / 2.0;
                let mass = mix(a * below.1, b * above.1, a, b);
                let push = mix(push(a, below.1), push(b, above.1), a * below.1, b * above.1);
                [mass, push + weights(a, below.0), push + weights(b, above.0)]
            })
            .collect();
        for i in 0..cells {
            depth[i] -= ratio * (faces[i + 1][0] - faces[i][0]);
            flow[i] -= ratio * (faces[i + 1][1] - faces[i][2]);
        }
    }
    [depth, flow]
}

#[test]
fn gpu_and_cpu_agree() {
    // Waves over rough ground that stays below water.
    let gpu = lavapipe();
    let rough = noise(1, 200);
    let floor = Floor::canal(100, 0.5, |x| -1.0 + 0.3 * rough[(x / 0.5) as usize]);
    let mut settings = ShallowSettings::new(&floor, 1.5);
    settings.flow = Flow::Simple;
    let level = |x: f32| 0.3 * rough[100 + (x / 0.5) as usize];
    let ground: Vec<f64> = floor.heights().iter().copied().map(f64::from).collect();
    let levels: Vec<f64> = floor.places().map(|at| f64::from(level(at.x))).collect();
    let [depth, flow] = plain(&settings, &ground, &levels, 200);
    let mut water = Shallow::new(&gpu, settings, floor, |at| level(at.x)).expect("valid settings");
    run(&gpu, &mut water, 200);
    let got = read(&gpu, water.values(), 0, 300);
    let expected: Vec<f64> = depth.iter().zip(&ground).map(|(a, b)| a + b).collect();
    let (levels_off, most) = worst(&expected, &got[..100]);
    let (flows_off, fastest) = worst(&flow, &got[100..200]);
    println!("off by {levels_off:.1e} of {most:.2}, {flows_off:.1e} of {fastest:.2}");
    assert!(levels_off < 1e-6 && flows_off < 3e-6);
}

/// The mean error of the depth after a dam has broken, by the depth of the water.
fn dam(flow: Flow, cells: u32, low: f64) -> f64 {
    let gpu = lavapipe();
    let spacing = 40.0 / cells as f32;
    let floor = Floor::canal(cells, spacing, |_| 0.0);
    let mut settings = ShallowSettings::new(&floor, 1.0);
    settings.flow = flow;
    settings.dry = 1e-5;
    let gravity = f64::from(settings.gravity);
    let steps = (3.0 / settings.time_step).round() as u32;
    settings.time_step = 3.0 / steps as f32;
    let places: Vec<f64> = floor.places().map(|at| f64::from(at.x) - 20.0).collect();
    let start = |at: Vec2| if at.x < 20.0 { 1.0 } else { low as f32 };
    let mut water = Shallow::new(&gpu, settings, floor, start).expect("valid settings");
    let before = water.read_totals(&gpu).expect("read the totals");
    run(&gpu, &mut water, steps);
    let after = water.read_totals(&gpu).expect("read the totals");
    let lost = after.volume / before.volume - 1.0;
    println!("{flow:?}, {cells} cells, {low} behind: {lost:.1e} of the water more or less");
    assert!(lost.abs() < 1e-5);
    assert!(after.energy < before.energy);
    let got = read(&gpu, water.values(), 0, cells as usize);
    let off = got
        .iter()
        .zip(places)
        .map(|(got, at)| (got - known::dam_break(gravity, 1.0, low, at, 3.0)[0]).abs());
    off.sum::<f64>() / f64::from(cells)
}

#[test]
fn dams_break_as_ritter_and_stoker_said() {
    for low in [0.0, 0.2] {
        let simple = dam(Flow::Simple, 400, low);
        let [coarse, fine] = [400, 800].map(|cells| dam(Flow::Sharp, cells, low));
        println!(
            "{low} behind the dam: off by {simple:.5}, or {coarse:.5} if sharp, and {fine:.5} with \
             twice the cells"
        );
        assert!(coarse < 0.0025 && coarse < 0.5 * simple && fine < 0.65 * coarse);
    }
}

#[test]
fn a_lake_at_rest_stays_exactly_as_it_is() {
    let gpu = lavapipe();
    let rough = noise(7, 60 * 50);
    for flow in [Flow::Simple, Flow::Sharp] {
        // Some of it is above the water.
        let floor = Floor::sea([60, 50], 1.0, |at| {
            -0.6 + rough[at.x as usize + 60 * at.y as usize]
        });
        let mut settings = ShallowSettings::new(&floor, 2.0);
        settings.flow = flow;
        settings.level = 0.1;
        settings.shores = [[Shore::Open; 2], [Shore::Wall, Shore::Open]];
        let mut water = Shallow::new(&gpu, settings, floor, |_| 0.1).expect("valid settings");
        let before = read(&gpu, water.values(), 0, 60 * 50 * 3);
        run(&gpu, &mut water, 300);
        let after = read(&gpu, water.values(), 0, 60 * 50 * 3);
        assert!(before.iter().any(|level| *level > 0.2));
        assert!(before == after, "{:?}", worst(&before, &after));
    }
}

/// How far off water that sways in a round bowl is after some turns, by its volume.
fn bowl(flow: Flow, cells: u32) -> f64 {
    let gpu = lavapipe();
    // Thacker (1981): the surface stays flat, and its tilt goes round.
    let (deep, wide, aside) = (0.1_f64, 1.0_f64, 0.5_f64);
    let spacing = 4.0 / cells as f32;
    let middle = 2.0;
    let bed = move |at: Vec2| {
        let square = f64::from((at - Vec2::splat(middle)).length_squared());
        -deep * (1.0 - square / (wide * wide))
    };
    let floor = Floor::sea([cells; 2], spacing, |at| bed(at) as f32);
    let mut settings = ShallowSettings::new(&floor, 0.15);
    settings.flow = flow;
    settings.dry = 1e-4;
    let turn = libm::sqrt(2.0 * f64::from(settings.gravity) * deep) / wide;
    let surface = |at: Vec2, time: f64| {
        let [x, z] = [at.x - middle, at.y - middle].map(f64::from);
        let (sin, cos) = libm::sincos(turn * time);
        aside * deep / (wide * wide) * (2.0 * x * cos + 2.0 * z * sin - aside)
    };
    // Two turns.
    let time = 2.0 * TAU / turn;
    let steps = libm::ceil(time / f64::from(settings.time_step)) as u32;
    settings.time_step = (time / f64::from(steps)) as f32;
    let places: Vec<Vec2> = floor.places().collect();
    let start: Vec<f32> = {
        let level = |at: &Vec2| surface(*at, 0.0).max(bed(*at));
        let flow = |at: &Vec2| (level(at) - bed(*at)) * aside * turn;
        let levels = places.iter().map(|at| level(at) as f32);
        let still = places.iter().map(|_| 0.0);
        levels
            .chain(still)
            .chain(places.iter().map(|at| flow(at) as f32))
            .collect()
    };
    let mut water =
        Shallow::new(&gpu, settings, floor, |at| surface(at, 0.0) as f32).expect("valid settings");
    submit(&gpu, |encoder| {
        water
            .encode_values(&gpu, encoder, &start)
            .expect("the size is right");
        water.encode(&gpu, encoder, steps);
    });
    let got = read(&gpu, water.values(), 0, places.len());
    let (mut off, mut all) = (0.0, 0.0);
    for (at, got) in places.iter().zip(got) {
        let expected = surface(*at, time).max(bed(*at));
        off += (got - expected).abs();
        all += expected - bed(*at);
    }
    off / all
}

#[test]
fn water_sways_in_a_bowl_as_thacker_said() {
    let simple = bowl(Flow::Simple, 64);
    let [coarse, fine] = [64, 128].map(|cells| bowl(Flow::Sharp, cells));
    println!(
        "off by {simple:.3} of the water, or {coarse:.4} if sharp, {fine:.4} if twice as fine"
    );
    assert!(coarse < 0.08 && coarse < 0.2 * simple && fine < 0.4 * coarse);
}

/// How far off a long and low wave is after it has gone once around, by its height.
fn ripple(cells: u32) -> f64 {
    let gpu = lavapipe();
    let floor = Floor::canal(cells, 100.0 / cells as f32, |_| -1.0);
    let mut settings = ShallowSettings::new(&floor, 1.0);
    settings.shores[0] = [Shore::Wrap; 2];
    let speed = libm::sqrt(f64::from(settings.gravity));
    let steps = (100.0 / speed / f64::from(settings.time_step)).round();
    settings.time_step = (100.0 / speed / steps) as f32;
    // So low that its own height doesn't matter.
    let high = 1e-5;
    let shape = |x: f32| high * libm::sin(TAU * f64::from(x) / 100.0);
    let places: Vec<f32> = floor.places().map(|at| at.x).collect();
    let mut start: Vec<f32> = places.iter().map(|x| shape(*x) as f32).collect();
    start.extend(places.iter().map(|x| (speed * shape(*x)) as f32));
    start.resize(cells as usize * 3, 0.0);
    let mut water = Shallow::new(&gpu, settings, floor, |_| 0.0).expect("valid settings");
    submit(&gpu, |encoder| {
        water
            .encode_values(&gpu, encoder, &start)
            .expect("the size is right");
        water.encode(&gpu, encoder, steps as u32);
    });
    let got = read(&gpu, water.values(), 0, cells as usize);
    let off = got
        .iter()
        .zip(places)
        .map(|(got, x)| (got - shape(x)).abs());
    off.sum::<f64>() / f64::from(cells) / high
}

#[test]
fn low_waves_go_as_fast_as_the_formula_says() {
    let [coarse, fine] = [100, 200].map(ripple);
    let order = libm::log2(coarse / fine);
    println!("off by {coarse:.1e} and {fine:.1e}, order {order:.2}");
    assert!(coarse < 6e-3 && order > 1.8);
}

#[test]
fn swells_come_in_and_leave() {
    let gpu = lavapipe();
    let floor = Floor::canal(400, 1.0, |_| -10.0);
    let mut settings = ShallowSettings::new(&floor, 10.0);
    let long = 80.0;
    let speed = libm::sqrtf(settings.gravity * 10.0);
    // One wave, with a smooth beginning and end.
    let signal = Signal {
        frequency: 0.0,
        phase: 0.25,
        start: 3.0 * long / speed,
        envelope: Envelope::Burst {
            length: long / speed,
            again: None,
        },
    };
    settings.shores[0] = [
        Shore::Swell {
            height: 0.05,
            signal,
        },
        Shore::Open,
    ];
    let step = settings.time_step;
    let mut water = Shallow::new(&gpu, settings, floor, |_| 0.0).expect("valid settings");
    run(
        &gpu,
        &mut water,
        ((3.0 * long + 200.0) / speed / step) as u32,
    );
    let highest = |water: &Shallow| {
        let got = read(&gpu, water.values(), 0, 400);
        got.iter()
            .fold(0.0, |most: f64, level| most.max(level.abs()))
    };
    let there = highest(&water);
    run(&gpu, &mut water, (600.0 / speed / step) as u32);
    let left = highest(&water);
    println!("a wave of 0.05 is {there:.5} high, and {left:.1e} is left of it");
    assert!((there / 0.05 - 1.0).abs() < 5e-3 && left < 1e-3 * 0.05);
}

/// How much higher a single wave runs up a beach than the formula says, as a part of that.
fn climbs(gpu: &GpuContext, height: f64) -> f64 {
    let (slope, toe) = (0.2, 50.0);
    let floor = Floor::canal(2400, 0.025, |x| ((x - toe) * slope - 1.0).max(-1.0));
    let mut settings = ShallowSettings::new(&floor, 1.0 + 2.0 * height as f32);
    settings.shores[0][0] = Shore::Open;
    // Its front, where it is a twentieth as high, is at the foot of the beach.
    let sharp = libm::sqrt(0.75 * height);
    let top = f64::from(toe) - libm::acosh(libm::sqrt(20.0)) / sharp;
    let wave = |x: f32| {
        let part = 1.0 / libm::cosh(sharp * (f64::from(x) - top));
        height * part * part
    };
    let gravity = f64::from(settings.gravity);
    let speed = |depth: f64| 2.0 * libm::sqrt(gravity * depth);
    let mut water = Shallow::new(gpu, settings, floor.clone(), |_| 0.0).expect("good settings");
    let places = || floor.places().zip(floor.heights().iter().copied());
    let levels = places().map(|(at, ground)| ground.max(wave(at.x) as f32));
    let flows = places().map(|(at, ground)| {
        let still = -f64::from(ground.min(0.0));
        let depth = if ground < 0.0 {
            still + wave(at.x)
        } else {
            0.0
        };
        (depth * (speed(depth) - speed(still))) as f32
    });
    let sideways = places().map(|_| 0.0);
    let values: Vec<f32> = levels.chain(flows).chain(sideways).collect();
    submit(gpu, |encoder| {
        water.encode_values(gpu, encoder, &values).expect("as many");
    });
    let mut highest = 0.0;
    while water.time() < 20.0 {
        run(gpu, &mut water, 16);
        let values = read(gpu, water.values(), 0, 2400);
        let wet = places()
            .zip(&values)
            .filter(|((_, ground), level)| **level - f64::from(*ground) > 1e-3);
        highest = wet.map(|(_, &level)| level).fold(highest, f64::max);
    }
    let known = known::run_up(1.0, height, slope.into()).expect("a low wave");
    highest / known - 1.0
}

#[test]
fn waves_run_up_a_beach_as_synolakis_said() {
    let gpu = lavapipe();
    let more = [0.02, 0.1].map(|height| {
        let more = climbs(&gpu, height);
        println!(
            "a wave of {height} depths climbs {:+.2} % higher",
            100.0 * more
        );
        more
    });
    // The formula is for low waves. Others get higher, by about as much as they are high (Li and
    // Raichlen 2001).
    assert!(more[0].abs() < 0.04, "{more:?}");
    assert!(more[0] < more[1] && more[1] < 0.1, "{more:?}");
}

#[test]
fn rough_ground_slows_water_as_manning_said() {
    // On a slope, water gets as fast as its friction allows.
    let gpu = lavapipe();
    let slope = 0.001;
    let floor = Floor::canal(800, 5.0, |x| -slope * x);
    let mut settings = ShallowSettings::new(&floor, 1.5);
    settings.roughness = 0.03;
    let mut water =
        Shallow::new(&gpu, settings, floor, |at| 1.0 - slope * at.x).expect("valid settings");
    // Long enough for it to get up to speed in the middle, and too short for the ends to matter.
    run(&gpu, &mut water, 500);
    println!("after {:.0} seconds", water.time());
    let got = read(&gpu, water.values(), 0, 2400);
    let depth = got[400] + f64::from(slope) * 2002.5;
    let speed = got[1200] / depth;
    let expected = libm::pow(depth, 2.0 / 3.0) * libm::sqrt(f64::from(slope)) / 0.03;
    close("speed", speed, expected, 0.02);
}

#[test]
fn runs_repeat_and_can_be_split() {
    let gpu = lavapipe();
    let end = |parts: &[u32]| {
        let floor = Floor::sea([50, 40], 1.0, |at| 0.05 * at.x - 1.5);
        let mut settings = ShallowSettings::new(&floor, 2.0);
        settings.roughness = 0.02;
        let signal = Signal::tone(0.1);
        settings.shores[0] = [
            Shore::Swell {
                height: 0.3,
                signal,
            },
            Shore::Open,
        ];
        let mut water = Shallow::new(&gpu, settings, floor, |_| 0.0).expect("valid settings");
        water.splash(Vec2::new(10.0, 20.0), 5.0, 0.4);
        for steps in parts {
            run(&gpu, &mut water, *steps);
        }
        read(&gpu, water.values(), 0, 50 * 40 * 3)
    };
    let one = end(&[150]);
    assert!(one.iter().all(|value| value.is_finite()));
    assert!(one == end(&[150]) && one == end(&[1, 80, 69]));
}

#[test]
fn bad_settings_are_refused() {
    let gpu = lavapipe();
    let refuse = |change: fn(&mut ShallowSettings)| {
        let floor = Floor::sea([32, 32], 1.0, |_| -1.0);
        let mut settings = ShallowSettings::new(&floor, 1.0);
        change(&mut settings);
        Shallow::new(&gpu, settings, floor, |_| 0.0).err()
    };
    assert!(refuse(|_| {}).is_none());
    assert!(matches!(
        refuse(|s| s.time_step *= 2.5),
        Some(FieldError::TimeStep { .. })
    ));
    assert!(matches!(
        refuse(|s| s.shores[1][0] = Shore::Wrap),
        Some(FieldError::Wrap(1))
    ));
    assert!(refuse(|s| s.gravity = -1.0).is_some());
}
