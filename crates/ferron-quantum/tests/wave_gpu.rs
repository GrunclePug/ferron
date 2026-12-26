//! The matter wave on the GPU against the plain one, and against formulas.
#![cfg(feature = "gpu")]

use std::f64::consts::TAU;

use ferron_gpu::GpuContext;
use ferron_quantum::{
    Complex, Drive, Gauge, Magnet, PlainWave, Splitting, Totals, Touch, Tube, Wave, WaveSettings,
};

fn device() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

fn run(gpu: &GpuContext, wave: &mut Wave, steps: u32) {
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    wave.encode(gpu, &mut encoder, steps);
    gpu.queue.submit(Some(encoder.finish()));
}

fn small(field: &[Complex]) -> Vec<[f32; 2]> {
    field.iter().map(|a| [a.re as f32, a.im as f32]).collect()
}

/// A packet at a place with a momentum.
fn packet(at: [f64; 3], wide: f64, momentum: [f64; 3]) -> impl Fn([f64; 3]) -> Complex {
    move |place| {
        let [mut square, mut turn] = [0.0; 2];
        for axis in 0..3 {
            let away = place[axis] - at[axis];
            square += away * away;
            turn += momentum[axis] * away;
        }
        Complex::turned(libm::exp(-square / (4.0 * wide * wide)), turn)
    }
}

/// The distance between two states, and between their totals.
fn compare(plain: &PlainWave, wave: &mut Wave, gpu: &GpuContext) -> (f64, Totals, Totals) {
    let field = wave.read_field(gpu).expect("the device works");
    let off: f64 = plain
        .field()
        .iter()
        .zip(&field)
        .map(|(a, b)| (*a - Complex::new(b[0].into(), b[1].into())).power())
        .sum();
    let off = libm::sqrt(off * plain.settings().volume());
    let totals = wave.read_totals(gpu).expect("the device works");
    (off, plain.totals(), totals)
}

type Case = ([u32; 3], Splitting, bool, bool);

#[test]
fn agrees_with_the_plain_version_on_a_line_and_in_2d() {
    agrees(&[
        ([256, 1, 1], Splitting::Strang, true, false),
        ([32, 64, 1], Splitting::Strang, true, false),
        ([64, 32, 1], Splitting::Yoshida, false, false),
        ([64, 64, 1], Splitting::BlanesMoan, false, false),
        ([64, 32, 1], Splitting::Chin, true, false),
        ([64, 64, 1], Splitting::Strang, true, true),
        ([64, 32, 1], Splitting::Yoshida, false, true),
    ]);
}

#[test]
fn agrees_with_the_plain_version_in_3d() {
    agrees(&[
        ([32, 16, 32], Splitting::Strang, true, false),
        ([32, 16, 32], Splitting::Chin, false, false),
    ]);
}

#[test]
fn agrees_with_the_plain_version_in_3d_with_a_magnet() {
    agrees(&[([16, 32, 32], Splitting::Strang, true, true)]);
}

fn agrees(cases: &[Case]) {
    let gpu = device();
    let tube = Tube {
        at: [0.5, 0.3],
        radius: 0.7,
        flux: 2.0,
    };
    let magnet = Magnet {
        field: [0.1, -0.2, 0.3],
        tubes: vec![tube],
        gauge: Gauge::Round,
    };
    for (size, splitting, open, turns) in cases.iter().copied() {
        let mut settings = WaveSettings::new(size, 0.4);
        settings.splitting = splitting;
        settings.time_step = 0.03;
        settings.mass = 1.3;
        if open {
            settings.margins = [[2.0, 1.5], [1.5, 0.0], [0.0, 2.0]];
        }
        if turns {
            settings.magnet = magnet.clone();
            settings.magnet.field = if size[2] == 1 {
                [0.0, 0.0, 0.4]
            } else {
                magnet.field
            };
        }
        let start = settings.sample(packet([0.4, 0.0, -0.2], 0.8, [1.5, 0.7, -0.4]));
        let potential = settings.sample(|[x, y, z]| {
            0.2 * x * x + 0.3 * y * y + 0.1 * z * z - libm::exp(-x * x - (y - 1.0) * (y - 1.0))
        });
        let mut plain =
            PlainWave::new(settings.clone(), start.clone(), potential.clone()).expect("it fits");
        let mut wave = Wave::new(&gpu, settings, &small(&start), &potential).expect("it fits");
        plain.step(60);
        // The same in two parts.
        run(&gpu, &mut wave, 23);
        run(&gpu, &mut wave, 37);
        let (off, a, b) = compare(&plain, &mut wave, &gpu);
        println!(
            "{size:?} {splitting:?}, magnet {turns}: off by {off:.1e}, norm {:.7} + {:.7}, energy {:.6} + {:.6}",
            b.norm, b.caught, b.kinetic, b.potential
        );
        assert!(off < 1.2e-5);
        // A few parts in a hundred million for each motion.
        let motions = 60.0 * f64::from(splitting.motions());
        assert!((b.norm + b.caught - 1.0).abs() < 8e-8 * motions);
        let numbers = |t: &Totals| {
            let mut all = vec![t.norm, t.caught, t.kinetic, t.potential];
            all.extend(t.position.iter().chain(&t.spread).chain(&t.momentum));
            all
        };
        for (a, b) in numbers(&a).iter().zip(numbers(&b)) {
            assert!((a - b).abs() < 2e-5, "{a} and {b}");
        }
    }
}

/// The total chance after many steps, in a bowl and with nothing around.
#[test]
fn the_norm_stays_for_a_long_time() {
    let gpu = device();
    for (size, height) in [([64, 64, 1], 0.5), ([128, 1, 1], 0.0)] {
        let mut settings = WaveSettings::new(size, 0.25);
        settings.time_step = 0.02;
        let start = settings.sample(packet([1.0, 0.0, 0.0], 0.8, [0.7, 0.0, 0.0]));
        let potential = settings.sample(|[x, y, _]| height * (x * x + y * y));
        let mut wave = Wave::new(&gpu, settings, &small(&start), &potential).expect("it fits");
        let first = wave.read_totals(&gpu).expect("the device works");
        for _ in 0..10 {
            run(&gpu, &mut wave, 1000);
        }
        let last = wave.read_totals(&gpu).expect("the device works");
        let energy = |t: &Totals| t.kinetic + t.potential;
        println!(
            "{size:?}: after 10000 steps the norm is off by {:.1e}, the energy by {:.1e}",
            last.norm - first.norm,
            energy(&last) / energy(&first) - 1.0
        );
        assert!((last.norm - first.norm).abs() < 3e-4);
        assert!((energy(&last) / energy(&first) - 1.0).abs() < 5e-4);
    }
}

/// On a spring, the mean follows a force as if the particle were a ball.
#[test]
fn a_force_that_turns_drives_the_mean() {
    let gpu = device();
    let mut settings = WaveSettings::new([128, 1, 1], 0.25);
    settings.time_step = 0.02;
    for splitting in [Splitting::Strang, Splitting::Chin] {
        settings.splitting = splitting;
        let start = settings.sample(packet([0.0; 3], libm::sqrt(0.5), [0.0; 3]));
        let potential = settings.sample(|[x, _, _]| 0.5 * x * x);
        let mut wave =
            Wave::new(&gpu, settings.clone(), &small(&start), &potential).expect("it fits");
        let force = 0.3;
        wave.set_drive(
            &gpu,
            Some(Drive {
                along: [1.0, 0.0, 0.0],
                force,
                frequency: 1.0,
            }),
        );
        let mut worst: f64 = 0.0;
        for steps in [113, 200, 312] {
            run(&gpu, &mut wave, steps);
            let place = wave.read_totals(&gpu).expect("the device works").position[0];
            // In step with the spring, it swings wider and wider.
            let expected = 0.5 * force * wave.time() * libm::sin(wave.time());
            println!("{splitting:?}: at {place:.5}, by formula {expected:.5}");
            worst = worst.max((place - expected).abs());
        }
        assert!(worst < 1e-3);
    }
}

#[test]
fn what_the_pointer_holds_is_a_part_of_the_potential() {
    let gpu = device();
    let settings = WaveSettings::new([64, 32, 1], 0.4);
    let start = settings.sample(packet([-3.0, 0.0, 0.0], 1.0, [1.5, 0.0, 0.0]));
    let touch = Touch {
        at: [1.0, 0.5, 0.0],
        width: 0.9,
        energy: 2.5,
    };
    let bump = |[x, y, _]: [f64; 3]| {
        let square = (x - 1.0) * (x - 1.0) + (y - 0.5) * (y - 0.5);
        2.5 * libm::exp(-0.5 * square / 0.81)
    };
    let mut plain =
        PlainWave::new(settings.clone(), start.clone(), settings.sample(bump)).expect("it fits");
    let nothing = vec![0.0; settings.cells()];
    let mut wave = Wave::new(&gpu, settings, &small(&start), &nothing).expect("it fits");
    // Something else first, to see that it can start again.
    run(&gpu, &mut wave, 11);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    wave.restart(&gpu, &mut encoder, &small(&start))
        .expect("it fits");
    gpu.queue.submit(Some(encoder.finish()));
    wave.set_touch(Some(touch));
    run(&gpu, &mut wave, 40);
    plain.step(40);
    let (off, a, b) = compare(&plain, &mut wave, &gpu);
    println!(
        "with a bump off by {off:.1e}, potential {:.6} and {:.6}",
        a.potential, b.potential
    );
    assert!(off < 1e-5 && (a.potential - b.potential).abs() < 1e-5);
}

/// A wall with two slits, and a thin coil behind it. The wave never gets into the coil, and still
/// the stripes on the screen move by its flux (Aharonov and Bohm, 1959).
#[test]
fn a_flux_that_nothing_touches_moves_the_stripes() {
    let gpu = device();
    let mut settings = WaveSettings::new([256, 128, 1], 0.5);
    settings.time_step = 0.1;
    settings.margins = [[10.0, 16.0], [8.0, 8.0], [0.0; 2]];
    let coil = Tube {
        at: [-12.0, 0.0],
        radius: 0.6,
        flux: 1.0,
    };
    let run_with = |open: [bool; 2], flux: f64, gauge: Gauge| -> Vec<[f32; 2]> {
        let mut settings = settings.clone();
        settings.magnet = Magnet {
            field: [0.0; 3],
            tubes: vec![Tube { flux, ..coil }],
            gauge,
        };
        let wall = |[x, y, _]: [f64; 3]| {
            let slit = |middle: f64| (y - middle).abs() < 2.0;
            let gap = (open[0] && slit(-6.0)) || (open[1] && slit(6.0));
            let solid = (x + 16.0).abs() < 1.0 && !gap;
            // A shield around the coil, in the shadow between the slits.
            let shield = (x - coil.at[0]).abs() < 4.0 && y.abs() < 3.0;
            if solid || shield { 12.0 } else { 0.0 }
        };
        // Two vector potentials for the same field turn the phase in different ways.
        let start = packet([-36.0, 0.0, 0.0], 6.0, [1.6, 0.0, 0.0]);
        let start = settings.sample(|at| {
            let around = libm::atan2(coil.at[1] - at[1], coil.at[0] - at[0]);
            let turn = if gauge == Gauge::Round {
                flux * around / TAU
            } else {
                0.0
            };
            start(at) * Complex::turned(1.0, turn)
        });
        let potential = settings.sample(wall);
        let mut wave = Wave::new(&gpu, settings, &small(&start), &potential).expect("it fits");
        run(&gpu, &mut wave, 450);
        wave.read_field(&gpu).expect("the device works")
    };
    // One column of the grid as the screen.
    let screen = |field: &[[f32; 2]]| -> Vec<Complex> {
        let column = 200;
        let at = |row: usize| field[row * 256 + column];
        (0..128)
            .map(|row| Complex::new(at(row)[0].into(), at(row)[1].into()))
            .collect()
    };
    let [low, high] =
        [[true, false], [false, true]].map(|open| screen(&run_with(open, 0.0, Gauge::Round)));
    let middle = |pattern: &[f64]| pattern[34..94].to_vec();
    let mut worst: f64 = 0.0;
    for flux in [0.0, 1.5, 3.0] {
        let [round, straight] = [Gauge::Round, Gauge::Straight].map(|gauge| -> Vec<f64> {
            let both = screen(&run_with([true; 2], flux, gauge));
            both.iter().map(|value| value.power()).collect()
        });
        let expected: Vec<f64> = low
            .iter()
            .zip(&high)
            .map(|(a, b)| (*a + *b * Complex::turned(1.0, -flux)).power())
            .collect();
        let size: f64 = middle(&expected).iter().sum();
        let off = |a: &[f64], b: &[f64]| {
            let pairs = middle(a).into_iter().zip(middle(b));
            pairs.map(|(a, b)| (a - b).abs()).sum::<f64>() / size
        };
        let [formula, gauges] = [off(&round, &expected), off(&round, &straight)];
        let still = off(
            &expected,
            &low.iter()
                .zip(&high)
                .map(|(a, b)| (*a + *b).power())
                .collect::<Vec<_>>(),
        );
        println!(
            "flux {flux}: off by {formula:.3}, gauges differ by {gauges:.1e}, moved {still:.2}"
        );
        worst = worst.max(formula);
        assert!(gauges < 0.01);
    }
    assert!(worst < 0.02);
}

#[test]
fn the_same_start_gives_the_same_wave() {
    let gpu = device();
    let once = || {
        let mut settings = WaveSettings::new([64, 64, 1], 0.4);
        settings.margins[0] = [2.0; 2];
        let start = settings.sample(packet([0.0; 3], 1.0, [1.0, 0.4, 0.0]));
        let potential = settings.sample(|[x, y, _]| 0.1 * x * y);
        let mut wave = Wave::new(&gpu, settings, &small(&start), &potential).expect("it fits");
        run(&gpu, &mut wave, 50);
        wave.read_field(&gpu).expect("the device works")
    };
    assert!(once() == once());
}

#[test]
fn settings_that_make_no_sense_are_errors() {
    let gpu = device();
    let good = WaveSettings::new([16, 16, 1], 0.5);
    let start = vec![[1.0, 0.0]; 256];
    let rest = vec![0.0; 256];
    let fails = |settings: WaveSettings| Wave::new(&gpu, settings, &start, &rest).err().is_some();
    assert!(!fails(good.clone()));
    let mut bad = vec![good.clone(); 5];
    bad[0].size = [12, 16, 1];
    bad[1].spacing = 0.0;
    bad[2].margins[1] = [5.0, 5.0];
    bad[3].size = [32, 16, 1];
    bad[4].splitting = Splitting::Chin;
    bad[4].magnet.field = [0.0, 0.0, 1.0];
    for bad in bad {
        assert!(fails(bad));
    }
}
