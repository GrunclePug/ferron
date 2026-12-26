//! The plain matter wave against formulas.

use std::f64::consts::{PI, TAU};

use ferron_quantum::{
    Complex, Magnet, PlainWave, Splitting, WaveSettings, known, lowest_energy, nuclei,
};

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

fn wave(
    settings: &WaveSettings,
    start: impl Fn([f64; 3]) -> Complex,
    potential: impl Fn([f64; 3]) -> f64,
) -> PlainWave {
    PlainWave::new(
        settings.clone(),
        settings.sample(start),
        settings.sample(potential),
    )
    .expect("the settings make sense")
}

/// What two states have in common.
fn overlap(a: &[Complex], b: &[Complex], settings: &WaveSettings) -> Complex {
    a.iter().zip(b).map(|(a, b)| a.conj() * *b).sum::<Complex>() * settings.volume()
}

#[test]
fn a_free_packet_spreads_as_it_should() {
    for size in [[512, 1, 1], [128, 128, 1], [64, 64, 64]] {
        let mut settings = WaveSettings::new(size, 0.5);
        settings.mass = 1.7;
        settings.time_step = 0.5;
        let wide = 1.6;
        let mut wave = wave(
            &settings,
            packet([-2.0, 0.0, 0.0], wide, [1.0, 0.0, 0.0]),
            |_| 0.0,
        );
        wave.step(10);
        let totals = wave.totals();
        let expected = known::spread(wide, settings.mass, wave.time());
        let place = -2.0 + wave.time() / settings.mass;
        println!(
            "{size:?}: {:.9} wide at {:.9}, by formula {expected:.9} at {place:.9}",
            totals.spread[0], totals.position[0]
        );
        // In 3D the grid is small, so that a little of the packet's end is cut off.
        let limit = if size[2] > 1 { 1e-5 } else { 1e-9 };
        assert!((totals.spread[0] - expected).abs() < limit);
        assert!((totals.position[0] - place).abs() < limit);
        assert!((totals.norm - 1.0).abs() < 1e-12);
    }
}

/// The chances for all momenta add up, and their mean is the momentum.
#[test]
fn momenta_are_chances_too() {
    let settings = WaveSettings::new([64, 32, 1], 0.5);
    let wave = wave(
        &settings,
        packet([1.0, -0.5, 0.0], 1.5, [1.1, -0.6, 0.0]),
        |_| 0.0,
    );
    let chances = settings.momenta(wave.field());
    let sum: f64 = chances.iter().sum();
    let mean = |axis: usize| -> f64 {
        let parts = chances.iter().enumerate();
        parts
            .map(|(i, part)| part * settings.momentum(i)[axis])
            .sum()
    };
    println!("sum {sum:.9}, mean {:.6} {:.6}", mean(0), mean(1));
    assert!((sum - 1.0).abs() < 1e-9);
    assert!((mean(0) - 1.1).abs() < 1e-4 && (mean(1) + 0.6).abs() < 1e-4);
}

/// States on a spring only turn their phase, as fast as their energy says.
#[test]
fn a_spring_has_its_levels() {
    let mut settings = WaveSettings::new([64, 64, 1], 0.3);
    settings.splitting = Splitting::Chin;
    settings.time_step = 0.02;
    let bowl = |[x, y, _]: [f64; 3]| 0.5 * (x * x + 4.0 * y * y);
    for numbers in [[0, 0], [1, 0], [3, 1], [0, 2]] {
        let state = |[x, y, _]: [f64; 3]| -> Complex {
            let one = known::oscillator(numbers[0], 1.0, 1.0, x);
            (one * known::oscillator(numbers[1], 2.0, 1.0, y)).into()
        };
        let mut wave = wave(&settings, state, bowl);
        let start = wave.field().to_vec();
        let totals = wave.totals();
        wave.step(50);
        let same = overlap(&start, wave.field(), &settings);
        let energy = f64::from(numbers[0]) + 0.5 + 2.0 * (f64::from(numbers[1]) + 0.5);
        let turned = -same.angle() / wave.time();
        // Whole turns can't be seen.
        let turned = turned + ((energy - turned) * wave.time() / TAU).round() * TAU / wave.time();
        println!(
            "{numbers:?}: energy {:.9}, turns with {turned:.9}, by formula {energy}",
            totals.kinetic + totals.potential
        );
        assert!((totals.kinetic + totals.potential - energy).abs() < 1e-7);
        assert!((turned - energy).abs() < 1e-7);
        assert!((same.size() - 1.0).abs() < 1e-9);
    }
}

/// Between two walls that are high but not hard, the levels follow from a formula with a cosine.
#[test]
fn a_box_has_its_levels() {
    let mut settings = WaveSettings::new([1024, 1, 1], 1.0 / 16.0);
    settings.time_step = 0.002;
    let [height, half] = [30.0, 2.0];
    // The edges lie between cells.
    let walls = |[x, _, _]: [f64; 3]| if x.abs() < half { 0.0 } else { height };
    // Inside: cos(kx), and outside: exp(-qx), with k tan(ka) = q.
    let level = |number: f64| {
        let [mut low, mut high] = [number * PI / 2.0 / half, (number + 1.0) * PI / 2.0 / half];
        for _ in 0..60 {
            let k = 0.5 * (low + high);
            let q = libm::sqrt((2.0 * height - k * k).max(0.0));
            let turn = k * half - number * PI / 2.0;
            if k * libm::tan(turn) < q {
                low = k
            } else {
                high = k
            }
        }
        0.5 * low * low
    };
    for number in [0, 1, 2, 4] {
        let energy = level(f64::from(number));
        let k = libm::sqrt(2.0 * energy);
        let q = libm::sqrt(2.0 * (height - energy));
        let odd = number % 2 == 1;
        let state = |[x, _, _]: [f64; 3]| -> Complex {
            let shape = |x: f64| if odd { libm::sin(x) } else { libm::cos(x) };
            let value = if x.abs() < half {
                shape(k * x)
            } else {
                let side = if odd { x.signum() } else { 1.0 };
                side * shape(k * half) * libm::exp(-q * (x.abs() - half))
            };
            value.into()
        };
        let mut wave = wave(&settings, state, walls);
        let start = wave.field().to_vec();
        wave.step(500);
        let same = overlap(&start, wave.field(), &settings);
        let turned = -same.angle() / wave.time();
        let turned = turned + ((energy - turned) * wave.time() / TAU).round() * TAU / wave.time();
        println!("level {number}: {turned:.5}, by formula {energy:.5}");
        assert!((turned / energy - 1.0).abs() < 3e-3);
        assert!(same.size() > 0.9999);
    }
}

/// A nucleus on a grid: the lowest level is exact, and the next ones are close.
#[test]
fn hydrogen_has_its_levels() {
    for (axes, size, spacing) in [(3, [64, 64, 64], 0.5), (2, [128, 128, 1], 0.25)] {
        let mut settings = WaveSettings::new(size, spacing);
        settings.time_step = 0.01;
        let potential = nuclei(&settings, &[(1.0, [0; 3])]);
        let lowest = lowest_energy(axes, 1.0, 1.0);
        // The next level is a quarter of the lowest one in 3D, and a ninth in 2D.
        let next = if axes == 3 {
            lowest / 4.0
        } else {
            lowest / 9.0
        };
        let fade = libm::sqrt(-2.0 * next);
        let first = |at: [f64; 3]| libm::exp(-libm::sqrt(-2.0 * lowest) * far(at));
        let up = |at: [f64; 3]| at[0] * libm::exp(-fade * far(at));
        for (name, state, energy, limit) in [
            ("lowest", &first as &dyn Fn([f64; 3]) -> f64, lowest, 2e-4),
            ("next", &up, next, 6e-3),
        ] {
            let field = settings.sample(|at| state(at).into());
            let wave = PlainWave::new(settings.clone(), field, potential.clone());
            let totals = wave.expect("the settings make sense").totals();
            let found = totals.kinetic + totals.potential;
            println!("{axes}D, {name}: {found:.6}, by formula {energy:.6}");
            assert!((found / energy - 1.0).abs() < limit);
        }
    }
}

fn far([x, y, z]: [f64; 3]) -> f64 {
    // A flat world is in the plane through the nucleus.
    libm::sqrt(x * x + y * y + z * z)
}

/// What gets through is the sum over all waves of the packet.
#[test]
fn packets_tunnel_as_much_as_their_waves() {
    let [height, width, mass] = [1.0, 1.0, 1.0];
    for hill in [true, false] {
        for speed in [0.8, 1.2, 1.7] {
            let mut settings = WaveSettings::new([4096 / 2, 1, 1], 0.125);
            settings.time_step = 0.02;
            settings.splitting = if hill {
                Splitting::Chin
            } else {
                Splitting::Strang
            };
            let barrier = |[x, _, _]: [f64; 3]| {
                if hill {
                    let cosh = libm::cosh(x / width);
                    height / (cosh * cosh)
                } else if x.abs() < width {
                    height
                } else {
                    0.0
                }
            };
            let wide = 5.0;
            let mut wave = wave(
                &settings,
                packet([-40.0, 0.0, 0.0], wide, [speed, 0.0, 0.0]),
                barrier,
            );
            wave.step((80.0 / speed / settings.time_step) as u32);
            let beyond: f64 = wave
                .field()
                .iter()
                .enumerate()
                .filter(|(i, _)| settings.along(0, *i) > 5.0)
                .map(|(_, value)| value.power() * settings.volume())
                .sum();
            // The chance for each wave is a bell curve around its speed.
            let bell = 1.0 / (2.0 * wide);
            let expected: f64 = (-600..=600)
                .map(|step| {
                    let off = f64::from(step) * 0.01;
                    let k = speed + off * bell;
                    let energy = k * k.abs() / (2.0 * mass);
                    let through = if hill {
                        known::through_hill(energy, height, width, mass)
                    } else {
                        known::through_wall(energy, height, 2.0 * width, mass)
                    };
                    through * libm::exp(-0.5 * off * off) * 0.01 / libm::sqrt(TAU)
                })
                .sum();
            println!("hill {hill}, speed {speed}: {beyond:.6}, by formula {expected:.6}");
            let limit = if hill { 2e-5 } else { 1.5e-3 };
            assert!((beyond - expected).abs() < limit);
        }
    }
}

/// Means move as Newton says, with the mean force (Ehrenfest, 1927).
#[test]
fn means_follow_newton() {
    let mut settings = WaveSettings::new([64, 64, 1], 0.25);
    settings.mass = 1.4;
    settings.time_step = 0.004;
    settings.splitting = Splitting::BlanesMoan;
    let bowl = |[x, y, _]: [f64; 3]| 0.1 * x * x * x * x + 0.5 * y * y + 0.2 * x * y * y;
    let slope = |[x, y, _]: [f64; 3]| [0.4 * x * x * x + 0.2 * y * y, y + 0.4 * x * y];
    let mut wave = wave(
        &settings,
        packet([1.0, -0.8, 0.0], 0.6, [0.3, 0.9, 0.0]),
        bowl,
    );
    let mut worst: f64 = 0.0;
    for _ in 0..5 {
        wave.step(40);
        let before = wave.totals();
        wave.step(1);
        let now = wave.totals();
        let mut force = [0.0; 2];
        for (i, value) in wave.field().iter().enumerate() {
            let slope = slope(settings.place(i));
            for axis in 0..2 {
                force[axis] -= value.power() * settings.volume() * slope[axis];
            }
        }
        wave.step(1);
        let after = wave.totals();
        for axis in 0..2 {
            let span = 2.0 * settings.time_step;
            let speed = (after.position[axis] - before.position[axis]) / span;
            let push = (after.momentum[axis] - before.momentum[axis]) / span;
            worst = worst.max((speed - now.momentum[axis] / settings.mass).abs());
            worst = worst.max((push - force[axis]).abs());
        }
    }
    println!("speeds and forces are off by {worst:.1e}");
    assert!(worst < 2e-5);
}

/// How the error falls when steps get shorter.
#[test]
fn steps_have_their_order() {
    let run = |splitting, steps: u32| {
        let mut settings = WaveSettings::new([64, 32, 1], 0.4);
        settings.splitting = splitting;
        settings.time_step = 2.0 / f64::from(steps);
        // A crystal, which goes on smoothly at the ends.
        let turn = TAU / 6.4;
        let crystal = |[x, y, _]: [f64; 3]| {
            let [x, y] = [x, y].map(|x| libm::cos(turn * x));
            2.0 * x + 1.5 * y + x * y
        };
        let start = packet([1.0, 0.5, 0.0], 0.8, [0.4, 0.0, 0.0]);
        let mut wave = wave(&settings, start, crystal);
        wave.step(steps);
        wave
    };
    let exact = run(Splitting::BlanesMoan, 800);
    for (splitting, steps, order) in [
        (Splitting::Strang, 40, 2.0),
        (Splitting::Yoshida, 40, 4.0),
        (Splitting::BlanesMoan, 20, 4.0),
        (Splitting::Chin, 20, 4.0),
    ] {
        let errors = [steps, 2 * steps].map(|steps| {
            let wave = run(splitting, steps);
            let off = wave.field().iter().zip(exact.field());
            let off: f64 = off.map(|(a, b)| (*a - *b).power()).sum();
            libm::sqrt(off * wave.settings().volume())
        });
        let found = libm::log2(errors[0] / errors[1]);
        println!(
            "{splitting:?}: {:.1e} and {:.1e} with half the step, order {found:.2}",
            errors[0], errors[1]
        );
        // The largest part of the error of Blanes and Moan's step is so small that others show.
        let most = if splitting == Splitting::BlanesMoan {
            6.5
        } else {
            order + 0.35
        };
        assert!((order - 0.2..most).contains(&found), "{found}");
    }
}

/// In a magnetic field, a packet of the right width goes around in a circle, and stays as it is.
#[test]
fn a_charge_goes_around_in_circles() {
    let mut settings = WaveSettings::new([64, 64, 1], 0.3);
    let field = 1.0;
    settings.magnet = Magnet {
        field: [0.0, 0.0, field],
        ..Magnet::default()
    };
    let round = TAU / field;
    let steps = 157;
    settings.time_step = round / 4.0 / f64::from(steps);
    // Around the middle, half of the momentum is in the vector potential.
    let speed = 2.0;
    let wide = libm::sqrt(0.5 * 2.0 / field);
    let start = [speed / field, 0.0, 0.0];
    let turn = packet(start, wide, [0.0, -0.5 * speed, 0.0]);
    let mut wave = wave(&settings, turn, |_| 0.0);
    let first = wave.totals();
    let mut worst: f64 = 0.0;
    for quarter in 1..=4 {
        wave.step(steps);
        let totals = wave.totals();
        let angle = -field * wave.time();
        let (sin, cos) = libm::sincos(angle);
        let expected = [start[0] * cos, start[0] * sin];
        println!(
            "after {quarter} quarters at {:.4}, {:.4}, {:.4} wide",
            totals.position[0], totals.position[1], totals.spread[0]
        );
        for (found, expected) in totals.position.into_iter().zip(expected) {
            worst = worst.max((found - expected).abs());
        }
        assert!((totals.spread[0] - first.spread[0]).abs() < 1e-3);
        assert!((totals.kinetic - first.kinetic).abs() < 1e-4);
    }
    println!("the circle is off by {worst:.1e}");
    assert!(worst < 1e-3);
}

/// The strips at the ends take in what comes, and don't send it back.
#[test]
fn open_ends_dont_reflect() {
    for speed in [1.5, 3.0, 6.0] {
        let mut settings = WaveSettings::new([512, 1, 1], 0.1);
        settings.time_step = 0.01;
        settings.margins[0] = [8.0; 2];
        let mut wave = wave(&settings, packet([0.0; 3], 2.0, [speed, 0.0, 0.0]), |_| 0.0);
        wave.step((60.0 / speed / settings.time_step) as u32);
        let totals = wave.totals();
        println!(
            "speed {speed}: {:.1e} is left, {:.6} taken in",
            totals.norm, totals.caught
        );
        assert!((totals.norm + totals.caught - 1.0).abs() < 1e-11);
        assert!(totals.norm < 0.01);
    }
}
