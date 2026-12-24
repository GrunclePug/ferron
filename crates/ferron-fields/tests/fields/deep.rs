//! Deep water against a plain version and against formulas.

use std::f64::consts::{PI, TAU};

use ferron_core::glam::Vec2;
use ferron_fields::{Deep, DeepSettings, FieldError, Hull, known};
use ferron_gpu::GpuContext;

use crate::common::{Complex, close, lavapipe, noise, read, submit, tone, worst};

fn run(gpu: &GpuContext, water: &mut Deep, steps: u32) {
    submit(gpu, |encoder| water.encode(gpu, encoder, steps));
}

fn levels(gpu: &GpuContext, water: &Deep) -> Vec<f64> {
    let [wide, high] = water.settings().size;
    read(gpu, water.levels(), 0, (wide * high) as usize)
}

/// Waves without ends.
fn endless(size: [u32; 2], spacing: f32) -> DeepSettings {
    DeepSettings {
        open: [false; 2],
        ..DeepSettings::new(size, spacing)
    }
}

/// Fourier's sum over a grid, with `sign` in the exponent.
fn sum(size: [usize; 2], values: &[Complex], sign: f64) -> Vec<Complex> {
    let mut sums = vec![];
    for i in 0..values.len() {
        let mut sum = Complex(0.0, 0.0);
        for (j, value) in values.iter().enumerate() {
            let x = (i % size[0]) * (j % size[0]) % size[0];
            let z = (i / size[0]) * (j / size[0]) % size[1];
            let turns = x as f64 / size[0] as f64 + z as f64 / size[1] as f64;
            sum = sum + *value * Complex::turned(sign * TAU * turns);
        }
        sums.push(sum);
    }
    sums
}

/// How the surface moves by its definition: the surface and the potential of each wave, and what
/// kicks them.
#[test]
fn agrees_with_a_plain_sum() {
    let gpu = lavapipe();
    let size = [16, 8];
    let settings = DeepSettings {
        depth: 0.7,
        margin: 0.9,
        current: Vec2::new(0.4, -0.3),
        time_step: 0.07,
        ..DeepSettings::new(size, 0.25)
    };
    let hull = Hull {
        at: Vec2::new(1.3, 0.8),
        velocity: Vec2::new(0.9, 0.4),
        heading: Vec2::new(2.0, 1.0),
        length: 0.8,
        width: 0.3,
        volume: 0.02,
    };
    let (drop, radius, height) = (Vec2::new(2.9, 1.1), 0.35, 0.05);
    let start: Vec<[f32; 2]> = noise(5, 256).chunks(2).map(|c| [c[0], c[1]]).collect();
    let mut water = Deep::new(&gpu, settings.clone()).expect("good settings");
    submit(&gpu, |encoder| {
        water.encode_values(&gpu, encoder, &start).expect("fits");
    });
    water.set_hulls(&[hull]);
    water.drop(drop, radius, height);
    // Over the end of an upload.
    let steps = 70;
    run(&gpu, &mut water, steps);

    let [wide, high] = size.map(|n| n as usize);
    let real = |value: f32| f64::from(value);
    let (dx, dt) = (real(settings.spacing), real(settings.time_step));
    let mut level: Vec<f64> = start.iter().map(|v| real(v[0])).collect();
    let mut push: Vec<f64> = start.iter().map(|v| real(v[1])).collect();
    let wave = |i: usize| {
        let signed = |at: usize, cells: usize| {
            let at = at as f64;
            let cells = cells as f64;
            (if at > cells / 2.0 { at - cells } else { at }) * TAU / (cells * dx)
        };
        [signed(i % wide, wide), signed(i / wide, high)]
    };
    for step in 0..steps {
        let turn = |values: &[f64]| -> Vec<Complex> {
            let values: Vec<Complex> = values.iter().map(|&v| Complex(v, 0.0)).collect();
            sum([wide, high], &values, -1.0)
        };
        let mut a = turn(&level);
        let mut b = turn(&push);
        for i in 0..a.len() {
            let [kx, kz] = wave(i);
            let k = libm::hypot(kx, kz);
            let shortest = i % wide == wide / 2 || i / wide == high / 2;
            if k == 0.0 {
                continue;
            }
            let rises = k * libm::tanh(k * real(settings.depth));
            let falls = real(settings.gravity) + real(settings.tension) * k * k;
            let turning = libm::sqrt(rises * falls);
            let half = |a: Complex, b: Complex| {
                let (sin, cos) = libm::sincos(turning * dt / 2.0);
                [
                    a.times(cos) + b.times(rises / turning * sin),
                    b.times(cos) - a.times(falls / turning * sin),
                ]
            };
            let [mut up, mut on] = half(a[i], b[i]);
            if !shortest {
                let at = |p: Vec2| {
                    Complex::turned(-(kx * (real(p.x) - dx / 2.0) + kz * (real(p.y) - dx / 2.0)))
                };
                let round = |r: f32| libm::exp(-k * k * real(r) * real(r) / 4.0);
                if step == 0 {
                    let cells = PI * real(radius) * real(radius) / (dx * dx);
                    up = up + at(drop).times(real(height) * cells * round(radius));
                }
                let there = hull.at + hull.velocity * settings.time_step * (step as f32 + 0.5);
                let along = hull.heading.normalize();
                let half = (kx * real(along.x) + kz * real(along.y)) * real(hull.length) / 2.0;
                let shape = if half == 0.0 {
                    1.0
                } else {
                    libm::sin(half) / half
                };
                let weight = -dt * real(settings.gravity) * real(hull.volume) / (dx * dx);
                on = on + at(there).times(weight * shape * round(hull.width));
            }
            let [up, on] = half(up, on);
            let carried = if shortest {
                Complex(1.0, 0.0)
            } else {
                let current = settings.current;
                Complex::turned(-(kx * real(current.x) + kz * real(current.y)) * dt)
            };
            a[i] = up * carried;
            b[i] = on * carried;
        }
        let back = |values: &[Complex]| -> Vec<f64> {
            let values = sum([wide, high], values, 1.0);
            values.iter().map(|v| v.0 / values.len() as f64).collect()
        };
        level = back(&a);
        push = back(&b);
        for i in 0..level.len() {
            let near = |at: usize, cells: usize| {
                let near = at.min(cells - 1 - at) as f64 + 0.5;
                (1.0 - near * dx / real(settings.margin)).max(0.0)
            };
            let [x, z] = [near(i % wide, wide), near(i / wide, high)];
            let loss = dt * libm::sqrt(TAU * real(settings.gravity) / real(settings.margin));
            let left = libm::exp(-loss * (x * x + z * z));
            level[i] *= left;
            push[i] *= left;
        }
    }
    let got = read(&gpu, water.values(), 0, 256);
    let expected: Vec<f64> = level
        .iter()
        .zip(&push)
        .flat_map(|(&a, &b)| [a, b])
        .collect();
    let (off, most) = worst(&got, &expected);
    println!("after {steps} steps off by {off:.1e} of {most:.2e}");
    assert!(off < 2e-5 * most);
}

#[test]
fn waves_go_at_the_speed_of_their_length() {
    let gpu = lavapipe();
    let g = 9.81;
    let tension = f64::from(DeepSettings::WATER_TENSION);
    // How long the wave is, how deep the water, and its speed.
    let deep = |long: f64| libm::sqrt(g * long / TAU);
    let cases = [
        ("a swell on the sea", 100.0, f32::INFINITY, deep(100.0)),
        ("a wave in a pond", 1.0, 10.0, deep(1.0)),
        ("a tide in a creek", 400.0, 1.0, libm::sqrt(g)),
        (
            "a wave as long as 4 times the depth",
            4.0,
            1.0,
            deep(4.0) * libm::sqrt(libm::tanh(TAU / 4.0)),
        ),
        ("a tiny ripple", 2e-4, 1.0, libm::sqrt(tension * TAU / 2e-4)),
        // The slowest of all waves on water (Kelvin 1871).
        (
            "the slowest",
            TAU * libm::sqrt(tension / g),
            1.0,
            libm::sqrt(2.0 * libm::sqrt(g * tension)),
        ),
    ];
    // Along x with 8 waves on the grid, and slanted with 3 along x and 4 along z.
    for (name, long, depth, speed) in cases {
        for (size, many) in [([64, 1], [8, 0]), ([32, 32], [3, 4])] {
            let count = libm::hypot(f64::from(many[0]), f64::from(many[1]));
            let spacing = (long * count / f64::from(size[0])) as f32;
            let k = TAU * count / (f64::from(size[0]) * f64::from(spacing));
            let mut settings = DeepSettings {
                depth,
                ..endless(size, spacing)
            };
            settings.time_step = settings.longest_time_step();
            let steps = 100;
            let time = f64::from(settings.time_step) * f64::from(steps);
            let turning = known::water_wave(g, tension, f64::from(depth), k);
            let strength = turning / (k * libm::tanh(k * f64::from(depth)));
            let start: Vec<[f32; 2]> = (0..size[0] * size[1])
                .map(|i| {
                    let [x, z] = [i % size[0], i / size[0]];
                    let turns = f64::from(x * many[0] + z * many[1]) / f64::from(size[0]);
                    let (sin, cos) = libm::sincos(TAU * turns);
                    [cos as f32, (strength * sin) as f32]
                })
                .collect();
            let mut water = Deep::new(&gpu, settings).expect("good settings");
            submit(&gpu, |encoder| {
                water.encode_values(&gpu, encoder, &start).expect("fits");
            });
            run(&gpu, &mut water, steps);
            let row = &levels(&gpu, &water)[..size[0] as usize];
            let (high, phase) = tone(row, f64::from(many[0]) / f64::from(size[0]));
            // cos(kx - far) = sin(kx + phase), and whole turns can't be seen.
            let guess = turning * time;
            let far = guess + libm::remainder(PI / 2.0 - phase - guess, TAU);
            close(name, far / time / k, speed, 4e-4);
            assert!((high - 1.0).abs() < 1e-4, "{high}");
        }
    }
}

/// A drop makes rings. In a sea without ends they are an integral over waves of all lengths.
#[test]
fn rings_spread_as_they_should() {
    let gpu = lavapipe();
    let (radius, height, time) = (0.06, 0.02, 0.8);
    let mut settings = endless([256, 256], 0.02);
    settings.time_step = 0.05;
    let mut water = Deep::new(&gpu, settings).expect("good settings");
    let middle = Vec2::splat(2.56 + 0.01);
    water.drop(middle, radius as f32, height as f32);
    // The drop counts in the middle of the first step.
    run(&gpu, &mut water, 16);
    let time = time - 0.025;
    let tension = f64::from(DeepSettings::WATER_TENSION);
    let formula = |r: f64| {
        let steps = 4000;
        let most = 12.0 / radius;
        let each = most / f64::from(steps);
        let sum: f64 = (0..steps)
            .map(|i| {
                let k = (f64::from(i) + 0.5) * each;
                let turning = known::water_wave(9.81, tension, f64::INFINITY, k);
                let part = libm::exp(-k * k * radius * radius / 4.0);
                k * part * libm::cos(turning * time) * libm::j0(k * r)
            })
            .sum();
        height * radius * radius / 2.0 * sum * each
    };
    let got = levels(&gpu, &water);
    let row = &got[128 * 256..129 * 256];
    let column: Vec<f64> = (0..256).map(|i| got[128 + 256 * i]).collect();
    let (_, most) = worst(row, row);
    let mut off: f64 = 0.0;
    for i in 0..100 {
        let expected = formula(0.02 * i as f64);
        let slanted = formula(0.02 * libm::sqrt(2.0) * i as f64);
        off = off.max((row[128 + i] - expected).abs());
        off = off.max((column[128 - i] - expected).abs());
        off = off.max((got[(128 + i) * 257] - slanted).abs());
    }
    println!("rings up to {most:.2e} high, off by {off:.1e}");
    assert!(off < 2e-3 * most);
}

/// Something at rest sinks in until it has pushed aside its weight in water.
#[test]
fn things_that_float_push_aside_their_weight() {
    let gpu = lavapipe();
    let settings = DeepSettings {
        tension: 0.0,
        time_step: 0.02,
        margin: 2.0,
        ..DeepSettings::new([128, 128], 0.1)
    };
    let mut water = Deep::new(&gpu, settings).expect("good settings");
    let hull = Hull {
        at: Vec2::splat(6.45),
        velocity: Vec2::ZERO,
        heading: Vec2::X,
        length: 0.0,
        width: 0.7,
        volume: 0.3,
    };
    water.set_hulls(&[hull]);
    // Its own waves have to leave first.
    run(&gpu, &mut water, 1500);
    let got = levels(&gpu, &water);
    let formula = 0.3 / (PI * 0.49);
    let far: f64 = (0..128).map(|i| got[i * 128 + 24]).sum::<f64>() / 128.0;
    close("how deep it sinks", far - got[64 * 129], formula, 0.02);
}

/// A ship that goes steadily on deep water has a wake that is as wide at any speed (Kelvin
/// 1887), with waves behind it that are just as fast as the ship.
#[test]
fn ships_have_kelvins_wake() {
    let gpu = lavapipe();
    let speed = 3.0;
    let settings = DeepSettings {
        margin: 5.0,
        time_step: 0.05,
        current: Vec2::new(-speed, 0.0),
        ..DeepSettings::new([512, 256], 0.2)
    };
    let mut water = Deep::new(&gpu, settings).expect("good settings");
    let hull = Hull {
        at: Vec2::new(90.0, 25.7),
        // It stays where it is, and the water flows by.
        velocity: Vec2::ZERO,
        heading: Vec2::X,
        length: 0.0,
        width: 0.9,
        volume: 0.2,
    };
    water.set_hulls(&[hull]);
    run(&gpu, &mut water, 1200);
    let got = levels(&gpu, &water);
    let at = |x: f64, z: f64| {
        let [i, j] = [x / 0.2 - 0.5, z / 0.2 - 0.5];
        let [a, b] = [libm::floor(i), libm::floor(j)];
        let value = |i: f64, j: f64| got[i as usize + 512 * j as usize];
        let low = value(a, b) * (1.0 - i + a) + value(a + 1.0, b) * (i - a);
        let high = value(a, b + 1.0) * (1.0 - i + a) + value(a + 1.0, b + 1.0) * (i - a);
        low * (1.0 - j + b) + high * (j - b)
    };
    // Along the middle, where the waves cross the way of the ship.
    let long = TAU * f64::from(speed * speed) / 9.81;
    let line: Vec<f64> = (0..800)
        .map(|i| at(20.0 + f64::from(i) * 0.05, 25.7))
        .collect();
    let falls: Vec<f64> = (1..line.len())
        .filter(|&i| line[i - 1] > 0.0 && line[i] <= 0.0)
        .map(|i| i as f64 * 0.05)
        .collect();
    let mean = (falls[falls.len() - 1] - falls[0]) / (falls.len() - 1) as f64;
    close("from crest to crest behind the ship", mean, long, 0.02);
    // The strongest waves at each angle, 25 to 50 metres behind.
    let strongest = |degrees: f64| {
        let (sin, cos) = libm::sincos(degrees * TAU / 360.0);
        (0..500).fold(0.0, |most: f64, i| {
            let far = 25.0 + f64::from(i) * 0.05;
            most.max(at(90.0 - far * cos, 25.7 + far * sin).abs())
        })
    };
    let angles: Vec<(f64, f64)> = (0..52)
        .map(|i| f64::from(i) * 0.5)
        .map(|a| (a, strongest(a)))
        .collect();
    let (widest, most) = angles
        .iter()
        .copied()
        .fold((0.0, 0.0), |a, b| if b.1 > a.1 { b } else { a });
    println!(
        "strongest at {widest} degrees, with {most:.4}, {:.4} at 24 and {:.4} at 30",
        strongest(24.0),
        strongest(30.0)
    );
    let edge = libm::asin(1.0 / 3.0) * 360.0 / TAU;
    assert!((edge - 19.47).abs() < 0.01);
    assert!(widest > edge - 3.5 && widest < edge);
    assert!(strongest(24.0) < 0.2 * most && strongest(30.0) < 0.05 * most);
}

#[test]
fn keeps_energy() {
    let gpu = lavapipe();
    let settings = DeepSettings {
        depth: 0.3,
        ..endless([32, 16], 0.05)
    };
    let mut water = Deep::new(&gpu, settings.clone()).expect("good settings");
    let start: Vec<[f32; 2]> = noise(9, 1024).chunks(2).map(|c| [c[0], c[1]]).collect();
    submit(&gpu, |encoder| {
        water.encode_values(&gpu, encoder, &start).expect("fits");
    });
    let energy = |values: &[f64]| {
        let part = |which: usize| {
            let values: Vec<Complex> = values.chunks(2).map(|c| Complex(c[which], 0.0)).collect();
            sum([32, 16], &values, -1.0)
        };
        let waves = part(0).into_iter().zip(part(1)).enumerate();
        let parts = waves.map(|(i, (level, push))| {
            let [x, z] = [i % 32, i / 32].map(|n| n as f64);
            let k = libm::hypot(x.min(32.0 - x) / 32.0, z.min(16.0 - z) / 16.0) * TAU / 0.05;
            let tension = f64::from(settings.tension);
            let up = (9.81 + tension * k * k) * level.size() * level.size();
            up + k * libm::tanh(k * 0.3) * push.size() * push.size()
        });
        // The mean level can't change.
        parts.skip(1).sum::<f64>()
    };
    let before = energy(&read(&gpu, water.values(), 0, 1024));
    let steps = 5000;
    run(&gpu, &mut water, steps);
    let after = energy(&read(&gpu, water.values(), 0, 1024));
    let off = after / before - 1.0;
    println!("energy after {steps} steps off by {off:.1e}");
    assert!(off.abs() < 4e-4);
}

#[test]
fn open_ends_let_waves_out() {
    let gpu = lavapipe();
    for (long, limit) in [(1.0, 3e-3), (4.0, 0.03)] {
        let settings = DeepSettings {
            margin: 6.0,
            ..DeepSettings::new([1024, 1], 0.05)
        };
        let mut water = Deep::new(&gpu, settings).expect("good settings");
        // A group of waves that goes up x.
        let k = TAU / long;
        let turning = libm::sqrt(9.81 * k);
        let start: Vec<[f32; 2]> = (0..1024)
            .map(|i| {
                let x = 0.05 * (f64::from(i) + 0.5) - 25.6;
                let (sin, cos) = libm::sincos(k * x);
                let near = libm::exp(-x * x / 16.0);
                [near * cos, near * turning / k * sin].map(|v| v as f32)
            })
            .collect();
        submit(&gpu, |encoder| {
            water.encode_values(&gpu, encoder, &start).expect("fits");
        });
        // Groups go half as fast as their waves. Long enough to come back to the middle.
        let speed = turning / k / 2.0;
        let time = 50.0 / speed;
        run(&gpu, &mut water, (time * 60.0) as u32);
        let left = levels(&gpu, &water);
        let most = left.iter().fold(0.0, |most: f64, v| most.max(v.abs()));
        println!("waves of {long} m: {most:.1e} left with an edge of 6 m");
        assert!(most < limit);
    }
}

#[test]
fn is_repeatable() {
    let gpu = lavapipe();
    let once = |parts: &[u32]| {
        let mut water = Deep::new(&gpu, DeepSettings::new([64, 32], 0.1)).expect("good settings");
        water.set_hulls(&[Hull {
            at: Vec2::new(1.0, 1.5),
            velocity: Vec2::new(1.0, 0.0),
            heading: Vec2::X,
            length: 0.5,
            width: 0.2,
            volume: 0.01,
        }]);
        water.hit(Vec2::new(3.0, 2.0), 0.3, 0.5);
        for &steps in parts {
            run(&gpu, &mut water, steps);
        }
        read(&gpu, water.values(), 0, 4096)
    };
    assert_eq!(once(&[150]), once(&[150]));
    assert_eq!(once(&[150]), once(&[1, 80, 69]));
}

#[test]
fn bad_settings_are_refused() {
    let gpu = lavapipe();
    let good = DeepSettings::new([64, 32], 0.1);
    let mut water = Deep::new(&gpu, good.clone()).expect("good settings");
    let too_long = good.longest_time_step() * 1.01;
    let bad = [
        DeepSettings {
            size: [48, 32],
            ..good.clone()
        },
        DeepSettings {
            size: [64, 4096],
            ..good.clone()
        },
        DeepSettings {
            size: [1, 32],
            ..good.clone()
        },
        DeepSettings {
            depth: 0.0,
            ..good.clone()
        },
        DeepSettings {
            spacing: f32::NAN,
            ..good.clone()
        },
        DeepSettings {
            gravity: 0.0,
            ..good.clone()
        },
        DeepSettings {
            tension: -1.0,
            ..good.clone()
        },
        DeepSettings {
            margin: 0.0,
            ..good.clone()
        },
        DeepSettings {
            margin: 1.7,
            ..good.clone()
        },
        DeepSettings {
            current: Vec2::NAN,
            ..good.clone()
        },
        DeepSettings {
            time_step: too_long,
            ..good.clone()
        },
    ];
    for settings in bad {
        let error = Deep::new(&gpu, settings.clone())
            .err()
            .expect("bad settings");
        println!("{error}");
        assert!(water.set_settings(settings).is_err());
    }
    let other = DeepSettings::new([64, 64], 0.1);
    assert!(matches!(
        water.set_settings(other),
        Err(FieldError::OtherSize)
    ));
    assert_eq!(water.settings(), &good);
}
