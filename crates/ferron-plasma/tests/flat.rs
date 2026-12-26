//! Motions in flat space whose speed or growth is known.

use std::f64::consts::{PI, TAU};

use ferron_gpu::GpuContext;
use ferron_plasma::known::disk_growth;
use ferron_plasma::{
    Corners, Edge, Method, Plasma, Settings, Shear, Slopes, Solver, Start, State, Steps, World,
};

#[path = "shared/run.rs"]
mod shared;

use shared::{gas, gpu, numbers, start, steps, until};

const WRAP: [Edge; 2] = [Edge::Wrap; 2];
const WALL: [Edge; 2] = [Edge::Wall; 2];

const FINE: Method = Method {
    solver: Solver::Full,
    slopes: Slopes::Curved,
    corners: Corners::Upwind,
    steps: Steps::Three,
};

fn time(gpu: &GpuContext, plasma: &Plasma) -> f64 {
    plasma.read_progress(gpu).expect("the device works").time
}

/// How fast something grows between two times.
fn growth(
    gpu: &GpuContext,
    plasma: &mut Plasma,
    times: [f64; 2],
    size: &dyn Fn(&[State]) -> f64,
) -> f64 {
    let logs = times.map(|time| {
        until(gpu, plasma, time);
        libm::log(size(&gas(gpu, plasma)))
    });
    (logs[1] - logs[0]) / (times[1] - times[0])
}

/// A weak loop of field that the gas carries along at an angle (Gardiner and Stone 2005). It comes
/// back round, and there is no field across the plane. The mean of the faces around an edge is
/// faster, but leaves more ripples.
#[test]
fn a_loop_of_field_moves() {
    let gpu = gpu();
    let (radius, strong) = (0.3, 1e-3);
    let still = |_: [f64; 3]| State {
        density: 1.0,
        pressure: 1.0,
        speed: [2.0, 1.0, 0.0],
        ..State::default()
    };
    let round = |[x, y, _]: [f64; 3]| {
        let far = libm::hypot(x - 1.0, y - 0.5);
        [0.0, 0.0, strong * (radius - far).max(0.0)]
    };
    // How much of the energy is left, and by how much the field in a cell differs from the mean of
    // those around it, away from the edge and the middle of the loop.
    let run = |n: u32, method: Method| {
        let mut settings = Settings::slow([2 * n, n, 1], 1.0 / f64::from(n));
        settings.method = method;
        let mut plasma = start(&gpu, settings, &Start::new(&still).potential(&round));
        let energy = |gas: &[State]| {
            gas.iter()
                .map(|q| q.field[0] * q.field[0] + q.field[1] * q.field[1])
                .sum::<f64>()
        };
        let first = energy(&gas(&gpu, &plasma));
        until(&gpu, &mut plasma, 1.0);
        let last = gas(&gpu, &plasma);
        assert!(last.iter().all(|q| q.field[2] == 0.0));
        assert_eq!(plasma.read_divergence(&gpu).expect("the device works"), 0);
        let (wide, high) = (2 * n as usize, n as usize);
        let (mut sum, mut count) = (0.0, 0.0);
        for (at, [x, y, _]) in plasma.places().enumerate() {
            if !(0.08..0.2).contains(&libm::hypot(x - 1.0, y - 0.5)) {
                continue;
            }
            let (i, j) = (at % wide, at / wide);
            let near = [[i + 1, j], [i - 1, j], [i, (j + 1) % high], [i, j - 1]];
            for part in 0..2 {
                let around: f64 = near
                    .iter()
                    .map(|[i, j]| last[j * wide + i].field[part])
                    .sum();
                let apart = last[at].field[part] - 0.25 * around;
                sum += apart * apart;
            }
            count += 1.0;
        }
        [energy(&last) / first, libm::sqrt(sum / count) / strong]
    };
    for method in [Method::default(), FINE] {
        let left = [32, 64].map(|n| run(n, method));
        let mean = Method {
            corners: Corners::Mean,
            ..method
        };
        let [kept, rough] = run(64, mean);
        println!(
            "{method:?}: energy left and ripples {left:.4?} after one round, and [{kept:.4}, \
             {rough:.4}] with means at edges"
        );
        let [[a, _], [b, ripples]] = left;
        assert!(a > 0.6 && b > 0.75 && b > a && b < 1.0);
        assert!(ripples < 0.007 && rough > 1.4 * ripples);
    }
}

/// How fast two streams next to each other roll up, with a field along them, by the speed of each
/// and how thick the layer in between is.
fn rolling(field: f64, method: Method) -> f64 {
    let gpu = gpu();
    // The waves that grow fastest have k δ = 0.4446.
    let (speed, wave) = (0.2, TAU);
    let thick = 0.4446 / wave;
    let flow = move |[x, y, _]: [f64; 3]| {
        let away = (y - 1.0) / thick;
        let push = 1e-5 * libm::sin(wave * x) * libm::exp(-libm::fabs(away) * 0.45);
        State {
            density: 1.0,
            pressure: 2.4,
            speed: [speed * libm::tanh(away), push, 0.0],
            field: [0.0; 3],
        }
    };
    let settings = Settings {
        method,
        ..Settings::slow([48, 96, 1], 1.0 / 48.0)
    };
    let settings = settings.between([WRAP, WALL, WRAP]);
    let begin = Start::new(&flow).field([field, 0.0, 0.0]);
    let mut plasma = start(&gpu, settings, &begin);
    // The part of the speed across that goes with the wave.
    let size = |gas: &[State]| {
        let part = |by: fn(f64) -> f64| {
            let row = gas[47 * 48..48 * 48].iter().enumerate();
            row.map(|(i, q)| q.speed[1] * by(wave * (i as f64 + 0.5) / 48.0))
                .sum::<f64>()
        };
        libm::hypot(part(libm::sin), part(libm::cos))
    };
    growth(&gpu, &mut plasma, [5.0, 11.0], &size) * thick / speed
}

/// They roll up by 0.1897 at most (Michalke 1964).
#[test]
fn streams_roll_up() {
    let found = rolling(0.0, FINE);
    println!("grows by {found:.4} of 0.1897");
    assert!(libm::fabs(found / 0.1897 - 1.0) < 0.04);
}

#[test]
fn streams_roll_up_with_linear_slopes() {
    let found = rolling(0.0, Method::default());
    println!("grows by {found:.4} of 0.1897");
    assert!(libm::fabs(found / 0.1897 - 1.0) < 0.07);
}

/// A field along them holds them if its waves are faster than they are.
#[test]
fn a_field_holds_streams() {
    let held = rolling(0.3, Method::default());
    println!("grows by {held:.4} of 0.1897");
    assert!(held < 0.01);
}

/// A field that slips through the gas fades out like `exp(-η k² t)`.
#[test]
fn field_slips_through() {
    let gpu = gpu();
    let slip = 0.02;
    let still = |_: [f64; 3]| State {
        density: 1.0,
        pressure: 100.0,
        ..State::default()
    };
    let wave = |[x, y, _]: [f64; 3]| [0.0, 0.0, 0.01 * libm::sin(TAU * (x + y))];
    let off = [16, 32].map(|n| {
        let mut settings = Settings::slow([n, n, 1], 1.0 / f64::from(n));
        settings.resistance = slip;
        let mut plasma = start(&gpu, settings, &Start::new(&still).potential(&wave));
        let size =
            |gas: &[State]| libm::sqrt(gas.iter().map(|q| q.field[0] * q.field[0]).sum::<f64>());
        let found = -growth(&gpu, &mut plasma, [0.0001, 0.3], &size);
        let exact = slip * 2.0 * TAU * TAU;
        println!("{n} cells: fades by {found:.4}, and {exact:.4} is right");
        libm::fabs(found / exact - 1.0)
    });
    assert!(off[1] < 0.01 && off[1] < 0.35 * off[0]);
}

/// A weak field across a disk makes it fall apart (Balbus and Hawley 1991).
#[test]
fn a_disk_falls_apart() {
    let gpu = gpu();
    let field = 0.1;
    let wave = TAU;
    // In a disk that turns by 1, with waves of one box.
    let alfven = field;
    let exact = disk_growth(1.0, 1.5, alfven, wave);
    let still = |[_, y, _]: [f64; 3]| State {
        density: 1.0,
        pressure: 1.0,
        speed: [1e-5 * libm::sin(wave * y), 0.0, 0.0],
        ..State::default()
    };
    for method in [
        Method::default(),
        Method {
            steps: Steps::Two,
            ..Method::default()
        },
        FINE,
    ] {
        let mut settings = Settings::slow([8, 32, 1], 1.0 / 32.0);
        settings.shear = Some(Shear {
            spin: 1.0,
            shear: 1.5,
        });
        settings.method = method;
        let begin = Start::new(&still).field([0.0, field, 0.0]);
        let mut plasma = start(&gpu, settings, &begin);
        let size =
            |gas: &[State]| libm::sqrt(gas.iter().map(|q| q.field[0] * q.field[0]).sum::<f64>());
        let found = growth(&gpu, &mut plasma, [7.0, 10.0], &size);
        println!("{method:?}: grows by {found:.4}, and {exact:.4} is right");
        assert!(libm::fabs(found / exact - 1.0) < 0.015);
    }
}

/// Air that gets thinner with the height stays at rest, however steep.
#[test]
fn an_atmosphere_stays() {
    let gpu = gpu();
    let air = |[_, y, _]: [f64; 3]| {
        let density = libm::exp(-y / 0.2);
        State {
            density,
            pressure: 0.2 * density,
            ..State::default()
        }
    };
    let up = |[_, y, _]: [f64; 3]| y;
    let mut moved = vec![];
    for n in [32, 64] {
        let settings = Settings::slow([8, n, 1], 1.0 / f64::from(n));
        let settings = settings.between([WRAP, WALL, WRAP]);
        let begin = Start::new(&air).field([0.0, 0.1, 0.0]).fall(&up);
        let mut plasma = start(&gpu, settings, &begin);
        until(&gpu, &mut plasma, 2.0);
        let fast = gas(&gpu, &plasma)
            .iter()
            .fold(0.0, |most, q| f64::max(most, libm::fabs(q.speed[1])));
        moved.push(fast);
    }
    println!("moves by up to {moved:.5?}");
    assert!(moved[1] < 0.0015 && moved[1] < 0.35 * moved[0]);
}

/// Ground that swings sends waves up along the field, at the speed of Alfvén.
#[test]
fn waves_from_the_ground() {
    let gpu = gpu();
    let still = |_: [f64; 3]| State {
        density: 1.0,
        pressure: 0.01,
        ..State::default()
    };
    let slide = |_: [f64; 3]| [0.0, 0.0, 0.01];
    let n = 64;
    let settings = Settings::slow([8, n, 1], 1.0 / f64::from(n));
    let settings = settings.between([WRAP, [Edge::Rooted, Edge::Open], WRAP]);
    let begin = Start::new(&still).field([0.0, 1.0, 0.0]).drive(&slide);
    let mut plasma = start(&gpu, settings, &begin);
    until(&gpu, &mut plasma, 0.5);
    let gas = gas(&gpu, &plasma);
    let column: Vec<_> = (0..n as usize).map(|j| gas[8 * j]).collect();
    // Behind the front the gas goes with the ground, and the field lags.
    let front = column
        .iter()
        .position(|q| q.speed[2] < 0.005)
        .expect("it has not come through");
    let low = &column[8];
    println!("front at {front} of {n}, behind it {low:?}");
    assert!((31..=33).contains(&front));
    assert!(libm::fabs(low.speed[2] - 0.01) < 1e-4 && libm::fabs(low.field[2] + 0.01) < 1e-4);
}

/// Arches of field above the ground, whose tension and pressure are in balance, hold thin gas where
/// it is.
#[test]
fn arches_stay() {
    let gpu = gpu();
    let still = |_: [f64; 3]| State {
        density: 1.0,
        pressure: 0.01,
        ..State::default()
    };
    let arches = |[x, y, _]: [f64; 3]| [0.0, 0.0, libm::cos(TAU * x) * libm::exp(-TAU * y) / TAU];
    let moved = [32, 64].map(|n| {
        let settings = Settings::slow([n, n, 1], 1.0 / f64::from(n));
        let settings = settings.between([WRAP, [Edge::Rooted, Edge::Open], WRAP]);
        let begin = Start::new(&still).potential(&arches);
        let mut plasma = start(&gpu, settings, &begin);
        until(&gpu, &mut plasma, 2.0);
        let gas = gas(&gpu, &plasma);
        let motion = gas.iter().map(|q| {
            let [x, y, _] = q.speed;
            q.density * (x * x + y * y)
        });
        libm::sqrt(motion.sum::<f64>() / gas.len() as f64)
    });
    println!("moves by {moved:.5?} of the speed of Alfvén at the ground");
    assert!(moved[1] < 0.004 && moved[1] < 0.5 * moved[0]);
}

/// Run a flow until a time on grids of 32², 64² and 256² cells with three methods: nothing gets
/// lost, both halves stay the same, and a finer grid comes closer to a very fine one.
fn closer(name: &str, ratio: f64, time: f64, begin: &Start<'_>) {
    let gpu = gpu();
    let run = |n: u32, method: Method| {
        let mut settings = Settings::slow([n, n, 1], 1.0 / f64::from(n));
        settings.heat_ratio = ratio;
        settings.method = method;
        let mut plasma = start(&gpu, settings, begin);
        let first = plasma.read_totals(&gpu).expect("the device works");
        until(&gpu, &mut plasma, time);
        let last = plasma.read_totals(&gpu).expect("the device works");
        let mass = last.mass / first.mass - 1.0;
        let energy = last.energy / first.energy - 1.0;
        assert_eq!(last.divergence, 0.0);
        let found = gas(&gpu, &plasma);
        let turned = found.iter().zip(found.iter().rev());
        let uneven = turned.fold(0.0, |most, (a, b)| {
            f64::max(most, libm::fabs(a.density - b.density))
        });
        println!(
            "{name} {n}: mass off by {mass:.1e}, energy by {energy:.1e}, halves by {uneven:.1e}"
        );
        assert!(libm::fabs(mass) < 1e-5 && libm::fabs(energy) < 1e-6);
        // Sharper methods let rounding grow at shocks, on fine grids.
        assert!(n > 64 || uneven < 1e-4);
        (found, last.mass)
    };
    let (fine, mass) = run(256, FINE);
    for method in [
        Method {
            solver: Solver::Simple,
            ..Method::default()
        },
        Method::default(),
        FINE,
    ] {
        let off = [32, 64].map(|n: u32| {
            let (found, _) = run(n, method);
            let some = 256 / n;
            let mut sum = 0.0;
            for j in 0..256 {
                for i in 0..256 {
                    let near = found[(j / some * n + i / some) as usize].density;
                    sum += libm::fabs(fine[(j * 256 + i) as usize].density - near);
                }
            }
            sum / 65536.0 / mass
        });
        println!("{name} {method:?}: density off by {off:.4?}");
        assert!(off[1] < 0.75 * off[0]);
    }
}

/// The vortices of Orszag and Tang (1979).
#[test]
fn vortices_of_orszag_and_tang() {
    let still = |[x, y, _]: [f64; 3]| State {
        density: 25.0 / (36.0 * PI),
        pressure: 5.0 / (12.0 * PI),
        speed: [-libm::sin(TAU * y), libm::sin(TAU * x), 0.0],
        ..State::default()
    };
    let strong = 1.0 / libm::sqrt(4.0 * PI);
    let twist = |[x, y, _]: [f64; 3]| {
        [
            0.0,
            0.0,
            strong * (libm::cos(2.0 * TAU * x) / (2.0 * TAU) + libm::cos(TAU * y) / TAU),
        ]
    };
    let begin = Start::new(&still).potential(&twist);
    closer("vortices", 5.0 / 3.0, 0.5, &begin);
}

/// A heavy disk that turns in a field and gets slowed down by it (Balsara and Spicer 1999).
#[test]
fn a_disk_winds_up_a_field() {
    let disk = |[x, y, _]: [f64; 3]| {
        let [x, y] = [x - 0.5, y - 0.5];
        // It fades out between two radii.
        let r = libm::hypot(x, y);
        let part = ((0.115 - r) / 0.015).clamp(0.0, 1.0);
        let turn = part * 2.0 / r.max(0.1);
        State {
            density: 1.0 + 9.0 * part,
            pressure: 1.0,
            speed: [-turn * y, turn * x, 0.0],
            field: [5.0 / libm::sqrt(4.0 * PI), 0.0, 0.0],
        }
    };
    closer("rotor", 1.4, 0.15, &Start::new(&disk));
}

/// The hard one of them: a wave that turns around the field, along no axis of a grid in 3D.
#[test]
fn a_wave_across_3d() {
    let gpu = gpu();
    let high = 0.1;
    // One wave along each axis.
    let way = [1.0 / libm::sqrt(3.0); 3];
    let long = 1.0 / libm::sqrt(3.0);
    // Two directions across it.
    let one = [1.0 / libm::sqrt(2.0), -1.0 / libm::sqrt(2.0), 0.0];
    let other = [
        1.0 / libm::sqrt(6.0),
        1.0 / libm::sqrt(6.0),
        -2.0 / libm::sqrt(6.0),
    ];
    let phase = move |x: [f64; 3]| TAU * (way[0] * x[0] + way[1] * x[1] + way[2] * x[2]) / long;
    let flow = move |x: [f64; 3]| {
        let (s, c) = (libm::sin(phase(x)), libm::cos(phase(x)));
        State {
            density: 1.0,
            pressure: 0.1,
            speed: std::array::from_fn(|k| -high * (s * one[k] + c * other[k])),
            field: [0.0; 3],
        }
    };
    // `B = k × dA/dφ`, for a potential that turns too.
    let twist = move |x: [f64; 3]| {
        let (s, c) = (libm::sin(phase(x)), libm::cos(phase(x)));
        std::array::from_fn(|k| high * long / TAU * (s * one[k] + c * other[k]))
    };
    for (method, most) in [(Method::default(), 0.05), (FINE, 0.025)] {
        let off = [12, 24].map(|n| {
            let mut settings = Settings::slow([n, n, n], 1.0 / f64::from(n));
            settings.method = method;
            let begin = Start::new(&flow).potential(&twist).field(way);
            let mut plasma = start(&gpu, settings, &begin);
            let first = gas(&gpu, &plasma);
            let size: f64 = first
                .iter()
                .map(|q| (0..3).map(|k| libm::fabs(q.field[k] - way[k])).sum::<f64>())
                .sum();
            until(&gpu, &mut plasma, long);
            let last = gas(&gpu, &plasma);
            let sum: f64 = first
                .iter()
                .zip(&last)
                .map(|(a, b)| {
                    (0..3)
                        .map(|k| libm::fabs(a.field[k] - b.field[k]))
                        .sum::<f64>()
                })
                .sum();
            assert_eq!(plasma.read_divergence(&gpu).expect("the device works"), 0);
            sum / size
        });
        let order = libm::log2(off[0] / off[1]);
        println!("{method:?}: off by {off:.4?}, order {order:.2}");
        assert!(off[1] < most && order > 1.6);
    }
}

/// Two runs are the same to the last digit, and settings that make no sense are errors.
#[test]
fn runs_repeat() {
    let gpu = gpu();
    let still = |[x, y, z]: [f64; 3]| State {
        density: 1.0 + 0.5 * libm::sin(TAU * x) * libm::cos(TAU * (y - z)),
        pressure: 0.5,
        speed: [libm::sin(TAU * y), libm::sin(TAU * z), libm::sin(TAU * x)],
        ..State::default()
    };
    for fast in [false, true] {
        let run = || {
            let cells = [16; 3];
            let settings = if fast {
                Settings::fast(cells, 1.0 / 16.0)
            } else {
                Settings::slow(cells, 1.0 / 16.0)
            };
            let begin = Start::new(&still).field([0.3, 0.2, 0.1]);
            let mut plasma = start(&gpu, settings, &begin);
            steps(&gpu, &mut plasma, 60);
            (time(&gpu, &plasma), gas(&gpu, &plasma))
        };
        let (a, b) = (run(), run());
        assert_eq!(a.0, b.0);
        assert!(a.1.iter().zip(&b.1).all(|(a, b)| numbers(a) == numbers(b)));
    }
    let mut wrong = Settings::slow([16, 16, 1], 0.1);
    wrong.heat_ratio = 0.9;
    assert!(Plasma::new(&gpu, wrong, &Start::new(&still)).is_err());
    let wrong = Settings::slow([16, 2, 1], 0.1);
    assert!(Plasma::new(&gpu, wrong, &Start::new(&still)).is_err());
    let mut wrong = Settings::slow([16, 16, 1], 0.1);
    let World::Flat { edges, .. } = &mut wrong.world else {
        unreachable!("it is flat");
    };
    edges[0][1] = Edge::Open;
    assert!(Plasma::new(&gpu, wrong, &Start::new(&still)).is_err());
}
