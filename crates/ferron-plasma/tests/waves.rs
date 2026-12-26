//! Small waves, and one that isn't small, move as theory says, and the errors fall as they should.

use std::f64::consts::TAU;

use ferron_gpu::GpuContext;
use ferron_plasma::known::{Ripple, ripple};
use ferron_plasma::{Corners, Method, Plain, Real, Settings, Slopes, Solver, Start, State, Steps};

#[path = "shared/run.rs"]
mod shared;

use shared::{gas, gpu, numbers, start, until};

const RESTING: State = State {
    density: 1.0,
    pressure: 0.6,
    speed: [0.0; 3],
    field: [1.0, std::f64::consts::SQRT_2, 0.5],
};

/// Mean error of a small wave along x after it went once through the box, by its height.
fn ripple_error(gpu: &GpuContext, kind: Ripple, cells: u32, method: Method) -> f64 {
    let ratio = 5.0 / 3.0;
    let (speed, change) = ripple(kind, &RESTING, ratio);
    let small = 5e-4;
    let gas_at = move |[x, _, _]: [f64; 3]| {
        let share = small * libm::sin(TAU * x);
        let mut q = RESTING;
        q.density += share * change.density;
        q.pressure += share * change.pressure;
        for k in 0..3 {
            q.speed[k] += share * change.speed[k];
            q.field[k] += share * change.field[k];
        }
        // Waves that stand still move with the gas instead.
        if kind == Ripple::Entropy {
            q.speed[0] = 1.0;
        }
        q
    };
    let mut settings = Settings::slow([cells, 1, 1], 1.0 / f64::from(cells));
    settings.method = method;
    let begin = Start::new(&gas_at).field([RESTING.field[0], 0.0, 0.0]);
    let mut plasma = start(gpu, settings, &begin);
    let first = gas(gpu, &plasma);
    let speed = if kind == Ripple::Entropy { 1.0 } else { speed };
    until(gpu, &mut plasma, 1.0 / speed);
    let last = gas(gpu, &plasma);
    let mut off = 0.0;
    let mut size = 0.0;
    for (a, b) in last.iter().zip(&first) {
        let rest = numbers(&RESTING);
        for (k, (a, b)) in numbers(a).into_iter().zip(numbers(b)).enumerate() {
            if kind == Ripple::Entropy && k == 2 {
                continue;
            }
            off += libm::fabs(a - b);
            size += libm::fabs(b - rest[k]);
        }
    }
    off / size
}

#[test]
fn small_waves_come_back() {
    let gpu = gpu();
    for (name, method, most) in [
        ("linear", Method::default(), 0.022),
        (
            "curved",
            Method {
                slopes: Slopes::Curved,
                steps: Steps::Three,
                ..Method::default()
            },
            0.022,
        ),
    ] {
        for kind in [Ripple::Fast, Ripple::Turning, Ripple::Slow, Ripple::Entropy] {
            let off = [16, 32, 64].map(|cells| ripple_error(&gpu, kind, cells, method));
            let order = libm::log2(off[1] / off[2]);
            println!("{name} {kind:?}: {off:.5?}, order {order:.2}");
            // The curved ones are so good that nothing but the rounding of `f32` is left.
            assert!(off[2] < most && (off[0] < 0.012 || order > 1.4));
        }
    }
}

/// Mean error of a wave that turns around the field and is as high as a tenth of it, after it went
/// once through the box at an angle: an exact motion for slow and fast gas (Del Zanna et al. 2007).
fn turning_wave(gpu: &GpuContext, cells: u32, fast: bool, method: Method) -> f64 {
    let long = 2.0 / libm::sqrt(5.0);
    let (c, s) = (1.0 / libm::sqrt(5.0), 2.0 / libm::sqrt(5.0));
    let (density, pressure, high) = (1.0, 0.1, 0.1);
    let speed = if fast {
        let all = density + 2.5 * pressure + 1.0 + high * high;
        let part = 2.0 * high / all;
        libm::sqrt(2.0 / (all * (1.0 + libm::sqrt(1.0 - part * part))))
    } else {
        1.0
    };
    let gamma = if fast {
        1.0 / libm::sqrt(1.0 - high * high * speed * speed)
    } else {
        1.0
    };
    let phase = move |x: f64, y: f64| TAU * (c * x + s * y) / long;
    let gas_at = move |[x, y, _]: [f64; 3]| {
        let (b2, b3) = (high * libm::sin(phase(x, y)), high * libm::cos(phase(x, y)));
        let (v2, v3) = (-speed * b2 * gamma, -speed * b3 * gamma);
        State {
            density,
            pressure,
            speed: [-s * v2, c * v2, v3],
            field: [0.0, 0.0, b3],
        }
    };
    let potential =
        move |[x, y, _]: [f64; 3]| [0.0, 0.0, high * libm::cos(phase(x, y)) * long / TAU];
    let size = [2 * cells, cells, 1];
    let spacing = 1.0 / f64::from(cells);
    let mut settings = if fast {
        Settings::fast(size, spacing)
    } else {
        Settings::slow(size, spacing)
    };
    settings.method = method;
    let begin = Start::new(&gas_at).potential(&potential).field([c, s, 0.0]);
    let mut plasma = start(gpu, settings, &begin);
    let first = gas(gpu, &plasma);
    until(gpu, &mut plasma, long / speed);
    assert_eq!(plasma.read_divergence(gpu).expect("it works"), 0);
    let last = gas(gpu, &plasma);
    let off: f64 = last
        .iter()
        .zip(&first)
        .flat_map(|(a, b)| (0..3).map(|k| libm::fabs(a.field[k] - b.field[k])))
        .sum();
    off / last.len() as f64 / high
}

fn turning_waves(fast: bool) {
    let gpu = gpu();
    let line = Slopes::Linear;
    for (solver, slopes, steps, most) in [
        (Solver::Simple, line, Steps::Middle, 0.016),
        (Solver::Full, line, Steps::Middle, 0.016),
        (Solver::Full, line, Steps::Two, 0.024),
        (Solver::Full, Slopes::Curved, Steps::Three, 0.0011),
    ] {
        let method = Method {
            slopes,
            solver,
            corners: Corners::Upwind,
            steps,
        };
        let off = [32, 64].map(|cells| turning_wave(&gpu, cells, fast, method));
        let order = libm::log2(off[0] / off[1]);
        println!("fast {fast}, {method:?}: {off:.5?}, order {order:.2}");
        assert!(off[1] < most && order > 1.8);
    }
}

/// The same small wave in `f64` and in `f32`, to see what short numbers cost.
#[test]
fn short_numbers_cost_little() {
    let (speed, change) = ripple(Ripple::Fast, &RESTING, 5.0 / 3.0);
    let small = 5e-4;
    let gas_at = move |[x, _, _]: [f64; 3]| {
        let share = small * libm::sin(TAU * x);
        let mut q = RESTING;
        q.density += share * change.density;
        q.pressure += share * change.pressure;
        for k in 0..3 {
            q.speed[k] += share * change.speed[k];
            q.field[k] += share * change.field[k];
        }
        q
    };
    let begin = Start::new(&gas_at).field([RESTING.field[0], 0.0, 0.0]);
    let mut settings = Settings::slow([64, 1, 1], 1.0 / 64.0);
    settings.method = Method {
        slopes: Slopes::Curved,
        steps: Steps::Three,
        ..Method::default()
    };
    fn error<R: Real>(settings: Settings, begin: &Start<'_>, time: f64, small: f64) -> f64 {
        let mut run = Plain::<R>::new(settings, begin, 1).expect("the settings are fine");
        let first: Vec<_> = run.gas().map(|(_, q)| *q).collect();
        run.advance_to(time);
        let off: f64 = run
            .gas()
            .zip(&first)
            .map(|((_, a), b)| libm::fabs(a.density.wide() - b.density.wide()))
            .sum();
        off / first.len() as f64 / small / (2.0 / std::f64::consts::PI)
    }
    let long = error::<f64>(settings, &begin, 1.0 / speed, small);
    let short = error::<f32>(settings, &begin, 1.0 / speed, small);
    println!("a wave of {small} is off by {long:.5} in f64 and by {short:.5} in f32");
    assert!(long < 0.004 && short < 0.02);
}

#[test]
fn high_waves_in_slow_gas() {
    turning_waves(false);
}

#[test]
fn high_waves_in_fast_gas() {
    turning_waves(true);
}
