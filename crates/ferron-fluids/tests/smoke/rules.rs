//! What has to stay the same: smoke, heat, the amount of air, and the result of the same run.

use ferron_core::Rng;
use ferron_fluids::smoke::{Border, Smoke, SmokeError, SmokeSettings, Solid};
use ferron_fluids::{D2, D3, Dim};
use ferron_gpu::GpuContext;

use crate::common::{gpu, run};

const WALL: Border = Border::Wall {
    heat: None,
    sticky: false,
};

/// Air with a random speed at every face and random smoke, around a ball.
fn rough<D: Dim>(gpu: &GpuContext, change: impl Fn(&mut SmokeSettings<D>)) -> Smoke<D> {
    let mut settings = SmokeSettings::<D>::new(D::per_axis(|axis| [24, 20, 18][axis]), 1.0, 0.5);
    settings.stuff_rounds = 3;
    settings.pressure_rounds = 8;
    change(&mut settings);
    // Large and small eddies, without a pattern that the grid knows.
    let mut rng = Rng::new(4, 0);
    let mut waves = Vec::new();
    for _ in 0..24 {
        waves.push([(); 7].map(|()| rng.next_f32() - 0.5));
    }
    let start = |at: D::Vec| {
        let wave = |which: usize| -> f32 {
            waves[8 * which..8 * which + 8]
                .iter()
                .map(|w| {
                    let turn: f32 = (0..D::AXES).map(|axis| 1.5 * w[axis] * at[axis]).sum();
                    w[4] * libm::sinf(turn + 6.3 * w[5])
                })
                .sum()
        };
        (D::vec(wave), [(wave(0) + wave(1)).max(0.0), 0.0, 0.0])
    };
    let mut smoke = Smoke::new(gpu, settings, 0, start).expect("the settings are fine");
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    smoke.set_solids(gpu, &mut encoder, |at| {
        let away = at - D::vec(|axis| [12.0, 9.0, 8.0][axis]);
        let square: f32 = (0..D::AXES).map(|axis| away[axis] * away[axis]).sum();
        Solid {
            distance: square.sqrt() - 4.2,
            body: 0,
        }
    });
    gpu.queue.submit(Some(encoder.finish()));
    smoke
}

fn largest(values: &[f32]) -> f32 {
    values.iter().fold(0.0, |most, value| most.max(value.abs()))
}

fn amount<D: Dim>(gpu: &GpuContext, smoke: &Smoke<D>) -> f64 {
    let stuff = smoke.read_stuff(gpu).expect("the device works");
    stuff.iter().map(|cell| f64::from(cell[0])).sum()
}

#[test]
fn as_much_air_leaves_a_cell_as_comes_in() {
    let gpu = gpu();
    fn check<D: Dim>(gpu: &GpuContext, name: &str, change: impl Fn(&mut SmokeSettings<D>)) {
        let mut smoke = rough::<D>(gpu, change);
        run(gpu, &mut smoke, 10);
        let flow = smoke.read_flow(gpu).expect("the device works");
        let fastest = flow
            .iter()
            .flat_map(|(u, _)| (0..D::AXES).map(|axis| u[axis].abs()))
            .fold(0.0, f32::max);
        let leak = largest(&smoke.read_leaks(gpu).expect("the device works"));
        println!(
            "{name}, {}D: fastest {fastest:.2}, largest leak {leak:.1e}",
            D::AXES
        );
        assert!(fastest > 0.1 && leak < 1e-4 * fastest);
    }
    check::<D2>(&gpu, "closed", |_| {});
    check::<D3>(&gpu, "closed", |_| {});
    check::<D2>(&gpu, "open above", |s| s.sides[1] = [WALL, Border::Open]);
    check::<D3>(&gpu, "wraps and open", |s| {
        s.sides = [[Border::Wrap; 2], [Border::Open; 2], [WALL; 2]];
    });
}

#[test]
fn no_smoke_is_lost_or_made() {
    let gpu = gpu();
    fn check<D: Dim>(gpu: &GpuContext) {
        let mut smoke = rough::<D>(gpu, |settings| settings.spread = [0.1, 0.0, 0.0]);
        let before = amount(gpu, &smoke);
        run(gpu, &mut smoke, 40);
        let after = amount(gpu, &smoke);
        let least = smoke
            .read_stuff(gpu)
            .expect("the device works")
            .iter()
            .fold(f32::INFINITY, |least, cell| least.min(cell[0]));
        println!(
            "{}D: {before:.4} before, {after:.4} after, least {least:.1e}",
            D::AXES
        );
        assert!((after / before - 1.0).abs() < 1e-5);
        assert!(least > -1e-6);
    }
    check::<D2>(&gpu);
    check::<D3>(&gpu);
}

/// In the longest step that is allowed, nothing overshoots. A longer one is refused.
#[test]
fn the_longest_step_is_fine() {
    let gpu = gpu();
    fn check<D: Dim>(gpu: &GpuContext, viscosity: f32, spread: f32) {
        let mut settings = SmokeSettings::<D>::new(D::per_axis(|_| 16), 0.5, 1.0);
        settings.viscosity = viscosity;
        settings.spread = [spread, 0.0, 0.0];
        settings.stuff_rounds = 2;
        settings.time_step = settings.longest_time_step();
        // Neighbours are as different as they can be.
        let start = |at: D::Vec| {
            let odd = (0..D::AXES)
                .map(|axis| (2.0 * at[axis]) as u32)
                .sum::<u32>()
                % 2;
            (D::vec(|_| 0.0), [odd as f32, 0.0, 0.0])
        };
        let mut smoke = Smoke::new(gpu, settings.clone(), 0, start).expect("the step is allowed");
        run(gpu, &mut smoke, 3);
        let stuff = smoke.read_stuff(gpu).expect("the device works");
        assert!(
            stuff
                .iter()
                .all(|cell| (-1e-6..=1.0 + 1e-6).contains(&cell[0]))
        );
        settings.time_step *= 1.01;
        let error = Smoke::new(gpu, settings, 0, start).err();
        assert!(matches!(
            error,
            Some(SmokeError::Setting {
                name: "time_step",
                ..
            })
        ));
    }
    check::<D2>(&gpu, 0.1, 0.0);
    check::<D2>(&gpu, 0.0, 0.1);
    check::<D3>(&gpu, 0.1, 0.1);
    let settings = SmokeSettings::<D2>::new([16; 2], 0.5, 1.0);
    assert!(settings.longest_time_step().is_infinite());
}

#[test]
fn even_smoke_stays_even() {
    let gpu = gpu();
    let mut smoke = rough::<D2>(&gpu, |_| {});
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let flow = smoke.read_flow(&gpu).expect("the device works");
    smoke.restart(&gpu, &mut encoder, |at| {
        let cell = (at[1] as usize).min(19) * 24 + (at[0] as usize).min(23);
        (flow[cell].0, [0.7, 0.2, 0.1])
    });
    gpu.queue.submit(Some(encoder.finish()));
    run(&gpu, &mut smoke, 40);
    let off = smoke
        .read_stuff(&gpu)
        .expect("the device works")
        .iter()
        .fold(0.0_f32, |off, cell| {
            off.max((cell[0] - 0.7).abs()).max((cell[1] - 0.2).abs())
        });
    println!("off by {off:.1e}");
    assert!(off < 1e-4);
}

#[test]
fn the_same_start_gives_the_same_end() {
    let gpu = gpu();
    let end = |parts: [u32; 2]| {
        let mut smoke = rough::<D3>(&gpu, |settings| {
            settings.thin = true;
            settings.gravity = D3::vec(|axis| if axis == 1 { -0.1 } else { 0.0 });
        });
        for steps in parts {
            run(&gpu, &mut smoke, steps);
        }
        let bits = |value: &f32| value.to_bits();
        let stuff = smoke.read_stuff(&gpu).expect("the device works");
        let leaks = smoke.read_leaks(&gpu).expect("the device works");
        let all: Vec<u32> = stuff.iter().flatten().chain(&leaks).map(bits).collect();
        all
    };
    let whole = end([7, 4]);
    assert!(whole == end([7, 4]), "two runs differ");
    assert!(whole == end([1, 10]), "the parts matter");
}

/// Each round finds the pressure better, until nothing is left but rounding. More of them must
/// not blow that up again.
#[test]
fn more_rounds_never_hurt() {
    let gpu = gpu();
    for wraps in [true, false] {
        let leaks = [2, 4, 8, 16].map(|rounds| {
            let mut settings = SmokeSettings::<D2>::new([24; 2], 1.0, 0.4);
            if wraps {
                settings.sides = [[Border::Wrap; 2]; 2];
            }
            settings.pressure_rounds = rounds;
            let k = std::f32::consts::TAU / 24.0;
            let wave = |x: f32, y: f32| libm::sinf(k * x + 0.3) * libm::cosf(3.0 * k * y);
            let start = |at: <D2 as Dim>::Vec| (D2::vec(|a| wave(at[a], at[1 - a])), [0.0; 3]);
            let smoke = Smoke::new(&gpu, settings, 0, start).expect("the settings are fine");
            largest(&smoke.read_leaks(&gpu).expect("the device works"))
        });
        println!("wraps: {wraps}, leaks {leaks:?}");
        assert!(leaks[0] < 0.05 && leaks[1] < 1e-3 && leaks[2] < 1e-6 && leaks[3] < 1e-6);
    }
}

/// How warm something is after a time, as a multiple of the usual temperature, if it cools by
/// `rate * (warm^4 - 1)`: many small steps of Runge and Kutta.
fn cooled(mut warm: f64, rate: f64, time: f64) -> f64 {
    const STEPS: u32 = 200_000;
    let step = time / f64::from(STEPS);
    let slope = |warm: f64| -rate * (warm * warm * warm * warm - 1.0);
    for _ in 0..STEPS {
        let a = slope(warm);
        let b = slope(warm + 0.5 * step * a);
        let c = slope(warm + 0.5 * step * b);
        let d = slope(warm + step * c);
        warm += step / 6.0 * (a + 2.0 * b + 2.0 * c + d);
    }
    warm
}

/// However hot it is. A single step is only off by about the part of the usual temperature that
/// comes back from the usual air meanwhile.
#[test]
fn hot_smoke_cools_with_the_fourth_power() {
    let gpu = gpu();
    for (smoky, heat, rate, steps) in [
        (0.0_f32, 6.0_f32, 0.02_f32, 10),
        (0.0, 0.01, 0.05, 40),
        (0.5, 5.0, 0.2, 1),
        (0.5, 5.0, 0.2, 50),
        (2.0, 0.3, 0.05, 10),
    ] {
        let time = 0.5;
        let mut settings = SmokeSettings::<D2>::new([4, 4], 1.0, time / steps as f32);
        // Some of it from the air itself, and the rest from the smoke.
        settings.smoke_glow = if smoky > 0.0 {
            0.75 * rate / smoky
        } else {
            1.0
        };
        settings.glow = if smoky > 0.0 { 0.25 * rate } else { rate };
        let still = |_| (D2::vec(|_| 0.0), [smoky, heat, 0.0]);
        let mut smoke = Smoke::new(&gpu, settings, 0, still).expect("the settings are fine");
        run(&gpu, &mut smoke, steps);
        let after = smoke.read_stuff(&gpu).expect("the device works")[5][1];
        let exact = cooled(1.0 + f64::from(heat), rate.into(), time.into()) - 1.0;
        let off = f64::from(after) / exact - 1.0;
        println!("{heat} with {steps} steps: {after:.5}, exactly {exact:.5}, off by {off:.1e}");
        assert!(off.abs() < f64::from(rate) * f64::from(time) / f64::from(steps) + 1e-3);
    }
}
