//! What has to stay the same: smoke, heat, the amount of air, and the result of the same run.

use ferron_core::Rng;
use ferron_fluids::smoke::{Border, Smoke, SmokeSettings, Solid};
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
