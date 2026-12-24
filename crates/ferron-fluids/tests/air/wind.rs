//! Wind from the sides of the box, and what it does to things in it.

use ferron_fluids::air::{Air, Side, Solid, Storage};
use ferron_fluids::{D2, Dim};
use ferron_gpu::GpuContext;

use crate::common::{endless, gpu, run};

type V2 = <D2 as Dim>::Vec;

fn along(speed: f32) -> V2 {
    D2::vec(|axis| if axis == 0 { speed } else { 0.0 })
}

/// A channel with a cylinder in it, 0.1 across and not quite in the middle, after Schäfer and
/// Turek (1996), with 10 cells across the cylinder.
fn channel(gpu: &GpuContext, fastest: f32, storage: Storage) -> Air<D2> {
    let size = 0.01;
    let still = Side::Wall {
        velocity: along(0.0),
    };
    let mut settings = endless::<D2>([221, 41], 0.001);
    settings.cell_size = size;
    settings.time_step = 0.05 * size / fastest;
    settings.storage = storage;
    settings.sides = [
        [
            Side::Wind {
                velocity: along(fastest),
                duct: true,
            },
            Side::Open,
        ],
        [still; 2],
    ];
    let start = |at: V2| {
        (
            along(4.0 * fastest * at[1] / 0.41 * (1.0 - at[1] / 0.41)),
            0.0,
        )
    };
    let mut air = Air::new(gpu, settings, 1, start).expect("the settings are fine");
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    air.set_solids(gpu, &mut encoder, |at| Solid {
        distance: libm::hypotf(at[0] - 0.205, at[1] - 0.2) - 0.05,
        body: 0,
    });
    gpu.queue.submit(Some(encoder.finish()));
    air
}

#[test]
fn drag_of_a_cylinder_in_a_slow_channel() {
    let gpu = gpu();
    let mut air = channel(&gpu, 0.3, Storage::Full);
    run(&gpu, &mut air, 10_000);
    let force = air.read_forces(&gpu).expect("the device works")[0].force;
    let unit = 2.0 / (0.2 * 0.2 * 0.1);
    let (drag, lift) = (force[0] * unit, force[1] * unit);
    println!("drag {drag:.3} (published 5.5795), lift {lift:.4} (published 0.0106)");
    assert!((drag / 5.5795 - 1.0).abs() < 0.04 && (lift - 0.0106).abs() < 0.004);
}

#[test]
fn eddies_leave_a_cylinder_in_turn() {
    let gpu = gpu();
    let mut air = channel(&gpu, 1.5, Storage::Half);
    run(&gpu, &mut air, 12_000);
    let step = f64::from(air.settings().time_step);
    let unit = 2.0 / 0.1;
    let mut series = Vec::new();
    for _ in 0..200 {
        run(&gpu, &mut air, 20);
        let force = air.read_forces(&gpu).expect("the device works")[0].force;
        series.push((force[0] * unit, force[1] * unit));
    }
    let drag = series.iter().map(|s| s.0).sum::<f64>() / series.len() as f64;
    let ends = series
        .iter()
        .fold((0.0, 0.0), |e: (f64, f64), s| (e.0.min(s.1), e.1.max(s.1)));
    let middle = 0.5 * (ends.0 + ends.1);
    // When the lift goes up through its middle, in units of 20 steps.
    let ups: Vec<f64> = (1..series.len())
        .filter(|i| series[i - 1].1 < middle && series[*i].1 >= middle)
        .map(|i| {
            let (a, b) = (series[i - 1].1 - middle, series[i].1 - middle);
            i as f64 - b / (b - a)
        })
        .collect();
    let often = (ups.len() - 1) as f64 / (ups[ups.len() - 1] - ups[0]) / 20.0 / step * 0.1;
    println!(
        "Strouhal number {often:.4} (published 0.3019), drag {drag:.2} (3.19), \
         lift {:.2} to {:.2} (-1.02 to 0.99)",
        ends.0, ends.1
    );
    assert!((often / 0.30188 - 1.0).abs() < 0.03);
    assert!((drag / 3.1884 - 1.0).abs() < 0.1 && (ends.1 / 0.986 - 1.0).abs() < 0.25);
}

/// What is left of a sound in the middle of the box after it should have left, as a part of what
/// it was.
fn echo(gpu: &GpuContext, settle: f32) -> f64 {
    let mut settings = endless::<D2>([64; 2], 0.002);
    settings.sides = [[Side::Open; 2]; 2];
    settings.settle_time = settle;
    let wind = along(0.05);
    let start = |at: V2| {
        let (x, y) = (at[0] - 32.0, at[1] - 32.0);
        (wind, 1e-3 * libm::expf(-(x * x + y * y) / 36.0))
    };
    let mut air = Air::new(gpu, settings, 0, start).expect("the settings are fine");
    let size = |air: &Air<D2>| {
        let flow = air.read_flow(gpu).expect("the device works");
        let sum: f64 = flow
            .iter()
            .map(|(u, p)| {
                let u = *u - wind;
                f64::from(u[0] * u[0] + u[1] * u[1] + 3.0 * p * p)
            })
            .sum();
        sum.sqrt()
    };
    let first = size(&air);
    run(gpu, &mut air, 160);
    size(&air) / first
}

#[test]
fn sound_leaves_through_open_sides() {
    let gpu = gpu();
    let (held, open) = (echo(&gpu, 0.0), echo(&gpu, 100.0));
    println!("left of a sound: {held:.3} with the pressure held, {open:.3} without");
    assert!(open < 0.15 && held > 3.0 * open);
}
