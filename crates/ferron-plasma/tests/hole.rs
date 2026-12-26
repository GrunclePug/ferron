//! Gas around a black hole against what is known exactly.

use std::f64::consts::PI;

use ferron_gpu::GpuContext;
use ferron_plasma::known::{Inflow, Torus};
use ferron_plasma::{
    Edge, Fall, Hole, Method, Plasma, Settings, Slopes, Solver, Start, State, Steps,
};

#[path = "shared/run.rs"]
mod shared;

use shared::{gas, gpu, numbers, start, until};

const RING: Torus = Torus::COMPARED;

fn around(cells: [u32; 3], spin: f64, inner: f64, outer: f64) -> Settings {
    Settings::hole(Hole {
        cells,
        spin,
        inner,
        outer,
        squeeze: 0.0,
        beyond: Edge::Open,
    })
}

fn ring([r, theta, _]: [f64; 3]) -> State {
    RING.at(r, theta).unwrap_or_default()
}

/// How far the density is off in the mean.
fn off(found: &[State], exact: &[State]) -> f64 {
    let (mut sum, mut all) = (0.0, 0.0);
    for (a, b) in found.iter().zip(exact) {
        sum += libm::fabs(a.density - b.density);
        all += b.density;
    }
    sum / all
}

/// The ring of Fishbone and Moncrief (1976) without a field, whose pressure holds it.
fn ring_stays(gpu: &GpuContext, cells: [u32; 3], method: Method) -> f64 {
    let mut settings = around(cells, RING.spin, 1.2, 50.0);
    settings.method = method;
    let mut plasma = start(gpu, settings, &Start::new(&ring));
    let begin = gas(gpu, &plasma);
    let first = plasma.read_totals(gpu).expect("the device works");
    until(gpu, &mut plasma, 50.0);
    let last = plasma.read_totals(gpu).expect("the device works");
    let off = off(&gas(gpu, &plasma), &begin);
    let mass = last.mass / first.mass - 1.0;
    let turn = last.momentum[2] / first.momentum[2] - 1.0;
    println!(
        "{cells:?} {method:?}: density off by {off:.4}, mass by {mass:.1e}, angular momentum by {turn:.1e}"
    );
    // The limits for thin gas take some of its motion away, at the edge of the ring.
    let most = if cells[0] > 32 { 3e-6 } else { 2e-5 };
    assert!(libm::fabs(mass) < 3e-6 && libm::fabs(turn) < most);
    off
}

#[test]
fn a_ring_without_a_field_stays() {
    let gpu = gpu();
    for (method, most) in [
        (Method::default(), 0.014),
        (
            Method {
                slopes: Slopes::Curved,
                steps: Steps::Three,
                ..Method::default()
            },
            0.010,
        ),
    ] {
        let off = [32, 64].map(|n| ring_stays(&gpu, [n, n, 1], method));
        assert!(off[1] < most && off[1] < 0.4 * off[0]);
    }
}

/// In 3D it is the same ring, also where cells around the axis are merged.
#[test]
fn a_ring_stays_in_3d() {
    let gpu = gpu();
    let flat = ring_stays(&gpu, [32, 32, 1], Method::default());
    let deep = ring_stays(&gpu, [32, 32, 32], Method::default());
    assert!(deep < 1.01 * flat);
}

/// Gas that falls in evenly (Michel 1972), with a field along its way that changes nothing.
#[test]
fn even_inflow_stays() {
    let gpu = gpu();
    let inflow = Inflow {
        sonic: 8.0,
        heat_ratio: 4.0 / 3.0,
    };
    let fall = |[r, _, _]: [f64; 3]| inflow.at(r);
    for strong in [0.0, 1.0, 10.0] {
        for solver in [Solver::Simple, Solver::Full] {
            let along = move |[_, theta, _]: [f64; 3]| [0.0, 0.0, -strong * libm::cos(theta)];
            let found = [32, 64].map(|n| {
                let mut settings = around([n, 16, 1], 0.0, 1.5, 20.0);
                if let ferron_plasma::World::Hole(hole) = &mut settings.world {
                    hole.beyond = Edge::Held;
                }
                settings.method.solver = solver;
                settings.least = [1e-7, 1e-10];
                let begin = Start::new(&fall).potential(&along);
                let mut plasma = start(&gpu, settings, &begin);
                let first = gas(&gpu, &plasma);
                plasma.watch(&gpu, 4.0, 10);
                until(&gpu, &mut plasma, 40.0);
                let falls = plasma.read_falls(&gpu).expect("the device works");
                let last = falls.last().expect("some steps were taken");
                assert!(libm::fabs(last.field - 2.0 * PI * strong) < 1e-5 * strong.max(1e-9));
                [
                    off(&gas(&gpu, &plasma), &first),
                    last.mass / inflow.rate() - 1.0,
                ]
            });
            let order = libm::log2(found[0][0] / found[1][0]);
            println!(
                "field {strong}, {solver:?}: density and rate are off by {found:.5?}, order {order:.2}"
            );
            assert!(found[1][0] < 0.004 && libm::fabs(found[1][1]) < 0.005 && order > 1.7);
        }
    }
}

/// The mean of what fell since `time`.
fn since(falls: &[Fall], time: f64) -> Fall {
    let some: Vec<_> = falls.iter().filter(|fall| fall.time > time).collect();
    let mean =
        |of: fn(&Fall) -> f64| some.iter().map(|fall| of(fall)).sum::<f64>() / some.len() as f64;
    Fall {
        time,
        step: mean(|fall| fall.step),
        mass: mean(|fall| fall.mass),
        energy: mean(|fall| fall.energy),
        momentum: mean(|fall| fall.momentum),
        field: mean(|fall| fall.field),
    }
}

/// A hole that turns in a strong field gives energy away (Blandford and Znajek 1977): for a field
/// that points away evenly, `Φ² Ω² / 6π`, with a correction for fast ones by Tchekhovskoy et al.
/// (2010).
#[test]
fn a_hole_pays_with_its_spin() {
    let gpu = gpu();
    for (spin, solver) in [
        (0.5, Solver::Simple),
        (0.9, Solver::Simple),
        (0.5, Solver::Full),
        (0.9, Solver::Full),
    ] {
        let kerr = 1.0 + libm::sqrt(1.0 - spin * spin);
        let turn = spin / (2.0 * kerr);
        let mut settings = around([64, 48, 1], spin, 0.9 * kerr, 100.0);
        settings.least = [1e-5, 1e-7];
        // The gas that has to be put in takes its share. With at most 30, 100, 300, 1000 and 3000
        // times as much field as gas the hole gives 1.54, 1.16, 1.05, 1.015 and 1.004 of what is
        // expected at a spin of 0.5.
        settings.magnetic = 1000.0;
        settings.method.solver = solver;
        let still = |_: [f64; 3]| State::default();
        let away = |[_, theta, _]: [f64; 3]| [0.0, 0.0, -libm::cos(theta)];
        let begin = Start::new(&still).potential(&away);
        let mut plasma = start(&gpu, settings, &begin);
        plasma.watch(&gpu, kerr, 10);
        until(&gpu, &mut plasma, 60.0);
        let mean = since(&plasma.read_falls(&gpu).expect("the device works"), 40.0);
        let simple = mean.field * mean.field * turn * turn / (6.0 * PI);
        let square = turn * turn;
        let exact = simple * (1.0 + 1.38 * square - 9.2 * square * square);
        let share = -mean.energy / exact;
        println!("spin {spin} {solver:?}: {mean:.4?}, energy {share:.3} of what is expected");
        assert!(libm::fabs(share - 1.0) < 0.025);
        assert!(libm::fabs(mean.field - 2.0 * PI) < 1e-4);
        assert!(mean.efficiency() > 1.0);
    }
}

/// What goes through both ends is what the gas loses, and two runs are the same to the last digit.
fn a_ring_falls(cells: [u32; 3], time: f64) {
    let gpu = gpu();
    // Some gas everywhere, so that none has to be added.
    let gas_at = |[r, theta, phi]: [f64; 3]| {
        let mut gas = ring([r, theta, phi]);
        gas.density = gas.density.max(0.01 / r);
        gas.pressure = gas.pressure.max(0.001 / r);
        gas
    };
    let loops = |[r, theta, _]: [f64; 3]| {
        let gas = ring([r, theta, 0.0]);
        [0.0, 0.0, 1.5 * (gas.density - 0.2).max(0.0)]
    };
    // Measured once at the inner end, and once at the outer one.
    let [inner, outer] = [0.0, 1e9].map(|radius| {
        let mut settings = around(cells, RING.spin, 1.2, 50.0);
        settings.least = [1e-7, 1e-10];
        settings.trust = 1e-6;
        let begin = Start::new(&gas_at).potential(&loops);
        let mut plasma: Plasma = start(&gpu, settings, &begin);
        plasma.watch(&gpu, radius, 1);
        let first = plasma.read_totals(&gpu).expect("the device works");
        until(&gpu, &mut plasma, time);
        let last = plasma.read_totals(&gpu).expect("the device works");
        assert_eq!(last.divergence, 0.0);
        let lost = [
            first.mass - last.mass,
            first.energy - last.energy,
            first.momentum[2] - last.momentum[2],
        ];
        let mut through = [0.0; 3];
        for fall in &plasma.read_falls(&gpu).expect("the device works") {
            for (sum, part) in through
                .iter_mut()
                .zip([fall.mass, fall.energy, fall.momentum])
            {
                *sum += part * fall.step;
            }
        }
        (first, lost, through, gas(&gpu, &plasma))
    });
    let (first, lost, into, found) = inner;
    let (_, _, from_outside, again) = outer;
    println!("{cells:?}: lost {lost:.5?}, went in {into:.5?}, came {from_outside:.5?}");
    let size = [first.mass, first.energy, first.momentum[2]];
    for k in 0..3 {
        let off = (lost[k] - into[k] + from_outside[k]) / size[k];
        println!("    off by {off:.1e} of {:.3}", size[k]);
        assert!(libm::fabs(off) < [1e-6, 3e-5, 1e-6][k]);
    }
    assert!(
        found
            .iter()
            .zip(&again)
            .all(|(a, b)| numbers(a) == numbers(b))
    );
}

#[test]
fn a_ring_falls_in() {
    a_ring_falls([64, 48, 1], 60.0);
}

#[test]
fn a_ring_falls_in_3d() {
    a_ring_falls([32, 24, 16], 40.0);
}

/// Gas that falls in from far away leaves nothing behind it: beyond an open edge there is none.
#[test]
fn nothing_comes_in_from_outside() {
    let gpu = gpu();
    let inflow = Inflow {
        sonic: 8.0,
        heat_ratio: 4.0 / 3.0,
    };
    let fall = |[r, _, _]: [f64; 3]| inflow.at(r);
    let mut settings = around([32, 16, 1], 0.0, 1.5, 20.0);
    settings.least = [1e-7, 1e-10];
    let mut plasma = start(&gpu, settings, &Start::new(&fall));
    plasma.watch(&gpu, 1e9, 1);
    until(&gpu, &mut plasma, 100.0);
    let falls = plasma.read_falls(&gpu).expect("the device works");
    let come: f64 = falls.iter().map(|fall| fall.mass * fall.step).sum();
    let share = come / (inflow.rate() * 100.0);
    println!("{share:.3} of the gas that fell in before comes in");
    // All of it would come in if the gas at the edge went on beyond it.
    assert!((-0.01..0.1).contains(&share));
}
