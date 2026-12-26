//! Matter that changes while light is in it, against what is known about time.

use std::f64::consts::TAU;

use ferron_core::glam::{Vec2, Vec3};
use ferron_fields::{
    Beam, Change, D2, D3, Dim, Edge, Envelope, Map, Matter, Maxwell, MaxwellSettings,
    MaxwellSource, Rich, Shape, Signal, Stencil, known,
};
use ferron_gpu::GpuContext;

use crate::common::{close, lavapipe, read, submit, tone};
use crate::maxwell::{plane, run};

const WIDE: Stencil = Stencil::Wide { shortest: 8.0 };
const LONG: u32 = 40;

/// A wave that goes around in matter that changes.
fn ring<D: Dim>(gpu: &GpuContext, matter: Rich, step: f32) -> Maxwell<D> {
    let index = f64::from(matter.permittivity).sqrt();
    let mut settings = MaxwellSettings::<D>::new(vec![matter.into()], 1.0);
    settings.edges = D::per_axis(|_| [Edge::Wrap; 2]);
    settings.stencil = WIDE;
    settings.time_step = step;
    let map = Map::<D>::new(D::per_axis(|axis| if axis == 0 { LONG } else { 4 }), 1.0);
    let wave = [TAU / f64::from(LONG), 0.0, 0.0];
    let (start, _) = plane(&settings, &map, wave, index, [0.0, 0.0, 1.0], |_| 1.0);
    let maxwell = Maxwell::new(gpu, settings, map).expect("valid settings");
    submit(gpu, |encoder| {
        maxwell
            .encode_values(gpu, encoder, &start)
            .expect("the size is right");
    });
    maxwell
}

/// The amplitudes of the electric field along the third axis and the magnetic one along the second,
/// as numbers with a real and an imaginary part, in a wave along the first axis.
fn both<D: Dim>(gpu: &GpuContext, maxwell: &Maxwell<D>) -> [[f64; 2]; 2] {
    let cells = maxwell.map().cells().len();
    let parts = if D::AXES == 2 { [0, 2] } else { [2, 4] };
    let values = read(gpu, maxwell.values(), 0, cells * (D::AXES * 3 - 3));
    let mut seat = 0.0;
    parts.map(|part| {
        let mut sum = [0.0; 2];
        for (i, value) in values[part * cells..][..cells].iter().enumerate() {
            let x = (i % LONG as usize) as f64 + seat;
            let (sin, cos) = libm::sincos(TAU * x / f64::from(LONG));
            sum[0] += 2.0 * value * cos / cells as f64;
            sum[1] += 2.0 * value * sin / cells as f64;
        }
        seat += 0.5;
        sum
    })
}

/// How strong the parts are that go on and go back, by their electric field. The magnetic field is
/// half a step behind, so it is taken twice.
fn apart<D: Dim>(gpu: &GpuContext, maxwell: &mut Maxwell<D>, index: f64) -> [f64; 2] {
    let [electric, before] = both(gpu, maxwell);
    run(gpu, maxwell, 1);
    let [_, after] = both(gpu, maxwell);
    let magnetic = [0, 1].map(|i| (before[i] + after[i]) / 2.0 / index);
    // Light that goes ahead has them in opposite directions here.
    [
        libm::hypot(electric[0] - magnetic[0], electric[1] - magnetic[1]) / 2.0,
        libm::hypot(electric[0] + magnetic[0], electric[1] + magnetic[1]) / 2.0,
    ]
}

fn jumps<D: Dim>(from: f64, to: f64) {
    let gpu = lavapipe();
    let step = 0.25;
    let matter = Rich {
        changes: vec![Change::jump((to - from) as f32, 20.1, 0.2)],
        ..Rich::glass(from.sqrt() as f32)
    };
    let mut maxwell = ring::<D>(&gpu, matter, step);
    let energy = |maxwell: &Maxwell<D>| maxwell.energy(&gpu).expect("read")[0];
    let before = energy(&maxwell);
    // The displacement times the magnetic field, summed up, is the momentum.
    let momentum = |maxwell: &mut Maxwell<D>, permittivity: f64| {
        let [electric, one] = both(&gpu, maxwell);
        run(&gpu, maxwell, 1);
        let [_, two] = both(&gpu, maxwell);
        permittivity
            * (0..2)
                .map(|i| electric[i] * (one[i] + two[i]) / 2.0)
                .sum::<f64>()
    };
    let first = momentum(&mut maxwell, from);
    run(&gpu, &mut maxwell, 200);
    let got = apart(&gpu, &mut maxwell, to.sqrt());
    let expected = known::time_jump(from, to);
    println!("{}D, from {from} to {to}:", D::AXES);
    close("  goes on", got[0], expected[0], 0.01);
    close("  goes back", got[1], expected[1].abs(), 0.02);
    let after = energy(&maxwell);
    close(
        "  energy",
        after / before,
        (1.0 / to + 1.0 / from) * from / 2.0,
        0.01,
    );
    let last = momentum(&mut maxwell, to);
    close("  momentum", last, first, 0.003);
    // The colour changes, but not how long the waves are.
    let period = f64::from(LONG) * to.sqrt() / f64::from(step);
    let turn = |maxwell: &Maxwell<D>| both(&gpu, maxwell)[0];
    let many = 80;
    let samples: Vec<f64> = (0..many)
        .map(|_| {
            run(&gpu, &mut maxwell, 1);
            turn(&maxwell)[0]
        })
        .collect();
    // For a tone, neighbours add up to the middle one times twice the cosine of the turn.
    let (mut top, mut bottom) = (0.0, 0.0);
    for x in samples.windows(3) {
        top += (x[0] + x[2]) * x[1];
        bottom += 2.0 * x[1] * x[1];
    }
    let got = TAU / libm::acos(top / bottom);
    close("  steps for a turn", got, period, 0.01);
}

#[test]
fn light_meets_a_mirror_in_time() {
    jumps::<D2>(1.0, 3.0);
    jumps::<D2>(4.0, 1.5);
    jumps::<D3>(1.0, 3.0);
}

#[test]
fn light_grows_in_a_crystal_in_time() {
    let gpu = lavapipe();
    let (usual, by) = (2.25_f64, 0.45);
    let wave = TAU / f64::from(LONG);
    let own = wave / usual.sqrt() / TAU;
    for (name, times) in [
        ("in the middle of the gap", 2.0),
        ("near its edge", 1.9),
        ("outside", 1.6),
    ] {
        let frequency = times * own;
        let matter = Rich {
            changes: vec![Change::swing(by as f32, frequency as f32)],
            ..Rich::glass(1.5)
        };
        // Whole periods of the crystal.
        let many = 160;
        let step = (1.0 / frequency / f64::from(many)) as f32;
        let mut maxwell = ring::<D2>(&gpu, matter, step);
        let energy = |maxwell: &Maxwell<D2>| maxwell.energy(&gpu).expect("read")[0];
        run(&gpu, &mut maxwell, many * 25);
        let before = energy(&maxwell);
        run(&gpu, &mut maxwell, many * 25);
        let grows = 0.5 * libm::log(energy(&maxwell) / before) / (25.0 / frequency);
        let expected = known::time_crystal(usual, by, frequency, wave, 1.0);
        println!("{name}: {grows:.6}, {expected:.6} expected");
        if expected > 0.0 {
            assert!((grows / expected - 1.0).abs() < 0.02, "{grows} {expected}");
        } else {
            assert!(grows.abs() < 1e-3);
        }
    }
}

#[test]
fn a_moving_grating_shifts_the_colour() {
    // Index waves that move with a part of the speed of light, and light that they send back. It
    // loses as many turns for each unit of time as the waves have.
    let gpu = lavapipe();
    let period = 100_u32;
    let step = 0.4;
    let light = 1.0 / (f64::from(period) * step);
    let usual = 2.25_f64;
    // One turn less in five.
    let swing = light / 5.0;
    let wave = light * usual.sqrt();
    let back = (light - swing) * usual.sqrt();
    // The waves have to be as short as what light has to turn around.
    let waves = wave + back;
    let by = 0.2;
    let matter = Rich {
        changes: vec![Change::waves(
            by as f32,
            swing as f32,
            Vec3::new(waves as f32, 0.0, 0.0),
        )],
        ..Rich::glass(1.5)
    };
    let mut settings = MaxwellSettings::<D2>::new(
        vec![Matter::empty(), Matter::glass(1.5), matter.into()],
        1.0,
    );
    settings.edges[1] = [Edge::Wrap; 2];
    settings.stencil = WIDE;
    settings.time_step = step as f32;
    let mut map = Map::<D2>::new([700, 4], 1.0);
    let block = |lower, upper| Shape::Block {
        lower: Vec2::new(lower, 0.0),
        upper: Vec2::new(upper, 4.0),
    };
    map.fill(1, &block(0.0, 700.0));
    let deep = 300.0;
    map.fill(2, &block(250.0, 250.0 + deep));
    let mut maxwell = Maxwell::new(&gpu, settings, map).expect("valid settings");
    let beam = Beam {
        at: Vec2::new(100.0, 2.0),
        towards: Vec2::X,
        width: f32::INFINITY,
        focus: None,
        amplitude: 1.0,
        signal: Signal {
            envelope: Envelope::Steady { rise: 400.0 },
            ..Signal::tone(light as f32)
        },
    };
    maxwell.set_sources(
        &gpu,
        &[MaxwellSource::Beam {
            beam,
            electric: Vec3::Z,
        }],
    );
    let samples = 5 * period;
    // Behind the source, there is only what comes back.
    maxwell.set_antennas(
        &gpu,
        &[Vec2::new(60.0, 2.0), Vec2::new(650.0, 2.0)],
        2,
        samples,
    );
    run(&gpu, &mut maxwell, 60 * period);
    let heard = read(&gpu, maxwell.heard(), 0, 2 * samples as usize);
    let one = |i: usize, turns: f64| {
        let one: Vec<f64> = heard.iter().skip(i).step_by(2).copied().collect();
        tone(&one, turns / f64::from(period)).0
    };
    let shifted = one(0, 0.8);
    let same = one(0, 1.0);
    // Both waves feed each other, as in a mirror of many layers (Kogelnik 1969). Each photon keeps
    // its place, and the ones that come back have less energy.
    let pull = |turn: f64| TAU * turn * by / (4.0 * usual.sqrt());
    let slope = libm::sqrt(pull(light) * pull(light - swing));
    let expected = libm::sqrt((light - swing) / light) * libm::tanh(slope * f64::from(deep));
    println!("comes back: {shifted:.4} shifted, {same:.4} in the first colour");
    close("shifted", shifted, expected, 0.05);
    assert!(same < 0.05 * shifted);
    let gone = one(1, 1.0);
    let expected = 1.0 / libm::cosh(slope * f64::from(deep));
    close("goes through", gone, expected, 0.05);
}
