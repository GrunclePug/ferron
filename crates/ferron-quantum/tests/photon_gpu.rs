//! The wave of a photon on the GPU against the plate on the CPU, and against what is known.
#![cfg(feature = "gpu")]

use std::f64::consts::TAU;

use ferron_gpu::{GpuContext, read_buffer};
use ferron_quantum::{Complex, Photon, PhotonSettings, Plate};

fn device() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

/// The light of both parts at a time.
fn light(gpu: &GpuContext, photon: &mut Photon, time: f64) -> [Vec<Complex>; 2] {
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    photon.encode(gpu, &mut encoder, time);
    gpu.queue.submit(Some(encoder.finish()));
    let cells: usize = photon.settings().size.iter().map(|n| *n as usize).product();
    let all: Vec<[f32; 2]> = read_buffer(gpu, photon.light(), 2 * cells).expect("the device works");
    let part = |part: &[[f32; 2]]| {
        let values = part.iter();
        values
            .map(|[a, b]| Complex::new((*a).into(), (*b).into()))
            .collect()
    };
    [part(&all[..cells]), part(&all[cells..])]
}

fn slits(settings: &PhotonSettings) -> Plate {
    let parts = settings.plate(|[y, z]| {
        [-3.0, 2.5].map(|at| {
            let inside = (y - at).abs() < 1.0 && z.abs() < 2.0;
            Complex::from(f64::from(u8::from(inside)))
        })
    });
    Plate::new(settings.clone(), &parts).expect("it makes sense")
}

#[test]
fn light_of_one_colour_agrees_with_the_plain_version() {
    let gpu = device();
    for size in [[128, 256, 1], [32, 64, 128]] {
        let mut settings = PhotonSettings::new(size, 0.25);
        settings.length = None;
        settings.overlap = 0.6;
        settings.beam = 9.0;
        let plate = slits(&settings);
        let mut photon = Photon::new(&gpu, &plate).expect("it fits");
        let found = light(&gpu, &mut photon, 0.0);
        let mut worst: f64 = 0.0;
        for column in (0..size[0] as usize).step_by(5) {
            let x = settings.along(0, column);
            for (part, found) in found.iter().enumerate() {
                let layer = if x > 0.0 { part + 1 } else { 0 };
                let [expected, _] = plate.slice(layer, x, 1.0);
                for (cell, expected) in expected.iter().enumerate() {
                    let value = found[cell * size[0] as usize + column];
                    let expected = if x < 0.0 && part == 1 {
                        Complex::ZERO
                    } else {
                        *expected
                    };
                    worst = worst.max((value - expected).size());
                }
            }
        }
        println!("{size:?}: off by {worst:.1e}");
        assert!(worst < 2e-5);
    }
}

/// A photon with a length is a sum of many colours. Within two wavelengths behind the plate, light
/// is missing that only skims along it. And at the sides, the grid ends.
#[test]
fn a_photon_with_a_length_agrees_with_a_sum_over_colours() {
    let gpu = device();
    for (size, limit) in [([256, 256, 1], 1.5e-3), ([128, 128, 128], 4e-3)] {
        let mut settings = PhotonSettings::new(size, 0.25);
        settings.length = Some(2.0);
        settings.overlap = 0.5;
        let plate = slits(&settings);
        let mut photon = Photon::new(&gpu, &plate).expect("it fits");
        let mut worst: f64 = 0.0;
        for (time, x) in [(0.0, 2.0), (7.3, 2.0), (7.3, 8.0)] {
            let found = light(&gpu, &mut photon, time);
            let column = ((x + settings.before) / settings.spacing) as usize;
            let x = settings.along(0, column);
            // Its amplitude has a spectrum that is a bell curve.
            let wide = 1.0 / (2.0 * TAU * 2.0);
            let mut sums = [1, 2].map(|_| vec![Complex::ZERO; settings.plate_cells()]);
            for step in -20..=20 {
                let off = f64::from(step) * 0.4;
                let colour = 1.0 + off * wide;
                let weight = 0.4 / libm::sqrt(2.0 * TAU) * libm::exp(-0.25 * off * off);
                let turn = Complex::turned(weight, -TAU * colour * time);
                for (layer, sum) in sums.iter_mut().enumerate() {
                    let [field, _] = plate.slice(layer + 1, x, colour);
                    for (sum, value) in sum.iter_mut().zip(field) {
                        *sum += value * turn;
                    }
                }
            }
            let mut here: f64 = 0.0;
            for (found, sum) in found.iter().zip(&sums) {
                for (cell, expected) in sum.iter().enumerate() {
                    let high = size[1] as usize;
                    let middle = |axis: usize, cell: usize| {
                        let half = 0.25 * f64::from(size[axis]) * settings.spacing;
                        size[axis] == 1 || settings.along(axis, cell).abs() < half
                    };
                    if middle(1, cell % high) && middle(2, cell / high) {
                        let value = found[cell * size[0] as usize + column];
                        here = here.max((value - *expected).size());
                    }
                }
            }
            println!("{size:?}, at {x} and time {time}: off by {here:.1e}");
            worst = worst.max(here);
        }
        assert!(worst < limit);
    }
}

#[test]
fn a_free_photon_goes_as_fast_as_light() {
    let gpu = device();
    let mut settings = PhotonSettings::new([512, 64, 1], 0.125);
    settings.beam = f64::INFINITY;
    settings.before = 20.0;
    let all = settings.plate(|_| [Complex::ONE, Complex::ZERO]);
    let plate = Plate::new(settings.clone(), &all).expect("it makes sense");
    let mut photon = Photon::new(&gpu, &plate).expect("it fits");
    for time in [-4.0, 0.0, 14.0, 28.0] {
        let [found, _] = light(&gpu, &mut photon, time);
        let [mut total, mut place] = [0.0; 2];
        for (cell, value) in found[..512].iter().enumerate() {
            total += value.power();
            place += value.power() * settings.along(0, cell);
        }
        println!("at time {time} it is at {:.4}", place / total);
        assert!((place / total - time).abs() < 1e-3);
    }
}

/// The grid goes around, but light must not: neither before it comes, nor after it has left.
#[test]
fn a_photon_doesnt_come_back() {
    let gpu = device();
    let mut settings = PhotonSettings::new([512, 256, 1], 0.125);
    settings.length = Some(4.0);
    settings.before = 12.0;
    let plate = slits(&settings);
    let mut photon = Photon::new(&gpu, &plate).expect("it fits");
    let mut behind = |time: f64, first: f64, last: f64| -> f64 {
        let [found, _] = light(&gpu, &mut photon, time);
        let cells = found.iter().enumerate();
        let there = cells.filter(|(cell, _)| {
            let x = settings.along(0, cell % 512);
            (first..last).contains(&x)
        });
        there.map(|(_, value)| value.power()).fold(0.0, f64::max)
    };
    let before = behind(-19.0, 0.0, 52.0);
    let after = behind(58.0, 0.0, 12.0);
    println!(
        "chance where no light can be: {before:.1e} before it comes, {after:.1e} after it left"
    );
    assert!(before < 1e-4 && after < 1e-4);
}

#[test]
fn another_plate_gives_other_light() {
    let gpu = device();
    let settings = PhotonSettings::new([64, 64, 1], 0.25);
    let first = slits(&settings);
    let closed = settings.plate(|_| [Complex::ZERO; 2]);
    let closed = Plate::new(settings, &closed).expect("it makes sense");
    let mut photon = Photon::new(&gpu, &first).expect("it fits");
    let power = |parts: [Vec<Complex>; 2]| -> f64 {
        let row = |cell: usize| cell % 64 > 30;
        let cells = parts[0].iter().enumerate();
        cells.filter(|(i, _)| row(*i)).map(|(_, a)| a.power()).sum()
    };
    let before = power(light(&gpu, &mut photon, 5.0));
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    photon.set_plate(&gpu, &mut encoder, &closed);
    gpu.queue.submit(Some(encoder.finish()));
    let after = power(light(&gpu, &mut photon, 5.0));
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    photon.set_plate(&gpu, &mut encoder, &first);
    gpu.queue.submit(Some(encoder.finish()));
    let again = power(light(&gpu, &mut photon, 5.0));
    assert!(before > 1.0 && after < 1e-9 && again.to_bits() == before.to_bits());
}
