//! Rings: how large that of M87* is, how much thinner each ring is than the one before, and the
//! numbers of the pictures of both holes that the Event Horizon Telescope saw.

use std::f64::consts::PI;

use ferron_blackhole::gas::{Radio, Shape};
use ferron_blackhole::gas_tracer::{Eye, GasKind, GasTracer, GasView, Kind, Source};
use ferron_blackhole::rays::{Kerr, Place, Ray, compass};
use ferron_blackhole::ring::{edge, orbits};
use ferron_blackhole::sources::{BEAM, M87, SGR_A, Target};
use ferron_blackhole::synchrotron::JANSKY;
use ferron_blackhole::telescope::Picture;
use ferron_gpu::{GpuContext, read_buffer};

/// The shadow of a hole with the mass and distance of M87* is as large as the ring that was
/// measured, for any spin, to within two of its uncertainties. Gas shines a little outside of the
/// shadow, so it has to be the smaller one.
#[test]
fn the_ring_of_m87_has_its_size() {
    let [least, most] = M87.measured.ring;
    for spin in [0.0, 0.5, 0.94, 0.998] {
        let points = edge(Kerr { spin }, M87.theta.to_radians(), 720);
        let area: f64 = (0..points.len())
            .map(|index| {
                let (a, b) = (points[index], points[(index + 1) % points.len()]);
                0.5 * (a.0 * b.1 - a.1 * b.0)
            })
            .sum();
        let size = 2.0 * libm::sqrt(area.abs() / PI) * M87.unit();
        println!("spin {spin}: {size:.1} millionths of a second of arc");
        let (ring, uncertain) = (0.5 * (least + most), 0.5 * (most - least));
        assert!(size < ring && ring - size < 2.0 * uncertain);
    }
}

/// The radii where a ray crosses the plane of the equator, one after the other.
fn crossings(kerr: Kerr, theta: f64, at: [f64; 2]) -> Vec<f64> {
    let eye = Place::new(0.0, 1.0, theta, 0.0).direction;
    let (south, east) = compass(eye);
    let mut ray = Ray::from_afar(kerr, eye, east * at[0] - south * at[1], 0.0);
    let mut found = Vec::new();
    for _ in 0..20_000 {
        let before = ray;
        ray.step(ray.stride(0.02));
        if before.n.z * ray.n.z < 0.0 {
            // Newton's method on the step that ends in the plane.
            let mut part = 0.0;
            for _ in 0..6 {
                let mut there = before;
                there.step(part);
                part -= there.n.z / there.n_rate.z;
            }
            let mut there = before;
            there.step(part);
            if there.v <= 0.0 {
                break;
            }
            found.push(there.radius());
        }
        if ray.v <= 0.0 || ray.is_dark() {
            break;
        }
    }
    found
}

/// The images of a glowing band from radius 5 to 10 get thinner by the exponent of Lyapunov with
/// every half turn, and so does their light (Johnson et al. 2020). Without spin that is e^π = 23.14.
#[test]
fn each_ring_is_thinner() {
    for (spin, theta, index) in [
        (0.0, 0.3, 20),
        (0.5, 0.3, 5),
        (0.94, 0.3, 30),
        (0.94, 1.2, 16),
    ] {
        let kerr = Kerr { spin };
        let (orbit, [right, up]) = orbits(kerr, theta, 48)[index];
        let size = libm::hypot(right, up);
        let wanted = libm::exp(orbit.lyapunov(kerr));
        // How far outside of the edge, as a part of it, crossing number `n` is at this radius.
        let find = |n: usize, radius: f64| {
            let (mut inside, mut outside) = (1e-13_f64, 3.0_f64);
            for _ in 0..70 {
                let middle = libm::sqrt(inside * outside);
                let at = [right * (1.0 + middle), up * (1.0 + middle)];
                let there = crossings(kerr, theta, at).get(n).copied();
                if there.is_some_and(|there| there < radius) {
                    inside = middle;
                } else {
                    outside = middle;
                }
            }
            inside
        };
        let widths: Vec<f64> = (1..6)
            .map(|n| (find(n, 10.0) - find(n, 5.0)) * size)
            .collect();
        let ratios: Vec<f64> = widths.windows(2).map(|pair| pair[0] / pair[1]).collect();
        println!("spin {spin}, angle {theta}: {wanted:.2} wanted, {ratios:.2?} found");
        assert!((ratios[3] / wanted - 1.0).abs() < 0.01);
    }
}

/// A picture of one of both holes, and its numbers before and after the blur of the telescope.
fn picture(target: &Target) -> [Picture; 2] {
    let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
    let side = 128;
    let kind = Kind {
        gas: GasKind::HotFlow,
        polarised: true,
        faraday: true,
        blobs: false,
        frozen: false,
        fine: true,
    };
    let mut tracer = GasTracer::new(&gpu, side, side, kind).expect("the size is fine");
    let view = GasView {
        kerr: Kerr { spin: target.spin },
        eye: Eye::Afar {
            theta: target.theta.to_radians(),
            phi: 0.0,
            width: target.field / target.unit(),
            time: 0.0,
            roll: target.roll.to_radians(),
        },
        gas: Source::Formula(Shape::HotFlow(target.flow)),
        blobs: &[],
        radio: Radio {
            suns: target.suns,
            frequency: 2.3e11,
            faraday: true,
        },
        reach: 50.0,
        fineness: 1.0,
    };
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    tracer
        .encode(&gpu, &mut encoder, &view, [None, None])
        .expect("the gas is of that kind");
    gpu.queue.submit(Some(encoder.finish()));
    let light: Vec<[f32; 4]> =
        read_buffer(&gpu, tracer.light(), (side * side) as usize).expect("the device works");
    let sharp = Picture {
        pixels: side as usize,
        light: light.iter().map(|light| light.map(f64::from)).collect(),
    };
    let blurred = sharp.blurred(BEAM * f64::from(side) / target.field);
    [sharp, blurred]
}

/// The gas that was chosen for M87* and Sgr A* has the light, ring and polarisation that were
/// measured.
#[test]
fn both_holes_look_as_measured() {
    for target in [M87, SGR_A] {
        let [sharp, blurred] = picture(&target);
        let pixel = target.field / sharp.pixels as f64;
        let sterad = libm::pow((pixel * 1e-6 / 3600.0).to_radians(), 2.0);
        let light = sharp.summary().total * sterad / JANSKY;
        let numbers = blurred.summary();
        let ring = blurred.ring()[0] * pixel;
        let [real, imaginary] = numbers.swirl;
        let swirl = libm::hypot(real, imaginary);
        let turn = libm::atan2(imaginary, real).to_degrees();
        println!(
            "{}: {light:.2} Jy, ring {ring:.1}, polarised {:.1} % in all and {:.1} % on average, \
             β2 {swirl:.3} at {turn:.0} degrees, circular {:.1} %",
            target.name,
            100.0 * numbers.net,
            100.0 * numbers.average,
            100.0 * numbers.circular,
        );
        let measured = target.measured;
        assert!((light / measured.light - 1.0).abs() < 0.05);
        assert!((measured.ring[0]..=measured.ring[1]).contains(&ring));
        // The telescope doesn't measure single percents better than this.
        let near = |[least, most]: [f64; 2], found: f64, slack: f64| {
            assert!((least - slack..=most + slack).contains(&found), "{found}");
        };
        near(
            measured.average.expect("both have it"),
            100.0 * numbers.average,
            0.5,
        );
        if let Some([size, angle]) = measured.swirl {
            near(size, swirl, 0.005);
            near(angle, turn, 5.0);
        }
    }
}
