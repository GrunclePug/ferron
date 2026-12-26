//! A hot spot in orbit: its light against the formula for a point that moves, and its loops of
//! polarisation against what GRAVITY saw at Sgr A*.

use std::f64::consts::{PI, TAU};

use ferron_blackhole::gas::{Blob, FieldLines, HotFlow, Radio, Shape};
use ferron_blackhole::gas_tracer::{Eye, GasKind, GasTracer, GasView, Kind, Source};
use ferron_blackhole::rays::{Kerr, Place, Ray, compass};
use ferron_blackhole::reference::{Flow, Gas, gather};
use ferron_blackhole::sources::SGR_A;
use ferron_blackhole::stokes::Medium;
use ferron_gpu::{GpuContext, read_buffer};
use glam::{DMat2, DVec2, DVec4};

const RADIUS: f64 = 9.0;
/// Light gets weaker with this power of the frequency.
const SLOPE: f64 = 0.7;

/// A blob that lets all light through, and circles as one piece.
struct Spot(Blob);

impl Gas for Spot {
    fn flow(&self, kerr: Kerr, place: &Place) -> Option<Flow> {
        Some(Flow {
            velocity: kerr.circling(place, kerr.turning(RADIUS))?,
            field: DVec4::ZERO,
        })
    }

    fn medium(&self, kerr: Kerr, place: &Place, frequency: f64, _: f64) -> Medium {
        let light = self.0.share(kerr, place) * libm::pow(frequency, -SLOPE);
        Medium {
            emission: [light, 0.0, 0.0, 0.0],
            ..Medium::default()
        }
    }

    fn reach(&self) -> f64 {
        RADIUS + 6.0 * self.0.size
    }

    fn stride(&self, _: &Place) -> f64 {
        0.5 * self.0.size / RADIUS
    }
}

/// Somebody far away at an angle to the axis.
struct Watcher {
    kerr: Kerr,
    theta: f64,
}

impl Watcher {
    fn ray(&self, at: DVec2) -> Ray {
        let eye = Place::new(0.0, 1.0, self.theta, 0.0).direction;
        let (south, east) = compass(eye);
        Ray::from_afar(self.kerr, eye, east * at.x - south * at.y, 0.0)
    }

    /// Where the light of a point of the picture first left the plane of the equator.
    fn landing(&self, at: DVec2) -> Ray {
        let mut ray = self.ray(at);
        loop {
            let before = ray;
            ray.step(ray.stride(0.02));
            if before.n.z * ray.n.z < 0.0 {
                let mut part = 0.0;
                for _ in 0..6 {
                    let mut there = before;
                    there.step(part);
                    part -= there.n.z / there.n_rate.z;
                }
                let mut there = before;
                there.step(part);
                return there;
            }
        }
    }

    /// Time, radius and angle around the axis of [`Watcher::landing`].
    fn event(&self, at: DVec2) -> [f64; 3] {
        let place = self.landing(at).place();
        [place.time, place.radius, place.phi()]
    }

    /// The point of the picture where something shows that circles at [`RADIUS`] and is at `phase`
    /// when the light arrives, and its light for each unit of volume.
    fn find(&self, phase: f64) -> (DVec2, f64) {
        let omega = self.kerr.turning(RADIUS);
        let off = |at: DVec2| {
            let [time, radius, phi] = self.event(at);
            let turn = phi - phase - omega * time;
            DVec2::new(radius - RADIUS, turn - TAU * (turn / TAU).round())
        };
        let (sin, cos) = libm::sincos(phase - omega * RADIUS * libm::sin(self.theta));
        let mut at = DVec2::new(sin, -cos * libm::cos(self.theta)) * (RADIUS + 1.0);
        let side = 1e-4;
        for _ in 0..40 {
            let slope = |way: DVec2| (off(at + way * side) - off(at - way * side)) / (2.0 * side);
            let change = DMat2::from_cols(slope(DVec2::X), slope(DVec2::Y)).inverse() * off(at);
            at -= change * (1.0 / change.length()).min(1.0);
        }
        assert!(off(at).length() < 1e-9, "no image for {phase}");
        // How far apart the light of points next to each other left. All of it arrives at the same
        // time, so the area between is the same for everybody.
        let ray = self.landing(at);
        let place = ray.place();
        let apart = |way: DVec2| {
            let (a, b) = (self.event(at + way * side), self.event(at - way * side));
            let part = |index: usize| (a[index] - b[index]) / (2.0 * side);
            DVec4::new(part(0), part(1), 0.0, part(2))
        };
        let (right, up) = (apart(DVec2::X), apart(DVec2::Y));
        let dot = |a, b| self.kerr.dot(&place, a, b);
        let mixed = dot(right, up);
        let area = libm::sqrt(dot(right, right) * dot(up, up) - mixed * mixed);
        let shift = -1.0 / ray.momentum().dot(self.kerr.sinking(&place, 0.0));
        (at, libm::pow(shift, 3.0 + SLOPE) / area)
    }

    /// All light of a blob in the part of the picture around `middle`.
    fn light(&self, spot: &Spot, middle: DVec2) -> f64 {
        const SIDE: usize = 60;
        let pixel = 20.0 * spot.0.size / SIDE as f64;
        let mut sum = 0.0;
        for index in 0..SIDE * SIDE {
            let to = |index: usize| (index as f64 + 0.5 - 0.5 * SIDE as f64) * pixel;
            let at = middle + DVec2::new(to(index % SIDE), to(index / SIDE));
            sum += gather(self.ray(at), [1.0, 0.0], spot, 1.0)[0];
        }
        sum * pixel * pixel
    }
}

/// The light of a small blob through one orbit follows from its shift to the third power and more,
/// and from how the hole bends the light around it: the formula knows nothing of gas. The smaller
/// the blob is, the better it agrees.
#[test]
fn the_light_of_a_spot_follows_the_formula() {
    for (spin, theta) in [(0.0, 1.0), (0.9, 1.0)] {
        let watcher = Watcher {
            kerr: Kerr { spin },
            theta,
        };
        let (mut errors, mut curve) = ([0.0_f64; 2], Vec::new());
        for step in 0..8 {
            let phase = TAU * f64::from(step) / 8.0 + 0.2;
            let (at, bright) = watcher.find(phase);
            for (error, size) in errors.iter_mut().zip([0.4, 0.2]) {
                let spot = Spot(Blob {
                    radius: RADIUS,
                    phase,
                    size,
                    density: 1.0,
                    heat: 1.0,
                    shear: 0.0,
                });
                // The volume for somebody who moves with it.
                let place = Place::new(0.0, RADIUS, 0.5 * PI, 0.0);
                let volume =
                    libm::pow(TAU, 1.5) * size * size * size * watcher.kerr.sinking(&place, 0.0).x;
                let light = watcher.light(&spot, at) / volume;
                *error = error.max((light / bright - 1.0).abs());
            }
            curve.push(bright);
        }
        let most = curve.iter().fold(0.0, |a: f64, b| a.max(*b));
        let least = curve.iter().fold(f64::MAX, |a: f64, b| a.min(*b));
        println!(
            "spin {spin}: the brightest is {:.1} times the faintest, blobs are {:.1e} and {:.1e} off",
            most / least,
            errors[0],
            errors[1]
        );
        assert!(errors[1] < 0.35 * errors[0] && errors[1] < 0.01);
    }
}

/// `Q` and `U` of all light through one orbit, against `I`, from the graphics card.
fn loops(lines: FieldLines, theta: f64) -> Vec<[f64; 2]> {
    const STEPS: usize = 32;
    const SIDE: u32 = 72;
    let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
    let kerr = Kerr { spin: 0.0 };
    let kind = Kind {
        gas: GasKind::HotFlow,
        polarised: true,
        faraday: false,
        blobs: true,
        frozen: false,
        fine: false,
    };
    let mut tracer = GasTracer::new(&gpu, SIDE, SIDE, kind).expect("the size is fine");
    let period = TAU / kerr.turning(RADIUS);
    (0..STEPS)
        .map(|step| {
            let view = GasView {
                kerr,
                eye: Eye::Afar {
                    theta,
                    phi: 0.0,
                    width: 26.0,
                    time: period * step as f64 / STEPS as f64,
                    roll: 0.0,
                },
                gas: Source::Formula(Shape::HotFlow(HotFlow {
                    density: 1e4,
                    heat: 1.0,
                    height: 0.5,
                    magnetism: 1e3,
                    infall: 0.0,
                    lines,
                })),
                blobs: &[Blob {
                    radius: RADIUS,
                    phase: 0.0,
                    size: 0.8,
                    density: 1e5,
                    heat: 1000.0,
                    shear: 0.0,
                }],
                radio: Radio {
                    suns: SGR_A.suns,
                    // A wavelength of 2.2 thousandths of a millimetre.
                    frequency: 1.36e14,
                    faraday: false,
                },
                reach: 20.0,
                fineness: 1.0,
            };
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            tracer
                .encode(&gpu, &mut encoder, &view, [None, None])
                .expect("the gas is of that kind");
            gpu.queue.submit(Some(encoder.finish()));
            let light: Vec<[f32; 4]> = read_buffer(&gpu, tracer.light(), (SIDE * SIDE) as usize)
                .expect("the device works");
            let sum = |part: usize| light.iter().map(|all| f64::from(all[part])).sum::<f64>();
            [sum(1) / sum(0), sum(2) / sum(0)]
        })
        .collect()
}

/// How often a closed path goes around zero.
fn turns(path: &[[f64; 2]]) -> f64 {
    let mut sum = 0.0;
    for (index, from) in path.iter().enumerate() {
        let to = path[(index + 1) % path.len()];
        sum += libm::atan2(
            from[0] * to[1] - from[1] * to[0],
            from[0] * to[0] + from[1] * to[1],
        );
    }
    sum / TAU
}

/// How often `Q` and `U` go around zero in one orbit tells the way of the field and the angle it is
/// seen from. GRAVITY (2023) describes it for Sgr A*: a field around the axis always makes two
/// turns. One along the axis makes two seen from the pole, one from an angle, and none from the
/// side. They saw one, from 157° ± 5°, in the 60 ± 3 minutes that an orbit at 8.9 takes.
#[test]
fn polarisation_makes_loops() {
    let lines = |vertical: f64, around: f64| FieldLines {
        radial: 0.0,
        vertical,
        around,
    };
    let cases = [(175.0, 2.0, 2.0), (152.0, 1.0, 2.0), (120.0, 0.0, 2.0)];
    for (degrees, along, around) in cases {
        for (name, lines, expected) in [
            ("along", lines(1.0, 0.0), along),
            ("around", lines(0.0, 1.0), around),
        ] {
            let path = loops(lines, f64::to_radians(degrees));
            let light = path.iter().map(|at| libm::hypot(at[0], at[1]));
            println!(
                "field {name} the axis, seen from {degrees}°: {:.2} turns, {:.0} % polarised",
                turns(&path),
                100.0 * light.sum::<f64>() / path.len() as f64
            );
            assert!((turns(&path).abs() - expected).abs() < 1e-6);
        }
    }

    let minutes = TAU / Kerr { spin: 0.0 }.turning(8.9) * SGR_A.second() / 60.0;
    println!("an orbit at 8.9 takes {minutes:.1} minutes");
    assert!((minutes - 60.0).abs() < 3.0);
}
