//! Two holes that merge, against what is known: Newton's and Einstein's orbits, one hole that moves,
//! and Einstein's equations themselves.

use std::f64::consts::{PI, TAU};

use ferron_blackhole::gas::SoftDisk;
use ferron_blackhole::merger::{Loss, Masses, Merger, Orbit, Remnant, Start};
use ferron_blackhole::pair::{Beam, Crossing, Disk, Hole, Origin, Watcher, metric, rates, sound};
use ferron_blackhole::pair_tracer::{PairTracer, PairView, SmallDisks};
use ferron_blackhole::rays::{Kerr, Place};
use ferron_blackhole::sky::Stars;
use ferron_blackhole::synchrotron::{BOLTZMANN, PLANCK};
use ferron_blackhole::visible_tracer::{Colours, Writes};
use ferron_gpu::{GpuContext, read_buffer};
use glam::{DMat4, DVec3, DVec4};

/// Frequency of green light in Hz.
const COLOUR: f64 = 5.5e14;
const NO_SPIN: [DVec3; 2] = [DVec3::ZERO; 2];

/// The orbit without waves keeps its energy as well as the formulas can: what is left out is half an
/// order further, so ten times the distance is at least 10^2.5 times better.
#[test]
fn orbits_keep_their_energy() {
    let masses = Masses::new(0.5);
    let spins = [DVec3::new(0.3, 0.1, 0.6), DVec3::new(-0.2, 0.5, 0.3)];
    let mut errors = Vec::new();
    for apart in [10.0, 100.0] {
        let mut orbit = masses.round(apart, spins);
        // Not quite round, so that everything counts.
        orbit.speed *= 1.03;
        let length = [0, 1].map(|index| orbit.spins[index].length());
        let start = masses.energy(&orbit);
        let period = TAU * apart * apart.sqrt();
        let mut worst = 0.0_f64;
        for _ in 0..4000 {
            orbit = masses.step(&orbit, period / 1000.0, Loss::None);
            worst = worst.max((masses.energy(&orbit) / start - 1.0).abs());
        }
        for index in 0..2 {
            assert!((orbit.spins[index].length() / length[index] - 1.0).abs() < 1e-9);
        }
        println!("{apart} apart: the energy is off by {worst:.1e}");
        errors.push(worst);
    }
    assert!(errors[0] < 1e-2 && errors[1] < errors[0] / 316.0);
}

/// An orbit that isn't round turns by `6π m / p` each time, plus a second part for two bodies
/// (Damour and Schäfer 1988).
#[test]
fn orbits_turn_like_mercury() {
    for ratio in [1.0, 0.2] {
        let masses = Masses::new(ratio);
        let mut turned = Vec::new();
        for apart in [400.0, 1600.0] {
            let mut orbit = Orbit {
                apart: DVec3::X * apart,
                speed: DVec3::Y * (1.2 / apart).sqrt(),
                spins: NO_SPIN,
            };
            let step = apart * apart.sqrt() / 400.0;
            // From one closest point to the next: where the speed outwards is zero again.
            let (mut angle, mut wide, mut before) = (0.0, 0.0_f64, 0.0);
            loop {
                let next = masses.step(&orbit, step, Loss::None);
                let out = next.speed.dot(next.apart);
                let turn = orbit.apart.angle_between(next.apart);
                wide = wide.max(next.apart.length());
                if before < 0.0 && out >= 0.0 {
                    angle += turn * before / (before - out);
                    break;
                }
                angle += turn;
                before = out;
                orbit = next;
            }
            // From the two ends: p = 2 r₁ r₂ / (r₁ + r₂).
            let p = 2.0 * apart * wide / (apart + wide);
            let ahead = (angle - TAU) / (6.0 * PI / p);
            println!("p = {p:.0}, masses 1:{ratio}: turns {ahead:.5} times as much");
            turned.push((ahead - 1.0) * p);
        }
        // What is left is the next order.
        assert!(turned.iter().all(|left| left.abs() < 8.0));
        assert!((turned[0] / turned[1] - 1.0).abs() < 0.1);
    }
}

/// Two holes far apart come together in the time of Peters (1964).
#[test]
fn waves_take_energy() {
    for ratio in [1.0, 0.25] {
        let masses = Masses::new(ratio);
        let mut errors = Vec::new();
        for apart in [100.0, 400.0] {
            let mut orbit = masses.round(apart, NO_SPIN);
            let start = orbit.apart.length();
            let time = 20.0 * TAU * apart * apart.sqrt();
            for _ in 0..20_000 {
                orbit = masses.step(&orbit, time / 20_000.0, Loss::Waves);
            }
            let fourth = |length: f64| length * length * length * length;
            let shrunk = fourth(start) - fourth(orbit.apart.length());
            let expected = 51.2 * masses.eta() * time;
            println!("{apart} apart: {:.4} of what it should", shrunk / expected);
            errors.push((shrunk / expected - 1.0).abs());
        }
        assert!(errors[1] < 0.02 && errors[1] < 0.4 * errors[0]);
    }
}

/// The hole that is left, against simulations: two alike without spin leave 0.95161 of the mass
/// and a spin of 0.68646 (Scheel et al. 2009).
#[test]
fn what_is_left() {
    let masses = Masses::new(1.0);
    let still = Remnant::new(masses, &masses.round(6.0, NO_SPIN));
    println!("mass {:.4}, spin {:.4}", still.mass, still.spin.length());
    assert!((still.mass - 0.95161).abs() < 1e-3 && (still.spin.length() - 0.68646).abs() < 2e-3);
    // Spins along the orbit leave a hole that spins faster, and is lighter.
    let along = Remnant::new(masses, &masses.round(6.0, [DVec3::Z * 0.8; 2]));
    let against = Remnant::new(masses, &masses.round(6.0, [DVec3::Z * -0.8; 2]));
    assert!(along.spin.z > still.spin.z && still.spin.z > against.spin.z);
    assert!(along.mass < still.mass && still.mass < against.mass);
    // It rings as fast as the exact answer for its spin (Berti, Cardoso and Will 2006, table 2).
    let (omega, lasts) = Remnant {
        mass: 1.0,
        spin: DVec3::ZERO,
    }
    .ringing();
    println!("without spin it rings with {omega:.4} for {lasts:.2}");
    assert!((omega - 0.3737).abs() < 0.007 && (1.0 / lasts - 0.0890).abs() < 0.005);
}

/// The slope of a metric at one point and one time in four directions, by differences.
fn slope(at: &impl Fn(DVec4) -> DMat4, place: DVec4, side: f64) -> [DMat4; 4] {
    [DVec4::X, DVec4::Y, DVec4::Z, DVec4::W].map(|way| {
        let near = at(place + way * side) - at(place - way * side);
        let far = at(place + way * (2.0 * side)) - at(place - way * (2.0 * side));
        (near * 8.0 - far) * (1.0 / (12.0 * side))
    })
}

/// How far a metric is from a solution of Einstein's equations without matter: the largest part of
/// Ricci's tensor.
fn ricci(at: &impl Fn(DVec4) -> DMat4, place: DVec4, side: f64) -> [[f64; 4]; 4] {
    let bent = |place: DVec4| -> [[[f64; 4]; 4]; 4] {
        let slopes = slope(at, place, side);
        let up = at(place).inverse();
        let part = |a: usize, b: usize, c: usize| slopes[c].col(b)[a];
        let mut all = [[[0.0; 4]; 4]; 4];
        for (a, plane) in all.iter_mut().enumerate() {
            for (b, row) in plane.iter_mut().enumerate() {
                for (c, value) in row.iter_mut().enumerate() {
                    for d in 0..4 {
                        *value +=
                            0.5 * up.col(d)[a] * (part(d, b, c) + part(d, c, b) - part(b, c, d));
                    }
                }
            }
        }
        all
    };
    let here = bent(place);
    let changes = [DVec4::X, DVec4::Y, DVec4::Z, DVec4::W].map(|way| {
        let near = [bent(place + way * side), bent(place - way * side)];
        let far = [
            bent(place + way * (2.0 * side)),
            bent(place - way * (2.0 * side)),
        ];
        move |a: usize, b: usize, c: usize| {
            (8.0 * (near[0][a][b][c] - near[1][a][b][c]) - far[0][a][b][c] + far[1][a][b][c])
                / (12.0 * side)
        }
    });
    let mut all = [[0.0; 4]; 4];
    for (b, row) in all.iter_mut().enumerate() {
        for (c, value) in row.iter_mut().enumerate() {
            for a in 0..4 {
                *value += changes[a](a, b, c) - changes[c](a, b, a);
                for d in 0..4 {
                    *value += here[a][a][d] * here[d][b][c] - here[a][c][d] * here[d][b][a];
                }
            }
        }
    }
    all
}

/// The Hamiltonian constraint `R + K² - K·K`, which is twice Einstein's tensor along the normal of
/// the moment.
fn constraint(at: &impl Fn(DVec4) -> DMat4, place: DVec4, side: f64) -> f64 {
    let ricci = ricci(at, place, side);
    let (down, up) = (at(place), at(place).inverse());
    let mut whole = 0.0;
    for (a, row) in ricci.iter().enumerate() {
        for (b, part) in row.iter().enumerate() {
            whole += up.col(b)[a] * part;
        }
    }
    let normal = up.col(0) / (-up.col(0).x).sqrt();
    let mut sum = 0.0;
    for (a, row) in ricci.iter().enumerate() {
        for (b, part) in row.iter().enumerate() {
            sum += (part - 0.5 * whole * down.col(b)[a]) * normal[a] * normal[b];
        }
    }
    2.0 * sum
}

fn split(four: DVec4) -> DVec3 {
    DVec3::new(four.y, four.z, four.w)
}

/// One hole that spins and flies evenly solves Einstein's equations: so the boost and the metric are
/// right. The same place next to two holes doesn't.
#[test]
fn one_hole_that_flies_is_exact() {
    let (spin, speed) = (DVec3::new(0.3, -0.5, 0.6), DVec3::new(0.35, 0.2, -0.1));
    let hole = |time: f64| Hole::new(1.0, spin, speed * time, speed);
    let nothing = Hole::new(0.0, DVec3::ZERO, DVec3::X * 50.0, DVec3::ZERO);
    let at = |place: DVec4| metric(&[hole(place.x), nothing], split(place));
    let mut worst = 0.0_f64;
    for place in [
        DVec3::new(2.5, 0.0, 0.4),
        DVec3::new(-1.0, 2.0, 1.5),
        DVec3::new(0.2, -0.3, -3.0),
        DVec3::new(6.0, 5.0, 4.0),
    ] {
        let place = DVec4::new(0.7, place.x, place.y, place.z);
        let ricci = ricci(&at, place, 0.01);
        let most = ricci.iter().flatten().fold(0.0, |a: f64, b| a.max(b.abs()));
        worst = worst.max(most);
    }
    println!("the largest part of Ricci's tensor is {worst:.1e}");
    assert!(worst < 2e-6);
}

/// Light goes the way that the metric says: the formula for its rates against differences, and
/// `g⁻¹(p, p) = 0`.
#[test]
fn light_follows_the_metric() {
    let holes = [
        Hole::new(
            0.6,
            DVec3::new(0.2, -0.3, 0.35),
            DVec3::new(-3.0, 0.4, 0.1),
            DVec3::new(0.05, -0.25, 0.02),
        ),
        Hole::new(
            0.4,
            DVec3::new(0.1, 0.2, -0.15),
            DVec3::new(4.0, -0.5, -0.1),
            DVec3::new(-0.08, 0.35, -0.03),
        ),
    ];
    let mut worst = [0.0_f64; 3];
    for (place, momentum) in [
        (DVec3::new(-1.0, 0.7, 0.8), DVec3::new(0.3, 0.8, -0.5)),
        (DVec3::new(3.0, 0.5, 0.6), DVec3::new(-0.9, 0.1, 0.3)),
        (DVec3::new(0.3, 7.0, -4.0), DVec3::new(0.2, 0.5, 0.9)),
        (DVec3::new(-3.5, 1.6, -0.3), DVec3::new(0.2, -0.7, 0.1)),
    ] {
        let rates = rates(&holes, place, momentum).expect("it is outside");
        let down = DVec4::new(rates.energy, momentum.x, momentum.y, momentum.z);
        let length = |place: DVec3, down: DVec4| (metric(&holes, place).inverse() * down).dot(down);
        worst[0] = worst[0].max(length(place, down).abs());
        let up = metric(&holes, place).inverse() * down;
        assert!(up.x > 0.0);
        worst[1] = worst[1].max((split(up) / up.x - rates.place).length());
        let side = 1e-4;
        for (index, way) in [DVec3::X, DVec3::Y, DVec3::Z].into_iter().enumerate() {
            let slope = (length(place + way * side, down) - length(place - way * side, down))
                / (2.0 * side);
            worst[2] = worst[2].max((-0.5 * slope / up.x - rates.momentum[index]).abs());
        }
    }
    println!(
        "off by {:.1e}, {:.1e} and {:.1e}",
        worst[0], worst[1], worst[2]
    );
    assert!(worst[0] < 1e-13 && worst[1] < 1e-13 && worst[2] < 1e-7);
}

/// Before the merger space is almost that of one hole far away. After it, it is that of one hole
/// everywhere, and light goes as around one hole: `rays.rs` follows it in quite another way.
#[test]
fn one_hole_is_left() {
    let merger = Merger::new(&Start {
        ratio: 0.6,
        spins: [DVec3::new(0.3, 0.0, 0.5), DVec3::new(0.0, -0.4, 0.2)],
        apart: 8.0,
    })
    .expect("the start is fine");
    println!(
        "merged after {:.0}, mass {:.4}, spin {:.4}",
        merger.time,
        merger.remnant.mass,
        merger.remnant.spin.length()
    );
    let holes = merger.holes(merger.last());
    let [one, two] = holes;
    assert!((one.mass - two.mass).abs() < 1e-15 && (one.spin - two.spin).length() < 1e-15);
    assert!(one.place.length() < 1e-9 && one.speed.length() < 1e-9);

    let (mass, spin) = (merger.remnant.mass, merger.remnant.spin);
    let kerr = Kerr {
        spin: spin.length(),
    };
    // The axis of the hole is `z` in rays.rs.
    let turn = glam::DQuat::from_rotation_arc(DVec3::Z, spin.normalize());
    let time = merger.last() + 500.0;
    let place = DVec3::new(-20.0, 13.0, 8.0);
    let watcher = Watcher::at_rest(&merger.holes(time), time, place).expect("it is far away");
    let (mut all, mut dark) = (Vec::new(), 0);
    for index in 0..400 {
        let (across, up) = (index % 20, index / 20);
        let to = DVec3::new(
            0.035 * (f64::from(across) - 9.4),
            0.035 * (f64::from(up) - 9.6),
            1.0,
        );
        let beam = watcher.sees(to);
        let origin = beam.back(|_| holes, 160.0, 0.05);
        let ray = around_one(kerr, mass, turn, &beam);
        match (origin, ray) {
            (Origin::Dark, None) => dark += 1,
            (Origin::Sky { direction, .. }, Some(expected)) => {
                all.push((direction - expected).length());
            }
            (origin, ray) => panic!("{to}: {origin:?} against {ray:?}"),
        }
    }
    all.sort_by(f64::total_cmp);
    let count = all.len();
    println!(
        "{count} directions: half are off by {:.1e} at most, all by {:.1e}. {dark} rays are lost",
        all[count / 2],
        all[count - 1]
    );
    assert!(all[count / 2] < 1e-6 && all[count - 1] < 1e-4 && count > 200 && dark > 30);
}

/// Where light comes from by `rays.rs`, for a hole of any mass and axis in the origin.
fn around_one(kerr: Kerr, mass: f64, turn: glam::DQuat, beam: &Beam) -> Option<DVec3> {
    let back = turn.inverse();
    let (at, momentum) = (back * beam.place / mass, back * beam.momentum);
    // Places of Kerr and Schild: x + iy = (r + ia) sin θ e^(iφ).
    let a = kerr.spin;
    let wide = at.length_squared() - a * a;
    let r = (0.5 * (wide + (wide * wide + 4.0 * a * a * at.z * at.z).sqrt())).sqrt();
    let direction = DVec3::new(at.x * r + at.y * a, at.y * r - at.x * a, 0.0) / (r * r + a * a)
        + DVec3::Z * (at.z / r);
    let direction = direction.normalize();
    let place = Place {
        time: 0.0,
        radius: r,
        direction,
    };
    let sin = place.width();
    let (cos, east) = (
        direction.z,
        DVec3::new(-direction.y, direction.x, 0.0) / sin,
    );
    let ahead = DVec3::new(direction.x, direction.y, 0.0) / sin;
    // Momentum along dr, dθ and sin θ dφ.
    let by_radius = momentum.dot(direction);
    let by_theta = momentum.dot((ahead * r + east * a) * cos - DVec3::Z * (r * sin));
    let by_phi = momentum.dot(east * r - ahead * a);
    let energy = momentum_in_time(kerr, &place, by_radius, by_theta, by_phi);
    let mut ray = ferron_blackhole::rays::Ray::arriving(
        kerr,
        &place,
        DVec4::new(energy, by_radius, by_theta, by_phi),
    );
    loop {
        let step = ray.stride(0.02);
        if let Some(last) = ray.to_the_end(step) {
            ray.step(last);
            return Some(turn * ray.sky());
        }
        ray.step(step);
        if ray.is_dark() {
            return None;
        }
    }
}

fn momentum_in_time(kerr: Kerr, place: &Place, r: f64, theta: f64, phi: f64) -> f64 {
    let up = kerr.inverse_metric(place.radius, place.direction.z);
    let space = DVec4::new(0.0, r, theta, phi);
    let (tt, ti, ii) = (up.x_axis.x, (up * space).x, (up * space).dot(space));
    ((ti * ti - tt * ii).sqrt() - ti) / tt
}

/// By how much two holes fail Einstein's equations (the Hamiltonian constraint, in units of the mass
/// of both), against how far they are from each other and from the place.
#[test]
fn two_holes_are_almost_a_solution() {
    for apart in [20.0, 12.0, 8.0, 5.0] {
        let merger = Merger::new(&Start {
            ratio: 1.0,
            spins: NO_SPIN,
            apart: 20.0,
        })
        .expect("the start is fine");
        // When they are this far apart.
        let mut time = 0.0;
        while merger.orbit(time).apart.length() > apart {
            time += 1.0;
        }
        let at = |place: DVec4| metric(&merger.holes(place.x), split(place));
        let holes = merger.holes(time);
        let out = holes[0].place.normalize();
        let side = out.cross(DVec3::Z);
        let up = DVec3::Z;
        let far = [15.0, 45.0].map(|far| (out * 0.6 + side * 0.5 + up * 0.62) * far);
        let places = [
            ("near a hole", holes[0].place + side * 1.25, 0.3),
            ("in the middle", up * 0.3, 0.1),
            ("15 away", far[0], 3e-5),
            ("45 away", far[1], 1e-6),
        ];
        print!("{apart} apart:");
        for (name, place, limit) in places {
            let place = DVec4::new(time, place.x, place.y, place.z);
            let off = constraint(&at, place, 0.05).abs();
            print!("  {name} {off:.1e}");
            assert!(off < limit);
        }
        // Against one hole with all of the mass.
        let one = Hole::new(1.0, DVec3::ZERO, DVec3::ZERO, DVec3::ZERO);
        let nothing = Hole { mass: 0.0, ..one };
        let more = far.map(|place| {
            let off = metric(&holes, place) - metric(&[one, nothing], place);
            let size = |metric: DMat4| {
                let parts = metric.to_cols_array();
                parts.iter().fold(0.0, |a: f64, b| a.max(b.abs()))
            };
            size(off)
        });
        println!("  against one hole {:.1e} and {:.1e}", more[0], more[1]);
        assert!(more[1] < 0.5 * more[0] && more[1] < 4e-3);
        // The middle between them: 1 in flat space, and none at all at 0.
        println!("  left between them {:.2}", sound(&holes, up * 0.01));
    }
}

/// Light of a disk seen from its axis is redder by the clock of its gas alone: `√(1 - 3 m / r)`
/// against that of the eye, `√(1 - 2 m / r)`.
#[test]
fn a_disk_is_red_from_above() {
    let holes = [
        Hole::new(1.0, DVec3::ZERO, DVec3::ZERO, DVec3::ZERO),
        Hole::new(0.0, DVec3::ZERO, DVec3::X * 1e6, DVec3::ZERO),
    ];
    let disk = Disk {
        axis: DVec3::Z,
        inner: 6.0,
        outer: 20.0,
    };
    let eye = DVec3::new(1e-6, 0.0, 50.0);
    let watcher = Watcher::at_rest(&holes, 0.0, eye).expect("it is far away");
    let mut worst = 0.0_f64;
    for index in 0..10 {
        let to = DVec3::new(0.15 + 0.02 * f64::from(index), 0.1, 1.0);
        let beam = watcher.sees(to);
        let (_, found) = beam.back_through(|_| holes, |_| Some([disk; 2]), 100.0, 0.05);
        let r = found[0].0.radius;
        let expected = libm::sqrt((1.0 - 2.0 / 50.0) / (1.0 - 3.0 / r));
        worst = worst.max((found[0].0.frequency / expected - 1.0).abs());
    }
    println!("off by {worst:.1e}");
    assert!(worst < 1e-6);
}

/// The graphics card against the slow way, for two holes far apart, close, touching, and as one:
/// where on the sky rays end, how much redder light is there, and the light of the disks.
#[test]
fn the_card_agrees() {
    const SIZE: [u32; 2] = [36, 24];
    let gpu = GpuContext::new_headless(true).expect("lavapipe is installed");
    let merger = Merger::new(&Start {
        ratio: 0.6,
        spins: [DVec3::new(0.3, 0.0, 0.6), DVec3::new(0.0, -0.4, 0.5)],
        apart: 16.0,
    })
    .expect("the start is fine");
    let stars = Stars::new(&gpu, &[]);
    let mut tracer =
        PairTracer::new(&gpu, SIZE, &merger, stars, Colours::One(COLOUR)).expect("fine");
    let kelvin = 6000.0;
    for (time, place) in [
        (0.0, DVec3::new(-34.0, 7.0, 9.0)),
        (merger.time - 60.0, DVec3::new(3.0, 28.0, -8.0)),
        (merger.time + 25.0, DVec3::new(18.0, -10.0, 3.0)),
        (merger.time + 200.0, DVec3::new(12.0, -10.0, 13.0)),
    ] {
        let eye = Watcher::at_rest(&merger.holes(time), time, place).expect("it is far away");
        for fineness in [1.0, 2.0] {
            let view = PairView {
                eye,
                field: 0.8,
                disks: Some(SmallDisks {
                    kelvin,
                    roughness: 0.0,
                }),
                white: 6500.0,
                sky: None,
                fineness,
            };
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            tracer.encode(&gpu, &mut encoder, &view, Writes::default());
            gpu.queue.submit(Some(encoder.finish()));
            let count = (SIZE[0] * SIZE[1]) as usize;
            let read = |buffer| -> Vec<[f32; 4]> {
                read_buffer(&gpu, buffer, count).expect("the device works")
            };
            let (glow, ways) = (read(tracer.glow()), read(tracer.ways()));
            let (mut off, mut shifts, mut lights, mut other) = (vec![], vec![], vec![], 0);
            for (index, (glow, way)) in glow.iter().zip(&ways).enumerate() {
                let at = |index: u32, size: u32| f64::from(index) + 0.5 - 0.5 * f64::from(size);
                let (column, row) = (index as u32 % SIZE[0], index as u32 / SIZE[0]);
                let pixel = 2.0 * libm::tan(0.5 * view.field) / f64::from(SIZE[1]);
                let to = DVec3::new(at(column, SIZE[0]) * pixel, -at(row, SIZE[1]) * pixel, 1.0);
                let disks = |time| Some(merger.disks(time));
                let holes = |time| merger.holes(time);
                let (origin, found) = eye.sees(to).back_through(holes, disks, 200.0, 0.05);
                let (light, left) = disk_light(&merger, kelvin, &found);
                match origin {
                    Origin::Sky { direction, energy } if way[3] > 0.0 => {
                        let there = DVec3::new(way[0].into(), way[1].into(), way[2].into());
                        off.push((there - direction).length());
                        shifts.push((f64::from(way[3]) / energy - 1.0).abs());
                    }
                    Origin::Dark if way[3] == 0.0 => (),
                    // A disk that lets nothing through ends the path of the card.
                    _ if left < 1e-3 => (),
                    _ => other += 1,
                }
                let bright = f64::from(glow[1]);
                lights.push((bright / (1.0 + bright) - light / (1.0 + light)).abs());
            }
            for all in [&mut off, &mut shifts, &mut lights] {
                all.sort_by(f64::total_cmp);
            }
            let part = |all: &[f64], part: usize| all[(all.len() - 1) * part / 100];
            let mean = lights.iter().sum::<f64>() / count as f64;
            println!(
                "{:.1} apart, steps {fineness}: {} directions, half {:.1e}, 95 in 100 {:.1e}; \
                 shift {:.1e}; light {mean:.1e}, at most {:.1e}; {other} end elsewhere",
                merger.orbit(time).apart.length(),
                off.len(),
                part(&off, 50),
                part(&off, 95),
                part(&shifts, 50),
                part(&lights, 100),
            );
            // A pixel of a picture 1000 high is 8e-4 wide here. Light that comes from the moment of
            // the merger is less exact, as the holes change faster than its steps are long.
            let worst = if (0.0..60.0).contains(&(time - merger.time)) {
                1e-2
            } else {
                8e-4
            };
            assert!(part(&off, 50) < 0.5 * worst / fineness && part(&off, 95) < worst / fineness);
            assert!(part(&shifts, 50) < 3e-4 && mean < 1e-4 && other == 0);
        }
    }
}

/// The wave of an orbit goes up and down twice for each turn, with the height of Einstein's
/// formula: `2 η (v² + m / r)` from above, and half of that from the side. The ringing in the end has the
/// frequency of the hole that is left.
#[test]
fn the_wave_rings() {
    let merger = Merger::new(&Start {
        ratio: 0.5,
        spins: [DVec3::Z * 0.3, DVec3::Z * 0.2],
        apart: 20.0,
    })
    .expect("the start is fine");
    let orbit = merger.orbit(0.0);
    let twice = orbit.speed.length_squared() + 1.0 / orbit.apart.length();
    let height = 2.0 * merger.masses.eta() * twice;
    let period = TAU / (orbit.apart.cross(orbit.speed).length() / orbit.apart.length_squared());
    let above = merger.wave(0.0, DVec3::Z, DVec3::X);
    let later = merger.wave(0.5 * period, DVec3::Z, DVec3::X);
    let side: Vec<f64> = (0..32)
        .map(|part| {
            let time = 0.5 * period * f64::from(part) / 32.0;
            merger.wave(time, DVec3::X, DVec3::Y)
        })
        .map(|wave| wave.x.abs().max(wave.y.abs()))
        .collect();
    let side = side.iter().fold(0.0, |a: f64, b| a.max(*b));
    println!(
        "height {:.4} from above and {side:.4} from the side, expected {height:.4}",
        above.length()
    );
    assert!((above.length() / height - 1.0).abs() < 1e-3 && (side / height - 0.5).abs() < 3e-3);
    println!(
        "half a turn later it is {:.3} off",
        (above - later).length() / height
    );
    assert!((above - later).length() < 0.06 * height);
    let end = merger.last() - 5.0;
    let turned =
        merger
            .wave(end, DVec3::Z, DVec3::X)
            .angle_to(merger.wave(end + 0.1, DVec3::Z, DVec3::X));
    let (omega, _) = merger.remnant.ringing();
    println!("it rings with {:.4}, expected {omega:.4}", turned / 0.1);
    assert!((turned / 0.1 / omega - 1.0).abs() < 1e-3);
    // Nothing jumps on the way.
    let mut old = merger.wave(merger.time - 60.0, DVec3::Z, DVec3::X);
    for step in 1..1500 {
        let wave = merger.wave(
            merger.time - 60.0 + 0.1 * f64::from(step),
            DVec3::Z,
            DVec3::X,
        );
        assert!((wave - old).length() < 0.03);
        old = wave;
    }
}

/// Light of one frequency from the disks along a ray, against a black body of 6500 K, and how much
/// gets through from behind.
fn disk_light(merger: &Merger, kelvin: f64, found: &[(Crossing, Disk)]) -> (f64, f64) {
    let smooth = |x: f64| {
        let x = x.clamp(0.0, 1.0);
        x * x * (3.0 - 2.0 * x)
    };
    let planck = |kelvin: f64| 1.0 / libm::expm1(PLANCK * COLOUR / (BOLTZMANN * kelvin));
    let (mut light, mut left) = (0.0, 1.0);
    let holes = merger.holes(0.0);
    for (crossing, disk) in found {
        let mass = holes[crossing.hole].mass;
        let kerr = Kerr {
            spin: holes[crossing.hole].spin.length() / mass,
        };
        let warm = SoftDisk {
            height: 1.0,
            outer: 40.0,
            // The light of the surface, without what lies deeper.
            depth: 0.0,
            kelvin: kelvin * libm::pow(holes[0].mass / mass, 0.25),
            roughness: 0.0,
        };
        let place = Place::new(0.0, crossing.radius / mass, 0.5 * PI, 0.0);
        let square = 1.5 * (crossing.up + 2.0 / 3.0);
        let kelvin = warm.kelvin(kerr, &place) * libm::sqrt(libm::sqrt(square));
        let inside = smooth((crossing.radius / disk.inner - 1.0) / 0.2);
        let outside = 1.0 - smooth((crossing.radius / disk.outer - 0.7) / 0.3);
        let cover = 1.0 - libm::exp(-6.0 * inside * outside);
        light += left * cover * planck(kelvin / crossing.frequency) / planck(6500.0);
        left *= 1.0 - cover;
    }
    (light, left)
}
