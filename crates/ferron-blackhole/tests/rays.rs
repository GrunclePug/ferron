//! Paths of light and observers against formulas, and against a slow method that knows nothing but
//! the metric.

use std::f64::consts::{FRAC_PI_2, PI};

use ferron_blackhole::kerr::{BlInitialRay, KerrParams};
use ferron_blackhole::observer::{Motion, Observer};
use ferron_blackhole::oracle::{RayStatus, trace_oracle_ray};
use ferron_blackhole::rays::{Kerr, Place, Ray, compass};
use glam::{DMat4, DVec3, DVec4};

/// Follow light until it leaves or falls in, with steps that turn it by about `angle`.
fn follow(mut ray: Ray, angle: f64) -> (Ray, bool, usize) {
    for steps in 0..2_000_000 {
        if ray.is_dark() {
            return (ray, false, steps);
        }
        let step = ray.stride(angle);
        if let Some(last) = ray.to_the_end(step) {
            ray.step(last);
            return (ray, true, steps + 1);
        }
        ray.step(step);
    }
    panic!("the light went around for ever");
}

/// The metric in coordinates `(t, r, θ, φ)`.
fn plain_metric(kerr: Kerr, at: DVec4) -> DMat4 {
    let (sin, cos) = libm::sincos(at.z);
    let scale = DMat4::from_diagonal(DVec4::new(1.0, 1.0, 1.0, sin));
    scale * kerr.metric(at.y, cos) * scale
}

/// How vectors change on the way along `k`, from differences of the metric: `-Γ k f`.
fn carry(kerr: Kerr, at: DVec4, k: DVec4, f: DVec4) -> DVec4 {
    const H: f64 = 1e-4;
    let slope = |axis: usize| {
        let mut to = [DVec4::ZERO; 2];
        for (side, sign) in to.iter_mut().zip([1.0, -1.0]) {
            side[axis] = sign * H;
        }
        let near = plain_metric(kerr, at + to[0]) - plain_metric(kerr, at + to[1]);
        let far = plain_metric(kerr, at + to[0] * 2.0) - plain_metric(kerr, at + to[1] * 2.0);
        (near * 8.0 - far) * (1.0 / (12.0 * H))
    };
    let slopes = [DMat4::ZERO, slope(1), slope(2), DMat4::ZERO];
    // Γ_c,ab k^a f^b = (∂_a g_cb + ∂_b g_ca - ∂_c g_ab) k^a f^b / 2
    let mut lowered = DVec4::ZERO;
    for axis in 0..4 {
        lowered += slopes[axis] * f * k[axis] + slopes[axis] * k * f[axis];
        lowered[axis] -= (slopes[axis] * f).dot(k);
    }
    plain_metric(kerr, at).inverse() * lowered * -0.5
}

/// A path that knows only the metric, with a direction carried along it, by Runge and Kutta.
fn plain_path(kerr: Kerr, state: [DVec4; 3], step: f64) -> [DVec4; 3] {
    let rate = |[at, k, f]: [DVec4; 3]| [k, carry(kerr, at, k, k), carry(kerr, at, k, f)];
    let plus =
        |a: [DVec4; 3], b: [DVec4; 3], by: f64| std::array::from_fn(|part| a[part] + b[part] * by);
    let one = rate(state);
    let two = rate(plus(state, one, 0.5 * step));
    let three = rate(plus(state, two, 0.5 * step));
    let four = rate(plus(state, three, step));
    std::array::from_fn(|part| {
        state[part] + (one[part] + (two[part] + three[part]) * 2.0 + four[part]) * (step / 6.0)
    })
}

/// Place, momentum and direction of polarisation agree with a method that only knows the metric.
/// The constant of Walker and Penrose stays the same along it.
#[test]
fn paths_agree_with_the_metric_alone() {
    for (spin, radius, theta, look) in [
        (0.9, 12.0, 1.2, DVec3::new(0.45, 0.2, 1.0)),
        (0.9, 12.0, 1.2, DVec3::new(-0.35, 0.1, 1.0)),
        (-0.7, 9.0, 0.6, DVec3::new(0.3, -0.5, 1.0)),
        (0.0, 7.0, 2.0, DVec3::new(-0.6, 0.6, 0.7)),
        (0.998, 5.0, 1.5, DVec3::new(0.9, 0.05, 0.3)),
    ] {
        let kerr = Kerr { spin };
        let place = Place::new(3.0, radius, theta, 0.4);
        let eye = Observer::new(kerr, place, Motion::Dragged).unwrap();
        let mut ray = eye.sees(look);
        let sin = |at: DVec4| libm::sin(at.z);
        let plain = |f: DVec4, sin: f64| DVec4::new(f.x, f.y, f.z, f.w / sin);
        let start = DVec4::new(place.time, radius, theta, 0.4);
        // Any direction at right angles to the light will do.
        let k = ray.raised();
        let side = eye.up
            - eye.velocity * (kerr.dot(&place, eye.up, k) / kerr.dot(&place, eye.velocity, k));
        let before = ray.carried(side);
        let mut state = [start, plain(k, sin(start)), plain(side, sin(start))];
        let steps = 4000;
        let stride = ray.stride(1.0) * 2.2 / f64::from(steps);
        for _ in 0..steps {
            // A step in Mino time is one of `Σ` in the parameter of the path.
            let from = ray;
            ray.step(stride);
            let sigma = |ray: &Ray| kerr.sigma(ray.radius(), ray.n.z);
            let mut middle = from;
            middle.step(0.5 * stride);
            let length = (sigma(&from) + 4.0 * sigma(&middle) + sigma(&ray)) * stride / 6.0;
            state = plain_path(kerr, state, -length);
        }
        let [at, k, f] = state;
        let place = ray.place();
        let there = Place::new(at.x, at.y, at.z, at.w);
        let apart = (place.direction - there.direction).length()
            + (place.radius - there.radius).abs() / place.radius
            + (place.time - there.time).abs() / 10.0;
        let sphere = |f: DVec4| DVec4::new(f.x, f.y, f.z, f.w * sin(at));
        let turned = (ray.raised() - sphere(k)).length() / k.length();
        let after = ray.carried(sphere(f));
        let lost = libm::hypot(after[0] - before[0], after[1] - before[1])
            / libm::hypot(before[0], before[1]);
        println!(
            "spin {spin}: r {radius} -> {:.3}, apart {apart:.1e}, momentum {turned:.1e}, polarisation {lost:.1e}",
            place.radius
        );
        assert!(apart < 1e-8 && turned < 1e-8 && lost < 1e-8);
    }
}

/// Energy, spin and Carter's constant hold, also for light that goes around the hole a few times.
#[test]
fn constants_hold_along_the_way() {
    for spin in [0.0, 0.5, 0.998, -0.9] {
        let kerr = Kerr { spin };
        let eye = Observer::new(kerr, Place::new(0.0, 40.0, 1.3, 0.0), Motion::AtRest).unwrap();
        let [wide, narrow] = [0.04, 0.02].map(|angle| {
            let mut worst: f64 = 0.0;
            for step in 0..400 {
                let x = -0.3 + 0.6 * f64::from(step) / 399.0;
                let mut ray = eye.sees(DVec3::new(x, 0.02, 1.0));
                while ray.v > 0.0 && !ray.is_dark() {
                    ray.step(ray.stride(angle));
                    worst = worst.max(ray.drift());
                }
            }
            worst
        });
        println!("spin {spin}: drift {wide:.1e}, and {narrow:.1e} with half the step");
        assert!(narrow < 1e-7 && narrow < wide / 13.0);
    }
}

/// Where light ends up, against the older reference, which uses other coordinates and a method
/// with steps that adapt.
#[test]
fn ends_agree_with_the_oracle() {
    let (radius, theta) = (32.0, 82_f64.to_radians());
    for spin in [0.0, 0.9, -0.6] {
        let kerr = Kerr { spin };
        let place = Place::new(0.0, radius, theta, 0.0);
        let eye = Observer::new(kerr, place, Motion::Dragged).unwrap();
        let params = KerrParams {
            spin,
            r_escape: 1e5,
            ..KerrParams::default()
        };
        let mut worst: f64 = 0.0;
        let mut kinds = [0; 2];
        for index in 0..40 {
            let look = DVec3::new(-0.4 + 0.0205 * f64::from(index), 0.11, 1.0);
            let ray = eye.sees(look);
            let (r, sigma) = (radius, kerr.sigma(radius, place.direction.z));
            let raised = ray.raised();
            let start = BlInitialRay {
                r,
                u: place.direction.z,
                phi_bl: 0.0,
                dr_dlm: sigma * raised.y,
                du_dlm: -sigma * raised.z * place.width(),
                energy: ray.energy,
                lz: ray.spin,
                q: ray.total - ray.spin * ray.spin,
            };
            let old = trace_oracle_ray(start, params, 0.0, false);
            let (end, escaped, _) = follow(ray, 0.01);
            assert_eq!(escaped, old.status == RayStatus::Escaped, "{look}");
            kinds[usize::from(escaped)] += 1;
            if escaped {
                // The older one counts the angle from where it starts, in coordinates of Boyer and
                // Lindquist, and so does this one far away.
                let turn = kerr.twist(radius).1;
                let mine = end.sky();
                let (sin, cos) = libm::sincos(old.phi_bl - turn);
                let wide = libm::hypot(mine.x, mine.y);
                let there = DVec3::new(wide * cos, wide * sin, mine.z);
                worst = worst.max((mine - there).length());
            }
        }
        println!("spin {spin}: {kinds:?} fell in and got away, {worst:.1e} rad apart");
        assert!(kinds[0] > 3 && kinds[1] > 3 && worst < 1e-3);
    }
}

/// Bending far from the hole, against the series by Epstein and Shapiro for a hole without spin.
#[test]
fn light_bends_by_the_known_angle() {
    let kerr = Kerr { spin: 0.0 };
    for impact in [50.0, 200.0, 1000.0] {
        let ray = Ray::from_afar(kerr, DVec3::X, DVec3::Y * impact, 0.0);
        let (end, escaped, steps) = follow(ray, 0.02);
        assert!(escaped);
        let bent = PI - libm::acos((end.sky()).dot(DVec3::X).clamp(-1.0, 1.0)).abs();
        let bent = bent.abs();
        let m = 1.0 / impact;
        let known = 4.0 * m + 15.0 * PI / 4.0 * m * m + 128.0 / 3.0 * m * m * m;
        println!("b {impact}: {bent:.9} against {known:.9}, {steps} steps");
        assert!((bent - known).abs() < 1200.0 * m * m * m * m + 1e-9);
    }
}

/// The edge of the shadow for an eye far away, against its formula, for several spins and angles.
#[test]
fn the_shadow_has_the_known_edge() {
    let mut worst: f64 = 0.0;
    for spin in [0.0, 0.5, 0.94, 0.998] {
        for theta in [17_f64, 60.0, 90.0].map(f64::to_radians) {
            let kerr = Kerr { spin };
            let eye = Place::new(0.0, 1.0, theta, 0.0).direction;
            let (south, east) = compass(eye);
            for (alpha, beta) in ferron_blackhole::ring::edge(kerr, theta, 24) {
                let out = DVec3::ZERO + east * alpha - south * beta;
                // Between light that falls in and light that gets away.
                let (mut inside, mut outside) = (0.7, 1.3);
                for _ in 0..40 {
                    let middle = 0.5 * (inside + outside);
                    let ray = Ray::from_afar(kerr, eye, out * middle, 0.0);
                    if follow(ray, 0.05).1 {
                        outside = middle;
                    } else {
                        inside = middle;
                    }
                }
                worst = worst.max((inside - 1.0).abs());
            }
        }
    }
    println!("edge of the shadow: {worst:.1e} of its size apart");
    assert!(worst < 2e-5);
}

/// The edge of the shadow for eyes near the hole, at rest, in orbit and on the way in, down to the
/// inner horizon: the formula against light that is followed.
#[test]
fn eyes_near_the_hole_see_the_known_shadow() {
    let mut worst: f64 = 0.0;
    for (spin, radius, motion) in [
        (0.0, 30.0, Motion::AtRest),
        (0.0, 2.5, Motion::AtRest),
        (0.0, 2.0, Motion::Falling),
        (0.0, 0.5, Motion::Falling),
        (0.9, 12.0, Motion::AtRest),
        (0.9, 2.32, Motion::Orbit),
        (0.9, 1.6, Motion::Dragged),
        (0.9, 3.0, Motion::Falling),
        (0.9, 1.43, Motion::Falling),
        (0.9, 0.7, Motion::Falling),
        (-0.5, 8.0, Motion::Falling),
    ] {
        let kerr = Kerr { spin };
        let place = Place::new(0.0, radius, FRAC_PI_2, 0.4);
        let eye = Observer::new(kerr, place, motion).unwrap();
        for side in 0..6 {
            let turn = 1.05 * f64::from(side);
            let formula = eye.edge(turn, Ray::is_of_the_hole);
            let followed = eye.edge(turn, |ray| !follow(*ray, 0.02).1);
            worst = worst.max((formula - followed).abs());
            if side == 0 {
                let degrees = formula.to_degrees();
                println!("spin {spin}, {motion:?} at {radius}: edge at {degrees:.2} degrees");
            }
        }
    }
    println!("the edge is {worst:.1e} radians apart");
    assert!(worst < 1e-5);
    // Without spin and at rest: sin of the angle is √27 √(1 - 2/r) / r.
    let place = Place::new(0.0, 10.0, 1.0, 0.0);
    let eye = Observer::new(Kerr { spin: 0.0 }, place, Motion::AtRest).unwrap();
    let known = libm::asin(libm::sqrt(27.0 * 0.8) / 10.0);
    assert!((eye.edge(2.0, Ray::is_of_the_hole) - known).abs() < 1e-9);
    // In orbit there, with a speed of 1/√(r - 2), the shadow moves ahead by aberration.
    let place = Place::new(0.0, 10.0, FRAC_PI_2, 0.0);
    let eye = Observer::new(Kerr { spin: 0.0 }, place, Motion::Orbit).unwrap();
    let speed = 1.0 / libm::sqrt(8.0);
    let faster = 1.0 / libm::sqrt(1.0 - speed * speed);
    let (sin, cos) = libm::sincos(known);
    let edges = [-sin, sin].map(|side| libm::atan2(faster * (side + speed), cos));
    let found = eye.shadow(Ray::is_of_the_hole).unwrap();
    println!("in orbit from {:.4} to {:.4} radians", found[0], found[1]);
    for (found, known) in found.iter().zip(edges) {
        assert!((found - known).abs() < 1e-9);
    }
}

/// The frame of every observer has right angles and lengths of one, outside and inside.
#[test]
fn observers_have_proper_frames() {
    let diagonal = DMat4::from_diagonal(DVec4::new(-1.0, 1.0, 1.0, 1.0));
    for spin in [0.0, 0.7, 0.998] {
        let kerr = Kerr { spin };
        for (radius, motion) in [
            (30.0, Motion::AtRest),
            (6.0, Motion::Dragged),
            (10.0, Motion::Orbit),
            (9.0, Motion::Falling),
            (kerr.horizon(), Motion::Falling),
            (1.2, Motion::Falling),
        ] {
            let place = Place::new(0.0, radius, FRAC_PI_2, 1.0);
            let eye = Observer::new(kerr, place, motion)
                .unwrap()
                .turned(0.4, -0.7);
            let frame = DMat4::from_cols(eye.velocity, eye.right, eye.up, eye.ahead);
            let metric = kerr.metric(radius, place.direction.z);
            let lengths = frame.transpose() * metric * frame;
            assert!(
                lengths.abs_diff_eq(diagonal, 1e-11),
                "spin {spin}, {motion:?} at {radius}: {lengths}"
            );
        }
    }
    let inside = Place::new(0.0, 1.5, FRAC_PI_2, 0.0);
    assert!(Observer::new(Kerr { spin: 0.5 }, inside, Motion::Dragged).is_err());
}

/// The light of a star straight above somebody who falls in along the axis without spin arrives
/// with the frequency `1 / (1 + √(2/r))`: finite at the horizon, where it is one half.
#[test]
fn a_falling_eye_sees_the_known_redshift() {
    let kerr = Kerr { spin: 0.0 };
    let mut worst: f64 = 0.0;
    for radius in [100.0, 10.0, 4.0, 2.0, 1.0, 0.3] {
        let place = Place::new(0.0, radius, FRAC_PI_2, 0.0);
        let eye = Observer::new(kerr, place, Motion::Falling).unwrap();
        let behind = eye.sees(-DVec3::Z);
        let known = 1.0 / (1.0 + libm::sqrt(2.0 / radius));
        // The ray counts frequencies against the eye.
        worst = worst.max((1.0 / behind.energy - known).abs());
        let (end, escaped, _) = follow(behind, 0.01);
        assert!(escaped);
        worst = worst.max((end.sky() - DVec3::X).length());
    }
    println!("redshift of what is behind: {worst:.1e} apart");
    assert!(worst < 1e-12);
}
