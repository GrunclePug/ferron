//! Precise orbits, compared with what is known exactly.

use std::f64::consts::{PI, TAU};

use ferron_gravity::{Body, D2, D3, Dim, Elements, Orbits, OrbitsError};

/// A light body around one of mass 1, with the constant of gravity 1.
fn pair<D: Dim>(elements: Elements) -> Orbits<D> {
    let sun = Body {
        mass: 1.0,
        ..Body::default()
    };
    Orbits::new(1.0, &[sun, elements.body(1.0)])
}

fn length<D: Dim>(v: D::DVec) -> f64 {
    D::dot(v, v).sqrt()
}

fn momentum<D: Dim>(bodies: &[Body<D>]) -> D::DVec {
    let mut sum = D::DVec::default();
    for body in bodies {
        sum += body.velocity * body.mass;
    }
    sum
}

#[test]
fn ellipses_match_kepler() {
    for (eccentricity, turns, limit) in [
        (0.0, 100.0, 5e-12),
        (0.5, 100.0, 5e-12),
        (0.9, 100.0, 5e-11),
        (0.999, 10.0, 1e-9),
        (0.999_99, 3.0, 1e-7),
    ] {
        let start = Elements {
            semi_major: 1.0,
            eccentricity,
            inclination: 0.4,
            node: 1.0,
            periapsis: 2.0,
            mean_anomaly: 3.0,
        };
        let mut orbits = pair::<D3>(start);
        // Not a whole number of turns, or errors along the orbit would hide at the far end.
        let time = (turns + 0.3) * TAU;
        orbits.advance_to(time).expect("no collision");
        let exact = Elements {
            mean_anomaly: 3.0 + 0.3 * TAU,
            ..start
        }
        .body::<D3>(1.0);
        let off = length::<D3>(orbits.bodies()[1].place - exact.place);
        println!("e = {eccentricity}: off by {off:e}");
        assert!(
            off < limit,
            "{off:e} with an eccentricity of {eccentricity}"
        );
    }
}

#[test]
fn hyperbola_matches_kepler() {
    let start = Elements {
        semi_major: -0.5,
        eccentricity: 1.2,
        mean_anomaly: -30.0,
        ..Elements::default()
    };
    let mut orbits = pair::<D2>(start);
    orbits
        .advance_to(60.0 / start.mean_motion(1.0))
        .expect("no collision");
    let exact = Elements {
        mean_anomaly: 30.0,
        ..start
    }
    .body::<D2>(1.0);
    let off = length::<D2>(orbits.bodies()[1].place - exact.place);
    println!("off by {off:e}");
    assert!(off < 1e-11, "{off:e}");
}

/// Three equal masses that chase each other along a figure eight (Chenciner and Montgomery 2000).
fn figure_eight<D: Dim>() -> Vec<Body<D>> {
    let vector = |x: f64, y: f64| D::dvec(|axis| [x, y, 0.0][axis]);
    let (x, y) = (0.970_004_36, -0.243_087_53);
    let (vx, vy) = (0.932_407_37, 0.864_731_46);
    [
        (x, y, 0.5 * vx, 0.5 * vy),
        (-x, -y, 0.5 * vx, 0.5 * vy),
        (0.0, 0.0, -vx, -vy),
    ]
    .map(|(x, y, vx, vy)| Body {
        mass: 1.0,
        place: vector(x, y),
        velocity: vector(vx, vy),
    })
    .to_vec()
}

#[test]
fn figure_eight_closes() {
    let start = figure_eight::<D2>();
    let mut orbits = Orbits::new(1.0, &start);
    let energy = orbits.energy();
    // The start is known to 8 digits, and the period to 6.
    orbits.advance_to(6.325_914).expect("no collision");
    for (now, start) in orbits.bodies().iter().zip(&start) {
        assert!(length::<D2>(now.place - start.place) < 2e-6);
    }
    orbits.advance_to(632.591_4).expect("no collision");
    let off = (orbits.energy() / energy - 1.0).abs();
    assert!(off < 2e-15, "{off:e}");
    let push = length::<D2>(momentum(&orbits.bodies()));
    assert!(push < 1e-14, "{push:e}");
}

#[test]
fn flat_worlds_agree() {
    let mut flat = Orbits::new(1.0, &figure_eight::<D2>());
    let mut deep = Orbits::new(1.0, &figure_eight::<D3>());
    flat.advance_to(20.0).expect("no collision");
    deep.advance_to(20.0).expect("no collision");
    for (flat, deep) in flat.bodies().iter().zip(deep.bodies()) {
        assert_eq!([flat.place.x, flat.place.y, 0.0], deep.place.to_array());
    }
}

/// Three bodies that fall into a wild dance, with very close passes (Burrau 1913). In the end,
/// two of them pair up and the lightest is thrown out.
#[test]
fn pythagorean_problem() {
    let at = |mass: f64, x: f64, y: f64| Body::<D2> {
        mass,
        place: D2::dvec(|axis| [x, y][axis]),
        ..Body::default()
    };
    let mut orbits = Orbits::new(
        1.0,
        &[at(3.0, 1.0, 3.0), at(4.0, -2.0, -1.0), at(5.0, 1.0, -1.0)],
    );
    let energy = orbits.energy();
    orbits.advance_to(70.0).expect("no collision");
    let off = (orbits.energy() / energy - 1.0).abs();
    println!("energy off by {off:e}");
    assert!(off < 2e-12, "{off:e}");
    let bodies = orbits.bodies();
    let apart = |i: usize, j: usize| length::<D2>(bodies[i].place - bodies[j].place);
    assert!(apart(1, 2) < 1.0 && apart(0, 1) > 5.0 && apart(0, 2) > 5.0);
}

/// The Moon and the Earth, as far from the origin as they are from the Sun. The distance between
/// them has to stay as exact as if they were at the origin.
#[test]
fn moons_far_from_the_origin() {
    // In kilometres and seconds.
    let (earth, moon) = (398_600.4, 4_902.8);
    let year = 365.25 * 86_400.0;
    let shape = Elements {
        semi_major: 384_400.0,
        eccentricity: 0.054_9,
        mean_anomaly: 1.0,
        ..Elements::default()
    };
    let around = shape.body::<D3>(earth + moon);
    let at = |mass: f64, share: f64| Body::<D3> {
        mass,
        place: D3::dvec(|axis| [1.5e8, 3e7, 0.0][axis]) + around.place * share,
        velocity: D3::dvec(|axis| [5.0, 29.0, 0.0][axis]) + around.velocity * share,
    };
    let share = moon / (earth + moon);
    let mut orbits = Orbits::new(1.0, &[at(earth, -share), at(moon, 1.0 - share)]);
    orbits.advance_to(30.0 * year).expect("no collision");
    let bodies = orbits.bodies();
    let exact = Elements {
        mean_anomaly: 1.0 + shape.mean_motion(earth + moon) * 30.0 * year,
        ..shape
    }
    .body::<D3>(earth + moon);
    let off = length::<D3>(bodies[1].place - bodies[0].place - exact.place) * 1000.0;
    println!("off by {off} m");
    assert!(off < 1.0, "{off} m");
}

#[test]
fn time_runs_backwards_too() {
    let start = figure_eight::<D3>();
    let mut orbits = Orbits::new(1.0, &start);
    orbits.advance_to(30.0).expect("no collision");
    orbits.advance_to(-5.0).expect("no collision");
    assert_eq!(orbits.time(), -5.0);
    orbits.advance_to(0.0).expect("no collision");
    for (now, start) in orbits.bodies().iter().zip(&start) {
        let off = length::<D3>(now.place - start.place);
        assert!(off < 1e-12, "{off:e}");
    }
}

#[test]
fn looking_back_matches_stopping_there() {
    let start = Elements {
        semi_major: 1.0,
        eccentricity: 0.7,
        ..Elements::default()
    };
    let mut orbits = pair::<D2>(start);
    for _ in 0..200 {
        let before = orbits.time();
        orbits.step().expect("no collision");
        for part in [0.0, 0.3, 0.8, 1.0] {
            let time = before + part * (orbits.time() - before);
            let exact = Elements {
                mean_anomaly: time,
                ..start
            }
            .body::<D2>(1.0);
            let seen = orbits.look_back(time)[1];
            assert!(length::<D2>(seen.place - exact.place) < 1e-11);
            assert!(length::<D2>(seen.velocity - exact.velocity) < 1e-10);
        }
    }
}

#[test]
fn stops_do_not_change_where_bodies_go() {
    let start = figure_eight::<D2>();
    let mut often = Orbits::new(1.0, &start);
    let mut once = Orbits::new(1.0, &start);
    for i in 1_u32..=1000 {
        often.advance_to(f64::from(i) * 0.01).expect("no collision");
    }
    once.advance_to(10.0).expect("no collision");
    assert_eq!(often.time(), once.time());
    for (often, once) in often.bodies().iter().zip(once.bodies()) {
        let off = length::<D2>(often.place - once.place);
        assert!(off < 1e-13, "{off:e}");
    }
}

#[test]
fn collision_is_an_error() {
    let at = |x: f64| Body::<D2> {
        mass: 1.0,
        place: D2::dvec(|axis| [x, 0.0][axis]),
        ..Body::default()
    };
    let mut orbits = Orbits::new(1.0, &[at(-1.0), at(1.0)]);
    // Two bodies at rest, 2 apart, meet after this long.
    let meet = PI / 2.0_f64.sqrt();
    let Err(OrbitsError::Collision(time)) = orbits.advance_to(10.0) else {
        panic!("they went through each other");
    };
    assert!((time - meet).abs() < 1e-6, "{time} instead of {meet}");

    let same = [at(1.0), at(1.0)];
    assert!(Orbits::new(1.0, &same).advance_to(1.0).is_err());
}

#[test]
fn bodies_alone_move_straight() {
    let body = Body::<D2> {
        mass: 2.0,
        velocity: D2::dvec(|axis| [3.0, -1.0][axis]),
        ..Body::default()
    };
    let mut orbits = Orbits::new(1.0, &[body]);
    orbits.advance_to(7.0).expect("no collision");
    assert_eq!(orbits.bodies()[0].place.to_array(), [21.0, -7.0]);
    let mut none = Orbits::<D3>::new(1.0, &[]);
    none.advance_to(1e9).expect("no collision");
    assert_eq!(none.time(), 1e9);
}

/// How far the closest point turns in a number of orbits, in radians, for two masses that start
/// there. `pulls` are the masses times the constant of gravity.
fn turned(pulls: [f64; 2], shape: Elements, light: f64, turns: f64) -> f64 {
    let pull = pulls[0] + pulls[1];
    let apart = shape.body::<D3>(pull);
    let share = |mass: f64, by: f64| Body {
        mass,
        place: apart.place * by,
        velocity: apart.velocity * by,
    };
    let bodies = [
        share(pulls[0], -pulls[1] / pull),
        share(pulls[1], pulls[0] / pull),
    ];
    let mut orbits = Orbits::<D3>::new(1.0, &bodies).with_relativity(light);
    let period = TAU / shape.mean_motion(pull);
    // The bodies get closer until then. Relativity also bends the orbit back and forth within a
    // turn, so the angle has to be taken at the same point of it.
    let mut closest = |near: f64| {
        let (mut low, mut high) = (near - 0.1 * period, near + 0.1 * period);
        loop {
            let middle = 0.5 * (low + high);
            orbits.advance_to(middle).expect("no collision");
            let bodies = orbits.bodies();
            let place = bodies[1].place - bodies[0].place;
            if middle <= low || middle >= high {
                return libm::atan2(place.y, place.x);
            }
            if D3::dot(place, bodies[1].velocity - bodies[0].velocity) < 0.0 {
                low = middle;
            } else {
                high = middle;
            }
        }
    };
    let first = closest(period);
    closest(period * (turns + 1.0)) - first
}

#[test]
fn relativity_turns_orbits() {
    // The formula holds for a high speed of light, and is off by about pull / light^2.
    for (masses, eccentricity) in [
        ([1.0, 0.0], 0.2),
        ([1.0, 0.0], 0.6),
        ([0.5, 0.5], 0.4),
        ([0.8, 0.2], 0.4),
    ] {
        let light = 1000.0;
        let turns = 10.0;
        let expected = turns * 6.0 * PI / (light * light * (1.0 - eccentricity * eccentricity));
        let shape = Elements {
            semi_major: 1.0,
            eccentricity,
            ..Elements::default()
        };
        let off = turned(masses, shape, light, turns) / expected - 1.0;
        println!("{masses:?} {eccentricity}: {off:e}");
        assert!(off.abs() < 1e-4, "{masses:?} {eccentricity}: {off:e}");
    }
}

/// The 43 arc seconds per century that Newton's gravity can't explain.
#[test]
fn mercury_turns() {
    // In astronomical units and days.
    let sun = 0.017_202_098_95 * 0.017_202_098_95;
    let shape = Elements {
        semi_major: 0.387_098,
        eccentricity: 0.205_63,
        ..Elements::default()
    };
    let century = 36_525.0 * shape.mean_motion(sun) / TAU;
    let turns = century.round();
    let seconds = |light: f64| {
        turned([sun, 0.0], shape, light, turns).to_degrees() * 3600.0 * century / turns
    };
    let (newton, einstein) = (seconds(f64::INFINITY), seconds(173.144_632_67));
    println!("{newton} and {einstein} arc seconds");
    assert!(newton.abs() < 1e-6, "{newton}");
    assert!((einstein - 42.98).abs() < 0.001, "{einstein}");
}

#[test]
fn relativity_keeps_its_energy() {
    // The energy is only right to first order, so the error shrinks with the fourth power.
    let drift = |light: f64| {
        let mut orbits = Orbits::new(1.0, &figure_eight::<D3>()).with_relativity(light);
        let energy = orbits.energy();
        let mut most = 0.0_f64;
        for i in 1_u32..=60 {
            orbits.advance_to(f64::from(i) * 0.1).expect("no collision");
            most = most.max((orbits.energy() / energy - 1.0).abs());
        }
        most
    };
    let (slow, fast) = (drift(100.0), drift(400.0));
    println!("{slow:e} and {fast:e}");
    assert!(slow < 1e-6);
    assert!((200.0..320.0).contains(&(slow / fast)), "{}", slow / fast);
}
