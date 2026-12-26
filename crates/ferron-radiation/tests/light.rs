//! Photons of visible light against formulas.

use ferron_gpu::{GpuContext, Way, read_buffer};
use ferron_radiation::{
    Body, Cuts, Fate, Finish, Flight, Kind, Light, LightSettings, Matter, Optics, Order, Particle,
    Row, Scenery, Sensor, Source, Space, Sparks, Tally, Thing, cherenkov, cherenkov_cosine,
};

const LIGHT: f64 = 0.299_792_458;
const X: [f64; 3] = [1.0, 0.0, 0.0];

fn lavapipe() -> GpuContext {
    GpuContext::new_headless(true).expect("lavapipe is installed")
}

/// Water whose optics are the same for all wavelengths.
fn plain(index: f64, absorb: f64, rayleigh: f64, mie: f64) -> Matter {
    let optics = Optics::new(|_| Row {
        index,
        absorb,
        rayleigh,
        mie,
        forward: 0.8,
        ..Default::default()
    })
    .expect("the numbers are fine");
    Matter::water().with_optics(optics)
}

/// A ball full of something that sees every photon that gets to its border.
fn ball(matter: Matter, radius: f64, flat: bool) -> Scenery {
    Scenery {
        matters: vec![matter],
        things: vec![Thing {
            body: Body::ball(0, radius),
            outside: None,
            finish: 0,
        }],
        finishes: vec![Finish::Sensor(Sensor::perfect())],
        flat,
    }
}

fn follow(
    gpu: &GpuContext,
    scenery: &Scenery,
    settings: LightSettings,
    sources: &[Source],
) -> (Light, Tally) {
    let mut light = Light::new(gpu, Way::Tree, scenery, settings).expect("the scenery is fine");
    let tally = light.follow(gpu, sources).expect("the device works");
    (light, tally)
}

/// The corners of the kept ways: place and time.
fn ways(gpu: &GpuContext, light: &Light) -> Vec<Vec<[f32; 4]>> {
    let settings = light.settings();
    let room = settings.corners as usize + 1;
    let rows: Vec<[f32; 4]> =
        read_buffer(gpu, light.ways(), settings.ways as usize * room).expect("the device works");
    rows.chunks_exact(room)
        .map(|way| way[1..=way[0][0] as usize].to_vec())
        .filter(|way| way.len() > 1)
        .collect()
}

fn between(a: [f32; 4], b: [f32; 4]) -> ([f64; 3], f64) {
    let d: [f64; 3] = std::array::from_fn(|i| f64::from(b[i]) - f64::from(a[i]));
    let far = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    (d.map(|v| v / far), far)
}

#[test]
fn there_are_as_many_photons_as_frank_and_tamm_say() {
    // With one index for all: 2 pi alpha L sin² (1 / a - 1 / b).
    let matter = plain(1.33, 0.0, 0.0, 0.0);
    let sine = 1.0 - 1.0 / (1.33 * 1.33);
    let expected = 2.0 * std::f64::consts::PI / 137.035_999 * sine * (1.0 / 400e-9 - 1.0 / 700e-9);
    let found = cherenkov(&matter, 1.0, 1.0, [400.0, 700.0]);
    println!(
        "{:.1} photons on a centimetre, {:.1} by hand",
        found / 100.0,
        expected / 100.0
    );
    assert!((found / expected - 1.0).abs() < 1e-6);
    // The Particle Data Group says 490 sin² photons on a centimetre for these wavelengths.
    assert!((found / 100.0 / sine / 490.0 - 1.0).abs() < 0.01);
    // Real water: 42 degrees for blue light, and electrons shine from 0.26 MeV on.
    let water = Matter::water();
    let angle = libm::acos(cherenkov_cosine(&water, 1.0, 400.0).unwrap()).to_degrees();
    println!("{angle:.2} degrees in water");
    assert!((angle - 41.9).abs() < 0.3);
    let speed = |energy: f64| {
        let gamma = energy / 0.510_998_95 + 1.0;
        (1.0 - 1.0 / (gamma * gamma)).sqrt()
    };
    assert_eq!(cherenkov(&water, 1.0, speed(0.24), [300.0, 700.0]), 0.0);
    assert!(cherenkov(&water, 1.0, speed(0.28), [300.0, 700.0]) > 0.0);
    // Helium nuclei have four times as many.
    let double = cherenkov(&water, 2.0, 1.0, [300.0, 700.0]);
    assert!((double / cherenkov(&water, 1.0, 1.0, [300.0, 700.0]) - 4.0).abs() < 1e-9);
}

/// A fast muon in water: number, angle, colours, and the time when its light arrives.
#[test]
fn a_track_shines_as_it_should() {
    let gpu = lavapipe();
    for flat in [false, true] {
        let water = plain(1.34, 0.0, 0.0, 0.0);
        let mut space = Space::new(vec![water.clone()], vec![Body::ball(0, 30.0)]).unwrap();
        space.flat = flat;
        let band = [300.0, 700.0];
        let mut sparks = Sparks::new(&space, band, 1.0, 1);
        let muon = Particle {
            kind: Kind::Muon,
            at: [0.0; 3],
            along: X,
            energy: 1e5,
            time: 0.0,
        };
        // Only the muon itself, on its first two metres.
        let step = {
            let mut steps = vec![];
            let cuts = Cuts {
                hit: 1e4,
                light: 1e5,
                longest: 0.01,
                ..Default::default()
            };
            Flight::run(&space, cuts, &[muon], [1, 1], &mut steps).unwrap();
            steps.retain(|step| step.to[0] < 2.0 && step.track == 0);
            steps
        };
        let long: f64 = step.iter().map(|s| s.to[0] - s.from[0]).sum();
        for step in &step {
            ferron_radiation::Watcher::step(&mut sparks, step);
        }
        let expected = long * cherenkov(&water, 1.0, 1.0, band);
        let made = sparks.photons() as f64;
        println!("flat {flat}: {made} photons, {expected:.0} expected");
        assert!((made - expected).abs() < 4.0 * expected.sqrt());

        let settings = LightSettings {
            ways: 20_000,
            corners: 2,
            ends: true,
            ..Default::default()
        };
        let (light, tally) = follow(&gpu, &ball(water, 20.0, flat), settings, &sparks.sources);
        assert_eq!(tally.fates.iter().sum::<u32>(), made as u32);
        assert_eq!(tally.fates[Fate::Seen as usize], made as u32);
        let cosine = 1.0 / 1.34;
        let mut worst = 0.0_f64;
        let mut late = 0.0_f64;
        let mut up = 0;
        let ways = ways(&gpu, &light);
        for way in &ways {
            let (along, far) = between(way[0], way[1]);
            worst = worst.max((along[0] - cosine).abs());
            up += u32::from(along[1] > 0.0);
            // The muon flies at the speed of light, and the light at that over 1.34.
            let when = f64::from(way[0][0]) / LIGHT + far * 1.34 / LIGHT;
            late = late.max((f64::from(way[1][3]) - when).abs());
        }
        println!(
            "{} ways, angles within {worst:.1e} of the cosine, times within {late:.1e} ns",
            ways.len()
        );
        assert!(ways.len() > 15_000);
        // The muon itself turns by a milliradian or so.
        assert!(worst < 5e-3 && late < 2e-2);
        assert!((f64::from(up) / ways.len() as f64 - 0.5).abs() < 0.02);
        // One over the square of the wavelength: the mean of one over it is in the middle.
        let ends = light.ends(&gpu).unwrap();
        let mean = ends
            .iter()
            .map(|end| 1.0 / f64::from(end.wavelength))
            .sum::<f64>()
            / ends.len() as f64;
        let middle = 0.5 * (1.0 / 300.0 + 1.0 / 700.0);
        assert!((mean / middle - 1.0).abs() < 0.004, "{}", 1.0 / mean);
    }
}

/// A lamp in a ball: how many photons arrive, how many are turned on the way, and when they come.
#[test]
fn light_fades_as_it_should() {
    let gpu = lavapipe();
    const COUNT: u32 = 200_000;
    for flat in [false, true] {
        let settings = LightSettings {
            ends: true,
            ..Default::default()
        };
        let lamp = [Source::lamp(0, [0.0; 3], 5.0, 450.0, COUNT)];
        let scenery = ball(plain(1.4, 0.02, 0.0, 0.0), 30.0, flat);
        let (light, tally) = follow(&gpu, &scenery, settings, &lamp);
        let seen = f64::from(tally.fates[2]) / f64::from(COUNT);
        let expected = libm::exp(-0.6);
        println!("flat {flat}: {seen:.4} arrive, {expected:.4} by the formula");
        assert!((seen - expected).abs() < 0.0045);
        assert_eq!(tally.fates[0] + tally.fates[2], COUNT);
        let when = 5.0 + 30.0 * 1.4 / LIGHT;
        for end in light.ends(&gpu).unwrap() {
            assert!(end.fate != Fate::Seen || (f64::from(end.time) - when).abs() < 1e-3);
        }
        // Photons that are turned but not absorbed all arrive, and those that weren't are as many as
        // the formula says.
        let scenery = ball(plain(1.4, 0.0, 0.015, 0.025), 30.0, flat);
        let (light, tally) = follow(&gpu, &scenery, settings, &lamp);
        assert_eq!(tally.fates[2], COUNT);
        let ends = light.ends(&gpu).unwrap();
        let straight = ends.iter().filter(|end| end.events == 1).count() as f64 / f64::from(COUNT);
        let expected = libm::exp(-1.2);
        println!("flat {flat}: {straight:.4} come straight, {expected:.4} by the formula");
        assert!((straight - expected).abs() < 0.0045);
    }
}

/// Which way molecules and dust send light.
#[test]
fn light_turns_as_it_should() {
    let gpu = lavapipe();
    let settings = LightSettings {
        ways: 100_000,
        corners: 3,
        ..Default::default()
    };
    let beam = [Source::beam(0, [0.0; 3], X, 0.0, 450.0, 100_000)];
    let cosines = |rayleigh: f64, mie: f64| -> Vec<f64> {
        let scenery = ball(plain(1.4, 0.0, rayleigh, mie), 30.0, false);
        let (light, _) = follow(&gpu, &scenery, settings, &beam);
        ways(&gpu, &light)
            .iter()
            .filter(|way| way.len() == 3)
            .map(|way| {
                let ((a, _), (b, _)) = (between(way[0], way[1]), between(way[1], way[2]));
                a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
            })
            .collect()
    };
    let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
    // Rayleigh's 3/8 (1 + cos²): as much forwards as backwards, and a mean square of 2/5.
    let turns = cosines(0.1, 0.0);
    let squares: Vec<f64> = turns.iter().map(|c| c * c).collect();
    println!(
        "{} turns, mean {:.4}, mean square {:.4}",
        turns.len(),
        mean(&turns),
        mean(&squares)
    );
    assert!(mean(&turns).abs() < 0.01 && (mean(&squares) - 0.4).abs() < 0.006);
    // Henyey and Greenstein: g, and (1 + 2 g²) / 3.
    let turns = cosines(0.0, 0.1);
    let squares: Vec<f64> = turns.iter().map(|c| c * c).collect();
    println!(
        "{} turns, mean {:.4}, mean square {:.4}",
        turns.len(),
        mean(&turns),
        mean(&squares)
    );
    assert!((mean(&turns) - 0.8).abs() < 0.006);
    assert!((mean(&squares) - (1.0 + 2.0 * 0.64) / 3.0).abs() < 0.008);
}

/// Light on the border between water and glass, against Snell and Fresnel.
#[test]
fn borders_bend_light_and_throw_it_back() {
    let gpu = lavapipe();
    const COUNT: u32 = 100_000;
    let (n1, n2) = (1.33, 1.6);
    for flat in [false, true] {
        for (from, to, degrees) in [
            (n1, n2, 0.0_f64),
            (n1, n2, 50.0),
            (n1, n2, 75.0),
            (n2, n1, 40.0),
            (n2, n1, 60.0),
        ] {
            let scenery = Scenery {
                matters: vec![plain(from, 0.0, 0.0, 0.0), plain(to, 0.0, 0.0, 0.0)],
                things: vec![
                    Thing {
                        body: Body::ball(0, 10.0),
                        outside: None,
                        finish: 0,
                    },
                    // Its left side goes through the middle.
                    Thing {
                        body: Body::block(1, [1.0, 5.0, 5.0]).at([1.0, 0.0, 0.0]),
                        outside: Some(0),
                        finish: 1,
                    },
                ],
                finishes: vec![Finish::Sensor(Sensor::perfect()), Finish::Clear],
                flat,
            };
            let (sin, cos) = libm::sincos(degrees.to_radians());
            let start = [-cos, -sin, 0.0];
            let beam = [Source::beam(0, start, [cos, sin, 0.0], 0.0, 450.0, COUNT)];
            let settings = LightSettings {
                ways: COUNT,
                corners: 3,
                ..Default::default()
            };
            let (light, tally) = follow(&gpu, &scenery, settings, &beam);
            assert_eq!(tally.fates[2], COUNT);
            let found = ways(&gpu, &light);
            let back = found.iter().filter(|way| way[2][0] < way[1][0]).count();
            let back = back as f64 / f64::from(COUNT);
            // Fresnel, for a field that points any way.
            let sine = from / to * sin;
            let share = if sine >= 1.0 {
                1.0
            } else {
                let c = (1.0 - sine * sine).sqrt();
                let s = (from * cos - to * c) / (from * cos + to * c);
                let p = (to * cos - from * c) / (to * cos + from * c);
                0.5 * (s * s + p * p)
            };
            println!(
                "flat {flat}, {from} to {to}, {degrees}: {back:.4} back, {share:.4} by the formula"
            );
            assert!((back - share).abs() < 0.004);
            for way in found.iter().filter(|way| way[2][0] > way[1][0]).take(100) {
                let (along, _) = between(way[1], way[2]);
                assert!((along[1] - sine).abs() < 1e-4, "{along:?}");
            }
        }
    }
}

/// A tank with a few hundred sensors, dirty water, a glass ball and a mirror.
fn tank(flat: bool) -> (Scenery, Vec<Source>) {
    let (radius, half) = (4.0, 4.0);
    let mut things = vec![
        Thing {
            body: Body::tube(0, radius, half),
            outside: None,
            finish: 0,
        },
        Thing {
            body: Body::ball(1, 0.8).at([1.0, 1.2, 0.0]),
            outside: Some(0),
            finish: 1,
        },
        Thing {
            body: Body::block(0, [0.5, 0.05, 0.5])
                .at([-1.5, -1.5, 0.0])
                .spun(0.4),
            outside: Some(0),
            finish: 2,
        },
    ];
    for i in 0..30 {
        for j in 0..if flat { 1 } else { 9 } {
            let angle = std::f64::consts::TAU * f64::from(i) / 30.0;
            let z = if flat { 0.0 } else { f64::from(j - 4) * 0.8 };
            let (sin, cos) = libm::sincos(angle);
            things.push(Thing {
                body: Body::new(ferron_radiation::Shape::Ball, 0, [0.25, 0.25, 0.18])
                    .pointed([-cos, -sin, 0.0])
                    .at([radius * cos, radius * sin, z]),
                outside: Some(0),
                finish: 3,
            });
        }
    }
    let scenery = Scenery {
        matters: vec![plain(1.34, 0.02, 0.1, 0.2), Matter::quartz()],
        things,
        finishes: vec![
            Finish::Matte(0.3),
            Finish::Clear,
            Finish::Mirror(0.9),
            Finish::Sensor(Sensor::large_tube()),
        ],
        flat,
    };
    let sources = vec![
        Source::lamp(0, [0.3, 0.0, 0.0], 0.0, 400.0, 30_000),
        Source::beam(1, [1.0, 1.2, 0.0], X, 3.0, 500.0, 5000),
        Source::lamp(0, [-2.0, 0.5, 0.0], 7.0, 450.0, 30_001),
    ];
    (scenery, sources)
}

const ORDERS: [Order; 3] = [
    Order::AtOnce,
    Order::Rounds { events: 1 },
    Order::Rounds { events: 7 },
];

/// Every photon ends once, and however the work is done, each one ends the same way.
#[test]
fn nothing_is_lost_and_the_way_does_not_matter() {
    let gpu = lavapipe();
    for flat in [false, true] {
        let (scenery, sources) = tank(flat);
        let settings = LightSettings {
            bins: 20,
            width: 10.0,
            ways: 500,
            corners: 6,
            // More than one piece.
            piece: 20_000,
            ends: true,
            ..Default::default()
        };
        let mut all = vec![];
        for order in ORDERS {
            for way in [Way::Plain, Way::Tree] {
                let settings = LightSettings { order, ..settings };
                let mut light = Light::new(&gpu, way, &scenery, settings).unwrap();
                let tally = light.follow(&gpu, &sources).unwrap();
                let last = light.ends(&gpu).unwrap();
                all.push((tally, last, ways(&gpu, &light)));
            }
        }
        let (tally, ..) = &all[0];
        println!("flat {flat}: {:?}", tally.fates);
        assert_eq!(tally.fates.iter().sum::<u32>(), 65_001);
        assert_eq!(tally.fates[2], tally.seen.iter().sum::<u32>());
        assert_eq!(tally.fates[2], tally.bins.iter().sum::<u32>());
        assert!(tally.fates[..4].iter().all(|count| *count > 500));
        assert_eq!(tally.fates[4..], [0, 0]);
        for (seen, first) in tally.seen.iter().zip(&tally.first) {
            assert_eq!(*seen > 0, first.is_finite());
        }
        for other in &all[1..] {
            assert!(all[0] == *other, "flat {flat}");
        }
        // Another seed is another try.
        let settings = LightSettings {
            seed: 2,
            ..settings
        };
        assert_ne!(follow(&gpu, &scenery, settings, &sources).1, *tally);
    }
}

/// The same with the ray tracing hardware, which lavapipe plays here.
#[test]
fn the_hardware_follows_the_same_photons() {
    if !ferron_gpu::on_lavapipe_alone("the_hardware_follows_the_same_photons") {
        return;
    }
    let gpu = GpuContext::new_headless_with_rays().expect("lavapipe has ray queries");
    let (scenery, sources) = tank(false);
    for order in ORDERS {
        let settings = LightSettings {
            ends: true,
            order,
            ..Default::default()
        };
        let results = [Way::Tree, Way::Hardware].map(|way| {
            let mut light = Light::new(&gpu, way, &scenery, settings).expect("the scenery is fine");
            let tally = light.follow(&gpu, &sources).expect("the device works");
            (tally, light.ends(&gpu).expect("they are kept"))
        });
        assert!(results[0] == results[1], "{order:?}");
        println!("{order:?}: {:?}", results[0].0.fates);
    }
}

#[test]
fn wrong_sceneries_are_refused() {
    let gpu = lavapipe();
    let good = ball(plain(1.3, 0.0, 0.0, 0.0), 1.0, false);
    let settings = LightSettings::default();
    let refused = |scenery: &Scenery, settings: LightSettings| {
        Light::new(&gpu, Way::Tree, scenery, settings).is_err()
    };
    assert!(!refused(&good, settings));
    assert!(refused(
        &good,
        LightSettings {
            share: 0.5,
            ..settings
        }
    ));
    assert!(refused(
        &good,
        LightSettings {
            band: [100.0, 700.0],
            ..settings
        }
    ));
    assert!(refused(
        &good,
        LightSettings {
            events: 0,
            ..settings
        }
    ));
    assert!(refused(
        &good,
        LightSettings {
            ways: 5,
            ..settings
        }
    ));
    let mut dark = good.clone();
    dark.matters[0] = Matter::lead();
    dark.finishes[0] = Finish::Clear;
    assert!(refused(&dark, settings));
    let mut missing = good.clone();
    missing.things[0].finish = 3;
    assert!(refused(&missing, settings));
    assert!(
        Optics::new(|_| Row {
            index: 0.9,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        Optics::new(|_| Row {
            index: 1.2,
            absorb: -1.0,
            ..Default::default()
        })
        .is_err()
    );

    // Light can't start in matter that isn't there.
    let mut light = Light::new(&gpu, Way::Tree, &good, settings).expect("the scenery is fine");
    let start = |medium| Source::lamp(medium, [0.0; 3], 0.0, 500.0, 10);
    assert!(light.follow(&gpu, &[start(0), start(2)]).is_err());
    assert!(light.follow(&gpu, &[start(0)]).is_ok());
}
