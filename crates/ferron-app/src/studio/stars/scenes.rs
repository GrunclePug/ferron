//! What there is to see with very many stars.

use std::f64::consts::PI;

use ferron_core::glam::{DVec3, Mat4, Vec2, Vec3};
use ferron_core::{D2, D3, Dim, Rng};
use ferron_gravity::Body;
use ferron_gravity::starts::{Galaxy, GalaxyBodies, Part, Universe, ball, plummer};
use ferron_view::camera::Camera;
use ferron_view::stars::StarGroup;

use super::Choices;
use crate::studio::simulation::Scene;
use crate::studio::view::View;

/// The constant of gravity for lengths in kiloparsecs, masses of 10¹⁰ suns, and times of a billion
/// years, from CODATA 2018 and IAU 2015.
const GRAVITY: f64 = 44_985.0;

/// Millions of years, where the unit is a billion.
const MILLION_YEARS: f64 = 1e-3;

/// Linear sRGB of young stars, of old ones, and of dark matter if we could see it.
const YOUNG: [f32; 3] = [0.38, 0.6, 1.0];
const OLD: [f32; 3] = [1.0, 0.66, 0.34];
const DARK: [f32; 3] = [0.3, 0.14, 0.75];

/// Slow, medium and fast stars.
const HEAT: [[f32; 3]; 3] = [[0.06, 0.1, 0.75], [0.8, 0.2, 0.4], [1.0, 0.75, 0.4]];

/// The scenes with stars in some dimension.
pub trait Scenes: Dim {
    const SCENES: &'static [Scene];
    /// One for each.
    const PRESETS: &'static [Preset<Self>];
}

const fn scene(slug: &'static str, label: &'static str, title: &'static str) -> Scene {
    Scene {
        slug,
        tab: "Gravity",
        label,
        title,
        badge: "MANY BODIES",
        keys: &[],
    }
}

/// The stars to start with.
pub struct Start<D: Dim> {
    pub bodies: Vec<Body<D>>,
    /// How many of them belong together.
    pub counts: Vec<usize>,
    pub gravity: f64,
    pub softening: f64,
    pub universe: Option<Universe>,
}

/// How to show them.
pub struct Look {
    pub groups: Vec<StarGroup>,
    pub to_picture: Mat4,
    pub flow: f32,
}

/// Something about a scene that the user can change.
pub struct Knob {
    pub name: &'static str,
    pub least: f64,
    pub start: f64,
    pub most: f64,
}

/// Names and values.
pub type Facts = Vec<(&'static str, String)>;

/// What is special about a scene.
pub struct Preset<D: Dim> {
    pub count: u32,
    pub knob: Knob,
    pub start: fn(&Choices) -> Start<D>,
    /// The time step after some time.
    pub step: fn(&Start<D>, f64) -> f64,
    pub look: fn(&Start<D>, &Choices, f64) -> Look,
    pub facts: fn(&Start<D>, f64) -> Facts,
    /// What the time is called, and the unit it has for the user.
    pub clock: &'static str,
    pub units: f64,
    /// What the slider for the speed says, and how much of that unit goes by in a second.
    pub pace: &'static str,
    pub speed: f32,
    /// Whether dark matter shows at first, if there is any.
    pub dark: Option<bool>,
    camera: Camera,
    zoom: [f32; 2],
}

impl<D: Dim> Preset<D> {
    pub fn view(&self) -> View {
        View::new(self.camera, self.zoom[0]..=self.zoom[1])
    }
}

const fn orbit(elevation: f32, distance: f32) -> Camera {
    Camera::Orbit {
        target: Vec3::ZERO,
        distance,
        azimuth: 0.5,
        elevation,
        fov: 0.7,
    }
}

impl Scenes for D3 {
    const SCENES: &'static [Scene] = &[
        scene("galaxy", "Galaxy", "A Galaxy Grows Its Arms"),
        scene("collision", "Collision", "Two Galaxies Collide"),
        scene("cartwheel", "Cartwheel", "A Galaxy Becomes a Ring"),
        scene("cosmic-web", "Cosmic Web", "How the Universe Got Its Shape"),
        scene("cluster", "Star Cluster", "A Star Cluster Is Born"),
    ];

    const PRESETS: &'static [Preset<D3>] = &[
        Preset {
            count: 100_000,
            knob: Knob {
                name: "Random motion",
                least: 0.3,
                start: 1.2,
                most: 3.0,
            },
            start: galaxy,
            step: |_, _| 0.5 * MILLION_YEARS,
            look: |start, now, _| galaxies(start, now),
            facts: |_, _| vec![],
            clock: "Million years",
            units: MILLION_YEARS,
            pace: "Speed",
            speed: 60.0,
            dark: Some(false),
            camera: orbit(0.9, 42.0),
            zoom: [1.0, 1000.0],
        },
        Preset {
            count: 100_000,
            knob: Knob {
                name: "Closest",
                least: 0.0,
                start: 12.0,
                most: 40.0,
            },
            start: collision,
            step: |_, _| 0.5 * MILLION_YEARS,
            look: |start, now, _| galaxies(start, now),
            facts: |_, _| vec![],
            clock: "Million years",
            units: MILLION_YEARS,
            pace: "Speed",
            speed: 90.0,
            dark: Some(false),
            camera: orbit(0.8, 130.0),
            zoom: [1.0, 2000.0],
        },
        Preset {
            count: 100_000,
            knob: Knob {
                name: "Misses by",
                least: 0.0,
                start: 1.0,
                most: 12.0,
            },
            start: cartwheel,
            step: |_, _| 0.5 * MILLION_YEARS,
            look: |start, now, _| galaxies(start, now),
            facts: |_, _| vec![],
            clock: "Million years",
            units: MILLION_YEARS,
            pace: "Speed",
            speed: 50.0,
            dark: Some(false),
            camera: orbit(0.6, 85.0),
            zoom: [1.0, 2000.0],
        },
        Preset {
            count: 100_000,
            knob: Knob {
                name: "Unevenness",
                least: 0.3,
                start: 0.8,
                most: 2.0,
            },
            start: universe,
            step: |start, time| {
                let age = time + first_time(start);
                (0.02 * age).min(10.0 * MILLION_YEARS)
            },
            look: |start, _, time| web(start, time),
            facts: |start, time| {
                let size = start
                    .universe
                    .map_or(1.0, |u| u.size(time + first_time(start)));
                vec![("Size by today's", format!("{:.0}%", size * 100.0))]
            },
            clock: "Million years",
            units: MILLION_YEARS,
            pace: "Speed",
            speed: 600.0,
            dark: None,
            camera: orbit(0.3, 2.9),
            zoom: [0.1, 20.0],
        },
        Preset {
            count: 60_000,
            knob: Knob {
                name: "Clumps",
                least: 1.0,
                start: 60.0,
                most: 200.0,
            },
            start: cluster,
            step: |_, _| 0.001,
            look: |start, _, _| heat(start, 25.0, 0.04, 16.0),
            facts: |_, _| vec![],
            clock: "Million years",
            units: 1.0,
            pace: "Speed",
            speed: 0.15,
            dark: None,
            camera: orbit(0.3, 14.0),
            zoom: [0.2, 400.0],
        },
    ];
}

impl Scenes for D2 {
    const SCENES: &'static [Scene] = &[scene(
        "flat-collapse",
        "Flat Collapse",
        "A Flat World Falls Together",
    )];

    const PRESETS: &'static [Preset<D2>] = &[Preset {
        count: 100_000,
        knob: Knob {
            name: "Spin",
            least: 0.0,
            start: 0.5,
            most: 1.2,
        },
        start: flat,
        step: |_, _| 0.001,
        look: |start, _, _| heat(start, 2.5, 0.003, 0.5),
        facts: |_, _| vec![],
        clock: "Time",
        units: 1.0,
        pace: "Speed",
        speed: 0.15,
        dark: None,
        camera: Camera::Flat {
            centre: Vec2::ZERO,
            height: 2.6,
        },
        zoom: [0.02, 40.0],
    }];
}

/// `count` divided into parts, where the first takes what is left.
fn divide(count: u32, shares: &[f64]) -> Vec<usize> {
    let mut counts: Vec<usize> = shares
        .iter()
        .map(|share| (f64::from(count) * share) as usize)
        .collect();
    counts[0] += count as usize - counts.iter().sum::<usize>();
    counts
}

/// Like the Milky Way, with lengths in kiloparsecs and masses of 10¹⁰ suns.
fn milky_way(count: u32, toomre: f64) -> Galaxy {
    let counts = divide(count, &[0.5, 0.1, 0.4]);
    Galaxy {
        halo: Part {
            mass: 50.0,
            radius: 20.0,
            count: counts[0],
        },
        bulge: Part {
            mass: 1.0,
            radius: 0.5,
            count: counts[1],
        },
        disc: Part {
            mass: 5.0,
            radius: 3.0,
            count: counts[2],
        },
        height: 0.3,
        toomre,
        gravity: GRAVITY,
    }
}

/// Galaxies one after the other, each with its halo, bulge and disc.
fn together(galaxies: Vec<GalaxyBodies>) -> Start<D3> {
    let mut start = Start {
        bodies: vec![],
        counts: vec![],
        gravity: GRAVITY,
        softening: 0.15,
        universe: None,
    };
    for GalaxyBodies { halo, bulge, disc } in galaxies {
        for part in [halo, bulge, disc] {
            start.counts.push(part.len());
            start.bodies.extend(part);
        }
    }
    start
}

fn galaxy(now: &Choices) -> Start<D3> {
    let mut rng = Rng::new(u64::from(now.seed), 2);
    together(vec![milky_way(now.count, now.knob).bodies(&mut rng)])
}

/// The place and velocity of one body seen from another, if points with that speed would pass each
/// other at a distance of `closest`. Seen from above they turn counter-clockwise.
fn approach(speed: f64, closest: f64, distance: f64) -> (DVec3, DVec3) {
    let across = (closest.min(distance) / distance).sqrt();
    let inward = (1.0 - across * across).max(0.0).sqrt();
    (
        DVec3::new(distance, 0.0, 0.0),
        DVec3::new(-inward, across, 0.0) * speed,
    )
}

/// Two galaxies like ours, whose discs turn the same way as they pass each other. That pulls
/// long tails out of them (Toomre and Toomre 1972). They are a bit too slow to get away from each
/// other, so in the end they become one.
fn collision(now: &Choices) -> Start<D3> {
    let mut rng = Rng::new(u64::from(now.seed), 3);
    let one = milky_way(now.count.div_ceil(2), 1.5);
    let other = milky_way(now.count / 2, 1.5);
    // With two of them, half the square of that speed is twice as much.
    let speed = 0.85 * 2.0_f64.sqrt() * one.escape_speed(70.0);
    let (place, velocity) = approach(speed, now.knob, 70.0);
    together(vec![
        one.bodies(&mut rng)
            .moved(0.35, 0.6, place * -0.5, velocity * -0.5),
        other
            .bodies(&mut rng)
            .moved(-0.6, 2.4, place * 0.5, velocity * 0.5),
    ])
}

/// A small galaxy that falls through the middle of a large one. All stars of the disc are pulled
/// inwards at once and then bounce back, which makes a ring that runs outwards (Lynds and Toomre
/// 1976).
fn cartwheel(now: &Choices) -> Start<D3> {
    let mut rng = Rng::new(u64::from(now.seed), 4);
    let small = now.count / 5;
    let large = milky_way(now.count - small, 1.3);
    let counts = divide(small, &[0.6, 0.4]);
    let small = Galaxy {
        halo: Part {
            mass: 14.0,
            radius: 4.0,
            count: counts[0],
        },
        bulge: Part {
            mass: 1.5,
            radius: 0.8,
            count: counts[1],
        },
        disc: Part {
            count: 0,
            ..large.disc
        },
        ..large
    };
    let place = DVec3::new(now.knob, 0.0, 40.0);
    let speeds = [&large, &small].map(|galaxy| galaxy.escape_speed(place.length()));
    let velocity = DVec3::new(0.0, 0.0, -libm::hypot(speeds[0], speeds[1]));
    let mass = |galaxy: &Galaxy| galaxy.halo.mass + galaxy.bulge.mass;
    let share = mass(&small) / (mass(&small) + mass(&large) + large.disc.mass);
    together(vec![
        large
            .bodies(&mut rng)
            .moved(0.0, 0.0, place * -share, velocity * -share),
        small
            .bodies(&mut rng)
            .moved(0.0, 0.0, place * (1.0 - share), velocity * (1.0 - share)),
    ])
}

/// From z up, as for astronomers, to y up.
fn upright(scale: f32) -> Mat4 {
    Mat4::from_cols(
        Vec3::X.extend(0.0) * scale,
        -Vec3::Z.extend(0.0) * scale,
        Vec3::Y.extend(0.0) * scale,
        Vec3::ZERO.extend(1.0),
    )
}

/// Halos, bulges and discs with their own colours.
fn galaxies(start: &Start<D3>, now: &Choices) -> Look {
    let groups = start
        .counts
        .iter()
        .enumerate()
        .flat_map(|(i, &count)| {
            let count = count as u32;
            // The fewer there are, the larger each has to look to fill the same space.
            let radius = libm::sqrtf(4e4 / count.max(1) as f32).clamp(0.2, 2.0);
            let group = |count: u32, colour, light: f32, radius| StarGroup {
                count,
                colours: [colour; 3],
                speeds: [0.0, 1.0],
                radius,
                light: light / count.max(1) as f32,
            };
            match i % 3 {
                0 => {
                    let light = if now.dark { 500.0 } else { 0.0 };
                    vec![group(count, DARK, light, 1.5 * radius)]
                }
                1 => vec![group(count, OLD, 30.0, 0.12 * radius)],
                _ => {
                    // The stars of a disc are in no order, so some of them can be the young ones,
                    // which are few and bright.
                    let young = count / 4;
                    vec![
                        group(young, YOUNG, 90.0, 0.12 * radius),
                        group(count - young, OLD, 90.0, 0.6 * radius),
                    ]
                }
            }
        })
        .collect();
    Look {
        groups,
        to_picture: upright(1.0),
        flow: 0.0,
    }
}

/// A ball with a radius of 60 million parsecs today, in units of a million parsecs, 10¹⁰ suns
/// and a billion years.
fn universe(now: &Choices) -> Start<D3> {
    let mut rng = Rng::new(u64::from(now.seed), 5);
    let universe = Universe {
        radius: 60.0,
        count: now.count as usize,
        start: 0.05,
        unevenness: now.knob,
        // 68 km/s for each million parsecs.
        hubble: 0.0695,
        megaparsec: 1.0,
        gravity: GRAVITY * 1e-9,
    };
    let bodies = universe.bodies(&mut rng);
    let apart = universe.radius * libm::cbrt(4.0 / 3.0 * PI / bodies.len() as f64);
    Start {
        counts: vec![bodies.len()],
        bodies,
        gravity: universe.gravity,
        softening: 0.03 * apart,
        universe: Some(universe),
    }
}

/// How old the universe is at the start.
fn first_time(start: &Start<D3>) -> f64 {
    start.universe.map_or(0.0, |u| u.time(u.start))
}

/// The universe always looks equally large, so that the web shows and not that it expands.
fn web(start: &Start<D3>, time: f64) -> Look {
    let Some(universe) = start.universe else {
        return heat(start, 1.0, 1.0, 1.0);
    };
    let age = time + first_time(start);
    let size = universe.size(age) * universe.radius;
    let count = start.bodies.len() as f32;
    // How large each looks, by the radius of the whole ball.
    let radius = 0.35 / libm::cbrtf(count);
    Look {
        groups: vec![StarGroup {
            count: start.bodies.len() as u32,
            colours: HEAT,
            // 1 km/s is about 1 kpc in a million years.
            speeds: [0.05, 0.9],
            radius: radius * size as f32,
            light: 0.9 * (size * size) as f32 / count,
        }],
        to_picture: upright((1.0 / size) as f32),
        flow: (2.0 / (3.0 * age)) as f32,
    }
}

/// Clumps of young stars that fall together, in parsecs, suns and millions of years.
fn cluster(now: &Choices) -> Start<D3> {
    let mut rng = Rng::new(u64::from(now.seed), 6);
    let gravity = GRAVITY * 1e-7;
    let mass = 1e5;
    let clumps = (now.knob as usize).max(1);
    let middles = ball::<D3>(clumps, mass, 5.0, &mut rng);
    let mut bodies = Vec::with_capacity(now.count as usize);
    for (i, middle) in middles.iter().enumerate() {
        let count = (now.count as usize + i) / clumps;
        for mut body in plummer(count, middle.mass, 0.15, gravity, &mut rng) {
            body.place += middle.place;
            bodies.push(body);
        }
    }
    Start {
        counts: vec![bodies.len()],
        bodies,
        gravity,
        softening: 0.02,
        universe: None,
    }
}

/// A disc of stars at rest, except that it turns.
fn flat(now: &Choices) -> Start<D2> {
    let mut rng = Rng::new(u64::from(now.seed), 7);
    let mut bodies = ball::<D2>(now.count as usize, 1.0, 1.0, &mut rng);
    for body in &mut bodies {
        // With all of 1, those at the edge would go round in a circle if all mass were in the
        // middle.
        body.velocity = body.place.perp() * now.knob;
    }
    Start {
        counts: vec![bodies.len()],
        bodies,
        gravity: 1.0,
        softening: 0.003,
        universe: None,
    }
}

/// Colours for how fast they are, up to a speed. All of them together shine as much as an area of
/// `light` with a brightness of 1.
fn heat<D: Dim>(start: &Start<D>, fast: f32, radius: f32, light: f32) -> Look {
    let count = start.bodies.len() as u32;
    Look {
        groups: vec![StarGroup {
            count,
            colours: HEAT,
            speeds: [0.05 * fast, fast],
            radius: radius * libm::sqrtf(1e5 / count as f32).clamp(0.3, 3.0),
            light: light / count as f32,
        }],
        to_picture: if D::AXES == 2 {
            Mat4::IDENTITY
        } else {
            upright(1.0)
        },
        flow: 0.0,
    }
}
