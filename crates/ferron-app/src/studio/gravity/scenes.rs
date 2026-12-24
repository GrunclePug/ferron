//! What there is to see in the Gravity tab.

use std::f64::consts::{PI, TAU};

use ferron_core::Rng;
use ferron_core::glam::{DMat3, DVec3, Vec3};
use ferron_gravity::{Body, D3, Elements, Orbits, THREE_BODIES, solar_system};
use ferron_view::camera::Camera;
use ferron_view::palette::distinct;

use super::{Choices, Look, choose_orbit, choose_relativity};
use crate::studio::simulation::Scene;
use crate::studio::view::View;
use crate::studio::widgets::labeled_slider;

/// The astronomical unit in km, a day and a Julian year in seconds, and the speed of light in
/// km/s.
const AU: f64 = 149_597_870.7;
const DAY: f64 = 86_400.0;
const YEAR: f64 = 365.25 * DAY;
const LIGHT: f64 = 299_792.458;

/// A scene in the Gravity tab.
const fn scene(slug: &'static str, label: &'static str, title: &'static str) -> Scene {
    Scene {
        slug,
        tab: "Gravity",
        label,
        title,
        badge: "EXACT ORBITS",
        keys: &[],
    }
}

pub static SCENES: [Scene; 7] = [
    scene("three-bodies", "Three Bodies", "Three Bodies in Step"),
    scene("pythagorean", "Pythagorean", "Three Bodies in Chaos"),
    scene("relativity", "Relativity", "Why Mercury's Orbit Turns"),
    scene("planets", "Planets", "The Planets since 2000"),
    scene("passing-star", "Passing Star", "A Star Passes the Planets"),
    scene("tilted-triple", "Tilted Triple", "A Planet with Two Suns"),
    scene("trojans", "Trojans", "Asteroids on Jupiter's Orbit"),
];

/// How a scene starts.
pub struct Start {
    pub orbits: Orbits<D3>,
    pub looks: Vec<Look>,
}

/// From where the picture sees the bodies.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Frame {
    /// From a point that stays where it is.
    Still,
    /// From one of the bodies.
    Around(usize),
    /// From the first body, turning so that the second one stays to the right.
    Turning,
}

impl Frame {
    /// The place and velocity of a body as seen from here.
    pub fn see(self, bodies: &[Body<D3>], i: usize) -> (DVec3, DVec3) {
        let Body {
            place, velocity, ..
        } = bodies[i];
        let around = match self {
            Self::Still => return (place, velocity),
            Self::Around(body) => bodies[body],
            Self::Turning => bodies[0],
        };
        let (place, velocity) = (place - around.place, velocity - around.velocity);
        if self != Self::Turning {
            return (place, velocity);
        }
        let (arm, speed) = (
            bodies[1].place - around.place,
            bodies[1].velocity - around.velocity,
        );
        let turning = DVec3::Z * (arm.cross(speed).z / arm.length_squared());
        let back = DMat3::from_cols(
            DVec3::new(arm.x, -arm.y, 0.0),
            DVec3::new(arm.y, arm.x, 0.0),
            DVec3::Z * libm::hypot(arm.x, arm.y),
        ) * (1.0 / libm::hypot(arm.x, arm.y));
        (back * place, back * (velocity - turning.cross(place)))
    }
}

/// What the numbers of a scene mean.
#[derive(Debug, Clone, Copy)]
pub struct Units {
    /// What the time is called.
    pub name: &'static str,
    /// The unit of length in the picture.
    pub length: f64,
    /// The unit of time that the user sees.
    pub time: f64,
    /// Whether the time is a date.
    pub date: bool,
}

impl Units {
    /// Numbers without units.
    const NONE: Self = Self {
        name: "Time",
        length: 1.0,
        time: 1.0,
        date: false,
    };

    /// A time for the user.
    pub fn show(&self, time: f64) -> String {
        if self.date {
            let [year, month, day] = date(time / DAY);
            return format!("{year}-{month:02}-{day:02}");
        }
        format!("{:.2}", time / self.time)
    }
}

/// The date some days after 1 January 2000 at 12:00, as year, month and day.
///
/// Years start in March here, so that the leap day comes last, and 400 of them repeat.
fn date(days: f64) -> [i64; 3] {
    // Whole days since 1 March 1600 at 0:00.
    let days = libm::floor(days + 0.5) as i64 + 146_097 - 60;
    let (ages, day) = (days.div_euclid(146_097), days.rem_euclid(146_097));
    let year = (day - day / 1460 + day / 36_524 - day / 146_096) / 365;
    let day = day - (365 * year + year / 4 - year / 100);
    let month = (5 * day + 2) / 153;
    let year = 1600 + 400 * ages + year + i64::from(month >= 10);
    [year, (month + 2) % 12 + 1, day - (153 * month + 2) / 5 + 1]
}

/// Names and values.
pub type Facts = Vec<(&'static str, String)>;

/// What is special about a scene.
pub struct Preset {
    pub start: fn(&Choices) -> Start,
    /// Height of the camera above the plane of the orbits as an angle, and its distance.
    camera: [f32; 2],
    /// The closest and furthest it can be.
    zoom: [f32; 2],
    pub frame: Frame,
    /// Whether the user can choose what is in the middle.
    pub follow: bool,
    pub units: Units,
    /// What the slider for the speed says.
    pub pace: &'static str,
    /// Simulated time in a second, in the units above.
    pub speed: f64,
    /// Most points in a trail.
    pub trail: usize,
    /// The speed of light, if relativity counts.
    pub light: Option<fn(&Choices) -> f64>,
    /// Whether the start is random.
    pub random: bool,
    pub controls: fn(&mut Choices, &mut egui::Ui),
    /// What to say about the bodies.
    pub facts: fn(&Choices, &[Body<D3>]) -> Facts,
}

impl Preset {
    const PLAIN: Self = Self {
        start: three_bodies,
        camera: [1.5, 5.0],
        zoom: [0.5, 60.0],
        frame: Frame::Still,
        follow: false,
        units: Units::NONE,
        pace: "Speed",
        speed: 1.0,
        trail: 500,
        light: None,
        random: false,
        controls: |_, _| {},
        facts: |_, _| vec![],
    };

    pub fn view(&self) -> View {
        let [elevation, distance] = self.camera;
        let camera = Camera::Orbit {
            target: Vec3::ZERO,
            distance,
            azimuth: 0.0,
            elevation,
            fov: 0.8,
        };
        View::new(camera, self.zoom[0]..=self.zoom[1])
    }
}

/// One for each of the scenes.
pub static PRESETS: [Preset; 7] = [
    Preset {
        controls: choose_orbit,
        ..Preset::PLAIN
    },
    Preset {
        start: pythagorean,
        camera: [1.5, 12.0],
        trail: 1000,
        random: true,
        ..Preset::PLAIN
    },
    Preset {
        start: relativity,
        camera: [1.5, 7.0],
        frame: Frame::Around(0),
        speed: 3.0,
        trail: 1200,
        light: Some(|now| now.light),
        controls: |now, ui| {
            choose_relativity(now, ui);
            labeled_slider(ui, "Speed of light", &mut now.light, 10.0..=200.0, true);
        },
        facts: |now, _| {
            // The formula of Einstein from 1915.
            let turn = 6.0 * PI / (now.light * now.light * (1.0 - ECCENTRICITY * ECCENTRICITY));
            let turn = if now.relativity { turn } else { 0.0 };
            vec![(
                "Should turn by",
                format!("{:.2}° a round", turn.to_degrees()),
            )]
        },
        ..Preset::PLAIN
    },
    Preset {
        start: planets,
        camera: [0.7, 5.5],
        zoom: [0.000_2, 400.0],
        follow: true,
        units: Units {
            name: "Date",
            length: AU,
            time: DAY,
            date: true,
        },
        pace: "Days a second",
        speed: 20.0,
        trail: 130,
        light: Some(|_| LIGHT),
        controls: choose_relativity,
        ..Preset::PLAIN
    },
    Preset {
        start: passing_star,
        camera: [0.6, 110.0],
        zoom: [1.0, 1000.0],
        follow: true,
        units: Units {
            name: "Years",
            length: AU,
            time: YEAR,
            date: false,
        },
        pace: "Years a second",
        speed: 10.0,
        trail: 300,
        random: true,
        controls: |now, ui| {
            labeled_slider(ui, "Mass in suns", &mut now.mass, 0.1..=3.0, false);
            labeled_slider(ui, "Closest, in AU", &mut now.distance, 1.0..=60.0, true);
        },
        facts: |_, bodies| {
            let away = |i: usize| (bodies[i].place - bodies[0].place).length() / AU;
            let lost = (2..bodies.len()).filter(|&i| !bound(bodies, i)).count();
            vec![
                ("The star is at", format!("{:.1} AU", away(1))),
                ("Planets lost", lost.to_string()),
            ]
        },
        ..Preset::PLAIN
    },
    Preset {
        start: tilted_triple,
        camera: [0.35, 16.0],
        zoom: [1.0, 100.0],
        frame: Frame::Around(0),
        speed: 20.0,
        trail: 250,
        controls: |now, ui| {
            labeled_slider(ui, "Tilt in degrees", &mut now.tilt, 0.0..=88.0, false);
        },
        facts: |_, bodies| {
            let orbit = Elements::of::<D3>(
                bodies[1].place - bodies[0].place,
                bodies[1].velocity - bodies[0].velocity,
                bodies[0].mass + bodies[1].mass,
            );
            let tilt = orbit.inclination.to_degrees();
            vec![
                ("Eccentricity", format!("{:.3}", orbit.eccentricity)),
                ("Tilt", format!("{tilt:.1}°")),
            ]
        },
        ..Preset::PLAIN
    },
    Preset {
        start: trojans,
        camera: [1.5, 4.0],
        zoom: [0.3, 20.0],
        frame: Frame::Turning,
        units: Units {
            name: "Jupiter's years",
            time: TAU,
            ..Units::NONE
        },
        pace: "Rounds a second",
        speed: 1.5,
        trail: 60,
        random: true,
        controls: |now, ui| {
            labeled_slider(ui, "Asteroids", &mut now.count, 10..=400, true);
        },
        ..Preset::PLAIN
    },
];

/// Whether a body goes around the first one, instead of leaving it.
fn bound(bodies: &[Body<D3>], i: usize) -> bool {
    let away = (bodies[i].place - bodies[0].place).length();
    let speed = (bodies[i].velocity - bodies[0].velocity).length_squared();
    0.5 * speed < (bodies[0].mass + bodies[i].mass) / away
}

const WHITE: [f32; 3] = [1.0, 0.93, 0.8];

fn look(name: &'static str, colour: [f32; 3], smallest: f32) -> Look {
    Look {
        name,
        colour,
        radius: 0.0,
        smallest,
    }
}

fn three_bodies(now: &Choices) -> Start {
    let colours = distinct(3);
    Start {
        orbits: Orbits::new(1.0, &THREE_BODIES[now.orbit].bodies()),
        looks: colours.into_iter().map(|c| look("", c, 6.0)).collect(),
    }
}

/// Masses of 3, 4 and 5 that rest at the corners of a triangle whose sides are as long (Burrau
/// 1913), or somewhere else.
fn pythagorean(now: &Choices) -> Start {
    let mut corners = [[1.0, 3.0], [-2.0, -1.0], [1.0, -1.0]];
    if now.seed != 1 {
        let mut rng = Rng::new(u64::from(now.seed), 3);
        corners = corners.map(|_| [0; 2].map(|_| f64::from(rng.next_f32()) * 5.0 - 2.5));
    }
    let bodies: Vec<Body<D3>> = corners
        .iter()
        .zip([3.0, 4.0, 5.0])
        .map(|(&[x, y], mass)| Body {
            mass,
            place: DVec3::new(x, y, 0.0),
            velocity: DVec3::ZERO,
        })
        .collect();
    let sizes = [5.0, 6.0, 7.0];
    let looks = distinct(3).into_iter().zip(sizes);
    Start {
        orbits: Orbits::new(1.0, &bodies),
        looks: looks.map(|(c, size)| look("", c, size)).collect(),
    }
}

const ECCENTRICITY: f64 = 0.6;

fn relativity(now: &Choices) -> Start {
    let sun = Body {
        mass: 1.0,
        ..Body::default()
    };
    let planet = Elements {
        semi_major: 1.0,
        eccentricity: ECCENTRICITY,
        ..Elements::default()
    };
    let planet = Body {
        mass: 1e-6,
        ..planet.body(1.0 + 1e-6)
    };
    let mut orbits = Orbits::new(1.0, &[sun, planet]);
    if now.relativity {
        orbits = orbits.with_relativity(now.light);
    }
    Start {
        orbits,
        looks: vec![look("", WHITE, 9.0), look("", [0.35, 0.6, 1.0], 5.0)],
    }
}

/// How the planets look, by name, with their radius in km.
fn planet(name: &'static str) -> Look {
    let (radius, colour, smallest) = match name {
        "Sun" => (696_000.0, WHITE, 8.0),
        "Mercury" => (2_439.7, [0.55, 0.5, 0.45], 3.0),
        "Venus" => (6_051.8, [0.95, 0.75, 0.4], 4.0),
        "Earth" => (6_371.0, [0.25, 0.5, 1.0], 4.0),
        "Moon" => (1_737.4, [0.6, 0.6, 0.62], 2.0),
        "Mars" => (3_389.5, [1.0, 0.35, 0.18], 3.5),
        "Jupiter" => (69_911.0, [0.9, 0.62, 0.4], 6.0),
        "Saturn" => (58_232.0, [0.95, 0.8, 0.5], 5.5),
        "Uranus" => (25_362.0, [0.45, 0.85, 0.9], 5.0),
        "Neptune" => (24_622.0, [0.25, 0.4, 1.0], 5.0),
        _ => (1_188.3, [0.7, 0.6, 0.55], 2.5),
    };
    Look {
        name,
        colour,
        radius: (radius / AU) as f32,
        smallest,
    }
}

fn planets(now: &Choices) -> Start {
    let (names, bodies): (Vec<_>, Vec<_>) = solar_system().into_iter().unzip();
    let mut orbits = Orbits::new(1.0, &bodies);
    if now.relativity {
        orbits = orbits.with_relativity(LIGHT);
    }
    Start {
        orbits,
        looks: names.into_iter().map(planet).collect(),
    }
}

/// A star comes from 100 astronomical units away, from a random side, and would be 3 km/s fast far
/// away from the Sun.
fn passing_star(now: &Choices) -> Start {
    const FROM: f64 = 100.0 * AU;
    const SPEED: f64 = 3.0;
    let mut looks = vec![planet("Sun")];
    let mut bodies = vec![];
    // The inner planets go around so fast that there is nothing to see.
    let fast = ["Mercury", "Venus", "Moon", "Pluto"];
    for (name, body) in solar_system() {
        if !fast.contains(&name) {
            bodies.push(body);
            if name != "Sun" {
                looks.push(planet(name));
            }
        }
    }
    let sun = bodies[0];
    let mass = sun.mass * now.mass;
    let pull = sun.mass + mass;
    let semi_major = -pull / (SPEED * SPEED);
    let eccentricity = 1.0 - now.distance * AU / semi_major;
    // The angle for the distance that it starts at, before it has been closest.
    let cosh = (1.0 - FROM / semi_major) / eccentricity;
    let angle = libm::acosh(cosh.max(1.0));
    let mut rng = Rng::new(u64::from(now.seed), 3);
    let mut random = || f64::from(rng.next_f32());
    let star: Body<D3> = Elements {
        semi_major,
        eccentricity,
        inclination: libm::acos(1.0 - 2.0 * random()),
        node: random() * TAU,
        periapsis: random() * TAU,
        mean_anomaly: angle - eccentricity * libm::sinh(angle),
    }
    .body(pull);
    bodies.insert(
        1,
        Body {
            mass,
            place: sun.place + star.place,
            velocity: sun.velocity + star.velocity,
        },
    );
    looks.insert(
        1,
        Look {
            name: "Star",
            colour: [1.0, 0.35, 0.2],
            ..planet("Sun")
        },
    );
    Start {
        orbits: Orbits::new(1.0, &bodies),
        looks,
    }
}

/// A planet around a star, and a second star far outside on another plane. The planet's orbit gets
/// long and thin and round again, while its tilt goes down and up (von Zeipel 1910, Lidov 1962 and
/// Kozai 1962).
fn tilted_triple(now: &Choices) -> Start {
    let star = Body {
        mass: 1.0,
        ..Body::default()
    };
    let planet = Elements {
        semi_major: 1.0,
        eccentricity: 0.02,
        inclination: now.tilt.to_radians(),
        ..Elements::default()
    };
    let other = Elements {
        semi_major: 5.0,
        ..Elements::default()
    };
    let planet = Body {
        mass: 1e-3,
        ..planet.body(1.001)
    };
    let other = Body {
        mass: 0.8,
        ..other.body(1.801)
    };
    Start {
        orbits: Orbits::new(1.0, &[star, planet, other]),
        looks: vec![
            look("", WHITE, 8.0),
            look("", [0.35, 0.6, 1.0], 4.5),
            look("", [1.0, 0.35, 0.2], 7.0),
        ],
    }
}

/// Asteroids 60 degrees ahead of Jupiter and behind it, and some that go back and forth between
/// both places, all without mass.
fn trojans(now: &Choices) -> Start {
    const JUPITER: f64 = 9.548e-4;
    let sun = Body {
        mass: 1.0,
        ..Body::default()
    };
    let jupiter = Elements {
        semi_major: 1.0,
        ..Elements::default()
    };
    let mut bodies = vec![
        sun,
        Body {
            mass: JUPITER,
            ..jupiter.body(1.0 + JUPITER)
        },
    ];
    let mut looks = vec![
        look("Sun", WHITE, 8.0),
        look("Jupiter", [0.9, 0.62, 0.4], 6.0),
    ];
    let mut rng = Rng::new(u64::from(now.seed), 3);
    let mut random = |from: f64, to: f64| from + f64::from(rng.next_f32()) * (to - from);
    let colours = distinct(3);
    for i in 0..now.count as usize {
        // Four in ten are ahead, as many behind, and the rest goes back and forth.
        let (group, angle, spread) = match i % 5 {
            0 | 1 => (0, 60.0, 18.0),
            2 | 3 => (1, -60.0, 18.0),
            _ => (2, 180.0, 12.0),
        };
        let size = if group == 2 { 0.004 } else { 0.006 };
        let asteroid = Elements {
            semi_major: 1.0 + random(-size, size),
            eccentricity: random(0.0, 0.02),
            inclination: random(0.0, 0.06),
            node: random(0.0, TAU),
            ..Elements::default()
        };
        // The angle along the orbit, from Jupiter.
        let place = (angle + random(-spread, spread)).to_radians();
        let mean_anomaly = random(0.0, TAU);
        bodies.push(
            Elements {
                periapsis: place - asteroid.node - mean_anomaly,
                mean_anomaly,
                ..asteroid
            }
            .body(1.0),
        );
        looks.push(look("", colours[group], 1.8));
    }
    Start {
        orbits: Orbits::new(1.0, &bodies),
        looks,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates_are_right() {
        // Days since 1 January 2000 at noon.
        for (days, expected) in [
            (0.0, [2000, 1, 1]),
            (0.6, [2000, 1, 2]),
            (59.0, [2000, 2, 29]),
            (60.0, [2000, 3, 1]),
            (365.0, [2000, 12, 31]),
            (366.0, [2001, 1, 1]),
            (3652.0, [2009, 12, 31]),
            (3653.0, [2010, 1, 1]),
            (36_525.0, [2100, 1, 1]),
            (36_583.0, [2100, 2, 28]),
            (36_584.0, [2100, 3, 1]),
            (-1.0, [1999, 12, 31]),
            (-36_524.0, [1900, 1, 1]),
        ] {
            assert_eq!(date(days), expected, "{days}");
        }
    }

    #[test]
    fn jupiter_stays_to_the_right() {
        let bodies = [
            Body::default(),
            Body {
                place: DVec3::new(0.0, 2.0, 0.0),
                velocity: DVec3::new(-3.0, 0.0, 0.0),
                ..Body::default()
            },
            Body {
                place: DVec3::new(-2.0, 0.0, 1.0),
                velocity: DVec3::new(0.0, -3.0, 0.5),
                ..Body::default()
            },
        ];
        let see = |i| Frame::Turning.see(&bodies, i);
        assert_eq!(see(1), (DVec3::new(2.0, 0.0, 0.0), DVec3::ZERO));
        // As fast as Jupiter and as far away, a quarter turn ahead.
        assert_eq!(see(2), (DVec3::new(0.0, 2.0, 1.0), DVec3::Z * 0.5));
    }
}
