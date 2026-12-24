//! What there is to see from a place at a moment, computed in `f64` before the graphics card
//! draws it.
//!
//! One sees every body where it was when its light left, and turned as it was then. The light on
//! it left the Sun before that, and passed whatever throws a shadow on it in between.

use std::f64::consts::PI;

use ferron_core::glam::{DMat3, DVec3};

use super::almanac::{Almanac, Place, light_time, seen_from};
use super::bodies::{BODIES, RADII, turn_of};
use super::camera::Camera;
use super::dates::Moment;
use crate::solar::{
    AU_KM, BODY_EARTH, BODY_EUROPA, BODY_IO, BODY_JUPITER, BODY_MERCURY, BODY_MOON, BODY_SUN,
    C_KM_S,
};

/// How bright the bodies are when the Sun is right behind the one who looks, against a white disc
/// of their size: the geometric albedo (NASA's planetary fact sheets; Io and Europa from Allen's
/// Astrophysical Quantities).
pub const ALBEDO: [f64; BODIES] = [
    0.0, 0.142, 0.689, 0.434, 0.12, 0.170, 0.538, 0.62, 0.68, 0.499, 0.488, 0.442,
];

/// Inner and outer edge of Saturn's rings in km.
pub const RINGS: [f64; 2] = [74_400.0, 140_600.0];

/// Most things that throw a shadow on a body at the same time.
pub const MOST_BLOCKERS: usize = 3;

/// Something between a body and the Sun.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Blocker {
    /// Which body it is.
    pub body: usize,
    /// Where it was when the light passed it that then reached the middle of the lit body, from
    /// there, in km.
    pub at: DVec3,
    /// How far it moves while light covers a distance, as a part of that. Points of the lit body
    /// that are closer to it see it a little later.
    pub drift: DVec3,
}

impl Blocker {
    /// Where it is for the light that reaches a point of the lit body, from its middle.
    pub fn at_point(&self, point: DVec3) -> DVec3 {
        self.at + self.drift * point.dot(self.at.normalize())
    }
}

/// A body as one sees it.
#[derive(Debug, Clone, PartialEq)]
pub struct Seen {
    /// Where its middle appears, from the camera, in km.
    pub away: DVec3,
    /// How it was turned, see [`turn_of`].
    pub turn: DMat3,
    /// Where the Sun was when the light left it that arrived there, from the middle of the body.
    pub sun: DVec3,
    /// What stands between it and the Sun. Saturn's rings and the Earth's air come on top.
    pub blockers: Vec<Blocker>,
    /// Light from the closest other body, such as the Earth's on the Moon: from where, and how
    /// strong it is against sunlight.
    pub glow: Option<(usize, DVec3, f64)>,
}

/// Everything one sees at a moment.
#[derive(Debug, Clone, PartialEq)]
pub struct View {
    /// From where.
    pub camera: Camera,
    /// When.
    pub moment: Moment,
    /// The bodies, in the order of the `solar::BODY_*` constants.
    pub bodies: [Seen; BODIES],
    /// How much of the Sun's light comes to the camera past everything else, from 0 to 1.
    pub sunlight: f64,
}

impl View {
    /// Look at the bodies from a camera. The almanac has to be at the moment.
    ///
    /// The camera rests against the Sun. One that moves with the Earth sees everything up to 20
    /// seconds of arc further ahead, all by the same angle.
    pub fn new(almanac: &Almanac, camera: Camera) -> Self {
        let now = almanac.places();
        let moment = almanac.moment();
        let bodies = std::array::from_fn(|body| {
            // Light from the closest point of the surface. One who stands on it sees no delay.
            let time =
                |place: DVec3| light_time((place.distance(camera.place) - RADII[body][0]).max(0.0));
            // The distance was another one when the light left.
            let delay = time(now[body].after(-time(now[body].at)));
            look_at(body, &almanac.places_before(delay), camera.place)
                .turned(turn_of(body, Moment(moment.0 - delay)))
        });
        let mut view = Self {
            camera,
            moment,
            bodies,
            sunlight: 1.0,
        };
        view.sunlight = view.sun_seen();
        view
    }

    /// How large the disc of a body looks: its radius as an angle.
    pub fn size_of(&self, body: usize) -> f64 {
        let away = self.bodies[body].away.length();
        libm::asin((RADII[body][0] / away).min(1.0))
    }

    /// The angle at a body between the Sun and the camera: 0 when it is full, π when it is new.
    pub fn phase_of(&self, body: usize) -> f64 {
        let seen = &self.bodies[body];
        seen.sun.angle_between(-seen.away)
    }

    /// How much light of a body comes to the camera, against sunlight at the distance of the
    /// Earth. Shadows aren't in it.
    pub fn light_of(&self, body: usize) -> f64 {
        let seen = &self.bodies[body];
        let far = seen.away.length();
        if body == BODY_SUN {
            return (AU_KM / far) * (AU_KM / far);
        }
        let (size, sun) = (RADII[body][0] / far, AU_KM / seen.sun.length());
        ALBEDO[body] * phase_light(body, self.phase_of(body)) * size * size * sun * sun
    }

    /// How bright the surface of a body is where the Sun is overhead: 1 for a white one at the
    /// distance of the Earth, and for the Sun its own disc.
    pub fn brightness_of(&self, body: usize) -> f64 {
        let radius = RADII[body][0];
        if body == BODY_SUN {
            return (AU_KM / radius) * (AU_KM / radius);
        }
        let sun = AU_KM / self.bodies[body].sun.length();
        let edge = if is_bare(body) { 1.0 } else { 1.5 };
        edge * ALBEDO[body] * sun * sun
    }

    /// Brightness of a body in magnitudes. The Sun has -26.74 at the distance of the Earth.
    pub fn magnitude_of(&self, body: usize) -> f64 {
        -26.74 - 2.5 * libm::log10(self.light_of(body).max(1e-30))
    }

    fn sun_seen(&self) -> f64 {
        let sun = self.bodies[BODY_SUN].away;
        let size = self.size_of(BODY_SUN);
        (1..BODIES)
            .map(|body| {
                let away = self.bodies[body].away;
                if away.dot(sun) <= 0.0 && away.length() > 1.01 * RADII[body][0] {
                    return 1.0;
                }
                1.0 - covered(away.angle_between(sun) / size, self.size_of(body) / size)
            })
            .product()
    }
}

impl Seen {
    fn turned(mut self, turn: DMat3) -> Self {
        self.turn = turn;
        self
    }
}

/// A body as it is seen from a point, with all bodies where they were when its light left.
fn look_at(body: usize, places: &[Place; BODIES], camera: DVec3) -> Seen {
    let here = places[body].at;
    let sun = seen_from(&places[BODY_SUN], here) - here;
    let mut blockers = Vec::new();
    let mut glow: Option<(usize, DVec3, f64)> = None;
    if body != BODY_SUN {
        for other in (1..BODIES).filter(|other| *other != body) {
            let at = seen_from(&places[other], here) - here;
            let distance = at.length();
            let along = at.dot(sun.normalize());
            // The half shadow gets wider by the size of the Sun behind the other body.
            let wide =
                RADII[other][0] + along * (RADII[BODY_SUN][0] + RADII[other][0]) / sun.length();
            let miss = libm::sqrt((distance * distance - along * along).max(0.0));
            // The rings of Saturn are in the shadows of its moons too, but none of those is here.
            if along > 0.0 && miss < wide + RADII[body][0] && blockers.len() < MOST_BLOCKERS {
                blockers.push(Blocker {
                    body: other,
                    at,
                    drift: places[other].velocity / C_KM_S,
                });
            }
            // The Sun lights the other body from a side, and we see it from here.
            let size = RADII[other][0] / distance;
            let light =
                ALBEDO[other] * phase_light(other, (sun - at).angle_between(-at)) * size * size;
            if light > 1e-8 && glow.is_none_or(|(_, _, before)| light > before) {
                glow = Some((other, at, light));
            }
        }
    }
    Seen {
        away: here - camera,
        turn: DMat3::IDENTITY,
        sun,
        blockers,
        glow,
    }
}

/// If the surface of a body is bare ground, which throws light back in another way than clouds.
pub(crate) fn is_bare(body: usize) -> bool {
    matches!(body, BODY_MERCURY | BODY_MOON | BODY_IO | BODY_EUROPA)
}

/// How much light a whole body sends to the side, at an angle between the Sun and the one who
/// looks: 1 when it is full.
pub fn phase_light(body: usize, angle: f64) -> f64 {
    let degrees = angle.to_degrees();
    match body {
        // Allen's Astrophysical Quantities. Beyond 150° it is a guess.
        BODY_MOON => {
            let fourth = degrees * degrees * degrees * degrees;
            magnitudes(0.026 * degrees + 4e-9 * fourth)
        }
        // Mallama and Hilton 2018.
        BODY_MERCURY => magnitudes(polynomial(
            degrees.min(170.0),
            &[
                0.0, 6.617e-2, -1.867e-3, 4.103e-5, -4.583e-7, 2.643e-9, -7.012e-12, 6.592e-15,
            ],
        )),
        BODY_IO | BODY_EUROPA => bare_phase(angle),
        // A matte ball.
        _ => (libm::sin(angle) + (PI - angle) * libm::cos(angle)) / PI,
    }
}

fn magnitudes(darker: f64) -> f64 {
    libm::pow(10.0, -0.4 * darker)
}

fn polynomial(x: f64, factors: &[f64]) -> f64 {
    factors
        .iter()
        .rev()
        .fold(0.0, |sum, factor| sum * x + factor)
}

/// How much of the light of bare ground follows the law of Lommel and Seeliger. The rest is matte
/// (McEwen 1991, "Photometric functions for photoclinometry and other applications", as fitted to
/// the Moon in 1996).
pub(crate) fn bare_part(angle: f64) -> f64 {
    let degrees = angle.to_degrees();
    polynomial(degrees.min(140.0), &[1.0, -0.019, 2.42e-4, -1.46e-6]).max(0.0)
}

/// The light of a whole ball of bare ground, by the angle at which one looks.
pub(crate) fn bare_phase(angle: f64) -> f64 {
    let part = bare_part(angle);
    let half = angle.min(PI - 1e-6);
    // Lommel and Seeliger's law for a whole ball, and Lambert's.
    let seeliger = if half < 1e-6 {
        1.0
    } else {
        let (sin, cos) = libm::sincos(0.5 * half);
        1.0 + sin * sin / cos * libm::log(libm::tan(0.25 * half))
    };
    let matte = (libm::sin(half) + (PI - half) * libm::cos(half)) / PI;
    // A matte ball that is as bright straight on sends 2/3 of the light of a flat disc.
    part * seeliger + (1.0 - part) * matte * 2.0 / 3.0
}

/// How much of the Sun's light a disc in front of it takes. The Sun gets darker towards its edge.
/// `apart` is the distance between the middles and `size` the radius of the other disc, both as
/// parts of the Sun's radius.
pub fn covered(apart: f64, size: f64) -> f64 {
    if apart >= 1.0 + size {
        return 0.0;
    }
    if size >= 1.0 + apart {
        return 1.0;
    }
    if size < 0.2 {
        // A planet in front of the Sun would fall between the rings.
        let power = super::air::LIMB[1];
        let height = (1.0 - apart * apart).max(size * size);
        return size * size * (0.5 * power + 1.0) * libm::pow(height, 0.5 * power);
    }
    limb_rings::<64>()
        .iter()
        .map(|(radius, light)| light[1] * ring_covered(*radius, apart, size))
        .sum()
}

/// How much of a thin ring is behind a disc.
fn ring_covered(radius: f64, apart: f64, size: f64) -> f64 {
    if size >= apart + radius {
        return 1.0;
    }
    if size <= (apart - radius).abs() {
        return 0.0;
    }
    let cos = (radius * radius + (apart - size) * (apart + size)) / (2.0 * radius * apart);
    libm::acos(cos.clamp(-1.0, 1.0)) / PI
}

/// The Sun's disc as rings: their radii, and their part of its light in red, green and blue.
pub(crate) fn limb_rings<const N: usize>() -> [(f64, [f64; 3]); N] {
    // Even steps of the light of a disc, a little finer at the edge.
    let mut rings: [(f64, [f64; 3]); N] = std::array::from_fn(|i| {
        let from = i as f64 / N as f64;
        let to = (i + 1) as f64 / N as f64;
        let edge = |part: f64| libm::sqrt(1.0 - (1.0 - part) * (1.0 - part));
        let (a, b) = (edge(from), edge(to));
        let radius = libm::sqrt(0.5 * (a * a + b * b));
        // The light between two edges, for the power law.
        let light = super::air::LIMB.map(|power| {
            let up_to =
                |radius: f64| 1.0 - libm::pow((1.0 - radius * radius).max(0.0), 0.5 * power + 1.0);
            up_to(b) - up_to(a)
        });
        (radius, light)
    });
    rings.sort_by(|a, b| a.0.total_cmp(&b.0));
    rings
}

/// The two that light each other enough to see it: the parent of a moon, or the moon of a parent.
pub(crate) fn glow_colour(body: usize) -> [f64; 3] {
    match body {
        // Blue air and white clouds (Goode and others 2001 measured B-V of the light).
        BODY_EARTH => [0.86, 1.0, 1.22],
        BODY_JUPITER => [1.12, 1.0, 0.78],
        _ => [1.05, 1.0, 0.88],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solar::{BODY_MARS, BODY_NEPTUNE, BODY_SATURN, BODY_URANUS, BODY_VENUS};
    use crate::volume::dates::Date;

    fn almanac_at(date: &str) -> Almanac {
        let mut almanac = Almanac::new();
        almanac
            .go_to(Moment::from(date.parse::<Date>().expect("a date")))
            .expect("no collision");
        almanac
    }

    /// From the middle of the Earth.
    fn from_the_earth(date: &str) -> View {
        let almanac = almanac_at(date);
        let camera = Camera::new(almanac.places()[BODY_EARTH].at, DVec3::X, DVec3::Z, 1.0);
        View::new(&almanac, camera)
    }

    /// Sizes and phases, against JPL Horizons from the middle of the Earth at 0h UT: the angular
    /// diameter in seconds of arc, the lit part in percent, and the magnitude of the planets.
    #[test]
    fn bodies_look_as_nasa_says() {
        for (date, body, diameter, lit, magnitude) in KNOWN {
            let view = from_the_earth(date);
            let name = crate::volume::bodies::NAMES[body];
            let ours = 2.0 * view.size_of(body).to_degrees() * 3600.0;
            let part = 50.0 * (1.0 + libm::cos(view.phase_of(body)));
            let bright = view.magnitude_of(body);
            println!(
                "{date} {name}: {ours:.3}\" ({diameter}), {part:.2} % lit ({lit}), \
                 {bright:.2} mag ({magnitude})"
            );
            assert!((ours / diameter - 1.0).abs() < 2e-3, "{name} {ours}");
            assert!(
                body == BODY_SUN || (part - lit).abs() < 0.03,
                "{name} {part}"
            );
        }
    }

    /// `(date, body, diameter, lit part, magnitude)`.
    const KNOWN: [(&str, usize, f64, f64, f64); 22] = [
        ("2017-09-04", BODY_SUN, 1902.322, 100.0, -26.724),
        ("2017-09-04", BODY_MERCURY, 9.256946, 12.95698, 1.727),
        ("2017-09-04", BODY_VENUS, 12.26916, 84.49565, -3.924),
        ("2017-09-04", BODY_MOON, 1820.703, 94.46609, -11.936),
        ("2017-09-04", BODY_MARS, 3.561082, 99.55838, 1.791),
        ("2017-09-04", BODY_JUPITER, 31.9576, 99.63145, -1.736),
        ("2017-09-04", BODY_IO, 0.818088, 99.63066, 6.222),
        ("2017-09-04", BODY_EUROPA, 0.698161, 99.63241, 6.38),
        ("2017-09-04", BODY_SATURN, 16.88212, 99.75536, 0.39),
        ("2017-09-04", BODY_URANUS, 3.669526, 99.96626, 5.77),
        ("2017-09-04", BODY_NEPTUNE, 2.359774, 99.99998, 7.689),
        ("2026-08-13", BODY_SUN, 1893.381, 100.0, -26.714),
        ("2026-08-13", BODY_MERCURY, 5.855849, 77.46206, -1.051),
        ("2026-08-13", BODY_VENUS, 23.69953, 49.9157, -4.407),
        ("2026-08-13", BODY_MOON, 1948.403, 0.10037, -4.337),
        ("2026-08-13", BODY_MARS, 4.814006, 92.91647, 1.252),
        ("2026-08-13", BODY_JUPITER, 31.37721, 99.96836, -1.785),
        ("2026-08-13", BODY_IO, 0.802708, 99.96845, 6.019),
        ("2026-08-13", BODY_EUROPA, 0.686296, 99.96841, 6.253),
        ("2026-08-13", BODY_SATURN, 18.83924, 99.8102, 0.571),
        ("2026-08-13", BODY_URANUS, 3.579777, 99.93664, 5.743),
        ("2026-08-13", BODY_NEPTUNE, 2.34351, 99.98621, 7.699),
    ];

    #[test]
    fn phases_start_full_and_end_dark() {
        for body in 1..BODIES {
            assert!((phase_light(body, 1e-9) - 1.0).abs() < 1e-3);
            let mut before = f64::INFINITY;
            for degree in 0..=170 {
                let light = phase_light(body, f64::from(degree).to_radians());
                assert!(light < before && light >= 0.0, "{body} {degree}");
                before = light;
            }
        }
        // The half Moon has less than a tenth of the light of the full Moon.
        let half = phase_light(BODY_MOON, PI / 2.0);
        assert!((0.07..0.1).contains(&half), "{half}");
    }

    #[test]
    fn discs_take_the_light_they_cover() {
        assert_eq!(covered(2.5, 1.4), 0.0);
        assert_eq!(covered(0.01, 1.05), 1.0);
        // A small disc in the middle takes more than its area, one at the edge less.
        let middle = covered(0.0, 0.1);
        let edge = covered(0.89, 0.1);
        assert!(middle > 0.0115 && middle < 0.0135, "{middle}");
        assert!(edge < 0.0090, "{edge}");
        // Against a sum over the points of the disc.
        for (apart, size) in [
            (0.75, 1.0),
            (1.2, 0.6),
            (0.4, 0.9),
            (30.0, 29.7),
            (0.02, 0.97),
        ] {
            let (mut taken, mut all) = (0.0, 0.0);
            for i in 0..400 {
                for j in 0..400 {
                    let [x, y] = [i, j].map(|i| (f64::from(i) + 0.5) / 200.0 - 1.0);
                    let height = 1.0 - x * x - y * y;
                    if height > 0.0 {
                        let light = libm::pow(height, 0.5 * super::super::air::LIMB[1]);
                        all += light;
                        if (x - apart) * (x - apart) + y * y < size * size {
                            taken += light;
                        }
                    }
                }
            }
            let ours = covered(apart, size);
            assert!((ours - taken / all).abs() < 2e-3, "{apart} {size}: {ours}");
        }
        let all: f64 = limb_rings::<16>().iter().map(|ring| ring.1[2]).sum();
        assert!((all - 1.0).abs() < 1e-12);
    }

    /// On 11 August 1999 at 11:00 the Moon stands between the Sun and the Earth.
    #[test]
    fn shadows_have_their_blockers() {
        let view = from_the_earth("1999-08-11T11:00");
        let earth = &view.bodies[BODY_EARTH];
        assert_eq!(earth.blockers.len(), 1);
        let moon = earth.blockers[0];
        assert_eq!(moon.body, BODY_MOON);
        // It is off the line to the Sun by half of the Earth's radius (gamma was 0.506).
        let along = earth.sun.normalize();
        let miss = (moon.at - along * moon.at.dot(along)).length() / RADII[BODY_EARTH][0];
        println!("the shadow passes the middle of the Earth at {miss:.4} radii");
        assert!((miss - 0.506).abs() < 0.01, "{miss}");
        // The Moon is new, so the Earth is full there.
        let (from, _, light) = view.bodies[BODY_MOON].glow.expect("light from the Earth");
        assert_eq!(from, BODY_EARTH);
        println!("the Earth gives the Moon {light:.2e} of the Sun's light");
        assert!((0.8e-4..1.4e-4).contains(&light), "{light}");
    }
}
