//! Where the bodies are at a moment.

use std::sync::LazyLock;

use ferron_core::D3;
use ferron_core::glam::DVec3;
use ferron_gravity::{Body, Orbits, OrbitsError, solar_system};

use super::bodies::BODIES;
use super::dates::{DAY, Moment};
use super::moons::moons;
use crate::solar::{
    BODY_EARTH, BODY_EUROPA, BODY_IO, BODY_JUPITER, BODY_MARS, BODY_MERCURY, BODY_MOON,
    BODY_NEPTUNE, BODY_SATURN, BODY_SUN, BODY_URANUS, BODY_VENUS, C_KM_S, PULLS,
};

/// Where a body is, in km, and how fast it moves, in km/s.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Place {
    /// Seen from the middle of all masses.
    pub at: DVec3,
    /// Velocity.
    pub velocity: DVec3,
}

impl Place {
    /// Where it was or will be a few minutes later. That's all that light needs between the bodies
    /// of an eclipse.
    pub fn after(&self, seconds: f64) -> DVec3 {
        self.at + self.velocity * seconds
    }
}

/// Which body each of those in `solar_system()` is. Pluto comes last and isn't shown.
const ORDER: [usize; 10] = [
    BODY_SUN,
    BODY_MERCURY,
    BODY_VENUS,
    BODY_EARTH,
    BODY_MOON,
    BODY_MARS,
    BODY_JUPITER,
    BODY_SATURN,
    BODY_URANUS,
    BODY_NEPTUNE,
];

/// NASA's places and velocities at a time.
struct Start {
    time: f64,
    bodies: Vec<[DVec3; 2]>,
}

/// One start every four years from 1900 to 2100, in order.
static STARTS: LazyLock<Vec<Start>> = LazyLock::new(|| {
    let mut starts: Vec<Start> = Vec::new();
    for line in include_str!("starts.txt").lines() {
        if line.starts_with('#') {
            continue;
        }
        let numbers: Vec<f64> = line
            .split(' ')
            .map(|number| number.parse().expect("the file has numbers here"))
            .collect();
        match (&numbers[..], starts.last_mut()) {
            ([days], _) => starts.push(Start {
                time: days * DAY,
                bodies: Vec::new(),
            }),
            (&[x, y, z, u, v, w], Some(start)) => start
                .bodies
                .push([DVec3::new(x, y, z), DVec3::new(u, v, w)]),
            _ => {}
        }
    }
    starts
});

/// Follows the solar system through the years.
///
/// The planets follow each other's gravity with relativity, from the closest of the places that
/// NASA has for them every four years. The Sun, the Earth and the planets stay within 2 km of
/// NASA's places from 1900 to 2100, seen from the middle of all masses. Jupiter is within 250 km,
/// because two of its large moons are missing. The Moon, Io and Europa come from series, which are
/// within 8, 80 and 650 km, seen from their planet.
#[derive(Clone)]
pub struct Almanac {
    orbits: Orbits<D3>,
    /// When the orbits started, whose time counts from there.
    began: f64,
    moment: f64,
}

impl Default for Almanac {
    fn default() -> Self {
        Self::new()
    }
}

/// The bodies that pull each other, from one of the starts.
fn begin(start: &Start) -> Orbits<D3> {
    let bodies: Vec<_> = solar_system()
        .iter()
        .zip(&start.bodies)
        .map(|((_, body), &[place, velocity])| Body {
            place,
            velocity,
            ..*body
        })
        .collect();
    Orbits::new(1.0, &bodies).with_relativity(C_KM_S)
}

impl Almanac {
    /// Start at the beginning of 2000.
    pub fn new() -> Self {
        let first = STARTS
            .iter()
            .min_by(|a, b| a.time.abs().total_cmp(&b.time.abs()))
            .expect("the file has starts");
        Self {
            orbits: begin(first),
            began: first.time,
            moment: first.time,
        }
    }

    /// The moment it is at.
    pub fn moment(&self) -> Moment {
        Moment(self.moment)
    }

    /// Go to another moment, back or ahead. It is never more than two years from a start, which
    /// takes about a tenth of a second.
    ///
    /// # Errors
    ///
    /// If two bodies collide, which they don't in these centuries.
    pub fn go_to(&mut self, moment: Moment) -> Result<(), OrbitsError> {
        let away = |time: f64| (time - moment.0).abs();
        let closest = STARTS
            .iter()
            .min_by(|a, b| away(a.time).total_cmp(&away(b.time)))
            .expect("the file has starts");
        if away(closest.time) < away(self.moment) {
            self.orbits = begin(closest);
            self.began = closest.time;
        }
        self.orbits.advance_to(moment.0 - self.began)?;
        self.moment = moment.0;
        Ok(())
    }

    /// Where the bodies are, in the order of the `solar::BODY_*` constants.
    pub fn places(&self) -> [Place; BODIES] {
        self.places_before(0.0)
    }

    /// Where the bodies were some seconds before, up to a few hours. That's what one sees of them
    /// from far away.
    pub fn places_before(&self, seconds: f64) -> [Place; BODIES] {
        let bodies = self.orbits.bodies();
        let mut places = [Place::default(); BODIES];
        let sun = bodies[0].place;
        for (index, body) in ORDER.into_iter().zip(&bodies) {
            // A bend towards the Sun is all that matters in that time.
            let away = sun - body.place;
            let square = away.length_squared();
            let pull = if square > 0.0 {
                away * (PULLS[BODY_SUN] / (square * libm::sqrt(square)))
            } else {
                DVec3::ZERO
            };
            places[index] = Place {
                at: body.place - body.velocity * seconds + 0.5 * seconds * seconds * pull,
                velocity: body.velocity - pull * seconds,
            };
        }
        let [moon, io, europa] = moons(self.moment - seconds);
        // The Earth and the Moon go around the middle of their masses, and gravity knows well
        // where that is.
        let share = PULLS[BODY_MOON] / (PULLS[BODY_EARTH] + PULLS[BODY_MOON]);
        let [earth, luna] = [places[BODY_EARTH], places[BODY_MOON]];
        let middle = Place {
            at: earth.at + (luna.at - earth.at) * share,
            velocity: earth.velocity + (luna.velocity - earth.velocity) * share,
        };
        let beside = |place: Place, (at, velocity): (DVec3, DVec3), part: f64| Place {
            at: place.at + at * part,
            velocity: place.velocity + velocity * part,
        };
        places[BODY_EARTH] = beside(middle, moon, -share);
        places[BODY_MOON] = beside(middle, moon, 1.0 - share);
        // Gravity has Jupiter and its moons as one body. Ganymede and Callisto, which aren't here,
        // keep it up to 200 km away from where this puts it.
        let whole = PULLS[BODY_JUPITER] + PULLS[BODY_IO] + PULLS[BODY_EUROPA];
        let mut jupiter = places[BODY_JUPITER];
        jupiter = beside(jupiter, io, -PULLS[BODY_IO] / whole);
        jupiter = beside(jupiter, europa, -PULLS[BODY_EUROPA] / whole);
        places[BODY_JUPITER] = jupiter;
        places[BODY_IO] = beside(jupiter, io, 1.0);
        places[BODY_EUROPA] = beside(jupiter, europa, 1.0);
        places
    }
}

/// How long light takes for a distance in km, in seconds.
pub fn light_time(distance: f64) -> f64 {
    distance / C_KM_S
}

/// The bodies over some hours or days, for questions that need many moments. In between it bends
/// the paths through places and velocities, which is exact to a millimetre for steps of ten
/// minutes.
pub struct Stretch {
    from: f64,
    step: f64,
    samples: Vec<[Place; BODIES]>,
}

impl Stretch {
    /// Follow the bodies between two moments, with `steps` steps. The almanac is at the end then.
    ///
    /// # Errors
    ///
    /// As [`Almanac::go_to`].
    pub fn new(
        almanac: &mut Almanac,
        from: Moment,
        to: Moment,
        steps: u32,
    ) -> Result<Self, OrbitsError> {
        let step = (to.0 - from.0) / f64::from(steps.max(1));
        let samples = (0..=steps.max(1))
            .map(|i| {
                almanac.go_to(Moment(from.0 + step * f64::from(i)))?;
                Ok(almanac.places())
            })
            .collect::<Result<_, OrbitsError>>()?;
        Ok(Self {
            from: from.0,
            step,
            samples,
        })
    }

    /// Where the bodies are. Moments outside of the stretch are less exact the further away they
    /// are.
    pub fn at(&self, moment: Moment) -> [Place; BODIES] {
        let steps = (moment.0 - self.from) / self.step;
        let last = self.samples.len() - 2;
        let first = (0..last).take_while(|i| steps >= (i + 1) as f64).count();
        let part = steps - first as f64;
        let [start, end] = [&self.samples[first], &self.samples[first + 1]];
        std::array::from_fn(|body| {
            let (a, b) = (start[body], end[body]);
            let way = b.at - a.at;
            let (u, v) = (a.velocity * self.step, b.velocity * self.step);
            let (second, third) = (3.0 * way - 2.0 * u - v, u + v - 2.0 * way);
            Place {
                at: a.at + part * (u + part * (second + part * third)),
                velocity: (u + part * (2.0 * second + part * 3.0 * third)) / self.step,
            }
        })
    }
}

/// Where a body was when the light left it that reaches a point at the moment of `places`. That is
/// where one sees it from there.
pub fn seen_from(place: &Place, point: DVec3) -> DVec3 {
    let mut delay = 0.0;
    for _ in 0..4 {
        delay = light_time(place.after(-delay).distance(point));
    }
    place.after(-delay)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::volume::bodies::NAMES;

    /// Against the places in NASA's Horizons system.
    #[test]
    fn bodies_are_where_nasa_has_them() {
        let known: Vec<(usize, f64, DVec3)> = include_str!("places-check.txt")
            .lines()
            .filter(|line| !line.starts_with('#'))
            .map(|line| {
                let row: Vec<f64> = line
                    .split(' ')
                    .map(|word| word.parse().expect("a number"))
                    .collect();
                (
                    row[0] as usize,
                    row[1] * DAY,
                    DVec3::new(row[2], row[3], row[4]),
                )
            })
            .collect();
        // Back and ahead from 2000, at the same time.
        std::thread::scope(|scope| {
            for side in [-1.0, 1.0] {
                let known = &known;
                scope.spawn(move || follow(known, side));
            }
        });
    }

    fn follow(known: &[(usize, f64, DVec3)], side: f64) {
        let mut times: Vec<f64> = known.iter().map(|row| row.1).collect();
        times.retain(|time| time * side > 0.0);
        times.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
        times.dedup();
        let mut almanac = Almanac::new();
        for time in times {
            almanac.go_to(Moment(time)).expect("no collision");
            let places = almanac.places();
            let years = time / DAY / 365.25;
            let mut line = format!("{:7.1}", 2000.0 + years);
            for (body, _, place) in known.iter().filter(|row| row.1 == time) {
                let off = places[*body].at.distance(*place);
                line += &format!(" {} {off:.0}", NAMES[*body]);
                let most = match *body {
                    BODY_JUPITER | BODY_IO | BODY_EUROPA => 900.0,
                    _ => 6.0,
                };
                assert!(off < most, "{} is {off} km off in {years}", NAMES[*body]);
            }
            println!("{line} km off");
        }
    }

    /// Four hours, as from Neptune.
    #[test]
    fn it_knows_where_things_were_before() {
        let mut almanac = Almanac::new();
        almanac.go_to(Moment(5.0e8)).expect("no collision");
        let before = almanac.places_before(14_400.0);
        almanac.go_to(Moment(5.0e8 - 14_400.0)).expect("ok");
        for (body, (a, b)) in before.iter().zip(almanac.places()).enumerate() {
            let off = a.at.distance(b.at);
            // The Earth and the Moon bend each other's way too, but the middle of them doesn't.
            assert!(off < 20.0, "{} {off}", NAMES[body]);
        }
    }

    #[test]
    fn stretches_follow_the_bodies() {
        let mut almanac = Almanac::new();
        let stretch =
            Stretch::new(&mut almanac, Moment(1000.0), Moment(1000.0 + 0.5 * DAY), 72).expect("ok");
        let mut other = Almanac::new();
        for time in [1000.0, 1299.0, 20_011.0, 44_200.0] {
            other.go_to(Moment(time)).expect("ok");
            for (body, (a, b)) in stretch
                .at(Moment(time))
                .iter()
                .zip(other.places())
                .enumerate()
            {
                let (off, speed) = (a.at.distance(b.at), a.velocity.distance(b.velocity));
                assert!(off < 1e-2 && speed < 1e-4, "{}: {off} km", NAMES[body]);
            }
        }
    }
}
