//! Eclipses: when they are, where the shadow falls, and what one sees from the ground.
//!
//! Everything follows from where the three bodies are. Light needs time: the shadow on the ground
//! was thrown by the Moon 1.3 seconds before, when it was 1.3 km further back in its orbit around
//! the Earth and 38 km around the Sun, with light that had left the Sun 8.3 minutes before that.
//!
//! The Moon is a smooth ball here. Its mountains and valleys change the times of a total eclipse
//! by a few seconds.

use ferron_core::glam::{DMat3, DVec3};
use ferron_gravity::OrbitsError;

use super::almanac::{Almanac, Place, Stretch, light_time, seen_from};
use super::bodies::{BODIES, RADII, on_map, on_surface, turn_of};
use super::dates::Moment;
use crate::solar::{BODY_EARTH, BODY_MOON, BODY_SUN};

/// What gets dark.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Of {
    /// The Moon is in front of the Sun.
    Sun,
    /// The Moon is in the shadow of the Earth.
    Moon,
}

/// How dark it gets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// The Moon is only where the Earth covers a part of the Sun.
    Penumbral,
    /// The Moon covers a part of the Sun, or a part of it is in the full shadow.
    Partial,
    /// The Moon is too far away to cover all of the Sun, and leaves a ring.
    Annular,
    /// The Moon covers all of the Sun, or all of it is in the full shadow.
    Total,
}

impl Kind {
    /// Name of the kind.
    pub fn label(self) -> &'static str {
        match self {
            Self::Penumbral => "penumbral",
            Self::Partial => "partial",
            Self::Annular => "annular",
            Self::Total => "total",
        }
    }
}

/// An eclipse.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Eclipse {
    /// What gets dark.
    pub of: Of,
    /// How dark it gets where it is darkest.
    pub kind: Kind,
    /// When the shadow comes closest to the middle of the Earth or the Moon. For the Moon it is
    /// the time when that is seen from the Earth.
    pub greatest: Moment,
    /// How much of the diameter of the Sun is covered where the eclipse is greatest, or the ratio
    /// of the diameters if it is total or annular. For the Moon, how much of its diameter is in the
    /// full shadow.
    pub magnitude: f64,
    /// Latitude and longitude in degrees where the eclipse is greatest, or where the Moon stands
    /// straight above.
    pub place: [f64; 2],
    /// How long it is total or annular there, or how long all of the Moon is in the full shadow, in
    /// seconds.
    pub lasts: f64,
}

/// What the Sun and the Moon look like from a place on the Earth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sight {
    /// Radius of the Sun's disc in radians.
    pub sun: f64,
    /// Radius of the Moon's disc in radians.
    pub moon: f64,
    /// Angle between their middles.
    pub apart: f64,
    /// How high the Sun stands above the horizon in degrees, without the bending by the air.
    pub altitude: f64,
    /// In which direction it stands, in degrees from north over east.
    pub azimuth: f64,
}

impl Sight {
    /// How much of the Sun's diameter is covered, or the ratio of the diameters if one disc is
    /// wholly in front of the other. Less than 0 if they don't touch.
    pub fn magnitude(&self) -> f64 {
        if self.apart < (self.sun - self.moon).abs() {
            self.moon / self.sun
        } else {
            (self.sun + self.moon - self.apart) / (2.0 * self.sun)
        }
    }

    /// How much of the Sun's disc is covered, from 0 to 1.
    pub fn covered(&self) -> f64 {
        let (sun, moon, apart) = (self.sun, self.moon, self.apart);
        if apart >= sun + moon {
            return 0.0;
        }
        if apart <= (sun - moon).abs() {
            return (moon * moon / (sun * sun)).min(1.0);
        }
        // Two circles that overlap, as two slices.
        let a = (apart * apart + sun * sun - moon * moon) / (2.0 * apart * sun);
        let b = (apart * apart + moon * moon - sun * sun) / (2.0 * apart * moon);
        let slice = |cos: f64| {
            let angle = libm::acos(cos.clamp(-1.0, 1.0));
            angle - cos * libm::sin(angle)
        };
        (sun * sun * slice(a) + moon * moon * slice(b)) / (std::f64::consts::PI * sun * sun)
    }
}

/// Radii of the Sun and the Moon in km.
type Edges = [f64; 2];

const EDGES: Edges = [RADII[BODY_SUN][0], RADII[BODY_MOON][0]];

/// What the Sun and the Moon look like from a place on the Earth, at the moment of `places`.
/// Latitude and longitude are in degrees, and the height above the sea in km.
pub fn sight(
    places: &[Place; BODIES],
    moment: Moment,
    [latitude, longitude]: [f64; 2],
    height: f64,
) -> Sight {
    sight_with(EDGES, places, moment, [latitude, longitude], height)
}

fn sight_with(
    edges: Edges,
    places: &[Place; BODIES],
    moment: Moment,
    [latitude, longitude]: [f64; 2],
    height: f64,
) -> Sight {
    let turn = turn_of(BODY_EARTH, moment);
    let here = places[BODY_EARTH].at + turn * on_surface(BODY_EARTH, latitude, longitude, height);
    let sun = seen_from(&places[BODY_SUN], here) - here;
    let moon = seen_from(&places[BODY_MOON], here) - here;
    let up = turn
        * (on_surface(BODY_EARTH, latitude, longitude, 1.0)
            - on_surface(BODY_EARTH, latitude, longitude, 0.0));
    let east = (turn * DVec3::Z).cross(up).normalize();
    let north = up.cross(east);
    let radius = |edge: f64, away: DVec3| libm::asin(edge / away.length());
    Sight {
        sun: radius(edges[0], sun),
        moon: radius(edges[1], moon),
        apart: libm::atan2(sun.cross(moon).length(), sun.dot(moon)),
        altitude: libm::asin(sun.normalize().dot(up)).to_degrees(),
        azimuth: libm::atan2(sun.dot(east), sun.dot(north))
            .to_degrees()
            .rem_euclid(360.0),
    }
}

/// Where the middle of the Moon's shadow meets the Earth.
struct Axis {
    /// How far it passes from the middle of the Earth, in km.
    miss: f64,
    /// Latitude and longitude of the point where it meets the ground, or else of the point that is
    /// closest to it.
    place: [f64; 2],
    /// If it meets the ground.
    central: bool,
}

fn axis(places: &[Place; BODIES], moment: Moment) -> Axis {
    let earth = places[BODY_EARTH].at;
    let turn = turn_of(BODY_EARTH, moment);
    // Stretched along its axis, the Earth is a ball.
    let [wide, tall] = RADII[BODY_EARTH];
    let stretch = DVec3::new(1.0, 1.0, wide / tall);
    let into = DMat3::from_diagonal(stretch) * turn.transpose();
    let mut ground = earth;
    let mut found = Axis {
        miss: 0.0,
        place: [0.0; 2],
        central: false,
    };
    for _ in 0..4 {
        // Light that is at the ground now passed the Moon a second ago.
        let since = light_time(places[BODY_MOON].at.distance(ground));
        let moon = places[BODY_MOON].after(-since);
        let sun = seen_from(&places[BODY_SUN], ground);
        let along = (moon - sun).normalize();
        let closest = moon - earth - along * (moon - earth).dot(along);
        let (start, along) = (into * (moon - earth), (into * along).normalize());
        let near = start - along * start.dot(along);
        let half = wide * wide - near.length_squared();
        let point = if half > 0.0 {
            near - along * libm::sqrt(half)
        } else {
            near.normalize() * wide
        };
        let point = point / stretch;
        ground = earth + turn * point;
        found = Axis {
            miss: closest.length(),
            place: on_map(BODY_EARTH, point),
            central: half > 0.0,
        };
    }
    found
}

/// Latitude and longitude in degrees of the place where the middle of the Moon's shadow meets the
/// ground at the moment of `places`, if it does. The Sun and the Moon stand exactly behind each
/// other there.
pub fn center_of_shadow(places: &[Place; BODIES], moment: Moment) -> Option<[f64; 2]> {
    let axis = axis(places, moment);
    axis.central.then_some(axis.place)
}

/// How the Moon stands in the shadow of the Earth.
struct Depth {
    /// How far its middle is from the middle of the shadow, in km.
    miss: f64,
    /// Radii of the full shadow and of the half shadow there.
    umbra: f64,
    penumbra: f64,
}

/// How large the Earth is for its shadow. The air makes it 1/85 larger, and its flat poles 1/594
/// smaller at a latitude of 45°. This is the rule by Danjon, as NASA uses it.
const SHADOW_RADIUS: f64 = 1.01 * RADII[BODY_EARTH][0];

/// The Moon in the Earth's shadow, for light that comes to the Moon at the moment of `places`.
fn depth(places: &[Place; BODIES]) -> Depth {
    let moon = places[BODY_MOON].at;
    let earth = seen_from(&places[BODY_EARTH], moon);
    let sun = seen_from(&places[BODY_SUN], moon);
    let along = earth - sun;
    let distance = along.length();
    let along = along / distance;
    let behind = (moon - earth).dot(along);
    let sun = EDGES[0];
    Depth {
        miss: (moon - earth - along * behind).length(),
        umbra: SHADOW_RADIUS - behind * (sun - SHADOW_RADIUS) / distance,
        penumbra: SHADOW_RADIUS + behind * (sun + SHADOW_RADIUS) / distance,
    }
}

/// Where a function is lowest between two times.
fn lowest(mut from: f64, mut to: f64, value: impl Fn(f64) -> f64) -> f64 {
    // Two thirds of the stretch stay each time.
    while to - from > 0.01 {
        let third = (to - from) / 3.0;
        if value(from + third) < value(to - third) {
            to -= third;
        } else {
            from += third;
        }
    }
    0.5 * (from + to)
}

/// How long a function stays above zero around a time where it is, up to `most` on each side.
fn stays(around: f64, most: f64, value: impl Fn(f64) -> f64) -> f64 {
    if value(around) <= 0.0 {
        return 0.0;
    }
    let end = |side: f64| {
        let (mut inside, mut outside) = (0.0, most);
        while outside - inside > 0.01 {
            let middle = 0.5 * (inside + outside);
            if value(around + side * middle) > 0.0 {
                inside = middle;
            } else {
                outside = middle;
            }
        }
        inside
    };
    end(1.0) + end(-1.0)
}

/// Half of the stretch around new or full moon in which an eclipse is looked for, in seconds.
const AROUND: f64 = 4.0 * 3600.0;

/// The eclipse of the Sun or the Moon that belongs to a new or full moon, if there is one.
///
/// # Errors
///
/// As [`Almanac::go_to`].
pub fn eclipse_at(
    almanac: &mut Almanac,
    of: Of,
    syzygy: Moment,
) -> Result<Option<Eclipse>, OrbitsError> {
    let (from, to) = (syzygy.0 - AROUND, syzygy.0 + AROUND);
    let stretch = Stretch::new(almanac, Moment(from), Moment(to), 48)?;
    Ok(match of {
        Of::Sun => of_the_sun(EDGES, &stretch, from, to),
        Of::Moon => of_the_moon(&stretch, from, to),
    })
}

fn of_the_sun(edges: Edges, stretch: &Stretch, from: f64, to: f64) -> Option<Eclipse> {
    let greatest = lowest(from, to, |time| {
        axis(&stretch.at(Moment(time)), Moment(time)).miss
    });
    let place = axis(&stretch.at(Moment(greatest)), Moment(greatest)).place;
    let sight = |time: f64| sight_with(edges, &stretch.at(Moment(time)), Moment(time), place, 0.0);
    let darkest = sight(greatest);
    let magnitude = darkest.magnitude();
    if magnitude <= 0.0 {
        return None;
    }
    let whole = |sight: Sight| (sight.moon - sight.sun).abs() - sight.apart;
    let kind = match whole(darkest) > 0.0 {
        true if darkest.moon >= darkest.sun => Kind::Total,
        true => Kind::Annular,
        false => Kind::Partial,
    };
    Some(Eclipse {
        of: Of::Sun,
        kind,
        greatest: Moment(greatest),
        magnitude,
        place,
        lasts: stays(greatest, 1800.0, |time| whole(sight(time))),
    })
}

fn of_the_moon(stretch: &Stretch, from: f64, to: f64) -> Option<Eclipse> {
    let moon = EDGES[1];
    let darkest = lowest(from, to, |time| depth(&stretch.at(Moment(time))).miss);
    let there = depth(&stretch.at(Moment(darkest)));
    if there.miss > there.penumbra + moon {
        return None;
    }
    let magnitude = (there.umbra + moon - there.miss) / (2.0 * moon);
    let kind = match magnitude {
        m if m >= 1.0 => Kind::Total,
        m if m > 0.0 => Kind::Partial,
        _ => Kind::Penumbral,
    };
    let places = stretch.at(Moment(darkest));
    let away = places[BODY_MOON].at - places[BODY_EARTH].at;
    let seen = Moment(darkest + light_time(away.length()));
    Some(Eclipse {
        of: Of::Moon,
        kind,
        greatest: seen,
        magnitude,
        place: on_map(BODY_EARTH, turn_of(BODY_EARTH, seen).transpose() * away),
        lasts: stays(darkest, AROUND, |time| {
            let depth = depth(&stretch.at(Moment(time)));
            depth.umbra - moon - depth.miss
        }),
    })
}

/// How far the Moon is past new moon, or past full moon, as an angle in radians from -π to π, and
/// how fast that grows.
fn past(places: &[Place; BODIES], of: Of) -> [f64; 2] {
    let earth = &places[BODY_EARTH];
    let sight = |body: usize| {
        let place = &places[body];
        let (at, velocity) = (place.at - earth.at, place.velocity - earth.velocity);
        let square = at.x * at.x + at.y * at.y;
        (
            libm::atan2(at.y, at.x),
            (at.x * velocity.y - at.y * velocity.x) / square,
        )
    };
    let (sun, moon) = (sight(BODY_SUN), sight(BODY_MOON));
    let half = std::f64::consts::PI;
    let start = match of {
        Of::Sun => 0.0,
        Of::Moon => half,
    };
    let angle = (moon.0 - sun.0 - start + half).rem_euclid(2.0 * half) - half;
    [angle, moon.1 - sun.1]
}

/// The next eclipse of the Sun or the Moon whose greatest moment is more than a minute after the
/// given one, or the last one before it if `back` is set. Partial eclipses of the Sun count
/// wherever on Earth they are, and those of the Moon count when it only touches the half shadow.
///
/// # Errors
///
/// As [`Almanac::go_to`].
pub fn next_eclipse(
    almanac: &mut Almanac,
    of: Of,
    after: Moment,
    back: bool,
) -> Result<Eclipse, OrbitsError> {
    const MONTH: f64 = 29.530_589 * 86_400.0;
    let way = if back { -1.0 } else { 1.0 };
    almanac.go_to(after)?;
    let [angle, _] = past(&almanac.places(), of);
    // The one right before, so that one that is just happening isn't lost.
    let mut guess = after.0 - angle / std::f64::consts::TAU * MONTH - way * MONTH;
    loop {
        for _ in 0..4 {
            almanac.go_to(Moment(guess))?;
            let [angle, rate] = past(&almanac.places(), of);
            guess -= angle / rate;
        }
        // Is the Moon close enough to the plane of the Earth's orbit? Eclipses need less than 1.6°.
        almanac.go_to(Moment(guess))?;
        let places = almanac.places();
        let away = places[BODY_MOON].at - places[BODY_EARTH].at;
        if away.z.abs() < 0.035 * away.length()
            && let Some(eclipse) = eclipse_at(almanac, of, Moment(guess))?
            && way * (eclipse.greatest.0 - after.0) > 60.0
        {
            return Ok(eclipse);
        }
        guess += way * MONTH;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::volume::dates::Date;

    const CHECK: &str = include_str!("eclipses-check.txt");

    /// Radii that NASA's predictions use: 959.63 seconds of arc for the Sun at the distance of the
    /// Earth, and 0.272281 radii of the Earth for the Moon, which is the bottom of its valleys.
    const THEIRS: Edges = [696_000.0, 0.272_281 * 6_378.137];

    fn rows(what: &'static str) -> impl Iterator<Item = Vec<&'static str>> {
        CHECK
            .lines()
            .map(|line| line.split(' ').collect::<Vec<_>>())
            .filter(move |row| row[0] == what)
    }

    /// The moment of a date that is given in dynamical time.
    fn dynamical(text: &str) -> Moment {
        let date: Date = text.parse().expect("a date");
        Moment(Moment::from(date).universal())
    }

    fn number(text: &str) -> f64 {
        text.parse().expect("a number")
    }

    #[test]
    fn eclipses_of_the_sun_come_when_nasa_says() {
        follow("sun", Of::Sun);
    }

    #[test]
    fn eclipses_of_the_moon_come_when_nasa_says() {
        follow("moon", Of::Moon);
    }

    /// All eclipses from 2021 to 2030, one after the other.
    fn follow(name: &'static str, of: Of) {
        let mut almanac = Almanac::new();
        let mut now = Moment::from("2021-01-01".parse::<Date>().expect("a date"));
        let (mut time, mut size, mut count) = (0.0_f64, 0.0_f64, 0);
        for row in rows(name) {
            let found = next_eclipse(&mut almanac, of, now, false).expect("no collision");
            let known = dynamical(row[1]);
            let off = found.greatest.0 - known.0;
            let bigger = found.magnitude - number(row[3]);
            assert!(off.abs() < 10.0, "{row:?} {off} s, {found:?}");
            assert!(bigger.abs() < 0.0015, "{row:?} {found:?}");
            // One of 2023 is annular at its ends and total in the middle.
            let kind = if row[2] == "hybrid" { "total" } else { row[2] };
            assert_eq!(found.kind.label(), kind, "{row:?}");
            let longer = found.lasts - number(row[4]);
            let most = if of == Of::Sun { 8.0 } else { 40.0 };
            assert!(longer.abs() < most, "{row:?} {longer} s longer");
            time = time.max(off.abs());
            size = size.max(bigger.abs());
            count += 1;
            now = found.greatest;
        }
        println!("{count} eclipses of the {name}: {time:.1} s, magnitude {size:.4} at most");
        // Back again to the first one.
        let mut last = next_eclipse(&mut almanac, of, now, true).expect("no collision");
        for _ in 0..count - 2 {
            last = next_eclipse(&mut almanac, of, last.greatest, true).expect("no collision");
        }
        let first = dynamical(rows(name).next().expect("rows")[1]);
        assert!((last.greatest.0 - first.0).abs() < 12.0);
    }

    /// The paths of four total eclipses.
    #[test]
    fn shadows_fall_where_nasa_says() {
        let (mut sum, mut high, mut worst, mut edge, mut count) =
            (0.0, 0.0_f64, 0.0_f64, 0.0_f64, 0.0);
        let mut almanac = Almanac::new();
        for row in rows("path") {
            // Their universal time was a guess of the Earth's rotation. The dynamical time is what
            // the bodies follow, and the ground was as far east as their clock says.
            let assumed = number(row[2]);
            let moment = Moment(dynamical(row[1]).0 + assumed);
            let late = moment.universal() - (moment.0 - assumed);
            let shift = late / 86_400.0 * 360.985_6;
            almanac.go_to(moment).expect("no collision");
            let places = almanac.places();
            let middle = center_of_shadow(&places, moment).expect("a shadow");
            let known = [number(row[3]), number(row[4]) - shift];
            let off = (on_surface(BODY_EARTH, middle[0], middle[1], 0.0)
                - on_surface(BODY_EARTH, known[0], known[1], 0.0))
            .length();
            let height = sight(&places, moment, middle, 0.0).altitude;
            sum += off * off;
            count += 1.0;
            worst = worst.max(off);
            // At the edge of the path the discs touch from the inside.
            let limit = [number(row[5]), number(row[6]) - shift];
            let seen = sight_with(THEIRS, &places, moment, limit, 0.0);
            let gap = (seen.moon - seen.sun - seen.apart).abs() * 3.6e5;
            edge = edge.max(gap);
            // Where the Sun is low, the shadow is drawn out along the ground, and errors with it.
            let most = if height > 40.0 { 6.5 } else { 13.0 };
            assert!(off < most, "{row:?}: {off} km off, {middle:?}");
            if height > 40.0 {
                high = high.max(off);
            }
            assert!(gap < 3.0, "{row:?}: edge {gap} km off");
        }
        println!(
            "middle of the shadow {:.2} km off, {high:.2} at most with the Sun above 40°, \
             {worst:.2} at most, its edge {edge:.2} km at most",
            libm::sqrt(sum / count)
        );
    }

    /// The Sun and the Moon over Iceland on 12 August 2026, and how long the Sun is gone.
    #[test]
    fn the_sun_goes_dark_over_iceland() {
        let mut almanac = Almanac::new();
        let start = Moment(dynamical("2026-08-12T17:47:05").0);
        let stretch = Stretch::new(
            &mut almanac,
            Moment(start.0 - AROUND),
            Moment(start.0 + AROUND),
            48,
        )
        .expect("no collision");
        let (from, to) = (start.0 - AROUND, start.0 + AROUND);
        let ours = of_the_sun(EDGES, &stretch, from, to).expect("an eclipse");
        let theirs = of_the_sun(THEIRS, &stretch, from, to).expect("an eclipse");
        println!(
            "{} at {:.3?}, lasts {:.1} s, with NASA's radii {:.1} s (138.2 s)",
            ours.greatest.date(),
            ours.place,
            ours.lasts,
            theirs.lasts
        );
        assert!((theirs.lasts - 138.2).abs() < 1.0, "{}", theirs.lasts);
        assert!((ours.lasts - theirs.lasts).abs() < 6.0);
        let sight = sight(&stretch.at(ours.greatest), ours.greatest, ours.place, 0.0);
        assert!((sight.altitude - 25.8).abs() < 0.1, "{}", sight.altitude);
        assert!((sight.azimuth - 248.4).abs() < 0.2, "{}", sight.azimuth);
        assert_eq!(sight.covered(), 1.0);
    }

    #[test]
    fn discs_cover_each_other() {
        let seen = |moon: f64, apart: f64| Sight {
            sun: 1.0,
            moon,
            apart,
            altitude: 0.0,
            azimuth: 0.0,
        };
        for (sight, covered, magnitude) in [
            (seen(1.0, 3.0), 0.0, -0.5),
            (seen(1.0, 0.0), 1.0, 1.0),
            (seen(0.9, 0.05), 0.81, 0.9),
            (seen(1.1, 0.05), 1.0, 1.1),
            // Two equal circles, half a diameter apart: 2/3 - √3 / 2π.
            (seen(1.0, 1.0), 0.391_002, 0.5),
        ] {
            assert!((sight.covered() - covered).abs() < 1e-6, "{sight:?}");
            assert!((sight.magnitude() - magnitude).abs() < 1e-12, "{sight:?}");
        }
    }
}
