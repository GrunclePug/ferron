//! Where the Moon, Io and Europa are, as sums of waves.
//!
//! The Earth is flat at its poles, has tides, and Jupiter is flatter still, all of which
//! `ferron-gravity` leaves out. A moon notices: ours would be 200 km off after ten years, and Io
//! would be on the other side of Jupiter within a year. So their places come from series instead,
//! with the angles of lunar theory (Delaunay; Chapront-Touzé and Chapront 1988) and numbers that
//! were fitted to JPL's ephemerides.

use std::f64::consts::PI;
use std::sync::LazyLock;

use ferron_core::glam::DVec3;

use super::bodies::pole_of_jupiter;

/// What a wave multiplies.
#[derive(Debug, Clone, Copy)]
enum Term {
    /// Multiples of the four angles, and the size.
    Turn([f64; 4], f64),
    /// The same, but growing with time and a quarter of a turn ahead.
    Drift([f64; 4], f64),
    /// Speed in radians a century, and the sizes of sine and cosine.
    Wave(f64, f64, f64),
}

/// One coordinate of a moon.
#[derive(Debug, Clone, Default)]
struct Series {
    start: [f64; 3],
    terms: Vec<Term>,
}

/// Along the orbit, out of its plane, and the distance.
#[derive(Debug, Clone, Default)]
struct Path {
    ahead: Series,
    up: Series,
    away: Series,
}

static PATHS: LazyLock<[Path; 3]> = LazyLock::new(|| {
    let mut paths: [Path; 3] = Default::default();
    for line in include_str!("moons.txt").lines() {
        if line.starts_with('#') {
            continue;
        }
        let words: Vec<_> = line.split_whitespace().collect();
        let [moon, coordinate, kind, numbers @ ..] = &words[..] else {
            continue;
        };
        let numbers: Vec<f64> = numbers
            .iter()
            .map(|number| number.parse().expect("the file has numbers here"))
            .collect();
        let path = &mut paths[["moon", "io", "europa"]
            .iter()
            .position(|name| name == moon)
            .expect("the file has three moons")];
        let series = match *coordinate {
            "ahead" => &mut path.ahead,
            "up" => &mut path.up,
            _ => &mut path.away,
        };
        match (*kind, &numbers[..]) {
            ("poly", &[a, b, c]) => series.start = [a, b, c],
            ("turn", &[d, s, m, f, size]) => series.terms.push(Term::Turn([d, s, m, f], size)),
            ("drift", &[d, s, m, f, size]) => series.terms.push(Term::Drift([d, s, m, f], size)),
            ("wave", &[speed, x, y]) => {
                series.terms.push(Term::Wave(speed.to_radians(), x, y));
            }
            _ => panic!("the file has a line that nobody knows: {line}"),
        }
    }
    paths
});

/// The four angles at a time in centuries, and how much the Earth's eccentricity has shrunk.
struct Angles {
    time: f64,
    delaunay: [f64; 4],
    shrunk: f64,
}

impl Angles {
    /// From lunar theory (Chapront, Chapront-Touzé and Francou 2002, as given in Meeus,
    /// Astronomical Algorithms, chapter 47).
    fn at(time: f64) -> Self {
        let angle = |start: f64, speed: f64, square: f64, cube: f64| {
            (start + time * (speed + time * (square + time * cube))).to_radians()
        };
        Self {
            time,
            delaunay: [
                angle(
                    297.850_192_1,
                    445_267.111_403_4,
                    -0.001_881_9,
                    1.0 / 545_868.0,
                ),
                angle(357.529_109_2, 35_999.050_290_9, -0.000_153_6, 0.0),
                angle(
                    134.963_396_4,
                    477_198.867_505_5,
                    0.008_741_4,
                    1.0 / 69_699.0,
                ),
                angle(
                    93.272_095,
                    483_202.017_523_3,
                    -0.003_653_9,
                    -1.0 / 3_526_000.0,
                ),
            ],
            shrunk: 1.0 - time * (0.002_516 + time * 0.000_007_4),
        }
    }
}

impl Series {
    /// `quarter` is 0 for a sum of sines, and a quarter of a turn for one of cosines.
    fn at(&self, angles: &Angles, quarter: f64) -> f64 {
        let time = angles.time;
        let [a, b, c] = self.start;
        let turn = |multiples: &[f64; 4]| -> f64 {
            multiples
                .iter()
                .zip(&angles.delaunay)
                .map(|(multiple, angle)| multiple * angle)
                .sum()
        };
        let waves: f64 = self
            .terms
            .iter()
            .map(|term| match term {
                Term::Turn(multiples, size) => {
                    let shrunk = libm::pow(angles.shrunk, multiples[1].abs());
                    size * shrunk * libm::sin(turn(multiples) + quarter)
                }
                // The cosine of a sine, and the sine of a cosine.
                Term::Drift(multiples, size) => size * time * libm::cos(turn(multiples) - quarter),
                Term::Wave(speed, x, y) => {
                    let (sin, cos) = libm::sincos(speed * time);
                    x * sin + y * cos
                }
            })
            .sum();
        a + time * (b + time * c) + waves
    }
}

const SECOND_OF_ARC: f64 = PI / 648_000.0;

fn along(ahead: f64, up: f64, away: f64) -> DVec3 {
    let (sin, cos) = libm::sincos(ahead);
    let (up_sin, up_cos) = libm::sincos(up);
    away * DVec3::new(cos * up_cos, sin * up_cos, up_sin)
}

/// Turn a place around an axis in the plane of the Earth's orbit.
fn tilt(place: DVec3, node: f64, angle: f64) -> DVec3 {
    let (sin, cos) = libm::sincos(node);
    let axis = DVec3::new(cos, sin, 0.0);
    let (sin, cos) = libm::sincos(angle);
    place * cos + axis.cross(place) * sin + axis * axis.dot(place) * (1.0 - cos)
}

/// The Moon seen from the Earth, for a time in centuries of TDB since 2000.
fn moon(time: f64) -> DVec3 {
    let path = &PATHS[0];
    let angles = Angles::at(time);
    // Its mean longitude, counted from the equinox of 2000.
    let mean = 218.316_447_7
        + time * (481_267.881_234_21 + time * (-0.001_578_6 + time / 538_841.0))
        - time * (5_029.096_6 + time * 1.111_13) / 3600.0;
    let place = along(
        mean.to_radians() + path.ahead.at(&angles, 0.0) * SECOND_OF_ARC,
        path.up.at(&angles, 0.0) * SECOND_OF_ARC,
        path.away.at(&angles, 0.5 * PI),
    );
    // From the plane of the Earth's orbit now to that in 2000 (Lieske and others 1977).
    let node = 174.876_384_f64.to_radians() + time * (-869.808_9 + time * 0.035_36) * SECOND_OF_ARC;
    let angle = time * (47.002_9 + time * (-0.033_02 + time * 0.000_06)) * SECOND_OF_ARC;
    tilt(place, node, angle)
}

/// Io or Europa seen from Jupiter.
fn of_jupiter(path: &Path, time: f64) -> DVec3 {
    let angles = Angles::at(time);
    let place = along(
        path.ahead.at(&angles, 0.0).to_radians(),
        path.up.at(&angles, 0.0).to_radians(),
        path.away.at(&angles, 0.0),
    );
    // Counted from where Jupiter's equator crosses that of the Earth.
    let up = pole_of_jupiter();
    let across = super::bodies::from_equator(DVec3::Z).cross(up).normalize();
    across * place.x + up.cross(across) * place.y + up * place.z
}

/// Places of the Moon seen from the Earth, and of Io and Europa seen from Jupiter, in km, with
/// their velocities in km/s. The time is in seconds of TDB since 2000.
pub fn moons(time: f64) -> [(DVec3, DVec3); 3] {
    const CENTURY: f64 = 36_525.0 * 86_400.0;
    let all = |time: f64| {
        let time = time / CENTURY;
        [
            moon(time),
            of_jupiter(&PATHS[1], time),
            of_jupiter(&PATHS[2], time),
        ]
    };
    let step = 60.0;
    let (now, before, after) = (all(time), all(time - step), all(time + step));
    std::array::from_fn(|i| (now[i], (after[i] - before[i]) / (2.0 * step)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Some places from JPL Horizons at times that weren't used for the fit.
    #[test]
    fn moons_are_where_nasa_has_them() {
        let limits = [15.0, 120.0, 800.0];
        let mut most = [0.0_f64; 3];
        let mut squares = [0.0_f64; 3];
        let mut count = [0_u32; 3];
        for line in include_str!("moons-check.txt").lines() {
            if line.starts_with('#') {
                continue;
            }
            let numbers: Vec<f64> = line
                .split_whitespace()
                .map(|number| number.parse().expect("a number"))
                .collect();
            let which = numbers[0] as usize;
            let known = DVec3::from_slice(&numbers[2..5]);
            let (place, _) = moons(numbers[1] * 86_400.0)[which];
            let off = place.distance(known);
            most[which] = most[which].max(off);
            squares[which] += off * off;
            count[which] += 1;
        }
        for (i, name) in ["Moon", "Io", "Europa"].into_iter().enumerate() {
            let mean = libm::sqrt(squares[i] / f64::from(count[i]));
            println!("{name}: {mean:.1} km off, {:.1} at most", most[i]);
            assert!(count[i] > 50 && most[i] < limits[i]);
        }
    }

    #[test]
    fn velocities_belong_to_the_places() {
        let time = 8.4e8;
        let [now, later] = [time, time + 10.0].map(moons);
        for (now, later) in now.iter().zip(&later) {
            let moved = (later.0 - now.0) / 10.0;
            assert!(moved.distance(now.1) < 2e-3 * now.1.length());
        }
    }
}
