//! How large the bodies are, and how they are turned.
//!
//! Sizes, poles and rotations are those of the IAU (Archinal and others 2018, "Report of the IAU
//! Working Group on Cartographic Coordinates and Rotational Elements: 2015"), as in NASA's kernel
//! `pck00011.tpc`. The Earth turns by its measured rotation, with precession and the largest
//! terms of nutation.

use std::f64::consts::TAU;

use ferron_core::glam::{DMat3, DVec3};

use super::dates::{DAY, Moment};
use crate::solar::{
    BODY_EARTH, BODY_EUROPA, BODY_IO, BODY_JUPITER, BODY_MARS, BODY_MERCURY, BODY_MOON,
    BODY_NEPTUNE, BODY_SATURN, BODY_SUN, BODY_URANUS, BODY_VENUS,
};

/// Number of bodies, in the order of the `solar::BODY_*` constants.
pub const BODIES: usize = 12;

/// Names of the bodies.
pub const NAMES: [&str; BODIES] = [
    "Sun", "Mercury", "Venus", "Earth", "Moon", "Mars", "Jupiter", "Io", "Europa", "Saturn",
    "Uranus", "Neptune",
];

/// Radius at the equator and at the poles in km, where the surface is, or for the giants where the
/// pressure is 1 bar. The Earth is that of the global positioning system (WGS 84). Io and Europa
/// are longer towards Jupiter than across, by 10 and 2 km, which this leaves out.
pub const RADII: [[f64; 2]; BODIES] = [
    [695_700.0, 695_700.0],
    [2_440.53, 2_438.26],
    [6_051.8, 6_051.8],
    [6_378.137, 6_356.752_314_245],
    [1_737.4, 1_737.4],
    [3_396.19, 3_376.20],
    [71_492.0, 66_854.0],
    [1_829.4, 1_815.7],
    [1_562.6, 1_559.5],
    [60_268.0, 54_364.0],
    [25_559.0, 24_973.0],
    [24_764.0, 24_341.0],
];

/// Angle between the Earth's equator and the plane of its orbit in 2000.
const OBLIQUITY: f64 = 84_381.448 / 3600.0;

const SECOND_OF_ARC: f64 = TAU / 1_296_000.0;

fn unit(longitude: f64, latitude: f64) -> DVec3 {
    let (sin, cos) = libm::sincos(longitude);
    let (up_sin, up_cos) = libm::sincos(latitude);
    DVec3::new(cos * up_cos, sin * up_cos, up_sin)
}

fn around_x(angle: f64) -> DMat3 {
    let (sin, cos) = libm::sincos(angle);
    DMat3::from_cols(
        DVec3::X,
        DVec3::new(0.0, cos, sin),
        DVec3::new(0.0, -sin, cos),
    )
}

fn around_y(angle: f64) -> DMat3 {
    let (sin, cos) = libm::sincos(angle);
    DMat3::from_cols(
        DVec3::new(cos, 0.0, -sin),
        DVec3::Y,
        DVec3::new(sin, 0.0, cos),
    )
}

fn around_z(angle: f64) -> DMat3 {
    let (sin, cos) = libm::sincos(angle);
    DMat3::from_cols(
        DVec3::new(cos, sin, 0.0),
        DVec3::new(-sin, cos, 0.0),
        DVec3::Z,
    )
}

/// From the plane of the Earth's equator in 2000 to that of its orbit, which places use.
pub fn from_equator(place: DVec3) -> DVec3 {
    around_x(-OBLIQUITY.to_radians()) * place
}

/// The north pole of Jupiter in 2000.
pub(super) fn pole_of_jupiter() -> DVec3 {
    from_equator(unit(
        268.056_595_f64.to_radians(),
        64.495_303_f64.to_radians(),
    ))
}

/// How a body is turned: where the points of its equator at 0° and 90° east and its north pole
/// are, as the columns of a matrix.
pub fn turn_of(body: usize, moment: Moment) -> DMat3 {
    if body == BODY_EARTH {
        return turn_of_earth(moment);
    }
    let days = moment.0 / DAY;
    let time = moment.centuries();
    // Right ascension and declination of the pole, and the angle from the node of the equator to
    // the prime meridian, in degrees.
    let [ascension, declination, meridian] = match body {
        BODY_SUN => [286.13, 63.87, 84.176 + 14.1844 * days],
        BODY_MERCURY => [
            281.0103 - 0.0328 * time,
            61.4155 - 0.0049 * time,
            329.5988 + 6.138_510_8 * days,
        ],
        BODY_VENUS => [272.76, 67.16, 160.20 - 1.481_368_8 * days],
        BODY_MOON => {
            // Angles of the Moon's orbit: at the start, and by how much they grow in a day.
            const ANGLES: [[f64; 2]; 13] = [
                [125.045, -0.052_992_1],
                [250.089, -0.105_984_2],
                [260.008, 13.012_000_9],
                [176.625, 13.340_715_4],
                [357.529, 0.985_600_3],
                [311.589, 26.405_708_4],
                [134.963, 13.064_993_0],
                [276.617, 0.328_714_6],
                [34.226, 1.748_487_7],
                [15.134, -0.158_976_3],
                [119.743, 0.003_609_6],
                [239.961, 0.164_357_3],
                [25.053, 12.959_008_8],
            ];
            // Sizes of the waves of right ascension, declination and turn.
            const WAVES: [[f64; 3]; 13] = [
                [-3.8787, 1.5419, 3.5610],
                [-0.1204, 0.0239, 0.1208],
                [0.0700, -0.0278, -0.0642],
                [-0.0172, 0.0068, 0.0158],
                [0.0, 0.0, 0.0252],
                [0.0072, -0.0029, -0.0066],
                [0.0, 0.0009, -0.0047],
                [0.0, 0.0, -0.0046],
                [0.0, 0.0, 0.0028],
                [-0.0052, 0.0008, 0.0052],
                [0.0, 0.0, 0.0040],
                [0.0, 0.0, 0.0019],
                [0.0043, -0.0009, -0.0044],
            ];
            let mut sums = [
                269.9949 + 0.0031 * time,
                66.5392 + 0.0130 * time,
                38.3213 + (13.176_358_15 - 1.4e-12 * days) * days,
            ];
            for ([start, daily], [ascension, declination, turn]) in ANGLES.into_iter().zip(WAVES) {
                let (sin, cos) = libm::sincos((start + daily * days).to_radians());
                sums[0] += ascension * sin;
                sums[1] += declination * cos;
                sums[2] += turn * sin;
            }
            sums
        }
        BODY_MARS => {
            let slow = |start: f64| (start + 0.504_261_5 * time).to_radians();
            [
                317.269_202 - 0.109_275_47 * time + 0.419_057 * libm::sin(slow(79.398_797)),
                54.432_516 - 0.058_271_05 * time + 1.591_274 * libm::cos(slow(166.325_722)),
                176.049_863 + 350.891_982_443_297 * days + 0.584_542 * libm::sin(slow(95.391_654)),
            ]
        }
        BODY_JUPITER => [
            268.056_595 - 0.006_499 * time,
            64.495_303 + 0.002_413 * time,
            284.95 + 870.536 * days,
        ],
        BODY_IO => {
            let [slow, slower] =
                [283.90 + 4850.7 * time, 355.80 + 1191.3 * time].map(f64::to_radians);
            let (sines, cosines) = ([slow, slower].map(libm::sin), [slow, slower].map(libm::cos));
            [
                268.05 - 0.009 * time + 0.094 * sines[0] + 0.024 * sines[1],
                64.50 + 0.003 * time + 0.040 * cosines[0] + 0.011 * cosines[1],
                200.39 + 203.488_953_8 * days - 0.085 * sines[0] - 0.022 * sines[1],
            ]
        }
        BODY_EUROPA => {
            let angles = [
                355.80 + 1191.3 * time,
                119.90 + 262.1 * time,
                229.80 + 64.3 * time,
                352.25 + 2382.6 * time,
            ];
            let waves = angles.map(|angle| libm::sincos(angle.to_radians()));
            let sines = |sizes: [f64; 4]| -> f64 {
                sizes
                    .iter()
                    .zip(waves)
                    .map(|(size, wave)| size * wave.0)
                    .sum()
            };
            let cosines = |sizes: [f64; 4]| -> f64 {
                sizes
                    .iter()
                    .zip(waves)
                    .map(|(size, wave)| size * wave.1)
                    .sum()
            };
            [
                268.08 - 0.009 * time + sines([1.086, 0.060, 0.015, 0.009]),
                64.51 + 0.003 * time + cosines([0.468, 0.026, 0.007, 0.002]),
                36.022 + 101.374_723_5 * days + sines([-0.980, -0.054, -0.014, -0.008]),
            ]
        }
        BODY_SATURN => [
            40.589 - 0.036 * time,
            83.537 - 0.004 * time,
            38.90 + 810.793_902_4 * days,
        ],
        BODY_URANUS => [257.311, -15.175, 203.81 - 501.160_092_8 * days],
        BODY_NEPTUNE => {
            let (sin, cos) = libm::sincos((357.85 + 52.316 * time).to_radians());
            [
                299.36 + 0.70 * sin,
                43.46 - 0.51 * cos,
                249.978 + 541.139_775_7 * days - 0.48 * sin,
            ]
        }
        _ => [0.0, 90.0, 0.0],
    };
    let [ascension, declination, meridian] =
        [ascension, declination, meridian % 360.0].map(f64::to_radians);
    let quarter = 0.25 * TAU;
    around_x(-OBLIQUITY.to_radians())
        * around_z(ascension + quarter)
        * around_x(quarter - declination)
        * around_z(meridian)
}

/// The Earth, by the angle that it has turned since 2000 (IAU 2000), with precession (IAU 2006)
/// and nutation (the nine largest terms of IAU 1980, which leaves out 0.05 seconds of arc or 2 m).
/// The poles wander by up to 10 m, which isn't here either.
fn turn_of_earth(moment: Moment) -> DMat3 {
    let time = moment.centuries();
    let days = moment.universal() / DAY;
    let sum = |terms: [f64; 4]| {
        let [a, b, c, d] = terms;
        (a + time * (b + time * (c + time * d))) * SECOND_OF_ARC
    };
    let precession = around_z(sum([-2.650_545, 2_306.077_181, 1.092_734_8, 0.018_268_37]))
        * around_y(-sum([0.0, 2_004.191_903, -0.429_493_4, -0.041_822_64]))
        * around_z(sum([2.650_545, 2_306.083_227, 0.298_849_9, 0.018_018_28]));

    // Multiples of the mean anomalies of the Moon and the Sun, of the Moon's distance from its
    // node and from the Sun, and of the longitude of the node. Then the change of the longitude
    // and of the tilt, in seconds of arc.
    const TERMS: [([f64; 5], f64, f64); 9] = [
        ([0.0, 0.0, 0.0, 0.0, 1.0], -17.1996, 9.2025),
        ([0.0, 0.0, 2.0, -2.0, 2.0], -1.3187, 0.5736),
        ([0.0, 0.0, 2.0, 0.0, 2.0], -0.2274, 0.0977),
        ([0.0, 0.0, 0.0, 0.0, 2.0], 0.2062, -0.0895),
        ([0.0, 1.0, 0.0, 0.0, 0.0], 0.1426, 0.0054),
        ([1.0, 0.0, 0.0, 0.0, 0.0], 0.0712, -0.0007),
        ([0.0, 1.0, 2.0, -2.0, 2.0], -0.0517, 0.0224),
        ([0.0, 0.0, 2.0, 0.0, 1.0], -0.0386, 0.0200),
        ([1.0, 0.0, 2.0, 0.0, 2.0], -0.0301, 0.0129),
    ];
    let angles = [
        134.963_4 + 477_198.867_5 * time,
        357.529_1 + 35_999.050_3 * time,
        93.272_1 + 483_202.017_5 * time,
        297.850_2 + 445_267.111_4 * time,
        125.044_5 - 1_934.136_3 * time,
    ];
    let (mut ahead, mut tilted) = (0.0, 0.0);
    for (multiples, longitude, tilt) in TERMS {
        let angle: f64 = multiples.iter().zip(angles).map(|(m, a)| m * a).sum();
        let (sin, cos) = libm::sincos(angle.to_radians());
        ahead += longitude * sin * SECOND_OF_ARC;
        tilted += tilt * cos * SECOND_OF_ARC;
    }
    let tilt = sum([84_381.406, -46.836_769, -0.000_183_1, 0.002_003_4]);
    let nutation = around_x(tilt + tilted) * around_z(ahead) * around_x(-tilt);

    let turned = 0.779_057_273_264 + 0.002_737_811_911_354_48 * days + days % 1.0;
    let sidereal = (turned % 1.0) * TAU
        + sum([0.014_506, 4_612.156_534, 1.391_581_7, -0.000_000_44])
        + ahead * libm::cos(tilt + tilted);
    // Precession and nutation take a star from the axes of 2000 to those of the day. This goes
    // the other way.
    around_x(-OBLIQUITY.to_radians()) * (nutation * precession).transpose() * around_z(sidereal)
}

/// Where a point on the surface of a body is, as seen from its middle, in km. Latitude and
/// longitude are in degrees, north and east. The latitude is that of maps, by the angle of the
/// ground, and `height` is above it.
pub fn on_surface(body: usize, latitude: f64, longitude: f64, height: f64) -> DVec3 {
    let [wide, tall] = RADII[body];
    let up = unit(longitude.to_radians(), latitude.to_radians());
    let scale = DVec3::new(wide * wide, wide * wide, tall * tall);
    scale * up / libm::sqrt((scale * up).dot(up)) + height * up
}

/// Latitude and longitude in degrees of the place on a map that is below or above a point near a
/// body, seen from its middle in the axes of the body.
pub fn on_map(body: usize, place: DVec3) -> [f64; 2] {
    let [wide, tall] = RADII[body];
    // Right on the surface, and with a few steps also far above it.
    let flat = 1.0 - (tall / wide) * (tall / wide);
    let across = libm::hypot(place.x, place.y);
    let mut latitude = libm::atan2(place.z, across * (1.0 - flat));
    for _ in 0..4 {
        let sin = libm::sin(latitude);
        let round = wide / libm::sqrt(1.0 - flat * sin * sin);
        latitude = libm::atan2(place.z + flat * round * sin, across);
    }
    [
        latitude.to_degrees(),
        libm::atan2(place.y, place.x).to_degrees(),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::volume::dates::Date;

    fn at(text: &str) -> Moment {
        Moment::from(text.parse::<Date>().expect("a date"))
    }

    #[test]
    fn turns_are_turns() {
        for (body, name) in NAMES.iter().enumerate() {
            for moment in [Moment(0.0), Moment(8.4e8), Moment(-2.1e9)] {
                let turn = turn_of(body, moment);
                let square = turn.transpose() * turn;
                assert!(square.abs_diff_eq(DMat3::IDENTITY, 1e-12), "{name}");
                assert!((turn.determinant() - 1.0).abs() < 1e-12);
            }
        }
    }

    /// Sidereal time at Greenwich and the direction of the pole, from published examples.
    #[test]
    fn the_earth_turns_with_the_stars() {
        // Meeus, Astronomical Algorithms, example 12.a: 1987 April 10 at 0h UT, 13h 10m 46.1351s
        // with nutation.
        let turn = turn_of_earth(at("1987-04-10"));
        let known = (13.0 + 10.0 / 60.0 + 46.1351 / 3600.0) * 15.0;
        // The prime meridian against the equinox of the date, which is where the orbit of the
        // Earth crosses its equator.
        let time = at("1987-04-10").centuries();
        let pole = turn.z_axis;
        let node = 174.876_384_f64.to_radians() - 869.808_9 * time * SECOND_OF_ARC;
        let lean = 47.002_9 * time * SECOND_OF_ARC;
        let orbit = {
            let (sin, cos) = libm::sincos(node);
            let axis = DVec3::new(cos, sin, 0.0);
            DVec3::Z * libm::cos(lean) + axis.cross(DVec3::Z) * libm::sin(lean)
        };
        let equinox = pole.cross(orbit).normalize();
        let ahead = turn.x_axis;
        let angle = libm::atan2(equinox.cross(ahead).dot(pole), equinox.dot(ahead)).to_degrees();
        let off = (angle.rem_euclid(360.0) - known) * 3600.0;
        println!("sidereal time off by {off:.3} seconds of arc");
        assert!(off.abs() < 0.3, "{angle} {known}");
        // The tilt on that day is 23° 26' 36.850" (example 22.a).
        let tilt = libm::acos(pole.dot(orbit)).to_degrees();
        let off = (tilt - (23.0 + 26.0 / 60.0 + 36.85 / 3600.0)) * 3600.0;
        println!("tilt off by {off:.3} seconds of arc");
        assert!(off.abs() < 0.15);
    }

    #[test]
    fn maps_and_places_agree() {
        for body in 0..BODIES {
            for (latitude, longitude) in [(0.0, 0.0), (45.0, 120.0), (-80.0, -33.0), (89.0, 10.0)] {
                for height in [0.0, 1.0, 5000.0] {
                    let place = on_surface(body, latitude, longitude, height);
                    let [back, east] = on_map(body, place);
                    assert!((back - latitude).abs() < 1e-3, "{back} {latitude}");
                    assert!((east - longitude).abs() < 1e-9);
                }
            }
        }
        // One degree of latitude is 111.13 km at 45°.
        let step = on_surface(BODY_EARTH, 45.5, 0.0, 0.0) - on_surface(BODY_EARTH, 44.5, 0.0, 0.0);
        assert!((step.length() - 111.13).abs() < 0.01, "{}", step.length());
    }
}
