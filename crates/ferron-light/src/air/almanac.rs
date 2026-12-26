//! Where the Sun and the Moon are on the sky of a place at a time.

use std::f64::consts::PI;

use glam::{DMat3, DVec3, Mat3, Vec3};

/// Kilometres in an astronomical unit.
const UNIT: f64 = 149_597_870.7;

/// A place on the Earth.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place {
    /// Degrees north of the equator.
    pub north: f64,
    /// Degrees east of Greenwich.
    pub east: f64,
}

/// The Moon on the sky.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moon {
    /// Its direction, without the bending of light in the air.
    pub towards: Vec3,
    /// How far away it is, in km.
    pub far: f32,
    /// The angle at the Moon between the Sun and the Earth, in radians. It is 0 at full moon and π at new
    /// moon.
    pub phase: f32,
}

/// What is on the sky at some moment. In a world, up is +Y, east is +X and north is -Z.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moment {
    /// The direction of the Sun, without the bending of light in the air. It may be below the horizon.
    pub sun: Vec3,
    /// How far away the Sun is, over its mean distance.
    pub sun_far: f32,
    /// The Moon, if there is one.
    pub moon: Option<Moon>,
    /// Turns directions among the stars, with the north pole of the sky at +Z and the spring point at +X, into
    /// those of the world.
    pub stars: Mat3,
}

impl Moment {
    /// A Sun at an angle over the horizon, and at a compass direction from north over east, both in radians.
    /// There is no Moon.
    pub fn sun_at(over: f32, compass: f32) -> Self {
        let (up, flat) = libm::sincosf(over);
        let (east, north) = libm::sincosf(compass);
        Self {
            sun: Vec3::new(flat * east, up, -flat * north),
            sun_far: 1.0,
            moon: None,
            // Somewhere in the middle of the north.
            stars: to_world(45.0_f64.to_radians(), 0.0).as_mat3(),
        }
    }

    /// The sky of a place, so many seconds after the start of 1970 in universal time.
    ///
    /// From 1950 to 2050, the Sun is right within 0.01° (Astronomical Almanac), and the Moon within about 0.02°
    /// (the largest terms of Meeus 1998, chapter 47).
    pub fn at(place: &Place, seconds: f64) -> Self {
        // Days since noon on the first of January 2000.
        let days = seconds / 86_400.0 - 10_957.5;
        // The Earth turns ever slower, so its time is behind an even one. In 2025 it was 69 seconds.
        let even = days + 69.0 / 86_400.0;
        let (sun, sun_far) = sun(even);
        let moon = moon(even);
        let here = (280.460_618_37 + 360.985_647_366_29 * days + place.east).to_radians();
        let north = place.north.to_radians();
        let stars = to_world(north, here);
        // The Moon is near enough to look different from different places.
        let (up, flat) = libm::sincos(north);
        let from = DVec3::new(flat * libm::cos(here), flat * libm::sin(here), up) * 6371.0;
        let seen = moon - from;
        let to_sun = sun * sun_far * UNIT - moon;
        Self {
            sun: (stars * sun).as_vec3().normalize(),
            sun_far: sun_far as f32,
            moon: Some(Moon {
                towards: (stars * seen.normalize()).as_vec3().normalize(),
                far: seen.length() as f32,
                phase: libm::acos((-seen.normalize()).dot(to_sun.normalize()).clamp(-1.0, 1.0))
                    as f32,
            }),
            stars: stars.as_mat3(),
        }
    }
}

/// From directions among the stars to those of a world at a place. `here` is the angle of the stars that are
/// highest now.
fn to_world(north: f64, here: f64) -> DMat3 {
    let (sin, cos) = libm::sincos(here);
    let (up, flat) = libm::sincos(north);
    let east = DVec3::new(-sin, cos, 0.0);
    let zenith = DVec3::new(flat * cos, flat * sin, up);
    let north = DVec3::new(-up * cos, -up * sin, flat);
    DMat3::from_cols(east, zenith, -north).transpose()
}

/// From an angle along the path of the Sun, and one north of it, to a direction among the stars.
fn from_ecliptic(days: f64, along: f64, over: f64) -> DVec3 {
    let tilt = (23.439_291 - 3.563e-7 * days).to_radians();
    let (sin, cos) = libm::sincos(along);
    let (up, flat) = libm::sincos(over);
    let (y, z) = (flat * sin, up);
    let (sin_tilt, cos_tilt) = libm::sincos(tilt);
    DVec3::new(
        flat * cos,
        y * cos_tilt - z * sin_tilt,
        y * sin_tilt + z * cos_tilt,
    )
}

/// The direction of the Sun, and its distance in astronomical units.
fn sun(days: f64) -> (DVec3, f64) {
    let mean = (280.460 + 0.985_647_4 * days).to_radians();
    let turn = (357.528 + 0.985_600_3 * days).to_radians();
    let along = mean + (1.915 * libm::sin(turn) + 0.020 * libm::sin(2.0 * turn)).to_radians();
    let far = 1.000_14 - 0.016_71 * libm::cos(turn) - 0.000_14 * libm::cos(2.0 * turn);
    (from_ecliptic(days, along, 0.0), far)
}

/// The Moon from the middle of the Earth, in km.
fn moon(days: f64) -> DVec3 {
    /// How often each angle counts (Moon from Sun, Sun, Moon, and Moon from its node), then millionths of a
    /// degree along the ecliptic, and metres.
    const ALONG: [([i8; 4], i32, i32); 28] = [
        ([0, 0, 1, 0], 6_288_774, -20_905_355),
        ([2, 0, -1, 0], 1_274_027, -3_699_111),
        ([2, 0, 0, 0], 658_314, -2_955_968),
        ([0, 0, 2, 0], 213_618, -569_925),
        ([0, 1, 0, 0], -185_116, 48_888),
        ([0, 0, 0, 2], -114_332, -3_149),
        ([2, 0, -2, 0], 58_793, 246_158),
        ([2, -1, -1, 0], 57_066, -152_138),
        ([2, 0, 1, 0], 53_322, -170_733),
        ([2, -1, 0, 0], 45_758, -204_586),
        ([0, 1, -1, 0], -40_923, -129_620),
        ([1, 0, 0, 0], -34_720, 108_743),
        ([0, 1, 1, 0], -30_383, 104_755),
        ([2, 0, 0, -2], 15_327, 10_321),
        ([0, 0, 1, 2], -12_528, 0),
        ([0, 0, 1, -2], 10_980, 79_661),
        ([4, 0, -1, 0], 10_675, -34_782),
        ([0, 0, 3, 0], 10_034, -23_210),
        ([4, 0, -2, 0], 8_548, -21_636),
        ([2, 1, -1, 0], -7_888, 24_208),
        ([2, 1, 0, 0], -6_766, 30_824),
        ([1, 0, -1, 0], -5_163, -8_379),
        ([1, 1, 0, 0], 4_987, -16_675),
        ([2, -1, 1, 0], 4_036, -12_831),
        ([2, 0, 2, 0], 3_994, -10_445),
        ([4, 0, 0, 0], 3_861, -11_650),
        ([2, 0, -3, 0], 3_665, 14_403),
        ([0, 1, -2, 0], -2_689, -7_003),
    ];
    /// The same for the angle north of the ecliptic.
    const OVER: [([i8; 4], i32); 19] = [
        ([0, 0, 0, 1], 5_128_122),
        ([0, 0, 1, 1], 280_602),
        ([0, 0, 1, -1], 277_693),
        ([2, 0, 0, -1], 173_237),
        ([2, 0, -1, 1], 55_413),
        ([2, 0, -1, -1], 46_271),
        ([2, 0, 0, 1], 32_573),
        ([0, 0, 2, 1], 17_198),
        ([2, 0, 1, -1], 9_266),
        ([0, 0, 2, -1], 8_822),
        ([2, -1, 0, -1], 8_216),
        ([2, 0, -2, -1], 4_324),
        ([2, 0, 1, 1], 4_200),
        ([2, 1, 0, -1], -3_359),
        ([2, -1, -1, 1], 2_463),
        ([2, -1, 0, 1], 2_211),
        ([2, -1, -1, -1], 2_065),
        ([0, 1, -1, -1], -1_870),
        ([4, 0, -1, -1], 1_828),
    ];
    let t = days / 36_525.0;
    let angles = [
        297.850_192_1 + 445_267.111_403_4 * t,
        357.529_109_2 + 35_999.050_290_9 * t,
        134.963_396_4 + 477_198.867_505_5 * t + 0.008_741_4 * t * t,
        93.272_095_0 + 483_202.017_523_3 * t,
    ]
    .map(f64::to_radians);
    // The path of the Earth gets rounder.
    let round = 1.0 - 0.002_516 * t;
    let angle = |times: &[i8; 4]| -> (f64, f64) {
        let sum = times
            .iter()
            .zip(angles)
            .map(|(times, angle)| f64::from(*times) * angle)
            .sum();
        let scale = if times[1] == 0 { 1.0 } else { round };
        (sum, scale)
    };
    let (mut along, mut far, mut over) = (0.0, 385_000_560.0, 0.0);
    for (times, degrees, metres) in &ALONG {
        let (angle, scale) = angle(times);
        along += f64::from(*degrees) * libm::sin(angle) * scale;
        far += f64::from(*metres) * libm::cos(angle) * scale;
    }
    for (times, degrees) in &OVER {
        let (angle, scale) = angle(times);
        over += f64::from(*degrees) * libm::sin(angle) * scale;
    }
    // Venus and the shape of the Earth pull a little, too.
    let mean = 218.316_447_7 + 481_267.881_234_21 * t;
    along += 3_958.0 * libm::sin((119.75 + 131.849 * t).to_radians())
        + 1_962.0 * libm::sin(mean.to_radians() - angles[3]);
    over -= 2_235.0 * libm::sin(mean.to_radians());
    let along = (mean + along * 1e-6).to_radians().rem_euclid(2.0 * PI);
    from_ecliptic(days, along, (over * 1e-6).to_radians()) * far * 1e-3
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The example of Meeus (1998), chapter 47: 1992 April 12 at 0 h.
    #[test]
    fn the_moon_is_where_the_book_says() {
        let days = 2_448_724.5 - 2_451_545.0;
        let found = moon(days);
        let want = from_ecliptic(
            days,
            133.162_655_f64.to_radians(),
            (-3.229_126_f64).to_radians(),
        );
        let off = found.normalize().dot(want).clamp(-1.0, 1.0);
        let off = libm::acos(off).to_degrees();
        println!("{off}° off, {} km", found.length());
        assert!(off < 0.02);
        assert!((found.length() - 368_409.7).abs() < 60.0);
    }

    /// Chapter 25, for 1992 October 13 at 0 h: longitude 199.9099° and 0.99766 units away.
    #[test]
    fn the_sun_is_where_the_book_says() {
        let days = 2_448_908.5 - 2_451_545.0;
        let (found, far) = sun(days);
        let want = from_ecliptic(days, 199.909_f64.to_radians(), 0.0);
        let off = libm::acos(found.dot(want).clamp(-1.0, 1.0)).to_degrees();
        println!("{off}° off, {far}");
        assert!(off < 0.01 && (far - 0.997_66).abs() < 1e-4);
    }

    /// Azimuth and height of the Sun from NREL's report on its algorithm (Reda and Andreas 2004, table A5.1):
    /// 2003 October 17, 19:30:30 universal time at 39.742476° N, 105.1786° W.
    #[test]
    fn a_place_sees_the_sun_where_it_should() {
        let place = Place {
            north: 39.742_476,
            east: -105.178_6,
        };
        let moment = Moment::at(&place, 1_066_419_030.0);
        let over = libm::asinf(moment.sun.y).to_degrees();
        let compass = libm::atan2f(moment.sun.x, -moment.sun.z)
            .to_degrees()
            .rem_euclid(360.0);
        println!("{over}° {compass}°");
        // Without refraction: 90° - 50.11162° - 0.01632°.
        assert!((over - 39.872).abs() < 0.015);
        assert!((compass - 194.340).abs() < 0.02);
    }
}
