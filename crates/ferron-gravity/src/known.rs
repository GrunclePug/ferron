//! Systems to start from.

use ferron_core::{D3, Dim};

use crate::Body;

/// Three bodies of mass 1 that end up where they started, again and again, if the constant of
/// gravity is 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThreeBodies {
    pub name: &'static str,
    /// Of the outer two. The one in the middle moves the other way, twice as fast.
    pub velocity: [f64; 2],
    /// How long one round takes.
    pub period: f64,
}

impl ThreeBodies {
    /// The bodies, which start in a line.
    pub fn bodies<D: Dim>(&self) -> [Body<D>; 3] {
        [(-1.0, 1.0), (1.0, 1.0), (0.0, -2.0)].map(|(x, share)| Body {
            mass: 1.0,
            place: D::dvec(|axis| if axis == 0 { x } else { 0.0 }),
            velocity: D::dvec(|axis| self.velocity.get(axis).map_or(0.0, |v| v * share)),
        })
    }
}

const fn round(name: &'static str, x: f64, y: f64, period: f64) -> ThreeBodies {
    ThreeBodies {
        name,
        velocity: [x, y],
        period,
    }
}

/// The figure eight of Chenciner and Montgomery (2000), and orbits that Suvakov and Dmitrasinovic
/// (2013) found. They gave five digits, which `Orbits` sharpened until each of them closes.
pub const THREE_BODIES: [ThreeBodies; 8] = [
    round(
        "Figure Eight",
        0.347_116_888_118_927_8,
        0.532_724_945_388_029_8,
        6.325_913_982_926_216,
    ),
    round(
        "Butterfly",
        0.306_893_420_464_371_6,
        0.125_506_567_015_284_65,
        6.234_674_838_727_733,
    ),
    round(
        "Moth",
        0.464_445_172_818_066_63,
        0.396_060_014_652_814_8,
        14.894_305_175_042_113,
    ),
    round(
        "Moth II",
        0.439_165_917_887_956_8,
        0.452_967_643_191_250_8,
        28.669_270_915_014_476,
    ),
    round(
        "Wide Butterfly",
        0.405_915_567_135_175_46,
        0.230_163_125_980_275_47,
        13.867_123_435_830_143,
    ),
    round(
        "Dragonfly",
        0.080_584_225_540_652_46,
        0.588_836_089_777_914_2,
        21.272_337_394_614_176,
    ),
    round(
        "Yin-Yang",
        0.513_938_537_460_328_7,
        0.304_735_919_346_845_74,
        17.328_834_018_616_217,
    ),
    round(
        "Bumblebee",
        0.184_278_499_157_900_04,
        0.587_188_172_192_509_1,
        63.534_353_340_499_926,
    ),
];

/// The Sun, the planets, the Moon and Pluto on 1 January 2000 at 12:00 (TDB), from JPL Horizons.
///
/// Places are in km from the middle of all masses, with the plane of the Earth's orbit as xy, and
/// velocities in km/s. The constant of gravity is part of the masses, so it is 1 for
/// [`Orbits::new`](crate::Orbits::new), and the speed of light is 299792.458. The Moon comes right
/// after the Earth. From Mars on, a planet stands for itself and its moons.
pub fn solar_system() -> Vec<(&'static str, Body<D3>)> {
    let mut all: Vec<(&'static str, Body<D3>)> = Vec::new();
    let mut started = true;
    for line in include_str!("planets.txt").lines() {
        let numbers = |text: &str| -> Vec<f64> {
            text.split_whitespace()
                .map(|number| number.parse().expect("the file has numbers here"))
                .collect()
        };
        if line.starts_with('#') {
            continue;
        }
        if let Some((name, pull)) = line.split_once(' ').filter(|(name, _)| !name.is_empty()) {
            let body = Body {
                mass: numbers(pull)[0],
                ..Body::default()
            };
            all.push((name, body));
            started = false;
        } else if !started {
            // The first line after the name is for 2000.
            let row = numbers(line);
            let (_, body) = all.last_mut().expect("a name comes first");
            body.place = D3::dvec(|axis| row[1 + axis]);
            body.velocity = D3::dvec(|axis| row[4 + axis]);
            started = true;
        }
    }
    all
}

#[cfg(test)]
mod tests {
    use ferron_core::{D2, D3};

    use super::*;
    use crate::Orbits;

    #[test]
    fn known_orbits_close() {
        fn off<D: Dim>(known: &ThreeBodies) -> f64 {
            let start = known.bodies::<D>();
            let mut orbits = Orbits::new(1.0, &start);
            orbits.advance_to(known.period).expect("no collision");
            let mut most = 0.0_f64;
            for (now, start) in orbits.bodies().iter().zip(&start) {
                let place = now.place - start.place;
                let velocity = now.velocity - start.velocity;
                most = most.max(D::dot(place, place) + D::dot(velocity, velocity));
            }
            most.sqrt()
        }
        for known in &THREE_BODIES {
            let (flat, deep) = (off::<D2>(known), off::<D3>(known));
            println!("{}: {flat:e}", known.name);
            assert!(
                flat < 2e-13 && flat == deep,
                "{}: {flat:e} {deep:e}",
                known.name
            );
        }
    }

    #[test]
    fn the_solar_system_is_complete() {
        let all = solar_system();
        let names: Vec<_> = all.iter().map(|(name, _)| *name).collect();
        assert_eq!(
            names.join(" "),
            "Sun Mercury Venus Earth Moon Mars Jupiter Saturn Uranus Neptune Pluto"
        );
        let mut push = <D3 as Dim>::DVec::default();
        let mut mass = 0.0;
        for (_, body) in &all {
            push += body.velocity * body.mass;
            mass += body.mass;
        }
        // Seen from the middle of all masses. What is missing are the asteroids.
        assert!((push / mass).length() < 1e-6);
    }
}
