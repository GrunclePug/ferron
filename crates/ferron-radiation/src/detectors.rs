//! Large detectors that see the light of fast particles.

use std::f64::consts::TAU;

use crate::dice::Vec3;
use crate::{Body, Finish, Matter, RadiationError, Scenery, Sensor, Shape, Space, Thing};

/// Something that shines when particles come through, with sensors in it.
#[derive(Clone, Debug)]
pub struct Detector {
    /// Matter 0 is what shines, and thing 0 is its border.
    pub scenery: Scenery,
    /// Where the sensors are, by their numbers.
    pub sensors: Vec<Vec3>,
}

impl Detector {
    /// The same for particles, which only meet what shines.
    ///
    /// # Errors
    ///
    /// If the matter isn't one that particles can go through.
    pub fn space(&self) -> Result<Space, RadiationError> {
        let mut space = Space::new(
            self.scenery.matters[..1].to_vec(),
            vec![self.scenery.things[0].body],
        )?;
        space.flat = self.scenery.flat;
        Ok(space)
    }
}

/// A tank that stands upright along z, with sensors on its walls.
#[derive(Clone, Debug, PartialEq)]
pub struct Tank {
    pub radius: f64,
    pub half_height: f64,
    /// From the middle of one sensor to the next \[m\].
    pub spacing: f64,
    /// Of a sensor \[m\], and how far it stands out from the wall.
    pub size: [f64; 2],
    pub sensor: Sensor,
    /// The share of light that the wall between the sensors throws back.
    pub wall: f32,
    /// Sensors on the top and the bottom together. The ones furthest from the middle are left out.
    pub ends: Option<usize>,
}

impl Tank {
    /// Super-Kamiokande: 11,129 tubes of 50 cm at their real distances (Fukuda et al. 2003, Abe et
    /// al. 2014). Where exactly the outermost ones on top and bottom are isn't in these papers.
    pub fn large() -> Self {
        Self {
            radius: 16.9,
            half_height: 18.1,
            spacing: 0.707,
            size: [0.254, 0.19],
            sensor: Sensor::large_tube(),
            wall: 0.04,
            ends: Some(11_129 - 7650),
        }
    }

    pub fn detector(&self, water: Matter, flat: bool) -> Detector {
        let columns = libm::round(TAU * self.radius / self.spacing) as usize;
        let rows = libm::floor(2.0 * self.half_height / self.spacing) as usize;
        let mut sensors: Vec<(Vec3, Vec3)> = vec![];
        for row in 0..if flat { 1 } else { rows } {
            let z = if flat {
                0.0
            } else {
                (row as f64 - 0.5 * (rows - 1) as f64) * self.spacing
            };
            for column in 0..columns {
                let (sin, cos) = libm::sincos(TAU * (column as f64 + 0.5) / columns as f64);
                sensors.push(([self.radius * cos, self.radius * sin, z], [-cos, -sin, 0.0]));
            }
        }
        if !flat {
            let most = (self.radius / self.spacing) as i32 + 1;
            let mut places: Vec<(i32, [i32; 2])> = (-most..=most)
                .flat_map(|x| (-most..=most).map(move |y| (x * x + y * y, [x, y])))
                .filter(|(far, _)| {
                    libm::sqrt(f64::from(*far)) * self.spacing + 0.8 * self.size[0] < self.radius
                })
                .collect();
            places.sort_unstable();
            let ends = self.ends.unwrap_or(2 * places.len());
            for (count, side) in [(ends.div_ceil(2), 1.0), (ends / 2, -1.0)] {
                sensors.extend(places.iter().take(count).map(|(_, [x, y])| {
                    let at = [
                        f64::from(*x) * self.spacing,
                        f64::from(*y) * self.spacing,
                        side * self.half_height,
                    ];
                    (at, [0.0, 0.0, -side])
                }));
            }
        }
        let [wide, deep] = self.size;
        let mut things = vec![Thing {
            body: Body::tube(0, self.radius, self.half_height),
            outside: None,
            finish: 0,
        }];
        things.extend(sensors.iter().map(|(at, inwards)| {
            Thing {
                body: Body::new(Shape::Ball, 0, [wide, wide, deep])
                    .pointed(*inwards)
                    .at(*at),
                outside: Some(0),
                finish: 1,
            }
        }));
        Detector {
            scenery: Scenery {
                matters: vec![water],
                things,
                finishes: vec![
                    Finish::Matte(self.wall),
                    Finish::Sensor(self.sensor.clone()),
                ],
                flat,
            },
            sensors: sensors.into_iter().map(|(at, _)| at).collect(),
        }
    }
}

/// A cubic kilometre of ice with 5160 sensors on 86 strings along z, like IceCube (Aartsen et al.
/// 2013): 78 strings 125 m apart with a sensor every 17 m, and eight closer together in the lower
/// middle. The middle is at 0.
///
/// So few photons meet a sensor of 33 cm that the sensors here are `larger` times as wide, and see
/// that much squared less of what meets them, as others do it as well (Chirkin 2013). Light arrives a
/// little too early then: by no more than it needs for the larger radius.
pub fn ice_array(ice: Matter, larger: f64) -> Detector {
    const SPACING: f64 = 125.0;
    let mut strings: Vec<([f64; 2], f64, f64)> = vec![];
    // Rows of a hexagon that lacks a corner.
    let rows = [6_i32, 7, 8, 9, 10, 10, 9, 8, 7, 4];
    let mut start = 0.0;
    for (row, count) in rows.into_iter().enumerate() {
        // Each row begins half a step before or after the last one.
        if row > 0 {
            start += if row < 5 { -0.5 } else { 0.5 };
        }
        for i in 0..count {
            let x = (start + f64::from(i) - 2.5) * SPACING;
            let y = (row as f64 - 4.5) * SPACING * 0.75_f64.sqrt();
            strings.push(([x, y], 17.0, 0.0));
        }
    }
    for i in 0..8 {
        let (sin, cos) = libm::sincos(TAU * f64::from(i) / 8.0);
        strings.push(([60.0 * cos, 60.0 * sin], 7.0, -290.0));
    }
    let radius = 0.1651 * larger;
    let sensors: Vec<Vec3> = strings
        .iter()
        .flat_map(|([x, y], step, middle)| {
            (0..60).map(move |i| [*x, *y, middle + (29.5 - f64::from(i)) * step])
        })
        .collect();
    let mut things = vec![Thing {
        body: Body::tube(0, 900.0, 800.0),
        outside: None,
        finish: 0,
    }];
    things.extend(sensors.iter().map(|at| Thing {
        body: Body::ball(0, radius).at(*at),
        outside: Some(0),
        finish: 1,
    }));
    Detector {
        scenery: Scenery {
            matters: vec![ice],
            things,
            finishes: vec![Finish::Clear, Finish::Sensor(Sensor::ice_ball(larger))],
            flat: false,
        },
        sensors,
    }
}
