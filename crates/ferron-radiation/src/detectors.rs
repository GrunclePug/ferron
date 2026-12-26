//! What light meets, and large detectors that see the light of fast particles.

use std::f64::consts::TAU;

use crate::dice::Vec3;
use crate::{Body, Matter, RadiationError, Shape, Space};

/// What a surface does with light.
#[derive(Clone, Debug, PartialEq)]
pub enum Finish {
    /// Let it through and throw it back, as the two sides say (Fresnel).
    Clear,
    /// Throw a share back to all sides like paper, and swallow the rest.
    Matte(f32),
    /// Throw a share back like a mirror, and swallow the rest.
    Mirror(f32),
    Sensor(Sensor),
}

/// A surface that sees photons.
#[derive(Clone, Debug, PartialEq)]
pub struct Sensor {
    /// The share that it sees, by wavelength \[nm\], with straight lines between the points and
    /// nothing outside.
    pub sees: Vec<[f64; 2]>,
    /// Of the others, the share that is thrown back like by a mirror.
    pub shine: f32,
    /// How exact its clock is: a standard deviation \[ns\].
    pub blur: f32,
}

impl Sensor {
    /// A large tube behind glass, like the ones of Super-Kamiokande: 22% at 390 nm, where it sees
    /// most, and 70% of what its cathode sets free arrives (Abe et al. 2011, Fukuda et al. 2003). The
    /// rest of the curve is drawn by hand after what such cathodes do.
    pub fn large_tube() -> Self {
        let curve = [
            [280.0, 0.0],
            [300.0, 0.02],
            [320.0, 0.09],
            [340.0, 0.165],
            [360.0, 0.205],
            [390.0, 0.22],
            [420.0, 0.21],
            [450.0, 0.185],
            [480.0, 0.155],
            [510.0, 0.115],
            [540.0, 0.07],
            [580.0, 0.035],
            [620.0, 0.015],
            [660.0, 0.003],
            [700.0, 0.0],
        ];
        Self {
            sees: curve.map(|[nm, share]| [nm, 0.7 * share]).to_vec(),
            shine: 0.2,
            blur: 2.1,
        }
    }

    /// A sensor of IceCube. It sees 10% of the light that meets it from its front at 400 nm (Aartsen et
    /// al. 2013). It looks only down, so half of that is taken here for light from any side. The rest
    /// of the curve is drawn by hand. [`ice_array`](crate::ice_array) says what `larger` is.
    pub fn ice_ball(larger: f64) -> Self {
        let curve = [
            [300.0, 0.0],
            [315.0, 0.01],
            [335.0, 0.06],
            [360.0, 0.11],
            [400.0, 0.1315],
            [440.0, 0.12],
            [480.0, 0.098],
            [520.0, 0.065],
            [560.0, 0.032],
            [600.0, 0.014],
            [650.0, 0.004],
            [690.0, 0.0],
        ];
        Self {
            sees: curve
                .map(|[nm, share]| [nm, 0.5 * 0.9 * 0.85 * share / (larger * larger)])
                .to_vec(),
            shine: 0.0,
            blur: 2.0,
        }
    }

    /// Sees every photon.
    pub fn perfect() -> Self {
        Self {
            sees: vec![[1.0, 1.0], [1e4, 1.0]],
            shine: 0.0,
            blur: 0.0,
        }
    }

    pub fn at(&self, nm: f64) -> f64 {
        let above = self.sees.partition_point(|p| p[0] <= nm);
        if above == 0 || above == self.sees.len() {
            return 0.0;
        }
        let ([x0, y0], [x1, y1]) = (self.sees[above - 1], self.sees[above]);
        y0 + (y1 - y0) * (nm - x0) / (x1 - x0)
    }
}

/// Something with a surface. The matter of its body is inside.
#[derive(Clone, Debug, PartialEq)]
pub struct Thing {
    pub body: Body,
    /// The matter around it, or nothing.
    pub outside: Option<usize>,
    /// Which of [`Scenery::finishes`].
    pub finish: usize,
}

/// Everything that light can meet.
#[derive(Clone, Debug)]
pub struct Scenery {
    pub matters: Vec<Matter>,
    /// They may lie inside each other or touch, but their surfaces mustn't cross.
    pub things: Vec<Thing>,
    pub finishes: Vec<Finish>,
    /// Whether everything stays in the plane z = 0.
    pub flat: bool,
}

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
