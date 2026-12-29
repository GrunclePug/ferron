//! How the discs of the Sun and the Moon look: `DiscFace` in `sky.wgsl` is the same.

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Vec2, Vec3};

use super::{Moment, Moon};
use crate::Sun;

/// How bright each place of a disc is, over the mean of all of it. Places are in radii of the disc, with the
/// first number to the right and the second one up.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct Face {
    /// The Sun gets darker to its rim: each band is the cosine there to the power of this.
    rim: [f32; 4],
    /// How the air takes more of the light from lower places: e to the power of this for each radius.
    slope: [f32; 4],
    scale: [f32; 4],
    /// The light of the Sun on the Moon comes from here, with the last number towards the eye.
    from: Vec3,
    /// What the Earth sends to the dark side of the Moon, over the light of the Sun.
    earth: f32,
    /// How high the middle of the disc is over the direction of its lamp, which is the middle of what one sees.
    middle: f32,
    /// How flat the air makes it.
    flat: f32,
    /// Everything lower than this is behind the horizon.
    cut: f32,
    /// 0 if all of it is the same, 1 for the Sun, and 2 for the Moon.
    kind: u32,
    /// The Moon's north.
    north: Vec2,
    pad: Vec2,
}

const _: () = assert!(size_of::<Face>() == 96);

impl Face {
    /// What it is like on the way to another one, unless that is another disc.
    pub fn mix(&self, other: &Self, share: f32) -> Option<Self> {
        let mix = |a: f32, b: f32| a + (b - a) * share;
        let four = |a: [f32; 4], b: [f32; 4]| std::array::from_fn(|i| mix(a[i], b[i]));
        (self.kind == other.kind).then(|| Self {
            rim: four(self.rim, other.rim),
            slope: four(self.slope, other.slope),
            scale: four(self.scale, other.scale),
            from: self.from.lerp(other.from, share),
            earth: mix(self.earth, other.earth),
            middle: mix(self.middle, other.middle),
            flat: mix(self.flat, other.flat),
            cut: mix(self.cut, other.cut),
            kind: self.kind,
            north: self.north.lerp(other.north, share),
            pad: Vec2::ZERO,
        })
    }
}

/// What the air does to a disc on its way to the eye.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Shape {
    /// The same as in [`Face`].
    pub middle: f32,
    pub flat: f32,
    pub cut: f32,
    pub slope: [f32; 4],
}

impl Shape {
    pub fn mix(self, other: Self, share: f32) -> Self {
        let mix = |a: f32, b: f32| a + (b - a) * share;
        Self {
            middle: mix(self.middle, other.middle),
            flat: mix(self.flat, other.flat),
            cut: mix(self.cut, other.cut),
            slope: std::array::from_fn(|i| mix(self.slope[i], other.slope[i])),
        }
    }
}

/// The dark plains of the Moon as circles: degrees to the east and north, and radii (names and sizes by the
/// International Astronomical Union). The largest one, the Ocean of Storms, has three.
const PLAINS: [[f32; 3]; 16] = [
    [-14.9, 34.7, 18.9],
    [18.4, 27.3, 11.1],
    [30.8, 8.4, 14.4],
    [59.1, 16.2, 9.2],
    [53.7, -7.8, 13.9],
    [34.6, -15.2, 5.6],
    [-17.3, -20.6, 11.8],
    [-38.6, -24.5, 6.9],
    [-52.0, 30.0, 15.0],
    [-60.0, 10.0, 15.0],
    [-46.0, -4.0, 13.0],
    [-22.3, -10.5, 5.8],
    [-30.6, 7.8, 8.4],
    [4.1, 13.2, 4.0],
    [-15.0, 57.0, 6.5],
    [12.0, 57.0, 6.5],
];

/// The plains for the shader: directions from the middle of the Moon with the last number towards the Earth, and
/// cosines of the radii.
pub(crate) fn plains() -> [[f32; 4]; 16] {
    PLAINS.map(|plain| {
        let [(east, facing), (north, flat), (_, radius)] =
            plain.map(|degrees| libm::sincosf(degrees.to_radians()));
        [flat * east, north, flat * facing, radius]
    })
}

impl Default for Face {
    fn default() -> Self {
        Self {
            scale: [1.0; 4],
            flat: 1.0,
            cut: -2.0,
            ..Self::zeroed()
        }
    }
}

impl Face {
    /// The Sun with the air in front of it. `rim` are the powers for the bands.
    pub fn sun(rim: [f32; 4], shape: Shape) -> Self {
        Self {
            rim,
            kind: 1,
            ..Self::with(shape)
        }
        .scaled()
    }

    /// The Moon, seen in a direction.
    pub fn moon(moon: &Moon, moment: &Moment, seen: &Sun, shape: Shape) -> Self {
        let disc = disc(seen.towards);
        // The Earth is as full for the Moon as the Moon is new for us. It sends 43% as much light to the Sun as a
        // white disc would, and gets darker like a matte ball.
        let phase = std::f32::consts::PI - moon.phase;
        let (sin, cos) = libm::sincosf(phase);
        let full = (sin + (std::f32::consts::PI - phase) * cos) / std::f32::consts::PI;
        let wide = 6371.0 / moon.far.max(1000.0);
        // The Moon's north is within 1.5° of that of the Earth's way around the Sun.
        let north = disc.transpose() * (moment.stars * super::night::POLE);
        Self {
            from: disc.transpose() * moment.sun.normalize_or(Vec3::Y),
            earth: 0.434 * wide * wide * full,
            north: north.truncate().normalize_or(Vec2::Y),
            kind: 2,
            ..Self::with(shape)
        }
        .scaled()
    }

    fn with(shape: Shape) -> Self {
        Self {
            slope: shape.slope,
            middle: shape.middle,
            flat: shape.flat,
            cut: shape.cut,
            ..Self::default()
        }
    }

    /// Make the mean of the disc 1.
    fn scaled(self) -> Self {
        // The horizon cuts nothing off.
        if self.kind == 1 && self.cut <= self.middle - self.flat {
            return Self {
                scale: std::array::from_fn(|i| 1.0 / self.mean_of_sun(i)),
                ..self
            };
        }
        self.scaled_by_looking()
    }

    /// The mean of a whole Sun in a band, as a series, because a mean over many places takes too long.
    fn mean_of_sun(&self, band: usize) -> f32 {
        let (a, steep) = (0.5 * self.rim[band] + 1.0, self.slope[band] * self.flat);
        let (mut sum, mut next) = (0.0, self.flat / a);
        for i in 1..16_u8 {
            sum += next;
            let i = f32::from(i);
            next *= steep * steep / (4.0 * i * (a + i));
        }
        sum
    }

    fn scaled_by_looking(self) -> Self {
        const RINGS: usize = 24;
        const TURNS: usize = 48;
        let plains = plains();
        let mut sum = [0.0; 4];
        for ring in 0..RINGS {
            let out = ((ring as f32 + 0.5) / RINGS as f32).sqrt();
            for turn in 0..TURNS {
                let turn = (turn as f32 + 0.5 * (ring % 2) as f32) / TURNS as f32;
                let (sin, cos) = libm::sincosf(turn * std::f32::consts::TAU);
                for (sum, part) in sum
                    .iter_mut()
                    .zip(self.at(Vec2::new(cos, sin) * out, &plains))
                {
                    *sum += part / (RINGS * TURNS) as f32;
                }
            }
        }
        Self {
            scale: sum.map(|sum| if sum > 0.0 { 1.0 / sum } else { 0.0 }),
            ..self
        }
    }

    /// How bright a place is, with the numbers of [`plains`].
    pub fn at(&self, at: Vec2, plains: &[[f32; 4]; 16]) -> [f32; 4] {
        if self.kind == 0 {
            return [1.0; 4];
        }
        let place = Vec2::new(at.x, (at.y - self.middle) / self.flat);
        let out = place.length_squared();
        if out >= 1.0 || at.y < self.cut {
            return [0.0; 4];
        }
        let facing = (1.0 - out).sqrt();
        let mut light = [1.0; 4];
        if self.kind == 1 {
            light = self.rim.map(|rim| libm::powf(facing, rim));
        } else {
            // The dust of the Moon sends light back like this (Lommel and Seeliger), so a full Moon is flat.
            let normal = place.extend(facing);
            let lit = normal.dot(self.from).max(0.0);
            let much = lit / (lit + facing) + 0.5 * self.earth;
            let to_north = Vec3::new(
                place.x * self.north.y - place.y * self.north.x,
                place.dot(self.north),
                facing,
            );
            let mut plain = 0.0_f32;
            for &[x, y, z, radius] in plains {
                let inside = to_north.dot(Vec3::new(x, y, z)) - radius;
                plain = plain.max((inside / 0.03 + 0.5).clamp(0.0, 1.0));
            }
            light = light.map(|light| light * much * (1.0 - 0.45 * plain));
        }
        std::array::from_fn(|i| {
            light[i] * self.scale[i] * libm::expf(self.slope[i] * (at.y - self.middle))
        })
    }
}

/// Directions to the right, up, and back to the eye, for a disc in some direction.
pub(crate) fn disc(towards: Vec3) -> Mat3 {
    let side = towards.cross(Vec3::Y).normalize_or(Vec3::X);
    Mat3::from_cols(side, side.cross(towards), -towards)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The mean of a disc is 1, whatever is in front of it, so its lamp gives as much light as before.
    #[test]
    fn a_disc_is_as_bright_as_its_lamp() {
        let whole = Shape {
            flat: 1.0,
            cut: -2.0,
            ..Shape::default()
        };
        let low = Shape {
            middle: -0.2,
            flat: 0.82,
            cut: -0.5,
            slope: [2.5, 1.5, 0.8, 0.5],
        };
        let flat = Shape {
            middle: -0.05,
            flat: 0.94,
            cut: -1.5,
            ..low
        };
        let moment = Moment::at(
            &super::super::Place {
                north: 47.5,
                east: 11.0,
            },
            1_759_400_000.0,
        );
        let moon = moment.moon.expect("there is one");
        let seen = Sun {
            towards: moon.towards,
            light: crate::Bands::ALL,
            radius: 0.0045,
        };
        let rim = [0.6, 0.5, 0.45, 0.4];
        for (name, face) in [
            ("Sun", Face::sun(rim, whole)),
            ("flat Sun", Face::sun(rim, flat)),
            ("low Sun", Face::sun(rim, low)),
            ("Moon", Face::moon(&moon, &moment, &seen, whole)),
        ] {
            const SIDE: usize = 400;
            let plains = plains();
            let place = |i: usize| (i as f32 + 0.5) / SIDE as f32 * 2.0 - 1.0;
            let mut sum = [0.0; 4];
            for i in 0..SIDE * SIDE {
                let at = Vec2::new(place(i % SIDE), place(i / SIDE));
                if at.length_squared() < 1.0 {
                    for (sum, part) in sum.iter_mut().zip(face.at(at, &plains)) {
                        *sum += part * 4.0 / (std::f32::consts::PI * (SIDE * SIDE) as f32);
                    }
                }
            }
            if face.kind == 1 {
                // Looking once more finds nothing to change.
                let more = face.scaled_by_looking().scale;
                for more in more {
                    assert!((more - 1.0).abs() < 2e-3, "{name}: {more}");
                }
            }
            println!("{name}: {sum:?}, middle {:?}", face.at(Vec2::ZERO, &plains));
            for mean in sum {
                assert!((mean - 1.0).abs() < 0.02, "{name}: {sum:?}");
            }
        }
    }
}
