//! Crystals with one axis, which split light in two.
//!
//! In such a crystal, light goes on as two waves. The ordinary one has its field at right angles to the
//! axis, and behaves as in glass. The index of the other one depends on its direction, and its light goes
//! another way than its waves do. [`enter`] and [`leave`] find how strong each wave is behind a face, and
//! what is reflected, from Maxwell's equations: along the face, both fields have to be the same on both
//! sides. McClain et al. (1993) and Weidlich and Wilkie (2008) give the same as long formulas. Two
//! equations with two unknown numbers are shorter, and hold for total reflection too.
//!
//! `shaders/volume_crystal.wgsl` does the same in `f32`.

use glam::{DVec3, Vec3};

use super::super::spectrum::Spectrum;
use super::Row;
use super::complex::{Complex, complex};

/// A solid block of a crystal, with nothing else inside. What is around it can't be a crystal.
///
/// Each path goes on as one of the two waves, and they never meet again as waves. So this is for pieces
/// that are thick or cut so that both part. [`Plate`](super::Plate) is for thin ones.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Block {
    /// What it is made of.
    pub crystal: Crystal,
    /// Direction of the axis in the frame of the thing.
    pub axis: Vec3,
    /// What white light looks like after `depth` metres: with its field at right angles to the axis, and
    /// along it. The two differ in ruby and tourmaline (dichroism).
    pub tints: [[f32; 3]; 2],
    /// Metres for the tints.
    pub depth: f32,
    /// Bend light of all colours as green light at 560 nm. Their ways stay together then, which makes much
    /// calmer pictures, but edges have no colours. The two rays still part.
    pub even: bool,
}

impl Block {
    /// A clear one.
    pub const fn clear(crystal: Crystal, axis: Vec3) -> Self {
        Self {
            crystal,
            axis,
            tints: [[1.0; 3]; 2],
            depth: 1.0,
            even: false,
        }
    }

    /// What `volume_crystal.wgsl` reads.
    pub(super) fn rows(&self, lengths: [f64; 4]) -> [Row; 6] {
        let index =
            lengths.map(|length| self.crystal.index(if self.even { 560.0 } else { length }));
        let absorbed = self.tints.map(|tint| {
            let left = Spectrum::colour(tint);
            lengths.map(|length| {
                (-libm::log(left.at(length).max(1e-4)) / f64::from(self.depth.max(1e-6))) as f32
            })
        });
        [
            [6.0, 0.0, 0.0, 0.0],
            self.axis.normalize_or(Vec3::Y).extend(0.0).to_array(),
            index.map(|[ordinary, _]| ordinary as f32),
            index.map(|[_, other]| other as f32),
            absorbed[0],
            absorbed[1],
        ]
    }
}

/// A crystal with one axis, with its two measured indices of refraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Crystal {
    /// Calcite, the clear kind of which is Iceland spar (Ghosh 1999).
    #[default]
    Calcite,
    /// Quartz (Ghosh 1999). It also turns polarised light a little along its axis, which is left out
    /// here.
    Quartz,
    /// Magnesium fluoride (Dodge 1984).
    MagnesiumFluoride,
    /// Sapphire and ruby (Malitson and Dodge 1972).
    Sapphire,
    /// Tourmaline: typical numbers of the clear kinds, the same for all colours.
    Tourmaline,
}

impl Crystal {
    /// Every kind.
    pub const ALL: [Self; 5] = [
        Self::Calcite,
        Self::Quartz,
        Self::MagnesiumFluoride,
        Self::Sapphire,
        Self::Tourmaline,
    ];

    /// Name to show.
    pub fn label(self) -> &'static str {
        match self {
            Self::Calcite => "Calcite",
            Self::Quartz => "Quartz",
            Self::MagnesiumFluoride => "Magnesium fluoride",
            Self::Sapphire => "Sapphire",
            Self::Tourmaline => "Tourmaline",
        }
    }

    /// Index of refraction at a wavelength in nanometres: for the ordinary wave, whose field is at
    /// right angles to the axis, and for a field along the axis.
    pub fn index(self, nanometres: f64) -> [f64; 2] {
        let square = nanometres * nanometres * 1e-6;
        // n² = a + sum of b λ² / (λ² - c), with λ in micrometres.
        let sum = |first: f64, terms: &[[f64; 2]]| {
            let terms = terms.iter().map(|[b, c]| b * square / (square - c));
            libm::sqrt(first + terms.sum::<f64>())
        };
        let squared = |[b, c]: [f64; 2]| [b, c * c];
        match self {
            Self::Calcite => [
                sum(
                    1.733_587_49,
                    &[[0.964_643_45, 1.943_252_03e-2], [1.828_314_54, 120.0]],
                ),
                sum(
                    1.358_596_95,
                    &[[0.824_278_30, 1.066_895_43e-2], [0.144_291_28, 120.0]],
                ),
            ],
            Self::Quartz => [
                sum(
                    1.286_041_41,
                    &[[1.070_440_83, 1.005_859_97e-2], [1.102_022_42, 100.0]],
                ),
                sum(
                    1.288_518_04,
                    &[[1.095_099_24, 1.021_018_64e-2], [1.156_624_75, 100.0]],
                ),
            ],
            Self::MagnesiumFluoride => [
                sum(
                    1.0,
                    &[
                        [0.487_551_08, 0.043_384_08],
                        [0.398_750_31, 0.094_614_42],
                        [2.312_035_3, 23.793_604],
                    ]
                    .map(squared),
                ),
                sum(
                    1.0,
                    &[
                        [0.413_440_23, 0.036_842_62],
                        [0.504_974_99, 0.090_761_62],
                        [2.490_486_2, 23.771_995],
                    ]
                    .map(squared),
                ),
            ],
            Self::Sapphire => [
                sum(
                    1.0,
                    &[
                        [1.431_349_3, 0.072_663_1],
                        [0.650_547_13, 0.119_324_2],
                        [5.341_402_1, 18.028_251],
                    ]
                    .map(squared),
                ),
                sum(
                    1.0,
                    &[
                        [1.503_975_9, 0.074_028_8],
                        [0.550_691_41, 0.121_652_9],
                        [6.592_737_9, 20.072_248],
                    ]
                    .map(squared),
                ),
            ],
            Self::Tourmaline => [1.642, 1.622],
        }
    }

    /// How much larger the second index is than the first.
    pub fn spread(self, nanometres: f64) -> f64 {
        let [ordinary, other] = self.index(nanometres);
        other - ordinary
    }
}

/// How far the extraordinary wave falls behind the ordinary one in a plate of a crystal, in radians,
/// for light from air.
///
/// `cosine` is that of the angle between the light and the normal of the plate. `down` is the part of
/// the axis of the crystal along the normal, into the plate, and `beside` the part along the light's
/// way across the plate.
pub fn delay(
    [ordinary, other]: [f64; 2],
    thickness: f64,
    metres: f64,
    cosine: f64,
    [down, beside]: [f64; 2],
) -> f64 {
    let square = 1.0 - cosine * cosine;
    let first = libm::sqrt(ordinary * ordinary - square);
    // The wave k = (flat, z) with (k c)² (1 / no² - 1 / ne²) + k² / ne² = 1.
    let more = other * other / (ordinary * ordinary) - 1.0;
    let across = beside * libm::sqrt(square);
    let a = 1.0 + more * down * down;
    let b = more * down * across;
    let c = square + more * across * across - other * other;
    let second = (libm::sqrt(b * b - a * c) - b) / a;
    std::f64::consts::TAU * thickness / metres * (second - first)
}

/// Which of the two waves in a crystal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wave {
    /// Its field is at right angles to the axis.
    Ordinary,
    /// The other one.
    Other,
}

/// A field in space with complex parts.
type Field = [Complex; 3];

fn dot(a: Field, b: DVec3) -> Complex {
    a[0] * b.x + a[1] * b.y + a[2] * b.z
}

fn cross(a: Field, b: Field) -> Field {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// One of the waves in a crystal, as the fields of a wave with some strength.
#[derive(Debug, Clone, Copy)]
struct Beam {
    electric: Field,
    magnetic: Field,
}

impl Beam {
    /// The wave whose direction has the part `flat` along a face, and which carries its light towards
    /// `into`, at right angles to the face. All directions are times the index.
    fn new(wave: Wave, index: [f64; 2], axis: DVec3, flat: DVec3, into: DVec3) -> Self {
        let [o2, e2] = index.map(|n| n * n);
        let square = flat.length_squared();
        let deep = match wave {
            Wave::Ordinary => complex(o2 - square, 0.0).fading_root(),
            Wave::Other => {
                // (k c)² (1 / no² - 1 / ne²) + k² / ne² = 1. Of both solutions, one carries light away.
                let more = e2 / o2 - 1.0;
                let (beside, down) = (flat.dot(axis), into.dot(axis));
                let a = 1.0 + more * down * down;
                let b = more * beside * down;
                let c = square + more * beside * beside - e2;
                (complex(b * b - a * c, 0.0).fading_root() - b.into()) * (1.0 / a)
            }
        };
        let k = [flat.x, flat.y, flat.z];
        let into = into.to_array();
        let k: Field = std::array::from_fn(|i| deep * into[i] + k[i].into());
        let along = dot(k, axis);
        let c: Field = axis.to_array().map(Complex::from);
        let ordinary = cross(k, c);
        // Along the axis, both waves are the same, and any two directions will do.
        let electric = if ordinary.iter().map(|part| part.square()).sum::<f64>() < 1e-12 {
            let side = axis.any_orthonormal_vector();
            let side = match wave {
                Wave::Ordinary => side,
                Wave::Other => axis.cross(side),
            };
            side.to_array().map(Complex::from)
        } else {
            match wave {
                Wave::Ordinary => ordinary,
                Wave::Other => std::array::from_fn(|i| k[i] * along - c[i] * o2),
            }
        };
        Self {
            electric,
            magnetic: cross(k, electric),
        }
    }

    /// Direction in which light goes, times its strength.
    fn flow(&self) -> DVec3 {
        let flow = cross(self.electric, self.magnetic.map(Complex::conj));
        DVec3::from_array(flow.map(|part| part.re))
    }

    /// Its electric field along `side`, its magnetic one along `ahead`, and the same the other way round.
    fn along(&self, side: DVec3, ahead: DVec3) -> [Complex; 4] {
        [
            dot(self.electric, side),
            dot(self.magnetic, ahead),
            dot(self.electric, ahead),
            dot(self.magnetic, side),
        ]
    }
}

/// `a x + b y = right`, for two equations.
fn solve(a: [Complex; 2], b: [Complex; 2], right: [Complex; 2]) -> [Complex; 2] {
    let whole = a[0] * b[1] - a[1] * b[0];
    [
        (right[0] * b[1] - right[1] * b[0]) / whole,
        (a[0] * right[1] - a[1] * right[0]) / whole,
    ]
}

/// The direction across the plane of the light, and the one ahead along the face.
fn frame(along: DVec3, normal: DVec3) -> [DVec3; 2] {
    let side = along.cross(normal);
    let side = if side.length_squared() > 1e-12 {
        side.normalize()
    } else {
        along.any_orthonormal_vector()
    };
    let ahead = normal.cross(side);
    [side, ahead]
}

/// Light that arrives at a crystal from outside.
#[derive(Debug, Clone, Copy)]
pub struct Entered {
    /// Direction across the plane of the light. The other part of a field is along its direction × this.
    pub side: DVec3,
    /// Reflected field across and within the plane, for each of these two parts of the field in front.
    pub reflected: [[Complex; 2]; 2],
    /// Strength of the ordinary and of the other wave, for the same two parts. Their squares are parts of
    /// the light.
    pub through: [[Complex; 2]; 2],
    /// The ways that the light of both goes.
    pub ways: [DVec3; 2],
}

/// Light arrives along `along` from a medium with the index `outside`, whose side the `normal` points to.
pub fn enter(outside: f64, index: [f64; 2], axis: DVec3, normal: DVec3, along: DVec3) -> Entered {
    let [side, ahead] = frame(along, normal);
    let flat = outside * (along - along.dot(normal) * normal);
    let deep = outside * -along.dot(normal);
    // The sign of `(into × side) · ahead`.
    let turn = (-normal).cross(side).dot(ahead);
    let beams =
        [Wave::Ordinary, Wave::Other].map(|wave| Beam::new(wave, index, axis, flat, -normal));
    let [first, second] = beams.map(|beam| {
        let [es, ha, ea, hs] = beam.along(side, ahead);
        [
            ha + es * (deep * turn),
            ea - hs * (deep * turn / (outside * outside)),
        ]
    });
    let mut entered = Entered {
        side,
        reflected: [[Complex::ZERO; 2]; 2],
        through: [[Complex::ZERO; 2]; 2],
        ways: beams.map(|beam| beam.flow().normalize_or_zero()),
    };
    for part in 0..2 {
        let right = if part == 0 {
            [(2.0 * deep * turn).into(), Complex::ZERO]
        } else {
            [Complex::ZERO, (2.0 * deep * turn / outside).into()]
        };
        let strong = solve(first, second, right);
        let mut sum = [Complex::ZERO; 2];
        for (which, (beam, strong)) in beams.iter().zip(strong).enumerate() {
            let [es, _, _, hs] = beam.along(side, ahead);
            sum[0] += es * strong;
            sum[1] += hs * strong * (-1.0 / outside);
            let flow = (beam.flow().dot(-normal) / deep).max(0.0);
            entered.through[which][part] = strong * libm::sqrt(flow);
        }
        sum[part] += Complex::from(-1.0);
        entered.reflected[0][part] = sum[0];
        entered.reflected[1][part] = sum[1];
    }
    entered
}

/// Light that arrives at the face of a crystal from inside.
#[derive(Debug, Clone, Copy)]
pub struct Left {
    /// Direction across the plane of the light outside.
    pub side: DVec3,
    /// The field outside across and within the plane. The sum of the squares is a part of the light.
    pub through: [Complex; 2],
    /// Direction outside. Zero if no light gets there.
    pub way: DVec3,
    /// Part of the light that goes on as the ordinary and as the other wave.
    pub reflected: [f64; 2],
    /// Their ways.
    pub ways: [DVec3; 2],
}

/// The light of a wave arrives along `along` at a face whose `normal` points to a medium with the index
/// `outside`.
pub fn leave(
    outside: f64,
    index: [f64; 2],
    axis: DVec3,
    normal: DVec3,
    wave: Wave,
    along: DVec3,
) -> Left {
    let front = front_of(index, axis, wave, along);
    let flat = front - front.dot(normal) * normal;
    let coming = Beam::new(wave, index, axis, flat, normal);
    let square = flat.length_squared();
    let ahead = if square > 1e-12 {
        flat / libm::sqrt(square)
    } else {
        normal.any_orthonormal_vector()
    };
    // The same frame as that of light outside along `ahead` and `normal`.
    let side = ahead.cross(normal);
    let deep = complex(outside * outside - square, 0.0).fading_root();
    let turn = normal.cross(side).dot(ahead);
    let equations = |beam: &Beam| {
        let [es, ha, ea, hs] = beam.along(side, ahead);
        [
            ha - es * deep * turn,
            ea + hs * deep * (turn / (outside * outside)),
        ]
    };
    let beams =
        [Wave::Ordinary, Wave::Other].map(|wave| Beam::new(wave, index, axis, flat, -normal));
    let [first, second] = beams.each_ref().map(equations);
    let right = equations(&coming).map(|part| -part);
    let strong = solve(first, second, right);
    let whole = coming.flow().dot(normal);
    let [mut es, _, _, mut hs] = coming.along(side, ahead);
    for (beam, strong) in beams.iter().zip(strong) {
        let own = beam.along(side, ahead);
        es += own[0] * strong;
        hs += own[3] * strong;
    }
    let scale = libm::sqrt((deep.re / whole).max(0.0));
    Left {
        side,
        through: [es * scale, hs * (-scale / outside)],
        way: if deep.re > 0.0 {
            (flat + deep.re * normal) / outside
        } else {
            DVec3::ZERO
        },
        reflected: std::array::from_fn(|i| {
            (strong[i].square() * beams[i].flow().dot(-normal) / whole).max(0.0)
        }),
        ways: beams.map(|beam| beam.flow().normalize_or_zero()),
    }
}

/// Direction of the waves whose light goes along `along`, times their index.
pub fn front_of(index: [f64; 2], axis: DVec3, wave: Wave, along: DVec3) -> DVec3 {
    let [o2, e2] = index.map(|n| n * n);
    match wave {
        Wave::Ordinary => index[0] * along,
        Wave::Other => {
            let down = along.dot(axis) * axis;
            let across = along - down;
            (e2 * across + o2 * down)
                / libm::sqrt(e2 * across.length_squared() + o2 * down.length_squared())
        }
    }
}

/// How much brighter light gets inside only because its rays come closer together: the square of the
/// index for glass. For the other wave, it is one over the curvature of the surface that all its waves
/// `k` form.
pub fn crowding(index: [f64; 2], axis: DVec3, wave: Wave, along: DVec3) -> f64 {
    let [o2, e2] = index.map(|n| n * n);
    match wave {
        Wave::Ordinary => o2,
        Wave::Other => {
            let down = along.dot(axis) * along.dot(axis);
            let square = o2 * down + e2 * (1.0 - down);
            e2 * e2 * o2 / (square * square)
        }
    }
}

#[cfg(test)]
mod tests {
    use ferron_core::random_at;

    use super::super::Needs;
    use super::super::check;
    use super::super::polar::Surface;
    use super::*;

    /// Random numbers from 0 to 1.
    fn random(index: u32) -> [f64; 4] {
        let pair = |stream| {
            random_at([7, stream], [index, 0]).map(|bits| f64::from(bits) / 4_294_967_296.0)
        };
        let ([a, b], [c, d]) = (pair(0), pair(1));
        [a, b, c, d]
    }

    fn direction(a: f64, b: f64) -> DVec3 {
        let down = 2.0 * a - 1.0;
        let (wide, turn) = ((1.0 - down * down).sqrt(), std::f64::consts::TAU * b);
        DVec3::new(wide * libm::cos(turn), wide * libm::sin(turn), down)
    }

    /// Inside and outside of calcite, from the thin side and from a dense liquid around it.
    const CASES: [(f64, [f64; 2]); 3] = [
        (1.0, [1.658, 1.486]),
        (1.0, [1.544, 1.553]),
        (1.9, [1.658, 1.486]),
    ];

    #[test]
    fn no_light_is_lost_at_a_face() {
        let mut worst = 0.0_f64;
        for (outside, index) in CASES {
            for case in 0..500 {
                let [a, b, c, d] = random(case);
                let (axis, along) = (direction(a, b), direction(c, d));
                let normal = DVec3::Y * -along.y.signum();
                let entered = enter(outside, index, axis, normal, along);
                // For the two parts of the field, and for one that goes around.
                for field in [
                    [Complex::ONE, Complex::ZERO],
                    [Complex::ZERO, Complex::ONE],
                    [Complex::ONE * 0.6, Complex::I * 0.8],
                ] {
                    let part = |row: [Complex; 2]| (row[0] * field[0] + row[1] * field[1]).square();
                    let sum: f64 = (entered.reflected.iter())
                        .chain(&entered.through)
                        .map(|row| part(*row))
                        .sum();
                    worst = worst.max((sum - 1.0).abs());
                }
                for wave in [Wave::Ordinary, Wave::Other] {
                    let left = leave(outside, index, axis, -normal, wave, along);
                    let sum = left.reflected.iter().sum::<f64>()
                        + left.through.iter().map(|part| part.square()).sum::<f64>();
                    worst = worst.max((sum - 1.0).abs());
                }
            }
        }
        println!("light lost or made at a face: {worst:.1e}");
        assert!(worst < 1e-10);
    }

    /// The way back is as easy as the way there, so paths from the eye can use the same functions.
    #[test]
    fn light_goes_both_ways_alike() {
        let mut worst = [0.0_f64; 2];
        for (outside, index) in CASES {
            for case in 0..500 {
                let [a, b, c, d] = random(case);
                let (axis, along) = (direction(a, b), direction(c, d));
                let normal = DVec3::Y * -along.y.signum();
                let entered = enter(outside, index, axis, normal, along);
                for (which, wave) in [Wave::Ordinary, Wave::Other].into_iter().enumerate() {
                    let there = entered.through[which].map(|part| part.square());
                    if there[0] + there[1] < 1e-9 {
                        continue;
                    }
                    let left = leave(outside, index, axis, normal, wave, -entered.ways[which]);
                    let back = left.through.map(|part| part.square());
                    worst[0] = worst[0]
                        .max((there[0] - back[0]).abs())
                        .max((there[1] - back[1]).abs());
                    worst[1] = worst[1].max((left.way + along).length());
                }
            }
        }
        println!(
            "there and back differ by {:.1e}, the direction by {:.1e}",
            worst[0], worst[1]
        );
        assert!(worst[0] < 1e-10 && worst[1] < 1e-7);
    }

    #[test]
    fn a_crystal_that_isnt_one_is_glass() {
        let index = 1.5;
        for degrees in [0.0_f64, 30.0, 70.0] {
            let angle = degrees.to_radians();
            let along = DVec3::new(libm::sin(angle), -libm::cos(angle), 0.0);
            let axis = DVec3::new(0.3, 0.5, 0.7).normalize();
            let entered = enter(1.0, [index, index + 1e-9], axis, DVec3::Y, along);
            let glass = Surface::new(1.0, index.into(), libm::cos(angle));
            let sums = [0, 1].map(|part| {
                (entered.through.iter())
                    .map(|row| row[part].square())
                    .sum::<f64>()
            });
            let right = [1.0 - glass.rs.square(), 1.0 - glass.rp.square()];
            println!("{degrees} degrees: {sums:.6?}, should be {right:.6?}");
            for part in 0..2 {
                assert!((sums[part] - right[part]).abs() < 1e-7);
            }
            // The field within the plane keeps its sign as in `Surface`.
            assert!((entered.reflected[0][0] - glass.rs).abs() < 1e-7);
            assert!((entered.reflected[1][1] - glass.rp).abs() < 1e-7);
            assert!(entered.reflected[0][1].abs() < 1e-7);
        }
    }

    /// With the axis across the plane of the light, each part of the field sees one index, and Snell's law
    /// holds for both rays.
    #[test]
    fn both_rays_bend_by_their_own_index() {
        let index = Crystal::Calcite.index(589.3);
        let sine = 0.8;
        let along = DVec3::new(sine, -0.6, 0.0);
        let entered = enter(1.0, index, DVec3::Z, DVec3::Y, along);
        for (way, index) in entered.ways.iter().zip(index) {
            println!("sine inside {:.6}, should be {:.6}", way.x, sine / index);
            assert!((way.x - sine / index).abs() < 1e-12);
        }
        let surfaces = index.map(|index| Surface::new(1.0, index.into(), 0.6));
        // The other wave has its field along the axis, which is across the plane.
        let [ordinary, other] = entered.through.map(|row| row.map(|part| part.square()));
        assert!((other[0] - (1.0 - surfaces[1].rs.square())).abs() < 1e-12 && other[1] < 1e-20);
        assert!(
            (ordinary[1] - (1.0 - surfaces[0].rp.square())).abs() < 1e-12 && ordinary[0] < 1e-20
        );
    }

    /// Straight down onto a natural face of calcite, whose normal is 44.6 degrees from the axis, one ray
    /// goes on straight. The other one leans by the well-known 6.2 degrees.
    #[test]
    fn the_second_ray_leans_in_calcite() {
        let index = Crystal::Calcite.index(589.3);
        let angle = 44.6_f64.to_radians();
        let axis = DVec3::new(libm::sin(angle), libm::cos(angle), 0.0);
        let entered = enter(1.0, index, axis, DVec3::Y, DVec3::NEG_Y);
        let [ordinary, other] = entered.ways;
        let lean = libm::atan2(other.x.abs(), -other.y).to_degrees();
        let [o2, e2] = index.map(|n| n * n);
        let tan = libm::tan(angle);
        let right = libm::atan((o2 - e2) * tan / (e2 + o2 * tan * tan)).to_degrees();
        println!("the other ray leans by {lean:.4} degrees, should be {right:.4}");
        assert!((ordinary - DVec3::NEG_Y).length() < 1e-12);
        assert!((lean - right).abs() < 1e-9 && (lean - 6.2).abs() < 0.05);
    }

    #[test]
    fn crowding_is_what_rays_do() {
        // How much of the surface of all waves belongs to a small patch of directions of light.
        let index = Crystal::Calcite.index(550.0);
        let axis = DVec3::new(0.3, 0.8, -0.5).normalize();
        for case in 0..20 {
            let [a, b, ..] = random(case);
            let along = direction(a, b);
            let (x, y) = along.any_orthonormal_pair();
            let step = 1e-5;
            let at = |by: DVec3| front_of(index, axis, Wave::Other, (along + by).normalize());
            let dx = (at(step * x) - at(-step * x)) / (2.0 * step);
            let dy = (at(step * y) - at(-step * y)) / (2.0 * step);
            let found = dx.cross(dy).length();
            let right = crowding(index, axis, Wave::Other, along);
            assert!((found / right - 1.0).abs() < 1e-6, "{found} {right}");
        }
    }

    #[test]
    fn the_shader_agrees_at_faces() {
        let block = Block::clear(Crystal::Calcite, Vec3::Y);
        let length = 550.0;
        let index = block.crystal.index(length);
        let mut inputs = Vec::new();
        let mut right = [Vec::new(), Vec::new(), Vec::new()];
        for case in 0..400 {
            let [a, b, c, d] = random(case);
            let (axis, along) = (direction(a, b).as_vec3(), direction(c, d).as_vec3());
            let normal = DVec3::Y * -f64::from(along.y).signum();
            let (axis64, along64) = (axis.as_dvec3(), along.as_dvec3());
            inputs.push([axis.extend(0.0).to_array(), along.extend(0.0).to_array()]);
            let entered = enter(1.0, index, axis64, normal, along64);
            let field = [complex(0.6, 0.0), complex(0.0, 0.8)];
            let parts = entered
                .through
                .map(|row| (row[0] * field[0] + row[1] * field[1]).square());
            right[0].push([parts[0], parts[1], entered.ways[1].x, entered.ways[1].z]);
            right[0].push([
                (entered.reflected[0][0] * field[0] + entered.reflected[0][1] * field[1]).square(),
                (entered.reflected[1][0] * field[0] + entered.reflected[1][1] * field[1]).square(),
                entered.ways[0].x,
                entered.ways[1].y,
            ]);
            for (which, wave) in [Wave::Ordinary, Wave::Other].into_iter().enumerate() {
                let left = leave(1.0, index, axis64, -normal, wave, along64);
                let through = left.through.map(|part| part.square());
                right[1 + which].push([
                    left.reflected[0],
                    left.reflected[1],
                    through[0],
                    through[1],
                ]);
                right[1 + which].push([left.ways[0].x, left.ways[1].z, left.way.x, left.way.z]);
            }
        }
        let needs = Needs {
            polar: true,
            crystals: true,
            ..Needs::default()
        };
        let common = "
            let index = vec2(tables[2].x, tables[3].x);
            let normal = vec3(0.0, -sign(b.y), 0.0);";
        let entering = format!(
            "{common}
            let e = enter_crystal(1.0, index, a.xyz, normal, b.xyz);
            let f = array(vec2(0.6, 0.0), vec2(0.0, 0.8));
            let o = c_mul(e.ordinary[0], f[0]) + c_mul(e.ordinary[1], f[1]);
            let x = c_mul(e.other[0], f[0]) + c_mul(e.other[1], f[1]);
            let s = c_mul(e.across[0], f[0]) + c_mul(e.across[1], f[1]);
            let p = c_mul(e.within[0], f[0]) + c_mul(e.within[1], f[1]);
            out[0] = vec4(dot(o, o), dot(x, x), e.other_way.x, e.other_way.z);
            out[1] = vec4(dot(s, s), dot(p, p), e.ordinary_way.x, e.other_way.y);"
        );
        let leaving = |wave: u32| {
            format!(
                "{common}
                let l = leave_crystal(1.0, index, a.xyz, -normal, {wave}u, b.xyz);
                out[0] = vec4(l.reflected, dot(l.across, l.across), dot(l.within, l.within));
                out[1] = vec4(l.ordinary_way.x, l.other_way.z, l.way.x, l.way.z);"
            )
        };
        let rows = block.rows([length; 4]);
        for (name, body, right) in [
            ("entering", entering, &right[0]),
            ("leaving, ordinary", leaving(1), &right[1]),
            ("leaving, other", leaving(2), &right[2]),
        ] {
            let found = check::run(needs, &rows, &inputs, &body);
            let mut off: Vec<f64> = (found.as_flattened().iter().zip(right))
                .map(|(found, right)| check::worst(&[*found], &[*right]))
                .collect();
            off.sort_by(f64::total_cmp);
            // Close to total reflection, light changes faster than f32 can tell.
            let (most, worst) = (off[off.len() * 98 / 100], off[off.len() - 1]);
            println!("{name}: 98% are off by less than {most:.1e}, the worst by {worst:.1e}");
            assert!(most < 1e-4 && worst < 2e-2, "{name}");
        }
    }

    /// The usual numbers for the yellow light of sodium, to the digits on which tables agree.
    #[test]
    fn indices_match_the_tables() {
        for (crystal, ordinary, other) in [
            (Crystal::Calcite, 1.658, 1.486),
            (Crystal::Quartz, 1.544, 1.553),
            (Crystal::MagnesiumFluoride, 1.378, 1.390),
            (Crystal::Sapphire, 1.768, 1.760),
        ] {
            let found = crystal.index(589.3);
            println!("{}: {found:?}", crystal.label());
            assert!((found[0] - ordinary).abs() < 6e-4, "{crystal:?} {found:?}");
            assert!((found[1] - other).abs() < 6e-4, "{crystal:?} {found:?}");
        }
    }
}
