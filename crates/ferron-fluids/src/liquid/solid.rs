//! Walls, obstacles and other solid things in a liquid.

use std::f32::consts::PI;

use bytemuck::{Pod, Zeroable};
use ferron_core::Dim;
use ferron_core::glam::{Mat3, Quat, Vec3};

use super::kernel::{self, REACH};
use super::settings::{narrow, widen};

/// Most solids at once.
pub const MAX_SOLIDS: usize = 256;

/// Something solid, made of samples all over its surface.
///
/// The samples are the middles of particles as large as those of the liquid. So the surface that
/// the liquid touches is half a distance between particles further out. The functions here take
/// care of that. One layer is enough, about as dense as the liquid. Each sample counts for as much
/// volume as it has to itself (Akinci et al. 2012), so uneven ones are fine.
#[derive(Clone, Debug, PartialEq)]
pub struct Solid<D: Dim> {
    /// Where the samples are, as seen from the solid itself.
    pub samples: Vec<D::Vec>,
    /// The angle at which a drop meets the surface, in radians. 0 if the liquid spreads out as far
    /// as it can, and pi if it rolls off. Only matters with surface tension.
    pub contact_angle: f32,
    /// How much the liquid sticks to the surface. 1 if it can't slide along it at all, as real
    /// liquids do, and 0 if nothing slows it down.
    pub grip: f32,
    /// Where it is at first, and how it moves.
    pub motion: Motion<D>,
    /// What the liquid needs to know to move it. Without this, only the program does.
    pub free: Option<Free<D>>,
}

/// A solid that floats, sinks and gets washed away.
///
/// How fast it moves is found together with the pressure of the liquid, so nothing goes wrong if it
/// is much lighter than the liquid. Solids don't notice each other, though: that is what
/// `ferron-coupling` is for, where they are bodies of a physics engine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Free<D: Dim> {
    /// One divided by the mass, for each axis of the world. 0 for those it can't move along.
    pub inverse_mass: D::Vec,
    /// The inverse of the inertia around the centre of mass, as seen from the solid. In 2D only the
    /// number for turning around z counts.
    pub inverse_inertia: Mat3,
    /// The centre of mass, as seen from the solid.
    pub middle: D::Vec,
    /// How much faster it gets each second because of everything but the liquid, such as gravity.
    pub pull: D::Vec,
    /// How much faster it turns each second because of that.
    pub twist: Vec3,
}

impl<D: Dim> Free<D> {
    /// Something with this mass and inertia around its origin, in this gravity. An inertia of zero
    /// is for solids that can't turn.
    pub fn new(mass: f32, inertia: Mat3, gravity: D::Vec) -> Self {
        let inverse_inertia = if inertia == Mat3::ZERO {
            inertia
        } else {
            inertia.inverse()
        };
        Self {
            inverse_mass: D::vec(|_| 1.0 / mass),
            inverse_inertia,
            middle: D::vec(|_| 0.0),
            pull: gravity,
            twist: Vec3::ZERO,
        }
    }
}

/// Where a solid is and how it moves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Motion<D: Dim> {
    /// Where its origin is.
    pub place: D::Vec,
    /// How it is turned. In 2D only around z.
    pub turn: Quat,
    /// How fast its origin moves.
    pub velocity: D::Vec,
    /// How fast it turns, in radians per second around each axis. In 2D only z counts.
    pub spin: Vec3,
}

impl<D: Dim> Default for Motion<D> {
    fn default() -> Self {
        Self {
            place: D::vec(|_| 0.0),
            turn: Quat::IDENTITY,
            velocity: D::vec(|_| 0.0),
            spin: Vec3::ZERO,
        }
    }
}

impl<D: Dim> Motion<D> {
    /// Whether it stays where it is.
    pub fn still(&self) -> bool {
        self.spin == Vec3::ZERO && self.velocity == D::vec(|_| 0.0)
    }

    /// Where it is after `time`.
    pub fn after(&self, time: f32) -> Self {
        let turned = self.spin * time;
        let angle = turned.length();
        let turn = if angle > 0.0 {
            let half = angle / 2.0;
            let axis = turned / angle * libm::sinf(half);
            let by = Quat::from_xyzw(axis.x, axis.y, axis.z, libm::cosf(half));
            (by * self.turn).normalize()
        } else {
            self.turn
        };
        Self {
            place: self.place + self.velocity * time,
            turn,
            ..*self
        }
    }
}

/// What the liquid did to a solid.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Load {
    /// Force times time, in newton seconds.
    pub impulse: Vec3,
    /// The same for turning around the origin of the solid, in newton metre seconds. In 2D only z
    /// counts.
    pub turning: Vec3,
}

/// `Pose` in `solids.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct Pose {
    place: [f32; 4],
    turn: [f32; 4],
    velocity: [f32; 4],
    spin: [f32; 4],
}

impl Pose {
    pub(crate) fn motion<D: Dim>(&self) -> Motion<D> {
        let three = |v: [f32; 4]| Vec3::new(v[0], v[1], v[2]);
        Motion {
            place: narrow::<D>(three(self.place)),
            turn: Quat::from_array(self.turn),
            velocity: narrow::<D>(three(self.velocity)),
            spin: three(self.spin),
        }
    }
}

/// `Freedom` in `free.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct Freedom {
    inverse_mass: [f32; 4],
    middle: [f32; 4],
    inverse_inertia: [[f32; 4]; 3],
    pull: [f32; 4],
    twist: [f32; 4],
}

impl Freedom {
    pub(crate) fn new<D: Dim>(free: Option<&Free<D>>) -> Self {
        let Some(free) = free else {
            return Self::default();
        };
        let flat = D::AXES == 2;
        let twist = if flat {
            Vec3::new(0.0, 0.0, free.twist.z)
        } else {
            free.twist
        };
        Self {
            inverse_mass: widen::<D>(free.inverse_mass).extend(1.0).to_array(),
            middle: widen::<D>(free.middle).extend(0.0).to_array(),
            inverse_inertia: std::array::from_fn(|axis| {
                let row = free.inverse_inertia.row(axis);
                let row = match (flat, axis) {
                    (false, _) => row,
                    (true, 2) => Vec3::new(0.0, 0.0, row.z),
                    (true, _) => Vec3::ZERO,
                };
                row.extend(0.0).to_array()
            }),
            pull: widen::<D>(free.pull).extend(0.0).to_array(),
            twist: twist.extend(0.0).to_array(),
        }
    }
}

/// Numbers from `low` to `high` that are about `spacing` apart, both ends included.
fn steps(low: f32, high: f32, spacing: f32) -> Vec<f32> {
    if high <= low {
        return vec![low];
    }
    let count = libm::roundf((high - low) / spacing).max(1.0) as u32;
    (0..=count)
        .map(|i| low + (high - low) * i as f32 / count as f32)
        .collect()
}

impl<D: Dim> Solid<D> {
    /// A solid with samples in these places, to which water sticks like to clean glass.
    pub fn new(samples: Vec<D::Vec>) -> Self {
        Self {
            samples,
            contact_angle: 0.5,
            grip: 1.0,
            motion: Motion::default(),
            free: None,
        }
    }

    /// The surface of a box with samples on it.
    fn shell(lower: D::Vec, upper: D::Vec, spacing: f32) -> Vec<D::Vec> {
        let lines = D::per_axis::<[f32; 2]>(|axis| [lower[axis], upper[axis]]);
        let marks: Vec<Vec<f32>> = (0..D::AXES)
            .map(|axis| steps(lines[axis][0], lines[axis][1], spacing))
            .collect();
        let total: usize = marks.iter().map(Vec::len).product();
        (0..total)
            .filter_map(|number| {
                let mut rest = number;
                let mut outside = false;
                let place = D::vec(|axis| {
                    let marks = &marks[axis];
                    let i = rest % marks.len();
                    rest /= marks.len();
                    outside |= i == 0 || i + 1 == marks.len();
                    marks[i]
                });
                outside.then_some(place)
            })
            .collect()
    }

    /// The walls, floor and lid of a tank around a box of liquid.
    pub fn tank(lower: D::Vec, size: D::Vec, spacing: f32) -> Self {
        let half = D::vec(|_| spacing / 2.0);
        Self::new(Self::shell(lower - half, lower + size + half, spacing))
    }

    /// The same without the lid.
    pub fn open_tank(lower: D::Vec, size: D::Vec, spacing: f32) -> Self {
        let mut tank = Self::tank(lower, size, spacing);
        let top = lower[1] + size[1];
        tank.samples.retain(|sample| sample[1] < top);
        tank
    }

    /// A box around its own origin.
    pub fn block(size: D::Vec, spacing: f32) -> Self {
        let half = D::vec(|axis| ((size[axis] - spacing) / 2.0).max(0.0));
        Self::new(Self::shell(half * -1.0, half, spacing))
    }

    /// A ball around its own origin, or a disc in 2D.
    pub fn ball(radius: f32, spacing: f32) -> Self {
        let inside = (radius - spacing / 2.0).max(0.0);
        let samples = if D::AXES == 2 {
            let count = (2.0 * PI * inside / spacing).max(1.0) as u32;
            (0..count)
                .map(|i| {
                    let (sin, cos) = libm::sincosf(2.0 * PI * i as f32 / count as f32);
                    D::vec(|axis| [cos, sin][axis] * inside)
                })
                .collect()
        } else {
            // Points on a spiral from pole to pole, which are all about as far apart.
            let count = (4.0 * PI * inside * inside / (spacing * spacing)).max(1.0) as u32;
            let golden = PI * (3.0 - libm::sqrtf(5.0));
            (0..count)
                .map(|i| {
                    let y = 1.0 - (2 * i + 1) as f32 / count as f32;
                    let across = libm::sqrtf((1.0 - y * y).max(0.0));
                    let (sin, cos) = libm::sincosf(golden * i as f32);
                    D::vec(|axis| [cos * across, y, sin * across][axis] * inside)
                })
                .collect()
        };
        Self::new(samples)
    }

    /// The same solid somewhere else, or moving.
    pub fn moving(mut self, motion: Motion<D>) -> Self {
        self.motion = motion;
        self
    }

    /// The same solid, moved by the liquid.
    pub fn floating(mut self, free: Free<D>) -> Self {
        self.free = Some(free);
        self
    }

    /// The same solid at `place`.
    pub fn at(mut self, place: D::Vec) -> Self {
        self.motion.place = place;
        self
    }

    /// `Pose` for the shader.
    pub(crate) fn pose(&self, motion: &Motion<D>) -> Pose {
        // From 0 to 1, because that is how it gets packed.
        let wetting = (1.0 + libm::cosf(self.contact_angle)) / 2.0;
        let spin = if D::AXES == 2 {
            Vec3::new(0.0, 0.0, motion.spin.z)
        } else {
            motion.spin
        };
        Pose {
            place: widen::<D>(motion.place).extend(wetting).to_array(),
            turn: motion.turn.to_array(),
            velocity: widen::<D>(motion.velocity).extend(self.grip).to_array(),
            spin: spin.extend(0.0).to_array(),
        }
    }

    /// The volume that each sample stands for. A flat surface of samples as dense as the liquid
    /// gets the volume of a particle for each.
    pub(crate) fn volumes(&self, spacing: f32) -> Vec<f32> {
        let reach = f64::from(spacing * REACH);
        let axes = D::AXES;
        let cell = |sample: &D::Vec| -> [i64; 3] {
            std::array::from_fn(|axis| {
                if axis < axes {
                    libm::floor(f64::from(sample[axis]) / reach) as i64
                } else {
                    0
                }
            })
        };
        let mut sorted: Vec<([i64; 3], usize)> = self
            .samples
            .iter()
            .enumerate()
            .map(|(i, sample)| (cell(sample), i))
            .collect();
        sorted.sort_unstable();
        let around = |home: [i64; 3], [x, y]: [i64; 2]| {
            let row = [home[0] + x, home[1] + y];
            let begin = sorted.partition_point(|(c, _)| *c < [row[0], row[1], home[2] - 1]);
            let end = sorted.partition_point(|(c, _)| *c < [row[0], row[1], home[2] + 2]);
            &sorted[begin..end]
        };
        let volume = libm::pow(f64::from(spacing), axes as f64);
        let norm = match axes {
            2 => kernel::norm::<ferron_core::D2>(),
            _ => kernel::norm::<ferron_core::D3>(),
        } / libm::pow(f64::from(REACH), axes as f64);
        self.samples
            .iter()
            .map(|sample| {
                let home = cell(sample);
                let mut sum = 0.0;
                for x in -1..=1 {
                    for y in -1..=1 {
                        for (_, other) in around(home, [x, y]) {
                            let away = self.samples[*other] - *sample;
                            let squared: f64 = (0..axes)
                                .map(|axis| f64::from(away[axis]) * f64::from(away[axis]))
                                .sum();
                            sum += kernel::weight(libm::sqrt(squared) / reach);
                        }
                    }
                }
                (volume * kernel::sheet::<D>(0.0) / (sum * norm)) as f32
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use ferron_core::glam::{Vec2, Vec3};
    use ferron_core::{D2, D3};

    use super::*;

    #[test]
    fn samples_stay_half_a_particle_behind_the_surface() {
        let tank = Solid::<D2>::tank(Vec2::ZERO, Vec2::new(1.0, 0.5), 0.1);
        for sample in &tank.samples {
            let away = (-sample.x)
                .max(sample.x - 1.0)
                .max(-sample.y)
                .max(sample.y - 0.5);
            assert!((away - 0.05).abs() < 1e-6, "{sample}");
        }
        assert_eq!(tank.samples.len(), 2 * (12 + 5));
        let open = Solid::<D2>::open_tank(Vec2::ZERO, Vec2::new(1.0, 0.5), 0.1);
        assert_eq!(open.samples.len(), 12 + 2 * 5);

        for sample in Solid::<D3>::ball(1.0, 0.1).samples {
            assert!((sample.length() - 0.95).abs() < 1e-5, "{sample}");
        }
    }

    #[test]
    fn a_flat_wall_counts_like_liquid() {
        let block = Solid::<D3>::block(Vec3::new(2.1, 0.0, 2.1), 0.1);
        let volumes = block.volumes(0.1);
        for (sample, volume) in block.samples.iter().zip(&volumes) {
            let middle = sample.x.abs() < 0.75 && sample.z.abs() < 0.75;
            if middle {
                assert!((volume / 1e-3 - 1.0).abs() < 1e-3, "{sample}: {volume}");
            } else {
                assert!(*volume > 0.99e-3, "{sample}: {volume}");
            }
        }
        let ball = Solid::<D3>::ball(1.0, 0.1);
        let volumes = ball.volumes(0.1);
        let mean = volumes.iter().sum::<f32>() / volumes.len() as f32;
        assert!((mean / 1e-3 - 1.0).abs() < 0.1, "{mean}");
    }

    #[test]
    fn motions_add_up() {
        let motion = Motion::<D2> {
            velocity: Vec2::new(1.0, 2.0),
            spin: Vec3::new(0.0, 0.0, PI / 2.0),
            ..Motion::default()
        };
        assert!(!motion.still());
        let mut after = motion;
        for _ in 0..100 {
            after = after.after(0.01);
        }
        assert!(after.place.distance(Vec2::new(1.0, 2.0)) < 1e-5);
        let turned = after.turn * Vec3::X;
        assert!(turned.distance(Vec3::Y) < 1e-5, "{turned}");
    }
}
